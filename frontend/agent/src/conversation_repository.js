import {
  loadConversations, clearConversations, migrateLegacySession, takeLegacySessionConversation,
  conversationsFromRows,
} from './conversation_store.js';
import {
  openConversationDb, loadConversationRows, writeConversationRows,
  loadArchiveItems, appendArchiveItems, deleteArchiveRecords, commitTrimmedState,
} from './conversation_idb.js';
import { archiveBudgetChars, archiveRowChars, planArchiveWrite } from './archive_budget.js';

/** 当前标签页选中的对话 id（随刷新保留，不跨标签页）。 */
export const ACTIVE_CONVERSATION_KEY = 'paeAgent:activeConv';
const CHANNEL_NAME = 'paeAgent:conversations';
const SYNC_KEY = 'paeAgent:conversationsSync';

function randomTabId() {
  return Math.random().toString(36).slice(2) + Date.now().toString(36);
}

/** 合并旧 sessionStorage 对话到浏览器级列表：同 id 以 updatedAt 较新者为准。 */
export function mergeLegacyConversations(base, legacy) {
  const byId = new Map();
  for (const c of Array.isArray(base) ? base : []) if (c && c.id) byId.set(c.id, c);
  for (const c of Array.isArray(legacy) ? legacy : []) {
    if (!c || !c.id) continue;
    const prev = byId.get(c.id);
    if (!prev || (+c.updatedAt || 0) > (+prev.updatedAt || 0)) byId.set(c.id, c);
  }
  return Array.from(byId.values());
}

/**
 * 浏览器级对话仓库：优先 IndexedDB（同源多标签页共享），不可用时降级回 sessionStorage。
 * 写入按对话分条提交；写入后广播变更，其他标签页收到通知后自行重读。
 */
export function createConversationRepository(options) {
  const opts = options || {};
  const storage = opts.storage || null;
  const local = opts.localStorage || null;
  const win = opts.window || null;
  const sid = String(opts.sid || '');
  const openDb = typeof opts.openDb === 'function' ? opts.openDb : openConversationDb;
  const loadRows = typeof opts.loadRows === 'function' ? opts.loadRows : loadConversationRows;
  const writeRows = typeof opts.writeRows === 'function' ? opts.writeRows : writeConversationRows;
  const loadArchiveRows = typeof opts.loadArchive === 'function' ? opts.loadArchive : loadArchiveItems;
  const appendArchiveRows = typeof opts.appendArchive === 'function' ? opts.appendArchive : appendArchiveItems;
  const deleteArchiveRows = typeof opts.deleteArchive === 'function' ? opts.deleteArchive : deleteArchiveRecords;
  const commitTrimmedRows = typeof opts.commitTrimmedRows === 'function' ? opts.commitTrimmedRows : commitTrimmedState;
  const tabId = randomTabId();
  let db = null;
  let mode = 'session';
  let channel = null;
  let storageListener = null;
  let lastPing = '';
  const recentRemote = [];
  const memoryArchives = new Map();
  const memoryArchiveUpdatedAt = new Map();
  const archiveCharsById = new Map();
  let listeners = [];

  function emit() {
    for (const fn of listeners.slice()) {
      try { fn(); } catch (e) { /* 单个监听器异常不影响其他标签页通知 */ }
    }
  }

  function acceptRemote(data) {
    if (!data || !data.tabId || data.tabId === tabId) return false;
    const key = data.tabId + ':' + (data.at || 0);
    if (recentRemote.includes(key)) return false;
    recentRemote.push(key);
    if (recentRemote.length > 20) recentRemote.shift();
    return true;
  }

  function attachSync() {
    if (win && typeof win.BroadcastChannel === 'function') {
      try {
        channel = new win.BroadcastChannel(CHANNEL_NAME);
        channel.onmessage = (ev) => {
          if (acceptRemote(ev && ev.data)) emit();
        };
      } catch (e) {
        channel = null;
      }
    }
    if (win && typeof win.addEventListener === 'function') {
      storageListener = (ev) => {
        if (!ev || ev.key !== SYNC_KEY || !ev.newValue || ev.newValue === lastPing) return;
        let data = null;
        try { data = JSON.parse(ev.newValue); } catch (e) { return; }
        if (acceptRemote(data)) emit();
      };
      win.addEventListener('storage', storageListener);
    }
  }

  function broadcast() {
    const payload = { tabId, at: Date.now() };
    if (channel) {
      try { channel.postMessage(payload); } catch (e) { /* 频道关闭时忽略 */ }
    }
    if (local) {
      try {
        lastPing = JSON.stringify(payload);
        local.setItem(SYNC_KEY, lastPing);
      } catch (e) { /* localStorage 不可用时只靠 BroadcastChannel */ }
    }
  }

  function storedActiveId() {
    try { return storage ? String(storage.getItem(ACTIVE_CONVERSATION_KEY) || '') : ''; } catch (e) { return ''; }
  }

  function rememberActive(id) {
    try { if (storage) storage.setItem(ACTIVE_CONVERSATION_KEY, String(id || '')); } catch (e) { /* 忽略 */ }
  }

  function archiveChars() {
    let total = 0;
    for (const chars of archiveCharsById.values()) total += chars;
    return total;
  }

  function setArchiveChars(id, items) {
    const key = String(id || '');
    if (!key || !Array.isArray(items) || !items.length) {
      if (key) archiveCharsById.delete(key);
      return;
    }
    archiveCharsById.set(key, archiveRowChars({ id: key, items }));
  }

  function syncArchiveCache(rows, removedIds) {
    archiveCharsById.clear();
    for (const row of Array.isArray(rows) ? rows : []) setArchiveChars(row && row.id, row && row.items);
    for (const id of Array.isArray(removedIds) ? removedIds : []) archiveCharsById.delete(String(id));
  }

  async function refreshArchiveSizes(conversations) {
    archiveCharsById.clear();
    if (mode !== 'idb' || !db) return;
    for (const conv of Array.isArray(conversations) ? conversations : []) {
      if (!conv || !conv.id) continue;
      try {
        const items = await loadArchiveRows(db, conv.id);
        setArchiveChars(conv.id, items);
      } catch (e) { /* 读取失败时按 0 计，后续写入会再次校正 */ }
    }
  }

  async function open() {
    let opened = null;
    try { opened = await openDb(); } catch (e) { opened = null; }
    db = opened || null;
    mode = db ? 'idb' : 'session';
    if (mode === 'idb') attachSync();
    return mode;
  }

  async function load() {
    if (mode !== 'idb' || !db) {
      const saved = loadConversations(storage, sid) || migrateLegacySession(storage, sid);
      return saved
        ? { mode: 'session', activeId: saved.activeId, conversations: saved.conversations, imported: false }
        : { mode: 'session', activeId: '', conversations: [], imported: false };
    }
    const rows = await loadRows(db);
    let conversations = conversationsFromRows(rows);
    let imported = false;
    let legacyActive = '';
    const legacyTab = loadConversations(storage, sid);
    if (legacyTab && legacyTab.conversations.length) {
      legacyActive = legacyTab.activeId || '';
      conversations = conversationsFromRows(mergeLegacyConversations(conversations, legacyTab.conversations));
      try { clearConversations(storage, sid); } catch (e) { /* 下次启动会再次合并，同 id 不会重复 */ }
      imported = true;
    }
    const legacySingle = takeLegacySessionConversation(storage, sid);
    if (legacySingle) {
      conversations = conversationsFromRows(conversations.concat(legacySingle));
      imported = true;
    }
    let activeId = storedActiveId();
    if (!conversations.some((c) => c.id === activeId)) activeId = legacyActive;
    if (!conversations.some((c) => c.id === activeId)) activeId = conversations[0] ? conversations[0].id : '';
    await refreshArchiveSizes(conversations);
    return { mode: 'idb', activeId, conversations, imported };
  }

  async function reload() {
    if (mode !== 'idb' || !db) return null;
    const conversations = conversationsFromRows(await loadRows(db));
    await refreshArchiveSizes(conversations);
    return conversations;
  }

  async function flush(rows, removedIds) {
    if (mode !== 'idb' || !db) return false;
    const put = Array.isArray(rows) ? rows : [];
    const del = Array.isArray(removedIds) ? removedIds : [];
    if (!put.length && !del.length) return true;
    await writeRows(db, put, del);
    if (del.length) {
      try {
        const deleted = await deleteArchiveRows(db, del);
        if (deleted !== 0) for (const id of del) archiveCharsById.delete(String(id));
      } catch (e) { /* 归档清理失败不影响对话写入 */ }
    }
    broadcast();
    return true;
  }

  /** 追加只读原文归档：IndexedDB 模式写 archives 表并广播；降级模式放内存。 */
  async function appendArchive(convId, items) {
    const add = (Array.isArray(items) ? items : []).filter((item) => item && typeof item === 'object');
    if (!convId || !add.length) return 0;
    if (mode === 'idb' && db) {
      await appendArchiveRows(db, convId, add);
      const saved = await loadArchiveRows(db, convId);
      setArchiveChars(convId, saved);
      broadcast();
      return add.length;
    }
    const key = String(convId);
    memoryArchives.set(key, (memoryArchives.get(key) || []).concat(add));
    memoryArchiveUpdatedAt.set(key, Date.now());
    setArchiveChars(key, memoryArchives.get(key));
    return add.length;
  }

  /** 对话裁剪与归档写入由数据层一次提交；失败时调用方保持原对话不变。 */
  async function commitTrimmed(options) {
    const opts = options && typeof options === 'object' ? options : {};
    const totalBudgetChars = Math.max(0, Math.floor(Number(opts.totalBudgetChars) || 0));
    const conversationChars = Math.max(0, Math.floor(Number(opts.conversationChars) || 0));
    const budgetChars = archiveBudgetChars(totalBudgetChars);
    if (mode === 'idb' && db) {
      const plan = await commitTrimmedRows(db, {
        conversationRow: opts.conversationRow || null,
        archiveConvId: opts.archiveConvId || '',
        archiveItems: Array.isArray(opts.archiveItems) ? opts.archiveItems : [],
        conversationChars,
        totalBudgetChars,
        archiveBudgetChars: budgetChars,
        now: Number.isFinite(+opts.now) ? +opts.now : Date.now(),
      });
      syncArchiveCache(plan && plan.rows, plan && plan.removedIds);
      broadcast();
      return {
        ok: true,
        archiveChars: plan.archiveChars || 0,
        totalChars: plan.totalChars || 0,
        archiveBudgetChars: plan.archiveBudgetChars == null ? budgetChars : plan.archiveBudgetChars,
        evictedTurns: plan.evictedTurns || 0,
        droppedTurns: plan.droppedTurns || 0,
        droppedItems: plan.droppedItems || 0,
      };
    }
    const archives = Array.from(memoryArchives.entries()).map(([id, items]) => ({
      id, items, updatedAt: memoryArchiveUpdatedAt.get(id) || 0,
    }));
    const plan = planArchiveWrite({
      convId: opts.archiveConvId || '',
      items: Array.isArray(opts.archiveItems) ? opts.archiveItems : [],
      archives,
      conversationChars,
      totalBudgetChars,
      archiveBudgetChars: budgetChars,
      now: Number.isFinite(+opts.now) ? +opts.now : Date.now(),
    });
    memoryArchives.clear();
    memoryArchiveUpdatedAt.clear();
    for (const row of plan.rows) {
      memoryArchives.set(String(row.id), row.items);
      memoryArchiveUpdatedAt.set(String(row.id), row.updatedAt);
    }
    syncArchiveCache(plan.rows, plan.removedIds);
    return {
      ok: true,
      archiveChars: plan.archiveChars,
      totalChars: plan.totalChars,
      archiveBudgetChars: plan.archiveBudgetChars,
      evictedTurns: plan.evictedTurns,
      droppedTurns: plan.droppedTurns,
      droppedItems: plan.droppedItems,
    };
  }

  async function enforceArchiveBudget(options) {
    const opts = options && typeof options === 'object' ? options : {};
    return commitTrimmed({
      conversationChars: opts.conversationChars,
      totalBudgetChars: opts.totalBudgetChars,
      archiveConvId: '',
      archiveItems: [],
      now: Date.now(),
    });
  }

  async function loadArchive(convId) {
    if (!convId) return [];
    if (mode === 'idb' && db) {
      try {
        const items = await loadArchiveRows(db, convId);
        return Array.isArray(items) ? items : [];
      } catch (e) {
        return [];
      }
    }
    return (memoryArchives.get(String(convId)) || []).slice();
  }

  /** 删除对话或清理淘汰时同步删掉其归档。 */
  async function removeArchive(convIds) {
    const ids = (Array.isArray(convIds) ? convIds : [convIds]).filter(Boolean).map(String);
    if (!ids.length) return 0;
    if (mode === 'idb' && db) {
      try {
        const deleted = await deleteArchiveRows(db, ids);
        if (deleted === 0) return 0;
      } catch (e) { return 0; }
    }
    for (const id of ids) {
      memoryArchives.delete(id);
      memoryArchiveUpdatedAt.delete(id);
      archiveCharsById.delete(id);
    }
    return ids.length;
  }

  function subscribe(fn) {
    if (typeof fn !== 'function') return () => {};
    listeners.push(fn);
    return () => { listeners = listeners.filter((item) => item !== fn); };
  }

  function close() {
    try { if (channel) channel.close(); } catch (e) { /* 已关闭 */ }
    if (win && storageListener && typeof win.removeEventListener === 'function') {
      try { win.removeEventListener('storage', storageListener); } catch (e) { /* 忽略 */ }
    }
    channel = null;
    storageListener = null;
    listeners = [];
  }

  return {
    get mode() { return mode; },
    get archiveChars() { return archiveChars(); },
    open, load, reload, flush, subscribe, close, broadcast, rememberActive, storedActiveId,
    appendArchive, commitTrimmed, enforceArchiveBudget, loadArchive, removeArchive,
  };
}
