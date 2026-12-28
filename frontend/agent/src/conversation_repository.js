import {
  loadConversations, clearConversations, migrateLegacySession, takeLegacySessionConversation,
  conversationsFromRows,
} from './conversation_store.js';
import {
  openConversationDb, loadConversationRows, writeConversationRows,
  loadArchiveItems, appendArchiveItems, deleteArchiveRecords,
} from './conversation_idb.js';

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
  const tabId = randomTabId();
  let db = null;
  let mode = 'session';
  let channel = null;
  let storageListener = null;
  let lastPing = '';
  const recentRemote = [];
  const memoryArchives = new Map();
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
    return { mode: 'idb', activeId, conversations, imported };
  }

  async function reload() {
    if (mode !== 'idb' || !db) return null;
    return conversationsFromRows(await loadRows(db));
  }

  async function flush(rows, removedIds) {
    if (mode !== 'idb' || !db) return false;
    const put = Array.isArray(rows) ? rows : [];
    const del = Array.isArray(removedIds) ? removedIds : [];
    if (!put.length && !del.length) return true;
    await writeRows(db, put, del);
    if (del.length) {
      try { await deleteArchiveRows(db, del); } catch (e) { /* 归档清理失败不影响对话写入 */ }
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
      broadcast();
      return add.length;
    }
    const key = String(convId);
    memoryArchives.set(key, (memoryArchives.get(key) || []).concat(add));
    return add.length;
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
    for (const id of ids) memoryArchives.delete(id);
    if (mode === 'idb' && db) {
      try { await deleteArchiveRows(db, ids); } catch (e) { return 0; }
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
    open, load, reload, flush, subscribe, close, broadcast, rememberActive, storedActiveId,
    appendArchive, loadArchive, removeArchive,
  };
}
