import { clearSession, loadSession, sanitizeState } from './session_store.js';
import { normalizeSummary } from './conversation_summary.js';
import { historyFromItems, itemsFromHistory, normalizeAgentItems } from './agent_history.js';
import { STORAGE_TOTAL_CHARS, previewFetchForStorage } from './storage_guard.js';

export const CONVERSATION_VERSION = 2;
export const MAX_CONVERSATIONS = 30;
const CONV_KEY_PREFIX = 'paeAgent:conversations:';
const TITLE_MAX = 28;

export function conversationsKey(sid) {
  return CONV_KEY_PREFIX + String(sid || '');
}

function text(value) {
  return value == null ? '' : String(value);
}

export function makeConversationId() {
  const bytes = new Uint8Array(8);
  if (typeof crypto !== 'undefined' && crypto.getRandomValues) crypto.getRandomValues(bytes);
  else for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

export function titleFromHistory(history) {
  if (Array.isArray(history)) {
    for (const m of history) {
      if (!m || m.role !== 'user') continue;
      const s = text(m.content).replace(/\s+/g, ' ').trim();
      if (!s) continue;
      return s.length > TITLE_MAX ? s.slice(0, TITLE_MAX) + '…' : s;
    }
  }
  return '新对话';
}

export function newConversation(now) {
  const t = now == null ? Date.now() : now;
  return {
    id: makeConversationId(), title: '新对话', createdAt: t, updatedAt: t,
    items: [], history: [], skills: [], fetch: [], summary: null, summaryIssue: null, usage: null,
  };
}

export function relativeTime(ts, now) {
  const t = Number.isFinite(+ts) ? +ts : 0;
  const n = now == null ? Date.now() : now;
  const diff = Math.max(0, n - t);
  if (diff < 60 * 1000) return '刚刚';
  const min = Math.floor(diff / 60000);
  if (min < 60) return min + ' 分钟前';
  const hr = Math.floor(min / 60);
  if (hr < 24) return hr + ' 小时前';
  const day = Math.floor(hr / 24);
  if (day < 30) return day + ' 天前';
  const d = new Date(t);
  return (d.getMonth() + 1) + '月' + d.getDate() + '日';
}

// 标题目录与列表都按 updatedAt 倒序；activeId 失效时回退到最近更新的一条。
function repairState(raw) {
  const legacy = sanitizeState(raw);
  let items = normalizeAgentItems(raw && raw.items);
  if (!items.length && legacy.history.length) items = itemsFromHistory(legacy.history);
  return { items, history: historyFromItems(items), skills: legacy.skills, fetch: legacy.fetch };
}

function repairUsage(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const num = (value) => (Number.isFinite(+value) && +value > 0 ? Math.round(+value) : 0);
  const model = text(raw.model).trim().slice(0, 80);
  const lastInputTokens = num(raw.lastInputTokens);
  if (!model && !lastInputTokens) return null;
  const ratio = Number.isFinite(+raw.calibrationRatio) && +raw.calibrationRatio > 0
    ? Math.min(4, Math.max(0.1, +raw.calibrationRatio))
    : 1;
  return {
    model,
    source: raw.source === 'actual' ? 'actual' : 'estimated',
    at: Number.isFinite(+raw.at) ? +raw.at : 0,
    lastInputTokens,
    lastOutputTokens: num(raw.lastOutputTokens),
    cachedTokens: num(raw.cachedTokens),
    firstInputTokens: num(raw.firstInputTokens),
    runInputTokens: num(raw.runInputTokens),
    runOutputTokens: num(raw.runOutputTokens),
    requests: num(raw.requests),
    estimatedInputTokens: num(raw.estimatedInputTokens),
    calibrationRatio: Math.round(ratio * 1000) / 1000,
  };
}

function repairSummaryIssue(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const kind = text(raw.kind).trim().slice(0, 24);
  if (!kind) return null;
  return {
    kind,
    at: Number.isFinite(+raw.at) ? +raw.at : 0,
    batches: Number.isFinite(+raw.batches) ? Math.max(0, Math.floor(+raw.batches)) : 0,
  };
}

function repairList(list, now) {
  const seen = new Set();
  const out = [];
  for (const raw of list) {
    if (!raw || typeof raw !== 'object') continue;
    const id = text(raw.id).trim();
    if (!id || seen.has(id)) continue;
    seen.add(id);
    const state = repairState(raw);
    const created = Number.isFinite(+raw.createdAt) ? +raw.createdAt : now;
    const updated = Number.isFinite(+raw.updatedAt) ? +raw.updatedAt : created;
    const title = text(raw.title).replace(/\s+/g, ' ').trim().slice(0, 60) || '新对话';
    out.push({
      id, title, createdAt: created, updatedAt: updated, ...state,
      summary: normalizeSummary(raw.summary), summaryIssue: repairSummaryIssue(raw.summaryIssue),
      usage: repairUsage(raw.usage),
    });
  }
  out.sort((a, b) => b.updatedAt - a.updatedAt);
  return out.slice(0, MAX_CONVERSATIONS);
}

/** 浏览器级存档（IndexedDB 行）还原为完整对话列表：校验、去重、排序并派生 history。 */
export function conversationsFromRows(rows, now) {
  return repairList(Array.isArray(rows) ? rows : [], now == null ? Date.now() : now);
}

function storedRow(c) {
  return {
    id: c.id, title: c.title, createdAt: c.createdAt, updatedAt: c.updatedAt,
    items: c.items, skills: c.skills, fetch: previewFetchForStorage(c.fetch), summary: c.summary,
    summaryIssue: repairSummaryIssue(c.summaryIssue), usage: c.usage,
  };
}

/** 归一后用于落盘的对话行：只含存储字段，抓取正文截成预览，不带派生 history。 */
export function storedConversationRows(list, now) {
  return repairList(Array.isArray(list) ? list : [], now == null ? Date.now() : now).map(storedRow);
}

export function loadConversations(storage, sid) {
  if (!storage) return null;
  let raw;
  try {
    raw = storage.getItem(conversationsKey(sid));
  } catch (e) {
    return null;
  }
  if (!raw) return null;
  let data;
  try {
    data = JSON.parse(raw);
  } catch (e) {
    return null;
  }
  if (!data || (data.v !== CONVERSATION_VERSION && data.v !== 1) || !Array.isArray(data.conversations)) return null;
  const conversations = repairList(data.conversations, Date.now());
  if (!conversations.length) return null;
  const wanted = text(data.activeId);
  const activeId = conversations.some((c) => c.id === wanted) ? wanted : conversations[0].id;
  return { activeId, conversations };
}

function isQuotaError(err) {
  if (!err) return false;
  if (err.name === 'QuotaExceededError' || err.code === 22 || err.code === 1014) return true;
  return /quota|exceeded|配额/i.test(String(err.message || err));
}

/** 写出会话列表并返回明确结果：ok / budget（超预算未写）/ quota / storage / error。 */
export function writeConversations(storage, sid, state, options) {
  const maxChars = options && Number.isFinite(+options.maxChars)
    ? Math.max(0, Math.floor(+options.maxChars))
    : STORAGE_TOTAL_CHARS;
  const conversations = repairList(Array.isArray(state && state.conversations) ? state.conversations : [], Date.now());
  if (!conversations.length) return { ok: false, reason: 'empty', chars: 0, maxChars };
  const wanted = text(state && state.activeId);
  const activeId = conversations.some((c) => c.id === wanted) ? wanted : conversations[0].id;
  const stored = conversations.map(storedRow);
  let serialized;
  try {
    serialized = JSON.stringify({ v: CONVERSATION_VERSION, activeId, conversations: stored });
  } catch (e) {
    return { ok: false, reason: 'error', chars: 0, maxChars };
  }
  const chars = serialized.length;
  if (chars > maxChars) return { ok: false, reason: 'budget', chars, maxChars };
  if (!storage) return { ok: false, reason: 'storage', chars, maxChars };
  try {
    storage.setItem(conversationsKey(sid), serialized);
    return { ok: true, chars, maxChars };
  } catch (e) {
    return { ok: false, reason: isQuotaError(e) ? 'quota' : 'error', chars, maxChars };
  }
}

export function saveConversations(storage, sid, state, options) {
  return writeConversations(storage, sid, state, options).ok;
}

export function removeConversation(state, id) {
  const list = state && Array.isArray(state.conversations) ? state.conversations : [];
  const conversations = list.filter((c) => c && c.id !== id);
  let activeId = state && state.activeId ? state.activeId : '';
  if (!conversations.some((c) => c.id === activeId)) {
    const recent = conversations.slice().sort((a, b) => b.updatedAt - a.updatedAt)[0];
    activeId = recent ? recent.id : '';
  }
  return { activeId, conversations };
}

export function clearConversations(storage, sid) {
  if (!storage) return false;
  try {
    storage.removeItem(conversationsKey(sid));
    return true;
  } catch (e) {
    return false;
  }
}

function legacyHasContent(legacy) {
  return !!(legacy.history.length || legacy.skills.length || legacy.fetch.length);
}

function legacyToConversation(legacy, now) {
  return {
    id: makeConversationId(),
    title: titleFromHistory(legacy.history),
    createdAt: now,
    updatedAt: now,
    items: itemsFromHistory(legacy.history),
    history: legacy.history,
    skills: legacy.skills,
    fetch: legacy.fetch,
    summary: null,
    usage: null,
  };
}

/** 取出旧版单会话数据并清掉旧 key（供浏览器级存档迁移使用）。 */
export function takeLegacySessionConversation(storage, sid) {
  const legacy = loadSession(storage, sid);
  if (!legacy) return null;
  clearSession(storage, sid);
  if (!legacyHasContent(legacy)) return null;
  return legacyToConversation(legacy, Date.now());
}

/** 旧版每个 sid 只存一条会话，这里把它包装成第一条对话并删除旧 key，避免重复迁移。 */
export function migrateLegacySession(storage, sid) {
  const legacy = loadSession(storage, sid);
  if (!legacy) return null;
  if (!legacyHasContent(legacy)) {
    clearSession(storage, sid);
    return null;
  }
  const conv = legacyToConversation(legacy, Date.now());
  if (!saveConversations(storage, sid, { activeId: conv.id, conversations: [conv] })) return null;
  clearSession(storage, sid);
  return { activeId: conv.id, conversations: [conv] };
}
