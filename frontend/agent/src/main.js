import { Agent, OpenAIChatCompletionsModel, run, setTracingDisabled, tool } from '@openai/agents';
import OpenAI from 'openai';
import { z } from 'zod';
import { normalizeCardArgs } from './card_arg.js';
import {
  CONVERSATION_VERSION, writeConversations, newConversation, titleFromHistory, relativeTime,
  removeConversation, storedConversationRows,
} from './conversation_store.js';
import { createConversationRepository } from './conversation_repository.js';
import {
  adjustSummaryCovered, buildSummaryPrompt, parseSummaryText, summaryStatusLines,
} from './conversation_summary.js';
import { summarizeTurns, summaryRequestTimeoutMs } from './summary_pipeline.js';
import {
  pageTitle, modelStructureHints, modelPageCtxFor, toolAllowedOnPage, skillPageStatus,
} from './page_context.js';
import { createSummaryScheduler, historyCountThroughTail } from './summary_scheduler.js';
import { HISTORY_MESSAGE_CAP, withinBaseMessageBudget } from './chat_message_budget.js';
import { mergeSkillEntry, refillActiveSkills } from './skill_catalog.js';
import {
  agentItemsChars, historyFromItems, itemsFromHistory, splitAgentTurns, trimAgentItems,
} from './agent_history.js';
import { createAgentSession } from './agent_session.js';
import { activeSkillIdsFromItems } from './skill_state.js';
import { slimToolResult } from './tool_result_view.js';
import {
  STORAGE_TOTAL_CHARS, indexedDbBudgetChars, coveredLeadingTurns, storageSummaryPlan,
} from './storage_guard.js';
import {
  applyCalibration, contextMeterView, extractRunUsage, updateCalibration,
} from './context_usage.js';
import {
  configureContextBudget, contextCaps, getContextBudget, SUMMARY_TRIGGER_RATIO,
} from './context_budget.js';
import { createTurnGuard } from './tool_result_guard.js';
import { SNAPSHOT_BRIEF_CAP, snapshotBriefJson } from './snapshot_view.js';
import {
  decideBudgetAction, estimateStaticTokens, toolsSchemaText,
} from './context_guard.js';
import {
  ageFetchScratch, formatFetchIndex,
} from './fetch_view.js';
import { archiveBudgetChars } from './archive_budget.js';

configureContextBudget(globalThis.PAE_AGENT_CONFIG);

// SDK 默认把运行轨迹（含工具返回的算子名与耗时）上报到 OpenAI tracing，与「数据不出浏览器」冲突。
setTracingDisabled(true);

function paeUrl(path) {
  if (typeof window !== 'undefined' && typeof window.paeUrl === 'function') return window.paeUrl(path);
  return path;
}

const MAX_TURNS = 16;
const SNAP_HOT = 8;
const SKILL_BODY_CAP = 4000;
/** 有新消息达到这个条数才重新摘要一次 */
const SUMMARY_MIN_UNCOVERED = 4;
/** 摘要压缩时保留最近几轮完整明细 */
const SUMMARY_KEEP_TAIL_TURNS = 2;
/** 发送前超触发线时最多做几轮摘要压缩 */
const SUMMARY_MAX_ROUNDS = 2;
/** read_fetch 单页默认字符数 */
const FETCH_PAGE_CHARS = 4000;
/** session 内最多保留几篇抓取全文 */
const FETCH_SCRATCH_MAX_ITEMS = 3;

const SYSTEM =
  '你是AI可视化负载分析平台助手，用中文 Markdown 回答（可用标题、粗体、列表、表格；算子名用行内代码）。' +
  '平台的能力都在浏览器本地完成：AI负载分析（Profiling）、显存计算（KV Cache）、调度仿真（vllm-ascend what-if）、Host分析（本机 ftrace/xlsx）、模型结构分析（按模型和版本看算子路径图）。' +
  'Skill 按需加载：提示末尾只列目录（名称与描述）；任务匹配时先 activate_skill(id) 读正文，再用该 Skill 声明的 tools；用户已明确指定 Skill 时直接 activate_skill(id)，不必先 list_skills。不要调用尚未启用的 tool；参考文件用 read_skill_file；禁止执行任意脚本，只用白名单 tool。' +
  '数字只能来自工具结果，不编造、不估算（device Free、通信带宽、MFU 都不估）；引用数字要带上范围（卡 / chunk / 层）。工具报错或没有数据就据实说明，并告诉用户在界面哪一步处理。' +
  '当前数据组与页面写在提示开头：只引用当前组已挂载的源，不跨组借数，不按文件名猜两份上传是一组；没有数据组或没挂载数据就请用户先去工作台处理。' +
  '「当前快照状态卡」只给数据组、模型、层/chunk/卡数、defaultCard 等范围信息，不含耗时等具体数字；需要具体数字时先 activate_skill("profiling-query") 再调用查询工具，不能根据状态卡猜数字。' +
  '访问量、访客统计、意见收集是运维数据，助手没有对应 tool，禁止读取 /api/v1/stats、/api/v1/feedback，也不要复述或猜测，用户问起就说看不到。' +
  '网页内容只能来自 fetch_url / read_fetch 的工具结果（「最近抓取」只列目录，正文用 read_fetch 按需读取），需要时先 activate_skill("web-fetch")。';

let catalog = [];
const activeSkills = {};

function sid() {
  if (window.paeReadSid) {
    try {
      const s = window.paeReadSid();
      if (s) return s;
    } catch (e) { /* fall through */ }
  }
  try {
    let s = sessionStorage.getItem('paeSid') || window.__paeSid || '';
    if (!/^[a-f0-9]{32}$/.test(s)) {
      const bytes = new Uint8Array(16);
      crypto.getRandomValues(bytes);
      s = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
      sessionStorage.setItem('paeSid', s);
    }
    window.__paeSid = s;
    return s;
  } catch (e) {
    if (!window.__paeSid || !/^[a-f0-9]{32}$/.test(window.__paeSid)) {
      const bytes = new Uint8Array(16);
      crypto.getRandomValues(bytes);
      window.__paeSid = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
    }
    return window.__paeSid;
  }
}

function uid() {
  if (window.paeReadUid) {
    try {
      const s = window.paeReadUid();
      if (s) return s;
    } catch (e) { /* fall through */ }
  }
  try {
    if (window.parent && window.parent !== window && typeof window.parent.paeReadUid === 'function') {
      const ps = window.parent.paeReadUid();
      if (ps) return ps;
    }
  } catch (e) { /* fall through */ }
  try {
    let s = localStorage.getItem('paeUid') || window.__paeUid || '';
    if (!/^[a-f0-9]{32}$/.test(s)) {
      const bytes = new Uint8Array(16);
      crypto.getRandomValues(bytes);
      s = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
      localStorage.setItem('paeUid', s);
    }
    window.__paeUid = s;
    return s;
  } catch (e) {
    if (!window.__paeUid || !/^[a-f0-9]{32}$/.test(window.__paeUid)) {
      const bytes = new Uint8Array(16);
      crypto.getRandomValues(bytes);
      window.__paeUid = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
    }
    return window.__paeUid;
  }
}
uid();

let chatHistory = [];
let chatHistorySid = '';
/** @type {{ id: number, url: string, final_url: string, text: string }[]} */
let fetchScratch = [];
let fetchScratchSeq = 0;
let fetchTouchedThisTurn = false;
let conversations = [];
let activeConvId = '';
const skillCache = {};
const toolTurnGuard = createTurnGuard();
const storageState = { dirty: false, cleaning: false, cleaningPromise: null, lastResult: null };
let storageNotice = '';
let storageUiHook = null;
const CONTEXT_CALIBRATION_KEY = 'paeAgent:ctxCalibration:v1';
let configuredModel = '';
let contextUiHook = null;
let storeRepo = null;
let storeMode = 'session';
let storeBudgetChars = STORAGE_TOTAL_CHARS;
let storeReady = false;
let storeDirtyIds = new Set();
let storeRemovedIds = new Set();
let storeFlushPromise = null;
let storeFlushQueued = false;
let storeFlushFull = false;
let remoteReloadPending = false;
let remoteReloadPromise = null;
let turnBusy = false;
let conversationsUiHook = null;
let archiveUiHook = null;

function activeModelName() {
  return String(configuredModel || 'default').trim() || 'default';
}

function loadCalibrationMap() {
  try {
    const raw = localStorage.getItem(CONTEXT_CALIBRATION_KEY);
    if (!raw) return {};
    const data = JSON.parse(raw);
    return data && typeof data === 'object' && !Array.isArray(data) ? data : {};
  } catch (e) {
    return {};
  }
}

function calibrationForModel(model) {
  const item = loadCalibrationMap()[String(model || 'default')];
  if (!item || typeof item !== 'object') return null;
  const ratio = Number(item.ratio);
  const samples = Number(item.samples);
  if (!Number.isFinite(ratio) || ratio <= 0 || !Number.isFinite(samples) || samples <= 0) return null;
  return { ratio, samples: Math.floor(samples), updatedAt: Number.isFinite(+item.updatedAt) ? +item.updatedAt : 0 };
}

function saveCalibrationForModel(model, calibration) {
  if (!calibration) return;
  try {
    const map = loadCalibrationMap();
    map[String(model || 'default')] = {
      ratio: calibration.ratio,
      samples: calibration.samples,
      updatedAt: calibration.updatedAt,
    };
    localStorage.setItem(CONTEXT_CALIBRATION_KEY, JSON.stringify(map));
  } catch (e) { /* 本地存储不可用时只在本次对话使用内存校准 */ }
}

function refreshContextMeter() {
  if (contextUiHook) contextUiHook();
}

function recordRunUsage(conv, runUsage, estimatedInput) {
  if (!conv) return;
  const model = activeModelName();
  const previous = calibrationForModel(model);
  let calibration = previous;
  if (runUsage && runUsage.firstInputTokens > 0 && estimatedInput > 0) {
    calibration = updateCalibration(previous, runUsage.firstInputTokens, estimatedInput, Date.now());
    if (calibration) saveCalibrationForModel(model, calibration);
  }
  const ratio = calibration && Number.isFinite(+calibration.ratio) ? +calibration.ratio : 1;
  if (runUsage) {
    conv.usage = {
      model,
      source: 'actual',
      at: Date.now(),
      lastInputTokens: runUsage.lastInputTokens || applyCalibration(estimatedInput, calibration),
      lastOutputTokens: runUsage.lastOutputTokens || 0,
      cachedTokens: runUsage.lastCachedTokens || 0,
      firstInputTokens: runUsage.firstInputTokens || 0,
      runInputTokens: runUsage.inputTokens || 0,
      runOutputTokens: runUsage.outputTokens || 0,
      requests: runUsage.requests || 0,
      estimatedInputTokens: estimatedInput || 0,
      calibrationRatio: Math.round(ratio * 1000) / 1000,
    };
  } else {
    conv.usage = {
      model,
      source: 'estimated',
      at: Date.now(),
      lastInputTokens: applyCalibration(estimatedInput, calibration),
      lastOutputTokens: 0,
      cachedTokens: 0,
      firstInputTokens: 0,
      runInputTokens: 0,
      runOutputTokens: 0,
      requests: 0,
      estimatedInputTokens: estimatedInput || 0,
      calibrationRatio: Math.round(ratio * 1000) / 1000,
    };
  }
  refreshContextMeter();
}

function guardToolText(text) {
  return toolTurnGuard.take(text).text;
}

function agentStore() {
  try {
    return typeof sessionStorage !== 'undefined' ? sessionStorage : null;
  } catch (e) {
    return null;
  }
}

function resetSessionState() {
  chatHistory = [];
  fetchScratch = [];
  fetchScratchSeq = 0;
  for (const id of Object.keys(activeSkills)) delete activeSkills[id];
}

function currentConversation() {
  return conversations.find((c) => c.id === activeConvId) || null;
}

function applyActiveSkillIds(ids) {
  const list = Array.isArray(ids) ? ids : [];
  const keep = new Set(list);
  for (const id of Object.keys(activeSkills)) {
    if (!keep.has(id)) delete activeSkills[id];
  }
  for (const id of list) {
    if (activeSkills[id]) continue;
    const found = findSkill(id);
    const cached = skillCache[id] || null;
    if (found) activeSkills[id] = { ...(cached || {}), ...found, id };
    else if (cached) activeSkills[id] = { ...cached };
  }
}

function syncCurrentSkillsFromHistory(conv) {
  if (!conv) return [];
  const ids = activeSkillIdsFromItems(conv.items || []);
  applyActiveSkillIds(ids);
  conv.skills = ids;
  return ids;
}

function loadConversationState(conv) {
  if (!conv) return;
  if (!Array.isArray(conv.items)) conv.items = itemsFromHistory(conv.history || []);
  syncCurrentSkillsFromHistory(conv);
  chatHistory = historyFromItems(conv.items);
  conv.history = chatHistory;
  fetchScratch = (conv.fetch || []).map((e) => ({ ...e }));
  fetchScratchSeq = fetchScratch.reduce((max, e) => Math.max(max, e.id), 0);
  for (const id of conv.skills || []) restoreSkill(id);
}

function openConversation(conv) {
  activeConvId = conv ? conv.id : '';
  if (storeRepo) storeRepo.rememberActive(activeConvId);
  resetSessionState();
  loadConversationState(conv);
}

function setStorageNotice(text) {
  const next = String(text || '').trim();
  if (next === storageNotice) return;
  storageNotice = next;
  if (storageUiHook) storageUiHook();
}

function writeSessionNow() {
  if (!chatHistorySid || !activeConvId) return { ok: true, skipped: true, chars: 0 };
  const conv = currentConversation();
  if (!conv) return { ok: false, reason: 'no-conversation', chars: 0 };
  if (!Array.isArray(conv.items)) conv.items = [];
  conv.history = historyFromItems(conv.items);
  conv.skills = Object.keys(activeSkills);
  conv.fetch = fetchScratch.map((e) => ({ ...e }));
  conv.title = titleFromHistory(conv.history);
  // 同一毫秒内连续新建/发言时，保证当前对话严格晚于其他对话（新标签页按 updatedAt 恢复最新一条）。
  let latestOther = 0;
  for (const item of conversations) {
    if (item && item.id !== conv.id && item.updatedAt > latestOther) latestOther = item.updatedAt;
  }
  conv.updatedAt = Math.max(Date.now(), latestOther + 1);
  if (storeMode !== 'idb' || !storeRepo) {
    return writeConversations(agentStore(), chatHistorySid, { activeId: activeConvId, conversations }, {
      maxChars: STORAGE_TOTAL_CHARS,
    });
  }
  const maxChars = storeBudgetChars;
  let rows;
  let chars;
  let conversationChars = 0;
  let archiveChars = 0;
  try {
    rows = storedConversationRows(conversations);
    conversationChars = JSON.stringify({ v: CONVERSATION_VERSION, activeId: activeConvId, conversations: rows }).length;
    archiveChars = storeRepo ? storeRepo.archiveChars : 0;
    chars = conversationChars + archiveChars;
  } catch (e) {
    return { ok: false, reason: 'error', chars: 0, maxChars };
  }
  if (chars > maxChars) {
    return { ok: false, reason: 'budget', chars, conversationChars, archiveChars, maxChars };
  }
  // IndexedDB 按对话记录落盘：只提交当前对话的变更，超过 30 条上限的旧记录随后删除。
  storeDirtyIds.add(conv.id);
  const kept = new Set(rows.map((row) => row.id));
  for (const item of conversations) {
    if (item && item.id && !kept.has(item.id)) {
      storeRemovedIds.add(item.id);
      storeDirtyIds.delete(item.id);
    }
  }
  scheduleStoreFlush();
  return { ok: true, chars, conversationChars, archiveChars, maxChars };
}

function persistSession() {
  const res = writeSessionNow();
  storageState.lastResult = res;
  if (res.ok) {
    storageState.dirty = false;
    if (!storageState.cleaning) setStorageNotice('');
    return true;
  }
  storageState.dirty = true;
  if (!storageState.cleaning) {
    setStorageNotice(res.reason === 'budget'
      ? '本地空间不足，正在整理旧对话…'
      : '本地存储写入失败：刷新后可能丢失最新内容，请删除旧对话后重试。');
  }
  return false;
}

function safeBrowserStorage(name) {
  try {
    if (typeof window === 'undefined' || !window) return null;
    return window[name] || null;
  } catch (e) {
    return null;
  }
}

function handleStoreFlushError() {
  storageState.dirty = true;
  setStorageNotice('本地存储写入失败：刷新后可能丢失最新内容，请检查浏览器存储设置。');
}

function conversationPayloadChars(list, activeId) {
  const rows = storedConversationRows(list);
  return JSON.stringify({ v: CONVERSATION_VERSION, activeId, conversations: rows }).length;
}

function nextConversationUpdatedAt(conv) {
  let latestOther = 0;
  for (const item of conversations) {
    if (item && item.id !== conv.id && item.updatedAt > latestOther) latestOther = item.updatedAt;
  }
  return Math.max(Date.now(), latestOther + 1);
}

function prepareTrimmedConversation(conv, keptItems, options) {
  const opts = options || {};
  const candidate = {
    ...conv,
    items: Array.isArray(keptItems) ? keptItems : [],
    fetch: Array.isArray(opts.fetch) ? opts.fetch : conv.fetch,
  };
  candidate.history = historyFromItems(candidate.items);
  candidate.skills = activeSkillIdsFromItems(candidate.items);
  candidate.title = titleFromHistory(candidate.history);
  if (opts.summary !== undefined) candidate.summary = opts.summary;
  if (opts.droppedTextCount > 0 && candidate.summary) {
    candidate.summary = adjustSummaryCovered(candidate.summary, opts.droppedTextCount);
  }
  if (opts.touch !== false) candidate.updatedAt = nextConversationUpdatedAt(conv);
  return candidate;
}

function applyTrimmedConversation(conv, candidate) {
  const active = conv.id === activeConvId;
  const fetchChanged = candidate.fetch !== conv.fetch;
  Object.assign(conv, candidate);
  if (!active) return;
  applyActiveSkillIds(conv.skills || []);
  chatHistory = historyFromItems(conv.items || []);
  conv.history = chatHistory;
  if (fetchChanged) {
    fetchScratch = (conv.fetch || []).map((entry) => ({ ...entry }));
    fetchScratchSeq = fetchScratch.reduce((max, entry) => Math.max(max, Number(entry.id) || 0), 0);
  }
}

function archiveResultNotice(result) {
  if (!result) return '';
  if (result.droppedTurns > 0) {
    return '归档空间不足，有 ' + result.droppedTurns + ' 个较早轮次未保存原文。';
  }
  if (result.evictedTurns > 0) {
    return '归档空间有限，已清理更早的 ' + result.evictedTurns + ' 个归档轮次。';
  }
  return '';
}

/** 先由仓库层原子提交对话裁剪与归档，成功后才更新内存，避免先裁后写导致原文丢失。 */
async function commitTrimmedConversation(conv, candidate, removedItems) {
  if (!storeRepo || !conv || !candidate || !Array.isArray(removedItems) || !removedItems.length) return null;
  const list = conversations.map((item) => (item.id === conv.id ? candidate : item));
  const conversationChars = conversationPayloadChars(list, activeConvId);
  const totalBudgetChars = storeMode === 'idb' ? storeBudgetChars : STORAGE_TOTAL_CHARS;
  const row = storeMode === 'idb' ? storedConversationRows([candidate])[0] : null;
  try {
    const result = await storeRepo.commitTrimmed({
      conversationRow: row,
      archiveConvId: conv.id,
      archiveItems: removedItems,
      conversationChars,
      totalBudgetChars,
      now: candidate.updatedAt || Date.now(),
    });
    applyTrimmedConversation(conv, candidate);
    refreshContextMeter();
    storeDirtyIds.delete(conv.id);
    if (archiveUiHook) archiveUiHook(conv.id);
    return result;
  } catch (e) {
    storageState.dirty = true;
    console.warn('agent_archive_commit_failed message='
      + String(e && e.message ? e.message : e).replace(/\s+/g, ' ').slice(0, 200));
    setStorageNotice('归档写入失败，当前对话原文仍保留；请检查浏览器存储空间。');
    return null;
  }
}

async function removeConversationArchive(convIds) {
  if (!storeRepo) return;
  try { await storeRepo.removeArchive(convIds); } catch (e) { /* 清理失败不影响对话 */ }
}

/** 把待写对话与待删 id 串行提交到 IndexedDB；写入期间的新改动合并到下一轮。 */
function scheduleStoreFlush(forceAll) {
  if (storeMode !== 'idb' || !storeRepo) return;
  if (forceAll) storeFlushFull = true;
  storeFlushQueued = true;
  if (storeFlushPromise) return;
  storeFlushPromise = (async () => {
    try {
      while (storeFlushQueued) {
        storeFlushQueued = false;
        const full = storeFlushFull;
        storeFlushFull = false;
        const rows = storedConversationRows(conversations);
        const byId = new Map(rows.map((row) => [row.id, row]));
        const dirtyIds = Array.from(storeDirtyIds);
        const removedIds = Array.from(storeRemovedIds);
        storeDirtyIds.clear();
        storeRemovedIds.clear();
        let putRows;
        if (full) putRows = rows;
        else {
          putRows = [];
          for (const id of dirtyIds) {
            const row = byId.get(id);
            if (row) putRows.push(row);
          }
        }
        try {
          await storeRepo.flush(putRows, removedIds);
        } catch (e) {
          if (full) for (const row of rows) storeDirtyIds.add(row.id);
          else for (const id of dirtyIds) if (byId.has(id)) storeDirtyIds.add(id);
          for (const id of removedIds) storeRemovedIds.add(id);
          handleStoreFlushError();
          break;
        }
      }
    } finally {
      storeFlushPromise = null;
      if (storeFlushQueued) scheduleStoreFlush();
    }
  })();
}

/** 其他标签页写入后重读 IndexedDB；忙时等本轮结束再同步，避免打断当前回答。 */
async function handleRemoteStoreChange() {
  if (!storeRepo || storeMode !== 'idb' || !storeReady) return;
  if (turnBusy) {
    remoteReloadPending = true;
    return;
  }
  if (remoteReloadPromise) {
    remoteReloadPending = true;
    return remoteReloadPromise;
  }
  remoteReloadPending = false;
  remoteReloadPromise = (async () => {
    try {
      if (storeFlushPromise) { try { await storeFlushPromise; } catch (e) { /* 下一轮再试 */ } }
      const list = await storeRepo.reload();
      if (!Array.isArray(list) || !list.length) return;
      const previousActiveId = activeConvId;
      const previousItems = JSON.stringify((currentConversation() || {}).items || []);
      conversations = list;
      let active = conversations.find((c) => c.id === previousActiveId);
      if (!active) active = conversations[0];
      activeConvId = active.id;
      const nextItems = JSON.stringify(active.items || []);
      if (active.id !== previousActiveId || nextItems !== previousItems) openConversation(active);
      else storeRepo.rememberActive(active.id);
      if (conversationsUiHook) conversationsUiHook();
    } catch (e) {
      /* 下一次广播或刷新再同步 */
    } finally {
      remoteReloadPromise = null;
      if (remoteReloadPending && !turnBusy) {
        remoteReloadPending = false;
        void handleRemoteStoreChange();
      }
    }
  })();
  return remoteReloadPromise;
}

/** 启动时加载浏览器级对话存档（IndexedDB），并合并当前标签页里旧版的 sessionStorage 数据。 */
async function initConversationStore() {
  const s = sid();
  chatHistorySid = s;
  storeRepo = createConversationRepository({
    storage: safeBrowserStorage('sessionStorage'),
    localStorage: safeBrowserStorage('localStorage'),
    sid: s,
    window: typeof window !== 'undefined' ? window : null,
  });
  storeMode = await storeRepo.open();
  if (storeMode === 'idb') storeBudgetChars = await estimateStoreBudgetChars();
  let saved = null;
  try { saved = await storeRepo.load(); } catch (e) { saved = null; }
  conversations = saved && Array.isArray(saved.conversations) ? saved.conversations : [];
  if (!conversations.length) {
    const conv = newConversation();
    conversations = [conv];
    activeConvId = conv.id;
    storeDirtyIds.add(conv.id);
  } else {
    const wanted = saved && saved.activeId ? saved.activeId : '';
    activeConvId = conversations.some((c) => c.id === wanted) ? wanted : conversations[0].id;
  }
  storeRepo.rememberActive(activeConvId);
  loadConversationState(currentConversation());
  storeReady = true;
  storeRepo.subscribe(() => { void handleRemoteStoreChange(); });
  if (storeMode === 'idb') scheduleStoreFlush(!!(saved && saved.imported));
  if (storeMode === 'idb' && storeRepo && storeRepo.archiveChars > archiveBudgetChars(storeBudgetChars)) {
    void ensureStorageFits();
  }
}

/** 按浏览器给本源的存储配额决定 IndexedDB 对话预算；读不到配额时用默认上限。 */
async function estimateStoreBudgetChars() {
  try {
    if (typeof navigator !== 'undefined' && navigator.storage && typeof navigator.storage.estimate === 'function') {
      const est = await navigator.storage.estimate();
      return indexedDbBudgetChars(est && est.quota);
    }
  } catch (e) {
    /* 拿不到配额时用默认 IndexedDB 上限 */
  }
  return indexedDbBudgetChars(undefined);
}

/** 本轮由 SDK Session 写入完整条目：先同步纯文本视图，摘要后再裁剪。 */
function syncChatTurnView() {
  const conv = currentConversation();
  if (!conv) return;
  chatHistory = historyFromItems(conv.items || []);
  conv.history = chatHistory;
}

async function finishChatTurn() {
  const conv = currentConversation();
  if (!conv) return;
  const beforeItems = Array.isArray(conv.items) ? conv.items : [];
  const before = historyFromItems(beforeItems).length;
  const trimmedItems = trimAgentItems(beforeItems, contextCaps().history, HISTORY_MESSAGE_CAP);
  const removedItems = beforeItems.slice(0, Math.max(0, beforeItems.length - trimmedItems.length));
  const nextFetch = ageFetchScratch(fetchScratch, fetchTouchedThisTurn);
  if (removedItems.length) {
    const droppedTextCount = Math.max(0, before - historyFromItems(trimmedItems).length);
    const candidate = prepareTrimmedConversation(conv, trimmedItems, {
      fetch: nextFetch,
      droppedTextCount,
    });
    const committed = await commitTrimmedConversation(conv, candidate, removedItems);
    if (!committed) return;
    persistSession();
    const notice = archiveResultNotice(committed);
    if (notice) setStorageNotice(notice);
    return;
  }
  conv.items = trimmedItems;
  syncCurrentSkillsFromHistory(conv);
  chatHistory = historyFromItems(conv.items);
  conv.history = chatHistory;
  fetchScratch = nextFetch;
  persistSession();
}

function currentSummaryBlock() {
  const conv = currentConversation();
  const s = conv && conv.summary;
  if (!s) return '';
  const brief = {
    topic: s.topic,
    conclusions: s.conclusions || [],
    keyData: s.keyData || [],
    context: s.context || [],
    openQuestions: s.openQuestions || [],
  };
  if (s.mode === 'extractive') brief.mode = 'extractive';
  return '\n\n## 本对话早前内容摘要（较早的历史消息被裁剪后以此为准；与最近原文冲突时以原文为准）\n```json\n'
    + JSON.stringify(brief) + '\n```';
}

async function requestSummaryModel(previous, digest) {
  if (!digest) return null;
  const prompt = buildSummaryPrompt(previous, digest);
  const promptChars = prompt.messages.reduce((n, m) => n + String((m && m.content) || '').length, 0);
  const client = new OpenAI({
    apiKey: 'browser',
    baseURL: apiBase(),
    dangerouslyAllowBrowser: true,
    defaultHeaders: { 'X-PAE-Session': chatHistorySid },
    timeout: summaryRequestTimeoutMs(promptChars),
    maxRetries: 0,
  });
  const resp = await client.chat.completions.create({
    model: 'profiling',
    messages: prompt.messages,
    temperature: 0,
  });
  const raw = resp && resp.choices && resp.choices[0] && resp.choices[0].message && resp.choices[0].message.content;
  return parseSummaryText(raw);
}

function logSummaryIssue(issue) {
  if (!issue) return;
  console.warn('agent_summary_attempt_failed kind=' + issue.kind + ' batch=' + issue.batch + ' attempt=' + issue.attempt);
}

async function summarizeItems(previous, items) {
  return summarizeTurns(previous, items, requestSummaryModel, { onIssue: logSummaryIssue });
}

/** 摘要结果落到对话状态：记录降级类型、清掉已恢复的异常，并立即刷新圆环提示。 */
function applySummaryResult(conv, result) {
  if (!conv || !result || !result.summary) return;
  if (result.mode === 'extractive') {
    const last = Array.isArray(result.issues) && result.issues.length ? result.issues[result.issues.length - 1] : null;
    conv.summaryIssue = { kind: last ? last.kind : 'unknown', at: Date.now(), batches: result.batches || 1 };
    console.warn('agent_summary_done mode=extractive batches=' + (result.batches || 1)
      + ' attempts=' + (result.attempts || 0) + ' issues=' + ((result.issues && result.issues.length) || 0)
      + ' kind=' + conv.summaryIssue.kind);
  } else {
    conv.summaryIssue = null;
    console.info('agent_summary_done mode=llm batches=' + (result.batches || 1) + ' attempts=' + (result.attempts || 0));
  }
  refreshContextMeter();
}

/** 历史达到阈值时把较早的对话压成结构化摘要；失败不影响本轮回答，下次再试。 */
async function maybeSummarize(convId) {
  const requestedId = String(convId || '').trim();
  const conv = requestedId ? conversations.find((c) => c.id === requestedId) : currentConversation();
  if (!conv) return false;
  const items = Array.isArray(conv.items) ? conv.items : [];
  if (agentItemsChars(items) < Math.floor(contextCaps().history * SUMMARY_TRIGGER_RATIO)) return false;
  const covered = conv.summary ? conv.summary.covered || 0 : 0;
  const itemChatCount = historyFromItems(items).length;
  if (conv.summary && itemChatCount - covered < SUMMARY_MIN_UNCOVERED) return false;
  const groups = splitAgentTurns(items);
  let start = 0;
  let coveredLeft = Math.max(0, Math.floor(+covered || 0));
  for (; start < groups.length; start++) {
    const count = historyFromItems(groups[start]).length;
    if (coveredLeft >= count) { coveredLeft -= count; continue; }
    break;
  }
  const pendingItems = groups.slice(start).flat();
  if (!pendingItems.length) return false;
  const snapshotTail = items[items.length - 1] || null;
  try {
    const result = await summarizeItems(conv.summary, pendingItems);
    if (!result || !result.summary) return false;
    const target = conversations.find((c) => c.id === conv.id);
    if (!target) return false;
    const coveredNow = historyCountThroughTail(target.items, snapshotTail);
    if (coveredNow == null) return false;
    target.summary = {
      ...result.summary, covered: coveredNow, mode: result.mode, updatedAt: Date.now(),
    };
    applySummaryResult(target, result);
    persistSession();
    return true;
  } catch (e) {
    // 摘要失败不影响对话；保留旧摘要，下次达到条件再试
    return false;
  }
}

const summaryScheduler = createSummaryScheduler((convId) => maybeSummarize(convId));

function estimateTurnStaticTokens(questionText) {
  const systemText = systemWithSnap(buildSnapshotCached());
  const toolSchemaText = toolsSchemaText(makeTools());
  const conv = currentConversation();
  return estimateStaticTokens({
    systemText, toolSchemaText, history: conv ? conv.items || [] : [], question: questionText,
  });
}

/** 把较早的轮次压成摘要并从会话条目里删掉，只保留最近 2 轮完整明细。 */
async function compactHistoryWithSummary() {
  const conv = currentConversation();
  if (!conv) return false;
  const groups = splitAgentTurns(conv.items || []);
  if (groups.length <= SUMMARY_KEEP_TAIL_TURNS) return false;
  const drop = groups.length - SUMMARY_KEEP_TAIL_TURNS;
  const toSummarizeItems = groups.slice(0, drop).flat();
  const keptItems = groups.slice(drop).flat();
  if (historyFromItems(toSummarizeItems).length < 2) return false;
  try {
    const result = await summarizeItems(conv.summary, toSummarizeItems);
    if (!result || !result.summary) return false;
    const nextSummary = { ...result.summary, covered: 0, mode: result.mode, updatedAt: Date.now() };
    const candidate = prepareTrimmedConversation(conv, keptItems, {
      fetch: fetchScratch,
      summary: nextSummary,
    });
    applySummaryResult(candidate, result);
    const committed = await commitTrimmedConversation(conv, candidate, toSummarizeItems);
    if (!committed) return false;
    persistSession();
    const notice = archiveResultNotice(committed);
    if (notice) setStorageNotice(notice);
    return true;
  } catch (e) {
    return false;
  }
}

function isStoragePressure(res) {
  return !!res && (res.reason === 'budget' || res.reason === 'quota');
}

/** 空间不足时：先补摘要，再只裁摘要覆盖的旧轮次；摘要失败就不硬裁。 */
async function cleanupStorageToFit() {
  storageState.cleaning = true;
  let res = writeSessionNow();
  storageState.lastResult = res;
  const archiveOverShare = storeMode === 'idb' && storeRepo
    && storeRepo.archiveChars > archiveBudgetChars(storeBudgetChars);
  if (res.ok && !archiveOverShare) {
    storageState.dirty = false;
    setStorageNotice('');
    return true;
  }
  if (!res.ok && !isStoragePressure(res)) {
    storageState.dirty = true;
    setStorageNotice('本地存储写入失败：刷新后可能丢失最新内容，请检查浏览器存储设置。');
    return false;
  }

  if (storeMode === 'idb' && storeRepo) {
    let enforced = null;
    try {
      enforced = await storeRepo.enforceArchiveBudget({
        conversationChars: Number.isFinite(+res.conversationChars)
          ? res.conversationChars
          : conversationPayloadChars(conversations, activeConvId),
        totalBudgetChars: storeBudgetChars,
      });
    } catch (e) {
      storageState.dirty = true;
      setStorageNotice('归档空间整理失败，当前对话原文仍保留；请检查浏览器存储空间。');
      return false;
    }
    res = writeSessionNow();
    storageState.lastResult = res;
    if (res.ok) {
      storageState.dirty = false;
      if (archiveUiHook) archiveUiHook(activeConvId);
      setStorageNotice(enforced && enforced.evictedTurns > 0
        ? '本地归档空间已整理，已清理更早的 ' + enforced.evictedTurns + ' 个归档轮次。'
        : '');
      return true;
    }
    if (!isStoragePressure(res)) {
      storageState.dirty = true;
      setStorageNotice('本地存储写入失败：刷新后可能丢失最新内容，请检查浏览器存储设置。');
      return false;
    }
  }

  setStorageNotice('本地空间不足，正在整理旧对话…');
  const skipped = new Set();
  let summaryFailed = false;
  let pendingArchiveNotice = '';
  let targetSummary = null;
  let targetSummaryResult = null;
  for (let guard = 0; guard < 1000; guard++) {
    targetSummary = null;
    targetSummaryResult = null;
    const candidates = conversations
      .filter((c) => c && c.id !== activeConvId && !skipped.has(c.id))
      .sort((a, b) => (a.updatedAt || 0) - (b.updatedAt || 0));
    if (!candidates.length) break;

    let target = null;
    for (const c of candidates) {
      if (coveredLeadingTurns(c) > 0) { target = c; break; }
    }
    if (!target) {
      for (const c of candidates) {
        if (c.id === activeConvId) break;
        const plan = storageSummaryPlan(c);
        if (!plan) { skipped.add(c.id); continue; }
        if (!plan.toSummarizeItems || !plan.toSummarizeItems.length) { skipped.add(c.id); continue; }
        setStorageNotice('本地空间不足，正在把旧对话整理成摘要…');
        let result = null;
        try { result = await summarizeItems(c.summary, plan.toSummarizeItems); } catch (e) { result = null; }
        if (c.id === activeConvId) break;
        if (!result || !result.summary) {
          summaryFailed = true;
          skipped.add(c.id);
          continue;
        }
        targetSummary = {
          ...result.summary, covered: plan.coveredTarget, mode: result.mode, updatedAt: Date.now(),
        };
        targetSummaryResult = result;
        target = c;
        break;
      }
    }
    if (!target) break;
    if (target.id === activeConvId) { skipped.add(target.id); continue; }
    const turnsBefore = splitAgentTurns(target.items || []);
    const removedItems = turnsBefore.length ? turnsBefore[0] : [];
    const keptItems = turnsBefore.slice(1).flat();
    const textCount = historyFromItems(removedItems).length;
    const coverage = targetSummary || target.summary;
    const covered = Math.max(0, Math.floor(Number(coverage && coverage.covered) || 0));
    if (!textCount || covered < textCount) { skipped.add(target.id); continue; }
    const candidate = prepareTrimmedConversation(target, keptItems, {
      fetch: target.fetch,
      summary: targetSummary || undefined,
      droppedTextCount: textCount,
      touch: false,
    });
    if (targetSummaryResult) applySummaryResult(candidate, targetSummaryResult);
    const committed = await commitTrimmedConversation(target, candidate, removedItems);
    if (!committed) return false;
    const archiveNotice = archiveResultNotice(committed);
    if (archiveNotice) pendingArchiveNotice = archiveNotice;
    res = writeSessionNow();
    storageState.lastResult = res;
    if (res.ok) {
      storageState.dirty = false;
      setStorageNotice(pendingArchiveNotice);
      return true;
    }
    if (!isStoragePressure(res)) {
      storageState.dirty = true;
      setStorageNotice('本地存储写入失败：刷新后可能丢失最新内容，请检查浏览器存储设置。');
      return false;
    }
  }

  if (!summaryFailed) {
    const evicted = [];
    while (conversations.length > 1) {
      const victim = conversations
        .filter((c) => c && c.id !== activeConvId)
        .sort((a, b) => (a.updatedAt || 0) - (b.updatedAt || 0))[0];
      if (!victim) break;
      conversations = conversations.filter((c) => c.id !== victim.id);
      storeRemovedIds.add(victim.id);
      storeDirtyIds.delete(victim.id);
      await removeConversationArchive(victim.id);
      evicted.push(victim.title || '新对话');
      res = writeSessionNow();
      storageState.lastResult = res;
      if (res.ok) {
        storageState.dirty = false;
        setStorageNotice('本地空间不足，已移除最早的对话：' + evicted.join('、') + '。');
        return true;
      }
      if (!isStoragePressure(res)) break;
    }
  }

  storageState.dirty = true;
  setStorageNotice('本地存储写入失败：刷新后可能丢失最新内容，请删除旧对话或清理抓取暂存后重试。');
  return false;
}

function ensureStorageFits() {
  if (storageState.cleaningPromise) return storageState.cleaningPromise;
  storageState.cleaning = true;
  storageState.cleaningPromise = cleanupStorageToFit()
    .catch(() => {
      storageState.dirty = true;
      setStorageNotice('本地空间整理失败，请删除旧对话或清理抓取暂存后重试。');
      return false;
    })
    .finally(() => {
      storageState.cleaningPromise = null;
      storageState.cleaning = false;
    });
  return storageState.cleaningPromise;
}

/** 发送前总账闸门：静态总量 + 工具预留超触发线（默认 1M 窗口的 75% = 750K token）先摘要压缩；压不动退回优先级裁剪；超硬线才拦截。 */
async function ensureTurnFitsBudget(questionText, onCompacting) {
  const calibration = calibrationForModel(activeModelName());
  const tokenEstimate = () => applyCalibration(estimateTurnStaticTokens(questionText), calibration);
  const messagesFit = () => withinBaseMessageBudget((currentConversation() || {}).items || [], questionText);
  for (let round = 0; round < SUMMARY_MAX_ROUNDS; round++) {
    const tokens = tokenEstimate();
    if (decideBudgetAction(tokens) !== 'summarize' && messagesFit()) break;
    if (onCompacting) onCompacting();
    const compacted = await compactHistoryWithSummary();
    if (!compacted) break;
  }
  let tokens = tokenEstimate();
  let archiveFailed = false;
  let archiveNotice = '';
  if (decideBudgetAction(tokens) === 'summarize' || !messagesFit()) {
    if (fetchScratch.length) {
      fetchScratch = [];
      fetchScratchSeq = 0;
      tokens = tokenEstimate();
    }
    const conv = currentConversation();
    while (conv && (decideBudgetAction(tokens) === 'summarize' || !messagesFit())) {
      const groups = splitAgentTurns(conv.items || []);
      if (groups.length <= 1) break;
      const removedItems = groups[0] || [];
      const keptItems = groups.slice(1).flat();
      const droppedTextCount = Math.max(0, historyFromItems(conv.items).length - historyFromItems(keptItems).length);
      const candidate = prepareTrimmedConversation(conv, keptItems, {
        fetch: fetchScratch,
        droppedTextCount,
      });
      const committed = await commitTrimmedConversation(conv, candidate, removedItems);
      if (!committed) {
        archiveFailed = true;
        break;
      }
      const notice = archiveResultNotice(committed);
      if (notice) archiveNotice = notice;
      tokens = tokenEstimate();
    }
  }
  if (archiveFailed) return false;
  persistSession();
  if (archiveNotice) setStorageNotice(archiveNotice);
  return decideBudgetAction(tokens) !== 'block' && messagesFit();
}

function storeFetchScratch(data) {
  fetchTouchedThisTurn = true;
  const text = String((data && data.text) || '');
  fetchScratchSeq += 1;
  const entry = {
    id: fetchScratchSeq,
    url: String((data && data.url) || ''),
    final_url: String((data && data.final_url) || (data && data.url) || ''),
    text,
  };
  fetchScratch.push(entry);
  while (fetchScratch.length > FETCH_SCRATCH_MAX_ITEMS) fetchScratch.shift();
  persistSession();
  return entry;
}

function findFetchScratch(id) {
  if (id == null) return fetchScratch.length ? fetchScratch[fetchScratch.length - 1] : null;
  const n = Number(id);
  for (let i = 0; i < fetchScratch.length; i++) {
    if (fetchScratch[i].id === n) return fetchScratch[i];
  }
  return null;
}

function fetchPromptBlock(cap) {
  if (!fetchScratch.length || cap <= 0) return '';
  return formatFetchIndex(fetchScratch, Math.min(cap, 800));
}

function readFetchPage(id, offset, maxChars) {
  const item = findFetchScratch(id);
  if (!item) {
    return JSON.stringify({
      ok: false,
      error: '暂存中没有该抓取，请先 fetch_url',
      ids: fetchScratch.map((e) => e.id),
    });
  }
  const off = Math.max(0, Number(offset) || 0);
  const n = Math.min(16000, Math.max(500, Number(maxChars) || FETCH_PAGE_CHARS));
  const chunk = item.text.slice(off, off + n);
  const next = off + chunk.length;
  const storedChars = item.text.length;
  const totalChars = Number.isFinite(+item.totalChars) && +item.totalChars > storedChars
    ? Math.floor(+item.totalChars)
    : storedChars;
  const truncated = item.truncated === true || totalChars > storedChars;
  fetchTouchedThisTurn = true;
  const payload = {
    ok: true,
    id: item.id,
    url: item.url,
    final_url: item.final_url,
    offset: off,
    text: chunk,
    chars: chunk.length,
    next_offset: next,
    total_chars: totalChars,
    done: next >= storedChars,
  };
  if (truncated) {
    payload.stored_chars = storedChars;
    payload.truncated = true;
    payload.note = '本地只保留前 ' + storedChars + ' 字预览；完整正文请重新 fetch_url';
  }
  return JSON.stringify(payload);
}

function currentPage() {
  if (typeof window.paePage === 'function') return window.paePage() || 'home';
  return 'workload-analysis';
}

function currentPageCtx() {
  try {
    if (typeof window !== 'undefined' && typeof window.paePageCtx === 'function') return window.paePageCtx();
  } catch (e) { /* 页面上下文暂未上报时只按页面名回答 */ }
  return null;
}

function querySource(id) {
  const bus = window.PA && window.PA.query;
  if (bus && typeof bus.get === 'function') {
    const api = bus.get(id);
    if (api) return api;
  }
  return null;
}

function hostStatApi() {
  const w = typeof window !== 'undefined' ? window : globalThis;
  return w && w.PA && w.PA.hostApi;
}

function queryApi() {
  const api = querySource('profiling');
  if (api) return api;
  const frame = document.getElementById('frame-workload');
  try {
    const w = frame && frame.contentWindow;
    const q = w && w.PA && (w.PA.profiling || w.PA.query);
    if (q && typeof q.get_overview === 'function') return q;
  } catch (e) { /* not ready */ }
  return null;
}

function memoryApi() {
  if (typeof window.paeEnsureKv === 'function') window.paeEnsureKv();
  const api = querySource('memory');
  if (api) return api;
  const frame = document.getElementById('frame-kv');
  try {
    const w = frame && frame.contentWindow;
    if (w && w.PA && w.PA.memory) return w.PA.memory;
  } catch (e) { /* not ready */ }
  return null;
}

function waitMemory(ms) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    const tick = () => {
      const api = memoryApi();
      if (api) return resolve(api);
      if (Date.now() - t0 > (ms || 10000)) return resolve(null);
      setTimeout(tick, 200);
    };
    tick();
  });
}

function waitServicelog(ms) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    const tick = () => {
      const api = querySource('servicelog');
      if (api && typeof api.get_context === 'function') return resolve(api);
      if (Date.now() - t0 > (ms || 5000)) return resolve(null);
      setTimeout(tick, 200);
    };
    tick();
  });
}

function servicelogMounted() {
  const api = querySource('servicelog');
  if (!api || typeof api.get_context !== 'function') return false;
  try {
    const ctx = api.get_context();
    return !!(ctx && ctx.ready);
  } catch (e) {
    return false;
  }
}

function schedulerApi() {
  if (typeof window.paeEnsureScheduler === 'function') window.paeEnsureScheduler();
  const api = querySource('scheduler');
  if (api) return api;
  const frame = document.getElementById('frame-scheduler');
  try {
    const w = frame && frame.contentWindow;
    if (w && w.PA && w.PA.scheduler) return w.PA.scheduler;
  } catch (e) { /* not ready */ }
  return null;
}

function waitScheduler(ms) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    const tick = () => {
      const api = schedulerApi();
      if (api) return resolve(api);
      if (Date.now() - t0 > (ms || 15000)) return resolve(null);
      setTimeout(tick, 200);
    };
    tick();
  });
}

function hostApi() {
  if (typeof window.paeEnsureHost === 'function') window.paeEnsureHost();
  const api = querySource('hostcpu');
  if (api) return api;
  const frame = document.getElementById('frame-host');
  try {
    const w = frame && frame.contentWindow;
    if (w && w.PA && w.PA.hostcpu) return w.PA.hostcpu;
  } catch (e) { /* not ready */ }
  return null;
}

function waitHost(ms) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    const tick = () => {
      const api = hostApi();
      if (api) return resolve(api);
      if (Date.now() - t0 > (ms || 15000)) return resolve(null);
      setTimeout(tick, 200);
    };
    tick();
  });
}

function groupGuard() {
  const g = window.PA && window.PA.group;
  if (g && typeof g.requireError === 'function') return g.requireError();
  if (!g || typeof g.activeId !== 'function' || !g.activeId()) {
    return { error: '请先新建并选择数据组' };
  }
  return null;
}

function groupSnap() {
  const g = window.PA && window.PA.group;
  if (g && typeof g.snapshotMeta === 'function') return g.snapshotMeta();
  return {
    group_id: null, group_name: null, ready: false,
    members: {}, missing: ['profiling', 'log', 'plot', 'stats'],
  };
}

function j(fn, args, toolName, viewOptions) {
  const miss = groupGuard();
  if (miss) return JSON.stringify(miss);
  const api = queryApi();
  if (!api) return JSON.stringify({ error: '当前数据组未挂载 Profiling' });
  try {
    const raw = fn.call(api, normalizeCardArgs(args));
    const shaped = toolName ? slimToolResult(toolName, raw, viewOptions) : raw;
    return guardToolText(JSON.stringify(shaped));
  } catch (err) {
    return JSON.stringify({ error: String(err && err.message ? err.message : err) });
  }
}

function slimMod(m) {
  if (!m || m.error) return m;
  return {
    scope: m.scope, card: m.card || null, cardKey: m.cardKey || null, chunkK: m.chunkK, total: m.total,
    items: (m.items || []).slice(0, 8).map((x) => ({
      key: x.key, label: x.label, dur: x.dur, pct: x.pct, n: x.n,
    })),
  };
}

function slimHot(h) {
  if (!h || h.error) return h;
  return {
    scope: h.scope, card: h.card || null, cardKey: h.cardKey || null,
    nGroups: h.nGroups, totalDur: h.totalDur,
    ops: (h.ops || []).map((o) => ({
      name: o.name, shapes: o.shapes, count: o.count, dur: o.durTotal,
    })),
  };
}

function slimOv(ov) {
  if (!ov || ov.error) return ov;
  const ranges = ov.ranges;
  return {
    name: ov.name, form: ov.form, confidence: ov.confidence, model: ov.model,
    layers: ov.layers, stages: ov.stages, chunks: ov.chunks,
    defaultCard: ov.defaultCard || null,
    cardN: Array.isArray(ov.cards) ? ov.cards.length : 0,
    cards: (ov.cards || []).slice(0, 12).map((c) => ({
      key: c.key, label: c.label, pp: c.pp, tp: c.tp, ep: c.ep,
      representative: !!c.representative, commOnly: !!c.commOnly, loaded: !!c.loaded,
    })),
    currentScope: ov.currentScope, selection: ov.selection,
    warnings: (ov.warnings || []).slice(0, 4),
    rangeN: Array.isArray(ranges) ? ranges.length : 0,
    phases: ov.phases || null,
  };
}

function buildSnapshot() {
  const meta = groupSnap();
  if (!meta.group_id) {
    return {
      ready: false,
      error: '请先新建并选择数据组',
      group_id: null,
      group_name: null,
      members: {},
      missing: meta.missing || ['profiling', 'log', 'plot', 'stats'],
    };
  }
  const snap = {
    ready: true,
    group_id: meta.group_id,
    group_name: meta.group_name,
    members: meta.members || {},
    missing: meta.missing || [],
    precision: meta.precision || null,
  };
  const api = queryApi();
  if (api && meta.members && meta.members.profiling) {
    const ov = slimOv(api.get_overview({}));
    snap.overview = ov;
    if (typeof api.get_phase_timings === 'function') {
      const ph = api.get_phase_timings({});
      if (ph && !ph.error) {
        snap.devicePhases = {
          nPrefill: ph.nPrefill, nDecode: ph.nDecode,
          prefillMean: ph.prefill && ph.prefill.mean,
          decodeMean: ph.decode && ph.decode.mean,
          mixedPrefillMayIncludeDecode: !!ph.mixedPrefillMayIncludeDecode,
          note: ph.note
        };
      }
    }
    snap.modules = slimMod(api.get_module_breakdown({}));
    snap.hotOps = slimHot(api.get_hot_ops({ topN: SNAP_HOT }));
    snap.hotOpsFile = slimHot(api.get_hot_ops({ topN: SNAP_HOT, scope: 'file' }));
    const nChunk = ov && ov.chunks ? +ov.chunks : 0;
    if (nChunk > 1) {
      const lim = Math.min(nChunk, 6);
      snap.chunkModules = [];
      for (let k = 1; k <= lim; k++) snap.chunkModules.push(slimMod(api.get_module_breakdown({ chunkK: k })));
      if (nChunk > lim) snap.chunkModulesOmitted = nChunk - lim;
    }
  }
  return snap;
}

const SNAPSHOT_TTL_MS = 5 * 60 * 1000;
let snapshotCache = { key: '', snap: null, at: 0 };

/** 便宜的指纹：数据组信息 + 概要里的模型/卡/选中范围/已加载卡。数据变了指纹才变。 */
function snapshotSignature() {
  const meta = groupSnap();
  let ovSig = null;
  const api = queryApi();
  try {
    if (meta.group_id && api && meta.members && meta.members.profiling) {
      const o = api.get_overview({});
      if (o && !o.error) {
        ovSig = {
          name: o.name || null,
          model: o.model || null,
          layers: o.layers || 0,
          stages: o.stages || 0,
          chunks: o.chunks || 0,
          defaultCard: o.defaultCard ? o.defaultCard.key : null,
          currentScope: o.currentScope || '',
          selection: o.selection || null,
          cards: (o.cards || []).map((c) => c.key + ':' + (c.loaded ? 1 : 0) + ':' + (c.commOnly ? 1 : 0)).join(','),
          ranges: Array.isArray(o.ranges) ? o.ranges.length : 0,
          phases: o.phases ? [o.phases.nPrefill, o.phases.nDecode] : null,
        };
      } else {
        ovSig = o && o.error ? String(o.error) : null;
      }
    }
  } catch (e) {
    ovSig = null;
  }
  return JSON.stringify({
    group_id: meta.group_id || null,
    members: meta.members || null,
    precision: meta.precision || null,
    ov: ovSig,
  });
}

function buildSnapshotCached() {
  const key = snapshotSignature();
  const now = Date.now();
  if (snapshotCache.snap && snapshotCache.key === key && now - snapshotCache.at < SNAPSHOT_TTL_MS) {
    return snapshotCache.snap;
  }
  const snap = buildSnapshot();
  snapshotCache = { key, snap, at: now };
  return snap;
}

function catalogEntry(id) {
  const key = String(id || '').trim();
  return catalog.find((c) => c.id === key) || null;
}

function findSkill(id) {
  const key = String(id || '').trim();
  return mergeSkillEntry(catalogEntry(key), activeSkills[key] || null) || null;
}

async function fetchSkillBody(id) {
  try {
    const r = await fetch(paeUrl('/skills/' + encodeURIComponent(id) + '/SKILL.md'));
    const text = await r.text();
    if (r.ok && text) return text;
  } catch (e) { /* 走 catalog 兜底 */ }
  return '';
}

async function activateSkill(skillId) {
  const id = String(skillId || '').trim();
  if (!id) return JSON.stringify({ error: '缺少 id' });
  let found = findSkill(id);
  function finishLocal(body) {
    if (!found && !body) return JSON.stringify({ error: '未找到 Skill: ' + id });
    const skill = mergeSkillEntry(found || { id }, activeSkills[id] || null) || { id };
    skill.id = id;
    if (body) skill.body = body;
    activeSkills[id] = skill;
    skillCache[id] = { ...skill };
    persistSession();
    return JSON.stringify({
      ok: true, id, name: skill.name || id, handler: skill.handler,
      tools: skill.tools || [], status: skill.status,
      body: String(skill.body || '').slice(0, SKILL_BODY_CAP),
    });
  }
  if (!catalogEntry(id)) {
    await loadCatalog();
    found = findSkill(id);
  }
  const body = await fetchSkillBody(id);
  if (body) return finishLocal(body);
  return finishLocal();
}

function refillSkillTools() {
  refillActiveSkills(catalog, activeSkills, skillCache);
}

/** 切对话或刷新后按保存的 skill id 恢复：本页已拉过正文就用缓存，否则重新拉；catalog 未加载时先留正文，加载后补齐 tools。 */
async function restoreSkill(skillId) {
  const id = String(skillId || '').trim();
  if (!id) return;
  const found = findSkill(id);
  const cached = skillCache[id];
  if (cached && cached.body) {
    activeSkills[id] = mergeSkillEntry(found, cached) || { ...cached, id };
    activeSkills[id].id = id;
    skillCache[id] = { ...activeSkills[id] };
    return;
  }
  if (found) {
    activeSkills[id] = mergeSkillEntry(found, activeSkills[id] || null) || { ...found, id };
    activeSkills[id].id = id;
  }
  const body = await fetchSkillBody(id);
  if (!found && !body) return;
  const skill = mergeSkillEntry(findSkill(id), activeSkills[id] || null) || { id };
  if (body) skill.body = body;
  activeSkills[id] = skill;
  if (skill.body) skillCache[id] = { ...skill };
}

function detectSkill(args) {
  const id = String((args && (args.skill_id || args.id)) || '').trim();
  const found = findSkill(id);
  if (!found) return JSON.stringify({ error: '未找到 Skill: ' + id });
  const page = currentPage();
  return JSON.stringify({
    ok: true,
    skill_id: id,
    handler: found.handler,
    hint: found.hint || '',
    message: found.description || '',
    ...skillPageStatus(found, page, !!activeSkills[id]),
  });
}

function skillDeclares(toolName) {
  return Object.keys(activeSkills).some((id) => {
    const names = activeSkills[id] && activeSkills[id].tools;
    return Array.isArray(names) && names.indexOf(toolName) >= 0;
  });
}

function safeSkillFileUrl(id, rel) {
  const sid = String(id || '').trim();
  const p = String(rel || '').trim().replace(/^\/+/, '');
  if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]*$/.test(sid)) return null;
  if (!activeSkills[sid]) return null;
  if (!p.startsWith('references/') || p.includes('..') || p.includes('\\')) return null;
  if (!/^[a-zA-Z0-9._/-]+$/.test(p)) return null;
  return paeUrl('/skills/' + encodeURIComponent(sid) + '/' + p.split('/').map(encodeURIComponent).join('/'));
}

async function readSkillFile(id, path) {
  const url = safeSkillFileUrl(id, path);
  if (!url) return JSON.stringify({ error: '只能读取已激活 Skill 下的 references/ 文件' });
  try {
    const r = await fetch(url);
    const text = await r.text();
    if (!r.ok) return JSON.stringify({ error: '未找到 ' + path });
    return JSON.stringify({ ok: true, id, path, body: String(text || '').slice(0, SKILL_BODY_CAP) });
  } catch (e) {
    return JSON.stringify({ error: String(e && e.message ? e.message : e) });
  }
}

function catalogDiscovery() {
  if (!catalog.length) return '（尚未加载）';
  return catalog.map((c) => '- ' + c.id + '：' + (c.name || c.id) + '。' + (c.description || '')).join('\n');
}

function systemWithSnap(snap) {
  const caps = contextCaps();
  let extra = '';
  const page = currentPage();
  extra += '\n当前页面：' + page + '（' + pageTitle(page) + '）。';
  extra += '\n问「现在在什么界面」只认当前页面和 skill_detect 返回的 current_page；历史里保留的其他页面 Skill 不算当前页，其页面型工具也不会在当前页启用。';
  if (servicelogMounted()) extra += '当前组已挂服务化日志，get_servicelog_context 已启用，不必 activate_skill。';
  if (page === 'kv-calculator') extra += '用户正在看显存计算。先 activate_skill("kv-calculator")，再用 estimate_memory 取数字；不要手编 GiB。';
  if (page === 'vllm-scheduler') extra += '用户正在看调度仿真。先 activate_skill("vllm-scheduler")，按 precision.pdMode 读 pd_mixed.md 或 pd_disagg.md，再用 simulate_scheduler 取 TTFT/TPOT；不要手编时延。hybrid 时可再激活 profiling-query。';
  if (page === 'host-analysis') extra += '用户正在看 Host 线程分析。先 activate_skill("host-analysis")，再用 get_host_context 取数字；尚未在本地打开 trace 则请用户在本页选择文件，不要编造时长。';
  if (page === 'workload-analysis') extra += '用户正在看负载分析。需要查询工具时先 activate_skill("profiling-query")。问慢卡或瓶颈时再读 references/triage.md。多卡对比、通信或各卡差异要传 card，不要只用默认卡的工具结果。状态卡 model 有值时再 activate_skill("community-daily")，用该模型 id 和 category=performance 调用 search_community_prs。items 是「性能」栏，relatedFeatures 是可能影响耗时的特性合入，categoryName 仍与模型页一致。';
  if (page === 'vllm-model-visualize') extra += modelStructureHints(modelPageCtxFor(page, currentPageCtx()));
  if (page === 'home') extra += '用户在工作台。先创建数据组，再在组内挂载数据源；可介绍负载/显存/调度/Host/模型结构等页面能力，或请用户打开对应页。工作台访客数字与意见收集不在助手能力范围内。';
  if (page === 'community-daily') extra += '用户正在看社区日报。问最近 PR 时先 activate_skill("community-daily")，用页面上的模型名或特性名调用 search_community_prs。功能、性能、修复、其他与模型页词条一致，用 category，不要把性能当特性。Issue 数量和支持标记以页面快照为准，不要编。问某个特性怎么和本次 Profiling 或显存配合时，先 activate_skill("usage-guide")，本地数字仍走 profiling-query 或 kv-calculator。';
  if (page === 'guide') extra += '用户正在看使用说明和案例。先 activate_skill("usage-guide")，按每一节的使用说明和案例讲场景、页面内容和怎么提问；操作顺序以说明页为准。说明页上的调度和 Host 数字是测试数据示例，不要当成用户当前测量。';
  extra += '\n\n## Skill 目录（Discovery：仅名称与描述）\n' + catalogDiscovery();
  extra += '\n匹配任务后 activate_skill(id)；解析只在浏览器本地完成。';
  const ids = Object.keys(activeSkills);
  if (ids.length) {
    extra += '\n已激活 Skill：' + ids.join(', ') + '（正文由 activate_skill 的工具结果保存在会话历史中；页面型工具仍按当前页过滤）。';
  }
  const snapJson = snapshotBriefJson(snap, { cap: SNAPSHOT_BRIEF_CAP, version: snapshotCache.key || undefined });
  return SYSTEM + extra
    + currentSummaryBlock()
    + '\n\n## 当前快照状态卡（只给范围，不含具体耗时；具体数字请先 activate_skill("profiling-query") 再用查询工具取）\n```json\n' + snapJson + '\n```'
    + fetchPromptBlock(caps.fetch);
}

async function ensureQueryCards(api, rawArgs) {
  if (!api || typeof api.ensureRank !== 'function' || !rawArgs) return;
  const args = normalizeCardArgs(rawArgs);
  const specs = [];
  if (args.card) specs.push(args.card);
  if (args.a) specs.push(args.a);
  if (args.b) specs.push(args.b);
  if (Array.isArray(args.cards)) args.cards.forEach((c) => { if (c) specs.push(c); });
  for (let i = 0; i < specs.length; i++) {
    try { await api.ensureRank(specs[i]); } catch (e) { /* 查询结果里带回错误 */ }
  }
}

function makeTools() {
  const q = () => queryApi();
  const enabled = (name) => () => skillDeclares(name) && toolAllowedOnPage(name, currentPage());
  const cardArg = z.string().optional().nullable().describe('卡：label、rank 号或 key。不传则用默认卡');
  const local = [
    tool({
      name: 'get_overview',
      description: '当前数据集概览（模型、层/阶段/chunk、阶段耗时和最多 16 张卡；更多卡用 list_cards）。需要状态卡未给出的明细时调用。',
      parameters: z.object({}),
      execute: async () => j(q().get_overview, {}, 'get_overview'),
      isEnabled: enabled('get_overview'),
    }),
    tool({
      name: 'get_module_breakdown',
      description: '模块耗时拆分。默认返回前 12 个模块；传入 chunkK 查看指定 chunk，传 card 查看指定卡。',
      parameters: z.object({
        chunkK: z.number().int().positive().optional().nullable(),
        card: cardArg,
      }),
      execute: async ({ chunkK, card }) => {
        const api = q();
        await ensureQueryCards(api, { card });
        return j(api.get_module_breakdown, { chunkK, card }, 'get_module_breakdown');
      },
      isEnabled: enabled('get_module_breakdown'),
    }),
    tool({
      name: 'get_hot_ops',
      description: '耗时最高的算子。默认返回 Top 10（topN 最大 50）；默认看当前范围，整体看这张卡传 scope=file，其他卡传 card。',
      parameters: z.object({
        topN: z.number().int().min(1).max(50).optional().nullable(),
        scope: z.enum(['current', 'file']).optional().nullable(),
        card: cardArg,
      }),
      execute: async ({ topN, scope, card }) => {
        const api = q();
        await ensureQueryCards(api, { card });
        return j(api.get_hot_ops, { topN: topN || 10, scope: scope || 'current', card }, 'get_hot_ops');
      },
      isEnabled: enabled('get_hot_ops'),
    }),
    tool({
      name: 'search_ops',
      description: '按算子 Name 或 Input Shapes 子串搜索。默认返回 Top 10（topN 最大 50）；传 card 搜索指定卡，通信核可搜 hcom 或 Hccl。',
      parameters: z.object({
        q: z.string(),
        topN: z.number().int().min(1).max(50).optional().nullable(),
        scope: z.enum(['current', 'file']).optional().nullable(),
        card: cardArg,
      }),
      execute: async ({ q: needle, topN, scope, card }) => {
        const api = q();
        await ensureQueryCards(api, { card });
        return j(api.search_ops, { q: needle, topN: topN || 10, scope: scope || 'current', card }, 'search_ops');
      },
      isEnabled: enabled('search_ops'),
    }),
    tool({
      name: 'compare_chunks',
      description: '比较两个 chunk 的模块耗时差。默认比较默认卡的 chunk 1 与 2。传 card 比较指定卡。',
      parameters: z.object({
        a: z.number().int().positive().optional().nullable(),
        b: z.number().int().positive().optional().nullable(),
        card: cardArg,
      }),
      execute: async ({ a, b, card }) => {
        const api = q();
        await ensureQueryCards(api, { card });
        return j(api.compare_chunks, { a: a || 1, b: b || 2, card });
      },
      isEnabled: enabled('compare_chunks'),
    }),
    tool({
      name: 'list_cards',
      description: '列出本次 Profiling 的卡：label、pp/tp/ep、是否代表卡、算子明细是否已解析。',
      parameters: z.object({}),
      execute: async () => j(q().list_cards, {}, 'list_cards'),
      isEnabled: enabled('list_cards'),
    }),
    tool({
      name: 'get_comm',
      description: '某张卡上的集合通信核（hcom / Hccl / allReduce / allGather / alltoall / reduceScatter）。传 card 指定卡，不传则用默认卡。MoE dispatch/combine 不在这里，用 get_hot_ops。',
      parameters: z.object({
        card: cardArg,
        topN: z.number().int().min(1).max(50).optional().nullable(),
      }),
      execute: async ({ card, topN }) => {
        const api = q();
        await ensureQueryCards(api, { card });
        return j(api.get_comm, { card, topN: topN || 10 }, 'get_comm');
      },
      isEnabled: enabled('get_comm'),
    }),
    tool({
      name: 'compare_cards',
      description: '对比多张卡的总耗时、通信耗时和热算子。每张卡带 pp、totalUs、commUs，默认每卡 3 个热算子（topN 最多 5）。传 a/b 或 cards。都不传时对比最多 8 张已导入的卡。',
      parameters: z.object({
        a: z.string().optional().nullable().describe('第一张卡'),
        b: z.string().optional().nullable().describe('第二张卡'),
        cards: z.array(z.string()).max(8).optional().nullable(),
        topN: z.number().int().min(1).max(20).optional().nullable(),
      }),
      execute: async (rawArgs) => {
        const args = normalizeCardArgs(rawArgs);
        const api = q();
        const specs = [];
        if (args.a) specs.push(args.a);
        if (args.b) specs.push(args.b);
        if (Array.isArray(args.cards)) args.cards.forEach((c) => { if (c) specs.push(c); });
        if (!specs.length && api && typeof api.list_cards === 'function') {
          const listed = api.list_cards({});
          (listed.cards || []).forEach((c) => {
            if (c && !c.err && specs.length < 8) specs.push(c.key);
          });
        }
        if (api && typeof api.ensureRank === 'function') {
          for (let i = 0; i < specs.length; i++) {
            try { await api.ensureRank(specs[i]); } catch (e) { /* 结果里带回错误 */ }
          }
                }
        const requestedTop = Math.min(5, Math.max(1, Math.floor(+args.topN || 3)));
        const payload = { topN: requestedTop };
        if (args.a || args.b) {
          payload.a = args.a;
          payload.b = args.b;
        } else if (specs.length) payload.cards = specs;
        if (!api || typeof api.compare_cards !== 'function') {
          return JSON.stringify({ error: '当前数据组未挂载 Profiling' });
        }
        return j(api.compare_cards, payload, 'compare_cards', { topLimit: requestedTop });
      },
      isEnabled: enabled('compare_cards'),
    }),
    tool({
      name: 'compare_card_chunks',
      description: '按模型 chunk 跨卡比快慢：每段谁慢、slowN/dragUs、以及 kind（hostGap=Host/PyTorch 空隙、compute=设备核、wait=快卡在通信里等）。结果自动精简长列表（前 16 张卡、前 6 段差异、前 8 段明细）。问快慢卡优先用这个。cause=hostGap 时不要用整段 api_statistic launch 合计来否定 HostBound。',
      parameters: z.object({
        cards: z.array(z.string()).max(32).optional().nullable(),
        phase: z.enum(['prefill', 'decode']).optional().nullable().describe('只统计该相位的 chunk'),
      }),
      execute: async (args) => {
        const api = q();
        const specs = [];
        if (Array.isArray(args.cards)) args.cards.forEach((c) => { if (c) specs.push(c); });
        if (!specs.length && api && typeof api.list_cards === 'function') {
          const listed = api.list_cards({});
          (listed.cards || []).forEach((c) => {
            if (c && !c.err && specs.length < 32) specs.push(c.key);
          });
        }
        if (api && typeof api.ensureRank === 'function') {
          for (let i = 0; i < specs.length; i++) {
            try { await api.ensureRank(specs[i]); } catch (e) { /* 结果里带回错误 */ }
          }
                }
        if (!api || typeof api.compare_card_chunks !== 'function') {
          return JSON.stringify({ error: '当前数据组未挂载 Profiling' });
        }
        const payload = {};
        if (specs.length) payload.cards = specs;
        if (args.phase) payload.phase = args.phase;
        return j(api.compare_card_chunks, payload, 'compare_card_chunks');
      },
      isEnabled: enabled('compare_card_chunks'),
    }),
    tool({
      name: 'get_op_instances',
      description: '某算子在各卡上的每一次调用：完整名字、shape、绝对 startUs 和 durUs。时间是 CSV 的 Start Time，不按各卡 minStart 归零。传 q，可选 cards、t0、t1。默认每卡 10 条，最多 30 条。',
      parameters: z.object({
        q: z.string().describe('算子名子串'),
        cards: z.array(z.string()).max(8).optional().nullable(),
        t0: z.number().optional().nullable().describe('绝对开始时间下界，微秒'),
        t1: z.number().optional().nullable().describe('绝对开始时间上界，微秒'),
        limit: z.number().int().min(1).max(30).optional().nullable(),
      }),
      execute: async (args) => {
        const api = q();
        const specs = [];
        if (Array.isArray(args.cards)) args.cards.forEach((c) => { if (c) specs.push(c); });
        if (!specs.length && api && typeof api.list_cards === 'function') {
          const listed = api.list_cards({});
          (listed.cards || []).forEach((c) => {
            if (c && !c.err && specs.length < 8) specs.push(c.key);
          });
        }
        if (api && typeof api.ensureRank === 'function') {
          for (let i = 0; i < specs.length; i++) {
            try { await api.ensureRank(specs[i]); } catch (e) { /* 结果里带回错误 */ }
          }
                }
        if (!api || typeof api.get_op_instances !== 'function') {
          return JSON.stringify({ error: '当前数据组未挂载 Profiling' });
        }
        return j(api.get_op_instances, {
          q: args.q, cards: specs.length ? specs : undefined, t0: args.t0, t1: args.t1, limit: args.limit || 10,
        });
      },
      isEnabled: enabled('get_op_instances'),
    }),
    tool({
      name: 'align_op',
      description: '按调用位置对比同名算子：各卡按开始时间排序后的第 i 次是同一位置，即使开始时间不同。传 q，可选 cards、index（从 1 开始，只看这一次）、offset。多出来的次数在 unmatchedN。',
      parameters: z.object({
        q: z.string().describe('算子名子串'),
        cards: z.array(z.string()).max(8).optional().nullable(),
        index: z.number().int().min(1).optional().nullable().describe('第几次调用，从 1 开始'),
        offset: z.number().int().min(0).optional().nullable().describe('从第几次之后开始列，0 表示从第 1 次'),
      }),
      execute: async (args) => {
        const api = q();
        const specs = [];
        if (Array.isArray(args.cards)) args.cards.forEach((c) => { if (c) specs.push(c); });
        if (!specs.length && api && typeof api.list_cards === 'function') {
          const listed = api.list_cards({});
          (listed.cards || []).forEach((c) => {
            if (c && !c.err && specs.length < 8) specs.push(c.key);
          });
        }
        if (api && typeof api.ensureRank === 'function') {
          for (let i = 0; i < specs.length; i++) {
            try { await api.ensureRank(specs[i]); } catch (e) { /* 结果里带回错误 */ }
          }
                }
        if (!api || typeof api.align_op !== 'function') {
          return JSON.stringify({ error: '当前数据组未挂载 Profiling' });
        }
        return j(api.align_op, {
          q: args.q, cards: specs.length ? specs : undefined, index: args.index, offset: args.offset,
        });
      },
      isEnabled: enabled('align_op'),
    }),
    tool({
      name: 'get_host_apis',
      description: '某张卡 Host 侧 api_statistic.csv 里耗时最高的接口。传 card 指定卡，可选 level（acl / node / communication）和 topN。文件在挂载 Profiling 时留存，查询时解析。已经挂过的目录需要重新挂载一次。数字不是设备算子耗时。',
      parameters: z.object({
        card: cardArg,
        level: z.string().optional().nullable().describe('acl、node 或 communication'),
        topN: z.number().int().min(1).max(50).optional().nullable(),
      }),
      execute: async ({ card, level, topN }) => {
        const api = hostStatApi();
        if (!api || typeof api.get_host_apis !== 'function') {
          return JSON.stringify({ error: 'Host API 还没就绪' });
        }
        if (typeof api.ensure === 'function') {
          try {
            const loaded = await api.ensure(card || '');
            if (loaded && loaded.error) return JSON.stringify(loaded);
          } catch (e) {
            return JSON.stringify({ error: String(e && e.message ? e.message : e) });
          }
        }
        return guardToolText(JSON.stringify(api.get_host_apis({ card, level, topN: topN || 20 })));
      },
      isEnabled: enabled('get_host_apis'),
    }),
    tool({
      name: 'search_host_apis',
      description: '在某张卡的 api_statistic.csv 里按 API 名搜索。传 q，可选 card、level、topN。',
      parameters: z.object({
        q: z.string().describe('API 名子串'),
        card: cardArg,
        level: z.string().optional().nullable(),
        topN: z.number().int().min(1).max(50).optional().nullable(),
      }),
      execute: async ({ q, card, level, topN }) => {
        const api = hostStatApi();
        if (!api || typeof api.search_host_apis !== 'function') {
          return JSON.stringify({ error: 'Host API 还没就绪' });
        }
        if (typeof api.ensure === 'function') {
          try {
            const loaded = await api.ensure(card || '');
            if (loaded && loaded.error) return JSON.stringify(loaded);
          } catch (e) {
            return JSON.stringify({ error: String(e && e.message ? e.message : e) });
          }
        }
        return guardToolText(JSON.stringify(api.search_host_apis({ q, card, level, topN: topN || 20 })));
      },
      isEnabled: enabled('search_host_apis'),
    }),
    tool({
      name: 'compare_host_apis',
      description: '对比多张卡的 Host 接口。传 q 时比较这个 API；不传 q 时比较各卡 Host 接口总耗时和前 5 个。传 cards，或不传则最多 8 张卡。',
      parameters: z.object({
        q: z.string().optional().nullable().describe('API 名子串'),
        cards: z.array(z.string()).max(8).optional().nullable(),
        level: z.string().optional().nullable(),
        topN: z.number().int().min(1).max(20).optional().nullable(),
      }),
      execute: async (args) => {
        const api = hostStatApi();
        const specs = [];
        if (Array.isArray(args.cards)) args.cards.forEach((c) => { if (c) specs.push(c); });
        if (!specs.length) {
          const listed = q().list_cards ? q().list_cards({}) : null;
          (listed && listed.cards || []).forEach((c) => {
            if (c && !c.err && specs.length < 8) specs.push(c.key);
          });
        }
        if (api && typeof api.ensure === 'function') {
          for (let i = 0; i < specs.length; i++) {
            try {
              const loaded = await api.ensure(specs[i]);
              if (loaded && loaded.error && specs.length === 1) return JSON.stringify(loaded);
            } catch (e) {
              if (specs.length === 1) return JSON.stringify({ error: String(e && e.message ? e.message : e) });
            }
          }
        }
        if (!api || typeof api.compare_host_apis !== 'function') {
          return JSON.stringify({ error: 'Host API 还没就绪' });
        }
        return guardToolText(JSON.stringify(api.compare_host_apis({
          q: args.q, cards: specs.length ? specs : undefined, level: args.level, topN: args.topN || 5,
        })));
      },
      isEnabled: enabled('compare_host_apis'),
    }),
  ];
  const meta = [
    tool({
      name: 'list_skills',
      description: 'Discovery：列出 Skill 的 id、名称与描述。需要全文时用 activate_skill。',
      parameters: z.object({}),
      execute: async () => JSON.stringify({
        items: catalog.map((c) => ({
          id: c.id, name: c.name, description: c.description, status: c.status,
        })),
        active: Object.keys(activeSkills),
      }),
    }),
    tool({
      name: 'activate_skill',
      description: 'Activation：按 id 读取 SKILL.md，并启用该 Skill 声明的 tools。',
      parameters: z.object({ id: z.string().describe('Skill 目录名，如 kv-calculator 或 profiling-query') }),
      execute: async ({ id }) => activateSkill(id),
    }),
    tool({
      name: 'read_skill_file',
      description: 'Execution：读取已激活 Skill 的 references/ 补充材料。',
      parameters: z.object({
        id: z.string().describe('已激活的 Skill id'),
        path: z.string().describe('相对路径，必须以 references/ 开头'),
      }),
      execute: async ({ id, path }) => readSkillFile(id, path),
      isEnabled: () => Object.keys(activeSkills).length > 0,
    }),
  ];
  const mem = [
    tool({
      name: 'get_servicelog_context',
      description: '读取当前数据组服务化日志映射后的 KV 预填参数（模型/DP/TP/PP/EP、mml/mns、KV 锚点）。不打开显存页。无日志时 ready=false。',
      parameters: z.object({}),
      execute: async () => {
        const miss = groupGuard();
        if (miss) return JSON.stringify(miss);
        const api = await waitServicelog();
        if (!api || typeof api.get_context !== 'function') {
          return JSON.stringify({ ready: false, params: null });
        }
        try { return JSON.stringify(api.get_context()); }
        catch (e) {
          return JSON.stringify({ ready: false, params: null, error: String(e && e.message ? e.message : e) });
        }
      },
      isEnabled: () => servicelogMounted(),
    }),
    tool({
      name: 'get_memory_context',
      description: '读取显存页当前状态：已选模型、设备、卡数、TP、长度，以及 profiling / servicelog 预填。不算 GiB。',
      parameters: z.object({}),
      execute: async () => {
        const api = await waitMemory();
        if (!api) return JSON.stringify({ error: '显存页未加载' });
        return JSON.stringify(api.get_context());
      },
      isEnabled: enabled('get_memory_context'),
    }),
    tool({
      name: 'estimate_memory',
      description: '用页面同一套本地公式估算每 rank 可用 KV 与预算链（GiB）。可覆盖 TP / DP / EP / PP / PP 层数分配 / 卡数 / 长度 / 量化。失败则返回 error，不要编造数字。',
      parameters: z.object({
        tp: z.number().int().positive().optional().nullable(),
        dp: z.number().int().positive().optional().nullable(),
        ep: z.number().int().nonnegative().optional().nullable(),
        pp: z.number().int().positive().optional().nullable(),
        pipeline_parallel_size: z.number().int().positive().optional().nullable(),
        pp_layer_partition: z.union([z.string(), z.array(z.number().int().positive())]).optional().nullable(),
        kv_cache_dtype: z.enum(['auto', 'bf16', 'int8', 'fp8', 'fp8_e4m3']).optional().nullable(),
        kv_cache_dtype_skip_layers: z.array(z.number().int().nonnegative()).optional().nullable(),
        aclgraph_count: z.number().int().nonnegative().optional().nullable(),
        npu_graph_gb: z.number().nonnegative().optional().nullable(),
        pp_buffer_mib: z.number().nonnegative().optional().nullable(),
        mc2_buffer_mib: z.number().nonnegative().optional().nullable(),
        activation_workspace_gb: z.number().nonnegative().optional().nullable(),
        draft_workspace_gb: z.number().nonnegative().optional().nullable(),
        indexer_kv_dtype: z.enum(['auto', 'bf16', 'int8', 'fp8', 'mxfp4']).optional().nullable(),
        kv_cache_memory_gb: z.number().nonnegative().optional().nullable(),
        attention_backend: z.enum(['auto', 'FLASHMLA_MEGA_ATTN_DSV41']).optional().nullable(),
        enforce_eager: z.boolean().optional().nullable(),
        async_scheduling: z.boolean().optional().nullable(),
        async_scheduling_depth: z.number().int().min(2).optional().nullable(),
        max_num_batched_tokens: z.number().int().positive().optional().nullable(),
        num_npus: z.number().int().positive().optional().nullable(),
        input_len: z.number().int().positive().optional().nullable(),
        output_len: z.number().int().min(0).optional().nullable(),
        quantization: z.enum(['bf16', 'w8a8', 'w4a8', 'fp8']).optional().nullable(),
        device_type: z.string().optional().nullable(),
        gpu_memory_utilization: z.number().min(0.1).max(0.99).optional().nullable(),
        max_model_len: z.number().int().positive().optional().nullable(),
        num_speculative_tokens: z.number().int().min(0).optional().nullable(),
      }),
      execute: async (args) => {
        const api = await waitMemory();
        if (!api) return JSON.stringify({ error: '显存页未加载' });
        const o = Object.fromEntries(Object.entries(args).filter(([, value]) => value != null));
        return JSON.stringify(api.estimate(o));
      },
      isEnabled: enabled('estimate_memory'),
    }),
  ];
  const sched = [
    tool({
      name: 'get_scheduler_context',
      description: '读取调度仿真页当前状态：数据集、pdMode、precision、服务化参数、最近一次仿真指标。不算新的 what-if。',
      parameters: z.object({}),
      execute: async () => {
        const miss = groupGuard();
        if (miss) return JSON.stringify(miss);
        const api = await waitScheduler();
        if (!api) return JSON.stringify({ error: '调度仿真页未加载' });
        return JSON.stringify(api.get_context());
      },
      isEnabled: enabled('get_scheduler_context'),
    }),
    tool({
      name: 'simulate_scheduler',
      description: '用页面同一套本地引擎做调度 what-if。可覆盖 mnbt / mns / KV / 到达模式。返回含 precision。失败则返回 error，不要编造 TTFT/TPOT。',
      parameters: z.object({
        mnbt: z.number().int().positive().optional().nullable(),
        max_num_batched_tokens: z.number().int().positive().optional().nullable(),
        mns: z.number().int().positive().optional().nullable(),
        max_num_seqs: z.number().int().positive().optional().nullable(),
        max_model_len: z.number().int().positive().optional().nullable(),
        kvTokens: z.number().int().positive().optional().nullable(),
        mode: z.enum(['closed', 'open', 'rate']).optional().nullable(),
        rate: z.number().positive().optional().nullable(),
        clientC: z.number().int().positive().optional().nullable(),
        max_concurrency: z.number().int().positive().optional().nullable(),
        policy: z.enum(['fcfs', 'srf']).optional().nullable(),
      }),
      execute: async (args) => {
        const miss = groupGuard();
        if (miss) return JSON.stringify(miss);
        const api = await waitScheduler();
        if (!api) return JSON.stringify({ error: '调度仿真页未加载' });
        const o = {};
        ['mnbt', 'max_num_batched_tokens', 'mns', 'max_num_seqs', 'max_model_len',
          'kvTokens', 'mode', 'rate', 'clientC', 'max_concurrency', 'policy'].forEach((k) => {
          if (args[k] != null) o[k] = args[k];
        });
        return JSON.stringify(api.simulate(o));
      },
      isEnabled: enabled('simulate_scheduler'),
    }),
  ];
  const host = [
    tool({
      name: 'get_host_context',
      description: '读取 Host 分析页当前解析结果：文件、format、summary、已选线程与 Top 列表。时长单位微秒。尚未在本地打开 trace 时 ready=false。',
      parameters: z.object({}),
      execute: async () => {
        const api = await waitHost();
        if (!api) return JSON.stringify({ error: 'Host分析页未加载' });
      return guardToolText(JSON.stringify(api.get_context()));
      },
      isEnabled: enabled('get_host_context'),
    }),
  ];
  const link = [
    tool({
      name: 'skill_detect',
      description: '读取 Skill 入口，并返回权威 current_page 与当前页实际启用的 enabled_tools；判断当前界面以 current_page 为准。',
      parameters: z.object({ skill_id: z.string().describe('如 kv-calculator') }),
      execute: async ({ skill_id }) => detectSkill({ skill_id }),
      isEnabled: () => skillDeclares('skill_detect'),
    }),
  ];
  const web = [
    tool({
      name: 'fetch_url',
      description: '通过平台后端拉取公网 HTTPS 页面/文档。全文写入 session 暂存（提示里只列目录，正文用 read_fetch 按需读取）；返回含 id 与短 preview。需已 activate_skill("web-fetch")。',
      parameters: z.object({
        url: z.string().describe('https URL'),
        max_chars: z.number().int().min(500).max(16000).optional().nullable(),
      }),
      execute: async ({ url, max_chars }) => {
        try {
          const body = { url: String(url || '').trim() };
          if (max_chars != null) body.max_chars = max_chars;
          else body.max_chars = 16000;
          const r = await fetch(paeUrl('/api/v1/web-fetch'), {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              'X-PAE-Session': sid(),
            },
            body: JSON.stringify(body),
          });
          const raw = await r.text();
          let data;
          try {
            data = JSON.parse(raw);
          } catch (e) {
            return JSON.stringify({ ok: false, error: '响应不是 JSON', status: r.status });
          }
          if (!r.ok && data && typeof data === 'object') {
            return JSON.stringify({
              ok: false,
              error: data.detail || data.error || ('HTTP ' + r.status),
              url: body.url,
            });
          }
          if (!data || !data.ok) return JSON.stringify(data);
          const entry = storeFetchScratch(data);
          const previewCap = Math.min(2000, contextCaps().fetch);
          const preview = entry.text.slice(0, previewCap);
          return JSON.stringify({
            ok: true,
            id: entry.id,
            url: entry.url,
            final_url: entry.final_url,
            truncated: !!data.truncated,
            total_chars: entry.text.length,
            preview,
            preview_chars: preview.length,
            has_more: entry.text.length > preview.length,
            note: '全文已写入 session 暂存；需要正文或跨轮继续读时用 read_fetch(id, offset) 分页。',
          });
        } catch (e) {
          return JSON.stringify({
            ok: false,
            error: String(e && e.message ? e.message : e),
          });
        }
      },
      isEnabled: enabled('fetch_url'),
    }),
    tool({
      name: 'read_fetch',
      description: '分页读取 session 暂存的抓取正文。省略 id 则读最近一篇；用 offset / next_offset 翻页。',
      parameters: z.object({
        id: z.number().int().positive().optional().nullable(),
        offset: z.number().int().min(0).optional().nullable(),
        max_chars: z.number().int().min(500).max(16000).optional().nullable(),
      }),
      execute: async ({ id, offset, max_chars }) => readFetchPage(id, offset, max_chars),
      isEnabled: enabled('read_fetch'),
    }),
  ];
  const community = [
    tool({
      name: 'search_community_prs',
      description: '按模型或特性读取社区日报最近的 PR。没指定时间时不要传 days，接口默认近 30 天；用户说了天数再传 days，最长 30。model 用 Profiling 的 overview.model。feature 只用特性目录里的名称，如 MTP、量化。功能、性能、修复、其他是模型页分类，用 category（performance / feature / bugfix / other）。category=performance 时，items 是性能栏，relatedFeatures 是同期命中特性、页面未标成性能的 PR。每条结果的 categoryName 与页面词条一致，features 是命中的特性。编号、标题和链接只引用返回结果。',
      parameters: z.object({
        model: z.string().optional().nullable(),
        feature: z.string().optional().nullable(),
        category: z.enum(['bugfix', 'feature', 'performance', 'other']).optional().nullable(),
        days: z.number().int().min(1).max(30).optional().nullable(),
        limit: z.number().int().min(1).max(20).optional().nullable(),
      }),
      execute: async ({ model, feature, category, days, limit }) => {
        const q = new URLSearchParams();
        if (model) q.set('model', String(model));
        if (feature) q.set('feature', String(feature));
        if (category) q.set('category', String(category));
        if (days != null) q.set('days', String(days));
        if (limit != null) q.set('limit', String(limit));
        try {
          const r = await fetch(paeUrl('/api/v1/community-daily/prs?' + q.toString()), { cache: 'no-store' });
          const raw = await r.text();
          try {
            const data = JSON.parse(raw);
            if (!r.ok && data && typeof data === 'object' && !data.error) data.error = 'HTTP ' + r.status;
        return guardToolText(JSON.stringify(data));
          } catch (e) {
            return JSON.stringify({ error: '响应不是 JSON', status: r.status });
          }
        } catch (e) {
          return JSON.stringify({ error: String(e && e.message ? e.message : e) });
        }
      },
      isEnabled: enabled('search_community_prs'),
    }),
  ];
  return local.concat(meta, mem, sched, host, link, web, community);
}

function apiBase() {
  return paeUrl('/api/v1/profiling-openai');
}

function eventStream(stream) {
  return stream && typeof stream.toStream === 'function' ? stream.toStream() : stream;
}

/** 浏览器已有 ReadableStream 异步迭代时直接用它。
 *  getReader 再包一层异步生成器时，每个事件都要等上一轮界面排版结束才读下一块。 */
async function* eventsOf(stream) {
  const rs = eventStream(stream);
  if (!rs || typeof rs.getReader !== 'function') return;
  const reader = rs.getReader();
  try {
    for (;;) {
      const step = await reader.read();
      if (step.done) return;
      yield step.value;
    }
  } finally {
    try { reader.releaseLock(); } catch (e) { /* 流已结束时锁已释放 */ }
  }
}

function makeAgent() {
  const client = new OpenAI({
    apiKey: 'browser',
    baseURL: apiBase(),
    dangerouslyAllowBrowser: true,
    defaultHeaders: { 'X-PAE-Session': sid() },
  });
  return new Agent({
    name: 'ProfilingAnalyst',
    instructions: systemWithSnap(buildSnapshotCached()),
    model: new OpenAIChatCompletionsModel(client, 'profiling'),
    tools: makeTools(),
    modelSettings: { preserveRawUsage: true },
  });
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

async function loadCatalog() {
  try {
    const r = await fetch(paeUrl('/skills/catalog.json'));
    const d = await r.json();
    if (!r.ok || !d.items) return;
    catalog = d.items;
  } catch (e) { /* catalog optional */ }
}

function ensureChatInputStyle() {
  if (document.getElementById('pae-chat-input-style')) return;
  const st = document.createElement('style');
  st.id = 'pae-chat-input-style';
  st.textContent = [
    '#chatMount .pae-chat-form textarea:placeholder-shown {',
    '  color:var(--placeholder)!important;-webkit-text-fill-color:var(--placeholder)!important;',
    '}',
    '#chatMount .pae-chat-form textarea:not(:placeholder-shown) {',
    '  color:var(--input-fg)!important;-webkit-text-fill-color:var(--input-fg)!important;',
    '}',
    '#chatMount .pae-chat-form textarea::placeholder,',
    '#chatMount .pae-chat-form textarea::-webkit-input-placeholder {',
    '  color:var(--placeholder)!important;opacity:1!important;-webkit-text-fill-color:var(--placeholder)!important;',
    '}',
    '.chat-head .pae-head-actions{display:flex;align-items:center;gap:4px;flex:none;}',
    '.chat-head .pae-head-btn{',
    '  flex:none;width:30px;height:30px;padding:0;display:inline-flex;align-items:center;justify-content:center;',
    '  border-radius:9px;border:1px solid transparent;background:transparent;color:var(--fg2);cursor:pointer;',
    '}',
    '.chat-head .pae-head-btn:hover{background:var(--bg2);color:var(--fg);border-color:var(--bd);}',
    '.chat-head .pae-head-btn:disabled{opacity:.45;cursor:not-allowed;}',
    '.chat-head .pae-head-btn svg{width:16px;height:16px;display:block;}',
    '#chatMount .pae-chat-history{display:none;flex:1;min-height:0;flex-direction:column;}',
    '#chatMount .pae-chat.hist-open .pae-chat-history{display:flex;}',
    '#chatMount .pae-chat.hist-open .pae-chat-hint,',
    '#chatMount .pae-chat.hist-open .pae-chat-storage,',
    '#chatMount .pae-chat.hist-open .pae-archive-bar,',
    '#chatMount .pae-chat.hist-open .pae-archive-box,',
    '#chatMount .pae-chat.hist-open .pae-chat-log,',
    '#chatMount .pae-chat.hist-open .pae-chat-form{display:none;}',
    '#chatMount .pae-chat-storage{display:none;margin:0 12px 8px;padding:7px 10px;border:1px solid rgba(217,119,6,.38);border-radius:8px;',
    '  background:rgba(217,119,6,.08);color:var(--fg2);font-size:12px;line-height:1.45;flex:none;}',
    '#chatMount .pae-chat-storage.on{display:block;}',
    '#chatMount .pae-archive-bar{display:none;align-items:center;justify-content:space-between;gap:8px;margin:8px 12px 0;padding:6px 10px;flex:none;',
    '  border:1px dashed var(--bd);border-radius:8px;background:var(--bg1);color:var(--fg2);font-size:11.5px;line-height:1.4;}',
    '#chatMount .pae-archive-bar.on{display:flex;}',
    '#chatMount .pae-archive-toggle{flex:none;border:0;background:transparent;color:var(--acc);font-size:11.5px;cursor:pointer;padding:2px 5px;border-radius:6px;}',
    '#chatMount .pae-archive-toggle:hover{background:var(--bg2);}',
    '#chatMount .pae-archive-box{display:none;flex:none;max-height:40%;overflow:auto;margin:6px 12px 0;padding:8px 10px;',
    '  border:1px solid var(--bd);border-radius:8px;background:var(--bg1);}',
    '#chatMount .pae-archive-box.on{display:block;}',
    '#chatMount .pae-archive-note{font-size:11px;color:var(--fg3);margin-bottom:6px;}',
    '#chatMount .pae-archive-box .pae-chat-msg{margin:0 0 8px;opacity:.82;}',
    '#chatMount .pae-archive-box .pae-chat-msg:last-child{margin-bottom:0;}',
    '#chatMount .pae-chat-form{display:flex;flex-direction:column;align-items:stretch;gap:6px;padding:8px 12px 10px;}',
    '#chatMount .pae-chat-input-row{display:flex;gap:8px;align-items:flex-end;min-width:0;}',
    '#chatMount .pae-ctx-row{display:flex;align-items:center;min-height:20px;}',
    '#chatMount .pae-ctx-meter{position:relative;display:inline-flex;align-items:center;gap:5px;padding:2px 6px 2px 2px;border-radius:6px;',
    '  color:var(--fg2);font-size:11px;line-height:1;cursor:default;outline:none;user-select:none;}',
    '#chatMount .pae-ctx-meter:hover,#chatMount .pae-ctx-meter:focus,#chatMount .pae-ctx-meter.open{background:var(--bg2);}',
    '#chatMount .pae-ctx-ring{width:16px;height:16px;display:inline-flex;flex:none;}',
    '#chatMount .pae-ctx-ring svg{width:16px;height:16px;display:block;transform:rotate(-90deg);}',
    '#chatMount .pae-ctx-track{fill:none;stroke:var(--bd);stroke-width:2.2;}',
    '#chatMount .pae-ctx-bar{fill:none;stroke:var(--acc);stroke-width:2.2;stroke-linecap:round;stroke-dasharray:47.12;stroke-dashoffset:47.12;',
    '  transition:stroke-dashoffset .25s ease,stroke .2s ease;}',
    '#chatMount .pae-ctx-meter.warn .pae-ctx-bar{stroke:#d97706;}',
    '#chatMount .pae-ctx-meter.danger .pae-ctx-bar{stroke:#dc2626;}',
    '#chatMount .pae-ctx-pct{font-size:11px;font-variant-numeric:tabular-nums;min-width:22px;}',
    '#chatMount .pae-ctx-meter.fallback .pae-ctx-pct{color:#b45309;}',
    '#chatMount .pae-ctx-meter.warn .pae-ctx-pct{color:#b45309;}',
    '#chatMount .pae-ctx-meter.danger .pae-ctx-pct{color:#dc2626;}',
    '#chatMount .pae-ctx-tip{display:none;position:absolute;left:0;bottom:calc(100% + 7px);z-index:30;min-width:240px;max-width:320px;padding:8px 10px;',
    '  border:1px solid var(--bd);border-radius:8px;background:var(--bg0);color:var(--fg);box-shadow:0 8px 24px rgba(15,23,42,.18);',
    '  font-size:11.5px;line-height:1.55;white-space:pre-line;pointer-events:none;}',
    '#chatMount .pae-ctx-meter:hover .pae-ctx-tip,#chatMount .pae-ctx-meter:focus .pae-ctx-tip,#chatMount .pae-ctx-meter.open .pae-ctx-tip{display:block;}',
    '#chatMount .pae-hist-bar{padding:10px 12px 0;flex:none;}',
    '#chatMount .pae-hist-back{background:transparent;border:0;color:var(--fg2);font-size:13px;cursor:pointer;padding:4px 6px;border-radius:8px;}',
    '#chatMount .pae-hist-back:hover{background:var(--bg2);color:var(--fg);}',
    '#chatMount .pae-hist-head{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;padding:8px 12px;}',
    '#chatMount .pae-hist-meta{font-size:12px;color:var(--fg3);}',
    '#chatMount .pae-hist-search{flex:1;min-width:140px;height:32px;padding:0 10px;border-radius:10px;font-size:12.5px;',
    '  background:var(--bg0);color:var(--input-fg);border:1px solid var(--bd);outline:none;}',
    '#chatMount .pae-hist-search:focus{border-color:var(--acc);}',
    '#chatMount .pae-hist-list{flex:1;min-height:0;overflow:auto;padding:0 8px 12px;}',
    '#chatMount .pae-hist-item{display:flex;width:100%;align-items:center;justify-content:space-between;gap:10px;',
    '  padding:10px;border-bottom:1px solid var(--bd);background:transparent;text-align:left;cursor:pointer;border-radius:8px;}',
    '#chatMount .pae-hist-item:hover,#chatMount .pae-hist-item.active{background:var(--bg2);}',
    '#chatMount .pae-hist-main{flex:1;min-width:0;display:flex;flex-direction:column;gap:2px;}',
    '#chatMount .pae-hist-title{font-size:13px;font-weight:600;color:var(--fg);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}',
    '#chatMount .pae-hist-sub{font-size:11.5px;color:var(--fg3);}',
    '#chatMount .pae-hist-time{flex:none;font-size:11.5px;color:var(--fg3);white-space:nowrap;}',
    '#chatMount .pae-hist-del{flex:none;width:26px;height:26px;padding:0;display:inline-flex;align-items:center;justify-content:center;',
    '  border-radius:7px;border:0;background:transparent;color:var(--fg3);cursor:pointer;}',
    '#chatMount .pae-hist-del:hover{background:rgba(220,38,38,.1);color:#dc2626;}',
    '#chatMount .pae-hist-del svg{width:15px;height:15px;display:block;}',
    '#chatMount .pae-hist-empty{padding:18px 10px;font-size:12.5px;color:var(--fg3);text-align:center;}',
  ].join('\n');
  document.head.appendChild(st);
}

function mount() {
  if (typeof document === 'undefined') return;
  if (document.documentElement.classList.contains('pae-embed')) return;
  const host = document.getElementById('chatMount');
  if (!host || host.getAttribute('data-pae-chat')) return;
  ensureChatInputStyle();
  host.setAttribute('data-pae-chat', '1');

  const wrap = el('div', 'pae-chat');
  const hint = el('div', 'pae-chat-hint', '可问负载分析、显存或调度。聚合结果会发给外网模型分析。');
  const storageNote = el('div', 'pae-chat-storage');
  const archiveBar = el('div', 'pae-archive-bar');
  const archiveText = el('span', 'pae-archive-text', '');
  const archiveToggle = el('button', 'pae-archive-toggle', '查看原文');
  archiveToggle.type = 'button';
  archiveBar.appendChild(archiveText);
  archiveBar.appendChild(archiveToggle);
  const archiveBox = el('div', 'pae-archive-box');
  const log = el('div', 'pae-chat-log');
  const form = el('div', 'pae-chat-form');
  const box = document.createElement('textarea');
  box.placeholder = '例如：当前 chunk 最耗时的 10 个算子？';
  box.disabled = true;
  const newBtn = el('button', 'pae-head-btn pae-head-new');
  newBtn.type = 'button';
  newBtn.title = '新对话';
  newBtn.setAttribute('aria-label', '新对话');
  newBtn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>';
  const histBtn = el('button', 'pae-head-btn pae-head-hist');
  histBtn.type = 'button';
  histBtn.title = '历史记录';
  histBtn.setAttribute('aria-label', '历史记录');
  histBtn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/><path d="M12 7v5l3 2"/></svg>';
  const chatHead = document.querySelector('#chat .chat-head');
  if (chatHead && !chatHead.querySelector('.pae-head-actions')) {
    const actions = el('div', 'pae-head-actions');
    actions.appendChild(newBtn);
    actions.appendChild(histBtn);
    const hideBtn = chatHead.querySelector('#btnChatHide');
    if (hideBtn) actions.appendChild(hideBtn);
    chatHead.appendChild(actions);
  }
  const histPanel = el('div', 'pae-chat-history');
  const histBar = el('div', 'pae-hist-bar');
  const histBack = el('button', 'pae-hist-back', '← 返回');
  histBack.type = 'button';
  histBar.appendChild(histBack);
  const histHead = el('div', 'pae-hist-head');
  const histMeta = el('div', 'pae-hist-meta');
  const histSearch = document.createElement('input');
  histSearch.type = 'search';
  histSearch.className = 'pae-hist-search';
  histSearch.placeholder = '搜索会话标题...';
  histHead.appendChild(histMeta);
  histHead.appendChild(histSearch);
  const histList = el('div', 'pae-hist-list');
  histPanel.appendChild(histBar);
  histPanel.appendChild(histHead);
  histPanel.appendChild(histList);
  const send = el('button', 'primary', '发送');
  send.type = 'button';
  send.disabled = true;
  const ctxMeter = el('div', 'pae-ctx-meter');
  ctxMeter.tabIndex = 0;
  ctxMeter.setAttribute('role', 'button');
  ctxMeter.setAttribute('aria-label', '上下文用量');
  ctxMeter.innerHTML = '<span class="pae-ctx-ring"><svg viewBox="0 0 20 20" aria-hidden="true">'
    + '<circle class="pae-ctx-track" cx="10" cy="10" r="7.5"></circle>'
    + '<circle class="pae-ctx-bar" cx="10" cy="10" r="7.5"></circle></svg></span>'
    + '<span class="pae-ctx-pct">0%</span>'
    + '<span class="pae-ctx-tip">上下文: 0.0%</span>';
  const ctxBar = ctxMeter.querySelector('.pae-ctx-bar');
  const ctxPct = ctxMeter.querySelector('.pae-ctx-pct');
  const ctxTip = ctxMeter.querySelector('.pae-ctx-tip');
  const ctxRow = el('div', 'pae-ctx-row');
  ctxRow.appendChild(ctxMeter);
  const inputRow = el('div', 'pae-chat-input-row');
  inputRow.appendChild(box);
  inputRow.appendChild(send);
  form.appendChild(ctxRow);
  form.appendChild(inputRow);
  wrap.appendChild(hint);
  wrap.appendChild(storageNote);
  wrap.appendChild(archiveBar);
  wrap.appendChild(archiveBox);
  wrap.appendChild(log);
  wrap.appendChild(form);
  wrap.appendChild(histPanel);
  host.appendChild(wrap);

  let ready = false;
  let busy = false;
  let configured = null;

  function riskAcked() {
    if (typeof window.paeAgentRiskAcked === 'function') {
      try { return !!window.paeAgentRiskAcked(); } catch (e) { /* fall through */ }
    }
    try { return localStorage.getItem('paeAgentRiskAck') === '1'; } catch (e) { return false; }
  }

  function add(cls, text) {
    const m = el('div', 'pae-chat-msg ' + cls, text);
    log.appendChild(m);
    log.scrollTop = log.scrollHeight;
    return m;
  }

  function renderStorageNote() {
    storageNote.textContent = storageNotice;
    storageNote.classList.toggle('on', !!storageNotice);
  }

  function formatTokenCount(value) {
    return Math.max(0, Math.round(Number(value) || 0)).toLocaleString('en-US');
  }

  function renderContextMeter() {
    const conv = currentConversation();
    const usage = conv && conv.usage ? conv.usage : null;
    const budget = getContextBudget();
    const view = contextMeterView(usage, {
      windowTokens: budget.windowTokens,
      triggerTokens: budget.summaryTriggerTokens,
      hardTokens: budget.hardInputTokens,
    });
    ctxPct.textContent = view.displayPercent;
    ctxBar.style.strokeDashoffset = String(47.12 * (1 - Math.min(100, view.pct) / 100));
    ctxMeter.classList.toggle('warn', view.level === 'warn');
    ctxMeter.classList.toggle('danger', view.level === 'danger');
    ctxMeter.classList.toggle('fallback', !!(conv && conv.summary && conv.summary.mode === 'extractive'));
    const model = usage && usage.model ? usage.model : activeModelName();
    const calibration = calibrationForModel(model);
    const calText = calibration
      ? '×' + calibration.ratio.toFixed(2) + '（最近 ' + calibration.samples + ' 次）'
      : '尚未校准';
    const windowText = formatTokenCount(view.windowTokens);
    const lines = [];
    if (!usage || !view.tokens) {
      lines.push('上下文: 0.0%（0 / ' + windowText + ' tokens）');
      lines.push('发送一条消息后显示真实用量');
    } else if (usage.source === 'actual') {
      lines.push('上下文: ' + view.oneDecimal + '%（' + formatTokenCount(view.tokens) + ' / ' + windowText + ' tokens）');
      lines.push('最近请求：输入 ' + formatTokenCount(usage.lastInputTokens) + ' · 输出 ' + formatTokenCount(usage.lastOutputTokens) + ' · 缓存命中 ' + formatTokenCount(usage.cachedTokens));
      lines.push('本轮 ' + formatTokenCount(usage.requests) + ' 次模型请求：累计输入 ' + formatTokenCount(usage.runInputTokens) + ' · 输出 ' + formatTokenCount(usage.runOutputTokens));
      lines.push('发送前估算 ' + formatTokenCount(usage.estimatedInputTokens) + ' · 校准 ' + calText);
    } else {
      lines.push('上下文: ' + view.oneDecimal + '%（估算 ' + formatTokenCount(view.tokens) + ' / ' + windowText + ' tokens）');
      lines.push('模型未返回真实 usage，当前显示校准后的估算值');
      lines.push('发送前估算 ' + formatTokenCount(usage.estimatedInputTokens) + ' · 校准 ' + calText);
    }
    lines.push('模型 ' + model + ' · 摘要触发线 ' + formatTokenCount(view.triggerTokens) + ' · 硬上限 ' + formatTokenCount(view.hardTokens));
    if (conv) lines.push(...summaryStatusLines(conv.summary, conv.summaryIssue));
    ctxTip.textContent = lines.join('\n');
    ctxMeter.setAttribute('aria-label', lines[0]);
  }

  ctxMeter.addEventListener('click', () => ctxMeter.classList.toggle('open'));
  ctxMeter.addEventListener('blur', () => ctxMeter.classList.remove('open'));
  ctxMeter.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      ctxMeter.classList.toggle('open');
    }
  });

  function renderHistory() {
    const md = window.PA && window.PA.md;
    for (const m of chatHistory) {
      const node = add(m.role === 'user' ? 'user' : 'md', m.content);
      if (m.role !== 'user' && md && md.render) node.innerHTML = md.render(m.content);
    }
  }

  let archiveState = { convId: '', items: null, expanded: false, seq: 0 };

  function renderArchivePanel() {
    const msgs = historyFromItems(archiveState.items || []);
    if (!msgs.length) {
      archiveBar.classList.remove('on');
      archiveBox.classList.remove('on');
      return;
    }
    archiveBar.classList.add('on');
    archiveText.textContent = '更早 ' + msgs.length + ' 条消息已归档（只读，不发送给模型）';
    archiveToggle.textContent = archiveState.expanded ? '收起' : '查看原文';
    archiveToggle.setAttribute('aria-expanded', archiveState.expanded ? 'true' : 'false');
    archiveBox.innerHTML = '';
    archiveBox.classList.toggle('on', archiveState.expanded);
    if (!archiveState.expanded) return;
    archiveBox.appendChild(el('div', 'pae-archive-note', '以下为已归档的原文，只读，不进入模型上下文。'));
    const md = window.PA && window.PA.md;
    for (const m of msgs) {
      const node = el('div', 'pae-chat-msg ' + (m.role === 'user' ? 'user' : 'md'), m.content);
      if (m.role !== 'user' && md && md.render) node.innerHTML = md.render(m.content);
      archiveBox.appendChild(node);
    }
  }

  async function refreshArchivePanel(reload) {
    const convId = activeConvId;
    if (!convId) {
      archiveBar.classList.remove('on');
      archiveBox.classList.remove('on');
      return;
    }
    if (archiveState.convId !== convId) {
      archiveState = { convId, items: null, expanded: false, seq: archiveState.seq + 1 };
      archiveBar.classList.remove('on');
      archiveBox.classList.remove('on');
    } else if (reload) {
      archiveState.items = null;
    }
    if (archiveState.items !== null) {
      renderArchivePanel();
      return;
    }
    const seq = archiveState.seq;
    let items = [];
    try { items = storeRepo ? await storeRepo.loadArchive(convId) : []; } catch (e) { items = []; }
    if (seq !== archiveState.seq || activeConvId !== convId) return;
    archiveState.items = Array.isArray(items) ? items : [];
    renderArchivePanel();
  }

  archiveToggle.onclick = () => {
    archiveState.expanded = !archiveState.expanded;
    renderArchivePanel();
  };

  function renderHistoryList() {
    const sorted = conversations.slice().sort((a, b) => b.updatedAt - a.updatedAt);
    const total = sorted.reduce((n, c) => n + (c.history || []).length, 0);
    histMeta.textContent = '共 ' + sorted.length + ' 个会话 · ' + total + ' 条消息';
    const q = String(histSearch.value || '').trim().toLowerCase();
    const shown = q ? sorted.filter((c) => (c.title || '').toLowerCase().includes(q)) : sorted;
    histList.innerHTML = '';
    if (!shown.length) {
      histList.appendChild(el('div', 'pae-hist-empty', q ? '没有匹配的会话' : '没有历史对话'));
      return;
    }
    const now = Date.now();
    for (const c of shown) {
      const item = el('div', 'pae-hist-item' + (c.id === activeConvId ? ' active' : ''));
      item.title = c.title || '新对话';
      const main = el('span', 'pae-hist-main');
      main.appendChild(el('span', 'pae-hist-title', c.title || '新对话'));
      main.appendChild(el('span', 'pae-hist-sub', (c.history || []).length + ' 条消息 · ' + String(c.id).slice(0, 8)));
      item.appendChild(main);
      item.appendChild(el('span', 'pae-hist-time', relativeTime(c.updatedAt, now)));
      const delBtn = el('button', 'pae-hist-del');
      delBtn.type = 'button';
      delBtn.title = '删除对话';
      delBtn.setAttribute('aria-label', '删除对话');
      delBtn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M6 6l1 14h10l1-14"/><path d="M10 11v6M14 11v6"/></svg>';
      delBtn.onclick = (e) => { if (e && e.stopPropagation) e.stopPropagation(); deleteConversation(c.id); };
      item.appendChild(delBtn);
      item.onclick = () => {
        showHistory(false);
        switchConversation(c.id);
      };
      histList.appendChild(item);
    }
  }

  storageUiHook = () => {
    renderStorageNote();
    if (wrap.classList.contains('hist-open')) renderHistoryList();
  };
  renderStorageNote();
  contextUiHook = renderContextMeter;
  archiveUiHook = (convId) => {
    if (!convId || convId === activeConvId) void refreshArchivePanel(true);
  };
  renderContextMeter();

  function deleteConversation(id) {
    if (busy) return;
    const target = conversations.find((c) => c.id === id);
    if (!target) return;
    if (!window.confirm('删除对话「' + (target.title || '新对话') + '」？删除后不可恢复。')) return;
    const deletingActive = id === activeConvId;
    conversations = removeConversation({ activeId: activeConvId, conversations }, id).conversations;
    storeRemovedIds.add(id);
    storeDirtyIds.delete(id);
    void removeConversationArchive(id);
    if (!conversations.length) conversations.push(newConversation());
    if (deletingActive) {
      const recent = conversations.slice().sort((a, b) => b.updatedAt - a.updatedAt)[0];
      openConversation(recent);
      log.innerHTML = '';
      renderHistory();
    }
    persistSession();
    if (storageState.dirty) void ensureStorageFits();
    renderHistoryList();
    renderContextMeter();
    void refreshArchivePanel();
  }

  function showHistory(open) {
    const on = !!open;
    wrap.classList.toggle('hist-open', on);
    if (on) {
      histSearch.value = '';
      renderHistoryList();
      histSearch.focus();
    }
  }

  function switchConversation(id) {
    if (!id || id === activeConvId || busy) return;
    persistSession();
    const target = conversations.find((c) => c.id === id);
    if (!target) return;
    openConversation(target);
    log.innerHTML = '';
    renderHistory();
    renderContextMeter();
    void refreshArchivePanel();
    if (storageState.dirty) void ensureStorageFits();
  }

  function newChat() {
    if (busy) return;
    persistSession();
    const conv = newConversation();
    conversations.push(conv);
    openConversation(conv);
    showHistory(false);
    log.innerHTML = '';
    renderContextMeter();
    void refreshArchivePanel();
    persistSession();
    if (storageState.dirty) void ensureStorageFits();
  }

  function syncInput() {
    const ack = riskAcked();
    const on = ack && configured !== false && !busy && storeReady;
    box.disabled = !on;
    send.disabled = !on;
    newBtn.disabled = busy || !storeReady;
    histBtn.disabled = busy || !storeReady;
    if (!ack) {
      hint.textContent = '须知晓外网分析风险后才能使用。提问会把 Profiling 算子名、耗时等聚合结果发给外网大模型。';
    } else if (configured === false) {
      hint.textContent = '未配置 OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL，对话不可用。';
    } else if (!storeReady) {
      hint.textContent = '正在读取本地对话记录…';
    } else if (!ready) {
      hint.textContent = '可问显存计算，或先在工作台创建数据组并挂载 Profiling 再问热算子。聚合结果会发给外网模型。';
    } else {
      hint.textContent = '可询问热算子、模块耗时、chunk 对比，或显存计算。查询在浏览器完成；回答由外网模型生成。';
    }
  }

  async function checkCfg() {
    try {
      const headers = { 'X-PAE-Session': sid() };
      let r = await fetch(paeUrl('/api/v1/profiling-openai/status'), { headers });
      if (r.status === 401) {
        r = await fetch(paeUrl('/api/v1/profiling-openai/status'), { headers: { 'X-PAE-Session': sid() } });
      }
      const d = await r.json();
      if (r.ok) {
        configured = !!d.configured;
        configuredModel = configured ? String(d.model || '').trim() : '';
      } else if (r.status === 401) {
        configured = null;
        configuredModel = '';
        if (riskAcked()) hint.textContent = '会话未就绪，请刷新页面后再试对话。';
        syncInput();
        refreshContextMeter();
        return;
      } else {
        configured = false;
        configuredModel = '';
      }
    } catch (e) {
      configured = false;
      configuredModel = '';
    }
    syncInput();
    refreshContextMeter();
  }

  async function ask() {
    const text = String(box.value || '').trim();
    if (!text || busy || !storeReady || configured === false || !riskAcked()) return;
    box.value = '';
    add('user', text);
    busy = true;
    turnBusy = true;
    syncInput();
    const pending = add('tool', '正在分析…');
    let paintId = 0;
    const cancelPaint = () => {
      if (!paintId) return;
      cancelAnimationFrame(paintId);
      paintId = 0;
    };
    let conv = null;
    let itemsBefore = 0;
    let skillsBefore = [];
    let skillSnapshotTaken = false;
    let committed = false;
    let cleanupAttempted = false;
    try {
      toolTurnGuard.reset();
      fetchTouchedThisTurn = false;
      const fits = await ensureTurnFitsBudget(text, () => {
        pending.className = 'pae-chat-msg tool';
        pending.textContent = '上下文较长，正在压缩成摘要…';
        log.scrollTop = log.scrollHeight;
      });
      if (!fits) {
        pending.className = 'pae-chat-msg err';
        pending.textContent = '当前对话的上下文已超过长度上限，请新开一条对话或删掉部分旧对话后再试。';
        log.scrollTop = log.scrollHeight;
        return;
      }
      pending.textContent = '正在分析…';
      conv = currentConversation();
      if (!conv) throw new Error('当前对话未就绪，请刷新页面后再试。');
      itemsBefore = conv.items.length;
      skillsBefore = Object.keys(activeSkills);
      skillSnapshotTaken = true;
      const estimatedBeforeRun = estimateTurnStaticTokens(text);
      const agent = makeAgent();
      const session = createAgentSession(conv, persistSession);
      const stream = await run(agent, [{ role: 'user', content: text }], { maxTurns: MAX_TURNS, stream: true, session });
      const rs = eventStream(stream);
      const iterable = rs && typeof rs[Symbol.asyncIterator] === 'function' ? rs : eventsOf(stream);
      let acc = '';
      const schedulePaint = () => {
        if (paintId) return;
        paintId = requestAnimationFrame(() => {
          paintId = 0;
          if (!acc) return;
          pending.className = 'pae-chat-msg stream';
          pending.textContent = acc;
          log.scrollTop = log.scrollHeight;
        });
      };
      for await (const ev of iterable) {
        if (ev.type === 'raw_model_stream_event') {
          const data = ev.data;
          if (data && data.type === 'output_text_delta' && data.delta) {
            acc += data.delta;
            schedulePaint();
          } else if (!acc && data && data.type === 'model') {
            const delta = data.event && data.event.choices && data.event.choices[0] && data.event.choices[0].delta;
            if (delta && (delta.reasoning_content || delta.reasoning)) {
              pending.className = 'pae-chat-msg tool';
              pending.textContent = '思考中…';
            }
          }
        } else if (ev.type === 'run_item_stream_event' && ev.name === 'tool_called') {
          cancelPaint();
          const raw = ev.item && ev.item.rawItem;
          const name = (raw && raw.name) || (ev.item && ev.item.name) || '数据';
          log.insertBefore(el('div', 'pae-chat-msg tool', '已查询 ' + name), pending);
          pending.className = 'pae-chat-msg tool';
          pending.textContent = '正在分析…';
          acc = '';
          log.scrollTop = log.scrollHeight;
        }
      }
      cancelPaint();
      await stream.completed;
      if (stream.error) throw stream.error;
      const runUsage = extractRunUsage(stream.rawResponses, stream.state && stream.state.usage);
      recordRunUsage(conv, runUsage, estimatedBeforeRun);
      const out = String(stream.finalOutput || acc || '').trim() || '（没有生成回答）';
      syncChatTurnView();
      committed = true;
      pending.className = 'pae-chat-msg md';
      const md = window.PA && window.PA.md;
      if (md && md.render) pending.innerHTML = md.render(out);
      else pending.textContent = out;
      summaryScheduler.schedule(conv.id);
      await finishChatTurn();
      if (storageState.dirty) {
        cleanupAttempted = true;
        void ensureStorageFits();
      }
    } catch (err) {
      if (!committed && conv && skillSnapshotTaken) {
        if (Array.isArray(conv.items) && conv.items.length > itemsBefore) {
          conv.items = conv.items.slice(0, itemsBefore);
        }
        applyActiveSkillIds(skillsBefore);
        conv.skills = skillsBefore.slice();
        persistSession();
      }
      cancelPaint();
      pending.className = 'pae-chat-msg err';
      pending.textContent = String(err && err.message ? err.message : err);
    } finally {
      busy = false;
      turnBusy = false;
      syncInput();
      log.scrollTop = log.scrollHeight;
      if (storageState.dirty && !cleanupAttempted) void ensureStorageFits();
      if (remoteReloadPending) {
        remoteReloadPending = false;
        void handleRemoteStoreChange();
      }
    }
  }

  send.onclick = () => { ask(); };
  histBtn.onclick = () => { showHistory(true); };
  newBtn.onclick = () => { newChat(); };
  histBack.onclick = () => { showHistory(false); };
  histSearch.addEventListener('input', () => { renderHistoryList(); });
  box.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      ask();
    }
  });

  window.addEventListener('pae-agent-risk', () => { syncInput(); });

  window.PA = window.PA || {};
  window.PA.agent = {
    setReady(on) {
      ready = !!on;
      syncInput();
    },
    setScope(label) {
      const elScope = document.getElementById('chatScope');
      if (elScope) elScope.textContent = label || '';
    },
    syncRisk() {
      syncInput();
    },
  };
  conversationsUiHook = () => {
    log.innerHTML = '';
    renderHistory();
    renderHistoryList();
    renderContextMeter();
    syncInput();
    void refreshArchivePanel(true);
  };
  syncInput();
  renderContextMeter();
  checkCfg();
  loadCatalog().then(refillSkillTools);
  initConversationStore().catch(() => {
    if (!conversations.length) {
      const conv = newConversation();
      conversations = [conv];
      activeConvId = conv.id;
      loadConversationState(conv);
    }
    storeReady = true;
  }).finally(() => {
    if (conversationsUiHook) conversationsUiHook();
  });
}

function start() {
  if (document.documentElement.classList.contains('pae-embed')) return;
  if (document.getElementById('chatMount')) {
    mount();
    return;
  }
  const ob = new MutationObserver(() => {
    if (document.getElementById('chatMount')) {
      ob.disconnect();
      mount();
    }
  });
  ob.observe(document.documentElement, { childList: true, subtree: true });
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
else start();
