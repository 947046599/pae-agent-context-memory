import AGENT_CONFIG from '../agent.config.js';

/** 四块可变内容的字符额度占比（快照 / Skill 正文 / 对话历史 / 抓取暂存）。 */
export const BUDGET_RATIO = { snap: 0.25, skill: 0.10, history: 0.55, fetch: 0.10 };
/** 历史字符达到历史额度此比例时后台生成摘要（不影响发送前总账）。 */
export const SUMMARY_TRIGGER_RATIO = 0.6;

const MIN_WINDOW_TOKENS = 32_000;
const MAX_RATIO = 0.3;
const MAX_WINDOW_RATIO = 0.6;
const MIN_HARD_SHARE = 0.25;
const FALLBACK_CONFIG = {
  contextWindowTokens: 1_000_000,
  outputReserveTokens: 16_000,
  safetyMarginRatio: 0.10,
  toolLoopReserveRatio: 0.10,
  summaryTriggerRatio: 0.60,
  contextBudgetRatio: 0.40,
};

function positiveNumber(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

function boundedRatio(value, fallback, max = MAX_RATIO) {
  const n = Number(value);
  return Number.isFinite(n) && n >= 0 && n <= max ? n : fallback;
}

function normalizeConfig(source, fallback) {
  const raw = source && typeof source === 'object' ? source : {};
  const requestedWindow = Math.floor(positiveNumber(raw.contextWindowTokens, fallback.contextWindowTokens));
  return {
    contextWindowTokens: requestedWindow >= MIN_WINDOW_TOKENS ? requestedWindow : fallback.contextWindowTokens,
    outputReserveTokens: Math.floor(positiveNumber(raw.outputReserveTokens, fallback.outputReserveTokens)),
    safetyMarginRatio: boundedRatio(raw.safetyMarginRatio, fallback.safetyMarginRatio),
    toolLoopReserveRatio: boundedRatio(raw.toolLoopReserveRatio, fallback.toolLoopReserveRatio),
    summaryTriggerRatio: boundedRatio(raw.summaryTriggerRatio, fallback.summaryTriggerRatio, MAX_WINDOW_RATIO),
    contextBudgetRatio: boundedRatio(raw.contextBudgetRatio, fallback.contextBudgetRatio, MAX_WINDOW_RATIO),
  };
}

const FILE_CONFIG = normalizeConfig(AGENT_CONFIG, FALLBACK_CONFIG);
let runtimeOverrides = null;
let activeBudget = null;

/**
 * 按窗口推导全部阈值：硬上限 = 窗口 − 安全余量 − 输出预留 − 工具循环预留；
 * 摘要触发线和四块字符预算按窗口比例缩放，非法配置回落 agent.config.js 的值。
 */
export function resolveContextBudget(overrides) {
  const cfg = normalizeConfig(overrides, FILE_CONFIG);
  const windowTokens = cfg.contextWindowTokens;
  const safetyMarginTokens = Math.floor(windowTokens * cfg.safetyMarginRatio);
  const toolLoopReserveTokens = Math.floor(windowTokens * cfg.toolLoopReserveRatio);
  const hardBeforeOutput = windowTokens - safetyMarginTokens - toolLoopReserveTokens;
  const maxOutputReserve = Math.max(0, hardBeforeOutput - Math.floor(windowTokens * MIN_HARD_SHARE));
  const outputReserveTokens = Math.min(cfg.outputReserveTokens, maxOutputReserve);
  const hardInputTokens = hardBeforeOutput - outputReserveTokens;
  const contextBudgetChars = Math.floor(windowTokens * cfg.contextBudgetRatio);
  const snap = Math.floor(contextBudgetChars * BUDGET_RATIO.snap);
  const skill = Math.floor(contextBudgetChars * BUDGET_RATIO.skill);
  const fetch = Math.floor(contextBudgetChars * BUDGET_RATIO.fetch);
  const history = Math.max(0, contextBudgetChars - snap - skill - fetch);
  // 小窗口时触发线必须落在“硬上限 − 工具预留”之前，否则永远轮不到摘要就已被硬线拦截。
  const maxSummaryTriggerTokens = Math.max(0, hardInputTokens - toolLoopReserveTokens);
  const summaryTriggerTokens = Math.min(Math.floor(windowTokens * cfg.summaryTriggerRatio), maxSummaryTriggerTokens);
  return {
    windowTokens,
    outputReserveTokens,
    safetyMarginRatio: cfg.safetyMarginRatio,
    safetyMarginTokens,
    toolLoopReserveRatio: cfg.toolLoopReserveRatio,
    toolLoopReserveTokens,
    hardInputTokens,
    summaryTriggerRatio: cfg.summaryTriggerRatio,
    summaryTriggerTokens,
    contextBudgetRatio: cfg.contextBudgetRatio,
    contextBudgetChars,
    caps: { snap, skill, history, fetch },
  };
}

/** 应用运行时覆盖（window.PAE_AGENT_CONFIG）；传空恢复 agent.config.js 的配置。 */
export function configureContextBudget(overrides) {
  runtimeOverrides = overrides && typeof overrides === 'object' ? { ...overrides } : null;
  activeBudget = null;
}

export function getContextBudget() {
  if (!activeBudget) activeBudget = resolveContextBudget(runtimeOverrides);
  return activeBudget;
}

export function contextCaps() {
  return getContextBudget().caps;
}

const CJK_RE = /[\u3400-\u9fff\u3040-\u30ff\uf900-\ufaff]/;

/** 粗估 token 数：CJK 每字 1.5、其余每字 0.35，用于预算告警，不替代真实 tokenizer。 */
export function estimateTokens(value) {
  const s = value == null ? '' : String(value);
  if (!s) return 0;
  let total = 0;
  for (const ch of s) total += CJK_RE.test(ch) ? 1.5 : 0.35;
  return Math.ceil(total);
}
