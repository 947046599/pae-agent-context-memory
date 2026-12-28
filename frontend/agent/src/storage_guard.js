import { historyFromItems, splitAgentTurns } from './agent_history.js';

/** sessionStorage 降级模式的对话存档字符预算：沿用约 5MB 存储的安全值。 */
export const STORAGE_TOTAL_CHARS = 1_500_000;
/** IndexedDB 主存模式的默认字符上限（约 24MB），实际按浏览器配额再收紧。 */
export const IDB_STORAGE_TOTAL_CHARS = 12_000_000;
/** 抓取全文只在当前页面内存里保留；写入本地时只存前 2000 字预览。 */
export const FETCH_PERSIST_PREVIEW_CHARS = 2000;

/** 按浏览器给本源的存储配额推导 IndexedDB 对话预算：最多用配额 1/20（按 2 字节/字符留余量），限制在 [1.5M, 12M] 字符。 */
export function indexedDbBudgetChars(quotaBytes) {
  const quota = Number(quotaBytes);
  if (!Number.isFinite(quota) || quota <= 0) return IDB_STORAGE_TOTAL_CHARS;
  return Math.min(IDB_STORAGE_TOTAL_CHARS, Math.max(STORAGE_TOTAL_CHARS, Math.floor(quota / 20)));
}

function text(value) {
  return value == null ? '' : String(value);
}

/** 复制一份用于落盘的抓取条目：截成预览，且不修改内存里的全文。 */
export function previewFetchForStorage(list) {
  if (!Array.isArray(list)) return [];
  const out = [];
  for (let i = 0; i < list.length; i++) {
    const raw = list[i];
    if (!raw || typeof raw !== 'object') continue;
    const full = text(raw.text);
    if (!full) continue;
    const declaredTotal = Number.isFinite(+raw.totalChars) && +raw.totalChars > 0
      ? Math.floor(+raw.totalChars)
      : full.length;
    const total = Math.max(full.length, declaredTotal);
    const cut = full.slice(0, FETCH_PERSIST_PREVIEW_CHARS);
    const entry = {
      id: Number.isFinite(+raw.id) ? +raw.id : i + 1,
      url: text(raw.url),
      final_url: text(raw.final_url) || text(raw.url),
      text: cut,
    };
    if (Number.isFinite(+raw.idleTurns)) entry.idleTurns = Math.max(0, Math.floor(+raw.idleTurns));
    if (total > cut.length || raw.truncated === true) {
      entry.totalChars = total;
      entry.truncated = true;
    }
    out.push(entry);
  }
  return out;
}

function coveredCount(conv) {
  if (!conv || !conv.summary) return 0;
  const n = Math.floor(Number(conv.summary.covered) || 0);
  return Math.max(0, n);
}

/** 当前会话开头连续多少个完整轮次已被摘要覆盖，可以安全整轮删除。 */
export function coveredLeadingTurns(conv) {
  const turns = splitAgentTurns(conv && conv.items);
  if (turns.length <= 1) return 0;
  let covered = coveredCount(conv);
  let count = 0;
  for (let i = 0; i < turns.length - 1; i++) {
    const textCount = historyFromItems(turns[i]).length;
    if (!textCount || covered < textCount) break;
    covered -= textCount;
    count += 1;
  }
  return count;
}

/** 删除最早一个已被摘要覆盖的整轮；同步回退摘要覆盖计数。 */
export function dropOneCoveredTurn(conv) {
  const turns = splitAgentTurns(conv && conv.items);
  if (turns.length <= 1 || !conv.summary) return 0;
  const first = turns[0];
  const textCount = historyFromItems(first).length;
  const covered = coveredCount(conv);
  if (!textCount || covered < textCount) return 0;
  conv.items = turns.slice(1).flat();
  conv.history = historyFromItems(conv.items);
  conv.summary = { ...conv.summary, covered: Math.max(0, covered - textCount) };
  return textCount;
}

/** 为存储清理补摘要：只摘要到倒数第二轮，最后一轮始终保留原文。 */
export function storageSummaryPlan(conv) {
  const turns = splitAgentTurns(conv && conv.items);
  if (turns.length <= 1) return null;
  const history = historyFromItems(conv.items);
  const tailText = historyFromItems(turns[turns.length - 1]).length;
  const target = Math.max(0, history.length - tailText);
  const covered = Math.min(history.length, coveredCount(conv));
  if (target <= covered) return { toSummarize: [], toSummarizeItems: [], coveredTarget: covered };
  let prefixCount = 0;
  let startIdx = 0;
  for (let i = 0; i < turns.length - 1; i++) {
    const count = historyFromItems(turns[i]).length;
    if (prefixCount + count <= covered) {
      prefixCount += count;
      startIdx = i + 1;
    } else {
      break;
    }
  }
  let endIdx = startIdx;
  let endCount = prefixCount;
  for (; endIdx < turns.length - 1; endIdx++) {
    const count = historyFromItems(turns[endIdx]).length;
    if (endCount + count > target) break;
    endCount += count;
  }
  return {
    toSummarize: history.slice(covered, target),
    toSummarizeItems: turns.slice(startIdx, endIdx).flat(),
    coveredTarget: target,
  };
}
