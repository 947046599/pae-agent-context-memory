import { normalizeSummary } from './conversation_summary.js';
import { batchDigests, digestTurns, extractiveSummary } from './summary_digest.js';

const MAX_BATCH_ATTEMPTS = 2;
const RETRY_DELAY_MS = 500;
const TIMEOUT_BASE_MS = 30_000;
const TIMEOUT_MAX_MS = 60_000;
const RETRYABLE_KINDS = new Set(['timeout', 'rate_limit', 'server', 'network']);
const STICKY_KINDS = new Set(['network', 'auth', 'invalid', 'unavailable']);

/** 摘要请求超时：基础 30 秒，提示词每 1K 字符加 1 秒，最多 60 秒。 */
export function summaryRequestTimeoutMs(promptChars) {
  const chars = Math.max(0, Math.floor(Number(promptChars) || 0));
  return Math.min(TIMEOUT_MAX_MS, TIMEOUT_BASE_MS + Math.floor(chars / 1000) * 1000);
}

/** 把摘要请求异常归类：timeout / rate_limit / server / auth / invalid / parse / network / unknown。 */
export function classifySummaryError(err) {
  if (err == null) return 'parse';
  const name = String((err && err.name) || '');
  const status = Number(err && (err.status != null ? err.status : err.statusCode));
  const message = String((err && (err.message || err.code)) || err || '');
  if (status === 401 || status === 403) return 'auth';
  if (status === 429) return 'rate_limit';
  if (status >= 500 && status <= 599) return 'server';
  if (status >= 400 && status <= 499) return 'invalid';
  const text = name + ' ' + message;
  if (/timeout|timed out|etimedout|abort/i.test(text)) return 'timeout';
  if (/econnrefused|econnreset|enotfound|fetch failed|connection|network|socket/i.test(text)) return 'network';
  if (/parse|json|unexpected token|格式/i.test(text)) return 'parse';
  return 'unknown';
}

/**
 * 统一摘要流水线：结构化提要按批滚动摘要；单批失败重试一次，仍失败只降级当前批并继续给后续批机会；
 * 连续两批失败或遇到连接/鉴权/请求无效类错误时，剩余批次直接走本地 extractive 保底。
 * 返回 { summary, mode, batches, attempts, issues }；issues 记录每次失败的批次、尝试序号与类型。
 */
export async function summarizeTurns(previous, items, request, options) {
  const digests = digestTurns(items);
  if (!digests.length) return null;
  const opts = options || {};
  const batches = batchDigests(digests, opts.maxChars);
  if (!batches.length) return null;
  const now = () => (Number.isFinite(+opts.now) ? +opts.now : Date.now());
  const sleep = typeof opts.sleep === 'function'
    ? opts.sleep
    : (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const retryDelayMs = Number.isFinite(+opts.retryDelayMs) && +opts.retryDelayMs >= 0
    ? Math.floor(+opts.retryDelayMs)
    : RETRY_DELAY_MS;
  const onIssue = typeof opts.onIssue === 'function' ? opts.onIssue : null;
  let current = previous && typeof previous === 'object' ? previous : null;
  let hadFallback = false;
  let stickyFallback = false;
  let consecutiveFailed = 0;
  let attempts = 0;
  const issues = [];

  for (let index = 0; index < batches.length; index++) {
    const batch = batches[index];
    if (stickyFallback) {
      hadFallback = true;
      const fallback = extractiveSummary(current, [batch], now());
      if (!fallback) return null;
      current = fallback;
      continue;
    }
    let parsed = null;
    let kind = '';
    let batchAttempts = 0;
    while (batchAttempts < MAX_BATCH_ATTEMPTS && !parsed) {
      batchAttempts += 1;
      attempts += 1;
      if (typeof request !== 'function') {
        kind = 'unavailable';
      } else {
        try {
          parsed = normalizeSummary(await request(current, batch));
          if (!parsed) kind = 'parse';
        } catch (e) {
          kind = classifySummaryError(e);
        }
      }
      if (parsed) break;
      const issue = { batch: index + 1, attempt: batchAttempts, kind };
      issues.push(issue);
      if (onIssue) {
        try { onIssue(issue); } catch (e) { /* 回调异常不影响摘要 */ }
      }
      if (!RETRYABLE_KINDS.has(kind) || batchAttempts >= MAX_BATCH_ATTEMPTS) break;
      if (retryDelayMs > 0) await sleep(retryDelayMs);
    }
    if (parsed) {
      current = { ...parsed, mode: 'llm', updatedAt: now() };
      consecutiveFailed = 0;
      continue;
    }
    hadFallback = true;
    consecutiveFailed += 1;
    if (STICKY_KINDS.has(kind) || consecutiveFailed >= 2) stickyFallback = true;
    const fallback = extractiveSummary(current, [batch], now());
    if (!fallback) return null;
    current = fallback;
  }
  if (!current) return null;
  const mode = hadFallback ? 'extractive' : 'llm';
  return { summary: { ...current, mode }, mode, batches: batches.length, attempts, issues };
}
