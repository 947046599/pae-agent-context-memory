import { normalizeSummary } from './conversation_summary.js';
import { batchDigests, digestTurns, extractiveSummary } from './summary_digest.js';

/**
 * 统一摘要流水线：结构化提要按批滚动摘要；模型每批最多试 2 次（首次 + 重试 1 次），
 * 仍失败则整批转本地保底摘要，且后续批次不再等待模型，保证不会因为模型不可用而丢旧内容。
 */
export async function summarizeTurns(previous, items, request, options) {
  const digests = digestTurns(items);
  if (!digests.length) return null;
  const opts = options || {};
  const batches = batchDigests(digests, opts.maxChars);
  if (!batches.length) return null;
  const now = () => (Number.isFinite(+opts.now) ? +opts.now : Date.now());
  let current = previous && typeof previous === 'object' ? previous : null;
  let mode = 'llm';

  for (const batch of batches) {
    if (mode === 'extractive') {
      const fallback = extractiveSummary(current, [batch], now());
      if (!fallback) return null;
      current = fallback;
      continue;
    }
    let parsed = null;
    for (let attempt = 0; attempt < 2 && !parsed; attempt++) {
      if (typeof request !== 'function') break;
      try { parsed = normalizeSummary(await request(current, batch)); } catch (e) { parsed = null; }
    }
    if (parsed) {
      current = { ...parsed, mode: 'llm', updatedAt: now() };
      continue;
    }
    mode = 'extractive';
    const fallback = extractiveSummary(current, [batch], now());
    if (!fallback) return null;
    current = fallback;
  }
  return current ? { summary: current, mode } : null;
}
