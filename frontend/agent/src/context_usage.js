import { HARD_INPUT_TOKENS, MODEL_CONTEXT_TOKENS, SUMMARY_TRIGGER_TOKENS } from './context_budget.js';

const CALIBRATION_SAMPLES = 5;
const RATIO_MIN = 0.1;
const RATIO_MAX = 4;

function nonNeg(value) {
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? Math.round(n) : 0;
}

function clampRatio(value) {
  return Math.min(RATIO_MAX, Math.max(RATIO_MIN, value));
}

function cachedFromDetails(details) {
  const list = Array.isArray(details) ? details : (details && typeof details === 'object' ? [details] : []);
  let total = 0;
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    const value = item.cached_tokens ?? item.cachedTokens;
    if (Number.isFinite(+value) && +value > 0) total += Math.floor(+value);
  }
  return total;
}

function cachedFromRaw(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const source = raw.usage && typeof raw.usage === 'object' ? raw.usage : raw;
  const candidates = [
    source.prompt_cache_hit_tokens,
    source.cached_tokens,
    source.cachedTokens,
    source.prompt_tokens_details && source.prompt_tokens_details.cached_tokens,
    source.input_tokens_details && source.input_tokens_details.cached_tokens,
  ];
  for (const value of candidates) {
    if (Number.isFinite(+value) && +value >= 0) return Math.floor(+value);
  }
  return null;
}

/** 解析一次提问（可能含多步工具循环）的 SDK / DeepSeek 真实 usage。 */
export function extractRunUsage(rawResponses, aggregateUsage) {
  const responses = Array.isArray(rawResponses) ? rawResponses : [];
  const items = [];
  for (const response of responses) {
    const usage = response && response.usage;
    if (!usage || typeof usage !== 'object') continue;
    const input = nonNeg(usage.inputTokens ?? usage.input_tokens);
    const output = nonNeg(usage.outputTokens ?? usage.output_tokens);
    const total = nonNeg(usage.totalTokens ?? usage.total_tokens) || input + output;
    if (!input && !output && !total) continue;
    const rawCached = cachedFromRaw(response.rawUsage);
    const cached = rawCached !== null
      ? rawCached
      : cachedFromDetails(usage.inputTokensDetails ?? usage.input_tokens_details);
    items.push({ input, output, total, cached });
  }
  if (items.length) {
    let inputTokens = 0;
    let outputTokens = 0;
    let totalTokens = 0;
    let cachedTokens = 0;
    for (const item of items) {
      inputTokens += item.input;
      outputTokens += item.output;
      totalTokens += item.total;
      cachedTokens += item.cached;
    }
    const first = items[0];
    const last = items[items.length - 1];
    return {
      requests: items.length,
      inputTokens,
      outputTokens,
      totalTokens,
      cachedTokens,
      firstInputTokens: first.input,
      firstOutputTokens: first.output,
      lastInputTokens: last.input,
      lastOutputTokens: last.output,
      lastCachedTokens: last.cached,
      aggregatedOnly: false,
    };
  }
  if (aggregateUsage && typeof aggregateUsage === 'object') {
    const input = nonNeg(aggregateUsage.inputTokens ?? aggregateUsage.input_tokens);
    const output = nonNeg(aggregateUsage.outputTokens ?? aggregateUsage.output_tokens);
    const total = nonNeg(aggregateUsage.totalTokens ?? aggregateUsage.total_tokens) || input + output;
    if (!input && !output && !total) return null;
    const requests = Math.max(1, nonNeg(aggregateUsage.requests) || 1);
    return {
      requests,
      inputTokens: input,
      outputTokens: output,
      totalTokens: total,
      cachedTokens: cachedFromDetails(aggregateUsage.inputTokensDetails ?? aggregateUsage.input_tokens_details),
      firstInputTokens: 0,
      firstOutputTokens: 0,
      lastInputTokens: requests === 1 ? input : 0,
      lastOutputTokens: requests === 1 ? output : 0,
      lastCachedTokens: 0,
      aggregatedOnly: true,
    };
  }
  return null;
}

/** 滑动校准：真实首轮 input / 发送前估算，保留最近 5 次平均值。 */
export function updateCalibration(previous, actualInput, estimatedInput, now) {
  const actual = nonNeg(actualInput);
  const estimated = nonNeg(estimatedInput);
  const prevSamples = previous && Number.isFinite(+previous.samples)
    ? Math.max(0, Math.floor(+previous.samples))
    : 0;
  const prevRatio = previous && Number.isFinite(+previous.ratio) && +previous.ratio > 0
    ? clampRatio(+previous.ratio)
    : 0;
  if (!actual || !estimated) {
    if (!prevRatio) return null;
    return {
      ratio: prevRatio,
      samples: Math.min(CALIBRATION_SAMPLES, prevSamples),
      updatedAt: previous && Number.isFinite(+previous.updatedAt) ? +previous.updatedAt : 0,
    };
  }
  const ratio = clampRatio(actual / estimated);
  const kept = Math.min(prevSamples, CALIBRATION_SAMPLES - 1);
  const samples = Math.min(CALIBRATION_SAMPLES, kept + 1);
  const nextRatio = prevRatio > 0 && kept > 0
    ? (prevRatio * kept + ratio) / (kept + 1)
    : ratio;
  const ts = Number.isFinite(+now) ? +now : Date.now();
  return { ratio: Math.round(nextRatio * 1000) / 1000, samples, updatedAt: ts };
}

/** 发送前用校准系数修正估算 token 数。 */
export function applyCalibration(estimatedInput, calibration) {
  const estimated = nonNeg(estimatedInput);
  if (!estimated) return 0;
  const ratio = calibration && Number.isFinite(+calibration.ratio) && +calibration.ratio > 0
    ? clampRatio(+calibration.ratio)
    : 1;
  return Math.max(0, Math.round(estimated * ratio));
}

/** 圆环显示用数据：按 1M 窗口算占比，150K 触发线标黄，784K 硬线标红。 */
export function contextMeterView(usage, options) {
  const opts = options || {};
  const windowTokens = Number.isFinite(+opts.windowTokens) && +opts.windowTokens > 0
    ? Math.floor(+opts.windowTokens)
    : MODEL_CONTEXT_TOKENS;
  const triggerTokens = Number.isFinite(+opts.triggerTokens) && +opts.triggerTokens > 0
    ? Math.floor(+opts.triggerTokens)
    : SUMMARY_TRIGGER_TOKENS;
  const hardTokens = Number.isFinite(+opts.hardTokens) && +opts.hardTokens > 0
    ? Math.floor(+opts.hardTokens)
    : HARD_INPUT_TOKENS;
  const tokens = usage ? nonNeg(usage.lastInputTokens ?? usage.inputTokens) : 0;
  const pct = windowTokens > 0 ? Math.max(0, Math.min(100, (tokens / windowTokens) * 100)) : 0;
  const level = tokens >= hardTokens ? 'danger' : (tokens >= triggerTokens ? 'warn' : 'ok');
  const displayPercent = pct <= 0 ? '0%' : (pct < 1 ? '<1%' : Math.min(100, Math.round(pct)) + '%');
  return {
    tokens,
    windowTokens,
    triggerTokens,
    hardTokens,
    pct: Math.round(pct * 100) / 100,
    oneDecimal: pct.toFixed(1),
    displayPercent,
    level,
  };
}
