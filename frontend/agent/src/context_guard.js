import {
  estimateTokens, SUMMARY_TRIGGER_TOKENS, HARD_INPUT_TOKENS, TOOL_LOOP_RESERVE_TOKENS,
} from './context_budget.js';

/** 把当前启用工具的 schema 拼成文本，用于 token 粗估（未启用或 isEnabled 抛错的跳过）。 */
export function toolsSchemaText(tools) {
  const parts = [];
  for (const t of tools || []) {
    let enabled = true;
    try {
      enabled = typeof t.isEnabled === 'function' ? !!t.isEnabled() : t.isEnabled !== false;
    } catch (e) {
      enabled = false;
    }
    if (!enabled) continue;
    parts.push(JSON.stringify({ name: t.name, description: t.description, parameters: t.parameters }));
  }
  return parts.join('\n');
}

/** 静态输入粗估：系统提示 + 工具定义 + 历史 + 本轮问题（不含工具往返预留）。 */
export function estimateStaticTokens(input) {
  const { systemText, toolSchemaText, history, question } = input || {};
  let tokens = estimateTokens(systemText || '') + estimateTokens(toolSchemaText || '');
  for (const m of history || []) {
    if (!m || typeof m !== 'object') continue;
    if (typeof m.content === 'string') {
      tokens += estimateTokens(m.content);
      continue;
    }
    try { tokens += estimateTokens(JSON.stringify(m)); } catch (e) { /* 单个坏条目不拖垮总账 */ }
  }
  tokens += estimateTokens(question || '');
  return tokens;
}

/** ok：正常发；summarize：先摘要压缩历史；block：超过硬线不发送。 */
export function decideBudgetAction(staticTokens, opts) {
  const o = opts || {};
  const trigger = o.trigger == null ? SUMMARY_TRIGGER_TOKENS : o.trigger;
  const hard = o.hard == null ? HARD_INPUT_TOKENS : o.hard;
  const reserve = o.reserve == null ? TOOL_LOOP_RESERVE_TOKENS : o.reserve;
  if (staticTokens > hard) return 'block';
  if (staticTokens + reserve > trigger) return 'summarize';
  return 'ok';
}

/** 保留最近 keepTail 条原文，其余进摘要；可摘要部分不足 2 条返回 null。 */
export function planSummarySplit(history, keepTail) {
  const n = Array.isArray(history) ? history.length : 0;
  const keep = Math.max(0, Math.floor(Number(keepTail) || 0));
  const cut = n - keep;
  if (cut < 2) return null;
  return { cut, keep: n - cut };
}
