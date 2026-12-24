/**
 * 1M token 上下文窗口模型（tencent/deepseek-v4.1-flash）的预算参数。
 * 1M 是模型窗口上限；日常仍把可变内容压在约 100K 字符（约 150K–180K token），控制成本与延迟。
 * 硬上限、日常运行点和前端四块字符预算集中推导，换模型时只改这一处。
 */
export const MODEL_CONTEXT_TOKENS = 1_000_000;
export const OUTPUT_RESERVE_TOKENS = 16_000;
export const SAFETY_MARGIN_RATIO = 0.10;
export const TOOL_LOOP_RESERVE_RATIO = 0.10;
export const SOFT_INPUT_TOKENS = 180_000;

export const SAFETY_MARGIN_TOKENS = Math.floor(MODEL_CONTEXT_TOKENS * SAFETY_MARGIN_RATIO);
export const TOOL_LOOP_RESERVE_TOKENS = Math.floor(MODEL_CONTEXT_TOKENS * TOOL_LOOP_RESERVE_RATIO);
export const HARD_INPUT_TOKENS = MODEL_CONTEXT_TOKENS - SAFETY_MARGIN_TOKENS - OUTPUT_RESERVE_TOKENS - TOOL_LOOP_RESERVE_TOKENS;

/** 前端四块可变内容的总字符预算（快照 + Skill 正文 + 对话历史 + 抓取暂存），按混合中文内容约合 150K–180K token */
export const CONTEXT_BUDGET = 100 * 1024;
export const BUDGET_RATIO = { snap: 0.25, skill: 0.10, history: 0.55, fetch: 0.10 };
export const SUMMARY_TRIGGER_RATIO = 0.6;
/** 发送前总账（静态输入 + 工具往返预留）超过此值：先摘要压缩历史，不直接丢内容 */
export const SUMMARY_TRIGGER_TOKENS = 150_000;

export function contextCaps() {
  return {
    snap: Math.floor(CONTEXT_BUDGET * BUDGET_RATIO.snap),
    skill: Math.floor(CONTEXT_BUDGET * BUDGET_RATIO.skill),
    history: Math.floor(CONTEXT_BUDGET * BUDGET_RATIO.history),
    fetch: Math.floor(CONTEXT_BUDGET * BUDGET_RATIO.fetch),
  };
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
