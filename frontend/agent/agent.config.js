/**
 * Agent 上下文预算配置：换模型只改这里（或在页面里设 window.PAE_AGENT_CONFIG 覆盖，无需重新打包）。
 * 模型名不用配：后端 /api/v1/profiling-openai/status 会返回当前 OPENAI_MODEL，这里只需让窗口和它匹配。
 *
 * 以 1M 窗口为例（贴近 Codex 的“快满再压”策略：窗口用到约 60% 才触发摘要压缩）：
 * - 硬输入上限 = 窗口 − 安全余量(10%) − 输出预留(16K) − 工具循环预留(10%) = 784K token
 * - 摘要触发线 = 窗口 × 60% = 600K token（加上 10 万 token 工具预留，约 50 万 token 时开始压）
 * - 可变内容字符总预算 = 窗口 × 40% = 400K 字符（快照/Skill/历史/抓取四块再按比例分）
 */
export default {
  contextWindowTokens: 1_000_000,
  outputReserveTokens: 16_000,
  safetyMarginRatio: 0.10,
  toolLoopReserveRatio: 0.10,
  summaryTriggerRatio: 0.60,
  contextBudgetRatio: 0.40,
};
