// 上下文预算：窗口配置推导（默认 1M；换模型改 agent.config.js 或 window.PAE_AGENT_CONFIG）。
import assert from 'node:assert/strict';
import {
  BUDGET_RATIO, SUMMARY_TRIGGER_RATIO, resolveContextBudget, configureContextBudget,
  getContextBudget, contextCaps, estimateTokens,
} from '../../frontend/agent/src/context_budget.js';

const base = resolveContextBudget();
assert.equal(base.windowTokens, 1_000_000, '默认模型窗口 1M token');
assert.equal(base.outputReserveTokens, 16_000, '输出预留 16K token');
assert.equal(base.safetyMarginRatio, 0.10);
assert.equal(base.toolLoopReserveRatio, 0.10);
assert.equal(base.safetyMarginTokens, 100_000);
assert.equal(base.toolLoopReserveTokens, 100_000);
assert.equal(base.hardInputTokens, 784_000, '硬输入上限 = 1M − 10% 余量 − 16K 输出 − 10% 工具预留');
assert.equal(base.hardInputTokens, base.windowTokens - base.safetyMarginTokens - base.outputReserveTokens - base.toolLoopReserveTokens);
assert.equal(base.summaryTriggerTokens, 750_000, '总账触发线 750K tokens（1M 的 75%）');
assert.equal(base.summaryTriggerRatio, 0.75);
assert.equal(SUMMARY_TRIGGER_RATIO, 0.6);
assert.equal(base.contextBudgetChars, 500_000, '可变内容字符总预算 = 窗口 × 50%');
assert.equal(base.contextBudgetRatio, 0.50);

const ratioSum = Object.values(BUDGET_RATIO).reduce((a, b) => a + b, 0);
assert.ok(Math.abs(ratioSum - 1) < 1e-9, '四块比例之和为 1');
const caps = contextCaps();
assert.deepEqual(caps, { snap: 125000, skill: 50000, history: 275000, fetch: 50000 });
assert.equal(caps.snap + caps.skill + caps.history + caps.fetch, base.contextBudgetChars, '四块上限之和等于总字符预算');
assert.equal(Math.floor(caps.history * SUMMARY_TRIGGER_RATIO), 165000, '历史约 165K 字符时后台摘要');

// 换 256K 模型只改窗口：其余阈值按比例缩放
const small = resolveContextBudget({ contextWindowTokens: 256_000 });
assert.equal(small.windowTokens, 256_000);
assert.equal(small.hardInputTokens, 188_800, '256K − 25.6K 余量 − 16K 输出 − 25.6K 工具预留');
assert.equal(small.summaryTriggerTokens, 188_800, '256K 窗口 75% = 192K，被硬上限 188.8K 压住');
assert.equal(small.contextBudgetChars, 128_000);
assert.deepEqual(small.caps, { snap: 32000, skill: 12800, history: 70400, fetch: 12800 });

// 输出预留随窗口收紧，至少给窗口留下 25% 的硬输入空间
const clamped = resolveContextBudget({ contextWindowTokens: 32_000, outputReserveTokens: 30_000 });
assert.equal(clamped.safetyMarginTokens, 3_200);
assert.equal(clamped.toolLoopReserveTokens, 3_200);
assert.equal(clamped.outputReserveTokens, 17_600);
assert.equal(clamped.hardInputTokens, 8_000);
assert.equal(clamped.summaryTriggerTokens, 8_000, '小窗口触发线不高于硬上限，保证先能摘要');
assert.equal(clamped.contextBudgetChars, 16_000);

// 非法窗口或比例回落默认值，不会把预算算成 0 或负数
const invalid = resolveContextBudget({ contextWindowTokens: 8_000, summaryTriggerRatio: -1, safetyMarginRatio: 9 });
assert.equal(invalid.windowTokens, 1_000_000);
assert.equal(invalid.summaryTriggerTokens, 750_000);
assert.equal(invalid.safetyMarginTokens, 100_000);
const tooLarge = resolveContextBudget({ summaryTriggerRatio: 0.9, contextBudgetRatio: 0.9 });
assert.equal(tooLarge.summaryTriggerTokens, 750_000, '超过比例上限回落配置默认 75%');
assert.equal(tooLarge.contextBudgetChars, 500_000, '字符预算比例超过上限也回落默认 50%');

// 运行时覆盖（window.PAE_AGENT_CONFIG）：生效并可恢复默认
configureContextBudget({ contextWindowTokens: 128_000 });
assert.equal(getContextBudget().windowTokens, 128_000);
assert.equal(getContextBudget().hardInputTokens, 86_400);
assert.equal(getContextBudget().summaryTriggerTokens, 86_400, '128K 窗口 75% = 96K，被硬上限 86.4K 压住');
assert.deepEqual(contextCaps(), { snap: 16000, skill: 6400, history: 35200, fetch: 6400 });
configureContextBudget(null);
assert.equal(getContextBudget().windowTokens, 1_000_000);

// token 粗估：中文按 1.5、其余按 0.35，向上取整
assert.equal(estimateTokens(''), 0);
assert.equal(estimateTokens(null), 0);
assert.equal(estimateTokens('你好'), 3, '2 个汉字 ≈ 3 token');
assert.equal(estimateTokens('abcd'), 2, '4 个 ASCII ≈ 1.4 → 2 token');
assert.equal(estimateTokens('你好abcd'), 5, '3 + 1.4 → 5 token');
assert.equal(estimateTokens('a'), 1, '至少 1 token');

console.log('test/agent/context_budget.js 通过');
