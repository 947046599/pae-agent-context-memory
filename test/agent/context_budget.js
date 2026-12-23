// 1M 上下文模型的预算推导：硬上限、日常运行点、四块字符上限、token 粗估。
import assert from 'node:assert/strict';
import {
  MODEL_CONTEXT_TOKENS, OUTPUT_RESERVE_TOKENS, SAFETY_MARGIN_RATIO, TOOL_LOOP_RESERVE_RATIO,
  SAFETY_MARGIN_TOKENS, TOOL_LOOP_RESERVE_TOKENS, HARD_INPUT_TOKENS, SOFT_INPUT_TOKENS,
  CONTEXT_BUDGET, BUDGET_RATIO, SUMMARY_TRIGGER_RATIO, contextCaps, estimateTokens,
} from '../../frontend/agent/src/context_budget.js';

assert.equal(MODEL_CONTEXT_TOKENS, 1_000_000, '模型窗口 1M token');
assert.equal(OUTPUT_RESERVE_TOKENS, 16_000, '输出预留 16K token');
assert.equal(SAFETY_MARGIN_RATIO, 0.10);
assert.equal(TOOL_LOOP_RESERVE_RATIO, 0.10);
assert.equal(SAFETY_MARGIN_TOKENS, 100_000);
assert.equal(TOOL_LOOP_RESERVE_TOKENS, 100_000);
assert.equal(HARD_INPUT_TOKENS, 784_000, '硬输入上限 = 1M − 10% 余量 − 16K 输出 − 10% 工具预留');
assert.equal(HARD_INPUT_TOKENS, MODEL_CONTEXT_TOKENS - SAFETY_MARGIN_TOKENS - OUTPUT_RESERVE_TOKENS - TOOL_LOOP_RESERVE_TOKENS);
assert.ok(SOFT_INPUT_TOKENS > 0 && SOFT_INPUT_TOKENS < HARD_INPUT_TOKENS, '日常运行点低于硬上限');
assert.equal(SOFT_INPUT_TOKENS, 180_000, '日常运行点 180K token');
assert.equal(SUMMARY_TRIGGER_RATIO, 0.6);

assert.equal(CONTEXT_BUDGET, 100 * 1024, '四块总字符预算 100K');
const ratioSum = Object.values(BUDGET_RATIO).reduce((a, b) => a + b, 0);
assert.ok(Math.abs(ratioSum - 1) < 1e-9, '比例之和为 1');
const caps = contextCaps();
assert.deepEqual(caps, { snap: 25600, skill: 10240, history: 56320, fetch: 10240 });
assert.equal(caps.snap + caps.skill + caps.history + caps.fetch, CONTEXT_BUDGET, '四块上限之和等于总预算');
assert.ok(caps.history > 48960, '历史额度比旧版 14.7K 大幅提高');
assert.equal(Math.floor(caps.history * SUMMARY_TRIGGER_RATIO), 33792, '摘要在历史约 33.8K 字符时触发');

// token 粗估：中文按 1.5、其余按 0.35，向上取整
assert.equal(estimateTokens(''), 0);
assert.equal(estimateTokens(null), 0);
assert.equal(estimateTokens('你好'), 3, '2 个汉字 ≈ 3 token');
assert.equal(estimateTokens('abcd'), 2, '4 个 ASCII ≈ 1.4 → 2 token');
assert.equal(estimateTokens('你好abcd'), 5, '3 + 1.4 → 5 token');
assert.equal(estimateTokens('a'), 1, '至少 1 token');

console.log('test/agent/context_budget.js 通过');
