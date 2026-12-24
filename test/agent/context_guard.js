// 发送前总账与摘要压缩的纯函数：算总量、决定动作（ok/summarize/block）、规划哪些历史进摘要。
import assert from 'node:assert/strict';
import { resolveContextBudget, configureContextBudget } from '../../frontend/agent/src/context_budget.js';
import {
  toolsSchemaText, estimateStaticTokens, decideBudgetAction, planSummarySplit,
} from '../../frontend/agent/src/context_guard.js';

const base = resolveContextBudget();
assert.equal(base.summaryTriggerTokens, 600_000, '总账触发线 600K tokens（1M 的 60%）');
assert.equal(base.toolLoopReserveTokens, 100_000);
assert.equal(base.hardInputTokens, 784_000);

// 工具 schema 文本：只算启用的工具
{
  const tools = [
    { name: 'a', description: '工具A', parameters: { type: 'object' }, isEnabled: () => true },
    { name: 'b', description: '工具B', parameters: { type: 'object' }, isEnabled: () => false },
    { name: 'c', description: '工具C', parameters: { type: 'object' }, isEnabled: true },
    { name: 'd', description: '抛错', parameters: {}, isEnabled: () => { throw new Error('x'); } },
  ];
  const text = toolsSchemaText(tools);
  assert.ok(text.includes('"name":"a"') && text.includes('"name":"c"'), '启用工具在内');
  assert.ok(!text.includes('"name":"b"'), '未启用工具不算');
  assert.ok(!text.includes('"name":"d"'), 'isEnabled 抛错按未启用处理');
}

// 静态总量 = 系统提示 + 工具定义 + 历史 + 本轮问题
{
  const a = estimateStaticTokens({ systemText: '系统', toolSchemaText: '', history: [], question: '问' });
  const b = estimateStaticTokens({ systemText: '系统', toolSchemaText: '', history: [{ role: 'user', content: '问' }], question: '问' });
  assert.ok(b > a, '加了历史总量变大');
  const c = estimateStaticTokens({ systemText: '系统', toolSchemaText: 'tools', history: [], question: '问' });
  assert.ok(c > a, '加了工具定义总量变大');
  assert.equal(estimateStaticTokens({}), 0, '空入参为 0');
  const withTool = estimateStaticTokens({
    history: [{ type: 'function_call_result', callId: 'c1', name: 'get_hot_ops', output: { type: 'text', text: '算'.repeat(100) } }],
    question: '',
  });
  assert.ok(withTool > 100, '完整条目里的工具结果也计入总账');
  const plainText = estimateStaticTokens({ history: [{ role: 'user', content: '问' }], question: '' });
  assert.ok(withTool > plainText, '工具结果比一条短问题大');
}

// 预算动作：静态 + 工具预留 对比 600K 触发线；超 784K 硬线拦截
{
  assert.equal(decideBudgetAction(10_000), 'ok');
  assert.equal(decideBudgetAction(500_000), 'ok', '500000 + 100000 刚好等于触发线，不触发');
  assert.equal(decideBudgetAction(500_001), 'summarize', '超过触发线先摘要');
  assert.equal(decideBudgetAction(300_000), 'ok', '不到 60% 窗口（含工具预留）不提前摘要');
  assert.equal(decideBudgetAction(600_000), 'summarize', '未到硬线仍可摘要处理');
  assert.equal(decideBudgetAction(784_000), 'summarize', '硬线本身就还没到 block');
  assert.equal(decideBudgetAction(784_001), 'block', '超过硬线拦截');
  assert.equal(decideBudgetAction(60_000, { trigger: 80_000, hard: 90_000, reserve: 10_000 }), 'ok', '可传自定义阈值');
  assert.equal(decideBudgetAction(70_001, { trigger: 80_000, hard: 90_000, reserve: 10_000 }), 'summarize');
  assert.equal(decideBudgetAction(90_001, { trigger: 80_000, hard: 90_000, reserve: 10_000 }), 'block');
}

// 摘要切分：保留最近 4 条原文，其余进摘要；不足 2 条可摘要的返回 null
{
  const hist = (n) => Array.from({ length: n }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: 'm' + i }));
  assert.equal(planSummarySplit(hist(4), 4), null, '刚好 4 条没有可摘要的');
  assert.equal(planSummarySplit(hist(5), 4), null, '只剩 1 条可摘要，不值得');
  assert.deepEqual(planSummarySplit(hist(6), 4), { cut: 2, keep: 4 }, '6 条：前 2 条进摘要，留最近 4 条');
  assert.deepEqual(planSummarySplit(hist(20), 4), { cut: 16, keep: 4 });
  assert.equal(planSummarySplit([], 4), null);
  assert.equal(planSummarySplit(null, 4), null);
  assert.deepEqual(planSummarySplit(hist(10), 0), { cut: 10, keep: 0 }, 'keepTail=0 可全压');
}

// 运行时换 256K 窗口：总账阈值跟着窗口走
configureContextBudget({ contextWindowTokens: 256_000 });
assert.equal(decideBudgetAction(127_999), 'ok', '127999 + 25600 预留比 153600 触发线少 1');
assert.equal(decideBudgetAction(128_000), 'ok', '128000 + 25600 刚好等于 153600 触发线，不触发');
assert.equal(decideBudgetAction(128_001), 'summarize', '超过 256K 窗口的触发线先摘要');
assert.equal(decideBudgetAction(188_800), 'summarize', '未到 188800 硬线仍可摘要');
assert.equal(decideBudgetAction(188_801), 'block', '超过 256K 窗口的硬线拦截');
configureContextBudget(null);
assert.equal(decideBudgetAction(500_000), 'ok', '恢复默认 1M 窗口阈值：正好在触发线');
assert.equal(decideBudgetAction(500_001), 'summarize', '恢复默认 1M 窗口阈值：超线先摘要');

console.log('test/agent/context_guard.js 通过');
