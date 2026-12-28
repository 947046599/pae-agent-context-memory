// 上下文真实用量：解析 SDK/DeepSeek usage、滑动校准估算、圆环百分比与阈值。
import assert from 'node:assert/strict';
import {
  extractRunUsage, updateCalibration, applyCalibration, contextMeterView,
} from '../../frontend/agent/src/context_usage.js';
import { configureContextBudget } from '../../frontend/agent/src/context_budget.js';

// 一次提问内可能调用模型多次：窗口占用取最后一次 input，成本取累计
{
  const responses = [
    {
      usage: {
        inputTokens: 1000, outputTokens: 100, totalTokens: 1100,
        inputTokensDetails: { cached_tokens: 200 },
      },
    },
    {
      usage: { inputTokens: 1300, outputTokens: 50, totalTokens: 1350 },
      rawUsage: { prompt_cache_hit_tokens: 400 },
    },
  ];
  assert.deepEqual(extractRunUsage(responses), {
    requests: 2,
    inputTokens: 2300,
    outputTokens: 150,
    totalTokens: 2450,
    cachedTokens: 600,
    firstInputTokens: 1000,
    firstOutputTokens: 100,
    lastInputTokens: 1300,
    lastOutputTokens: 50,
    lastCachedTokens: 400,
    aggregatedOnly: false,
  });

  // 全 0 的占位 usage 等于没拿到真实值
  assert.equal(extractRunUsage([{ usage: { inputTokens: 0, outputTokens: 0, totalTokens: 0 } }]), null);
  assert.equal(extractRunUsage([]), null);
  assert.equal(extractRunUsage(null, null), null);

  const agg = extractRunUsage([], { requests: 1, inputTokens: 900, outputTokens: 120, totalTokens: 1020 });
  assert.equal(agg.aggregatedOnly, true);
  assert.equal(agg.inputTokens, 900);
  assert.equal(agg.lastInputTokens, 900);
}

// 校准系数：真实 / 原始估算，最多保留最近 5 次
{
  const c1 = updateCalibration(null, 1200, 1000, 111);
  assert.deepEqual(c1, { ratio: 1.2, samples: 1, updatedAt: 111 });
  const c2 = updateCalibration(c1, 1800, 1000, 222);
  assert.equal(c2.ratio, 1.5);
  assert.equal(c2.samples, 2);

  let c = c2;
  for (let i = 0; i < 25; i++) c = updateCalibration(c, 2000, 1000, 300 + i);
  assert.equal(c.samples, 5, '样本最多保留 5 次');
  assert.ok(Math.abs(c.ratio - 2) < 0.01, '连续同样比例收敛到 2.0');

  assert.equal(updateCalibration(null, 100, 1000, 1).ratio, 0.1, '异常低的真实值被限制在 0.1');
  assert.equal(updateCalibration(null, 100000, 1000, 1).ratio, 4, '异常高的真实值被限制在 4');
  assert.equal(updateCalibration(null, 0, 1000), null, '无效 actual 不更新');
  assert.equal(updateCalibration(null, 1000, 0), null, '无效 estimate 不更新');

  assert.equal(applyCalibration(1000, null), 1000, '未校准按 1.0');
  assert.equal(applyCalibration(1000, { ratio: 1.5, samples: 2 }), 1500);
  assert.equal(applyCalibration(0, { ratio: 1.5 }), 0);
  assert.equal(applyCalibration(1000, { ratio: 99 }), 4000, '异常校准系数同样限制在 4');
}

// 圆环展示：按 1M 窗口算百分比；80% 以上/硬线、触发线给颜色级别
{
  const empty = contextMeterView(null);
  assert.equal(empty.tokens, 0);
  assert.equal(empty.displayPercent, '0%');
  assert.equal(empty.oneDecimal, '0.0');
  assert.equal(empty.level, 'ok');

  const small = contextMeterView({ lastInputTokens: 5000 });
  assert.equal(small.windowTokens, 1_000_000);
  assert.equal(small.oneDecimal, '0.5');
  assert.equal(small.displayPercent, '<1%');

  const normal = contextMeterView({ lastInputTokens: 18000 });
  assert.equal(normal.oneDecimal, '1.8');
  assert.equal(normal.displayPercent, '2%');
  assert.equal(normal.level, 'ok');

  assert.equal(contextMeterView({ lastInputTokens: 150_000 }).level, 'ok', '15% 窗口不再算告警');
  assert.equal(contextMeterView({ lastInputTokens: 600_000 }).level, 'ok', '60% 窗口也不告警');
  assert.equal(contextMeterView({ lastInputTokens: 750_000 }).level, 'warn', '75% 窗口触发告警色');
  assert.equal(contextMeterView({ lastInputTokens: 200_000 }).displayPercent, '20%');
  assert.equal(contextMeterView({ lastInputTokens: 784_000 }).level, 'danger');
  assert.equal(contextMeterView({ lastInputTokens: 2_000_000 }).displayPercent, '100%');
}

// 运行时换 256K 窗口：圆环按新窗口与推导阈值显示
configureContextBudget({ contextWindowTokens: 256_000 });
{
  const small = contextMeterView({ lastInputTokens: 188_000 });
  assert.equal(small.windowTokens, 256_000);
  assert.equal(small.triggerTokens, 188_800, '256K 的 75% = 192K，被硬上限 188.8K 压住');
  assert.equal(small.hardTokens, 188_800);
  assert.equal(small.level, 'ok');
  assert.equal(contextMeterView({ lastInputTokens: 188_800 }).level, 'danger');
  assert.equal(contextMeterView({ lastInputTokens: 128_000 }).displayPercent, '50%');
}
configureContextBudget({ contextWindowTokens: 512_000 });
{
  const warn = contextMeterView({ lastInputTokens: 384_000 });
  assert.equal(warn.windowTokens, 512_000);
  assert.equal(warn.triggerTokens, 384_000);
  assert.equal(warn.hardTokens, 393_600);
  assert.equal(warn.level, 'warn');
  assert.equal(warn.oneDecimal, '75.0');
  assert.equal(contextMeterView({ lastInputTokens: 393_600 }).level, 'danger');
}
configureContextBudget(null);

console.log('test/agent/context_usage.js 通过');
