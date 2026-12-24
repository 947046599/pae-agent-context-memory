// 摘要流水线：模型摘要失败重试一次，仍失败就用本地保底摘要；多批滚动合并，不丢前文。
import assert from 'node:assert/strict';
import { summarizeTurns } from '../../frontend/agent/src/summary_pipeline.js';

function turnItems(i, duration) {
  return [
    { role: 'user', content: '第' + i + '轮问题：算一下耗时' },
    { type: 'function_call', callId: 'c' + i, name: 'get_hot_ops', arguments: JSON.stringify({ card: i }) },
    {
      type: 'function_call_result', callId: 'c' + i, name: 'get_hot_ops', status: 'completed',
      output: { type: 'text', text: JSON.stringify({ total: 1, items: [{ name: 'op' + i, duration_us: duration }] }) },
    },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'op' + i + ' 耗时 ' + duration + ' μs。' }] },
  ];
}

// 模型第一次给坏 JSON、重试一次成功：输出 llm 摘要
{
  const calls = [];
  const result = await summarizeTurns(null, turnItems(1, 111), async (previous, batch) => {
    calls.push({ previous, batch });
    if (calls.length === 1) return null;
    return {
      topic: '模型摘要', conclusions: ['op1 耗时 111 μs'],
      keyData: ['duration_us=111'], context: [], openQuestions: [],
    };
  }, { now: 100 });
  assert.equal(calls.length, 2, '失败后重试一次');
  assert.equal(result.mode, 'llm');
  assert.equal(result.summary.topic, '模型摘要');
  assert.equal(result.summary.mode, 'llm');
  assert.ok(calls[0].batch.includes('duration_us=111') && calls[0].batch.includes('111'), '模型看的是结构化提要');
  assert.equal(calls[1].previous, null, '重试仍带同一份旧摘要');
}

// 模型完全不可用：只尝试首批 2 次，随后直接本地保底；多批数字都保留
{
  const items = [...turnItems(1, 111), ...turnItems(2, 222), ...turnItems(3, 333)];
  const calls = [];
  const result = await summarizeTurns(null, items, async (previous, batch) => {
    calls.push(batch);
    throw new Error('summary endpoint down');
  }, { now: 200, maxChars: 250 });
  assert.equal(calls.length, 2, '首批失败重试一次，之后不再等模型');
  assert.equal(result.mode, 'extractive');
  assert.equal(result.summary.mode, 'extractive');
  const joined = JSON.stringify(result.summary);
  assert.ok(joined.includes('111') && joined.includes('222') && joined.includes('333'), '多批工具数字全部保留');
}

// 前一批模型成功、后一批失败：最终合并为保底摘要，之前的结论还在
{
  const items = [...turnItems(1, 111), ...turnItems(2, 222), ...turnItems(3, 333)];
  let calls = 0;
  const result = await summarizeTurns(null, items, async (previous, batch) => {
    calls += 1;
    if (calls === 1) {
      return {
        topic: previous ? previous.topic : '第一批主题',
        conclusions: [previous ? previous.conclusions.join('；') : '第一批结论 111'],
        keyData: previous ? previous.keyData.slice() : ['旧模型数据 111'],
        context: [], openQuestions: [],
      };
    }
    return null;
  }, { now: 300, maxChars: 250 });
  assert.ok(calls >= 3, '第二批失败会被调用并重试');
  assert.equal(result.mode, 'extractive');
  const joined = JSON.stringify(result.summary);
  assert.ok(joined.includes('旧模型数据 111'), '前一批模型摘要被保底摘要继承');
  assert.ok(joined.includes('222') || joined.includes('333'), '后续批次数字由本地摘要补上');
}

// 空内容
{
  let called = false;
  const result = await summarizeTurns(null, [], async () => { called = true; return null; });
  assert.equal(result, null);
  assert.equal(called, false);
}

console.log('test/agent/summary_pipeline.js 通过');
