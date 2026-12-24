// 摘要流水线：单批失败重试一次、只降级当前批；连续两批或连接/鉴权类错误才整轮切本地保底。
import assert from 'node:assert/strict';
import {
  summarizeTurns, classifySummaryError, summaryRequestTimeoutMs,
} from '../../frontend/agent/src/summary_pipeline.js';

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
function timeoutError() {
  const err = new Error('Request timed out');
  err.name = 'APIConnectionTimeoutError';
  return err;
}

// 超时计算与错误分类
assert.equal(summaryRequestTimeoutMs(0), 30_000, '基础超时 30 秒');
assert.equal(summaryRequestTimeoutMs(12_000), 42_000, '每 1K 字符加 1 秒');
assert.equal(summaryRequestTimeoutMs(30_000), 60_000, '封顶 60 秒');
assert.equal(summaryRequestTimeoutMs(200_000), 60_000);
assert.equal(summaryRequestTimeoutMs(-5), 30_000);

assert.equal(classifySummaryError({ name: 'APIConnectionTimeoutError', message: 'Request timed out' }), 'timeout');
assert.equal(classifySummaryError({ status: 429, message: 'rate limit' }), 'rate_limit');
assert.equal(classifySummaryError({ status: 503, message: 'unavailable' }), 'server');
assert.equal(classifySummaryError({ status: 401, message: 'bad key' }), 'auth');
assert.equal(classifySummaryError({ status: 400, message: 'bad request' }), 'invalid');
assert.equal(classifySummaryError(new Error('fetch failed')), 'network');
assert.equal(classifySummaryError(new Error('Unexpected token < in JSON')), 'parse');
assert.equal(classifySummaryError(null), 'parse');

// 模型第一次超时、重试一次成功：记录失败 attempt、最终 llm 摘要
{
  const calls = [];
  const issues = [];
  let sleeps = 0;
  const result = await summarizeTurns(null, turnItems(1, 111), async (previous, batch) => {
    calls.push({ previous, batch });
    if (calls.length === 1) throw timeoutError();
    return {
      topic: '模型摘要', conclusions: ['op1 耗时 111 μs'],
      keyData: ['duration_us=111'], context: [], openQuestions: [],
    };
  }, {
    now: 100, retryDelayMs: 500,
    onIssue: (info) => issues.push(info),
    sleep: async () => { sleeps += 1; },
  });
  assert.equal(calls.length, 2, '超时后重试一次');
  assert.equal(sleeps, 1, '重试前等待退避');
  assert.equal(result.mode, 'llm');
  assert.equal(result.summary.mode, 'llm');
  assert.equal(result.summary.topic, '模型摘要');
  assert.equal(result.batches, 1);
  assert.equal(result.attempts, 2);
  assert.deepEqual(result.issues, [{ batch: 1, attempt: 1, kind: 'timeout' }]);
  assert.equal(issues.length, 1, '失败尝试通过回调交给调用方记录');
  assert.equal(calls[1].previous, null, '重试仍带同一份旧摘要');
  assert.ok(calls[0].batch.includes('duration_us=111'), '模型看的是结构化提要');
}

// 模型返回 null（解析失败）：不重试，当前批直接本地保底
{
  let calls = 0;
  const result = await summarizeTurns(null, turnItems(1, 111), async () => { calls += 1; return null; }, { now: 150, retryDelayMs: 0 });
  assert.equal(calls, 1, '解析类失败不重试');
  assert.equal(result.mode, 'extractive');
  assert.equal(result.summary.mode, 'extractive');
  assert.deepEqual(result.issues, [{ batch: 1, attempt: 1, kind: 'parse' }]);
  assert.ok(JSON.stringify(result.summary).includes('111'));
}

// 单批失败不连坐后续批：第二批两次超时降级，第三批仍由模型摘要
{
  const items = [...turnItems(1, 111), ...turnItems(2, 222), ...turnItems(3, 333)];
  let calls = 0;
  let sawThirdBatch = false;
  const result = await summarizeTurns(null, items, async (previous, batch) => {
    calls += 1;
    if (batch.includes('222')) throw timeoutError();
    if (batch.includes('333')) {
      sawThirdBatch = true;
      const prev = previous || {};
      return {
        topic: prev.topic || '模型主题',
        conclusions: (prev.conclusions || []).concat('第三批模型结论 333'),
        keyData: (prev.keyData || []).concat('duration_us=333'),
        context: prev.context || [], openQuestions: [],
      };
    }
    return {
      topic: '第一批主题', conclusions: ['第一批结论 111'],
      keyData: ['旧模型数据 111'], context: [], openQuestions: [],
    };
  }, { now: 200, maxChars: 1, retryDelayMs: 0 });
  assert.equal(result.batches, 3);
  assert.equal(calls, 4, '第一批成功 1 次 + 第二批重试 2 次 + 第三批恢复模型 1 次');
  assert.equal(result.attempts, 4);
  assert.ok(sawThirdBatch, '第二批降级后，第三批仍会请求模型');
  assert.deepEqual(result.issues.map((i) => [i.batch, i.attempt, i.kind]), [[2, 1, 'timeout'], [2, 2, 'timeout']]);
  assert.equal(result.mode, 'extractive', '有一批走本地保底，整体标记为保底');
  const joined = JSON.stringify(result.summary);
  assert.ok(joined.includes('第一批结论 111'), '第一批模型结论保留');
  assert.ok(joined.includes('333'), '第三批模型结果并入');
}

// 连续两批失败：剩余批次直接本地保底，不再等模型；多批数字全部保留
{
  const items = [...turnItems(1, 111), ...turnItems(2, 222), ...turnItems(3, 333), ...turnItems(4, 444)];
  let calls = 0;
  const result = await summarizeTurns(null, items, async () => {
    calls += 1;
    const err = new Error('Service Unavailable');
    err.status = 503;
    throw err;
  }, { now: 300, maxChars: 1, retryDelayMs: 0 });
  assert.equal(calls, 4, '前两批各重试一次（2+2），之后两批不再请求模型');
  assert.equal(result.batches, 4);
  assert.equal(result.attempts, 4);
  assert.equal(result.mode, 'extractive');
  assert.equal(result.summary.mode, 'extractive');
  assert.equal(result.issues.length, 4);
  assert.ok(result.issues.every((i) => i.kind === 'server'));
  const joined = JSON.stringify(result.summary);
  assert.ok(joined.includes('111') && joined.includes('222') && joined.includes('333') && joined.includes('444'), '多批工具数字全部保留');
}

// 401 鉴权失败：不重试，并直接整轮转本地保底
{
  const items = [...turnItems(1, 111), ...turnItems(2, 222), ...turnItems(3, 333)];
  let calls = 0;
  const result = await summarizeTurns(null, items, async () => {
    calls += 1;
    const err = new Error('Unauthorized');
    err.status = 401;
    throw err;
  }, { now: 400, maxChars: 1, retryDelayMs: 0 });
  assert.equal(calls, 1, '鉴权错不重试，后续批次直接保底');
  assert.equal(result.issues[0].kind, 'auth');
  assert.equal(result.mode, 'extractive');
  assert.ok(JSON.stringify(result.summary).includes('222'));
}

// 空内容
{
  let called = false;
  const result = await summarizeTurns(null, [], async () => { called = true; return null; });
  assert.equal(result, null);
  assert.equal(called, false);
}

console.log('test/agent/summary_pipeline.js 通过');
