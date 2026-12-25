// 后台摘要调度：按对话串行、成功后不覆盖新轮次；回答完成态不等待摘要请求。
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  historyCountThroughTail, createSummaryScheduler,
} from '../../frontend/agent/src/summary_scheduler.js';

function turn(i, text) {
  return [
    { role: 'user', content: '问题' + i },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: text || ('回答' + i) }] },
  ];
}

// 摘要请求期间只增加新轮次：覆盖数只算到发起时的尾条目，不冒领新轮次
{
  const old = [...turn(1), ...turn(2)];
  const tail = old[old.length - 1];
  const newer = old.concat(turn(3));
  assert.equal(historyCountThroughTail(newer, tail), 4, '只覆盖发起摘要时的 4 条旧消息');
  assert.equal(historyCountThroughTail(old, tail), 4);
}

// 摘要期间旧轮次被裁剪：尾条目仍在时按当前保留下来的前缀重新计数
{
  const all = [...turn(1), ...turn(2), ...turn(3)];
  const tail = all[all.length - 1];
  const trimmed = all.slice(2);
  assert.equal(historyCountThroughTail(trimmed, tail), 4, '裁剪后只覆盖仍保留的旧前缀');
  assert.equal(historyCountThroughTail(trimmed, { role: 'assistant', content: '不存在' }), null, '快照失效不冒写摘要');
}

// 同一对话同时只跑一个摘要任务；期间多次触发只合并成一次补跑
{
  const calls = [];
  let releaseFirst;
  let releaseSecond;
  const scheduler = createSummaryScheduler((convId) => {
    calls.push(convId);
    if (calls.length === 1) return new Promise((resolve) => { releaseFirst = resolve; });
    return new Promise((resolve) => { releaseSecond = resolve; });
  });
  const first = scheduler.schedule('conv-a');
  const queuedAgain = scheduler.schedule('conv-a');
  assert.equal(first, queuedAgain, '运行中返回同一个任务，不并发调用摘要');
  assert.deepEqual(calls, ['conv-a']);
  assert.equal(scheduler.isRunning('conv-a'), true);

  releaseFirst(true);
  await first;
  await Promise.resolve();
  assert.deepEqual(calls, ['conv-a', 'conv-a'], '运行期间的新触发只补跑一次');
  assert.equal(scheduler.isRunning('conv-a'), true);
  releaseSecond(true);
  await scheduler.wait('conv-a').catch(() => {});
  await Promise.resolve();
  assert.equal(scheduler.isRunning('conv-a'), false);
  assert.deepEqual(calls, ['conv-a', 'conv-a'], '补跑完成后不再重复');
}

// 不同对话可以各自摘要，互不阻塞
{
  const calls = [];
  const pending = [];
  const scheduler = createSummaryScheduler((convId) => {
    calls.push(convId);
    return new Promise((resolve) => pending.push(resolve));
  });
  const a = scheduler.schedule('a');
  const b = scheduler.schedule('b');
  assert.deepEqual(calls, ['a', 'b']);
  pending.forEach((done) => done(true));
  await Promise.all([a, b]);
  assert.equal(scheduler.isRunning('a') || scheduler.isRunning('b'), false);
}

// 摘要失败只影响后台任务本身，不变成未处理拒绝
{
  let calls = 0;
  const scheduler = createSummaryScheduler(async () => {
    calls += 1;
    throw new Error('summary down');
  });
  await scheduler.schedule('bad');
  await scheduler.wait('bad');
  assert.equal(calls, 1);
}

// 主流程接线：回答展示完同步启动后台摘要，再完成本轮状态并解除输入冻结
const main = fs.readFileSync(new URL('../../frontend/agent/src/main.js', import.meta.url), 'utf8');
assert.ok(main.includes('summaryScheduler.schedule(conv.id)'), '回答结束后后台启动摘要');
assert.ok(!main.includes('await maybeSummarize()'), '回答完成态不再等待摘要模型');
assert.ok(main.includes('void ensureStorageFits()'), '存储整理也不阻塞输入框解锁');
assert.ok(main.includes('historyCountThroughTail(target.items, snapshotTail)'), '摘要完成前校验快照覆盖范围');
assert.ok(main.includes('const itemChatCount = historyFromItems(items).length'), '摘要条数使用目标对话自身历史');

console.log('test/agent/summary_scheduler.js 通过');
