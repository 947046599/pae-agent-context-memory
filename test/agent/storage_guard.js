// 本地存储配额守卫：抓取正文只留预览；旧对话先摘要，之后才裁掉已被摘要覆盖的整轮。
import assert from 'node:assert/strict';
import {
  STORAGE_TOTAL_CHARS, IDB_STORAGE_TOTAL_CHARS, indexedDbBudgetChars,
  FETCH_PERSIST_PREVIEW_CHARS, previewFetchForStorage,
  coveredLeadingTurns, dropOneCoveredTurn, storageSummaryPlan,
} from '../../frontend/agent/src/storage_guard.js';

function turn(i) {
  return [
    { role: 'user', content: '问题' + i },
    { type: 'function_call', callId: 'call-' + i, name: 'get_hot_ops', arguments: '{}' },
    { type: 'function_call_result', callId: 'call-' + i, name: 'get_hot_ops', status: 'completed', output: { type: 'text', text: '结果' + i } },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '回答' + i }] },
  ];
}

assert.equal(STORAGE_TOTAL_CHARS, 1_500_000, '整个会话的浏览器持久化预算 1.5M 字符');
assert.equal(FETCH_PERSIST_PREVIEW_CHARS, 2000, '抓取正文落盘只留前 2000 字预览');
assert.equal(IDB_STORAGE_TOTAL_CHARS, 12_000_000, 'IndexedDB 默认上限 12M 字符（约 24MB）');
assert.equal(indexedDbBudgetChars(undefined), 12_000_000, '拿不到配额时按默认上限');
assert.equal(indexedDbBudgetChars(0), 12_000_000, '配额为 0/未知时按默认上限');
assert.equal(indexedDbBudgetChars(100 * 1024 * 1024), 5_242_880, '100MB 配额取 1/20：约 5.24M 字符');
assert.equal(indexedDbBudgetChars(20 * 1024 * 1024), STORAGE_TOTAL_CHARS, '小配额不低于 1.5M 下限');
assert.equal(indexedDbBudgetChars(100 * 1024 * 1024 * 1024), 12_000_000, '大配额封顶 12M 字符');

// 抓取暂存：只截写入的副本，不改内存里的全文
{
  const original = { id: 1, url: 'https://x', final_url: 'https://x', text: '甲'.repeat(3000) };
  const list = [original, { id: 2, url: 'https://y', final_url: 'https://y', text: '短文' }];
  const persisted = previewFetchForStorage(list);
  assert.equal(persisted[0].text.length, 2000, '长文只留预览');
  assert.equal(persisted[0].totalChars, 3000);
  assert.equal(persisted[0].truncated, true);
  assert.equal(original.text.length, 3000, '内存中的全文不受影响');
  assert.equal(persisted[1].text, '短文');
  assert.equal(persisted[1].truncated, undefined, '短文本不加截断标记');

  const already = previewFetchForStorage([{ id: 3, url: 'https://z', final_url: 'https://z', text: '预览', totalChars: 9999, truncated: true }]);
  assert.equal(already[0].text, '预览');
  assert.equal(already[0].totalChars, 9999);
  assert.equal(already[0].truncated, true, '已截断条目再次落盘仍保留原总字数');
  assert.deepEqual(previewFetchForStorage(null), []);
}

// 摘要覆盖与按轮裁剪：只裁摘要覆盖到的整轮，工具调用与结果一起走
{
  const conv = {
    items: [...turn(1), ...turn(2), ...turn(3)],
    summary: { topic: 't', conclusions: [], context: [], openQuestions: [], covered: 4 },
  };
  assert.equal(coveredLeadingTurns(conv), 2, '摘要覆盖前两轮');
  assert.equal(dropOneCoveredTurn(conv), 2, '丢掉最早一轮的 2 条问答');
  assert.equal(conv.items.length, 8, '剩两轮');
  assert.ok(!conv.items.some((x) => x.callId === 'call-1'), '旧工具调用与结果一起被删');
  assert.equal(conv.summary.covered, 2, '摘要覆盖条数同步回退');
  assert.equal(dropOneCoveredTurn(conv), 2);
  assert.equal(conv.items.length, 4, '只剩最后一轮');
  assert.equal(dropOneCoveredTurn(conv), 0, '最后一轮不裁');
  assert.equal(coveredLeadingTurns(conv), 0);
  assert.equal(conv.summary.covered, 0);
}

// 没有摘要覆盖时不能硬裁；先给出需要补摘要的原文范围
{
  const conv = { items: [...turn(1), ...turn(2), ...turn(3)], summary: null };
  assert.equal(coveredLeadingTurns(conv), 0, '没有摘要一轮都不能裁');
  assert.equal(dropOneCoveredTurn(conv), 0);
  const plan = storageSummaryPlan(conv);
  assert.equal(plan.coveredTarget, 4, '只摘要到倒数第二轮，最后一轮保留原文');
  assert.deepEqual(plan.toSummarize, [
    { role: 'user', content: '问题1' },
    { role: 'assistant', content: '回答1' },
    { role: 'user', content: '问题2' },
    { role: 'assistant', content: '回答2' },
  ]);
  assert.equal(plan.toSummarizeItems.length, 8, '同时给出前两轮的完整结构化条目');
  assert.ok(plan.toSummarizeItems.some((x) => x.callId === 'call-1') && plan.toSummarizeItems.some((x) => x.callId === 'call-2'));
  assert.ok(!plan.toSummarizeItems.some((x) => x.callId === 'call-3'), '不包含最后保留的一轮');
  conv.summary = { topic: 'old', conclusions: [], context: [], openQuestions: [], covered: 2 };
  const partial = storageSummaryPlan(conv);
  assert.deepEqual(partial.toSummarize, [
    { role: 'user', content: '问题2' },
    { role: 'assistant', content: '回答2' },
  ], '已有摘要覆盖的部分不重复摘要');
  assert.equal(partial.toSummarizeItems.length, 4, '已摘要覆盖的第一轮不进素材');
  assert.ok(partial.toSummarizeItems.every((x) => x.callId !== 'call-1' && x.callId !== 'call-3'), '只取未覆盖的第二轮完整条目');
  conv.summary.covered = 4;
  const covered = storageSummaryPlan(conv);
  assert.deepEqual(covered.toSummarize, [], '已经覆盖到倒数第二轮则无需再摘要');
  assert.deepEqual(covered.toSummarizeItems, [], '没有待摘要条目');
  assert.equal(storageSummaryPlan({ items: turn(9), summary: null }), null, '只剩一轮没有可清理空间');
}

console.log('test/agent/storage_guard.js 通过');
