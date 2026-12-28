// 摘要提要：从 SDK 条目提取用户/回答/工具关键数字/技能摘录，分批不截断，并可本地保底摘要。
import assert from 'node:assert/strict';
import {
  SUMMARY_BATCH_CHARS, digestTurns, batchDigests, extractiveSummary,
} from '../../frontend/agent/src/summary_digest.js';

assert.equal(SUMMARY_BATCH_CHARS, 16000, '摘要单批约 1.6 万字符');

function toolCall(callId, name, args) {
  return { type: 'function_call', callId, name, arguments: JSON.stringify(args) };
}
function toolResult(callId, name, data) {
  return {
    type: 'function_call_result', callId, name, status: 'completed',
    output: { type: 'text', text: JSON.stringify(data) },
  };
}
function assistant(text) {
  return { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text }] };
}

const items = [
  { role: 'user', content: 'GLM-5.3 哪张卡最慢？' },
  { type: 'reasoning', content: [], rawContent: [{ type: 'reasoning_text', text: '秘密推理不应进摘要' }] },
  toolCall('c1', 'activate_skill', { skill_id: 'profiling-query' }),
  toolResult('c1', 'activate_skill', {
    ok: true, id: 'profiling-query', tools: ['get_hot_ops'], status: 'ready',
    body: '先用快卡筛选，再看耗时最高的算子。',
  }),
  toolCall('c2', 'get_hot_ops', { card: '3', topN: 8 }),
  toolResult('c2', 'get_hot_ops', {
    total: 9,
    items: [
      { name: 'aclnn_Matmul', duration_us: 41200 },
      { name: 'aclnn_Add', duration_us: 2100 },
    ],
  }),
  assistant('卡 3 最慢，aclnn_Matmul 耗时 41200 μs。'),
  { role: 'user', content: '参考文件里说怎么排查？' },
  toolCall('c3', 'read_skill_file', { id: 'profiling-query', path: 'references/triage.md' }),
  toolResult('c3', 'read_skill_file', {
    ok: true, id: 'profiling-query', path: 'references/triage.md',
    body: '先区分计算、通信和下发，再对比快慢卡。',
  }),
  assistant('先对比快慢卡，再按计算、通信、下发逐项排除。' + '铺垫。'.repeat(260) + '结论：TPOT 为 37.5 ms。'),
];

const digests = digestTurns(items);
assert.equal(digests.length, 2, '按轮生成提要');
assert.ok(digests[0].includes('[第1轮]') && digests[1].includes('[第2轮]'));
assert.ok(digests[0].includes('用户：GLM-5.3 哪张卡最慢？'), '保留用户问题');
assert.ok(digests[0].includes('助手：卡 3 最慢，aclnn_Matmul 耗时 41200 μs。'), '保留最终回答');
assert.ok(!digests[0].includes('秘密推理'), '推理过程不进摘要提要');
assert.ok(digests[0].includes('activate_skill(skill_id=profiling-query)'), '工具参数保留');
assert.ok(digests[0].includes('profiling-query'), '技能 id 保留');
assert.ok(digests[0].includes('先用快卡筛选'), '技能规则摘录保留');
assert.ok(digests[0].includes('get_hot_ops(card=3, topN=8)'), '查询参数保留');
assert.ok(digests[0].includes('items[2]'), '数组长度保留');
assert.ok(digests[0].includes('aclnn_Matmul') && digests[0].includes('41200'), '工具结果中的精确数字保留');
assert.ok(digests[1].includes('read_skill_file'), '参考文件读取保留');
assert.ok(digests[1].includes('references/triage.md'), '参考文件路径保留');
assert.ok(digests[1].includes('37.5 ms'), '长回答尾部带数字的关键句仍保留');
assert.ok(digests[0].length <= 3000 && digests[1].length <= 3000, '单轮提要有上限');

assert.deepEqual(digestTurns([]), []);
assert.deepEqual(digestTurns(null), []);

// 分批：只按整轮切，不截断、不丢最早批次
const many = Array.from({ length: 5 }, (_, i) => '[第' + (i + 1) + '轮]\n用户：问题' + i + '\n助手：回答' + i + '。' + '细节'.repeat(120));
const batches = batchDigests(many, 500);
assert.ok(batches.length >= 3, '超过单批上限后分成多批');
assert.ok(batches.every((b) => b.length <= 500 || b === many.find((d) => b.includes(d.slice(0, 10)))), '不超批次上限（单轮超限除外）');
for (let i = 0; i < 5; i++) assert.ok(batches.some((b) => b.includes('问题' + i + '\n')), '第 ' + i + ' 轮仍在某个批次');
assert.deepEqual(batchDigests([], 500), []);

// 本地保底摘要：不调模型，保留数字/背景/旧摘要
const fallback = extractiveSummary(null, digests, 12345);
assert.equal(fallback.mode, 'extractive');
assert.equal(fallback.covered, 0);
assert.equal(fallback.updatedAt, 12345);
assert.ok(fallback.topic.includes('GLM-5.3'), '主题来自用户问题');
assert.ok(fallback.keyData.some((x) => x.includes('41200')), '关键数据保留工具精确数字');
assert.ok(fallback.conclusions.some((x) => x.includes('41200') || x.includes('37.5')), '结论保留带数字的回答');
assert.ok(fallback.context.some((x) => x.includes('profiling-query') || x.includes('triage.md')), '技能/参考文件进背景');
assert.ok(!JSON.stringify(fallback).includes('秘密推理'), '推理过程不进保底摘要');

const merged = extractiveSummary({
  topic: '旧主题', conclusions: ['旧结论 1'], keyData: ['旧数据 10'],
  context: ['旧背景'], openQuestions: ['待确认'], covered: 4, mode: 'llm',
}, digests, 222);
assert.ok(merged.conclusions.includes('旧结论 1'));
assert.ok(merged.keyData.includes('旧数据 10'));
assert.ok(merged.context.includes('旧背景'));
assert.deepEqual(merged.openQuestions, ['待确认']);
assert.equal(extractiveSummary(null, []), null);

console.log('test/agent/summary_digest.js 通过');
