// 对话摘要纯函数：解析模型返回的 JSON、归一化字段、构建摘要提示、裁剪历史时平移覆盖条数。
import assert from 'node:assert/strict';
import {
  normalizeSummary, parseSummaryText, buildSummaryPrompt, adjustSummaryCovered,
} from '../../frontend/agent/src/conversation_summary.js';

// 归一化：字段缺失 / 类型不对时兜底，超长截断，条数封顶
assert.equal(normalizeSummary(null), null);
assert.equal(normalizeSummary('x'), null);
const s1 = normalizeSummary({ topic: '快慢卡排查', conclusions: ['卡 3 比卡 0 慢 12%'], context: ['GLM-5.3 8 卡'], openQuestions: ['通信是否瓶颈'] });
assert.equal(s1.topic, '快慢卡排查');
assert.deepEqual(s1.conclusions, ['卡 3 比卡 0 慢 12%']);
assert.deepEqual(s1.context, ['GLM-5.3 8 卡']);
assert.deepEqual(s1.openQuestions, ['通信是否瓶颈']);
assert.equal(s1.covered, 0, '未指定时 covered 默认 0');
assert.equal(typeof s1.updatedAt, 'number');

const s2 = normalizeSummary({
  topic: '很'.repeat(400),
  conclusions: ['a', '', '   ', null, 'b', 'c', 'd', 'e', 'f', 'g', 'h'],
  context: 'not-array',
  openQuestions: [123, '问题'],
  covered: -5,
  updatedAt: 'not-a-number',
});
assert.equal(s2.topic.length, 120, 'topic 最长 120 字');
assert.equal(s2.conclusions.length, 6, '结论最多 6 条');
assert.deepEqual(s2.conclusions, ['a', 'b', 'c', 'd', 'e', 'f'], '剔除空项');
assert.deepEqual(s2.context, [], '非数组回退为空');
assert.deepEqual(s2.openQuestions, ['123', '问题'], '非字符串转成字符串');
assert.equal(s2.covered, 0, '负数 covered 归零');
assert.equal(typeof s2.updatedAt, 'number', '无效 updatedAt 用当前时间兜底');
const s3 = normalizeSummary({ topic: 'x', conclusions: ['y'.repeat(500)] });
assert.ok(s3.conclusions[0].length <= 200, '单条结论最长 200 字');

// 解析模型文本：允许 ```json``` 包裹、前后带解释文字；解析不出返回 null
const good = parseSummaryText('```json\n{"topic":"显存估算","conclusions":["每卡 40GB"],"context":[],"openQuestions":[]}\n```');
assert.equal(good.topic, '显存估算');
assert.deepEqual(good.conclusions, ['每卡 40GB']);
const wrapped = parseSummaryText('分析如下：\n{"topic":"调度","conclusions":["TPOT 下降"],"context":["mnbt=8192"],"openQuestions":[]}\n以上。');
assert.equal(wrapped.topic, '调度');
assert.equal(parseSummaryText('模型没按格式回答'), null);
assert.equal(parseSummaryText(''), null);
assert.equal(parseSummaryText(null), null);
assert.equal(parseSummaryText('{"topic":123}').topic, '123', '数字 topic 转字符串');

// 构建摘要提示：带旧摘要时要求合并；对话过长时截取尾部
const history = [
  { role: 'user', content: '卡 3 比卡 0 慢吗？' },
  { role: 'assistant', content: '是，慢 12%。' },
];
const p1 = buildSummaryPrompt(null, history);
assert.equal(p1.messages.length, 2);
assert.equal(p1.messages[0].role, 'system');
assert.ok(p1.messages[0].content.includes('JSON'), '系统提示要求输出 JSON');
assert.ok(p1.messages[1].content.includes('卡 3 比卡 0 慢吗'), '用户消息进对话原文');
assert.ok(p1.messages[1].content.includes('助手：是，慢 12%。'), '助手消息带角色前缀');
const p2 = buildSummaryPrompt({ topic: '旧主题', conclusions: ['旧结论'], context: [], openQuestions: [] }, history);
assert.ok(p2.messages[1].content.includes('旧主题'), '更新摘要时把旧摘要交给模型合并');
const longHistory = [];
for (let i = 0; i < 200; i++) longHistory.push({ role: i % 2 ? 'assistant' : 'user', content: '内容' + i + '很'.repeat(80) });
const p3 = buildSummaryPrompt(null, longHistory);
assert.ok(p3.messages[1].content.length <= 12000, '交给摘要模型的原文有上限');
assert.ok(p3.messages[1].content.includes('内容199'), '超长时保留最近的对话');
const p4 = buildSummaryPrompt(null, []);
assert.equal(p4.messages[1].content.includes('（无）'), true, '空历史给出占位');

// 裁剪历史时平移 covered
const sum = { topic: 't', conclusions: [], context: [], openQuestions: [], covered: 10, updatedAt: 1 };
assert.equal(adjustSummaryCovered(sum, 3).covered, 7, '丢掉 3 条则 covered 减 3');
assert.equal(adjustSummaryCovered(sum, 0).covered, 10);
assert.equal(adjustSummaryCovered(sum, 99).covered, 0, '不会变成负数');
assert.equal(adjustSummaryCovered(null, 3), null);

console.log('test/agent/conversation_summary.js 通过');
