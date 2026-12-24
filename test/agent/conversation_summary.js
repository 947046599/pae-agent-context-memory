// 对话摘要纯函数：解析模型返回的 JSON、归一化字段、构建摘要提示、裁剪历史时平移覆盖条数。
import assert from 'node:assert/strict';
import {
  normalizeSummary, parseSummaryText, buildSummaryPrompt, adjustSummaryCovered,
  summaryStatusLines, summaryIssueLabel,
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
assert.deepEqual(s1.keyData, [], '未指定时 keyData 默认空数组');
assert.equal(s1.mode, 'llm', '模型摘要默认 llm');

const s2 = normalizeSummary({
  topic: '很'.repeat(400),
  conclusions: ['a', '', '   ', null, 'b', 'c', 'd', 'e', 'f', 'g', 'h'],
  context: 'not-array',
  openQuestions: [123, '问题'],
  covered: -5,
  updatedAt: 'not-a-number',
});
assert.equal(s2.topic.length, 120, 'topic 最长 120 字');
assert.equal(s2.conclusions.length, 8, '结论最多 8 条');
assert.deepEqual(s2.conclusions, ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'], '剔除空项并截到 8 条');
assert.deepEqual(s2.context, [], '非数组回退为空');
assert.deepEqual(s2.openQuestions, ['123', '问题'], '非字符串转成字符串');
assert.equal(s2.covered, 0, '负数 covered 归零');
assert.equal(typeof s2.updatedAt, 'number', '无效 updatedAt 用当前时间兜底');
const s3 = normalizeSummary({ topic: 'x', conclusions: ['y'.repeat(500)] });
assert.ok(s3.conclusions[0].length <= 200, '单条结论最长 200 字');
const s4 = normalizeSummary({
  topic: 'x', keyData: ['数值 123', '', '数值 456'], mode: 'extractive',
  conclusions: ['1', '2', '3', '4', '5', '6', '7', '8', '9'],
});
assert.deepEqual(s4.keyData, ['数值 123', '数值 456'], 'keyData 保留并去空');
assert.equal(s4.mode, 'extractive', '保底摘要标记 extractive');
assert.equal(s4.conclusions.length, 8, '结论最多 8 条');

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
const pDigest = buildSummaryPrompt(
  { topic: '旧', conclusions: ['旧结论'], keyData: ['旧数据 10'], context: [], openQuestions: [] },
  '[第1轮]\n用户：算一下\n工具证据：\n- get_hot_ops(card=3) => total=9, duration_us=41200',
);
assert.ok(pDigest.messages[0].content.includes('keyData'), '摘要风格要求输出 keyData');
assert.ok(pDigest.messages[0].content.includes('数字'), '要求数字照抄');
assert.ok(pDigest.messages[1].content.includes('旧数据 10'), '旧 keyData 参与合并');
assert.ok(pDigest.messages[1].content.includes('duration_us=41200'), '结构化提要原文交给模型');
const longHistory = [];
for (let i = 0; i < 200; i++) longHistory.push({ role: i % 2 ? 'assistant' : 'user', content: '内容' + i + '很'.repeat(80) });
const p3 = buildSummaryPrompt(null, longHistory);
assert.ok(p3.messages[1].content.length <= 25000, '旧数组兼容路径的原文上限提高到约 2.4 万');
assert.ok(p3.messages[1].content.includes('内容199'), '超长时保留最近的对话');
const p4 = buildSummaryPrompt(null, []);
assert.equal(p4.messages[1].content.includes('（无）'), true, '空历史给出占位');

// 裁剪历史时平移 covered
const sum = { topic: 't', conclusions: [], context: [], openQuestions: [], covered: 10, updatedAt: 1 };
assert.equal(adjustSummaryCovered(sum, 3).covered, 7, '丢掉 3 条则 covered 减 3');
assert.equal(adjustSummaryCovered(sum, 0).covered, 10);
assert.equal(adjustSummaryCovered(sum, 99).covered, 0, '不会变成负数');
assert.equal(adjustSummaryCovered(null, 3), null);

// 摘要状态文案：圆环提示显示模型/本地保底、覆盖条数与上次异常
assert.equal(summaryIssueLabel('timeout'), '请求超时');
assert.equal(summaryIssueLabel('rate_limit'), '请求限流');
assert.equal(summaryIssueLabel('some-new-kind'), '未知错误');
assert.deepEqual(summaryStatusLines(null, null), ['摘要：未生成（到触发线自动压缩）']);
{
  const okLines = summaryStatusLines({ mode: 'llm', covered: 16, updatedAt: 1700000000000 }, null);
  assert.equal(okLines.length, 1);
  assert.ok(okLines[0].includes('模型摘要') && okLines[0].includes('覆盖 16 条'), '模型摘要与覆盖条数');
  const fbLines = summaryStatusLines({ mode: 'extractive', covered: 0, updatedAt: 1700000000000 }, { kind: 'timeout' });
  assert.equal(fbLines.length, 2);
  assert.ok(fbLines[0].includes('本地保底') && fbLines[0].includes('覆盖 0 条'));
  assert.ok(fbLines[1].includes('请求超时') && fbLines[1].includes('已回退本地保底'));
}

console.log('test/agent/conversation_summary.js 通过');
