// 工具结果守卫：超预算时结构化压缩（保前丢尾、标量保留、附说明），不破坏 JSON，不改变短结果。
import assert from 'node:assert/strict';
import {
  TOOL_RESULT_CAP, compactToolResult, createTurnGuard,
} from '../../frontend/agent/src/tool_result_guard.js';

function makeHotOps(n) {
  const ops = [];
  for (let i = 0; i < n; i++) ops.push({ name: 'op_' + i, shapes: 'input:[' + i + ']', count: n - i, durTotal: (n - i) * 100 });
  return JSON.stringify({ scope: 'current', card: 'rank0', nGroups: n, totalDur: 999999, ops });
}

// 短结果原样返回
{
  const small = JSON.stringify({ ok: true, ops: [{ name: 'aclnn_Matmul', durTotal: 41200 }] });
  const r = compactToolResult(small, TOOL_RESULT_CAP);
  assert.equal(r.truncated, false);
  assert.equal(r.text, small);
  assert.equal(r.originalChars, small.length);
}

// 超预算的数组：保前丢尾、仍为合法 JSON、标量字段不丢、附 _guard 说明
{
  const raw = makeHotOps(120);
  assert.ok(raw.length > TOOL_RESULT_CAP, '样本本身应超预算');
  const r = compactToolResult(raw, TOOL_RESULT_CAP);
  assert.equal(r.truncated, true);
  assert.ok(r.text.length <= TOOL_RESULT_CAP, '压缩后不超过上限');
  const data = JSON.parse(r.text);
  assert.equal(data.scope, 'current', '标量字段原样保留');
  assert.equal(data.totalDur, 999999, '合计数原样保留');
  assert.equal(data.nGroups, 120);
  assert.ok(data.ops.length >= 1 && data.ops.length < 120, '数组被压缩但至少保留 1 条');
  assert.equal(data.ops[0].name, 'op_0', '保留靠前的条目（最相关的）');
  assert.equal(data.ops[0].durTotal, 12000, '保留项的字段完整');
  assert.deepEqual(data.ops.map((o) => o.name), data.ops.map((o, i) => 'op_' + i), '保留前缀连续');
  assert.ok(data._guard && data._guard.truncated === true, '附带 _guard 说明');
  assert.ok(data._guard.omitted.length >= 1);
  assert.equal(data._guard.omitted[0].path, 'ops');
  assert.equal(data._guard.omitted[0].total, 120, '记录原始条数');
  assert.equal(data._guard.omitted[0].shown, data.ops.length, '记录保留条数');
  assert.ok(String(data._guard.note).length > 10, '说明里告诉模型该怎么继续查');
}

// 嵌套数组：路径能定位到 cards[0].hotOps
{
  const cards = [];
  for (let c = 0; c < 10; c++) {
    const hotOps = [];
    for (let i = 0; i < 30; i++) hotOps.push({ name: 'op_' + i, dur: 1000 - i });
    cards.push({ key: 'card' + c, totalUs: 1000 * c, hotOps });
  }
  const raw = JSON.stringify({ cards });
  const r = compactToolResult(raw, TOOL_RESULT_CAP);
  const data = JSON.parse(r.text);
  assert.equal(r.truncated, true);
  assert.ok(r.text.length <= TOOL_RESULT_CAP);
  assert.ok(data._guard.omitted.some((x) => /cards\[\d+\]\.hotOps/.test(x.path) || x.path === 'cards'), '嵌套数组也有记录');
  assert.ok(data.cards.length >= 1);
}

// 超长字符串截断
{
  const raw = JSON.stringify({ q: 'x', text: '很'.repeat(5000) });
  const r = compactToolResult(raw, 1200);
  assert.equal(r.truncated, true);
  const data = JSON.parse(r.text);
  assert.ok(data.text.length < 5000, '超长字符串被截短');
  assert.ok(data.text.endsWith('…[截断]'), '截断有标记');
  assert.equal(data.q, 'x');
}

// 顶格数组（根是数组）也能压缩且仍可解析
{
  const arr = [];
  for (let i = 0; i < 300; i++) arr.push({ name: 'row_' + i, v: 'y'.repeat(20) });
  const r = compactToolResult(JSON.stringify(arr), 2000);
  assert.equal(r.truncated, true);
  const data = JSON.parse(r.text);
  assert.ok(Array.isArray(data.items), '根数组包成 items');
  assert.ok(data.items.length >= 1 && data.items.length < 300);
  assert.equal(data.items[0].name, 'row_0');
  assert.ok(data._guard && data._guard.truncated === true);
}

// 非 JSON 文本：只能按长度截断并加标记
{
  const raw = '不'.repeat(2000);
  const r = compactToolResult(raw, 500);
  assert.equal(r.truncated, true);
  assert.ok(r.text.length <= 500);
  assert.ok(r.text.includes('已截断'));
}

// 单轮累计守卫：单条上限 6000、累计 24000；超出后返回明确提示而不是继续灌数据
{
  const guard = createTurnGuard();
  const big = makeHotOps(120);
  const a = guard.take(big);
  assert.equal(a.truncated, true);
  assert.ok(a.text.length <= TOOL_RESULT_CAP);
  assert.ok(a.remaining >= 0);
  let blocked = a;
  for (let i = 0; i < 12 && !blocked.text.includes('上限'); i++) blocked = guard.take(big);
  assert.equal(blocked.truncated, true);
  assert.ok(blocked.text.includes('上限'), '超累计上限时返回说明');
  assert.equal(JSON.parse(blocked.text).error !== undefined, true, '提示为合法 JSON');
  assert.equal(guard.used <= 24000 + 1, true, '累计用量不超过上限');
  guard.reset();
  assert.equal(guard.used, 0, 'reset 后可重新使用');
  const again = guard.take(JSON.stringify({ ok: true }));
  assert.equal(again.truncated, false, 'reset 后小结果原样通过');
}

console.log('test/agent/tool_result_guard.js 通过');
