// 模型偶尔把可选的卡参数写成字符串 "null" / "undefined"，这里验证归一化后的参数不会再拿它去找卡。
import assert from 'node:assert/strict';
import { normalizeCardSpec, normalizeCardArgs } from '../../frontend/agent/src/card_arg.js';

assert.equal(normalizeCardSpec('null'), null, '字符串 "null" 应归一为 null');
assert.equal(normalizeCardSpec('NULL'), null, '大小写不敏感');
assert.equal(normalizeCardSpec(' undefined '), null, '首尾空格不影响判断');
assert.equal(normalizeCardSpec(''), null, '空字符串视为未传');
assert.equal(normalizeCardSpec(null), null, 'null 原样返回');
assert.equal(normalizeCardSpec(undefined), null, 'undefined 归一为 null');
assert.equal(normalizeCardSpec('rank0'), 'rank0', '真实卡名原样保留');
assert.equal(normalizeCardSpec(3), 3, '数字（rank 号 / chunk 号）原样保留');

const args = normalizeCardArgs({ card: 'null', a: 'undefined', cards: ['rank0', 'null', 'rank1'], q: 'hcom', topN: 5 });
assert.deepEqual(args.card, null, 'args.card 归一');
assert.deepEqual(args.a, null, 'args.a 归一');
assert.deepEqual(args.cards, ['rank0', 'rank1'], 'cards 里的 null 字符串被剔除');
assert.deepEqual(args.q, 'hcom', '其他字段不动');
assert.deepEqual(args.topN, 5, '数字字段不动');

assert.deepEqual(normalizeCardArgs(null), {}, '空入参返回空对象');
assert.deepEqual(normalizeCardArgs({ cards: 'null' }).cards, null, 'cards 本身写成 "null" 也归一');

console.log('test/agent/card_arg.js 通过');
