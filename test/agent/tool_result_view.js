// 工具返回瘦身：默认只带关键字段和有限明细，数字精度不变；错误原样保留。
import assert from 'node:assert/strict';
import { slimToolResult } from '../../frontend/agent/src/tool_result_view.js';

assert.deepEqual(slimToolResult('unknown', { a: 1 }), { a: 1 });

// 概览：保留模型/阶段/默认卡；卡列表最多 16 张，ranges/warnings 限量并给总数
{
  const cards = Array.from({ length: 40 }, (_, i) => ({
    key: 'rank' + i, label: 'tp' + i, pp: 0, tp: 8, ep: 1,
    representative: i === 0, commOnly: i === 39, loaded: i < 4, noise: 'x'.repeat(100),
  }));
  const raw = {
    name: 'GLM-Mock', form: 'full', confidence: 0.9, model: 'glm-5.3-mock',
    layers: 61, stages: 3, chunks: 3, phases: { nPrefill: 2, nDecode: 3 },
    ranges: Array.from({ length: 12 }, (_, i) => ({ label: 'r' + i, layers: i + 1, noise: 'x' })),
    warnings: Array.from({ length: 10 }, (_, i) => 'w' + i),
    cards, defaultCard: { key: 'rank0', label: 'rank0' },
    currentScope: 'all', selection: { kind: 'file' }, noise: 'should-drop',
  };
  const out = slimToolResult('get_overview', raw);
  assert.equal(out.model, 'glm-5.3-mock');
  assert.equal(out.layers, 61);
  assert.equal(out.chunks, 3);
  assert.deepEqual(out.phases, { nPrefill: 2, nDecode: 3 });
  assert.equal(out.cardN, 40);
  assert.equal(out.cards.length, 16, '只带前 16 张卡');
  assert.equal(out.cardsOmitted, 24);
  assert.equal(out.cards[0].key, 'rank0');
  assert.equal('noise' in out.cards[0], false, '卡明细去掉无关字段');
  assert.equal(out.rangeN, 12);
  assert.equal(out.ranges.length, 6);
  assert.equal(out.warnings.length, 4);
  assert.equal(out.noise, undefined, '未知大字段不返回');
  assert.ok(JSON.stringify(out).length < JSON.stringify(raw).length);
}

// list_cards：最多 32 张，保留默认卡和关键字段
{
  const cards = Array.from({ length: 40 }, (_, i) => ({
    key: 'k' + i, label: 'L' + i, pp: 1, tp: 2, ep: 1, representative: i === 0, commOnly: false, loaded: true, noise: 'x',
  }));
  const out = slimToolResult('list_cards', { defaultCard: { key: 'k0', label: 'L0' }, cards });
  assert.equal(out.cards.length, 32);
  assert.equal(out.cardsOmitted, 8);
  assert.deepEqual(out.defaultCard, { key: 'k0', label: 'L0' });
  assert.equal('noise' in out.cards[0], false);
}

// 模块耗时：最多 12 个模块，保留精确 us/totalUs 和 card
{
  const items = Array.from({ length: 20 }, (_, i) => ({
    key: 'm' + i, label: '模块' + i, us: 1000 - i, dur: '1 ms', n: i + 1, pct: 10, extra: 'x',
  }));
  const raw = { scope: 'whole', card: { key: 'rank0', label: 'rank0', noise: 'x' }, cardKey: 'rank0', total: '100 ms', totalUs: 100000, items };
  const out = slimToolResult('get_module_breakdown', raw);
  assert.equal(out.totalUs, 100000);
  assert.deepEqual(out.card, { key: 'rank0', label: 'rank0' });
  assert.equal(out.items.length, 12);
  assert.equal(out.itemsOmitted, 8);
  assert.equal(out.items[0].us, 1000);
  assert.equal(out.items[0].pct, 10);
  assert.equal(out.items[0].extra, undefined);
}

// 热算子：去掉大 shape，只保留关键字段和数字；search/get_comm 共用
{
  const op = (i) => ({
    name: 'op' + i, shapes: 'shape' + i + ':' + 'x'.repeat(500), count: 3,
    durTotal: '41.2 ms', durUs: 41200 + i, avg: '13.7 ms', extra: 'x',
  });
  const raw = {
    scope: 'current', card: { key: 'rank0', label: 'rank0' }, cardKey: 'rank0',
    nGroups: 20, nRows: 100, totalDur: '45.2 ms', totalUs: 45200, ops: [op(0), op(1), op(2)], noise: 'x',
  };
  const out = slimToolResult('get_hot_ops', raw);
  assert.equal(out.totalUs, 45200);
  assert.equal(out.nGroups, 20);
  assert.equal(out.ops.length, 3);
  assert.equal(out.ops[0].durUs, 41200, '精确数字保留');
  assert.equal(out.ops[0].durTotal, '41.2 ms');
  assert.ok(out.ops[0].shapes.length <= 80, '长 shape 截短');
  assert.equal(out.ops[0].extra, undefined);
  assert.equal('noise' in out, false);
  assert.equal(slimToolResult('search_ops', raw).ops.length, 3);
  assert.equal(slimToolResult('get_comm', raw).ops.length, 3);
}

// 多卡对比：每卡 top 最多 3，保留 totalUs/commUs
{
  const cards = Array.from({ length: 8 }, (_, i) => ({
    card: 'rank' + i, cardKey: 'rank' + i, pp: 0, tp: 8, ep: 1, representative: i === 0,
    totalDur: '100 ms', totalUs: 100000 + i, nRows: 64, commDur: '1 ms', commUs: 1000 + i, commCount: 2,
    top: Array.from({ length: 5 }, (_, j) => ({ name: 'op' + j, shapes: 's' + 'x'.repeat(300), count: 2, durTotal: '1 ms', durUs: 1000, avg: '0.5 ms' })),
    noise: 'x',
  }));
  const out = slimToolResult('compare_cards', { n: 8, cards });
  assert.equal(out.n, 8);
  assert.equal(out.cards.length, 8);
  assert.equal(out.cards[3].totalUs, 100003);
  assert.equal(out.cards[3].commUs, 1003);
  assert.equal(out.cards[0].top.length, 3);
  assert.equal(out.cards[0].topOmitted, 2);
  assert.equal(out.cards[0].top[0].durUs, 1000);
  assert.equal(out.cards[0].noise, undefined);
  const more = slimToolResult('compare_cards', { n: 8, cards }, { topLimit: 5 });
  assert.equal(more.cards[0].top.length, 5, '显式 topLimit=5 时保留 5 条');
  assert.equal(more.cards[0].topOmitted, undefined);
}

// 按段快慢卡：保留摘要/最慢卡/排名；长排名与段明细限量
{
  const rank = (i) => ({
    card: 'rank' + i, cardKey: 'rank' + i, pp: 0, tp: 8, ep: 1, slowN: i, fastN: 0,
    slowPrefillN: i, slowDecodeN: 0, dragUs: i * 100, dragDur: '0.1 ms', appeared: i > 0,
    hostGapN: i, computeN: 0, waitN: 0, commN: 0, comparedN: 3,
  });
  const raw = {
    metric: 'passDur', closeRatio: 0.02, nCards: 40, nCompared: 3, nImbalanced: 3, nBalanced: 0,
    nSkipped: 0, nTie: 0, nHostGap: 2, nComputeKind: 1, nWaitKind: 0, nCommKind: 0,
    cause: 'hostGap', rotating: false, appeared: ['rank3'],
    worstDrag: { ...rank(3), dragUs: 12000, dragDur: '12 ms' },
    ranks: Array.from({ length: 40 }, (_, i) => rank(i)),
    worst: Array.from({ length: 12 }, (_, i) => ({ k: i + 1, phase: 'prefill', slow: 'rank3', fast: 'rank0', gapUs: 12000 - i, gapDur: '12 ms', kind: 'hostGap', dIdleUs: 9000, dComputeUs: 1000, dWaitUs: 0, dCommUs: 0 })),
    chunks: Array.from({ length: 20 }, (_, i) => ({ k: i + 1, phase: 'prefill', slow: 'rank3', fast: 'rank0', gapUs: 12000, gapDur: '12 ms', kind: 'hostGap' })),
    errors: [], note: 'kind=hostGap：慢卡空隙更大', noise: 'x',
  };
  const out = slimToolResult('compare_card_chunks', raw);
  assert.equal(out.cause, 'hostGap');
  assert.equal(out.worstDrag.dragUs, 12000);
  assert.equal(out.worstDrag.dragDur, '12 ms');
  assert.equal(out.ranks.length, 16);
  assert.equal(out.ranksOmitted, 24);
  assert.equal(out.worst.length, 6);
  assert.equal(out.worstOmitted, 6);
  assert.equal(out.chunks.length, 8);
  assert.equal(out.chunksOmitted, 12);
  assert.equal(out.noise, undefined);
}

// 错误原样保留核心字段，不带多余大字段
{
  const out = slimToolResult('get_hot_ops', { error: '请先挂载 Profiling', huge: 'x'.repeat(10000) });
  assert.equal(out.error, '请先挂载 Profiling');
  assert.equal(out.huge, undefined);
}

console.log('test/agent/tool_result_view.js 通过');
