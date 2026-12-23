// 快照视图：轻快照只带概要与前几条热算子；超预算时按顺序结构化缩减，保证始终是合法 JSON。
import assert from 'node:assert/strict';
import { LIGHT_HOT_OPS, lightenSnapshot, snapshotPromptJson } from '../../frontend/agent/src/snapshot_view.js';

function makeSnap(extra) {
  const base = {
    ready: true, group_id: 'g1', group_name: '组一', members: { profiling: true },
    overview: {
      name: 'GLM-5.3', form: 'full', confidence: 0.9, model: 'glm-5.3', layers: 92, stages: 3, chunks: 8,
      defaultCard: { key: 'rank0', label: 'rank0' },
      cardN: 8,
      cards: Array.from({ length: 12 }, (_, i) => ({ key: 'rank' + i, label: 'rank' + i, loaded: i < 2 })),
      currentScope: 'rank0', selection: { kind: 'file' }, warnings: ['w1'], rangeN: 3, phases: null,
    },
    devicePhases: { nPrefill: 2, nDecode: 3, prefillMean: 100, decodeMean: 50 },
    modules: { scope: 'current', items: Array.from({ length: 8 }, (_, i) => ({ key: 'm' + i, label: '模块' + i, dur: 100 - i, pct: 10, n: 1 })) },
    hotOps: { scope: 'current', nGroups: 20, totalDur: 1000, ops: Array.from({ length: 8 }, (_, i) => ({ name: 'op_' + i, shapes: 'shape' + i, count: 1, dur: 100 - i })) },
    hotOpsFile: { scope: 'file', nGroups: 30, totalDur: 2000, ops: Array.from({ length: 8 }, (_, i) => ({ name: 'file_op_' + i, shapes: 's', count: 1, dur: 50 })) },
    chunkModules: Array.from({ length: 6 }, (_, k) => ({ chunkK: k + 1, scope: 'chunk', total: 500, items: Array.from({ length: 8 }, (_, i) => ({ key: 'c' + i, label: '块' + i, dur: 10, pct: 1, n: 1 })) })),
    chunkModulesOmitted: 2,
  };
  return Object.assign(base, extra || {});
}

// 轻快照：去掉 chunk 明细与整文件热算子，热算子只留前 5，概要/模块保留
{
  const snap = makeSnap();
  const light = lightenSnapshot(snap);
  assert.equal(light.chunkModules, undefined, '不再带每个 chunk 的模块拆分');
  assert.equal(light.chunkModulesOmitted, undefined);
  assert.equal(light.hotOpsFile, undefined, '不再带整文件热算子');
  assert.equal(light.hotOps.ops.length, LIGHT_HOT_OPS, '热算子只留前 5');
  assert.equal(light.hotOps.ops[0].name, 'op_0', '保留靠前的（最耗时）');
  assert.equal(light.hotOps.nGroups, 20, '合计字段保留');
  assert.equal(light.overview.model, 'glm-5.3', '概要完整保留');
  assert.equal(light.modules.items.length, 8, '模块拆分保留');
  assert.ok(light.snapshotView && light.snapshotView.light === true, '标注为轻快照');
  assert.ok(light.snapshotView.note.includes('get_module_breakdown'), '告诉模型怎么取细节');
  assert.equal(snap.chunkModules.length, 6, '不修改原始快照对象');
  assert.equal(snap.hotOps.ops.length, 8);
}

// 超预算：按结构缩，JSON 始终合法，并记录省略了什么
{
  const snap = makeSnap();
  const big = JSON.stringify(snap);
  const cap = 1800;
  assert.ok(big.length > cap);
  const text = snapshotPromptJson(snap, cap);
  assert.ok(text.length <= cap, '不超预算');
  const data = JSON.parse(text);
  assert.equal(typeof data, 'object', '仍是合法 JSON');
  assert.equal(data.overview.model, 'glm-5.3', '关键概要没被切坏');
  assert.ok(Array.isArray(data.snapshotOmitted) && data.snapshotOmitted.length >= 1, '有省略记录');
  assert.ok(data.snapshotOmitted.some((x) => String(x).includes('hotOps') || String(x).includes('modules') || String(x).includes('cards')));
  assert.ok(data.hotOps.ops.length >= 1 && data.hotOps.ops.length <= LIGHT_HOT_OPS);
  assert.deepEqual(data.hotOps.ops.map((o) => o.name), data.hotOps.ops.map((o, i) => 'op_' + i), '仍是靠前的连续前缀');
}

// 很小预算：最终仍能解析（兜底压缩）
{
  const snap = makeSnap();
  const text = snapshotPromptJson(snap, 500);
  assert.ok(text.length <= 500);
  const data = JSON.parse(text);
  assert.equal(typeof data, 'object');
}

// 普通小快照不被改动
{
  const small = { ready: true, group_id: 'g', overview: { model: 'm', cards: [{ key: 'a', loaded: true }] }, hotOps: { ops: [{ name: 'x' }] } };
  const text = snapshotPromptJson(small, 14000);
  const data = JSON.parse(text);
  assert.equal(data.snapshotTruncated, undefined, '小快照不标截断');
  assert.equal(data.snapshotView, undefined, '没有可省略项就不加快照说明');
  assert.equal(data.overview.model, 'm');
}

console.log('test/agent/snapshot_view.js 通过');
