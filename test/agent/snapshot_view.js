// 快照状态卡：只给范围与版本，每轮很小；具体耗时/模块/热算子由工具按需查询。
import assert from 'node:assert/strict';
import { SNAPSHOT_BRIEF_CAP, snapshotBriefJson } from '../../frontend/agent/src/snapshot_view.js';

assert.equal(SNAPSHOT_BRIEF_CAP, 1200, '快照状态卡默认不超过 1200 字符');

function makeSnap(extra) {
  return Object.assign({
    ready: true, group_id: 'g1', group_name: '组一',
    members: { profiling: true }, missing: ['stats'], precision: { pdMode: 'mixed' },
    overview: {
      model: 'glm-5.3', layers: 92, stages: 3, chunks: 8,
      defaultCard: { key: 'rank0', label: 'rank0' },
      cardN: 8,
      cards: Array.from({ length: 8 }, (_, i) => ({ key: 'rank' + i, label: 'rank' + i, loaded: i < 2 })),
      currentScope: 'rank0', selection: { kind: 'file' },
    },
    devicePhases: { nPrefill: 2, nDecode: 3, prefillMean: 100, decodeMean: 50 },
    modules: { scope: 'current', items: Array.from({ length: 8 }, (_, i) => ({ key: 'm' + i, label: '模块' + i, dur: 100 })) },
    hotOps: { scope: 'current', nGroups: 20, totalDur: 1000, ops: Array.from({ length: 8 }, (_, i) => ({ name: 'op_' + i, dur: 100 })) },
    hotOpsFile: { ops: [{ name: 'file_op_0' }] },
    chunkModules: [{ chunkK: 1, items: [{ key: 'c0' }] }],
  }, extra || {});
}

{
  const snap = makeSnap();
  const text = snapshotBriefJson(snap, { version: 'sig-1' });
  assert.ok(text.length <= SNAPSHOT_BRIEF_CAP, '默认不超 1200 字符');
  const data = JSON.parse(text);
  assert.equal(data.ready, true);
  assert.equal(data.group_id, 'g1');
  assert.equal(data.group_name, '组一');
  assert.equal(data.model, 'glm-5.3');
  assert.equal(data.layers, 92);
  assert.equal(data.stages, 3);
  assert.equal(data.chunks, 8);
  assert.equal(data.cards, 8);
  assert.equal(data.defaultCard, 'rank0');
  assert.deepEqual(data.selection, { kind: 'file' });
  assert.deepEqual(data.members, { profiling: true });
  assert.deepEqual(data.missing, ['stats']);
  assert.match(data.version, /^[0-9a-f]{8}$/, '版本是短 hash');
  for (const key of ['hotOps', 'hotOpsFile', 'modules', 'chunkModules', 'devicePhases', 'overview']) {
    assert.equal(key in data, false, '状态卡不包含明细字段: ' + key);
  }
  assert.equal(snap.hotOps.ops.length, 8, '不修改原始快照对象');
  const same = JSON.parse(snapshotBriefJson(snap, { version: 'sig-1' }));
  const changed = JSON.parse(snapshotBriefJson(snap, { version: 'sig-2' }));
  assert.equal(same.version, data.version, '同一版本号 hash 稳定');
  assert.notEqual(changed.version, data.version, '数据版本变化 hash 变化');
}

// 没有数据组时只给极简状态
{
  const empty = JSON.parse(snapshotBriefJson({
    ready: false, error: '请先新建并选择数据组', group_id: null, missing: ['profiling'],
  }));
  assert.equal(empty.ready, false);
  assert.ok(empty.error.includes('数据组'));
  assert.deepEqual(empty.missing, ['profiling']);
  assert.equal(empty.overview, undefined);
}

// 预算很小时仍保证合法 JSON；超长组名也不会撑破
{
  const snap = makeSnap();
  const smallText = snapshotBriefJson(snap, { cap: 360, version: 'sig-1' });
  assert.ok(smallText.length <= 360, '小预算不超上限');
  const small = JSON.parse(smallText);
  assert.equal(typeof small, 'object');
  assert.equal(small.ready, true);

  const longName = snapshotBriefJson(makeSnap({ group_name: '很'.repeat(2000) }), { cap: 500, version: 'sig-1' });
  assert.ok(longName.length <= 500);
  assert.equal(typeof JSON.parse(longName), 'object');
}

console.log('test/agent/snapshot_view.js 通过');
