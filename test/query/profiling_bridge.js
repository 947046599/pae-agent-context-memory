#!/usr/bin/env node
'use strict';

var pass = 0, fail = 0;
function ok(cond, msg) {
  if (cond) pass++;
  else { fail++; console.error('  ✗ ' + msg); }
}

var sources = {};
var originalProfiling = { get_overview: function () { return { model: '旧数据' }; } };
sources.profiling = originalProfiling;
var queryBus = {
  get: function (id) { return sources[id] || null; },
  register: function (id, api) { sources[id] = api; },
  unregister: function (id) { delete sources[id]; }
};
globalThis.PA = {
  group: { activeId: function () { return 'g1'; } },
  query: queryBus
};
globalThis.fetch = function (url, init) {
  var body = init && init.body ? JSON.parse(init.body) : null;
  var data = /\/profiling\/state$/.test(url)
    ? {
      ok: true,
      source: 'reference',
      source_version: 'v1',
      overview: { model: { id: 'm' } },
      cards: [],
      snapshot: {
        overview: { model: { id: 'm' }, layers: 12 },
        modules: { items: [{ key: 'MoE' }] },
        hot_ops: { ops: [{ name: 'current' }] },
        hot_ops_file: { ops: [{ name: 'file' }] },
        phase_timings: { nPrefill: 2 },
        chunk_modules: { 1: { items: [{ key: 'chunk-one' }] } }
      }
    }
    : { ok: true, result: { action: body.action, value: 42 } };
  return Promise.resolve({
    ok: true,
    json: function () { return Promise.resolve(data); }
  });
};

var api = require('../../frontend/query/profiling_bridge.js');

api.state('g1').then(function (state) {
  ok(state.source === 'reference' && state.source_version === 'v1', 'state 走桥 API');
  api.activate(state);
  var snapshot = queryBus.get('profiling');
  ok(snapshot.get_overview().layers === 12, 'Agent 同步读取桥侧概览快照');
  ok(snapshot.get_module_breakdown({ chunkK: 1 }).items[0].key === 'chunk-one', 'Agent 按 chunk 读取模块快照');
  ok(snapshot.get_hot_ops({ scope: 'file' }).ops[0].name === 'file', 'Agent 区分整卡与当前热算子');
  return api.get_hot_ops({ topN: 8 }, 'g1');
}).then(function (result) {
  ok(result.action === 'get_hot_ops' && result.value === 42, '详细查询走桥 API');
  api.clear();
  ok(queryBus.get('profiling') === originalProfiling, '清除桥上下文后恢复原查询源');
  console.log(fail ? ('FAIL ' + fail + '  pass ' + pass) : ('ok  ' + pass + ' pass'));
  process.exit(fail ? 1 : 0);
}).catch(function (error) {
  console.error(error);
  process.exit(1);
});
