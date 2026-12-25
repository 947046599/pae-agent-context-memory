#!/usr/bin/env node
'use strict';

var pass = 0;
var fail = 0;

function ok(condition, message) {
  if (condition) pass++;
  else {
    fail++;
    console.error('  ✗ ' + message);
  }
}

function response(data, status) {
  return Promise.resolve({
    ok: (status || 200) < 400,
    status: status || 200,
    json: function () { return Promise.resolve(data); }
  });
}

var requests = [];
var largeMode = false;
var base = {
  list: function () { return response([{ id: 'old' }]); },
  getRecord: function () { return response({ id: 'old' }); },
  listSegKeys: function () { return response([]); },
  getSeg: function () { return response(null); },
  deleteDataset: function () { return response(); }
};
var fakeRoot = {
  PA: { store: base },
  fetch: function (url, init) {
    requests.push(url);
    if (url === '/local-api/health') return response({ ok: true, groups_api: 1 });
    if (url === '/local-api/groups') return response({ ok: true, active: 'group-a' });
    if (url === '/local-api/groups/group-a/profiling/store?snapshot=0') {
      return response({
        ok: true,
        source_version: 'v1',
        record: { id: 'group-a', name: '桥接数据', form: 'whole' },
        segment_keys: ['whole']
      });
    }
    if (url === '/local-api/groups/group-a/profiling/segment/whole') {
      return response({ ok: true, segment: { key: 'whole' } });
    }
    if (url === '/local-api/groups/group-a/profiling/segment/whole?full=1') {
      if (largeMode) {
        return response({
          ok: true,
          mode: 'paged',
          source_version: 'large-v1',
          segment: { key: 'whole', rows: undefined }
        });
      }
      return response({
        ok: true,
        mode: 'full',
        source_version: 'v1',
        segment: {
          key: 'whole',
          rows: [['Kernel', 2]],
          map: { names: ['Name', 'Duration'], index: { Name: 0, Duration: 1 } }
        }
      });
    }
    if (url === '/local-api/groups/group-a/profiling/segment/whole/page') {
      var pageBody = init && init.body ? JSON.parse(init.body) : {};
      return response({
        ok: true,
        source_version: pageBody.source_version,
        header: ['Name', 'Duration'],
        map: { names: ['Name', 'Duration'], index: { Name: 0, Duration: 1 } },
        rows: [['PageWideKernel', 3]],
        next_start: 1,
        has_more: false
      });
    }
    if (url === '/local-api/groups/group-a/profiling/segment/whole/aggregate') {
      return response({
        ok: true,
        source_version: 'large-v1',
        nRows: 900,
        groups: [{ name: 'Kernel', count: 900, durTotal: 9000 }],
        totals: { count: 900, durTotal: 9000 },
        present: [],
        cols: []
      });
    }
    return response({ ok: false, message: 'not found' }, 404);
  }
};

var bridge = require('../../frontend/query/profiling_store_bridge.js');
var store = bridge.install(fakeRoot);

store.list()
  .then(function (list) {
    ok(list.length === 1 && list[0].id === 'group-a', '列表来自当前桥侧数据组');
    return store.getRecord('group-a');
  })
  .then(function (record) {
    ok(record.name === '桥接数据', '记录使用桥侧 Profiling 元信息');
    return store.listSegKeys('group-a');
  })
  .then(function (keys) {
    ok(keys.length === 1 && keys[0] === 'pa:sg:group-a:whole', '分段键保持原页面格式');
    return store.getSeg('group-a', 'whole');
  })
  .then(function (segment) {
    ok(segment.key === 'whole' && !segment.rows, '首屏读取精简分段');
    return store.getFullSeg('group-a', 'whole');
  })
  .then(function (segment) {
    ok(segment.rows && segment.rows.length === 1, '明细按需读取完整分段');
    ok(segment.map.has('Name') && segment.map.get(segment.rows[0], 'Duration') === 2, '恢复桥接口无法传输的表头方法');
    largeMode = true;
    return store.getFullSeg('group-a', 'whole');
  })
  .then(function (segment) {
    ok(segment.__bridgePaged && !segment.rows, '大型分段不携带完整 rows');
    return store.getSegmentPage('group-a', 'whole', {
      source_version: segment.__bridgeSourceVersion,
      t0: 0,
      t1: 10,
      row_start: 0,
      limit: 20
    });
  })
  .then(function (page) {
    ok(page.rows.length === 1 && page.map.get(page.rows[0], 'Name') === 'PageWideKernel', '按视图读取分页并恢复表头方法');
    return store.getSegmentAggregate('group-a', 'whole', {
      source_version: 'large-v1',
      filter: ''
    });
  })
  .then(function (aggregate) {
    ok(aggregate.nRows === 900 && aggregate.groups.length === 1 && aggregate.rows === undefined, '整卡统计使用紧凑聚合回包');
    ok(requests.indexOf('/local-api/groups/group-a/profiling/store?snapshot=0') >= 0, '读取列表不重复计算 Agent 快照');
    ok(requests.indexOf('/local-api/groups/group-a/profiling/segment/whole?full=1') >= 0, '完整分段显式请求');
    console.log(fail ? ('FAIL ' + fail + '  pass ' + pass) : ('ok  ' + pass + ' pass'));
    process.exit(fail ? 1 : 0);
  })
  .catch(function (error) {
    console.error(error);
    process.exit(1);
  });
