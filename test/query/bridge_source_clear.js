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

var order = [];
var statuses = [];
var removeFails = false;
var fakeElement = {
  style: {},
  setAttribute: function () {},
  addEventListener: function () {}
};

globalThis.window = {
  location: { origin: 'http://127.0.0.1:8790' },
  dispatchEvent: function () {},
  addEventListener: function () {}
};
globalThis.document = {
  readyState: 'complete',
  documentElement: {},
  getElementById: function () { return null; },
  querySelector: function () { return null; },
  querySelectorAll: function () { return []; },
  createElement: function () { return Object.assign({}, fakeElement); },
  addEventListener: function () {},
  head: { appendChild: function () {} },
  body: { appendChild: function () {} }
};
globalThis.MutationObserver = function () {
  this.observe = function () {};
  this.disconnect = function () {};
};
globalThis.PA = {
  host: {
    setImportStatus: function (message, kind) { statuses.push([message, kind]); }
  },
  query: { register: function () {} },
  store: {
    kvGet: function () { return Promise.resolve(null); },
    kvDel: function (key) {
      order.push('cache:' + key.split(':').pop());
      return Promise.resolve();
    }
  },
  group: {
    activeId: function () { return 'g1'; },
    activeName: function () { return '测试组'; },
    schedKey: function (gid, slot) { return 'pa:g:' + gid + ':sched:' + slot; },
    hostKey: function (gid) { return 'pa:g:' + gid + ':host:trace'; },
    snapshotMeta: function () {
      return { group_id: 'g1', group_name: '测试组', members: {}, missing: [] };
    },
    removeSource: function (gid, slot) {
      order.push('remove:' + gid + ':' + slot);
      if (removeFails) return Promise.reject(new Error('桥侧移除失败'));
      return Promise.resolve({});
    },
    patchMembers: function () { return Promise.resolve({}); },
    renderBoard: function () {}
  }
};

require('../../frontend/query/scheduler_host.js');
require('../../frontend/query/host_host.js');

globalThis.PA.schedHost.clearSlot('log')
  .then(function () {
    ok(order[0] === 'remove:g1:log' && order[1] === 'cache:log', '调度源先卸载桥挂载再清浏览器缓存');
    order = [];
    return globalThis.PA.hostTrace.clear();
  })
  .then(function () {
    ok(order[0] === 'remove:g1:host' && order[1] === 'cache:trace', 'Host 源先卸载桥挂载再清浏览器缓存');
    order = [];
    removeFails = true;
    statuses = [];
    return globalThis.PA.schedHost.clearSlot('plot');
  })
  .then(function () {
    ok(order.indexOf('cache:plot') < 0, '桥侧卸载失败时不能先清浏览器缓存');
    ok(statuses.some(function (entry) {
      return entry[0].indexOf('桥侧移除失败') >= 0 && entry[1] === 'bad';
    }), '桥侧卸载失败会返回可读错误');
    console.log(fail ? ('FAIL ' + fail + '  pass ' + pass) : ('ok  ' + pass + ' pass'));
    process.exit(fail ? 1 : 0);
  })
  .catch(function (error) {
    console.error(error);
    process.exit(1);
  });
