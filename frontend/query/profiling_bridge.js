/* profiling_bridge.js — 桥接模式下的异步 Profiling 查询适配器。 */
(function (root) {
  'use strict';
  if (!root || typeof root !== 'object') return;

  function groupId(explicit) {
    if (explicit) return String(explicit);
    var g = root.PA && root.PA.group;
    return g && typeof g.activeId === 'function' ? g.activeId() : null;
  }

  function bridgeGroup(id) {
    var gid = groupId(id);
    if (!gid) return Promise.reject(new Error('请先选择数据组'));
    return Promise.resolve(gid);
  }

  function request(gid, suffix, options) {
    var fetcher = typeof root.fetch === 'function' ? root.fetch : fetch;
    var url = '/local-api/groups/' + encodeURIComponent(gid) + '/profiling/' + suffix;
    var init = Object.assign({ cache: 'no-store' }, options || {});
    init.headers = Object.assign({ 'content-type': 'application/json' }, init.headers || {});
    return fetcher(url, init).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok || data.ok === false) throw new Error(data.message || 'Profiling 桥侧查询失败');
        return data;
      });
    });
  }

  function query(action, args, group) {
    return bridgeGroup(group).then(function (gid) {
      return request(gid, 'query', {
        method: 'POST',
        body: JSON.stringify({ action: action, args: args || {} })
      }).then(function (data) { return data.result; });
    });
  }

  var originalProfiling = null;
  var snapshotFacade = null;

  function snapshotApi(snapshot, state) {
    return {
      get_overview: function () { return snapshot.overview || null; },
      get_module_breakdown: function (args) {
        var chunkK = args && args.chunkK;
        if (chunkK != null && snapshot.chunk_modules && snapshot.chunk_modules[chunkK]) {
          return snapshot.chunk_modules[chunkK];
        }
        return snapshot.modules || null;
      },
      get_hot_ops: function (args) {
        return args && args.scope === 'file'
          ? snapshot.hot_ops_file || null
          : snapshot.hot_ops || null;
      },
      get_phase_timings: function () { return snapshot.phase_timings || null; },
      list_cards: function () {
        return { cards: state.cards || (snapshot.overview && snapshot.overview.cards) || [] };
      }
    };
  }

  function activate(state) {
    var bus = root.PA && root.PA.query;
    if (!bus || !state || !state.snapshot) return null;
    var current = bus.get ? bus.get('profiling') : null;
    if (!snapshotFacade || current !== snapshotFacade) originalProfiling = current;
    snapshotFacade = snapshotApi(state.snapshot, state);
    if (bus.unregister) bus.unregister('profiling');
    if (bus.register) bus.register('profiling', snapshotFacade);
    return snapshotFacade;
  }

  function clear() {
    var bus = root.PA && root.PA.query;
    if (bus && snapshotFacade && (!bus.get || bus.get('profiling') === snapshotFacade)) {
      if (bus.unregister) bus.unregister('profiling');
      if (originalProfiling && bus.register) bus.register('profiling', originalProfiling);
    }
    originalProfiling = null;
    snapshotFacade = null;
  }

  var actions = [
    'get_overview',
    'get_module_breakdown',
    'get_hot_ops',
    'search_ops',
    'compare_chunks',
    'list_cards',
    'get_comm',
    'compare_cards',
    'compare_card_chunks',
    'get_op_instances',
    'align_op',
    'get_host_apis',
    'search_host_apis',
    'compare_host_apis'
  ];
  var api = {
    activate: activate,
    clear: clear,
    state: function (group) {
      return bridgeGroup(group).then(function (gid) {
        return request(gid, 'state');
      });
    }
  };
  actions.forEach(function (name) {
    api[name] = function (args, group) {
      return query(name, args, group);
    };
  });

  root.PA = root.PA || {};
  root.PA.profilingBridge = api;
  if (root.PA.query && typeof root.PA.query.register === 'function') {
    root.PA.query.register('profiling_bridge', api);
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis
  : typeof window !== 'undefined' ? window : this);
