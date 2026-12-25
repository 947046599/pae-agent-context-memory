/* 桥接模式下将原 Profiling store 接口接到用户电脑上的本地桥。 */
(function (root, factory) {
  var api = factory(root);
  if (root && root.PA && root.PA.store) api.install(root);
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function (root) {
  'use strict';

  function requestJson(owner, url, options) {
    var fetcher = owner && owner.fetch;
    if (typeof fetcher !== 'function') return Promise.reject(new Error('浏览器不支持 fetch'));
    var init = Object.assign({ cache: 'no-store' }, options || {});
    return fetcher(url, init).then(function (response) {
      return response.json().catch(function () { return {}; }).then(function (payload) {
        if (!response.ok || payload.ok === false) {
          throw new Error(payload.message || payload.error || '本地数据桥请求失败');
        }
        return payload;
      });
    });
  }

  function detectBridge(owner) {
    return requestJson(owner, '/local-api/health')
      .then(function (health) { return health.groups_api === 1; })
      .catch(function () { return false; });
  }

  function activeGroup(owner) {
    return requestJson(owner, '/local-api/groups').then(function (payload) {
      return payload.active ? String(payload.active) : null;
    });
  }

  function loadStore(owner, id, includeSnapshot) {
    var target = id ? Promise.resolve(String(id)) : activeGroup(owner);
    return target.then(function (groupId) {
      if (!groupId) return null;
      var suffix = includeSnapshot ? '' : '?snapshot=0';
      return requestJson(
        owner,
        '/local-api/groups/' + encodeURIComponent(groupId) + '/profiling/store' + suffix
      );
    });
  }

  function listMeta(payload) {
    if (!payload || !payload.record) return [];
    var record = payload.record;
    return [{
      id: record.id,
      name: record.name || record.id,
      form: record.form,
      createdAt: record.createdAt || 0,
      modelId: record.model ? record.model.id : null,
      layers: record.layers,
      confidence: record.confidence
    }];
  }

  function hydrateMap(header) {
    if (!header || typeof header.has === 'function') return header;
    var index = header.index && typeof header.index === 'object' ? header.index : {};
    function column(key) {
      return Object.prototype.hasOwnProperty.call(index, key) ? index[key] : undefined;
    }
    header.get = function (row, key) {
      var ci = column(key);
      return ci === undefined ? undefined : row[ci];
    };
    header.getTrim = function (row, key) {
      var ci = column(key);
      if (ci === undefined) return undefined;
      if (row[ci] == null) return null;
      return String(row[ci]).trim();
    };
    header.has = function (key) { return column(key) !== undefined; };
    return header;
  }

  function hydrateSegment(segment) {
    if (segment && segment.map) hydrateMap(segment.map);
    return segment;
  }

  function install(owner) {
    if (!owner || !owner.PA || !owner.PA.store) {
      throw new Error('原页面 Profiling store 尚未加载');
    }
    if (owner.PA.store.__bridgeInstalled) return owner.PA.store;
    var base = owner.PA.store;
    var modePromise = null;
    var store = Object.create(base);

    function mode() {
      if (!modePromise) modePromise = detectBridge(owner);
      return modePromise;
    }

    function bridged(method, fallback) {
      return function () {
        var args = arguments;
        return mode().then(function (enabled) {
          return enabled ? method.apply(store, args) : fallback.apply(base, args);
        });
      };
    }

    store.list = bridged(function () {
      return loadStore(owner, null, false).then(listMeta).catch(function (error) {
        if (/未挂载|missing|Profiling/.test(error.message)) return [];
        throw error;
      });
    }, base.list);

    store.getRecord = bridged(function (id) {
      return loadStore(owner, id, false).then(function (payload) {
        return payload ? payload.record : null;
      });
    }, base.getRecord);

    store.listSegKeys = bridged(function (id) {
      return loadStore(owner, id, false).then(function (payload) {
        if (!payload) return [];
        return (payload.segment_keys || []).map(function (key) {
          return 'pa:sg:' + id + ':' + key;
        });
      });
    }, base.listSegKeys);

    store.getSeg = bridged(function (id, key) {
      return requestJson(
        owner,
        '/local-api/groups/' + encodeURIComponent(id) + '/profiling/segment/' + encodeURIComponent(key)
      ).then(function (payload) { return hydrateSegment(payload.segment) || null; });
    }, base.getSeg);

    store.getFullSeg = function (id, key) {
      return mode().then(function (enabled) {
        if (!enabled) return null;
        return requestJson(
          owner,
          '/local-api/groups/' + encodeURIComponent(id) + '/profiling/segment/' +
            encodeURIComponent(key) + '?full=1'
        ).then(function (payload) {
          var segment = hydrateSegment(payload.segment) || null;
          if (segment) {
            segment.__bridgeSourceVersion = payload.source_version || null;
            segment.__bridgePaged = payload.mode === 'paged';
          }
          return segment;
        });
      });
    };

    store.getSegmentPage = function (id, key, request) {
      return mode().then(function (enabled) {
        if (!enabled) return null;
        return requestJson(
          owner,
          '/local-api/groups/' + encodeURIComponent(id) + '/profiling/segment/' +
            encodeURIComponent(key) + '/page',
          { method: 'POST', body: JSON.stringify(request || {}) }
        ).then(function (payload) {
          payload.map = hydrateMap(payload.map);
          return payload;
        });
      });
    };

    store.getSegmentAggregate = function (id, key, request) {
      return mode().then(function (enabled) {
        if (!enabled) return null;
        return requestJson(
          owner,
          '/local-api/groups/' + encodeURIComponent(id) + '/profiling/segment/' +
            encodeURIComponent(key) + '/aggregate',
          { method: 'POST', body: JSON.stringify(request || {}) }
        );
      });
    };

    store.deleteDataset = bridged(function (id) {
      return requestJson(
        owner,
        '/local-api/groups/' + encodeURIComponent(id) + '/mount/profiling',
        { method: 'DELETE' }
      );
    }, base.deleteDataset);

    store.bridgeMode = mode;
    store.__bridgeInstalled = true;
    owner.PA.store = store;
    return store;
  }

  return { install: install };
});
