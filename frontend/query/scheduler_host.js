/* scheduler_host.js — 工作台挂载调度三源：解析、IndexedDB、pae-query。
 * 懒加载 /vllm-scheduler/js/parser.js（不加载 app.js / demo-data.js）。
 */
(function (root) {
  'use strict';
  if (root.__paeSchedHost) return;
  root.__paeSchedHost = true;

  var bundle = { log: null, logP: null, logD: null, pdMode: 'colocated', plot: null, stats: null };
  var parserP = null;
  var storeP = null;
  var busy = false;
  var SLOT_LABELS = {
    log: '服务化日志',
    logP: 'P 节点日志',
    logD: 'D 节点日志',
    plot: '请求分布图',
    stats: '实测结果',
    pdMode: '部署形态'
  };

  function groupApi() { return root.PA && root.PA.group; }

  function activeGroupId() {
    var g = groupApi();
    return g && g.activeId ? g.activeId() : null;
  }

  function keyOf(slot, gid) {
    gid = gid || activeGroupId();
    if (!gid) return null;
    var g = groupApi();
    if (g && g.schedKey) return g.schedKey(gid, slot);
    return 'pa:g:' + gid + ':sched:' + slot;
  }

  function setWork(on) {
    busy = !!on;
    var g = groupApi();
    if (!g) return;
    if (on && g.beginWork) g.beginWork();
    else if (!on && g.endWork) g.endWork();
  }

  function loadScript(src) {
    var url = (root.paeUrl ? root.paeUrl(src) : src);
    return new Promise(function (res, rej) {
      if (document.querySelector('script[data-pae-engine="' + src + '"]')) { res(); return; }
      var s = document.createElement('script');
      s.src = url;
      s.async = false;
      s.setAttribute('data-pae-engine', src);
      s.onload = function () { res(); };
      s.onerror = function () { rej(new Error('加载失败 ' + src)); };
      document.head.appendChild(s);
    });
  }

  function loadParser() {
    if (root.VPP && typeof root.VPP.parseServiceLog === 'function') return Promise.resolve();
    if (parserP) return parserP;
    parserP = loadScript('/vllm-scheduler/js/parser.js');
    return parserP;
  }

  function loadStore() {
    if (root.PA && root.PA.store && typeof root.PA.store.kvGet === 'function') return Promise.resolve();
    if (storeP) return storeP;
    storeP = loadScript('/workload-analysis/js/store.js');
    return storeP;
  }

  function store() { return root.PA.store; }

  function emptyBundle() {
    return { log: null, logP: null, logD: null, pdMode: 'colocated', plot: null, stats: null };
  }

  function snapshot(action) {
    var disagg = bundle.pdMode === 'disagg';
    var hasAny = !!(bundle.log || bundle.logP || bundle.logD || bundle.plot || bundle.stats);
    var g = groupApi();
    var meta = g && g.snapshotMeta ? g.snapshotMeta() : null;
    return {
      type: 'pae-query',
      source: 'scheduler',
      action: action || (hasAny ? 'activated' : 'cleared'),
      ready: !!bundle.plot,
      pdMode: disagg ? 'disagg' : 'colocated',
      log: disagg ? null : bundle.log,
      logP: disagg ? bundle.logP : null,
      logD: disagg ? bundle.logD : null,
      // 形态无关视图:挂载时的形态与当前不一致时,日志会被上面的形态过滤藏进
      // 另一形态的槽(setPdMode 不迁移槽位),servicelog 源 get_context 用本字段兜底
      logAny: (disagg ? (bundle.logD || bundle.logP || bundle.log)
                      : (bundle.log || bundle.logD || bundle.logP)) || null,
      plot: bundle.plot,
      stats: bundle.stats,
      group_id: meta && meta.group_id || activeGroupId(),
      group_name: meta && meta.group_name || (g && g.activeName && g.activeName()) || ''
    };
  }

  function notify(action) {
    var meta = snapshot(action);
    try { window.dispatchEvent(new CustomEvent('pae-query', { detail: meta })); } catch (e) {}
    var frame = document.getElementById('frame-scheduler');
    if (frame && frame.contentWindow) {
      try { frame.contentWindow.postMessage(meta, window.location.origin); } catch (e) {}
    }
  }

  function setStatus(text, kind) {
    var host = root.PA && root.PA.host;
    if (host && typeof host.setImportStatus === 'function') {
      host.setImportStatus(text, kind);
      return;
    }
    var el = document.getElementById('schedMountStatus');
    if (!el) return;
    el.textContent = text || '';
    el.classList.remove('ok', 'bad');
    if (kind) el.classList.add(kind);
  }

  function uploadBridgeSource(file, slot) {
    var g = groupApi();
    if (!g || typeof g.uploadSource !== 'function') return Promise.resolve(null);
    return g.uploadSource(slot, file);
  }

  function markSlot(slot, name) {
    var cap = slot.charAt(0).toUpperCase() + slot.slice(1);
    var tag = document.getElementById('dzFileSched' + cap);
    var btn = document.getElementById('clearSched' + cap);
    if (name) {
      if (tag) { tag.textContent = '已导入：' + name; tag.hidden = false; }
      if (btn) btn.hidden = false;
    } else {
      if (tag) tag.hidden = true;
      if (btn) btn.hidden = true;
    }
  }

  function renderPdMode() {
    var disagg = bundle.pdMode === 'disagg';
    var col = document.getElementById('schedLogColocated');
    var dis = document.getElementById('schedLogDisagg');
    if (col) col.hidden = disagg;
    if (dis) dis.hidden = !disagg;
    document.querySelectorAll('input[name="schedPdMode"]').forEach(function (r) {
      r.checked = r.value === (disagg ? 'disagg' : 'colocated');
    });
  }

  function renderUi() {
    markSlot('log', bundle.log && bundle.log.name);
    markSlot('logP', bundle.logP && bundle.logP.name);
    markSlot('logD', bundle.logD && bundle.logD.name);
    markSlot('plot', bundle.plot && bundle.plot.name);
    markSlot('stats', bundle.stats && bundle.stats.name);
    renderPdMode();
  }

  function rememberSlot(slot, val) {
    var g = groupApi();
    var gid = activeGroupId();
    if (!g || !gid || !g.patchMembers) return Promise.resolve();
    var patch = { scheduler: {} };
    if (slot === 'pdMode') patch.scheduler.pdMode = val || 'colocated';
    else patch.scheduler[slot] = val && val.name ? val.name : null;
    return g.patchMembers(gid, patch);
  }

  function persistStatus(slot, val) {
    if (slot === 'pdMode') {
      setStatus('部署形态：' + (val === 'disagg' ? 'PD分离' : 'PD混部'), 'ok');
      return;
    }
    if (val) {
      var extra = (slot === 'plot' && val.nParsed != null) ? '（' + val.nParsed + ' 请求）' : '';
      setStatus('已添加' + (SLOT_LABELS[slot] || slot) + '：本地文件「' + val.name + '」' + extra, 'ok');
    } else {
      setStatus('已移除' + (SLOT_LABELS[slot] || slot), 'ok');
    }
  }

  function persist(slot, val, action) {
    var k = keyOf(slot);
    if (!k) {
      setStatus('请先新建数据组', 'bad');
      return Promise.resolve();
    }
    return loadStore().then(function () {
      if (val) return store().kvSet(k, val);
      return store().kvDel(k);
    }).then(function () {
      bundle[slot] = slot === 'pdMode' ? (val || 'colocated') : (val || null);
      return rememberSlot(slot, val);
    }).then(function () {
      notify(action || (val ? 'activated' : 'cleared'));
      renderUi();
      persistStatus(slot, val);
    });
  }

  function confirmOverwrite(slot) {
    if (slot === 'pdMode') return true;
    if (!bundle[slot] || !bundle[slot].name) return true;
    var msg = '本组已挂载「' + bundle[slot].name + '」（' + (SLOT_LABELS[slot] || slot) + '），覆盖后不可恢复。继续？';
    var g = groupApi();
    if (g && g.confirm) return g.confirm(msg);
    return window.confirm(msg);
  }

  function readText(file) {
    return new Promise(function (res, rej) {
      var rd = new FileReader();
      rd.onload = function () { res(rd.result); };
      rd.onerror = function () { rej(new Error('读取失败')); };
      rd.readAsText(file);
    });
  }

  function ingestLog(file, slot) {
    if (!file) return Promise.resolve();
    if (!activeGroupId()) { setStatus('请先新建数据组', 'bad'); return Promise.resolve(); }
    if (busy) return Promise.resolve();
    slot = slot || (bundle.pdMode === 'disagg' ? 'logP' : 'log');
    if (!confirmOverwrite(slot)) return Promise.resolve();
    setWork(true);
    var label = SLOT_LABELS[slot] || '服务化日志';
    setStatus('正在解析本地文件「' + file.name + '」（' + label + '）…');
    return uploadBridgeSource(file, slot).then(function () { return loadParser(); }).then(function () { return readText(file); }).then(function (text) {
      var r = root.VPP.parseServiceLog(text);
      var keys = Object.keys((r && r.found) || {});
      if (!keys.length) throw new Error('未识别到服务化参数（需要包含 max_num_batched_tokens 等行的启动日志）');
      return persist(slot, { name: file.name, found: r.found, stats: r.stats, role: slot === 'logP' ? 'P' : (slot === 'logD' ? 'D' : 'mixed') }, 'activated');
    }).catch(function (err) {
      setStatus('本地文件「' + file.name + '」：' + ((err && err.message) || err), 'bad');
    }).finally(function () { setWork(false); });
  }

  function setPdMode(mode) {
    var next = mode === 'disagg' ? 'disagg' : 'colocated';
    bundle.pdMode = next;
    return persist('pdMode', next, 'activated');
  }

  function ingestPlot(file) {
    if (!file) return Promise.resolve();
    if (!activeGroupId()) { setStatus('请先新建数据组', 'bad'); return Promise.resolve(); }
    if (busy) return Promise.resolve();
    if (/\.(png|jpe?g|gif|bmp|webp|svg)$/i.test(file.name) || (file.type && /^image\//.test(file.type))) {
      setStatus('本地文件「' + file.name + '」：请求分布图需要 aisbench 导出的 Plotly HTML（图片无法解析）', 'bad');
      return Promise.resolve();
    }
    if (!confirmOverwrite('plot')) return Promise.resolve();
    setWork(true);
    setStatus('正在解析本地文件「' + file.name + '」…');
    return uploadBridgeSource(file, 'plot').then(function () { return loadParser(); }).then(function () { return readText(file); }).then(function (text) {
      var r = root.VPP.parseAisbenchHtml(text);
      if (!r || !r.requests || !r.requests.length) throw new Error('未解析到请求');
      return persist('plot', {
        name: file.name,
        requests: r.requests,
        conc: r.conc || [],
        nParsed: r.nParsed != null ? r.nParsed : r.requests.length
      }, 'activated');
    }).catch(function (err) {
      setStatus('本地文件「' + file.name + '」：' + ((err && err.message) || err), 'bad');
    }).finally(function () { setWork(false); });
  }

  function ingestStats(file) {
    if (!file) return Promise.resolve();
    if (!activeGroupId()) { setStatus('请先新建数据组', 'bad'); return Promise.resolve(); }
    if (busy) return Promise.resolve();
    if (/\.(png|jpe?g|gif|bmp|webp|svg)$/i.test(file.name) || (file.type && /^image\//.test(file.type))) {
      setStatus('本地文件「' + file.name + '」：图片无法提取数值（无 OCR），请保存为文本后挂载', 'bad');
      return Promise.resolve();
    }
    if (!confirmOverwrite('stats')) return Promise.resolve();
    setWork(true);
    setStatus('正在解析本地文件「' + file.name + '」…');
    return uploadBridgeSource(file, 'stats').then(function () { return loadParser(); }).then(function () { return readText(file); }).then(function (text) {
      var st = root.VPP.parseAisbenchText(text);
      if (!st) throw new Error('未识别到 aisbench 实测统计（打屏表 / 汇总表 / markdown / 键值行）');
      return persist('stats', { name: file.name, data: st }, 'activated');
    }).catch(function (err) {
      setStatus('本地文件「' + file.name + '」：' + ((err && err.message) || err), 'bad');
    }).finally(function () { setWork(false); });
  }

  function clearSlot(slot) {
    if (slot === 'pdMode') return persist(slot, null, 'cleared');
    var g = groupApi();
    var gid = activeGroupId();
    var removed = g && gid && typeof g.removeSource === 'function'
      ? g.removeSource(gid, slot)
      : Promise.resolve(null);
    return removed.then(function () {
      return persist(slot, null, 'cleared');
    }).catch(function (error) {
      setStatus('移除失败：' + ((error && error.message) || error), 'bad');
      return null;
    });
  }

  function setupDrop(dropId, fileId, handler) {
    var dropEl = document.getElementById(dropId);
    var fileEl = document.getElementById(fileId);
    if (!dropEl || !fileEl || dropEl.getAttribute('data-pae-bound')) return;
    dropEl.setAttribute('data-pae-bound', '1');
    dropEl.addEventListener('click', function (e) {
      if (e.target && e.target.closest && e.target.closest('.dzClear')) return;
      fileEl.click();
    });
    fileEl.addEventListener('change', function () {
      if (fileEl.files && fileEl.files[0]) handler(fileEl.files[0]);
      fileEl.value = '';
    });
    ['dragover', 'dragenter'].forEach(function (ev) {
      dropEl.addEventListener(ev, function (e) { e.preventDefault(); dropEl.classList.add('over'); });
    });
    ['dragleave', 'drop'].forEach(function (ev) {
      dropEl.addEventListener(ev, function (e) { e.preventDefault(); dropEl.classList.remove('over'); });
    });
    dropEl.addEventListener('drop', function (e) {
      var fs = e.dataTransfer && e.dataTransfer.files;
      if (fs && fs[0]) handler(fs[0]);
    });
  }

  function insertMountFromHtml(html) {
    var tmp = document.createElement('div');
    tmp.innerHTML = html;
    var home = document.getElementById('view-home');
    if (!document.getElementById('groupBar')) {
      var bar = tmp.querySelector('#groupBar');
      if (bar && home) {
        var hero = home.querySelector('.home-hero');
        if (hero && hero.nextSibling) home.insertBefore(bar, hero.nextSibling);
        else if (hero) home.appendChild(bar);
      }
    }
    if (document.getElementById('homeMountSched')) return true;
    var after = document.getElementById('homeMount');
    if (!after || !after.parentNode) return false;
    var fresh = tmp.querySelector('#homeMountSched');
    if (!fresh) return false;
    after.parentNode.insertBefore(fresh, after.nextSibling);
    if (!after.parentNode.classList.contains('home-mounts')) {
      var row = document.createElement('div');
      row.className = 'home-mounts';
      row.id = 'homeMounts';
      after.parentNode.insertBefore(row, after);
      row.appendChild(after);
      row.appendChild(fresh);
    }
    return !!document.getElementById('homeMountSched');
  }

  function ensureMountDom() {
    if (document.getElementById('homeMountSched') && document.getElementById('groupBar')) {
      return Promise.resolve(true);
    }
    return fetch((root.paeUrl ? root.paeUrl('/shell/index.html') : '/shell/index.html'), { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error('shell html');
      return r.text();
    }).then(function (text) {
      var m = /<body[^>]*>([\s\S]*)<\/body>/i.exec(text);
      var inner = m ? m[1] : text;
      inner = inner.replace(/<script\b[\s\S]*?<\/script>/gi, '');
      return insertMountFromHtml(inner);
    }).catch(function () { return !!document.getElementById('homeMountSched'); });
  }

  function bindUi() {
    return ensureMountDom().then(function () {
      var box = document.getElementById('homeMountSched');
      if (!box) return;
      if (box.getAttribute('data-pae-bound')) { renderUi(); return; }
      box.setAttribute('data-pae-bound', '1');
      setupDrop('dropSchedLog', 'fileSchedLog', ingestLog);
      setupDrop('dropSchedLogP', 'fileSchedLogP', function (f) { ingestLog(f, 'logP'); });
      setupDrop('dropSchedLogD', 'fileSchedLogD', function (f) { ingestLog(f, 'logD'); });
      setupDrop('dropSchedPlot', 'fileSchedPlot', ingestPlot);
      setupDrop('dropSchedStats', 'fileSchedStats', ingestStats);
      function bindClear(id, slot) {
        var btn = document.getElementById(id);
        if (!btn || btn.getAttribute('data-pae-bound')) return;
        btn.setAttribute('data-pae-bound', '1');
        btn.addEventListener('click', function (e) {
          e.stopPropagation();
          clearSlot(slot);
        });
      }
      bindClear('clearSchedLog', 'log');
      bindClear('clearSchedLogP', 'logP');
      bindClear('clearSchedLogD', 'logD');
      bindClear('clearSchedPlot', 'plot');
      bindClear('clearSchedStats', 'stats');
      document.querySelectorAll('input[name="schedPdMode"]').forEach(function (r) {
        if (r.getAttribute('data-pae-bound')) return;
        r.setAttribute('data-pae-bound', '1');
        r.addEventListener('change', function () { if (r.checked) setPdMode(r.value); });
      });
      renderUi();
    });
  }

  function loadGroup(gid) {
    bundle = emptyBundle();
    if (!gid) {
      renderUi();
      notify('cleared');
      return Promise.resolve(snapshot('cleared'));
    }
    return loadStore().then(function () {
      return Promise.all([
        store().kvGet(keyOf('log', gid)),
        store().kvGet(keyOf('plot', gid)),
        store().kvGet(keyOf('stats', gid)),
        store().kvGet(keyOf('logP', gid)),
        store().kvGet(keyOf('logD', gid)),
        store().kvGet(keyOf('pdMode', gid))
      ]);
    }).then(function (vals) {
      bundle.log = vals[0] || null;
      bundle.plot = vals[1] || null;
      bundle.stats = vals[2] || null;
      bundle.logP = vals[3] || null;
      bundle.logD = vals[4] || null;
      bundle.pdMode = vals[5] === 'disagg' ? 'disagg' : 'colocated';
      renderUi();
      notify(bundle.log || bundle.logP || bundle.logD || bundle.plot || bundle.stats ? 'activated' : 'cleared');
      return snapshot();
    }).catch(function () {
      renderUi();
      notify('cleared');
      return snapshot('cleared');
    });
  }

  function restore() {
    return loadGroup(activeGroupId());
  }

  function servicelogGetContext() {
    try {
      var map = root.PA && root.PA.servicelogMap;
      if (!map || typeof map.contextFromSnapshot !== 'function') {
        return { ready: false, params: null };
      }
      return map.contextFromSnapshot(snapshot());
    } catch (e) {
      return { ready: false, params: null };
    }
  }

  var servicelogApi = { get_context: servicelogGetContext };

  root.PA = root.PA || {};
  root.PA.schedHost = {
    bindUi: bindUi,
    restore: restore,
    loadGroup: loadGroup,
    notify: function () { notify(); },
    current: function () { return snapshot(); },
    ingestLog: ingestLog,
    ingestPlot: ingestPlot,
    ingestStats: ingestStats,
    clearSlot: clearSlot
  };
  root.PA.servicelog = servicelogApi;
  if (root.PA.query && typeof root.PA.query.register === 'function') {
    root.PA.query.register('servicelog', servicelogApi);
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
