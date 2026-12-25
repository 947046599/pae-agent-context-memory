/* group_host.js — 一组一框；+ 紧挨右侧一格；添加数据源用弹窗。 */
(function (root) {
  'use strict';
  function attachApi() {
    var g = root.PA && root.PA.group;
    var prev = root.__paeGroupHostApi;
    if (!g || !prev) return g;
    g.bindUi = prev.bindUi;
    g.restore = prev.restore;
    g.applyActive = prev.applyActive;
    g.syncBusy = prev.syncBusy;
    g.loadStore = prev.loadStore;
    g.renderBoard = prev.renderBoard;
    return g;
  }
  if (root.__paeGroupHost) {
    attachApi();
    return;
  }
  root.__paeGroupHost = true;

  var SOURCES = [
    {
      id: 'profiling', label: 'Profiling 目录', file: false,
      hint: '选含 ASCEND_PROFILER_OUTPUT 的整模型目录；多卡时选含多个 dp*_pp*_tp*_…_rank*_…_ascend_pt 子目录的那一层（不要选更上一层无关父目录，也不要选进 ASCEND_PROFILER_OUTPUT 里面）。'
    },
    {
      id: 'log', label: '服务化日志', file: 'fileSchedLog',
      hint: 'vLLM / vLLM-Ascend 启动完整日志（.log / .txt，需含 max_num_batched_tokens 等行）。PD 分离时在形态切换后分别挂 P/D 节点日志。'
    },
    {
      id: 'plot', label: '请求分布图', file: 'fileSchedPlot',
      hint: 'aisbench 导出的 Plotly HTML（.html / .htm）。截图或图片无法解析。'
    },
    {
      id: 'stats', label: '实测结果', file: 'fileSchedStats',
      hint: 'aisbench 打屏 / 汇总文本（.log / .md / .txt）。不要用图片。'
    },
    {
      id: 'host', label: 'Host CPU 文件', file: false,
      hint: '精确选择单个文件：cpu_trace_all / ftrace，或已解析的 .xlsx / .csv。建议采集时长大于 1 秒。文件过大时（超过 1GB）解析较久，可能超过 1 分钟。'
    }
  ];
  var SHORT = { profiling: 'Profiling', log: '服务化日志', plot: '请求分布图', stats: '实测结果', host: 'Host 文件' };
  var modalOnClose = null;
  var boardSeq = 0;

  function $(id) { return document.getElementById(id); }
  function api() { return root.PA && root.PA.group; }

  function memberValue(rec, id) {
    var m = rec && rec.members;
    if (!m) return null;
    if (id === 'profiling') return rec._profName || m.profiling || null;
    if (id === 'host') return m.host || null;
    return (m.scheduler && m.scheduler[id]) || null;
  }

  function sourceCount(rec) {
    var n = 0;
    SOURCES.forEach(function (src) { if (memberValue(rec, src.id)) n += 1; });
    return n;
  }

  function setAgentScope(rec) {
    var agent = root.PA && root.PA.agent;
    var label = rec && rec.name ? rec.name : '';
    if (agent && agent.setScope) agent.setScope(label);
    if (agent && agent.setReady) agent.setReady(!!(rec && rec.members && rec.members.profiling));
  }

  function loadRecs() {
    var g = api();
    if (!g || !g.list) return Promise.resolve([]);
    // list() 会立刻读 IndexedDB。首页绘制时 store.js 往往还没进来，
    // 同步抛错会让 MutationObserver 停不下来，同一条错误反复出现。
    var storeReady = root.PA && root.PA.store && typeof root.PA.store.kvGet === 'function';
    var ready = storeReady ? Promise.resolve() : ensureStore();
    return ready.then(function () {
      return g.list();
    }).then(function (ls) {
      return Promise.all((ls || []).map(function (meta) {
        return g.get(meta.id).then(function (rec) {
          rec = rec || { id: meta.id, name: meta.name, members: g.emptyMembers ? g.emptyMembers() : {} };
          var ds = rec.members && rec.members.profiling;
          if (ds) rec._profName = ds;
          if (!ds || !root.PA.store || !root.PA.store.getMeta) return rec;
          return root.PA.store.getMeta(ds).then(function (m) {
            rec._profName = (m && m.name) || ds;
            return rec;
          }).catch(function () {
            rec._profName = ds;
            return rec;
          });
        });
      }));
    }).catch(function () { return []; });
  }

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null && text !== '') n.textContent = text;
    return n;
  }

  function closeModal() {
    var box = $('groupModal');
    if (box) box.hidden = true;
    var body = $('groupModalBody');
    var acts = $('groupModalActions');
    if (body) body.textContent = '';
    if (acts) acts.textContent = '';
    if (typeof modalOnClose === 'function') {
      var fn = modalOnClose;
      modalOnClose = null;
      fn();
    }
    modalOnClose = null;
  }

  function openModal(title, build) {
    var wrap = $('groupModal');
    var h = $('groupModalTitle');
    var body = $('groupModalBody');
    var acts = $('groupModalActions');
    if (!wrap || !h || !body || !acts) return;
    h.textContent = title || '';
    body.textContent = '';
    acts.textContent = '';
    modalOnClose = null;
    build(body, acts);
    wrap.hidden = false;
    var focus = wrap.querySelector('input, button');
    if (focus && focus.focus) setTimeout(function () { focus.focus(); }, 0);
  }

  function addModalBtn(acts, label, cls, fn) {
    var b = el('button', cls || '', label);
    b.type = 'button';
    b.onclick = fn;
    acts.appendChild(b);
    return b;
  }

  function renderCard(rec, busy) {
    var g = api();
    var active = g && g.activeId && rec.id === g.activeId();
    var card = el('article', 'home-group-card' + (active ? ' is-on' : '') + (busy ? ' is-busy' : ''));
    card.setAttribute('data-group-id', rec.id);

    var head = el('div', 'home-group-card-head');
    var title = el('h2', '', rec.name || rec.id);
    title.title = '点击重命名';
    title.onclick = function (e) {
      e.stopPropagation();
      onRename(rec.id, rec.name);
    };
    head.appendChild(title);
    if (active) head.appendChild(el('span', 'badge', '当前'));
    var bDel = el('button', '', '✕');
    bDel.type = 'button';
    bDel.title = '删除数据组';
    bDel.setAttribute('aria-label', '删除数据组');
    bDel.onclick = function (e) {
      e.stopPropagation();
      onDelete(rec.id, rec.name);
    };
    head.appendChild(bDel);
    card.appendChild(head);

    var list = el('div', 'home-group-sources');
    var nSrc = 0;
    SOURCES.forEach(function (src) {
      var val = memberValue(rec, src.id);
      if (!val) return;
      nSrc += 1;
      var row = el('div', 'home-group-source');
      row.appendChild(el('b', '', SHORT[src.id] || src.label));
      row.appendChild(el('span', '', String(val)));
      var rm = el('button', '', '✕');
      rm.type = 'button';
      rm.title = '从本组移除';
      rm.onclick = function (e) {
        e.stopPropagation();
        onRemoveSource(rec.id, src.id, val);
      };
      row.appendChild(rm);
      list.appendChild(row);
    });
    if (!nSrc) list.appendChild(el('p', 'home-group-empty', '还没有数据源'));
    card.appendChild(list);

    var addWrap = el('div', 'home-group-add-src');
    var full = nSrc >= SOURCES.length;
    var addBtn = el('button', '', full ? '数据源已满' : '+ 添加数据源');
    addBtn.type = 'button';
    addBtn.disabled = !!busy || full;
    addBtn.onclick = function (e) {
      e.stopPropagation();
      if (busy || full) return;
      openAddSource(rec);
    };
    addWrap.appendChild(addBtn);
    card.appendChild(addWrap);

    card.addEventListener('click', function (e) {
      if (e.target.closest && e.target.closest('button')) return;
      onSelect(rec.id);
    });
    return card;
  }

  function renderBoard() {
    var g = api();
    var track = $('groupCards');
    var hint = $('groupHint');
    var bar = $('groupBar');
    if (!track) return Promise.resolve();
    var busy = !!(g && g.isBusy && g.isBusy());
    if (bar) bar.classList.toggle('is-busy', busy);
    var add = $('btnGroupNew');
    if (add) add.disabled = busy;
    var seq = ++boardSeq;
    return loadRecs().then(function (recs) {
      if (seq !== boardSeq) return;
      track.textContent = '';
      recs.forEach(function (rec) { track.appendChild(renderCard(rec, busy)); });
      if (hint) hint.hidden = recs.length > 0;
      setAgentScope(g && g.active && g.active());
    });
  }

  function syncBusy() { renderBoard(); }

  function applyActive() {
    var g = api();
    if (!g) return Promise.resolve();
    return g.refreshCache().then(function () {
      var rec = g.active();
      renderBoard();
      var host = root.PA.host;
      var sched = root.PA.schedHost;
      var hostTrace = root.PA.hostTrace;
      if (!rec) {
        if (host && host.clearProfiling) host.clearProfiling();
        var clears = [];
        if (sched && sched.loadGroup) clears.push(sched.loadGroup(null));
        if (hostTrace && hostTrace.loadGroup) clears.push(hostTrace.loadGroup(null));
        return clears.length ? Promise.all(clears) : null;
      }
      var p1 = host && host.applyGroup ? host.applyGroup(rec) : Promise.resolve();
      var p2 = sched && sched.loadGroup ? sched.loadGroup(rec.id) : Promise.resolve();
      var p3 = hostTrace && hostTrace.loadGroup ? hostTrace.loadGroup(rec.id) : Promise.resolve();
      return Promise.all([p1, p2, p3]).then(function () { return renderBoard(); });
    });
  }

  function withGroup(gid, thenFn) {
    var g = api();
    if (!g || g.isBusy()) return Promise.resolve();
    return ensureStore().then(function () {
      if (g.activeId() === gid) return thenFn();
      return g.setActive(gid).then(function () { return applyActive(); }).then(thenFn);
    });
  }

  function onCreate() {
    var g = api();
    if (!g || g.isBusy()) return;
    closeModal();
    ensureStore().then(function () {
      return g.create();
    }).then(function () { return applyActive(); }).then(function () {
      var add = $('btnGroupNew');
      if (add && add.scrollIntoView) add.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }).catch(function (e) {
      var st = $('mountStatus');
      if (st) { st.textContent = '新建失败：' + ((e && e.message) || e); st.classList.add('bad'); }
    });
  }

  function onRename(id, curName) {
    var g = api();
    if (!g || g.isBusy()) return;
    openModal('重命名数据组', function (body, acts) {
      var inp = document.createElement('input');
      inp.type = 'text';
      inp.value = curName || '';
      inp.maxLength = 40;
      body.appendChild(inp);
      function save() {
        var name = String(inp.value || '').trim();
        if (!name) return;
        closeModal();
        ensureStore().then(function () {
          return g.rename(id, name);
        }).then(function () { return applyActive(); });
      }
      inp.addEventListener('keydown', function (e) {
        if (e.key === 'Enter') { e.preventDefault(); save(); }
      });
      addModalBtn(acts, '取消', '', closeModal);
      addModalBtn(acts, '保存', 'primary', save);
    });
  }

  function onDelete(id, label) {
    var g = api();
    if (!g || g.isBusy()) return;
    openModal('删除数据组', function (body, acts) {
      body.appendChild(el('p', '', '删除「' + (label || id) + '」将清除本组已挂载的数据源（本机缓存），不可恢复。'));
      addModalBtn(acts, '取消', '', closeModal);
      addModalBtn(acts, '删除', 'danger', function () {
        closeModal();
        ensureStore().then(function () {
          var ht = root.PA && root.PA.hostTrace;
          var p;
          if (ht && ht.clear && g.activeId() === id) p = ht.clear();
          else if (ht && ht.forgetGroup) p = ht.forgetGroup(id);
          else p = Promise.resolve();
          return p.then(function () { return g.remove(id); });
        }).then(function () { return applyActive(); });
      });
    });
  }

  function onSelect(id) {
    var g = api();
    if (!g || g.isBusy() || !id || id === g.activeId()) return;
    closeModal();
    ensureStore().then(function () {
      return g.setActive(id);
    }).then(function () { return applyActive(); });
  }

  function openAddSource(rec) {
    openModal('添加数据源', function (body, acts) {
      body.appendChild(el('p', '', '添加到「' + (rec.name || rec.id) + '」。每种数据源一组只能挂一份。'));
      var list = el('div', 'home-modal-choice');
      SOURCES.forEach(function (src) {
        var filled = !!memberValue(rec, src.id);
        var item = document.createElement('button');
        item.type = 'button';
        item.disabled = filled;
        item.appendChild(el('b', '', filled ? src.label + '（已添加）' : src.label));
        item.appendChild(el('span', '', src.hint));
        item.onclick = function () {
          if (filled) return;
          closeModal();
          onAddSource(rec.id, src);
        };
        list.appendChild(item);
      });
      body.appendChild(list);
      addModalBtn(acts, '取消', '', closeModal);
    });
  }

  function pickFileForSource(src) {
    var input = document.createElement('input');
    input.type = 'file';
    if (src.id === 'plot') input.accept = '.html,.htm';
    if (src.id === 'stats') input.accept = '.txt,.log,.md,.markdown,.csv';
    input.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;opacity:0;';
    document.body.appendChild(input);
    input.addEventListener('change', function () {
      var f = input.files && input.files[0];
      try { input.remove(); } catch (e) {}
      if (!f) return;
      if (src.id === 'host') {
        if (root.PA && root.PA.hostTrace && root.PA.hostTrace.ingest) root.PA.hostTrace.ingest(f);
        return;
      }
      var sched = root.PA && root.PA.schedHost;
      if (!sched) return;
      if (src.id === 'log' && sched.ingestLog) sched.ingestLog(f);
      else if (src.id === 'plot' && sched.ingestPlot) sched.ingestPlot(f);
      else if (src.id === 'stats' && sched.ingestStats) sched.ingestStats(f);
    });
    try {
      if (typeof input.showPicker === 'function') input.showPicker();
      else input.click();
    } catch (e) {
      try { input.click(); } catch (e2) {}
    }
  }

  function onAddSource(gid, src) {
    if (src.id === 'profiling') {
      closeModal();
      withGroup(gid, function () {
        var host = root.PA && root.PA.host;
        if (host && host.mountProfiling) host.mountProfiling();
      });
      return;
    }
    if (src.id === 'host') {
      closeModal();
      withGroup(gid, function () {
        var ht = root.PA && root.PA.hostTrace;
        if (ht && ht.mount) return ht.mount();
      });
      return;
    }
    withGroup(gid, function () {});
    pickFileForSource(src);
    closeModal();
  }

  function onRemoveSource(gid, srcId, name) {
    var g = api();
    if (!g || g.isBusy()) return;
    openModal('移除数据源', function (body, acts) {
      body.appendChild(el('p', '', '从本组移除「' + (SHORT[srcId] || srcId) + '：' + (name || '') + '」？本机缓存将清除。'));
      addModalBtn(acts, '取消', '', closeModal);
      addModalBtn(acts, '移除', 'danger', function () {
        closeModal();
        withGroup(gid, function () {
          if (srcId === 'profiling') {
            var rec = g.active();
            var ds = rec && rec.members && rec.members.profiling;
            var host = root.PA && root.PA.host;
            if (host && host.remove && ds) {
              return host.remove(ds, name, true).then(function () {
                if (host.clearProfiling) host.clearProfiling();
              });
            }
            if (typeof g.removeSource === 'function') {
              return g.removeSource(gid, 'profiling').then(function () {
                if (host.clearProfiling) host.clearProfiling();
              });
            }
            return null;
          }
          if (srcId === 'host') {
            var ht = root.PA && root.PA.hostTrace;
            if (ht && ht.clear) return ht.clear();
            return g.patchMembers(gid, { host: null });
          }
          var sched = root.PA && root.PA.schedHost;
          if (sched && sched.clearSlot) return sched.clearSlot(srcId);
          return null;
        }).then(function () { return renderBoard(); });
      });
    });
  }

  function bindUi() {
    var bar = $('groupBar');
    if (!bar) return;
    if (!bar.getAttribute('data-pae-bound')) {
      bar.setAttribute('data-pae-bound', '1');
      var g = api();
      if (g && g.onBusy) g.onBusy(syncBusy);
      var btnNew = $('btnGroupNew');
      if (btnNew) btnNew.addEventListener('click', onCreate);
      var modal = $('groupModal');
      if (modal) {
        modal.addEventListener('click', function (e) {
          if (e.target && e.target.getAttribute && e.target.getAttribute('data-close')) closeModal();
        });
      }
      document.addEventListener('keydown', function (e) {
        if (e.key !== 'Escape') return;
        var box = $('groupModal');
        if (box && !box.hidden) closeModal();
      });
      window.addEventListener('pae-query', function () { renderBoard(); });
    }
    renderBoard();
  }

  function restore() {
    var g = api();
    if (!g) return Promise.resolve();
    return ensureStore().then(function () {
      return g.maybeMigrate();
    }).then(function () { return applyActive(); });
  }

  function loadStore() {
    if (root.PA && root.PA.store && typeof root.PA.store.kvGet === 'function') {
      return Promise.resolve();
    }
    return new Promise(function (res, rej) {
      if (document.querySelector('script[data-pae-engine="/workload-analysis/js/store.js"]')) {
        res(); return;
      }
      var s = document.createElement('script');
      s.src = (root.paeUrl ? root.paeUrl('/workload-analysis/js/store.js') : '/workload-analysis/js/store.js');
      s.async = false;
      s.setAttribute('data-pae-engine', '/workload-analysis/js/store.js');
      s.onload = function () { res(); };
      s.onerror = function () { rej(new Error('加载 store 失败')); };
      document.head.appendChild(s);
    });
  }

  function ensureStore() {
    if (root.PA && root.PA.store && typeof root.PA.store.kvGet === 'function') {
      return Promise.resolve();
    }
    if (root.PA && root.PA.host && typeof root.PA.host.loadEngine === 'function') {
      return root.PA.host.loadEngine();
    }
    return loadStore();
  }

  var g = api() || (root.PA = root.PA || {}, root.PA.group = root.PA.group || {}, root.PA.group);
  root.__paeGroupHostApi = {
    bindUi: bindUi,
    restore: restore,
    applyActive: applyActive,
    syncBusy: syncBusy,
    loadStore: loadStore,
    renderBoard: renderBoard
  };
  attachApi();
  if (!g.renderBoard) {
    g.bindUi = bindUi;
    g.restore = restore;
    g.applyActive = applyActive;
    g.syncBusy = syncBusy;
    g.loadStore = loadStore;
    g.renderBoard = renderBoard;
  }

  function boot() {
    if (!$('groupBar')) return false;
    bindUi();
    return true;
  }
  function wait() {
    if (boot()) return;
    var ob = new MutationObserver(function () {
      if (boot()) ob.disconnect();
    });
    ob.observe(document.documentElement, { childList: true, subtree: true });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', wait);
  else wait();
})(typeof globalThis !== 'undefined' ? globalThis : window);
