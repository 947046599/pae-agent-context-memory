/* host_host.js — 工作台挂载 Host CPU：本机精确选 trace/xlsx 文件
 * （不同于 Profiling 选目录）。在浏览器里解析，不上传服务器；结果只进本机缓存。
 */
(function (root) {
  "use strict";
  if (root.__paeHostTraceHost) return;
  root.__paeHostTraceHost = true;

  var payload = null;
  var busy = false;

  function groupApi() { return root.PA && root.PA.group; }
  function activeGroupId() {
    var g = groupApi();
    return g && g.activeId ? g.activeId() : null;
  }
  function store() { return root.PA && root.PA.store; }

  function keyOf(gid) {
    gid = gid || activeGroupId();
    if (!gid) return null;
    var g = groupApi();
    if (g && g.hostKey) return g.hostKey(gid);
    return "pa:g:" + gid + ":host:trace";
  }

  function setWork(on) {
    busy = !!on;
    var g = groupApi();
    if (!g) return;
    if (on && g.beginWork) g.beginWork();
    else if (!on && g.endWork) g.endWork();
  }

  function setStatus(text, kind) {
    var host = root.PA && root.PA.host;
    if (host && typeof host.setImportStatus === "function") {
      host.setImportStatus(text, kind);
    }
  }

  function uploadBridgeSource(file) {
    var g = groupApi();
    if (!g || typeof g.uploadSource !== "function") return Promise.resolve(null);
    return g.uploadSource("host", file).catch(function (error) {
      if (error && error.name === "AbortError") throw error;
      throw new Error("写入本机数据桥失败：" + ((error && error.message) || error));
    });
  }

  function rememberName(name) {
    var g = groupApi();
    var gid = activeGroupId();
    if (!g || !gid || !g.patchMembers) return Promise.resolve();
    return g.patchMembers(gid, { host: name || null });
  }

  function origin() {
    try { return window.location.origin; } catch (e) { return "*"; }
  }

  var SS_KEY = "paeHostCache";

  function recordOf(val) {
    if (!val) return null;
    var result = val.result && val.result.threads ? val.result : (val.threads ? val : null);
    if (!result || !result.threads) return null;
    return {
      name: val.name || result.file || null,
      result: result,
      summary: result.summary || val.summary || {},
      format: result.format || val.format || null,
      threadCount: (result.summary && result.summary.threadCount) || result.threads.length || 0
    };
  }

  function writeSession(rec) {
    try {
      if (!rec || !rec.result) sessionStorage.removeItem(SS_KEY);
      else sessionStorage.setItem(SS_KEY, JSON.stringify({
        name: rec.name || "",
        local: 1,
        t: Date.now()
      }));
    } catch (e) {}
  }

  function frameApp() {
    var frame = document.getElementById("frame-host");
    if (!frame || !frame.contentWindow) return null;
    try {
      if (frame.contentWindow.location.origin !== origin()) return null;
      var app = frame.contentWindow.HA && frame.contentWindow.HA.app;
      return app && typeof app.applyParsed === "function" ? app : null;
    } catch (e) {
      return null;
    }
  }

  var pushGen = 0;
  var persistLock = 0;
  var pushTimers = [];

  function cancelPushTimers() {
    pushTimers.forEach(function (t) { clearTimeout(t); });
    pushTimers = [];
  }

  function hostEmbedSrc() {
    var theme = "light";
    try {
      if (localStorage.getItem("paeTheme") === "dark") theme = "dark";
    } catch (e) {}
    var path = "/host-analysis/?embed=1&theme=" + theme;
    return (root.paeUrl ? root.paeUrl(path) : path);
  }

  function srcHasCacheId(src) {
    return (src || "").indexOf("cacheId=") !== -1;
  }

  function wipeFrame() {
    var frame = document.getElementById("frame-host");
    if (frame && srcHasCacheId(frame.getAttribute("src") || "")) {
      frame.src = hostEmbedSrc("");
      return;
    }
    var app = frameApp();
    if (app && app.clear) {
      try { app.clear(); } catch (e) {}
    }
    if (!frame || !frame.contentWindow) return;
    try { frame.contentWindow.postMessage({ type: "pae-host-trace", action: "cleared" }, origin()); } catch (e) {}
  }

  function pushToFrame() {
    writeSession(payload);
    var frame = document.getElementById("frame-host");
    if (!payload || !payload.result) {
      wipeFrame();
      notifyChips();
      return;
    }
    var app = frameApp();
    if (app) {
      try { app.applyParsed(payload.result, payload.name || ""); } catch (e) {}
    } else if (frame && frame.contentWindow) {
      try {
        frame.contentWindow.postMessage({
          type: "pae-host-trace",
          action: "activated",
          file: payload.name || ""
        }, origin());
      } catch (e) {}
    }
    notifyChips();
  }

  window.addEventListener("message", function (e) {
    if (e.origin !== origin()) return;
    var d = e.data;
    if (!d || d.type !== "pae-host-trace-request") return;
    pushToFrame();
    notifyChips();
  });

  function persist(val) {
    cancelPushTimers();
    var explicitClear = (val == null);
    var next = explicitClear ? null : recordOf(val);
    if (!explicitClear && !next) return Promise.resolve();
    var gen = ++pushGen;
    persistLock += 1;
    var k = keyOf();
    payload = next;
    writeSession(payload);
    if (payload) {
      try {
        if (typeof window.paeEnsureHost === "function") window.paeEnsureHost();
      } catch (e) {}
    }
    pushToFrame();
    if (payload) {
      [200, 600, 1500].forEach(function (ms) {
        pushTimers.push(setTimeout(function () {
          if (gen !== pushGen) return;
          pushToFrame();
        }, ms));
      });
    }
    var saved = payload;
    var name = saved && saved.name ? saved.name : null;
    function done() {
      try {
        window.dispatchEvent(new CustomEvent("pae-query", {
          detail: { type: "pae-query", source: "host", action: saved ? "activated" : "cleared" }
        }));
      } catch (e) {}
      if (groupApi() && groupApi().renderBoard) groupApi().renderBoard();
      notifyChips();
      if (name) setStatus("已在浏览器解析 Host 文件「" + name + "」（未上传）", "ok");
      else if (explicitClear) setStatus("已移除 Host CPU trace", "ok");
    }
    function finish(p) {
      return Promise.resolve(p).then(done).catch(function () { done(); }).then(function () {
        persistLock = Math.max(0, persistLock - 1);
      });
    }
    if (!k) {
      if (name) setStatus("已在浏览器解析「" + name + "」。请先新建数据组再挂到工作台。", "ok");
      else if (!explicitClear) setStatus("请先新建数据组", "bad");
      persistLock = Math.max(0, persistLock - 1);
      return;
    }
    return finish(rememberName(explicitClear ? null : name).then(function () {
      if (!store() || !k) return;
      if (saved) return store().kvSet(k, saved);
      return store().kvDel(k);
    }));
  }

  var analyzerP = null;
  function loadAnalyzer() {
    if (root.HA && root.HA.analyzer && typeof root.HA.analyzer.analyzeFile === "function") {
      return Promise.resolve(root.HA.analyzer);
    }
    if (analyzerP) return analyzerP;
    analyzerP = new Promise(function (res, rej) {
      var s = document.createElement("script");
      s.src = (root.paeUrl ? root.paeUrl("/host-analysis/js/analyzer.js") : "/host-analysis/js/analyzer.js");
      s.onload = function () {
        if (root.HA && root.HA.analyzer && typeof root.HA.analyzer.analyzeFile === "function") res(root.HA.analyzer);
        else {
          analyzerP = null;
          rej(new Error("加载本地解析器失败"));
        }
      };
      s.onerror = function () {
        analyzerP = null;
        rej(new Error("加载本地解析器失败"));
      };
      document.head.appendChild(s);
    });
    return analyzerP;
  }

  function pickHostFile() {
    /* 不限制扩展名：cpu_trace_all 等无后缀文件需可见；xlsx/csv/ftrace 同样可选 */
    if (typeof window !== "undefined" && typeof window.showOpenFilePicker === "function") {
      return window.showOpenFilePicker({
        id: "pa-host-trace-file",
        multiple: false
      }).then(function (handles) {
        var h = handles && handles[0];
        if (!h) {
          var err = new Error("AbortError");
          err.name = "AbortError";
          throw err;
        }
        return h.getFile();
      });
    }
    return new Promise(function (resolve, reject) {
      if (typeof document === "undefined") {
        reject(new Error("当前环境无法选择文件"));
        return;
      }
      var input = document.createElement("input");
      input.type = "file";
      input.style.cssText = "position:fixed;left:0;top:0;width:1px;height:1px;opacity:0;";
      var done = false;
      function finish(fn, val) {
        if (done) return;
        done = true;
        try { input.remove(); } catch (e) {}
        fn(val);
      }
      function onCancel() {
        var err = new Error("AbortError");
        err.name = "AbortError";
        finish(reject, err);
      }
      input.addEventListener("change", function () {
        var f = input.files && input.files[0];
        if (!f) {
          onCancel();
          return;
        }
        finish(resolve, f);
      });
      input.addEventListener("cancel", onCancel);
      document.body.appendChild(input);
      try {
        if (typeof input.showPicker === "function") input.showPicker();
        else input.click();
      } catch (e) {
        try { input.click(); } catch (e2) { finish(reject, e2); }
      }
    });
  }

  /** 精确选单个 trace / Excel 文件（任意 PC 打开页面均可选本机文件）。 */
  function mount() {
    if (!activeGroupId()) { setStatus("请先新建数据组", "bad"); return Promise.resolve(); }
    if (busy) return Promise.resolve();
    setStatus("正在选择 Host trace / 解析表文件…");
    return pickHostFile().then(function (file) {
      if (!file) {
        setStatus("未选择文件", "bad");
        return null;
      }
      return ingest(file);
    }).catch(function (err) {
      if (err && err.name === "AbortError") {
        setStatus("");
        return null;
      }
      var msg = (err && err.message) || String(err || "选择文件失败");
      setStatus(msg, "bad");
      return null;
    });
  }

  function ingest(file) {
    if (!file) return Promise.resolve();
    if (!activeGroupId()) { setStatus("请先新建数据组", "bad"); return Promise.resolve(); }
    if (busy) return Promise.resolve();
    var lower = String(file.name || "").toLowerCase();
    if (/\.(xls|xlsb)$/.test(lower)) {
      setStatus("请另存为 .xlsx 或 .csv 后再导入。", "bad");
      return Promise.resolve();
    }
    var isTable = /\.(xlsx|xlsm|csv)$/.test(lower);
    setWork(true);
    var mb = file.size ? (file.size / (1024 * 1024)).toFixed(1) : "?";
    var kind = isTable ? "解析表" : "Host trace";
    setStatus("正在本地解析" + kind + "「" + file.name + "」（" + mb + " MB），文件只在本机处理，不上传云端…");
    return uploadBridgeSource(file).then(function () { return loadAnalyzer(); }).then(function (az) {
      return az.analyzeFile(file, { topN: 50 });
    }).then(function (data) {
      return persist({
        name: file.name,
        result: data,
        summary: data.summary || {},
        format: data.format,
        threadCount: (data.summary && data.summary.threadCount) || 0
      });
    }).catch(function (err) {
      setStatus("本地文件「" + file.name + "」：" + ((err && err.message) || err), "bad");
    }).finally(function () { setWork(false); });
  }

  function clear() {
    var g = groupApi();
    var gid = activeGroupId();
    var removed = g && gid && typeof g.removeSource === "function"
      ? g.removeSource(gid, "host")
      : Promise.resolve(null);
    return removed.then(function () {
      return persist(null);
    }).catch(function (error) {
      setStatus("移除 Host trace 失败：" + ((error && error.message) || error));
      return null;
    });
  }

  function forgetGroup() {
    return Promise.resolve();
  }

  function loadGroup(gid) {
    if (persistLock) return Promise.resolve();
    cancelPushTimers();
    pushGen += 1;
    if (!gid) {
      payload = null;
      writeSession(null);
      pushToFrame();
      notifyChips();
      return Promise.resolve();
    }
    var k = keyOf(gid);
    if (!k || !store() || typeof store().kvGet !== "function") {
      payload = null;
      writeSession(null);
      pushToFrame();
      notifyChips();
      return Promise.resolve();
    }
    return store().kvGet(k).then(function (val) {
      if (persistLock) return;
      var rec = recordOf(val);
      payload = rec;
      if (!rec && val && (val.cacheId || val.name)) {
        setStatus("已保存的 Host 结果不在本机，请重新选择文件。解析在本机完成，不上传云端。", "bad");
      }
      writeSession(payload);
      pushToFrame();
      notifyChips();
    }).catch(function () {
      if (persistLock) return;
      payload = null;
      writeSession(null);
      pushToFrame();
      notifyChips();
    });
  }

  function ensureStoreP() {
    if (store() && typeof store().kvGet === "function") return Promise.resolve();
    if (root.PA && root.PA.host && typeof root.PA.host.loadEngine === "function") {
      return root.PA.host.loadEngine().catch(function () {});
    }
    if (root.PA && root.PA.group && typeof root.PA.group.loadStore === "function") {
      return root.PA.group.loadStore().catch(function () {});
    }
    return Promise.resolve();
  }

  function listMounted() {
    var g = groupApi();
    if (!g || !g.list) return Promise.resolve([]);
    return ensureStoreP().then(function () {
      if (!store() || typeof store().kvGet !== "function") return [];
      var active = activeGroupId();
      return g.list().then(function (ls) {
        return Promise.all((ls || []).map(function (meta) {
          var getRec = g.get ? g.get(meta.id) : Promise.resolve(null);
          return getRec.then(function (rec) {
            var hostName = rec && rec.members && rec.members.host;
            var k = keyOf(meta.id);
            if (!k) return null;
            return store().kvGet(k).then(function (val) {
              var saved = recordOf(val);
              if (!saved) return null;
              return {
                id: meta.id,
                groupName: (rec && rec.name) || meta.name || meta.id,
                name: saved.name || hostName || meta.name || meta.id,
                active: meta.id === active
              };
            });
          }).catch(function () { return null; });
        }));
      }).then(function (rows) {
        return (rows || []).filter(Boolean);
      });
    }).catch(function () { return []; });
  }

  function selectGroup(gid) {
    var g = groupApi();
    if (!g || !gid) return Promise.resolve();
    if (g.activeId && g.activeId() === gid) {
      return loadGroup(gid);
    }
    var p = g.setActive ? g.setActive(gid) : Promise.resolve();
    return Promise.resolve(p).then(function () {
      if (g.applyActive) return g.applyActive();
      return loadGroup(gid);
    });
  }

  function notifyChips() {
    var frame = document.getElementById("frame-host");
    if (!frame || !frame.contentWindow) return;
    listMounted().then(function (items) {
      try {
        frame.contentWindow.postMessage({
          type: "pae-host-trace",
          action: "chips",
          items: items || [],
          activeId: activeGroupId()
        }, origin());
      } catch (e) {}
    });
  }

  function bindUi() {
    var fileEl = document.getElementById("fileHostTrace");
    if (!fileEl || fileEl.getAttribute("data-pae-bound")) return;
    fileEl.setAttribute("data-pae-bound", "1");
    fileEl.addEventListener("change", function () {
      var f = fileEl.files && fileEl.files[0];
      fileEl.value = "";
      if (f) ingest(f);
    });
  }

  root.PA = root.PA || {};
  root.PA.hostTrace = {
    mount: mount,
    ingest: ingest,
    ingestResult: persist,
    clear: clear,
    forgetGroup: forgetGroup,
    loadGroup: loadGroup,
    listMounted: listMounted,
    selectGroup: selectGroup,
    pushToFrame: pushToFrame,
    notifyChips: notifyChips,
    bindUi: bindUi,
    current: function () { return payload; }
  };

  window.addEventListener("pae-query", function () { notifyChips(); });

  function boot() {
    bindUi();
    return !!document.getElementById("fileHostTrace");
  }
  function wait() {
    if (boot()) return;
    var ob = new MutationObserver(function () {
      if (boot()) ob.disconnect();
    });
    ob.observe(document.documentElement, { childList: true, subtree: true });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wait);
  else wait();
})(typeof globalThis !== "undefined" ? globalThis : window);
