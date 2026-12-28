(function () {
  'use strict';

  var PAGES = {
    home: { title: '工作台' },
    'workload-analysis': { title: 'AI负载分析' },
    'kv-calculator': { title: '显存计算' },
    'vllm-scheduler': { title: '调度仿真' },
    'host-analysis': { title: 'Host分析' },
    'vllm-model-visualize': { title: '模型结构分析' },
    'community-daily': { title: '社区日报' },
    guide: { title: '使用说明和案例' }
  };
  var KV_LOCAL = '/kv-calculator/';
  var SCHED_LOCAL = '/vllm-scheduler/';
  var HOST_LOCAL = '/host-analysis/';
  var GUIDE_LOCAL = '/guide/';
  var MODEL_LOCAL = '/vllm-model-visualize/';
  var DAILY_LOCAL = '/community-daily/';
  function appUrl(path) {
    return (window.paeUrl ? window.paeUrl(path) : path);
  }
  var current = 'home';
  var loaded = { workload: false, kv: false, scheduler: false, host: false, guide: false, model: false, daily: false };
  var profilingCtx = null;
  var modelCtx = null;

  var KEY = 'paeSid';
  var UKEY = 'paeUid';
  var RE = /^[a-f0-9]{32}$/;
  function makeSid() {
    var bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    var out = '';
    for (var i = 0; i < bytes.length; i++) out += bytes[i].toString(16).padStart(2, '0');
    return out;
  }
  window.paeReadSid = function () {
    try {
      var s = sessionStorage.getItem(KEY) || '';
      if (!RE.test(s)) {
        s = makeSid();
        sessionStorage.setItem(KEY, s);
      }
      window.__paeSid = s;
      return s;
    } catch (e) {
      window.__paeSid = window.__paeSid || makeSid();
      return window.__paeSid;
    }
  };
  window.paeReadUid = function () {
    try {
      var s = localStorage.getItem(UKEY) || '';
      if (!RE.test(s)) {
        s = makeSid();
        localStorage.setItem(UKEY, s);
      }
      window.__paeUid = s;
      return s;
    } catch (e) {
      window.__paeUid = window.__paeUid || makeSid();
      return window.__paeUid;
    }
  };
  window.paePage = function () { return current; };
  window.paePageCtx = function () { return current === 'vllm-model-visualize' ? modelCtx : null; };
  window.paeReadSid();
  window.paeReadUid();
  function visitHeaders() {
    return {
      'Content-Type': 'application/json',
      'X-PAE-Session': window.paeReadSid(),
      'X-PAE-User': window.paeReadUid()
    };
  }

  function formatVisit(n) {
    var s = String(Math.trunc(Number(n) || 0));
    return s.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  }
  function paintVisitStats(data) {
    var el = document.getElementById('homeVisitStats');
    if (!el || !data) return;
    var total = Number(data.uv != null ? data.uv : data.pv);
    var month = Number(data.month_uv != null ? data.month_uv : data.month_pv);
    var today = Number(data.today_uv != null ? data.today_uv : data.today_pv);
    if (!isFinite(total) || !isFinite(today) || total < 0 || today < 0) return;
    var html = '累计访客 <b>' + formatVisit(total) + '</b> 人/天';
    if (isFinite(month) && month >= 0) html += ' · 本月访客 <b>' + formatVisit(month) + '</b> 人/天';
    html += ' · 今日访客 <b>' + formatVisit(today) + '</b> 人/天';
    var users = Number(data.users);
    var fresh = Number(data.today_new);
    if (isFinite(users) && users >= 0) html += ' · 累计用户 <b>' + formatVisit(users) + '</b> 人';
    if (isFinite(fresh) && fresh >= 0) html += ' · 今日新增 <b>' + formatVisit(fresh) + '</b> 人';
    el.innerHTML = html;
    el.hidden = false;
  }
  function pingVisit() {
    if (window.__paePvSent) return;
    window.__paePvSent = true;
    fetch(appUrl('/api/v1/stats/pageview'), { method: 'POST', headers: visitHeaders(), body: '{}' })
      .then(function (r) { return r.ok ? r.json() : Promise.reject(); })
      .then(paintVisitStats)
      .catch(function () {});
  }
  pingVisit();

  var lastPvPage = null;
  function pingPage(page) {
    if (!PAGES[page] || page === lastPvPage) return;
    lastPvPage = page;
    fetch(appUrl('/api/v1/stats/pageview'), {
      method: 'POST',
      headers: visitHeaders(),
      body: JSON.stringify({ page: page })
    }).catch(function () {});
  }

  function feedbackUI() {
    var modal = document.getElementById('feedbackModal');
    var form = document.getElementById('feedbackForm');
    var btn = document.getElementById('btnFeedback');
    var msg = document.getElementById('feedbackMsg');
    var submit = document.getElementById('feedbackSubmit');
    if (!modal || !form || !btn) return;

    function open() {
      if (msg) {
        msg.hidden = true;
        msg.textContent = '';
        msg.classList.remove('is-err');
      }
      form.reset();
      modal.hidden = false;
      var body = document.getElementById('feedbackBody');
      if (body) body.focus();
    }
    function close() {
      modal.hidden = true;
      if (submit) submit.disabled = false;
    }
    btn.addEventListener('click', open);
    modal.addEventListener('click', function (e) {
      var t = e.target;
      if (t && t.getAttribute && t.getAttribute('data-fb-close')) close();
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !modal.hidden) close();
    });
    form.addEventListener('submit', function (e) {
      e.preventDefault();
      var kindEl = document.getElementById('feedbackKind');
      var bodyEl = document.getElementById('feedbackBody');
      var contactEl = document.getElementById('feedbackContact');
      var kind = kindEl ? kindEl.value : 'problem';
      var body = bodyEl ? String(bodyEl.value || '').trim() : '';
      var contact = contactEl ? String(contactEl.value || '').trim() : '';
      if (!body) {
        if (msg) {
          msg.hidden = false;
          msg.classList.add('is-err');
          msg.textContent = '请填写意见正文';
        }
        return;
      }
      if (submit) submit.disabled = true;
      if (msg) {
        msg.hidden = false;
        msg.classList.remove('is-err');
        msg.textContent = '提交中…';
      }
      var sid = window.paeReadSid();
      fetch(appUrl('/api/v1/feedback'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-PAE-Session': sid },
        body: JSON.stringify({
          kind: kind,
          body: body,
          contact: contact,
          page: current
        })
      })
        .then(function (r) {
          return r.json().then(function (data) {
            return { ok: r.ok, status: r.status, data: data };
          }).catch(function () {
            return { ok: r.ok, status: r.status, data: null };
          });
        })
        .then(function (res) {
          if (res.ok) {
            if (msg) {
              msg.classList.remove('is-err');
              msg.textContent = '已提交，感谢反馈';
            }
            setTimeout(close, 700);
            return;
          }
          var detail = (res.data && (res.data.detail || res.data.error)) || '';
          if (msg) {
            msg.classList.add('is-err');
            msg.textContent = detail || (res.status === 429 ? '提交过于频繁，请稍后再试' : '提交失败，请稍后重试');
          }
          if (submit) submit.disabled = false;
        })
        .catch(function () {
          if (msg) {
            msg.classList.add('is-err');
            msg.textContent = '网络异常，请稍后重试';
          }
          if (submit) submit.disabled = false;
        });
    });
  }

  function applyTheme(theme) {
    var root = document.documentElement;
    var dark = theme === 'dark';
    root.classList.remove('pae-theme-light', 'pae-theme-dark');
    root.classList.add(dark ? 'pae-theme-dark' : 'pae-theme-light');
    root.classList.toggle('dark', dark);
    if (document.body) document.body.classList.toggle('dark', dark);
    try { localStorage.setItem('paeTheme', dark ? 'dark' : 'light'); } catch (e) {}
    try {
      ['frame-workload', 'frame-kv', 'frame-scheduler', 'frame-host', 'frame-guide', 'frame-model', 'frame-daily'].forEach(function (id) {
        var frame = document.getElementById(id);
        if (frame && frame.contentWindow) {
          frame.contentWindow.postMessage({ type: 'pae-theme', theme: dark ? 'dark' : 'light' }, window.location.origin);
        }
      });
    } catch (e) {}
  }

  (function initTheme() {
    try {
      var t = localStorage.getItem('paeTheme');
      applyTheme(t === 'dark' ? 'dark' : 'light');
    } catch (e) {
      applyTheme('light');
    }
  })();

  function themeToggle() {
    var btn = document.getElementById('btnThemeToggle');
    if (!btn || btn.getAttribute('data-pae-bound')) return;
    btn.setAttribute('data-pae-bound', '1');
    function sync() {
      var dark = document.documentElement.classList.contains('pae-theme-dark');
      btn.title = dark ? '切换到浅色主题' : '切换到深色主题';
      btn.setAttribute('aria-label', btn.title);
      btn.classList.toggle('is-dark', dark);
      var label = btn.querySelector('.theme-toggle-label');
      if (label) label.textContent = dark ? '深色' : '浅色';
    }
    btn.addEventListener('click', function () {
      applyTheme(document.documentElement.classList.contains('pae-theme-dark') ? 'light' : 'dark');
      sync();
    });
    sync();
  }

  function pageFromHash() {
    var h = (location.hash || '#home').replace(/^#/, '');
    if (h === 'profiling-ai') h = 'workload-analysis';
    if (PAGES[h]) return h;
    return 'home';
  }

  function markNav(page) {
    ['home', 'workload-analysis', 'kv-calculator', 'vllm-scheduler', 'host-analysis', 'vllm-model-visualize', 'community-daily', 'guide'].forEach(function (id) {
      var el = document.getElementById('nav-' + id);
      if (el) el.classList.toggle('is-active', id === page);
    });
    var title = document.getElementById('topTitle');
    if (title) title.textContent = (PAGES[page] && PAGES[page].title) || '工作台';
  }

  function showView(page) {
    document.querySelectorAll('#stage .view').forEach(function (el) {
      var on = el.getAttribute('data-page') === page;
      el.classList.toggle('is-on', on);
      if (on) el.removeAttribute('hidden');
      else el.setAttribute('hidden', '');
    });
  }

  function currentTheme() {
    return document.documentElement.classList.contains('pae-theme-dark') ? 'dark' : 'light';
  }

  function ensureWorkload() {
    var frame = document.getElementById('frame-workload');
    if (!frame) return;
    if (!loaded.workload) {
      frame.addEventListener('load', function () {
        try {
          frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
        } catch (e) {}
        if (window.PA && window.PA.host && window.PA.host.notifyCurrent) {
          window.PA.host.notifyCurrent();
        }
      });
      frame.src = appUrl('/workload-analysis/?embed=1&theme=' + currentTheme());
      loaded.workload = true;
      return;
    }
    try {
      frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
    } catch (e) {}
    if (window.PA && window.PA.host && window.PA.host.notifyCurrent) {
      window.PA.host.notifyCurrent();
    }
  }

  /** 通知显存 iframe 刷新预填。日志由 iframe 自己 PA.query.get('servicelog')；
   *  Profiling 摘要仍随消息推送(本次不改 Profiling 通道)。 */
  function sendKvInit() {
    var frame = document.getElementById('frame-kv');
    if (!frame || !frame.contentWindow) return;
    var msg = { type: 'pae-memory-init', action: 'refresh' };
    if (profilingCtx) {
      Object.keys(profilingCtx).forEach(function (k) { msg[k] = profilingCtx[k]; });
    } else {
      msg.clearProfiling = true;
    }
    try { frame.contentWindow.postMessage(msg, window.location.origin); } catch (e) {}
  }

  function ensureKv() {
    var frame = document.getElementById('frame-kv');
    if (!frame) return;
    if (!loaded.kv) {
      frame.addEventListener('load', function () {
        try {
          frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
        } catch (e) {}
        sendKvInit();
      });
      frame.src = appUrl(KV_LOCAL + '?embed=1&theme=' + currentTheme());
      loaded.kv = true;
      return;
    }
    try {
      frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
    } catch (e) {}
    sendKvInit();
  }

  function ensureScheduler() {
    var frame = document.getElementById('frame-scheduler');
    if (!frame) return;
    if (!loaded.scheduler) {
      frame.addEventListener('load', function () {
        try {
          frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
        } catch (e) {}
        if (window.PA && window.PA.host && window.PA.host.notifyScheduler) {
          window.PA.host.notifyScheduler();
        }
      });
      frame.src = appUrl(SCHED_LOCAL + '?embed=1&theme=' + currentTheme());
      loaded.scheduler = true;
      return;
    }
    try {
      frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
    } catch (e) {}
    if (window.PA && window.PA.host && window.PA.host.notifyScheduler) {
      window.PA.host.notifyScheduler();
    }
  }

  window.paeEnsureWorkload = function () {
    ensureWorkload();
    return document.getElementById('frame-workload');
  };
  window.paeEnsureKv = function () {
    ensureKv();
    return document.getElementById('frame-kv');
  };
  window.paeEnsureScheduler = function () {
    ensureScheduler();
    return document.getElementById('frame-scheduler');
  };

  function ensureHost() {
    var frame = document.getElementById('frame-host');
    if (!frame) return;
    if (!loaded.host) {
      frame.addEventListener('load', function () {
        try {
          frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
        } catch (e) {}
        try {
          if (window.PA && window.PA.hostTrace && window.PA.hostTrace.pushToFrame) {
            window.PA.hostTrace.pushToFrame();
          }
          if (window.PA && window.PA.hostTrace && window.PA.hostTrace.notifyChips) {
            window.PA.hostTrace.notifyChips();
          }
        } catch (e) {}
      });
      var src = appUrl(HOST_LOCAL + '?embed=1&theme=' + currentTheme());
      src += '&v=' + Date.now();
      frame.src = src;
      loaded.host = true;
      return;
    }
    try {
      frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
    } catch (e) {}
    try {
      if (window.PA && window.PA.hostTrace && window.PA.hostTrace.pushToFrame) {
        window.PA.hostTrace.pushToFrame();
      }
      if (window.PA && window.PA.hostTrace && window.PA.hostTrace.notifyChips) {
        window.PA.hostTrace.notifyChips();
      }
    } catch (e) {}
  }

  window.paeEnsureHost = function () {
    ensureHost();
    return document.getElementById('frame-host');
  };

  function ensureModel() {
    var frame = document.getElementById('frame-model');
    if (!frame) return;
    if (!loaded.model) {
      frame.addEventListener('load', function () {
        try {
          frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
        } catch (e) {}
      });
      frame.src = appUrl(MODEL_LOCAL + '?embed=1&theme=' + currentTheme());
      loaded.model = true;
      return;
    }
    try {
      frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
    } catch (e) {}
  }

  function ensureDaily() {
    var frame = document.getElementById('frame-daily');
    if (!frame) return;
    if (!loaded.daily) {
      frame.addEventListener('load', function () {
        try {
          frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
        } catch (e) {}
      });
      frame.src = appUrl(DAILY_LOCAL + '?embed=1&theme=' + currentTheme());
      loaded.daily = true;
      return;
    }
    try {
      frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
    } catch (e) {}
  }

  function ensureGuide() {
    var frame = document.getElementById('frame-guide');
    if (!frame) return;
    if (!loaded.guide) {
      frame.addEventListener('load', function () {
        try {
          frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
        } catch (e) {}
      });
      frame.src = appUrl(GUIDE_LOCAL + '?embed=1&theme=' + currentTheme());
      loaded.guide = true;
      return;
    }
    try {
      frame.contentWindow.postMessage({ type: 'pae-theme', theme: currentTheme() }, window.location.origin);
    } catch (e) {}
  }

  function go(page, push) {
    if (!PAGES[page]) page = 'home';
    current = page;
    markNav(page);
    showView(page);
    pingPage(page);
    if (page === 'workload-analysis') ensureWorkload();
    if (page === 'kv-calculator') ensureKv();
    if (page === 'vllm-scheduler') ensureScheduler();
    if (page === 'host-analysis') ensureHost();
    if (page === 'guide') ensureGuide();
    if (page === 'vllm-model-visualize') ensureModel();
    if (page === 'community-daily') ensureDaily();
    if (location.hash.replace(/^#/, '') !== page) {
      history.replaceState(null, '', '#' + page);
    }
    var scope = document.getElementById('chatScope');
    if (scope && page !== 'workload-analysis') scope.textContent = PAGES[page].title;
  }

  function applyProfilingCtx(d) {
    if (!d || d.source === 'scheduler') return;
    if (d.action === 'cleared' || d.ready === false) {
      profilingCtx = null;
      sendKvInit();
      var agentOff = window.PA && window.PA.agent;
      if (agentOff && agentOff.setReady) agentOff.setReady(false);
      if (agentOff && agentOff.setScope) {
        var g = window.PA && window.PA.group;
        agentOff.setScope((g && g.activeName && g.activeName()) || '');
      }
      return;
    }
    profilingCtx = {
      modelId: d.model || d.modelId || null,
      layers: d.layers,
      form: d.form || null,
      dp: d.dp,
      tp: d.tp,
      pp: d.pp ?? d.pipeline_parallel_size,
      pp_layer_partition: d.pp_layer_partition,
      ep: d.ep,
      source: d.label || d.source || 'profiling'
    };
    sendKvInit();
    var agent = window.PA && window.PA.agent;
    if (agent && agent.setReady) agent.setReady(!!d.ready);
    if (agent && agent.setScope) {
      var g2 = window.PA && window.PA.group;
      agent.setScope((g2 && g2.activeName && g2.activeName()) || d.label || '');
    }
  }

  function sanitizeModelCtx(d) {
    function txt(v, max) {
      var s = String(v == null ? '' : v).replace(/\s+/g, ' ').trim();
      return s.length > max ? s.slice(0, max - 1) + '…' : s;
    }
    var picked = d && d.selected && typeof d.selected === 'object' ? {
      kind: txt(d.selected.kind, 24),
      name: txt(d.selected.name, 80),
      shape: txt(d.selected.shape, 120)
    } : null;
    if (picked && !picked.name) picked = null;
    return {
      page: 'vllm-model-visualize',
      modelId: txt(d && d.modelId, 60),
      modelLabel: txt(d && d.modelLabel, 80),
      versionId: txt(d && d.versionId, 40),
      section: txt(d && d.section, 40),
      selected: picked
    };
  }

  window.addEventListener('hashchange', function () {
    go(pageFromHash(), false);
  });
  window.addEventListener('message', function (e) {
    if (e.origin !== location.origin) return;
    var d = e.data;
    if (!d) return;
    if (d.type === 'pae-page-ctx' && d.page === 'vllm-model-visualize') {
      modelCtx = sanitizeModelCtx(d);
      return;
    }
    if (d.source === 'scheduler') return;
    if (d.type === 'pae-query' || d.type === 'pae-profiling') applyProfilingCtx(d);
  });
  // 调度源(服务化日志等)挂载/清除/切组 → scheduler_host 发 pae-query 窗口事件,
  // 显存 iframe 收到 refresh 后自行 get('servicelog')
  window.addEventListener('pae-query', function () { sendKvInit(); });

  document.addEventListener('click', function (e) {
    var hit = e.target.closest && e.target.closest('#pae-nav .nav-btn, .home-grid .home-card, .home-guide-link a');
    if (!hit) return;
    var page = hit.getAttribute('data-page')
      || (hit.getAttribute('href') || '').replace(/^#/, '')
      || (hit.id || '').replace(/^nav-/, '');
    if (!PAGES[page]) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    go(page, true);
  }, true);

  document.addEventListener('submit', function (e) {
    if (e.target && e.target.querySelector && e.target.querySelector('#pae-shell')) {
      e.preventDefault();
    }
  }, true);

  function navToggle() {
    var root = document.documentElement;
    var btn = document.getElementById('btnNavToggle');
    if (!btn || btn.getAttribute('data-pae-bound')) return;
    btn.setAttribute('data-pae-bound', '1');
    function sync() {
      var on = root.classList.contains('nav-collapsed');
      btn.setAttribute('aria-expanded', on ? 'false' : 'true');
      btn.title = on ? '显示侧栏' : '隐藏侧栏';
    }
    btn.addEventListener('click', function () {
      root.classList.toggle('nav-collapsed');
      try { localStorage.setItem('paeNavCollapsed', root.classList.contains('nav-collapsed') ? '1' : '0'); } catch (e) {}
      sync();
    });
    sync();
  }

  var RISK_KEY = 'paeAgentRiskAck';

  function riskAcked() {
    try { return localStorage.getItem(RISK_KEY) === '1'; } catch (e) { return false; }
  }

  function notifyAgentRisk() {
    try {
      window.dispatchEvent(new CustomEvent('pae-agent-risk', { detail: { ack: riskAcked() } }));
    } catch (e) {}
    var agent = window.PA && window.PA.agent;
    if (agent && typeof agent.syncRisk === 'function') {
      try { agent.syncRisk(); } catch (e) {}
    }
  }

  function setRiskBlocked(on) {
    var chat = document.getElementById('chat');
    var block = document.getElementById('agentRiskBlock');
    if (chat) chat.classList.toggle('is-risk-blocked', !!on);
    if (block) block.hidden = !on;
    notifyAgentRisk();
  }

  /** Gradio 进程启动时会把壳 HTML 读进内存；仅改 index.html 不重启时页面可能没有弹窗节点。
   *  shell.js 每次刷新都会加载，因此缺节点时在此补上。 */
  function ensureRiskDom() {
    var chat = document.getElementById('chat');
    if (chat && !document.getElementById('agentRiskBlock')) {
      var block = document.createElement('div');
      block.id = 'agentRiskBlock';
      block.className = 'chat-risk-block';
      block.hidden = true;
      block.innerHTML = '<p>须知晓外网分析风险后才能使用分析助手。</p>' +
        '<button type="button" id="btnAgentRiskRetry" class="primary">知晓风险并继续</button>';
      chat.appendChild(block);
    }
    if (!document.getElementById('agentRiskModal')) {
      // Append to body: #pae-shell / Gradio wrappers may clip fixed overlays.
      var modal = document.createElement('div');
      modal.id = 'agentRiskModal';
      modal.className = 'home-modal';
      modal.hidden = true;
      modal.innerHTML =
        '<div class="home-modal-backdrop" aria-hidden="true"></div>' +
        '<div class="home-modal-box feedback-modal-box" role="dialog" aria-modal="true" aria-labelledby="agentRiskTitle">' +
        '<h3 id="agentRiskTitle">使用分析助手前请确认</h3>' +
        '<p>提问时会把<strong>当前数据组快照</strong>发给外网大模型（含 Profiling 算子名、耗时等<strong>聚合结果</strong>，以及助手 tool 返回）。</p>' +
        '<p>原始 Profiling CSV / 日志原文留在浏览器，不上传。</p>' +
        '<p>不知晓上述风险则<strong>不能使用</strong>分析助手。</p>' +
        '<div class="home-modal-actions">' +
        '<button type="button" id="btnAgentRiskDecline">暂不使用</button>' +
        '<button type="button" id="btnAgentRiskAccept" class="primary">知晓风险并继续</button>' +
        '</div></div>';
      document.body.appendChild(modal);
    }
  }

  function agentRiskUI() {
    ensureRiskDom();
    var modal = document.getElementById('agentRiskModal');
    var accept = document.getElementById('btnAgentRiskAccept');
    var decline = document.getElementById('btnAgentRiskDecline');
    var retry = document.getElementById('btnAgentRiskRetry');
    if (!modal || !accept || !decline) return;
    if (modal.getAttribute('data-pae-bound')) return;
    modal.setAttribute('data-pae-bound', '1');

    function openModal() {
      modal.hidden = false;
      try { accept.focus(); } catch (e) {}
    }
    function closeModal() {
      modal.hidden = true;
    }
    function acceptRisk() {
      try { localStorage.setItem(RISK_KEY, '1'); } catch (e) {}
      closeModal();
      setRiskBlocked(false);
    }
    function declineRisk() {
      closeModal();
      setRiskBlocked(true);
    }

    accept.addEventListener('click', acceptRisk);
    decline.addEventListener('click', declineRisk);
    if (retry) retry.addEventListener('click', openModal);
    // 不能点遮罩空白处当同意；Escape 等价暂不使用
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && !modal.hidden) declineRisk();
    });

    window.paeAgentRiskAcked = riskAcked;
    window.paeOpenAgentRisk = openModal;

    if (riskAcked()) {
      setRiskBlocked(false);
      return;
    }
    setRiskBlocked(true);
    openModal();
  }

  function chatResize() {
    var KEYC = 'paeChatCollapsed';
    var WKEY = 'paeChatW';
    var MIN = 260;
    var MAX = 800;
    var root = document.documentElement;
    var btn = document.getElementById('btnChatToggle');
    var hide = document.getElementById('btnChatHide');
    var handle = document.getElementById('chatResize');
    if (handle && handle.getAttribute('data-pae-bound')) return;
    if (handle) handle.setAttribute('data-pae-bound', '1');
    function setCollapsed(on) {
      root.classList.toggle('chat-collapsed', !!on);
      try { localStorage.setItem(KEYC, on ? '1' : '0'); } catch (e) {}
      sync();
      if (!on && typeof window.paeAgentRiskAcked === 'function' && !window.paeAgentRiskAcked()) {
        if (typeof window.paeOpenAgentRisk === 'function') window.paeOpenAgentRisk();
      }
    }
    function sync() {
      var on = root.classList.contains('chat-collapsed');
      if (btn) {
        btn.title = on ? '显示分析助手' : '隐藏分析助手';
        btn.setAttribute('aria-expanded', on ? 'false' : 'true');
      }
    }
    function clamp(w) {
      var max = Math.min(MAX, Math.floor(window.innerWidth * 0.45));
      if (max < MIN) max = MIN;
      return Math.max(MIN, Math.min(max, w));
    }
    function applyW(w) {
      root.style.setProperty('--chat-w', w + 'px');
    }
    if (btn && !btn.getAttribute('data-pae-bound')) {
      btn.setAttribute('data-pae-bound', '1');
      btn.addEventListener('click', function () { setCollapsed(!root.classList.contains('chat-collapsed')); });
    }
    if (hide && !hide.getAttribute('data-pae-bound')) {
      hide.setAttribute('data-pae-bound', '1');
      hide.addEventListener('click', function () { setCollapsed(true); });
    }
    try {
      var saved = parseInt(localStorage.getItem(WKEY), 10);
      if (saved === saved) applyW(clamp(saved));
    } catch (e) {}
    if (handle) {
      var drag = null;
      handle.addEventListener('pointerdown', function (e) {
        if (root.classList.contains('chat-collapsed')) return;
        e.preventDefault();
        try { handle.setPointerCapture(e.pointerId); } catch (err) {}
        var cur = parseInt(getComputedStyle(root).getPropertyValue('--chat-w'), 10);
        drag = { x: e.clientX, w: cur === cur ? cur : 360 };
        root.classList.add('chat-resizing');
      });
      handle.addEventListener('pointermove', function (e) {
        if (!drag) return;
        var raw = drag.w + (drag.x - e.clientX);
        if (raw < 160) {
          var keep = parseInt(getComputedStyle(root).getPropertyValue('--chat-w'), 10);
          if (keep === keep) {
            try { localStorage.setItem(WKEY, String(keep)); } catch (err) {}
          }
          setCollapsed(true);
          drag = null;
          root.classList.remove('chat-resizing');
          return;
        }
        applyW(clamp(raw));
      });
      function endDrag() {
        if (!drag) { root.classList.remove('chat-resizing'); return; }
        drag = null;
        root.classList.remove('chat-resizing');
        var w = parseInt(getComputedStyle(root).getPropertyValue('--chat-w'), 10);
        if (w === w) {
          try { localStorage.setItem(WKEY, String(w)); } catch (err) {}
        }
      }
      handle.addEventListener('pointerup', endDrag);
      handle.addEventListener('pointercancel', endDrag);
      handle.addEventListener('dblclick', function () {
        applyW(360);
        try { localStorage.setItem(WKEY, '360'); } catch (e) {}
      });
    }
    sync();
  }

  function boot() {
    if (window.__paeShellBooted) return true;
    if (!document.getElementById('pae-shell')) return false;
    window.__paeShellBooted = true;
    navToggle();
    themeToggle();
    feedbackUI();
    agentRiskUI();
    chatResize();
    if (window.PA && window.PA.host) {
      if (window.PA.host.on) {
        window.PA.host.on('activated', applyProfilingCtx);
        window.PA.host.on('cleared', applyProfilingCtx);
      }
      var cur = window.PA.host.current && window.PA.host.current();
      if (cur) applyProfilingCtx(cur);
    }
    go(pageFromHash(), false);
    return true;
  }

  function waitBoot() {
    if (boot()) return;
    var ob = new MutationObserver(function () {
      if (boot()) ob.disconnect();
    });
    ob.observe(document.documentElement, { childList: true, subtree: true });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', waitBoot);
  else waitBoot();
})();
