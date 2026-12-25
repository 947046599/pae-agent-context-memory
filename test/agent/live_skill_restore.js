#!/usr/bin/env node
/*
 * 技能目录晚到的回归（可选、手动运行；真实调用模型 1 次）。
 * 运行（仓库根）：node test/agent/live_skill_restore.js
 * 复现：刷新时恢复一条已激活 vllm-scheduler 的历史对话，同时用 CDP 故意把 /skills/catalog.json 拖住，
 *   让「恢复技能正文」先于「目录加载」完成（旧逻辑会把 tools 丢成 [] 并写进缓存，之后 activate_skill 一直返回 tools: []）。
 * 预期：放行目录后回填 tools，本轮发给后端的 tools 列表里包含 get_scheduler_context / simulate_scheduler / skill_detect。
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const PORT = Number(process.env.LIVE_SKILL_CDP_PORT || 9352);
const BASE = process.env.LIVE_BASE_URL || 'http://127.0.0.1:3000/';
const PROFILE = path.join(os.tmpdir(), 'pae-agent-skill-restore-' + Date.now());
const QUESTION = '请只回复 OK。';
const READY = `(() => {
  const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
  const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
  return !!(box && !box.disabled && send && !send.disabled && window.paePage && window.paePage() === 'vllm-scheduler');
})()`;

function resolveBrowser() {
  if (process.env.CHROME) return process.env.CHROME;
  const candidates = [
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ];
  for (const p of candidates) if (fs.existsSync(p)) return p;
  return 'google-chrome';
}

function connect(wsUrl, events) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(wsUrl);
    const pending = new Map();
    let id = 0;
    ws.onopen = () => resolve({
      send(method, params) {
        return new Promise((res, rej) => {
          const mid = ++id;
          pending.set(mid, { resolve: res, reject: rej });
          ws.send(JSON.stringify({ id: mid, method, params: params || {} }));
        });
      },
      close() { try { ws.close(); } catch (e) { /* 已关闭 */ } },
    });
    ws.onerror = () => reject(new Error('浏览器调试连接失败：' + wsUrl));
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.id == null) {
        if (m.method && events) events.push(m);
        return;
      }
      const p = pending.get(m.id);
      if (!p) return;
      pending.delete(m.id);
      if (m.error) p.reject(new Error(m.error.message)); else p.resolve(m.result);
    };
  });
}

async function evalJS(cdp, expression, awaitPromise) {
  const r = await cdp.send('Runtime.evaluate', { expression, awaitPromise: !!awaitPromise, returnByValue: true });
  if (r.exceptionDetails) {
    const detail = r.exceptionDetails.exception ? (r.exceptionDetails.exception.description || r.exceptionDetails.exception.value) : r.exceptionDetails.text;
    throw new Error('页面脚本异常：' + detail);
  }
  return r.result ? r.result.value : undefined;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitFor(cdp, expression, timeoutMs) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    try { if (await evalJS(cdp, expression, true)) return true; } catch (e) { /* 页面未就绪 */ }
    await sleep(150);
  }
  return false;
}

async function waitEvent(events, predicate, timeoutMs) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    const found = events.find(predicate);
    if (found) return found;
    await sleep(100);
  }
  return null;
}

async function main() {
  const chrome = resolveBrowser();
  fs.mkdirSync(PROFILE, { recursive: true });
  const child = spawn(chrome, [
    '--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run', '--disable-extensions',
    '--disable-background-networking', '--remote-debugging-port=' + PORT, '--user-data-dir=' + PROFILE, 'about:blank',
  ], { stdio: 'ignore' });
  const events = [];
  let cdp = null;
  try {
    let list = null;
    for (let i = 0; i < 100 && !list; i++) {
      try { list = await (await fetch('http://127.0.0.1:' + PORT + '/json/list')).json(); } catch (e) { await sleep(200); }
    }
    if (!list) throw new Error('浏览器调试端口未就绪：' + chrome);
    const page = list.find((t) => t.type === 'page');
    cdp = await connect(page.webSocketDebuggerUrl, events);
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Network.enable', { maxPostDataSize: 2_000_000 });
    await cdp.send('Page.addScriptToEvaluateOnNewDocument', {
      source: "try { localStorage.setItem('paeAgentRiskAck', '1'); } catch (e) {}",
    });
    await cdp.send('Page.navigate', { url: BASE + '#vllm-scheduler' });
    if (!await waitFor(cdp, READY, 25_000)) throw new Error('调度仿真页助手未就绪');

    // 写入一条历史：已激活 vllm-scheduler（tools 齐全），供刷新时恢复技能状态
    await evalJS(cdp, `(async () => {
      const id = 'seed-skill-restore';
      const items = [
        { role: 'user', content: '继续用调度仿真。' },
        { type: 'function_call', callId: 'act-vllm', name: 'activate_skill', arguments: JSON.stringify({ skill_id: 'vllm-scheduler' }) },
        { type: 'function_call_result', callId: 'act-vllm', name: 'activate_skill', status: 'completed', output: { type: 'text', text: JSON.stringify({ ok: true, id: 'vllm-scheduler', tools: ['get_scheduler_context', 'simulate_scheduler', 'skill_detect'] }) } },
        { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '已激活调度仿真技能。' }] },
      ];
      const now = Date.now();
      const conv = { id, title: '技能目录回填回归', createdAt: now, updatedAt: now, items, skills: ['vllm-scheduler'], fetch: [], summary: null, summaryIssue: null, usage: null };
      await new Promise((resolve, reject) => {
        const req = indexedDB.open('paeAgentStore');
        req.onerror = () => reject(req.error || new Error('打开 IndexedDB 失败'));
        req.onsuccess = () => {
          const db = req.result;
          try {
            const tx = db.transaction('conversations', 'readwrite');
            tx.objectStore('conversations').put(conv);
            tx.oncomplete = () => { db.close(); resolve(true); };
            tx.onerror = () => { db.close(); reject(tx.error || new Error('写会话失败')); };
          } catch (e) { try { db.close(); } catch (e2) {} reject(e); }
        };
      });
      sessionStorage.setItem('paeAgent:activeConv', id);
      return id;
    })()`, true);

    // 刷新时故意扣住 /skills/catalog.json，让 restoreSkill 先拉到正文（目录此时为空）
    events.length = 0;
    await cdp.send('Fetch.enable', { patterns: [{ urlPattern: '*skills/catalog.json*', requestStage: 'Request' }] });
    await cdp.send('Page.reload');
    const paused = await waitEvent(events, (m) => m.method === 'Fetch.requestPaused'
      && m.params && m.params.request && m.params.request.url.indexOf('/skills/catalog.json') >= 0, 15_000);
    if (!paused) throw new Error('未拦截到刷新后的 skills/catalog.json 请求');
    // 等技能正文恢复完成（不拦截 SKILL.md）
    for (let i = 0; i < 50; i++) {
      if (events.some((m) => m.method === 'Network.responseReceived'
        && m.params && m.params.response && m.params.response.url.indexOf('/skills/vllm-scheduler/SKILL.md') >= 0)) break;
      await sleep(100);
    }
    await sleep(700);
    await cdp.send('Fetch.continueRequest', { requestId: paused.params.requestId });
    await cdp.send('Fetch.disable');
    if (!await waitFor(cdp, READY, 25_000)) throw new Error('放行目录后调度仿真页助手未就绪');
    await sleep(600);

    // 发一条极短问题，抓发给后端的 tools 列表
    events.length = 0;
    const before = await evalJS(cdp, `document.querySelectorAll('#chatMount .pae-chat-log .pae-chat-msg').length`);
    await evalJS(cdp, `(() => {
      const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
      box.value = ${JSON.stringify(QUESTION)};
      box.dispatchEvent(new Event('input', { bubbles: true }));
      document.querySelector('#chatMount .pae-chat-input-row button.primary').click();
      return true;
    })()`);
    const doneExpr = `(() => {
      const log = document.querySelector('#chatMount .pae-chat-log');
      if (!log) return false;
      const msgs = log.querySelectorAll('.pae-chat-msg');
      if (msgs.length <= ${before}) return false;
      const last = msgs[msgs.length - 1];
      const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
      return !!(last && /(^|\\s)(md|err)(\\s|$)/.test(last.className) && send && !send.disabled);
    })()`;
    if (!await waitFor(cdp, doneExpr, 120_000)) throw new Error('等待助手回答超时');
    const answer = await evalJS(cdp, `(() => {
      const msgs = document.querySelectorAll('#chatMount .pae-chat-log .pae-chat-msg');
      const last = msgs[msgs.length - 1];
      return { cls: last ? last.className : '', text: last ? (last.textContent || '') : '' };
    })()`);
    if (/(^|\s)err(\s|$)/.test(answer.cls)) throw new Error('助手回答报错：' + answer.text.slice(0, 160));

    const chatReqs = events.filter((m) => m.method === 'Network.requestWillBeSent'
      && m.params && m.params.request && String(m.params.request.url).indexOf('/api/v1/profiling-openai/chat/completions') >= 0
      && m.params.request.postData);
    if (!chatReqs.length) throw new Error('没有抓到发往后端的 chat/completions 请求');
    let toolNames = [];
    for (const evt of chatReqs) {
      try {
        const body = JSON.parse(evt.params.request.postData);
        const tools = Array.isArray(body.tools) ? body.tools : [];
        const names = tools.map((t) => (t && t.function && t.function.name) || (t && t.name) || '').filter(Boolean);
        if (names.length > toolNames.length) toolNames = names;
      } catch (e) { /* 忽略非 JSON 请求体 */ }
    }
    const need = ['get_scheduler_context', 'simulate_scheduler', 'skill_detect'];
    const missing = need.filter((name) => toolNames.indexOf(name) < 0);
    if (missing.length) throw new Error('目录晚到后技能工具仍未注册，缺少：' + missing.join(', ') + '；实际工具：' + toolNames.join(', '));
    console.log('技能目录晚到回填验收通过：扣住 catalog 先恢复 SKILL.md，放行后本轮后端收到的 tools 含 '
      + need.join(' / ') + '（共 ' + toolNames.length + ' 个工具）；页面=' + await evalJS(cdp, 'window.paePage()')
      + '；回答：' + answer.text.replace(/\s+/g, ' ').slice(0, 40));
  } finally {
    if (cdp) { try { await cdp.send('Browser.close'); } catch (e) { /* 已关闭 */ } cdp.close(); }
    try { child.kill(); } catch (e) { /* 已退出 */ }
    await sleep(300);
    const resolved = path.resolve(PROFILE);
    if (resolved.startsWith(path.resolve(os.tmpdir()) + path.sep)) {
      try { fs.rmSync(resolved, { recursive: true, force: true, maxRetries: 3 }); } catch (e) { /* 临时目录清理失败不影响结果 */ }
    }
  }
}

main().catch((err) => {
  console.error('技能目录晚到回填验收失败：' + (err && err.message ? err.message : err));
  process.exit(1);
});
