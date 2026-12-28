#!/usr/bin/env node
/*
 * 页面工具隔离验收（可选、手动运行；不调用模型）。
 * 运行（仓库根）：node test/agent/live_page_tool_scope.js
 * 复现：历史里同时激活 vllm-scheduler 和 kv-calculator；切到显存页后拦截请求，确认调度工具不再下发给模型；
 * 再切回调度页，确认显存工具不再下发、调度工具恢复。
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const PORT = Number(process.env.LIVE_PAGE_SCOPE_CDP_PORT || 9354);
const BASE = process.env.LIVE_BASE_URL || 'http://127.0.0.1:3000/';
const PROFILE = path.join(os.tmpdir(), 'pae-agent-page-scope-' + Date.now());
const CONFIG = {
  contextWindowTokens: 32000,
  outputReserveTokens: 2000,
  safetyMarginRatio: 0.05,
  toolLoopReserveRatio: 0.05,
  summaryTriggerRatio: 0.75,
  contextBudgetRatio: 0.5,
};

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
        if (events) events.push(m);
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
    const detail = r.exceptionDetails.exception
      ? (r.exceptionDetails.exception.description || r.exceptionDetails.exception.value)
      : r.exceptionDetails.text;
    throw new Error('页面脚本异常：' + detail);
  }
  return r.result ? r.result.value : undefined;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitFor(cdp, expression, timeoutMs) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    try { if (await evalJS(cdp, expression, true)) return true; } catch (e) { /* 页面未就绪 */ }
    await sleep(120);
  }
  return false;
}

async function waitEvent(events, predicate, timeoutMs) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    const found = events.find(predicate);
    if (found) return found;
    await sleep(50);
  }
  return null;
}

const READY = (page) => `(() => {
  const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
  const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
  return !!(window.paePage && window.paePage() === ${JSON.stringify(page)}
    && box && !box.disabled && send && !send.disabled);
})()`;

function toolNamesOf(requestBody) {
  const body = JSON.parse(String(requestBody || '{}'));
  const tools = Array.isArray(body.tools) ? body.tools : [];
  return tools.map((t) => (t && t.function && t.function.name) || (t && t.name) || '').filter(Boolean);
}

async function askAndCaptureTools(cdp, events, page, question) {
  const ready = await waitFor(cdp, READY(page), 20_000);
  if (!ready) throw new Error(page + ' 页面助手未就绪');
  events.length = 0;
  await cdp.send('Fetch.enable', {
    patterns: [{ urlPattern: '*profiling-openai/chat/completions*', requestStage: 'Request' }],
  });
  await evalJS(cdp, `(() => {
    const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
    box.value = ${JSON.stringify(question)};
    box.dispatchEvent(new Event('input', { bubbles: true }));
    document.querySelector('#chatMount .pae-chat-input-row button.primary').click();
    return true;
  })()`);
  const paused = await waitEvent(events, (m) => m.method === 'Fetch.requestPaused'
    && m.params && m.params.request
    && String(m.params.request.url).includes('/profiling-openai/chat/completions'), 15_000);
  if (!paused) throw new Error(page + ' 未抓到发往后端的模型请求');
  const names = toolNamesOf(paused.params.request.postData);
  await cdp.send('Fetch.failRequest', { requestId: paused.params.requestId, errorReason: 'Aborted' });
  await cdp.send('Fetch.disable');
  const unlocked = await waitFor(cdp, `(() => {
    const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
    const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
    return !!(box && !box.disabled && send && !send.disabled);
  })()`, 15_000);
  if (!unlocked) throw new Error('中断模型请求后输入框没有恢复');
  return names;
}

async function seedSkills() {
  return `(() => {
    const id = 'seed-page-scope';
    const activation = (skillId, callId) => [
      { type: 'function_call', callId, name: 'activate_skill', arguments: JSON.stringify({ skill_id: skillId }) },
      { type: 'function_call_result', callId, name: 'activate_skill', status: 'completed',
        output: { type: 'text', text: JSON.stringify({ ok: true, id: skillId }) } },
    ];
    const items = [
      { role: 'user', content: '先看调度，再看显存。' },
      ...activation('vllm-scheduler', 'act-sched'),
      ...activation('kv-calculator', 'act-kv'),
      { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '两个技能已激活。' }] },
    ];
    const now = Date.now();
    const conv = {
      id, title: '页面工具隔离', createdAt: now, updatedAt: now, items,
      skills: ['vllm-scheduler', 'kv-calculator'], fetch: [], summary: null, summaryIssue: null, usage: null,
    };
    return new Promise((resolve, reject) => {
      const req = indexedDB.open('paeAgentStore');
      req.onerror = () => reject(req.error || new Error('打开 IndexedDB 失败'));
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction('conversations', 'readwrite');
        tx.objectStore('conversations').put(conv);
        tx.oncomplete = () => { db.close(); resolve(id); };
        tx.onerror = () => { db.close(); reject(tx.error || new Error('写会话失败')); };
      };
    });
  })()`;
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
    await cdp.send('Network.enable');
    await cdp.send('Page.addScriptToEvaluateOnNewDocument', {
      source: 'try { localStorage.setItem("paeAgentRiskAck", "1"); } catch (e) {}\n'
        + 'window.PAE_AGENT_CONFIG = ' + JSON.stringify(CONFIG) + ';',
    });
    await cdp.send('Page.navigate', { url: BASE + '#vllm-scheduler' });
    if (!await waitFor(cdp, READY('vllm-scheduler'), 25_000)) throw new Error('调度仿真页未就绪');
    await evalJS(cdp, await seedSkills(), true);
    await evalJS(cdp, `sessionStorage.setItem('paeAgent:activeConv', 'seed-page-scope'); true`);
    await cdp.send('Page.reload');
    if (!await waitFor(cdp, READY('vllm-scheduler'), 25_000)) throw new Error('刷新后调度仿真页未就绪');
    await sleep(1200);

    await evalJS(cdp, `location.hash = '#kv-calculator'; true`);
    const kvTools = await askAndCaptureTools(cdp, events, 'kv-calculator', '页面工具隔离测试');
    const forbiddenOnKv = ['get_scheduler_context', 'simulate_scheduler'].filter((n) => kvTools.includes(n));
    if (forbiddenOnKv.length) throw new Error('显存页仍暴露调度工具：' + forbiddenOnKv.join(', ') + '；实际=' + kvTools.join(', '));
    if (!kvTools.includes('get_memory_context') || !kvTools.includes('estimate_memory')) {
      throw new Error('显存页缺少显存工具：' + kvTools.join(', '));
    }

    await evalJS(cdp, `location.hash = '#vllm-scheduler'; true`);
    const schedulerTools = await askAndCaptureTools(cdp, events, 'vllm-scheduler', '页面工具隔离测试');
    const forbiddenOnScheduler = ['get_memory_context', 'estimate_memory'].filter((n) => schedulerTools.includes(n));
    if (forbiddenOnScheduler.length) {
      throw new Error('调度页仍暴露显存工具：' + forbiddenOnScheduler.join(', ') + '；实际=' + schedulerTools.join(', '));
    }
    if (!schedulerTools.includes('get_scheduler_context') || !schedulerTools.includes('simulate_scheduler')) {
      throw new Error('调度页缺少调度工具：' + schedulerTools.join(', '));
    }
    console.log('页面工具隔离验收通过：显存页工具=' + kvTools.join(', ')
      + '；调度页工具=' + schedulerTools.join(', '));
  } finally {
    if (cdp) { try { await cdp.send('Browser.close'); } catch (e) { /* 已关闭 */ } cdp.close(); }
    try { child.kill(); } catch (e) { /* 已退出 */ }
    await sleep(300);
    const resolved = path.resolve(PROFILE);
    if (resolved.startsWith(path.resolve(os.tmpdir()) + path.sep)) {
      try { fs.rmSync(resolved, { recursive: true, force: true, maxRetries: 3 }); } catch (e) { /* 清理失败不影响结果 */ }
    }
  }
}

main().catch((err) => {
  console.error('页面工具隔离验收失败：' + (err && err.message ? err.message : err));
  process.exit(1);
});
