#!/usr/bin/env node
/*
 * 回答完成态验收（可选、手动运行；真实调用模型 1 次）。
 * 运行（仓库根）：node test/agent/live_answer_responsiveness.js
 * 做法：用 32K 小窗口和 5.4K 字符历史触发后台摘要，故意卡住摘要请求；
 * 期望回答已显示且输入框/发送按钮立即恢复，不等待摘要模型返回。
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const PORT = Number(process.env.LIVE_RESPONSIVE_CDP_PORT || 9355);
const BASE = process.env.LIVE_BASE_URL || 'http://127.0.0.1:3000/';
const PROFILE = path.join(os.tmpdir(), 'pae-agent-responsive-' + Date.now());
const CONFIG = {
  contextWindowTokens: 32000,
  outputReserveTokens: 2000,
  safetyMarginRatio: 0.05,
  toolLoopReserveRatio: 0.05,
  summaryTriggerRatio: 0.75,
  contextBudgetRatio: 0.5,
};
const QUESTION = '请只回复 OK，不要调用任何工具。';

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
        events.push(m);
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
    await sleep(150);
  }
  return false;
}

function isSummaryRequest(request) {
  try {
    const body = JSON.parse(String(request.postData || '{}'));
    const first = Array.isArray(body.messages) ? body.messages[0] : null;
    const text = first && typeof first.content === 'string' ? first.content : '';
    return text.includes('你是对话摘要器');
  } catch (e) {
    return false;
  }
}

function seedConversation() {
  return `(() => {
    const historyText = 'a'.repeat(5400);
    const now = Date.now();
    const conv = {
      id: 'seed-responsiveness', title: '回答完成态', createdAt: now, updatedAt: now,
      items: [
        { role: 'user', content: '这是一段旧历史。' },
        { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: historyText }] },
      ],
      skills: [], fetch: [], summary: null, summaryIssue: null, usage: null,
    };
    return new Promise((resolve, reject) => {
      const req = indexedDB.open('paeAgentStore');
      req.onerror = () => reject(req.error || new Error('打开 IndexedDB 失败'));
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction('conversations', 'readwrite');
        tx.objectStore('conversations').put(conv);
        tx.oncomplete = () => { db.close(); resolve(true); };
        tx.onerror = () => { db.close(); reject(tx.error || new Error('写会话失败')); };
      };
    });
  })()`;
}

function summaryResponseBody() {
  return JSON.stringify({
    id: 'chatcmpl-summary-test',
    object: 'chat.completion',
    created: Math.floor(Date.now() / 1000),
    model: 'profiling',
    choices: [{
      index: 0,
      message: {
        role: 'assistant',
        content: JSON.stringify({
          topic: '回答完成态测试',
          conclusions: ['摘要不会阻塞输入框'],
          keyData: [],
          context: [],
          openQuestions: [],
        }),
      },
      finish_reason: 'stop',
    }],
    usage: { prompt_tokens: 10, completion_tokens: 10, total_tokens: 20 },
  });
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
  let pumpStop = false;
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
    await cdp.send('Page.addScriptToEvaluateOnNewDocument', {
      source: 'try { localStorage.setItem("paeAgentRiskAck", "1"); } catch (e) {}\n'
        + 'window.PAE_AGENT_CONFIG = ' + JSON.stringify(CONFIG) + ';',
    });
    await cdp.send('Page.navigate', { url: BASE + '#home' });
    if (!await waitFor(cdp, `(() => {
      const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
      return !!(box && !box.disabled);
    })()`, 25_000)) throw new Error('助手未就绪');
    await evalJS(cdp, seedConversation(), true);
    await evalJS(cdp, `sessionStorage.setItem('paeAgent:activeConv', 'seed-responsiveness'); true`);
    await cdp.send('Page.reload');
    if (!await waitFor(cdp, `(() => {
      const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
      const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
      const log = document.querySelector('#chatMount .pae-chat-log');
      return !!(box && !box.disabled && send && !send.disabled && log && log.querySelectorAll('.pae-chat-msg').length >= 2);
    })()`, 25_000)) throw new Error('刷新后历史对话未就绪');

    let summaryPaused = null;
    let cursor = 0;
    const pump = (async () => {
      while (!pumpStop) {
        while (cursor < events.length) {
          const m = events[cursor++];
          if (m.method !== 'Fetch.requestPaused') continue;
          const request = m.params && m.params.request;
          if (request && isSummaryRequest(request)) {
            if (!summaryPaused) summaryPaused = m;
            continue;
          }
          try {
            await cdp.send('Fetch.continueRequest', { requestId: m.params.requestId });
          } catch (e) { /* 页面或请求已关闭 */ }
        }
        await sleep(20);
      }
    })();
    await cdp.send('Fetch.enable', {
      patterns: [{ urlPattern: '*profiling-openai/chat/completions*', requestStage: 'Request' }],
    });
    const beforeMsgs = await evalJS(cdp, `document.querySelectorAll('#chatMount .pae-chat-log .pae-chat-msg').length`);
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
      if (msgs.length <= ${beforeMsgs}) return false;
      const last = msgs[msgs.length - 1];
      const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
      const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
      return !!(last && /(^|\\s)md(\\s|$)/.test(last.className)
        && box && !box.disabled && send && !send.disabled);
    })()`;
    if (!await waitFor(cdp, doneExpr, 120_000)) {
      throw new Error('回答显示后输入框仍被摘要请求锁住（或模型回答超时）');
    }
    for (let i = 0; i < 50 && !summaryPaused; i++) await sleep(100);
    if (!summaryPaused) throw new Error('没有触发后台摘要请求，测试条件未命中');

    const state = await evalJS(cdp, `(() => {
      const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
      const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
      const msgs = document.querySelectorAll('#chatMount .pae-chat-log .pae-chat-msg');
      const last = msgs[msgs.length - 1];
      return {
        boxDisabled: box.disabled,
        sendDisabled: send.disabled,
        answer: last ? (last.textContent || '') : '',
        answerClass: last ? last.className : '',
      };
    })()`);
    if (state.boxDisabled || state.sendDisabled) throw new Error('摘要仍在等待时输入框或发送按钮被禁用');
    if (!/^(?:OK|ok)[.。!！]?$/.test(state.answer.trim())) {
      throw new Error('模型未按要求只回复 OK：' + state.answer.slice(0, 120));
    }

    await cdp.send('Fetch.fulfillRequest', {
      requestId: summaryPaused.params.requestId,
      responseCode: 200,
      responseHeaders: [{ name: 'Content-Type', value: 'application/json' }],
      body: Buffer.from(summaryResponseBody(), 'utf8').toString('base64'),
    });
    pumpStop = true;
    await pump;
    await cdp.send('Fetch.disable');
    const summarySaved = await waitFor(cdp, `(async () => {
      const row = await new Promise((resolve) => {
        const req = indexedDB.open('paeAgentStore');
        req.onerror = () => resolve(null);
        req.onsuccess = () => {
          const db = req.result;
          try {
            const tx = db.transaction('conversations', 'readonly');
            const get = tx.objectStore('conversations').get('seed-responsiveness');
            get.onsuccess = () => { const value = get.result; db.close(); resolve(value || null); };
            get.onerror = () => { db.close(); resolve(null); };
          } catch (e) { try { db.close(); } catch (e2) {} resolve(null); }
        };
      });
      return !!(row && row.summary && row.summary.topic === '回答完成态测试');
    })()`, 5000);
    if (!summarySaved) throw new Error('后台摘要返回后没有写回目标对话');
    console.log('回答完成态验收通过：后台摘要请求保持挂起时，回答=' + state.answer.trim()
      + '，输入框与发送按钮已恢复可用；摘要随后写回成功');
  } finally {
    pumpStop = true;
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
  console.error('回答完成态验收失败：' + (err && err.message ? err.message : err));
  process.exit(1);
});
