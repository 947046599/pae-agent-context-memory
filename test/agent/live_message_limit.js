#!/usr/bin/env node
/*
 * 长对话消息条数上限回归（可选、手动运行；真实调用模型约 2 次）。
 * 运行（仓库根）：node test/agent/live_message_limit.js
 * 前置：前端 3000、后端 8000 已启动并配置 OPENAI_MODEL；本机有 Chrome 或 Edge（可用 CHROME 指定路径）。
 * 复现：在 IndexedDB 放入 33 轮工具对话（折算 132 条 Chat Completions 消息，加系统提示与新提问 = 134 条，
 *   超过后端 128 条上限，旧逻辑会被 400「对话过长」拒绝）；发一轮新提问，预期助手先摘要压缩旧轮次、
 *   按轮裁剪并把旧原文归档，然后正常回答，不再报 400。
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const PORT = Number(process.env.LIVE_LIMIT_CDP_PORT || 9350);
const BASE = process.env.LIVE_BASE_URL || 'http://127.0.0.1:3000/';
const PROFILE = path.join(os.tmpdir(), 'pae-agent-msg-limit-' + Date.now());
const QUESTION = '请只回复 OK。';
const READY = `(() => {
  const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
  const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
  return !!(box && !box.disabled && send && !send.disabled);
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

function connect(wsUrl) {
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
      if (m.id == null) return;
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
    await sleep(200);
  }
  return false;
}

async function main() {
  const chrome = resolveBrowser();
  fs.mkdirSync(PROFILE, { recursive: true });
  const child = spawn(chrome, [
    '--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run', '--disable-extensions',
    '--disable-background-networking', '--remote-debugging-port=' + PORT, '--user-data-dir=' + PROFILE, 'about:blank',
  ], { stdio: 'ignore' });
  let cdp = null;
  try {
    let list = null;
    for (let i = 0; i < 100 && !list; i++) {
      try { list = await (await fetch('http://127.0.0.1:' + PORT + '/json/list')).json(); } catch (e) { await sleep(200); }
    }
    if (!list) throw new Error('浏览器调试端口未就绪：' + chrome);
    const page = list.find((t) => t.type === 'page');
    cdp = await connect(page.webSocketDebuggerUrl);
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Page.addScriptToEvaluateOnNewDocument', {
      source: "try { localStorage.setItem('paeAgentRiskAck', '1'); } catch (e) {}",
    });
    await cdp.send('Page.navigate', { url: BASE + '#vllm-scheduler' });
    if (!await waitFor(cdp, READY, 25_000)) throw new Error('助手输入框未就绪');

    // 注入 33 轮工具对话：每轮 4 条 Chat Completions 消息 -> 132 条；加系统 + 新提问 = 134 > 128
    const seeded = await evalJS(cdp, `(async () => {
      const id = 'seed-message-limit';
      const items = [];
      for (let i = 1; i <= 33; i++) {
        items.push({ role: 'user', content: '第' + i + '轮问题：看下调度参数' });
        items.push({ type: 'function_call', callId: 'c' + i, name: 'get_scheduler_context', arguments: '{}' });
        items.push({ type: 'function_call_result', callId: 'c' + i, name: 'get_scheduler_context', status: 'completed', output: { type: 'text', text: '{"ok":true,"round":' + i + '}' } });
        items.push({ role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '第' + i + '轮回答：参数正常。' }] });
      }
      const now = Date.now();
      const conv = { id, title: '消息上限回归', createdAt: now, updatedAt: now, items, skills: [], fetch: [], summary: null, summaryIssue: null, usage: null };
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
      return { id, items: items.length, messages: 33 * 4 };
    })()`, true);
    await cdp.send('Page.reload');
    await sleep(600);
    if (!await waitFor(cdp, READY, 25_000)) throw new Error('写入长对话后刷新未就绪');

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
    if (!await waitFor(cdp, doneExpr, 240_000)) throw new Error('等待助手回答超时（可能在摘要压缩）');
    const answer = await evalJS(cdp, `(() => {
      const msgs = document.querySelectorAll('#chatMount .pae-chat-log .pae-chat-msg');
      const last = msgs[msgs.length - 1];
      return { cls: last ? last.className : '', text: last ? (last.textContent || '') : '' };
    })()`);
    if (/(^|\s)err(\s|$)/.test(answer.cls) || /对话过长|最多 128 条/.test(answer.text)) {
      throw new Error('仍然报消息条数错误：' + answer.text.slice(0, 240));
    }
    if (!answer.text.trim()) throw new Error('回答为空');

    const after = await evalJS(cdp, `(async () => new Promise((resolve, reject) => {
      const req = indexedDB.open('paeAgentStore');
      req.onerror = () => reject(req.error || new Error('打开 IndexedDB 失败'));
      req.onsuccess = () => {
        const db = req.result;
        try {
          const tx = db.transaction('conversations', 'readonly');
          const get = tx.objectStore('conversations').get(${JSON.stringify(seeded.id)});
          get.onsuccess = () => {
            const row = get.result || {};
            db.close();
            resolve({
              items: Array.isArray(row.items) ? row.items.length : -1,
              summary: row.summary ? { mode: row.summary.mode, covered: row.summary.covered } : null,
            });
          };
          get.onerror = () => { db.close(); reject(get.error || new Error('读会话失败')); };
        } catch (e) { try { db.close(); } catch (e2) {} reject(e); }
      };
    }))()`, true);
    if (!(after.items >= 0 && after.items < seeded.items)) throw new Error('旧轮次没有被裁剪：' + JSON.stringify({ seeded, after }));
    if (!after.summary) throw new Error('旧轮次压缩后没有摘要：' + JSON.stringify(after));
    console.log('消息条数上限回归通过：注入 ' + seeded.messages + ' 条历史消息（+系统/新提问=134 > 128）；'
      + '助手未报 400，摘要=' + JSON.stringify(after.summary) + '，条目 ' + seeded.items + ' → ' + after.items
      + '；回答：' + answer.text.replace(/\s+/g, ' ').slice(0, 60));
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
  console.error('消息条数上限回归失败：' + (err && err.message ? err.message : err));
  process.exit(1);
});
