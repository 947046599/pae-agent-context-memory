#!/usr/bin/env node
/*
 * 浏览器跨标签页存档验收（可选、手动运行；不调用模型）。
 * 运行（仓库根）：node test/agent/live_cross_tab.js
 * 前置：前端 3000 已启动；本机有 Chrome 或 Edge（可用 CHROME 指定路径）。
 * 验证：A 标签页新建对话落 IndexedDB；新开 B 标签页能读到并看到历史列表；
 * B 再建对话后 A 无需刷新即收到变更通知；sessionStorage 不再存对话整包。
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const PORT = Number(process.env.CROSS_TAB_CDP_PORT || 9348);
const BASE = process.env.LIVE_BASE_URL || 'http://127.0.0.1:3000/';
const PROFILE = path.join(os.tmpdir(), 'pae-agent-cross-tab-' + Date.now());
const READY = `(() => {
  const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
  const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
  return !!(box && !box.disabled && send && !send.disabled);
})()`;
const READ_IDB = `(async () => {
  const rows = await new Promise((resolve) => {
    let req;
    try { req = indexedDB.open('paeAgentStore'); } catch (e) { resolve([]); return; }
    req.onerror = () => resolve([]);
    req.onsuccess = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains('conversations')) { db.close(); resolve([]); return; }
      try {
        const tx = db.transaction('conversations', 'readonly');
        const all = tx.objectStore('conversations').getAll();
        all.onsuccess = () => { const list = all.result || []; db.close(); resolve(list); };
        all.onerror = () => { db.close(); resolve([]); };
      } catch (e) { try { db.close(); } catch (e2) {} resolve([]); }
    };
  });
  return rows
    .map((r) => ({ id: r.id, title: r.title, updatedAt: r.updatedAt || 0, items: Array.isArray(r.items) ? r.items.length : 0 }))
    .sort((a, b) => b.updatedAt - a.updatedAt);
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
      if (m.error) p.reject(new Error(m.error.message));
      else p.resolve(m.result);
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

function sleep(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }

async function waitFor(cdp, expression, timeoutMs) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    try { if (await evalJS(cdp, expression, true)) return true; } catch (e) { /* 页面尚未就绪 */ }
    await sleep(200);
  }
  return false;
}

async function readIdb(cdp) {
  return (await evalJS(cdp, READ_IDB, true)) || [];
}

async function openNewTab(browserCdp, targetListUrl, url) {
  const created = await browserCdp.send('Target.createTarget', { url });
  const targetId = created && created.targetId;
  for (let i = 0; i < 50; i++) {
    const list = await (await fetch(targetListUrl)).json();
    const page = list.find((t) => t.id === targetId) || list.find((t) => t.url && t.url.indexOf(url) === 0);
    if (page && page.webSocketDebuggerUrl) return page;
    await sleep(150);
  }
  throw new Error('新标签页未出现在调试列表中');
}

async function historyCount(cdp) {
  return Number(await evalJS(cdp, `document.querySelectorAll('#chatMount .pae-hist-item').length`)) || 0;
}

async function main() {
  const chrome = resolveBrowser();
  fs.mkdirSync(PROFILE, { recursive: true });
  const child = spawn(chrome, [
    '--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run', '--disable-extensions',
    '--disable-background-networking', '--remote-debugging-port=' + PORT, '--user-data-dir=' + PROFILE, 'about:blank',
  ], { stdio: 'ignore' });
  let failed = 0;
  const tabs = [];
  try {
    const listUrl = 'http://127.0.0.1:' + PORT + '/json/list';
    let list = null;
    for (let i = 0; i < 100 && !list; i++) {
      try { list = await (await fetch(listUrl)).json(); } catch (e) { await sleep(200); }
    }
    if (!list) throw new Error('浏览器调试端口未就绪：' + chrome);
    const version = await (await fetch('http://127.0.0.1:' + PORT + '/json/version')).json();
    const browserCdp = await connect(version.webSocketDebuggerUrl);
    const pageA = list.find((t) => t.type === 'page');
    const cdpA = await connect(pageA.webSocketDebuggerUrl);
    tabs.push(cdpA);
    await cdpA.send('Page.enable');
    await cdpA.send('Runtime.enable');
    await cdpA.send('Page.addScriptToEvaluateOnNewDocument', {
      source: "try { localStorage.setItem('paeAgentRiskAck', '1'); } catch (e) {}",
    });
    await cdpA.send('Page.navigate', { url: BASE + '#home' });
    if (!await waitFor(cdpA, READY, 20_000)) {
      const hint = await evalJS(cdpA, `(document.querySelector('#chatMount .pae-chat-hint') || {}).textContent || ''`);
      throw new Error('A 标签页助手未就绪：' + hint);
    }
    if (!await waitFor(cdpA, `(async () => (await ${READ_IDB}).length >= 1)()`, 8000)) {
      throw new Error('A 标签页启动后 IndexedDB 没有初始对话');
    }
    const rowsA0 = await readIdb(cdpA);
    const legacyKeys = await evalJS(cdpA, `Object.keys(sessionStorage).filter((k) => k.startsWith('paeAgent:conversations:')).length`);
    if (rowsA0.length !== 1) throw new Error('初始对话数量应为 1，实际 ' + rowsA0.length);
    if (legacyKeys !== 0) throw new Error('sessionStorage 仍存在旧对话整包 key');

    // A 新建一条对话 → 落库 2 条
    await evalJS(cdpA, `(() => { document.querySelector('.pae-head-new').click(); return true; })()`);
    if (!await waitFor(cdpA, `(async () => (await ${READ_IDB}).length >= 2)()`, 8000)) {
      throw new Error('A 标签页新建对话没有写入 IndexedDB');
    }
    const rowsA1 = await readIdb(cdpA);
    const newestA = rowsA1[0] && rowsA1[0].id;
    const activeA = await evalJS(cdpA, `sessionStorage.getItem('paeAgent:activeConv') || ''`);
    if (!activeA || activeA !== newestA) throw new Error('A 标签页 activeConv 未指向最新对话');

    // B 标签页（同浏览器、同源、空 sessionStorage）应看到 A 的两条对话
    const pageB = await openNewTab(browserCdp, listUrl, BASE + '#home');
    const cdpB = await connect(pageB.webSocketDebuggerUrl);
    tabs.push(cdpB);
    await cdpB.send('Page.enable');
    await cdpB.send('Runtime.enable');
    if (!await waitFor(cdpB, READY, 20_000)) throw new Error('B 标签页助手未就绪');
    const rowsB = await readIdb(cdpB);
    if (rowsB.length !== 2) throw new Error('B 标签页看到的对话数应为 2，实际 ' + rowsB.length);
    const activeB = await evalJS(cdpB, `sessionStorage.getItem('paeAgent:activeConv') || ''`);
    if (activeB !== newestA) throw new Error('B 标签页未默认选中最近更新的对话');
    await evalJS(cdpB, `(() => { document.querySelector('.pae-head-hist').click(); return true; })()`);
    if (!await waitFor(cdpB, `document.querySelectorAll('#chatMount .pae-hist-item').length === 2`, 5000)) {
      throw new Error('B 标签页历史列表未显示 2 条对话，实际 ' + await historyCount(cdpB));
    }

    // B 再新建一条 → A 无需刷新，历史列表自动变成 3 条
    await evalJS(cdpB, `(() => { document.querySelector('.pae-head-new').click(); return true; })()`);
    if (!await waitFor(cdpB, `(async () => (await ${READ_IDB}).length >= 3)()`, 8000)) {
      throw new Error('B 标签页新建对话没有写入 IndexedDB');
    }
    if (!await waitFor(cdpA, `document.querySelectorAll('#chatMount .pae-hist-item').length === 3`, 8000)) {
      throw new Error('A 标签页没有自动收到变更通知，历史条数=' + await historyCount(cdpA));
    }
    const activeAAfter = await evalJS(cdpA, `sessionStorage.getItem('paeAgent:activeConv') || ''`);
    if (activeAAfter !== newestA) throw new Error('A 标签页的当前对话被其他标签页改动了');

    // B 刷新后仍恢复自己刚才选中的对话，并从 IndexedDB 读回 3 条历史
    const activeB2 = await evalJS(cdpB, `sessionStorage.getItem('paeAgent:activeConv') || ''`);
    await cdpB.send('Page.reload');
    await sleep(500);
    if (!await waitFor(cdpB, READY, 20_000)) throw new Error('B 标签页刷新后未就绪');
    const activeB3 = await evalJS(cdpB, `sessionStorage.getItem('paeAgent:activeConv') || ''`);
    if (!activeB2 || activeB3 !== activeB2) throw new Error('B 标签页刷新后没有恢复原来的当前对话');
    await evalJS(cdpB, `(() => { document.querySelector('.pae-head-hist').click(); return true; })()`);
    if (!await waitFor(cdpB, `document.querySelectorAll('#chatMount .pae-hist-item').length === 3`, 5000)) {
      throw new Error('B 标签页刷新后历史列表不是 3 条');
    }

    // 只读原文归档：写入一条归档后刷新，归档条可展开查看；归档不混入会话 items（不进模型上下文）
    const archiveConvId = await evalJS(cdpB, `(async () => {
      const convId = sessionStorage.getItem('paeAgent:activeConv') || '';
      if (!convId) return '';
      await new Promise((resolve, reject) => {
        const req = indexedDB.open('paeAgentStore');
        req.onerror = () => reject(req.error || new Error('打开 IndexedDB 失败'));
        req.onsuccess = () => {
          const db = req.result;
          try {
            const tx = db.transaction('archives', 'readwrite');
            tx.objectStore('archives').put({
              id: convId,
              items: [
                { role: 'user', content: '归档里的旧问题' },
                { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '归档里的旧回答 41200' }] },
              ],
              updatedAt: Date.now(),
            });
            tx.oncomplete = () => { db.close(); resolve(true); };
            tx.onerror = () => { db.close(); reject(tx.error || new Error('写归档失败')); };
          } catch (e) { try { db.close(); } catch (e2) {} reject(e); }
        };
      });
      return convId;
    })()`, true);
    if (!archiveConvId) throw new Error('B 标签页没有当前对话 id，无法验收归档');
    await cdpB.send('Page.reload');
    await sleep(500);
    if (!await waitFor(cdpB, READY, 20_000)) throw new Error('B 标签页写入归档后刷新未就绪');
    if (!await waitFor(cdpB, `(() => {
      const bar = document.querySelector('#chatMount .pae-archive-bar');
      return !!(bar && bar.classList.contains('on') && /2 条消息/.test(bar.textContent || ''));
    })()`, 6000)) {
      throw new Error('归档提示条没有显示「已归档 2 条消息」');
    }
    const archiveBarText = await evalJS(cdpB, `(document.querySelector('#chatMount .pae-archive-text') || {}).textContent || ''`);
    if (!/只读/.test(archiveBarText)) throw new Error('归档提示没有标明只读：' + archiveBarText);
    await evalJS(cdpB, `(() => { document.querySelector('#chatMount .pae-archive-toggle').click(); return true; })()`);
    if (!await waitFor(cdpB, `(() => {
      const box = document.querySelector('#chatMount .pae-archive-box');
      return !!(box && box.classList.contains('on') && /归档里的旧回答 41200/.test(box.textContent || ''));
    })()`, 4000)) {
      throw new Error('展开归档后没有看到旧回答原文');
    }
    const archiveBoxText = await evalJS(cdpB, `(document.querySelector('#chatMount .pae-archive-box') || {}).textContent || ''`);
    if (!/归档里的旧问题/.test(archiveBoxText)) throw new Error('展开归档后没有看到旧问题原文');
    const convItemsCount = await evalJS(cdpB, `(async () => new Promise((resolve, reject) => {
      const req = indexedDB.open('paeAgentStore');
      req.onerror = () => reject(req.error || new Error('打开 IndexedDB 失败'));
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction('conversations', 'readonly');
        const all = tx.objectStore('conversations').getAll();
        all.onsuccess = () => {
          const rows = all.result || [];
          db.close();
          const row = rows.find((r) => r.id === ${JSON.stringify(archiveConvId)});
          resolve(row && Array.isArray(row.items) ? row.items.length : -1);
        };
        all.onerror = () => { db.close(); reject(all.error || new Error('读会话失败')); };
      };
    }))()`, true);
    if (convItemsCount !== 0) throw new Error('归档内容混进了会话 items（应保持 0 条）');

    console.log('跨标签页与归档验收通过：A 启动对话 1 条 → 新建后 2 条 → B 读到 2 条并选中最新 → B 新建后 A 自动变 3 条 → B 刷新仍恢复原对话 → 归档条显示并可展开只读原文，且不进入会话 items');
  } catch (err) {
    failed = 1;
    console.error('跨标签页存档验收失败：' + (err && err.message ? err.message : err));
  } finally {
    for (const cdp of tabs) cdp.close();
    try { child.kill(); } catch (e) { /* 已退出 */ }
    await sleep(400);
    const resolved = path.resolve(PROFILE);
    if (resolved.startsWith(path.resolve(os.tmpdir()) + path.sep)) {
      try { fs.rmSync(resolved, { recursive: true, force: true, maxRetries: 3 }); } catch (e) { /* 临时目录清理失败不影响结果 */ }
    }
  }
  process.exit(failed);
}

main().catch((err) => {
  console.error('跨标签页存档验收失败：' + (err && err.message ? err.message : err));
  process.exit(1);
});
