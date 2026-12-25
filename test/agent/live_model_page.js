#!/usr/bin/env node
/*
 * 模型结构分析页的助手感知验收（可选、手动运行；会真实调用模型 1 次）。
 * 运行（仓库根）：node test/agent/live_model_page.js
 * 前置：前端 3000、后端 8000 已启动并配置 OPENAI_MODEL；本机有 Chrome 或 Edge（可用 CHROME 指定路径）。
 * 验证：打开 #vllm-model-visualize 后壳能收到当前模型/版本/段；切到显存页上下文清空、切回恢复；
 * 问助手「当前在什么界面」回答「模型结构分析」，不再答「读取不到」或「显存计算/KV Cache 界面」。
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const PORT = Number(process.env.LIVE_MODEL_CDP_PORT || 9349);
const BASE = process.env.LIVE_BASE_URL || 'http://127.0.0.1:3000/';
const PROFILE = path.join(os.tmpdir(), 'pae-agent-model-page-' + Date.now());
const QUESTION = '当前在什么界面？请直接告诉我现在在哪个页面。';
const READY = `(() => {
  const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
  const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
  return !!(window.paePage && window.paePage() === 'vllm-model-visualize'
    && typeof window.paePageCtx === 'function'
    && window.paePageCtx() && window.paePageCtx().page === 'vllm-model-visualize'
    && (window.paePageCtx().modelLabel || window.paePageCtx().modelId)
    && box && !box.disabled && send && !send.disabled);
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
    await cdp.send('Page.navigate', { url: BASE + '#vllm-model-visualize' });
    if (!await waitFor(cdp, READY, 25_000)) {
      const state = await evalJS(cdp, `JSON.stringify({
        page: window.paePage ? window.paePage() : null,
        ctx: window.paePageCtx ? window.paePageCtx() : null,
        iframe: !!document.querySelector('#frame-model'),
        hint: (document.querySelector('#chatMount .pae-chat-hint') || {}).textContent || '',
      })`);
      throw new Error('模型结构页未就绪或未上报上下文：' + state);
    }
    const ctx = await evalJS(cdp, `window.paePageCtx()`);
    const iframeSel = await evalJS(cdp, `(() => {
      const doc = document.querySelector('#frame-model').contentDocument;
      const m = doc.getElementById('modelSel'); const v = doc.getElementById('verSel');
      return { model: m ? m.value : '', modelText: m && m.selectedOptions[0] ? m.selectedOptions[0].textContent : '', version: v ? v.value : '' };
    })()`);
    if (!ctx.modelId || ctx.modelId !== iframeSel.model) throw new Error('页面模型 id 未同步：' + JSON.stringify({ ctx, iframeSel }));
    if (!ctx.versionId || ctx.versionId !== iframeSel.version) throw new Error('页面版本未同步：' + JSON.stringify({ ctx, iframeSel }));
    if (!ctx.section) throw new Error('页面当前段未上报：' + JSON.stringify(ctx));

    // 页面内选择书签/切换分段/切换模型后，上下文应随渲染更新
    await evalJS(cdp, `(() => {
      const doc = document.querySelector('#frame-model').contentDocument;
      const btn = doc.querySelector('[data-end]');
      if (btn) btn.click();
      return !!btn;
    })()`);
    if (!await waitFor(cdp, `window.paePageCtx() && window.paePageCtx().selected && window.paePageCtx().selected.name`, 4000)) {
      throw new Error('选择首尾书签后未上报选中节点');
    }
    await evalJS(cdp, `(() => {
      const doc = document.querySelector('#frame-model').contentDocument;
      const btns = doc.querySelectorAll('[data-section]');
      if (btns.length > 1) btns[1].click();
      return btns.length;
    })()`);
    if (!await waitFor(cdp, `window.paePageCtx() && window.paePageCtx().section !== ${JSON.stringify(ctx.section)}`, 4000)) {
      throw new Error('切换分段后上下文未更新');
    }
    await evalJS(cdp, `(() => {
      const doc = document.querySelector('#frame-model').contentDocument;
      const sel = doc.getElementById('modelSel');
      const target = Array.from(sel.options).find((o) => o.value !== sel.value);
      if (!target) return false;
      sel.value = target.value;
      sel.dispatchEvent(new Event('change', { bubbles: true }));
      return true;
    })()`);
    if (!await waitFor(cdp, `window.paePageCtx() && window.paePageCtx().modelId !== ${JSON.stringify(ctx.modelId)}`, 4000)) {
      throw new Error('切换模型后上下文未更新');
    }

    // 离开模型结构页：上下文清空；切回后恢复
    await evalJS(cdp, `(() => { location.hash = '#kv-calculator'; return true; })()`);
    if (!await waitFor(cdp, `window.paePage() === 'kv-calculator' && window.paePageCtx() === null`, 6000)) {
      throw new Error('切到显存页后模型结构上下文没有清空');
    }
    await evalJS(cdp, `(() => { location.hash = '#vllm-model-visualize'; return true; })()`);
    if (!await waitFor(cdp, READY, 10_000)) throw new Error('切回模型结构页后上下文未恢复');

    // 真实问一次「当前在什么界面」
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
    if (!await waitFor(cdp, doneExpr, 180_000)) throw new Error('等待助手回答超时');
    const answer = await evalJS(cdp, `(() => {
      const msgs = document.querySelectorAll('#chatMount .pae-chat-log .pae-chat-msg');
      const last = msgs[msgs.length - 1];
      return { cls: last ? last.className : '', text: last ? (last.textContent || '') : '' };
    })()`);
    if (/(^|\s)err(\s|$)/.test(answer.cls)) throw new Error('助手回答报错：' + answer.text.slice(0, 200));
    const wrong = ['读取不到', '显存计算、模型可视化'].filter((s) => answer.text.includes(s));
    if (/(?:当前|现在|你)[^。\n]{0,8}(?:在|位于|是)\s*(?:显存计算|KV\s*Cache)/i.test(answer.text)) wrong.push('把当前页面说成显存计算/KV Cache');
    if (wrong.length) throw new Error('回答仍误判页面：' + wrong.join(' / ') + ' -> ' + answer.text.slice(0, 240));
    if (!answer.text.includes('模型结构分析')) throw new Error('回答没有识别为模型结构分析页：' + answer.text.slice(0, 240));
    if (!answer.text.slice(0, 80).includes('模型结构分析')) throw new Error('回答开头没有直接给出页面名：' + answer.text.slice(0, 120));

    console.log('模型结构页感知验收通过：上下文=' + JSON.stringify({ modelId: ctx.modelId, modelLabel: ctx.modelLabel, versionId: ctx.versionId, section: ctx.section })
      + '；切到显存页清空/切回恢复；问「什么界面」回答：' + answer.text.replace(/\s+/g, ' ').slice(0, 120));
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
  console.error('模型结构页感知验收失败：' + (err && err.message ? err.message : err));
  process.exit(1);
});
