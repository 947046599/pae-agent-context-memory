#!/usr/bin/env node
/*
 * 真实模型长对话压测（可选、手动运行，不放进 test/run.sh：会真实调用模型并计费/耗时）。
 * 运行（仓库根）：node test/agent/live_long_conversation.js
 * 前置：前端 3000、后端 8000 已启动并配置 OPENAI_MODEL；本机有 Chrome 或 Edge（可用 CHROME 指定路径）。
 * 做法：无头浏览器打开壳页，注入一套 40 张卡的 Mock Profiling 查询源，走真实 UI 连续提问，
 * 记录每轮真实 usage、工具调用次数、工具结果字符数、对话条目占用、摘要状态与答案关键数字。
 * 环境变量：LIVE_TURNS（只跑前 N 轮，1-16；默认 6 轮，16 为长对话模式）、LIVE_TIMEOUT_MS（单轮超时，默认 240000）、CHROME、
 *   LIVE_WINDOW（模拟 window.PAE_AGENT_CONFIG 的上下文窗口）、LIVE_AGENT_CONFIG（JSON 形式的完整预算覆盖，如压小预算验证归档）、
 *   LIVE_EXPECT_SUMMARY=1（要求跑完后当前对话有摘要）、LIVE_EXPECT_ARCHIVE=1（要求跑完后当前对话有只读原文归档）、
 *   LIVE_PROBE_ONLY=1（只校验窗口显示，不调用模型）。
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const PORT = Number(process.env.LIVE_CDP_PORT || 9347);
const BASE = process.env.LIVE_BASE_URL || 'http://127.0.0.1:3000/';
const TURN_TIMEOUT = Math.max(30_000, Number(process.env.LIVE_TIMEOUT_MS) || 240_000);
const PROFILE = path.join(os.tmpdir(), 'pae-agent-live-' + Date.now());
const WINDOW_OVERRIDE = Number(process.env.LIVE_WINDOW) > 0 ? Math.floor(Number(process.env.LIVE_WINDOW)) : 0;
const PROBE_ONLY = process.env.LIVE_PROBE_ONLY === '1';

const TURNS = [
  {
    label: '数据概况',
    q: '当前数据集有多少张卡、是什么模型、多少层、几个 chunk？请直接给结论。',
    expect: ['40', 'GLM-5\\.3-Mock', '61', 'chunk'],
  },
  {
    label: '慢卡诊断',
    q: '默认卡是哪张？按 chunk 跨卡对比，最慢的卡是谁、dragUs 是多少、kind 是什么？',
    expect: ['rank0', 'rank3', '12,?000|12\\s*ms', 'hostGap'],
  },
  {
    label: '默认卡 Top 热算子',
    q: '默认卡总耗时最高的前 3 个算子是什么？分别给出微秒数。',
    expect: ['aclnn_Matmul', '41,?200|41\\.2\\s*ms', '2,?100|2\\.1\\s*ms', '900'],
  },
  {
    label: '换卡追问',
    q: '再看 rank2 这张卡：Top 3 热算子各多少微秒？它的总耗时是多少微秒？',
    expect: ['rank2', '44,?300|44\\.3\\s*ms', '46,?500|46\\.5\\s*ms'],
  },
  {
    label: '模块拆分',
    q: '默认卡按模块拆分的耗时里，排前三的模块是哪些、各占多少百分比？',
    expect: ['MoE', 'SWA', 'FFN', '40\\.7', '28\\.3', '15\\.6'],
  },
  {
    label: '跨轮记忆',
    q: '把前面“默认卡与 rank3 的 chunk 差异”和“默认卡 Top 算子”两条结论合成三点总结，不要重新查数据。',
    expect: ['rank3', '12,?000|12\\s*ms', 'hostGap', 'aclnn_Matmul', '41,?200|41\\.2\\s*ms'],
  },
  {
    label: '通信耗时',
    q: '默认卡的通信（comm）耗时里，耗时最高的通信算子是什么？总通信耗时多少微秒？',
    expect: ['allReduce', '2,?100|2\\.1\\s*ms', '3,?200|3\\.2\\s*ms'],
  },
  {
    label: '三卡对比',
    q: '用 compare_cards 对比 rank0、rank2、rank3 三张卡：各自总耗时是多少、谁最慢？顺便给出最慢卡的 Top1 热算子耗时。',
    expect: ['rank3', '56,?200|56\\.2\\s*ms', '53,?200|53\\.2\\s*ms'],
  },
  {
    label: 'chunk1 模块拆分',
    q: '查看 chunkK=1 这个 chunk 的模块耗时拆分，前两个模块和占比是多少？',
    expect: ['MoE', 'SWA', '40\\.7', '28\\.3'],
  },
  {
    label: '搜索 Add 算子',
    q: '用 search_ops 搜索包含 Add 的算子，它默认卡的耗时是多少微秒？',
    expect: ['aclnn_Add', '2,?100|2\\.1\\s*ms'],
  },
  {
    label: 'decode 相位对比',
    q: '再按 chunk 跨卡对比一次 decode 相位（phase=decode），最慢的卡是谁、dragUs 和 kind 是什么？',
    expect: ['rank3', '12,?000|12\\s*ms', 'hostGap'],
  },
  {
    label: '卡列表',
    q: '列出卡列表里 rank2 和 rank31 两张卡的 label 分别是什么？',
    expect: ['rank2', 'rank31'],
  },
  {
    label: 'rank3 Top 热算子',
    q: 'rank3 的总耗时和 Top 3 热算子分别是什么、各多少微秒？',
    expect: ['rank3', '53,?200|53\\.2\\s*ms', 'aclnn_Matmul'],
  },
  {
    label: '再次 chunk 对比',
    q: '再把默认卡和 rank3 按 chunk 跨卡对比一次，确认最慢卡、dragUs 和 kind。',
    expect: ['rank3', '12,?000|12\\s*ms', 'hostGap'],
  },
  {
    label: '长对话跨轮记忆',
    q: '不用重新查数据：到目前最慢的卡是哪张？rank0 和 rank3 的总耗时分别是多少微秒？',
    expect: ['rank3', '56,?200|56\\.2\\s*ms', '44,?200|44\\.2\\s*ms'],
  },
  {
    label: '归档后回顾',
    q: '最后确认一次：默认卡的 Top1 热算子及其微秒数，以及最慢卡的 dragUs。',
    expect: ['aclnn_Matmul', '41,?200|41\\.2\\s*ms', '12,?000|12\\s*ms'],
  },
];
const MAX_TURNS = Math.max(1, Math.min(TURNS.length, Number(process.env.LIVE_TURNS) || 6));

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

async function sleep(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }

async function waitFor(cdp, expression, timeoutMs) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    try { if (await evalJS(cdp, expression, true)) return true; } catch (e) { /* 页面尚未就绪 */ }
    await sleep(250);
  }
  return false;
}

function installMock() {
  try { localStorage.setItem('paeAgentRiskAck', '1'); } catch (e) { /* 隐私模式 */ }
  const CARD_N = 40;
  const cards = [];
  for (let i = 0; i < CARD_N; i++) {
    cards.push({
      key: 'rank' + i, dir: 'dp0_pp0_tp8_ep1_rank' + i, label: 'tp8·ep1·rank' + i,
      pp: 0, tp: 8, ep: 1, representative: i === 0, commOnly: false, loaded: i < 3,
    });
  }
  const CARD_TOTAL = { rank0: 44200, rank2: 46500, rank3: 56200 };
  const CARD_TOP1 = { rank0: 41200, rank2: 44300, rank3: 53200 };
  function cardOf(spec) {
    const text = spec == null ? '' : String(spec);
    const m = /rank\s*(\d+)/i.exec(text);
    if (m) return cards[Math.min(CARD_N - 1, Number(m[1]))] || cards[0];
    return cards.find((c) => c.key === text || c.label === text) || cards[0];
  }
  function opsFor(card, topN) {
    const matmul = CARD_TOP1[card.key] || (40000 + (Number(card.key.replace('rank', '')) || 0) * 37);
    const ops = [
      { name: 'aclnn_Matmul', count: 128, durUs: matmul, avg: '322us', shapes: '[128,4096]x[4096,4096]' },
      { name: 'aclnn_Add', count: 256, durUs: card.key === 'rank2' ? 1500 : 2100, avg: '8us', shapes: '[128,4096]' },
      { name: 'aclnn_Softmax', count: 64, durUs: card.key === 'rank2' ? 700 : 900, avg: '14us', shapes: '[128,32,4096]' },
      { name: 'aclnn_LayerNorm', count: 32, durUs: 640, avg: '20us', shapes: '[128,4096]' },
    ];
    for (let i = 4; i < 60; i++) {
      ops.push({ name: 'aclnn_AuxOp' + i, count: 4, durUs: 300 - i, avg: '5us', shapes: '[128,4096]' });
    }
    return { totalUs: CARD_TOTAL[card.key] || (matmul + 2900), ops: ops.slice(0, Math.min(topN, 50)) };
  }
  function packOps(args, scopeLabel) {
    args = args || {};
    const card = cardOf(args.card);
    const topN = Math.max(1, Math.min(50, Number(args.topN) || 10));
    const packed = opsFor(card, topN);
    return {
      scope: scopeLabel || 'current',
      card: { key: card.key, label: card.label }, cardKey: card.key,
      nGroups: 60, nRows: 29916, totalDur: (packed.totalUs / 1000).toFixed(1) + 'ms', totalUs: packed.totalUs,
      ops: packed.ops.map((op) => ({
        name: op.name, shapes: op.shapes, count: op.count,
        durTotal: op.durUs >= 1000 ? (op.durUs / 1000).toFixed(1) + 'ms' : op.durUs + 'us',
        durUs: op.durUs, avg: op.avg,
      })),
    };
  }
  function rankRow(index) {
    const card = cards[index];
    const drag = index === 3 ? 12000 : 1200 + index * 150;
    return {
      card: card.label, cardKey: card.key, pp: 0, tp: 8, ep: 1,
      slowN: Math.max(0, 32 - index), fastN: index, slowPrefillN: Math.max(0, 24 - index), slowDecodeN: Math.max(0, 8 - index),
      dragUs: drag, dragDur: drag >= 1000 ? (drag / 1000).toFixed(1) + 'ms' : drag + 'us', appeared: index < 32,
      hostGapN: index === 3 ? 30 : 24, computeN: 1, waitN: 0, commN: 0, comparedN: 40,
    };
  }
  function chunkRow(k, gap) {
    return {
      k, phase: k < 7 ? 'prefill' : 'decode', slow: cards[3].label, fast: cards[0].label,
      gapUs: gap, gapDur: (gap / 1000).toFixed(1) + 'ms', kind: 'hostGap',
      dIdleUs: gap - 2000, dComputeUs: 2000, dWaitUs: 0, dCommUs: 0,
    };
  }
  const api = {
    get_overview() {
      return {
        name: 'Mock-LongRun-40卡', form: 'run', confidence: 'exact', model: 'GLM-5.3-Mock', layers: 61, stages: 2, chunks: 3,
        phases: { nPrefill: 9, nDecode: 3, prefillMean: '12.4ms', decodeMean: '8.1ms' },
        ranges: Array.from({ length: 10 }, (_, i) => ({ chunk: i, phase: i < 7 ? 'prefill' : 'decode', durUs: 9000 + i * 100 })),
        warnings: ['Mock 数据：40 张卡、61 层、3 个 chunk。', 'rank1/rank39 为通信卡。', 'warn3', 'warn4', 'warn5', 'warn6'],
        cards, defaultCard: { key: 'rank0', label: 'tp8·ep1·rank0' },
        currentScope: 'Mock 压测组', selection: { rk: 'rank0', kind: 'current' },
      };
    },
    list_cards() {
      return { defaultCard: { key: 'rank0', label: 'tp8·ep1·rank0' }, cards };
    },
    get_module_breakdown(args) {
      args = args || {};
      const card = cardOf(args.card);
      return {
        scope: args.chunkK ? 'chunk ' + args.chunkK : 'current',
        card: { key: card.key, label: card.label }, cardKey: card.key, chunkK: args.chunkK || null,
        total: '44.2ms', totalUs: CARD_TOTAL[card.key] || 44200,
        items: [
          { key: 'MoE', label: 'MoE 阶段', us: 18000, dur: '18.0ms', n: 120, pct: 40.7 },
          { key: 'SWA', label: 'SWA 注意', us: 12500, dur: '12.5ms', n: 96, pct: 28.3 },
          { key: 'FFN', label: 'FFN 阶段', us: 6900, dur: '6.9ms', n: 64, pct: 15.6 },
          { key: 'C4A', label: 'C4A 注意', us: 3100, dur: '3.1ms', n: 32, pct: 7.0 },
          { key: 'Dense', label: 'Dense 层', us: 1200, dur: '1.2ms', n: 16, pct: 2.7 },
          { key: 'gap', label: '窗间/未归属', us: 900, dur: '0.9ms', n: 0, pct: 2.0 },
          { key: 'pre', label: '前处理', us: 500, dur: '0.5ms', n: 0, pct: 1.1 },
          { key: 'post', label: '后处理', us: 400, dur: '0.4ms', n: 0, pct: 0.9 },
          { key: 'SFA', label: 'SFA 注意', us: 300, dur: '0.3ms', n: 8, pct: 0.7 },
          { key: 'LA', label: 'LA 线性注意', us: 200, dur: '0.2ms', n: 4, pct: 0.5 },
          { key: 'FA', label: 'FA 全注意', us: 100, dur: '0.1ms', n: 2, pct: 0.2 },
          { key: 'SA', label: 'SA 稀疏注意', us: 90, dur: '0.1ms', n: 2, pct: 0.2 },
          { key: 'attn?', label: '注意(未知)', us: 50, dur: '0.1ms', n: 1, pct: 0.1 },
          { key: 'extra', label: '其他', us: 10, dur: '0.0ms', n: 0, pct: 0.0 },
        ],
      };
    },
    get_hot_ops(args) { return packOps(args); },
    search_ops(args) {
      const out = packOps(args);
      const q = String((args && args.q) || '').toLowerCase();
      out.q = q;
      out.ops = out.ops.filter((op) => op.name.toLowerCase().includes(q) || op.shapes.toLowerCase().includes(q));
      return out;
    },
    get_comm(args) {
      const card = cardOf(args && args.card);
      return {
        scope: '通信', card: { key: card.key, label: card.label }, cardKey: card.key,
        nGroups: 2, nRows: 640, totalDur: '3.2ms', totalUs: 3200,
        ops: [
          { name: 'hcom_allReduce_', shapes: '[128,4096]', count: 320, durTotal: '2.1ms', durUs: 2100, avg: '6.6us' },
          { name: 'hcom_allGather_', shapes: '[128,4096]', count: 320, durTotal: '1.1ms', durUs: 1100, avg: '3.4us' },
        ],
      };
    },
    compare_cards(args) {
      args = args || {};
      let specs = [];
      if (args.cards && args.cards.length) specs = args.cards.slice(0, 8);
      else if (args.a || args.b) specs = [args.a, args.b].filter(Boolean);
      else specs = cards.slice(0, 8).map((c) => c.key);
      const topN = Math.max(1, Math.min(5, Number(args.topN) || 3));
      return {
        n: specs.length,
        cards: specs.map((spec) => {
          const card = cardOf(spec);
          const packed = opsFor(card, topN);
          return {
            card: card.label, cardKey: card.key, pp: card.pp, tp: card.tp, ep: card.ep, representative: card.representative,
            totalDur: (packed.totalUs / 1000).toFixed(1) + 'ms', totalUs: packed.totalUs, nRows: 29916,
            commDur: '3.2ms', commUs: 3200, commCount: 640,
            top: packed.ops.slice(0, topN).map((op) => ({
              name: op.name, count: op.count, durUs: op.durUs,
              durTotal: op.durUs >= 1000 ? (op.durUs / 1000).toFixed(1) + 'ms' : op.durUs + 'us', avg: op.avg, shapes: op.shapes,
            })),
          };
        }),
      };
    },
    compare_card_chunks() {
      const ranks = [rankRow(0), rankRow(3), rankRow(2)];
      for (let i = 1; i < CARD_N; i++) if (i !== 2 && i !== 3) ranks.push(rankRow(i));
      return {
        metric: 'dragUs', closeRatio: 0.02, nCards: CARD_N, nCompared: CARD_N, nImbalanced: 39, nBalanced: 0,
        nSkipped: 1, nTie: 0, nHostGap: 39, nComputeKind: 0, nWaitKind: 0, nCommKind: 0,
        cause: 'hostGap', rotating: false,
        appeared: cards.map((c) => c.key),
        worstDrag: rankRow(3),
        ranks,
        worst: [0, 1, 2, 3, 4, 5, 6, 7].map((i) => chunkRow(i, 12000 - i * 500)),
        chunks: Array.from({ length: 12 }, (_, i) => chunkRow(i, 12000 - i * 400)),
        errors: [], note: 'Mock 数据：最慢卡 rank3，dragUs=12000，kind=hostGap。',
      };
    },
    get_op_instances(args) {
      const first = args && (args.card || (Array.isArray(args.cards) ? args.cards[0] : ''));
      const card = cardOf(first);
      return { q: (args && args.q) || '', card: card.label, cardKey: card.key, instances: [], note: 'Mock 未提供逐次调用明细' };
    },
  };
  window.__mockProfiling = api;
  window.PA = window.PA || {};
  window.PA.query = {
    get(id) { return id === 'profiling' ? api : null; },
    register() {},
    has(id) { return id === 'profiling'; },
  };
  window.__mockGroup = {
    activeId() { return 'mock-group'; },
    activeName() { return 'Mock 压测组'; },
    requireError() { return null; },
    snapshotMeta() {
      return {
        group_id: 'mock-group', group_name: 'Mock 压测组', ready: true,
        members: { profiling: { mounted: true } }, missing: [],
        overview: {
          model: 'GLM-5.3-Mock', layers: 61, stages: 2, chunks: 3, cardN: CARD_N, cards,
          defaultCard: { key: 'rank0', label: 'tp8·ep1·rank0' }, currentScope: 'Mock 压测组',
        },
      };
    },
  };
  window.PA.group = window.__mockGroup;
}

const READ_STATE = `(async () => {
  const readStore = (storeName, key) => new Promise((resolve) => {
    let req;
    try { req = indexedDB.open('paeAgentStore'); } catch (e) { resolve(null); return; }
    req.onerror = () => resolve(null);
    req.onsuccess = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(storeName)) { db.close(); resolve(null); return; }
      try {
        const tx = db.transaction(storeName, 'readonly');
        const request = key == null ? tx.objectStore(storeName).getAll() : tx.objectStore(storeName).get(key);
        request.onsuccess = () => { const result = request.result; db.close(); resolve(result == null ? null : result); };
        request.onerror = () => { db.close(); resolve(null); };
      } catch (e) { try { db.close(); } catch (e2) {} resolve(null); }
    };
  });
  const convs = (await readStore('conversations', null)) || [];
  if (!convs.length) return null;
  const active = sessionStorage.getItem('paeAgent:activeConv') || '';
  const conv = convs.find((c) => c.id === active)
    || convs.slice().sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))[0];
  if (!conv) return null;
  const archiveRow = await readStore('archives', conv.id);
  const archivedItems = archiveRow && Array.isArray(archiveRow.items) ? archiveRow.items : [];
  const items = Array.isArray(conv.items) ? conv.items : [];
  const toolResults = items.filter((i) => i && i.type === 'function_call_result');
  const toolCalls = items.filter((i) => i && i.type === 'function_call');
  return {
    items: items.length,
    itemsChars: JSON.stringify(items).length,
    toolCallNames: toolCalls.map((i) => i.name),
    toolResultChars: toolResults.reduce((n, r) => n + JSON.stringify(r.output == null ? r : r.output).length, 0),
    summary: conv.summary ? { mode: conv.summary.mode || 'model', covered: conv.summary.covered || 0 } : null,
    usage: conv.usage || null,
    skills: conv.skills || [],
    archivedItems: archivedItems.length,
    archivedChars: JSON.stringify(archivedItems).length,
  };
})()`;

function checkExpect(text, patterns) {
  const missing = [];
  for (const pattern of patterns) {
    if (!new RegExp(pattern, 'i').test(text)) missing.push(pattern);
  }
  return missing;
}

async function askTurn(cdp, turn, index) {
  const before = await evalJS(cdp, `(() => {
    const log = document.querySelector('#chatMount .pae-chat-log');
    return {
      msgs: log ? log.querySelectorAll('.pae-chat-msg').length : 0,
      tools: log ? [].filter.call(log.querySelectorAll('.pae-chat-msg.tool'), (e) => /^已查询/.test(e.textContent)).length : 0,
    };
  })()`);
  const startedAt = Date.now();
  await evalJS(cdp, `(() => {
    const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
    const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
    box.value = ${JSON.stringify(turn.q)};
    box.dispatchEvent(new Event('input', { bubbles: true }));
    send.click();
  })()`);
  const doneExpr = `(() => {
    const log = document.querySelector('#chatMount .pae-chat-log');
    if (!log) return false;
    const msgs = log.querySelectorAll('.pae-chat-msg');
    if (msgs.length <= ${before.msgs}) return false;
    const last = msgs[msgs.length - 1];
    const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
    return !!(last && /(^|\\s)(md|err)(\\s|$)/.test(last.className) && send && !send.disabled);
  })()`;
  const ok = await waitFor(cdp, doneExpr, TURN_TIMEOUT);
  const elapsedMs = Date.now() - startedAt;
  const after = await evalJS(cdp, `(() => {
    const log = document.querySelector('#chatMount .pae-chat-log');
    const msgs = log ? [].slice.call(log.querySelectorAll('.pae-chat-msg')) : [];
    const last = msgs[msgs.length - 1];
    return {
      text: last ? (last.textContent || '') : '',
      cls: last ? last.className : '',
      toolMsgs: log ? [].filter.call(log.querySelectorAll('.pae-chat-msg.tool'), (e) => /^已查询/.test(e.textContent)).length : 0,
    };
  })()`);
  const state = (await evalJS(cdp, READ_STATE, true)) || {};
  const usage = state.usage || {};
  const missing = checkExpect(after.text, turn.expect);
  const failed = !ok || /(^|\s)err(\s|$)/.test(after.cls) || missing.length > 0;
  const result = {
    index, label: turn.label, ok: !failed, elapsedMs,
    newToolMsgs: after.toolMsgs - before.tools,
    items: state.items || 0, itemsChars: state.itemsChars || 0,
    summary: state.summary || null,
    usage: {
      requests: usage.requests || 0,
      lastInputTokens: usage.lastInputTokens || 0,
      runInputTokens: usage.runInputTokens || 0,
      runOutputTokens: usage.runOutputTokens || 0,
      cachedTokens: usage.cachedTokens || 0,
    },
    archivedItems: state.archivedItems || 0,
    archivedChars: state.archivedChars || 0,
    answerPreview: after.text.replace(/\s+/g, ' ').slice(0, 120),
    missing,
    timedOut: !ok,
    errorClass: /(^|\s)err(\s|$)/.test(after.cls),
    answer: after.text,
  };
  return result;
}

async function main() {
  const chrome = resolveBrowser();
  fs.mkdirSync(PROFILE, { recursive: true });
  const child = spawn(chrome, [
    '--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run', '--disable-extensions',
    '--disable-background-networking', '--remote-debugging-port=' + PORT, '--user-data-dir=' + PROFILE, 'about:blank',
  ], { stdio: 'ignore' });
  let cdp = null;
  let failed = 0;
  try {
    let list = null;
    for (let i = 0; i < 100 && !list; i++) {
      try { list = await (await fetch('http://127.0.0.1:' + PORT + '/json/list')).json(); } catch (e) { await sleep(200); }
    }
    if (!list) throw new Error('浏览器调试端口未就绪（' + chrome + '）');
    const page = list.find((t) => t.type === 'page');
    cdp = await connect(page.webSocketDebuggerUrl);
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    let agentConfig = null;
    if (process.env.LIVE_AGENT_CONFIG) {
      try { agentConfig = JSON.parse(process.env.LIVE_AGENT_CONFIG); } catch (e) { throw new Error('LIVE_AGENT_CONFIG 不是合法 JSON'); }
    }
    if (WINDOW_OVERRIDE) agentConfig = { ...(agentConfig || {}), contextWindowTokens: WINDOW_OVERRIDE };
    const windowOverride = agentConfig ? 'window.PAE_AGENT_CONFIG = ' + JSON.stringify(agentConfig) + ';' : '';
    await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: windowOverride + '(' + installMock.toString() + ')();' });
    await cdp.send('Page.navigate', { url: BASE + '#home' });
    const ready = await waitFor(cdp, `(() => {
      const box = document.querySelector('#chatMount .pae-chat-input-row textarea');
      const send = document.querySelector('#chatMount .pae-chat-input-row button.primary');
      return !!(box && !box.disabled && send && !send.disabled);
    })()`, 30_000);
    if (!ready) {
      const hint = await evalJS(cdp, `(document.querySelector('#chatMount .pae-chat-hint') || {}).textContent || ''`);
      throw new Error('助手输入框未就绪：' + hint);
    }
    // 页面自身脚本可能在就绪后异步注册真实查询源，固定 profiling 注册到本轮 Mock。
    await evalJS(cdp, `(() => {
      if (window.PA && window.PA.query && typeof window.PA.query.register === 'function') {
        const register = window.PA.query.register.bind(window.PA.query);
        window.PA.query.register = function (id, api) {
          return register(id, id === 'profiling' ? window.__mockProfiling : api);
        };
        register('profiling', window.__mockProfiling);
      }
      if (window.PA && window.PA.group && window.__mockGroup) Object.assign(window.PA.group, window.__mockGroup);
      return true;
    })()`);
    const model = await evalJS(cdp, `fetch('/api/v1/profiling-openai/status').then((r) => r.json()).then((d) => d.model || '')`, true);
    const tip = await evalJS(cdp, `(document.querySelector('#chatMount .pae-ctx-tip') || {}).textContent || ''`);
    const winMatch = /\/\s*([\d,]+)\s*tokens/.exec(tip);
    const shownWindow = winMatch ? Number(winMatch[1].replace(/,/g, '')) : 0;
    const expectedWindow = Number(agentConfig && agentConfig.contextWindowTokens) > 0
      ? Math.floor(Number(agentConfig.contextWindowTokens))
      : 1_000_000;
    if (shownWindow !== expectedWindow) {
      throw new Error('上下文窗口显示不符：实际 ' + shownWindow + '，期望 ' + expectedWindow + '（' + tip + '）');
    }
    console.log('真实模型长对话压测 · 模型=' + model + ' · 上下文窗口=' + shownWindow + ' tokens · 轮数=' + MAX_TURNS + ' · 单轮超时=' + Math.round(TURN_TIMEOUT / 1000) + 's');
    if (PROBE_ONLY) {
      const probeLines = String(tip).split('\n').filter((line) => line.startsWith('模型') || line.startsWith('摘要：'));
      console.log('仅探测配置与窗口显示，未调用模型；' + probeLines.join(' | '));
      return;
    }
    if (process.env.LIVE_DEBUG === '1') {
      console.log('调试：' + await evalJS(cdp, `JSON.stringify({
        pa: !!window.PA, keys: window.PA ? Object.keys(window.PA) : [],
        group: !!(window.PA && window.PA.group), groupKeys: window.PA && window.PA.group ? Object.keys(window.PA.group) : [],
        mock: !!window.__mockProfiling,
      })`));
    }
    const results = [];
    for (let i = 0; i < MAX_TURNS; i++) {
      const turn = TURNS[i];
      const r = await askTurn(cdp, turn, i + 1);
      results.push(r);
      const u = r.usage;
      const status = r.ok ? '通过' : ('失败' + (r.missing.length ? ' 缺=' + r.missing.join('|') : '') + (r.timedOut ? ' 超时' : '') + (r.errorClass ? ' 页面报错' : ''));
      console.log(
        '#' + r.index + ' [' + r.label + '] ' + (r.elapsedMs / 1000).toFixed(1) + 's | ' + status +
        ' | 本轮 ' + u.requests + ' 次请求，输入 ' + u.runInputTokens + ' / 输出 ' + u.runOutputTokens + ' tokens | 工具消息 ' + r.newToolMsgs +
        ' | 条目 ' + r.items + ' / ' + r.itemsChars + ' 字 | 摘要 ' + (r.summary ? r.summary.mode + '(覆盖' + r.summary.covered + ')' : '无') +
        ' | 归档 ' + r.archivedItems + ' 条 | 最近请求输入 ' + u.lastInputTokens + ' | 答：' + r.answerPreview
      );
      if (!r.ok) failed++;
      if (process.env.LIVE_SHOW_ANSWER === '1') console.log(r.answer);
    }
    const last = results[results.length - 1] || null;
    const totalIn = results.reduce((n, r) => n + r.usage.runInputTokens, 0);
    const totalOut = results.reduce((n, r) => n + r.usage.runOutputTokens, 0);
    const totalRequests = results.reduce((n, r) => n + r.usage.requests, 0);
    if (process.env.LIVE_EXPECT_ARCHIVE === '1' && !(last && last.archivedItems > 0)) {
      failed++;
      console.error('归档断言失败：超出预期，当前对话没有只读原文归档');
    }
    if (process.env.LIVE_EXPECT_SUMMARY === '1' && !(last && last.summary)) {
      failed++;
      console.error('摘要断言失败：跑完后当前对话还没有摘要');
    }
    console.log('汇总：' + results.length + ' 轮，失败 ' + failed + '；累计 ' + totalRequests + ' 次模型请求，输入 ' + totalIn + ' / 输出 ' + totalOut + ' tokens；末轮最近请求输入 ' +
      (last ? last.usage.lastInputTokens : 0) + '；对话条目 ' + (last ? last.items + ' 条 / ' + last.itemsChars + ' 字' : '-') +
      '；摘要 ' + (last && last.summary ? last.summary.mode + ' 覆盖 ' + last.summary.covered : '未触发') +
      '；归档 ' + (last ? last.archivedItems + ' 条 / ' + last.archivedChars + ' 字' : '0 条'));
  } finally {
    if (cdp) {
      try { await cdp.send('Browser.close'); } catch (e) { /* 忽略关闭失败 */ }
      cdp.close();
    }
    try { child.kill(); } catch (e) { /* 已退出 */ }
    await sleep(400);
    const resolved = path.resolve(PROFILE);
    if (resolved.startsWith(path.resolve(os.tmpdir()) + path.sep)) {
      try { fs.rmSync(resolved, { recursive: true, force: true, maxRetries: 3 }); } catch (e) { /* 临时目录清理失败不影响结果 */ }
    }
  }
  process.exit(failed ? 1 : 0);
}

main().catch((err) => {
  console.error('真实模型长对话压测失败：' + (err && err.message ? err.message : err));
  process.exit(1);
});
