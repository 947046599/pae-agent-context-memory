// 多对话存储：按 sid 隔离，每条对话独立保存历史 / Skill / 抓取暂存，并可从旧的单会话数据迁移。
import assert from 'node:assert/strict';
import {
  CONVERSATION_VERSION, MAX_CONVERSATIONS, conversationsKey, newConversation,
  titleFromHistory, loadConversations, saveConversations, writeConversations, migrateLegacySession, relativeTime,
  removeConversation, clearConversations, conversationsFromRows, storedConversationRows,
  takeLegacySessionConversation,
} from '../../frontend/agent/src/conversation_store.js';
import { FETCH_PERSIST_PREVIEW_CHARS } from '../../frontend/agent/src/storage_guard.js';
import { sessionKey, SESSION_VERSION } from '../../frontend/agent/src/session_store.js';

function fakeStorage() {
  const map = new Map();
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: (k) => map.delete(k),
    _map: map,
  };
}

const sidA = 'a'.repeat(32), sidB = 'b'.repeat(32);

// 标题：取第一条用户消息，压空白、截断
assert.equal(titleFromHistory([]), '新对话');
assert.equal(titleFromHistory([{ role: 'assistant', content: 'x' }]), '新对话');
assert.equal(titleFromHistory([{ role: 'user', content: '  当前 chunk   最耗时的算子？ ' }]), '当前 chunk 最耗时的算子？');
assert.equal(titleFromHistory([{ role: 'user', content: '很'.repeat(60) }]).length, 29, '超长标题截断为 28 字加省略号');
assert.ok(titleFromHistory([{ role: 'user', content: '很'.repeat(60) }]).endsWith('…'));

// 历史列表里的相对时间
const T = 1700000000000;
assert.equal(relativeTime(T, T + 5000), '刚刚');
assert.equal(relativeTime(T, T + 60000), '1 分钟前');
assert.equal(relativeTime(T, T + 59 * 60000), '59 分钟前');
assert.equal(relativeTime(T, T + 3600000), '1 小时前');
assert.equal(relativeTime(T, T + 23 * 3600000), '23 小时前');
assert.equal(relativeTime(T, T + 24 * 3600000), '1 天前');
assert.equal(relativeTime(T, T + 29 * 86400000), '29 天前');
assert.match(relativeTime(T, T + 40 * 86400000), /^\d+月\d+日$/, '超过 30 天显示日期');
assert.equal(relativeTime(T, T - 1000), '刚刚', '时钟漂移不显示负数');

// 新建
const c0 = newConversation(1000);
assert.ok(c0.id && c0.id.length >= 8, '新对话有 id');
assert.equal(c0.title, '新对话');
assert.deepEqual(c0.items, [], '新对话有空的 SDK 会话条目');
assert.deepEqual(c0.history, []);
assert.equal(c0.usage, null, '新对话没有上下文用量记录');
assert.deepEqual(c0.skills, []);
assert.deepEqual(c0.fetch, []);
assert.equal(c0.summary, null, '新对话没有摘要');
assert.equal(c0.summaryIssue, null, '新对话没有摘要异常记录');
assert.equal(c0.createdAt, 1000);
assert.equal(c0.updatedAt, 1000);
assert.notEqual(newConversation().id, newConversation().id, 'id 不重复');

// 存读往返 + sid 隔离
const store = fakeStorage();
assert.equal(loadConversations(store, sidA), null, '没存过返回 null');
const conv1 = { ...newConversation(1000), id: 'c1', title: '热算子', history: [{ role: 'user', content: '热算子？' }, { role: 'assistant', content: 'aclnn_Matmul' }], skills: ['profiling-query'], fetch: [{ id: 1, url: 'https://x', final_url: 'https://x', text: 'abc' }], updatedAt: 2000, summary: { topic: '热算子查询', conclusions: ['aclnn_Matmul 最耗时'], keyData: ['aclnn_Matmul 41200 μs'], context: ['默认卡'], openQuestions: [], mode: 'extractive', covered: 2, updatedAt: 1500 } };
const conv2 = { ...newConversation(1000), id: 'c2', title: '显存', updatedAt: 3000 };
assert.equal(saveConversations(store, sidA, { activeId: 'c1', conversations: [conv1, conv2] }), true);
const loadedA = loadConversations(store, sidA);
assert.equal(loadedA.activeId, 'c1');
assert.equal(loadedA.conversations.length, 2);
assert.equal(loadedA.conversations.find((c) => c.id === 'c1').history[1].content, 'aclnn_Matmul');
assert.equal(loadedA.conversations.find((c) => c.id === 'c1').items.length, 2, '旧 history 自动迁成 SDK 条目');
assert.deepEqual(loadedA.conversations.find((c) => c.id === 'c1').skills, ['profiling-query']);
assert.equal(loadedA.conversations.find((c) => c.id === 'c1').fetch[0].text, 'abc');
const loadedSummary = loadedA.conversations.find((c) => c.id === 'c1').summary;
assert.equal(loadedSummary.topic, '热算子查询', '摘要随对话存取');
assert.equal(loadedSummary.covered, 2, '摘要覆盖条数保留');
assert.deepEqual(loadedSummary.conclusions, ['aclnn_Matmul 最耗时']);
assert.deepEqual(loadedSummary.keyData, ['aclnn_Matmul 41200 μs'], '摘要 keyData 随对话存取');
assert.equal(loadedSummary.mode, 'extractive', '保底摘要标记随对话存取');
assert.equal(loadConversations(store, sidB), null, '另一个会话看不到 A 的对话列表');

// v2 存完整条目：落盘不重复写 history，读回时由 items 派生纯文本
{
  const s = fakeStorage();
  const items = [
    { role: 'user', content: '热算子？' },
    { type: 'function_call', callId: 'c1', name: 'get_hot_ops', arguments: '{}' },
    { type: 'function_call_result', callId: 'c1', name: 'get_hot_ops', status: 'completed', output: { type: 'text', text: '{"items":[1]}' } },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'aclnn_Matmul' }] },
  ];
  const longFetch = { id: 1, url: 'https://x', final_url: 'https://x', text: '甲'.repeat(3000) };
  const usage = {
    model: 'tencent/deepseek-v4.1-flash', source: 'actual', at: 1700000000000,
    lastInputTokens: 12345, lastOutputTokens: 456, cachedTokens: 789,
    firstInputTokens: 12000, runInputTokens: 24000, runOutputTokens: 900,
    requests: 2, estimatedInputTokens: 13000, calibrationRatio: 0.18,
  };
  const conv = { ...newConversation(1000), id: 'c-items', title: '热算子', items, fetch: [longFetch], usage, updatedAt: 2000 };
  assert.equal(saveConversations(s, sidA, { activeId: 'c-items', conversations: [conv] }), true);
  const raw = s.getItem(conversationsKey(sidA));
  assert.ok(raw.includes('function_call_result'), '工具调用与结果写入存储');
  assert.ok(!raw.includes('"history"'), 'history 只是派生视图，不重复落盘');
  const rawFetch = JSON.parse(raw).conversations[0].fetch[0];
  assert.equal(rawFetch.text.length, FETCH_PERSIST_PREVIEW_CHARS, '抓取全文落盘只保留预览');
  assert.equal(rawFetch.totalChars, 3000, '同时记录原文字数');
  assert.equal(rawFetch.truncated, true);
  assert.equal(longFetch.text.length, 3000, '写入不修改内存里的抓取全文');
  const loaded = loadConversations(s, sidA).conversations[0];
  assert.equal(loaded.items.length, 4, '完整条目原样读回');
  assert.equal(loaded.items[2].type, 'function_call_result');
  assert.equal(loaded.fetch[0].text.length, FETCH_PERSIST_PREVIEW_CHARS);
  assert.equal(loaded.fetch[0].totalChars, 3000);
  assert.equal(loaded.fetch[0].truncated, true);
  assert.deepEqual(loaded.usage, usage, '上下文真实用量随对话存取');
  assert.deepEqual(loaded.history, [
    { role: 'user', content: '热算子？' },
    { role: 'assistant', content: 'aclnn_Matmul' },
  ], '纯文本视图从 items 派生');
}

// 写入前预算与配额失败：返回明确原因，不假装已保存
{
  const s = fakeStorage();
  const conv = { ...newConversation(1000), id: 'big', title: '大对话', items: [{ role: 'user', content: '很长'.repeat(200) }] };
  const res = writeConversations(s, sidA, { activeId: 'big', conversations: [conv] }, { maxChars: 120 });
  assert.equal(res.ok, false, '超预算不写');
  assert.equal(res.reason, 'budget');
  assert.ok(res.chars > 120);
  assert.equal(s.getItem(conversationsKey(sidA)), null, '超预算时不产生半截写入');
  assert.equal(saveConversations(s, sidA, { activeId: 'big', conversations: [conv] }, { maxChars: 120 }), false);

  const quotaStore = {
    getItem: () => null,
    setItem: () => {
      const err = new Error('QuotaExceededError');
      err.name = 'QuotaExceededError';
      throw err;
    },
    removeItem: () => {},
  };
  const q = writeConversations(quotaStore, sidA, { activeId: 'big', conversations: [conv] });
  assert.equal(q.ok, false);
  assert.equal(q.reason, 'quota', '浏览器配额异常可识别');
  assert.equal(saveConversations(quotaStore, sidA, { activeId: 'big', conversations: [conv] }), false);
}

// v1 多对话数据兼容：history 自动补成 items
{
  const s = fakeStorage();
  s.setItem(conversationsKey(sidA), JSON.stringify({
    v: 1, activeId: 'old',
    conversations: [{
      id: 'old', title: '旧对话', createdAt: 1000, updatedAt: 2000,
      history: [{ role: 'user', content: '旧问题' }, { role: 'assistant', content: '旧回答' }],
      skills: ['kv-calculator'], fetch: [], summary: null,
    }],
  }));
  const loaded = loadConversations(s, sidA);
  assert.equal(loaded.activeId, 'old');
  const old = loaded.conversations[0];
  assert.equal(old.items.length, 2, 'v1 历史迁成 SDK 条目');
  assert.equal(old.items[1].content[0].text, '旧回答');
  assert.equal(old.history.length, 2, '派生纯文本视图保持不变');
  assert.deepEqual(old.skills, ['kv-calculator']);
}

// activeId 失效时回退到最近更新的一条
saveConversations(store, sidA, { activeId: 'missing', conversations: [conv1, conv2] });
assert.equal(loadConversations(store, sidA).activeId, 'c2');

// 数量上限：最多 MAX_CONVERSATIONS 条，保留最近更新的
const many = [];
for (let i = 0; i < MAX_CONVERSATIONS + 6; i++) many.push({ ...newConversation(1000), id: 'm' + i, title: 't' + i, updatedAt: 1000 + i });
saveConversations(store, sidA, { activeId: 'm0', conversations: many });
const capped = loadConversations(store, sidA);
assert.equal(capped.conversations.length, MAX_CONVERSATIONS);
assert.ok(!capped.conversations.some((c) => c.id === 'm0'), '最旧的被淘汰');
assert.ok(capped.conversations.some((c) => c.id === 'm' + (MAX_CONVERSATIONS + 5)), '最新的保留');
assert.equal(capped.activeId, 'm' + (MAX_CONVERSATIONS + 5), 'activeId 被淘汰时回退到最近一条');

// 坏数据修复
store.setItem(conversationsKey(sidA), '{oops');
assert.equal(loadConversations(store, sidA), null, '坏 JSON 返回 null');
store.setItem(conversationsKey(sidA), JSON.stringify({ v: 999, conversations: [] }));
assert.equal(loadConversations(store, sidA), null, '版本不符返回 null');
store.setItem(conversationsKey(sidA), JSON.stringify({
  v: CONVERSATION_VERSION, activeId: 'ok',
  conversations: [
    { id: 'ok', title: '', history: [{ role: 'user', content: 123 }, { role: 'system', content: 'skip' }, { role: 'assistant', content: '' }], skills: 'x', fetch: [{ id: 'a' }], usage: '坏数据' },
    { id: 'ok', title: '重复 id', history: [], summary: { topic: 'x' } },
    { title: '没有 id', history: [] },
    null,
    { id: 'k2', title: '第二条', history: [{ role: 'user', content: '你好' }], summary: '坏摘要' },
  ],
}));
const repaired = loadConversations(store, sidA);
assert.equal(repaired.conversations.length, 2, '无 id / 重复 id / null 被剔除');
const ok = repaired.conversations.find((c) => c.id === 'ok');
assert.equal(ok.title, '新对话', '空标题回退默认');
assert.deepEqual(ok.history, [{ role: 'user', content: '123' }], '历史清洗规则与单会话一致');
assert.equal(ok.items.length, 1, '只有 history 时同样生成条目');
assert.deepEqual(ok.skills, [], 'skills 非数组回退为空');
assert.deepEqual(ok.fetch, [], 'fetch 无正文条目被剔除');
assert.equal(ok.usage, null, '坏 usage 回退 null');
assert.equal(ok.summary, null, '没有 summary 时回退 null');
assert.equal(repaired.conversations.find((c) => c.id === 'k2').summary, null, '坏 summary 回退 null');

// 旧单会话数据迁移
const legacy = fakeStorage();
legacy.setItem(sessionKey(sidA), JSON.stringify({
  v: SESSION_VERSION,
  history: [{ role: 'user', content: '旧问题' }, { role: 'assistant', content: '旧回答' }],
  skills: ['kv-calculator'],
  fetch: [{ id: 2, url: 'https://y', final_url: 'https://y', text: 'legacy text' }],
}));
const migrated = migrateLegacySession(legacy, sidA);
assert.equal(migrated.conversations.length, 1, '旧数据迁移成一条对话');
assert.equal(migrated.conversations[0].title, '旧问题', '用第一条用户消息做标题');
assert.equal(migrated.conversations[0].history.length, 2);
assert.equal(migrated.conversations[0].items.length, 2, '旧单会话同样迁移成 SDK 条目');
assert.deepEqual(migrated.conversations[0].skills, ['kv-calculator']);
assert.equal(migrated.conversations[0].fetch[0].text, 'legacy text');
assert.equal(migrated.activeId, migrated.conversations[0].id);
assert.equal(legacy.getItem(sessionKey(sidA)), null, '迁移后清掉旧 key，避免重复迁移');
assert.ok(loadConversations(legacy, sidA), '迁移结果已写入对话列表');
assert.equal(migrateLegacySession(legacy, sidA), null, '已迁移过再调用返回 null');
assert.equal(migrateLegacySession(legacy, sidB), null, '没有旧数据返回 null');

// 存储异常
const quota = { getItem: () => null, setItem: () => { throw new Error('QuotaExceededError'); }, removeItem: () => {} };
assert.equal(saveConversations(quota, sidA, { activeId: 'c1', conversations: [conv1] }), false, '写入失败返回 false');
const broken = { getItem: () => { throw new Error('disabled'); }, setItem: () => {}, removeItem: () => {} };
assert.equal(loadConversations(broken, sidA), null, '读取抛错返回 null');
assert.equal(saveConversations(null, sidA, { activeId: 'c1', conversations: [conv1] }), false, '无存储返回 false');

// 删除单条对话
{
  const a = { ...newConversation(1000), id: 'a', updatedAt: 1000 };
  const b = { ...newConversation(1000), id: 'b', updatedAt: 3000 };
  const c = { ...newConversation(1000), id: 'c', updatedAt: 2000 };

  const r1 = removeConversation({ activeId: 'a', conversations: [a, b, c] }, 'c');
  assert.deepEqual(r1.conversations.map((x) => x.id), ['a', 'b'], '删除非当前会话只移除目标');
  assert.equal(r1.activeId, 'a', '删除非当前会话不改 activeId');

  const r2 = removeConversation({ activeId: 'b', conversations: [a, b, c] }, 'b');
  assert.equal(r2.activeId, 'c', '删除当前会话后回退到最近更新的一条');
  assert.ok(!r2.conversations.some((x) => x.id === 'b'));

  const r3 = removeConversation({ activeId: 'a', conversations: [a] }, 'a');
  assert.equal(r3.conversations.length, 0, '删除最后一条后列表为空');
  assert.equal(r3.activeId, '', '没有会话时 activeId 为空');

  const r4 = removeConversation({ activeId: 'a', conversations: [a, b] }, 'not-exist');
  assert.equal(r4.conversations.length, 2, '删不存在的 id 不改列表');
  assert.equal(r4.activeId, 'a');
  assert.deepEqual(removeConversation(null, 'x'), { activeId: '', conversations: [] }, '空入参安全');
}

// 清空本会话全部对话
{
  const s = fakeStorage();
  saveConversations(s, sidA, { activeId: 'c1', conversations: [conv1, conv2] });
  assert.equal(clearConversations(s, sidA), true);
  assert.equal(loadConversations(s, sidA), null, '清空后读不到');
  const noRemove = { getItem: () => null, setItem: () => {}, removeItem: () => { throw new Error('denied'); } };
  assert.equal(clearConversations(noRemove, sidA), false, '清空抛错返回 false');
  assert.equal(clearConversations(null, sidA), false, '无存储返回 false');
}

// IndexedDB 行转换：行数据归一后能还原成会话列表；写入行只保留落盘字段
{
  const rows = [
    { id: 'r1', title: '第一条', createdAt: 1000, updatedAt: 1000, items: [{ role: 'user', content: '问题一' }], skills: [], fetch: [], summary: null, usage: null },
    { id: 'r2', title: '第二条', createdAt: 1000, updatedAt: 3000, items: [{ role: 'user', content: '问题二' }], skills: ['profiling-query'], fetch: [{ id: 1, url: 'https://x', final_url: 'https://x', text: '甲'.repeat(2500) }], summary: null, usage: null },
    { id: 'r2', title: '重复 id 忽略', createdAt: 1000, updatedAt: 4000, items: [], skills: [], fetch: [] },
    { id: '', title: '坏 id 忽略' },
  ];
  const convs = conversationsFromRows(rows);
  assert.deepEqual(convs.map((c) => c.id), ['r2', 'r1'], '按 updatedAt 倒序并去重');
  assert.equal(convs[0].history[0].content, '问题二', '读取时派生 history');
  assert.equal(convs[0].fetch[0].text.length, 2500, '读回时保留已落盘的抓取文本');

  const outRows = storedConversationRows(convs);
  assert.deepEqual(outRows.map((r) => r.id), ['r2', 'r1']);
  assert.equal(outRows[0].history, undefined, '落盘行不带派生 history 字段');
  assert.equal(outRows[0].fetch[0].text.length, FETCH_PERSIST_PREVIEW_CHARS, '落盘行 fetch 只留预览');
  assert.equal(outRows[0].updatedAt, 3000);
  assert.deepEqual(storedConversationRows(null), [], '空入参返回空数组');
}

// 旧单会话原始数据（未迁移）可直接取出并清理旧 key
{
  const legacy = fakeStorage();
  legacy.setItem(sessionKey(sidA), JSON.stringify({
    v: SESSION_VERSION,
    history: [{ role: 'user', content: '旧问题' }],
    skills: ['web-fetch'],
    fetch: [],
  }));
  const conv = takeLegacySessionConversation(legacy, sidA);
  assert.ok(conv && conv.id, '生成新对话对象');
  assert.equal(conv.title, '旧问题');
  assert.equal(conv.history[0].content, '旧问题');
  assert.deepEqual(conv.skills, ['web-fetch']);
  assert.equal(legacy.getItem(sessionKey(sidA)), null, '取出后旧 key 已清理');
  assert.equal(takeLegacySessionConversation(legacy, sidA), null, '没有旧数据返回 null');
}

// 摘要异常状态随对话存取：合法对象保留，非法值归一为 null
{
  const s = fakeStorage();
  const conv = {
    ...newConversation(1000), id: 'c-issue', updatedAt: 2000,
    summaryIssue: { kind: 'timeout', at: 1700000000000, batches: 2 },
  };
  saveConversations(s, sidA, { activeId: 'c-issue', conversations: [conv] });
  assert.deepEqual(loadConversations(s, sidA).conversations[0].summaryIssue, {
    kind: 'timeout', at: 1700000000000, batches: 2,
  }, 'summaryIssue 存取往返');
  const bad = { ...newConversation(1000), id: 'c-bad', summaryIssue: 'oops' };
  saveConversations(s, sidA, { activeId: 'c-bad', conversations: [bad] });
  assert.equal(loadConversations(s, sidA).conversations[0].summaryIssue, null, '坏 summaryIssue 归一为 null');
}

console.log('test/agent/conversation_store.js 通过');
