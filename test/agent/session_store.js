// agent 会话状态按 sid 存入 sessionStorage：同会话刷新可恢复，不同会话互不可见，坏数据不致崩。
import assert from 'node:assert/strict';
import { loadSession, saveSession, clearSession, sessionKey, SESSION_VERSION } from '../../frontend/agent/src/session_store.js';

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
const store = fakeStorage();

assert.equal(loadSession(store, sidA), null, '没有存过时返回 null');

const state = {
  history: [
    { role: 'user', content: '当前 chunk 最耗时的算子？' },
    { role: 'assistant', content: 'aclnn_Matmul，41200 μs' },
  ],
  skills: ['profiling-query', 'community-daily'],
  fetch: [{ id: 1, url: 'https://x', final_url: 'https://x', text: 'abc' }],
};
assert.equal(saveSession(store, sidA, state), true, '保存成功返回 true');
assert.deepEqual(loadSession(store, sidA), { ...state, v: SESSION_VERSION }, '读回与写入一致');

assert.equal(loadSession(store, sidB), null, '另一个会话看不到 A 的历史');
saveSession(store, sidB, { history: [{ role: 'user', content: 'B' }], skills: [], fetch: [] });
assert.equal(loadSession(store, sidA).history.length, 2, '写 B 不影响 A');
assert.equal(loadSession(store, sidB).history[0].content, 'B');

clearSession(store, sidA);
assert.equal(loadSession(store, sidA), null, '清除后读不到');
assert.ok(loadSession(store, sidB), '清除 A 不影响 B');

store.setItem(sessionKey(sidA), '{not json');
assert.equal(loadSession(store, sidA), null, '坏 JSON 返回 null 而不是抛错');
store.setItem(sessionKey(sidA), JSON.stringify({ v: 999, history: [] }));
assert.equal(loadSession(store, sidA), null, '版本不匹配返回 null');
store.setItem(sessionKey(sidA), JSON.stringify({ v: SESSION_VERSION, history: [{ role: 'user', content: 1 }, { role: 'system', content: 'x' }, { role: 'assistant' }], skills: 'profiling-query', fetch: [{ id: 'x' }] }));
const repaired = loadSession(store, sidA);
assert.deepEqual(repaired.history, [{ role: 'user', content: '1' }], '只保留 user/assistant 且 content 转字符串');
assert.deepEqual(repaired.skills, [], 'skills 不是数组时回退为空');
assert.deepEqual(repaired.fetch, [], 'fetch 条目缺字段时剔除');

const quota = { getItem: () => null, setItem: () => { throw new Error('QuotaExceededError'); }, removeItem: () => {} };
assert.equal(saveSession(quota, sidA, state), false, '写入失败返回 false 不抛错');

const broken = { getItem: () => { throw new Error('disabled'); }, setItem: () => {}, removeItem: () => {} };
assert.equal(loadSession(broken, sidA), null, '读取抛错时返回 null');
const noRemove = { getItem: () => null, setItem: () => {}, removeItem: () => { throw new Error('denied'); } };
assert.equal(clearSession(noRemove, sidA), false, '清除抛错时返回 false');

console.log('test/agent/session_store.js 通过');
