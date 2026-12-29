// 浏览器级对话仓库：IndexedDB 跨标签页共享、旧 sessionStorage 迁移、不同对话互不覆盖。
import assert from 'node:assert/strict';
import { createConversationRepository, mergeLegacyConversations } from '../../frontend/agent/src/conversation_repository.js';
import { conversationsKey, newConversation } from '../../frontend/agent/src/conversation_store.js';
import { archiveRowChars } from '../../frontend/agent/src/archive_budget.js';

function memoryStorage(seed) {
  const map = new Map(Object.entries(seed || {}));
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: (k) => map.delete(k),
  };
}

function fakeDb() {
  const rows = new Map();
  const archives = new Map();
  return {
    rows,
    archives,
    openDb: async () => ({ name: 'fake' }),
    loadRows: async () => Array.from(rows.values()).map((r) => JSON.parse(JSON.stringify(r))),
    writeRows: async (_db, put, del) => {
      for (const row of put) rows.set(row.id, JSON.parse(JSON.stringify(row)));
      for (const id of del) rows.delete(id);
    },
    loadArchive: async (_db, id) => (archives.get(String(id)) || []).map((x) => JSON.parse(JSON.stringify(x))),
    appendArchive: async (_db, id, items) => {
      const key = String(id);
      archives.set(key, (archives.get(key) || []).concat(JSON.parse(JSON.stringify(items))));
    },
    deleteArchive: async (_db, ids) => {
      for (const id of Array.isArray(ids) ? ids : [ids]) archives.delete(String(id));
    },
  };
}

const sid = 'a'.repeat(32);
const convA = { ...newConversation(1000), id: 'conv-a', title: 'A 对话', updatedAt: 2000 };
const rowOf = (over) => ({
  id: 'row', title: '标题', createdAt: 1000, updatedAt: 1000,
  items: [], skills: [], fetch: [], summary: null, usage: null, ...over,
});

// 合并规则：缺的补上，同 id 留更新时间新的
{
  const merged = mergeLegacyConversations(
    [{ id: 'x', title: '旧 X', updatedAt: 1000 }, { id: 'y', title: 'Y', updatedAt: 1500 }],
    [{ id: 'x', title: '新 X', updatedAt: 2000 }, { id: 'z', title: 'Z', updatedAt: 1200 }],
  );
  assert.deepEqual(merged.map((c) => c.id).sort(), ['x', 'y', 'z']);
  assert.equal(merged.find((c) => c.id === 'x').title, '新 X', '同 id 取更新时间较新的');
  assert.equal(merged.find((c) => c.id === 'y').title, 'Y');
}

// 无 IndexedDB：降级回旧 sessionStorage 行为
{
  const storage = memoryStorage();
  storage.setItem(conversationsKey(sid), JSON.stringify({
    v: 2, activeId: 'old', conversations: [rowOf({ id: 'old', title: '旧对话' })],
  }));
  const repo = createConversationRepository({ storage, sid, openDb: async () => null, window: null, localStorage: null });
  assert.equal(await repo.open(), 'session', '没有 IndexedDB 时降级 sessionStorage');
  const loaded = await repo.load();
  assert.equal(loaded.mode, 'session');
  assert.equal(loaded.activeId, 'old');
  assert.equal(loaded.conversations.length, 1);
  assert.equal(loaded.conversations[0].id, 'old');
}

// IndexedDB：新标签页（空 sessionStorage）也能读到上一个标签页写入的对话
{
  const db = fakeDb();
  const repoA = createConversationRepository({
    storage: memoryStorage(), sid, openDb: db.openDb, loadRows: db.loadRows, writeRows: db.writeRows,
    window: null, localStorage: null,
  });
  assert.equal(await repoA.open(), 'idb');
  const empty = await repoA.load();
  assert.deepEqual(empty.conversations, [], '全新存档为空');
  await repoA.flush([rowOf({ id: 'conv-a', title: 'A 标签页的对话', updatedAt: 2000, items: [{ role: 'user', content: '你好' }] })], []);
  repoA.rememberActive('conv-a');
  assert.equal(repoA.storedActiveId(), 'conv-a', '本标签页记住 activeId');

  const repoB = createConversationRepository({
    storage: memoryStorage(), sid: 'b'.repeat(32), openDb: db.openDb, loadRows: db.loadRows, writeRows: db.writeRows,
    window: null, localStorage: null,
  });
  await repoB.open();
  const loadedB = await repoB.load();
  assert.equal(loadedB.conversations.length, 1, '新标签页读到浏览器级存档');
  assert.equal(loadedB.conversations[0].title, 'A 标签页的对话');
  assert.equal(loadedB.conversations[0].history[0].content, '你好', '读回时派生纯文本视图');
  assert.equal(loadedB.activeId, 'conv-a', '新标签页没有 activeId 时回退最新对话');

  await repoB.flush([rowOf({ id: 'conv-b', title: 'B 标签页的对话', updatedAt: 3000 })], []);
  const all = await repoB.reload();
  assert.deepEqual(all.map((c) => c.id).sort(), ['conv-a', 'conv-b'], '不同对话分条写，互不覆盖');
  repoA.close();
  repoB.close();
}

// 迁移旧 sessionStorage 多对话与旧单会话数据，并清理旧键
{
  const db = fakeDb();
  db.rows.set('conv-x', rowOf({ id: 'conv-x', title: '旧标题', updatedAt: 1000 }));
  const storage = memoryStorage({
    [conversationsKey(sid)]: JSON.stringify({
      v: 2, activeId: 'conv-x', conversations: [
        { ...convA, id: 'conv-x', title: '新标题', updatedAt: 5000 },
        { ...convA, id: 'conv-legacy', title: '旧列表里的对话', updatedAt: 4000 },
      ],
    }),
    ['paeAgent:' + sid]: JSON.stringify({ v: 1, history: [{ role: 'user', content: '旧单会话问题' }], skills: [], fetch: [] }),
  });
  const repo = createConversationRepository({
    storage, sid, openDb: db.openDb, loadRows: db.loadRows, writeRows: db.writeRows, window: null, localStorage: null,
  });
  await repo.open();
  const loaded = await repo.load();
  assert.equal(loaded.imported, true, '检测到旧数据需要回写 IndexedDB');
  assert.ok(loaded.conversations.some((c) => c.id === 'conv-x' && c.title === '新标题'), '同 id 保留更新时间较新的');
  assert.ok(loaded.conversations.some((c) => c.id === 'conv-legacy'));
  assert.ok(loaded.conversations.some((c) => c.history.some((m) => m.content === '旧单会话问题')), '旧单会话已并入');
  assert.equal(storage.getItem(conversationsKey(sid)), null, '旧多对话键已清理');
  assert.equal(storage.getItem('paeAgent:' + sid), null, '旧单会话键已清理');
}

// flush 删除记录 + 订阅其他标签页变更通知
{
  const db = fakeDb();
  db.rows.set('gone', rowOf({ id: 'gone', title: '要删' }));
  class FakeChannel {
    constructor(name) { this.name = name; FakeChannel.instances.push(this); }
    postMessage(data) { this.sent = data; }
    close() { this.closed = true; }
  }
  FakeChannel.instances = [];
  const repo = createConversationRepository({
    storage: memoryStorage(), sid, openDb: db.openDb, loadRows: db.loadRows, writeRows: db.writeRows,
    window: { BroadcastChannel: FakeChannel, addEventListener() {} }, localStorage: null,
  });
  await repo.open();
  let called = 0;
  repo.subscribe(() => { called++; });
  await repo.flush([], ['gone']);
  assert.equal(db.rows.has('gone'), false, '删除同步到 IndexedDB');
  assert.ok(FakeChannel.instances[0].sent && FakeChannel.instances[0].sent.tabId, '写入后广播变更');
  FakeChannel.instances[0].onmessage({ data: { tabId: 'other-tab', at: 1 } });
  assert.equal(called, 1, '收到其他标签页变更通知');
  FakeChannel.instances[0].onmessage({ data: { tabId: FakeChannel.instances[0].sent.tabId, at: 2 } });
  assert.equal(called, 1, '忽略自己发出的通知');
  repo.close();
  assert.equal(FakeChannel.instances[0].closed, true);
}

// 只读原文归档：按对话追加/读取/删除；删对话时归档一起清理；无 IndexedDB 时归档留在内存
{
  const db = fakeDb();
  const repo = createConversationRepository({
    storage: memoryStorage(), sid, openDb: db.openDb, loadRows: db.loadRows, writeRows: db.writeRows,
    loadArchive: db.loadArchive, appendArchive: db.appendArchive, deleteArchive: db.deleteArchive,
    window: null, localStorage: null,
  });
  await repo.open();
  assert.deepEqual(await repo.loadArchive('conv-a'), [], '没有归档返回空数组');
  assert.equal(await repo.appendArchive('conv-a', []), 0, '空归档不写');
  assert.equal(await repo.appendArchive('conv-a', [{ role: 'user', content: '旧问题一' }]), 1);
  assert.equal(await repo.appendArchive('conv-a', [{ role: 'user', content: '旧问题二' }]), 1);
  assert.deepEqual((await repo.loadArchive('conv-a')).map((m) => m.content), ['旧问题一', '旧问题二'], '追加不覆盖旧归档');
  assert.deepEqual(await repo.loadArchive('conv-b'), [], '归档按对话 id 隔离');
  await repo.removeArchive('conv-a');
  assert.deepEqual(await repo.loadArchive('conv-a'), [], '删除归档后读不到');

  await repo.appendArchive('conv-del', [{ role: 'user', content: '将被删除' }]);
  await repo.flush([], ['conv-del']);
  assert.deepEqual(await repo.loadArchive('conv-del'), [], '对话记录被删时归档一起清理');

  const memRepo = createConversationRepository({ storage: memoryStorage(), sid, openDb: async () => null, window: null, localStorage: null });
  await memRepo.open();
  await memRepo.appendArchive('m1', [{ role: 'user', content: '内存归档' }]);
  assert.deepEqual((await memRepo.loadArchive('m1')).map((m) => m.content), ['内存归档'], '降级模式内存归档可读');
  await memRepo.removeArchive('m1');
  assert.deepEqual(await memRepo.loadArchive('m1'), [], '降级模式归档可删');
}

// 裁剪提交：对话行与归档由同一个仓库调用提交，归档预算缓存随事务结果更新
{
  const db = fakeDb();
  const calls = [];
  const repo = createConversationRepository({
    storage: memoryStorage(), sid, openDb: db.openDb, loadRows: db.loadRows, writeRows: db.writeRows,
    loadArchive: db.loadArchive, appendArchive: db.appendArchive, deleteArchive: db.deleteArchive,
    commitTrimmedRows: async (_db, options) => {
      calls.push(options);
      const rows = [{ id: options.archiveConvId, items: options.archiveItems, updatedAt: options.now }];
      const archChars = archiveRowChars(rows[0]);
      return {
        rows, removedIds: [], archiveChars: archChars, totalChars: options.conversationChars + archChars,
        archiveBudgetChars: 250, evictedTurns: 0, droppedTurns: 0, droppedItems: 0,
      };
    },
    window: null, localStorage: null,
  });
  await repo.open();
  await repo.load();
  const result = await repo.commitTrimmed({
    conversationRow: rowOf({ id: 'conv-a', items: [{ role: 'user', content: '保留' }] }),
    archiveConvId: 'conv-a',
    archiveItems: [{ role: 'user', content: '归档' }],
    conversationChars: 800,
    totalBudgetChars: 1000,
    now: 1000,
  });
  assert.equal(result.ok, true);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].conversationRow.id, 'conv-a', '对话行随裁剪提交一起写入');
  assert.equal(calls[0].archiveBudgetChars, 250, '按总预算推导归档份额');
  assert.equal(repo.archiveChars, archiveRowChars({
    id: 'conv-a', items: [{ role: 'user', content: '归档' }],
  }), '归档占用缓存同步为事务后的值');

  const before = repo.archiveChars;
  const failed = createConversationRepository({
    storage: memoryStorage(), sid, openDb: db.openDb, loadRows: db.loadRows, writeRows: db.writeRows,
    loadArchive: db.loadArchive, appendArchive: db.appendArchive, deleteArchive: db.deleteArchive,
    commitTrimmedRows: async () => { throw new Error('模拟配额已满'); },
    window: null, localStorage: null,
  });
  await failed.open();
  await failed.load();
  await assert.rejects(() => failed.commitTrimmed({
    conversationRow: rowOf({ id: 'conv-a' }),
    archiveConvId: 'conv-a',
    archiveItems: [{ role: 'user', content: '写不进去' }],
    conversationChars: 800,
    totalBudgetChars: 1000,
    now: 1000,
  }), /模拟配额已满/);
  assert.equal(failed.archiveChars, 0, '提交失败不污染归档占用缓存');
  assert.equal(repo.archiveChars, before);
}

// 降级模式也遵守归档预算，并淘汰旧轮次。
{
  const repo = createConversationRepository({
    storage: memoryStorage(), sid, openDb: async () => null, window: null, localStorage: null,
  });
  await repo.open();
  await repo.load();
  await repo.commitTrimmed({
    archiveConvId: 'conv-a',
    archiveItems: [
      { role: 'user', content: 'old-1-question-' + 'u'.repeat(45) },
      { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'old-1-answer-' + 'a'.repeat(45) }] },
      { role: 'user', content: 'old-2-question-' + 'u'.repeat(45) },
      { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'old-2-answer-' + 'a'.repeat(45) }] },
    ],
    conversationChars: 3300,
    totalBudgetChars: 4000,
    now: 100,
  });
  await repo.commitTrimmed({
    archiveConvId: 'conv-b',
    archiveItems: [
      { role: 'user', content: 'new-1-question-' + 'u'.repeat(45) },
      { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'new-1-answer-' + 'a'.repeat(45) }] },
    ],
    conversationChars: 3300,
    totalBudgetChars: 4000,
    now: 200,
  });
  const remaining = (await repo.loadArchive('conv-a')).concat(await repo.loadArchive('conv-b'));
  assert.ok(JSON.stringify(remaining).includes('new-1-question'), '保留最新归档');
  assert.ok(repo.archiveChars <= 1000, '降级模式归档占用同样受限');
}

console.log('test/agent/conversation_repository.js 通过');
