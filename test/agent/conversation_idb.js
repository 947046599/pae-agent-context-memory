// IndexedDB 原子提交：裁剪对话、追加归档和淘汰旧归档必须同成同败。
import assert from 'node:assert/strict';
import {
  ARCHIVE_STORE_NAME, CONVERSATION_STORE_NAME, commitTrimmedState,
} from '../../frontend/agent/src/conversation_idb.js';
import { archiveRowChars } from '../../frontend/agent/src/archive_budget.js';

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

function turn(id, size) {
  return [
    { role: 'user', content: id + '-question-' + 'u'.repeat(size) },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: id + '-answer-' + 'a'.repeat(size) }] },
  ];
}

function fakeDb(seed, options) {
  const opts = options || {};
  const state = {
    conversations: new Map((seed && seed.conversations || []).map((row) => [String(row.id), clone(row)])),
    archives: new Map((seed && seed.archives || []).map((row) => [String(row.id), clone(row)])),
  };
  return {
    state,
    transaction(names) {
      assert.deepEqual(names, [CONVERSATION_STORE_NAME, ARCHIVE_STORE_NAME]);
      const working = {
        conversations: new Map(Array.from(state.conversations, ([id, row]) => [id, clone(row)])),
        archives: new Map(Array.from(state.archives, ([id, row]) => [id, clone(row)])),
      };
      let putCount = 0;
      const tx = { oncomplete: null, onerror: null, onabort: null, aborted: false };
      function workingStore(name) {
        return name === CONVERSATION_STORE_NAME ? working.conversations : working.archives;
      }
      function checkedPut(name, row) {
        putCount += 1;
        if (opts.failOnPut && opts.failOnPut(name, row, putCount)) throw new Error('模拟归档写入失败');
        workingStore(name).set(String(row.id), clone(row));
      }
      tx.abort = () => {
        if (tx.aborted) return;
        tx.aborted = true;
        queueMicrotask(() => { if (tx.onabort) tx.onabort(); });
      };
      tx.objectStore = (name) => ({
        getAll() {
          const req = { result: null, onsuccess: null, onerror: null };
          queueMicrotask(() => {
            req.result = Array.from(workingStore(name).values()).map(clone);
            if (req.onsuccess) req.onsuccess();
            queueMicrotask(() => {
              if (tx.aborted) return;
              state.conversations = working.conversations;
              state.archives = working.archives;
              if (tx.oncomplete) tx.oncomplete();
            });
          });
          return req;
        },
        put(row) {
          checkedPut(name, row);
          return {};
        },
        delete(id) {
          workingStore(name).delete(String(id));
          return {};
        },
      });
      return tx;
    },
  };
}

const oldRow = { id: 'conv-a', updatedAt: 10, items: [...turn('old-1', 45), ...turn('old-2', 45)] };
const recentRow = { id: 'conv-b', updatedAt: 20, items: turn('recent-1', 45) };
const trimmedConversation = {
  id: 'conv-a', title: '测试', createdAt: 1, updatedAt: 100,
  items: turn('kept', 5), skills: [], fetch: [], summary: null, summaryIssue: null, usage: null,
};

// 一次事务同时写入裁剪后的对话和归档，并淘汰最旧归档。
{
  const db = fakeDb({
    conversations: [{ ...trimmedConversation, updatedAt: 10, items: [...turn('old-1', 45), ...turn('old-2', 45)] }],
    archives: [oldRow, recentRow],
  });
  const result = await commitTrimmedState(db, {
    conversationRow: trimmedConversation,
    archiveConvId: 'conv-a',
    archiveItems: turn('new-1', 45),
    conversationChars: 3300,
    totalBudgetChars: 4000,
    archiveBudgetChars: 1000,
    now: 100,
  });
  assert.equal(db.state.conversations.get('conv-a').updatedAt, 100, '对话行已更新');
  assert.ok(result.totalChars <= 4000, '对话与归档总量不超预算');
  assert.ok(result.archiveChars <= 1000, '归档不超独立份额');
  assert.equal(result.archiveChars, Array.from(db.state.archives.values())
    .reduce((sum, row) => sum + archiveRowChars(row), 0));
  const saved = JSON.stringify(Array.from(db.state.archives.values()));
  assert.ok(!saved.includes('old-1-question'), '最旧归档被淘汰');
  assert.ok(saved.includes('new-1-question'), '新归档已写入');
}

// 归档写入失败时，已经执行的对话写入也必须回滚。
{
  const db = fakeDb({
    conversations: [{ ...trimmedConversation, title: '旧标题', updatedAt: 10 }],
    archives: [oldRow],
  }, {
    failOnPut: (store, _row, count) => store === ARCHIVE_STORE_NAME && count >= 2,
  });
  const beforeConversation = clone(db.state.conversations.get('conv-a'));
  const beforeArchives = clone(Array.from(db.state.archives.values()));
  await assert.rejects(() => commitTrimmedState(db, {
    conversationRow: trimmedConversation,
    archiveConvId: 'conv-a',
    archiveItems: turn('new-1', 45),
    conversationChars: 3300,
    totalBudgetChars: 4000,
    archiveBudgetChars: 1000,
    now: 100,
  }), /模拟归档写入失败/);
  assert.deepEqual(db.state.conversations.get('conv-a'), beforeConversation, '对话行未落盘');
  assert.deepEqual(Array.from(db.state.archives.values()), beforeArchives, '归档未落盘');
}

console.log('test/agent/conversation_idb.js 通过');
