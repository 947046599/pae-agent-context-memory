import { planArchiveWrite } from './archive_budget.js';

/** 浏览器级对话存档（IndexedDB）：跨标签页/重启可见，按对话 id 分条存取。 */
export const CONVERSATION_DB_NAME = 'paeAgentStore';
export const CONVERSATION_DB_VERSION = 2;
export const CONVERSATION_STORE_NAME = 'conversations';
export const ARCHIVE_STORE_NAME = 'archives';

function requestResult(req) {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error('IndexedDB 请求失败'));
  });
}

function transactionDone(tx) {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error || new Error('IndexedDB 写入失败'));
    tx.onabort = () => reject(tx.error || new Error('IndexedDB 写入中止'));
  });
}

/** 打开（必要时建库）；不可用或被禁用时返回 null，由调用方降级 sessionStorage。 */
export function openConversationDb(factory) {
  let idb = factory;
  if (idb === undefined) {
    try { idb = typeof indexedDB !== 'undefined' ? indexedDB : null; } catch (e) { idb = null; }
  }
  if (!idb) return Promise.resolve(null);
  return new Promise((resolve) => {
    let req;
    try {
      req = idb.open(CONVERSATION_DB_NAME, CONVERSATION_DB_VERSION);
    } catch (e) {
      resolve(null);
      return;
    }
    req.onupgradeneeded = () => {
      const db = req.result;
      if (db && !db.objectStoreNames.contains(CONVERSATION_STORE_NAME)) {
        db.createObjectStore(CONVERSATION_STORE_NAME, { keyPath: 'id' });
      }
      if (db && !db.objectStoreNames.contains(ARCHIVE_STORE_NAME)) {
        db.createObjectStore(ARCHIVE_STORE_NAME, { keyPath: 'id' });
      }
    };
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => resolve(null);
    req.onblocked = () => resolve(null);
  });
}

/** 读取全部对话行；库/事务不可用时返回空数组（不抛错，避免阻断启动）。 */
export async function loadConversationRows(db) {
  if (!db) return [];
  try {
    const tx = db.transaction(CONVERSATION_STORE_NAME, 'readonly');
    const rows = await requestResult(tx.objectStore(CONVERSATION_STORE_NAME).getAll());
    return Array.isArray(rows) ? rows : [];
  } catch (e) {
    return [];
  }
}

/** 把若干对话行与删除 id 放进同一个事务：要么全部成功，要么全部失败。 */
export async function writeConversationRows(db, rows, removedIds) {
  if (!db) throw new Error('IndexedDB 未打开');
  const putList = (Array.isArray(rows) ? rows : []).filter((r) => r && r.id);
  const removeList = (Array.isArray(removedIds) ? removedIds : []).filter(Boolean);
  if (!putList.length && !removeList.length) return { written: 0, removed: 0 };
  const tx = db.transaction(CONVERSATION_STORE_NAME, 'readwrite');
  const store = tx.objectStore(CONVERSATION_STORE_NAME);
  for (const row of putList) store.put(row);
  for (const id of removeList) store.delete(id);
  await transactionDone(tx);
  return { written: putList.length, removed: removeList.length };
}

/**
 * 原子提交一次裁剪：写入裁剪后的对话行、追加/淘汰归档，三者处于同一个事务。
 * 事务失败时不会留下“对话已裁剪但归档没写进去”的状态。
 */
export function commitTrimmedState(db, options) {
  const opts = options && typeof options === 'object' ? options : {};
  if (!db) return Promise.reject(new Error('IndexedDB 未打开'));
  return new Promise((resolve, reject) => {
    let tx;
    try {
      tx = db.transaction([CONVERSATION_STORE_NAME, ARCHIVE_STORE_NAME], 'readwrite');
    } catch (e) {
      reject(e);
      return;
    }
    const conversationStore = tx.objectStore(CONVERSATION_STORE_NAME);
    const archiveStore = tx.objectStore(ARCHIVE_STORE_NAME);
    let request;
    try {
      request = archiveStore.getAll();
    } catch (e) {
      try { tx.abort(); } catch (e2) { /* 事务已结束 */ }
      reject(e);
      return;
    }
    let result = null;
    request.onsuccess = () => {
      try {
        const archives = Array.isArray(request.result) ? request.result : [];
        const plan = planArchiveWrite({
          totalBudgetChars: opts.totalBudgetChars,
          archiveBudgetChars: opts.archiveBudgetChars,
          conversationChars: opts.conversationChars,
          convId: opts.archiveConvId,
          items: opts.archiveItems,
          archives,
          now: opts.now,
        });
        const beforeById = new Map(archives.map((row) => [String(row.id), row]));
        if (opts.conversationRow) conversationStore.put(opts.conversationRow);
        for (const row of plan.rows) {
          const before = beforeById.get(String(row.id));
          const changed = !before
            || before.updatedAt !== row.updatedAt
            || !Array.isArray(before.items)
            || JSON.stringify(before.items) !== JSON.stringify(row.items);
          if (changed) archiveStore.put(row);
        }
        for (const id of plan.removedIds) archiveStore.delete(String(id));
        result = plan;
      } catch (e) {
        try { tx.abort(); } catch (e2) { /* 事务已结束 */ }
        reject(e);
      }
    };
    request.onerror = () => reject(request.error || new Error('读取归档失败'));
    tx.oncomplete = () => {
      if (!result) {
        reject(new Error('裁剪事务未生成提交结果'));
        return;
      }
      resolve({
        rows: result.rows,
        removedIds: result.removedIds,
        archiveChars: result.archiveChars,
        totalChars: result.totalChars,
        archiveBudgetChars: result.archiveBudgetChars,
        evictedTurns: result.evictedTurns,
        droppedTurns: result.droppedTurns,
        droppedItems: result.droppedItems,
      });
    };
    tx.onerror = () => reject(tx.error || new Error('裁剪写入失败'));
    tx.onabort = () => reject(tx.error || new Error('裁剪写入中止'));
  });
}

/** 读取某条对话的只读原文归档（被裁剪掉的完整 SDK 条目，不进入模型上下文）。 */
export async function loadArchiveItems(db, convId) {
  if (!db || !convId) return [];
  try {
    const tx = db.transaction(ARCHIVE_STORE_NAME, 'readonly');
    const row = await requestResult(tx.objectStore(ARCHIVE_STORE_NAME).get(String(convId)));
    return row && Array.isArray(row.items) ? row.items : [];
  } catch (e) {
    return [];
  }
}

/** 追加归档原文：同一事务里先读后写，避免同标签页连续归档时丢内容。 */
export function appendArchiveItems(db, convId, items) {
  const add = (Array.isArray(items) ? items : []).filter((item) => item && typeof item === 'object');
  if (!db || !convId) return Promise.reject(new Error('归档存储未就绪'));
  if (!add.length) return Promise.resolve(0);
  return new Promise((resolve, reject) => {
    let tx;
    try { tx = db.transaction(ARCHIVE_STORE_NAME, 'readwrite'); } catch (e) { reject(e); return; }
    const store = tx.objectStore(ARCHIVE_STORE_NAME);
    const key = String(convId);
    let request;
    try { request = store.get(key); } catch (e) { reject(e); return; }
    request.onsuccess = () => {
      const prev = request.result && Array.isArray(request.result.items) ? request.result.items : [];
      try { store.put({ id: key, items: prev.concat(add), updatedAt: Date.now() }); } catch (e) {
        try { tx.abort(); } catch (e2) { /* 事务已结束 */ }
        reject(e);
      }
    };
    request.onerror = () => reject(request.error || new Error('读取归档失败'));
    tx.oncomplete = () => resolve(add.length);
    tx.onerror = () => reject(tx.error || new Error('归档写入失败'));
    tx.onabort = () => reject(tx.error || new Error('归档写入中止'));
  });
}

/** 删除若干对话的归档（删对话或清理淘汰时调用）；失败不抛出，避免阻断对话操作。 */
export async function deleteArchiveRecords(db, convIds) {
  const ids = (Array.isArray(convIds) ? convIds : [convIds]).filter(Boolean).map(String);
  if (!db || !ids.length) return 0;
  try {
    const tx = db.transaction(ARCHIVE_STORE_NAME, 'readwrite');
    const store = tx.objectStore(ARCHIVE_STORE_NAME);
    for (const id of ids) store.delete(id);
    await transactionDone(tx);
    return ids.length;
  } catch (e) {
    return 0;
  }
}
