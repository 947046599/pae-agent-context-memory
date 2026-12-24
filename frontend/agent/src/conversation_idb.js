/** 浏览器级对话存档（IndexedDB）：跨标签页/重启可见，按对话 id 分条存取。 */
export const CONVERSATION_DB_NAME = 'paeAgentStore';
export const CONVERSATION_DB_VERSION = 1;
export const CONVERSATION_STORE_NAME = 'conversations';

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
