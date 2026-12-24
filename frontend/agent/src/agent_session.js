/** 把对话对象适配成 SDK Session：条目由 SDK 读写，写入后通知平台持久化。 */
export function createAgentSession(conversation, onChange) {
  if (!conversation || typeof conversation !== 'object') throw new TypeError('createAgentSession 需要对话对象');
  const id = String(conversation.id || 'conv');
  if (!Array.isArray(conversation.items)) conversation.items = [];
  const items = () => {
    if (!Array.isArray(conversation.items)) conversation.items = [];
    return conversation.items;
  };
  const changed = () => {
    if (typeof onChange === 'function') onChange();
  };
  return {
    async getSessionId() { return id; },
    async getItems(limit) {
      const list = items();
      if (limit === undefined || limit === null) return list.slice();
      const n = Math.max(0, Math.floor(Number(limit) || 0));
      return n === 0 ? [] : list.slice(-n);
    },
    async addItems(next) {
      if (!Array.isArray(next) || !next.length) return;
      items().push(...next);
      changed();
    },
    async popItem() {
      const item = items().pop();
      if (item !== undefined) changed();
      return item;
    },
    async clearSession() {
      conversation.items = [];
      changed();
    },
  };
}
