import { chatMessageCount } from './chat_message_budget.js';

const TYPED_ITEMS = new Set(['function_call', 'function_call_result', 'reasoning', 'unknown', 'hosted_tool_call']);

function messageText(item) {
  if (!item || typeof item !== 'object') return '';
  if (typeof item.content === 'string') return item.content;
  if (!Array.isArray(item.content)) return '';
  let out = '';
  for (const part of item.content) {
    if (!part || typeof part !== 'object') continue;
    if ((part.type === 'output_text' || part.type === 'input_text' || part.type === 'text') && typeof part.text === 'string') {
      out += part.text;
    }
  }
  return out;
}

/** 只保留 SDK 会话可回放的条目：user/assistant 消息或工具调用、工具结果、推理条目。 */
export function normalizeAgentItems(raw) {
  if (!Array.isArray(raw)) return [];
  const out = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
    if (item.role === 'user' || item.role === 'assistant') {
      if (typeof item.content === 'string' || Array.isArray(item.content)) out.push(item);
      continue;
    }
    if (typeof item.type === 'string' && TYPED_ITEMS.has(item.type)) out.push(item);
  }
  return out;
}

/** 按每条 user 消息切轮：同一轮里的工具调用与结果不会被拆开。 */
export function splitAgentTurns(items) {
  const list = Array.isArray(items) ? items : [];
  const groups = [];
  let current = [];
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    if (item.role === 'user' && current.length) {
      groups.push(current);
      current = [];
    }
    current.push(item);
  }
  if (current.length) groups.push(current);
  return groups;
}

/** 纯文本视图：每轮只取用户问题和最后一个有字的助手回答，给历史列表、标题、摘要使用。 */
export function historyFromItems(items) {
  const out = [];
  for (const group of splitAgentTurns(items)) {
    const users = [];
    let answer = '';
    for (const item of group) {
      if (!item || typeof item !== 'object') continue;
      if (item.role === 'user') {
        const t = messageText(item);
        if (t.trim()) users.push(t);
      } else if (item.role === 'assistant') {
        const t = messageText(item);
        if (t.trim()) answer = t;
      }
    }
    for (const content of users) out.push({ role: 'user', content });
    if (answer) out.push({ role: 'assistant', content: answer });
  }
  return out;
}

/** 把旧版纯文本历史迁成 SDK 可回放的条目。 */
export function itemsFromHistory(history) {
  const out = [];
  for (const m of Array.isArray(history) ? history : []) {
    if (!m || typeof m !== 'object') continue;
    const content = m.content == null ? '' : String(m.content);
    if (!content.trim()) continue;
    if (m.role === 'user') out.push({ role: 'user', content });
    else if (m.role === 'assistant') {
      out.push({ role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: content }] });
    }
  }
  return out;
}

/** 超预算时按整轮丢掉最早的会话，至少保留最后一轮；可按字符与估算消息条数双上限裁剪。 */
export function trimAgentItems(items, maxChars, maxMessages) {
  const groups = splitAgentTurns(items);
  if (groups.length <= 1) return groups.length ? groups[0].slice() : [];
  const limit = Math.max(0, Number.isFinite(+maxChars) ? +maxChars : 0);
  const msgLimit = maxMessages != null && Number.isFinite(+maxMessages) && +maxMessages > 0
    ? Math.floor(+maxMessages)
    : Infinity;
  const sizes = groups.map((g) => {
    try { return JSON.stringify(g).length; } catch (e) { return 0; }
  });
  const msgSizes = groups.map((g) => chatMessageCount(g));
  let total = sizes.reduce((a, b) => a + b, 0);
  let totalMsgs = msgSizes.reduce((a, b) => a + b, 0);
  let drop = 0;
  while (groups.length - drop > 1 && (total > limit || totalMsgs > msgLimit)) {
    total -= sizes[drop];
    totalMsgs -= msgSizes[drop];
    drop += 1;
  }
  return drop ? groups.slice(drop).flat() : groups.flat();
}

/** 完整会话条目的序列化字符数：摘要触发与预算裁剪都按包含工具明细的总量算。 */
export function agentItemsChars(items) {
  if (!Array.isArray(items) || !items.length) return 0;
  try { return JSON.stringify(items).length; } catch (e) { return 0; }
}
