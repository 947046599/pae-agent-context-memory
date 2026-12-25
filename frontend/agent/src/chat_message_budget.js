/**
 * 后端 /api/v1/profiling-openai 校验 messages.length <= 512（backend/chat.py _MAX_MESSAGES）。
 * SDK 的 Chat Completions 模型会把会话条目转成 messages：system(1) + 历史转换结果 + 本轮新提问 + 工具循环新增。
 * 工具循环最多 16 步（MAX_TURNS）：每步最多按 1 条 assistant tool_calls + 2 条工具结果兜底 = 48，
 * 加 1 条最终回答 + 1 条余量 = 预留 50 条；剩下的 462 条给「系统提示 + 历史 + 本轮提问」。
 */
export const BACKEND_MAX_MESSAGES = 512;
export const TOOL_LOOP_MESSAGE_RESERVE = 50;
export const OUTGOING_BASE_MESSAGE_CAP = BACKEND_MAX_MESSAGES - TOOL_LOOP_MESSAGE_RESERVE;
export const HISTORY_MESSAGE_CAP = OUTGOING_BASE_MESSAGE_CAP - 2;

function isMessageItem(item) {
  return item && (item.type === 'message' || (item.type === undefined && typeof item.role === 'string'));
}

/**
 * 估算一组 SDK 会话条目经 @openai/agents-openai 的 itemsToMessages 转换后会有多少条 Chat Completions 消息。
 * 规则与 SDK 对齐：连续 reasoning/function_call 合并进同一条 assistant 消息；function_call_result 各算一条 tool；
 * user/system 各一条；unknown 一条；最后 flush 未落盘的 assistant。
 */
export function chatMessageCount(items) {
  const list = Array.isArray(items) ? items : [];
  let count = 0;
  let current = null;

  function flush() {
    if (!current) return;
    count += 1;
    current = null;
  }
  function ensure() {
    if (!current) current = { content: false, toolCalls: 0, reasoning: false };
    return current;
  }

  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    if (isMessageItem(item)) {
      const role = String(item.role || '');
      if (role === 'assistant') {
        const pendingToolCall = current && !current.content && current.toolCalls > 0 ? current : null;
        let pendingReasoning = null;
        if (!pendingToolCall && current && !current.content && current.toolCalls === 0 && current.reasoning) {
          pendingReasoning = current;
          current = null;
        }
        if (!pendingToolCall) flush();
        if (pendingToolCall) pendingToolCall.content = true;
        else current = { content: true, toolCalls: 0, reasoning: !!(pendingReasoning && pendingReasoning.reasoning) };
      } else {
        flush();
        if (role === 'user' || role === 'system') count += 1;
      }
    } else if (item.type === 'reasoning') {
      if (current && current.content) flush();
      ensure().reasoning = true;
    } else if (item.type === 'hosted_tool_call') {
      ensure().toolCalls += 1;
    } else if (item.type === 'function_call') {
      ensure().toolCalls += 1;
    } else if (item.type === 'function_call_result' || item.type === 'unknown') {
      flush();
      count += 1;
    } else {
      flush();
      count += 1;
    }
  }
  flush();
  return count;
}

/** 发送前预计的 messages 条数：session 条目 + 本轮新提问 + 1 条系统提示。 */
export function outgoingMessageCount(items, questionText) {
  const list = Array.isArray(items) ? items.slice() : [];
  if (questionText != null) list.push({ role: 'user', content: String(questionText) });
  return 1 + chatMessageCount(list);
}

/** 距后端 512 条上限是否仍安全（已预留工具循环/最终回答 50 条）。 */
export function withinBaseMessageBudget(items, questionText) {
  return outgoingMessageCount(items, questionText) <= OUTGOING_BASE_MESSAGE_CAP;
}
