// SDK Session 适配与会话历史条目工具：完整工具结果交给 Session 存取，纯文本视图只取每轮问答。
import assert from 'node:assert/strict';
import { createAgentSession } from '../../frontend/agent/src/agent_session.js';
import {
  agentItemsChars, normalizeAgentItems, historyFromItems, itemsFromHistory, trimAgentItems, splitAgentTurns,
} from '../../frontend/agent/src/agent_history.js';

function turn(i) {
  return [
    { role: 'user', content: '问题' + i },
    { type: 'function_call', callId: 'call-' + i, name: 'get_hot_ops', arguments: '{}' },
    { type: 'function_call_result', callId: 'call-' + i, name: 'get_hot_ops', status: 'completed', output: { type: 'text', text: '{"items":[]}' } },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '回答' + i }] },
  ];
}

// Session 适配器：按 SDK Session 接口读写对话条目，写入后通知持久化
{
  const conv = { id: 'conv-1', items: [] };
  let changed = 0;
  const session = createAgentSession(conv, () => { changed += 1; });
  assert.equal(await session.getSessionId(), 'conv-1');
  assert.deepEqual(await session.getItems(), []);

  await session.addItems([{ role: 'user', content: 'q1' }]);
  assert.equal(conv.items.length, 1, 'addItems 写入对话的 items');
  assert.equal(changed, 1, '每次写入通知持久化');
  await session.addItems(turn(2));
  assert.equal(conv.items.length, 5);
  assert.equal((await session.getItems(2)).length, 2, 'limit 取最近条目');
  assert.equal((await session.getItems(0)).length, 0, 'limit=0 返回空');
  assert.equal((await session.getItems()).length, 5);

  const popped = await session.popItem();
  assert.equal(popped.role, 'assistant');
  assert.equal(conv.items.length, 4);
  await session.clearSession();
  assert.deepEqual(conv.items, [], 'clearSession 清空条目');
  assert.equal(changed, 4, 'pop/clear 同样触发持久化');
  assert.throws(() => createAgentSession(null), /对话对象/);
}

// 条目清洗：只接受消息或 SDK 类型条目，坏数据不进入 Session
{
  const cleaned = normalizeAgentItems([
    null, 'x', {}, { role: 'system', content: 'skip' }, { role: 'user', content: 'ok' },
    { type: 'function_call', callId: 'c1', name: 'n', arguments: '{}' },
    { role: 'assistant', content: [{ type: 'output_text', text: 'a' }] },
  ]);
  assert.equal(cleaned.length, 3);
  assert.equal(cleaned[0].role, 'user');
  assert.equal(cleaned[1].type, 'function_call');
  assert.equal(cleaned[2].role, 'assistant');
  assert.deepEqual(normalizeAgentItems('x'), []);
}

// 纯文本视图：每轮只留用户问题与最终回答，工具调用和中间文本不进历史列表
{
  const items = [
    { role: 'user', content: '当前 chunk 最耗时的算子？' },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '我先查一下。' }] },
    { type: 'function_call', callId: 'c1', name: 'get_hot_ops', arguments: '{}' },
    { type: 'function_call_result', callId: 'c1', name: 'get_hot_ops', status: 'completed', output: { type: 'text', text: '{"items":[1]}' } },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '最耗时的是 aclnn_Matmul。' }] },
    { role: 'user', content: '显存呢？' },
  ];
  assert.deepEqual(historyFromItems(items), [
    { role: 'user', content: '当前 chunk 最耗时的算子？' },
    { role: 'assistant', content: '最耗时的是 aclnn_Matmul。' },
    { role: 'user', content: '显存呢？' },
  ]);
  assert.deepEqual(historyFromItems(null), []);
}

// 旧版纯文本历史迁移成可由 SDK 回放的条目
{
  const items = itemsFromHistory([
    { role: 'user', content: '你好' },
    { role: 'assistant', content: '你好，有什么可以帮你？' },
    { role: 'system', content: 'skip' },
  ]);
  assert.deepEqual(items, [
    { role: 'user', content: '你好' },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '你好，有什么可以帮你？' }] },
  ]);
  assert.deepEqual(itemsFromHistory('x'), []);
}

// 按轮分组与按轮裁剪：预算再小也保留最后一轮，工具调用与结果不被拆散
{
  const items = [...turn(1), ...turn(2), ...turn(3)];
  const groups = splitAgentTurns(items);
  assert.equal(groups.length, 3, '每条 user 消息开启一轮');
  assert.equal(groups[0].length, 4);

  const latestOnly = trimAgentItems(items, 0);
  assert.equal(latestOnly.length, 4, '预算为 0 只保留最后一轮');
  assert.equal(latestOnly[0].content, '问题3');

  const twoTurns = trimAgentItems(items, JSON.stringify(turn(2)).length + JSON.stringify(turn(3)).length + 8);
  assert.equal(twoTurns.length, 8, '预算够两轮时保留最近两轮');
  const callIds = twoTurns.filter((x) => x.type === 'function_call').map((x) => x.callId);
  const resultIds = twoTurns.filter((x) => x.type === 'function_call_result').map((x) => x.callId);
  assert.deepEqual(callIds, ['call-2', 'call-3'], '调用保留最近两轮');
  assert.deepEqual(resultIds, callIds, '工具调用与结果成对保留');
  assert.deepEqual(trimAgentItems(null, 10), [], '空入参安全');
  assert.ok(agentItemsChars(items) > agentItemsChars(historyFromItems(items)), '完整条目字符数包含工具明细，大于纯文本视图');
  assert.equal(agentItemsChars(null), 0, '空条目按 0 计');
}

console.log('test/agent/agent_session.js 通过');
