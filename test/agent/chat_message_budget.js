// 消息条数预算：对齐 SDK 的 Chat Completions 转换条数，防止超过后端 512 条上限被 400 拒绝。
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  BACKEND_MAX_MESSAGES, TOOL_LOOP_MESSAGE_RESERVE, OUTGOING_BASE_MESSAGE_CAP, HISTORY_MESSAGE_CAP,
  chatMessageCount, outgoingMessageCount, withinBaseMessageBudget,
} from '../../frontend/agent/src/chat_message_budget.js';
import { trimAgentItems, splitAgentTurns } from '../../frontend/agent/src/agent_history.js';
import { itemsToMessages } from '../../frontend/agent/node_modules/@openai/agents-openai/dist/openaiChatCompletionsConverter.mjs';

assert.equal(BACKEND_MAX_MESSAGES, 512, '与 backend/chat.py 的 _MAX_MESSAGES 一致');
assert.equal(TOOL_LOOP_MESSAGE_RESERVE, 50, '工具循环 16 步 + 最终回答 + 余量');
assert.equal(OUTGOING_BASE_MESSAGE_CAP, 462, '进工具循环前最多 462 条消息（含系统 + 本轮提问）');
assert.equal(HISTORY_MESSAGE_CAP, 460, '存下来的历史折算上限 460 条消息');

function toolTurn(i, tools) {
  const n = tools == null ? 1 : tools;
  const items = [
    { role: 'user', content: '第' + i + '轮问题' },
    { type: 'reasoning', rawContent: [{ type: 'reasoning_text', text: '思考' + i }] },
  ];
  for (let k = 0; k < n; k++) {
    items.push({ type: 'function_call', callId: 'c' + i + '_' + k, name: 'get_hot_ops', arguments: '{}' });
  }
  for (let k = 0; k < n; k++) {
    items.push({
      type: 'function_call_result', callId: 'c' + i + '_' + k, name: 'get_hot_ops', status: 'completed',
      output: { type: 'text', text: '{"i":' + i + ',"k":' + k + '}' },
    });
  }
  items.push({ role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '第' + i + '轮回答' }] });
  return items;
}

// 基础条数：user/system 各 1；单工具一轮 = 用户 1 + assistant tool_calls 1 + tool 1 + 最终回答 1 = 4
assert.equal(chatMessageCount([]), 0);
assert.equal(chatMessageCount(null), 0);
assert.equal(chatMessageCount([{ role: 'user', content: '问' }]), 1);
assert.equal(chatMessageCount([{ role: 'user', content: '问' }, { role: 'assistant', content: '答' }]), 2);
assert.equal(chatMessageCount(toolTurn(1, 1)), 4, '单工具一轮 4 条消息');
assert.equal(chatMessageCount(toolTurn(1, 2)), 1 + 1 + 2 + 1, '并行两个工具结果：user + tool_calls + 2×tool + final');
const twoSteps = [
  ...toolTurn(1, 1).slice(0, 4),
  { type: 'reasoning', rawContent: [] },
  { type: 'function_call', callId: 'c2', name: 'get_hot_ops', arguments: '{}' },
  { type: 'function_call_result', callId: 'c2', name: 'get_hot_ops', status: 'completed', output: { type: 'text', text: '{}' } },
  { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '完成' }] },
];
assert.equal(chatMessageCount(twoSteps), 6, '两步工具：user + 2×(tool_calls + tool) + final = 6');
assert.equal(chatMessageCount([{ type: 'reasoning', rawContent: [] }, { role: 'assistant', content: '答' }]), 1, 'reasoning 并入同条 assistant');
assert.equal(chatMessageCount([{ role: 'assistant', content: '一' }, { role: 'assistant', content: '二' }]), 2, '两条独立 assistant 各算一条');

// 与 SDK 真实转换函数对拍，保证条数估算不漂移
const parityCases = [
  [{ role: 'user', content: '问' }, { role: 'assistant', content: '答' }],
  toolTurn(1, 1),
  toolTurn(2, 2),
  twoSteps,
  [{ role: 'user', content: '问' }, { type: 'reasoning', rawContent: [] }, { role: 'assistant', content: '答' }],
  [{ role: 'user', content: '问' }, { type: 'function_call', callId: 'x', name: 'f', arguments: '{}' }, { type: 'function_call_result', callId: 'x', name: 'f', status: 'completed', output: { type: 'text', text: 'ok' } }],
];
for (const items of parityCases) {
  assert.equal(chatMessageCount(items), itemsToMessages(items).length, '与 SDK itemsToMessages 条数一致：' + JSON.stringify(items).slice(0, 80));
}

// 发送前估算 = 1 系统 + 历史 + 本轮新提问
const atCap = [];
for (let i = 1; i <= 115; i++) atCap.push(...toolTurn(i, 1));
assert.equal(chatMessageCount(atCap), 460);
assert.equal(outgoingMessageCount(atCap, '新一轮'), 462, '460 + 系统 1 + 新提问 1');
assert.equal(withinBaseMessageBudget(atCap, '新一轮'), true, '正好 462 条在预算内');
const overCap = atCap.concat(toolTurn(116, 1));
assert.equal(chatMessageCount(overCap), 464);
assert.equal(outgoingMessageCount(overCap, '新一轮'), 466);
assert.equal(withinBaseMessageBudget(overCap, '新一轮'), false, '超过 462 条触发压缩/裁剪');
assert.equal(withinBaseMessageBudget(null, '问'), true);

// trimAgentItems 同时支持字符和消息条数上限：按整轮丢最早的，至少保留最后一轮
{
  const turns = [];
  for (let i = 1; i <= 5; i++) turns.push(...toolTurn(i, 1));
  const trimmed = trimAgentItems(turns, 1e9, 8);
  assert.equal(chatMessageCount(trimmed), 8, '消息超限只保留最近 2 轮（每轮 4 条）');
  assert.deepEqual(splitAgentTurns(trimmed).map((g) => g[0].content), ['第4轮问题', '第5轮问题']);
  const tiny = trimAgentItems(turns, 1e9, 1);
  assert.equal(splitAgentTurns(tiny).length, 1, '无论上限多小都至少保留最后一轮');
  assert.equal(tiny[0].content, '第5轮问题');
  const byChars = trimAgentItems(turns, 1, undefined);
  assert.equal(splitAgentTurns(byChars).length, 1, '不传消息上限时保持原有按字符行为');
}

// 主流程接线回归：发送前检查消息预算并按消息上限裁剪，删除的旧轮次仍走归档
const main = fs.readFileSync(new URL('../../frontend/agent/src/main.js', import.meta.url), 'utf8');
assert.ok(main.includes('trimAgentItems(beforeItems, contextCaps().history, HISTORY_MESSAGE_CAP)'), '每轮结束按消息上限裁剪');
assert.ok(main.includes('withinBaseMessageBudget('), '发送前检查消息条数预算');
assert.ok(main.includes('const removedItems = groups[0] || [];') && main.includes('await commitTrimmedConversation(conv, candidate, removedItems);'), '消息裁剪的旧轮次仍原子归档');
assert.ok(!main.includes('await archiveTrimmedItems('), '裁剪与归档不再拆成两个非原子调用');

console.log('test/agent/chat_message_budget.js 通过');
