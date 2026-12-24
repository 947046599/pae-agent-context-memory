// 真实 SDK 集成：run(..., {session}) 自动把用户问题、工具调用、工具结果和最终回答写入适配器。
import assert from 'node:assert/strict';
import { Agent, run, setTracingDisabled, tool } from '../../frontend/agent/node_modules/@openai/agents/dist/index.mjs';
import { ScriptedModel, assistantMessage, functionCall } from '../../frontend/agent/node_modules/@openai/agents/dist/testing/index.mjs';
import { z } from '../../frontend/agent/node_modules/zod/index.js';
import { createAgentSession } from '../../frontend/agent/src/agent_session.js';
import { historyFromItems } from '../../frontend/agent/src/agent_history.js';

setTracingDisabled(true);

let persisted = 0;
const conv = { id: 'conv-sdk', items: [] };
const session = createAgentSession(conv, () => { persisted += 1; });
const model = new ScriptedModel([
  [functionCall('lookup_answer', '{}', { callId: 'call-1' })],
  [assistantMessage('查到了：42')],
]);
const agent = new Agent({
  name: '测试助手',
  instructions: '用工具回答。',
  model,
  tools: [
    tool({
      name: 'lookup_answer',
      description: '返回答案',
      parameters: z.object({}),
      execute: async () => '42',
    }),
  ],
});

const stream1 = await run(agent, [{ role: 'user', content: '查一下答案' }], { session, stream: true, maxTurns: 4 });
await stream1.completed;
assert.ok(!stream1.error, '首轮流式运行不报错');
assert.equal(stream1.finalOutput, '查到了：42');
assert.ok(persisted >= 1, 'SDK 通过适配器写入会话并通知持久化');

const firstItems = conv.items;
assert.ok(firstItems.some((x) => x.role === 'user' && x.content === '查一下答案'), '问题写入 Session');
assert.ok(firstItems.some((x) => x.type === 'function_call' && x.callId === 'call-1'), '工具调用写入 Session');
const toolResult = firstItems.find((x) => x.type === 'function_call_result' && x.callId === 'call-1');
assert.ok(toolResult, '工具结果写入 Session');
assert.ok(JSON.stringify(toolResult.output).includes('42'), '工具结果内容保留');
assert.ok(firstItems.some((x) => x.role === 'assistant' && JSON.stringify(x.content).includes('查到了：42')), '最终回答写入 Session');
assert.deepEqual(historyFromItems(firstItems), [
  { role: 'user', content: '查一下答案' },
  { role: 'assistant', content: '查到了：42' },
], '纯文本历史只取问答视图');

// 第二轮换新 Agent 复用同一 Session：SDK 自动把上一轮完整工具明细带进模型请求
model.enqueue([assistantMessage('上次查到的是 42')]);
const stream2 = await run(agent, [{ role: 'user', content: '刚才结果是什么' }], { session, stream: true, maxTurns: 4 });
await stream2.completed;
assert.ok(!stream2.error, '第二轮运行不报错');
const secondInput = model.lastCall.request.input;
assert.ok(Array.isArray(secondInput), '模型收到条目输入');
assert.ok(secondInput.some((x) => x.type === 'function_call' && x.callId === 'call-1'), '上一轮工具调用随 Session 回放');
assert.ok(secondInput.some((x) => x.type === 'function_call_result' && x.callId === 'call-1'), '上一轮工具结果随 Session 回放');
assert.ok(secondInput.some((x) => x.role === 'user' && x.content === '刚才结果是什么'), '新问题追加在历史之后');
assert.equal(model.remainingSteps, 0, '脚本模型两步都已消费');

console.log('test/agent/session_sdk_integration.js 通过');
