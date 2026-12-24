// 技能状态由会话历史推导：必须有 activate_skill 调用 + 成功结果才视为激活。
import assert from 'node:assert/strict';
import { activeSkillIdsFromItems } from '../../frontend/agent/src/skill_state.js';
import { itemsFromHistory } from '../../frontend/agent/src/agent_history.js';

function call(callId, args) {
  return { type: 'function_call', callId, name: 'activate_skill', arguments: args };
}
function result(callId, data, asString) {
  return {
    type: 'function_call_result', callId, name: 'activate_skill', status: 'completed',
    output: asString ? JSON.stringify(data) : { type: 'text', text: JSON.stringify(data) },
  };
}

assert.deepEqual(activeSkillIdsFromItems(null), []);
assert.deepEqual(activeSkillIdsFromItems([]), []);

// 成功激活（参数为 JSON 字符串 / 对象、结果为 text 对象 / 字符串都识别），并去重
{
  const items = [
    call('c1', '{"skill_id":"profiling-query"}'),
    result('c1', { ok: true, id: 'profiling-query', body: '正文' }),
    call('c2', { id: 'kv-calculator' }),
    result('c2', { ok: true, id: 'kv-calculator' }, true),
    call('c3', '{"skill_id":"profiling-query"}'),
    result('c3', { ok: true, id: 'profiling-query' }),
  ];
  assert.deepEqual(activeSkillIdsFromItems(items), ['profiling-query', 'kv-calculator'], '只保留一次并按首次出现顺序');
}

// 失败、缺结果、结果与调用不匹配都不算激活
{
  const items = [
    call('bad', '{"skill_id":"kv-calculator"}'),
    result('bad', { ok: false, error: '未找到 Skill' }),
    call('pending', '{"skill_id":"host-analysis"}'),
    call('err', '{"skill_id":"community-daily"}'),
    result('err', { error: '未找到 Skill' }),
    call('ok-call', '{"skill_id":"profiling-query"}'),
    result('other-call', { ok: true, id: 'community-daily' }),
    { type: 'function_call', callId: 'x', name: 'read_skill_file', arguments: '{"id":"profiling-query","path":"references/triage.md"}' },
    { type: 'function_call_result', callId: 'x', name: 'read_skill_file', output: { type: 'text', text: '{"ok":true,"id":"profiling-query","body":"x"}' } },
  ];
  assert.deepEqual(activeSkillIdsFromItems(items), [], '失败、未完成、callId 不匹配、读参考文件都不激活');
}

// 激活所在轮次被裁掉后自动变为未激活；旧版纯文本迁移不带激活证据
{
  const full = [
    { role: 'user', content: '帮我查热算子' },
    call('c1', '{"skill_id":"profiling-query"}'),
    result('c1', { ok: true, id: 'profiling-query' }),
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '已查' }] },
    { role: 'user', content: '下一轮' },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '好的' }] },
  ];
  assert.deepEqual(activeSkillIdsFromItems(full), ['profiling-query']);
  const trimmed = full.slice(4);
  assert.deepEqual(activeSkillIdsFromItems(trimmed), [], '激活轮次被裁剪后技能失效');
  const legacy = itemsFromHistory([
    { role: 'user', content: '旧问题' },
    { role: 'assistant', content: '旧回答' },
  ]);
  assert.deepEqual(activeSkillIdsFromItems(legacy), [], '旧版纯文本历史没有激活证据');
}

console.log('test/agent/skill_state.js 通过');
