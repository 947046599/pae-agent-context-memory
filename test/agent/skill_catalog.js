// Skill 目录晚到时的回填：恢复正文不能把 tools 丢成空数组并固化到缓存。
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { mergeSkillEntry, refillActiveSkills } from '../../frontend/agent/src/skill_catalog.js';

const entry = {
  id: 'vllm-scheduler', name: '调度仿真', description: '调度 what-if',
  tools: ['get_scheduler_context', 'simulate_scheduler', 'skill_detect'],
};
const body = '# 调度仿真\n正文';

// 目录还没加载时先恢复了正文：active/cache 只有 id + body；目录到达后回填 tools，正文保留
{
  const active = { 'vllm-scheduler': { id: 'vllm-scheduler', body } };
  const cache = { 'vllm-scheduler': { ...active['vllm-scheduler'] } };
  refillActiveSkills([entry], active, cache);
  assert.deepEqual(active['vllm-scheduler'].tools, entry.tools, '已激活 Skill 补上 tools');
  assert.equal(active['vllm-scheduler'].name, '调度仿真', '补上目录名称');
  assert.equal(active['vllm-scheduler'].body, body, '已加载正文保留');
  assert.deepEqual(cache['vllm-scheduler'].tools, entry.tools, '缓存同步补上 tools，之后再从缓存恢复不会丢');
  assert.equal(cache['vllm-scheduler'].body, body);
}

// 旧状态里被写成空 tools 的也修复；重复回填幂等
{
  const active = { 'vllm-scheduler': { id: 'vllm-scheduler', tools: [], body } };
  const cache = { 'vllm-scheduler': { id: 'vllm-scheduler', tools: [], body } };
  refillActiveSkills([entry], active, cache);
  assert.deepEqual(active['vllm-scheduler'].tools, entry.tools, '空 tools 不作为权威，回填目录工具');
  assert.deepEqual(cache['vllm-scheduler'].tools, entry.tools);
  refillActiveSkills([entry], active, cache);
  assert.deepEqual(active['vllm-scheduler'].tools, entry.tools, '重复回填幂等');
  assert.equal(active['vllm-scheduler'].body, body);
}

// 合并规则：目录给静态元数据；运行时已有非空 tools 保留；无目录时原样透传
assert.equal(mergeSkillEntry(null, null), null);
assert.deepEqual(mergeSkillEntry(entry, null).tools, entry.tools);
assert.deepEqual(mergeSkillEntry(entry, { id: 'vllm-scheduler', body, tools: [] }).tools, entry.tools);
assert.deepEqual(mergeSkillEntry(entry, { id: 'vllm-scheduler', body, tools: ['custom'] }).tools, ['custom']);
assert.equal(mergeSkillEntry(entry, { id: 'vllm-scheduler', body }).body, body);
assert.deepEqual(mergeSkillEntry(null, { id: 'x', body: 'b' }), { id: 'x', body: 'b' }, '目录缺席时保留运行时');

// 未出现在目录里的 Skill 不被改动
{
  const active = { other: { id: 'other', body: 'x' } };
  const cache = { other: { id: 'other', body: 'x' } };
  refillActiveSkills([entry], active, cache);
  assert.deepEqual(active.other, { id: 'other', body: 'x' });
  assert.deepEqual(cache.other, { id: 'other', body: 'x' });
}

// 接线回归：findSkill 合并目录与运行时；activateSkill 在目录缺失时补拉；refill 走统一回填
const main = fs.readFileSync(new URL('../../frontend/agent/src/main.js', import.meta.url), 'utf8');
assert.ok(main.includes('mergeSkillEntry(catalogEntry(key), activeSkills[key] || null)'), 'findSkill 合并目录与运行时');
assert.ok(main.includes('refillActiveSkills(catalog, activeSkills, skillCache)'), 'refillSkillTools 统一回填');
assert.ok(main.includes('if (!catalogEntry(id)) {') && main.includes('await loadCatalog();'), 'activateSkill 目录缺失时补拉');
assert.ok(main.includes("const skill = mergeSkillEntry(found || { id }, activeSkills[id] || null)"), 'activateSkill 返回前合并目录 tools');

console.log('test/agent/skill_catalog.js 通过');
