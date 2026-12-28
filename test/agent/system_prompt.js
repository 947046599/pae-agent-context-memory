// 系统提示回归：SYSTEM 只留通用约束（目标 ≤1600 字），细节规则在 Skill 说明里。
import assert from 'node:assert/strict';
import fs from 'node:fs';

const src = fs.readFileSync(new URL('../../frontend/agent/src/main.js', import.meta.url), 'utf8');
const start = src.indexOf('const SYSTEM =');
const end = src.indexOf('let catalog = [];');
assert.ok(start >= 0 && end > start, '未定位 SYSTEM 常量');
const expr = src.slice(start, end).trim().replace(/^const SYSTEM =/, '').replace(/;\s*$/, '');
const SYSTEM = new Function('return (' + expr + ');')();

assert.ok(SYSTEM.length <= 1600, 'SYSTEM 不得超过 1600 字，当前 ' + SYSTEM.length);
assert.ok(SYSTEM.length >= 400, 'SYSTEM 过短，可能误删通用约束');

// 通用约束必须在
for (const needle of ['中文', 'activate_skill', 'read_skill_file', '白名单', '不编造', '当前快照', 'defaultCard', '/api/v1/stats', '/api/v1/feedback']) {
  assert.ok(SYSTEM.includes(needle), 'SYSTEM 缺少通用约束: ' + needle);
}
assert.ok(SYSTEM.includes('模型结构分析'), 'SYSTEM 提到模型结构分析能力');

// 细节路由已经下沉到 Skill 说明，不应再回到 SYSTEM
assert.ok(!SYSTEM.includes('compare_card_chunks'), '快慢卡细节应在 profiling-query Skill，不在 SYSTEM');
assert.ok(!SYSTEM.includes('estimate_memory'), '显存用法应在 kv-calculator Skill，不在 SYSTEM');
assert.ok(!SYSTEM.includes('simulate_scheduler'), '调度用法应在 vllm-scheduler Skill，不在 SYSTEM');
assert.ok(!SYSTEM.includes('search_community_prs'), '社区 PR 用法应在 community-daily Skill，不在 SYSTEM');

// 技能正文改为由 SDK Session 保存的工具结果带回，不再每轮拼进系统提示
assert.ok(!src.includes('const chunk = String(sk.body)'), '技能正文不应再每轮拼进系统提示');

// 快照只放小状态卡，抓取只放目录；完整明细走工具结果
assert.ok(src.includes('snapshotBriefJson('), '系统提示使用快照状态卡');
assert.ok(!src.includes('snapshotPromptJson('), '不再每轮发送完整快照');
assert.ok(src.includes('formatFetchIndex(fetchScratch'), '抓取只列目录');
assert.ok(!src.includes('formatFetchFullBlock(fetchScratch'), '抓取全文不直接注入系统提示');

// 细节规则确实由 Skill 说明承载
const root = new URL('../../skills/', import.meta.url);
const pq = fs.readFileSync(new URL('profiling-query/SKILL.md', root), 'utf8');
const kv = fs.readFileSync(new URL('kv-calculator/SKILL.md', root), 'utf8');
const sc = fs.readFileSync(new URL('vllm-scheduler/SKILL.md', root), 'utf8');
const ha = fs.readFileSync(new URL('host-analysis/SKILL.md', root), 'utf8');
assert.ok(pq.includes('compare_card_chunks'), 'profiling-query Skill 应保留快慢卡用法');
assert.ok(pq.includes('get_host_apis'), 'profiling-query Skill 应保留 Host 接口用法');
assert.ok(kv.includes('estimate_memory'));
assert.ok(sc.includes('simulate_scheduler'));
assert.ok(ha.includes('get_host_context'));

console.log('test/agent/system_prompt.js 通过（SYSTEM ' + SYSTEM.length + ' 字）');
