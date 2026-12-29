// 页面感知：当前页面中文名、模型结构分析页身份提示，以及静态页面接线回归。
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  PAGE_TITLES, pageTitle, modelStructureHints, toolAllowedOnPage, skillPageStatus,
} from '../../frontend/agent/src/page_context.js';

// 页面 id → 中文名，和 shell.js PAGES 标题一致
assert.equal(pageTitle('home'), '工作台');
assert.equal(pageTitle('workload-analysis'), 'AI负载分析');
assert.equal(pageTitle('kv-calculator'), '显存计算');
assert.equal(pageTitle('vllm-scheduler'), '调度仿真');
assert.equal(pageTitle('host-analysis'), 'Host分析');
assert.equal(pageTitle('vllm-model-visualize'), '模型结构分析');
assert.equal(pageTitle('community-daily'), '社区日报');
assert.equal(pageTitle('guide'), '使用说明和案例');
for (const id of Object.keys(PAGE_TITLES)) assert.ok(pageTitle(id) && pageTitle(id) !== id, id);
assert.equal(pageTitle('unknown-page'), 'unknown-page', '未知页面保留原 id');
assert.equal(pageTitle(''), '未知页面');

// 提示明确页面身份：不是显存计算/KV 页，不能回答读取不到
const hint = modelStructureHints();
assert.ok(hint.includes('模型结构分析') && hint.includes('vllm-model-visualize'));
assert.ok(hint.includes('不是显存计算（KV Cache）页') && hint.includes('也不是负载分析页'));
assert.ok(hint.includes('不要说读取不到') && hint.includes('也不要回答成显存计算/KV Cache 界面'));
assert.ok(hint.includes('直接回答「模型结构分析」页'));
assert.ok(hint.includes('耗时走 profiling-query，显存走 kv-calculator'));

// 页面型工具只在各自页面启用；普通 Profiling / 抓取 / 社区工具不按页面隔离
assert.equal(toolAllowedOnPage('get_memory_context', 'kv-calculator'), true);
assert.equal(toolAllowedOnPage('estimate_memory', 'kv-calculator'), true);
assert.equal(toolAllowedOnPage('get_memory_context', 'vllm-scheduler'), false);
assert.equal(toolAllowedOnPage('get_scheduler_context', 'kv-calculator'), false);
assert.equal(toolAllowedOnPage('simulate_scheduler', 'vllm-scheduler'), true);
assert.equal(toolAllowedOnPage('get_host_context', 'kv-calculator'), false);
assert.equal(toolAllowedOnPage('get_host_context', 'host-analysis'), true);
assert.equal(toolAllowedOnPage('get_overview', 'home'), true, '跨页查询工具不按页面禁用');

// skill_detect 返回当前页与当前真正启用的工具，避免把历史里其他页面的 Skill 当当前页面依据
{
  const scheduler = {
    id: 'vllm-scheduler',
    tools: ['get_scheduler_context', 'simulate_scheduler', 'skill_detect'],
    hint: '#vllm-scheduler',
  };
  const onKv = skillPageStatus(scheduler, 'kv-calculator', true);
  assert.equal(onKv.current_page, 'kv-calculator');
  assert.equal(onKv.current_page_title, '显存计算');
  assert.equal(onKv.required_page, 'vllm-scheduler');
  assert.equal(onKv.page_matches, false);
  assert.deepEqual(onKv.enabled_tools, ['skill_detect'], '调度仿真工具在显存页不启用');
  const onScheduler = skillPageStatus(scheduler, 'vllm-scheduler', true);
  assert.equal(onScheduler.page_matches, true);
  assert.deepEqual(onScheduler.enabled_tools, scheduler.tools);
  const inactive = skillPageStatus(scheduler, 'vllm-scheduler', false);
  assert.equal(inactive.active, false);
  assert.deepEqual(inactive.enabled_tools, [], '未激活的 Skill 不报告可用工具');
  const shared = skillPageStatus(
    { id: 'profiling-query', tools: ['get_overview', 'skill_detect'] },
    'home',
    true,
  );
  assert.equal(shared.required_page, null);
  assert.equal(shared.page_matches, null);
  assert.deepEqual(shared.enabled_tools, ['get_overview', 'skill_detect']);
}

// 接线回归：模型结构页保持静态，不向壳上报状态；agent 只按页面 id/名称识别
const root = new URL('../../', import.meta.url);
const shell = fs.readFileSync(new URL('frontend/shell/shell.js', root), 'utf8');
const viz = fs.readFileSync(new URL('frontend/vllm-model-visualize/visualize.js', root), 'utf8');
const main = fs.readFileSync(new URL('frontend/agent/src/main.js', root), 'utf8');
assert.ok(!shell.includes('paePageCtx'), '壳不保留模型结构页动态上下文接收器');
assert.ok(!shell.includes('pae-page-ctx'), '壳不接收模型结构页状态消息');
assert.ok(!viz.includes('pae-page-ctx'), '模型结构页不向宿主上报选择状态');
assert.ok(!viz.includes('notifyPageContext'), '模型结构页渲染逻辑不包含上下文通知');
assert.ok(main.includes('modelStructureHints()'), 'agent 按页面 id 注入静态身份提示');
assert.ok(main.includes("'（' + pageTitle(page) + '）。'"), '当前页面同时带中文名');
assert.ok(main.includes('skillDeclares(name) && toolAllowedOnPage(name, currentPage())'), '页面型工具按当前页启用');
assert.ok(main.includes('...skillPageStatus(found, page, !!activeSkills[id])'), 'skill_detect 返回权威当前页');

console.log('test/agent/page_context.js 通过');
