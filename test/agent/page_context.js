// 页面感知：当前页面中文名、模型结构分析页提示与页面选择上下文，以及壳/模型的接线回归。
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  PAGE_TITLES, pageTitle, modelPageContextText, modelStructureHints, modelPageCtxFor,
  toolAllowedOnPage, skillPageStatus,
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

const ctx = {
  page: 'vllm-model-visualize',
  modelId: 'glm52',
  modelLabel: 'GLM5.2 / GLM5.3',
  versionId: '0.30',
  section: 'L1–L3',
  selected: { kind: 'fusion', name: 'npu_mla_prolog_v3', shape: 'q_lora → q_pe, kv cache' },
};

// 模型结构页上下文压缩成一行
assert.equal(modelPageContextText(null), '');
const ctxText = modelPageContextText(ctx);
assert.ok(ctxText.includes('GLM5.2 / GLM5.3') && ctxText.includes('glm52'), '带模型中文名和 id');
assert.ok(ctxText.includes('版本 0.30') && ctxText.includes('当前段 L1–L3'));
assert.ok(ctxText.includes('fusion npu_mla_prolog_v3') && ctxText.includes('q_lora → q_pe, kv cache'));

// 提示明确页面身份：不是显存计算/KV 页，不能回答读取不到
const hint = modelStructureHints(ctx);
assert.ok(hint.includes('模型结构分析') && hint.includes('vllm-model-visualize'));
assert.ok(hint.includes('不是显存计算（KV Cache）页') && hint.includes('也不是负载分析页'));
assert.ok(hint.includes('不要说读取不到') && hint.includes('也不要回答成显存计算/KV Cache 界面'));
assert.ok(hint.includes('直接回答「模型结构分析」页'));
assert.ok(hint.includes('当前页面显示：模型 GLM5.2 / GLM5.3'));
assert.ok(hint.includes('耗时走 profiling-query，显存走 kv-calculator'));
const emptyHint = modelStructureHints(null);
assert.ok(!emptyHint.includes('当前页面显示：'), '页面选择还没上报时不编模型名');

// 超长字段截断，避免把提示词撑爆
const longText = modelPageContextText({
  ...ctx,
  modelLabel: '很'.repeat(200),
  selected: { kind: 'op'.repeat(30), name: 'x'.repeat(200), shape: 'y'.repeat(300) },
});
assert.ok(longText.includes('…') && longText.length < 520, '超长字段有上限');

// 只有模型结构页才采用它上报的上下文
assert.equal(modelPageCtxFor('vllm-model-visualize', ctx), ctx);
assert.equal(modelPageCtxFor('kv-calculator', ctx), null, '在显存页不采用模型结构页上下文');
assert.equal(modelPageCtxFor('vllm-model-visualize', { page: 'kv-calculator' }), null, '页面不符不上报');
assert.equal(modelPageCtxFor('vllm-model-visualize', null), null);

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

// 接线回归：壳接收 iframe 上报并暴露 paePageCtx；模型结构页发送选择上下文；agent 提示使用页面名与模型页提示
const root = new URL('../../', import.meta.url);
const shell = fs.readFileSync(new URL('frontend/shell/shell.js', root), 'utf8');
const viz = fs.readFileSync(new URL('frontend/vllm-model-visualize/visualize.js', root), 'utf8');
const main = fs.readFileSync(new URL('frontend/agent/src/main.js', root), 'utf8');
assert.ok(shell.includes("window.paePageCtx = function ()"), '壳暴露 paePageCtx');
assert.ok(shell.includes("d.type === 'pae-page-ctx' && d.page === 'vllm-model-visualize'"), '壳接收模型结构页上下文');
assert.ok(shell.includes('sanitizeModelCtx(d)'), '壳清洗上报字段');
assert.ok(viz.includes("type: 'pae-page-ctx', source: 'model'"), '模型结构页发送当前模型/版本/段/选中节点');
assert.ok(viz.includes('notifyPageContext();'), '渲染或切换选择后上报上下文');
assert.ok(main.includes('modelStructureHints(modelPageCtxFor(page, currentPageCtx()))'), 'agent 在模型结构页注入页面提示');
assert.ok(main.includes("'（' + pageTitle(page) + '）。'"), '当前页面同时带中文名');
assert.ok(main.includes('skillDeclares(name) && toolAllowedOnPage(name, currentPage())'), '页面型工具按当前页启用');
assert.ok(main.includes('...skillPageStatus(found, page, !!activeSkills[id])'), 'skill_detect 返回权威当前页');
assert.ok(main.includes('页面可能在两轮之间被用户切换'), '提示页面切换是正常状态变化');
assert.ok(main.includes('不要因此道歉或自称答错'), '历史页面与当前页面不同时不能误认上次答错');

console.log('test/agent/page_context.js 通过');
