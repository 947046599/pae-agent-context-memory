/** 平台页面标识 → 中文页面名（与 shell.js 的 PAGES 标题一致）。 */
export const PAGE_TITLES = {
  home: '工作台',
  'workload-analysis': 'AI负载分析',
  'kv-calculator': '显存计算',
  'vllm-scheduler': '调度仿真',
  'host-analysis': 'Host分析',
  'vllm-model-visualize': '模型结构分析',
  'community-daily': '社区日报',
  guide: '使用说明和案例',
};

const TOOL_PAGE_SCOPE = {
  get_memory_context: 'kv-calculator',
  estimate_memory: 'kv-calculator',
  get_scheduler_context: 'vllm-scheduler',
  simulate_scheduler: 'vllm-scheduler',
  get_host_context: 'host-analysis',
};

const SKILL_PAGE_SCOPE = {
  'kv-calculator': 'kv-calculator',
  'vllm-scheduler': 'vllm-scheduler',
  'host-analysis': 'host-analysis',
};

export function pageTitle(page) {
  const id = String(page == null ? '' : page).trim();
  return PAGE_TITLES[id] || id || '未知页面';
}

/** 页面型查询工具只在自己的页面启用；跨页 Profiling/社区/抓取工具不受限。 */
export function toolAllowedOnPage(toolName, page) {
  const required = TOOL_PAGE_SCOPE[String(toolName || '').trim()];
  return !required || required === String(page || '').trim();
}

/** skill_detect 的权威页面与工具状态：历史里保留的其他页面 Skill 不算当前可用工具。 */
export function skillPageStatus(skill, page, active) {
  const id = String(skill && skill.id || '').trim();
  const current = String(page || '').trim();
  const required = SKILL_PAGE_SCOPE[id] || null;
  const tools = Array.isArray(skill && skill.tools) ? skill.tools.slice() : [];
  const enabledTools = active
    ? tools.filter((name) => toolAllowedOnPage(name, current))
    : [];
  return {
    current_page: current,
    current_page_title: pageTitle(current),
    active: !!active,
    required_page: required,
    page_matches: required ? required === current : null,
    declared_tools: tools,
    enabled_tools: enabledTools,
  };
}

function compact(value, max) {
  const s = String(value == null ? '' : value).replace(/\s+/g, ' ').trim();
  return s.length > max ? s.slice(0, max - 1) + '…' : s;
}

/** 模型结构页当前显示（模型/版本/段/选中节点）压成一行；字段来自页面 iframe 上报。 */
export function modelPageContextText(ctx) {
  if (!ctx || typeof ctx !== 'object') return '';
  const parts = [];
  const modelLabel = compact(ctx.modelLabel || '', 80);
  const modelId = compact(ctx.modelId || '', 60);
  if (modelLabel || modelId) {
    parts.push('模型 ' + (modelLabel || modelId) + (modelLabel && modelId && modelId !== modelLabel ? '（' + modelId + '）' : ''));
  }
  const version = compact(ctx.versionId || '', 40);
  if (version) parts.push('版本 ' + version);
  const section = compact(ctx.section || '', 40);
  if (section) parts.push('当前段 ' + section);
  const selected = ctx.selected && typeof ctx.selected === 'object' ? ctx.selected : null;
  if (selected) {
    const name = compact(selected.name || '', 80);
    const kind = compact(selected.kind || '', 24);
    const shape = compact(selected.shape || '', 120);
    if (name) parts.push('选中 ' + (kind ? kind + ' ' : '') + name + (shape ? '（' + shape + '）' : ''));
  }
  return parts.join(' · ');
}

/** 「模型结构分析」页的提示：明确页面身份（不是显存计算/KV 页），带上页面当前选择。 */
export function modelStructureHints(ctx) {
  let text = '用户正在看「模型结构分析」页（页面 id：vllm-model-visualize）：按模型和版本展示 NPU 前向算子路径图（Embedding / 同构层段如 L1-L3、L4-L78 / Final Norm / LM Head），点选模块可看 shape、代码文件和函数；本页不展示耗时或显存数值。它不是显存计算（KV Cache）页，也不是负载分析页。' +
    '用户问现在在什么界面时，直接回答「模型结构分析」页，不要说读取不到，也不要回答成显存计算/KV Cache 界面。';
  const detail = modelPageContextText(ctx);
  if (detail) text += '当前页面显示：' + detail + '。';
  text += '被问到具体层数、shape、文件或函数时，只引用当前页面已显示或用户提供的信息，不要编造；耗时走 profiling-query，显存走 kv-calculator。';
  return text;
}

/** 只有当前页面是模型结构页、且上报的确实是模型结构页上下文时才采用。 */
export function modelPageCtxFor(page, ctx) {
  if (page !== 'vllm-model-visualize') return null;
  if (!ctx || typeof ctx !== 'object') return null;
  if (ctx.page !== 'vllm-model-visualize') return null;
  return ctx;
}
