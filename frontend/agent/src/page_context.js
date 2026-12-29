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

/** 「模型结构分析」页的提示：只说明页面身份，不依赖静态页面额外上报运行状态。 */
export function modelStructureHints() {
  return '用户正在看「模型结构分析」页（页面 id：vllm-model-visualize）：按模型和版本展示 NPU 前向算子路径图（Embedding / 同构层段如 L1-L3、L4-L78 / Final Norm / LM Head），点选模块可看 shape、代码文件和函数；本页不展示耗时或显存数值。它不是显存计算（KV Cache）页，也不是负载分析页。' +
    '用户问现在在什么界面时，直接回答「模型结构分析」页，不要说读取不到，也不要回答成显存计算/KV Cache 界面。' +
    '被问到具体层数、shape、文件或函数时，只引用页面可见信息或用户提供的信息，不要编造；耗时走 profiling-query，显存走 kv-calculator。';
}
