import { compactToolResult } from './tool_result_guard.js';

export const LIGHT_HOT_OPS = 5;
export const MIN_HOT_OPS = 3;

const LIGHT_NOTE = '快照只带概要与前几条热算子；需要 chunk 模块拆分、整文件热算子或多卡明细时，请调用对应工具（get_module_breakdown / get_hot_ops(scope=file) / compare_cards 等）。';

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

/** 轻快照：去掉每轮固定发送的 chunk 模块拆分与整文件热算子，热算子只留最耗时前 5 条。 */
export function lightenSnapshot(snap) {
  if (!snap || typeof snap !== 'object') return snap;
  const out = clone(snap);
  const omitted = [];
  if (Array.isArray(out.chunkModules) && out.chunkModules.length) {
    omitted.push('chunkModules');
    delete out.chunkModules;
  } else if (out.chunkModules !== undefined) {
    delete out.chunkModules;
  }
  if (out.chunkModulesOmitted !== undefined) delete out.chunkModulesOmitted;
  if (out.hotOpsFile !== undefined) {
    if (out.hotOpsFile) omitted.push('hotOpsFile');
    delete out.hotOpsFile;
  }
  if (out.hotOps && Array.isArray(out.hotOps.ops) && out.hotOps.ops.length > LIGHT_HOT_OPS) {
    const before = out.hotOps.ops.length;
    out.hotOps.ops = out.hotOps.ops.slice(0, LIGHT_HOT_OPS);
    out.hotOps.truncated = true;
    omitted.push('hotOps:' + before + '→' + LIGHT_HOT_OPS);
  }
  if (omitted.length) {
    out.snapshotView = { light: true, omitted, note: LIGHT_NOTE };
  }
  return out;
}

/** 把快照序列化成提示里的 JSON：先轻量化，仍超预算则按固定顺序结构化缩减，保证始终是合法 JSON。 */
export function snapshotPromptJson(snap, cap) {
  const limit = Math.max(400, Math.floor(Number(cap) || 14000));
  const out = lightenSnapshot(snap);
  const omitted = [];
  const size = () => JSON.stringify(out).length;

  if (size() > limit && out.hotOps && Array.isArray(out.hotOps.ops) && out.hotOps.ops.length > MIN_HOT_OPS) {
    const before = out.hotOps.ops.length;
    out.hotOps.ops = out.hotOps.ops.slice(0, MIN_HOT_OPS);
    out.hotOps.truncated = true;
    omitted.push('hotOps:' + before + '→' + out.hotOps.ops.length);
  }
  if (size() > limit && out.modules && Array.isArray(out.modules.items) && out.modules.items.length > 4) {
    const before = out.modules.items.length;
    out.modules.items = out.modules.items.slice(0, 4);
    omitted.push('modules:' + before + '→4');
  }
  if (size() > limit && out.overview && Array.isArray(out.overview.cards) && out.overview.cards.length > 4) {
    const before = out.overview.cards.length;
    out.overview.cards = out.overview.cards.slice(0, 4);
    omitted.push('cards:' + before + '→4');
  }
  if (size() > limit && out.overview && Array.isArray(out.overview.warnings) && out.overview.warnings.length) {
    out.overview.warnings = [];
    omitted.push('warnings');
  }
  if (size() > limit && out.hotOps && Array.isArray(out.hotOps.ops) && out.hotOps.ops.length > 1) {
    const before = out.hotOps.ops.length;
    out.hotOps.ops = out.hotOps.ops.slice(0, 1);
    out.hotOps.truncated = true;
    omitted.push('hotOps:' + before + '→1');
  }
  if (size() > limit && out.modules && Array.isArray(out.modules.items) && out.modules.items.length > 1) {
    const before = out.modules.items.length;
    out.modules.items = out.modules.items.slice(0, 1);
    omitted.push('modules:' + before + '→1');
  }
  if (size() > limit && out.devicePhases) {
    delete out.devicePhases;
    omitted.push('devicePhases');
  }
  if (size() > limit && out.modules) {
    delete out.modules;
    omitted.push('modules');
  }
  if (size() > limit && out.hotOps) {
    delete out.hotOps;
    omitted.push('hotOps');
  }
  if (size() > limit && out.overview && Array.isArray(out.overview.cards) && out.overview.cards.length > 2) {
    const before = out.overview.cards.length;
    out.overview.cards = out.overview.cards.slice(0, 2);
    omitted.push('cards:' + before + '→2');
  }
  if (omitted.length) {
    out.snapshotTruncated = true;
    out.snapshotOmitted = omitted;
  }
  let text = JSON.stringify(out);
  if (text.length > limit) text = compactToolResult(text, limit).text;
  return text;
}
