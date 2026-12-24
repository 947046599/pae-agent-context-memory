import { compactToolResult } from './tool_result_guard.js';

export const SNAPSHOT_BRIEF_CAP = 1200;

function hashText(value) {
  const s = value == null ? '' : String(value);
  let hash = 2166136261;
  for (let i = 0; i < s.length; i++) {
    hash ^= s.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

function dropToFit(out, cap) {
  let text = JSON.stringify(out);
  if (text.length <= cap) return text;
  for (const key of ['selection', 'currentScope', 'precision', 'missing', 'members', 'group_name', 'stages', 'chunks', 'layers']) {
    delete out[key];
    text = JSON.stringify(out);
    if (text.length <= cap) return text;
  }
  return compactToolResult(text, cap).text;
}

/**
 * 每轮只带一张小状态卡：数据组、模型、层/chunk/卡数、默认卡与版本。
 * 具体耗时/算子/模块等明细不进状态卡，由模型按需调用查询工具获取。
 */
export function snapshotBriefJson(snap, options) {
  const opts = options || {};
  const cap = Number.isFinite(+opts.cap) && +opts.cap >= 200 ? Math.floor(+opts.cap) : SNAPSHOT_BRIEF_CAP;
  if (!snap || typeof snap !== 'object' || snap.ready === false) {
    const out = {
      ready: false,
      error: snap && snap.error ? String(snap.error) : '当前没有可用数据组',
      group_id: snap && snap.group_id ? String(snap.group_id) : null,
      missing: Array.isArray(snap && snap.missing) ? snap.missing : [],
    };
    return dropToFit(out, cap);
  }
  const ov = snap.overview && typeof snap.overview === 'object' ? snap.overview : {};
  const cards = Array.isArray(ov.cards) ? ov.cards : [];
  const cardCount = Number.isFinite(+ov.cardN) ? Math.max(0, Math.floor(+ov.cardN)) : cards.length;
  const defaultCard = ov.defaultCard && typeof ov.defaultCard === 'object'
    ? (ov.defaultCard.key || ov.defaultCard.label || '')
    : (ov.defaultCard || '');
  const versionSource = opts.version != null
    ? opts.version
    : JSON.stringify({
      group_id: snap.group_id || null,
      members: snap.members || {},
      model: ov.model || ov.name || null,
      layers: ov.layers ?? null, stages: ov.stages ?? null, chunks: ov.chunks ?? null,
      cards: cardCount, defaultCard: defaultCard || null, currentScope: ov.currentScope || null,
    });
  const out = {
    ready: true,
    version: hashText(versionSource),
    group_id: snap.group_id || null,
    model: ov.model || ov.name || null,
    layers: ov.layers ?? null,
    stages: ov.stages ?? null,
    chunks: ov.chunks ?? null,
    cards: cardCount,
    defaultCard: defaultCard || null,
    group_name: snap.group_name || null,
    members: snap.members && typeof snap.members === 'object' ? snap.members : {},
    missing: Array.isArray(snap.missing) ? snap.missing : [],
    precision: snap.precision || null,
    currentScope: ov.currentScope || null,
    selection: ov.selection || null,
  };
  return dropToFit(out, cap);
}
