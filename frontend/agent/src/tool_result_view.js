const CARD_DETAIL_MAX = 16;
const CARD_LIST_MAX = 32;
const MODULE_MAX = 12;
const OPS_MAX = 50;
const TOP_OPS_MAX = 3;
const RANKS_MAX = 16;
const WORST_MAX = 6;
const CHUNKS_MAX = 8;
const SHAPE_MAX = 80;

function compact(value, max) {
  const s = value == null ? '' : String(value).replace(/\s+/g, ' ').trim();
  if (s.length <= max) return s;
  return s.slice(0, Math.max(0, max - 1)) + '…';
}

function cardRef(value) {
  if (value && typeof value === 'object') {
    const out = {};
    if (value.key != null) out.key = value.key;
    if (value.label != null) out.label = value.label;
    return out;
  }
  return value;
}

function cardDetail(card) {
  if (!card || typeof card !== 'object') return card;
  const out = {};
  for (const key of ['key', 'label', 'pp', 'tp', 'ep', 'representative', 'commOnly', 'loaded']) {
    if (card[key] !== undefined) out[key] = card[key];
  }
  return out;
}

function slimOp(op) {
  if (!op || typeof op !== 'object') return op;
  const out = {};
  for (const key of ['name', 'count', 'durTotal', 'durUs', 'avg']) {
    if (op[key] !== undefined) out[key] = op[key];
  }
  if (op.shapes !== undefined) out.shapes = compact(op.shapes, SHAPE_MAX);
  return out;
}

function slimOpsList(value) {
  return Array.isArray(value) ? value.map(slimOp) : [];
}

function slimRank(rank) {
  if (!rank || typeof rank !== 'object') return rank;
  const out = {};
  for (const key of [
    'card', 'cardKey', 'pp', 'tp', 'ep', 'slowN', 'fastN', 'slowPrefillN', 'slowDecodeN',
    'dragUs', 'dragDur', 'appeared', 'hostGapN', 'computeN', 'waitN', 'commN', 'comparedN',
  ]) {
    if (rank[key] !== undefined) out[key] = rank[key];
  }
  return out;
}

function slimChunkRow(row) {
  if (!row || typeof row !== 'object') return row;
  const out = {};
  for (const key of ['k', 'phase', 'slow', 'fast', 'gapUs', 'gapDur', 'kind', 'dIdleUs', 'dComputeUs', 'dWaitUs', 'dCommUs']) {
    if (row[key] !== undefined) out[key] = row[key];
  }
  return out;
}

function slimOverview(data) {
  const cards = Array.isArray(data.cards) ? data.cards : [];
  const ranges = Array.isArray(data.ranges) ? data.ranges : [];
  const warnings = Array.isArray(data.warnings) ? data.warnings : [];
  const out = {
    name: data.name,
    form: data.form,
    confidence: data.confidence,
    model: data.model,
    layers: data.layers,
    stages: data.stages,
    chunks: data.chunks,
    phases: data.phases,
    defaultCard: cardRef(data.defaultCard),
    currentScope: data.currentScope,
    selection: data.selection,
    cardN: cards.length,
    cards: cards.slice(0, CARD_DETAIL_MAX).map(cardDetail),
    rangeN: ranges.length,
    ranges: ranges.slice(0, 6),
    warnings: warnings.slice(0, 4),
  };
  if (cards.length > CARD_DETAIL_MAX) out.cardsOmitted = cards.length - CARD_DETAIL_MAX;
  return out;
}

function slimModuleBreakdown(data) {
  const items = Array.isArray(data.items) ? data.items : [];
  const out = {
    scope: data.scope,
    card: cardRef(data.card),
    cardKey: data.cardKey,
    chunkK: data.chunkK,
    total: data.total,
    totalUs: data.totalUs,
    items: items.slice(0, MODULE_MAX).map((m) => {
      if (!m || typeof m !== 'object') return m;
      const one = {};
      for (const key of ['key', 'label', 'us', 'dur', 'n', 'pct']) {
        if (m[key] !== undefined) one[key] = m[key];
      }
      return one;
    }),
  };
  if (items.length > MODULE_MAX) out.itemsOmitted = items.length - MODULE_MAX;
  return out;
}

function slimOpsResult(data) {
  const ops = Array.isArray(data.ops) ? data.ops : [];
  const out = {
    scope: data.scope,
    q: data.q,
    card: cardRef(data.card),
    cardKey: data.cardKey,
    nGroups: data.nGroups,
    nRows: data.nRows,
    totalDur: data.totalDur,
    totalUs: data.totalUs,
    ops: ops.slice(0, OPS_MAX).map(slimOp),
  };
  if (ops.length > OPS_MAX) out.opsOmitted = ops.length - OPS_MAX;
  return out;
}

function slimCompareCards(data, options) {
  const cards = Array.isArray(data.cards) ? data.cards : [];
  const topLimit = options && Number.isFinite(+options.topLimit)
    ? Math.min(5, Math.max(1, Math.floor(+options.topLimit)))
    : TOP_OPS_MAX;
  return {
    n: data.n != null ? data.n : cards.length,
    cards: cards.slice(0, 8).map((c) => {
      if (!c || typeof c !== 'object') return c;
      const top = Array.isArray(c.top) ? c.top : [];
      const out = {
        card: c.card,
        cardKey: c.cardKey,
        pp: c.pp,
        tp: c.tp,
        ep: c.ep,
        representative: c.representative,
        totalDur: c.totalDur,
        totalUs: c.totalUs,
        nRows: c.nRows,
        commDur: c.commDur,
        commUs: c.commUs,
        commCount: c.commCount,
        top: top.slice(0, topLimit).map(slimOp),
      };
      if (c.error) out.error = String(c.error);
      if (top.length > topLimit) out.topOmitted = top.length - topLimit;
      return out;
    }),
  };
}

function slimCompareCardChunks(data) {
  const ranks = Array.isArray(data.ranks) ? data.ranks : [];
  const worst = Array.isArray(data.worst) ? data.worst : [];
  const chunks = Array.isArray(data.chunks) ? data.chunks : [];
  const out = {
    metric: data.metric,
    closeRatio: data.closeRatio,
    nCards: data.nCards,
    nCompared: data.nCompared,
    nImbalanced: data.nImbalanced,
    nBalanced: data.nBalanced,
    nSkipped: data.nSkipped,
    nTie: data.nTie,
    nHostGap: data.nHostGap,
    nComputeKind: data.nComputeKind,
    nWaitKind: data.nWaitKind,
    nCommKind: data.nCommKind,
    cause: data.cause,
    rotating: data.rotating,
    appeared: Array.isArray(data.appeared) ? data.appeared.slice(0, 32) : [],
    worstDrag: slimRank(data.worstDrag),
    ranks: ranks.slice(0, RANKS_MAX).map(slimRank),
    worst: worst.slice(0, WORST_MAX).map(slimChunkRow),
    chunks: chunks.slice(0, CHUNKS_MAX).map(slimChunkRow),
    errors: Array.isArray(data.errors) ? data.errors.slice(0, 8) : [],
    note: compact(data.note || '', 220),
  };
  if (ranks.length > RANKS_MAX) out.ranksOmitted = ranks.length - RANKS_MAX;
  if (worst.length > WORST_MAX) out.worstOmitted = worst.length - WORST_MAX;
  const chunkOmitted = (Number(data.chunksOmitted) || 0) + Math.max(0, chunks.length - CHUNKS_MAX);
  if (chunkOmitted) out.chunksOmitted = chunkOmitted;
  return out;
}

/** 在工具结果进入上下文前做源头瘦身：默认只保留关键字段和有限明细，精确数字不丢。 */
export function slimToolResult(toolName, data, options) {
  if (!data || typeof data !== 'object') return data;
  if (data.error) return { error: String(data.error) };
  switch (toolName) {
    case 'get_overview':
      return slimOverview(data);
    case 'list_cards': {
      const cards = Array.isArray(data.cards) ? data.cards : [];
      const out = {
        defaultCard: cardRef(data.defaultCard),
        cards: cards.slice(0, CARD_LIST_MAX).map(cardDetail),
      };
      if (cards.length > CARD_LIST_MAX) out.cardsOmitted = cards.length - CARD_LIST_MAX;
      return out;
    }
    case 'get_module_breakdown':
      return slimModuleBreakdown(data);
    case 'get_hot_ops':
    case 'search_ops':
    case 'get_comm':
      return slimOpsResult(data);
    case 'compare_cards':
      return slimCompareCards(data, options);
    case 'compare_card_chunks':
      return slimCompareCardChunks(data);
    default:
      return data;
  }
}
