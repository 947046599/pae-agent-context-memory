import { splitAgentTurns } from './agent_history.js';

/** 归档最多使用总存储预算的四分之一，剩余空间优先留给当前对话。 */
export const ARCHIVE_BUDGET_RATIO = 0.25;

function nonNegativeInt(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
}

function itemsChars(items) {
  let total = 0;
  for (const item of items) {
    try { total += JSON.stringify(item).length; } catch (e) { total += 1; }
  }
  return total;
}

function charsFromStats(id, itemChars, itemCount) {
  const empty = JSON.stringify({ id: String(id), items: [] }).length;
  return empty + itemChars + Math.max(0, itemCount - 1);
}

export function archiveBudgetChars(totalBudgetChars) {
  return Math.floor(nonNegativeInt(totalBudgetChars) * ARCHIVE_BUDGET_RATIO);
}

export function archiveRowChars(row) {
  const id = row && row.id != null ? String(row.id) : '';
  const items = row && Array.isArray(row.items) ? row.items : [];
  return charsFromStats(id, itemsChars(items), items.length);
}

/**
 * 规划一次归档写入：对话主体与归档共享总预算，归档另有独立份额。
 * 超限时按归档时间从旧到新淘汰完整轮次；放不下的新轮次计入 dropped。
 */
export function planArchiveWrite(input) {
  const source = input && typeof input === 'object' ? input : {};
  const totalBudgetChars = nonNegativeInt(source.totalBudgetChars);
  const archiveLimit = source.archiveBudgetChars == null
    ? archiveBudgetChars(totalBudgetChars)
    : nonNegativeInt(source.archiveBudgetChars);
  const conversationChars = nonNegativeInt(source.conversationChars);
  const now = Number.isFinite(+source.now) ? +source.now : Date.now();
  const originalIds = new Set();
  const working = new Map();
  const entries = [];

  for (const raw of Array.isArray(source.archives) ? source.archives : []) {
    if (!raw || raw.id == null) continue;
    const id = String(raw.id);
    const turns = splitAgentTurns(raw.items);
    if (!turns.length) continue;
    originalIds.add(id);
    const updatedAt = Number.isFinite(+raw.updatedAt) ? +raw.updatedAt : 0;
    const row = { id, originalUpdatedAt: updatedAt, updatedAt, turns: [], incomingFrom: null };
    for (const turn of turns) {
      const index = row.turns.length;
      row.turns.push(turn);
      entries.push({ id, index, at: updatedAt, origin: 'existing', items: turn });
    }
    working.set(id, row);
  }

  const convId = source.convId == null ? '' : String(source.convId);
  const incomingTurns = convId ? splitAgentTurns(source.items) : [];
  if (convId && incomingTurns.length) {
    let row = working.get(convId);
    if (!row) {
      row = { id: convId, originalUpdatedAt: null, updatedAt: now, turns: [], incomingFrom: 0 };
      working.set(convId, row);
    } else if (row.incomingFrom == null) {
      row.incomingFrom = row.turns.length;
    }
    for (const turn of incomingTurns) {
      const index = row.turns.length;
      row.turns.push(turn);
      entries.push({ id: convId, index, at: now, origin: 'incoming', items: turn });
    }
    row.updatedAt = now;
  }

  const stats = new Map();
  let archiveChars = 0;
  for (const row of working.values()) {
    const items = row.turns.flat();
    const stat = { count: items.length, chars: itemsChars(items) };
    stats.set(row.id, stat);
    archiveChars += charsFromStats(row.id, stat.chars, stat.count);
  }
  let totalChars = conversationChars + archiveChars;
  const removedByRow = new Map();
  let evictedTurns = 0;
  let droppedTurns = 0;
  let droppedItems = 0;

  entries.sort((a, b) => (a.at - b.at) || a.id.localeCompare(b.id) || (a.index - b.index));
  for (const entry of entries) {
    if (archiveChars <= archiveLimit && totalChars <= totalBudgetChars) break;
    const row = working.get(entry.id);
    const stat = stats.get(entry.id);
    const turnCount = entry.items.length;
    const turnChars = itemsChars(entry.items);
    const before = charsFromStats(row.id, stat.chars, stat.count);
    stat.count -= turnCount;
    stat.chars -= turnChars;
    const after = charsFromStats(row.id, stat.chars, stat.count);
    const delta = Math.max(0, before - after);
    archiveChars -= delta;
    totalChars -= delta;
    let removed = removedByRow.get(entry.id);
    if (!removed) {
      removed = new Set();
      removedByRow.set(entry.id, removed);
    }
    removed.add(entry.index);
    if (entry.origin === 'incoming') {
      droppedTurns += 1;
      droppedItems += turnCount;
    } else {
      evictedTurns += 1;
    }
  }

  const rows = [];
  const finalIds = new Set();
  for (const row of working.values()) {
    const removed = removedByRow.get(row.id) || new Set();
    const keptIndexes = [];
    for (let i = 0; i < row.turns.length; i++) if (!removed.has(i)) keptIndexes.push(i);
    if (!keptIndexes.length) continue;
    const keptIncoming = row.incomingFrom != null && keptIndexes.some((i) => i >= row.incomingFrom);
    const updatedAt = keptIncoming
      ? now
      : (row.originalUpdatedAt != null ? row.originalUpdatedAt : now);
    rows.push({
      id: row.id,
      items: keptIndexes.flatMap((i) => row.turns[i]),
      updatedAt,
    });
    finalIds.add(row.id);
  }
  rows.sort((a, b) => (a.updatedAt - b.updatedAt) || a.id.localeCompare(b.id));
  archiveChars = rows.reduce((sum, row) => sum + archiveRowChars(row), 0);
  const removedIds = Array.from(originalIds).filter((id) => !finalIds.has(id));

  return {
    rows,
    removedIds,
    archiveChars,
    totalChars: conversationChars + archiveChars,
    archiveBudgetChars: archiveLimit,
    evictedTurns,
    droppedTurns,
    droppedItems,
  };
}
