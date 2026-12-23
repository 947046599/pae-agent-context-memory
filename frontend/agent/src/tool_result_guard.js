/** 单条工具结果字符上限与单次提问内工具结果累计上限 */
export const TOOL_RESULT_CAP = 6000;
export const TURN_TOOL_RESULT_CAP = 24000;

const STRING_KEEP = 80;
const STRING_MARK = '…[截断]';
const NOTE = '结果超出单条返回预算，已按结构压缩：数组保留靠前的条目（通常是耗时最高/最相关），省略尾部；其余字段与合计保持完整。需要更多请缩小 topN、指定 card 或缩小 q 后再查。';

function formatPath(parts) {
  let out = '';
  for (const p of parts) {
    if (typeof p === 'number') out += '[' + p + ']';
    else out += (out ? '.' : '') + p;
  }
  return out || '$';
}

function collectArrays(node, path, out, seen) {
  if (!node || typeof node !== 'object') return;
  if (seen.has(node)) return;
  seen.add(node);
  if (Array.isArray(node)) {
    if (node.length) out.push({ arr: node, path: path.slice(), size: JSON.stringify(node).length });
    for (let i = 0; i < node.length; i++) collectArrays(node[i], path.concat(i), out, seen);
  } else {
    for (const k of Object.keys(node)) collectArrays(node[k], path.concat(k), out, seen);
  }
}

function collectLongStrings(node, out, path, seen) {
  if (!node || typeof node !== 'object') return;
  if (seen.has(node)) return;
  seen.add(node);
  if (Array.isArray(node)) {
    for (let i = 0; i < node.length; i++) {
      const v = node[i];
      if (typeof v === 'string' && v.length > STRING_KEEP) out.push({ parent: node, key: i, value: v, path: path.concat(i) });
      else collectLongStrings(v, out, path.concat(i), seen);
    }
    return;
  }
  for (const k of Object.keys(node)) {
    const v = node[k];
    if (typeof v === 'string' && v.length > STRING_KEEP) out.push({ parent: node, key: k, value: v, path: path.concat(k) });
    else collectLongStrings(v, out, path.concat(k), seen);
  }
}

export function compactToolResult(rawText, cap) {
  const raw = rawText == null ? '' : String(rawText);
  const limit = Math.max(200, Math.floor(Number(cap) || TOOL_RESULT_CAP));
  if (raw.length <= limit) return { text: raw, truncated: false, originalChars: raw.length, keptChars: raw.length };
  let data;
  try {
    data = JSON.parse(raw);
  } catch (e) {
    const text = raw.slice(0, Math.max(0, limit - 24)) + '\n…[结果非 JSON，已截断]';
    return { text, truncated: true, originalChars: raw.length, keptChars: text.length };
  }
  const rootArray = Array.isArray(data);
  const root = rootArray ? { items: data } : (data && typeof data === 'object' ? data : { value: data });
  const removed = new Map();
  let stringsTrimmed = 0;
  const meta = () => ({
    truncated: true,
    originalChars: raw.length,
    omitted: Array.from(removed.values()),
    stringsTrimmed,
    note: NOTE,
  });
  const overhead = () => JSON.stringify(meta()).length + 24;

  for (let round = 0; round < 64; round++) {
    if (JSON.stringify(root).length + overhead() <= limit) break;
    const arrays = [];
    collectArrays(root, [], arrays, new Set());
    const candidates = arrays.filter((a) => a.arr.length > 1).sort((a, b) => (b.arr.length - a.arr.length) || (b.size - a.size));
    if (!candidates.length) break;
    const target = candidates[0];
    const total = target.arr.length;
    const keep = Math.max(1, Math.ceil(total / 2));
    target.arr.length = keep;
    const key = formatPath(target.path);
    const rec = removed.get(key) || { path: key, total, shown: keep };
    rec.shown = keep;
    removed.set(key, rec);
  }

  for (let round = 0; round < 32 && JSON.stringify(root).length + overhead() > limit; round++) {
    const strings = [];
    collectLongStrings(root, strings, [], new Set());
    if (!strings.length) break;
    strings.sort((a, b) => b.value.length - a.value.length);
    const one = strings[0];
    one.parent[one.key] = one.value.slice(0, STRING_KEEP) + STRING_MARK;
    stringsTrimmed += 1;
  }

  root._guard = meta();
  let text = JSON.stringify(root);
  if (text.length > limit) {
    const full = text;
    const preview = { truncated: true, originalChars: raw.length, note: '结果过大，仅保留开头片段；请缩小查询范围后再查。' };
    let keep = Math.max(0, limit - 160);
    text = JSON.stringify({ _guard: preview, preview: full.slice(0, keep) });
    while (text.length > limit && keep > 0) {
      keep = Math.floor(keep * 0.8);
      text = JSON.stringify({ _guard: preview, preview: full.slice(0, keep) });
    }
    if (text.length > limit) text = JSON.stringify({ _guard: preview });
  }
  return { text, truncated: true, originalChars: raw.length, keptChars: text.length };
}

export function createTurnGuard(perResult = TOOL_RESULT_CAP, perTurn = TURN_TOOL_RESULT_CAP) {
  let used = 0;
  const blockedText = () => JSON.stringify({
    error: '本轮工具返回累计已达上限（' + perTurn + ' 字符）。请基于已有结果回答；如需更多信息，请缩小查询范围（更小的 topN、指定 card 或更窄的 q）后让用户再问。',
  });
  return {
    get used() {
      return used;
    },
    reset() {
      used = 0;
    },
    take(rawText) {
      const remaining = perTurn - used;
      if (remaining < 200) {
        return { text: blockedText(), truncated: true, originalChars: 0, keptChars: 0, remaining: 0 };
      }
      const cap = Math.min(perResult, remaining);
      const res = compactToolResult(rawText, cap);
      used += res.text.length;
      return { ...res, remaining: Math.max(0, perTurn - used) };
    },
  };
}
