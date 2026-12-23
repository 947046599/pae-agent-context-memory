const NULLISH_SPECS = new Set(['', 'null', 'undefined', 'none', 'nil']);
const CARD_KEYS = ['card', 'a', 'b'];

// 部分模型会把可选的卡参数写成字符串 "null" / "undefined"，zod 只能校验出它是字符串，这里统一归一。
export function normalizeCardSpec(value) {
  if (value == null) return null;
  if (typeof value === 'string' && NULLISH_SPECS.has(value.trim().toLowerCase())) return null;
  return value;
}

export function normalizeCardArgs(args) {
  if (!args || typeof args !== 'object') return {};
  const out = { ...args };
  for (const key of CARD_KEYS) {
    if (key in out) out[key] = normalizeCardSpec(out[key]);
  }
  if ('cards' in out) {
    const cards = normalizeCardSpec(out.cards);
    out.cards = Array.isArray(cards) ? cards.map(normalizeCardSpec).filter((c) => c != null) : cards;
  }
  return out;
}
