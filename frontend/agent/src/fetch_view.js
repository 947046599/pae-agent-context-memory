/** 抓过的网页连续这么多轮没再被用到就清掉 */
export const FETCH_TTL_TURNS = 10;

const URL_RE = /(https?:\/\/|www\.)/i;
const KEYWORDS = ['网页', '链接', '网址', '文档', '原文', '抓取', '那篇', '这篇', '那页', '这页', 'url', 'http'];

function fetchMeta(entry) {
  const stored = String((entry && entry.text) || '').length;
  const declared = Number(entry && entry.totalChars);
  const total = Number.isFinite(declared) && declared > stored ? Math.floor(declared) : stored;
  const truncated = !!(entry && entry.truncated) || total > stored;
  return { total, stored, truncated };
}

function fetchCharsLabel(entry) {
  const meta = fetchMeta(entry);
  return '（共 ' + meta.total + ' 字' + (meta.truncated ? '，仅存预览' : '') + '）';
}

/** 本轮是否跟抓过的网页有关：问题带网址/相关词，或最近消息里出现过网址，或 web-fetch 激活。 */
export function isFetchRelevant(question, recentMessages, opts) {
  const q = String(question || '');
  if (URL_RE.test(q)) return true;
  const lower = q.toLowerCase();
  if (KEYWORDS.some((k) => lower.includes(k))) return true;
  for (const m of recentMessages || []) {
    if (URL_RE.test(String((m && m.content) || ''))) return true;
  }
  if (opts && opts.webFetchActive) return true;
  return false;
}

/** 不相关时只给一个很小的目录：id + 网址 + 字数，不注入正文。 */
export function formatFetchIndex(scratch, cap) {
  if (!Array.isArray(scratch) || !scratch.length || !(cap > 0)) return '';
  let head = '\n\n## 最近抓取（只列目录，正文未注入；需要时用 read_fetch(id, offset) 取）';
  if (head.length > cap) head = '\n\n## 最近抓取';
  if (head.length > cap) return '';
  const lines = [head];
  let used = head.length;
  for (let i = scratch.length - 1; i >= 0; i--) {
    const e = scratch[i];
    const line = '\n- [' + e.id + '] ' + (e.final_url || e.url) + fetchCharsLabel(e);
    if (used + line.length > cap) break;
    lines.push(line);
    used += line.length;
  }
  return lines.join('');
}

/** 相关时注入全文块（受 cap 限制，超出提示用 read_fetch 分页继续）。 */
export function formatFetchFullBlock(scratch, cap) {
  if (!Array.isArray(scratch) || !scratch.length || !(cap > 0)) return '';
  const lines = ['\n\n## 最近抓取（session 暂存；未展示部分用 read_fetch 分页）'];
  let used = lines[0].length;
  for (let i = scratch.length - 1; i >= 0; i--) {
    const e = scratch[i];
    const text = String(e.text || '');
    const head = '\n### [' + e.id + '] ' + (e.final_url || e.url) + fetchCharsLabel(e) + '\n';
    if (used + head.length >= cap) break;
    const remain = cap - used - head.length;
    const body = text.length > remain
      ? (text.slice(0, Math.max(0, remain - 24)) + '\n…[用 read_fetch 继续]')
      : text;
    lines.push(head + body);
    used += head.length + body.length;
    if (used >= cap) break;
  }
  return lines.join('');
}

/** 每轮回答后调用：本轮用过就清零空闲计数，否则 +1，超过 TTL 轮清掉。 */
export function ageFetchScratch(list, active) {
  if (!Array.isArray(list)) return [];
  const out = [];
  for (const e of list) {
    const idle = active ? 0 : Math.max(0, Number(e && e.idleTurns) || 0) + 1;
    if (idle <= FETCH_TTL_TURNS) out.push({ ...e, idleTurns: idle });
  }
  return out;
}
