const TOPIC_MAX = 120;
const ITEM_MAX = 200;
const LIST_MAX = 6;
const TRANSCRIPT_MAX_CHARS = 10000;

function text(value) {
  return value == null ? '' : String(value);
}

function textList(value) {
  if (!Array.isArray(value)) return [];
  const out = [];
  for (const item of value) {
    const s = text(item).replace(/\s+/g, ' ').trim();
    if (!s) continue;
    out.push(s.slice(0, ITEM_MAX));
    if (out.length >= LIST_MAX) break;
  }
  return out;
}

export function normalizeSummary(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const topic = text(raw.topic).replace(/\s+/g, ' ').trim().slice(0, TOPIC_MAX);
  const conclusions = textList(raw.conclusions);
  const context = textList(raw.context);
  const openQuestions = textList(raw.openQuestions);
  if (!topic && !conclusions.length && !context.length && !openQuestions.length) return null;
  const covered = Number.isFinite(+raw.covered) ? Math.max(0, Math.floor(+raw.covered)) : 0;
  const updatedAt = Number.isFinite(+raw.updatedAt) ? +raw.updatedAt : Date.now();
  return { topic, conclusions, context, openQuestions, covered, updatedAt };
}

export function parseSummaryText(raw) {
  const s = text(raw);
  if (!s.trim()) return null;
  const start = s.indexOf('{');
  const end = s.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  let parsed;
  try {
    parsed = JSON.parse(s.slice(start, end + 1));
  } catch (e) {
    return null;
  }
  return normalizeSummary(parsed);
}

function transcriptOf(history) {
  const lines = [];
  let used = 0;
  for (let i = history.length - 1; i >= 0; i--) {
    const m = history[i];
    if (!m) continue;
    const who = m.role === 'user' ? '用户' : (m.role === 'assistant' ? '助手' : '');
    if (!who) continue;
    const line = who + '：' + text(m.content);
    if (used + line.length > TRANSCRIPT_MAX_CHARS) break;
    lines.push(line);
    used += line.length + 1;
  }
  lines.reverse();
  if (!lines.length) return '（无）';
  return lines.join('\n');
}

export function buildSummaryPrompt(prevSummary, history) {
  const system = [
    '你是对话摘要器。把给定的分析助手对话压缩成可长期保留的结构化摘要，供后续继续对话时参考。',
    '只输出一个 JSON 对象，不要输出任何解释或 Markdown 代码块。字段固定为：',
    '{"topic":"一句话主题（不超过60字）","conclusions":["已确认的结论，尽量带具体数字"],"context":["涉及的模型、数据组、卡、参数等背景"],"openQuestions":["用户还没解决的问题"]}',
    '要求：只写原文出现过的事实，不编造；数字必须来自原文；每条不超过80字；每类最多6条；没有就给空数组。',
  ].join('\n');
  const parts = [];
  if (prevSummary && typeof prevSummary === 'object') {
    parts.push('已有摘要（请在此基础上合并更新，保留仍然成立的结论）：\n' + JSON.stringify({
      topic: text(prevSummary.topic),
      conclusions: prevSummary.conclusions || [],
      context: prevSummary.context || [],
      openQuestions: prevSummary.openQuestions || [],
    }));
  }
  parts.push('对话原文（最近优先保留，过长的较早部分已截去）：\n' + transcriptOf(Array.isArray(history) ? history : []));
  return { messages: [{ role: 'system', content: system }, { role: 'user', content: parts.join('\n\n') }] };
}

export function adjustSummaryCovered(summary, dropped) {
  if (!summary) return null;
  const cut = Math.max(0, Math.floor(+dropped || 0));
  return { ...summary, covered: Math.max(0, (+summary.covered || 0) - cut) };
}
