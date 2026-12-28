const TOPIC_MAX = 120;
const ITEM_MAX = 200;
const CONCLUSION_MAX = 8;
const KEY_DATA_MAX = 8;
const CONTEXT_MAX = 6;
const OPEN_MAX = 6;
const TRANSCRIPT_MAX_CHARS = 24000;

function text(value) {
  return value == null ? '' : String(value);
}

function textList(value, max) {
  if (!Array.isArray(value)) return [];
  const out = [];
  for (const item of value) {
    const s = text(item).replace(/\s+/g, ' ').trim();
    if (!s) continue;
    out.push(s.slice(0, ITEM_MAX));
    if (out.length >= max) break;
  }
  return out;
}

export function normalizeSummary(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const topic = text(raw.topic).replace(/\s+/g, ' ').trim().slice(0, TOPIC_MAX);
  const conclusions = textList(raw.conclusions, CONCLUSION_MAX);
  const keyData = textList(raw.keyData, KEY_DATA_MAX);
  const context = textList(raw.context, CONTEXT_MAX);
  const openQuestions = textList(raw.openQuestions, OPEN_MAX);
  if (!topic && !conclusions.length && !keyData.length && !context.length && !openQuestions.length) return null;
  const covered = Number.isFinite(+raw.covered) ? Math.max(0, Math.floor(+raw.covered)) : 0;
  const updatedAt = Number.isFinite(+raw.updatedAt) ? +raw.updatedAt : Date.now();
  const mode = raw.mode === 'extractive' ? 'extractive' : 'llm';
  return { topic, conclusions, keyData, context, openQuestions, mode, covered, updatedAt };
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

export function buildSummaryPrompt(prevSummary, source) {
  const system = [
    '你是对话摘要器。把给定的分析助手结构化提要压缩成可长期保留的结构化摘要，供后续继续对话时参考。',
    '只输出一个 JSON 对象，不要输出任何解释或 Markdown 代码块。字段固定为：',
    '{"topic":"一句话主题（不超过60字）","conclusions":["已确认的结论，带具体数字"],"keyData":["工具或表格里的关键指标、数值、范围、来源；数字照抄"],"context":["涉及的模型、数据组、卡、参数、技能与参考文件等背景"],"openQuestions":["用户还没解决的问题"]}',
    '要求：只写提要里出现过的事实，不编造；数字、单位、范围必须原样照抄，不计算、不四舍五入；每条尽量不超过120字；conclusions 和 keyData 最多8条，context/openQuestions 最多6条；没有就给空数组。',
  ].join('\n');
  const parts = [];
  if (prevSummary && typeof prevSummary === 'object') {
    parts.push('已有摘要（请在此基础上合并更新，保留仍然成立的结论）：\n' + JSON.stringify({
      topic: text(prevSummary.topic),
      conclusions: prevSummary.conclusions || [],
      keyData: prevSummary.keyData || [],
      context: prevSummary.context || [],
      openQuestions: prevSummary.openQuestions || [],
    }));
  }
  if (Array.isArray(source)) {
    parts.push('对话原文（旧格式兼容）：\n' + transcriptOf(source));
  } else {
    parts.push('结构化摘要提要（每轮含用户、回答与工具证据；数字均为原值）：\n' + (text(source).trim() || '（无）'));
  }
  return { messages: [{ role: 'system', content: system }, { role: 'user', content: parts.join('\n\n') }] };
}

export function adjustSummaryCovered(summary, dropped) {
  if (!summary) return null;
  const cut = Math.max(0, Math.floor(+dropped || 0));
  return { ...summary, covered: Math.max(0, (+summary.covered || 0) - cut) };
}

const SUMMARY_ISSUE_LABELS = {
  timeout: '请求超时',
  rate_limit: '请求限流',
  server: '网关错误',
  auth: '鉴权失败',
  invalid: '请求无效',
  parse: '返回格式异常',
  network: '网络连接失败',
  unavailable: '摘要服务不可用',
  unknown: '未知错误',
};

export function summaryIssueLabel(kind) {
  const key = String(kind == null ? '' : kind).trim();
  return SUMMARY_ISSUE_LABELS[key] || SUMMARY_ISSUE_LABELS.unknown;
}

/** 圆环提示里的摘要状态：模型/本地保底、覆盖条数，异常时追加上次失败原因。 */
export function summaryStatusLines(summary, issue) {
  const lines = [];
  if (summary && typeof summary === 'object') {
    const mode = summary.mode === 'extractive' ? '本地保底' : '模型摘要';
    const covered = Math.max(0, Math.floor(Number(summary.covered) || 0));
    const updated = Number(summary.updatedAt);
    let time = '';
    if (Number.isFinite(updated) && updated > 0) {
      const d = new Date(updated);
      time = ' · ' + String(d.getHours()).padStart(2, '0') + ':' + String(d.getMinutes()).padStart(2, '0');
    }
    lines.push('摘要：' + mode + ' · 覆盖 ' + covered + ' 条' + time);
  } else {
    lines.push('摘要：未生成（到触发线自动压缩）');
  }
  if (issue && typeof issue === 'object' && issue.kind) {
    lines.push('上次摘要异常：' + summaryIssueLabel(issue.kind) + '（已回退本地保底）');
  }
  return lines;
}
