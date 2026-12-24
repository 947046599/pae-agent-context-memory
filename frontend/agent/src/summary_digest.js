import { splitAgentTurns } from './agent_history.js';
import { normalizeSummary } from './conversation_summary.js';

export const SUMMARY_BATCH_CHARS = 24000;

const USER_MAX = 320;
const ANSWER_MAX = 520;
const TOOL_DIGEST_CAP = 360;
const TOOL_ARGS_MAX = 80;
const SKILL_EXCERPT_MAX = 160;
const MAX_TOOLS_PER_TURN = 4;
const TURN_DIGEST_CAP = 3000;
const SKIP_KEYS = new Set(['note', '_guard', 'providerData', 'rawContent', 'type', 'status', 'ok']);

function text(value) {
  return value == null ? '' : String(value);
}

function compactText(value, max) {
  const s = text(value).replace(/\s+/g, ' ').trim();
  if (!s) return '';
  const limit = Math.max(0, Math.floor(Number(max) || 0));
  if (!limit || s.length <= limit) return s;
  return s.slice(0, Math.max(0, limit - 1)) + '…';
}

function messageText(item) {
  if (!item || typeof item !== 'object') return '';
  if (typeof item.content === 'string') return item.content;
  if (!Array.isArray(item.content)) return '';
  let out = '';
  for (const part of item.content) {
    if (!part || typeof part !== 'object') continue;
    if ((part.type === 'output_text' || part.type === 'input_text' || part.type === 'text') && typeof part.text === 'string') {
      out += part.text;
    }
  }
  return out;
}

function toolOutputText(output) {
  if (typeof output === 'string') return output;
  if (!output || typeof output !== 'object') return text(output);
  if (typeof output.text === 'string') return output.text;
  if (Array.isArray(output.content)) {
    const joined = output.content.map((part) => (part && typeof part.text === 'string' ? part.text : '')).join('');
    if (joined) return joined;
  }
  try { return JSON.stringify(output); } catch (e) { return ''; }
}

function scalarText(value, max) {
  if (value == null) return '';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : '';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'string') return compactText(value, max || 80);
  return '';
}

function formatArgs(args) {
  if (args == null || args === '') return '';
  let value = args;
  if (typeof value === 'string') {
    const raw = value.trim();
    if (!raw || raw === '{}') return '';
    try { value = JSON.parse(raw); } catch (e) { return compactText(raw, TOOL_ARGS_MAX); }
  }
  if (!value || typeof value !== 'object' || Array.isArray(value)) return compactText(JSON.stringify(value), TOOL_ARGS_MAX);
  const parts = [];
  for (const key of Object.keys(value)) {
    if (parts.length >= 4) break;
    const scalar = scalarText(value[key], 60);
    if (scalar) parts.push(key + '=' + scalar);
  }
  return compactText(parts.join(', '), TOOL_ARGS_MAX);
}

function appendPair(parts, key, value) {
  if (parts.join(', ').length > TOOL_DIGEST_CAP - 60) return;
  if (!key) return;
  parts.push(key + '=' + value);
}

function collectPairs(value, prefix, depth, parts, state) {
  if (state.stop) return;
  if (value == null) return;
  if (typeof value !== 'object') {
    const formatted = scalarText(value, 80);
    if (formatted) appendPair(parts, prefix, formatted);
    return;
  }
  if (Array.isArray(value)) {
    if (prefix) {
      if (parts.join(', ').length > TOOL_DIGEST_CAP - 30) { state.stop = true; return; }
      parts.push(prefix + '[' + value.length + ']');
    }
    if (depth >= 3) return;
    const shown = Math.min(3, value.length);
    for (let i = 0; i < shown; i++) {
      if (parts.join(', ').length > TOOL_DIGEST_CAP - 40) { state.stop = true; break; }
      const childPrefix = (prefix || 'item') + '[' + i + ']';
      if (value[i] && typeof value[i] === 'object') collectPairs(value[i], childPrefix, depth + 1, parts, state);
      else {
        const formatted = scalarText(value[i], 80);
        if (formatted) appendPair(parts, childPrefix, formatted);
      }
    }
    if (value.length > shown) parts.push((prefix || 'item') + '…+' + (value.length - shown));
    return;
  }
  if (depth > 3) return;
  const keys = Object.keys(value).filter((k) => !SKIP_KEYS.has(k));
  for (const key of keys) {
    const child = value[key];
    if (child == null || typeof child === 'object') continue;
    const formatted = scalarText(child, 80);
    if (formatted) appendPair(parts, prefix ? prefix + '.' + key : key, formatted);
  }
  if (depth >= 3) return;
  for (const key of keys) {
    const child = value[key];
    if (child == null || typeof child !== 'object') continue;
    collectPairs(child, prefix ? prefix + '.' + key : key, depth + 1, parts, state);
    if (state.stop) break;
  }
}

function summarizeToolOutput(output) {
  const raw = text(toolOutputText(output));
  if (!raw.trim()) return '空结果';
  let parsed;
  try { parsed = JSON.parse(raw); } catch (e) { return compactText(raw, TOOL_DIGEST_CAP); }
  if (!parsed || typeof parsed !== 'object') return compactText(raw, TOOL_DIGEST_CAP);
  const parts = [];
  collectPairs(parsed, '', 0, parts, { stop: false });
  let out = parts.join(', ');
  if (parsed._guard && parsed._guard.truncated) out += '（原结果已截断）';
  return compactText(out || raw, TOOL_DIGEST_CAP);
}

function skillToolSummary(name, output) {
  if (name !== 'activate_skill' && name !== 'read_skill_file') return null;
  let data;
  try { data = JSON.parse(text(toolOutputText(output))); } catch (e) { return null; }
  if (!data || typeof data !== 'object') return null;
  const excerpt = compactText(data.body, SKILL_EXCERPT_MAX);
  if (name === 'activate_skill') {
    const parts = [];
    if (data.id) parts.push('技能 ' + compactText(data.id, 60));
    if (Array.isArray(data.tools) && data.tools.length) parts.push('tools=' + data.tools.slice(0, 6).join(','));
    if (data.status) parts.push('status=' + compactText(data.status, 30));
    if (excerpt) parts.push('规则摘录："' + excerpt + '"');
    return parts.join(' · ') || '技能激活';
  }
  const target = [data.id, data.path].filter(Boolean).map((v) => compactText(v, 80)).join('/') || '参考文件';
  return '技能文件 ' + target + (excerpt ? ' · 摘录："' + excerpt + '"' : '');
}

function numericSentences(value, maxCount) {
  const sentences = text(value).split(/[。！？!?；;\n]+/);
  const out = [];
  const seen = new Set();
  for (const raw of sentences) {
    const s = compactText(raw, 140);
    if (!s || seen.has(s)) continue;
    if (!/\d/.test(s) && !/(μs|ms|us|GiB|GB|%|卡|耗时|并发|token)/i.test(s)) continue;
    seen.add(s);
    out.push(s);
    if (out.length >= maxCount) break;
  }
  return out;
}

function answerDigest(value) {
  const full = text(value);
  const base = compactText(full, ANSWER_MAX);
  if (full.length <= ANSWER_MAX) return base;
  const extra = numericSentences(full, 2).filter((s) => !base.includes(s));
  return extra.length ? base + ' 关键数字：' + extra.join('；') : base;
}

function turnDigest(group, index) {
  const users = [];
  let answer = '';
  const calls = new Map();
  const results = [];
  for (const item of group || []) {
    if (!item || typeof item !== 'object') continue;
    if (item.role === 'user') {
      const value = compactText(messageText(item), USER_MAX);
      if (value) users.push(value);
    } else if (item.role === 'assistant') {
      const value = messageText(item);
      if (value.trim()) answer = value;
    } else if (item.type === 'function_call') {
      if (item.callId) calls.set(item.callId, { name: item.name, args: item.arguments });
    } else if (item.type === 'function_call_result') {
      const call = calls.get(item.callId) || {};
      results.push({
        name: item.name || call.name || 'tool',
        args: call.args,
        output: item.output,
      });
    }
  }
  if (!users.length && !answer && !results.length) return '';
  const lines = ['[第' + index + '轮]'];
  if (users.length) lines.push('用户：' + compactText(users.join('；'), USER_MAX));
  if (answer) lines.push('助手：' + answerDigest(answer));
  if (results.length) {
    lines.push('工具证据：');
    let chosen = results;
    if (results.length > MAX_TOOLS_PER_TURN) {
      chosen = results.slice(0, MAX_TOOLS_PER_TURN - 1).concat(results[results.length - 1]);
    }
    for (const result of chosen) {
      const args = formatArgs(result.args);
      const detail = skillToolSummary(result.name, result.output) || summarizeToolOutput(result.output);
      const line = '- ' + result.name + (args ? '(' + args + ')' : '') + ' => ' + detail;
      lines.push(compactText(line, 500));
    }
    if (results.length > MAX_TOOLS_PER_TURN) {
      lines.push('- …另有 ' + (results.length - MAX_TOOLS_PER_TURN) + ' 个工具结果未展开');
    }
  }
  return lines.join('\n').slice(0, TURN_DIGEST_CAP);
}

/** 从 SDK 条目按轮生成结构化提要，保留对话、工具关键数字与技能摘录。 */
export function digestTurns(items) {
  const groups = splitAgentTurns(items);
  const out = [];
  for (let i = 0; i < groups.length; i++) {
    const digest = turnDigest(groups[i], i + 1);
    if (digest) out.push(digest);
  }
  return out;
}

/** 按整轮切批，单批默认不超过 2.4 万字符；不截掉较早批次。 */
export function batchDigests(digests, maxChars) {
  const list = Array.isArray(digests) ? digests.map((d) => text(d)).filter((d) => d.trim()) : [];
  if (!list.length) return [];
  const limit = Number.isFinite(+maxChars) && +maxChars > 0 ? Math.floor(+maxChars) : SUMMARY_BATCH_CHARS;
  const batches = [];
  let current = '';
  for (const digest of list) {
    if (!current) { current = digest; continue; }
    if (current.length + 1 + digest.length <= limit) current += '\n' + digest;
    else {
      batches.push(current);
      current = digest;
    }
  }
  if (current) batches.push(current);
  return batches;
}

function mergeList(previous, added, max) {
  const out = [];
  const seen = new Set();
  for (const value of [...(Array.isArray(previous) ? previous : []), ...(Array.isArray(added) ? added : [])]) {
    const s = compactText(value, 200);
    if (!s || seen.has(s)) continue;
    seen.add(s);
    out.push(s);
    if (out.length >= max) break;
  }
  return out;
}

/** 不依赖模型的保底摘要：用提要里的原句/原数字合并成同一结构。 */
export function extractiveSummary(previous, digests, now) {
  const prev = normalizeSummary(previous) || {};
  const targets = Array.isArray(digests) ? digests : [];
  const users = [];
  const answers = [];
  const toolLines = [];
  const skillLines = [];
  for (const digest of targets) {
    const lines = text(digest).split(/\r?\n/);
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (line.startsWith('用户：')) users.push(line.slice(3).trim());
      else if (line.startsWith('助手：')) answers.push(line.slice(3).trim());
      else if (line.startsWith('- activate_skill') || line.startsWith('- read_skill_file')) skillLines.push(line.slice(2).trim());
      else if (line.startsWith('- ') && line.includes('=>')) toolLines.push(line.slice(2).trim());
    }
  }

  const conclusionAdds = [];
  for (const answer of answers) {
    const found = numericSentences(answer, 4);
    conclusionAdds.push(...found);
  }
  if (!conclusionAdds.length && answers.length) {
    conclusionAdds.push(compactText(answers[answers.length - 1], 160));
  }

  const keyDataAdds = toolLines.filter((line) => /\d/.test(line));
  const contextAdds = skillLines.map((line) => compactText(line, 200));
  for (const question of [users[0], users[users.length - 1]]) {
    if (!question) continue;
    const entry = '问题：' + compactText(question, 150);
    if (!contextAdds.includes(entry)) contextAdds.push(entry);
  }

  const topic = prev.topic || compactText(users[0] || '', 80);
  const conclusions = mergeList(prev.conclusions, conclusionAdds, 8);
  const keyData = mergeList(prev.keyData, keyDataAdds, 8);
  const context = mergeList(prev.context, contextAdds, 6);
  const openQuestions = Array.isArray(prev.openQuestions) ? prev.openQuestions.slice(0, 6) : [];
  const summary = normalizeSummary({
    topic,
    conclusions,
    keyData,
    context,
    openQuestions,
    mode: 'extractive',
    covered: 0,
    updatedAt: Number.isFinite(+now) ? +now : Date.now(),
  });
  return summary;
}
