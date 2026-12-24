function parseArgs(value) {
  if (!value) return {};
  if (typeof value === 'object' && !Array.isArray(value)) return value;
  if (typeof value !== 'string') return {};
  try {
    const parsed = JSON.parse(value);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
  } catch (e) {
    return {};
  }
}

function outputText(output) {
  if (typeof output === 'string') return output;
  if (!output || typeof output !== 'object') return '';
  if (typeof output.text === 'string') return output.text;
  if (Array.isArray(output.content)) {
    return output.content.map((part) => (part && typeof part.text === 'string' ? part.text : '')).join('');
  }
  return '';
}

function parseOutputData(output) {
  if (output && typeof output === 'object' && output.value && typeof output.value === 'object') {
    return output.value;
  }
  const raw = outputText(output);
  if (!raw.trim()) return null;
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : null;
  } catch (e) {
    return null;
  }
}

/**
 * 从当前会话历史推导仍然有效的技能 id：
 * 必须有 activate_skill 调用，并在同一 callId 上有非失败的结果；
 * 只有旧 conv.skills 或正文被裁掉时，不再视为激活。
 */
export function activeSkillIdsFromItems(items) {
  const calls = new Map();
  const ids = [];
  const seen = new Set();
  for (const item of Array.isArray(items) ? items : []) {
    if (!item || typeof item !== 'object') continue;
    if (item.type === 'function_call') {
      if (item.name !== 'activate_skill') continue;
      const args = parseArgs(item.arguments);
      const id = String((args.skill_id != null ? args.skill_id : args.id) || '').trim();
      if (item.callId) calls.set(item.callId, { name: item.name, id });
      continue;
    }
    if (item.type !== 'function_call_result') continue;
    const call = calls.get(item.callId);
    if (!call) continue;
    const name = item.name || call.name;
    if (call.name !== 'activate_skill') continue;
    if (name !== 'activate_skill') continue;
    const data = parseOutputData(item.output);
    if (!data || data.ok === false || data.error) continue;
    const explicitId = data.id || data.skill_id;
    if (data.ok !== true && !explicitId) continue;
    const id = String(explicitId || (call && call.id) || '').trim();
    if (!id || seen.has(id)) continue;
    seen.add(id);
    ids.push(id);
  }
  return ids;
}
