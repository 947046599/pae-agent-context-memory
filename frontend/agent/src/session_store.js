export const SESSION_VERSION = 1;
const KEY_PREFIX = 'paeAgent:';

export function sessionKey(sid) {
  return KEY_PREFIX + String(sid || '');
}

function text(value) {
  return value == null ? '' : String(value);
}

// 只保留 user / assistant 两种角色，content 一律转成字符串，避免旧数据或异常结构进入提示。
function repairHistory(list) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((m) => m && (m.role === 'user' || m.role === 'assistant'))
    .map((m) => ({ role: m.role, content: text(m.content) }))
    .filter((m) => m.content.trim());
}

function repairSkills(list) {
  if (!Array.isArray(list)) return [];
  return list.map((id) => text(id).trim()).filter(Boolean);
}

function repairFetch(list) {
  if (!Array.isArray(list)) return [];
  return list
    .filter((e) => e && typeof e === 'object' && text(e.text))
    .map((e, i) => {
      const out = {
        id: Number.isFinite(+e.id) ? +e.id : i + 1,
        url: text(e.url),
        final_url: text(e.final_url) || text(e.url),
        text: text(e.text),
      };
      if (Number.isFinite(+e.idleTurns)) out.idleTurns = Math.max(0, Math.floor(+e.idleTurns));
      const storedChars = out.text.length;
      const declaredTotal = Number.isFinite(+e.totalChars) && +e.totalChars > 0
        ? Math.max(storedChars, Math.floor(+e.totalChars))
        : storedChars;
      if (e.truncated === true || declaredTotal > storedChars) {
        out.totalChars = declaredTotal;
        out.truncated = true;
      }
      return out;
    });
}

export function loadSession(storage, sid) {
  if (!storage) return null;
  let raw;
  try {
    raw = storage.getItem(sessionKey(sid));
  } catch (e) {
    return null;
  }
  if (!raw) return null;
  let data;
  try {
    data = JSON.parse(raw);
  } catch (e) {
    return null;
  }
  if (!data || data.v !== SESSION_VERSION) return null;
  return {
    v: SESSION_VERSION,
    history: repairHistory(data.history),
    skills: repairSkills(data.skills),
    fetch: repairFetch(data.fetch),
  };
}

export function saveSession(storage, sid, state) {
  if (!storage) return false;
  const payload = {
    v: SESSION_VERSION,
    history: repairHistory(state && state.history),
    skills: repairSkills(state && state.skills),
    fetch: repairFetch(state && state.fetch),
  };
  try {
    storage.setItem(sessionKey(sid), JSON.stringify(payload));
    return true;
  } catch (e) {
    // 存储配额不足或被禁用：放弃持久化，本轮对话仍可继续。
    return false;
  }
}

export function sanitizeState(state) {
  return {
    history: repairHistory(state && state.history),
    skills: repairSkills(state && state.skills),
    fetch: repairFetch(state && state.fetch),
  };
}

export function clearSession(storage, sid) {
  if (!storage) return false;
  try {
    storage.removeItem(sessionKey(sid));
    return true;
  } catch (e) {
    return false;
  }
}
