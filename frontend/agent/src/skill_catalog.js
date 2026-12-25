/**
 * 合并 Skill 目录条目与运行时对象：目录里的 tools / name / description 等静态元数据是权威来源，运行时只补 body 等。
 * 避免「目录还没加载完就先恢复 Skill 正文」时把 tools 丢成空数组，并把空列表当成缓存固化了。
 */
export function mergeSkillEntry(entry, active) {
  if (!entry && !active) return null;
  if (!entry) return { ...(active || {}) };
  if (!active) return { ...entry };
  const merged = { ...entry, ...(active || {}) };
  if ((!Array.isArray(merged.tools) || !merged.tools.length) && Array.isArray(entry.tools)) {
    merged.tools = entry.tools.slice();
  }
  return merged;
}

/** 目录加载完成后回填所有已激活 Skill 与缓存：补上 tools 等目录字段，保留已加载的正文。 */
export function refillActiveSkills(catalog, activeSkills, skillCache) {
  const entries = new Map();
  for (const item of Array.isArray(catalog) ? catalog : []) {
    if (item && item.id) entries.set(item.id, item);
  }
  for (const id of Object.keys(activeSkills || {})) {
    const entry = entries.get(id);
    if (!entry) continue;
    const cached = skillCache && skillCache[id] ? skillCache[id] : null;
    const merged = mergeSkillEntry(entry, { ...(cached || {}), ...(activeSkills[id] || {}), id });
    if (!merged) continue;
    activeSkills[id] = merged;
    if (skillCache) skillCache[id] = { ...merged };
  }
}
