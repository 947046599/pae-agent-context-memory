import { historyFromItems } from './agent_history.js';

/** 只统计到发起摘要时的尾条目，避免请求期间的新轮次被旧摘要误标为已覆盖。 */
export function historyCountThroughTail(items, tailItem) {
  if (!Array.isArray(items) || !tailItem) return null;
  const end = items.lastIndexOf(tailItem);
  if (end < 0) return null;
  return historyFromItems(items.slice(0, end + 1)).length;
}

/** 同一对话串行摘要；运行期间重复触发只补跑一次，失败在后台吞掉而不影响聊天。 */
export function createSummaryScheduler(runSummary) {
  const jobs = new Map();
  const queued = new Set();
  const runner = typeof runSummary === 'function' ? runSummary : () => false;

  function schedule(convId) {
    const id = String(convId || '').trim();
    if (!id) return Promise.resolve(false);
    const running = jobs.get(id);
    if (running) {
      queued.add(id);
      return running;
    }
    let started;
    try {
      started = Promise.resolve(runner(id));
    } catch (e) {
      started = Promise.resolve(false);
    }
    const job = started
      .catch(() => false)
      .then((result) => {
        jobs.delete(id);
        if (queued.delete(id)) schedule(id);
        return result;
      });
    jobs.set(id, job);
    return job;
  }

  return {
    schedule,
    wait(convId) {
      return jobs.get(String(convId || '').trim()) || Promise.resolve(false);
    },
    isRunning(convId) {
      return jobs.has(String(convId || '').trim());
    },
  };
}
