// 归档预算：对话主体与归档共用总预算，超限只淘汰最旧轮次并保留最新归档。
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  ARCHIVE_BUDGET_RATIO, archiveBudgetChars, archiveRowChars, planArchiveWrite,
} from '../../frontend/agent/src/archive_budget.js';

function turn(id, size) {
  return [
    { role: 'user', content: id + '-question-' + 'u'.repeat(size) },
    { role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: id + '-answer-' + 'a'.repeat(size) }] },
  ];
}

assert.equal(ARCHIVE_BUDGET_RATIO, 0.25, '归档默认最多使用总预算的 25%');
assert.equal(archiveBudgetChars(1000), 250);
assert.equal(archiveBudgetChars(0), 0);

const oldRow = { id: 'old', updatedAt: 10, items: [...turn('old-1', 45), ...turn('old-2', 45)] };
const recentRow = { id: 'recent', updatedAt: 20, items: turn('recent-1', 45) };
const incoming = turn('new-1', 45);
assert.ok(archiveRowChars(oldRow) > 0);

// 总量接近上限时，先淘汰最旧的归档，再保留更新的对话归档。
{
  const totalBudgetChars = 4000;
  const plan = planArchiveWrite({
    totalBudgetChars,
    conversationChars: 3300,
    convId: 'incoming',
    items: incoming,
    archives: [oldRow, recentRow],
    now: 100,
  });
  assert.ok(plan.archiveChars <= archiveBudgetChars(totalBudgetChars), '归档不超过独立份额');
  assert.ok(plan.totalChars <= totalBudgetChars, '对话与归档不超过总预算');
  assert.ok(plan.evictedTurns > 0, '超限时淘汰旧归档轮次');
  const remaining = JSON.stringify(plan.rows);
  assert.ok(!remaining.includes('old-1-question'), '最旧轮次最先淘汰');
  assert.ok(remaining.includes('new-1-question'), '较新的本次归档被保留');
  assert.equal(plan.archiveChars, plan.rows.reduce((sum, row) => sum + archiveRowChars(row), 0));
}

// 单个新轮次本身超过归档份额时，不放进去，也不影响活跃对话预算。
{
  const plan = planArchiveWrite({
    totalBudgetChars: 400,
    conversationChars: 350,
    convId: 'incoming',
    items: turn('oversized', 120),
    archives: [],
    now: 100,
  });
  assert.equal(plan.rows.length, 0, '放不下的新轮次不写入归档');
  assert.equal(plan.droppedTurns, 1);
  assert.equal(plan.droppedItems, 2);
  assert.equal(plan.archiveChars, 0);
  assert.equal(plan.totalChars, 350);
}

// 对话主体自己已经超过总预算时，清空归档但仍返回真实总量，交给上层提示。
{
  const plan = planArchiveWrite({
    totalBudgetChars: 300,
    conversationChars: 360,
    convId: 'incoming',
    items: incoming,
    archives: [oldRow],
    now: 100,
  });
  assert.equal(plan.rows.length, 0);
  assert.equal(plan.archiveChars, 0);
  assert.equal(plan.totalChars, 360);
  assert.ok(plan.droppedTurns >= 1);
}

// 主流程接线：对话总预算计入归档，所有裁剪走原子提交，不再单独吞掉归档异常。
const main = fs.readFileSync(new URL('../../frontend/agent/src/main.js', import.meta.url), 'utf8');
assert.ok(main.includes('chars = conversationChars + archiveChars'), '总预算同时统计对话与归档');
assert.ok(main.includes('await storeRepo.commitTrimmed({'), '裁剪通过仓库层原子提交');
assert.ok(main.includes('archiveFailed') && main.includes('当前对话原文仍保留'), '归档失败保留原对话并提示');
assert.ok(!main.includes('await archiveTrimmedItems('), '不再先裁剪对话再单独补写归档');

console.log('test/agent/archive_budget.js 通过');
