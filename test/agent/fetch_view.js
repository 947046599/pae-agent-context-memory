// 抓取暂存按需注入：相关性判断、只列目录的索引块、全文块、空闲过期。
import assert from 'node:assert/strict';
import {
  FETCH_TTL_TURNS, isFetchRelevant, formatFetchIndex, formatFetchFullBlock, ageFetchScratch,
} from '../../frontend/agent/src/fetch_view.js';

// 相关性判断
assert.equal(isFetchRelevant('帮我看看 https://example.com/doc 讲了什么'), true, '带网址');
assert.equal(isFetchRelevant('帮我总结一下那篇文档'), true, '提到文档');
assert.equal(isFetchRelevant('刚才抓的网页里怎么说的'), true, '提到网页');
assert.equal(isFetchRelevant('这个链接里的第 3 点是什么'), true, '提到链接');
assert.equal(isFetchRelevant('当前 chunk 最耗时的算子？'), false, '无关问题');
assert.equal(isFetchRelevant('帮我看看显存够不够'), false, '另一个无关问题');
assert.equal(isFetchRelevant('', []), false);
assert.equal(isFetchRelevant(null, null), false);
assert.equal(isFetchRelevant('那上面说的呢', [{ role: 'user', content: '看看 https://x.com/a' }]), true, '最近消息里有网址');
assert.equal(isFetchRelevant('那上面说的呢', [{ role: 'user', content: '当前 chunk 最耗时算子' }]), false, '最近消息无关');
assert.equal(isFetchRelevant('随便问一句', [], { webFetchActive: true }), true, 'web-fetch 激活也算相关');

const scratch = [
  { id: 1, url: 'https://a.com/1', final_url: 'https://a.com/1', text: '甲的正文内容', idleTurns: 0 },
  { id: 2, url: 'https://b.com/2', final_url: 'https://b.com/2', text: '乙的正文内容，比较长一点点', idleTurns: 0 },
];

// 目录：只有题目、id、网址、字数，没有正文
{
  const idx = formatFetchIndex(scratch, 800);
  assert.ok(idx.includes('最近抓取'), '有标题');
  assert.ok(idx.includes('[1]') && idx.includes('[2]'), '列出 id');
  assert.ok(idx.includes('https://a.com/1') && idx.includes('https://b.com/2'), '列出网址');
  assert.ok(idx.includes('甲的正文内容'.length + ' 字') || idx.includes('7 字'), '标出字数');
  assert.ok(!idx.includes('甲的正文内容'), '目录不含正文');
  assert.ok(idx.includes('read_fetch'), '提示怎么取正文');
  assert.equal(formatFetchIndex([], 800), '', '空暂存返回空串');
  assert.equal(formatFetchIndex(null, 800), '', 'null 安全');
  const tiny = formatFetchIndex(scratch, 60);
  assert.ok(tiny.length <= 60, '遵守字数上限');

  const preview = [{ id: 3, url: 'https://c.com', final_url: 'https://c.com', text: '预览正文', totalChars: 5000, truncated: true }];
  const previewIdx = formatFetchIndex(preview, 800);
  assert.ok(previewIdx.includes('5000 字'), '刷新后的抓取目录按原文字数展示');
  assert.ok(previewIdx.includes('仅存预览'), '标出当前只有预览');
}

// 全文块：含正文；超长时截断并提示用 read_fetch 继续
{
  const full = formatFetchFullBlock(scratch, 800);
  assert.ok(full.includes('甲的正文内容') && full.includes('乙的正文内容'), '全文里有正文');
  const capped = formatFetchFullBlock([{ id: 9, url: 'https://c.com', final_url: 'https://c.com', text: '很'.repeat(2000) }], 500);
  assert.ok(capped.length <= 500, '不超上限');
  assert.ok(capped.includes('read_fetch'), '截断时提示继续读');

  const previewFull = formatFetchFullBlock([{ id: 3, url: 'https://c.com', final_url: 'https://c.com', text: '预览正文', totalChars: 5000, truncated: true }], 800);
  assert.ok(previewFull.includes('5000 字'), '全文块头部显示原文字数');
  assert.ok(previewFull.includes('仅存预览'), '提示刷新后只有预览');
}

// 空闲过期：活跃时清零；连续 10 轮没用仍保留，第 11 轮清掉
{
  let list = [{ ...scratch[0], idleTurns: 3 }];
  list = ageFetchScratch(list, true);
  assert.equal(list[0].idleTurns, 0, '本轮用到就清零');
  for (let i = 0; i < FETCH_TTL_TURNS; i++) list = ageFetchScratch(list, false);
  assert.equal(list.length, 1, '连续 10 轮没用还在');
  assert.equal(list[0].idleTurns, FETCH_TTL_TURNS);
  list = ageFetchScratch(list, false);
  assert.equal(list.length, 0, '第 11 轮清掉');
  assert.deepEqual(ageFetchScratch(null, false), []);
}

console.log('test/agent/fetch_view.js 通过');
