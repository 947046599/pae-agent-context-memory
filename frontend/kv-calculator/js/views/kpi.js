/* 结果卡片始终按 Prefill、Decode 顺序展示两种容量。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const F = KVC.format;

  function tileHtml(label, body, muted) {
    return `<div class="kpi${muted ? " muted" : ""}">` +
      `<span class="kpi-label">${F.escapeHtml(label)}</span>${body}</div>`;
  }

  function valueRow(value, mid = false) {
    return `<div class="kpi-row"><span class="kpi-value${mid ? " mid" : ""}">${F.escapeHtml(value)}</span></div>`;
  }

  function capacityRow(label, value) {
    const display = value === null ? "无有限上限" : String(value ?? "—");
    return `<div class="kpi-row kpi-capacity"><span>${label}:</span> ` +
      `<strong class="kpi-value">${F.escapeHtml(display)}</strong></div>`;
  }

  function renderTiles(size, perToken, prefill, decode, muted = false) {
    document.getElementById("kpi-tiles").innerHTML = [
      tileHtml("KV Cache Size", valueRow(size, true), muted),
      tileHtml("Per Token Size", valueRow(perToken), muted),
      tileHtml("Max Concurrency", capacityRow("Prefill", prefill) + capacityRow("Decode", decode), muted),
    ].join("");
  }

  function render(kv) {
    if (KVC.app?.state?.zeroMode) {
      renderTiles("0", "0 B", 0, 0);
      return;
    }
    const c = kv.combinations[0];
    const bpt = c.runtime_meta?.rank_page_bytes_per_token ?? kv.kv_bytes_per_token;
    const pd = c.runtime_meta?.feasibility?.feasible === false ? null : c.pd_concurrency;
    renderTiles(F.fmtTokens(c.kv_cache_size), F.fmtBytes(bpt),
      pd?.prefill?.total_concurrency, pd?.decode?.total_concurrency);
  }

  function renderError() {
    renderTiles("—", "—", "—", "—", true);
  }

  KVC.kpi = { render, renderError };
})(globalThis);
