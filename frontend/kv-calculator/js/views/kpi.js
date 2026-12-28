/* kpi.js — §B 计算器结果:KPI tiles。
   四个主结论全部来自引擎预估(服务化日志只预填表单参数,不参与计算口径):
   KV Cache Memory / KV Cache Size / Per Token Size / Max Concurrency。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const F = KVC.format;
  const { dget, numOrNull: num } = KVC.util;

  /** tileHtml(label, rows):rows = [{value, tag, tagCls, hero, mid}](首行主值,其余 sub 行)。 */
  function tileHtml(label, rows) {
    const body = rows.map((r, i) =>
      `<div class="kpi-row${i > 0 ? " sub" : ""}">` +
      `<span class="kpi-value${r.hero ? " hero" : (r.mid ? " mid" : "")}">${F.escapeHtml(r.value)}</span>` +
      (r.tag ? `<span class="kpi-tag ${r.tagCls || ""}">${F.escapeHtml(r.tag)}</span>` : "") +
      `</div>`).join("");
    return `<div class="kpi">
      <span class="kpi-label">${F.escapeHtml(label)}</span>
      ${body}
    </div>`;
  }

  function render(kv) {
    // 权重清单加载中:所有结果显示为 0
    if (KVC.app && KVC.app.state && KVC.app.state.zeroMode) {
      document.getElementById("kpi-tiles").innerHTML = [
        tileHtml("KV Cache Size", [{ value: "0", mid: true }]),
        tileHtml("Per Token Size", [{ value: "0 B" }]),
        tileHtml("Max Concurrency", [{ value: "0" }]),
      ].join("");
      return;
    }
    const c = kv.combinations[0];
    const tiles = [];

    // KV Cache Memory 已上移到 hero 卡(Estimated KV Cache Memory),KPI 只剩三项
    // KV Cache Size:池 token 数(vLLM 的"满长度请求等效 token"口径)
    tiles.push(tileHtml("KV Cache Size",
      [{ value: F.fmtTokens(c.kv_cache_size), mid: true }]));

    const bpt = kv.kv_bytes_per_token;
    tiles.push(tileHtml("Per Token Size", [{ value: F.fmtBytes(bpt) }]));

    // Max Concurrency:命中率 0%(无前缀共享)的最大并发,且不超过 max_num_seqs
    const ec = dget(c, "effective_concurrency", null);
    const dp = Math.max(1, Math.trunc(c.dp || 1));
    const sw0 = (ec && ec.sweep && ec.sweep.length) ? ec.sweep[0] : null;
    const noPrefixConc = sw0
      ? sw0.effective_concurrency
      : Math.floor(c.max_concurrency_vllm || 0) * dp;
    // ec.max_num_seqs 在 evaluate 里已按 DP 扩成总槽位；DP=1 时与原值相同。
    const mns = (ec && ec.max_num_seqs != null)
      ? num(ec.max_num_seqs) : num(kv.max_num_seqs);
    const conc = (mns !== null && noPrefixConc > mns) ? mns : noPrefixConc;
    tiles.push(tileHtml("Max Concurrency", [{ value: String(conc) }]));

    document.getElementById("kpi-tiles").innerHTML = tiles.join("");
  }

  function renderError() {
    const names = ["KV Cache Size", "Per Token Size", "Max Concurrency"];
    const tiles = names.map((n) =>
      `<div class="kpi muted"><span class="kpi-label">${n}</span><span class="kpi-value">—</span></div>`);
    document.getElementById("kpi-tiles").innerHTML = tiles.join("");
  }

  KVC.kpi = { render, renderError };
})(globalThis);
