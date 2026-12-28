/* host_memory.js — 单卡显存构成(移植 Eco-Sphere/infer-memory-visualizer 的显存台账)。
 *
 * 原工具口径:权重(safetensors header 求和)+ KV 需求(tokens×并发)+ peak activation + HCCL
 *   + NPU graph memory + CANN + Device OS。
 * 本页按 vLLM worker 的实际记账口径修正:
 *   权重      → 逐模块结构推导(vLLM-Ascend 并行类),不用通用 ÷TP;
 *   KV        → vLLM 块池(num_gpu_blocks × 每 block 字节),不用 tokens×并发需求;
 *   peak activation → 引擎实测校准值(原公式漏 attention workspace / draft);
 *   非 torch  → 引擎 non-torch(已含 CANN/HCCL/torch 非托管),HCCL 各项作参考明细;
 *   NPU graph → 按 npu_graph_count÷5×0.27 GB(实测 950DT 8 卡 ≈3.89 GiB);
 *   Device OS → 引擎 OS 预留(名义 HBM − 设备可见);
 * 并在末尾给出 prefix cache = 0 的最大并发推导(原工具没有并发预估)。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const F = KVC.format;
  const { dget, numOrNull: num, innerConfig: utilInnerConfig, isMoeConfig } = KVC.util;

  function activeInnerCfg() {
    const st = KVC.app && KVC.app.state;
    if (!st) return {};
    if (KVC.catalog && KVC.catalog.activeInnerConfig) return KVC.catalog.activeInnerConfig(st.currentModel, st);
    const raw = (st.currentModel && st.currentModel.model_config)
      || (st.currentVariant && st.currentVariant.config) || null;
    return raw ? utilInnerConfig(raw) : {};
  }

  /** Max Concurrency 之后的显存组成卡片:与 KPI 同在一个 4 列栅格里,幂等替换原有 .mem-kpi 卡片。
   *  item = [label, value, color, display?, sub?];后两项可覆盖默认的 GiB / 百分比。 */
  function renderMetrics(items, total) {
    const host = document.getElementById("kpi-tiles");
    if (!host) return;
    // 幂等清理：先移除上次 renderMetrics 追加的 .mem-kpi 卡片，避免单独调用 hostMemory.render 时重复累加
    if (typeof host.querySelectorAll === "function") {
      const prev = host.querySelectorAll(".mem-kpi");
      if (prev && prev.length) {
        prev.forEach((node) => {
          if (node && typeof node.remove === "function") node.remove();
          else if (node && node.parentNode) node.parentNode.removeChild(node);
        });
      }
    }
    const cards = items.map((it) => {
      const label = String(it[0]);
      const val = Number(it[1]) || 0;
      const color = it[2];
      const pct = total > 0 ? (val / total * 100).toFixed(1) : "0.0";
      const display = it[3] !== undefined ? String(it[3])
        : (total > 0 ? F.fmtNum(val, 3) + " GiB" : "0");
      const sub = it[4] !== undefined ? String(it[4]) : `${pct}% of total`;
      return `<div class="kpi mem-kpi" style="--accent:${F.escapeAttr(color)}">` +
        `<span class="kpi-label">${F.escapeHtml(label)}</span>` +
        `<div class="kpi-row"><span class="kpi-value mid">${F.escapeHtml(display)}</span></div>` +
        (sub ? `<div class="kpi-row sub"><span class="kpi-sub">${F.escapeHtml(sub)}</span></div>` : "") +
        `</div>`;
    }).join("");
    if (typeof host.insertAdjacentHTML === "function") host.insertAdjacentHTML("beforeend", cards);
    else host.innerHTML += cards;
  }

  /** 最大并发预估(步骤表)。直接消费引擎算出的 blocks_fit_per_rank / effective_concurrency，
   *  保证不出现与引擎/KPI 不一致或 OOM 时误显示 1 个的问题。zero=true 时置 0 占位。 */
  function renderConcurrency(kv, c, zero) {
    const cc = document.getElementById("concurrency");
    if (!cc) return;
    const ec = dget(c, "effective_concurrency", null);
    const sw0 = ec && ec.sweep && ec.sweep.length ? ec.sweep[0] : null;
    const rm = dget(c, "runtime_meta", null) || {};
    const isV4 = Boolean(c.v4_layout);
    const isV41 = Boolean(c.v41_layout);
    const dpEff = Math.max(1, Math.trunc(c.dp || 1));
    const nb = zero ? 0 : (num(c.num_blocks) || 0);
    const mns = zero ? 0
      : (ec && ec.max_num_seqs != null ? Number(ec.max_num_seqs) : num(c.max_num_seqs));
    const conc = zero ? 0 : (sw0 ? sw0.effective_concurrency : null);
    const bs = zero ? 0 : (num(c.block_size) || 0);
    const bpb = zero ? 0 : (num(c.bytes_per_block) || 0);
    const steady = zero ? 0
      : (sw0 ? num(sw0.steady_blocks) || 0 : (num(c.per_request_blocks) || 0));
    const trans = zero ? 0 : (isV4 ? (num(c.transient_blocks_runtime) || 0) : 0);
    const shared = zero ? 0 : (sw0 ? (num(sw0.shared_prefix_blocks) || 0) : 0);
    const promptLen = zero ? 0
      : (sw0 && sw0.private_len != null ? Number(sw0.private_len)
        : ((num(kv.input_len) || 0) + (num(kv.output_len) || 0)));
    const usableNb = zero ? 0 : (nb > 0 ? nb - 1 : 0);
    const byBlocks = zero ? 0 : (num(rm.blocks_fit_per_rank) !== null
      ? num(rm.blocks_fit_per_rank)
      : (sw0 ? Math.max(0, Math.floor((sw0.raw_concurrency || 0) / dpEff)) : 0));
    const mnbts = zero ? 0 : (num(rm.max_num_batched_tokens) || 8192);
    const inputLen = zero ? 0 : (num(kv.input_len) || 0);
    const numTxt = (v) => Number(v || 0).toLocaleString("en-US");

    const step = (name, expr, value) =>
      `<tr><td style="text-align:left">${F.escapeHtml(name)}</td>` +
      `<td style="text-align:left"><code>${F.escapeHtml(expr)}</code></td>` +
      `<td><b>${F.escapeHtml(value)}</b></td></tr>`;
    const rows = [];
    rows.push(step("KV Cache block数",
      `available_kv_gb(${F.fmtNum(zero ? 0 : (num(c.available_kv_gb) || 0), 2)})`
      + ` ÷ bytes_per_block(${F.fmtNum(bpb / (1024 * 1024), 2)} MiB)`,
      `${numTxt(nb)} 块`));
    if (isV41) {
      const v41 = c.v41_layout || {};
      const asyncOnV41 = "async_scheduling" in v41 ? Boolean(v41.async_scheduling) : true;
      const admReq = zero ? 0 : (num(c.admission_required_blocks) || 0);
      const admGate = zero ? 0 : (num(v41.admission_gate_blocks) || admReq);
      const multiChunk = zero ? 0 : (num(c.multi_chunk_peak_blocks) || num(c.prefill_chunk_blocks_per_request) || 0);
      const heldEnd = zero ? 0 : (num(c.running_held_blocks_per_request)
        || num(sw0 && sw0.running_held_blocks) || steady);
      const heldPeak = zero ? 0 : (num(c.peak_held_blocks_per_request)
        || num(sw0 && sw0.peak_held_blocks) || heldEnd);
      const heldStart = zero ? 0 : (num(c.start_held_blocks_per_request)
        || num(sw0 && sw0.start_held_blocks) || heldEnd);
      const sawDelta = zero ? 0 : Math.max(0, heldPeak - heldEnd);
      const peakCtx = zero ? 0 : (num(c.peak_context_len) || promptLen);
      const d1Conc = zero ? 0 : (num(c.decode1_peak_concurrent) || num(c.decode1_peak_blocks) || 0);
      const stateTerm = zero ? 0 : (num(v41.state_blocks_per_request) || 0);
      const fullAttn = zero ? 0 : (num(v41.full_attention_blocks_per_request) || steady);
      const swaGroups = zero ? 0 : (num(v41.sliding_window_groups) || 0);
      const swaCap = zero ? 0 : (num(v41.sliding_window_blocks_per_request) || 0);
      const prefillChunk = zero ? 0 : (num(c.prefill_chunk_blocks_per_request) || 0);
      const specTok = zero ? 0 : Math.max(0, Math.trunc(num(kv.num_speculative_tokens) || 0));
      const draftSlots = zero ? 0 : Math.max(0, Math.trunc(num(v41.draft_slots) || 0));
      const heldDetail = (v41.running_held_detail && !zero) ? v41.running_held_detail : null;
      const finalCtx = heldDetail ? Math.trunc(heldDetail.final_context_tokens)
        : Math.trunc(promptLen || 0);
      // kv_cache_manager.py:526-529: Sync/Async 均为 need_slot = final_context_tokens + 2*spec_tokens
      const lookaheadExpr = `2 × spec_tokens(${numTxt(specTok)})`;
      const procExpr = asyncOnV41
        ? `final_context_tokens(${numTxt(finalCtx)}) − 2 − spec_tokens(${numTxt(specTok)})`
        : `final_context_tokens(${numTxt(finalCtx)}) − 1`;
      rows.push(step("FullAttention 组 block数",
        `cdiv(full_num_tokens(prompt_tokens ${numTxt(inputLen)}), block_size(${bs}))`,
        `${numTxt(fullAttn)} 块`));
      rows.push(step("SlidingWindow 组 block数(每组)",
        `cdiv(min(sliding_window(${zero ? 0 : (num(v41.sliding_window) || 128)}) − 1`
        + ` + max_in_flight_tokens(${zero ? 0 : (num(v41.in_flight_tokens) || 0)}),`
        + ` max_model_len(${numTxt(num(kv.max_model_len) || 0)})),`
        + ` block_size(${bs})) + 1`,
        `${numTxt(swaCap)} 块 × ${numTxt(swaGroups)} 组`));
      rows.push(step("准入需求 block数",
        `max(gate(${numTxt(admGate)} = Full ${numTxt(fullAttn)} + state ${numTxt(stateTerm)} + ${numTxt(swaGroups)}×SWA ${numTxt(swaCap)}),`
        + ` prefill_chunk(${numTxt(prefillChunk)}), multi_chunk_peak(${numTxt(multiChunk)}))`,
        `${numTxt(admReq)} 块`));
      rows.push(step("每请求prefill分块block数",
        `cdiv(min(prompt_tokens(${numTxt(inputLen)}), max_num_batched_tokens(${numTxt(mnbts)}) - draft_slots(${numTxt(draftSlots)}))`
        + ` + lookahead(${numTxt(specTok)}),`
        + ` block_size(${bs})) × ${numTxt(1 + swaGroups)} + state_blocks_per_request(${numTxt(stateTerm)})`
        + (d1Conc > 0 ? `；Decode-1 瞬时峰=${numTxt(d1Conc)} 块` : ""),
        `${numTxt(prefillChunk)} 块`));
      rows.push(step("每请求decode占用block数(终态)",
        `cdiv(final_context_tokens(${numTxt(finalCtx)})`
        + ` + ${lookaheadExpr}, block_size(${bs}))`
        + ` + state_blocks_per_request(${numTxt(stateTerm)})`
        + ` + ${numTxt(swaGroups)} × [ cdiv(final_context_tokens(${numTxt(finalCtx)})`
        + ` + ${lookaheadExpr}, block_size(${bs}))`
        + ` − ⌊max(0, ${procExpr}`
        + ` − sliding_window(${zero ? 0 : (num(v41.sliding_window) || 128)}) + 1)`
        + ` ÷ block_size(${bs})⌋ ]`,
        `${numTxt(heldEnd)} 块`));
      rows.push(step("解码周期锯齿峰值(零抢占基准)",
        `max_{L ∈ [${numTxt(inputLen)}, ${numTxt(finalCtx)}]} held(L) @ L=${numTxt(peakCtx)}`
        + `（起始 ${numTxt(heldStart)} / 终态 ${numTxt(heldEnd)} / 锯齿 +${numTxt(sawDelta)}）`,
        `${numTxt(heldPeak)} 块`));
      rows.push(step("KV Cache限制最大并发(锯齿安全)",
        `min(1 + ⌊(usable_blocks(${numTxt(usableNb)} = ${numTxt(nb)}−1) − admission_required(${numTxt(admReq)})`
        + ` − shared(${numTxt(shared)})) ÷ peak_held(${numTxt(heldPeak)})⌋,`
        + ` ⌊(usable_blocks(${numTxt(usableNb)}) − shared(${numTxt(shared)})) ÷ peak_held(${numTxt(heldPeak)})⌋)`,
        `${numTxt(byBlocks)} 个`));
    } else if (isV4) {
      const specTok = zero ? 0 : Math.max(0, Math.trunc(num(kv.num_speculative_tokens) || 0));
      const asyncOnV4 = "async_scheduling" in rm ? Boolean(rm.async_scheduling) : true;
      const inFlight = asyncOnV4 ? (1 + specTok) : 0;
      const heldPeak = zero ? 0 : (num(c.peak_held_blocks_per_request)
        || num(sw0 && sw0.peak_held_blocks) || steady);
      const heldStart = zero ? 0 : (num(c.start_held_blocks_per_request)
        || num(sw0 && sw0.start_held_blocks) || steady);
      const sawDelta = zero ? 0 : Math.max(0, heldPeak - steady);
      const peakCtx = zero ? 0 : (num(c.peak_context_len) || promptLen);
      const multiChunk = zero ? 0 : (num(c.multi_chunk_peak_blocks) || trans);
      const d1Conc = zero ? 0 : (num(c.decode1_peak_concurrent) || num(c.decode1_peak_blocks) || 0);
      rows.push(step("每请求decode占用block数(终态)",
        `Σ_kv_groups(6) ⌈(context_len_tokens(${numTxt(promptLen)})`
        + ` + 2 × spec_tokens(${numTxt(specTok)})) ÷ group_block_size_g⌉`
        + ` − Σ_windowed_groups ⌊max(0, context_len_tokens(${numTxt(promptLen)})`
        + ` − in_flight_tokens(${numTxt(inFlight)}) − window_g) ÷ group_block_size_g⌋`,
        `${numTxt(steady)} 块`));
      rows.push(step("解码周期锯齿峰值(零抢占基准)",
        `max_{L ∈ [${numTxt(inputLen)}, ${numTxt(promptLen)}]} held(L) @ L=${numTxt(peakCtx)}`
        + `（起始 ${numTxt(heldStart)} / 终态 ${numTxt(steady)} / 锯齿 +${numTxt(sawDelta)}）`,
        `${numTxt(heldPeak)} 块`));
      const sd = dget(c.v4_layout, "steady_dims", null) || {};
      const gb = (v) => numTxt(num(v) || 0);
      if (sd.mla_block) {
        rows.push(`<tr class="conc-groups"><td></td><td colspan="2" style="text-align:left">`
          + `<code>group_block_size_g</code> = 主 MLA c4(${gb(sd.mla_block * 4)})`
          + ` / 主 MLA c128(${gb(sd.mla_block * 128)}) / SWA(${gb(sd.swa_block)}, ×2)`
          + ` / c4 状态(${gb(sd.c4_block)}) / c128 状态(${gb(sd.c128_block)})<br>`
          + `<code>window_g</code> = SWA window(${gb(sd.window)})`
          + ` / c4 window(${gb(sd.c4_window)}) / c128 window(${gb(sd.c128_window)})`
          + `</td></tr>`);
      }
      rows.push(step("每请求prefill占用block数",
        `max(Check①, Check②, multi_chunk_peak=${numTxt(multiChunk)})`
        + `（in_flight=${numTxt(num(c.max_concurrent_batches) || 2)} × mnbts(${numTxt(mnbts)})`
        + (d1Conc > 0 ? `，Decode-1 并发瞬时峰=${numTxt(d1Conc)} 块` : "") + `）`,
        `${numTxt(trans)} 块`));
      rows.push(step("KV Cache限制最大并发(锯齿安全)",
        `min(1 + ⌊(usable_blocks(${numTxt(usableNb)} = ${numTxt(nb)}−1) − transient_blocks(${numTxt(trans)})`
        + ` − shared_prefix_blocks(${numTxt(shared)})) ÷ peak_held(${numTxt(heldPeak)})⌋,`
        + ` ⌊(usable_blocks(${numTxt(usableNb)}) − shared_prefix_blocks(${numTxt(shared)})) ÷ peak_held(${numTxt(heldPeak)})⌋)`,
        `${numTxt(byBlocks)} 个`));
    } else {
      const specTok = zero ? 0 : Math.max(0, Math.trunc(num(kv.num_speculative_tokens) || 0));
      const lookahead = 2 * specTok;
      const overheadRt = zero ? 0 : (num(rm.overhead_runtime) || 0);
      const swMeta = (!zero && rm.sliding_window) ? rm.sliding_window : null;
      const admReqLeg = zero ? 0 : (num(sw0 && sw0.admission_required_blocks) || steady);
      const heldPeakLeg = zero ? 0 : (num(sw0 && sw0.peak_held_blocks) || steady);
      const sawDeltaLeg = zero ? 0 : Math.max(0, heldPeakLeg - steady);
      if (swMeta) {
        const fg = num(swMeta.full_groups) || 1;
        const sg = num(swMeta.sliding_groups) || 0;
        const swaHeld = num(swMeta.swa_held_per_group) || 0;
        const swaAdm = num(swMeta.swa_adm_per_group) || 0;
        const win = num(swMeta.window) || 512;
        const backingNote = swMeta.kv_backing_mode === "v1_per_layer_scaled"
          ? `；V1 非共享预算缩放 ×${swMeta.kv_budget_scale}` : "";
        rows.push(step("每请求占用block数(SWA+Full)",
          `${numTxt(fg)} × ⌈(context(${numTxt(promptLen)}) + 2×spec(${numTxt(specTok)})) ÷ block_size(${bs})⌉`
          + ` + ${numTxt(sg)} × SWA(win=${numTxt(win)}, held=${numTxt(swaHeld)} 块, adm=${numTxt(swaAdm)} 块)`
          + (overheadRt > 0 ? ` + overhead_runtime(${numTxt(overheadRt)})` : "")
          + (sawDeltaLeg > 0 ? `；锯齿峰值=${numTxt(heldPeakLeg)} 块` : "")
          + backingNote,
          `${numTxt(heldPeakLeg)} 块`));
      } else {
        rows.push(step("每请求占用block数",
          `⌈(context_len_tokens(${numTxt(promptLen)})`
          + (lookahead > 0 ? ` + 2×spec(${numTxt(specTok)})` : "")
          + `) ÷ block_size(${bs})⌉`
          + (overheadRt > 0 ? ` + overhead_runtime(${numTxt(overheadRt)})` : ""),
          `${numTxt(heldPeakLeg)} 块`));
      }
      rows.push(step("KV Cache限制最大并发",
        `min(1 + ⌊(usable_blocks(${numTxt(usableNb)} = ${numTxt(nb)}−1) − adm(${numTxt(admReqLeg)}) − shared(${numTxt(shared)})) ÷ held(${numTxt(heldPeakLeg)})⌋,`
        + ` ⌊(usable_blocks(${numTxt(usableNb)}) − shared(${numTxt(shared)})) ÷ held(${numTxt(heldPeakLeg)})⌋)`,
        `${numTxt(byBlocks)} 个`));
    }
    const mnsTxt = mns != null ? numTxt(mns) : "—";
    const capExpr = dpEff > 1
      ? `min(blocks_fit_per_rank(${numTxt(byBlocks)}) × DP(${dpEff}), max_num_seqs(${mnsTxt}))`
      : `min(blocks_fit_per_rank(${numTxt(byBlocks)}), max_num_seqs(${mnsTxt}))`;
    const concCapped = (conc != null && mns != null) ? Math.min(conc, mns) : conc;
    rows.push(step("实际最大并发（锯齿零抢占）", capExpr,
      `${concCapped != null ? numTxt(concCapped) : "—"} 个`));
    if (!zero && sw0 && (sw0.steady_end_concurrency != null || sw0.admission_wave1_concurrency != null)) {
      const steadyEndC = sw0.steady_end_concurrency != null ? sw0.steady_end_concurrency : concCapped;
      const wave1C = sw0.admission_wave1_concurrency != null ? sw0.admission_wave1_concurrency : steadyEndC;
      if (steadyEndC !== concCapped || wave1C !== concCapped) {
        rows.push(step("参考并发区间（终态 / Wave-1 波峰）",
          `终态 held(${numTxt(sw0.running_held_blocks || sw0.steady_blocks)}) → ${numTxt(steadyEndC)} 个；`
          + `准入起始 held(${numTxt(sw0.start_held_blocks || sw0.steady_blocks)}) 受 ⌊U/peak⌋ 封顶 → ${numTxt(wave1C)} 个`,
          `${numTxt(steadyEndC)} / ${numTxt(wave1C)} 个`));
      }
    }

    cc.innerHTML =
      `<table class="data budget-table conc-table"><colgroup><col style="width:21%"><col style="width:57%">` +
      `<col style="width:22%"></colgroup><thead><tr>` +
      `<th style="text-align:left">参数</th><th style="text-align:left">计算式</th>` +
      `<th>值</th></tr></thead><tbody>${rows.join("")}</tbody></table>` +
      (function singleMaxHtml() {
        const mml = zero ? 0 : (num(kv.max_model_len) || num(c.max_model_len) || 0);
        const smDetail = (!zero && c.single_max_detail) ? c.single_max_detail : null;
        const singleMax = zero ? 0
          : (num(c.single_max_tokens) !== null ? num(c.single_max_tokens)
            : (mml > 0 ? Math.min(nb * bs, mml) : nb * bs));
        let expr;
        if (smDetail && smDetail.max_tokens !== undefined) {
          expr = `max L s.t. Check①(${numTxt(smDetail.check1_blocks)}) ≤ usable(${numTxt(usableNb)})`
            + ` ∧ held(${numTxt(smDetail.held_blocks)}) ≤ usable(${numTxt(usableNb)})`
            + (mml > 0 ? ` ∧ L ≤ max_model_len(${numTxt(mml)})` : "")
            + ` ⇒ ${numTxt(singleMax)} tokens`;
        } else {
          const poolTokens = nb * bs;
          expr = mml > 0
            ? `min(num_blocks(${numTxt(nb)}) × block_size(${bs}) = ${numTxt(poolTokens)},`
              + ` max_model_len(${numTxt(mml)})) = ${numTxt(singleMax)} tokens`
            : `num_blocks(${numTxt(nb)}) × block_size(${bs}) = ${numTxt(poolTokens)} tokens`;
        }
        return `<div class="single-max">` +
          `<div class="sm-head">可容纳最长token</div>` +
          `<div class="sm-value">${numTxt(singleMax)}</div>` +
          `<div class="sm-formula"><code>${F.escapeHtml(expr)}</code></div>` +
          `</div>`;
      })();
  }

  function render(kv) {
    const host = document.getElementById("host-memory");
    if (!host) return;
    const c = (kv.combinations && kv.combinations[0]) || null;
    if (!c) { host.innerHTML = ""; return; }
    const zero = Boolean(KVC.app && KVC.app.state && KVC.app.state.zeroMode);

    const mc = (!zero && c.mem_components) ? c.mem_components : null;
    const rm = dget(c, "runtime_meta", null) || {};
    const cfg = activeInnerCfg();
    const dp = mc ? mc.dp : Math.max(1, Math.trunc(c.dp || 1));
    const tp = mc ? mc.tp : Math.max(1, Math.trunc(c.tp || 1));
    const ep = mc ? mc.ep : Math.max(1, Math.trunc(c.ep || c.tp || 1));
    const deviceHbm = num(kv.npu_hbm_gb) || 0;
    const GIB = 1024 * 1024 * 1024;
    const mnbts = zero ? 0 : (mc ? mc.mnbts : (num(rm.max_num_batched_tokens) || 8192));
    const maxBS = mc ? mc.maxBS : Math.trunc(num(rm.mns_per_rank) || 64);

    const hidden = zero ? 0 : (mc ? mc.hidden : (num(cfg.hidden_size) || 0));
    const topk = mc ? mc.topk : (num(cfg.num_experts_per_tok) || num(cfg.moe_topk) || 0);
    const nExp = mc ? mc.nExp : (num(cfg.n_routed_experts) || num(cfg.num_experts) || num(cfg.num_local_experts) || 0);
    const isMoeModel = mc ? Boolean(mc.isMoe) : isMoeConfig(cfg);
    const enableEp = mc ? Boolean(mc.enableEp) : isMoeModel;
    const localExp = nExp ? nExp / Math.max(1, ep) : 0;
    const kvTokens = 131072, kvSeqs = 8;

    const modelObj = (KVC.app && KVC.app.state && KVC.app.state.currentModel) || null;
    const modelName = (modelObj && modelObj.name) || kv.model || "";
    const computeName = (modelObj && modelObj.compute_name) || "";
    const kvSupported = Boolean(KVC.kvIndex
      && (KVC.kvIndex.supports(modelName) || KVC.kvIndex.supports(computeName)));
    const kvDtVal = String(rm.kv_cache_dtype || "auto").toLowerCase();
    const devFam = KVC.device ? KVC.device.normalizeDeviceFamily(kv.device_type || "") : "";
    const isV4Family = Boolean(kv.v4_structural || c.v41_layout);
    const kvB = kvDtVal === "fp8" ? 1
      : (kvDtVal === "bf16" ? 2
        : ((isV4Family && devFam === "A5") ? 1 : 2));
    const liC8 = Boolean(rm.enable_sparse_li_c8) && devFam !== "A5";
    const idxB = liC8 ? 1 : kvB;
    const kvIdx = (kvSupported && KVC.kvIndex)
      ? KVC.kvIndex.compute(cfg, {
        tokens: kvTokens, sequences: zero ? 0 : kvSeqs, tp: Math.max(1, tp),
        kvBytesPerElem: kvB, indexBytesPerElem: idxB,
        modelName: KVC.kvIndex.supports(modelName) ? modelName : computeName,
      })
      : null;
    const kvIndex = kvIdx ? kvIdx.total / GIB : 0;

    const zeroMem = {
      activation: 0, activationBaseBytes: 0, activationMoeBytes: 0,
      hccl: 0, hcclDP: 0, hcclTP: 0, hcclEP: 0, hcclMC2: 0,
      aclgraph: 0, cann: 0, os: 0, graphCount: 0, cannGB: 0,
    };
    const mem = zero ? zeroMem : (mc || (KVC.memModel
      ? KVC.memModel.compute({
        hidden, topk, nExp, dp, tp, ep, mnbts, maxBS, graphCount: 5, cannGB: 1,
        isMoe: isMoeModel, enableEp, deviceType: kv.device_type || "",
      })
      : zeroMem));

    const graphCount = zero ? 0 : (mem.graphCount !== undefined ? mem.graphCount : 5);
    const cannGB = zero ? 0 : (mem.cannGB !== undefined ? mem.cannGB : mem.cann);
    const aclBaseGiB = (KVC.memModel && KVC.memModel.ACLGRAPH_BASE_GIB)
      ? KVC.memModel.ACLGRAPH_BASE_GIB : (0.27 * 1e9 / GIB);
    const activation = zero ? 0 : (num(c.peak_activation_gb) !== null ? num(c.peak_activation_gb) : mem.activation);
    const hccl = mem.hccl;
    const graph = mem.aclgraph;
    const cann = mem.cann;
    const osReserved = zero ? 0 : (num(c.os_reserved_gb) !== null ? num(c.os_reserved_gb) : mem.os);

    const weight = zero ? 0 : (num(c.weight_per_npu_gb) || 0);
    const total = weight + kvIndex + activation + hccl + graph + cann + osReserved;
    const poolBlocks = num(c.num_blocks) || 0;
    const poolBlockSize = num(c.block_size) || 0;
    const maxModelLen = num(kv.max_model_len) || num(c.max_model_len) || 0;
    const poolTokens = poolBlocks * poolBlockSize;
    const singleMaxTokens = zero ? 0
      : (num(c.single_max_tokens) !== null ? num(c.single_max_tokens)
        : (maxModelLen > 0 ? Math.min(poolTokens, maxModelLen) : poolTokens));
    const g = (x) => F.fmtGiB(x, 3);
    const pct = deviceHbm ? ((total / deviceHbm) * 100).toFixed(1) : "—";

    {
      const hero = document.getElementById("hero-memory");
      if (hero) {
        const kvMem = zero ? 0 : (Number(c.available_kv_gb) || 0);
        hero.innerHTML =
          `<span class="hero-eyebrow">Estimated KV Cache Memory</span>` +
          `<div class="hero-total"><strong>${F.fmtNum(kvMem, 2)}</strong><span>GiB</span></div>`;
      }
    }

    const B = (x) => `${Math.round(x).toLocaleString("en-US")} B`;
    const gibv = (x) => `${F.fmtNum(x, 3)} GiB`;
    const steps = [];
    if (kvIdx) {
      const st = kvIdx.rows.map((r) =>
        [r.k, r.expr, (r.bytes !== null && r.bytes !== undefined) ? B(r.bytes) : String(r.text)]);
      steps.push({ label: "KV + Index Cache", value: kvIndex, color: "var(--pie-kv)", steps: st });
    }
    {
      const actBase = mem.activationBaseBytes !== undefined ? mem.activationBaseBytes : (2 * 2 * hidden * mnbts);
      const actMoe = mem.activationMoeBytes !== undefined ? mem.activationMoeBytes
        : (topk > 0 ? (enableEp ? 4 * 2 * dp * mnbts * topk / Math.max(1, ep) * hidden : 4 * 2 * mnbts * topk / Math.max(1, tp) * hidden) : 0);
      const st = [["① 基础项",
        `hidden_residual_buffers(2) × activation_dtype_bytes(2 B)`
        + ` × hidden_size(${hidden}) × max_num_batched_tokens(${mnbts})`,
        B(actBase)]];
      if (isMoeModel) {
        st.push(["② MoE 路由项",
          enableEp
            ? `moe_activation_buffers(4) × activation_dtype_bytes(2 B) × DP(${dp})`
              + ` × max_num_batched_tokens(${mnbts}) × top_k(${topk}) ÷ EP(${ep}) × hidden_size(${hidden})`
            : `moe_activation_buffers(4) × activation_dtype_bytes(2 B)`
              + ` × max_num_batched_tokens(${mnbts}) × top_k(${topk}) ÷ TP(${tp}) × hidden_size(${hidden}) (EP=0)`,
          B(actMoe)]);
      }
      steps.push({ label: "peak activation", value: activation, color: "var(--pie-act)", steps: st });
    }
    {
      const dpBuf = zero ? 0 : Math.round(mem.hcclDP * GIB);
      const tpBuf = zero ? 0 : Math.round(mem.hcclTP * GIB);
      const epBuf = zero ? 0 : Math.round(mem.hcclEP * GIB);
      const mc2 = zero ? 0 : Math.round(mem.hcclMC2 * GIB);
      const st = [
        ["① DP buffer",
          dp > 1
            ? `max(⌈(DP(${dp}) + 1) × 4 B ÷ 1 MiB⌉, 50) × 1 MiB`
            : `DP(${dp}) ≤ 1 → 无 DP 通信域`, B(dpBuf)],
        ["② TP buffer",
          tp > 1 ? `hccl_tp_buffer(200 MiB)` : `TP(${tp}) ≤ 1 → 无 TP 通信域`, B(tpBuf)],
        ["③ EP buffer",
          (isMoeModel && enableEp && ep > 1)
            ? `hccl_ep_buffer(200 MiB)` : `未启用 EP(ep=${ep}) → 0`, B(epBuf)],
      ];
      if (isMoeModel) {
        st.push(["④ MC2 buffer",
          (enableEp && ep > 1)
            ? `mc2_buffer_count(2) × (local_experts(${localExp}) × max_num_seqs(${maxBS}) × EP(${ep})`
              + ` × align512(align32(2 B × hidden(${hidden})) + 64)`
              + ` + top_k(${topk}) × max_num_seqs(${maxBS}) × align512(2 B × hidden(${hidden})))`
            : `未启用 EP(ep=${ep}) → 0`,
          B(mc2)]);
        st.push(["⑤ 合计", `① + ② + ③ + ④`, B(dpBuf + tpBuf + epBuf + mc2)]);
      } else {
        st.push(["④ 合计", `① + ② + ③`, B(dpBuf + tpBuf + epBuf)]);
      }
      steps.push({ label: "HCCL buffer", value: hccl, color: "var(--pie-nontorch)", steps: st });
    }
    steps.push({ label: "NPU graph memory", value: graph, color: "var(--pie-os)",
      steps: [["① 图捕获",
        `npu_graph_base_gib(${F.fmtNum(aclBaseGiB, 3)}) ÷ npu_graph_base_graphs(5 张)`
        + ` × npu_graph_count(${graphCount})`,
        gibv(graph)]] });
    steps.push({ label: "CANN + PTA + 算子", value: cann, color: "var(--seq-2)",
      steps: [["① 常量项", `CANN context + PTA + 算子（预估 ${F.fmtNum(cannGB, 2)} GiB）`, gibv(cann)]] });
    steps.push({ label: "Device OS", value: osReserved, color: "var(--pie-device-os, var(--seq-3))",
      steps: [["① 常量项", `Device OS 预留`, gibv(osReserved)]] });

    renderMetrics([["权重占用", weight, "var(--pie-weight)"]]
      .concat(steps.map((d) => [d.label, d.value, d.color]))
      .concat([["可容纳最长token", singleMaxTokens, "var(--seq-3)",
        `${F.fmtTokens(singleMaxTokens)}`, ""]]), total);
    const segs = [
      ["权重", weight, "var(--pie-weight)"],
      ...(kvIdx ? [["KV + Index", kvIndex, "var(--pie-kv)"]] : []),
      ["peak activation", activation, "var(--pie-act)"],
      ["HCCL", hccl, "var(--pie-nontorch)"],
      ["NPU graph", graph, "var(--pie-os)"],
      ["CANN", cann, "var(--seq-2)"],
      ["Device OS", osReserved, "var(--pie-device-os, var(--seq-3))"],
    ].filter((s) => s[1] > 0 && total > 0);
    const stackHtml = `<div class="mem-stack" aria-label="显存构成比例">` +
      segs.map((s) => `<div style="width:${(s[1] / total * 100).toFixed(2)}%;background:${s[2]}" title="${F.escapeAttr(s[0])}: ${F.escapeAttr(g(s[1]))}"></div>`).join("") +
      `</div><div class="mem-legend">` +
      segs.map((s) => `<span><i style="background:${s[2]}"></i>${F.escapeHtml(s[0])} ${F.escapeHtml(g(s[1]))}</span>`).join("") +
      `</div>`;
    const boxHtml = `<div class="mem-details">` + steps.map((d) => {
      const pctD = total > 0 ? (d.value / total * 100).toFixed(1) : "0.0";
      const stepRows = d.steps.map((st) =>
        `<div class="md-step"><span class="md-step-k">${F.escapeHtml(st[0])}</span>` +
        `<code>${F.escapeHtml(st[1])}</code>` +
        `<span class="md-step-v">${F.escapeHtml(st[2])}</span></div>`).join("");
      return `<div class="mem-detail">` +
        `<div class="md-head"><span class="md-label"><i style="background:${d.color}"></i>${F.escapeHtml(d.label)}</span>` +
        `<span class="md-value">${F.fmtNum(d.value, 3)} GiB</span></div>` +
        `<div class="md-pct">${pctD}% of total</div>` +
        stepRows +
        `</div>`;
    }).join("") + `</div>`;
    const mt = document.getElementById("mem-total");
    if (mt) mt.textContent = `${F.fmtNum(total, 3)} GiB · ${pct}%`;
    const wt = document.getElementById("weight-split-total");
    if (wt) wt.textContent = `${F.fmtNum(weight, 3)} GiB`;
    renderConcurrency(kv, c, zero);
    const stackHost = document.getElementById("mem-stack");
    if (stackHost) stackHost.innerHTML = stackHtml;
    host.innerHTML = boxHtml;
  }

  KVC.hostMemory = { render };
})(globalThis);
