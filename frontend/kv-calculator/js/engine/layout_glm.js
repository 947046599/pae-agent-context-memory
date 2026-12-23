/* layout_glm.js — 移植自 kv-cache-analyse/scripts/kvcap/layout_glm.py
   GLM-5.2 / DS-V3.2 DSA 结构 KV 布局(MLA latent + sparse indexer 逐层页求和)。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { cdiv, dget } = KVC.util;

  function glmDsaLayout(profile, defaults, blockSize, seqLen, opts) {
    if (opts === undefined) opts = {};
    const maxModelLen = opts.maxModelLen !== undefined ? opts.maxModelLen : null;
    const runtimeSpecTokens = opts.runtimeSpecTokens || 0;
    if (profile?.model_type === "glm5_next_text") return null;
    const kvCacheDtype = String(opts.kvCacheDtype || "auto").toLowerCase();
    const packed = Boolean(opts.enableSparseSfaC8) || ["int8", "fp8"].includes(kvCacheDtype);
    const indexDtype = opts.indexerKvDtype || (opts.enableSparseLiC8 ? "int8" : "auto");
    const indexHeadDim = Math.trunc(dget(profile, "index_head_dim", null) || 0);
    const isDsaModel = KVC.common && KVC.common.isDsaMlaProfile
      ? KVC.common.isDsaMlaProfile(profile)
      : (Boolean(dget(profile, "index_topk", null))
        || ((String(dget(profile, "model_type", null) || "").toLowerCase() === "glm_moe_dsa"
          || String(dget(profile, "model_type", null) || "").toLowerCase() === "deepseek_v32"
          || String(dget(profile, "model_type", null) || "").toLowerCase() === "hy_v4") && indexHeadDim > 0));
    if (!isDsaModel) return null;
    const kvLoraRank = Math.trunc(dget(profile, "kv_lora_rank", null) || 0);
    const qkRopeHeadDim = Math.trunc(dget(profile, "qk_rope_head_dim", null) || 0);
    const numLayers = Math.trunc(dget(profile, "num_hidden_layers", null) || 0);
    if (!(kvLoraRank && numLayers)) return null;

    // 独立 full indexer 层数：支持 indexer_types / index_topk_pattern / index_topk_freq / 缺省全 full
    const idxCnt = (KVC.common && KVC.common.countDsaIndexerLayers)
      ? KVC.common.countDsaIndexerLayers(profile, numLayers)
      : { full: numLayers, shared: 0, source: "all_full_default" };
    const nFull = idxCnt.full;
    const nShared = idxCnt.shared;

    // MTP 层:仅在运行时启用时计入。
    const mtpLayers = runtimeSpecTokens > 0
      ? Math.trunc(dget(profile, "mtp_num_layers", null) || 0) : 0;

    // AscendSFAIndexerCacheSpec uses the model dtype for auto, even with packed main KV.
    const { mainPerTok, indexerKPerTok, indexerScalePerTok } = KVC.common.dsaWidths(
      kvLoraRank, qkRopeHeadDim, indexHeadDim, packed, indexDtype);
    const block = Math.trunc(blockSize);
    const fullPage = block * (mainPerTok + indexerKPerTok + indexerScalePerTok);
    const sharedPage = block * mainPerTok;
    // vllm/model_executor/models/deepseek_v2.py:1164:
    //   if self.is_v32 and (not _skip_topk or is_mtp_layer): self.indexer = Indexer(...)
    // MTP 层始终构造完整 Indexer（第 0 步计算 topk，后续步复用），故带 index_head_dim 时占 fullPage。
    const mtpPage = indexHeadDim > 0 ? fullPage : sharedPage;

    const sumPageBytes = nFull * fullPage + nShared * sharedPage + mtpLayers * mtpPage;

    const effBpt = block ? sumPageBytes / block : 0.0;

    const mml = Math.trunc(maxModelLen || seqLen || 0);
    const nbprAdmission = block ? cdiv(mml, block) : 0;
    const nbprTypical = block ? cdiv(Math.trunc(seqLen || 0), block) : 0;

    return {
      is_glm_dsa: true,
      block_size_resolved: block,
      num_layers: numLayers,
      mtp_layers: mtpLayers,
      indexer_counts: { full: nFull, shared: nShared },
      indexer_source: idxCnt.source,
      sum_page_bytes_per_block: sumPageBytes,
      full_page_bytes: fullPage,
      shared_page_bytes: sharedPage,
      main_per_token_bytes: mainPerTok,
      indexer_k_per_token_bytes: nFull ? indexerKPerTok : 0,
      indexer_scale_per_token_bytes: nFull ? indexerScalePerTok : 0,
      effective_bytes_per_token: effBpt,
      admission_length: mml,
      typical_length: seqLen,
      num_blocks_per_request: nbprAdmission,
      typical_num_blocks_per_request: nbprTypical,
      c8_mode: packed ? (indexDtype === "auto" ? "sfa" : "sfa+li") : (indexDtype === "auto" ? "none" : "li"),
      dtypes: { main: packed ? 1 : 2, indexer_k: indexerKPerTok / (indexHeadDim || 1),
        indexer_scale: indexerScalePerTok, indexer: indexDtype },
    };
  }

  KVC.layoutGlm = { glmDsaLayout };
})(globalThis);
