/* GLM-5.3-Flash — vllm-ascend models/glm5next/cache_config.py、
   patch/platform/patch_mamba_config.py。两种物理页共享同一组全局块 ID。 */
;(function (global) {
  "use strict";
  const KVC = global.KVC;
  const gcd = (a, b) => b ? gcd(b, a % b) : a;

  function validateConfig(cfg) {
    const p = KVC.util.innerConfig(cfg);
    const kda = p.linear_attn_config;
    const lt = p.layer_types;
    const matches = (ids, type, n) => Array.isArray(ids) && ids.length === n
      && new Set(ids).size === n && ids.every(i => Number.isInteger(i) && lt[i] === type);
    if (p.model_type !== "glm5_next_text" || p.num_hidden_layers !== 45
        || !Array.isArray(lt) || lt.length !== 45 || p.num_nextn_predict_layers !== 1
        || !matches(kda?.kda_layers, "linear_attention", 34)
        || !matches(kda?.full_attn_layers, "deepseek_sparse_attention", 11)
        || kda.num_heads !== 64 || kda.head_dim !== 128 || kda.short_conv_kernel_size !== 4
        || p.kv_lora_rank !== 512 || p.qk_rope_head_dim !== 0 || p.index_kpool !== 4
        || p.index_head_dim !== 128 || p.index_kpool_compress !== true) {
      throw new Error("GLM-5.3-Flash 配置不完整或层分布不匹配，请核对 KDA、MLA、KPool 与 MTP");
    }
  }

  function structure(p, spec, dtype, indexDtype = "auto") {
    const layers = p.layer_types;
    if (!Array.isArray(layers) || layers.length !== p.num_hidden_layers
        || !p.index_kpool_compress || !(p.index_kpool > 0) || !(p.index_head_dim > 0)
        || !(p.kv_lora_rank > 0) || p.qk_rope_head_dim !== 0) {
      throw new Error("GLM-5.3-Flash 的层分布、压缩索引或 MLA 配置不完整");
    }
    if (!Number.isInteger(spec) || spec < 0 || spec > 7) throw new Error("GLM-5.3-Flash 支持 0~7 个推测 token");
    if (!["auto", "bf16", "int8", "fp8"].includes(dtype)) throw new Error("GLM-5.3-Flash 不支持 KV 精度 " + dtype);
    const c8 = dtype === "fp8" || dtype === "int8";
    const mla = c8 ? p.kv_lora_rank + 4 * Math.ceil(p.kv_lora_rank / 128) : 2 * p.kv_lora_rank;
    let run = 0, groups = 0, linear = 0;
    for (const kind of layers) {
      if (kind === "linear_attention") {
        linear++;
        groups = Math.max(groups, ++run);
      } else if (kind === "deepseek_sparse_attention") run = 0;
      else throw new Error("GLM-5.3-Flash 未知层类型 " + kind);
    }
    // PP 视图在非末段将 mtp_num_layers 归零。MTP 循环复用同一层。
    const mtp = spec && (p.mtp_num_layers ?? p.num_nextn_predict_layers) ? 1 : 0;
    const full = layers.length - linear + mtp;
    if (!["auto", "bf16", "fp8", "int8"].includes(indexDtype)) {
      throw new Error("GLM-5.3-Flash 不支持 KPool 索引精度 " + indexDtype);
    }
    const scale = indexDtype === "fp8" ? 4 : indexDtype === "int8" ? 2 : 0;
    const indexRow = p.index_head_dim * (scale ? 1 : 2) + scale;
    const logical = full * (mla + indexRow / p.index_kpool);
    if (p._pp_state_sizes) groups = p._pp_state_sizes.length;
    const groupSizes = p._pp_state_sizes || Array.from({ length: groups }, (_, i) => Math.ceil((linear - i) / groups));
    const slots = Math.max(full, ...groupSizes);
    return { c8, mla, linear, groups, full, mtp, logical, groupSizes, slots, indexRow, scale };
  }

  function hybridLayout(p, spec) {
    const { slots, groups, linear } = structure(p, spec, "auto");
    return [slots, groups, linear ? (slots * groups - linear) / linear : 0];
  }

  function layout(p, tp, spec, dtype, requested, mode, indexDtype = "auto") {
    const { c8, mla, linear, groups, full, mtp, logical, groupSizes, slots, indexRow, scale } = structure(p, spec, dtype, indexDtype);
    const h = p.linear_num_key_heads ?? p.linear_attn_config?.num_heads;
    const d = p.linear_key_head_dim ?? p.linear_attn_config?.head_dim;
    const kernel = p.linear_conv_kernel_dim ?? p.linear_attn_config?.short_conv_kernel_size;
    if (!(h > 0 && tp > 0 && h % tp === 0 && d > 0 && kernel === 4)) {
      throw new Error("GLM-5.3-Flash 需要有效的 KDA 维度、卷积宽度 4 且 TP 整除 KDA 头数");
    }
    // BF16 短卷积，FP32 递归状态。C8 以最小页向上对齐，即使启动参数更大。
    const state = (h / tp) * (3 * d * (kernel - 1 + spec) * 2 + d * d * 4);
    const r = p.index_kpool, dim = p.index_head_dim;
    const align = 128 / gcd(128, 16 * r) * 16 * r;
    const min = Math.ceil(state / mla);
    const block = Math.ceil((c8 ? min : Math.max(requested || 128, min)) / align) * align;
    const main = Math.max(block * mla, state);
    const states = block / r;
    const index = states * indexRow;
    const tailRow = 2 * dim * 4;
    const tail = (r + spec) * tailRow;
    // _align_glm5_next_cache_specs: KPool 量化页同时满足尾部行和整组 scale 的对齐。
    const scaleBytes = states * scale;
    const alignment = scale ? tailRow / gcd(tailRow, scaleBytes) * scaleBytes : 1;
    const small = Math.ceil(Math.max(index, tail) / alignment) * alignment;
    // MLA 与压缩索引共用一组，未完成池的 tail 始终私有且只占一个块。
    const fullGroups = Number(full > 0 || Boolean(p._pp_state_sizes));
    const fixed = fullGroups + groups * (1 + spec);
    return {
      block_size: block, bytes_per_block: slots * main + full * small,
      mla_layers: full, mtp_layers: mtp, kda_layers: linear, kda_groups: groupSizes,
      mla_bytes_per_token: mla, logical_bytes_per_token: logical, kda_state_bytes: state,
      indexer_kv_dtype: indexDtype, index_row_bytes: indexRow,
      index_page_bytes: index, tail_page_bytes: tail, main_page_bytes: main, small_page_bytes: small,
      main_slots: slots, small_slots: full, full_groups: fullGroups,
      overhead_runtime: fixed, overhead_blocks: fixed + (mode === "align" ? groups : 0),
    };
  }

  function schedulerGroups(l, spec) {
    const groups = [];
    if (l.full_groups) {
      groups.push({ id: "mla_kpool", kind: "full", blockSize: l.block_size, count: 1 });
      groups.push({ id: "tail", kind: "circular_state", blocks: 1, count: 1 });
    }
    for (const i of l.kda_groups.keys()) {
      groups.push({ id: "kda_" + i, kind: "fixed_overhead", blocks: 1 + spec, count: 1 });
    }
    return groups;
  }

  KVC.glm5Next = { validateConfig, structure, hybridLayout, layout, schedulerGroups };
})(globalThis);
