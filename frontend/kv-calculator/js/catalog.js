/* catalog.js — 模型目录整合、官方变体补丁、权重仓库选项解析、active config 读取。
   从 app.js 拆出,保持单一数据源与无 DOM 依赖(Node 单测可直接 require)。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { innerConfig } = KVC.util;

  const QUANT_OPTIONS = ["bf16", "w8a8", "w4a8", "fp8", "fp4"];

  // 白名单仅当 VISUALIZER_CATALOG 缺失时的回退展示集合
  const MODEL_WHITELIST = {
    DeepSeek: [
      "DeepSeek-V4-Flash", "DeepSeek-V4-Flash-0731",
      "DeepSeek-V4-Pro", "DeepSeek-V4-Pro-0813",
      "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1017",
    ],
  };

  // 官方 checkpoint 变体(0731 / 0813):相对于基础条目补全 DSpark / compress_ratios
  const OFFICIAL_VARIANTS = [
    {
      base: "DeepSeek-V4-Flash",
      name: "DeepSeek-V4-Flash-0731",
      note: "官方 checkpoint · DSpark · config 含 3 个 draft 层",
      quantization: "w8a8",
      device_type: "950DT",
      num_npus: 8, tp: 8, ep: 8,
      serving: {
        max_num_seqs: 64, max_num_batched_tokens: 8192,
        block_size: 128, num_speculative_tokens: 7,
      },
      configPatch: {
        compress_ratios_append: [0, 0],
        dspark_block_size: 5,
        dspark_markov_rank: 256,
        dspark_target_layer_ids: [40, 41, 42],
        dspark_noise_token_id: 128799,
        expert_dtype: "fp4",
      },
      engineDefaults: null,
    },
    {
      base: "DeepSeek-V4-Pro",
      name: "DeepSeek-V4-Pro-0813",
      note: "官方 checkpoint · MXFP8/MXFP4 · DSpark · config 含 3 个 draft 层",
      quantization: "fp8",
      expert_dtype: "fp4",
      device_type: "950DT",
      num_npus: 16, tp: 16, ep: 16,
      serving: { num_speculative_tokens: 3 },
      configPatch: {
        compress_ratios_append: [0, 0],
        expert_dtype: "fp4",
      },
      engineDefaults: null,
    },
  ];

  /** 把 0731 / 0813 两个官方变体克隆进 DeepSeek 家族(幂等)。 */
  function installOfficialVariants() {
    if (!KVC.MODELS || !Array.isArray(KVC.MODELS.families)) return;
    const fam = KVC.MODELS.families.find((f) => f.name === "DeepSeek");
    if (!fam) return;
    for (const v of OFFICIAL_VARIANTS) {
      if (fam.models.some((m) => m.name === v.name)) continue;
      const base = fam.models.find((m) => m.base === v.base || m.name === v.base);
      if (!base) continue;
      const m = JSON.parse(JSON.stringify(base));
      m.name = v.name;
      m.note = v.note;
      m.quantization_default = v.quantization;
      m.spec_method = "dspark";
      if (v.configPatch && Array.isArray(v.configPatch.compress_ratios_append)) {
        const cfg = Object.assign({}, m.model_config || {});
        cfg.compress_ratios = (cfg.compress_ratios || []).concat(v.configPatch.compress_ratios_append);
        for (const k of Object.keys(v.configPatch)) {
          if (k !== "compress_ratios_append") cfg[k] = v.configPatch[k];
        }
        m.model_config = cfg;
      }
      Object.assign(m.defaults, {
        device_type: v.device_type, num_npus: v.num_npus,
        quantization: v.quantization,
      });
      Object.assign(m.defaults.serving, { tp: v.tp, ep: v.ep }, v.serving);
      if (v.expert_dtype) m.defaults.expert_dtype = v.expert_dtype;
      if (v.engineDefaults) m.defaults.engine_defaults = Object.assign({}, v.engineDefaults);
      fam.models.push(m);
    }
  }

  /** models.js 运行时补齐(DSV4.1 的 DSpark 与 block_size=128 默认)。 */
  function patchGeneratedModels() {
    if (!KVC.MODELS || !Array.isArray(KVC.MODELS.families)) return;
    const fam = KVC.MODELS.families.find((f) => f.name === "DeepSeek");
    if (!fam) return;
    for (const m of fam.models) {
      if (String(m.name).indexOf("V4.1-Flash") < 0) continue;
      if (!m.spec_method) m.spec_method = "dspark";
      m.defaults.serving = Object.assign({ block_size: 128 }, m.defaults.serving || {});
      if (m.defaults.engine_defaults) delete m.defaults.engine_defaults.v41_kv_cache_size_tokens;
    }
  }

  // 目录精简 config 缺省的结构/MoE/Mamba 字段兜底（仅当真实 repoConfig 未提供该键时生效）
  const CATALOG_CONFIG_PATCHES = {
    "Ling-2.5-1T": { layer_group_size: 8 },
    "Ling-2.6-1T": { layer_group_size: 8 },
    "Ling-3.0-flash": { layer_group_size: 6 },
    "Ring-2.5-1T": { layer_group_size: 8 },
    "Hy4-preview": { indexer_types: Array.from({ length: 78 }, (_, i) =>
      i === 0 || i % 4 === 1 ? "full" : "shared") },
    "MiniMax-M3": {
      sparse_attention_config: {
        use_sparse_attention: true,
        sparse_index_dim: 128,
        sparse_attention_freq: [0, 0, 0].concat(Array(57).fill(1)),
      },
    },
    "Step-3.5-Flash": { moe_num_experts: 288, moe_top_k: 8 },
    "Step-3.7-Flash": { moe_num_experts: 288, moe_top_k: 8 },
    "Step-5-Preview": { moe_num_experts: 384 },
    "GLM-5.3": { index_topk_freq: 4, index_skip_topk_offset: 3 },
    "Kimi-K3": { num_experts_per_token: 16 },
    "Qwen3.8-27B": { mamba_ssm_dtype: "float32" },
  };

  /** 非破坏性合并目录补丁：保留 config 原有或远端 repoConfig 实读字段，仅补全缺失键。 */
  function applyCatalogConfigPatch(name, cfg) {
    const patch = name && Object.prototype.hasOwnProperty.call(CATALOG_CONFIG_PATCHES, name)
      ? CATALOG_CONFIG_PATCHES[name] : null;
    if (!patch) return cfg;
    const base = (cfg && typeof cfg === "object") ? cfg : {};
    return Object.assign({}, patch, base);
  }

  /** 目录里没有内置条目的模型:用目录(ModelScope)config 生成合成条目。 */
  function synthCatalogEntry(name, brand, model) {
    const variants = model.variants || [];
    const v0 = variants[0] || null;
    const cfg = applyCatalogConfigPatch(name, (v0 && v0.config) || {});
    const inner = innerConfig(cfg);
    const q = (v0 && v0.quant) || "w8a8";
    const maxPos = Math.trunc(Number(inner.max_position_embeddings) || 131072);
    return {
      name: name, family: brand, compute_name: name,
      note: "visualizer 目录",
      synthetic: true,
      model_config: cfg,
      quantization_default: q,
      catalogVariants: variants,
      defaults: {
        device_type: "950DT",
        num_npus: 8, input_len: 16384, output_len: 1024,
        serving: {
          tp: 8, ep: 8,
          max_model_len: maxPos,
          max_num_seqs: 64, max_num_batched_tokens: 8192,
          gpu_memory_utilization: 0.9, num_speculative_tokens: 0,
        },
        enable_prefix_caching: null,
      },
    };
  }

  // GLM-5.3-Flash 的四个 config 共用同一文本塔和视觉塔。保留完整仓库标识，
  // 因为两种 Ascend 权重在通用量化分类中均为 w8a8。
  function glm5FlashEntry() {
    const name = "GLM-5.3-Flash";
    const layers = Array.from({ length: 45 }, (_, i) => i);
    const sparse = i => i % 4 === 3;
    const config = {
      model_type: "glm5_next", architectures: ["Glm5NextForConditionalGeneration"],
      text_config: {
        model_type: "glm5_next_text", dtype: "bfloat16", max_position_embeddings: 1048576,
        hidden_size: 4096, vocab_size: 154880, intermediate_size: 12288, tie_word_embeddings: false,
        num_hidden_layers: 45, num_nextn_predict_layers: 1, num_attention_heads: 64, num_key_value_heads: 64,
        n_routed_experts: 288, n_shared_experts: 1, num_experts_per_tok: 8,
        first_k_dense_replace: 3, moe_intermediate_size: 2048, mhc: true, hc_mult: 4,
        q_lora_rank: 1536, kv_lora_rank: 512, qk_nope_head_dim: 256, qk_rope_head_dim: 0,
        head_dim: 0, qk_head_dim: 256, v_head_dim: 256, mla_use_nope: true,
        index_head_dim: 128, index_n_heads: 32, index_topk: 2048, index_kpool: 4, index_kpool_compress: true,
        layer_types: layers.map(i => sparse(i) ? "deepseek_sparse_attention" : "linear_attention"),
        linear_attn_config: {
          num_heads: 64, head_dim: 128, short_conv_kernel_size: 4,
          kda_layers: layers.filter(i => !sparse(i)), full_attn_layers: layers.filter(sparse),
        },
      },
      vision_config: {
        model_type: "glm5_next_vision", hidden_size: 1024, depth: 24, num_heads: 16,
        image_size: 448, patch_size: 14, temporal_patch_size: 2, spatial_merge_size: 2,
        intermediate_size: 4096, projection_intermediate_size: 10240, out_hidden_size: 4096,
      },
    };
    return { name, variants: [
      { owner: "Eco-Tech", repo: name + "-w8a8-mxfp8", quant: "w8a8", weightBytes: 338074909560, config },
      { owner: "Eco-Tech", repo: name + "-w8a8", quant: "w8a8", weightBytes: 331637823356, config },
      { owner: "ZhipuAI", repo: name, quant: "fp8", weightBytes: 328326771576,
        config: { ...config, quantization_config: { quant_method: "fp8" } } },
      { owner: "ZhipuAI", repo: name + "-BF16", quant: "bf16", weightBytes: 642646653816, config },
    ] };
  }

  function defaultIndexerDtype(device, variant) {
    const key = (typeof variant === "string" ? variant : variantKey(variant || {})).toLowerCase();
    return device === "950DT" && key === "eco-tech/glm-5.3-flash-w8a8-mxfp8" ? "fp8" : "auto";
  }

  function defaultKvDtype(device, variant) {
    const key = (typeof variant === "string" ? variant : variantKey(variant || {})).toLowerCase();
    if (device === "950DT" && key === "eco-tech/glm-5.3-flash-w8a8-mxfp8") return "fp8";
    if (device === "A3" && key === "eco-tech/glm-5.3-flash-w8a8") return "int8";
    return "auto";
  }

  /** 返回可见的家族→模型列表(优先 VISUALIZER_CATALOG,按 released 升序)。 */
  function visibleFamilies() {
    const cat = KVC.VISUALIZER_CATALOG;
    if (cat && Array.isArray(cat.vendors) && cat.vendors.length) {
      const ours = new Map();
      for (const f of (KVC.MODELS ? KVC.MODELS.families : [])) {
        for (const m of f.models) ours.set(m.name, m);
      }
      const releasedOf = new Map();
      for (const v of cat.vendors) {
        for (const m of v.models) {
          if (m.released) releasedOf.set(m.name, String(m.released));
        }
      }
      return cat.vendors.map((v) => {
        const models = v.brand === "GLM" && !v.models.some(m => m.name === "GLM-5.3-Flash")
          ? [...v.models, glm5FlashEntry()] : v.models;
        const rows = models.map((mm, i) => {
          const lib = ours.get(mm.name);
          const e = lib ? Object.assign({}, lib) : synthCatalogEntry(mm.name, v.brand, mm);
          if (lib && mm.variants && mm.variants[0] && mm.variants[0].config) {
            // 非破坏性补齐：保留内置 models.js 全部字段，用目录 config 补充缺失结构字段（如 V4.1 engram / vision_config）
            e.model_config = applyCatalogConfigPatch(
              mm.name, Object.assign({}, mm.variants[0].config, lib.model_config || {}));
          } else if (lib && lib.model_config) {
            e.model_config = applyCatalogConfigPatch(mm.name, lib.model_config);
          }
          // 文本塔 28 个 Q 头不能按 8 路分片，保留 8 卡参考配置，改用 DP2×TP4。
          if (mm.name === "Qwen2.5-VL-7B-Instruct") {
            e.defaults = { ...e.defaults, serving: { ...e.defaults.serving, tp: 4, dp: 2 } };
          }
          if (mm.name === "Command-R-V01") {
            e.defaults = { ...e.defaults, input_len: 4096,
              serving: { ...e.defaults.serving, max_model_len: 8192 } };
          }
          e.catalogVariants = mm.variants || [];
          e.vendorOwner = v.owner || null;
          return { entry: e, catIdx: i };
        });
        rows.sort((a, b) => {
          const da = releasedOf.get(a.entry.name) || "";
          const db = releasedOf.get(b.entry.name) || "";
          if (da && db && da !== db) return da < db ? -1 : 1;
          if (da && !db) return -1;
          if (!da && db) return 1;
          return a.catIdx - b.catIdx;
        });
        return { name: v.brand, models: rows.map((r) => r.entry) };
      }).filter((f) => f.models.length > 0);
    }
    return (KVC.MODELS ? KVC.MODELS.families : [])
      .filter((f) => MODEL_WHITELIST[f.name])
      .map((f) => Object.assign({}, f, {
        models: MODEL_WHITELIST[f.name]
          .map((name) => f.models.find((m) => m.name === name))
          .filter(Boolean)
          .map((m) => Object.assign({}, m, { catalogVariants: [], vendorOwner: null })),
      }))
      .filter((f) => f.models.length > 0);
  }

  function variantKey(v) {
    return v ? `${v.owner}/${v.repo}` : "";
  }

  /** 解析单条 catalog variant:兼容 "owner/repo" 写在同一字段并纠正 config 实标量化。 */
  function parseCatalogVariant(v, vendorOwner) {
    const ref = (KVC.repo && KVC.repo.parseRepoRef)
      ? KVC.repo.parseRepoRef(v.owner, v.repo)
      : { owner: v.owner || "", repo: String(v.repo || "") };
    const owner = ref.owner || "Eco-Tech";
    const repo = ref.repo;
    let quant = v.quant || null;
    let expertDtype = v.expertDtype || null;
    if (v.config && KVC.repo && KVC.repo.quantFromConfig) {
      const fromCfg = KVC.repo.quantFromConfig(v.config);
      if (fromCfg.quant && (!quant || quant === "bf16")) quant = fromCfg.quant;
      if (fromCfg.expertDtype && !expertDtype) expertDtype = fromCfg.expertDtype;
    }
    const isVendorRaw = Boolean(vendorOwner && owner.toLowerCase() === String(vendorOwner).toLowerCase());
    return {
      owner: owner,
      repo: repo,
      kind: isVendorRaw ? "raw" : "quantized",
      quant: quant,
      expertDtype: expertDtype,
      weightBytes: v.weightBytes || null,
      config: v.config || null,
    };
  }

  /** 权重仓库选项(去重):仅当 catalogVariants 未包含原厂仓库时才合成 vendorOwner/model.name。 */
  function variantOptions(m) {
    if (!m) return [];
    const parsed = (m.catalogVariants || []).map((v) => parseCatalogVariant(v, m.vendorOwner));
    const hasVendorEntry = Boolean(m.vendorOwner && parsed.some(
      (p) => p.owner.toLowerCase() === String(m.vendorOwner).toLowerCase()));
    const rawList = [];
    if (m.vendorOwner && !hasVendorEntry) {
      rawList.push({ owner: m.vendorOwner, repo: m.name, kind: "raw", quant: null });
    }
    const seen = new Set();
    const out = [];
    for (const item of rawList.concat(parsed)) {
      const k = variantKey(item);
      if (!item.repo || seen.has(k)) continue;
      seen.add(k);
      out.push(item);
    }
    return out;
  }

  function pickDefaultVariant(m, vs) {
    if (!vs || !vs.length) return null;
    const wantQuant = KVC.repo ? KVC.repo.normalizeQuant(m && m.quantization_default) : null;
    return (wantQuant
      ? (vs.find((v) => KVC.repo.normalizeQuant(v.quant) === wantQuant)
        || vs.find((v) => v.kind === "raw" && wantQuant !== "bf16"))
      : null)
      || vs.find((v) => v.kind === "quantized") || vs[0];
  }

  /** 当前生效的原始 model_config(目录模型优先取实读 repoConfig → 当前变体 config → 模型内置)。 */
  function activeModelConfig(m, st) {
    if (!m && (!st || !st.currentVariant)) return null;
    const local = m?.model_config;
    const selected = st?.currentVariant?.config;
    const remote = st?.repoConfig;
    if (!remote && !selected) return local ? applyCatalogConfigPatch(m.name, local) : null;
    // 结构字段始终由当前仓库决定。嵌套文本模型也按同样次序补齐缺项。
    const raw = { ...local, ...selected, ...remote };
    const keys = ["text_config", "llm_config", "language_config"];
    const target = remote || selected;
    const nested = keys.find(key => target?.[key]);
    const text = { ...innerConfig(local), ...innerConfig(selected), ...innerConfig(remote) };
    // 仓库可能从嵌套文本配置换成平铺配置，避免旧 text_config 遮住新字段。
    for (const key of keys) delete raw[key];
    if (nested) raw[nested] = text;
    else Object.assign(raw, text);
    return applyCatalogConfigPatch(m?.name, raw);
  }

  function activeInnerConfig(m, st) {
    const raw = activeModelConfig(m, st);
    return raw ? innerConfig(raw) : {};
  }

  function capsFromModel(m, st) {
    const repo = st?.repoConfig || st?.currentVariant?.config;
    const inner = repo ? innerConfig(repo) : activeInnerConfig(m, st);
    const mtpLayers = Number(inner.num_nextn_predict_layers
      || inner.mtp_num_hidden_layers || inner.num_mtp_layers
      || inner.num_mtp_modules || 0);
    const dspark = Boolean(
      (Array.isArray(inner.dspark_target_layer_ids) && inner.dspark_target_layer_ids.length)
      || inner.dspark_block_size || inner.dspark_markov_rank);
    return {
      mtp: mtpLayers > 0 || Boolean(!repo && m?.spec_method === "mtp"),
      dspark: dspark || Boolean(!repo && m?.spec_method === "dspark"),
    };
  }

  KVC.catalog = {
    QUANT_OPTIONS, MODEL_WHITELIST, OFFICIAL_VARIANTS,
    installOfficialVariants, patchGeneratedModels, synthCatalogEntry,
    visibleFamilies, defaultKvDtype, defaultIndexerDtype, variantKey, variantOptions, pickDefaultVariant,
    activeModelConfig, activeInnerConfig, capsFromModel,
  };
})(globalThis);
