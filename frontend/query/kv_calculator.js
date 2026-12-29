/* kv_calculator.js — KV 计算器查询桥(get_context / estimate / apply)。
 * 查询层文件。计算仍走页内 KVC.evaluate;本文件只暴露给 PA.query.register('memory')。
 * get_context/estimate 只读;apply 读取数据(显式参数 + Profiling 上下文)并
 * 传输给页内计算器预填表单、触发 kvcache 分析(页面可见),同时同步返回结果。
 */
(function (global) {
  "use strict";

  function mergeOverrides(input, args, app) {
    if (!args || typeof args !== "object") return input;
    args = global.KVC?.common?.runtimeInput?.(args) ?? args;
    input = Object.assign({}, input);
    var serving = Object.assign({}, input.serving || {});
    var deviceChanged = args.device_type && args.device_type !== input.device_type;
    var topologyChanged = deviceChanged || args.tp != null || args.num_npus != null
      || args.pp != null || args.pipeline_parallel_size != null || args.dp != null;
    if (args.weight_repo && args.weight_repo !== input.weight_repo) {
      throw new Error("当前权重仓库不匹配，请用 apply 切换 weight_repo");
    }
    if (args.quantization && args.quantization !== input.quantization) {
      throw new Error("当前权重与 " + args.quantization + " 不匹配，请用 apply 切换权重仓库");
    }
    if (args.expert_dtype && args.expert_dtype !== input.expert_dtype) {
      throw new Error("专家精度与当前权重仓库不匹配");
    }
    if (deviceChanged) {
      input.device_type = String(args.device_type);
      if (input.model === "GLM-5.3-Flash" && !input.manual_kv_dtype && input.weight_repo
          && global.KVC?.catalog?.defaultKvDtype) {
        input.kv_cache_dtype = global.KVC.catalog.defaultKvDtype(input.device_type, input.weight_repo);
      }
      if (input.model === "GLM-5.3-Flash" && !input.manual_indexer_dtype && input.weight_repo
          && global.KVC?.catalog?.defaultIndexerDtype) {
        input.indexer_kv_dtype = global.KVC.catalog.defaultIndexerDtype(input.device_type, input.weight_repo);
      }
      if (!input.manual_hbm) delete input.npu_hbm_override_gb;
    }
    for (const k of ["num_npus", "input_len", "output_len", "npu_hbm_override_gb", "kv_cache_memory_gb"]) {
      if (args[k] != null) input[k] = Number(args[k]);
    }
    if (args.attention_config?.backend != null) input.attention_backend = args.attention_config.backend;
    if (args.attention_config?.indexer_kv_dtype != null) input.indexer_kv_dtype = args.attention_config.indexer_kv_dtype;
    if (args.compilation_config != null) delete input.aclgraph_count;
    for (const k of [...(global.KVC?.common?.runtimeFields || []), "aclgraph_count", "kv_cache_dtype", "indexer_kv_dtype", "hbm_is_visible", "enable_chunked_prefill", "shared_kv_backing", "enable_dsa_cp", "pp_stage_weights_gb"]) {
      if (args[k] != null) input[k] = args[k];
    }
    for (const k of ["tp", "max_model_len", "max_num_seqs", "max_num_batched_tokens",
      "gpu_memory_utilization", "num_speculative_tokens", "block_size", "async_scheduling_depth"]) {
      if (args[k] != null) serving[k] = Number(args[k]);
    }
    if (args.async_scheduling != null) serving.async_scheduling = args.async_scheduling;
    for (const k of ["async_scheduling", "async_scheduling_depth", "num_speculative_tokens", "block_size"]) {
      // Keep a flat value in sync if the base also contains a native config.
      if (args[k] != null) input[k] = serving[k];
    }
    for (const k of ["spec_method", "speculative_config", "cache_config"]) {
      if (args[k] != null) input[k] = args[k];
    }
    const ppSize = global.KVC.pp.size(args, global.KVC.pp.size(serving));
    delete serving.pp;
    if (ppSize !== (serving.pipeline_parallel_size ?? 1)) delete serving.pp_layer_partition;
    serving.pipeline_parallel_size = ppSize;
    if (args.pp_layer_partition != null) serving.pp_layer_partition = args.pp_layer_partition;
    if (topologyChanged) {
      const dev = global.KVC.device;
      const dies = dev.diesPerCard(dev.normalizeDeviceFamily(input.device_type));
      // Legacy TP-only estimates keep the card budget. PP edits keep DP fixed.
      const cards = args.num_npus ?? (args.dp == null && args.pp == null &&
        args.pipeline_parallel_size == null && ppSize === 1 ? input.num_npus : null);
      const topo = global.KVC.pp.topology({
        tp: serving.tp, pp: ppSize, num_npus: cards,
        dp: args.dp ?? (cards == null ? serving.dp : null),
      }, dies);
      serving.dp = topo.dp;
      input.num_npus = topo.num_npus;
    }
    if (args.ep != null && args.ep !== "") {
      serving.enable_expert_parallel = Number(args.ep) !== 0;
      serving.ep = serving.enable_expert_parallel ? Number(args.ep) : (serving.tp || 1);
    } else if (topologyChanged) {
      if (serving.enable_expert_parallel === false) serving.ep = serving.tp;
      else if (app?.state?.epAuto) delete serving.ep;
    }
    input.serving = serving;
    // chat 模板：仅当同时给出「原始」input_len 时启用（引擎会 +83/+4）。
    // 表单的 input_len 已折算过模板增量，单独传 chat_template 会重复加，故忽略。
    if (args.chat_template && args.input_len != null) {
      input.chat_template = String(args.chat_template);
    }
    // 并行或 spec 参数覆盖时，从已缓存 checkpoint 张量重切片得到对应每卡权重
    const reslice = topologyChanged || args.spec_method != null || args.ep != null || args.num_speculative_tokens != null ||
      args.enable_dsa_cp != null || args.pp_layer_partition != null;
    if (reslice && !args.pp_stage_weights_gb) delete input.pp_stage_weights_gb;
    if (reslice && !args.pp_stage_weights_gb && app && (app.resliceCachedWeights || app.resliceCachedWeightGb)) {
      const dev = global.KVC.device;
      const tp = serving.tp || 1;
      const pp = serving.pipeline_parallel_size || 1;
      const world = input.num_npus * dev.diesPerCard(input.device_type);
      const dp = serving.dp ?? world / (tp * pp);
      const ep = serving.ep || (serving.enable_expert_parallel === false ? tp : dp * tp);
      const opts = {tp, ep, pp, enableEp: serving.enable_expert_parallel !== false, partition: serving.pp_layer_partition,
        num_speculative_tokens: serving.num_speculative_tokens, spec_method: input.spec_method, enable_dsa_cp: input.enable_dsa_cp};
      const weights = app.resliceCachedWeights ? app.resliceCachedWeights(opts)
        : {total: app.resliceCachedWeightGb(opts)};
      if (!Number.isFinite(weights?.total) || weights.total <= 0) throw new Error("权重重分片失败，无法沿用原权重");
      input.checkpoint_weight_gb_per_npu = weights.total;
      if (weights.stages) input.pp_stage_weights_gb = weights.stages;
    }
    return input;
  }

  function slim(result, input, error) {
    if (error) return { error: String(error), phase: "evaluate" };
    if (!result) return { error: "尚未完成计算", phase: "empty" };
    var c = result.combinations && result.combinations[0];
    if (!c) return { error: "计算结果为空", phase: "empty" };
    var serving = (input && input.serving) || {};
    var dp = Math.max(1, Math.trunc(c.dp || 1));
    var ec = c.effective_concurrency || null;
    var sw0 = (ec && Array.isArray(ec.sweep) && ec.sweep.length) ? ec.sweep[0] : null;
    var mnsPerRank = Math.max(1, Math.trunc((c.runtime_meta && c.runtime_meta.mns_per_rank) || result.max_num_seqs || 64));
    var mnsTotal = (ec && ec.max_num_seqs != null) ? Math.trunc(ec.max_num_seqs) : (mnsPerRank * dp);
    var blocksFitPerRank = (c.runtime_meta && c.runtime_meta.blocks_fit_per_rank != null)
      ? Math.max(0, Math.trunc(c.runtime_meta.blocks_fit_per_rank))
      : (sw0 ? Math.max(0, Math.floor((Number(sw0.raw_concurrency) || 0) / dp)) : Math.floor((c.max_concurrency_memory || 0) / dp));
    var memoryTotal = c.max_concurrency_memory === null ? null : blocksFitPerRank * dp;
    if (memoryTotal === null) blocksFitPerRank = null;
    var effectiveTotal = sw0 && sw0.effective_concurrency != null
      ? Math.trunc(sw0.effective_concurrency)
      : memoryTotal;
    var steadyEndTotal = (sw0 && sw0.steady_end_concurrency != null)
      ? Math.trunc(sw0.steady_end_concurrency) : effectiveTotal;
    var admissionWave1Total = (sw0 && sw0.admission_wave1_concurrency != null)
      ? Math.trunc(sw0.admission_wave1_concurrency) : effectiveTotal;
    return {
      ok: true,
      caliber: "estimate",
      feasibility: c.runtime_meta?.feasibility,
      warnings: c.runtime_meta?.warnings || [],
      assumptions: {
        model: input && input.model,
        weight_repo: input?.weight_repo,
        kv_cache_dtype: c.runtime_meta?.kv_cache_dtype || input?.kv_cache_dtype || "auto",
        indexer_kv_dtype: c.runtime_meta?.indexer_kv_dtype,
        attention_backend: input?.attention_backend ?? input?.attention_config?.backend ?? "auto",
        graph_source: c.mem_components?.graphSource,
        profile_comm: c.mem_components?.profileComm,
        sampler_rows: c.mem_components?.samplerRows,
        async_scheduling: input?.async_scheduling ?? serving.async_scheduling ?? true,
        quantization: input && input.quantization,
        device_type: input && input.device_type,
        num_npus: input && input.num_npus,
        tp: serving.tp, dp: c.dp, pp: c.pipeline_parallel_size || 1,
        pipeline_parallel_size: c.pipeline_parallel_size || 1,
        pp_layer_partition: c.pp_layer_partition,
        input_len: input && input.input_len,
        input_len_effective: result.input_len,
        chat_template: (input && input.chat_template) || "none",
        chat_template_calibrated: result.chat_template_calibrated !== false,
        output_len: input && input.output_len,
        max_model_len: result.max_model_len,
        gpu_memory_utilization: serving.gpu_memory_utilization,
      },
      combo: { dp: c.dp, tp: c.tp, ep: c.ep, pp: c.pipeline_parallel_size || 1, label: c.label },
      gib: {
        npu_hbm: result.npu_hbm_gb,
        os_reserved: c.os_reserved_gb,
        free_hbm: c.free_hbm_gb,
        vllm_budget: c.vllm_budget_gb,
        weight_per_rank: c.weight_per_npu_gb,
        peak_activation: c.peak_activation_gb,
        non_torch: c.non_torch_gb,
        npu_graph: c.npu_graph_gb,
        hccl_gb: c.mem_components?.hccl,
        hccl_pp_gb: c.mem_components?.hcclPP,
        budget_per_rank: c.budget_per_npu_gb,
        auto_budget: c.runtime_meta?.auto_budget_gib,
        available_kv: c.available_kv_gb,
      },
      pool: {
        tokens: c.kv_cache_size,
        num_blocks: c.num_blocks,
        usable_blocks: c.num_blocks > 0 ? c.num_blocks - 1 : 0,
        block_size: c.block_size,
        bytes_per_block: c.bytes_per_block,
        kv_bytes_per_token: c.runtime_meta?.rank_page_bytes_per_token,
        logical_bytes_per_token: result.kv_bytes_per_token,
        allocated_bytes: c.runtime_meta?.allocated_bytes,
        physical_bytes_per_block: c.runtime_meta?.physical_bytes_per_block,
        pp_pool_binding_stage: c.runtime_meta?.pp_pool_binding_stage,
        pp_binding_stage: c.pp_binding_stage,
        pp_stages: c.pp_stages,
        pp_stage_weights_gb: c.pp_stage_weights_gb,
        stage_weight_source: c.runtime_meta?.stage_weight_source,
        pp_pool_binding_stages: c.pp_pool_binding_stages,
        pp_prefill_binding_stages: c.pp_prefill_binding_stages,
        pp_decode_binding_stages: c.pp_decode_binding_stages,
        pp_failed_stages: c.pp_failed_stages,
        planner_bytes: c.runtime_meta?.planner_bytes,
        single_max_tokens: c.single_max_tokens,
      },
      concurrency: {
        effective: effectiveTotal,
        effective_per_rank: effectiveTotal == null ? null : Math.floor(effectiveTotal / dp),
        steady_end: steadyEndTotal,
        admission_wave1: admissionWave1Total,
        memory: memoryTotal,
        memory_per_rank: blocksFitPerRank,
        vllm: c.max_concurrency_vllm,
        max_model_len_vllm: c.max_concurrency_vllm,
        typical: c.max_concurrency_typical,
        max_num_seqs: mnsTotal,
        max_num_seqs_per_rank: mnsPerRank,
        blocks: {
          admission_required: sw0 && sw0.admission_required_blocks != null ? sw0.admission_required_blocks : (c.admission_required_blocks || c.transient_blocks_runtime || c.per_request_blocks || 0),
          peak_held: sw0 && sw0.peak_held_blocks != null ? sw0.peak_held_blocks : (c.peak_held_blocks_per_request || c.per_request_blocks || 0),
          end_held: sw0 && (sw0.running_held_blocks != null || sw0.steady_blocks != null)
            ? (sw0.running_held_blocks != null ? sw0.running_held_blocks : sw0.steady_blocks)
            : (c.running_held_blocks_per_request || c.steady_blocks_per_request || c.per_request_blocks || 0),
          start_held: sw0 && sw0.start_held_blocks != null ? sw0.start_held_blocks : (c.start_held_blocks_per_request || 0),
          sawtooth_delta: sw0 && sw0.sawtooth_delta != null ? sw0.sawtooth_delta : (c.sawtooth_delta || 0),
        },
        prefill: (c.pd_concurrency && c.pd_concurrency.prefill) ? {
          total: c.pd_concurrency.prefill.total_concurrency,
          per_rank: c.pd_concurrency.prefill.blocks_fit_per_rank,
          admission_blocks: c.pd_concurrency.prefill.admission_required_blocks,
          resident_blocks: c.pd_concurrency.prefill.resident_held_blocks,
          single_max_tokens: c.pd_concurrency.prefill.single_max_tokens,
        } : null,
        decode: (c.pd_concurrency && c.pd_concurrency.decode) ? {
          total: c.pd_concurrency.decode.total_concurrency,
          per_rank: c.pd_concurrency.decode.blocks_fit_per_rank,
          remote_adm_blocks: c.pd_concurrency.decode.remote_adm_blocks,
          peak_held_blocks: c.pd_concurrency.decode.peak_held_blocks,
          token_budget_ref_per_rank: c.pd_concurrency.decode.token_budget_cap_per_rank,
          single_max_tokens: c.pd_concurrency.decode.single_max_tokens,
        } : null,
      },
    };
  }

  function readServicelog(app) {
    if (app && typeof app.readServicelog === "function") {
      try { return app.readServicelog() || { ready: false, params: null }; }
      catch (e) { return { ready: false, params: null }; }
    }
    return { ready: false, params: null };
  }

  function expose() {
    var app = global.KVC && global.KVC.app;
    var evaluate = global.KVC && global.KVC.evaluate;
    if (!app || !evaluate) return false;
    global.PA = global.PA || {};
    var api = {
      get_context: function () {
        var st = app.state || {};
        var input = null;
        try { input = app.buildEffInput(); } catch (e) { input = null; }
        var serving = (input && input.serving) || {};
        var c = st.result?.combinations?.[0];
        return {
          model: (st.currentModel && st.currentModel.name) || (input && input.model) || null,
          quantization: input && input.quantization,
          weight_repo: input?.weight_repo,
          kv_cache_dtype: input?.kv_cache_dtype || "auto",
          indexer_kv_dtype: input?.indexer_kv_dtype || "auto",
          attention_backend: input?.attention_backend ?? input?.attention_config?.backend ?? "auto",
          enforce_eager: input?.enforce_eager ?? input?.serving?.enforce_eager ?? false,
          async_scheduling: serving.async_scheduling ?? true,
          device_type: input && input.device_type,
          num_npus: input && input.num_npus,
          tp: serving.tp, dp: serving.dp, ep: serving.enable_expert_parallel === false ? 0 : serving.ep,
          pp: serving.pipeline_parallel_size || 1, pipeline_parallel_size: serving.pipeline_parallel_size || 1,
          pp_layer_partition: c?.pp_layer_partition ?? serving.pp_layer_partition,
          ...(c?.pp_stages ? {
            pp_binding_stage: c.pp_binding_stage,
            pp_pool_binding_stages: c.pp_pool_binding_stages,
            pp_prefill_binding_stages: c.pp_prefill_binding_stages,
            pp_decode_binding_stages: c.pp_decode_binding_stages,
            pp_failed_stages: c.pp_failed_stages,
          } : {}),
          input_len: input && input.input_len,
          output_len: input && input.output_len,
          error: st.error || null,
          hasResult: !!st.result,
          profiling: st.profiling || null,
          servicelog: readServicelog(app) || { ready: false, params: null },
        };
      },
      estimate: function (args) {
        var st = app.state || {};
        if (st.weightStatus === "loading") return { error: "权重清单加载中", phase: "weight_loading" };
        var input;
        try { input = JSON.parse(JSON.stringify(app.buildEffInput())); }
        catch (e) { return { error: e.message || "表单未就绪", phase: "form" }; }
        try {
          input = mergeOverrides(input, args, app);
          var result = evaluate.evaluateFromConfig(input, {});
          return slim(result, input, null);
        } catch (e) {
          return slim(null, input, (e && e.message) || e);
        }
      },
      /* 读取相关数据并传输给计算器:kvcache 分析在页面上真实执行(表单预填 + 重算), */
      apply: function (args) {
        var st = app.state || {};
        args = (args && typeof args === "object") ? args : {};
        var data = {};
        var prof = st.profiling || null;
        var useProfiling = args.from === "profiling" || args.source === "profiling"
          || (Object.keys(args).length === 0 && prof);
        if (useProfiling && prof) {
          data.modelId = prof.modelId;
          data.dp = prof.dp;
          data.tp = prof.tp;
          data.pp = prof.pp ?? prof.pipeline_parallel_size;
          data.ep = prof.ep;
          data.pp_layer_partition = prof.pp_layer_partition;
          data.source = prof.source || "profiling";
        }
        if (args.from === "servicelog" || args.source === "servicelog") {
          var logCtx = readServicelog(app);
          if (logCtx && logCtx.ready && logCtx.params) {
            if (logCtx.params.pp != null && logCtx.params.pp !== data.pp) delete data.pp_layer_partition;
            if (logCtx.params.num_npus != null && logCtx.params.dp == null) delete data.dp;
            Object.keys(logCtx.params).forEach(function (k) { data[k] = logCtx.params[k]; });
            if (logCtx.name) data.name = logCtx.name;
            if (logCtx.slot) data.slot = logCtx.slot;
            data.source = (useProfiling && prof) ? "servicelog+profiling" : "servicelog";
          }
        }
        if (args.num_npus != null && args.dp == null) delete data.dp;
        if (args.pp != null || args.pipeline_parallel_size != null) {
          delete data.pp;
          delete data.pp_layer_partition;
        }
        Object.keys(args).forEach(function (k) { data[k] = args[k]; });
        var modelHit = true;
        try { modelHit = app.applyData(data, { incremental: !data.source && !args.from }); }
        catch (e) { return { error: "预填失败:" + ((e && e.message) || e), phase: "prefill" }; }
        if (data.modelId && !modelHit) {
          return { error: "模型不在内置库:" + data.modelId + "(可在页面粘贴 config.json 后重试)", phase: "model" };
        }
        // 立即同步驱动一次 recompute（命中缓存则当场就绪，未命中则立刻开始权重读取）
        if (typeof app.recompute === "function") app.recompute();
        if (st.weightStatus === "loading") {
          return {
            error: "正在从 ModelScope 读取权重清单，请稍后重试 get_context / estimate",
            phase: "weight_loading",
          };
        }
        var input;
        try { input = JSON.parse(JSON.stringify(app.buildEffInput())); }
        catch (e) { return { error: e.message || "表单未就绪", phase: "form" }; }
        try {
          input = mergeOverrides(input, args, app);
          var result = evaluate.evaluateFromConfig(input, {});
          return slim(result, input, null);
        } catch (e) {
          return slim(null, input, (e && e.message) || e);
        }
      },
    };
    global.PA.memory = api;
    var bus = global.PA.query;
    if (bus && typeof bus.register === "function") bus.register("memory", api);
    try {
      var pbus = typeof window !== "undefined" && window.parent && window.parent !== window
        && window.parent.PA && window.parent.PA.query;
      if (pbus && typeof pbus.register === "function") pbus.register("memory", api);
    } catch (e) { /* 独立打开或宿主尚未加载 */ }
    return true;
  }

  function start() {
    expose();
  }
  if (typeof document !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { expose: expose, mergeOverrides: mergeOverrides, slim: slim };
  }})(typeof globalThis !== "undefined" ? globalThis : window);
