/* mem_model.js — infer-memory-visualizer 的运行时显存组成公式(激活 / HCCL / NPU graph /
 * CANN),供「显存构成」面板与引擎预算链共用,避免两处口径漂移。
 *
 *   激活取各阶段前向、采样、草稿和视觉编码的峰值，考虑保留的隐状态和视觉嵌入。
 *   HCCL 按单 rank 通信域的配置预算估计。MC2 使用硬件策略判断是否计入。
 *   NPU graph memory = 0.27 GB × graph_count ÷ 5
 *   CANN+PTA+算子 = 1 GiB
 *   Device OS = 3.5 GiB (A2/A3) 或 4.25 GiB (950PR/950DT)
 *
 * 口径依据(vllm_ascend/worker/worker.py:602-635 / 900-947):
 *   本次 KV 预算 = requested − weights − peak_activation − non_torch
 *   NPU graph 在 available_kv_cache_memory_bytes 算完之后才捕获(capture_model),
 *   因此 **不计入 KV 预算扣减**,但它实际占用 util 空间、会挤压 KV 池。
 *   日志实证(util 0.6 / 8×950DT):55.05 − 46.97 − 1.43 − 3.81 = 2.84 ≈ 2.85 GiB;
 *   若再减 3.89(NPU graph)会得到 −1.05 GiB,与日志不符。
 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const GIB = 1024 * 1024 * 1024;
  // MC2 估算采用固定缓冲深度，独立于调度槽位。
  const MC2_BUFFER_DEPTH = 64;
  const MB = 1024 * 1024;
  // 上游 visualizer 经验值:5 张 ACLGraph ≈ 0.27 GB = 0.251 GiB
  const ACLGRAPH_BASE_GIB = 0.27 * 1e9 / GIB;

  const { dget } = KVC.util || { dget: (o, k, fb) => (o && k in o ? o[k] : fb) };

  function align(v, a) { return Math.ceil(v / a) * a; }

  /** 从原始 config / profile 提取激活与显存估算所需的结构维度（含 Dense FFN 与 VL 视觉编码器）。 */
  function extractActivationDims(rawCfg, profile) {
    const raw = (rawCfg && typeof rawCfg === "object") ? rawCfg : null;
    const prof = (profile && typeof profile === "object") ? profile : null;
    const inner = (raw && KVC.util && KVC.util.innerConfig) ? KVC.util.innerConfig(raw) : (raw || prof || {});
    const hidden = Math.trunc(dget(inner, "hidden_size", null) || dget(prof, "hidden_size", null) || 0);
    const topk = Math.trunc(dget(inner, "num_experts_per_tok", null) || dget(inner, "moe_topk", null)
      || dget(inner, "num_experts_per_token", null) || dget(inner, "moe_top_k", null)
      || dget(prof, "num_experts_per_tok", null) || 0);
    const nExp = Math.trunc(dget(inner, "n_routed_experts", null) || dget(inner, "num_experts", null)
      || dget(inner, "num_local_experts", null) || dget(inner, "moe_num_experts", null)
      || dget(prof, "n_routed_experts", null) || 0);
    const intermediateSize = Math.trunc(dget(inner, "intermediate_size", null)
      || dget(prof, "intermediate_size", null) || 0);
    const vc = (raw && dget(raw, "vision_config", null)) || dget(inner, "vision_config", null) || null;
    const isVL = Boolean((KVC.common && KVC.common.isVlConfig && KVC.common.isVlConfig(raw || inner))
      || (vc && typeof vc === "object"));
    let visionHidden = 0, visionInter = 0, visionHeads = 0, visionTokens = 0;
    if (vc && typeof vc === "object") {
      visionHidden = Math.trunc(vc.hidden_size || vc.embed_dim || 1152);
      visionInter = Math.trunc(vc.intermediate_size || Math.max(4096, visionHidden * 4));
      visionHeads = Math.trunc(vc.num_heads || vc.num_attention_heads || 16);
      const patches = vc.image_size > 0 && vc.patch_size > 0
        ? Math.ceil(vc.image_size / vc.patch_size) ** 2 : 0;
      visionTokens = Math.trunc(vc.max_image_tokens || patches || 1024);
    } else if (isVL) {
      // 精简目录的 VL 模型未展开 vision_config 时按标准 ViT 规格估算 dummy forward 峰值
      visionHidden = 1152;
      visionInter = 4304;
      visionHeads = 16;
      visionTokens = 1024;
    }
    return {
      hidden, topk, nExp, intermediateSize, isVL,
      visionHidden, visionInter, visionHeads, visionTokens,
    };
  }

  /** peak activation(GiB/rank)—— 纯结构估算。
   *
   *  参照 vllm-ascend 的实测口径(worker.py:601-621: profiling 期间
   *  `torch.npu.memory_stats("allocated_bytes.all.peak")` 的增量),这里按
   *  dummy forward 的内存峰值建模:
   *
   *  ① 基础项(所有模型):2 个 hidden 残差 buffer,bf16
   *       2 × bf16_bytes(2) × hidden_size × max_num_batched_tokens
   *  ② MoE 路由项:每 token 的 top_k 专家走 dispatch/combine,
   *       4 份临时 buffer × DP × mnbts × top_k ÷ EP × hidden × bf16
   *  ③ Dense FFN 项(非 MoE 模型):SwiGLU gate/up 中间激活(按 TP 切分)
   *       2 × bf16_bytes(2) × (intermediate_size ÷ TP) × max_num_batched_tokens
   *  ④ 视觉编码器项(VL 模型):ViT dummy forward 峰值(残差 + MLP + Attention score)
   */
  function activationParts(o) {
    const hidden = Number(o && o.hidden) || 0;
    if (!hidden) return { baseBytes: 0, moeBytes: 0, ffnBytes: 0, visionBytes: 0, total: 0 };
    const topk = Number(o && o.topk) || 0;
    const isMoe = (o && o.isMoe !== undefined) ? Boolean(o.isMoe) : (topk > 0);
    const dp = Math.max(1, Math.trunc((o && o.dp) || 1));
    const tp = Math.max(1, Math.trunc((o && o.tp) || 1));
    const ep = Math.max(1, Math.trunc((o && o.ep) || tp));
    const enableEp = (o && o.enableEp !== undefined) ? Boolean(o.enableEp) : true;
    const rawMnbts = o ? o.mnbts : undefined;
    const mnbts = (rawMnbts !== undefined && rawMnbts !== null && Number.isFinite(Number(rawMnbts)))
      ? Math.max(0, Math.trunc(Number(rawMnbts))) : 8192;
    const baseBytes = 2 * 2 * hidden * mnbts;
    // 关闭 EP（enableEp=false）时无跨 DP All-to-All dispatch，每 rank 仅处理本 rank 的 mnbts token（按 TP 切分），
    // 不应再乘 DP / EP，避免 DP>1, EP=0 时激活反向膨胀 DP 倍。
    const moeBytes = topk > 0
      ? (enableEp
        ? (4 * 2 * dp * mnbts * topk / ep * hidden)
        : (4 * 2 * mnbts * topk / tp * hidden))
      : 0;
    const inter = Number(o && o.intermediateSize) || 0;
    const ffnBytes = ((!isMoe || o.hasDense) && inter > 0 && mnbts > 0)
      ? (2 * 2 * (inter / tp) * mnbts) : 0;
    const vHidden = Number(o && o.visionHidden) || 0;
    const vInter = Number(o && o.visionInter) || (vHidden > 0 ? vHidden * 4 : 0);
    const vHeads = Math.max(1, Math.trunc(Number(o && o.visionHeads) || 16));
    const vTokens = Math.max(0, Math.trunc(Number(o && o.visionTokens) || (vHidden > 0 ? 1024 : 0)));
    const visionBytes = (vHidden > 0 && vTokens > 0 && mnbts > 0)
      ? (2 * 2 * vHidden * vTokens + 2 * 2 * (vInter / tp) * vTokens
        + 2 * Math.max(1, Math.ceil(vHeads / tp)) * vTokens * vTokens)
      : 0;
    // Encoder, target FFN/routing, draft and final sampler run at different
    // times. Encoder outputs and target hidden states can outlive a phase.
    const cachedEmbeddings = visionBytes ? 2 * hidden * Math.min(mnbts, vTokens) : 0;
    // Isolate the sampler shape assumption from the concurrency solver.
    const rows = Math.min(mnbts, o.profileRows ?? 64);
    const logitsBytes = o.lastStage && o.vocab > 0 ? rows * (4 * o.vocab + 2 * hidden) : 0;
    const draftBytes = o.lastStage && o.spec > 0
      ? 2 * hidden * Math.min(mnbts, rows * (1 + o.spec)) : 0;
    const forwardBytes = baseBytes + Math.max(moeBytes, ffnBytes) + (o.workspaceBytes || 0);
    const retained = 2 * hidden * mnbts;
    const decoderPeak = Math.max(forwardBytes, retained + logitsBytes, retained + draftBytes + (o.draftWorkspaceBytes || 0));
    return {
      cachedEmbeddings, logitsBytes, draftBytes, forwardBytes, decoderPeak,
      baseBytes: baseBytes,
      moeBytes: moeBytes,
      ffnBytes: ffnBytes,
      visionBytes: visionBytes,
      total: Math.max(visionBytes, cachedEmbeddings + decoderPeak) / GIB,
    };
  }

  function activationGb(o) {
    return activationParts(o).total;
  }

  /** non-torch(GiB/rank)明细 —— 纯结构估算。
   *
   *  口径对应 vllm 的 `non_torch_memory = cuda_memory − torch_memory`
   *  (mem_utils.py:161-162),即"设备已占 − torch 已保留"。可结构化的部分只有
   *  HCCL 通信 buffer(vllm_ascend/utils.py:73-77 的常量)与 CANN 侧固定开销;
   *  驱动 / ACL runtime / 算子库等无法从配置推导。
   *
   *  HCCL buffer 常量与源码一一对应:
   *    _DEFAULT_BUFFER_SIZE   = 200 MiB  (utils.py:73)
   *    _MIN_DP_BUFFER_SIZE    = 50        (utils.py:74)
   *    DP buffer = max(⌈(DP+1)×4 B / 1 MiB⌉, 50) MiB
   *                (calculate_dp_buffer_size, utils.py:1275-1285)
   */
  function nonTorchParts(o) {
    const opts = o || {};
    const hidden = Number(opts.hidden) || 0;
    const topk = Number(opts.topk) || 0;
    const nExp = Number(opts.nExp) || 0;
    const dp = Math.max(1, Math.trunc(opts.dp || 1));
    const tp = Math.max(1, Math.trunc(opts.tp || 1));
    const isMoe = opts.isMoe !== undefined ? Boolean(opts.isMoe) : Boolean(nExp > 0);
    const enableEp = opts.enableEp !== undefined ? Boolean(opts.enableEp) : isMoe;
    const ep = isMoe ? Math.max(1, Math.trunc(opts.ep || tp)) : 1;
    const localExp = (isMoe && nExp) ? nExp / ep : 0;
    // 单位按源码:vllm_ascend/utils.py:1277-1289 的 calculate_dp_buffer_size()
    // 返回的是 **MiB 数**(ceil((dp+1)*4 B / 1 MiB),下限 50),直接作为
    // pg_options["hccl_buffer_size"] 传给 HCCL;不是"条目数 × 2 MiB"。
    const hcclDP = dp > 1
      ? (Math.max(Math.ceil((dp + 1) * 4 / MB), 50) * MB) / GIB : 0;
    // _DEFAULT_BUFFER_SIZE = 200 MiB(utils.py:73),TP/EP 组各一份(仅对应并行>1时)
    const hcclTP = tp > 1 ? (200 * MB) / GIB : 0;
    const epActive = isMoe && enableEp && ep > 1;
    const hcclEP = epActive ? (200 * MB) / GIB : 0;
    // PP and pp_broadcast are distinct HCCL groups in v0.35.0. Estimate
    // configured buffer budgets per rank, never multiply by pipeline depth.
    const hcclPP = opts.pp > 1 ? (opts.ppBufferMiB ?? (2 * 200)) * MB / GIB : 0;
    const active = epActive && opts.hasLocalMoe !== false;
    const a2 = String(opts.deviceType).toLowerCase() === "a2";
    const fused = opts.megaMoe || (opts.fusedMc2 && ep <= 32);
    // The profiling dummy run also exercises a small MC2 batch, even
    // when the full profile batch uses AllGather/AllToAll.
    const mc2 = active && !opts.lora && (fused || !a2 || (ep >= 16 && Math.floor(localExp) <= 24));
    const profileComm = !active ? "none" : opts.lora ? "AllToAll"
      : !mc2 ? "AllGather" : fused ? "Fused MC2" : "MC2";
    const hcclMC2 = !mc2 ? 0 : opts.mc2BufferMiB != null ? opts.mc2BufferMiB * MB / GIB
      : (2 * (localExp * MC2_BUFFER_DEPTH * ep * align(align(2 * hidden, 32) + 64, 512)
        + topk * MC2_BUFFER_DEPTH * align(2 * hidden, 512))) / GIB;
    const hccl = hcclDP + hcclTP + hcclEP + hcclMC2 + hcclPP;
    const cann = (opts.cannGB !== undefined && opts.cannGB !== null
      && Number.isFinite(Number(opts.cannGB)))
      ? Math.max(0, Number(opts.cannGB)) : 1.0;
    return {
      hcclPP, profileComm, hccl: hccl, hcclDP: hcclDP, hcclTP: hcclTP, hcclEP: hcclEP, hcclMC2: hcclMC2,
      cann: cann,
      // NPU graph 不计入(在 available_kv 算完后才 capture_model)
      nonTorch: hccl + cann,
    };
  }

  /** opts: { hidden, topk, nExp, dp, tp, ep, mnbts, graphCount, cannGB, isMoe, enableEp, osGB, deviceType } */
  function compute(opts) {
    if (opts === undefined) opts = {};
    const hidden = Number(opts.hidden) || 0;
    const topk = Number(opts.topk) || 0;
    const dp = Math.max(1, Math.trunc(opts.dp || 1));
    const tp = Math.max(1, Math.trunc(opts.tp || 1));
    const nExp = Number(opts.nExp) || 0;
    const isMoe = opts.isMoe !== undefined ? Boolean(opts.isMoe) : Boolean(nExp > 0);
    const enableEp = opts.enableEp !== undefined ? Boolean(opts.enableEp) : isMoe;
    const ep = isMoe ? Math.max(1, Math.trunc(opts.ep || tp)) : 1;
    const mnbts = opts.mnbts;
    // ACLGraph 张数 / CANN+PTA+算子预估:来自服务参数表单,空值回退 5 张 / 1 GiB
    const graphCount = (opts.graphCount !== undefined && opts.graphCount !== null
      && Number.isFinite(Number(opts.graphCount)))
      ? Math.max(0, Number(opts.graphCount)) : 5;
    const cannGB = (opts.cannGB !== undefined && opts.cannGB !== null
      && Number.isFinite(Number(opts.cannGB)))
      ? Math.max(0, Number(opts.cannGB)) : 1.0;

    // 与 activationParts / nonTorchParts 共用同一份公式(避免两处漂移)
    const actParts = activationParts({
      ...opts, hidden, topk, dp, tp, ep, mnbts, enableEp, isMoe,
      intermediateSize: opts.intermediateSize,
      visionHidden: opts.visionHidden,
      visionInter: opts.visionInter,
      visionHeads: opts.visionHeads,
      visionTokens: opts.visionTokens,
    });
    const activation = actParts.total;
    const ntParts = nonTorchParts({ ...opts, hidden, topk, nExp, dp, tp, ep, cannGB, isMoe, enableEp });
    const hcclDP = ntParts.hcclDP;
    const hcclTP = ntParts.hcclTP;
    const hcclEP = ntParts.hcclEP;
    const hcclMC2 = ntParts.hcclMC2;
    const hccl = ntParts.hccl;
    const aclgraph = (graphCount / 5) * ACLGRAPH_BASE_GIB;
    const cann = cannGB;
    const dev = (KVC.device && KVC.device.deviceHbmKey && KVC.device.deviceHbmKey(opts.deviceType))
      || String(opts.deviceType || "").toUpperCase();
    const md = (KVC.DATA && KVC.DATA.memoryDefaults) || {};
    const osByDev = (md.os_reserved_gb_by_device && dev && md.os_reserved_gb_by_device[dev] !== undefined)
      ? Number(md.os_reserved_gb_by_device[dev])
      : (md.os_reserved_gb !== undefined ? Number(md.os_reserved_gb) : ((dev === "950DT" || dev === "950PR") ? 4.25 : 3.5));
    const os = (opts.osGB !== undefined && opts.osGB !== null && Number.isFinite(Number(opts.osGB)))
      ? Number(opts.osGB) : osByDev;
    return {
      activation: activation,
      activationLogitsBytes: actParts.logitsBytes || 0,
      activationDraftBytes: actParts.draftBytes || 0,
      activationEncoderCacheBytes: actParts.cachedEmbeddings || 0,
      activationForwardBytes: actParts.forwardBytes || 0,
      activationDecoderPeakBytes: actParts.decoderPeak || 0,
      activationWorkspaceBytes: opts.workspaceBytes || 0,
      draftWorkspaceBytes: opts.draftWorkspaceBytes || 0,
      profileComm: ntParts.profileComm, hcclPP: ntParts.hcclPP,
      estimate: true, samplerRows: opts.lastStage ? Math.min(mnbts, opts.profileRows ?? 64) : 0,
      activationBaseBytes: actParts.baseBytes,
      activationMoeBytes: actParts.moeBytes,
      activationFfnBytes: actParts.ffnBytes,
      activationVisionBytes: actParts.visionBytes,
      hccl: hccl,
      hcclDP: hcclDP,
      hcclTP: hcclTP,
      hcclEP: hcclEP,
      hcclMC2: hcclMC2,
      mc2BufferDepth: MC2_BUFFER_DEPTH, mc2BufferMiB: opts.mc2BufferMiB,
      aclgraph: aclgraph,
      cann: cann,
      os: os,
      // 引擎预算链里的「non-torch」= HCCL + CANN(OS 由 os_reserved 单独扣)。
      // NPU graph memory 不计入:它在 KV 预算算完后才捕获(worker.py:900-909),
      // 日志实测也证实 KV = requested − weights − act − non_torch(不含 graph)。
      nonTorch: hccl + cann,
    };
  }

  KVC.memModel = { compute: compute, activationGb: activationGb,
    activationParts: activationParts, nonTorchParts: nonTorchParts,
    extractActivationDims: extractActivationDims,
    ACLGRAPH_BASE_GIB: ACLGRAPH_BASE_GIB };
})(globalThis);
