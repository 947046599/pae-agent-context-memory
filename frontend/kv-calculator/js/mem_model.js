/* mem_model.js — infer-memory-visualizer 的运行时显存组成公式(激活 / HCCL / NPU graph /
 * CANN),供「显存构成」面板与引擎预算链共用,避免两处口径漂移。
 *
 *   激活    = 2 × 2 B × hidden × max_num_batched_tokens
 *           + (MoE 时) 4 × 2 B × DP × mnbts × top_k ÷ EP × hidden
 *   HCCL    = max(⌈(DP+1)×4÷1MiB⌉, 50) × 2 MiB + 800 MiB + MC2
 *   NPU graph memory = 0.27 GB × graph_count ÷ 5
 *   CANN+PTA+算子 = 1 GiB
 *   Device OS = 4.25 GiB(仅显存构成展示;引擎预算链仍用名义 OS 预留)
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
  const MB = 1024 * 1024;
  // 上游 visualizer 经验值:5 张 ACLGraph ≈ 0.27 GB = 0.251 GiB
  const ACLGRAPH_BASE_GIB = 0.27 * 1e9 / GIB;

  function align(v, a) { return Math.ceil(v / a) * a; }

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
   *
   *  已知低估:实测(DSV4-Flash 8×950DT util0.6)1.43 GiB vs 公式 1.02 GiB,
   *  差额来自 attention workspace / compressor / indexer / 算子对齐 padding,
   *  这些不随配置线性变化,不做经验系数拟合(避免又引入日志校准)。
   */
  function activationParts(o) {
    const hidden = Number(o && o.hidden) || 0;
    if (!hidden) return { baseBytes: 0, moeBytes: 0, total: 0 };
    const topk = Number(o && o.topk) || 0;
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
    return { baseBytes: baseBytes, moeBytes: moeBytes, total: (baseBytes + moeBytes) / GIB };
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
   *    DP buffer = max(⌈(DP+1)×4 B / 1 MiB⌉, 50) × 2 MiB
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
    const maxBS = Number(opts.maxBS) || 0;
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
    const hcclMC2 = epActive
      ? (2 * (localExp * maxBS * ep * align(align(2 * hidden, 32) + 64, 512)
        + topk * maxBS * align(2 * hidden, 512))) / GIB : 0;
    const hccl = hcclDP + hcclTP + hcclEP + hcclMC2;
    const cann = (opts.cannGB !== undefined && opts.cannGB !== null
      && Number.isFinite(Number(opts.cannGB)))
      ? Math.max(0, Number(opts.cannGB)) : 1.0;
    return {
      hccl: hccl, hcclDP: hcclDP, hcclTP: hcclTP, hcclEP: hcclEP, hcclMC2: hcclMC2,
      cann: cann,
      // NPU graph 不计入(在 available_kv 算完后才 capture_model)
      nonTorch: hccl + cann,
    };
  }

  /** opts: { hidden, topk, nExp, dp, tp, ep, mnbts, maxBS, graphCount, cannGB, isMoe, enableEp, osGB, deviceType } */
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
    const maxBS = Number(opts.maxBS) || 0;
    // ACLGraph 张数 / CANN+PTA+算子预估:来自服务参数表单,空值回退 5 张 / 1 GiB
    const graphCount = (opts.graphCount !== undefined && opts.graphCount !== null
      && Number.isFinite(Number(opts.graphCount)))
      ? Math.max(0, Number(opts.graphCount)) : 5;
    const cannGB = (opts.cannGB !== undefined && opts.cannGB !== null
      && Number.isFinite(Number(opts.cannGB)))
      ? Math.max(0, Number(opts.cannGB)) : 1.0;

    // 与 activationParts / nonTorchParts 共用同一份公式(避免两处漂移)
    const actParts = activationParts({ hidden, topk, dp, tp, ep, mnbts, enableEp });
    const activation = actParts.total;
    const ntParts = nonTorchParts({ hidden, topk, nExp, dp, tp, ep, maxBS, cannGB, isMoe, enableEp });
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
      activationBaseBytes: actParts.baseBytes,
      activationMoeBytes: actParts.moeBytes,
      hccl: hccl,
      hcclDP: hcclDP,
      hcclTP: hcclTP,
      hcclEP: hcclEP,
      hcclMC2: hcclMC2,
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
    ACLGRAPH_BASE_GIB: ACLGRAPH_BASE_GIB };
})(globalThis);
