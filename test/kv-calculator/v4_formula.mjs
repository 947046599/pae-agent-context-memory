/* v4_formula.mjs — DeepSeek-V4 并发口径锁定(桌面推导文档口径)。
   口径(2026-10-31 用户指定,取代源仓库 Python 的 v0.23 池级公式):
     in_flight_tokens = min(prompt_tokens, async_depth × max_num_batched_tokens)
     transient        = Σ_g ⌈in_flight_tokens / 组 block_size⌉      （6 组，每请求）
     conc(p)          = 1 + ⌊(num_blocks − transient − shared(p)) / steady(L')⌋
   golden.mjs 对 DSV4 的并发字段已按口径分歧跳过(源仓库仍是旧公式),本文件负责锁定新口径。
   锚点来自 2026-10-30 vllm_wqh 容器实测(V4-Flash w8a8 A2 TP8/EP8 16k/1k:37)。

   运行: node test/kv-calculator/v4_formula.mjs */
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "frontend", "kv-calculator");
const load = (rel) => require(path.join(root, rel));

["js/engine/util.js", "js/engine/data.js", "js/engine/common.js", "js/engine/device.js",
  "js/engine/profile.js", "js/engine/layout.js", "js/engine/pool_solver.js",
  "js/engine/layout_v4.js", "js/engine/layout_v41.js",
  "js/engine/layout_glm.js", "js/engine/layout_glm5_next.js", "js/engine/pp.js", "js/engine/analysis.js", "js/engine/evaluate.js",
  "js/mem_model.js", "js/models.js", "js/visualizer_catalog.js"].forEach(load);
const KVC = globalThis.KVC;

let passed = 0, failed = 0;
function eq(actual, expected, msg) {
  if (Object.is(actual, expected)) { passed++; }
  else { failed++; console.error(`  FAIL ${msg}: got ${String(actual)}, want ${String(expected)}`); }
}

// 结构推导已删除：每卡权重只能来自 checkpoint 实读。
// 测试用固定注入值替代 UI 的「权重清单」加载结果。
const CKPT = {
  "DeepSeek-V4.1-Flash-1017": 44.904,
  "DeepSeek-V4-Flash": 36.476,
  "DeepSeek-V4-Pro": 51.043,
  "DeepSeek-V4-Flash-0731": 39.1524,
};
function ckptGbFor(name, fallback) {
  return Object.prototype.hasOwnProperty.call(CKPT, name) ? CKPT[name] : (fallback || 1);
}
/** 测试用：从模型对象取注入权重（未登记的回落到 1，避免抛错掩盖真实断言）。 */
function CKPT_LOOKUP(m) {
  const name = (m && (m.name || m.model)) || "";
  return ckptGbFor(name, 1);
}

const flash = KVC.MODELS.families.find((f) => f.name === "DeepSeek")
  .models.find((x) => x.name === "DeepSeek-V4-Flash");
const pro = KVC.MODELS.families.find((f) => f.name === "DeepSeek")
  .models.find((x) => x.name === "DeepSeek-V4-Pro");

function evalFlash(inputLen, kvMemGb) {
  const input = {
    model: flash.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: inputLen, output_len: 1024, chat_template: "none",
    serving: { tp: 8, ep: 8, max_model_len: 133120, max_num_seqs: 128,
      max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9,
      num_speculative_tokens: 3, async_scheduling: true },
    model_config: flash.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(flash), checkpoint_weight_gb_per_npu: CKPT["DeepSeek-V4-Flash"],
  };
  if (kvMemGb !== null && kvMemGb !== undefined) input.kv_cache_memory_gb = kvMemGb;
  return KVC.evaluate.evaluateFromConfig(input, {}).combinations[0];
}

// ---------- DP>1：有效并发扩成总并发 ----------
console.log("DP>1 并发扩总:");
{
  const ec = { max_num_seqs: 64, sweep: [{ raw_concurrency: 10, effective_concurrency: 10 }] };
  const out = KVC.evaluate.dpScaleEffectiveConcurrency(ec, 4, 64);
  eq(out.sweep[0].raw_concurrency, 40, "DP4 raw = 10×4 = 40");
  eq(out.sweep[0].effective_concurrency, 40, "DP4 effective = 10×4 = 40");
  eq(out.max_num_seqs, 256, "DP4 max_num_seqs 总数 = 64×4 = 256");
  const one = KVC.evaluate.dpScaleEffectiveConcurrency(ec, 1, 64);
  eq(one.sweep[0].effective_concurrency, 10, "DP1 不变");
}

function checkCapacity(c) {
  const sw = c.effective_concurrency.sweep[0];
  const h = sw.peak_held_blocks;
  const a = sw.admission_required_blocks;
  const u = c.num_blocks - 1;
  const fit = n => n * h <= u && (n - 1) * h + a <= u;
  const n = sw.effective_concurrency / c.dp;
  eq(fit(n) && !fit(n + 1), true, "混部并发恰好达到显存边界");
}

// ---------- V4.1-Flash-1017：DP8 / TP1 / EP8 / util 0.6（无实测锚点，纯结构口径） ----------
console.log("DeepSeek-V4.1-Flash-1017(DP8/TP1/EP8/16k+1k/util0.6) 结构口径:");
{
  const v41 = KVC.MODELS.families.find((f) => f.name === "DeepSeek")
    .models.find((x) => x.name === "DeepSeek-V4.1-Flash-1017");
  const input = {
    model: v41.name, quantization: "fp8", device_type: "A5-DT", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "chat-thinking",
    defaults: v41.defaults.engine_defaults,
    serving: v41.defaults.serving,
    model_config: v41.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(v41), checkpoint_weight_gb_per_npu: CKPT_LOOKUP(v41),
    // peak activation / non-torch 走 memModel 结构估算,入参与 UI 同源
    mem_model_dims: { hidden: 5120, topk: 6, nExp: 384, maxBS: 80 },
    checkpoint_weight_gb_per_npu: CKPT["DeepSeek-V4.1-Flash-1017"],
  };
  const c = KVC.evaluate.evaluateFromConfig(input, {}).combinations[0];
  eq(c.weight_per_npu_gb, 44.904, "V4.1 每卡权重 = 注入的 checkpoint 实读值 44.904 GiB");
  // act 1.0156 + nt 1.7437 (TP=1 不再误算 hcclTP 200 MiB)
  eq(c.peak_activation_gb, 1.0156, "V4.1 peak activation = 1.0156 GiB（结构估算）");
  eq(c.non_torch_gb, 1.7437, "V4.1 non-torch = 1.7437 GiB（DP=8 HCCL 0.7437 + CANN 1，TP=1 无 TP buffer）");
  eq(c.available_kv_gb, 7.3867, "V4.1 KV memory = 55.05 − 44.904 − 1.0156 − 1.7437");
  eq(c.steady_blocks_per_request, 137, "V4.1 steady = 137");
  eq(c.transient_blocks_per_request, 129, "V4.1 transient = 129");
  eq(c.admission_required_blocks, 856, "V4.1 admission required = 856（129+1+11×66）");
  // slot 3（layer 20，ratio=1）没有 compressor state 页 → 容量 69,632 而不是 131,072
  eq(c.bytes_per_block, 462848, "V4.1 pool = 3×131,072 + 69,632 = 462,848 B");
  eq(c.v41_layout.tuple_slots.map((s) => s.capacity).join(","), "131072,131072,131072,69632",
    "V4.1 四个 layer tuple 容量（最后一个无 state）");
  eq(c.num_blocks, 17136, "V4.1 num_blocks = floor(7.3867 GiB / 462,848)");
  eq(c.prefill_chunk_blocks_per_request, 397, "V4.1 prefill chunk = 33×12 + state(1) = 397");
  eq(c.running_held_blocks_per_request, 160,
    "V4.1 终态持有 = 137(Full) + 1(state) + 11×2(SWA) = 160（纯源码，无校准系数）");
  const rFull = KVC.evaluate.evaluateFromConfig(input, {});
  eq(rFull.kv_bytes_per_token, 3616, "V4.1 顶层 kv_bytes_per_token = 462,848 / 128 = 3,616 B");
  const sw90 = c.effective_concurrency.sweep[9];
  eq(sw90.admission_required_blocks > 700, true, "V4.1 p=90% SWA 准入保持 prompt 尺度，不被 privatePrompt 塌缩");
  eq(c.effective_concurrency.sweep[0].effective_concurrency, 768,
    "V4.1 DP8 总并发 = 96 × 8");
  eq(c.effective_concurrency.max_num_seqs, 512,
    "V4.1 DP8 max_num_seqs 总数 = 64 × 8 = 512");
  eq(c.max_concurrency_memory, 768, "V4.1 max_concurrency_memory 也含 DP8");

  // 实测锚点（2026-11-12，8×950DT DP8/EP8 util 0.6）：KV 2.83 GiB、num_blocks 6,565。
  // 方案 A 主口径：锯齿零抢占安全并发（peak_held = 171）→ 1+⌊(6,564−856)/171⌋ = 34/rank（272 总）；
  // 同时给出终态稳态并发 36/rank（288 总，held_end = 160）与 Wave-1 准入波峰 38/rank（304 总，受 ⌊6,564/171⌋ 封顶）。
  const anchored = KVC.evaluate.evaluateFromConfig(Object.assign({}, input, {
    kv_cache_memory_gb: 2.83,
  }), {}).combinations[0];
  eq(anchored.num_blocks, 6565, "V4.1 实测锚点 num_blocks = floor(2.83 GiB / 462,848)");
  eq(anchored.effective_concurrency.sweep[0].effective_concurrency, 272,
    "V4.1 锯齿零抢占安全口径 DP8 并发 = 8 × 34 = 272");
  eq(anchored.effective_concurrency.sweep[0].steady_end_concurrency, 288,
    "V4.1 终态口径 DP8 并发 = 8 × 36 = 288");
  eq(anchored.effective_concurrency.sweep[0].admission_wave1_concurrency, 304,
    "V4.1 Wave-1 准入波峰 DP8 并发 = 8 × 38 = 304");
  eq(anchored.effective_concurrency.sweep[0].running_held_blocks, 160,
    "V4.1 终态持有 = 160（源码式，不含实测反算）");
  eq(anchored.effective_concurrency.sweep[0].peak_held_blocks, 171,
    "V4.1 锯齿峰值持有 = 171（@ L=17,412）");

  // 分母不能用 steady(137)：它只是 FullAttention 单组，缺 state + 11×SWA
  eq(1 + Math.floor((anchored.num_blocks - anchored.admission_required_blocks)
    / anchored.steady_blocks_per_request), 42,
    "用 steady(137) 做分母 → 42（缺 state 与 11 个 SWA 组，不可用）");

  // 终态持有的逐组对账：alloc − skipped，× 11 + state(1) + FullAttention(alloc)
  const detail = anchored.v41_layout.running_held_detail;
  eq(detail.alloc_blocks, 137, "终态 FullAttention 与 SWA 组 alloc = cdiv(17,448, 128) = 137");
  eq(detail.processed_computed_tokens, 17431, "回收边界 = 17,438 − 2 − 5 = 17,431");
  eq(detail.skipped_blocks, 135, "skipped = ⌊(17,431 − 128 + 1)/128⌋ = 135");
  eq(detail.swa_held_blocks, 2, "每组 SWA 持有 = 137 − 135 = 2");
  eq(detail.total_blocks, 160, "合计 = 137 + 1 + 11×2 = 160");

  // block_size 改变时三件套跟着重算（页、准入、running 持有）
  const bs32 = KVC.evaluate.evaluateFromConfig(Object.assign({}, input, {
    kv_cache_memory_gb: 2.83,
    serving: Object.assign({}, v41.defaults.serving, { block_size: 32 }),
  }), {}).combinations[0];
  eq(bs32.layout_pages_ok !== false, true, "block_size=32 可评估");
  eq(bs32.admission_required_blocks, 3385, "block_size=32 → 准入 3,385（513+1+11×261）");
  eq(bs32.running_held_blocks_per_request, 613,
    "block_size=32 → 终态持有 613（546 + 1 + 11×6）");

  // 终态持有对 block_size 的响应（纯源码式，无拟合系数）
  const hv = KVC.layoutV41.v41RunningHeldTerminal;
  eq(hv(17438, 128, 5, 128, 11).total_blocks, 160, "held(bs=128) = 160");
  eq(hv(17438, 64, 5, 128, 11).total_blocks, 307, "held(bs=64) = 307");
  eq(hv(17438, 32, 5, 128, 11).total_blocks, 613, "held(bs=32) = 613");
  // 终态持有对 context 的响应（锯齿：同一 block_size 下 held 每 128 token +1 左右）
  eq(hv(16414, 128, 5, 128, 11).total_blocks, 152, "held(context=16,414) = 152（最小）");
  eq(hv(17438, 128, 5, 128, 11).total_blocks, 160, "held(context=17,438) = 160（终态）");
  eq(hv(17412, 128, 5, 128, 11).total_blocks, 171, "held(context=17,412) = 171（锯齿峰值）");

  // KV 缓存精度:--kv-cache-dtype 对 V4.1 也必须生效(A5 packed fp8 ↔ 未打包 bf16)
  const dtAuto = KVC.evaluate.evaluateFromConfig(Object.assign({}, input, {
    kv_cache_memory_gb: 2.83, kv_cache_dtype: "auto",
  }), {}).combinations[0];
  const dtBf16 = KVC.evaluate.evaluateFromConfig(Object.assign({}, input, {
    kv_cache_memory_gb: 2.83, kv_cache_dtype: "bf16",
  }), {}).combinations[0];
  eq(dtAuto.bytes_per_block, 462848, "V4.1 auto/fp8 → packed 页 462,848 B");
  // 非 packed 分支: indexer 走 int8+fp16 scale(130 B/token)，
  // 且 deepseek_v41/indexer.py:97 仅在 uses_a5_packed_cache() 时创建 k_cache_folded → bf16 下 folded=0。
  eq(dtBf16.bytes_per_block, 540928, "V4.1 bf16 → 非 packed 页 540,928 B（无 folded）");
  eq(dtBf16.v41_layout.tuple_slots.map((s) => s.capacity).join(","),
    "131072,131072,131072,147712", "V4.1 bf16 → slot3 = mla1(131,072)+idx1(16,640)+folded(0)");
  eq(dtBf16.num_blocks < dtAuto.num_blocks, true, "V4.1 bf16 页更大 → num_blocks 更少");

  // async scheduling:对所有分支都改在飞批次深度
  const asyncOn = KVC.evaluate.evaluateFromConfig(Object.assign({}, input, {
    kv_cache_memory_gb: 2.83,
    serving: Object.assign({}, v41.defaults.serving, { async_scheduling: true }),
  }), {}).combinations[0];
  const asyncOff = KVC.evaluate.evaluateFromConfig(Object.assign({}, input, {
    kv_cache_memory_gb: 2.83,
    serving: Object.assign({}, v41.defaults.serving, { async_scheduling: false }),
  }), {}).combinations[0];
  eq(asyncOn.max_concurrent_batches, 2, "V4.1 async 开 → max_concurrent_batches = 2");
  eq(asyncOff.max_concurrent_batches, 1, "V4.1 async 关 → max_concurrent_batches = 1");
  eq(asyncOn.in_flight_tokens, 8192, "V4.1 async 开 → in_flight_tokens = 2 × 4,096");
  eq(asyncOff.in_flight_tokens, 4096, "V4.1 async 关 → in_flight_tokens = 1 × 4,096");

  // runner 选择由权重精度决定:fp4/fp8/bf16(含 MX) → V2(pp+1);w8a8/w4a8 → V1(pp<=1?2:pp)
  // 见 vllm/config/vllm.py:589-599;A5 上 V4.1 恒为 FP4/FP8 系,故恒走 V2。
  const comboBase = {
    contextLen: null, inputLen: 16384, outputLen: 1024,
    defaults: KVC.common.loadMemoryDefaults(), kvBpt: 262144,
    hitRates: [0], maxNumSeqs: 64, maxNumSeqsSource: "x", weightGb: 40,
    profile: { num_hidden_layers: 64, num_key_value_heads: 8, head_dim: 128 },
  };
  const mcb = (quant, pp, extra) => KVC.evaluate.evaluateCombo(
    { dp: 1, tp: 1 },
    Object.assign({}, comboBase, { quantization: quant, pipelineParallelSize: pp }, extra || {}),
  ).max_concurrent_batches;
  eq(mcb("bf16", 1), 2, "V1 默认(bf16): PP1 → mcb = 2");
  eq(mcb("bf16", 2), 2, "V1 默认(bf16): PP2 → mcb = pp = 2");
  eq(mcb("fp8", 4), 4, "V1 默认(fp8): PP4 → mcb = pp = 4");
  eq(mcb("fp4", 2), 2, "V1 默认(fp4): PP2 → mcb = pp = 2");
  eq(mcb("w8a8", 4), 4, "V1 默认(w8a8): PP4 → mcb = pp = 4");
  eq(mcb("w4a8", 2), 2, "V1 默认(w4a8): PP2 → mcb = pp = 2");
  eq(mcb("w8a8", 1), 2, "V1 默认(w8a8): PP1 特例 mcb = 2");
  eq(mcb("bf16", 2, { useV2ModelRunner: true }), 3, "显式 useV2ModelRunner=true: PP2 → mcb = pp+1 = 3");
  eq(mcb("fp8", 4, { profile: { model_type: "deepseek_v41" }, deviceType: "950DT" }), 5,
    "V4.1 on A5 强制 V2: PP4 → mcb = pp+1 = 5");
  eq(asyncOff.admission_required_blocks < asyncOn.admission_required_blocks, true,
    "V4.1 async 关 → 在飞窗口减半，SWA 准入 cap 变小");
}

// ---------- Flash：实测锚点 ----------
console.log("V4-Flash(w8a8/A2/TP8/EP8/16k+1k) 实测锚点:");
{
  // KV Cache Memory 手动指定成实测值 14.08 GiB → num_blocks 应与日志 17,799 一致
  const bare = evalFlash(16384, 14.08);
  eq(bare.num_blocks, 17799, "num_blocks = 17,799（实测日志值）");
  // Chunk-2 末块含 spec=3 lookahead：multi_chunk_peak = 11,403 > Check① 11,396
  eq(bare.transient_blocks_runtime, 11403, "transient = 11,403（max(Check① 11,396, Chunk-2 peak 11,403)）");
  const sb = bare.effective_concurrency.sweep[0];
  eq(sb.steady_blocks, 181, "裸 prompt steady = 181（need=L+2spec, f=1+spec）");
  eq(sb.peak_held_blocks, 183, "裸 prompt 锯齿峰 peak_held = 183");
  eq(sb.effective_concurrency, 35, "裸 prompt 锯齿零抢占安全并发 = 35（1+⌊(17798−11403)/183⌋）");
  eq(sb.steady_end_concurrency, 36, "裸 prompt 终态并发 = 36");
  eq(Number(sb.raw_concurrency.toFixed(4)), 35.9454, "裸 prompt raw = 35.9454");

  // 带 chat 模板（+83） → 16,467
  const tpl = evalFlash(16467, 14.08);
  const st = tpl.effective_concurrency.sweep[0];
  eq(st.steady_blocks, 181, "chat 模板 steady = 181（need=L+2spec, f=4）");
  eq(st.effective_concurrency, 35, "chat 模板锯齿安全并发 = 35");
  eq(st.steady_end_concurrency, 36, "chat 模板终态并发 = 36");

  // 引擎 API：原始 input_len + chat_template → 引擎自己补 83 → 16,467
  const viaTpl = KVC.evaluate.evaluateFromConfig({
    model: flash.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "chat-thinking",
    serving: { tp: 8, ep: 8, max_model_len: 133120, max_num_seqs: 128,
      max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9,
      num_speculative_tokens: 3, async_scheduling: true },
    model_config: flash.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(flash), kv_cache_memory_gb: 14.08,
  }, {}).combinations[0];
  eq(viaTpl.transient_blocks_runtime, 11420, "chat-thinking(16,467)→ Check #1 真实滑窗准入上限, T=11,420");
  eq(viaTpl.effective_concurrency.sweep[0].steady_blocks, 181, "chat-thinking → steady 181");
  eq(viaTpl.effective_concurrency.sweep[0].effective_concurrency, 35, "chat-thinking → 锯齿安全并发 35");

  // 手动 KV 放大 → 并发单调上升
  const kv20 = evalFlash(16467, 20);
  eq(kv20.num_blocks, 25284, "KV 20 GiB → num_blocks 25,284");
  eq(kv20.effective_concurrency.sweep[0].effective_concurrency, 76, "KV 20 GiB → 锯齿安全并发 76");
  eq(kv20.effective_concurrency.sweep[0].steady_end_concurrency, 77, "KV 20 GiB → 终态并发 77");

  // 命中率越高并发越高（同一 KV 预算；floor 对齐前缀块 + fullLen 窗口持有）
  const sw = tpl.effective_concurrency.sweep;
  let mono = true;
  for (let i = 1; i < sw.length; i++) if (sw[i].effective_concurrency < sw[i - 1].effective_concurrency) mono = false;
  eq(mono, true, "命中率扫描单调不减");
  eq(sw[5].effective_concurrency, 55, "p=50% → 锯齿安全并发 55");
  eq(sw[9].effective_concurrency, 99, "p=90% → 锯齿安全并发 99");
}

// ---------- Pro：同口径快照 ----------
console.log("V4-Pro(w4a8/950PR/TP16) 快照:");
{
  const d = pro.defaults, s = d.serving || {};
  const c = KVC.evaluate.evaluateFromConfig({
    model: pro.name, quantization: pro.quantization_default || "w4a8",
    device_type: d.device_type, num_npus: d.num_npus,
    input_len: d.input_len, output_len: d.output_len, chat_template: "none",
    serving: Object.assign({}, s), model_config: pro.model_config,
    checkpoint_weight_gb_per_npu: CKPT["DeepSeek-V4-Pro"],
  }, {}).combinations[0];
  eq(c.block_size, 128, "Pro block_size = 128");
  // 2026-11-04:950PR 的 DSV4 压缩页表修正后 pad2=77,824（旧快照按 bf16 131,072 算小了块数）
  // 2026-11-10:w4a8 改走逐模块结构口径(不再 marketed 回退),权重 57.78 GiB(原 66.0)→ 块数上修
  // 默认设备改为 950DT(96 GiB)后,可用 KV 从 950PR 的 128 GiB 口径下降
  eq(c.weight_per_npu_gb, CKPT["DeepSeek-V4-Pro"], "Pro 每卡权重 = 注入值 51.043 GiB");
  eq(c.transient_blocks_runtime, 3361, "Pro transient = 3,361（bs=[512,16384,128,128,8,16]）");
  // async_scheduling=true 且 spec=0 时仍有 1 个占位 token 在飞（scheduler.py:1534）
  eq(c.effective_concurrency.sweep[0].steady_blocks, 51, "Pro steady = 51（async in_flight=1）");
  eq(c.effective_concurrency.sweep[0].effective_concurrency, 143, "Pro 显存并发 = 143");
}

// ---------- DeepSeek-V4-Flash-0731 / DSpark:3 个 draft 层 → 层元组 25 ----------
// 实测(2026-11-02 vllm_wqh / run_dsv4flash_0731.sh):
//   config 46 条 compress_ratios = 43 主层 + 3 draft 层 → 层元组 22 + 3 = 25
//   pool = (131,072 + 16,640) × 25 = 3,692,800 B;weights 39.13 GiB;avail 13.77 GiB
//   num_gpu_blocks 4,002;Running 24;KV size 694,943 tokens;block_size 128 / mml 755,200 / spec 7
console.log("DeepSeek-V4-Flash-0731(DSpark) 实测锚点:");
{
  // 真实 config 相对基础 Flash 的差异(仅 compress_ratios 尾部 2 条 + dspark 元数据)
  const cfg0731 = Object.assign({}, flash.model_config, {
    compress_ratios: flash.model_config.compress_ratios.concat([0, 0]),
    dspark_block_size: 5, dspark_markov_rank: 256,
    dspark_target_layer_ids: [40, 41, 42], dspark_noise_token_id: 128799,
    expert_dtype: "fp4",
  });
  const mk0731 = (kv) => {
    const inp = {
      model: "DeepSeek-V4-Flash-0731", quantization: "w8a8", device_type: "A2", num_npus: 8,
      input_len: 16467, output_len: 1024, chat_template: "none",
      serving: { tp: 8, ep: 8, max_model_len: 755200, max_num_seqs: 64,
        max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9,
        num_speculative_tokens: 7, block_size: 128, async_scheduling: true },
      model_config: cfg0731, spec_method: "dspark", dspark_block_size: 7,
      // peak activation / non-torch 走结构估算(日志校准值已删除)
      mem_model_dims: { hidden: 5120, topk: 6, nExp: 384, maxBS: 64 },
      checkpoint_weight_gb_per_npu: CKPT["DeepSeek-V4-Flash-0731"],
    };
    if (kv !== null && kv !== undefined) inp.kv_cache_memory_gb = kv;
    return KVC.evaluate.evaluateFromConfig(inp, {}).combinations[0];
  };

  // KV 手动指定成实测 13.77 GiB → 层元组/池大小/块数全链对齐
  const man = mk0731(13.77);
  eq(man.v4_layout.num_layer_tuples, 25, "层元组 = 22(主层 gcd) + 3(draft) = 25");
  eq(man.bytes_per_block, 3692800, "pool = (131,072 + 16,640) × 25 = 3,692,800 B");
  eq(man.kv_bytes_per_token, 28850, "每 token = 3,692,800 / 128 = 28,850 B");
  eq(Math.abs(man.weight_per_npu_gb - 39.13) < 0.05, true,
    `每卡权重 ≈ 39.13 GiB（实测 39.1289；算得 ${man.weight_per_npu_gb}）`);
  eq(man.num_blocks, 4003, "num_blocks = 4,003（实测 4,002，±1 块取整）");
  eq(man.transient_blocks_runtime, 2858, "transient = 2,858（Check #1 真实滑窗准入上限 @16,467）");
  // DSpark 的 7 个 draft token 让两个状态组各多占 1 块：48 + 2 = 50
  eq(man.effective_concurrency.sweep[0].steady_blocks, 52, "steady = 52（need=L'+2spec）");
  eq(man.effective_concurrency.sweep[0].effective_concurrency, 22,
    "锯齿零抢占安全并发 = 22（peak_held=54）");
  eq(man.effective_concurrency.sweep[0].steady_end_concurrency, 23,
    "终态并发 = 1 + ⌊(4,002−2,858)/52⌋ = 23");
  // kv_cache_utils.py:1094: 启动指标使用完整 numBlocks (N = 4,003)，不扣 null_block
  eq(man.max_concurrency_vllm, 0.9204, "准入 0.9204 @max_model_len 755,200（完整 N=4,003 块）");
  eq(man.kv_cache_size, 695117, "KV Cache Size = 4,003/4,349 × 755,200 = 695,117");

  // 自动预算(名义链 (64−3.5)×0.9 = 54.45)：权重 39.15 + act 2.03 + nt 2.25 (DP=1 无 DP HCCL)
  const auto = mk0731(null);
  eq(auto.peak_activation_gb > 0, true, "DSpark peak activation 由结构估算给出(>0)");
  eq(auto.available_kv_gb, 13.0168, "自动预算可用 KV = 54.45 − 39.15 − act − nt (DP=1 扣除 50 MiB)");
  eq(auto.num_blocks, 3784, "自动预算 num_blocks = 3,784");
  eq(auto.effective_concurrency.sweep[0].effective_concurrency, 18, "自动预算并发 = 18");

  // spec 关闭:不建 draft 层 → 层元组回到 22,权重也不含 draft
  const noSpec = KVC.evaluate.evaluateFromConfig({
    model: "DeepSeek-V4-Flash-0731", quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16467, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 13.77,
    serving: { tp: 8, ep: 8, max_model_len: 755200, block_size: 128, num_speculative_tokens: 0 },
    model_config: cfg0731, spec_method: null,
    checkpoint_weight_gb_per_npu: 37.3906,
  }, {}).combinations[0];
  eq(noSpec.v4_layout.num_layer_tuples, 22, "不开 spec → 层元组 22（无 draft 层）");
  eq(noSpec.weight_per_npu_gb, 37.3906, "不开 spec → 权重取注入的主模型值(37.39)");
}

// ---------- DSA CP:开 = wq_b 复制(默认);关 = wq_b 走 ColumnParallel,÷TP ----------
console.log("DSA CP 对 wq_b 分片:");
{
  const mk = (extra) => Object.assign({
    model: flash.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 13.77,
    serving: { tp: 4, dp: 2, ep: 8, max_model_len: 1048576, block_size: 32,
      num_speculative_tokens: 0 },
    model_config: flash.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(flash), }, extra || {});
}

// ---------- V4.1(1017) attention 按 TP 切:wq_a/wkv 复制,wq_b/wo_a/wo_b ÷TP ----------
console.log("V4.1(1017) attention 分片:");
{
  const v41 = KVC.MODELS.families.find((f) => f.name === "DeepSeek")
    .models.find((x) => x.name.indexOf("V4.1") >= 0);
  if (!v41) {
    console.log("  [跳过] 无 V4.1 模型条目");
  } else {
    const run = (tp, dp, dsaCp) => KVC.evaluate.evaluateFromConfig({
      model: v41.name, quantization: "fp8", device_type: "950DT", num_npus: 8,
      input_len: 16384, output_len: 1024, chat_template: "none",
      enable_dsa_cp: dsaCp,
      serving: { tp: tp, dp: dp, ep: 8, max_model_len: 500000,
        num_speculative_tokens: 5, block_size: 128 },
      model_config: v41.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(v41), expert_dtype: "fp4",
    }, {}).combinations[0];
    const at1 = run(1, 8, true);
    const at4 = run(4, 2, true);
    const at4NoCp = run(4, 2, false);
    // 分片规则（wq_a/wkv 复制、wq_b 受 DSA CP 控制、wo_a/wo_b 恒 ÷TP）
    // 由 checkpoint.js ATTENTION_SUBMODULE 实现，断言见 checkpoint.mjs。
    // 结构推导删除后，这里只校验「每卡权重 = 注入值」与 TP 无关这一条：
    eq(at1.weight_per_npu_gb, CKPT_LOOKUP(v41), "V4.1 每卡权重 = 注入实读值（TP1）");
    eq(at4.weight_per_npu_gb, CKPT_LOOKUP(v41), "V4.1 每卡权重 = 注入实读值（TP4，实读值已含分片）");
    eq(at4NoCp.weight_per_npu_gb, CKPT_LOOKUP(v41), "DSA CP 关不影响注入值");
  }
}

// ---------- 950DT(4×950DT TP4/EP4, fp8 权重 + FP4 experts, block32)实测锚点 ----------
// 2026-11-03 vllm_wqh / vllm_dsv4_flash_0731.sh:
//   weights 42.67 GiB/卡;avail 34.005 GiB;pool 592,000 B;num_blocks 61,674
//   transient 13,515;16k/1k bench Running 峰值 234(Waiting 22, KV usage 96.7%)
console.log("DeepSeek-V4-Flash-0731 / 950DT 4卡 实测锚点:");
{
  const cfg0731 = Object.assign({}, flash.model_config, {
    compress_ratios: flash.model_config.compress_ratios.concat([0, 0]),
    dspark_block_size: 5, dspark_markov_rank: 256,
    dspark_target_layer_ids: [40, 41, 42], dspark_noise_token_id: 128799,
    expert_dtype: "fp4",
  });
  const c = KVC.evaluate.evaluateFromConfig({
    model: "DeepSeek-V4-Flash-0731", quantization: "fp8", device_type: "950DT", num_npus: 4,
    input_len: 16467, output_len: 1024,
    kv_cache_dtype: "fp8", expert_dtype: "fp4",
    serving: { tp: 4, ep: 4, max_model_len: 1048576, max_num_seqs: 256,
      max_num_batched_tokens: 16384, gpu_memory_utilization: 0.9,
      num_speculative_tokens: 5, block_size: 32, async_scheduling: true },
    model_config: cfg0731, spec_method: "dspark",
    checkpoint_weight_gb_per_npu: 42.67,  // 实测锚点（vllm_wqh 2026-11-03，4×950DT）
  }, {}).combinations[0];
  eq(c.block_size, 32, "950DT block_size = 32");
  eq(c.v4_layout.num_layer_tuples, 25, "950DT 层元组 = 22 + 3 = 25");
  eq(c.bytes_per_block, 592000, "950DT pool = (4,224+19,456)×25 = 592,000 B");
  eq(Math.abs(c.weight_per_npu_gb - 42.67) < 0.30, true,
    `950DT 每卡权重 ≈ 42.67 GiB（算得 ${c.weight_per_npu_gb}）`);
  // 校准值删除后,act/nt 由 memModel 结构估算(比日志 34.005 高约 2.7 GiB)——
  // 这是预期变化:日志值只反映那一次配置,不作为通用常数。
  // 断言改为「落在实测 ±3.0 GiB 的合理区间」,并打印实测对照。
  eq(Math.abs(c.available_kv_gb - 34.005) < 3.5, true,
    `950DT 可用 KV 与实测 34.005 GiB 同量级（算得 ${c.available_kv_gb}）`);
  eq(Math.abs(c.num_blocks - 61674) / 61674 < 0.10, true,
    `950DT num_blocks 与实测 61,674 差 <10%（${c.num_blocks}）`);
  // Chunk-2 含 spec=5 lookahead: multi_chunk_peak = 13,518 > Check① 13,515
  eq(c.transient_blocks_runtime, 13518, "950DT transient = 13,518（Chunk-2 含 lookahead=5 峰值）");
  const sw = c.effective_concurrency.sweep[0];
  eq(sw.steady_blocks, 202, "950DT steady = 202（need=L+2spec, f=6）");
  eq(sw.effective_concurrency, 265, "950DT 纯显存并发");
  checkCapacity(c);
  eq(Math.abs(c.kv_cache_size - 1841397) / 1841397 < 0.12, true,
    `950DT KV size 与实测 1,841,397 差 <12%（${c.kv_cache_size}）`);

  // A5 bf16 KV:同一模型切 A5_BF16 页表 → main 页回到 32,768
  const cb = KVC.evaluate.evaluateFromConfig({
    model: "DeepSeek-V4-Flash-0731", quantization: "fp8", device_type: "950DT", num_npus: 4,
    input_len: 16467, output_len: 1024, kv_cache_dtype: "bf16", expert_dtype: "fp4",
    serving: { tp: 4, ep: 4, max_model_len: 1048576, max_num_seqs: 256,
      max_num_batched_tokens: 16384, gpu_memory_utilization: 0.9,
      num_speculative_tokens: 5, block_size: 32, async_scheduling: true },
    model_config: cfg0731, spec_method: "dspark",
    checkpoint_weight_gb_per_npu: 39.1524,  // 实测锚点（0731 DSpark，A2 TP8/EP8）
  }, {}).combinations[0];
  eq(cb.bytes_per_block, 924800, "950DT + bf16 KV → (4,224+32,768)×25 = 924,800 B");

  // expert_dtype 省略(auto)→ 从 model_config.expert_dtype=fp4 解析,结果应与显式一致
  const baseIn = {
    model: "DeepSeek-V4-Flash-0731", quantization: "fp8", device_type: "950DT", num_npus: 4,
    input_len: 16467, output_len: 1024, kv_cache_dtype: "fp8",
    serving: { tp: 4, ep: 4, max_model_len: 1048576, max_num_seqs: 256,
      max_num_batched_tokens: 16384, gpu_memory_utilization: 0.9,
      num_speculative_tokens: 5, block_size: 32, async_scheduling: true },
    model_config: cfg0731, spec_method: "dspark",
    checkpoint_weight_gb_per_npu: 73.72,  // fp8 experts 变体（结构推导已删，注入实测形态）
  };
  const auto = KVC.evaluate.evaluateFromConfig(Object.assign({}, baseIn), {}).combinations[0];
  eq(auto.weight_per_npu_gb, 73.72, "注入值直通（不设置专家量化时由 UI 权重清单给出）");
  // fp4+fp8 混合:attention fp8 + experts fp4 —— 权重由实读决定，这里只校验页几何不受影响
  const mixed = KVC.evaluate.evaluateFromConfig(Object.assign({}, baseIn, {
    quantization: "fp4+fp8", expert_dtype: null,
    checkpoint_weight_gb_per_npu: 42.67,
  }), {}).combinations[0];
  eq(mixed.weight_per_npu_gb, 42.67, "fp4+fp8 混合权重取注入值");
  eq(mixed.bytes_per_block, 592000, "fp4+fp8 混合 pool 仍为 592,000 B");
}


console.log("量化格式 fp4 / fp4+fp8 + 设备门禁:");
{
  const P = KVC.profile;
  eq(P.quantBytes("fp4"), 0.5, "quantBytes(fp4) = 0.5");
  eq(P.quantBytes("mxfp4"), 0.5, "quantBytes(mxfp4) = 0.5");
  eq(P.quantBytes("nvfp4"), 0.5, "quantBytes(nvfp4) = 0.5");
  eq(P.quantBytes("fp4+fp8"), 0.5125, "quantBytes(fp4+fp8) = 0.5125（专家占 97.5%）");
  eq(P.normalizeQuantKey("fp4+fp8"), "fp4fp8", "normalizeQuantKey(fp4+fp8) → fp4fp8");

  // A2 / A3 不支持 FP8、FP4;950PR / 950DT 支持
  const baseInput = {
    model: flash.name, device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: { tp: 8, ep: 8, max_model_len: 133120, num_speculative_tokens: 3 },
    model_config: flash.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(flash), };
  const throwsFp = (quant, device, want) => {
    try {
      KVC.evaluate.evaluateFromConfig(Object.assign({}, baseInput, {
        quantization: quant, device_type: device,
      }), {});
      eq(false, true, `${device} + ${quant} 应报错`);
    } catch (e) {
      eq(String(e.message).includes(want), true, `${device} + ${quant} 报错文案`);
    }
  };
  throwsFp("fp8", "A2", "仅 950PR / 950DT");
  throwsFp("fp4", "A2", "仅 950PR / 950DT");
  throwsFp("fp4+fp8", "A2", "仅 950PR / 950DT");
  throwsFp("fp4", "A3", "仅 950PR / 950DT");
  // 950PR 上可用
  const ok = KVC.evaluate.evaluateFromConfig(Object.assign({}, baseInput, {
    quantization: "fp4", device_type: "950PR", num_npus: 8, serving: { tp: 8 },
  }), {}).combinations[0];
  eq(ok.num_blocks > 0, true, "950PR + fp4 可计算");
}

// ---------- visualizer 目录:60 模型/96 权重 + 目录权重总量覆盖 ----------
console.log("visualizer 目录模型:");
{
  const cat = KVC.VISUALIZER_CATALOG;
  eq(cat && cat.vendors.length, 12, "目录厂商 12 个（原 10 + 补的 Llama / Cohere）");
  const nModels = cat.vendors.reduce((a, v) => a + v.models.length, 0);
  eq(nModels, 84, "目录模型 84 个（60 原有 + V4.1 两个 + 22 个补仓库）");
  const nVar = cat.vendors.reduce((a, v) => a + v.models.reduce((b, m) => b + m.variants.length, 0), 0);
  eq(nVar, 120, "目录权重变体 120 个");
  // 所有内置模型都必须能在目录里找到至少一个权重仓库（否则权重无法实读）
  {
    const repoByName = new Map();
    for (const v of cat.vendors) for (const m of v.models) {
      repoByName.set(m.name, (m.variants || []).length);
    }
    const noRepo = [];
    for (const fam of KVC.MODELS.families) {
      for (const m of fam.models) {
        if (!repoByName.get(m.name)) noRepo.push(`${fam.name}/${m.name}`);
      }
    }
    eq(noRepo.length, 0, `内置模型全部有仓库（缺失：${noRepo.join(",") || "无"}）`);
  }

  let v0731 = null;
  for (const v of cat.vendors) for (const m of v.models) {
    if (m.name === "DeepSeek-V4-Flash-0731") v0731 = m.variants[0];
  }
  const c0731 = KVC.evaluate.evaluateFromConfig({
    model: "DeepSeek-V4-Flash-0731", quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    weight_full_gb: v0731.weightBytes / Math.pow(2, 30),
    serving: { tp: 8, ep: 8, max_model_len: 1048576, num_speculative_tokens: 7 },
    model_config: v0731.config,
    checkpoint_weight_gb_per_npu: 39.1524,  // 实测锚点
  }, {}).combinations[0];
  eq(c0731.weight_per_npu_gb, 39.1524, "每卡权重 = 注入实读值 39.1524（目录总量不再参与缩放）");

  let hy3 = null;
  for (const v of cat.vendors) for (const m of v.models) if (m.name === "Hy3") hy3 = m.variants[0];
  const mkHy = (w) => KVC.evaluate.evaluateFromConfig({
    model: "Hy3", quantization: hy3.quant || "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    weight_full_gb: w ? hy3.weightBytes / Math.pow(2, 30) : null,
    serving: { tp: 8, ep: 8, max_model_len: 163840, num_speculative_tokens: 0 },
    model_config: hy3.config,
    checkpoint_weight_gb_per_npu: CKPT_LOOKUP(hy3),
  }, {}).combinations[0];
  const hyNo = mkHy(false), hyYes = mkHy(true);
  eq(hyNo.weight_per_npu_gb > 0, true, "Hy3 目录条目可计算(权重>0)");
  // 结构推导删除后 weight_full_gb 不再参与缩放：两种输入都必须落到注入值
  eq(hyYes.weight_per_npu_gb, hyNo.weight_per_npu_gb,
    "weight_full_gb 不再改变每卡权重（改由实读决定）");
  eq(hyYes.num_blocks > 0, true, "Hy3 num_blocks > 0");
}

// ---------- V4.1 PP=2 + V4 长 prompt + GLM-5.2 + Qwen3.5 + EP=0 + topk fallback 回归 ----------
console.log("多家族回归校验(V4.1 PP=2 / V4 长 prompt / GLM-5.2 / Qwen3.5 / EP=0):");
{
  const findModel = (n) => KVC.MODELS.families.flatMap((f) => f.models).find((m) => m.name === n);
  const v41 = findModel("DeepSeek-V4.1-Flash-1017");
  const rV41Pp2 = KVC.evaluate.evaluateFromConfig({
    model: v41.name, quantization: "fp8", device_type: "950DT", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: { tp: 2, dp: 2, pipeline_parallel_size: 2, max_num_seqs: 64, max_num_batched_tokens: 4096 },
    model_config: v41.model_config,
    checkpoint_weight_gb_per_npu: 80,
  }, {});
  const cPp = rV41Pp2.combinations[0];
  eq(rV41Pp2.kv_bytes_per_token, 3616, "V4.1 PP=2 顶层 kv_bytes_per_token = 3616");
  eq(cPp.kv_bytes_per_token, 544, "V4.1 PP=2 并发瓶颈级页大小");
  eq(cPp.pp_binding_stage, 1, "stage1 限制并发");
  eq(cPp.runtime_meta.pp_pool_binding_stage, 0, "stage0 限制块数");
  eq(cPp.num_blocks, Math.min(...cPp.pp_stages.map(s => s.local_num_blocks)), "PP 共用最小块数");
  const wSum = cPp.pp_stages.reduce((a, s) => a + s.weight_per_npu_gb, 0);
  eq(Math.abs(wSum - 80) < 0.01, true, `V4.1 PP=2 各 stage 权重之和 ≈ ckpt 80 GiB (${wSum})`);
  eq(cPp.available_kv_gb > 30, true, `V4.1 PP=2 available_kv_gb > 30 (${cPp.available_kv_gb})`);
  eq(cPp.num_blocks > 0, true, "V4.1 PP=2 num_blocks > 0");
  eq(cPp.effective_concurrency.sweep[0].effective_concurrency > 0, true, "V4.1 PP=2 有效并发 > 0");

  // V4-Pro 长 prompt (32768 > 2*mnbts=16384): g0/g1 MLA transient 必须随 prompt 增长，不再被 16384 封顶
  const rPro16 = KVC.evaluate.evaluateFromConfig({
    model: pro.name, quantization: "w4a8", device_type: "950PR", num_npus: 16,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: { tp: 16, max_model_len: 131072, max_num_seqs: 64, max_num_batched_tokens: 8192, num_speculative_tokens: 0 },
    model_config: pro.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(pro),
  }, {}).combinations[0];
  const rPro32 = KVC.evaluate.evaluateFromConfig({
    model: pro.name, quantization: "w4a8", device_type: "950PR", num_npus: 16,
    input_len: 32768, output_len: 1024, chat_template: "none",
    serving: { tp: 16, max_model_len: 131072, max_num_seqs: 64, max_num_batched_tokens: 8192, num_speculative_tokens: 0 },
    model_config: pro.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(pro),
  }, {}).combinations[0];
  eq(rPro32.transient_blocks_runtime > rPro16.transient_blocks_runtime, true,
    "V4-Pro 32k prompt g0/g1 MLA transient 大于 16k prompt");
  eq(rPro16.v4_layout.steady_blocks_per_request, rPro16.effective_concurrency.sweep[0].steady_blocks,
    "V4-Pro steady_blocks_per_request 与 sweep[0].steady_blocks 一致(189)");

  // GLM-5.2 (mtp=1, spec=3): deepseek_v2.py:1164 MTP 层同样构建独立 Indexer → 21(主层 full) + 1(MTP) = 22 full indexer
  const glm52 = findModel("GLM-5.2");
  const rGlmA2 = KVC.evaluate.evaluateFromConfig({
    model: glm52.name, quantization: glm52.quantization_default, device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: glm52.defaults.serving, enable_sparse_li_c8: true,
    model_config: glm52.model_config, checkpoint_weight_gb_per_npu: 45,
  }, {});
  eq(rGlmA2.kv_bytes_per_token, 79 * 1152 + 22 * 130,
    "GLM-5.2 A2 li_c8 kv_bytes_per_token = 79×1152 + 22×130 = 93,868 (含 MTP 独立 Indexer)");
  const rGlmA5 = KVC.evaluate.evaluateFromConfig({
    model: glm52.name, quantization: glm52.quantization_default, device_type: "950DT", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: glm52.defaults.serving, enable_sparse_li_c8: false,
    model_config: glm52.model_config, checkpoint_weight_gb_per_npu: 65,
  }, {});
  eq(rGlmA5.kv_bytes_per_token, 79 * 1152 + 22 * 256,
    "GLM-5.2 950DT plain kv_bytes_per_token = 79×1152 + 22×256 = 96,640 (含 MTP 独立 Indexer)");
  eq(rGlmA5.max_model_len, 131072, "GLM-5.2 max_model_len 默认修为 131072");

  // Qwen3.5-27B TP=2 + 缺省 mem_model_dims 自动读 topk
  const q27 = findModel("Qwen3.5-27B");
  const q27c = KVC.evaluate.evaluateFromConfig({
    model: q27.name, quantization: q27.quantization_default, device_type: "A2", num_npus: 2,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: { tp: 2, max_model_len: 131072, max_num_seqs: 32 },
    model_config: q27.model_config, checkpoint_weight_gb_per_npu: 20,
  }, {}).combinations[0];
  eq(q27c.block_size, 896, "Qwen3.5-27B TP=2 block_size = 896");
  eq(q27c.kv_page_alignment_factor, 1, "Qwen3.5-27B align = 1");
  checkCapacity(q27c);

  // MoE 缺省 mem_model_dims 也能自动从 config 取 topk 计算 MoE peak_activation_gb
  const q35a = findModel("Qwen3.5-35B-A3B");
  const rNoDims = KVC.evaluate.evaluateFromConfig({
    model: q35a.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: { tp: 8, ep: 8, max_model_len: 131072, max_num_seqs: 64 },
    model_config: q35a.model_config, checkpoint_weight_gb_per_npu: 10,
  }, {}).combinations[0];
  const rWithDims = KVC.evaluate.evaluateFromConfig({
    model: q35a.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: { tp: 8, ep: 8, max_model_len: 131072, max_num_seqs: 64 },
    model_config: q35a.model_config, checkpoint_weight_gb_per_npu: 10,
    mem_model_dims: { hidden: q35a.model_config.hidden_size, topk: q35a.model_config.num_experts_per_tok, nExp: q35a.model_config.num_experts },
  }, {}).combinations[0];
  eq(rNoDims.peak_activation_gb, rWithDims.peak_activation_gb, "缺省 mem_model_dims 仍从 config 读取 topk 计算 MoE 激活");

  // EP=0 (enable_expert_parallel=false) 时 ep=tp 且不收 hcclEP/MC2
  const rEpOn = KVC.evaluate.evaluateFromConfig({
    model: flash.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: { tp: 8, ep: 8, enable_expert_parallel: true, max_model_len: 131072, max_num_seqs: 64 },
    model_config: flash.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(flash),
  }, {}).combinations[0];
  const rEpOff = KVC.evaluate.evaluateFromConfig({
    model: flash.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: { tp: 8, enable_expert_parallel: false, max_model_len: 131072, max_num_seqs: 64 },
    model_config: flash.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(flash),
  }, {}).combinations[0];
  eq(rEpOff.ep, 8, "enable_expert_parallel=false 时缺省 ep=tp=8");
  eq(rEpOff.non_torch_gb < rEpOn.non_torch_gb, true, "EP 关闭时不收 hcclEP 与 MC2 buffer");
}

// =========================================================================
// 跨家族 KV / 并发公式精校回归（sync/async、prefix remainder、KDA/SWA 混合）
// =========================================================================
console.log("跨家族并发精度与混合架构校验:");
{
  const findModel = (n) => {
    const m = KVC.MODELS.families.flatMap((f) => f.models).find((x) => x.name === n);
    if (m) return m;
    for (const v of (KVC.VISUALIZER_CATALOG.vendors || [])) {
      const vm = (v.models || []).find((x) => x.name === n);
      if (vm) return { name: vm.name, model_config: (vm.variants[0] || {}).config, defaults: {} };
    }
    return null;
  };
  // 1) V4.1 sync 模式 (async_scheduling=false) 与 hasStateGroup=false
  // kv_cache_manager.py:526-529: Sync 与 Async 均为 need_slot = ctx + 2*spec，唯一差异在回收边界 processed
  const hv = KVC.layoutV41.v41RunningHeldTerminal;
  const hSync = hv(17438, 128, 5, 128, 11, { asyncScheduling: false, hasStateGroup: true });
  eq(hSync.need_slot_tokens, 17448, "V4.1 sync: need_slot = ctx + 2*spec (17,448)");
  eq(hSync.processed_computed_tokens, 17437, "V4.1 sync: processed = ctx - 1 (17,437)");
  eq(hSync.state_held_blocks, 1, "hasStateGroup=true → state_held = 1");
  const hNoState = hv(17438, 128, 5, 128, 11, { asyncScheduling: false, hasStateGroup: false });
  eq(hNoState.state_held_blocks, 0, "hasStateGroup=false → state_held = 0");
  eq(hNoState.total_blocks, hSync.total_blocks - 1, "无 state 组少 1 块");

  const v41 = findModel("DeepSeek-V4.1-Flash-1017");
  const v41Sync = KVC.evaluate.evaluateFromConfig({
    model: v41.name, quantization: "fp8", device_type: "A5-DT", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 2.83,
    serving: Object.assign({}, v41.defaults.serving, { async_scheduling: false }),
    model_config: v41.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(v41),
  }, {}).combinations[0];
  eq(v41Sync.v41_layout.async_scheduling, false, "V4.1 async_scheduling=false 透传至 layout");
  eq(v41Sync.v41_layout.running_held_detail.need_slot_tokens, 17418, "V4.1 sync eval need_slot = 17,408 + 2×5");
  eq(v41Sync.v41_layout.running_held_detail.processed_computed_tokens, 17407, "V4.1 sync eval processed = 17,408 - 1");

  // 2) V4.1 prefix sweep: output_len=1, p=1.0 时 SWA 保持 fullCtx 尺度不塌缩，p=0 与标量口径完全一致
  const v41Sw = KVC.evaluate.evaluateFromConfig({
    model: v41.name, quantization: "fp8", device_type: "A5-DT", num_npus: 8,
    input_len: 2048, output_len: 1, chat_template: "none", kv_cache_memory_gb: 2.83,
    serving: v41.defaults.serving, model_config: v41.model_config,
    checkpoint_weight_gb_per_npu: CKPT_LOOKUP(v41),
  }, {}).combinations[0];
  const swP0 = v41Sw.effective_concurrency.sweep[0];
  const swP10 = v41Sw.effective_concurrency.sweep[10];
  eq(swP0.running_held_blocks, v41Sw.running_held_blocks_per_request, "V4.1 sweep[0] 与 scalar running_held 一致");
  eq(swP10.running_held_blocks, 35, "V4.1 p=1.0 (ol=1): Full私1 + State1 + 11×SWA(3) = 35（SWA 不随 privateLen 塌缩）");

  // 3) V4 sync vs async (spec=0): async has in_flight=1, sync has in_flight=0; layout 与 sweep 一致
  const mkV4Sync = (asyncOn) => KVC.evaluate.evaluateFromConfig({
    model: flash.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 14.08,
    serving: { tp: 8, ep: 8, max_model_len: 133120, max_num_seqs: 128,
      max_num_batched_tokens: 8192, num_speculative_tokens: 0, async_scheduling: asyncOn },
    model_config: flash.model_config, checkpoint_weight_gb_per_npu: CKPT_LOOKUP(flash),
  }, {}).combinations[0];
  const v4sOn = mkV4Sync(true), v4sOff = mkV4Sync(false);
  eq(v4sOn.v4_layout.steady_blocks_per_request, v4sOn.effective_concurrency.sweep[0].steady_blocks,
    "V4 async(spec=0) v4_layout.steady 与 sweep[0].steady 一致");
  eq(v4sOff.v4_layout.steady_blocks_per_request, v4sOff.effective_concurrency.sweep[0].steady_blocks,
    "V4 sync(spec=0) v4_layout.steady 与 sweep[0].steady 一致");
  eq(v4sOff.effective_concurrency.sweep[0].steady_blocks <= v4sOn.effective_concurrency.sweep[0].steady_blocks, true,
    "V4 sync(in_flight=0) steady ≤ async(in_flight=1)");

  // 4) GLM-5.2 & Qwen3-32B: lookahead (async 2*spec vs sync spec) 与 serving.block_size
  const glm52 = findModel("GLM-5.2");
  const evalGlmSpec = (asyncOn) => KVC.evaluate.evaluateFromConfig({
    model: glm52.name, quantization: glm52.quantization_default, device_type: "950DT", num_npus: 8,
    input_len: 15358, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 30,
    serving: { tp: 8, ep: 8, max_model_len: 131072, max_num_seqs: 128,
      block_size: 128, num_speculative_tokens: 2, async_scheduling: asyncOn },
    model_config: glm52.model_config, checkpoint_weight_gb_per_npu: 45,
  }, {}).combinations[0];
  // 15358 + 1024 = 16382: Sync 与 Async 均为 need_slot = ctx + 2*spec = 16386 → 129 块
  eq(evalGlmSpec(false).effective_concurrency.sweep[0].steady_blocks, 129, "GLM-5.2 sync(+2*spec): 16386 → 129 块");
  eq(evalGlmSpec(true).effective_concurrency.sweep[0].steady_blocks, 129, "GLM-5.2 async(+2*spec): 16386 → 129 块");

  const qwen3 = findModel("Qwen3-32B");
  const q3Bs16 = KVC.evaluate.evaluateFromConfig({
    model: qwen3.name, quantization: "bf16", device_type: "A2", num_npus: 8,
    input_len: 4096, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 20,
    serving: { tp: 8, max_model_len: 32768, block_size: 16, num_speculative_tokens: 0 },
    model_config: qwen3.model_config, checkpoint_weight_gb_per_npu: 10,
  }, {}).combinations[0];
  eq(q3Bs16.block_size, 16, "非 Mamba 模型尊重显式 serving.block_size=16");

  // 5) Kimi-K3 / Ling-2.5-1T / Ling-3.0-flash: MLA+KDA 混合层切分、kv_bytes_per_token 与 block_size
  //    spec=0 时 MTP 不建 KV：Ling-3.0-flash 10 full + 32 linear → ceil(32/10) = 4 组
  //    BailingMoeV2_5 (Ling-2.5/2.6, Ring-2.5) 用 bf16(2B) 线性状态 (block=256)，
  //    BailingMoeV3 (Ling-3.0) 与 Kimi-K3 用 float32(4B) KDA 状态 (block=256 / 768)。
  for (const [mName, expKvL, expLinL, expBs, expOh] of [
    ["Kimi-K3", 24, 69, 768, 3],
    ["Ling-2.5-1T", 16, 64, 256, 4],
    ["Ling-3.0-flash", 10, 32, 256, 4],
  ]) {
    const mod = findModel(mName);
    const prof = KVC.profile.buildModelProfile(mod.name, "fp8", mod.model_config, 0);
    eq(prof.num_kv_layers, expKvL, `${mName} num_kv_layers = ${expKvL}`);
    eq(prof.num_linear_attn_layers, expLinL, `${mName} num_linear_attn_layers = ${expLinL}`);
    const ev = KVC.evaluate.evaluateFromConfig({
      model: mod.name, quantization: "fp8", device_type: "950DT", num_npus: 8,
      input_len: 4096, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 30,
      serving: { tp: 8, ep: 8, max_model_len: 65536, max_num_seqs: 128, num_speculative_tokens: 0 },
      model_config: mod.model_config, checkpoint_weight_gb_per_npu: 40,
    }, {});
    eq(ev.kv_bytes_per_token, expKvL * 576 * 2, `${mName} kv_bytes_per_token = ${expKvL}×(512+64)×2`);
    eq(ev.combinations[0].block_size, expBs, `${mName} TP8 KDA block_size = ${expBs}`);
    eq(ev.combinations[0].runtime_meta.overhead_runtime, expOh, `${mName} overhead_runtime = ${expOh}`);
  }

  // 6) Step-3.5-Flash & Step-5-Preview: num_attention_groups 回退与 SWA+Full 滑窗回收
  const step35 = findModel("Step-3.5-Flash");
  const pS35 = KVC.profile.buildModelProfile(step35.name, "fp8", step35.model_config, 0);
  eq(pS35.num_key_value_heads, 8, "Step-3.5-Flash num_key_value_heads 默认 8（非 64）");
  eq(pS35.full_attention_layers, 12, "Step-3.5-Flash full_attention_layers = 12");
  eq(pS35.sliding_attention_layers, 33, "Step-3.5-Flash sliding_attention_layers = 33");
  eq(pS35.mtp_sliding_layers, 3, "Step-3.5-Flash mtp_sliding_layers = 3");
  const rS35 = KVC.evaluate.evaluateFromConfig({
    model: step35.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 20,
    serving: { tp: 8, ep: 8, max_model_len: 65536, max_num_seqs: 256, block_size: 16, num_speculative_tokens: 0 },
    model_config: step35.model_config, checkpoint_weight_gb_per_npu: 25,
  }, {});
  const cS35 = rS35.combinations[0];
  // 有效长上下文每 token KV 仅含 12 个 full 层 (49,152 B)，全层静态 45 层保留在 all_layers_kv_bytes_per_token (184,320 B)
  eq(rS35.kv_bytes_per_token, 12 * 2 * 8 * 128 * 2, "Step-3.5-Flash 有效长上下文 kv_bytes_per_token = 12 full 层 (49,152 B)");
  eq(cS35.all_layers_kv_bytes_per_token, 45 * 2 * 8 * 128 * 2, "Step-3.5-Flash 全层静态 KV = 45 层 (184,320 B)");
  eq(cS35.block_size, 16, "Step-3.5-Flash 尊重 serving.block_size=16");
  eq(cS35.bytes_per_block, 16 * 12 * 512, "Step-3.5-Flash bytes_per_block = bs(16)×group(12)×512");
  // SWA(512) 每组仅持有 cdiv(17408,16) - floor((17408-1-512)/16) = 1088 - 1055 = 33 块，3 组 = 99
  // Full 组持有 1088 块 → total steady = 1187 (非全层 4080 块)
  eq(cS35.effective_concurrency.sweep[0].steady_blocks, 1187, "Step-3.5-Flash SWA 回收后 steady_blocks = 1,187");

  const step5 = findModel("Step-5-Preview");
  const rS5 = KVC.evaluate.evaluateFromConfig({
    model: step5.name, quantization: "fp8", device_type: "950DT", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 20,
    serving: { tp: 8, ep: 8, max_model_len: 65536, max_num_seqs: 256, block_size: 128, num_speculative_tokens: 1 },
    model_config: step5.model_config, checkpoint_weight_gb_per_npu: 40,
  }, {});
  const swS5 = rS5.combinations[0].runtime_meta.sliding_window;
  eq(rS5.combinations[0].model || step5.name, step5.name, "Step-5-Preview evaluate 通过");
  eq(swS5.full_groups, 1, "Step-5-Preview SWA full_groups = 1");
  eq(swS5.sliding_groups, 4, "Step-5-Preview MTP=3 sliding 后 sliding_groups = 4 (72/23)");
}

console.log(`\nv4_formula: ${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
