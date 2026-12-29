// vLLM 0.35 / Ascend 0.35rc1. Synthetic budgets isolate allocation from checkpoint size.
const assert = require("node:assert/strict");
const { K, input, get, run, combo, bridge } = require("./capacity_helpers.cjs");

function scenario(name, options = {}, serving = {}) {
  const base = input(get(name), serving.tp || 8);
  return {
    ...base, input_len: 4096, output_len: 1024, kv_cache_memory_gb: 20,
    ...options, serving: { ...base.serving, max_model_len: 8192, ...serving },
  };
}

const ds = "DeepSeek-V3.2";
const sync = scenario(ds, {input_len: 4095}, {num_speculative_tokens: 1, async_scheduling: false});
const dec = combo(sync).pd_concurrency.decode;
// check_stop at token 1024. Verify token 1023 and a draft, reserve one more.
assert.equal(dec.end_slot_tokens, 4095 + 1023 + 1 + 1);
assert.equal(dec.peak_held_blocks, 40);
assert.equal(dec.total_concurrency, Math.floor(1920 / 40));
assert.equal(dec.lifetime_curve.at(-1).held, dec.end_held_blocks);
const single = combo({...sync, output_len: 1}).pd_concurrency.decode;
assert.equal(single.peak_held_blocks, 32);
assert.equal(single.end_slot_tokens, 4096);
const asyncCase = combo({...sync, async_scheduling: true, async_scheduling_depth: 3});
assert.equal(asyncCase.pd_concurrency.decode.end_slot_tokens, 5122);
assert.equal(asyncCase.pd_concurrency.decode.processed_tokens, 5120 - 1 - 2 * 2);

// SWA only, 3 full chunks and a tail. Running chunks retain lookahead.
// At chunk three PP3 protects both prior chunks. PP1 reclaims the older ones.
const group = [{kind:"swa", count:1, window:1, blockSize:128}];
const chunk = (depth, spec) => K.poolSolver.evalAdmissionAndChunkPeak(group, 385, 0,
  {mnbts:128, inFlightCap:depth * 128, spec, asyncOn:false});
assert.equal(chunk(1, 1).multi_chunk_peak, 2);
assert.equal(chunk(3, 1).multi_chunk_peak, 4);
assert.equal(chunk(3, 0).multi_chunk_peak, 3);

const sparse = scenario(ds, {
  indexer_kv_dtype: "int8",
  quant_description: {
    "model.layers.1.indexer.quant_type": "INT8_DYNAMIC",
    "model.layers.60.indexer.quant_type": "FLOAT",
  },
});
const mixed = run(sparse);
const main = (512 + 64) * 2;
const bf = main + 256, int8 = main + 130;
assert.equal(mixed.kv_bytes_per_token, 60 * bf + int8);
assert.equal(mixed.glm_dsa_structural.indexer_counts.unquantized, 60);
const partitioned = combo({...sparse, pp:2, pp_layer_partition:[3,58], num_npus:16});
const [head, tail] = partitioned.pp_stages;
assert.equal(head.bytes_per_block, 128 * (2 * bf + int8));
assert.equal(tail.bytes_per_block, 128 * 58 * bf);
assert.equal(head.mem_components.activationMoeBytes, 0);
assert.ok(head.mem_components.activationFfnBytes > 0);
assert.equal(head.mem_components.hcclMC2, 0);
assert.ok(head.mem_components.hcclPP > 0);
assert.equal(head.mem_components.activationLogitsBytes, 0);
assert.ok(tail.mem_components.activationLogitsBytes > 0);
assert.ok(tail.mem_components.activationMoeBytes > 0);
const fallbackA3 = run({...sparse, num_npus:4, device_type:"A3", quantization:"w8a8",
  quant_description: {"model.layers.2.indexer.wq_b.weight":"W8A8_DYNAMIC",
    "model.layers.2.indexer.quant_type":"FLOAT"}});
assert.equal(fallbackA3.kv_bytes_per_token, 61 * bf);

const v4 = scenario("DeepSeek-V4-Flash");
assert.throws(() => run({...v4, indexer_kv_dtype:"int8"}), /索引/);
assert.throws(() => run({...v4, indexer_kv_dtype:"mxfp4"}), /索引/);
const v41 = scenario("DeepSeek-V4.1-Flash", {
  attention_config:{backend:"FLASHMLA_MEGA_ATTN_DSV41"},
}, {tp:1});
assert.equal(combo(v41).bytes_per_block, 3 * 131072 + 128 * 528);
assert.equal(combo({...v41, attention_config:{}}).bytes_per_block, 3 * 131072 + 128 * 544);
assert.throws(() => run({...v41, num_npus:2, pp:2}), /FlashMLA/);
assert.throws(() => run({...v41, num_npus:2, tp:2}), /FlashMLA/);

const mini = scenario("MiniMax-M3", {kv_cache_dtype:"int8", device_type:"A2", quantization:"w8a8"});
// TP8 replicates the 4 KV heads to one per rank. The index is replicated too.
assert.equal(combo(mini).bytes_per_block, 128 * (57 * (128 * 2 + 4 + 128 + 4) + 3 * 128 * 4));
assert.throws(() => run({...mini, device_type:"950DT"}), /INT8|int8/);
assert.throws(() => run({...mini, kv_cache_dtype:"fp8_e4m3"}), /fp8/);
// Ascend MiniMax-M3 compact FP8 rows on 950: 64 B data + 8 two-byte scales.
const m3fp = scenario("MiniMax-M3", {kv_cache_dtype:"fp8"});
const compactRow = 52 * 160 + 5 * 256 + 57 * 128 + 3 * 512;
assert.equal(combo(m3fp).bytes_per_block, 128 * compactRow);
assert.equal(combo({...m3fp, indexer_kv_dtype:"mxfp4"}).bytes_per_block,
  128 * (52 * 160 + 5 * 256 + 57 * 68 + 3 * 512));
assert.equal(combo({...m3fp, kv_transfer_config:{kv_connector:"Other"}}).bytes_per_block,
  128 * (57 * 384 + 3 * 512));
assert.equal(combo({...m3fp, kv_cache_dtype_skip_layers:["4"]}).bytes_per_block,
  128 * (compactRow + 768 - 288));
assert.equal(combo({...mini, kv_cache_dtype_skip_layers:[0,1,2,57,58,59]}).bytes_per_block,
  128 * (54 * 392 + 3 * 768 + 3 * 512));
const cut = combo({...m3fp, pp:2, num_npus:16, pp_layer_partition:[4,56]}).pp_stages;
assert.equal(cut[0].bytes_per_block, 128 * (3 * 512 + 384));
assert.equal(cut[1].bytes_per_block, 128 * (compactRow - 3 * 512 - 384));
const native = {cache_config:{cache_dtype:"fp8_e4m3", kv_cache_dtype_skip_layers:["4"],
  kv_cache_memory_bytes:20 * 2 ** 30}, attention_config:{indexer_kv_dtype:"mxfp4"}};
const nested = {...input(get("MiniMax-M3")), ...native};
assert.equal(combo(nested).bytes_per_block, 128 * (compactRow - 57 * 60 + 512 - 160));
assert.equal(combo(bridge.mergeOverrides(scenario("MiniMax-M3"), native, {})).bytes_per_block,
  combo(nested).bytes_per_block);
assert.throws(() => run(scenario(ds, {kv_cache_memory_gb:null},
  {cache_config:{kv_cache_memory_bytes:-1}})), /kv_cache_memory_gb/);
const draft = {...sync, speculative_config:{method:"mtp", num_speculative_tokens:2}};
assert.equal(combo(draft).pd_concurrency.decode.end_slot_tokens, 4095 + 1023 + 4);
assert.equal(combo(bridge.mergeOverrides(draft, {num_speculative_tokens:0},
  {resliceCachedWeights:()=>({total:25})})).pd_concurrency.decode.end_slot_tokens, 4095 + 1023);

const a2 = scenario("Qwen3-30B-A3B", {device_type:"A2", quantization:"bf16"});
assert.equal(combo(a2).mem_components.hcclMC2, 0);
assert.ok(combo({...a2, num_npus:16, dp:2}).mem_components.hcclMC2 > 0);
assert.equal(combo({...a2, num_npus:16, dp:2, enable_lora:true}).mem_components.hcclMC2, 0);
const q = scenario("Qwen3-8B", {npu_hbm_override_gb:32, kv_cache_memory_gb:1.28});
const captured = bridge.mergeOverrides({...q, aclgraph_count:5},
  {compilation_config:{cudagraph_capture_sizes:[4, 4, 8, 0]}, enforce_eager:true}, {});
assert.equal(combo(captured).npu_graph_gb, 0);
assert.equal(combo(bridge.mergeOverrides(captured, {enforce_eager:false}, {})).npu_graph_gb,
  combo({...q, aclgraph_count:2}).npu_graph_gb);
const eager = combo(bridge.mergeOverrides(q, {enforce_eager:true}, {}));
assert.equal(eager.npu_graph_gb, 0);
assert.equal(eager.runtime_meta.feasibility.feasible, true);
assert.equal(combo(q).runtime_meta.feasibility.physical_fit, false);
assert.equal(combo({...q, compilation_config:{cudagraph_mode:"NONE"}}).npu_graph_gb, 0);
assert.equal(combo({...q, enforce_eager:true, free_memory_gb:10}).runtime_meta.feasibility.startup_fit, false);
assert.equal(combo({...q, enforce_eager:true}).num_blocks, combo(q).num_blocks);

for (const name of ["Step-3.5-Flash", "Step-3.7-Flash", "Step-5-Preview"]) {
  const opts = scenario(name);
  assert.equal(run({...opts, pp:4, num_npus:32}).kv_bytes_per_token, run(opts).kv_bytes_per_token);
}
console.log("Runtime and cache boundaries passed");
