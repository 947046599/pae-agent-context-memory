// Reference vectors independently evaluated from vLLM v0.35.0 and Ascend
// v0.35.0rc1, with real config.json files. Variants with identical results
// share one record. Each ppN is [worker page strides, common blocks, P, D].
// 950DT / auto KV / no spec / 20 GiB per rank / 4096 + 1024 / MML=8192.
// Sources: get_pp_indices, kv_cache_planning, single_type_kv_cache_manager,
// Ascend cache_config for V4.1, Step5 and GLM5Next, and Mooncake truncation.
const assert = require("node:assert/strict");
const { K, C, ms, get, input, combo, bridge } = require("./capacity_helpers.cjs");
const reference = require("./pp-v035.json");

function fixed(m, tp, variant) {
  const i = input(m, tp, variant);
  i.input_len = 4096;
  i.kv_cache_memory_gb = 20;
  i.serving.max_model_len = 8192;
  i.serving.async_scheduling = true;
  return i;
}

let topologies = 0;
for (const m of ms) {
  const ref = reference[m.name];
  for (const v of C.variantOptions(m)) {
    for (const pp of [1, 2, 4, 8]) {
      const i = fixed(m, ref.tp, v);
      const label = m.name + "/" + v.repo + "/PP" + pp;
      i.pp = pp;
      i.num_npus *= pp;
      const c = combo(i);
      const stride = pp === 1 ? [c.runtime_meta.physical_bytes_per_block]
        : c.pp_stages.map(s => s.physical_bytes_per_block);
      assert.deepEqual([stride, c.num_blocks, c.pd_concurrency.prefill.total_concurrency,
        c.pd_concurrency.decode.total_concurrency], ref["pp" + pp], label);
      assert.equal(c.runtime_meta.feasibility.required_blocks, ref.startup, label);
      assert.equal(c.dp, 1);
      if (pp > 1) {
        assert.equal(c.runtime_meta.stage_weight_source, "estimated");
        assert.equal(c.pp_layer_partition.reduce((a, b) => a + b), ref.layers);
        assert.equal(c.pp_stages.length, pp);
        assert.equal(c.num_blocks, Math.min(...c.pp_stages.map(s => s.local_num_blocks)));
        for (const stage of c.pp_stages) {
          assert.equal(stage.num_blocks, c.num_blocks);
          assert.equal(stage.allocated_bytes, c.num_blocks * stage.physical_bytes_per_block);
          assert.equal(stage.local_num_blocks, Math.floor(20 * 2 ** 30 / stage.physical_bytes_per_block));
        }
      } else assert.equal(c.pp_stages, undefined);
      topologies++;
    }
  }
}
assert.equal(ms.length, 85);
assert.equal(topologies, 744);

const { resolvePartition, topology } = K.pp;
assert.deepEqual(resolvePartition(null, 61, 4), [15, 15, 16, 15]);
assert.deepEqual(resolvePartition("", 45, 4), [11, 11, 12, 11]);
assert.deepEqual(resolvePartition(" 1,2, 3, 39 ", 45, 4), [1, 2, 3, 39]);
for (const invalid of ["1,44", "1,2,3,40", "1,,3,41", "1,2,1.5,40.5", [-1,2,3,41], [1,2,3,true]]) {
  assert.throws(() => resolvePartition(invalid, 45, 4));
}
assert.throws(() => resolvePartition([0, 45], 45, 2), /0 层/);
assert.throws(() => resolvePartition(null, 4, 5), /主干层数/);
assert.throws(() => topology({ tp: 1, dp: 1, pp: 3 }, 2), /A3/);
assert.equal(topology({ tp: 2, pp: 4, num_npus: 8 }, 2).dp, 2);
assert.throws(() => topology({ tp: 2, pp: 4, dp: 1, num_npus: 8 }, 2), /不匹配/);

const base = fixed(get("Qwen3-8B"), 2);
delete base.num_npus;
delete base.checkpoint_weight_gb_per_npu;
delete base.kv_cache_memory_gb;
Object.assign(base, { tp: 2, dp: 2, pp: 3, pp_layer_partition: "12,12,12" });
for (const stage of [0, 1, 2]) {
  const weights = [1, 1, 1];
  weights[stage] = 30;
  const c = combo({ ...base, pp_stage_weights_gb: weights });
  assert.equal(c.pp_binding_stage, stage);
  assert.deepEqual(c.pp_pool_binding_stages, [stage]);
  assert.equal(c.weight_per_npu_gb, 30);
  assert.deepEqual(c.pp_prefill_binding_stages, [0, 1, 2]);
  assert.deepEqual(c.pp_decode_binding_stages, [0, 1, 2]);
  assert.equal(c.pd_concurrency.prefill.total_concurrency, c.pp_stages[0].prefill_per_rank * 2);
  assert.equal(c.pd_concurrency.decode.total_concurrency, c.pp_stages[0].decode_per_rank * 2);
}
const equal = { ...base, pp_stage_weights_gb: [1, 1, 1] };
const c = combo(equal);
const blocks = c.runtime_meta.feasibility.required_blocks;
for (const n of [blocks, blocks - 1]) {
  const r = combo({ ...equal, kv_cache_memory_gb: n * c.bytes_per_block / 2 ** 30 });
  assert.equal(r.num_blocks, n);
  assert.equal(r.runtime_meta.feasibility.feasible, n === blocks);
}
const fail = combo({ ...base, pp_stage_weights_gb: [1, 200, 1], kv_cache_memory_gb: 10 });
assert.deepEqual(fail.pp_failed_stages, [1]);
assert.match(fail.runtime_meta.feasibility.reasons[0], /^PP1 .*显存不足/);
assert.throws(() => combo({ ...equal, pipeline_parallel_size: 2 }), /不一致/);
assert.throws(() => combo({ ...equal, pp: 1.5 }), /正整数/);

const moe = fixed(get("DeepSeek-V3.2"), 2);
const estimate = bridge.mergeOverrides(moe, { dp: 2, pipeline_parallel_size: 4 });
assert.equal(estimate.num_npus, 16);
assert.equal(combo(estimate).ep, 4);
assert.equal(combo({ ...estimate, ep: 0 }).ep, 2);
assert.throws(() => combo({ ...estimate, ep: 8 }), /整除/);
assert.equal(combo(bridge.mergeOverrides(estimate, { num_npus: 24 })).dp, 3);
assert.throws(() => bridge.mergeOverrides(estimate, { num_npus: 24, dp: 2 }), /不匹配/);

const T = name => ({ name, dtype: "BF16", shape: [16, 16], bytes: 512 });
const tensors = ["model.embed_tokens.weight", "model.layers.0.norm.weight",
  "model.layers.2.self_attn.q_proj.weight", "model.norm.weight", "lm_head.weight",
  "model.visual.layers.7.attn.q_proj.weight", "mtp.layers.0.self_attn.q_proj.weight",
  "model.layers.2.engram.table.weight", "model.layers.2.engram.wkv.weight"].map(T);
const opts = { ppPartition: [1, 2, 1], tp: 1, ep: 1, mainLayers: 4 };
const bytes = (o, ts = tensors) => K.checkpoint.rowsFromTensors(ts, { ...opts, ...o }).stageBytes;
assert.deepEqual(bytes({}), [1536, 1024, 1024]);
assert.deepEqual(bytes({ enableMtp: true }), [1536, 1024, 2048]);
assert.deepEqual(bytes({ enableMtp: true }, [...tensors, T("mtp.embed_tokens.weight")]), [1536, 1024, 2048]);
assert.deepEqual(bytes({ tieWordEmbeddings: true }), [1536, 1024, 1024]);
const dsparkWkv = [T("mtp.0.attn.wkv.weight"), T("mtp.0.main_proj.weight")];
assert.deepEqual(bytes({ enableMtp: true, modelType: "deepseek_v4", specMethod: "dspark" },
  dsparkWkv), [0, 0, 1536]);
assert.deepEqual(bytes({ modelType: "deepseek_v4" }, [T("hc_head_fn")]), [512, 512, 512]);
assert.throws(() => combo({ ...equal, speculative_config: { enable_adaptive_verification: true } }), /自适应验证/);
assert.throws(() => combo({ ...equal, attention_config: { hisparse_config: {} } }), /HiSparse/);
assert.throws(() => combo({ ...equal, additional_config: { shared_engram: {} } }), /shared_engram/);
assert.throws(() => K.pp.compatibility({ architectures: ["HYV4FlashForCausalLM"] }), /PP=1/);
assert.match(K.pp.compatibility({ architectures: ["CustomLM"] }), /PP 支持未验证/);
assert.match(K.pp.compatibility({ architectures: ["Qwen3ForCausalLM"] }, 3, "dspark"), /未验证/);
assert.equal(K.pp.compatibility({ architectures: ["DeepseekV41ForCausalLM"] }, 3, "dspark"), null);
assert.equal(c.max_concurrent_batches, 4);
assert.equal(combo({ ...equal, serving: { ...equal.serving, async_scheduling: false } }).max_concurrent_batches, 3);

const v4 = fixed(get("DeepSeek-V4-Flash-0731"), 8);
v4.num_npus = 32;
v4.pp = 4;
v4.spec_method = "dspark";
const plain = combo(v4);
v4.serving.num_speculative_tokens = 3;
const draft = combo(v4);
assert.deepEqual(plain.pp_layer_partition, draft.pp_layer_partition);
assert.ok(draft.pp_stages[3].bytes_per_block > plain.pp_stages[3].bytes_per_block);
assert.equal(draft.pp_stages[0].bytes_per_block, plain.pp_stages[0].bytes_per_block);

console.log(topologies + " PP topologies, stage budgets, boundaries and tensor ownership passed");
