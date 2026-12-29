#!/usr/bin/env node
'use strict';

var path = require('path');
var frontend = path.join(__dirname, '..', '..', 'frontend');
var VPP = require(path.join(frontend, 'vllm-scheduler', 'js', 'parser.js'));
var map = require(path.join(frontend, 'query', 'servicelog_map.js'));

var pass = 0, fail = 0;
function ok(cond, msg) {
  if (cond) pass++;
  else { fail++; console.error('  ✗ ' + msg); }
}

ok(typeof map.mapFoundToParams === 'function', 'mapFoundToParams');
ok(typeof map.pickLogRecord === 'function', 'pickLogRecord');
ok(typeof map.contextFromSnapshot === 'function', 'contextFromSnapshot');
ok(map.mapFoundToParams(null) === null, 'null found → null');
ok(map.mapFoundToParams({ memLines: [{ hbmTotal: 60.96 }] }).npu_hbm_gib === 60.96,
  'npu_hbm_gib 回退 memLines[0].hbmTotal');
ok(map.mapFoundToParams({ enforceEager: true }).enforce_eager === true,
  'enforceEager mapped');
ok(map.mapFoundToParams({ enforce_eager: false }).enforce_eager === false,
  'enforce_eager false mapped');

var emptyCtx = map.contextFromSnapshot(null);
ok(emptyCtx.ready === false && emptyCtx.params === null, 'no snapshot → ready false, no throw');

var dsv4Log = [
  "(APIServer pid=1) INFO 09-18 15:46:46 [api_utils.py:273] non-default args: {'model_tag': '/home/weights/DeepSeek-V4-Flash-w8a8-mtp', 'model': '/home/weights/DeepSeek-V4-Flash-w8a8-mtp', 'max_model_len': 133120, 'quantization': 'ascend', 'pipeline_parallel_size': 4, 'tensor_parallel_size': 2, 'enable_expert_parallel': True, 'gpu_memory_utilization': 0.88, 'enable_prefix_caching': False, 'max_num_batched_tokens': 8192, 'max_num_seqs': 64, 'async_scheduling': True, 'speculative_config': {'num_speculative_tokens': 3, 'method': 'mtp'}}",
  "(APIServer pid=1) WARNING 09-18 15:46:48 [utils.py:1261] For deepseek_v4 model, block size should be 32, 64 or 128. Setting block size to 32 for better performance.",
  "(EngineCore pid=2) INFO 09-18 15:47:09 [core.py:116] Initializing a V1 LLM engine (v0.26.0) with config: model='/home/weights/DeepSeek-V4-Flash-w8a8-mtp', speculative_config=SpeculativeConfig(method='mtp', model='x', num_spec_tokens=3), dtype=torch.bfloat16, max_seq_len=133120, tensor_parallel_size=2, pipeline_parallel_size=4, data_parallel_size=1, kv_cache_dtype=bfloat16",
  "(EngineCore pid=2) INFO 09-18 15:47:09 [multiproc_executor.py:140] DP group leader: node_rank=0, master_addr=127.0.0.1, world_size=8, local_world_size=8",
  "(Worker_PP0_TP0_EP0 pid=3) INFO 09-18 15:50:56 [model_runner_v1.py:3710] Loading model weights took 36.3475 GB",
  "(Worker_PP1_TP0_EP0 pid=4) INFO 09-18 15:50:59 [model_runner_v1.py:3710] Loading model weights took 35.3462 GB",
  "(Worker_PP3_TP1_EP1 pid=8) INFO 09-18 15:51:16 [model_runner_v1.py:3710] Loading model weights took 37.4116 GB",
  "(Worker_PP0_TP0_EP0 pid=3) INFO 09-18 15:51:30 [worker.py:598] Available KV cache memory: 15.88 GiB",
  "(EngineCore pid=2) INFO 09-18 15:51:31 [kv_cache_utils.py:2219] GPU KV cache size: 5,434,307 tokens",
  "(EngineCore pid=2) INFO 09-18 15:51:31 [kv_cache_utils.py:2220] Maximum concurrency for 133,120 tokens per request: 40.82x",
  "(W918 x) INFO [worker.py:1] # NPU memory: total=62.75 GiB",
  "(W918 x) INFO [worker.py:2] model weights take 37.41 GiB; non_torch_memory takes 0.51 GiB",
  "(Worker_PP0_TP1_EP1 pid=60494) INFO 09-18 15:51:51 [worker.py:819] Free memory on device (60.59/60.96 GiB) on startup. Desired GPU memory utilization is (0.88, 53.64 GiB). Actual usage: 36.35 GiB for weights, 0.92 GiB for peak activation, 0.49 GiB for non-torch memory, 0.77 GiB for NPU graph memory. Replace gpu_memory_utilization with `--kv-cache-memory=16069001113` (14.97 GiB) to fit into requested memory. Current KV cache memory: 15.88 GiB. After warmup: torch reserved memory 50.76 GiB, torch allocated memory 50.13 GiB."
].join('\n');

var found = VPP.parseServiceLog(dsv4Log).found;
var params = map.mapFoundToParams(found);
ok(params && params.modelId === 'DeepSeek-V4-Flash-w8a8-mtp', 'modelId basename = ' + (params && params.modelId));
ok(params.dp === 1 && params.tp === 2 && params.pp === 4, 'dp/tp/pp');
ok(params.ep === 2, 'ep (enableEP)');
ok(params.max_model_len === 133120, 'max_model_len');
ok(params.max_num_seqs === 64, 'max_num_seqs');
ok(params.max_num_batched_tokens === 8192, 'mnbt');
ok(params.gpu_memory_utilization === 0.88, 'gpu_memory_utilization');
ok(params.block_size === 32, 'block_size');
ok(params.num_speculative_tokens === 3, 'MTP spec');
ok(params.prefix_caching === false, 'prefix_caching');
ok(params.async_scheduling === true, 'async_scheduling');
ok(params.world_size === 8, 'world_size');
ok(params.kv_tokens === 5434307, 'kv_tokens');
ok(params.max_conc === 40.82, 'max_conc');
ok(params.kv_avail_gib === 15.88, 'kv_avail_gib');
ok(params.npu_hbm_gib === 62.75, 'npu_hbm_gib (NPU memory 行优先于 memLines)');
ok(params.weights_take_gib === 37.41, 'weights_take_gib');
ok(params.non_torch_gib === 0.51, 'non_torch_gib');
ok(Array.isArray(params.weights_gb) && params.weights_gb.length === 3, 'weights_gb');
ok(Array.isArray(params.mem_lines) && params.mem_lines.length === 1
  && params.mem_lines[0].hbmTotal === 60.96, 'mem_lines mapped');

var rec = { name: 'server.log', found: found };
ok(map.pickLogRecord({ pdMode: 'colocated', log: rec }).slot === 'log', 'colocated → log');
ok(map.pickLogRecord({ pdMode: 'disagg', logD: rec, logP: { name: 'p.log', found: found } }).slot === 'logD', 'disagg prefers logD');
ok(map.pickLogRecord({ pdMode: 'disagg', logP: rec }).slot === 'logP', 'disagg fallback logP');
ok(map.pickLogRecord({ pdMode: 'colocated', logD: rec, logAny: rec }).slot === 'logD', 'logAny identity → named slot');

var ctx = map.contextFromSnapshot({
  pdMode: 'colocated',
  group_id: 'g1',
  group_name: 'demo',
  log: rec,
  logAny: rec
});
ok(ctx.ready === true && ctx.group_id === 'g1' && ctx.slot === 'log' && ctx.name === 'server.log',
  'context metadata');
ok(ctx.params && ctx.params.modelId === params.modelId && ctx.params.kv_tokens === 5434307,
  'context params === mapFoundToParams');

var noLog = map.contextFromSnapshot({ pdMode: 'colocated', group_id: 'g1', log: null });
ok(noLog.ready === false && noLog.params === null && noLog.group_id === 'g1', 'mounted group without log');

console.log(fail ? ('FAIL ' + fail + '  pass ' + pass) : ('ok  ' + pass + ' pass'));
process.exit(fail ? 1 : 0);
