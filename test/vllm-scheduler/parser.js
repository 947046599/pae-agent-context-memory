// parser.js 单元测试：model 正则 + 服务化日志 + aisbench HTML
global.window = {};
const fs = require('fs');
const path = require('path');
const VPP = require('../../frontend/vllm-scheduler/js/parser.js');
let fail = 0;
const ok = (cond, msg) => { console.log((cond ? '  PASS ' : '  FAIL ') + msg); if (!cond) fail++; };

// ---- 服务化日志（合成，含 model 引号与 max_model_len 干扰项）----
const log = `
INFO 03-01 10:00:01 [config.py:xx] model='Qwen/Qwen3-235B-A22B-Instruct', tokenizer=..., trust_remote_code=True
INFO 03-01 10:00:01 [config.py:xx] max_model_len=4096, max_num_batched_tokens=16384, max_num_seqs=1024
INFO 03-01 10:00:01 [arg_utils.py:xx] chunked_prefill_enabled=True, long_prefill_token_threshold=0
INFO 03-01 10:00:01 [worker.py:xx] # NPU memory: total=62.75 GiB
INFO 03-01 10:00:02 [worker.py:xx] # NPU KV cache size: 28,835,840 tokens
INFO 03-01 10:00:02 [worker.py:xx] Maximum concurrency for 256 tokens per request: 159.32x
INFO 03-01 10:00:02 [worker.py:xx] gpu_memory_utilization=0.9
INFO 03-01 10:00:05 [scheduler.py:xx] Running: 512 reqs Waiting: 2340 reqs
INFO 03-01 10:00:15 [scheduler.py:xx] Running: 960 reqs Waiting: 5100 reqs
`;
const r1 = VPP.parseServiceLog(log);
ok(r1.found.model === 'Qwen/Qwen3-235B-A22B-Instruct', `model 提取（不受 max_model_len 干扰）= ${r1.found.model}`);
ok(r1.found.mml === 4096, `max_model_len = ${r1.found.mml}`);
ok(r1.found.mnbt === 16384, `mnbt = ${r1.found.mnbt}`);
ok(r1.found.mns === 1024, `mns = ${r1.found.mns}`);
ok(r1.found.chunked === true, `chunked = ${r1.found.chunked}`);
ok(r1.found.kvTokens === 28835840, `kvTokens（含千分位逗号）= ${r1.found.kvTokens}`);
ok(r1.found.maxConc === 159.32, `maxConc = ${r1.found.maxConc}`);
ok(r1.found.gpuMemUtil === 0.9, `gpuMemUtil = ${r1.found.gpuMemUtil}`);
ok(r1.found.npuHbmGiB === 62.75, `npuHbmGiB(# NPU memory 行)= ${r1.found.npuHbmGiB}`);
ok(r1.found.pdHint === 'colocated', `无 KV transfer 时 pdHint = ${r1.found.pdHint}`);
ok(r1.stats.maxRunning === 960 && r1.stats.maxWaiting === 5100, `统计 Running/Waiting max = ${r1.stats.maxRunning}/${r1.stats.maxWaiting}`);

// model= 无引号（部分日志格式）→ 不应误提取 max_model_len
const r2 = VPP.parseServiceLog("args: max_model_len=8192, dtype=float16");
ok(r2.found.model == null, `无引号 model 不误匹配（得到 ${r2.found.model}）`);

// ---- non-default args: {...}（Python repr dict 格式，真实日志片段）----
// 特征：单引号键值、True/False、嵌套 dict、KVTransferConfig(...) 对象构造、超长单行
const ndLog = `INFO 03-01 10:00:01 [arg_utils.py:xx] non-default args: {'model_tag': '/a3_inference/itask/workdir/models/glm5.1-w8a8-v2', 'enable_auto_tool_choice': True, 'tool_call_parser': 'glm47', 'port': 8100, 'model': '/a3_inference/itask/workdir/models/glm5.1-w8a8-v2', 'trust_remote_code': True, 'seed': 1024, 'max_model_len': 202752, 'quantization': 'ascend', 'enforce_eager': True, 'served_model_name': ['auto'], 'model_loader_extra_config': {'enable_multithread_load': True, 'num_threads': 8}, 'distributed_executor_backend': 'mp', 'pipeline_parallel_size': 4, 'master_addr': '10.234.0.11', 'master_port': 14435, 'nnodes': 2, 'tensor_parallel_size': 8, 'enable_expert_parallel': True, 'block_size': 128, 'enable_prefix_caching': True, 'otlp_traces_endpoint': 'https://antcollector.alipay.com/namespace/aicloud/task/otlptrace/otlp/api/v1/traces', 'max_num_batched_tokens': 4096, 'max_num_seqs': 128, 'async_scheduling': False, 'kv_transfer_config': KVTransferConfig(kv_connector='MultiConnector', engine_id='prefill-0', kv_buffer_device='npu', kv_buffer_size=1000000000.0, kv_role='kv_producer', kv_rank=None, kv_parallel_size=1, kv_ip='127.0.0.1', kv_port=31112, kv_connector_extra_config={'connectors': [{'kv_connector': 'MooncakeConnectorV1', 'kv_buffer_device': 'npu', 'kv_role': 'kv_producer', 'kv_rank': 0, 'kv_port': '31112', 'kv_connector_extra_config': {'use_ascend_direct': True, 'prefill': {'dp_size': 1, 'tp_size': 8, 'pp_size': 4}, 'decode': {'dp_size': 8, 'tp_size': 4}}}, {'kv_connector': 'AscendStoreConnector', 'kv_role': 'kv_producer', 'kv_connector_extra_config': {'lookup_rpc_port': '0'}}]}, kv_connector_module_path=None, enable_permute_local_kv=False, kv_load_failure_policy='fail'), 'additional_config': {'multistream_overlap_shared_expert': False, 'enable_npugraph_ex': False, 'recompute_scheduler_enable': False, 'enable_flashcomm1': True, 'enable_fused_mc2': True, 'enable_dsa_cp': True}, 'profiler_config': ProfilerConfig(profiler='torch', set=1)}
INFO 03-01 10:00:02 [worker.py:xx] # NPU KV cache size: 1,234,567,890 tokens
`;
const r2b = VPP.parseServiceLog(ndLog);
ok(r2b.found.mnbt === 4096, `dict: max_num_batched_tokens = ${r2b.found.mnbt}`);
ok(r2b.found.mns === 128, `dict: max_num_seqs = ${r2b.found.mns}`);
ok(r2b.found.mml === 202752, `dict: max_model_len = ${r2b.found.mml}`);
ok(r2b.found.blockSize === 128, `dict: block_size = ${r2b.found.blockSize}`);
ok(r2b.found.prefixCaching === true, `dict: enable_prefix_caching = ${r2b.found.prefixCaching}`);
ok(r2b.found.tp === 8 && r2b.found.pp === 4 && r2b.found.nnodes === 2, `dict: 部署 TP×PP×节点 = ${r2b.found.tp}×${r2b.found.pp}×${r2b.found.nnodes}`);
ok(r2b.found.enableEP === true, `dict: enable_expert_parallel = ${r2b.found.enableEP}`);
ok(r2b.found.enforceEager === true, `dict: enforce_eager = ${r2b.found.enforceEager}`);
ok(r2b.found.pdHint === 'disagg', `dict: pdHint = ${r2b.found.pdHint}`);
ok(r2b.found.kvRole === 'producer', `dict: kvRole = ${r2b.found.kvRole}`);
ok(r2b.found.ep === 8, `dict: EP = DP×TP = ${r2b.found.ep}（顶层缺 DP 时按 1×TP）`);
ok(r2b.found.pParallel && r2b.found.pParallel.dp === 1 && r2b.found.pParallel.tp === 8 && r2b.found.pParallel.pp === 4 && r2b.found.pParallel.ep === 8,
  `dict: P 并行 DP×TP×PP×EP = ${JSON.stringify(r2b.found.pParallel)}`);
ok(r2b.found.dParallel && r2b.found.dParallel.dp === 8 && r2b.found.dParallel.tp === 4 && r2b.found.dParallel.ep === 32,
  `dict: D 并行 DP×TP×EP = ${JSON.stringify(r2b.found.dParallel)}`);
const rEp = VPP.parseServiceLog("non-default args: {'data_parallel_size': 2, 'tensor_parallel_size': 4, 'enable_expert_parallel': True}");
ok(rEp.found.ep === 8 && rEp.found.pParallel.ep === 8, `enable_expert_parallel=True → EP=DP×TP = ${rEp.found.ep}`);
const rEpOff = VPP.parseServiceLog("non-default args: {'data_parallel_size': 2, 'tensor_parallel_size': 4, 'enable_expert_parallel': False}");
ok(rEpOff.found.ep == null && rEpOff.found.enableEP === false, `enable_expert_parallel=False 不推导 EP（${rEpOff.found.ep}）`);
ok(r2b.found.quantization === 'ascend', `dict: quantization = ${r2b.found.quantization}`);
ok(r2b.found.model === '/a3_inference/itask/workdir/models/glm5.1-w8a8-v2', `dict: model = ${r2b.found.model}`);
ok(r2b.found.kvTokens === 1234567890, `dict 行混排: KV cache 逐行仍提取 = ${r2b.found.kvTokens}`);
ok(r2b.found.mnbt !== 1000000000, `dict: 不误取 kv_buffer_size（${r2b.found.mnbt}）`);
ok(r2b.found.asyncSched === false, `dict: async_scheduling = ${r2b.found.asyncSched}（non-default args 权威源）`);

// ---- DSV4 PP4TP2 服务化日志（真实 server.log 片段形态）----
// 新版 vLLM 无 # 前缀的 KV cache 行、并发行数字带千分位、speculative_config 嵌套 dict、
// 逐 worker 权重行（PP×TP）、world_size 行 —— kv-calculator 日志预填/对拍锚点依赖这些字段
const dsv4Log = `
(APIServer pid=1) INFO 09-18 15:46:46 [api_utils.py:273] non-default args: {'model_tag': '/home/weights/DeepSeek-V4-Flash-w8a8-mtp', 'model': '/home/weights/DeepSeek-V4-Flash-w8a8-mtp', 'max_model_len': 133120, 'quantization': 'ascend', 'pipeline_parallel_size': 4, 'tensor_parallel_size': 2, 'enable_expert_parallel': True, 'gpu_memory_utilization': 0.88, 'enable_prefix_caching': False, 'max_num_batched_tokens': 8192, 'max_num_seqs': 64, 'async_scheduling': True, 'speculative_config': {'num_speculative_tokens': 3, 'method': 'mtp'}}
(APIServer pid=1) WARNING 09-18 15:46:48 [utils.py:1261] For deepseek_v4 model, block size should be 32, 64 or 128. Setting block size to 32 for better performance.
(EngineCore pid=2) INFO 09-18 15:47:09 [core.py:116] Initializing a V1 LLM engine (v0.26.0) with config: model='/home/weights/DeepSeek-V4-Flash-w8a8-mtp', speculative_config=SpeculativeConfig(method='mtp', model='x', num_spec_tokens=3), dtype=torch.bfloat16, max_seq_len=133120, tensor_parallel_size=2, pipeline_parallel_size=4, data_parallel_size=1, kv_cache_dtype=bfloat16
(EngineCore pid=2) INFO 09-18 15:47:09 [multiproc_executor.py:140] DP group leader: node_rank=0, master_addr=127.0.0.1, world_size=8, local_world_size=8
(Worker_PP0_TP0_EP0 pid=3) INFO 09-18 15:50:56 [model_runner_v1.py:3710] Loading model weights took 36.3475 GB
(Worker_PP1_TP0_EP0 pid=4) INFO 09-18 15:50:59 [model_runner_v1.py:3710] Loading model weights took 35.3462 GB
(Worker_PP3_TP1_EP1 pid=8) INFO 09-18 15:51:16 [model_runner_v1.py:3710] Loading model weights took 37.4116 GB
(Worker_PP0_TP0_EP0 pid=3) INFO 09-18 15:51:30 [worker.py:598] Available KV cache memory: 15.88 GiB
(EngineCore pid=2) INFO 09-18 15:51:31 [kv_cache_utils.py:2219] GPU KV cache size: 5,434,307 tokens
(EngineCore pid=2) INFO 09-18 15:51:31 [kv_cache_utils.py:2220] Maximum concurrency for 133,120 tokens per request: 40.82x
`;
const rDsv4 = VPP.parseServiceLog(dsv4Log + `
(W918 x) INFO [worker.py:1] # NPU memory: total=62.75 GiB
(W918 x) INFO [worker.py:2] model weights take 37.41 GiB; non_torch_memory takes 0.51 GiB
(Worker_PP0_TP1_EP1 pid=60494) INFO 09-18 15:51:51 [worker.py:819] Free memory on device (60.59/60.96 GiB) on startup. Desired GPU memory utilization is (0.88, 53.64 GiB). Actual usage: 36.35 GiB for weights, 0.92 GiB for peak activation, 0.49 GiB for non-torch memory, 0.77 GiB for NPU graph memory. Replace gpu_memory_utilization with \`--kv-cache-memory=16069001113\` (14.97 GiB) to fit into requested memory. Current KV cache memory: 15.88 GiB. After warmup: torch reserved memory 50.76 GiB, torch allocated memory 50.13 GiB.
(Worker_PP3_TP0_EP0 pid=60859) INFO 09-18 15:51:51 [worker.py:819] Free memory on device (60.59/60.96 GiB) on startup. Desired GPU memory utilization is (0.88, 53.64 GiB). Actual usage: 37.41 GiB for weights, 1.75 GiB for peak activation, 0.52 GiB for non-torch memory, 0.81 GiB for NPU graph memory. Current KV cache memory: 13.96 GiB.
`);
ok(rDsv4.found.dp === 1 && rDsv4.found.tp === 2 && rDsv4.found.pp === 4, `dsv4: DP×TP×PP = ${rDsv4.found.dp}×${rDsv4.found.tp}×${rDsv4.found.pp}`);
ok(rDsv4.found.specTokens === 3, `dsv4: MTP specTokens(speculative_config 嵌套 dict)= ${rDsv4.found.specTokens}`);
ok(rDsv4.found.asyncSched === true, `dsv4: asyncSched = ${rDsv4.found.asyncSched}`);
ok(rDsv4.found.prefixCaching === false, `dsv4: prefixCaching = ${rDsv4.found.prefixCaching}`);
ok(rDsv4.found.blockSize === 32, `dsv4: blockSize(WARNING 行)= ${rDsv4.found.blockSize}`);
ok(rDsv4.found.kvTokens === 5434307, `dsv4: kvTokens(无 # 前缀 + 千分位)= ${rDsv4.found.kvTokens}`);
ok(rDsv4.found.maxConc === 40.82, `dsv4: maxConc(133,120 千分位)= ${rDsv4.found.maxConc}`);
ok(rDsv4.found.kvAvailGiB === 15.88, `dsv4: kvAvailGiB = ${rDsv4.found.kvAvailGiB}`);
ok(rDsv4.found.worldSize === 8, `dsv4: worldSize = ${rDsv4.found.worldSize}`);
ok(Array.isArray(rDsv4.found.weightsGb) && rDsv4.found.weightsGb.length === 3
  && rDsv4.found.weightsGb[0] === 36.3475 && rDsv4.found.weightsGb[2] === 37.4116,
  `dsv4: weightsGb 逐 worker 收集 = ${JSON.stringify(rDsv4.found.weightsGb)}`);
ok(rDsv4.found.model === '/home/weights/DeepSeek-V4-Flash-w8a8-mtp', `dsv4: model = ${rDsv4.found.model}`);
ok(rDsv4.found.npuHbmGiB === 62.75, `dsv4: npuHbmGiB = ${rDsv4.found.npuHbmGiB}`);
ok(rDsv4.found.weightsTakeGiB === 37.41, `dsv4: weightsTakeGiB = ${rDsv4.found.weightsTakeGiB}`);
ok(rDsv4.found.nonTorchGiB === 0.51, `dsv4: nonTorchGiB = ${rDsv4.found.nonTorchGiB}`);
ok(Array.isArray(rDsv4.found.memLines) && rDsv4.found.memLines.length === 2, `dsv4: memLines 逐 worker 收集 = ${rDsv4.found.memLines && rDsv4.found.memLines.length}`);
const ml = rDsv4.found.memLines && rDsv4.found.memLines[0];
ok(ml && ml.worker === 'Worker_PP0_TP1_EP1' && ml.hbmFree === 60.59 && ml.hbmTotal === 60.96
  && ml.util === 0.88 && ml.budget === 53.64 && ml.weights === 36.35 && ml.act === 0.92
  && ml.nonTorch === 0.49 && ml.kv === 15.88,
  `dsv4: memLines[0] 全组件(819 行)= ${JSON.stringify(ml)}`);
ok(rDsv4.found.memLines[1].kv === 13.96 && rDsv4.found.memLines[1].weights === 37.41,
  `dsv4: memLines[1](PP3 绑定)= ${JSON.stringify(rDsv4.found.memLines[1])}`);
// dict 权威：与逐行冲突时 non-default args 覆盖
const r2c = VPP.parseServiceLog("max_num_batched_tokens=16384\nnon-default args: {'max_num_batched_tokens': 4096, 'max_num_seqs': 128}");
ok(r2c.found.mnbt === 4096 && r2c.found.mns === 128, `dict 覆盖逐行（mnbt=${r2c.found.mnbt}）`);
// 扫描器单元：嵌套结构与对象构造不破坏顶层键扫描
const sc = VPP.scanPyDict("{'a': KVTransferConfig(x={'y': [1, 2, {'z': ','}], 'w': ')'}), 'b': 'str,with comma', 'c': True}", 0);
ok(sc.a.startsWith('KVTransferConfig') && sc.b === "'str,with comma'" && sc.c === 'True', `scanPyDict 配对括号/引号感知 = ${JSON.stringify(Object.keys(sc))}`);

// ---- aisbench HTML（真实文件）----
const htmlPath = 'C:/project/性能专项/性能分析日志/html/html/customdataset_plot_128.html';
if (fs.existsSync(htmlPath)) {
  const text = fs.readFileSync(htmlPath, 'utf8');
  const r3 = VPP.parseAisbenchHtml(text);
  ok(r3.requests.length > 5000, `plot_128 请求解析数 = ${r3.requests.length}`);
  ok(r3.conc.length > 1000, `并发曲线点数 = ${r3.conc.length}`);
  ok(r3.requests[0].length === 3 && isFinite(r3.requests[0][0]), `首请求格式 [arrival,ttft,dd] = ${r3.requests[0].map(x=>x.toFixed(1)).join(', ')}`);
} else { console.log('  SKIP plot_128 不存在'); }

// ---- aisbench 文本实测结果（markdown 表格形态）----
const mdText = [
  '# aisbench benchmark result',
  '',
  '| Metric | mean | P50 | P90 | P99 |',
  '|---|---|---|---|---|',
  '| TTFT(s) | 0.76 | 0.72 | 1.13 | 1.40 |',
  '| TPOT(ms) | 350 | 355 | 380 | 420 |',
  '| Decode(s) | 228.77 | 226.1 | 235.4 | 258.2 |',
  '| E2E(s) | 229.5 | 228.1 | 240.3 | 260.7 |',
  '',
  'Throughput: 2150.45 token/s',
  'Total requests: 8124',
].join('\n');
const r4 = VPP.parseAisbenchText(mdText);
ok(r4 && r4.ttft && r4.ttft.mean === 0.76 && r4.ttft.p50 === 0.72 && r4.ttft.p99 === 1.40, `md 表格 TTFT = ${JSON.stringify(r4.ttft)}`);
ok(r4.tpot && r4.tpot.mean === 350 && r4.tpot.unit === 'ms', `md 表格 TPOT(ms) = ${JSON.stringify(r4.tpot)}`);
ok(r4.decode && r4.decode.mean === 228.77 && r4.e2e && r4.e2e.p90 === 240.3, `md 表格 Decode/E2E = ${r4.decode.mean} / ${r4.e2e.p90}`);
ok(r4.throughput === 2150.45, `吞吐 = ${r4.throughput}`);
ok(r4.n === 8124, `请求数 = ${r4.n}`);

// ---- aisbench 文本实测结果（键值行形态）----
const kvText = [
  'Benchmarking model=glm5.1',
  'Successful requests: 2000',
  'TTFT mean=0.72s p50=0.70s p90=1.05s p99=1.20s',
  'TPOT mean=380.5ms p50=382.1ms p90=401.3ms',
  'Request latency mean=229.1s p50=228.4s',          // E2E（request latency 别名）
  'Output token throughput: 1803.2 token/s',
].join('\n');
const r5 = VPP.parseAisbenchText(kvText);
ok(r5 && r5.ttft && r5.ttft.mean === 0.72 && r5.ttft.unit === 's' && r5.ttft.p99 === 1.20, `键值行 TTFT = ${JSON.stringify(r5.ttft)}`);
ok(r5.tpot && r5.tpot.mean === 380.5 && r5.tpot.unit === 'ms', `键值行 TPOT = ${JSON.stringify(r5.tpot)}`);
ok(r5.e2e && r5.e2e.mean === 229.1, `request latency → E2E = ${r5.e2e && r5.e2e.mean}`);
ok(r5.throughput === 1803.2, `吞吐（token/s 后缀）= ${r5.throughput}`);
ok(r5.n === 2000, `请求数 = ${r5.n}`);

// ---- aisbench 汇总表（转置 markdown：表头 = 指标列名，首列 = 统计量；参考 测试结果v0.jpg）----
const sumText = [
  '# aisbench result',
  '',
  '|           | E2E(ms)    | TPOT(ms) | InputTokens | OutputTokens | OutputTokenThroughput |',
  '|-----------|------------|----------|-------------|--------------|-----------------------|',
  '| Average   | 75356.8793 | 478.0504 | 73.2951     | 129.5592     | 13.7164               |',
  '| Min       | 46999.8888 | 226.7211 | 31.0        | 66.0         | 8.2                   |',
  '| Median    | 77268.9424 | 483.4155 | 71.0        | 128.0        | 13.4375               |',
  '| P75       | 79795.6246 | 551.7533 | 85.0        | 137.0        | 14.8478               |',
  '| P90       | 81786.3897 | 684.1047 | 96.1        | 141.7788     | 15.5277               |',
  '| P99       | 84861.2805 | 731.9912 | 99.0        | 149.9912     | 19.3634               |',
  '',
  '| Benchmark Duration | Total Requests | Failed Requests | Success Requests | Request Throughput | Total Input Tokens | Input Token Throughput | Total generated tokens | Output Token Throughput | Total Token Throughput |',
  '|--------------------|----------------|-----------------|------------------|-------------------|--------------------|------------------------|-----------------------|-------------------------|------------------------|',
  '| 450211.5822        | 12221          | 0               | 12221            | 27.145            | 12047091           | 26758.2                | 12514304               | 27796.495               | 54555.2259             |',
  '',
].join('\n');
const r6 = VPP.parseAisbenchText(sumText);
ok(r6 && r6.e2e && r6.e2e.mean === 75356.8793 && r6.e2e.unit === 'ms' && r6.e2e.p99 === 84861.2805,
   `汇总表 E2E(ms) 平均/分位 = ${JSON.stringify(r6.e2e)}`);
ok(r6.tpot && r6.tpot.mean === 478.0504 && r6.tpot.unit === 'ms' && r6.tpot.min === 226.7211,
   `汇总表 TPOT(ms) = ${JSON.stringify(r6.tpot)}`);
ok(r6.isl && r6.isl.mean === 73.2951 && r6.isl.median == null && r6.isl.p50 === 71,
   `汇总表 InputTokens → isl（Median 行 → p50）= ${JSON.stringify(r6.isl)}`);
ok(r6.osl && r6.osl.mean === 129.5592 && r6.osl.p90 === 141.7788,
   `汇总表 OutputTokens → osl = ${JSON.stringify(r6.osl)}`);
ok(r6.reqTput && r6.reqTput.mean === 13.7164, `汇总表 OutputTokenThroughput → reqTput = ${r6.reqTput && r6.reqTput.mean}`);
ok(r6.common && r6.common.dur === 450211.5822 && r6.common.n === 12221 && r6.common.nFailed === 0 && r6.common.nSuccess === 12221,
   `汇总表 Common（dur/n/failed/success）= ${JSON.stringify(r6.common)}`);
ok(r6.common.totIn === 12047091 && r6.common.inTput === 26758.2 && r6.common.totOut === 12514304 &&
   r6.common.outTput === 27796.495 && r6.common.totTput === 54555.2259,
   `汇总表 Common 吞吐组 = totIn:${r6.common.totIn} inTput:${r6.common.inTput} totOut:${r6.common.totOut} outTput:${r6.common.outTput} totTput:${r6.common.totTput}`);
ok(r6.n === 12221 && r6.throughput === 27796.495, `汇总表兼容字段（n=${r6.n} throughput=${r6.throughput}）`);

// ---- aisbench.log 打屏 box 表（│ 分隔 + ╒╞╘ 边框；Performance Parameters 与 Common Metric 两表首尾相接）----
// 数值取自 Qwen3.5-27B-TP2 2k2k 实测（第一组）：E2EL = 单请求端到端耗时，TPOT = 每 token 间隔，
// ITL 独立于 TPOT 并列存储；Request Rate = 用户配置 rr（闭环 rr=0 = 不限速，如实取 0，不用实测 QPS 冒充）
const boxText = [
  '09/08 07:45:37 - AISBench - INFO - Performance Results of task: vllm-api-stream-chat/gsm8kdataset: ',
  '╒══════════════════════════╤═════════╤═════════════════╤════════════════╤═════════════════╤═════════════════╤═════════════════╤═════════════════╤═════════════════╤═════╕',
  '│ Performance Parameters   │ Stage   │ Average         │ Min            │ Max             │ Median          │ P75             │ P90             │ P99             │  N  │',
  '╞══════════════════════════╪═════════╪═════════════════╪════════════════╪═════════════════╪═════════════════╪═════════════════╪═════════════════╪═════════════════╪═════╡',
  '│ E2EL                     │ total   │ 158312.5113 ms  │ 80401.6288 ms  │ 218376.0228 ms  │ 153602.288 ms   │ 169687.0487 ms  │ 188309.2961 ms  │ 210519.3027 ms  │ 256 │',
  '├──────────────────────────┼─────────┼─────────────────┼────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────┤',
  '│ TTFT                     │ total   │ 9981.2226 ms    │ 1306.255 ms    │ 46573.112 ms    │ 2847.7038 ms    │ 8185.8371 ms    │ 34988.4676 ms   │ 45509.2391 ms   │ 256 │',
  '├──────────────────────────┼─────────┼─────────────────┼────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────┤',
  '│ TPOT                     │ total   │ 72.4628 ms      │ 38.6225 ms     │ 98.4018 ms      │ 72.0996 ms      │ 76.3258 ms      │ 80.933 ms       │ 89.5765 ms      │ 256 │',
  '├──────────────────────────┼─────────┼─────────────────┼────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────┤',
  '│ ITL                      │ total   │ 264.0793 ms     │                │                 │                 │                 │                 │                 │     │',
  '├──────────────────────────┼─────────┼─────────────────┼────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────┤',
  '│ InputTokens              │ total   │ 2057.9453       │ 2057           │ 2058            │ 2057            │ 2058            │ 2058            │ 2058            │ 256 │',
  '├──────────────────────────┼─────────┼─────────────────┼────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────┤',
  '│ OutputTokens             │ total   │ 2048.0          │ 2048           │ 2048            │ 2048            │ 2048            │ 2048            │ 2048            │ 256 │',
  '├──────────────────────────┼─────────┼─────────────────┼────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────────────────┼─────┤',
  '│ OutputTokenThroughput    │ total   │ 13.1628 token/s │ 8.2 token/s    │ 19.4 token/s    │ 13.4 token/s    │ 14.8 token/s    │ 15.5 token/s    │ 19.3 token/s    │ 256 │',
  '╘══════════════════════════╧═════════╧═════════════════╧════════════════╧═════════════════╧═════════════════╧═════════════════╧═════════════════╧═════════════════╧═════╛',
  '╒══════════════════════════╤═════════╤═══════════════════╕',
  '│ Common Metric            │ Stage   │ Value             │',
  '╞══════════════════════════╪═════════╪═══════════════════╡',
  '│ Benchmark Duration       │ total   │ 657747.7354 ms    │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Total Requests           │ total   │ 256               │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Failed Requests          │ total   │ 0                 │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Success Requests         │ total   │ 256               │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Concurrency              │ total   │ 61.6163           │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Max Concurrency          │ total   │ 64                │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Request Throughput       │ total   │ 0.3892 req/s      │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Total Input Tokens       │ total   │ 526834            │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Prefill Token Throughput │ total   │ 206.1817 token/s  │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Input Token Throughput   │ total   │ 800.9666 token/s  │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Total generated tokens   │ total   │ 524288            │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Output Token Throughput  │ total   │ 797.0959 token/s  │',
  '├──────────────────────────┼─────────┼───────────────────┤',
  '│ Total Token Throughput   │ total   │ 1598.0625 token/s │',
  '╘══════════════════════════╧═════════╧═══════════════════╛',
  "09/08 07:45:37 - AISBench - INFO - benchmark args: {'model': '/home/weight/Qwen3.5-27B', 'rr': '0', 'qps': 0.3892, 'max_cc': '64'}",
].join('\n');
const r7 = VPP.parseAisbenchText(boxText);
ok(r7 && r7.e2e && r7.e2e.mean === 158312.5113 && r7.e2e.min === 80401.6288 && r7.e2e.max === 218376.0228 &&
   r7.e2e.p50 === 153602.288 && r7.e2e.p75 === 169687.0487 && r7.e2e.p90 === 188309.2961 && r7.e2e.p99 === 210519.3027 &&
   r7.e2e.n === 256 && r7.e2e.unit === 'ms' && r7.e2e.label === 'E2EL',
   `box 表 E2EL 全统计量 + unit + label = ${JSON.stringify(r7.e2e)}`);
ok(r7.ttft && r7.ttft.mean === 9981.2226 && r7.ttft.unit === 'ms',
   `box 表 TTFT = ${JSON.stringify(r7.ttft && { mean: r7.ttft.mean, unit: r7.ttft.unit })}`);
ok(r7.tpot && r7.tpot.mean === 72.4628 && r7.tpot.p99 === 89.5765 && r7.tpot.unit === 'ms',
   `box 表 TPOT = ${JSON.stringify(r7.tpot && { mean: r7.tpot.mean, p99: r7.tpot.p99, unit: r7.tpot.unit })}`);
ok(r7.itl && r7.itl.mean === 264.0793 && r7.itl.unit === 'ms', `box 表 ITL（独立于 TPOT）= ${JSON.stringify(r7.itl)}`);
ok(r7.isl && r7.isl.mean === 2057.9453 && r7.isl.min === 2057, `box 表 InputTokens → isl = ${JSON.stringify(r7.isl)}`);
ok(r7.osl && r7.osl.mean === 2048, `box 表 OutputTokens → osl = ${r7.osl && r7.osl.mean}`);
ok(r7.reqTput && r7.reqTput.mean === 13.1628 && r7.reqTput.unit === 'token/s',
   `box 表 OutputTokenThroughput → reqTput = ${JSON.stringify(r7.reqTput)}`);
ok(r7.common && r7.common.dur === 657747.7354 && r7.common.n === 256 && r7.common.nFailed === 0 && r7.common.nSuccess === 256 &&
   r7.common.concAvg === 61.6163 && r7.common.maxConc === 64 && r7.common.reqTput === 0.3892,
   `box 表 Common（dur/n/failed/success/conc）= ${JSON.stringify(r7.common)}`);
ok(r7.common.totIn === 526834 && r7.common.preTput === 206.1817 && r7.common.inTput === 800.9666 &&
   r7.common.totOut === 524288 && r7.common.outTput === 797.0959 && r7.common.totTput === 1598.0625,
   `box 表 Common 吞吐组（Prefill / Input 分离）= preTput:${r7.common.preTput} inTput:${r7.common.inTput} outTput:${r7.common.outTput}`);
ok(r7.requestRate === 0,
   `闭环 rr=0 → Request Rate = 用户配置 0（不限速，不用实测 QPS 冒充）= ${r7.requestRate}`);
// 开环压测：'rr': N（N>0）→ Request Rate = 用户配置速率 N
const r7b = VPP.parseAisbenchText(boxText.replace("'rr': '0'", "'rr': '5'"));
ok(r7b && r7b.requestRate === 5, `开环 rr=5 → Request Rate = 用户配置速率 = ${r7b && r7b.requestRate}`);
// python dict 汇总行兜底：box/Common 表缺失时 max_cc / total_req（Max Concurrency / Request Num 基准）
const dictOnly = "09/08 07:45:37 - AISBench - INFO - {'input_len': 2057.9453, 'output_len': 2048.0, 'total_req': 256.0, 'max_cc': '64', 'rr': '5', 'qps': 0.3892, 'TTFT avg': 9981.2226}";
const r8 = VPP.parseAisbenchText(dictOnly);
ok(r8 && r8.common && r8.common.maxConc === 64 && r8.common.n === 256,
   `dict 兜底 max_cc/total_req = ${r8 && r8.common && r8.common.maxConc}/${r8 && r8.common && r8.common.n}`);
ok(r8 && r8.requestRate === 5, `dict rr=5（开环）→ requestRate = ${r8 && r8.requestRate}`);

// ---- CSV 工况库（aisbench_result.csv 历史轮次表）----
// 表头含 current_time + TPOT 列；99999/9999 占位行（表头对齐填充）跳过
const csvText = [
  'current_time,cc,total_req,input_len,output_len,rr,TTFT avg,TTFT p90,TPOT avg,TPOT p90,E2EL avg,output_throughput',
  '2026-09-08 07:45:12,16,160,2058,2048,0,9999,9999,9999,9999,9999,9999',
  '2026-09-08 09:12:32,19,160,2058,2048,0,26843.5,35000,26.5,30.2,64170.2,2595.7',
  '2026-09-08 09:19:35,33,160,2058,2048,0,44921.8,52000,37.9,42.1,77050.6,2590.1',
  '2026-09-08 09:41:47,39,160,2058,2048,0,88888.1,99999.0,93.0,101.5,178921.3,9999.0',
  '2026-09-08 09:56:03,99999,99999,99999,99999,99999,99999,99999,99999,99999,99999,99999',
  '2026-09-08 10:44:18,39,160,8202,1024,0,120051.4,131000,79.9,85.3,164322.5,811.5',
].join('\n');
const rc = VPP.parseCsvRows(csvText);
ok(rc != null && rc.rows.length === 4 && rc.skipped === 2, `CSV：4 有效轮 + 2 占位行跳过（rows=${rc && rc.rows.length} skipped=${rc && rc.skipped}）`);
const row1 = rc && rc.rows[0];
ok(row1 && row1.cc === 19 && row1.n === 160 && row1.isl === 2058 && row1.osl === 2048,
  `CSV 行字段（cc/n/isl/osl）= ${row1 && [row1.cc, row1.n, row1.isl, row1.osl].join('/')}`);
ok(row1 && Math.abs(row1.ttft - 26.8435) < 1e-9 && Math.abs(row1.tpot - 0.0265) < 1e-9,
  `CSV TTFT/TPOT 秒制换算（26843.5ms→26.8435s · 26.5ms→0.0265s）`);
ok(rc.rows.every(r => r.isl < 90000), `CSV 99999 占位值全部跳过（无 isl≥90000 混入）`);
ok(VPP.parseCsvRows('a,b,c\n1,2,3') === null, `无 current_time/TPOT 表头 → null`);
ok(VPP.parseCsvRows('') === null, `空文本 → null`);
// 服务日志 startTime（首个 INFO 时刻，MM-DD 无年份格式）
ok(r1.found.startTime === '03-01 10:00:01', `parseServiceLog startTime（MM-DD）= ${r1.found.startTime}`);
const rYear = VPP.parseServiceLog('INFO 2026-09-08 08:43:55 [x] max_num_batched_tokens=4096, max_num_seqs=128');
ok(rYear.found.startTime === '2026-09-08 08:43:55', `parseServiceLog startTime（YYYY-MM-DD）= ${rYear.found.startTime}`);
// ---- CSV 行 × 服务日志时间轴归属（每行归「最后一个 startTime ≤ 行时刻」的配置）----
const tl = [
  { startTime: '09-08 08:43:55', mnbt: 4096, mns: 128, name: 'a.log' },        // 无年份 → 取 CSV 年份众数 2026
  { startTime: '2026-09-08 10:17:16', mnbt: 8192, mns: 128, name: 'b.log' },   // 已含年份（规范化直通）
  { startTime: '09-08 10:51:11', mnbt: 4096, mns: 16, name: 'c.log' },
];
const csv2 = [
  'current_time,cc,total_req,input_len,output_len,rr,TTFT avg,TPOT avg',
  '2026-03-01 10:05:00,40,160,2058,2048,0,500.5,26.5',     // 早于全部 09-08 服务启动 → 无归属
  '2026-09-08 08:53:55,40,160,2058,2048,0,1000.5,26.5',    // ≥ 08:43:55 → 4096/128
  '2026-09-08 10:31:33,39,160,2058,2048,0,2000.5,38.9',    // ≥ 10:17:16 → 8192/128
  '2026-09-08 11:04:39,37,160,2058,2048,0,3000.5,22.8',    // ≥ 10:51:11 → 4096/16
].join('\n');
const rc2 = VPP.parseCsvRows(csv2);
const attr = VPP.attributeCsvRows(rc2.rows, tl);
ok(attr.length === 4, `归属返回全部 4 行`);
ok(attr[0].svc === null, `03-01 行无归属（早于全部服务启动）`);
ok(attr[1].svc && attr[1].svc.mnbt === 4096 && attr[1].svc.name === 'a.log', `08:53 行归 4096/128（无年份日志补 CSV 年份众数）`);
ok(attr[2].svc && attr[2].svc.mnbt === 8192 && attr[2].svc.mns === 128, `10:31 行归 8192/128`);
ok(attr[3].svc && attr[3].svc.mnbt === 4096 && attr[3].svc.mns === 16, `11:04 行归 4096/16`);
ok(VPP.attributeCsvRows([], tl).length === 0, `空 rows → 空归属`);
ok(VPP.attributeCsvRows(rc2.rows, []).every(a => a.svc === null), `空时间轴 → 全部无归属`);

// ---- 非结果文本 → null ----
ok(VPP.parseAisbenchText('hello world\nfoo bar') === null, `无统计数据 → null`);
ok(VPP.parseAisbenchText('TTFT distribution plot') === null, `只有关键词无数值 → null`);
ok(VPP.parseAisbenchText('') === null, `空文本 → null`);

// ---- 4096_128 真实样本（test/vllm-scheduler/fixtures/4096_128，来自 4096_128.zip）----
const fixDir = path.join(__dirname, 'fixtures', '4096_128');
const fixLog = VPP.parseServiceLog(fs.readFileSync(path.join(fixDir, 'log2.log'), 'utf8'));
ok(fixLog.found.model === '/home/weight/Qwen3.5-27B', `4096_128 日志 model = ${fixLog.found.model}`);
ok(fixLog.found.mnbt === 4096 && fixLog.found.mns === 128, `4096_128 日志 mnbt/mns = ${fixLog.found.mnbt}/${fixLog.found.mns}`);
ok(fixLog.found.mml === 133120 && fixLog.found.tp === 2, `4096_128 日志 mml/tp = ${fixLog.found.mml}/${fixLog.found.tp}`);
ok(fixLog.found.chunked === true && fixLog.found.prefixCaching === true && fixLog.found.asyncSched === true, '4096_128 日志 chunked / prefix / async');
ok(fixLog.found.gpuMemUtil === 0.95, `4096_128 日志 gpu_memory_utilization = ${fixLog.found.gpuMemUtil}`);
const fixHtml = VPP.parseAisbenchHtml(fs.readFileSync(path.join(fixDir, 'gsm8kdataset_plot.html'), 'utf8'));
ok(fixHtml.nParsed === 168 && fixHtml.requests.length === 168, `4096_128 分布图请求数 = ${fixHtml.nParsed}`);
ok(fixHtml.conc.length > 0, `4096_128 分布图并发曲线点数 = ${fixHtml.conc.length}`);
const fixBench = VPP.parseAisbenchText(fs.readFileSync(path.join(fixDir, 'aisbench.log'), 'utf8'));
ok(fixBench && fixBench.ttft && fixBench.ttft.mean === 4697.5565 && fixBench.ttft.unit === 'ms' && fixBench.ttft.n === 168,
  `4096_128 aisbench.log TTFT = ${fixBench && fixBench.ttft && fixBench.ttft.mean}`);
ok(fixBench && fixBench.tpot && fixBench.tpot.mean === 89.7898 && fixBench.tpot.n === 168,
  `4096_128 aisbench.log TPOT = ${fixBench && fixBench.tpot && fixBench.tpot.mean}`);
ok(fixBench && fixBench.isl && fixBench.isl.mean === 2057.9464 && fixBench.osl && fixBench.osl.mean === 2048,
  `4096_128 aisbench.log ISL/OSL = ${fixBench && fixBench.isl && fixBench.isl.mean}/${fixBench && fixBench.osl && fixBench.osl.mean}`);
const fixCsv = VPP.parseCsvRows(fs.readFileSync(path.join(fixDir, 'aisbench_result.csv'), 'utf8'));
ok(fixCsv && fixCsv.rows.length === 14, `4096_128 CSV 有效行（跳过 99999 占位）= ${fixCsv && fixCsv.rows.length}`);
ok(fixCsv && fixCsv.rows[0].time === '2026-09-08 05:54:31' && fixCsv.rows[0].n === 64,
  `4096_128 CSV 首行 = ${fixCsv && fixCsv.rows[0] && fixCsv.rows[0].time}`);
ok(fixCsv && fixCsv.rows.every(r => r.isl < 90000 && r.ttft < 90000), '4096_128 CSV 不含 99999 占位值');

console.log(fail === 0 ? '=== parser 全部通过 ===' : `!!! ${fail} 项失败`);
process.exit(fail === 0 ? 0 : 1);
