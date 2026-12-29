# 测试

仓库全部自动化测试集中在本目录。应用源码仍在 `frontend/`，本目录只放 runner 与 fixture。

```
test/
  README.md
  verify_api.py                 FastAPI 代理契约 + 访问量落盘
  verify_frontend.py            Gradio 壳与静态挂载（/ /workload-analysis /kv-calculator /host-analysis /agent /query /skills）
  verify_static_cache.py        JS/CSS 内容 hash（?h=）与 immutable 缓存头
  verify_web_fetch_url.py       web_fetch URL 校验（SSRF / allowlist，无网络）
  agent/
    archive_budget.js            归档预算：总量约束、最旧轮次淘汰与超大轮次保底
    card_arg.js                 助手工具参数归一（模型把可选卡参数写成 "null" 字符串）
    agent_session.js            SDK Session 适配与历史条目：完整工具结果存取、纯文本视图、按轮裁剪
    session_sdk_integration.js  真实 SDK 集成：run(..., {session}) 自动存取工具调用/结果并跨轮回放
    storage_guard.js            本地存储守卫：抓取只存 2000 字预览；只裁摘要覆盖的整轮；IndexedDB 预算按配额自适应（上限 12M / 降级 1.5M）
    skill_state.js              技能状态推导：只有历史里仍有 activate_skill 成功调用/结果才算激活
    skill_catalog.js            技能目录回填：目录晚于正文加载时补回 tools 并同步缓存
    session_store.js            助手会话按 sid 存取 sessionStorage（刷新可恢复、会话隔离、坏数据兜底）
    conversation_store.js       对话列表归一/落盘行转换、标题、数量上限、旧单会话数据迁移
    conversation_idb.js         IndexedDB 原子提交：裁剪对话、追加/淘汰归档同成同败
    conversation_repository.js  浏览器级对话仓库：IndexedDB 优先、旧 sessionStorage 合并迁移、跨标签页变更广播、归档追加/读取/删除
    conversation_summary.js     对话摘要纯函数：字段归一、提示构建、裁剪平移、摘要模式/异常文案
    summary_digest.js           摘要提要与保底：按轮提取问答/工具精确数字/技能摘录、按轮分批（默认 1.6 万字符）、本地 extractive 摘要
    summary_pipeline.js         摘要流水线：单批失败重试一次只降级当前批；连续两批/鉴权/网络才整批保底；30–60s 自适应超时与失败类型记录
    context_budget.js           上下文预算：按窗口推导硬上限/摘要线/四块字符额度，支持 agent.config.js 与运行时覆盖
    context_usage.js            上下文真实用量：SDK/DeepSeek usage 解析、滑动校准、圆环百分比与阈值
    tool_result_guard.js        工具结果守卫：超预算结构化压缩（保前丢尾、保留标量、附说明）与单轮累计上限
    tool_result_view.js         工具结果瘦身：查询结果进上下文前按工具裁剪长列表并保留精确数字
    live_long_conversation.js   真实模型长对话压测（可选）：无头浏览器 + 40 卡 Mock 查询源 + 真实模型 6/16 轮，记录每轮 usage/工具/摘要/归档并断言关键数字
    live_cross_tab.js           跨标签页与归档验收（可选、不调用模型）：A 写 IndexedDB → B 读到并显示历史 → B 新建后 A 自动刷新 → 归档条展示只读原文
    live_model_page.js          模型结构页感知验收（可选、调用模型 1 次）：壳收到模型/版本/段/选中、切换页面上下文清空与恢复、问「什么界面」答模型结构分析
    live_message_limit.js       消息条数上限回归（可选、真实模型约 2 次）：注入 116 轮=464 条消息的历史，验证先摘要压缩且不报 400
    snapshot_view.js            快照状态卡：只保留数据组/模型/层/chunk/卡数/defaultCard/版本（≤1200 字），不含耗时明细
    system_prompt.js            系统提示回归：通用约束保留、细节路由留在 Skill、字数 ≤1600
    page_context.js             页面感知：页面中文名、模型结构页提示/上下文压缩、壳/页面/agent 三层接线回归
    context_guard.js            发送前总账闸门：工具 schema 估算、750K（窗口 75%）触发摘要、784K 硬线、摘要切分规划
    chat_message_budget.js      消息条数预算：对齐 SDK Chat Completions 转换计数，预留工具循环，防后端 512 条上限 400
    fetch_view.js               抓取暂存：目录/预览与 10 轮空闲过期（系统提示只注入目录，正文走 read_fetch）
  query/
    core.js                     查询总线 register / get / list（含 profiling.js 不得覆盖总线）
    group.js                    数据组 CRUD、切组隔离、旧挂载迁移
    servicelog_map.js           服务化日志 found → KV params 映射
  workload-analysis/
    test.js                     负载分析引擎无头回归
    fixture_rank.js             真实单卡 Profiling（GLM5.1 rank0，源包 …_ascend_pt.zip）
    fixtures/dp0_pp0_tp0_dcp0_ep0_rank0_2975203_20260610033559857_ascend_pt.zip
    accept-smoke.js             Chrome CDP 浏览器冒烟
  kv-calculator/
    capacity.cjs                推理显存、KV 池和 P/D 并发容量校验
    runtime_boundaries.cjs      运行时预算、图捕获和块边界校验
    pipeline.cjs                744 种 PP 拓扑、分阶段预算和张量归属校验
    glm5_next.cjs               GLM-5.3-Flash 布局、边界、PP 与查询校验
    unit.mjs                    显存公式纯函数单测（离线 gate）
    v4_formula.mjs              V4/0731 并发口径 + 逐模块权重锁定
    checkpoint.mjs              权重分片逐模块归类/切分纯函数单测（不联网）
    ep_sync_sim.mjs             专家并行同步开销模拟
    regression.mjs              多模型与核心场景回归
    catalog_audit.mjs           全量模型目录与异步/同步组合审计
    formula_verify.mjs          V4、V4.1、MiniMax、Step-5 与 LinearHybrid 公式校验
    pa_memory_api.mjs           显存查询桥接口契约校验
    golden.mjs                  默认离线 golden 对拍；传 --src 时与 Python 源仓库对拍
    fixtures/                   profiles + synthetic
  vllm-scheduler/
    parser.js                   服务化日志 / aisbench 文本解析
    engine.js                   调度仿真引擎 what-if 方向
    fixtures/4096_128/          真实样本：服务化日志、Plotly 分布图、aisbench 打屏与 CSV（源包 4096_128.zip）
  host-analysis/
    test_analyzer.py            ftrace / perf / chrome JSON 解析
    fixtures/sample.ftrace      合成调度 trace
    fixtures/cpu_trace_all.host-analysis.xlsx   真实 Host 解析表
```

## 日常回归（仓库根）

```bash
node test/query/core.js
node test/query/group.js
node test/query/servicelog_map.js
node test/agent/archive_budget.js
node test/agent/card_arg.js
node test/agent/agent_session.js
node test/agent/session_sdk_integration.js
node test/agent/storage_guard.js
node test/agent/skill_state.js
node test/agent/session_store.js
node test/agent/conversation_store.js
node test/agent/conversation_repository.js
node test/agent/conversation_idb.js
node test/agent/conversation_summary.js
node test/agent/summary_digest.js
node test/agent/summary_pipeline.js
node test/agent/context_budget.js
node test/agent/context_usage.js
node test/agent/tool_result_guard.js
node test/agent/tool_result_view.js
node test/agent/snapshot_view.js
node test/agent/system_prompt.js
node test/agent/page_context.js
node test/agent/context_guard.js
node test/agent/chat_message_budget.js
node test/agent/fetch_view.js
node test/workload-analysis/test.js
node test/workload-analysis/fixture_rank.js
node test/kv-calculator/capacity.cjs
node test/kv-calculator/runtime_boundaries.cjs
node test/kv-calculator/pipeline.cjs
node test/kv-calculator/glm5_next.cjs
node test/kv-calculator/golden.mjs
node test/kv-calculator/unit.mjs
node test/kv-calculator/v4_formula.mjs
node test/kv-calculator/checkpoint.mjs
node test/kv-calculator/ep_sync_sim.mjs
node test/kv-calculator/regression.mjs
node test/kv-calculator/catalog_audit.mjs
node test/kv-calculator/formula_verify.mjs
node test/kv-calculator/pa_memory_api.mjs
node test/vllm-scheduler/parser.js
node test/vllm-scheduler/engine.js
PYTHONPATH=. python3 test/host-analysis/test_analyzer.py
PYTHONPATH=. python3 test/verify_api.py
PYTHONPATH=. python3 test/verify_frontend.py
PYTHONPATH=. python3 test/verify_static_cache.py
PYTHONPATH=. python3 test/verify_web_fetch_url.py
```

或一次性：

```bash
bash test/run.sh
```

## 可选

```bash
# 浏览器冒烟（需本机 Chrome / Chromium；可用 CHROME= 指定）
node test/workload-analysis/accept-smoke.js

# 真实模型长对话压测（需 3000/8000 已启动并配置模型；会真实调用模型、计费与耗时）
node test/agent/live_long_conversation.js
# 压小字符预算跑 2 轮，验证裁剪出的旧轮次自动进入只读归档
LIVE_TURNS=2 LIVE_AGENT_CONFIG='{"contextWindowTokens":32000,"contextBudgetRatio":0.02}' LIVE_EXPECT_ARCHIVE=1 node test/agent/live_long_conversation.js
# 默认 1M 预算（75% 触发线）下用 40 卡 Mock 数据跑 16 轮长对话（真实模型、耗时与计费；默认预算下不会触发摘要/归档）
LIVE_TURNS=16 LIVE_TIMEOUT_MS=300000 node test/agent/live_long_conversation.js
# 只校验 window.PAE_AGENT_CONFIG 运行时窗口显示（不调用模型）
LIVE_PROBE_ONLY=1 LIVE_WINDOW=256000 node test/agent/live_long_conversation.js

# 跨标签页存档验收（需 3000 已启动、本机 Chrome/Edge；不调用模型）
node test/agent/live_cross_tab.js

# 模型结构页感知验收（需 3000/8000 已启动并配置模型；真实调用模型 1 次）
node test/agent/live_model_page.js

# 消息条数上限回归（需 3000/8000 已启动并配置模型；真实调用模型约 2 次）
node test/agent/live_message_limit.js

# 显存 golden（需要 kv-cache-analyse 源仓库）
node test/kv-calculator/golden.mjs --src /path/to/kv-cache-analyse
```

`frontend/kv-calculator` 的 `npm test` 会串行运行上述全部 KV 计算器离线测试。
