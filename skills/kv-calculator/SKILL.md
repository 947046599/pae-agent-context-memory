---
name: "kv-calculator"
description: "本地 KV Cache 计算器：估算每 rank 可用 KV / 权重 / 并发。用户问显存、KV Cache 或 memory 时使用。数字只能来自 estimate_memory，不要编造 GiB。"
---

# 显存计算

工具在浏览器跑，与中间「显存计算」页同一套离线公式。计算器首次加载权重时从 ModelScope 读取配置和 safetensors 头。

## tool_call

1. `get_servicelog_context`：当前数据组**已挂服务化日志时即启用**，不必 `activate_skill`。返回映射后的 KV 预填（`ready` / `params` 含 modelId、dp/tp/pp/ep、mml/mns、kv_tokens / max_conc / kv_avail_gib 等）。不打开显存页。未挂载时该 tool 不可见。
2. `get_memory_context` 查看当前模型、设备、卡数、TP 和预填参数。日志仅用来预填配置。
3. `estimate_memory` 返回纯引擎估算。先检查 `feasibility`，不可行时说明原因并将数字标为理论试算。分别报告 P、D 与混部显存并发，三者不能相加。切换量化需要先在页面选择匹配的权重仓库并等待权重就绪。
4. 若返回 `error`：请用户打开中间页改参数，不要编数字

导入 Profiling 后 Flash / Pro 会映射到同名模型；DP/TP 来自 rank 目录名。PP/EP 只作提示。
