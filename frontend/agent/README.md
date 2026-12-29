# 平台分析助手（@openai/agents）

平台级浏览器 IIFE 包，由 Vite 打出 `dist/agent.bundle.js`，挂在三列壳右侧，不从属于负载分析页。

## 构建

`dist/agent.bundle.js` 不进 git。依赖以 `package-lock.json` 为准，安装用 `npm ci`。

镜像在构建时执行 `npm ci && npm run build`。容器会把 `./frontend` 挂进来；挂载目录里没有这份包时，启动脚本用 `/opt/pae/agent.bundle.js` 补上。本机改了 `src/` 之后，在挂载生效的环境里执行：

```bash
cd frontend/agent
npm ci
npm run build
```

产物：`frontend/agent/dist/agent.bundle.js`。对话 Markdown 渲染为同目录 `md.js`。

## 运行时

- OpenAI 兼容网关：`/api/v1/profiling-openai`（密钥只在 backend）
- 会话历史：每条对话是一个 SDK `Session`，条目（问题、工具调用、工具结果、回答）由 `@openai/agents` 的 `run(..., { session })` 读写，对话记录存入浏览器级 IndexedDB（`paeAgentStore` 的 `conversations` 表，按对话 id 分条，同源多标签页/浏览器重启可见）；写入后经 BroadcastChannel + localStorage ping 通知其他标签页重读，当前标签页选中的对话 id 存 sessionStorage；IndexedDB 不可用时降级回旧 sessionStorage 按 sid 存储
- 存储迁移与并发：启动时自动把旧版 `paeAgent:conversations:<sid>` / `paeAgent:<sid>` 合并进 IndexedDB 并清理旧键；不同对话分条写入互不覆盖，同一对话同时在两个标签页编辑时最后写入者生效
- 只读原文归档：摘要压缩、预算裁剪或存储清理裁掉的旧轮次原文追加写入 IndexedDB 的 `archives` 表（按对话 id 分条，不进入模型上下文）；归档与对话主体共用 IndexedDB 总预算并占独立份额（默认总预算的 25%），超限先淘汰最旧归档轮次并在界面提示；裁剪对话与写入/淘汰归档在同一个 IndexedDB 事务提交，失败时保留活跃对话原文。聊天区顶部显示「更早 N 条消息已归档（只读，不发送给模型）」，可展开查看旧问答原文；删除对话或清理淘汰时一并删除其归档；IndexedDB 不可用时归档仅保留在当前页面内存并执行同样预算
- 本地存储守卫：IndexedDB 主存按浏览器配额自适应字符预算（`navigator.storage.estimate().quota` 的 1/20，默认上限 12M 字符约 24MB、下限 1.5M），sessionStorage 降级模式仍为 1.5M 字符；抓取暂存写入本地时只留 2000 字预览（内存仍保留全文）；超预算时先给旧对话补摘要，再只裁摘要覆盖的整轮，摘要失败不硬删并给出页面提示
- 上下文预算：窗口与阈值集中在 `agent.config.js`（默认 1M 窗口 → 摘要触发线 750K token 即窗口 75%、硬上限 784K、可变内容约 500K 字符即窗口 50%，全部按窗口比例推导；窗口较小时触发线自动收紧到不超过硬上限）；换模型改 `contextWindowTokens` 后重新构建，或运行时不重新打包直接设 `window.PAE_AGENT_CONFIG = { contextWindowTokens: 256000 }`；模型名由后端 `/api/v1/profiling-openai/status` 返回
- 上下文真实用量：读取 SDK `rawResponses` 中每次模型请求的真实 `usage`（输入、输出、缓存命中），把最近一次请求的 `inputTokens` 存入对话 `usage`；发送前估算按“真实首轮输入 ÷ 估算”的最近 5 次滑动比例校准；输入区小圆环显示相对当前配置窗口的占比，悬停/聚焦显示明细
- 工具结果瘦身：查询工具结果进上下文前经 `tool_result_view.js` 裁剪长列表（概览卡 ≤16、模块 ≤12、算子 ≤50、跨卡对比默认每卡 3 个热算子、chunk 对比 ≤16 卡/6 段差异/8 段明细），按需展开 `topN` 并保留 `durUs` 等精确数字与省略计数
- 快照与抓取按需：每轮系统提示只放 ≤1200 字快照状态卡（数据组/模型/层/chunk/卡数/defaultCard/版本）和抓取目录（id/URL/字数），不含耗时明细与网页正文；概览/热算子/模块/分卡走已有查询工具，网页正文用 `read_fetch` 按需分页，工具结果由 SDK Session 保存复用
- 页面感知：系统提示写入当前页面 id 与中文名（如 `vllm-model-visualize（模型结构分析）`）；模型结构分析页额外说明页面身份（按模型/版本展示算子路径图，不是显存计算/KV Cache、不是负载分析，不展示耗时/显存数值），并读取壳 `window.paePageCtx()` 转发的当前模型/版本/当前段/选中节点；用户问「当前在什么界面」时以系统提示的当前页和 `skill_detect.current_page` 为准；显存/调度/Host 页面型工具只在对应页面下发，历史里保留的其他页面 Skill 不造成工具串页
- 消息条数预算：后端 `/api/v1/profiling-openai` 最多接受 512 条 messages；按 SDK `itemsToMessages` 规则估算历史折算消息数，预留 50 条给工具循环/最终回答，发送前超过 462 条先摘要压缩、压不动再按整轮裁剪并归档，每轮结束把历史裁到 ≤460 条估算消息，防止工具轮次多时被 400「对话过长」拒绝
- 对话摘要：按轮从 SDK 条目生成结构化提要（用户、回答、工具精确数字/数组摘要、技能 id 与规则摘录），每批约 1.6 万字符按轮分批滚动合并；摘要输出 `keyData` 保存关键指标/范围/来源并包含 `mode`。摘要请求超时按提示词长度在 30–60 秒自适应，单批失败重试一次（超时/限流/5xx/网络，重试前等 0.5 秒），仍失败只把该批降级成本地 `extractive`，后续批次仍可走模型；连续两批失败或鉴权/请求无效/断网类错误才整轮转本地保底。降级类型记入对话 `summaryIssue`（下次模型摘要成功后清除），圆环提示显示“模型摘要/本地保底 · 覆盖 N 条”及上次异常原因；只有摘要（含保底）覆盖后才裁旧轮次。回答显示后摘要改为按对话串行的后台任务，不占用输入框；完成时按发起快照的尾条目核对覆盖范围，不把期间新增轮次误标为已摘要
- Profiling 查询：`frontend/query/profiling.js`，助手 `PA.query.get('profiling')`
- 显存估算：`frontend/query/kv_calculator.js`，助手 `PA.query.get('memory')`
- 调度仿真：`frontend/query/vllm_scheduler.js`，助手 `PA.query.get('scheduler')`
- Skill 目录：`/skills/catalog.json`

Skill 按 Agent Skills 三级加载（不换框架、不跑任意脚本、Profiling 不上传）：

1. **Discovery**：启动只把 catalog 的 `id` / `name` / `description` 写入系统提示。常驻工具仅 `list_skills` / `activate_skill`。不自动激活任何 Skill。
2. **Activation**：任务匹配后 `activate_skill(id)` 读取 `SKILL.md`（正文作为本轮工具结果写入 SDK Session 历史，后续轮次随历史带回，不再每轮拼进系统提示）。激活状态以当前历史里的 `activate_skill` 成功调用/结果为唯一依据：加载时忽略没有历史证据的旧 `skills`；裁剪掉激活所在轮次或某轮失败回滚时同步从 `activeSkills` / `conv.skills` 移除，需要时重新激活。刷新恢复时若 `SKILL.md` 正文先于 `/skills/catalog.json` 返回，目录到达后会补齐已激活 Skill 的 `tools` 等静态字段并同步缓存，避免空的 `tools` 把调度仿真等工具过滤掉。
3. **Execution**：该 Skill 在 catalog 里声明的 tools 用 `isEnabled` 挂上；显存/调度/Host 页面型工具还会校验 `window.paePage()`，只在实际所在页出现。`read_skill_file` 只读已激活 Skill 的 `references/`（读取内容同样保存在 Session 历史里）。`skill_detect` 仅在激活声明了它的 Skill（如 `kv-calculator`）后出现，并返回权威 `current_page` 与当前页实际启用的 `enabled_tools`。

解析只在浏览器本地完成（白名单 `tool()` → `PA.query.get('profiling'|'memory'|'scheduler')`）。无 `skill_run`。

架构见 [docs/architecture.md](../../docs/architecture.md)。新增 Skill、工具或页面见 [docs/extending.md](../../docs/extending.md)。
