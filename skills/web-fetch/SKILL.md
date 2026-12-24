---
name: "web-fetch"
description: "通过平台后端拉取公网 HTTPS 页面或文档的纯文本。用户给出网页链接、要摘要/核对在线文档时使用。内容只能来自 fetch_url / read_fetch 的工具结果，不要编造网页内容。"
---

# Web Fetch

按需激活。工具经平台后端代拉外网（浏览器不直连），仅 HTTPS，有 SSRF 与体积限制。

成功 `fetch_url` 后：

1. 全文写入 **session 暂存**（按 `X-PAE-Session` 隔离；刷新后本地只保留前 2000 字预览，要全文需重新 `fetch_url`）
2. 提示词里只会出现 **「最近抓取」目录**（id、网址、原文字数），不会每轮注入正文；不存在「相关时自动带全文」
3. 工具返回短 `preview` + `id`；需要正文时用 `read_fetch` 按需分页取，工具结果会留在会话历史里

## 工具

- `fetch_url({ url, max_chars? })` → `{ ok, id, preview, total_chars, has_more, … }`
- `read_fetch({ id?, offset?, max_chars? })` → 从暂存切片；省略 `id` 读最近一篇；用返回的 `next_offset` 继续

## 何时使用

- 用户粘贴了 https 链接并希望摘要、对照、引用
- 跨轮追问同一篇网页时优先 `read_fetch`，不必重复抓取

## 不要

- 不要用本 Skill 访问本站 `/api/v1/stats` 或 `/api/v1/feedback`
- 不要声称抓取了 JS 渲染后的动态内容
- 本地 Profiling / 显存 / 调度数字仍走对应 Skill
