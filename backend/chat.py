from __future__ import annotations

import json

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.responses import StreamingResponse

from backend.config import settings
from backend.deps import require_session

router = APIRouter()

# 与 frontend/agent/src/chat_message_budget.js 的 BACKEND_MAX_MESSAGES 保持一致：
# agent 预留 50 条给工具循环/最终回答，历史折算到 460 条才压缩；512 作为超大请求的安全阀。
_MAX_MESSAGES = 512
_MAX_CONTENT_CHARS = 200_000
_TIMEOUT = httpx.Timeout(120.0, connect=10.0)


def _configured() -> bool:
    return bool(settings.openai_base_url and settings.openai_api_key and settings.openai_model)


def _openai_error(status: int, message: str) -> Response:
    # 浏览器里的 OpenAI SDK 只认顶层 error.message。FastAPI 的 {"detail": "..."} 会被显示成
    # “400 status code (no body)”。
    payload = {"error": {"message": message, "type": "invalid_request_error"}}
    return Response(
        content=json.dumps(payload, ensure_ascii=False),
        status_code=status,
        media_type="application/json",
    )


def _validate(body: dict) -> str | None:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return "缺少 messages"
    if len(messages) > _MAX_MESSAGES:
        return f"对话过长，请新开一轮（最多 {_MAX_MESSAGES} 条）。"
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str) and len(content) > _MAX_CONTENT_CHARS:
            return "单条消息过长。"
        if isinstance(content, list):
            raw = json.dumps(content, ensure_ascii=False)
            if len(raw) > _MAX_CONTENT_CHARS:
                return "单条消息过长。"
    return None


@router.get("/profiling-openai/status")
def chat_status():
    # 仅报告是否已配网关，不含密钥；不要求会话，避免助手探测时被 401 误判成「未配置」。
    return {"ok": True, "configured": _configured(), "model": settings.openai_model if _configured() else ""}


@router.post("/profiling-openai/chat/completions")
async def chat_completions(request: Request, _: str = Depends(require_session)):
    if not _configured():
        return _openai_error(503, "未配置 OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL。")
    try:
        body = await request.json()
    except Exception:
        return _openai_error(400, "请求体不是 JSON")
    if not isinstance(body, dict):
        return _openai_error(400, "请求体必须是对象")
    invalid = _validate(body)
    if invalid:
        return _openai_error(400, invalid)
    payload = dict(body)
    payload["model"] = settings.openai_model
    stream = bool(payload.get("stream"))
    payload["stream"] = stream
    if not stream:
        payload.pop("stream_options", None)
    url = settings.openai_base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openai_api_key}",
        "Content-Type": "application/json",
    }
    client = httpx.AsyncClient(timeout=_TIMEOUT)
    try:
        req = client.build_request("POST", url, json=payload, headers=headers)
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise HTTPException(status_code=502, detail="模型网关不可达") from exc

    media = resp.headers.get("content-type") or "application/json"
    if not stream or resp.status_code != 200:
        content = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return Response(content=content, status_code=resp.status_code, media_type=media)

    async def gen():
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await resp.aclose()
            await client.aclose()

    return StreamingResponse(
        gen(),
        status_code=200,
        media_type=media if "event-stream" in media else "text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
