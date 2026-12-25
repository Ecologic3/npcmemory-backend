"""npc-brain HTTP API: /v1/chat, /v1/summarize, /v1/license, /health.

Contract: ../spec-v0.1.md. Run: uvicorn app.main:app --host 127.0.0.1 --port 8080
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from time import monotonic
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import httpx
from pydantic import BaseModel, Field, field_validator

from . import llm
from .auth import is_dev_key, resolve_auth
from .config import Settings
from .ratelimit import SlidingWindow
from .store import Store, hash_key, next_reset, now_utc


class Turn(BaseModel):
    role: Literal["player", "npc", "event"]
    content: str = Field(max_length=500)


class Event(BaseModel):
    type: Literal["hit"]


Fact = Annotated[str, Field(max_length=200)]
WorldEvent = Annotated[str, Field(max_length=200)]


class ChatRequest(BaseModel):
    server_id: str = Field(min_length=1, max_length=64)
    npc_id: str = Field(min_length=1, max_length=64)
    npc_name: str = Field(min_length=1, max_length=64)
    persona: str = Field(default="", max_length=1000)
    player_name: str = Field(min_length=1, max_length=32)
    player_id_hash: str = Field(min_length=1, max_length=64)
    message: str = Field(default="", max_length=4000)
    recent: list[Turn] = Field(default_factory=list, max_length=10)
    summary: str = Field(default="", max_length=2000)
    facts: list[Fact] = Field(default_factory=list, max_length=20)
    world_events: list[WorldEvent] = Field(default_factory=list, max_length=10)
    context: dict[str, str] = Field(default_factory=dict, max_length=10)
    event: Event | None = None

    @field_validator("context")
    @classmethod
    def context_bounds(cls, value: dict[str, str]) -> dict[str, str]:
        for key, val in value.items():
            if len(key) > 32 or len(val) > 100:
                raise ValueError("context keys max 32 chars, values max 100 chars")
        return value


class ChatResponse(BaseModel):
    reply: str
    action: dict | None = None
    usage: dict = Field(default_factory=dict)
    remaining: int = -1


class SummarizeRequest(BaseModel):
    server_id: str = Field(min_length=1, max_length=64)
    npc_id: str = Field(min_length=1, max_length=64)
    npc_name: str = Field(default="NPC", max_length=64)
    player_name: str = Field(default="Player", max_length=32)
    existing_summary: str = Field(default="", max_length=2000)
    facts: list[Fact] = Field(default_factory=list, max_length=20)
    messages: list[Turn] = Field(default_factory=list, max_length=500)


class SummarizeResponse(BaseModel):
    summary: str
    facts: list[str]


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.from_env()
    store = Store(s.db_path)
    lic_limiter = SlidingWindow(s.license_burst_per_min, 60.0)
    owner_limiter = SlidingWindow(s.owner_burst_per_min, 60.0)
    player_limiter = SlidingWindow(s.player_per_min, 60.0)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        http_client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20)
        )
        _app.state.http_client = http_client
        try:
            yield
        finally:
            await http_client.aclose()
            store.close()

    app = FastAPI(title="npcmemory-backend", version="0.1.1", lifespan=lifespan)
    app.state.settings = s
    app.state.store = store
    app.state.lic_limiter = lic_limiter
    app.state.owner_limiter = owner_limiter
    app.state.player_limiter = player_limiter
    app.state.http_client = None

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, _exc: RequestValidationError):
        # Contract says 400 for malformed requests; do not echo request contents back.
        return JSONResponse(status_code=400, content={"detail": "malformed request"})

    @app.middleware("http")
    async def bind_pooled_client(request: Request, call_next):
        token = llm.bind_http_client(app.state.http_client)
        try:
            return await call_next(request)
        finally:
            llm.reset_http_client(token)

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        if request.method in ("POST", "PUT", "PATCH"):
            raw_len = request.headers.get("content-length")
            if raw_len is not None:
                try:
                    too_big = int(raw_len) > s.max_body_bytes
                except ValueError:
                    too_big = True
                if too_big:
                    return JSONResponse(status_code=413,
                                        content={"detail": "request body too large"})
            else:
                chunks: list[bytes] = []
                total = 0
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > s.max_body_bytes:
                        return JSONResponse(status_code=413,
                                            content={"detail": "request body too large"})
                    chunks.append(chunk)
                request._body = b"".join(chunks)
        return await call_next(request)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        # License and usage responses must never be cached by proxies or browsers.
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response

    def enforce_credential_limits(auth) -> None:
        if auth.kind == "owner":
            if not s.allow_owner_key:
                raise HTTPException(403, "owner key mode is disabled on this backend")
            if not owner_limiter.allow(auth.rate_key):
                raise HTTPException(429, "rate limited")
        else:
            if not lic_limiter.allow(auth.rate_key):
                raise HTTPException(429, "rate limited")

    def remaining_for(auth) -> int:
        if not auth.metered:
            return -1
        state = store.license_state(auth.license_hash, s.lines_limit_default)
        if state is None:
            return 0
        return max(0, state["lines_limit"] - state["lines_used"])

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest,
                   x_license_key: str | None = Header(default=None),
                   x_owner_key: str | None = Header(default=None)):
        auth = resolve_auth(x_license_key, x_owner_key, s, store)
        enforce_credential_limits(auth)
        # Scope the backend player limiter to the credential (one server/license or owner key),
        # matching the plugin's per-player limiter and isolating tenants.
        if not player_limiter.allow(f"{auth.rate_key}|{req.player_id_hash}"):
            raise HTTPException(429, "rate limited")
        if len(req.message) > s.max_message_chars:
            raise HTTPException(400, "message too long")
        if req.event is None and not req.message.strip():
            raise HTTPException(400, "empty message")

        api_key = auth.owner_key or s.llm_api_key
        if not api_key:
            raise HTTPException(500, "backend is missing LLM_API_KEY")

        # Check the monthly cap before moderation: a capped license must not burn a
        # moderation model call on every rejected message.
        if auth.metered:
            state = store.license_state(auth.license_hash, s.lines_limit_default)
            if state is None:
                raise HTTPException(401, "invalid license key")
            if state["lines_used"] >= state["lines_limit"]:
                raise HTTPException(402, "monthly line cap reached")

        deadline = monotonic() + max(0.5, float(s.llm_request_budget_seconds))

        def time_left() -> float:
            return deadline - monotonic()

        if auth.tier == "pro_hosted" and s.moderation_model:
            left = time_left()
            if left > 0 and await llm.moderate(
                    s, api_key, req.message,
                    timeout_seconds=min(s.moderation_timeout_seconds, left)):
                return ChatResponse(reply=s.refusal_text, action=None,
                                    usage={"in": 0, "out": 0}, remaining=remaining_for(auth))

        if auth.metered:
            if not store.meter(auth.license_hash, s.lines_limit_default):
                raise HTTPException(402, "monthly line cap reached")

        try:
            messages = llm.build_chat_messages(req, s)
            left = time_left()
            if left <= 0:
                raise llm.UpstreamError("request deadline exceeded")
            raw, usage = await llm.chat_completion(
                s, api_key, s.model_chat, messages, max_tokens=s.max_tokens_reply,
                timeout_seconds=min(s.llm_timeout_seconds, left),
            )
        except llm.UpstreamError:
            if auth.metered:
                store.unmeter(auth.license_hash)
            raise HTTPException(502, "upstream model error")

        reply, action = llm.parse_reply(raw, s.max_reply_chars)

        if auth.tier == "pro_hosted" and s.moderation_model and reply:
            left = time_left()
            if left > 0 and await llm.moderate(
                    s, api_key, reply,
                    timeout_seconds=min(s.moderation_timeout_seconds, left)):
                reply, action = s.refusal_text, None

        return ChatResponse(reply=reply, action=action, usage=usage, remaining=remaining_for(auth))

    @app.post("/v1/summarize", response_model=SummarizeResponse)
    async def summarize(req: SummarizeRequest,
                        x_license_key: str | None = Header(default=None),
                        x_owner_key: str | None = Header(default=None)):
        auth = resolve_auth(x_license_key, x_owner_key, s, store)
        enforce_credential_limits(auth)
        api_key = auth.owner_key or s.llm_api_key
        if not api_key:
            raise HTTPException(500, "backend is missing LLM_API_KEY")

        if auth.metered:
            if not store.meter_summary(auth.license_hash, s.summary_limit_default):
                raise HTTPException(402, "monthly summary cap reached")

        messages = llm.build_summarize_messages(req)
        try:
            raw, _usage = await llm.chat_completion(
                s, api_key, s.model_summary, messages,
                max_tokens=s.max_tokens_summary, temperature=0.2, top_p=0.9,
            )
        except llm.UpstreamError:
            if auth.metered:
                store.unmeter_summary(auth.license_hash)
            raise HTTPException(502, "upstream model error")

        summary, facts = llm.parse_summary(raw)
        return SummarizeResponse(summary=summary, facts=facts)

    @app.get("/v1/license")
    async def license_info(x_license_key: str | None = Header(default=None)):
        if not x_license_key:
            raise HTTPException(401, "missing license key")
        if is_dev_key(x_license_key, s):
            return {"tier": "pro_hosted", "lines_used": 0, "lines_limit": -1,
                    "reset_at": next_reset(now_utc())}
        state = store.license_state(hash_key(x_license_key), s.lines_limit_default)
        if state is None:
            raise HTTPException(401, "invalid license key")
        return state

    return app


app = create_app()
