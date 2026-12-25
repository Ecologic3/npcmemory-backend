"""Runtime settings, all from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _int(env, name: str, default: int) -> int:
    try:
        return int(env.get(name, default))
    except (TypeError, ValueError):
        return default


def _float(env, name: str, default: float) -> float:
    try:
        return float(env.get(name, default))
    except (TypeError, ValueError):
        return default


def _bool(env, name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    llm_api_key: str = ""
    llm_url: str = "https://openrouter.ai/api/v1/chat/completions"
    model_chat: str = "qwen/qwen3.7-flash"
    model_summary: str = "qwen/qwen3.7-flash"
    moderation_model: str = ""  # empty = moderation off
    disable_thinking: bool = False  # vLLM chat_template_kwargs enable_thinking=false
    db_path: str = "brain.db"
    dev_license_key: str = ""
    lines_limit_default: int = 15000
    summary_limit_default: int = 1500
    license_burst_per_min: int = 60
    owner_burst_per_min: int = 30
    allow_owner_key: bool = True
    player_per_min: int = 5
    max_message_chars: int = 300
    max_reply_chars: int = 200
    max_input_tokens: int = 2500
    max_tokens_reply: int = 120
    max_tokens_summary: int = 200
    refusal_text: str = "I'd rather not talk about that."
    # Must stay below the plugin's 8 s request timeout, otherwise the plugin gives up
    # while the backend still records a metered line.
    llm_timeout_seconds: float = 6.0
    # Whole /v1/chat request deadline shared by input moderation, chat and output moderation.
    # Keeps the worst case (3 sequential model calls) below the plugin's 8 s timeout.
    llm_request_budget_seconds: float = 7.0
    moderation_timeout_seconds: float = 2.5
    max_body_bytes: int = 1048576

    @staticmethod
    def from_env(env=None) -> "Settings":
        e = os.environ if env is None else env
        return Settings(
            llm_api_key=e.get("LLM_API_KEY") or e.get("OPENROUTER_API_KEY", ""),
            llm_url=e.get("LLM_URL") or e.get("OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions"),
            model_chat=e.get("MODEL_CHAT", "qwen/qwen3.7-flash"),
            model_summary=e.get("MODEL_SUMMARY", "qwen/qwen3.7-flash"),
            moderation_model=e.get("MODERATION_MODEL", ""),
            disable_thinking=_bool(e, "LLM_DISABLE_THINKING", False),
            db_path=e.get("BRAIN_DB", "brain.db"),
            dev_license_key=e.get("DEV_LICENSE_KEY", ""),
            lines_limit_default=_int(e, "LINES_LIMIT_DEFAULT", 15000),
            summary_limit_default=_int(e, "SUMMARY_LIMIT_DEFAULT", 1500),
            license_burst_per_min=_int(e, "LICENSE_BURST_PER_MIN", 60),
            owner_burst_per_min=_int(e, "OWNER_BURST_PER_MIN", 30),
            allow_owner_key=_bool(e, "ALLOW_OWNER_KEY", True),
            player_per_min=_int(e, "PLAYER_PER_MIN", 5),
            max_message_chars=_int(e, "MAX_MESSAGE_CHARS", 300),
            max_reply_chars=_int(e, "MAX_REPLY_CHARS", 200),
            max_input_tokens=_int(e, "MAX_INPUT_TOKENS", 2500),
            max_tokens_reply=_int(e, "MAX_TOKENS_REPLY", 120),
            max_tokens_summary=_int(e, "MAX_TOKENS_SUMMARY", 200),
            refusal_text=e.get("REFUSAL_TEXT", "I'd rather not talk about that."),
            llm_timeout_seconds=_float(e, "LLM_TIMEOUT_SECONDS", 6.0),
            llm_request_budget_seconds=_float(e, "LLM_REQUEST_BUDGET_SECONDS", 7.0),
            moderation_timeout_seconds=_float(e, "MODERATION_TIMEOUT_SECONDS", 2.5),
            max_body_bytes=_int(e, "MAX_BODY_BYTES", 1048576),
        )
