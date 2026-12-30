"""LLM client wrapper supporting anthropic_message, openai_completion, openai_response.

Message format convention
--------------------------
Runners and ContextManager maintain conversation history as a list of turn dicts:
  - system / user text: {"role": "system" | "user", "content": "..."}
  - assistant turns: ``ChatResponse.raw_assistant_message`` when available
    (preserving native reasoning/thinking blocks verbatim), or canonical
    Anthropic-style blocks [{"type": "tool_use", "id", "name", "input"}, ...]
  - user tool results: {"role": "user", "content": [{"type": "tool_result", "tool_use_id", "content"}, ...]}

The three module-level conversion functions (_convert_messages_to_anthropic,
_convert_messages_to_openai_chat, and _convert_messages_to_openai_response)
normalize any of these representations to each protocol's wire format while
preserving native reasoning items and tool call/result ID pairing.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import copy
from dataclasses import dataclass
import json
import logging
import re
import socket
import threading
import time
from types import SimpleNamespace
from typing import Any, NoReturn
from urllib.parse import urlparse
import uuid

try:
    import anthropic
except ImportError:  # pragma: no cover - optional dependency at import time
    anthropic = None  # type: ignore[assignment]

try:
    import openai
except ImportError:  # pragma: no cover - optional dependency at import time
    openai = None  # type: ignore[assignment]

from puregamebench.core.config import ModelConfig

logger = logging.getLogger(__name__)

_MAX_REASONING_EXCERPT = 2000

_CONTEXT_ERROR_CODES = frozenset(
    {
        "context_length_exceeded",
        "context_window_exceeded",
        "string_above_max_length",
        "prompt_too_long",
    }
)

_CONTEXT_ERROR_PHRASES = (
    "prompt is too long",
    "input is too long",
    "maximum context length",
    "context length exceeded",
    "context_length_exceeded",
    "context_window_exceeded",
    "exceeds the context window",
    "exceeded your context window",
    "context window is full",
    "too many tokens",
    "token limit exceeded",
    "tokens exceed",
    "exceeds the maximum number of tokens",
    "max_context_length",
    "request exceeds the maximum size",
    "please reduce the length",
    "input length and max_tokens exceed",
    "input length and `max_tokens` exceed",
    "exceed context limit",
)

_RATE_LIMIT_CODES = frozenset(
    {
        "rate_limit_exceeded",
        "rate_limit_error",
        "too_many_requests",
    }
)

_RATE_LIMIT_PHRASES = (
    "tokens per minute",
    "requests per minute",
    "rate limit",
    "rate_limit",
    "quota exceeded",
    "try again in",
    "retry after",
)

_UNSUPPORTED_THINKING_TERMS = (
    "thinking",
    "betas",
    "beta",
    "interleaved-thinking",
    "output_config",
    "effort",
)
_UNSUPPORTED_EFFORT_ONLY_TERMS = ("output_config", "effort")
_UNSUPPORTED_CORE_THINKING_TERMS = ("thinking", "betas", "beta", "interleaved-thinking")
_UNSUPPORTED_OPENAI_REASONING_TERMS = (
    "reasoning_effort",
    "reasoning",
    "thinking level",
    "thinking_level",
    "thinking_config",
)
_UNSUPPORTED_REASON_TERMS = (
    "not supported",
    "unsupported",
    "not enabled",
    "not allowed",
    "unknown",
    "unexpected",
    "extra inputs are not permitted",
    "extra_forbidden",
    "unrecognized",
    "invalid parameter",
    "invalid beta",
    "invalid value for",
    "invalid value at",
    "invalid field",
    "invalid reasoning_effort",
    "valid values are",
    "not available",
    "does not support",
    "cannot be used",
    "forbidden",
)
_OPENAI_PARAM_REJECTED_TERMS = (
    "unrecognized",
    "unknown",
    "unexpected",
    "extra inputs are not permitted",
    "extra_forbidden",
    "invalid field",
    "reasoning_effort is not supported",
    "reasoning is not supported",
    "does not support reasoning_effort",
    "does not support reasoning",
)
_OPENAI_EFFORT_FALLBACKS: dict[str, tuple[str, ...]] = {
    "max": ("xhigh", "high"),
    "xhigh": ("high",),
    "minimal": ("low",),
}
_VALID_EFFORT_LIST_RE = re.compile(
    r"(?:valid|allowed|supported)\s+values(?:\s+are)?\s*:\s*([^\n.;]+)"
)
_EFFORT_TOKEN_RE = re.compile(r"\b(?:none|minimal|low|medium|high|xhigh|max)\b")
_MAX_FORMATTED_ERROR_LEN = 800


class ContextLengthError(RuntimeError):
    """Raised when an upstream LLM endpoint rejects a request due to context window overflow."""


class DeadlineExceededError(TimeoutError):
    """Raised when the per-level monotonic deadline expires before or during an LLM call."""


class RunCancelledError(RuntimeError):
    """Raised when a benchmark run is cancelled via stop_event."""


def _default_max_tokens(model: str) -> int:
    """Return the maximum output tokens for each provider's current model family.

    Config-level max_output_tokens always overrides this.
    """
    m = model.lower()
    if m.startswith("claude") or m.startswith("anthropic"):
        if "haiku" in m:
            return 64000
        return 128000
    if "deepseek" in m:
        return 393216
    if m.startswith("kimi") or m.startswith("moonshot"):
        return 131072
    if m.startswith("glm-5"):
        return 131072
    if m.startswith("gpt-6"):
        return 131072
    if m.startswith(("gemini-2.5", "gemini-3", "gemini-4")):
        return 65536
    return 32768


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]  # always a parsed dict, never a raw JSON string
    extra_content: dict[str, Any] | None = None


@dataclass
class ChatResponse:
    tool_calls: list[ToolCall]
    stop_reason: str  # "tool_use" | "end_turn" | "max_tokens"
    input_tokens: int
    output_tokens: int
    text: str = ""
    reasoning_excerpt: str = ""
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    raw_assistant_message: dict[str, Any] | None = None


def _openai_base_url(url: str) -> str:
    """Normalise a base URL for the OpenAI SDK."""
    cleaned = url.rstrip("/")
    parsed = urlparse(cleaned)
    if not parsed.path or parsed.path == "/":
        return cleaned + "/v1"
    return cleaned


def _anthropic_base_url(url: str) -> str:
    """Normalise a base URL for the Anthropic SDK (which appends ``/v1/messages``)."""
    cleaned = url.rstrip("/")
    parsed = urlparse(cleaned)
    if not parsed.query and parsed.path.rstrip("/").endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned


def _url_hostname(url: str) -> str:
    """Return lowercased hostname for ``url``, tolerating bare hosts."""
    cleaned = url.strip()
    if not cleaned:
        return ""
    parsed = urlparse(cleaned if "://" in cleaned else f"https://{cleaned}")
    return (parsed.hostname or "").lower()


def _is_openrouter_endpoint(url: str) -> bool:
    """Return True when ``url`` targets OpenRouter."""
    host = _url_hostname(url)
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def _is_anthropic_direct_endpoint(url: str) -> bool:
    """Return True when ``url`` targets Anthropic's first-party API."""
    host = _url_hostname(url)
    return host == "api.anthropic.com" or host.endswith(".anthropic.com")


def _is_openai_direct_endpoint(url: str) -> bool:
    """Return True when ``url`` targets OpenAI's first-party API."""
    host = _url_hostname(url)
    return host == "api.openai.com" or host.endswith(".openai.com")


def _is_minimax_endpoint(url: str) -> bool:
    """Return True when ``url`` targets MiniMax's official API domains."""
    host = _url_hostname(url)
    return any(
        host == dom or host.endswith(f".{dom}")
        for dom in ("minimax.cn", "minimax.io", "minimaxi.com")
    )


def _is_google_gemini_endpoint(url: str) -> bool:
    """Return True when ``url`` targets Google's Gemini OpenAI-compatible endpoint."""
    return _url_hostname(url) == "generativelanguage.googleapis.com"


def _google_thinking_config_extra_body(thinking_level: str) -> dict[str, Any]:
    """Build Google's double-nested ``extra_body`` payload for ``thinking_config``.

    The OpenAI SDK merges ``extra_body`` into the top-level JSON body while Google's
    ``/v1beta/openai/`` endpoint expects ``{"extra_body": {"google": {"thinking_config": ...}}}``.
    Enabling ``include_thoughts`` streams thought summaries and progressive usage instead of
    holding the HTTP response silent during long ``xhigh``/``high`` reasoning phases.
    """
    return {
        "extra_body": {
            "google": {
                "thinking_config": {
                    "thinking_level": thinking_level,
                    "include_thoughts": True,
                }
            }
        }
    }


def _get_google_thinking_level(kwargs: dict[str, Any]) -> str | None:
    """Return active Google ``thinking_config.thinking_level`` from request ``kwargs`` if present."""
    eb = kwargs.get("extra_body")
    if not isinstance(eb, dict):
        return None
    inner = eb.get("extra_body")
    if not isinstance(inner, dict):
        return None
    google_cfg = inner.get("google")
    if not isinstance(google_cfg, dict):
        return None
    tc = google_cfg.get("thinking_config")
    if not isinstance(tc, dict):
        return None
    lvl = tc.get("thinking_level")
    return lvl if isinstance(lvl, str) and lvl else None


def _set_or_clear_google_thinking_level(kwargs: dict[str, Any], next_level: str | None) -> None:
    """Update or remove Google ``thinking_config`` in request ``kwargs``."""
    if next_level is not None:
        kwargs["extra_body"] = _google_thinking_config_extra_body(next_level)
        return
    eb = kwargs.get("extra_body")
    if isinstance(eb, dict):
        eb = copy.deepcopy(eb)
        inner = eb.get("extra_body")
        if isinstance(inner, dict):
            google_cfg = inner.get("google")
            if isinstance(google_cfg, dict):
                google_cfg.pop("thinking_config", None)
                if not google_cfg:
                    inner.pop("google", None)
            if not inner:
                eb.pop("extra_body", None)
        if eb:
            kwargs["extra_body"] = eb
        else:
            kwargs.pop("extra_body", None)


def _is_anthropic_claude_model(model: str) -> bool:
    """Return True for Anthropic Claude model IDs (native or OpenRouter-prefixed)."""
    m = model.strip().lower()
    return m.startswith("anthropic/") or m.startswith("claude")


def _is_openai_model(model: str) -> bool:
    """Return True for OpenAI model IDs (native or OpenRouter ``openai/``-prefixed)."""
    m = model.strip().lower()
    return m.startswith("openai/") or m.startswith(("gpt-", "o1", "o3", "o4"))


def _normalize_session_id(session_id: str | None) -> str | None:
    """Normalize an optional sticky-routing session ID to OpenRouter's 256-char limit."""
    if not isinstance(session_id, str):
        return None
    cleaned = session_id.strip()
    if not cleaned:
        return None
    return cleaned[:256]


def _openai_prompt_cache_key(config: ModelConfig, session_id: str | None) -> str | None:
    """Return a 64-char ``prompt_cache_key`` for supported OpenAI-compatible endpoints.

    Improves intra-provider KV-cache shard affinity on OpenAI/Azure backends (e.g.
    ``openai/gpt-6.2-sol`` on OpenRouter or direct ``api.openai.com``) and MiniMax's
    official OpenAI-compatible API (``api.minimax.cn`` / ``api.minimax.io`` /
    ``api.minimaxi.com``) across multi-turn and concurrent level runs.
    """
    sid = _normalize_session_id(session_id)
    if sid is None:
        return None
    model = config.llm_model.strip().lower()
    if _is_openrouter_endpoint(config.llm_base_url) and model.startswith("openai/"):
        return sid[:64]
    if _is_openai_direct_endpoint(config.llm_base_url) and _is_openai_model(model):
        return sid[:64]
    if _is_minimax_endpoint(config.llm_base_url):
        return sid[:64]
    return None


def _openrouter_extra_body(config: ModelConfig, session_id: str | None) -> dict[str, Any]:
    """Build OpenRouter-specific top-level request fields (automatic caching & sticky routing).

    Anthropic Claude models on OpenRouter require explicit ``cache_control`` to activate
    prompt caching; passing ``session_id`` pins provider sticky routing from the first turn.
    """
    if not _is_openrouter_endpoint(config.llm_base_url):
        return {}
    extra: dict[str, Any] = {}
    if _is_anthropic_claude_model(config.llm_model):
        extra["cache_control"] = {"type": "ephemeral"}
    sid = _normalize_session_id(session_id)
    if sid is not None:
        extra["session_id"] = sid
    return extra


def _extract_usage_detail_int(details: object, field: str) -> int | None:
    """Read an integer counter from a usage details object, dict, or Pydantic ``model_extra``."""
    if details is None:
        return None
    if isinstance(details, dict):
        return _safe_int(details.get(field))
    val = _safe_int(getattr(details, field, None))
    if val is not None:
        return val
    model_extra = getattr(details, "model_extra", None)
    if isinstance(model_extra, dict):
        return _safe_int(model_extra.get(field))
    return None


def _has_invalid_json_values(obj: object) -> bool:
    """Return True if ``obj`` contains NaN/Infinity floats or lone UTF-16 surrogates."""
    if isinstance(obj, float):
        return not (obj == obj and abs(obj) != float("inf"))
    if isinstance(obj, str):
        return any(0xD800 <= ord(ch) <= 0xDFFF for ch in obj)
    if isinstance(obj, dict):
        return any(_has_invalid_json_values(k) or _has_invalid_json_values(v) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_has_invalid_json_values(v) for v in obj)
    return False


def _parse_tool_arguments(raw: object) -> dict[str, Any]:
    """Safely parse tool call arguments into a strict finite/UTF-8 dict."""
    if isinstance(raw, dict):
        if _has_invalid_json_values(raw):
            logger.warning("Rejected tool call arguments containing non-finite numbers or lone surrogates.")
            return {}
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(
            raw,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
        )
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning("Failed to parse tool call arguments JSON: %s", exc)
        return {}
    if not isinstance(parsed, dict) or _has_invalid_json_values(parsed):
        logger.warning("Rejected non-dict or non-finite/invalid-UTF-8 tool call arguments.")
        return {}
    return parsed


_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_GOOGLE_THOUGHT_BLOCK_RE = re.compile(r"<thought>(.*?)</thought>", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNCTION_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)</function>", re.DOTALL)
_XML_PARAMETER_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)
_JSON_PARSE_FAILED = object()


def _try_parse_json_value(raw: str) -> Any:
    """Parse any strict finite/UTF-8 JSON value, returning _JSON_PARSE_FAILED on error."""
    try:
        parsed = json.loads(
            raw,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
        )
    except (json.JSONDecodeError, ValueError):
        return _JSON_PARSE_FAILED
    if _has_invalid_json_values(parsed):
        return _JSON_PARSE_FAILED
    return parsed


def _tool_property_schemas(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Map tool name -> parameter property schemas from either canonical or OpenAI tool dicts."""
    schemas: dict[str, dict[str, Any]] = {}
    if not tools:
        return schemas
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        params = fn.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        schemas[name] = props if isinstance(props, dict) else {}
    return schemas


def _coerce_xml_parameter_value(raw_value: str, prop_schema: dict[str, Any] | None) -> Any:
    """Coerce a raw Qwen XML `<parameter=name>...</parameter>` payload using its JSON schema."""
    val = raw_value
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]

    raw_type = prop_schema.get("type") if isinstance(prop_schema, dict) else None
    if isinstance(raw_type, str):
        expected_types = {raw_type.lower()}
    elif isinstance(raw_type, list):
        expected_types = {t.lower() for t in raw_type if isinstance(t, str)}
    else:
        expected_types = set()

    if expected_types == {"string"}:
        return val

    stripped = val.strip()
    if not stripped:
        return "" if ("string" in expected_types or not expected_types) else val

    if "null" in expected_types and stripped.lower() == "null":
        return None

    if "boolean" in expected_types:
        low = stripped.lower()
        if low == "true":
            return True
        if low == "false":
            return False

    if "integer" in expected_types:
        try:
            return int(stripped)
        except ValueError:
            pass

    if "number" in expected_types:
        try:
            num = float(stripped)
            if not _has_invalid_json_values(num):
                if num.is_integer() and "." not in stripped and "e" not in stripped.lower():
                    return int(num)
                return num
        except ValueError:
            pass

    if (expected_types & {"array", "object"}) or not expected_types:
        parsed = _try_parse_json_value(stripped)
        if parsed is not _JSON_PARSE_FAILED:
            return parsed
        if expected_types & {"array", "object"}:
            try:
                lit = ast.literal_eval(stripped)
                if isinstance(lit, (list, dict)) and not _has_invalid_json_values(lit):
                    normalized = _try_parse_json_value(json.dumps(lit, ensure_ascii=False))
                    if normalized is not _JSON_PARSE_FAILED:
                        return normalized
            except (ValueError, SyntaxError, TypeError):
                pass

    return val


def _parse_xml_function_match(
    fn_match: re.Match[str],
    tool_schemas: dict[str, dict[str, Any]],
) -> ToolCall | None:
    fn_name = fn_match.group(1).strip().strip("\"'")
    if not fn_name:
        return None
    fn_body = fn_match.group(2)
    props_schema = tool_schemas.get(fn_name) or {}
    args: dict[str, Any] = {}
    for pm in _XML_PARAMETER_RE.finditer(fn_body):
        p_name = pm.group(1).strip().strip("\"'")
        if not p_name:
            continue
        p_val = _coerce_xml_parameter_value(pm.group(2), props_schema.get(p_name))
        if _has_invalid_json_values(p_val):
            logger.warning("Rejected inline tool parameter %r with invalid JSON value.", p_name)
            continue
        args[p_name] = p_val
    return ToolCall(id=f"call_{uuid.uuid4().hex[:16]}", name=fn_name, input=args)


def _parse_inline_tool_call_block(
    inner: str,
    tool_schemas: dict[str, dict[str, Any]],
) -> list[ToolCall]:
    """Parse one `<tool_call>...</tool_call>` block (Qwen4/Qwen3-Coder XML or Hermes/Qwen JSON)."""
    xml_matches = list(_XML_FUNCTION_RE.finditer(inner))
    if xml_matches:
        calls: list[ToolCall] = []
        for fn_match in xml_matches:
            tc = _parse_xml_function_match(fn_match, tool_schemas)
            if tc is not None:
                calls.append(tc)
        return calls

    parsed = _try_parse_json_value(inner.strip())
    if parsed is _JSON_PARSE_FAILED:
        return []
    items = parsed if isinstance(parsed, list) else [parsed]
    calls = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        raw_args = item.get("arguments")
        if raw_args is None and "parameters" in item:
            raw_args = item.get("parameters")
        calls.append(
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:16]}",
                name=name.strip(),
                input=_parse_tool_arguments(raw_args),
            )
        )
    return calls


def _split_inline_thinking(text: str, existing_reasoning: str) -> tuple[str, str]:
    """Split inline `<think>...</think>` or prefilled `...</think>` reasoning out of content."""
    if existing_reasoning or not text or "</think>" not in text:
        return text, existing_reasoning

    stripped_left = text.lstrip()
    if stripped_left.startswith("<think>") and text.count("<think>") == text.count("</think>"):
        thoughts: list[str] = []
        visible_parts: list[str] = []
        last_end = 0
        for m in _THINK_BLOCK_RE.finditer(text):
            visible_parts.append(text[last_end : m.start()])
            thought = m.group(1).strip()
            if thought:
                thoughts.append(thought)
            last_end = m.end()
        visible_parts.append(text[last_end:])
        return "".join(visible_parts).strip(), "\n\n".join(thoughts)

    body = stripped_left[len("<think>") :] if stripped_left.startswith("<think>") else text
    thinking_part, visible_part = body.rsplit("</think>", 1)
    return visible_part.strip(), thinking_part.strip()


def _parse_inline_tool_calls(
    text: str,
    tools: list[dict[str, Any]] | None,
) -> tuple[list[ToolCall], str]:
    """Extract inline `<tool_call>` blocks from visible assistant text when structured calls are absent."""
    if not text or ("<tool_call>" not in text and "<function=" not in text):
        return [], text

    tool_schemas = _tool_property_schemas(tools)
    calls: list[ToolCall] = []
    consumed_spans: list[tuple[int, int]] = []

    if "<tool_call>" in text:
        for block_match in _TOOL_CALL_BLOCK_RE.finditer(text):
            block_calls = _parse_inline_tool_call_block(block_match.group(1), tool_schemas)
            if block_calls:
                calls.extend(block_calls)
                consumed_spans.append((block_match.start(), block_match.end()))

    if not calls and tool_schemas and "<function=" in text:
        for fn_match in _XML_FUNCTION_RE.finditer(text):
            fn_name = fn_match.group(1).strip().strip("\"'")
            if fn_name not in tool_schemas:
                continue
            tc = _parse_xml_function_match(fn_match, tool_schemas)
            if tc is not None:
                calls.append(tc)
                consumed_spans.append((fn_match.start(), fn_match.end()))

    if not consumed_spans:
        return [], text

    remaining_parts: list[str] = []
    cursor = 0
    for start, end in consumed_spans:
        remaining_parts.append(text[cursor:start])
        cursor = end
    remaining_parts.append(text[cursor:])
    return calls, "".join(remaining_parts).strip()


def _recover_inline_thinking_and_tool_calls(
    text: str,
    reasoning: str,
    tool_calls: list[ToolCall],
    tools: list[dict[str, Any]] | None,
) -> tuple[str, str, list[ToolCall]]:
    """Recover inline thinking tags and `<tool_call>` blocks when a server omits structured fields."""
    visible_text, resolved_reasoning = _split_inline_thinking(text, reasoning)
    if tool_calls:
        return visible_text, resolved_reasoning, tool_calls

    recovered_calls, cleaned_text = _parse_inline_tool_calls(visible_text, tools)
    if recovered_calls:
        logger.debug(
            "Recovered %d inline tool call(s) from assistant content fallback.",
            len(recovered_calls),
        )
        return cleaned_text, resolved_reasoning, recovered_calls
    return visible_text, resolved_reasoning, tool_calls


def _safe_str(val: object) -> str:
    return val if isinstance(val, str) else ""


def _safe_int(val: object) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _to_plain_value(obj: object) -> Any:
    """Convert SDK Pydantic models / SimpleNamespace objects into JSON-serializable Python values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _to_plain_value(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_value(v) for v in obj]
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump(exclude_none=True)
            if isinstance(dumped, dict):
                return _to_plain_value(dumped)
        except Exception:
            pass
    if isinstance(obj, SimpleNamespace):
        return {
            k: _to_plain_value(v)
            for k, v in vars(obj).items()
            if not k.startswith("_") and v is not None
        }
    return str(obj)


def _close_stream(raw: object) -> None:
    close_fn = getattr(raw, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _check_abort(
    deadline_mono: float | None,
    stop_event: threading.Event | None,
) -> None:
    if stop_event is not None and stop_event.is_set():
        raise RunCancelledError("LLM request cancelled by stop_event")
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise DeadlineExceededError("Level deadline exceeded")


def _apply_deadline_timeout(
    kwargs: dict[str, Any],
    deadline_mono: float | None,
    stop_event: threading.Event | None,
) -> None:
    _check_abort(deadline_mono, stop_event)
    if deadline_mono is not None:
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0:
            raise DeadlineExceededError("Level deadline exceeded")
        kwargs["timeout"] = max(1.0, remaining)


def _abort_sdk_http_connections(sdk_client: object) -> None:
    """Shutdown active underlying sockets on an OpenAI/Anthropic SDK client to unblock reads."""
    http_client = getattr(sdk_client, "_client", None)
    if http_client is None:
        return
    transports: list[object] = []
    main_transport = getattr(http_client, "_transport", None)
    if main_transport is not None:
        transports.append(main_transport)
    mounts = getattr(http_client, "_mounts", None)
    if isinstance(mounts, dict):
        transports.extend(mounts.values())
    for tr in transports:
        pool = getattr(tr, "_pool", None)
        if pool is None:
            continue
        raw_conns = getattr(pool, "_connections", None)
        if not raw_conns:
            raw_conns = getattr(pool, "connections", None)
        if not isinstance(raw_conns, (list, tuple, set)):
            continue
        for conn in list(raw_conns):
            for obj in (getattr(conn, "_connection", None), conn):
                if obj is None:
                    continue
                ns = getattr(obj, "_network_stream", None)
                sock = getattr(ns, "_sock", None) if ns is not None else None
                if isinstance(sock, socket.socket):
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass


@contextmanager
def _watch_stop_event(
    sdk_client: object,
    stop_event: threading.Event | None,
) -> Iterator[None]:
    """Abort blocking SDK HTTP reads promptly when ``stop_event`` fires."""
    if stop_event is None:
        yield
        return
    http_client = getattr(sdk_client, "_client", None)
    if getattr(getattr(http_client, "_transport", None), "_pool", None) is None:
        yield
        return
    done_event = threading.Event()

    def _watcher() -> None:
        while not done_event.is_set():
            if stop_event.wait(0.05):
                if not done_event.is_set():
                    _abort_sdk_http_connections(sdk_client)
                    close_fn = getattr(http_client, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
                    while not done_event.wait(0.05):
                        _abort_sdk_http_connections(sdk_client)
                return

    threading.Thread(target=_watcher, name="pgb-http-abort", daemon=True).start()
    try:
        yield
    finally:
        done_event.set()


def _collect_error_strings(
    obj: object,
    texts: list[str],
    codes: set[str],
    *,
    include_type: bool = True,
    depth: int = 0,
) -> None:
    if obj is None or depth > 4:
        return
    if isinstance(obj, str):
        texts.append(obj.lower())
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_error_strings(item, texts, codes, include_type=include_type, depth=depth + 1)
        return
    keys = ("code", "type", "message", "param", "error") if include_type else ("code", "message", "param", "error")
    if isinstance(obj, dict):
        code_val = obj.get("code")
        if isinstance(code_val, str) and code_val:
            codes.add(code_val.lower())
        for key in keys:
            if key in obj:
                _collect_error_strings(obj[key], texts, codes, include_type=include_type, depth=depth + 1)
        return
    for attr in keys:
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val:
            if attr == "code":
                codes.add(val.lower())
            texts.append(val.lower())
        elif isinstance(val, (dict, list, tuple, SimpleNamespace)):
            _collect_error_strings(val, texts, codes, include_type=include_type, depth=depth + 1)


def _collect_error_messages_raw(obj: object, messages: list[str], depth: int = 0) -> None:
    if obj is None or depth > 4:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_error_messages_raw(item, messages, depth + 1)
        return
    if isinstance(obj, dict):
        msg = obj.get("message")
        if isinstance(msg, str) and msg.strip():
            cleaned = msg.strip()
            status = obj.get("status")
            if isinstance(status, str) and status.strip() and status.strip() not in cleaned:
                cleaned = f"{status.strip()}: {cleaned}"
            if cleaned not in messages:
                messages.append(cleaned)
        err = obj.get("error")
        if err is not None:
            _collect_error_messages_raw(err, messages, depth + 1)
        return


def format_api_error(exc: BaseException) -> str:
    """Return a concise error description including message details from list/dict SDK bodies."""
    base = str(exc).strip() or type(exc).__name__
    details: list[str] = []
    _collect_error_messages_raw(getattr(exc, "body", None), details)
    missing = [d for d in details if d not in base]
    if not missing:
        return base
    combined = f"{base} - {'; '.join(missing)}"
    if len(combined) > _MAX_FORMATTED_ERROR_LEN:
        return combined[: _MAX_FORMATTED_ERROR_LEN - 3] + "..."
    return combined


def _classify_context_error(exc: BaseException) -> bool:
    """Return True when an exception indicates context/prompt token length overflow."""
    if getattr(exc, "status_code", None) == 429:
        return False
    for mod in (anthropic, openai):
        if mod is not None:
            rate_limit_cls = getattr(mod, "RateLimitError", None)
            if isinstance(rate_limit_cls, type) and isinstance(exc, rate_limit_cls):
                return False

    texts: list[str] = [str(exc).lower()]
    codes: set[str] = set()
    _collect_error_strings(exc, texts, codes)
    _collect_error_strings(getattr(exc, "body", None), texts, codes)

    if codes & _CONTEXT_ERROR_CODES:
        return True

    if codes & _RATE_LIMIT_CODES:
        return False

    combined = " ".join(texts)
    if any(phrase in combined for phrase in _RATE_LIMIT_PHRASES):
        return False

    if any(phrase in combined for phrase in _CONTEXT_ERROR_PHRASES):
        return True

    if getattr(exc, "status_code", None) == 413:
        return True
    for mod in (anthropic,):
        if mod is not None:
            too_large = tuple(
                cls
                for cls in (
                    getattr(mod, "RequestTooLargeError", None),
                    getattr(mod, "ContentTooLargeError", None),
                )
                if isinstance(cls, type)
            )
            if too_large and isinstance(exc, too_large):
                return True
    return False


def _raise_stream_error(err_msg: str, err_code: str = "", err_obj: object = None) -> NoReturn:
    err_exc = RuntimeError(err_msg)
    if err_code:
        err_exc.code = err_code  # type: ignore[attr-defined]
    if err_obj is not None:
        err_exc.body = err_obj  # type: ignore[attr-defined]
    if _classify_context_error(err_exc):
        raise ContextLengthError(err_msg)
    raise err_exc


def _collect_anthropic_error_text(exc: BaseException) -> str:
    body_texts: list[str] = []
    codes: set[str] = set()
    _collect_error_strings(getattr(exc, "body", None), body_texts, codes, include_type=False)
    if body_texts:
        return " ".join(body_texts)
    exc_texts: list[str] = []
    _collect_error_strings(exc, exc_texts, codes, include_type=False)
    return " ".join([str(exc).lower(), *exc_texts]).replace("invalid_request_error", "")


def _is_unsupported_thinking_or_beta_error(exc: BaseException) -> bool:
    """Return True only when an Anthropic 400 explicitly rejects thinking, effort, or betas parameters."""
    combined = _collect_anthropic_error_text(exc)
    has_term = any(term in combined for term in _UNSUPPORTED_THINKING_TERMS)
    has_reason = any(reason in combined for reason in _UNSUPPORTED_REASON_TERMS)
    return has_term and has_reason


def _active_effort(thinking: str | None) -> str | None:
    """Return active effort level (e.g. 'low'..'max') or None when thinking is disabled."""
    norm = (thinking or "none").strip().lower()
    return None if norm == "none" else norm


def _is_unsupported_openai_reasoning_error(exc: BaseException) -> bool:
    """Return True when an OpenAI-compatible 400 explicitly rejects reasoning/thinking effort."""
    combined = _collect_anthropic_error_text(exc)
    return (
        any(term in combined for term in _UNSUPPORTED_OPENAI_REASONING_TERMS)
        and any(reason in combined for reason in _UNSUPPORTED_REASON_TERMS)
    )


def _next_openai_reasoning_effort(
    current: str,
    exc: BaseException,
    tried: set[str],
) -> str | None:
    """Choose the next lower/compatible OpenAI reasoning effort, or None to omit the field."""
    combined = _collect_anthropic_error_text(exc)
    if any(term in combined for term in _OPENAI_PARAM_REJECTED_TERMS):
        return None
    candidates = [c for c in _OPENAI_EFFORT_FALLBACKS.get(current, ()) if c not in tried]
    if not candidates:
        return None
    match = _VALID_EFFORT_LIST_RE.search(combined)
    if match is not None:
        valid = set(_EFFORT_TOKEN_RE.findall(match.group(1)))
        if valid:
            candidates = [c for c in candidates if c in valid]
            if not candidates:
                return None
    return candidates[0]


def _extract_extra_content(obj: object) -> dict[str, Any] | None:
    """Extract provider-specific ``extra_content`` (e.g. Gemini thought_signature) from SDK items."""
    ec = getattr(obj, "extra_content", None)
    if ec is None:
        model_extra = getattr(obj, "model_extra", None)
        if isinstance(model_extra, dict):
            ec = model_extra.get("extra_content")
    if isinstance(ec, dict) and ec:
        return copy.deepcopy(ec)
    return None


def _is_google_thought_obj(obj: object) -> bool:
    """Return True when a Gemini delta/message carries ``extra_content.google.thought == True``."""
    ec = _extract_extra_content(obj)
    if not isinstance(ec, dict):
        return False
    google_meta = ec.get("google")
    return isinstance(google_meta, dict) and google_meta.get("thought") is True


def _split_google_thought_content(
    text: str,
    *,
    has_thought_flag: bool,
    is_google_endpoint: bool,
) -> tuple[str, str]:
    """Split Gemini non-streaming ``<thought>...</thought>`` prefix into ``(visible_text, reasoning)``."""
    if not text:
        return text, ""
    if not has_thought_flag and not (is_google_endpoint and text.lstrip().startswith("<thought>")):
        return text, ""
    thoughts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        chunk = match.group(1).strip()
        if chunk:
            thoughts.append(chunk)
        return ""

    cleaned = _GOOGLE_THOUGHT_BLOCK_RE.sub(_collect, text)
    if thoughts:
        return cleaned.lstrip("\r\n"), "\n\n".join(thoughts)
    if has_thought_flag:
        stripped = text
        if stripped.startswith("<thought>"):
            stripped = stripped[len("<thought>") :]
        if "</thought>" in stripped:
            before, after = stripped.split("</thought>", 1)
            return after.lstrip("\r\n"), before.strip()
        return "", stripped.strip()
    return text, ""


def _merge_extra_content(
    existing: dict[str, Any] | None,
    incoming: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Recursively merge streaming ``extra_content`` dicts without dropping sibling keys."""
    if incoming is None:
        return existing
    if existing is None:
        return copy.deepcopy(incoming)
    merged = copy.deepcopy(existing)
    for key, val in incoming.items():
        cur = merged.get(key)
        if isinstance(cur, dict) and isinstance(val, dict):
            merged[key] = _merge_extra_content(cur, val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _extract_openai_chat_usage(usage: object) -> tuple[int, int, int | None, int | None]:
    """Return ``(input_tokens, output_tokens, cache_read_or_none, cache_write_or_none)``.

    Gemini's OpenAI-compatible endpoint reports hidden thinking tokens inside ``total_tokens``
    while omitting them from ``completion_tokens``; reconcile via ``total_tokens - prompt_tokens``
    whenever ``total_tokens`` exceeds ``prompt_tokens + completion_tokens``.
    OpenRouter reports cache writes via ``prompt_tokens_details.cache_write_tokens``.
    """
    if usage is None:
        return 0, 0, None, None
    raw_in = _safe_int(getattr(usage, "prompt_tokens", None))
    input_tokens = raw_in or 0
    output_tokens = _safe_int(getattr(usage, "completion_tokens", None)) or 0
    total_tokens = _safe_int(getattr(usage, "total_tokens", None))
    if raw_in is not None and total_tokens is not None and total_tokens > input_tokens + output_tokens:
        output_tokens = total_tokens - input_tokens
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    cache_read = (
        (_extract_usage_detail_int(prompt_details, "cached_tokens") or 0)
        if prompt_details is not None
        else None
    )
    cache_write = (
        _extract_usage_detail_int(prompt_details, "cache_write_tokens")
        if prompt_details is not None
        else None
    )
    return input_tokens, output_tokens, cache_read, cache_write


_THINKING_DISPLAY_WORD_RE = re.compile(r"\bdisplay\b")


def _is_unsupported_cache_control_error(exc: BaseException) -> bool:
    """Return True when an Anthropic 400 explicitly rejects top-level ``cache_control``."""
    combined = _collect_anthropic_error_text(exc)
    return "cache_control" in combined and any(
        reason in combined for reason in _UNSUPPORTED_REASON_TERMS
    )


def _is_unsupported_thinking_display_error(exc: BaseException) -> bool:
    """Return True when an Anthropic 400 rejects ``thinking.display`` specifically."""
    combined = _collect_anthropic_error_text(exc)
    return bool(_THINKING_DISPLAY_WORD_RE.search(combined)) and any(
        reason in combined for reason in _UNSUPPORTED_REASON_TERMS
    )


def _is_unsupported_effort_only_error(exc: BaseException) -> bool:
    """Return True when an Anthropic 400 rejects output_config/effort without rejecting thinking/betas."""
    combined = _collect_anthropic_error_text(exc)
    return (
        any(term in combined for term in _UNSUPPORTED_EFFORT_ONLY_TERMS)
        and not any(term in combined for term in _UNSUPPORTED_CORE_THINKING_TERMS)
        and any(reason in combined for reason in _UNSUPPORTED_REASON_TERMS)
    )


def _handle_api_exception(
    exc: BaseException,
    deadline_mono: float | None,
    stop_event: threading.Event | None,
) -> NoReturn:
    if isinstance(exc, (DeadlineExceededError, RunCancelledError, ContextLengthError)):
        raise exc
    _check_abort(deadline_mono, stop_event)
    if _classify_context_error(exc):
        raise ContextLengthError(str(exc)) from exc
    raise exc


def _to_anthropic_tools(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"name": t["name"], "description": t.get("description", ""), "input_schema": t["parameters"]}
        for t in tools
    ]


def _to_openai_tools(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t["parameters"],
            },
        }
        for t in tools
    ]


def _to_openai_response_tools(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flat tool format required by the OpenAI Responses API."""
    return [
        {
            "type": "function",
            "name": t["name"],
            "description": t.get("description", ""),
            "parameters": t["parameters"],
        }
        for t in tools
    ]


def _extract_anthropic_system(messages: list[dict[str, Any]]) -> str:
    system_parts: list[str] = []
    for m in messages:
        if m.get("role") == "system":
            content = m.get("content")
            if isinstance(content, str) and content:
                system_parts.append(content)
    return "\n\n".join(system_parts)


def _response_reasoning_text(item: dict[str, Any]) -> str:
    parts: list[str] = []
    for s in item.get("summary") or []:
        if isinstance(s, dict):
            txt = _safe_str(s.get("text"))
            if txt:
                parts.append(txt)
    for c in item.get("content") or []:
        if isinstance(c, dict):
            txt = _safe_str(c.get("text"))
            if txt:
                parts.append(txt)
    return "".join(parts)


def _response_message_text(item: dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for c in content:
            if isinstance(c, dict) and c.get("type") in ("output_text", "text", "input_text"):
                txt = _safe_str(c.get("text"))
                if txt:
                    parts.append(txt)
        return "".join(parts)
    return ""


def _convert_messages_to_anthropic(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert conversation messages to Anthropic Messages API format.

    Drops ``system`` messages (handled separately by ``_extract_anthropic_system``)
    and strips prior ``thinking`` / ``redacted_thinking`` blocks so reasoning is
    not re-sent in subsequent multi-turn requests (local audit logs keep raw blocks).
    """
    converted: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "system":
            continue

        # Already an OpenAI Responses tool output item
        if m.get("type") == "function_call_output":
            converted.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.get("call_id", ""),
                            "content": m.get("output", ""),
                        }
                    ],
                }
            )
            continue

        role = m.get("role", "user")

        # OpenAI Chat tool role message
        if role == "tool":
            converted.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m.get("tool_call_id", ""),
                            "content": m.get("content", ""),
                        }
                    ],
                }
            )
            continue

        # OpenAI Responses raw_assistant_message
        if role == "assistant" and isinstance(m.get("output"), list):
            blocks: list[dict[str, Any]] = []
            for item in m["output"]:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "message" or item.get("role") == "assistant":
                    txt = _response_message_text(item)
                    if txt:
                        blocks.append({"type": "text", "text": txt})
                elif itype == "function_call":
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": item.get("call_id") or item.get("id", ""),
                            "name": item.get("name", ""),
                            "input": _parse_tool_arguments(item.get("arguments")),
                        }
                    )
            if not blocks and isinstance(m.get("content"), str) and m["content"]:
                blocks.append({"type": "text", "text": m["content"]})
            converted.append({"role": "assistant", "content": blocks})
            continue

        # OpenAI Chat raw_assistant_message
        if role == "assistant" and ("tool_calls" in m or "reasoning_content" in m):
            blocks = []
            content_val = m.get("content")
            if isinstance(content_val, str) and content_val:
                blocks.append({"type": "text", "text": content_val})
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id", ""),
                        "name": fn.get("name", ""),
                        "input": _parse_tool_arguments(fn.get("arguments")),
                    }
                )
            converted.append({"role": "assistant", "content": blocks if blocks else (content_val or "")})
            continue

        content = m.get("content")
        if isinstance(content, list):
            if role == "assistant":
                filtered = []
                for b in content:
                    if isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"):
                        continue
                    copied = copy.deepcopy(b)
                    if isinstance(copied, dict) and copied.get("type") == "tool_use":
                        copied.pop("extra_content", None)
                    filtered.append(copied)
                if not filtered:
                    filtered = [{"type": "text", "text": "(no tool call)"}]
                converted.append({"role": role, "content": filtered})
            else:
                converted.append({"role": role, "content": copy.deepcopy(content)})
        elif isinstance(content, str):
            converted.append({"role": role, "content": content})
        elif content is None:
            converted.append({"role": role, "content": ""})
        else:
            converted.append({"role": role, "content": str(content)})

    return converted


def _convert_messages_to_openai_chat(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Anthropic-style or native raw messages to OpenAI chat completions format."""
    converted: list[dict[str, Any]] = []
    for m in messages:
        # OpenAI Responses function_call_output -> OpenAI Chat tool role message
        if m.get("type") == "function_call_output":
            out_val = m.get("output", "")
            if not isinstance(out_val, str):
                out_val = "" if out_val is None else json.dumps(out_val, ensure_ascii=False)
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": m.get("call_id", ""),
                    "content": out_val,
                }
            )
            continue

        role = m.get("role", "user")

        # Native OpenAI Chat tool role message — preserve tool_call_id and optional name.
        if role == "tool":
            tr_content = m.get("content", "")
            if not isinstance(tr_content, str):
                tr_content = "" if tr_content is None else json.dumps(tr_content, ensure_ascii=False)
            tool_msg: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": m.get("tool_call_id", ""),
                "content": tr_content,
            }
            if "name" in m:
                tool_msg["name"] = m["name"]
            converted.append(tool_msg)
            continue

        # OpenAI Responses raw_assistant_message -> OpenAI Chat assistant message (strip reasoning)
        if role == "assistant" and isinstance(m.get("output"), list):
            text_parts: list[str] = []
            tool_calls_out: list[dict[str, Any]] = []
            for item in m["output"]:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "reasoning":
                    continue
                elif itype == "message" or item.get("role") == "assistant":
                    t_txt = _response_message_text(item)
                    if t_txt:
                        text_parts.append(t_txt)
                elif itype == "function_call":
                    args = item.get("arguments")
                    args_str = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
                    tool_calls_out.append(
                        {
                            "id": item.get("call_id") or item.get("id", ""),
                            "type": "function",
                            "function": {"name": item.get("name", ""), "arguments": args_str},
                        }
                    )
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(text_parts) or None,
            }
            if tool_calls_out:
                msg["tool_calls"] = tool_calls_out
            converted.append(msg)
            continue

        # Already in OpenAI Chat format — strip reasoning_content so prior thoughts are not re-sent.
        if "tool_calls" in m or (role == "assistant" and "reasoning_content" in m):
            msg = {"role": role, "content": m.get("content")}
            if "tool_calls" in m:
                msg["tool_calls"] = copy.deepcopy(m["tool_calls"])
            if "name" in m:
                msg["name"] = m["name"]
            converted.append(msg)
            continue

        content = m.get("content")
        if isinstance(content, str) or content is None:
            converted.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            converted.append({"role": role, "content": str(content)})
            continue

        if role == "user":
            tool_results = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
            if tool_results:
                for tr in tool_results:
                    tr_content = tr.get("content", "")
                    if not isinstance(tr_content, str):
                        tr_content = json.dumps(tr_content, ensure_ascii=False)
                    converted.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr["tool_use_id"],
                            "content": tr_content,
                        }
                    )
                text_parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                if text_parts:
                    converted.append({"role": "user", "content": "".join(text_parts)})
            else:
                text = "".join(
                    b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                )
                converted.append({"role": "user", "content": text})
        elif role == "assistant":
            tool_uses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
            text_parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            msg = {
                "role": "assistant",
                "content": "".join(text_parts) or None,
            }
            if tool_uses:
                tcs_out: list[dict[str, Any]] = []
                for tu in tool_uses:
                    tc_item: dict[str, Any] = {
                        "id": tu["id"],
                        "type": "function",
                        "function": {
                            "name": tu["name"],
                            "arguments": json.dumps(tu["input"], ensure_ascii=False),
                        },
                    }
                    extra = tu.get("extra_content")
                    if isinstance(extra, dict) and extra:
                        tc_item["extra_content"] = copy.deepcopy(extra)
                    tcs_out.append(tc_item)
                msg["tool_calls"] = tcs_out
            converted.append(msg)
        else:
            converted.append({"role": role, "content": str(content) if content else ""})

    return converted


def _convert_messages_to_openai_response(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Anthropic-style or native raw messages to OpenAI Responses API format."""
    converted: list[dict[str, Any]] = []
    for m in messages:
        if m.get("type") == "reasoning":
            continue
        if m.get("type") in ("function_call", "function_call_output"):
            converted.append(copy.deepcopy(m))
            continue

        role = m.get("role", "user")

        if role == "tool":
            tr_content = m.get("content", "")
            if not isinstance(tr_content, str):
                tr_content = json.dumps(tr_content, ensure_ascii=False)
            converted.append(
                {
                    "type": "function_call_output",
                    "call_id": m.get("tool_call_id", ""),
                    "output": tr_content,
                }
            )
            continue

        # Native OpenAI Responses raw_assistant_message — replay non-reasoning output items in order.
        if role == "assistant" and isinstance(m.get("output"), list):
            for item in m["output"]:
                if isinstance(item, dict) and item.get("type") != "reasoning":
                    converted.append(copy.deepcopy(item))
            continue

        # OpenAI Chat format assistant message -> translate to Responses items
        if role == "assistant" and "tool_calls" in m:
            content_val = m.get("content")
            if isinstance(content_val, str) and content_val:
                converted.append({"role": "assistant", "content": content_val})
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                args = fn.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                converted.append(
                    {
                        "type": "function_call",
                        "call_id": tc.get("id", ""),
                        "name": fn.get("name", ""),
                        "arguments": args,
                    }
                )
            continue

        content = m.get("content")
        if isinstance(content, str) or content is None:
            converted.append({"role": role, "content": content or ""})
            continue

        if not isinstance(content, list):
            converted.append({"role": role, "content": str(content)})
            continue

        if role == "user":
            tool_results = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
            if tool_results:
                for tr in tool_results:
                    tr_content = tr.get("content", "")
                    if not isinstance(tr_content, str):
                        tr_content = json.dumps(tr_content, ensure_ascii=False)
                    converted.append(
                        {
                            "type": "function_call_output",
                            "call_id": tr["tool_use_id"],
                            "output": tr_content,
                        }
                    )
                text_parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
                if text_parts:
                    converted.append({"role": "user", "content": "".join(text_parts)})
            else:
                text = "".join(
                    b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
                )
                converted.append({"role": "user", "content": text})
        elif role == "assistant":
            text_parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            tool_uses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
            if text_parts:
                converted.append({"role": "assistant", "content": "".join(text_parts)})
            for tu in tool_uses:
                converted.append(
                    {
                        "type": "function_call",
                        "call_id": tu["id"],
                        "name": tu["name"],
                        "arguments": json.dumps(tu["input"], ensure_ascii=False),
                    }
                )
        else:
            converted.append({"role": role, "content": str(content) if content else ""})

    return converted


def _extract_anthropic_usage(
    usage: object,
    raw_input: int,
    cache_read: int,
    cache_creation: int,
    output_tokens: int,
) -> tuple[int, int, int, int, int]:
    """Update Anthropic usage fields preserving prior values when delta omits fields."""
    if usage is None:
        return raw_input + cache_read + cache_creation, raw_input, cache_read, cache_creation, output_tokens

    new_in = _safe_int(getattr(usage, "input_tokens", None))
    new_cr = _safe_int(getattr(usage, "cache_read_input_tokens", None))
    new_cc = _safe_int(getattr(usage, "cache_creation_input_tokens", None))
    if new_in is not None:
        raw_input = new_in
    if new_cr is not None or new_cc is not None:
        cache_read = new_cr if new_cr is not None else 0
        cache_creation = new_cc if new_cc is not None else 0
    new_out = _safe_int(getattr(usage, "output_tokens", None))
    if new_out is not None:
        output_tokens = new_out

    total_input = raw_input + cache_read + cache_creation
    return total_input, raw_input, cache_read, cache_creation, output_tokens


def _serialize_anthropic_block(block: object) -> dict[str, Any]:
    if isinstance(block, dict):
        return copy.deepcopy(block)
    btype = _safe_str(getattr(block, "type", None))
    if btype == "thinking":
        out: dict[str, Any] = {
            "type": "thinking",
            "thinking": _safe_str(getattr(block, "thinking", None)),
        }
        sig = _safe_str(getattr(block, "signature", None))
        if sig:
            out["signature"] = sig
        return out
    if btype == "redacted_thinking":
        return {
            "type": "redacted_thinking",
            "data": _safe_str(getattr(block, "data", None)),
        }
    if btype == "text":
        return {
            "type": "text",
            "text": _safe_str(getattr(block, "text", None)),
        }
    if btype == "tool_use":
        raw_in = getattr(block, "input", None)
        parsed_in = raw_in if isinstance(raw_in, dict) else _parse_tool_arguments(raw_in)
        return {
            "type": "tool_use",
            "id": _safe_str(getattr(block, "id", None)),
            "name": _safe_str(getattr(block, "name", None)),
            "input": copy.deepcopy(parsed_in),
        }
    plain = _to_plain_value(block)
    return plain if isinstance(plain, dict) else {"type": btype or "unknown"}


def _serialize_response_item(item: object) -> dict[str, Any]:
    """Serialize an OpenAI Responses output item into a clean replayable dict."""
    if isinstance(item, dict):
        return copy.deepcopy(item)
    plain = _to_plain_value(item)
    if isinstance(plain, dict):
        return plain
    return {}


def _build_openai_chat_raw_message(
    text: str,
    reasoning: str,
    tool_calls: list[ToolCall],
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": text or None,
    }
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        tcs_out: list[dict[str, Any]] = []
        for tc in tool_calls:
            tc_item: dict[str, Any] = {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.input, ensure_ascii=False),
                },
            }
            if isinstance(tc.extra_content, dict) and tc.extra_content:
                tc_item["extra_content"] = copy.deepcopy(tc.extra_content)
            tcs_out.append(tc_item)
        msg["tool_calls"] = tcs_out
    return msg


class LLMClient:
    """Multi-protocol LLM client supporting Anthropic, OpenAI Chat, and OpenAI Responses."""

    _resolved_openai_effort: tuple[str, str | None] | None = None
    _anthropic_cache_control_unsupported: bool = False
    _anthropic_thinking_display_unsupported: bool = False

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._resolved_openai_effort = None
        self._anthropic_cache_control_unsupported = False
        self._anthropic_thinking_display_unsupported = False
        if config.llm_type == "anthropic_message":
            if anthropic is None:
                raise ImportError("anthropic package is required for llm_type='anthropic_message'")
            self._client = anthropic.Anthropic(
                base_url=_anthropic_base_url(config.llm_base_url),
                api_key=config.llm_auth_token,
            )
        else:
            if openai is None:
                raise ImportError(f"openai package is required for llm_type={config.llm_type!r}")
            self._client = openai.OpenAI(
                base_url=_openai_base_url(config.llm_base_url),
                api_key=config.llm_auth_token,
            )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        on_token: Callable[[str], None] | None = None,
        on_token_counts: Callable[[int, int], None] | None = None,
        deadline_mono: float | None = None,
        stop_event: threading.Event | None = None,
        session_id: str | None = None,
    ) -> ChatResponse:
        """Send a multi-turn conversation + tool schemas and return normalized ChatResponse."""
        _check_abort(deadline_mono, stop_event)
        base_max = self.config.max_output_tokens or _default_max_tokens(self.config.llm_model)
        effective = min(base_max, max_tokens) if max_tokens is not None else base_max
        with _watch_stop_event(self._client, stop_event):
            if self.config.llm_type == "anthropic_message":
                return self._chat_anthropic(
                    messages,
                    tools,
                    effective,
                    on_token=on_token,
                    on_token_counts=on_token_counts,
                    deadline_mono=deadline_mono,
                    stop_event=stop_event,
                    session_id=session_id,
                )
            if self.config.llm_type == "openai_completion":
                return self._chat_openai_completion(
                    messages,
                    tools,
                    effective,
                    on_token=on_token,
                    on_token_counts=on_token_counts,
                    deadline_mono=deadline_mono,
                    stop_event=stop_event,
                    session_id=session_id,
                )
            if self.config.llm_type == "openai_response":
                return self._chat_openai_response(
                    messages,
                    tools,
                    effective,
                    on_token=on_token,
                    on_token_counts=on_token_counts,
                    deadline_mono=deadline_mono,
                    stop_event=stop_event,
                    session_id=session_id,
                )
        raise ValueError(f"Unknown llm_type: {self.config.llm_type}")

    # ------------------------------------------------------------------
    # Anthropic branch
    # ------------------------------------------------------------------

    def _chat_anthropic(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None,
        max_tokens: int,
        on_token: Callable[[str], None] | None = None,
        on_token_counts: Callable[[int, int], None] | None = None,
        deadline_mono: float | None = None,
        stop_event: threading.Event | None = None,
        session_id: str | None = None,
    ) -> ChatResponse:
        system = _extract_anthropic_system(messages)
        kwargs: dict[str, Any] = dict(
            model=self.config.llm_model,
            messages=_convert_messages_to_anthropic(messages),
            max_tokens=max_tokens,
        )
        if tools:
            kwargs["tools"] = _to_anthropic_tools(tools)
        if system:
            kwargs["system"] = system

        is_openrouter = _is_openrouter_endpoint(self.config.llm_base_url)
        if (
            not self._anthropic_cache_control_unsupported
            and _is_anthropic_claude_model(self.config.llm_model)
        ):
            kwargs["cache_control"] = {"type": "ephemeral"}
        if is_openrouter:
            sid = _normalize_session_id(session_id)
            if sid is not None:
                kwargs["extra_body"] = {"session_id": sid}

        effort = _active_effort(self.config.thinking)
        if effort is not None:
            thinking_cfg: dict[str, Any] = {"type": "adaptive"}
            if not self._anthropic_thinking_display_unsupported:
                thinking_cfg["display"] = "summarized"
            kwargs["thinking"] = thinking_cfg
            kwargs["output_config"] = {"effort": effort}
            kwargs["betas"] = ["interleaved-thinking-2025-05-14"]
        else:
            kwargs["thinking"] = {"type": "disabled"}

        effective_on_token = on_token if on_token is not None else (lambda _: None)
        return self._stream_anthropic(
            kwargs,
            effective_on_token,
            on_token_counts=on_token_counts,
            deadline_mono=deadline_mono,
            stop_event=stop_event,
        )

    def _open_anthropic_stream(
        self,
        kwargs: dict[str, Any],
        deadline_mono: float | None,
        stop_event: threading.Event | None,
    ) -> Any:
        use_beta = "betas" in kwargs
        has_thinking_param = use_beta or ("thinking" in kwargs) or ("output_config" in kwargs)
        bad_req_err = getattr(anthropic, "BadRequestError", None) if anthropic is not None else None
        _apply_deadline_timeout(kwargs, deadline_mono, stop_event)
        try:
            if use_beta:
                return self._client.beta.messages.create(**kwargs, stream=True)
            return self._client.messages.create(**kwargs, stream=True)
        except Exception as exc:
            if isinstance(exc, (DeadlineExceededError, RunCancelledError, ContextLengthError)):
                raise
            _check_abort(deadline_mono, stop_event)
            if _classify_context_error(exc):
                raise ContextLengthError(str(exc)) from exc
            is_bad_req = bad_req_err is not None and isinstance(exc, bad_req_err)
            if is_bad_req and "cache_control" in kwargs and _is_unsupported_cache_control_error(exc):
                logger.warning(
                    "cache_control not supported for %s at %s, retrying without cache_control: %s",
                    self.config.llm_model,
                    self.config.llm_base_url,
                    exc,
                )
                self._anthropic_cache_control_unsupported = True
                kwargs.pop("cache_control", None)
                return self._open_anthropic_stream(kwargs, deadline_mono, stop_event)
            thinking_cfg = kwargs.get("thinking")
            if (
                is_bad_req
                and isinstance(thinking_cfg, dict)
                and "display" in thinking_cfg
                and _is_unsupported_thinking_display_error(exc)
            ):
                logger.warning(
                    "thinking.display not supported for %s, retrying without display: %s",
                    self.config.llm_model,
                    exc,
                )
                self._anthropic_thinking_display_unsupported = True
                kwargs["thinking"] = {k: v for k, v in thinking_cfg.items() if k != "display"}
                return self._open_anthropic_stream(kwargs, deadline_mono, stop_event)
            if has_thinking_param and is_bad_req and _is_unsupported_thinking_or_beta_error(exc):
                if "output_config" in kwargs and _is_unsupported_effort_only_error(exc):
                    logger.warning(
                        "output_config.effort not supported for %s, retrying without effort: %s",
                        self.config.llm_model,
                        exc,
                    )
                    kwargs.pop("output_config", None)
                    return self._open_anthropic_stream(kwargs, deadline_mono, stop_event)
                logger.warning("Thinking not supported for %s, retrying without: %s", self.config.llm_model, exc)
                kwargs.pop("thinking", None)
                kwargs.pop("betas", None)
                kwargs.pop("output_config", None)
                _apply_deadline_timeout(kwargs, deadline_mono, stop_event)
                try:
                    return self._client.messages.create(**kwargs, stream=True)
                except Exception as retry_exc:
                    _handle_api_exception(retry_exc, deadline_mono, stop_event)
            raise

    def _parse_anthropic_message(
        self,
        message: object,
        on_token: Callable[[str], None] | None = None,
        on_token_counts: Callable[[int, int], None] | None = None,
    ) -> ChatResponse:
        usage = getattr(message, "usage", None)
        input_tokens, _, cache_read, cache_creation, output_tokens = _extract_anthropic_usage(
            usage, 0, 0, 0, 0
        )
        if on_token_counts and usage is not None:
            on_token_counts(input_tokens, output_tokens)

        raw_blocks: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []
        text_parts: list[str] = []
        reasoning_parts: list[str] = []

        for block in getattr(message, "content", None) or []:
            serialized = _serialize_anthropic_block(block)
            raw_blocks.append(serialized)
            btype = serialized.get("type")
            if btype == "thinking":
                tok = _safe_str(serialized.get("thinking"))
                if tok:
                    reasoning_parts.append(tok)
                    if on_token is not None:
                        on_token(tok)
            elif btype == "text":
                tok = _safe_str(serialized.get("text"))
                if tok:
                    text_parts.append(tok)
                    if on_token is not None:
                        on_token(tok)
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=_safe_str(serialized.get("id")),
                        name=_safe_str(serialized.get("name")),
                        input=serialized["input"] if isinstance(serialized.get("input"), dict) else {},
                    )
                )

        stop_reason = _safe_str(getattr(message, "stop_reason", None)) or "end_turn"
        return ChatResponse(
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            text="".join(text_parts),
            reasoning_excerpt="".join(reasoning_parts)[:_MAX_REASONING_EXCERPT],
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
            raw_assistant_message={"role": "assistant", "content": raw_blocks},
        )

    def _stream_anthropic(
        self,
        kwargs: dict[str, Any],
        on_token: Callable[[str], None],
        on_token_counts: Callable[[int, int], None] | None = None,
        deadline_mono: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> ChatResponse:
        raw = self._open_anthropic_stream(kwargs, deadline_mono, stop_event)
        if not hasattr(raw, "__iter__"):
            return self._parse_anthropic_message(
                raw, on_token=on_token, on_token_counts=on_token_counts
            )

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        blocks: dict[int, dict[str, Any]] = {}
        tool_json_parts: dict[int, str] = {}
        stop_reason = "end_turn"
        raw_input = 0
        cache_read = 0
        cache_creation = 0
        input_tokens = 0
        output_tokens = 0
        cur_idx: int | None = None

        try:
            for event in raw:
                _check_abort(deadline_mono, stop_event)
                etype = _safe_str(getattr(event, "type", None))
                if etype == "message_start":
                    usage = getattr(getattr(event, "message", None), "usage", None)
                    if usage is not None:
                        input_tokens, raw_input, cache_read, cache_creation, output_tokens = (
                            _extract_anthropic_usage(
                                usage, raw_input, cache_read, cache_creation, output_tokens
                            )
                        )
                        if on_token_counts:
                            on_token_counts(input_tokens, output_tokens)
                elif etype == "content_block_start":
                    ev_idx = _safe_int(getattr(event, "index", None))
                    idx = ev_idx if ev_idx is not None else (max(blocks, default=-1) + 1)
                    cur_idx = idx
                    block = getattr(event, "content_block", None)
                    if block is not None:
                        btype = _safe_str(getattr(block, "type", None))
                        if btype == "thinking":
                            init_think = _safe_str(getattr(block, "thinking", None))
                            init_sig = _safe_str(getattr(block, "signature", None))
                            blocks[idx] = {
                                "type": "thinking",
                                "thinking": init_think,
                                "signature": init_sig,
                            }
                            if init_think:
                                reasoning_parts.append(init_think)
                                on_token(init_think)
                        elif btype == "redacted_thinking":
                            blocks[idx] = {
                                "type": "redacted_thinking",
                                "data": _safe_str(getattr(block, "data", None)),
                            }
                        elif btype == "text":
                            init_text = _safe_str(getattr(block, "text", None))
                            blocks[idx] = {"type": "text", "text": init_text}
                            if init_text:
                                text_parts.append(init_text)
                                on_token(init_text)
                        elif btype == "tool_use":
                            init_input = getattr(block, "input", None)
                            blocks[idx] = {
                                "type": "tool_use",
                                "id": _safe_str(getattr(block, "id", None)),
                                "name": _safe_str(getattr(block, "name", None)),
                                "input": copy.deepcopy(init_input) if isinstance(init_input, dict) else {},
                            }
                            tool_json_parts[idx] = ""
                        else:
                            blocks[idx] = _serialize_anthropic_block(block)
                elif etype == "content_block_delta":
                    ev_idx = _safe_int(getattr(event, "index", None))
                    target_idx = ev_idx if ev_idx is not None else cur_idx
                    if target_idx is None:
                        target_idx = max(blocks, default=-1) + 1
                        cur_idx = target_idx
                    delta = getattr(event, "delta", None)
                    dtype = _safe_str(getattr(delta, "type", None)) if delta is not None else ""
                    if dtype == "text_delta":
                        tok = _safe_str(getattr(delta, "text", None))
                        if tok:
                            text_parts.append(tok)
                            on_token(tok)
                            blk = blocks.setdefault(target_idx, {"type": "text", "text": ""})
                            blk["text"] = _safe_str(blk.get("text")) + tok
                    elif dtype == "thinking_delta":
                        tok = _safe_str(getattr(delta, "thinking", None))
                        if tok:
                            reasoning_parts.append(tok)
                            on_token(tok)
                            blk = blocks.setdefault(
                                target_idx, {"type": "thinking", "thinking": "", "signature": ""}
                            )
                            blk["thinking"] = _safe_str(blk.get("thinking")) + tok
                    elif dtype == "signature_delta":
                        sig = _safe_str(getattr(delta, "signature", None))
                        if sig:
                            blk = blocks.setdefault(
                                target_idx, {"type": "thinking", "thinking": "", "signature": ""}
                            )
                            blk["signature"] = _safe_str(blk.get("signature")) + sig
                    elif dtype == "input_json_delta":
                        pj = _safe_str(getattr(delta, "partial_json", None))
                        if pj:
                            tool_json_parts[target_idx] = tool_json_parts.get(target_idx, "") + pj
                elif etype == "message_delta":
                    delta = getattr(event, "delta", None)
                    if delta is not None:
                        sr = _safe_str(getattr(delta, "stop_reason", None))
                        if sr:
                            stop_reason = sr
                    usage = getattr(event, "usage", None)
                    if usage is not None:
                        input_tokens, raw_input, cache_read, cache_creation, output_tokens = (
                            _extract_anthropic_usage(
                                usage, raw_input, cache_read, cache_creation, output_tokens
                            )
                        )
                        if on_token_counts:
                            on_token_counts(input_tokens, output_tokens)
                elif etype == "error":
                    err_obj = getattr(event, "error", None)
                    err_msg = _safe_str(getattr(err_obj, "message", None)) or "Anthropic stream error"
                    err_code = _safe_str(getattr(err_obj, "code", None)) or _safe_str(
                        getattr(err_obj, "type", None)
                    )
                    _raise_stream_error(err_msg, err_code, err_obj)
        except Exception as exc:
            _handle_api_exception(exc, deadline_mono, stop_event)
        finally:
            _close_stream(raw)

        raw_content: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []
        for idx in sorted(blocks):
            blk = blocks[idx]
            if blk.get("type") == "tool_use":
                raw_json = tool_json_parts.get(idx, "")
                if raw_json:
                    blk["input"] = _parse_tool_arguments(raw_json)
                tool_calls.append(
                    ToolCall(
                        id=_safe_str(blk.get("id")),
                        name=_safe_str(blk.get("name")),
                        input=blk["input"] if isinstance(blk.get("input"), dict) else {},
                    )
                )
            elif blk.get("type") == "thinking" and not blk.get("signature"):
                blk.pop("signature", None)
            raw_content.append(blk)

        return ChatResponse(
            tool_calls=tool_calls,
            stop_reason=stop_reason or "end_turn",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            text="".join(text_parts),
            reasoning_excerpt="".join(reasoning_parts)[:_MAX_REASONING_EXCERPT],
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
            raw_assistant_message={"role": "assistant", "content": raw_content},
        )

    # ------------------------------------------------------------------
    # OpenAI chat completions branch
    # ------------------------------------------------------------------

    def _uses_google_thinking_config(self) -> bool:
        """Return True when active thinking should use Google's ``thinking_config`` + ``include_thoughts``."""
        return (
            _is_google_gemini_endpoint(self.config.llm_base_url)
            and _active_effort(self.config.thinking) is not None
        )

    def _initial_openai_effort(self) -> tuple[str, str | None]:
        """Return ``(configured_effort, effort_to_send_or_none)`` reusing cached fallback."""
        effort = _active_effort(self.config.thinking)
        configured = effort if effort is not None else "none"
        cached = getattr(self, "_resolved_openai_effort", None)
        if cached is not None and cached[0] == configured:
            return configured, cached[1]
        if self._uses_google_thinking_config() and configured == "max":
            return configured, "xhigh"
        return configured, configured

    def _chat_openai_completion(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None,
        max_tokens: int | None,
        on_token: Callable[[str], None] | None = None,
        on_token_counts: Callable[[int, int], None] | None = None,
        deadline_mono: float | None = None,
        stop_event: threading.Event | None = None,
        session_id: str | None = None,
    ) -> ChatResponse:
        kwargs: dict[str, Any] = dict(
            model=self.config.llm_model,
            messages=_convert_messages_to_openai_chat(messages),
        )
        if tools:
            kwargs["tools"] = _to_openai_tools(tools)
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        configured_effort, initial_effort = self._initial_openai_effort()
        use_google_tc = self._uses_google_thinking_config()
        if initial_effort is not None:
            if use_google_tc:
                kwargs["extra_body"] = _google_thinking_config_extra_body(initial_effort)
            else:
                kwargs["reasoning_effort"] = initial_effort
        cache_key = _openai_prompt_cache_key(self.config, session_id)
        if cache_key is not None:
            kwargs["prompt_cache_key"] = cache_key
        extra_body = _openrouter_extra_body(self.config, session_id)
        if extra_body:
            kwargs["extra_body"] = extra_body

        if on_token is not None:
            return self._stream_openai_completion(
                kwargs,
                on_token,
                on_token_counts=on_token_counts,
                deadline_mono=deadline_mono,
                stop_event=stop_event,
                configured_effort=configured_effort,
            )

        bad_req_err = getattr(openai, "BadRequestError", None) if openai is not None else None
        tried_efforts: set[str] = set()
        while True:
            _apply_deadline_timeout(kwargs, deadline_mono, stop_event)
            try:
                response = self._client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                is_bad_req = bad_req_err is not None and isinstance(exc, bad_req_err)
                current_google_lvl = _get_google_thinking_level(kwargs)
                current_effort = current_google_lvl if current_google_lvl is not None else kwargs.get("reasoning_effort")
                if (
                    isinstance(current_effort, str)
                    and is_bad_req
                    and _is_unsupported_openai_reasoning_error(exc)
                ):
                    tried_efforts.add(current_effort)
                    next_effort = _next_openai_reasoning_effort(current_effort, exc, tried_efforts)
                    field_label = "thinking_level" if current_google_lvl is not None else "reasoning_effort"
                    if next_effort is not None:
                        logger.warning(
                            "%s=%r not supported for %s, retrying with %r: %s",
                            field_label,
                            current_effort,
                            self.config.llm_model,
                            next_effort,
                            format_api_error(exc),
                        )
                        if current_google_lvl is not None:
                            _set_or_clear_google_thinking_level(kwargs, next_effort)
                        else:
                            kwargs["reasoning_effort"] = next_effort
                    else:
                        logger.warning(
                            "%s=%r not supported for %s, retrying without: %s",
                            field_label,
                            current_effort,
                            self.config.llm_model,
                            format_api_error(exc),
                        )
                        if current_google_lvl is not None:
                            _set_or_clear_google_thinking_level(kwargs, None)
                        else:
                            kwargs.pop("reasoning_effort", None)
                    self._resolved_openai_effort = (configured_effort, next_effort)
                    continue
                _handle_api_exception(exc, deadline_mono, stop_event)

        choice = response.choices[0]
        finish_map = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens"}
        raw_finish = _safe_str(getattr(choice, "finish_reason", None))
        stop_reason = finish_map.get(raw_finish, raw_finish) or "end_turn"

        tool_calls: list[ToolCall] = []
        msg_obj = choice.message
        raw_tcs = getattr(msg_obj, "tool_calls", None)
        if raw_tcs:
            for tc in raw_tcs:
                tool_calls.append(
                    ToolCall(
                        id=_safe_str(getattr(tc, "id", None)),
                        name=_safe_str(getattr(tc.function, "name", None)),
                        input=_parse_tool_arguments(getattr(tc.function, "arguments", None)),
                        extra_content=_extract_extra_content(tc),
                    )
                )
        text = _safe_str(getattr(msg_obj, "content", None))
        reasoning = _safe_str(getattr(msg_obj, "reasoning_content", None)) or _safe_str(
            getattr(msg_obj, "reasoning", None)
        )
        if not reasoning and text:
            text, google_thought = _split_google_thought_content(
                text,
                has_thought_flag=_is_google_thought_obj(msg_obj),
                is_google_endpoint=_is_google_gemini_endpoint(self.config.llm_base_url),
            )
            if google_thought:
                reasoning = google_thought
        text, reasoning, tool_calls = _recover_inline_thinking_and_tool_calls(
            text,
            reasoning,
            tool_calls,
            tools,
        )
        if tool_calls and stop_reason == "end_turn":
            stop_reason = "tool_use"
        input_tokens, output_tokens, maybe_cache, maybe_cache_write = _extract_openai_chat_usage(
            getattr(response, "usage", None)
        )
        cache_read = maybe_cache or 0
        cache_creation = maybe_cache_write or 0

        return ChatResponse(
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            text=text,
            reasoning_excerpt=reasoning[:_MAX_REASONING_EXCERPT],
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
            raw_assistant_message=_build_openai_chat_raw_message(text, reasoning, tool_calls),
        )

    def _open_openai_completion_stream(
        self,
        kwargs: dict[str, Any],
        deadline_mono: float | None,
        stop_event: threading.Event | None,
        *,
        configured_effort: str | None = None,
    ) -> Any:
        bad_req_err = getattr(openai, "BadRequestError", None) if openai is not None else None
        tried_efforts: set[str] = set()
        use_stream_options = True
        while True:
            _apply_deadline_timeout(kwargs, deadline_mono, stop_event)
            try:
                if use_stream_options:
                    return self._client.chat.completions.create(
                        **kwargs,
                        stream=True,
                        stream_options={"include_usage": True},
                    )
                return self._client.chat.completions.create(**kwargs, stream=True)
            except Exception as exc:
                if isinstance(exc, (DeadlineExceededError, RunCancelledError, ContextLengthError)):
                    raise
                _check_abort(deadline_mono, stop_event)
                if _classify_context_error(exc):
                    raise ContextLengthError(str(exc)) from exc
                is_bad_req = bad_req_err is not None and isinstance(exc, bad_req_err)
                if is_bad_req:
                    current_google_lvl = _get_google_thinking_level(kwargs)
                    current_effort = (
                        current_google_lvl
                        if current_google_lvl is not None
                        else kwargs.get("reasoning_effort")
                    )
                    if isinstance(current_effort, str) and _is_unsupported_openai_reasoning_error(exc):
                        tried_efforts.add(current_effort)
                        next_effort = _next_openai_reasoning_effort(current_effort, exc, tried_efforts)
                        field_label = "thinking_level" if current_google_lvl is not None else "reasoning_effort"
                        if next_effort is not None:
                            logger.warning(
                                "%s=%r not supported for %s, retrying with %r: %s",
                                field_label,
                                current_effort,
                                self.config.llm_model,
                                next_effort,
                                format_api_error(exc),
                            )
                            if current_google_lvl is not None:
                                _set_or_clear_google_thinking_level(kwargs, next_effort)
                            else:
                                kwargs["reasoning_effort"] = next_effort
                        else:
                            logger.warning(
                                "%s=%r not supported for %s, retrying without: %s",
                                field_label,
                                current_effort,
                                self.config.llm_model,
                                format_api_error(exc),
                            )
                            if current_google_lvl is not None:
                                _set_or_clear_google_thinking_level(kwargs, None)
                            else:
                                kwargs.pop("reasoning_effort", None)
                        if configured_effort is not None:
                            self._resolved_openai_effort = (configured_effort, next_effort)
                        continue
                    if use_stream_options:
                        logger.debug(
                            "stream_options unsupported by endpoint, retrying without: %s",
                            format_api_error(exc),
                        )
                        use_stream_options = False
                        continue
                _handle_api_exception(exc, deadline_mono, stop_event)

    def _stream_openai_completion(
        self,
        kwargs: dict[str, Any],
        on_token: Callable[[str], None],
        on_token_counts: Callable[[int, int], None] | None = None,
        deadline_mono: float | None = None,
        stop_event: threading.Event | None = None,
        *,
        configured_effort: str | None = None,
    ) -> ChatResponse:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        in_google_thought = False
        saw_google_thought = False
        raw_tcs: dict[int, dict[str, Any]] = {}
        id_to_idx: dict[str, int] = {}
        last_null_idx: int | None = None
        finish_reason = "end_turn"
        input_tokens = 0
        output_tokens = 0
        cache_read = 0
        cache_creation = 0

        response = self._open_openai_completion_stream(
            kwargs,
            deadline_mono,
            stop_event,
            configured_effort=configured_effort,
        )
        finish_map = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens"}

        try:
            for chunk in response:
                _check_abort(deadline_mono, stop_event)
                usage = getattr(chunk, "usage", None)
                if not getattr(chunk, "choices", None):
                    if usage is not None:
                        input_tokens, output_tokens, maybe_cache, maybe_cache_write = (
                            _extract_openai_chat_usage(usage)
                        )
                        if maybe_cache is not None:
                            cache_read = maybe_cache
                        if maybe_cache_write is not None:
                            cache_creation = maybe_cache_write
                        if on_token_counts:
                            on_token_counts(input_tokens, output_tokens)
                    continue

                choice = chunk.choices[0]
                delta = getattr(choice, "delta", None)
                if delta is not None:
                    content_tok = _safe_str(getattr(delta, "content", None))
                    if content_tok:
                        if _is_google_thought_obj(delta):
                            saw_google_thought = True
                            tok = content_tok
                            if not in_google_thought and tok.startswith("<thought>"):
                                tok = tok[len("<thought>") :]
                            if "</thought>" in tok:
                                thought_part, visible_part = tok.split("</thought>", 1)
                                in_google_thought = False
                                if thought_part:
                                    reasoning_parts.append(thought_part)
                                    on_token(thought_part)
                                if visible_part:
                                    text_parts.append(visible_part)
                                    on_token(visible_part)
                            else:
                                in_google_thought = True
                                if tok:
                                    reasoning_parts.append(tok)
                                    on_token(tok)
                        elif in_google_thought:
                            if "</thought>" in content_tok:
                                thought_tail, visible_head = content_tok.split("</thought>", 1)
                                in_google_thought = False
                                if thought_tail:
                                    reasoning_parts.append(thought_tail)
                                    on_token(thought_tail)
                                if visible_head:
                                    text_parts.append(visible_head)
                                    on_token(visible_head)
                            else:
                                in_google_thought = False
                                text_parts.append(content_tok)
                                on_token(content_tok)
                        else:
                            text_parts.append(content_tok)
                            on_token(content_tok)
                    reasoning_tok = _safe_str(getattr(delta, "reasoning_content", None)) or _safe_str(
                        getattr(delta, "reasoning", None)
                    )
                    if reasoning_tok:
                        reasoning_parts.append(reasoning_tok)
                        on_token(reasoning_tok)
                    delta_tcs = getattr(delta, "tool_calls", None)
                    if isinstance(delta_tcs, list):
                        for tc_d in delta_tcs:
                            raw_idx = _safe_int(getattr(tc_d, "index", None))
                            tc_id = _safe_str(getattr(tc_d, "id", None))
                            fn = getattr(tc_d, "function", None)
                            fn_name = _safe_str(getattr(fn, "name", None)) if fn is not None else ""
                            fn_args = _safe_str(getattr(fn, "arguments", None)) if fn is not None else ""
                            tc_extra = _extract_extra_content(tc_d)
                            if (
                                raw_idx is None
                                and not tc_id
                                and not fn_name
                                and not fn_args
                                and tc_extra is None
                            ):
                                continue
                            if raw_idx is not None:
                                idx = raw_idx
                                entry = raw_tcs.setdefault(
                                    idx,
                                    {"id": "", "name": "", "arguments": "", "extra_content": None},
                                )
                                if tc_id:
                                    if entry["id"] != tc_id:
                                        entry["id"] += tc_id
                                    id_to_idx[entry["id"]] = idx
                                if fn_name:
                                    entry["name"] += fn_name
                            else:
                                # Gemini's OpenAI-compat stream emits delta.tool_calls with index=None
                                # (including separate chunks with distinct ids for parallel calls).
                                if tc_id and tc_id in id_to_idx:
                                    idx = id_to_idx[tc_id]
                                    entry = raw_tcs[idx]
                                    if fn_name and fn_name != entry["name"]:
                                        entry["name"] += fn_name
                                elif tc_id:
                                    idx = (max(raw_tcs) + 1) if raw_tcs else 0
                                    entry = raw_tcs.setdefault(
                                        idx,
                                        {"id": tc_id, "name": "", "arguments": "", "extra_content": None},
                                    )
                                    id_to_idx[tc_id] = idx
                                    if fn_name:
                                        entry["name"] += fn_name
                                else:
                                    if last_null_idx is not None and (
                                        not fn_name or not raw_tcs[last_null_idx]["name"]
                                    ):
                                        idx = last_null_idx
                                        entry = raw_tcs[idx]
                                    else:
                                        idx = (max(raw_tcs) + 1) if raw_tcs else 0
                                        entry = raw_tcs.setdefault(
                                            idx,
                                            {"id": "", "name": "", "arguments": "", "extra_content": None},
                                        )
                                    if fn_name:
                                        entry["name"] += fn_name
                                last_null_idx = idx
                            if fn_args:
                                entry["arguments"] += fn_args
                            if tc_extra is not None:
                                entry["extra_content"] = _merge_extra_content(entry["extra_content"], tc_extra)

                raw_fr = _safe_str(getattr(choice, "finish_reason", None))
                if raw_fr:
                    finish_reason = finish_map.get(raw_fr, raw_fr)
                if usage is not None:
                    input_tokens, output_tokens, maybe_cache, maybe_cache_write = (
                        _extract_openai_chat_usage(usage)
                    )
                    if maybe_cache is not None:
                        cache_read = maybe_cache
                    if maybe_cache_write is not None:
                        cache_creation = maybe_cache_write
                    if on_token_counts:
                        on_token_counts(input_tokens, output_tokens)
        except Exception as exc:
            _handle_api_exception(exc, deadline_mono, stop_event)
        finally:
            _close_stream(response)

        tool_calls: list[ToolCall] = []
        for idx in sorted(raw_tcs):
            tc = raw_tcs[idx]
            tool_calls.append(
                ToolCall(
                    id=tc["id"],
                    name=tc["name"],
                    input=_parse_tool_arguments(tc["arguments"]),
                    extra_content=tc["extra_content"],
                )
            )
        full_text = "".join(text_parts)
        full_reasoning = "".join(reasoning_parts)
        if saw_google_thought:
            full_reasoning = full_reasoning.strip()
        full_text, full_reasoning, tool_calls = _recover_inline_thinking_and_tool_calls(
            full_text,
            full_reasoning,
            tool_calls,
            kwargs.get("tools"),
        )
        if tool_calls and finish_reason == "end_turn":
            finish_reason = "tool_use"
        return ChatResponse(
            tool_calls=tool_calls,
            stop_reason=finish_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            text=full_text,
            reasoning_excerpt=full_reasoning[:_MAX_REASONING_EXCERPT],
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
            raw_assistant_message=_build_openai_chat_raw_message(full_text, full_reasoning, tool_calls),
        )

    # ------------------------------------------------------------------
    # OpenAI responses branch
    # ------------------------------------------------------------------

    def _chat_openai_response(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None,
        max_tokens: int | None,
        on_token: Callable[[str], None] | None = None,
        on_token_counts: Callable[[int, int], None] | None = None,
        deadline_mono: float | None = None,
        stop_event: threading.Event | None = None,
        session_id: str | None = None,
    ) -> ChatResponse:
        kwargs: dict[str, Any] = dict(
            model=self.config.llm_model,
            input=_convert_messages_to_openai_response(messages),
        )
        if tools:
            kwargs["tools"] = _to_openai_response_tools(tools)
            kwargs["tool_choice"] = "required"
        if max_tokens is not None:
            kwargs["max_output_tokens"] = max_tokens
        effort = _active_effort(self.config.thinking)
        kwargs["reasoning"] = {"effort": effort if effort is not None else "none"}
        cache_key = _openai_prompt_cache_key(self.config, session_id)
        if cache_key is not None:
            kwargs["prompt_cache_key"] = cache_key
        extra_body = _openrouter_extra_body(self.config, session_id)
        if extra_body:
            kwargs["extra_body"] = extra_body

        if on_token is not None:
            return self._stream_openai_response(
                kwargs,
                on_token,
                on_token_counts=on_token_counts,
                deadline_mono=deadline_mono,
                stop_event=stop_event,
            )

        bad_req_err = getattr(openai, "BadRequestError", None) if openai is not None else None
        _apply_deadline_timeout(kwargs, deadline_mono, stop_event)
        try:
            response = self._client.responses.create(**kwargs)
        except Exception as exc:
            is_bad_req = bad_req_err is not None and isinstance(exc, bad_req_err)
            if "reasoning" in kwargs and is_bad_req and _is_unsupported_openai_reasoning_error(exc):
                logger.warning(
                    "reasoning=%r not supported for %s, retrying without: %s",
                    kwargs.get("reasoning"),
                    self.config.llm_model,
                    exc,
                )
                kwargs.pop("reasoning", None)
                _apply_deadline_timeout(kwargs, deadline_mono, stop_event)
                try:
                    response = self._client.responses.create(**kwargs)
                except Exception as retry_exc:
                    _handle_api_exception(retry_exc, deadline_mono, stop_event)
            else:
                _handle_api_exception(exc, deadline_mono, stop_event)

        status_map = {"completed": "end_turn", "incomplete": "max_tokens"}
        raw_status = _safe_str(getattr(response, "status", None))
        stop_reason = status_map.get(raw_status, raw_status) or "end_turn"

        output_items: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []
        text_parts: list[str] = []
        reasoning_parts: list[str] = []

        for item in getattr(response, "output", None) or []:
            serialized = _serialize_response_item(item)
            if serialized:
                output_items.append(serialized)
            itype = serialized.get("type")
            if itype == "function_call":
                tool_calls.append(
                    ToolCall(
                        id=_safe_str(serialized.get("call_id")) or _safe_str(serialized.get("id")),
                        name=_safe_str(serialized.get("name")),
                        input=_parse_tool_arguments(serialized.get("arguments")),
                    )
                )
            elif itype == "message":
                txt = _response_message_text(serialized)
                if txt:
                    text_parts.append(txt)
            elif itype == "reasoning":
                r_txt = _response_reasoning_text(serialized)
                if r_txt:
                    reasoning_parts.append(r_txt)

        usage = getattr(response, "usage", None)
        input_tokens = (_safe_int(getattr(usage, "input_tokens", None)) or 0) if usage is not None else 0
        output_tokens = (_safe_int(getattr(usage, "output_tokens", None)) or 0) if usage is not None else 0
        in_details = getattr(usage, "input_tokens_details", None) if usage is not None else None
        cache_read = (_extract_usage_detail_int(in_details, "cached_tokens") or 0) if in_details is not None else 0
        cache_creation = (
            (_extract_usage_detail_int(in_details, "cache_write_tokens") or 0) if in_details is not None else 0
        )

        return ChatResponse(
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            text="".join(text_parts),
            reasoning_excerpt="".join(reasoning_parts)[:_MAX_REASONING_EXCERPT],
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
            raw_assistant_message={"role": "assistant", "output": output_items},
        )

    def _stream_openai_response(
        self,
        kwargs: dict[str, Any],
        on_token: Callable[[str], None],
        on_token_counts: Callable[[int, int], None] | None = None,
        deadline_mono: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> ChatResponse:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        items_by_key: dict[str, dict[str, Any]] = {}
        raw_tcs: dict[str, dict[str, str]] = {}
        item_to_key: dict[str, str] = {}
        stop_reason = "end_turn"
        input_tokens = 0
        output_tokens = 0
        cache_read = 0
        cache_creation = 0
        completed_output_items: list[dict[str, Any]] | None = None
        status_map = {"completed": "end_turn", "incomplete": "max_tokens"}

        bad_req_err = getattr(openai, "BadRequestError", None) if openai is not None else None
        _apply_deadline_timeout(kwargs, deadline_mono, stop_event)
        try:
            response = self._client.responses.create(**kwargs, stream=True)
        except Exception as exc:
            is_bad_req = bad_req_err is not None and isinstance(exc, bad_req_err)
            if "reasoning" in kwargs and is_bad_req and _is_unsupported_openai_reasoning_error(exc):
                logger.warning(
                    "reasoning=%r not supported for %s, retrying without: %s",
                    kwargs.get("reasoning"),
                    self.config.llm_model,
                    exc,
                )
                kwargs.pop("reasoning", None)
                _apply_deadline_timeout(kwargs, deadline_mono, stop_event)
                try:
                    response = self._client.responses.create(**kwargs, stream=True)
                except Exception as retry_exc:
                    _handle_api_exception(retry_exc, deadline_mono, stop_event)
            else:
                _handle_api_exception(exc, deadline_mono, stop_event)

        def _ensure_reasoning_item(iid: str) -> dict[str, Any]:
            key = item_to_key.get(iid) or iid or "__reasoning__"
            if iid and key not in item_to_key:
                item_to_key[iid] = key
            entry = items_by_key.get(key)
            if entry is None:
                entry = {"type": "reasoning", "summary": []}
                if iid:
                    entry["id"] = iid
                items_by_key[key] = entry
            return entry

        try:
            for event in response:
                _check_abort(deadline_mono, stop_event)
                etype = _safe_str(getattr(event, "type", None))
                if etype == "response.output_item.added":
                    item = getattr(event, "item", None)
                    if item is None:
                        continue
                    itype = _safe_str(getattr(item, "type", None))
                    iid = _safe_str(getattr(item, "id", None))
                    cid = _safe_str(getattr(item, "call_id", None))
                    serialized = _serialize_response_item(item)
                    if itype == "function_call":
                        key = cid or iid or f"fc_{len(items_by_key)}"
                        if iid:
                            item_to_key[iid] = key
                        raw_tcs[key] = {
                            "id": cid or key,
                            "name": _safe_str(getattr(item, "name", None)),
                            "arguments": _safe_str(getattr(item, "arguments", None)),
                        }
                        items_by_key[key] = serialized or {
                            "type": "function_call",
                            "call_id": cid or key,
                            "name": raw_tcs[key]["name"],
                            "arguments": raw_tcs[key]["arguments"],
                        }
                    else:
                        key = iid or f"item_{len(items_by_key)}"
                        if iid:
                            item_to_key[iid] = key
                        if itype == "reasoning" and "summary" not in serialized:
                            serialized["summary"] = []
                        items_by_key[key] = serialized
                elif etype == "response.output_text.delta":
                    tok = _safe_str(getattr(event, "delta", None))
                    if tok:
                        text_parts.append(tok)
                        on_token(tok)
                        iid = _safe_str(getattr(event, "item_id", None))
                        key = item_to_key.get(iid) or iid
                        if key and key in items_by_key and items_by_key[key].get("type") == "message":
                            content_list = items_by_key[key].setdefault("content", [])
                            if isinstance(content_list, list):
                                if not content_list:
                                    content_list.append({"type": "output_text", "text": tok})
                                elif isinstance(content_list[0], dict):
                                    content_list[0]["text"] = _safe_str(content_list[0].get("text")) + tok
                elif etype == "response.reasoning_summary_text.delta":
                    tok = _safe_str(getattr(event, "delta", None))
                    if tok:
                        reasoning_parts.append(tok)
                        on_token(tok)
                        iid = _safe_str(getattr(event, "item_id", None))
                        entry = _ensure_reasoning_item(iid)
                        summary = entry.setdefault("summary", [])
                        s_idx = _safe_int(getattr(event, "summary_index", None)) or 0
                        if isinstance(summary, list) and s_idx >= 0:
                            while len(summary) <= s_idx:
                                summary.append({"type": "summary_text", "text": ""})
                            if isinstance(summary[s_idx], dict):
                                summary[s_idx]["text"] = _safe_str(summary[s_idx].get("text")) + tok
                elif etype == "response.reasoning_text.delta":
                    tok = _safe_str(getattr(event, "delta", None))
                    if tok:
                        reasoning_parts.append(tok)
                        on_token(tok)
                        iid = _safe_str(getattr(event, "item_id", None))
                        entry = _ensure_reasoning_item(iid)
                        content = entry.setdefault("content", [])
                        c_idx = _safe_int(getattr(event, "content_index", None)) or 0
                        if isinstance(content, list) and c_idx >= 0:
                            while len(content) <= c_idx:
                                content.append({"type": "reasoning_text", "text": ""})
                            if isinstance(content[c_idx], dict):
                                content[c_idx]["text"] = _safe_str(content[c_idx].get("text")) + tok
                elif etype in (
                    "response.function_call_arguments.delta",
                    "response.function_call.arguments.delta",
                ):
                    iid = _safe_str(getattr(event, "item_id", None))
                    cid = _safe_str(getattr(event, "call_id", None))
                    key = item_to_key.get(iid) or cid or iid
                    delta = _safe_str(getattr(event, "delta", None))
                    if key and delta:
                        entry = raw_tcs.setdefault(key, {"id": cid or key, "name": "", "arguments": ""})
                        entry["arguments"] += delta
                        item_entry = items_by_key.setdefault(
                            key,
                            {
                                "type": "function_call",
                                "call_id": entry["id"],
                                "name": entry["name"],
                                "arguments": "",
                            },
                        )
                        item_entry["arguments"] = entry["arguments"]
                elif etype in (
                    "response.function_call_arguments.done",
                    "response.function_call.arguments.done",
                ):
                    iid = _safe_str(getattr(event, "item_id", None))
                    cid = _safe_str(getattr(event, "call_id", None))
                    key = item_to_key.get(iid) or cid or iid
                    args = _safe_str(getattr(event, "arguments", None))
                    if key and args:
                        ev_name = _safe_str(getattr(event, "name", None))
                        if key not in raw_tcs:
                            raw_tcs[key] = {"id": cid or key, "name": ev_name, "arguments": args}
                        elif not raw_tcs[key]["arguments"]:
                            raw_tcs[key]["arguments"] = args
                        item_entry = items_by_key.setdefault(
                            key,
                            {
                                "type": "function_call",
                                "call_id": raw_tcs[key]["id"],
                                "name": raw_tcs[key]["name"],
                                "arguments": args,
                            },
                        )
                        if not item_entry.get("arguments"):
                            item_entry["arguments"] = args
                elif etype == "response.output_item.done":
                    item = getattr(event, "item", None)
                    if item is None:
                        continue
                    itype = _safe_str(getattr(item, "type", None))
                    iid = _safe_str(getattr(item, "id", None))
                    cid = _safe_str(getattr(item, "call_id", None))
                    serialized = _serialize_response_item(item)
                    if itype == "function_call":
                        key = item_to_key.get(iid) or cid or iid
                        if key:
                            if iid:
                                item_to_key[iid] = key
                            entry = raw_tcs.setdefault(
                                key, {"id": cid or key, "name": "", "arguments": ""}
                            )
                            if cid:
                                entry["id"] = cid
                            item_name = _safe_str(getattr(item, "name", None))
                            if item_name:
                                entry["name"] = item_name
                            item_args = _safe_str(getattr(item, "arguments", None))
                            if not entry["arguments"] and item_args:
                                entry["arguments"] = item_args
                            if serialized:
                                if not serialized.get("arguments") and entry["arguments"]:
                                    serialized["arguments"] = entry["arguments"]
                                items_by_key[key] = serialized
                    else:
                        key = item_to_key.get(iid) or iid or f"item_{len(items_by_key)}"
                        if iid:
                            item_to_key[iid] = key
                        if serialized:
                            if itype == "reasoning" and not _response_reasoning_text(serialized):
                                prev = items_by_key.get(key)
                                if prev and prev.get("summary"):
                                    serialized["summary"] = prev["summary"]
                            items_by_key[key] = serialized
                            if itype == "reasoning" and not reasoning_parts:
                                r_txt = _response_reasoning_text(serialized)
                                if r_txt:
                                    reasoning_parts.append(r_txt)
                elif etype in ("response.completed", "response.incomplete"):
                    resp_obj = getattr(event, "response", None)
                    if resp_obj is not None:
                        usage = getattr(resp_obj, "usage", None)
                        if usage is not None:
                            input_tokens = _safe_int(getattr(usage, "input_tokens", None)) or 0
                            output_tokens = _safe_int(getattr(usage, "output_tokens", None)) or 0
                            in_details = getattr(usage, "input_tokens_details", None)
                            if in_details is not None:
                                cache_read = _extract_usage_detail_int(in_details, "cached_tokens") or 0
                                maybe_cw = _extract_usage_detail_int(in_details, "cache_write_tokens")
                                if maybe_cw is not None:
                                    cache_creation = maybe_cw
                            if on_token_counts:
                                on_token_counts(input_tokens, output_tokens)
                        status = _safe_str(getattr(resp_obj, "status", None))
                        if status:
                            stop_reason = status_map.get(status, status)
                        elif etype == "response.incomplete":
                            stop_reason = "max_tokens"
                        raw_output = getattr(resp_obj, "output", None)
                        if isinstance(raw_output, (list, tuple)) and raw_output:
                            completed_output_items = [
                                s for s in (_serialize_response_item(o) for o in raw_output) if s
                            ]
                elif etype == "response.failed":
                    resp_obj = getattr(event, "response", None)
                    err_obj = getattr(resp_obj, "error", None) if resp_obj is not None else None
                    err_msg = _safe_str(getattr(err_obj, "message", None)) or "OpenAI response failed"
                    err_code = _safe_str(getattr(err_obj, "code", None))
                    _raise_stream_error(err_msg, err_code, err_obj)
                elif etype in ("error", "response.error"):
                    err_obj = getattr(event, "error", None)
                    err_msg = (
                        _safe_str(getattr(event, "message", None))
                        or _safe_str(getattr(err_obj, "message", None))
                        or "OpenAI response stream error"
                    )
                    err_code = (
                        _safe_str(getattr(event, "code", None))
                        or _safe_str(getattr(err_obj, "code", None))
                    )
                    _raise_stream_error(err_msg, err_code, err_obj or event)
        except Exception as exc:
            _handle_api_exception(exc, deadline_mono, stop_event)
        finally:
            _close_stream(response)

        if completed_output_items and len(completed_output_items) >= len(items_by_key):
            output_items = completed_output_items
            had_streamed_tcs = bool(raw_tcs)
            had_streamed_reasoning = bool(reasoning_parts)
            had_streamed_text = bool(text_parts)
            existing_tc_ids = {tc["id"] for tc in raw_tcs.values() if tc.get("id")}
            for item in output_items:
                if item.get("type") == "reasoning" and not had_streamed_reasoning:
                    r_txt = _response_reasoning_text(item)
                    if r_txt:
                        reasoning_parts.append(r_txt)
                elif item.get("type") == "message" and not had_streamed_text:
                    m_txt = _response_message_text(item)
                    if m_txt:
                        text_parts.append(m_txt)
                elif item.get("type") == "function_call":
                    key = _safe_str(item.get("call_id")) or _safe_str(item.get("id"))
                    iid = _safe_str(item.get("id"))
                    mapped = item_to_key.get(iid) if iid else None
                    if (
                        key
                        and key not in raw_tcs
                        and (
                            not had_streamed_tcs
                            or (key not in existing_tc_ids and mapped not in raw_tcs)
                        )
                    ):
                        raw_tcs[key] = {
                            "id": key,
                            "name": _safe_str(item.get("name")),
                            "arguments": _safe_str(item.get("arguments")),
                        }
                        existing_tc_ids.add(key)
        else:
            output_items = list(items_by_key.values())
            has_msg_item = any(
                it.get("type") == "message" or it.get("role") == "assistant" for it in output_items
            )
            if text_parts and not has_msg_item:
                output_items.append({"role": "assistant", "content": "".join(text_parts)})

        tool_calls: list[ToolCall] = []
        for tc in raw_tcs.values():
            tool_calls.append(
                ToolCall(
                    id=tc["id"],
                    name=tc["name"],
                    input=_parse_tool_arguments(tc["arguments"]),
                )
            )

        return ChatResponse(
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            text="".join(text_parts),
            reasoning_excerpt="".join(reasoning_parts)[:_MAX_REASONING_EXCERPT],
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
            raw_assistant_message={"role": "assistant", "output": output_items},
        )
