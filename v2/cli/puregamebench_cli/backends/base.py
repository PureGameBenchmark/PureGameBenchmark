"""Shared CLI backend protocol, parsed session datatypes, error classification, and helpers."""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Literal, Protocol, runtime_checkable

from puregamebench_cli.models import BackendName, CliTarget

ErrorKind = Literal[
    "none",
    "quota_exhausted",
    "auth_failed",
    "rate_limited",
    "cli_error",
]

_ERROR_PRIORITY: dict[ErrorKind, int] = {
    "none": 0,
    "cli_error": 1,
    "rate_limited": 2,
    "quota_exhausted": 3,
    "auth_failed": 4,
}

_AUTH_FAILED_RE = re.compile(
    r"(?:"
    r"unauthorized|"
    r"authentication|"
    r"auth[ _-]failed|"
    r"not logged in|"
    r"please log ?in|"
    r"log ?in required|"
    r"invalid[ _-]api[ _-]key|"
    r"token expired|"
    r"forbidden|"
    r"(?<!\d)401(?!\d)|"
    r"(?<!\d)403(?!\d)"
    r")",
    re.IGNORECASE,
)

_RATE_LIMITED_RE = re.compile(
    r"(?:"
    r"(?<!\d)429(?!\d)|"
    r"rate[ _-]limit|"
    r"too many requests|"
    r"overloaded|"
    r"(?<!\d)529(?!\d)|"
    r"try again later"
    r")",
    re.IGNORECASE,
)

_QUOTA_EXHAUSTED_RE = re.compile(
    r"(?:"
    r"usage limit|"
    r"session limit|"
    r"hit your (?:(?:session|usage|weekly|monthly|daily|5[- ]hour|7[- ]day)\s+)?limit|"
    r"5-hour|"
    r"5 hour|"
    r"weekly limit|"
    r"monthly limit|"
    r"insufficient_quota|"
    r"quota|"
    r"credits|"
    r"billing|"
    r"plan limit|"
    r"spend limit"
    r")",
    re.IGNORECASE,
)

_SENSITIVE_KEY_MARKERS: tuple[str, ...] = (
    "pgb_cli_meta_json",
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "authorization",
    "credential",
    "private_key",
    "cookie",
)

_SENSITIVE_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--api-key",
        "--token",
        "--auth-token",
        "--password",
        "--secret",
    }
)

_INLINE_SECRET_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._\-+/=]{8,}|sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{12,})"
)


@dataclass
class ParsedToolCall:
    """Single normalized/audited tool call extracted from CLI logs."""

    call_id: str
    raw_name: str
    tool_name: str
    is_game_tool: bool
    input: dict[str, Any] = field(default_factory=dict)
    result: str | None = None


@dataclass
class ParsedCliTurn:
    """Single LLM turn parsed from a native CLI session log."""

    turn_index: int
    t_start_epoch_ms: int | None = None
    t_end_epoch_ms: int | None = None
    reasoning_excerpt: str = ""
    assistant_text: str = ""
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""
    raw_assistant_message: dict[str, Any] | None = None


@dataclass
class ParsedCliSession:
    """Normalized parse result combining native CLI session log, stdout, and stderr."""

    backend: str
    session_id: str | None = None
    log_path: str | None = None
    reported_model: str | None = None
    turns: list[ParsedCliTurn] = field(default_factory=list)
    disallowed_tools: list[str] = field(default_factory=list)
    error_kind: ErrorKind = "none"
    error_message: str = ""
    reset_at_epoch_sec: float | None = None
    retry_after_sec: float | None = None
    fallback_input_tokens: int = 0
    fallback_cache_read_tokens: int = 0
    fallback_cache_creation_tokens: int = 0
    fallback_output_tokens: int = 0
    cli_version: str | None = None


@dataclass
class SandboxConfig:
    """Paths and metadata for one isolated per-attempt CLI sandbox."""

    work_dir: Path
    private_dir: Path
    puzzle_file: Path
    sidecar_file: Path
    benchmark_md: Path
    stdout_file: Path
    stderr_file: Path
    attempt_id: str
    session_uuid: str
    repo_root: Path
    meta_json: str
    python_executable: str
    allowed_tools: tuple[str, ...] = ()


@runtime_checkable
class CliBackend(Protocol):
    """Protocol implemented by official CLI backend adapters (Claude Code, Codex)."""

    backend_name: BackendName
    llm_type: str
    agent: str

    def prepare_sandbox(self, sandbox: SandboxConfig, target: CliTarget) -> Path:
        """Prepare sandbox files/config and return the effective working directory."""
        ...

    def build_command(self, sandbox: SandboxConfig, target: CliTarget) -> list[str]:
        """Build the isolated non-interactive CLI invocation argv."""
        ...

    def locate_session_log(
        self, sandbox: SandboxConfig, stdout_path: Path
    ) -> Path | None:
        """Locate the exact native session JSONL log for this attempt if present."""
        ...

    def parse_session(
        self,
        log_path: Path | None,
        stdout_path: Path,
        stderr_path: Path,
        *,
        allowed_tools: Collection[str] | None,
        exit_code: int,
    ) -> ParsedCliSession:
        """Parse native session log + stdout/stderr into ``ParsedCliSession``."""
        ...

    def doctor_check(self) -> dict[str, Any]:
        """Perform a zero-token binary and CLI flag capability check."""
        ...


def classify_error_text(text: str) -> ErrorKind:
    """Classify structured error payloads or non-zero exit stderr text.

    IMPORTANT: Must ONLY be called on structured error envelopes or non-zero
    exit stderr — never on normal model reasoning or assistant text.

    Priority order:
      1. ``auth_failed``
      2. ``rate_limited``
      3. ``quota_exhausted``
      4. ``cli_error`` (fallback)
    """
    raw = (text or "").strip()
    if not raw:
        return "cli_error"
    if _AUTH_FAILED_RE.search(raw):
        return "auth_failed"
    if _RATE_LIMITED_RE.search(raw):
        return "rate_limited"
    if _QUOTA_EXHAUSTED_RE.search(raw):
        return "quota_exhausted"
    return "cli_error"


def pick_higher_priority_error(
    current: ErrorKind, candidate: ErrorKind
) -> ErrorKind:
    """Return the higher-priority ``ErrorKind`` between ``current`` and ``candidate``."""
    if _ERROR_PRIORITY[candidate] > _ERROR_PRIORITY[current]:
        return candidate
    return current


def redact_command(argv: Sequence[str]) -> list[str]:
    """Return a copy of ``argv`` with sensitive env/meta/token values masked."""
    result: list[str] = []
    mask_next = False
    for raw_arg in argv:
        arg = str(raw_arg)
        if mask_next:
            result.append("<redacted>")
            mask_next = False
            continue
        if arg.lower() in _SENSITIVE_VALUE_FLAGS:
            result.append(arg)
            mask_next = True
            continue
        if "=" in arg:
            key, val = arg.split("=", 1)
            key_lower = key.lower()
            if any(marker in key_lower for marker in _SENSITIVE_KEY_MARKERS):
                if val.startswith('"') and val.endswith('"'):
                    result.append(f'{key}="<redacted>"')
                else:
                    result.append(f"{key}=<redacted>")
                continue
        result.append(_INLINE_SECRET_RE.sub("<redacted>", arg))
    return result


def parse_iso_timestamp_ms(value: Any) -> int | None:
    """Parse an ISO-8601 string or numeric epoch value into UTC epoch milliseconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        if num >= 1e12:
            return int(round(num))
        if num >= 1e9:
            return int(round(num * 1000.0))
        return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(round(dt.timestamp() * 1000.0))


def int_val(value: Any) -> int:
    """Safely coerce a JSON numeric field to a non-negative int."""
    if isinstance(value, bool) or value is None:
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return parsed if parsed >= 0 else 0


def coerce_tool_input(raw: Any) -> dict[str, Any]:
    """Normalize tool call arguments (dict, JSON string, or None) into a dict."""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError:
            return {"_raw": raw}
        if isinstance(decoded, dict):
            return decoded
        return {"_raw": decoded}
    return {"_raw": raw}


def extract_text_from_value(value: Any) -> str:
    """Extract readable text from a string, content block list, or mapping."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            part = extract_text_from_value(item)
            if part:
                parts.append(part)
        return "\n".join(parts)
    if isinstance(value, Mapping):
        for key in ("text", "message", "error", "detail", "result", "output", "content"):
            if key in value and value[key] is not None:
                part = extract_text_from_value(value[key])
                if part:
                    return part
        return json.dumps(dict(value), ensure_ascii=False)
    return str(value).strip()


def extract_error_text(*values: Any) -> str:
    """Extract and join diagnostic text/codes/statuses from structured error payloads."""
    parts: list[str] = []

    def _collect(val: Any) -> None:
        if val is None or isinstance(val, bool):
            return
        if isinstance(val, str):
            clean = val.strip()
            if clean and clean not in parts:
                parts.append(clean)
            return
        if isinstance(val, (int, float)):
            clean = str(val)
            if clean not in parts:
                parts.append(clean)
            return
        if isinstance(val, list):
            for item in val:
                _collect(item)
            return
        if isinstance(val, Mapping):
            matched_any = False
            for key in (
                "status",
                "status_code",
                "code",
                "subtype",
                "type",
                "error",
                "errors",
                "message",
                "detail",
                "result",
            ):
                if key not in val or val[key] is None:
                    continue
                sub = val[key]
                if key == "type" and isinstance(sub, str) and sub.strip().lower() in (
                    "error",
                    "result",
                    "turn.failed",
                ):
                    continue
                before = len(parts)
                _collect(sub)
                if len(parts) > before:
                    matched_any = True
            if not matched_any:
                fallback = json.dumps(dict(val), ensure_ascii=False)
                if fallback not in parts:
                    parts.append(fallback)
            return
        clean = str(val).strip()
        if clean and clean not in parts:
            parts.append(clean)

    for v in values:
        _collect(v)
    return "\n".join(parts)


def append_unique(items: list[str], value: str) -> None:
    """Append non-empty ``value`` to ``items`` if not already present."""
    clean = (value or "").strip()
    if clean and clean not in items:
        items.append(clean)


def iter_jsonl(path: Path | None) -> tuple[list[dict[str, Any]], list[str]]:
    """Read a JSONL file into parsed dict objects plus any non-JSON text lines."""
    if path is None:
        return ([], [])
    file_path = Path(path)
    if not file_path.is_file():
        return ([], [])
    records: list[dict[str, Any]] = []
    non_json_lines: list[str] = []
    with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                non_json_lines.append(stripped)
                continue
            if isinstance(parsed, dict):
                records.append(parsed)
    return (records, non_json_lines)


def read_text_safe(path: Path | None, *, max_bytes: int = 65536) -> str:
    """Read up to ``max_bytes`` of UTF-8 text from ``path`` without raising."""
    if path is None:
        return ""
    file_path = Path(path)
    if not file_path.is_file():
        return ""
    try:
        with open(file_path, "rb") as fh:
            data = fh.read(max_bytes)
        return data.decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def build_mcp_pythonpath(repo_root: Path) -> str:
    """Prepend ``<v2_root>/cli`` and ``<v2_root>/src`` to ``PYTHONPATH``, dropping sibling ``v1``."""
    resolved = Path(repo_root).resolve()
    cli_dir = resolved / "cli"
    src_dir = resolved / "src"
    sibling_v1 = (resolved.parent / "v1").resolve()
    parts: list[str] = [str(cli_dir), str(src_dir)]
    seen = {cli_dir, src_dir}
    raw = os.environ.get("PYTHONPATH", "")
    for entry in raw.split(os.pathsep):
        if not entry:
            continue
        try:
            entry_resolved = Path(entry).resolve()
            if entry_resolved == sibling_v1 or sibling_v1 in entry_resolved.parents:
                continue
            if entry_resolved in seen:
                continue
            seen.add(entry_resolved)
        except OSError:
            pass
        parts.append(entry)
    return os.pathsep.join(parts)


def read_complete_jsonl_records(
    path: Path, start_offset: int = 0
) -> tuple[list[dict[str, Any]], int]:
    """Read newline-terminated JSON object records starting at byte ``start_offset``."""
    if not path.is_file():
        return ([], start_offset)
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, int(start_offset)))
            chunk = fh.read()
    except OSError:
        return ([], start_offset)
    if not chunk:
        return ([], start_offset)
    last_nl = chunk.rfind(b"\n")
    if last_nl == -1:
        return ([], start_offset)
    complete = chunk[: last_nl + 1]
    new_offset = max(0, int(start_offset)) + len(complete)
    records: list[dict[str, Any]] = []
    for raw_line in complete.decode("utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return (records, new_offset)


def resolve_executable(executable: str) -> str | None:
    """Resolve an executable name or path to an absolute executable path."""
    cand = (executable or "").strip()
    if not cand:
        return None
    cand_path = Path(cand)
    if cand_path.is_file() and os.access(cand_path, os.X_OK):
        return str(cand_path.resolve())
    return shutil.which(cand)


def run_probe_command(
    argv: Sequence[str], *, timeout: float = 15.0
) -> tuple[int | None, str, str, str | None]:
    """Run a zero-token CLI probe command (e.g. ``--version``, ``--help``)."""
    try:
        proc = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return (proc.returncode, proc.stdout or "", proc.stderr or "", None)
    except (OSError, subprocess.SubprocessError) as exc:
        return (None, "", "", str(exc))


def get_backend(
    name: Literal["claude", "codex"],
    *,
    executable: str | None = None,
    **opts: Any,
) -> CliBackend:
    """Instantiate the official CLI backend adapter for ``claude`` or ``codex``."""
    norm = (name or "").strip().lower()
    if norm == "claude":
        from puregamebench_cli.backends.claude_code import ClaudeCodeBackend

        return ClaudeCodeBackend(executable=executable, **opts)
    if norm == "codex":
        from puregamebench_cli.backends.codex import CodexBackend

        return CodexBackend(executable=executable, **opts)
    raise ValueError(
        f"Unsupported backend {name!r}; expected 'claude' or 'codex'."
    )
