"""Official Codex CLI backend adapter and native rollout JSONL parser."""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from puregamebench_cli.backends.base import (
    ErrorKind,
    ParsedCliSession,
    ParsedCliTurn,
    ParsedToolCall,
    SandboxConfig,
    append_unique,
    build_mcp_pythonpath,
    classify_error_text,
    coerce_tool_input,
    extract_error_text,
    extract_text_from_value,
    int_val,
    iter_jsonl,
    parse_iso_timestamp_ms,
    pick_higher_priority_error,
    read_complete_jsonl_records,
    read_text_safe,
    resolve_executable,
    run_probe_command,
)
from puregamebench_cli.models import (
    AGENT_CODEX,
    BackendName,
    CliTarget,
    LLM_TYPE_CODEX,
    normalize_tool_name,
)
from puregamebench_cli.prompt import system_prompt_for_backend
from puregamebench_cli.rate_limit import (
    extract_structured_reset_fields,
    parse_reset_epoch_value,
    parse_retry_after_value,
)

CODEX_DISABLED_FEATURES: tuple[str, ...] = (
    "shell_tool",
    "shell_snapshot",
    "unified_exec",
    "unified_exec_tty",
    "apps",
    "plugins",
    "plugin_sharing",
    "remote_plugin",
    "hooks",
    "memories",
    "multi_agent",
    "multi_agent_v2",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "browser_annotation_api",
    "in_app_browser",
    "in_app_local_automation",
    "computer_use",
    "image_generation",
    "pets",
    "sleep_tool",
    "goals",
    "view_image",
    "mcp_connection_sharing",
    "skill_mcp_dependency_install",
)

_CODEX_REQUIRED_EXEC_FLAGS: tuple[str, ...] = (
    "--config",
    "--ignore-user-config",
    "--ignore-rules",
    "--skip-git-repo-check",
    "--cd",
    "--sandbox",
    "--disable",
    "--json",
    "--model",
)

_CODEX_ALWAYS_DISALLOWED_ITEM_TYPES: frozenset[str] = frozenset(
    {
        "web_search",
        "web_search_call",
        "local_shell_call",
        "shell_call",
        "command_execution",
        "computer_call",
        "file_search",
        "file_search_call",
        "file_change",
        "code_interpreter",
        "code_interpreter_call",
        "image_generation",
        "image_generation_call",
        "apply_patch_call",
        "collab_tool_call",
    }
)


_CODEX_TOOLS_WORD_RE = re.compile(r"\btools\b")
_CODEX_COLLAB_WORD_RE = re.compile(r"\bcollaboration\b")
_CODEX_STATIC_TOOLS_ACCESS_RE = re.compile(
    r"""\s*(?:\.\s*([A-Za-z_$][A-Za-z0-9_$]*)|\[\s*(?:'([^'\\\r\n]+)'|"([^"\\\r\n]+)")\s*\])"""
)
_CODEX_FORBIDDEN_SOLVER_RE = re.compile(
    r"\b(for|while|do|function|class|eval|Function|import|require|fetch|Reflect|Proxy|WebAssembly|setInterval|setTimeout)\b"
)
_CODEX_ALL_TOOLS_PREDICATE_RE = re.compile(
    r"\bALL_TOOLS\s*\.\s*(?:filter|map|find|some|every)\s*\(\s*\(?[A-Za-z_$][A-Za-z0-9_$]*\)?\s*=>\s*(?:[^(){};]|\([^(){};]*\))*\)"
)
_CODEX_ROLLOUT_DISALLOWED_ITEM_TYPES: frozenset[str] = frozenset(
    {
        "WebSearch",
        "WebSearchCall",
        "LocalShellCall",
        "ShellCall",
        "CommandExecution",
        "ComputerCall",
        "FileSearch",
        "FileSearchCall",
        "FileChange",
        "CodeInterpreter",
        "CodeInterpreterCall",
        "ImageGeneration",
        "ImageGenerationCall",
        "ApplyPatchCall",
        "CollabToolCall",
    }
)


def _extract_code_mode_script(raw_payload_input: Any) -> str:
    """Extract raw JS source from Codex ``exec`` payloads without JSON-escape artifacts."""
    if raw_payload_input is None:
        return ""
    if isinstance(raw_payload_input, Mapping):
        for key in ("code", "script", "input", "source", "command"):
            val = raw_payload_input.get(key)
            if isinstance(val, str):
                return val
        parts = [
            _extract_code_mode_script(v)
            for v in raw_payload_input.values()
            if isinstance(v, (str, Mapping))
        ]
        return "\n".join(p for p in parts if p)
    if isinstance(raw_payload_input, str):
        stripped = raw_payload_input.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, Mapping):
                return _extract_code_mode_script(parsed)
        return raw_payload_input
    return str(raw_payload_input)


def _strip_js_comments_and_strings(script: str) -> tuple[str, str]:
    """Return ``(no_comments, code_only)`` preserving exact character offsets.

    - ``no_comments`` replaces ``//...`` and ``/*...*/`` comments with spaces
      while retaining string literal contents (so static ``tools["..."]`` keys
      can be verified).
    - ``code_only`` additionally replaces single/double-quoted string interiors
      and non-interpolated template literal text with spaces, while keeping
      ``${...}`` template expressions intact for auditing.
    """
    n = len(script)
    no_comments: list[str] = list(script)
    code_only: list[str] = list(script)
    i = 0
    # Track nested template-expression brace depths so `...${expr}...` resumes template mode.
    template_brace_stack: list[int] = []

    def _scan_template(start: int) -> int:
        idx = start
        while idx < n:
            ch = script[idx]
            if ch == "\\" and idx + 1 < n:
                code_only[idx] = " "
                code_only[idx + 1] = " "
                idx += 2
                continue
            if ch == "`":
                return idx + 1
            if ch == "$" and idx + 1 < n and script[idx + 1] == "{":
                code_only[idx] = " "
                code_only[idx + 1] = " "
                template_brace_stack.append(1)
                return idx + 2
            code_only[idx] = "\n" if ch == "\n" else " "
            idx += 1
        return idx

    while i < n:
        ch = script[i]
        nxt = script[i + 1] if i + 1 < n else ""

        # Line comment // ...
        if ch == "/" and nxt == "/":
            while i < n and script[i] != "\n":
                no_comments[i] = " "
                code_only[i] = " "
                i += 1
            continue

        # Block comment /* ... */
        if ch == "/" and nxt == "*":
            no_comments[i] = " "
            code_only[i] = " "
            no_comments[i + 1] = " "
            code_only[i + 1] = " "
            i += 2
            while i < n:
                if script[i] == "*" and i + 1 < n and script[i + 1] == "/":
                    no_comments[i] = " "
                    code_only[i] = " "
                    no_comments[i + 1] = " "
                    code_only[i + 1] = " "
                    i += 2
                    break
                repl = "\n" if script[i] == "\n" else " "
                no_comments[i] = repl
                code_only[i] = repl
                i += 1
            continue

        # Single or double quoted string
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                c = script[i]
                if c == "\\" and i + 1 < n:
                    code_only[i] = " "
                    code_only[i + 1] = " "
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                code_only[i] = "\n" if c == "\n" else " "
                i += 1
            continue

        # Template literal `...`
        if ch == "`":
            i = _scan_template(i + 1)
            continue

        if template_brace_stack:
            if ch == "{":
                template_brace_stack[-1] += 1
            elif ch == "}":
                template_brace_stack[-1] -= 1
                if template_brace_stack[-1] == 0:
                    template_brace_stack.pop()
                    code_only[i] = " "
                    i = _scan_template(i + 1)
                    continue

        i += 1

    return "".join(no_comments), "".join(code_only)


def _audit_codex_code_mode_exec(
    script: str,
    *,
    server_name: str,
    allowed_tools: Collection[str] | None,
) -> list[str]:
    """Fail-closed audit of JS inside Codex ``code_mode_only`` ``exec`` transport.

    In Codex 0.178.0+, all catalog models have ``tool_mode == "code_mode_only"``
    and MUST invoke MCP tools through the built-in ``exec`` V8 host. This auditor
    enforces fail-closed rules:
    1. Any ``collaboration`` reference is disallowed.
    2. Every ``tools`` identifier occurrence MUST be a static property/literal
       access ``tools.mcp__<server>__<allowed>`` or ``tools['...']`` / ``tools["..."]``
       (blocking optional chaining, backtick templates, destructuring, aliasing,
       dynamic concatenation, and ``Reflect``/``Object`` extraction).
    3. Algorithmic solver constructs (loops, functions, classes, eval, arbitrary
       arrow functions outside ``ALL_TOOLS`` discovery predicates) are disallowed.
    """
    if not script.strip():
        return []
    violations: list[str] = []
    no_comments, code_only = _strip_js_comments_and_strings(script)

    if _CODEX_COLLAB_WORD_RE.search(code_only):
        append_unique(violations, "exec:collaboration")

    for match in _CODEX_TOOLS_WORD_RE.finditer(code_only):
        access = _CODEX_STATIC_TOOLS_ACCESS_RE.match(no_comments, match.end())
        if access is None:
            append_unique(violations, "exec:dynamic_or_disallowed_tools")
            continue
        ident = (access.group(1) or access.group(2) or access.group(3) or "").strip()
        if not ident:
            append_unique(violations, "exec:dynamic_or_disallowed_tools")
            continue
        is_game, _ = normalize_tool_name(
            ident,
            server_name=server_name,
            allowed_tools=allowed_tools,
        )
        if not is_game:
            append_unique(violations, f"exec:{ident}")

    for match in _CODEX_FORBIDDEN_SOLVER_RE.finditer(code_only):
        append_unique(violations, f"exec:solver_script:{match.group(1)}")

    remaining_for_arrows = _CODEX_ALL_TOOLS_PREDICATE_RE.sub(" ", code_only)
    if "=>" in remaining_for_arrows:
        append_unique(violations, "exec:solver_script:arrow_fn")

    return violations


def _audit_code_mode_exec_payload(
    raw_payload_input: Any,
    *,
    server_name: str,
    allowed_tools: Collection[str] | None,
) -> tuple[str, list[str]]:
    """Unpack and audit a Codex Code Mode ``exec`` payload uniformly across stdout and rollout."""
    script_text = _extract_code_mode_script(raw_payload_input)
    if not script_text.strip():
        return ("", [])
    violations = _audit_codex_code_mode_exec(
        script_text,
        server_name=server_name,
        allowed_tools=allowed_tools,
    )
    return (script_text, violations)


def _toml_str(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def _toml_str_list(items: Sequence[str]) -> str:
    return json.dumps([str(item) for item in items], ensure_ascii=False, separators=(",", ":"))


def _has_openai_usage(usage: Any) -> bool:
    if not isinstance(usage, Mapping):
        return False
    return any(
        isinstance(usage.get(k), (int, float)) and not isinstance(usage.get(k), bool)
        for k in (
            "input_tokens",
            "output_tokens",
            "cached_input_tokens",
            "cache_read_input_tokens",
            "cache_write_input_tokens",
            "cache_creation_input_tokens",
        )
    )


def _extract_exhausted_codex_rate_limits(
    rate_limits: Any,
) -> tuple[float | None, float | None]:
    """Return ``(max_resets_at, max_resets_in_sec)`` across exhausted Codex quota tiers."""
    if not isinstance(rate_limits, Mapping):
        return None, None
    max_reset_at: float | None = None
    max_retry_after: float | None = None
    for tier_obj in rate_limits.values():
        if not isinstance(tier_obj, Mapping):
            continue
        used_pct = tier_obj.get("used_percent")
        remaining = tier_obj.get("remaining")
        limit = tier_obj.get("limit")
        exhausted = False
        if isinstance(used_pct, (int, float)) and not isinstance(used_pct, bool):
            exhausted = float(used_pct) >= 100.0
        elif (
            isinstance(remaining, (int, float))
            and not isinstance(remaining, bool)
            and isinstance(limit, (int, float))
            and not isinstance(limit, bool)
            and float(limit) > 0
        ):
            exhausted = float(remaining) <= 0.0
        if not exhausted:
            continue
        ts = parse_reset_epoch_value(
            tier_obj.get("resets_at")
            if tier_obj.get("resets_at") is not None
            else tier_obj.get("resetsAt")
        )
        if ts is not None and (max_reset_at is None or ts > max_reset_at):
            max_reset_at = ts
        sec = parse_retry_after_value(
            tier_obj.get("resets_in_seconds")
            if tier_obj.get("resets_in_seconds") is not None
            else tier_obj.get("resetsInSeconds")
        )
        if sec is not None and (max_retry_after is None or sec > max_retry_after):
            max_retry_after = sec
    return max_reset_at, max_retry_after


def _extract_openai_usage(usage: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """Extract canonical OpenAI tokens (``input_tokens`` already includes cached)."""
    inp = int_val(usage.get("input_tokens"))
    cache_read = int_val(
        usage.get("cached_input_tokens")
        if usage.get("cached_input_tokens") is not None
        else usage.get("cache_read_input_tokens")
    )
    cache_creation = int_val(
        usage.get("cache_write_input_tokens")
        if usage.get("cache_write_input_tokens") is not None
        else usage.get("cache_creation_input_tokens")
    )
    out = int_val(usage.get("output_tokens"))
    return (inp, cache_read, cache_creation, out)


def _extract_reasoning_text(payload: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in ("summary", "content", "text"):
        val = payload.get(key)
        if val is None:
            continue
        extracted = extract_text_from_value(val)
        if extracted and extracted not in parts:
            parts.append(extracted)
    return "\n".join(parts)


def _extract_assistant_message_text(payload: Mapping[str, Any]) -> str:
    content = payload.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, Mapping):
                btype = str(blk.get("type") or "")
                if btype in ("output_text", "text", ""):
                    txt = str(blk.get("text") or "").strip()
                    if txt:
                        parts.append(txt)
            elif isinstance(blk, str) and blk.strip():
                parts.append(blk.strip())
        return "\n".join(parts)
    return extract_text_from_value(payload.get("text"))


def _combine_mcp_tool_name(item: Mapping[str, Any]) -> str:
    server = item.get("server")
    tool = item.get("tool")
    if isinstance(server, str) and server.strip():
        tool_part = tool if isinstance(tool, str) and tool.strip() else item.get("name")
        if isinstance(tool_part, str) and tool_part.strip():
            s = server.strip()
            t = tool_part.strip()
            if t.startswith((f"mcp__{s}__", f"{s}.", f"{s}:")):
                return t
            return f"mcp__{s}__{t}"
    raw = item.get("name") or item.get("tool") or ""
    return str(raw).strip()


def _validate_reusable_work_dir(
    reusable_work_dir: Path | str, codex_home: Path
) -> Path:
    temp_root = Path(tempfile.gettempdir()).resolve()
    resolved = Path(reusable_work_dir).resolve()
    if resolved == temp_root or not resolved.is_relative_to(temp_root):
        raise ValueError(
            f"reusable_work_dir must be strictly inside system temp dir {temp_root}, "
            f"got {resolved}."
        )
    resolved_codex_home = codex_home.resolve()
    if (
        resolved == resolved_codex_home
        or resolved.is_relative_to(resolved_codex_home)
        or resolved_codex_home.is_relative_to(resolved)
    ):
        raise ValueError(
            f"reusable_work_dir {resolved} must not overlap CODEX_HOME {resolved_codex_home}."
        )
    return resolved


def _clear_directory_contents(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for child in list(directory.iterdir()):
        if child.is_symlink() or child.is_file():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)


@dataclass
class _CodexTurnAccumulator:
    t_start_epoch_ms: int | None = None
    t_end_epoch_ms: int | None = None
    reasoning_parts: list[str] = field(default_factory=list)
    text_parts: list[str] = field(default_factory=list)
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    tool_call_index_by_id: dict[str, int] = field(default_factory=dict)
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""
    raw_items: list[dict[str, Any]] = field(default_factory=list)
    saw_tool_output: bool = False

    def observe_timestamp(self, ts_ms: int | None) -> None:
        if ts_ms is None:
            return
        if self.t_start_epoch_ms is None or ts_ms < self.t_start_epoch_ms:
            self.t_start_epoch_ms = ts_ms
        if self.t_end_epoch_ms is None or ts_ms > self.t_end_epoch_ms:
            self.t_end_epoch_ms = ts_ms

    def add_tool_call(self, tc: ParsedToolCall) -> ParsedToolCall:
        if tc.call_id and tc.call_id in self.tool_call_index_by_id:
            idx = self.tool_call_index_by_id[tc.call_id]
            existing = self.tool_calls[idx]
            if not existing.input and tc.input:
                existing.input = tc.input
            if existing.result is None and tc.result is not None:
                existing.result = tc.result
            return existing
        if tc.call_id:
            self.tool_call_index_by_id[tc.call_id] = len(self.tool_calls)
        self.tool_calls.append(tc)
        return tc

    def has_content(self) -> bool:
        return bool(self.reasoning_parts or self.text_parts or self.tool_calls)

    def add_tokens(self, delta: tuple[int, int, int, int]) -> None:
        self.input_tokens += delta[0]
        self.cache_read_tokens += delta[1]
        self.cache_creation_tokens += delta[2]
        self.output_tokens += delta[3]


class CodexBackend:
    """Official Codex CLI backend (``codex -c ... exec --json ... -``)."""

    backend_name: BackendName = "codex"
    llm_type: str = LLM_TYPE_CODEX
    agent: str = AGENT_CODEX

    def __init__(
        self,
        *,
        executable: str | None = None,
        disable_web_search_config: bool = True,
        reusable_work_dir: Path | str | None = None,
        codex_home: Path | str | None = None,
        server_name: str = "game",
        startup_timeout_sec: int = 30,
        tool_timeout_sec: int = 60,
    ) -> None:
        self.executable: str = (executable or "codex").strip() or "codex"
        self.disable_web_search_config: bool = bool(disable_web_search_config)
        self.codex_home: Path | None = (
            Path(codex_home) if codex_home is not None else None
        )
        self.server_name: str = server_name
        self.startup_timeout_sec: int = int(startup_timeout_sec)
        self.tool_timeout_sec: int = int(tool_timeout_sec)
        if reusable_work_dir is not None:
            self.reusable_work_dir: Path | None = _validate_reusable_work_dir(
                reusable_work_dir, self._resolve_codex_home()
            )
        else:
            self.reusable_work_dir = None

    def _resolve_codex_home(self) -> Path:
        if self.codex_home is not None:
            return self.codex_home
        env_dir = os.environ.get("CODEX_HOME", "").strip()
        if env_dir:
            return Path(env_dir)
        return Path.home() / ".codex"

    def _effective_work_dir(self, sandbox: SandboxConfig) -> Path:
        if self.reusable_work_dir is not None:
            return self.reusable_work_dir
        return sandbox.work_dir

    def prepare_sandbox(self, sandbox: SandboxConfig, target: CliTarget) -> Path:
        """Write exact 3-line Codex ``benchmark.md`` and prepare clean work directory."""
        del target
        sandbox.work_dir.mkdir(parents=True, exist_ok=True)
        sandbox.private_dir.mkdir(parents=True, exist_ok=True)
        sandbox.benchmark_md.parent.mkdir(parents=True, exist_ok=True)

        prompt_text = system_prompt_for_backend("codex")
        sandbox.benchmark_md.write_text(prompt_text, encoding="utf-8")

        if self.reusable_work_dir is not None:
            validated = _validate_reusable_work_dir(
                self.reusable_work_dir, self._resolve_codex_home()
            )
            _clear_directory_contents(validated)
            return validated

        return sandbox.work_dir

    def build_command(self, sandbox: SandboxConfig, target: CliTarget) -> list[str]:
        """Build the isolated non-interactive Codex CLI command."""
        srv = self.server_name
        pythonpath = build_mcp_pythonpath(sandbox.repo_root)
        effective_work_dir = self._effective_work_dir(sandbox)

        config_overrides: list[str] = [
            "project_doc_max_bytes=0",
            f"model_instructions_file={_toml_str(str(sandbox.benchmark_md))}",
            f'approval_policy={_toml_str("never")}',
        ]
        if self.disable_web_search_config:
            config_overrides.append(f'web_search={_toml_str("disabled")}')
        if target.applied_effort is not None:
            config_overrides.append(
                f"model_reasoning_effort={_toml_str(target.applied_effort)}"
            )

        config_overrides.extend(
            [
                f"mcp_servers.{srv}.command={_toml_str(sandbox.python_executable)}",
                f"mcp_servers.{srv}.args={_toml_str_list(['-m', 'puregamebench_cli.mcp_server'])}",
                f"mcp_servers.{srv}.env.PYTHONPATH={_toml_str(pythonpath)}",
                f"mcp_servers.{srv}.env.PGB_CLI_PUZZLE_FILE={_toml_str(str(sandbox.puzzle_file))}",
                f"mcp_servers.{srv}.env.PGB_CLI_SIDECAR_FILE={_toml_str(str(sandbox.sidecar_file))}",
                f"mcp_servers.{srv}.env.PGB_CLI_META_JSON={_toml_str(sandbox.meta_json)}",
                f"mcp_servers.{srv}.startup_timeout_sec={self.startup_timeout_sec}",
                f"mcp_servers.{srv}.tool_timeout_sec={self.tool_timeout_sec}",
            ]
        )
        if sandbox.allowed_tools:
            config_overrides.append(
                f"mcp_servers.{srv}.enabled_tools={_toml_str_list(sandbox.allowed_tools)}"
            )
            for tool_name in sandbox.allowed_tools:
                config_overrides.append(
                    f"mcp_servers.{srv}.tools.{tool_name}.approval_mode=\"approve\""
                )

        cmd: list[str] = [self.executable]
        for override in config_overrides:
            cmd.extend(["-c", override])

        cmd.extend(
            [
                "exec",
                "--ignore-user-config",
                "--ignore-rules",
                "--skip-git-repo-check",
                "-C",
                str(effective_work_dir),
                "--sandbox",
                "read-only",
            ]
        )
        for feat in CODEX_DISABLED_FEATURES:
            cmd.extend(["--disable", feat])

        cmd.append("--json")
        if target.model:
            cmd.extend(["-m", target.model])
        cmd.append("-")
        return cmd

    def locate_session_log(
        self, sandbox: SandboxConfig, stdout_path: Path
    ) -> Path | None:
        """Extract ``thread_id`` from ``thread.started`` and glob rollout JSONL."""
        del sandbox
        thread_id: str | None = None
        stdout_records, _ = iter_jsonl(stdout_path)
        for rec in stdout_records:
            if rec.get("type") == "thread.started":
                tid = rec.get("thread_id") or rec.get("session_id") or rec.get("id")
                if isinstance(tid, str) and tid.strip():
                    thread_id = tid.strip()
                    break
        if thread_id is None:
            for rec in stdout_records:
                tid = rec.get("thread_id")
                if isinstance(tid, str) and tid.strip():
                    thread_id = tid.strip()
                    break
        if not thread_id:
            return None

        sessions_dir = self._resolve_codex_home() / "sessions"
        if not sessions_dir.is_dir():
            return None

        exact = [
            p
            for p in sorted(sessions_dir.glob(f"**/rollout-*-{thread_id}.jsonl"))
            if p.is_file()
        ]
        if exact:
            exact.sort(key=lambda p: (p.stat().st_mtime, str(p)))
            return exact[-1]

        fallback = [
            p
            for p in sorted(sessions_dir.glob(f"**/*{thread_id}*.jsonl"))
            if p.is_file()
        ]
        if fallback:
            fallback.sort(key=lambda p: (p.stat().st_mtime, str(p)))
            return fallback[-1]
        return None

    def _audit_named_tool(
        self,
        raw_name: str,
        *,
        allowed_tools: Collection[str] | None,
        disallowed_tools: list[str],
    ) -> tuple[bool, str]:
        is_game, norm_name = normalize_tool_name(
            raw_name,
            server_name=self.server_name,
            allowed_tools=allowed_tools,
        )
        if not is_game:
            append_unique(disallowed_tools, raw_name or "unknown_tool")
        return (is_game, norm_name)

    def _audit_stdout_item(
        self,
        item: Mapping[str, Any],
        *,
        allowed_tools: Collection[str] | None,
        disallowed_tools: list[str],
        verified_exec_ids: set[str] | None = None,
        unverified_exec_ids: set[str] | None = None,
        exec_seq: list[int] | None = None,
    ) -> str | None:
        """Audit one Codex ``exec --json`` item; returns error text if ``type=='error'``."""
        item_type = str(item.get("type") or "").strip()
        if not item_type or item_type in (
            "agent_message",
            "message",
            "reasoning",
            "todo_list",
            "plan_update",
        ):
            return None

        if item_type == "error":
            if str(item.get("severity") or "").strip().lower() == "warning":
                return None
            return extract_error_text(item)

        if item_type == "mcp_tool_call":
            raw_name = _combine_mcp_tool_name(item)
            self._audit_named_tool(
                raw_name,
                allowed_tools=allowed_tools,
                disallowed_tools=disallowed_tools,
            )
            return None

        if item_type in ("function_call", "custom_tool_call", "tool_call"):
            if isinstance(item.get("server"), str) and str(item.get("server")).strip():
                raw_name = _combine_mcp_tool_name(item)
            else:
                raw_name = str(item.get("tool") or item.get("name") or item_type).strip()
            if item_type in ("custom_tool_call", "tool_call") and raw_name == "exec":
                raw_script = (
                    item.get("input")
                    if "input" in item
                    else item.get("arguments")
                    if "arguments" in item
                    else item.get("code")
                    if "code" in item
                    else item.get("script")
                )
                script_text, violations = _audit_code_mode_exec_payload(
                    raw_script,
                    server_name=self.server_name,
                    allowed_tools=allowed_tools,
                )
                item_id = str(item.get("call_id") or item.get("id") or "").strip()
                if not item_id and exec_seq is not None:
                    exec_seq[0] += 1
                    item_id = f"__stdout_exec_{exec_seq[0]}"
                if script_text.strip():
                    if verified_exec_ids is not None and item_id:
                        verified_exec_ids.add(item_id)
                    for v in violations:
                        append_unique(disallowed_tools, v)
                elif unverified_exec_ids is not None and item_id:
                    unverified_exec_ids.add(item_id)
                return None
            self._audit_named_tool(
                raw_name,
                allowed_tools=allowed_tools,
                disallowed_tools=disallowed_tools,
            )
            return None

        if item_type in _CODEX_ALWAYS_DISALLOWED_ITEM_TYPES or item_type.endswith("_call"):
            append_unique(disallowed_tools, item_type)
            return None

        return None

    def scan_stdout_violations(
        self,
        stdout_path: Path,
        *,
        allowed_tools: Collection[str] | None,
        start_offset: int = 0,
    ) -> tuple[list[str], int]:
        """Incrementally audit completed Codex ``exec --json`` lines for non-game tools."""
        records, new_offset = read_complete_jsonl_records(stdout_path, start_offset)
        disallowed: list[str] = []
        for rec in records:
            rec_type = str(rec.get("type") or "")
            if rec_type in ("item.started", "item.updated", "item.completed"):
                item = rec.get("item")
                if isinstance(item, Mapping):
                    self._audit_stdout_item(
                        item,
                        allowed_tools=allowed_tools,
                        disallowed_tools=disallowed,
                    )
        return (disallowed, new_offset)

    def scan_session_log_violations(
        self,
        log_path: Path,
        *,
        allowed_tools: Collection[str] | None,
        start_offset: int = 0,
    ) -> tuple[list[str], int]:
        """Incrementally audit completed Codex rollout JSONL lines for tool violations."""
        records, new_offset = read_complete_jsonl_records(log_path, start_offset)
        disallowed: list[str] = []
        for rec in records:
            if str(rec.get("type") or "") != "response_item":
                continue
            payload = rec.get("payload")
            if not isinstance(payload, Mapping):
                continue
            item_type = str(payload.get("type") or "")
            if item_type == "custom_tool_call":
                raw_name = str(payload.get("name") or "custom_tool_call").strip()
                if raw_name == "exec":
                    raw_payload_input = (
                        payload.get("input")
                        if "input" in payload
                        else payload.get("arguments")
                    )
                    script_text, violations = _audit_code_mode_exec_payload(
                        raw_payload_input,
                        server_name=self.server_name,
                        allowed_tools=allowed_tools,
                    )
                    if script_text.strip():
                        for v in violations:
                            append_unique(disallowed, v)
                    else:
                        append_unique(disallowed, "exec:unverifiable_missing_script")
                else:
                    self._audit_named_tool(
                        raw_name,
                        allowed_tools=allowed_tools,
                        disallowed_tools=disallowed,
                    )
            elif item_type == "function_call":
                self._audit_named_tool(
                    str(payload.get("name") or "").strip(),
                    allowed_tools=allowed_tools,
                    disallowed_tools=disallowed,
                )
            elif item_type == "mcp_tool_call":
                self._audit_named_tool(
                    _combine_mcp_tool_name(payload),
                    allowed_tools=allowed_tools,
                    disallowed_tools=disallowed,
                )
            elif item_type in _CODEX_ALWAYS_DISALLOWED_ITEM_TYPES or item_type.endswith("_call"):
                append_unique(disallowed, item_type)
        return (disallowed, new_offset)

    def parse_session(
        self,
        log_path: Path | None,
        stdout_path: Path,
        stderr_path: Path,
        *,
        allowed_tools: Collection[str] | None,
        exit_code: int,
    ) -> ParsedCliSession:
        """Parse Codex rollout JSONL + ``exec --json`` stdout + stderr."""
        disallowed_tools: list[str] = []
        session_id: str | None = None
        reported_model: str | None = None
        cli_version: str | None = None
        error_kind: ErrorKind = "none"
        error_message: str = ""
        error_reset_at: float | None = None
        error_retry_after: float | None = None
        passive_reset_at: float | None = None
        passive_retry_after: float | None = None
        saw_fatal_turn_failed = False

        def _record_reset_hints(obj: Any) -> None:
            nonlocal error_reset_at, error_retry_after
            r_at, r_after = extract_structured_reset_fields(obj)
            if r_at is not None and (error_reset_at is None or r_at > error_reset_at):
                error_reset_at = r_at
            if r_after is not None and (error_retry_after is None or r_after > error_retry_after):
                error_retry_after = r_after

        def _record_structured_error(text: str, *, fatal: bool = False) -> None:
            nonlocal error_kind, error_message, saw_fatal_turn_failed
            if fatal:
                saw_fatal_turn_failed = True
            clean = (text or "").strip()
            candidate = classify_error_text(clean)
            picked = pick_higher_priority_error(error_kind, candidate)
            if picked != error_kind or (fatal and clean) or (not error_message and clean):
                error_kind = picked
                if clean:
                    error_message = clean[:2000]

        # 1. Parse Codex rollout JSONL
        turn_accs: list[_CodexTurnAccumulator] = []
        current_turn: _CodexTurnAccumulator | None = None
        tool_calls_by_id: dict[str, ParsedToolCall] = {}
        rollout_verified_exec_ids: set[str] = set()
        rollout_verified_anon_count = 0

        prev_total: tuple[int, int, int, int] = (0, 0, 0, 0)
        saw_total_token_usage = False
        pending_total_delta: list[int] = [0, 0, 0, 0]
        fallback_rollout_deltas: list[tuple[int | None, tuple[int, int, int, int]]] = []

        def _ensure_turn(ts_ms: int | None) -> _CodexTurnAccumulator:
            nonlocal current_turn
            if current_turn is None or current_turn.saw_tool_output:
                current_turn = _CodexTurnAccumulator()
                turn_accs.append(current_turn)
                if any(pending_total_delta):
                    current_turn.add_tokens(
                        (
                            pending_total_delta[0],
                            pending_total_delta[1],
                            pending_total_delta[2],
                            pending_total_delta[3],
                        )
                    )
                    pending_total_delta[:] = [0, 0, 0, 0]
            current_turn.observe_timestamp(ts_ms)
            return current_turn

        def _apply_total_delta(delta: tuple[int, int, int, int], ts_ms: int | None) -> None:
            if not any(delta):
                return
            if current_turn is not None:
                current_turn.add_tokens(delta)
                current_turn.observe_timestamp(ts_ms)
            elif turn_accs:
                turn_accs[-1].add_tokens(delta)
                turn_accs[-1].observe_timestamp(ts_ms)
            else:
                for i in range(4):
                    pending_total_delta[i] += delta[i]

        log_records, _ = iter_jsonl(log_path)
        for rec in log_records:
            rec_type = str(rec.get("type") or "")
            ts_ms = parse_iso_timestamp_ms(rec.get("timestamp"))
            payload = rec.get("payload")
            payload_map: Mapping[str, Any] = payload if isinstance(payload, Mapping) else {}

            if rec_type == "session_meta":
                sid = payload_map.get("id") or payload_map.get("session_id")
                if session_id is None and isinstance(sid, str) and sid.strip():
                    session_id = sid.strip()
                ver = payload_map.get("cli_version") or payload_map.get("version")
                if cli_version is None and isinstance(ver, str) and ver.strip():
                    cli_version = ver.strip()
                m = payload_map.get("model")
                if reported_model is None and isinstance(m, str) and m.strip():
                    reported_model = m.strip()
                continue

            if rec_type == "turn_context":
                m = payload_map.get("model")
                if isinstance(m, str) and m.strip():
                    reported_model = m.strip()
                if current_turn is not None and current_turn.has_content():
                    current_turn = None
                continue

            if rec_type == "token_usage_record":
                usage_obj = payload_map.get("usage") or payload_map or rec.get("usage")
                if _has_openai_usage(usage_obj):
                    target_idx = len(turn_accs) - 1 if turn_accs else None
                    fallback_rollout_deltas.append(
                        (target_idx, _extract_openai_usage(usage_obj))
                    )
                continue

            if rec_type == "event_msg":
                ev_type = str(payload_map.get("type") or "")
                if ev_type == "token_count":
                    rl_obj = payload_map.get("rate_limits")
                    info = payload_map.get("info")
                    if rl_obj is None and isinstance(info, Mapping):
                        rl_obj = info.get("rate_limits")
                    p_at, p_after = _extract_exhausted_codex_rate_limits(rl_obj)
                    if p_at is not None:
                        passive_reset_at = p_at
                    if p_after is not None:
                        passive_retry_after = p_after
                    if isinstance(info, Mapping):
                        total_usage = info.get("total_token_usage")
                        if _has_openai_usage(total_usage):
                            saw_total_token_usage = True
                            cur_total = _extract_openai_usage(total_usage)
                            if cur_total != prev_total:
                                delta = (
                                    max(0, cur_total[0] - prev_total[0]),
                                    max(0, cur_total[1] - prev_total[1]),
                                    max(0, cur_total[2] - prev_total[2]),
                                    max(0, cur_total[3] - prev_total[3]),
                                )
                                prev_total = (
                                    max(prev_total[0], cur_total[0]),
                                    max(prev_total[1], cur_total[1]),
                                    max(prev_total[2], cur_total[2]),
                                    max(prev_total[3], cur_total[3]),
                                )
                                _apply_total_delta(delta, ts_ms)
                        else:
                            last_usage = info.get("last_token_usage")
                            if _has_openai_usage(last_usage):
                                target_idx = len(turn_accs) - 1 if turn_accs else None
                                fallback_rollout_deltas.append(
                                    (target_idx, _extract_openai_usage(last_usage))
                                )
                elif ev_type == "token_usage_record":
                    usage_obj = payload_map.get("usage") or payload_map
                    if _has_openai_usage(usage_obj):
                        target_idx = len(turn_accs) - 1 if turn_accs else None
                        fallback_rollout_deltas.append(
                            (target_idx, _extract_openai_usage(usage_obj))
                        )
                elif ev_type == "item_completed":
                    ev_item = payload_map.get("item")
                    if isinstance(ev_item, Mapping):
                        ev_itype = str(ev_item.get("type") or "").strip()
                        if ev_itype in ("McpToolCall", "mcp_tool_call"):
                            acc = current_turn if current_turn is not None else _ensure_turn(ts_ms)
                            acc.observe_timestamp(ts_ms)
                            raw_name = _combine_mcp_tool_name(ev_item)
                            call_id = str(ev_item.get("call_id") or ev_item.get("id") or "")
                            tool_input = coerce_tool_input(
                                ev_item.get("arguments")
                                if "arguments" in ev_item
                                else ev_item.get("input")
                            )
                            is_game, norm_name = self._audit_named_tool(
                                raw_name,
                                allowed_tools=allowed_tools,
                                disallowed_tools=disallowed_tools,
                            )
                            inline_res: str | None = None
                            if ev_item.get("result") is not None:
                                inline_res = extract_text_from_value(ev_item.get("result"))
                            elif ev_item.get("output") is not None:
                                inline_res = extract_text_from_value(ev_item.get("output"))
                            tc = acc.add_tool_call(
                                ParsedToolCall(
                                    call_id=call_id,
                                    raw_name=raw_name,
                                    tool_name=norm_name,
                                    is_game_tool=is_game,
                                    input=tool_input,
                                    result=inline_res,
                                )
                            )
                            acc.raw_items.append(dict(ev_item))
                            if call_id:
                                tool_calls_by_id[call_id] = tc
                        elif (
                            ev_itype in _CODEX_ROLLOUT_DISALLOWED_ITEM_TYPES
                            or ev_itype.lower() in _CODEX_ALWAYS_DISALLOWED_ITEM_TYPES
                        ):
                            append_unique(disallowed_tools, ev_itype)
                elif ev_type in ("error", "stream_error"):
                    if str(payload_map.get("severity") or "").strip().lower() != "warning":
                        err_text = extract_error_text(payload_map)
                        _record_structured_error(err_text)
                        _record_reset_hints(payload_map)
                continue

            if rec_type != "response_item" or not payload_map:
                continue

            item_type = str(payload_map.get("type") or "")

            if item_type == "reasoning":
                acc = _ensure_turn(ts_ms)
                reason_text = _extract_reasoning_text(payload_map)
                if reason_text:
                    acc.reasoning_parts.append(reason_text)
                acc.raw_items.append(dict(payload_map))

            elif item_type == "message":
                role = str(payload_map.get("role") or "").strip().lower()
                if role != "assistant":
                    continue
                acc = _ensure_turn(ts_ms)
                msg_text = _extract_assistant_message_text(payload_map)
                if msg_text:
                    acc.text_parts.append(msg_text)
                acc.raw_items.append(dict(payload_map))

            elif item_type == "function_call":
                acc = _ensure_turn(ts_ms)
                raw_name = str(payload_map.get("name") or "").strip()
                call_id = str(payload_map.get("call_id") or payload_map.get("id") or "")
                tool_input = coerce_tool_input(payload_map.get("arguments"))
                is_game, norm_name = self._audit_named_tool(
                    raw_name,
                    allowed_tools=allowed_tools,
                    disallowed_tools=disallowed_tools,
                )
                tc = acc.add_tool_call(
                    ParsedToolCall(
                        call_id=call_id,
                        raw_name=raw_name,
                        tool_name=norm_name,
                        is_game_tool=is_game,
                        input=tool_input,
                    )
                )
                acc.raw_items.append(dict(payload_map))
                if call_id:
                    tool_calls_by_id[call_id] = tc

            elif item_type == "mcp_tool_call":
                acc = _ensure_turn(ts_ms)
                raw_name = _combine_mcp_tool_name(payload_map)
                call_id = str(payload_map.get("call_id") or payload_map.get("id") or "")
                tool_input = coerce_tool_input(
                    payload_map.get("arguments")
                    if "arguments" in payload_map
                    else payload_map.get("input")
                )
                is_game, norm_name = self._audit_named_tool(
                    raw_name,
                    allowed_tools=allowed_tools,
                    disallowed_tools=disallowed_tools,
                )
                inline_res: str | None = None
                if payload_map.get("result") is not None:
                    inline_res = extract_text_from_value(payload_map.get("result"))
                elif payload_map.get("output") is not None:
                    inline_res = extract_text_from_value(payload_map.get("output"))
                tc = acc.add_tool_call(
                    ParsedToolCall(
                        call_id=call_id,
                        raw_name=raw_name,
                        tool_name=norm_name,
                        is_game_tool=is_game,
                        input=tool_input,
                        result=inline_res,
                    )
                )
                acc.raw_items.append(dict(payload_map))
                if call_id:
                    tool_calls_by_id[call_id] = tc

            elif item_type == "custom_tool_call":
                acc = _ensure_turn(ts_ms)
                raw_name = str(payload_map.get("name") or "custom_tool_call").strip()
                call_id = str(payload_map.get("call_id") or payload_map.get("id") or "")
                raw_payload_input = (
                    payload_map.get("input")
                    if "input" in payload_map
                    else payload_map.get("arguments")
                )
                tool_input = coerce_tool_input(raw_payload_input)
                acc.raw_items.append(dict(payload_map))
                if raw_name == "exec":
                    script_text, violations = _audit_code_mode_exec_payload(
                        raw_payload_input,
                        server_name=self.server_name,
                        allowed_tools=allowed_tools,
                    )
                    if script_text.strip():
                        if call_id:
                            rollout_verified_exec_ids.add(call_id)
                        else:
                            rollout_verified_anon_count += 1
                    else:
                        violations = ["exec:unverifiable_missing_script"]
                    if violations:
                        for v in violations:
                            append_unique(disallowed_tools, v)
                        tc = acc.add_tool_call(
                            ParsedToolCall(
                                call_id=call_id,
                                raw_name=raw_name,
                                tool_name=violations[0],
                                is_game_tool=False,
                                input=tool_input,
                            )
                        )
                        if call_id:
                            tool_calls_by_id[call_id] = tc
                else:
                    is_game, norm_name = self._audit_named_tool(
                        raw_name,
                        allowed_tools=allowed_tools,
                        disallowed_tools=disallowed_tools,
                    )
                    tc = acc.add_tool_call(
                        ParsedToolCall(
                            call_id=call_id,
                            raw_name=raw_name,
                            tool_name=norm_name,
                            is_game_tool=is_game,
                            input=tool_input,
                        )
                    )
                    if call_id:
                        tool_calls_by_id[call_id] = tc

            elif item_type in (
                "function_call_output",
                "custom_tool_call_output",
                "mcp_tool_call_output",
            ):
                call_id = str(payload_map.get("call_id") or payload_map.get("id") or "")
                output_text = extract_text_from_value(
                    payload_map.get("output")
                    if "output" in payload_map
                    else payload_map.get("result")
                )
                if call_id and call_id in tool_calls_by_id:
                    tool_calls_by_id[call_id].result = output_text
                if current_turn is not None:
                    current_turn.saw_tool_output = True

            elif item_type in _CODEX_ALWAYS_DISALLOWED_ITEM_TYPES or item_type.endswith("_call"):
                acc = _ensure_turn(ts_ms)
                append_unique(disallowed_tools, item_type)
                call_id = str(payload_map.get("call_id") or payload_map.get("id") or "")
                raw_args = (
                    payload_map.get("action")
                    or payload_map.get("arguments")
                    or payload_map.get("input")
                    or payload_map.get("query")
                )
                tc = acc.add_tool_call(
                    ParsedToolCall(
                        call_id=call_id,
                        raw_name=item_type,
                        tool_name=item_type,
                        is_game_tool=False,
                        input=coerce_tool_input(raw_args),
                    )
                )
                acc.raw_items.append(dict(payload_map))
                if call_id:
                    tool_calls_by_id[call_id] = tc

        # If rollout had no total_token_usage rows, apply fallback per-response records
        if not saw_total_token_usage and fallback_rollout_deltas and turn_accs:
            for target_idx, delta in fallback_rollout_deltas:
                idx = target_idx if target_idx is not None else 0
                if 0 <= idx < len(turn_accs):
                    turn_accs[idx].add_tokens(delta)

        # 2. ALWAYS ALSO scan stdout (`codex exec --json`) for disallowed tools, errors, fallback tokens
        fb_in = fb_cache_r = fb_cache_c = fb_out = 0
        saw_turn_completed = False
        verified_exec_ids: set[str] = set()
        unverified_exec_ids: set[str] = set()
        stdout_exec_seq: list[int] = [0]
        stdout_records, stdout_non_json = iter_jsonl(stdout_path)
        for rec in stdout_records:
            rec_type = str(rec.get("type") or "")

            if rec_type == "thread.started":
                tid = rec.get("thread_id") or rec.get("session_id") or rec.get("id")
                if session_id is None and isinstance(tid, str) and tid.strip():
                    session_id = tid.strip()

            elif rec_type in ("item.started", "item.updated", "item.completed"):
                item = rec.get("item")
                if isinstance(item, Mapping):
                    err_txt = self._audit_stdout_item(
                        item,
                        allowed_tools=allowed_tools,
                        disallowed_tools=disallowed_tools,
                        verified_exec_ids=verified_exec_ids,
                        unverified_exec_ids=unverified_exec_ids,
                        exec_seq=stdout_exec_seq,
                    )
                    if err_txt:
                        _record_structured_error(err_txt)
                        _record_reset_hints(item)

            elif rec_type == "turn.completed":
                saw_turn_completed = True
                usage_val = rec.get("usage")
                if _has_openai_usage(usage_val):
                    u_in, u_cr, u_cc, u_out = _extract_openai_usage(usage_val)
                    fb_in += u_in
                    fb_cache_r += u_cr
                    fb_cache_c += u_cc
                    fb_out += u_out

            elif rec_type == "turn.failed":
                err_text = extract_error_text(rec.get("error"), rec.get("message")) or extract_error_text(rec)
                _record_structured_error(err_text, fatal=True)
                _record_reset_hints(rec)

            elif rec_type == "error":
                err_text = extract_error_text(rec.get("error"), rec.get("message"), rec.get("code")) or extract_error_text(rec)
                _record_structured_error(err_text)
                _record_reset_hints(rec)

        has_rollout = log_path is not None and log_path.is_file()
        pending_unverified = unverified_exec_ids - verified_exec_ids
        if pending_unverified:
            if not has_rollout:
                append_unique(disallowed_tools, "exec:unverifiable_missing_script")
            else:
                unmatched = pending_unverified - rollout_verified_exec_ids
                matched_rollout = (
                    (pending_unverified - unmatched)
                    | (verified_exec_ids & rollout_verified_exec_ids)
                )
                spare_rollout = (
                    len(rollout_verified_exec_ids - matched_rollout)
                    + rollout_verified_anon_count
                )
                if len(unmatched) > spare_rollout:
                    append_unique(disallowed_tools, "exec:unverifiable_missing_script")

        # Clear pure transient "reconnecting..." notice if a subsequent turn.completed succeeded cleanly
        if (
            not saw_fatal_turn_failed
            and saw_turn_completed
            and exit_code == 0
            and error_kind == "cli_error"
            and "reconnecting" in error_message.lower()
        ):
            error_kind = "none"
            error_message = ""

        # Reconcile rollout turns with stdout turn.completed usage if rollout lacked token records
        rollout_total_tokens = sum(
            t.input_tokens + t.output_tokens for t in turn_accs
        )
        if turn_accs and rollout_total_tokens == 0 and (fb_in > 0 or fb_out > 0):
            turn_accs[-1].add_tokens((fb_in, fb_cache_r, fb_cache_c, fb_out))

        turns: list[ParsedCliTurn] = []
        for idx, acc in enumerate(turn_accs):
            stop_reason = acc.stop_reason or ("tool_use" if acc.tool_calls else "end_turn")
            turns.append(
                ParsedCliTurn(
                    turn_index=idx,
                    t_start_epoch_ms=acc.t_start_epoch_ms,
                    t_end_epoch_ms=acc.t_end_epoch_ms,
                    reasoning_excerpt="\n".join(acc.reasoning_parts),
                    assistant_text="\n".join(acc.text_parts),
                    tool_calls=acc.tool_calls,
                    input_tokens=acc.input_tokens,
                    cache_read_tokens=acc.cache_read_tokens,
                    cache_creation_tokens=acc.cache_creation_tokens,
                    output_tokens=acc.output_tokens,
                    stop_reason=stop_reason,
                    raw_assistant_message={"items": acc.raw_items}
                    if acc.raw_items
                    else None,
                )
            )

        # 3. Non-zero exit or generic structured error enrichment via stderr
        stderr_text = read_text_safe(stderr_path)
        if error_kind == "cli_error" and stderr_text:
            refined = classify_error_text(f"{error_message}\n{stderr_text}")
            if pick_higher_priority_error(error_kind, refined) != error_kind:
                error_kind = refined
                error_message = f"{error_message}\n{stderr_text}".strip()[:2000]
        elif exit_code != 0 and error_kind == "none":
            combined = stderr_text or "\n".join(stdout_non_json).strip()
            if not combined:
                combined = f"Codex CLI exited with code {exit_code}"
            error_kind = classify_error_text(combined)
            error_message = combined[:2000]

        final_reset_at: float | None = None
        final_retry_after: float | None = None
        if error_kind in ("quota_exhausted", "rate_limited"):
            final_reset_at = error_reset_at if error_reset_at is not None else passive_reset_at
            final_retry_after = (
                error_retry_after if error_retry_after is not None else passive_retry_after
            )

        return ParsedCliSession(
            backend=self.backend_name,
            session_id=session_id,
            log_path=str(log_path) if log_path is not None and log_path.is_file() else None,
            reported_model=reported_model,
            turns=turns,
            disallowed_tools=disallowed_tools,
            error_kind=error_kind,
            error_message=error_message,
            reset_at_epoch_sec=final_reset_at,
            retry_after_sec=final_retry_after,
            fallback_input_tokens=fb_in,
            fallback_cache_read_tokens=fb_cache_r,
            fallback_cache_creation_tokens=fb_cache_c,
            fallback_output_tokens=fb_out,
            cli_version=cli_version,
        )

    def doctor_check(self) -> dict[str, Any]:
        """Zero-token check: binary, ``--version``, ``exec --help``, and ``features list``."""
        resolved = resolve_executable(self.executable)
        report: dict[str, Any] = {
            "backend": self.backend_name,
            "executable": self.executable,
            "resolved_path": resolved,
            "installed": resolved is not None,
            "version": None,
            "ok": False,
            "flags": {},
            "disabled_features_total": len(CODEX_DISABLED_FEATURES),
            "known_features_matched": 0,
            "missing_features": [],
            "warnings": [],
            "errors": [],
        }
        if resolved is None:
            report["errors"].append(f"Executable not found: {self.executable}")
            return report

        ver_rc, ver_out, ver_err, ver_exc = run_probe_command([resolved, "--version"])
        if ver_exc is not None:
            report["errors"].append(f"--version probe failed: {ver_exc}")
        elif ver_rc != 0:
            report["errors"].append(
                f"--version exited with {ver_rc}: {(ver_err or ver_out).strip()[:300]}"
            )
        else:
            lines = [ln.strip() for ln in ver_out.splitlines() if ln.strip()]
            report["version"] = lines[0] if lines else None

        help_rc, help_out, help_err, help_exc = run_probe_command(
            [resolved, "exec", "--help"]
        )
        if help_exc is not None:
            report["errors"].append(f"exec --help probe failed: {help_exc}")
        elif help_rc != 0:
            report["errors"].append(
                f"exec --help exited with {help_rc}: {(help_err or help_out).strip()[:300]}"
            )
        else:
            help_text = f"{help_out}\n{help_err}"
            flags = {flag: (flag in help_text) for flag in _CODEX_REQUIRED_EXEC_FLAGS}
            missing_req = [
                f for f in _CODEX_REQUIRED_EXEC_FLAGS if not flags.get(f, False)
            ]
            if missing_req:
                report["errors"].append(
                    f"Missing required Codex exec flags: {', '.join(missing_req)}"
                )
            report["flags"] = flags

        feat_rc, feat_out, feat_err, feat_exc = run_probe_command(
            [resolved, "features", "list"]
        )
        if feat_exc is not None:
            report["warnings"].append(f"features list probe failed: {feat_exc}")
        elif feat_rc != 0:
            report["warnings"].append(
                f"features list exited with {feat_rc}: {(feat_err or feat_out).strip()[:300]}"
            )
        else:
            listed = {
                ln.split()[0]
                for ln in feat_out.splitlines()
                if ln.strip()
            }
            missing_feats = [f for f in CODEX_DISABLED_FEATURES if f not in listed]
            report["known_features_matched"] = len(CODEX_DISABLED_FEATURES) - len(
                missing_feats
            )
            report["missing_features"] = missing_feats
            if missing_feats:
                report["warnings"].append(
                    f"Some disabled features were not in `codex features list`: "
                    f"{', '.join(missing_feats)}"
                )

        report["ok"] = bool(report["installed"] and not report["errors"])
        return report
