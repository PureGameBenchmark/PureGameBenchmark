"""Official Claude Code CLI backend adapter and native session JSONL parser."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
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
    AGENT_CLAUDE,
    BackendName,
    CliTarget,
    LLM_TYPE_CLAUDE_CODE,
    normalize_tool_name,
)
from puregamebench_cli.prompt import system_prompt_for_backend
from puregamebench_cli.rate_limit import extract_structured_reset_fields

_CLAUDE_MCP_FILENAME = "game-mcp.json"

_CLAUDE_REQUIRED_FLAGS: tuple[str, ...] = (
    "--print",
    "--system-prompt",
    "--strict-mcp-config",
    "--mcp-config",
    "--tools",
    "--disable-slash-commands",
    "--setting-sources",
    "--allowedTools",
    "--permission-prompts",
    "--no-chrome",
    "--output-format",
    "--verbose",
    "--session-id",
    "--model",
    "--effort",
)


def _has_anthropic_usage(usage: Any) -> bool:
    if not isinstance(usage, Mapping):
        return False
    return any(
        isinstance(usage.get(k), (int, float)) and not isinstance(usage.get(k), bool)
        for k in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
    )


def _anthropic_tokens(usage: Mapping[str, Any]) -> tuple[int, int, int, int]:
    raw_in = int_val(usage.get("input_tokens"))
    cache_read = int_val(usage.get("cache_read_input_tokens"))
    cache_creation = int_val(usage.get("cache_creation_input_tokens"))
    output = int_val(usage.get("output_tokens"))
    return (raw_in + cache_read + cache_creation, cache_read, cache_creation, output)


def _encode_claude_cwd_candidates(work_dir: Path) -> list[str]:
    paths: list[str] = [str(work_dir)]
    try:
        resolved = str(work_dir.resolve())
        if resolved not in paths:
            paths.append(resolved)
    except OSError:
        pass
    candidates: list[str] = []
    for raw in paths:
        for encoded in (
            re.sub(r"[^A-Za-z0-9-]", "-", raw),
            raw.replace(os.sep, "-").replace("/", "-"),
        ):
            if encoded and encoded not in candidates:
                candidates.append(encoded)
    return candidates


@dataclass
class _ClaudeTurnAccumulator:
    msg_id: str
    model: str | None = None
    t_start_epoch_ms: int | None = None
    t_end_epoch_ms: int | None = None
    thinking_parts: list[str] = field(default_factory=list)
    text_parts: list[str] = field(default_factory=list)
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    tool_call_index_by_id: dict[str, int] = field(default_factory=dict)
    merged_content: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] | None = None
    stop_reason: str = ""

    def observe_timestamp(self, ts_ms: int | None) -> None:
        if ts_ms is None:
            return
        if self.t_start_epoch_ms is None or ts_ms < self.t_start_epoch_ms:
            self.t_start_epoch_ms = ts_ms
        if self.t_end_epoch_ms is None or ts_ms > self.t_end_epoch_ms:
            self.t_end_epoch_ms = ts_ms

    def add_tool_call(self, tc: ParsedToolCall) -> None:
        if tc.call_id and tc.call_id in self.tool_call_index_by_id:
            idx = self.tool_call_index_by_id[tc.call_id]
            existing = self.tool_calls[idx]
            if not existing.input and tc.input:
                self.tool_calls[idx] = tc
            return
        if tc.call_id:
            self.tool_call_index_by_id[tc.call_id] = len(self.tool_calls)
        self.tool_calls.append(tc)


class ClaudeCodeBackend:
    """Official Claude Code CLI backend (``claude -p --output-format stream-json``)."""

    backend_name: BackendName = "claude"
    llm_type: str = LLM_TYPE_CLAUDE_CODE
    agent: str = AGENT_CLAUDE

    def __init__(
        self,
        *,
        executable: str | None = None,
        use_system_prompt_file: bool = True,
        permission_mode: str | None = None,
        claude_home: Path | str | None = None,
        server_name: str = "game",
    ) -> None:
        self.executable: str = (executable or "claude").strip() or "claude"
        self.use_system_prompt_file: bool = bool(use_system_prompt_file)
        self.permission_mode: str | None = (
            permission_mode.strip() if isinstance(permission_mode, str) and permission_mode.strip() else None
        )
        self.claude_home: Path | None = (
            Path(claude_home) if claude_home is not None else None
        )
        self.server_name: str = server_name

    def _resolve_claude_home(self) -> Path:
        if self.claude_home is not None:
            return self.claude_home
        env_dir = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
        if env_dir:
            return Path(env_dir)
        return Path.home() / ".claude"

    def _mcp_config_path(self, sandbox: SandboxConfig) -> Path:
        return sandbox.private_dir / _CLAUDE_MCP_FILENAME

    def prepare_sandbox(self, sandbox: SandboxConfig, target: CliTarget) -> Path:
        """Write exact Claude ``benchmark.md`` and ``0o600`` ``private/game-mcp.json``."""
        del target
        sandbox.work_dir.mkdir(parents=True, exist_ok=True)
        sandbox.private_dir.mkdir(parents=True, exist_ok=True)
        sandbox.benchmark_md.parent.mkdir(parents=True, exist_ok=True)

        prompt_text = system_prompt_for_backend("claude")
        sandbox.benchmark_md.write_text(prompt_text, encoding="utf-8")

        pythonpath = build_mcp_pythonpath(sandbox.repo_root)
        mcp_payload = {
            "mcpServers": {
                self.server_name: {
                    "command": sandbox.python_executable,
                    "args": ["-m", "puregamebench_cli.mcp_server"],
                    "env": {
                        "PYTHONPATH": pythonpath,
                        "PGB_CLI_PUZZLE_FILE": str(sandbox.puzzle_file),
                        "PGB_CLI_SIDECAR_FILE": str(sandbox.sidecar_file),
                        "PGB_CLI_META_JSON": sandbox.meta_json,
                    },
                }
            }
        }
        mcp_path = self._mcp_config_path(sandbox)
        fd = os.open(mcp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(mcp_payload, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
        finally:
            os.chmod(mcp_path, 0o600)

        return sandbox.work_dir

    def build_command(self, sandbox: SandboxConfig, target: CliTarget) -> list[str]:
        """Build the isolated non-interactive Claude Code CLI command."""
        cmd: list[str] = [self.executable, "-p"]
        if self.use_system_prompt_file:
            cmd.extend(["--system-prompt-file", str(sandbox.benchmark_md)])
        else:
            prompt_text = (
                sandbox.benchmark_md.read_text(encoding="utf-8")
                if sandbox.benchmark_md.is_file()
                else system_prompt_for_backend("claude")
            )
            cmd.extend(["--system-prompt", prompt_text])

        cmd.extend(
            [
                "--strict-mcp-config",
                "--mcp-config",
                str(self._mcp_config_path(sandbox)),
                "--tools",
                "",
                "--disable-slash-commands",
                "--setting-sources",
                "",
                "--allowedTools",
                f"mcp__{self.server_name}__*",
                "--permission-prompts",
                "none",
            ]
        )
        if self.permission_mode is not None:
            cmd.extend(["--permission-mode", self.permission_mode])

        cmd.extend(
            [
                "--no-chrome",
                "--output-format",
                "stream-json",
                "--verbose",
                "--session-id",
                sandbox.session_uuid,
            ]
        )
        if target.model:
            cmd.extend(["--model", target.model])
        if target.applied_effort is not None:
            cmd.extend(["--effort", target.applied_effort])
        return cmd

    def locate_session_log(
        self, sandbox: SandboxConfig, stdout_path: Path
    ) -> Path | None:
        """Locate ``<claude_home>/projects/<encoded-cwd>/<session_id>.jsonl``."""
        session_ids: list[str] = []
        if sandbox.session_uuid:
            append_unique(session_ids, sandbox.session_uuid)

        stdout_records, _ = iter_jsonl(stdout_path)
        for rec in stdout_records:
            for key in ("session_id", "sessionId"):
                val = rec.get(key)
                if isinstance(val, str) and val.strip():
                    append_unique(session_ids, val.strip())

        if not session_ids:
            return None

        projects_dir = self._resolve_claude_home() / "projects"
        if not projects_dir.is_dir():
            return None

        encoded_dirs = _encode_claude_cwd_candidates(sandbox.work_dir)
        for sid in session_ids:
            for enc in encoded_dirs:
                direct = projects_dir / enc / f"{sid}.jsonl"
                if direct.is_file():
                    return direct

        for sid in session_ids:
            matches = [p for p in sorted(projects_dir.glob(f"*/{sid}.jsonl")) if p.is_file()]
            if matches:
                matches.sort(key=lambda p: (p.stat().st_mtime, str(p)))
                return matches[-1]
            root_match = projects_dir / f"{sid}.jsonl"
            if root_match.is_file():
                return root_match

        return None

    def _audit_tool_block(
        self,
        block: Mapping[str, Any],
        *,
        allowed_tools: Collection[str] | None,
        disallowed_tools: list[str],
    ) -> ParsedToolCall:
        block_type = str(block.get("type") or "")
        raw_name = str(block.get("name") or "").strip()
        call_id = str(block.get("id") or "")
        tool_input = coerce_tool_input(block.get("input"))
        if block_type == "server_tool_use":
            label = raw_name or "server_tool_use"
            append_unique(disallowed_tools, label)
            return ParsedToolCall(
                call_id=call_id,
                raw_name=label,
                tool_name=label,
                is_game_tool=False,
                input=tool_input,
            )

        is_game, norm_name = normalize_tool_name(
            raw_name,
            server_name=self.server_name,
            allowed_tools=allowed_tools,
        )
        if not is_game:
            append_unique(disallowed_tools, raw_name or "unknown_tool")
        return ParsedToolCall(
            call_id=call_id,
            raw_name=raw_name,
            tool_name=norm_name,
            is_game_tool=is_game,
            input=tool_input,
        )

    def parse_session(
        self,
        log_path: Path | None,
        stdout_path: Path,
        stderr_path: Path,
        *,
        allowed_tools: Collection[str] | None,
        exit_code: int,
    ) -> ParsedCliSession:
        """Parse Claude Code native JSONL + ``stream-json`` stdout + stderr."""
        disallowed_tools: list[str] = []
        session_id: str | None = None
        reported_model: str | None = None
        cli_version: str | None = None
        error_kind: ErrorKind = "none"
        error_message: str = ""
        error_msg_is_synthetic = False
        error_reset_at: float | None = None
        error_retry_after: float | None = None
        passive_reset_at: float | None = None
        passive_retry_after: float | None = None

        def _record_reset_hints(obj: Any, *, passive: bool = False) -> None:
            nonlocal error_reset_at, error_retry_after, passive_reset_at, passive_retry_after
            r_at, r_after = extract_structured_reset_fields(obj)
            if passive:
                if r_at is not None and (passive_reset_at is None or r_at > passive_reset_at):
                    passive_reset_at = r_at
                if r_after is not None and (passive_retry_after is None or r_after > passive_retry_after):
                    passive_retry_after = r_after
            else:
                if r_at is not None and (error_reset_at is None or r_at > error_reset_at):
                    error_reset_at = r_at
                if r_after is not None and (error_retry_after is None or r_after > error_retry_after):
                    error_retry_after = r_after

        def _record_structured_error(text: str, *, synthetic: bool = False) -> None:
            nonlocal error_kind, error_message, error_msg_is_synthetic
            clean = (text or "").strip()
            candidate = classify_error_text(clean)
            picked = pick_higher_priority_error(error_kind, candidate)
            if picked != error_kind:
                error_kind = picked
                if clean:
                    error_message = clean[:2000]
                    error_msg_is_synthetic = synthetic
            elif clean and (not error_message or (error_msg_is_synthetic and not synthetic)):
                error_message = clean[:2000]
                error_msg_is_synthetic = synthetic

        def _handle_rate_limit_event(rec_obj: Mapping[str, Any]) -> None:
            info_obj = rec_obj.get("rate_limit_info")
            info = info_obj if isinstance(info_obj, Mapping) else rec_obj
            status = str(info.get("status") or "").strip().lower()
            overage = str(info.get("overageStatus") or info.get("overage_status") or "").strip().lower()
            if status in ("rejected", "rate_limited", "blocked", "exceeded", "limit_reached"):
                _record_reset_hints(rec_obj, passive=False)
                rl_type = str(info.get("rateLimitType") or info.get("rate_limit_type") or "").strip().lower()
                is_window = any(
                    tok in rl_type
                    for tok in ("five_hour", "5_hour", "seven_day", "weekly", "session", "monthly", "overage")
                ) or overage == "rejected"
                msg = extract_error_text(info.get("message"), rec_obj.get("message"))
                if msg:
                    _record_structured_error(msg, synthetic=False)
                else:
                    synth = (
                        f"Claude usage limit rejected ({rl_type or status})"
                        if is_window
                        else f"Claude rate_limit rejected ({rl_type or status})"
                    )
                    _record_structured_error(synth, synthetic=True)
            else:
                _record_reset_hints(rec_obj, passive=True)

        # 1. Parse native session JSONL log when present
        turn_order: list[str] = []
        turn_map: dict[str, _ClaudeTurnAccumulator] = {}
        tool_results_by_id: dict[str, str] = {}
        anon_seq = 0

        log_records, _ = iter_jsonl(log_path)
        for rec in log_records:
            for key in ("sessionId", "session_id"):
                val = rec.get(key)
                if session_id is None and isinstance(val, str) and val.strip():
                    session_id = val.strip()
            if cli_version is None:
                ver = rec.get("version") or rec.get("claude_code_version")
                if isinstance(ver, str) and ver.strip():
                    cli_version = ver.strip()

            rec_type = str(rec.get("type") or "")
            ts_ms = parse_iso_timestamp_ms(rec.get("timestamp"))

            if rec_type == "rate_limit_event":
                _handle_rate_limit_event(rec)
                continue

            if rec_type == "error":
                err_text = extract_error_text(
                    rec.get("error"), rec.get("message"), rec.get("code")
                ) or extract_error_text(rec)
                _record_structured_error(err_text)
                _record_reset_hints(rec, passive=False)
                continue

            if rec_type == "result":
                if rec.get("is_error") is True or str(rec.get("subtype") or "").lower().startswith("error"):
                    err_text = extract_error_text(
                        rec.get("result"),
                        rec.get("error"),
                        rec.get("errors"),
                        rec.get("message"),
                        rec.get("subtype"),
                    )
                    _record_structured_error(err_text)
                    _record_reset_hints(rec, passive=False)
                continue

            if rec_type == "user":
                msg = rec.get("message")
                if isinstance(msg, Mapping):
                    content = msg.get("content")
                    if isinstance(content, list):
                        for blk in content:
                            if isinstance(blk, Mapping) and blk.get("type") == "tool_result":
                                tid = str(blk.get("tool_use_id") or "")
                                if tid:
                                    tool_results_by_id[tid] = extract_text_from_value(
                                        blk.get("content")
                                    )
                continue

            if rec_type != "assistant":
                continue

            msg = rec.get("message")
            if not isinstance(msg, Mapping):
                continue

            if rec.get("isApiErrorMessage") is True:
                err_text = extract_error_text(
                    rec.get("error"), msg.get("content"), rec.get("message")
                )
                _record_structured_error(err_text)
                _record_reset_hints(rec, passive=False)
                content_check = msg.get("content")
                has_tool_use = isinstance(content_check, list) and any(
                    isinstance(b, Mapping) and b.get("type") in ("tool_use", "server_tool_use")
                    for b in content_check
                )
                if not has_tool_use:
                    continue

            msg_id_raw = msg.get("id")
            if isinstance(msg_id_raw, str) and msg_id_raw.strip():
                msg_id = msg_id_raw.strip()
            else:
                anon_seq += 1
                msg_id = f"__anon_{anon_seq}"

            acc = turn_map.get(msg_id)
            if acc is None:
                acc = _ClaudeTurnAccumulator(msg_id=msg_id)
                turn_map[msg_id] = acc
                turn_order.append(msg_id)

            acc.observe_timestamp(ts_ms)

            model_val = msg.get("model")
            if isinstance(model_val, str) and model_val.strip():
                acc.model = model_val.strip()
                if reported_model is None:
                    reported_model = acc.model

            stop_val = msg.get("stop_reason")
            if isinstance(stop_val, str) and stop_val.strip():
                acc.stop_reason = stop_val.strip()

            usage_val = msg.get("usage")
            if _has_anthropic_usage(usage_val):
                acc.usage = dict(usage_val)

            content = msg.get("content")
            if isinstance(content, str):
                text = content.strip()
                if text:
                    acc.text_parts.append(text)
                    acc.merged_content.append({"type": "text", "text": content})
            elif isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, Mapping):
                        continue
                    blk_dict = dict(blk)
                    acc.merged_content.append(blk_dict)
                    btype = str(blk.get("type") or "")
                    if btype == "thinking":
                        think_text = str(blk.get("thinking") or blk.get("text") or "").strip()
                        if think_text and (
                            not acc.thinking_parts or acc.thinking_parts[-1] != think_text
                        ):
                            acc.thinking_parts.append(think_text)
                    elif btype == "text":
                        txt = str(blk.get("text") or "").strip()
                        if txt:
                            acc.text_parts.append(txt)
                    elif btype in ("tool_use", "server_tool_use"):
                        tc = self._audit_tool_block(
                            blk,
                            allowed_tools=allowed_tools,
                            disallowed_tools=disallowed_tools,
                        )
                        acc.add_tool_call(tc)

        turns: list[ParsedCliTurn] = []
        for idx, msg_id in enumerate(turn_order):
            acc = turn_map[msg_id]
            for tc in acc.tool_calls:
                if tc.call_id and tc.call_id in tool_results_by_id:
                    tc.result = tool_results_by_id[tc.call_id]

            in_tok = cache_r = cache_c = out_tok = 0
            if acc.usage is not None:
                in_tok, cache_r, cache_c, out_tok = _anthropic_tokens(acc.usage)

            raw_msg: dict[str, Any] = {
                "id": acc.msg_id,
                "role": "assistant",
                "model": acc.model,
                "content": acc.merged_content,
                "stop_reason": acc.stop_reason or None,
                "usage": acc.usage,
            }
            turns.append(
                ParsedCliTurn(
                    turn_index=idx,
                    t_start_epoch_ms=acc.t_start_epoch_ms,
                    t_end_epoch_ms=acc.t_end_epoch_ms,
                    reasoning_excerpt="\n".join(acc.thinking_parts),
                    assistant_text="\n".join(acc.text_parts),
                    tool_calls=acc.tool_calls,
                    input_tokens=in_tok,
                    cache_read_tokens=cache_r,
                    cache_creation_tokens=cache_c,
                    output_tokens=out_tok,
                    stop_reason=acc.stop_reason,
                    raw_assistant_message=raw_msg,
                )
            )

        # 2. ALWAYS ALSO scan stream-json stdout for disallowed tools, errors, metadata, fallback tokens
        fb_in = fb_cache_r = fb_cache_c = fb_out = 0
        has_result_usage = False
        stdout_usage_by_msg_id: dict[str, dict[str, Any]] = {}
        stdout_anon_seq = 0

        stdout_records, stdout_non_json = iter_jsonl(stdout_path)
        for rec in stdout_records:
            for key in ("session_id", "sessionId"):
                val = rec.get(key)
                if session_id is None and isinstance(val, str) and val.strip():
                    session_id = val.strip()

            rec_type = str(rec.get("type") or "")

            if rec_type == "system":
                if reported_model is None:
                    m = rec.get("model")
                    if isinstance(m, str) and m.strip():
                        reported_model = m.strip()
                if cli_version is None:
                    ver = rec.get("claude_code_version") or rec.get("version")
                    if isinstance(ver, str) and ver.strip():
                        cli_version = ver.strip()

            elif rec_type == "assistant":
                msg = rec.get("message")
                if isinstance(msg, Mapping):
                    if reported_model is None:
                        m = msg.get("model")
                        if isinstance(m, str) and m.strip():
                            reported_model = m.strip()
                    if rec.get("isApiErrorMessage") is True:
                        err_text = extract_error_text(
                            rec.get("error"), msg.get("content")
                        )
                        _record_structured_error(err_text)
                        _record_reset_hints(rec, passive=False)

                    content = msg.get("content")
                    if isinstance(content, list):
                        for blk in content:
                            if isinstance(blk, Mapping) and blk.get("type") in (
                                "tool_use",
                                "server_tool_use",
                            ):
                                self._audit_tool_block(
                                    blk,
                                    allowed_tools=allowed_tools,
                                    disallowed_tools=disallowed_tools,
                                )

                    usage_val = msg.get("usage")
                    if _has_anthropic_usage(usage_val):
                        mid = msg.get("id")
                        if isinstance(mid, str) and mid.strip():
                            key_id = mid.strip()
                        else:
                            stdout_anon_seq += 1
                            key_id = f"__stdout_anon_{stdout_anon_seq}"
                        stdout_usage_by_msg_id[key_id] = dict(usage_val)

            elif rec_type == "stream_event":
                ev = rec.get("event")
                if isinstance(ev, Mapping):
                    cb = ev.get("content_block")
                    if isinstance(cb, Mapping) and cb.get("type") in (
                        "tool_use",
                        "server_tool_use",
                    ):
                        self._audit_tool_block(
                            cb,
                            allowed_tools=allowed_tools,
                            disallowed_tools=disallowed_tools,
                        )

            elif rec_type == "result":
                if reported_model is None:
                    model_usage = rec.get("modelUsage")
                    if isinstance(model_usage, Mapping) and model_usage:
                        first_model = next(iter(model_usage.keys()))
                        if isinstance(first_model, str) and first_model.strip():
                            reported_model = first_model.strip()

                denials = rec.get("permission_denials")
                if isinstance(denials, list):
                    for denial in denials:
                        if isinstance(denial, Mapping):
                            d_name = str(denial.get("tool_name") or denial.get("name") or "").strip()
                            if d_name:
                                is_game, _ = normalize_tool_name(
                                    d_name,
                                    server_name=self.server_name,
                                    allowed_tools=allowed_tools,
                                )
                                if not is_game:
                                    append_unique(disallowed_tools, d_name)

                usage_val = rec.get("usage")
                if _has_anthropic_usage(usage_val):
                    fb_in, fb_cache_r, fb_cache_c, fb_out = _anthropic_tokens(usage_val)
                    has_result_usage = True

                is_err = (
                    rec.get("is_error") is True
                    or str(rec.get("subtype") or "").lower().startswith("error")
                    or bool(rec.get("error"))
                )
                if is_err:
                    err_text = extract_error_text(
                        rec.get("result"),
                        rec.get("error"),
                        rec.get("errors"),
                        rec.get("message"),
                        rec.get("subtype"),
                    )
                    _record_structured_error(err_text)
                    _record_reset_hints(rec, passive=False)

            elif rec_type == "rate_limit_event":
                _handle_rate_limit_event(rec)

            elif rec_type == "error":
                err_text = extract_error_text(
                    rec.get("error"), rec.get("message"), rec.get("code")
                ) or extract_error_text(rec)
                _record_structured_error(err_text)
                _record_reset_hints(rec, passive=False)

        if not has_result_usage and stdout_usage_by_msg_id:
            for u in stdout_usage_by_msg_id.values():
                u_in, u_cr, u_cc, u_out = _anthropic_tokens(u)
                fb_in += u_in
                fb_cache_r += u_cr
                fb_cache_c += u_cc
                fb_out += u_out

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
                combined = f"Claude CLI exited with code {exit_code}"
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

    def scan_stdout_violations(
        self,
        stdout_path: Path,
        *,
        allowed_tools: Collection[str] | None,
        start_offset: int = 0,
    ) -> tuple[list[str], int]:
        """Incrementally audit completed Claude ``stream-json`` lines for non-game tools."""
        records, new_offset = read_complete_jsonl_records(stdout_path, start_offset)
        disallowed: list[str] = []
        for rec in records:
            rec_type = str(rec.get("type") or "")
            if rec_type == "assistant":
                msg = rec.get("message")
                content = msg.get("content") if isinstance(msg, Mapping) else None
                if isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, Mapping) and blk.get("type") in (
                            "tool_use",
                            "server_tool_use",
                        ):
                            self._audit_tool_block(
                                blk,
                                allowed_tools=allowed_tools,
                                disallowed_tools=disallowed,
                            )
            elif rec_type == "stream_event":
                ev = rec.get("event")
                cb = ev.get("content_block") if isinstance(ev, Mapping) else None
                if isinstance(cb, Mapping) and cb.get("type") in (
                    "tool_use",
                    "server_tool_use",
                ):
                    self._audit_tool_block(
                        cb,
                        allowed_tools=allowed_tools,
                        disallowed_tools=disallowed,
                    )
            elif rec_type == "result":
                denials = rec.get("permission_denials")
                if isinstance(denials, list):
                    for denial in denials:
                        if isinstance(denial, Mapping):
                            d_name = str(
                                denial.get("tool_name") or denial.get("name") or ""
                            ).strip()
                            if d_name:
                                is_game, _ = normalize_tool_name(
                                    d_name,
                                    server_name=self.server_name,
                                    allowed_tools=allowed_tools,
                                )
                                if not is_game:
                                    append_unique(disallowed, d_name)
        return (disallowed, new_offset)

    def doctor_check(self) -> dict[str, Any]:
        """Zero-token check: binary resolution, ``--version``, and ``--help`` flags."""
        resolved = resolve_executable(self.executable)
        report: dict[str, Any] = {
            "backend": self.backend_name,
            "executable": self.executable,
            "resolved_path": resolved,
            "installed": resolved is not None,
            "version": None,
            "ok": False,
            "flags": {},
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

        help_rc, help_out, help_err, help_exc = run_probe_command([resolved, "--help"])
        if help_exc is not None:
            report["errors"].append(f"--help probe failed: {help_exc}")
        elif help_rc != 0:
            report["errors"].append(
                f"--help exited with {help_rc}: {(help_err or help_out).strip()[:300]}"
            )
        else:
            help_text = f"{help_out}\n{help_err}"
            flags: dict[str, bool] = {}
            for flag in _CLAUDE_REQUIRED_FLAGS:
                flags[flag] = flag in help_text

            literal_spf = "--system-prompt-file" in help_text
            shorthand_spf = "--system-prompt[-file]" in help_text
            flags["--system-prompt-file"] = literal_spf or shorthand_spf
            flags["--permission-mode"] = "--permission-mode" in help_text
            if not literal_spf and shorthand_spf:
                report["warnings"].append(
                    "--help mentions --system-prompt[-file] shorthand instead of "
                    "listing --system-prompt-file explicitly."
                )
            missing_req = [
                f for f in _CLAUDE_REQUIRED_FLAGS if not flags.get(f, False)
            ]
            if missing_req:
                report["errors"].append(
                    f"Missing required Claude CLI flags: {', '.join(missing_req)}"
                )
            report["flags"] = flags

        report["ok"] = bool(report["installed"] and not report["errors"])
        return report
