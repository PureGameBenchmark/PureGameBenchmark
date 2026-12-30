"""Zero-dependency Python Stdio MCP (JSON-RPC 2.0) wrapper over ``V2GameAdapter``."""
from __future__ import annotations

from collections.abc import Mapping
import copy
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback
from typing import Any, TextIO

from puregamebench.core.protocol import PuzzleSpec, TerminalReason
from puregamebench.core.registry import GameRegistry
from puregamebench.v2.adapters import (
    V2GameAdapter,
    _ARG_KEY_ALIASES,
    _BATCH_ARG_KEYS,
    _V2_TO_V1_ACTION,
)
from puregamebench.v2.protocol import PlanAction, PlanExecutionResult, V2_MAX_STEPS_PER_LEVEL

from puregamebench_cli.sidecar import SidecarWriter, read_sidecar

DEFAULT_PROTOCOL_VERSION: str = "2024-11-05"
SERVER_NAME: str = "puregamebench-game"
SERVER_VERSION: str = "2.0.0"


def _render_rich_str(renderable: Any) -> str:
    if isinstance(renderable, str):
        return renderable
    markup = getattr(renderable, "markup", None)
    if isinstance(markup, str):
        return markup
    from rich.console import Console

    console = Console(force_terminal=True, width=120, record=True)
    with console.capture() as capture:
        console.print(renderable, end="")
    return capture.get()


def _format_action_label(name: str, arguments: dict[str, Any]) -> str:
    if not arguments:
        return f"{name}()"
    args_str = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
    return f"{name}({args_str})"


def _summarize_feedback(text: str, maxlen: int = 300) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return ""
    first_line = stripped.splitlines()[0].strip()
    if len(first_line) > maxlen:
        return first_line[: maxlen - 3] + "..."
    return first_line


def _combine_plan_feedback(plan_res: PlanExecutionResult) -> str:
    if not plan_res.steps:
        parts = list(plan_res.notices)
        return "\n".join(parts) if parts else "No steps remaining."
    if len(plan_res.steps) == 1:
        text = str(plan_res.steps[0].feedback or "")
    else:
        headers = [
            _summarize_feedback(str(step.feedback or ""), maxlen=500)
            for step in plan_res.steps[:-1]
        ]
        last_fb = str(plan_res.steps[-1].feedback or "")
        lines = [h for h in headers if h]
        lines.append(last_fb)
        text = "\n".join(lines)
    if plan_res.notices:
        text = f"{text}\n" + "\n".join(plan_res.notices)
    return text


def _jsonrpc_result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _jsonrpc_error(
    msg_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


def _tool_text_result(text: str, *, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    if raw_args is None:
        return ({}, None)
    if isinstance(raw_args, dict):
        return (copy.deepcopy(raw_args), None)
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return ({}, None)
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return (None, f"Invalid JSON string for tool arguments: {exc}")
        if not isinstance(parsed, dict):
            return (
                None,
                f"Invalid tool arguments: expected JSON object, got {type(parsed).__name__}.",
            )
        return (parsed, None)
    return (
        None,
        f"Invalid tool arguments: expected object, got {type(raw_args).__name__}.",
    )


def _strip_schema_descriptions(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_schema_descriptions(v)
            for k, v in obj.items()
            if k != "description"
        }
    if isinstance(obj, list):
        return [_strip_schema_descriptions(v) for v in obj]
    return obj


def _expandable_batch_key(game_id: str, v2_tool_name: str) -> str | None:
    v1_name = _V2_TO_V1_ACTION.get((game_id, v2_tool_name), v2_tool_name)
    if (game_id, v1_name) == ("klotski", "move"):
        return "moves"
    batch_key = _BATCH_ARG_KEYS.get((game_id, v1_name))
    if batch_key is None:
        return None
    alias = _ARG_KEY_ALIASES.get((game_id, v1_name))
    if alias is not None and alias[0] == batch_key:
        return alias[1]
    return batch_key


class GameMcpServer:
    """Thin stateful MCP JSON-RPC 2.0 handler wrapping one long-lived ``V2GameAdapter``."""

    def __init__(
        self,
        puzzle: PuzzleSpec,
        sidecar: SidecarWriter,
        meta: dict[str, Any] | None = None,
        *,
        max_steps: int = V2_MAX_STEPS_PER_LEVEL,
        registry: GameRegistry | None = None,
    ) -> None:
        self.meta: dict[str, Any] = dict(meta or {})
        attempt_id = str(self.meta.get("attempt_id") or "")
        self.sidecar = sidecar

        if self.sidecar.path.exists() and self.sidecar.path.stat().st_size > 0:
            existing = read_sidecar(self.sidecar.path)
            if (
                existing.init_record is not None
                or existing.tool_calls
                or existing.final_record is not None
            ):
                existing_id = str((existing.init_record or {}).get("attempt_id") or "")
                if not attempt_id or not existing_id or existing_id == attempt_id:
                    raise RuntimeError(
                        f"Attempt {attempt_id or existing_id!r} already has an initialized MCP "
                        f"session in {self.sidecar.path}; restarting MCP server to reset steps is forbidden."
                    )

        reg = registry if registry is not None else GameRegistry().discover_builtins()
        self.plugin = reg.get(puzzle.game_id)
        self.puzzle = puzzle
        self.max_steps = max(0, int(max_steps))
        self.adapter = V2GameAdapter(self.plugin, puzzle)

        self.start_mono = time.monotonic()
        self.total_steps = 0
        self.steps_in_chance = 0
        self.tool_calls_used = 0
        self.reset_count = 0
        self.call_seq = 0
        self.terminal: TerminalReason | None = None
        self.extra_metrics: dict[str, Any] = {}
        self._final_written = False
        self._cleanup_written = False

        self._tools: list[dict[str, Any]] = list(self.adapter.action_schemas())
        initial_snapshot = copy.deepcopy(self.adapter.snapshot(reveal_secret=False))
        initial_ascii = self.adapter.render_neutral_state()
        initial_rich = _render_rich_str(self.adapter.render_neutral_rich())

        self.sidecar.write_init(
            {
                "attempt_id": attempt_id,
                "run_id": str(self.meta.get("run_id") or ""),
                "game_id": puzzle.game_id,
                "level_id": puzzle.id,
                "tier": puzzle.tier,
                "puzzle_hash": puzzle.puzzle_hash,
                "max_steps": self.max_steps,
                "initial_snapshot": initial_snapshot,
                "initial_ascii": initial_ascii,
                "initial_rich": initial_rich,
                "tools": copy.deepcopy(self._tools),
                "t_mono_sec": self.start_mono,
                "t_epoch_ms": time.time_ns() // 1_000_000,
            }
        )

    def write_cleanup_if_needed(self) -> None:
        """Write a revealed ``cleanup`` snapshot on non-terminal EOF/SIGTERM."""
        if self._final_written or self._cleanup_written:
            return
        self._cleanup_written = True
        now_mono = time.monotonic()
        now_epoch_ms = time.time_ns() // 1_000_000
        t_mono_ms = max(0, int((now_mono - self.start_mono) * 1000))
        self.sidecar.write_cleanup(
            {
                "t_mono_sec": now_mono,
                "t_mono_ms": t_mono_ms,
                "t_epoch_ms": now_epoch_ms,
                "steps": self.total_steps,
                "steps_in_chance": self.total_steps,
                "tool_calls": self.tool_calls_used,
                "reset_count": self.reset_count,
                "chances_used": 1,
                "final_snapshot": copy.deepcopy(
                    self.adapter.snapshot(reveal_secret=True)
                ),
                "final_ascii": self.adapter.render_neutral_state(),
                "final_rich": _render_rich_str(self.adapter.render_neutral_rich()),
                "secret_truth": copy.deepcopy(self.adapter.public_secret_truth()),
                "extra_metrics": copy.deepcopy(self.extra_metrics),
            }
        )

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Dispatch one parsed JSON-RPC 2.0 request or notification."""
        if not isinstance(msg, dict):
            return _jsonrpc_error(None, -32600, "Invalid Request: expected object")

        has_id = "id" in msg
        msg_id = msg.get("id")
        method = msg.get("method")

        if isinstance(method, str) and method.startswith("notifications/"):
            return None
        if not has_id:
            return None

        if not isinstance(method, str) or not method:
            return _jsonrpc_error(msg_id, -32600, "Invalid Request: missing method")

        raw_params = msg.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            return _jsonrpc_error(msg_id, -32602, "Invalid params: expected object")

        if method == "initialize":
            client_version = params.get("protocolVersion")
            protocol_version = (
                str(client_version).strip()
                if isinstance(client_version, str) and client_version.strip()
                else DEFAULT_PROTOCOL_VERSION
            )
            return _jsonrpc_result(
                msg_id,
                {
                    "protocolVersion": protocol_version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            )

        if method == "ping":
            return _jsonrpc_result(msg_id, {})

        if method == "tools/list":
            mcp_tools: list[dict[str, Any]] = []
            for tool in self._tools:
                raw_schema = tool.get("parameters")
                schema = (
                    _strip_schema_descriptions(copy.deepcopy(raw_schema))
                    if isinstance(raw_schema, dict)
                    else {"type": "object", "properties": {}}
                )
                if "type" not in schema:
                    schema["type"] = "object"
                if "properties" not in schema:
                    schema["properties"] = {}
                batch_key = _expandable_batch_key(self.puzzle.game_id, str(tool["name"]))
                props = schema.get("properties")
                if batch_key and isinstance(props, dict) and isinstance(props.get(batch_key), dict):
                    props[batch_key].pop("maxItems", None)
                mcp_tools.append(
                    {
                        "name": str(tool["name"]),
                        "description": "",
                        "inputSchema": schema,
                    }
                )
            return _jsonrpc_result(msg_id, {"tools": mcp_tools})

        if method == "tools/call":
            return self._handle_tools_call(msg_id, params)

        return _jsonrpc_error(msg_id, -32601, f"Method not found: {method}")

    def _handle_tools_call(
        self, msg_id: Any, params: dict[str, Any]
    ) -> dict[str, Any]:
        raw_name = params.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return _jsonrpc_error(msg_id, -32602, "Invalid params: missing tool name")
        tool_name = raw_name.strip()

        if self.terminal is not None:
            lock_text = (
                f"Attempt has already ended ({self.terminal.value}). "
                "Stop now and do not call further tools."
            )
            return _jsonrpc_result(msg_id, _tool_text_result(lock_text, is_error=False))

        args, arg_err = _parse_tool_arguments(params.get("arguments"))
        if arg_err is not None or args is None:
            self.tool_calls_used += 1
            self.call_seq += 1
            now_mono = time.monotonic()
            now_epoch_ms = time.time_ns() // 1_000_000
            t_mono_ms = max(0, int((now_mono - self.start_mono) * 1000))
            post_snapshot = copy.deepcopy(self.adapter.snapshot(reveal_secret=False))
            post_ascii = self.adapter.render_neutral_state()
            post_rich = _render_rich_str(self.adapter.render_neutral_rich())
            err_feedback = str(arg_err or "Invalid tool arguments.")

            self.sidecar.write_tool_call(
                {
                    "call_seq": self.call_seq,
                    "t_mono_sec": now_mono,
                    "t_mono_ms": t_mono_ms,
                    "t_epoch_ms": now_epoch_ms,
                    "tool_name": tool_name,
                    "input": {},
                    "valid": False,
                    "is_arg_error": True,
                    "steps_delta": 0,
                    "steps_in_chance": self.total_steps,
                    "total_steps": self.total_steps,
                    "tool_calls_used": self.tool_calls_used,
                    "reset_count": self.reset_count,
                    "chances_used": 1,
                    "chance_reset": False,
                    "outcome_terminal": None,
                    "terminal": None,
                    "action_label": f"{tool_name}(invalid_args)",
                    "feedback": err_feedback,
                    "feedback_preview": err_feedback[:400],
                    "feedback_summary": _summarize_feedback(err_feedback),
                    "frames": [copy.deepcopy(post_snapshot)],
                    "snapshot": post_snapshot,
                    "ascii": post_ascii,
                    "rich_markup": post_rich,
                    "extra_metrics": copy.deepcopy(self.extra_metrics),
                }
            )
            return _jsonrpc_result(msg_id, _tool_text_result(err_feedback, is_error=True))

        self.tool_calls_used += 1
        self.call_seq += 1
        remaining_steps = max(0, self.max_steps - self.total_steps)
        plan_res = self.adapter.execute_plan(
            [PlanAction(tool_name, args)],
            remaining_level_steps=remaining_steps,
            plan_cap=None,
        )

        outcome_frames: list[dict[str, Any]] = []
        all_valid = True
        last_label = ""
        for step in plan_res.steps:
            if step.extra_metrics:
                self.extra_metrics.update(step.extra_metrics)
            if step.action == "reset" or step.auto_reset:
                self.reset_count += 1
            if not step.valid:
                all_valid = False
            if step.action_label:
                last_label = step.action_label
            if step.frames:
                outcome_frames.extend(copy.deepcopy(f) for f in step.frames)

        delta = max(0, int(plan_res.steps_consumed))
        self.total_steps += delta
        self.steps_in_chance = self.total_steps

        # Solved on the exact final step (e.g. step 300) takes priority over out_of_steps.
        if plan_res.solved:
            self.terminal = TerminalReason.SOLVED
        elif self.total_steps >= self.max_steps:
            self.terminal = TerminalReason.OUT_OF_STEPS

        now_mono = time.monotonic()
        now_epoch_ms = time.time_ns() // 1_000_000
        t_mono_ms = max(0, int((now_mono - self.start_mono) * 1000))

        post_snapshot = copy.deepcopy(self.adapter.snapshot(reveal_secret=False))
        post_ascii = self.adapter.render_neutral_state()
        post_rich = _render_rich_str(self.adapter.render_neutral_rich())
        if not outcome_frames:
            outcome_frames = [copy.deepcopy(post_snapshot)]
        label = (
            last_label
            if len(plan_res.steps) == 1 and last_label
            else _format_action_label(tool_name, args)
        )
        feedback = _combine_plan_feedback(plan_res)
        outcome_term_val = (
            TerminalReason.SOLVED.value if plan_res.solved else None
        )

        self.sidecar.write_tool_call(
            {
                "call_seq": self.call_seq,
                "t_mono_sec": now_mono,
                "t_mono_ms": t_mono_ms,
                "t_epoch_ms": now_epoch_ms,
                "tool_name": tool_name,
                "input": copy.deepcopy(args),
                "valid": all_valid,
                "steps_delta": delta,
                "steps_in_chance": self.total_steps,
                "total_steps": self.total_steps,
                "tool_calls_used": self.tool_calls_used,
                "reset_count": self.reset_count,
                "chances_used": 1,
                "chance_reset": bool(plan_res.auto_reset),
                "outcome_terminal": outcome_term_val,
                "terminal": self.terminal.value if self.terminal is not None else None,
                "action_label": label,
                "feedback": feedback,
                "feedback_preview": feedback[:400],
                "feedback_summary": _summarize_feedback(feedback),
                "frames": outcome_frames,
                "snapshot": post_snapshot,
                "ascii": post_ascii,
                "rich_markup": post_rich,
                "extra_metrics": copy.deepcopy(self.extra_metrics),
            }
        )

        response_text = feedback
        if self.terminal is not None:
            final_snapshot = copy.deepcopy(self.adapter.snapshot(reveal_secret=True))
            final_ascii = self.adapter.render_neutral_state()
            final_rich = _render_rich_str(self.adapter.render_neutral_rich())
            secret_truth = copy.deepcopy(self.adapter.public_secret_truth())
            self.sidecar.write_final(
                {
                    "t_mono_sec": now_mono,
                    "t_mono_ms": t_mono_ms,
                    "t_epoch_ms": now_epoch_ms,
                    "terminal": self.terminal.value,
                    "passed": self.terminal == TerminalReason.SOLVED,
                    "steps": self.total_steps,
                    "steps_in_chance": self.total_steps,
                    "tool_calls": self.tool_calls_used,
                    "reset_count": self.reset_count,
                    "chances_used": 1,
                    "final_snapshot": final_snapshot,
                    "final_ascii": final_ascii,
                    "final_rich": final_rich,
                    "secret_truth": secret_truth,
                    "extra_metrics": copy.deepcopy(self.extra_metrics),
                }
            )
            self._final_written = True
            response_text = (
                f"{feedback}\n"
                f"[GAME_TERMINAL: {self.terminal.value}] "
                "The attempt has ended. Stop calling tools and finish immediately."
            )

        return _jsonrpc_result(msg_id, _tool_text_result(response_text, is_error=False))


class _TerminateServer(BaseException):
    """Internal control-flow exception raised on SIGTERM for graceful cleanup."""


def load_server_from_env(
    environ: Mapping[str, str] | None = None,
) -> GameMcpServer:
    """Construct ``GameMcpServer`` from ``PGB_CLI_*`` environment variables."""
    env = os.environ if environ is None else environ
    puzzle_file = env.get("PGB_CLI_PUZZLE_FILE", "").strip()
    sidecar_file = env.get("PGB_CLI_SIDECAR_FILE", "").strip()
    meta_raw = env.get("PGB_CLI_META_JSON", "").strip()

    if not puzzle_file:
        raise ValueError("Missing required environment variable PGB_CLI_PUZZLE_FILE.")
    if not sidecar_file:
        raise ValueError("Missing required environment variable PGB_CLI_SIDECAR_FILE.")

    raw_puzzle = json.loads(Path(puzzle_file).read_text(encoding="utf-8"))
    puzzle = PuzzleSpec(**raw_puzzle)

    meta: dict[str, Any] = json.loads(meta_raw) if meta_raw else {}
    max_steps = int(meta.get("max_steps", V2_MAX_STEPS_PER_LEVEL))
    reg = GameRegistry().discover_builtins()

    return GameMcpServer(
        puzzle=puzzle,
        sidecar=SidecarWriter(Path(sidecar_file)),
        meta=meta,
        max_steps=max_steps,
        registry=reg,
    )


def run_stdio_server(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    *,
    server: GameMcpServer | None = None,
    install_signal_handlers: bool = True,
) -> int:
    """Run the newline-delimited JSON-RPC 2.0 MCP loop over stdio."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    try:
        mcp_server = server if server is not None else load_server_from_env()
    except Exception as exc:
        err_stream.write(f"[pgb-mcp] startup failed: {exc}\n")
        traceback.print_exc(file=err_stream)
        err_stream.flush()
        return 1

    prev_sigterm: Any = None
    installed_sigterm = False
    if (
        install_signal_handlers
        and hasattr(signal, "SIGTERM")
        and threading.current_thread() is threading.main_thread()
    ):
        def _on_sigterm(_signum: int, _frame: Any) -> None:
            raise _TerminateServer()

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _on_sigterm)
        installed_sigterm = True

    def _send(payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        out_stream.write(line)
        out_stream.flush()

    try:
        while True:
            raw_line = in_stream.readline()
            if not raw_line:
                break
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8", errors="replace")
            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                msg = json.loads(stripped)
            except json.JSONDecodeError as exc:
                err_stream.write(f"[pgb-mcp] JSON parse error: {exc}\n")
                err_stream.flush()
                _send(_jsonrpc_error(None, -32700, f"Parse error: {exc}"))
                continue

            try:
                response = mcp_server.handle_message(msg)
            except Exception as exc:
                err_stream.write(f"[pgb-mcp] handler error: {exc}\n")
                traceback.print_exc(file=err_stream)
                err_stream.flush()
                if isinstance(msg, dict) and "id" in msg:
                    response = _jsonrpc_error(
                        msg.get("id"), -32603, f"Internal error: {exc}"
                    )
                else:
                    response = None

            if response is not None:
                _send(response)
        return 0
    except (_TerminateServer, KeyboardInterrupt):
        return 0
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            mcp_server.write_cleanup_if_needed()
        except Exception as exc:
            err_stream.write(f"[pgb-mcp] cleanup error: {exc}\n")
            traceback.print_exc(file=err_stream)
            err_stream.flush()
        finally:
            if installed_sigterm:
                signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    _real_stdout = sys.stdout
    sys.stdout = sys.stderr
    raise SystemExit(run_stdio_server(sys.stdin, _real_stdout, sys.stderr))
