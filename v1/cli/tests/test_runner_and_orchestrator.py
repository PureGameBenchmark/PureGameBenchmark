"""Offline e2e tests for runner, single-instance orchestrator, circuit breaker, resume, and CLI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
from typing import Any

import pytest

from puregamebench.core.events import EventBus
from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import OPT_IN_ONLY_GAMES, TerminalReason
from puregamebench.core.registry import GameRegistry
from puregamebench.display._state import LiveStateTracker
from puregamebench.storage.db import BenchmarkDB
from puregamebench.suites.loader import load_suite

from puregamebench_cli.backends.claude_code import ClaudeCodeBackend
from puregamebench_cli.backends.codex import CodexBackend
from puregamebench_cli.cli import main as cli_main
from puregamebench_cli.models import (
    LLM_TYPE_CLAUDE_CODE,
    LLM_TYPE_CODEX,
    parse_target_spec,
)
from puregamebench_cli.orchestrator import CliOrchestrator

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_executable(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_fake_claude_script(
    script_path: Path,
    *,
    claude_home: Path,
    lock_file: Path,
    audit_file: Path,
    witness_by_puzzle_id: dict[str, list[dict[str, Any]]],
    behavior_file: Path | None = None,
) -> Path:
    """Create an executable fake `claude` CLI driving the real MCP server over stdio."""
    py = sys.executable
    body = f"""#!{py}
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

LOCK_FILE = Path({str(lock_file)!r})
AUDIT_FILE = Path({str(audit_file)!r})
CLAUDE_HOME = Path({str(claude_home)!r})
WITNESS_BY_ID = {json.dumps(witness_by_puzzle_id)!r}
BEHAVIOR_FILE = {str(behavior_file)!r} if {behavior_file is not None!r} else None
REPO_ROOT = Path({str(_REPO_ROOT)!r}).resolve()
TEMP_ROOT = Path({str(Path(tempfile.gettempdir()).resolve())!r})


def _record_audit(entry: dict) -> None:
    with open(AUDIT_FILE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\\n")


def main() -> int:
    argv = sys.argv[1:]
    if "--version" in argv:
        print("2.1.348 (Claude Code)")
        return 0
    if "--help" in argv:
        print(
            "--print --system-prompt --system-prompt-file --strict-mcp-config "
            "--mcp-config --tools --disable-slash-commands --setting-sources "
            "--allowedTools --permission-prompts --permission-mode --no-chrome "
            "--output-format --verbose --session-id --model --effort"
        )
        return 0

    # Enforce strict single-instance lockfile check
    concurrent_violation = False
    fd = None
    try:
        fd = os.open(LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.write(fd, str(os.getpid()).encode("utf-8"))
        os.close(fd)
        fd = None
    except FileExistsError:
        concurrent_violation = True

    try:
        cwd = Path.cwd().resolve()
        cwd_entries = list(cwd.iterdir())
        in_temp = cwd.is_relative_to(TEMP_ROOT)
        outside_repo = not cwd.is_relative_to(REPO_ROOT)
        has_claudecode_env = (
            "CLAUDECODE" in os.environ or "CLAUDE_CODE_ENTRYPOINT" in os.environ
        )
        has_effort_env = "CLAUDE_CODE_EFFORT_LEVEL" in os.environ

        # Read task prompt from stdin
        prompt_text = sys.stdin.read()

        # Parse CLI arguments
        mcp_config_path = None
        session_id = "fake-claude-session"
        model = "unknown"
        effort = None
        i = 0
        while i < len(argv):
            if argv[i] == "--mcp-config" and i + 1 < len(argv):
                mcp_config_path = Path(argv[i + 1])
                i += 2
            elif argv[i] == "--session-id" and i + 1 < len(argv):
                session_id = argv[i + 1]
                i += 2
            elif argv[i] == "--model" and i + 1 < len(argv):
                model = argv[i + 1]
                i += 2
            elif argv[i] == "--effort" and i + 1 < len(argv):
                effort = argv[i + 1]
                i += 2
            else:
                i += 1

        # Determine script mode from behavior queue if configured
        mode = "solve"
        if BEHAVIOR_FILE and Path(BEHAVIOR_FILE).is_file():
            state = json.loads(Path(BEHAVIOR_FILE).read_text(encoding="utf-8"))
            queue = state.get("claude", [])
            if queue:
                mode = queue.pop(0)
                Path(BEHAVIOR_FILE).write_text(json.dumps(state), encoding="utf-8")

        time.sleep(0.03)

        _record_audit(
            {{
                "backend": "claude",
                "mode": mode,
                "concurrent_violation": concurrent_violation,
                "cwd": str(cwd),
                "cwd_empty": len(cwd_entries) == 0,
                "in_temp": in_temp,
                "outside_repo": outside_repo,
                "has_claudecode_env": has_claudecode_env,
                "has_effort_env": has_effort_env,
                "prompt_nonempty": bool(prompt_text.strip()),
                "effort": effort,
                "model": model,
            }}
        )

        if mode == "quota_exhausted":
            print(
                json.dumps(
                    {{
                        "type": "result",
                        "subtype": "error_during_execution",
                        "is_error": True,
                        "session_id": session_id,
                        "result": "5-hour usage limit reached for your plan.",
                    }}
                ),
                flush=True,
            )
            return 0

        if mode == "cli_error":
            sys.stderr.write("Transient CLI internal failure\\n")
            sys.stderr.flush()
            return 1

        if mode == "hang_cold_start":
            time.sleep(30)
            return 0

        # Drive real MCP server over stdio
        assert mcp_config_path is not None and mcp_config_path.is_file()
        mcp_cfg = json.loads(mcp_config_path.read_text(encoding="utf-8"))
        srv_cfg = mcp_cfg["mcpServers"]["game"]
        mcp_env = os.environ.copy()
        mcp_env.update(srv_cfg.get("env") or {{}})

        puzzle_raw = json.loads(
            Path(srv_cfg["env"]["PGB_CLI_PUZZLE_FILE"]).read_text(encoding="utf-8")
        )
        puzzle_id = puzzle_raw["id"]
        witness_calls = json.loads(WITNESS_BY_ID)[puzzle_id]

        mcp_proc = subprocess.Popen(
            [srv_cfg["command"], *srv_cfg["args"]],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=mcp_env,
            text=True,
        )
        assert mcp_proc.stdin is not None and mcp_proc.stdout is not None

        def rpc(msg: dict) -> dict | None:
            mcp_proc.stdin.write(json.dumps(msg) + "\\n")
            mcp_proc.stdin.flush()
            if "id" not in msg:
                return None
            line = mcp_proc.stdout.readline()
            return json.loads(line)

        rpc(
            {{
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {{"protocolVersion": "2024-11-05", "capabilities": {{}}}},
            }}
        )
        rpc({{"jsonrpc": "2.0", "method": "notifications/initialized"}})
        rpc({{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {{}}}})

        enc_cwd = re.sub(r"[^A-Za-z0-9-]", "-", str(cwd))
        log_path = CLAUDE_HOME / "projects" / enc_cwd / f"{{session_id}}.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_lines: list[dict] = []

        for idx, call in enumerate(witness_calls, start=1):
            resp = rpc(
                {{
                    "jsonrpc": "2.0",
                    "id": 10 + idx,
                    "method": "tools/call",
                    "params": {{"name": call["name"], "arguments": call["arguments"]}},
                }}
            )
            result_text = resp["result"]["content"][0]["text"]
            msg_id = f"msg_{{idx}}"
            ts = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
            log_lines.append(
                {{
                    "type": "assistant",
                    "sessionId": session_id,
                    "version": "2.1.348",
                    "timestamp": ts,
                    "message": {{
                        "id": msg_id,
                        "role": "assistant",
                        "model": f"{{model}}-20260101",
                        "content": [
                            {{"type": "thinking", "thinking": f"Step {{idx}} reasoning"}},
                            {{
                                "type": "tool_use",
                                "id": f"toolu_{{idx}}",
                                "name": f"mcp__game__{{call['name']}}",
                                "input": call["arguments"],
                            }},
                        ],
                        "usage": {{
                            "input_tokens": 100,
                            "cache_read_input_tokens": 50,
                            "cache_creation_input_tokens": 10,
                            "output_tokens": 25,
                        }},
                        "stop_reason": "tool_use",
                    }},
                }}
            )
            log_lines.append(
                {{
                    "type": "user",
                    "sessionId": session_id,
                    "timestamp": ts,
                    "message": {{
                        "role": "user",
                        "content": [
                            {{
                                "type": "tool_result",
                                "tool_use_id": f"toolu_{{idx}}",
                                "content": result_text,
                            }}
                        ],
                    }},
                }}
            )

        mcp_proc.stdin.close()
        mcp_proc.wait(timeout=5)

        with open(log_path, "w", encoding="utf-8") as fh:
            for item in log_lines:
                fh.write(json.dumps(item) + "\\n")

        if mode == "hang_post_terminal":
            time.sleep(30)
            return 0

        print(
            json.dumps(
                {{
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "session_id": session_id,
                    "result": "Solved.",
                }}
            ),
            flush=True,
        )
        return 0
    finally:
        if not concurrent_violation:
            try:
                LOCK_FILE.unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
"""
    return _write_executable(script_path, body)


def _make_fake_codex_script(
    script_path: Path,
    *,
    codex_home: Path,
    lock_file: Path,
    audit_file: Path,
    witness_by_puzzle_id: dict[str, list[dict[str, Any]]],
    behavior_file: Path | None = None,
) -> Path:
    """Create an executable fake `codex` CLI driving the real MCP server over stdio."""
    py = sys.executable
    body = f"""#!{py}
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

LOCK_FILE = Path({str(lock_file)!r})
AUDIT_FILE = Path({str(audit_file)!r})
CODEX_HOME = Path({str(codex_home)!r})
WITNESS_BY_ID = {json.dumps(witness_by_puzzle_id)!r}
BEHAVIOR_FILE = {str(behavior_file)!r} if {behavior_file is not None!r} else None
REPO_ROOT = Path({str(_REPO_ROOT)!r}).resolve()
TEMP_ROOT = Path({str(Path(tempfile.gettempdir()).resolve())!r})


def _record_audit(entry: dict) -> None:
    with open(AUDIT_FILE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\\n")


def _parse_toml_value(raw: str):
    return json.loads(raw)


def main() -> int:
    argv = sys.argv[1:]
    if argv == ["--version"]:
        print("codex-cli 0.178.0")
        return 0
    if len(argv) >= 2 and argv[0] == "exec" and "--help" in argv:
        print(
            "--config --ignore-user-config --ignore-rules --skip-git-repo-check "
            "--cd --sandbox --disable --json --model"
        )
        return 0
    if len(argv) >= 2 and argv[0] == "features" and argv[1] == "list":
        print("shell_tool stable true\\napps stable true\\n")
        return 0

    concurrent_violation = False
    try:
        fd = os.open(LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.write(fd, str(os.getpid()).encode("utf-8"))
        os.close(fd)
    except FileExistsError:
        concurrent_violation = True

    try:
        cwd = Path.cwd().resolve()
        cwd_entries = list(cwd.iterdir())
        in_temp = cwd.is_relative_to(TEMP_ROOT)
        outside_repo = not cwd.is_relative_to(REPO_ROOT)

        prompt_text = sys.stdin.read()

        # Parse -c overrides and -m model
        overrides: dict[str, str] = {{}}
        model = "unknown"
        i = 0
        while i < len(argv):
            if argv[i] == "-c" and i + 1 < len(argv):
                k, v = argv[i + 1].split("=", 1)
                overrides[k] = v
                i += 2
            elif argv[i] in ("-m", "--model") and i + 1 < len(argv):
                model = argv[i + 1]
                i += 2
            else:
                i += 1

        mode = "solve"
        if BEHAVIOR_FILE and Path(BEHAVIOR_FILE).is_file():
            state = json.loads(Path(BEHAVIOR_FILE).read_text(encoding="utf-8"))
            queue = state.get("codex", [])
            if queue:
                mode = queue.pop(0)
                Path(BEHAVIOR_FILE).write_text(json.dumps(state), encoding="utf-8")

        time.sleep(0.03)

        effort = (
            _parse_toml_value(overrides["model_reasoning_effort"])
            if "model_reasoning_effort" in overrides
            else None
        )
        _record_audit(
            {{
                "backend": "codex",
                "mode": mode,
                "concurrent_violation": concurrent_violation,
                "cwd": str(cwd),
                "cwd_empty": len(cwd_entries) == 0,
                "in_temp": in_temp,
                "outside_repo": outside_repo,
                "prompt_nonempty": bool(prompt_text.strip()),
                "effort": effort,
                "model": model,
            }}
        )

        thread_id = str(uuid.uuid4())
        print(json.dumps({{"type": "thread.started", "thread_id": thread_id}}), flush=True)

        if mode == "quota_exhausted":
            print(
                json.dumps(
                    {{
                        "type": "turn.failed",
                        "error": {{"message": "Weekly usage limit reached."}},
                    }}
                ),
                flush=True,
            )
            return 0

        if mode == "cli_error":
            sys.stderr.write("Codex backend error\\n")
            sys.stderr.flush()
            return 1

        mcp_cmd = _parse_toml_value(overrides["mcp_servers.game.command"])
        mcp_args = _parse_toml_value(overrides["mcp_servers.game.args"])
        mcp_env = os.environ.copy()
        for k, v in overrides.items():
            if k.startswith("mcp_servers.game.env."):
                env_key = k[len("mcp_servers.game.env."):]
                mcp_env[env_key] = _parse_toml_value(v)

        puzzle_raw = json.loads(
            Path(mcp_env["PGB_CLI_PUZZLE_FILE"]).read_text(encoding="utf-8")
        )
        puzzle_id = puzzle_raw["id"]
        witness_calls = json.loads(WITNESS_BY_ID)[puzzle_id]

        mcp_proc = subprocess.Popen(
            [mcp_cmd, *mcp_args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=mcp_env,
            text=True,
        )
        assert mcp_proc.stdin is not None and mcp_proc.stdout is not None

        def rpc(msg: dict) -> dict | None:
            mcp_proc.stdin.write(json.dumps(msg) + "\\n")
            mcp_proc.stdin.flush()
            if "id" not in msg:
                return None
            line = mcp_proc.stdout.readline()
            return json.loads(line)

        rpc(
            {{
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {{"protocolVersion": "2024-11-05", "capabilities": {{}}}},
            }}
        )
        rpc({{"jsonrpc": "2.0", "method": "notifications/initialized"}})
        rpc({{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {{}}}})

        rollout_dir = CODEX_HOME / "sessions" / "2026" / "12" / "16"
        rollout_dir.mkdir(parents=True, exist_ok=True)
        rollout_path = rollout_dir / f"rollout-2026-12-16T00-00-00-{{thread_id}}.jsonl"
        rollout_lines: list[dict] = [
            {{
                "type": "session_meta",
                "payload": {{
                    "id": thread_id,
                    "cli_version": "0.178.0",
                    "model": model,
                }},
            }}
        ]

        cum_in = 0
        cum_cached = 0
        cum_out = 0
        for idx, call in enumerate(witness_calls, start=1):
            resp = rpc(
                {{
                    "jsonrpc": "2.0",
                    "id": 20 + idx,
                    "method": "tools/call",
                    "params": {{"name": call["name"], "arguments": call["arguments"]}},
                }}
            )
            result_text = resp["result"]["content"][0]["text"]
            ts = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
            cum_in += 120
            cum_cached += 40
            cum_out += 30
            rollout_lines.append(
                {{
                    "type": "response_item",
                    "timestamp": ts,
                    "payload": {{
                        "type": "reasoning",
                        "summary": [{{"type": "summary_text", "text": f"Codex step {{idx}}"}}],
                    }},
                }}
            )
            rollout_lines.append(
                {{
                    "type": "response_item",
                    "timestamp": ts,
                    "payload": {{
                        "type": "function_call",
                        "call_id": f"fc_{{idx}}",
                        "name": f"mcp__game__{{call['name']}}",
                        "arguments": json.dumps(call["arguments"]),
                    }},
                }}
            )
            rollout_lines.append(
                {{
                    "type": "response_item",
                    "timestamp": ts,
                    "payload": {{
                        "type": "function_call_output",
                        "call_id": f"fc_{{idx}}",
                        "output": result_text,
                    }},
                }}
            )
            rollout_lines.append(
                {{
                    "type": "event_msg",
                    "timestamp": ts,
                    "payload": {{
                        "type": "token_count",
                        "info": {{
                            "total_token_usage": {{
                                "input_tokens": cum_in,
                                "cached_input_tokens": cum_cached,
                                "output_tokens": cum_out,
                            }}
                        }},
                    }},
                }}
            )

        mcp_proc.stdin.close()
        mcp_proc.wait(timeout=5)

        with open(rollout_path, "w", encoding="utf-8") as fh:
            for item in rollout_lines:
                fh.write(json.dumps(item) + "\\n")

        print(
            json.dumps(
                {{
                    "type": "turn.completed",
                    "usage": {{
                        "input_tokens": cum_in,
                        "cached_input_tokens": cum_cached,
                        "output_tokens": cum_out,
                    }},
                }}
            ),
            flush=True,
        )
        return 0
    finally:
        if not concurrent_violation:
            try:
                LOCK_FILE.unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
"""
    return _write_executable(script_path, body)


def test_fake_claude_and_codex_e2e_single_instance_isolation_and_is_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = load_suite("official", resolve_paths(), games=["sokoban"], verify_hash=True)
    reg = GameRegistry().discover_builtins()
    plugin = reg.get("sokoban")
    puzzle = suite.puzzles_by_game["sokoban"][0]
    witness_map = {puzzle.id: puzzle.witness["tool_calls"]}

    claude_home = tmp_path / "claude_home"
    codex_home = tmp_path / "codex_home"
    lock_file = tmp_path / "single_instance.lock"
    audit_file = tmp_path / "audit.jsonl"

    fake_claude = _make_fake_claude_script(
        tmp_path / "fake_claude.py",
        claude_home=claude_home,
        lock_file=lock_file,
        audit_file=audit_file,
        witness_by_puzzle_id=witness_map,
    )
    fake_codex = _make_fake_codex_script(
        tmp_path / "fake_codex.py",
        codex_home=codex_home,
        lock_file=lock_file,
        audit_file=audit_file,
        witness_by_puzzle_id=witness_map,
    )

    # Inject CLAUDECODE env vars to prove runner strips them from subprocess env
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")

    data_dir = tmp_path / "data"
    replays_dir = data_dir / "replays"
    logs_dir = data_dir / "logs"

    event_bus = EventBus()
    tracker = LiveStateTracker()
    seen_events: list[tuple[str, dict[str, Any]]] = []
    sub = event_bus.subscribe(maxsize=256)

    def _consume() -> None:
        for ev in sub:
            seen_events.append((ev.type, ev.payload))
            tracker.apply(ev.type, ev.payload, seq=ev.seq)

    consumer = threading.Thread(target=_consume, daemon=True)
    consumer.start()

    targets = [
        parse_target_spec("claude:shared-model@max"),
        parse_target_spec("codex:shared-model@max"),
    ]

    try:
        with BenchmarkDB(data_dir / "benchmark_v1.db") as db:
            orch = CliOrchestrator(
                db=db,
                event_bus=event_bus,
                replays_dir=replays_dir,
                logs_dir=logs_dir,
                data_root=data_dir,
                repo_root=_REPO_ROOT,
                backends={
                    "claude": ClaudeCodeBackend(
                        executable=str(fake_claude), claude_home=claude_home
                    ),
                    "codex": CodexBackend(
                        executable=str(fake_codex), codex_home=codex_home
                    ),
                },
                model_price_map={"shared-model": (5.0, 25.0)},
            )
            summary = orch.run_batch(
                targets=targets,
                suite_type=suite.suite_type,
                suite_id=suite.suite_id,
                suite_version=suite.suite_version,
                suite_manifest_hash=suite.manifest_hash,
                game_file_hashes=suite.game_file_hashes,
                plugins_by_game={"sokoban": plugin},
                puzzles_by_game={"sokoban": [puzzle]},
                expected_counts_by_game={"sokoban": 15},
                limits_by_game={"sokoban": plugin.meta.default_limits},
                stop_event=threading.Event(),
            )

            # Verify 2 distinct RankedModel rows despite identical (model, thinking)
            assert summary.status == "complete"
            assert summary.interrupted is False
            assert len(summary.ranking) == 2
            ranked_llm_types = {r.llm_type for r in summary.ranking}
            assert ranked_llm_types == {LLM_TYPE_CLAUDE_CODE, LLM_TYPE_CODEX}
            assert all(r.model == "shared-model" and r.thinking == "max" for r in summary.ranking)
            assert all(r.passed_count == 1 for r in summary.ranking)
            assert all(r.total_cost_usd is not None and r.total_cost_usd > 0 for r in summary.ranking)

            # Verify DB records & is_complete == 0 for partial suite (1 of 15)
            runs = db.query_all_runs(batch_id=summary.batch_id)
            assert len(runs) == 2
            by_llm_type = {r["llm_type"]: r for r in runs}
            assert set(by_llm_type) == {LLM_TYPE_CLAUDE_CODE, LLM_TYPE_CODEX}
            for llm_type, run_row in by_llm_type.items():
                assert run_row["model"] == "shared-model"
                assert run_row["thinking"] == "max"
                assert run_row["is_complete"] == 0
                assert run_row["passed_count"] == 1
                assert run_row["total_count"] == 1

                attempts = db.query_attempts(run_id=run_row["run_id"])
                assert len(attempts) == 1
                att = attempts[0]
                assert att["passed"] == 1
                assert att["terminal"] == TerminalReason.SOLVED.value
                extra = json.loads(att["extra_metrics_json"])
                expected_effort = "max" if llm_type == LLM_TYPE_CLAUDE_CODE else "xhigh"
                assert extra["cli_applied_effort"] == expected_effort

                # Replay and raw log exist and match schema
                replay_file = data_dir / att["replay_relpath"]
                log_file = data_dir / att["raw_log_relpath"]
                assert replay_file.is_file()
                assert log_file.is_file()
                replay_obj = json.loads(replay_file.read_text(encoding="utf-8"))
                assert replay_obj["schema_version"] == 1
                assert replay_obj["passed"] is True
                assert len(replay_obj["turns"]) >= 1
                assert replay_obj["turns"][0]["frames"]

                log_lines = [
                    json.loads(ln)
                    for ln in log_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                assert log_lines[0]["record_type"] == "cli_session"
                assert any(r["record_type"] == "turn" for r in log_lines)
    finally:
        sub.close()
        event_bus.close()
        consumer.join(timeout=3.0)

    # Verify single-instance lockfile & sandbox isolation audit
    audits = [
        json.loads(ln)
        for ln in audit_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(audits) == 2
    for entry in audits:
        assert entry["concurrent_violation"] is False
        assert entry["cwd_empty"] is True
        assert entry["in_temp"] is True
        assert entry["outside_repo"] is True
        assert entry["prompt_nonempty"] is True
        if entry["backend"] == "claude":
            assert entry["has_claudecode_env"] is False
            assert entry["effort"] == "max"
        else:
            assert entry["effort"] == "xhigh"

    # Verify EventBus live events flowed cleanly
    ev_types = [et for et, _ in seen_events]
    assert "batch_started" in ev_types
    assert "level_started" in ev_types
    assert "frame_emitted" in ev_types
    assert "level_finished" in ev_types
    assert "batch_finished" in ev_types
    level_started_payloads = [p for et, p in seen_events if et == "level_started"]
    assert all(
        "snapshot" in p and p["level_index"] == 1 and p["levels_total"] == 1
        for p in level_started_payloads
    )


def test_circuit_breaker_halts_on_quota_zero_disables_count_and_resumes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    suite = load_suite("official", resolve_paths(), games=["sokoban"], verify_hash=True)
    reg = GameRegistry().discover_builtins()
    plugin = reg.get("sokoban")
    puzzles_2 = suite.puzzles_by_game["sokoban"][:2]
    puzzles_4 = suite.puzzles_by_game["sokoban"][:4]
    witness_map = {p.id: p.witness["tool_calls"] for p in puzzles_4}

    claude_home = tmp_path / "claude_home"
    codex_home = tmp_path / "codex_home"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    lock_file = tmp_path / "lock"
    audit_file = tmp_path / "audit.jsonl"
    behavior_file = tmp_path / "behavior.json"

    fake_claude = _make_fake_claude_script(
        tmp_path / "fake_claude.py",
        claude_home=claude_home,
        lock_file=lock_file,
        audit_file=audit_file,
        witness_by_puzzle_id=witness_map,
        behavior_file=behavior_file,
    )
    fake_codex = _make_fake_codex_script(
        tmp_path / "fake_codex.py",
        codex_home=codex_home,
        lock_file=lock_file,
        audit_file=audit_file,
        witness_by_puzzle_id=witness_map,
        behavior_file=behavior_file,
    )

    # --- Part A: Quota halt on level 1 + standalone --resume without --targets ---
    data_dir = tmp_path / "data_resume"
    behavior_file.write_text(
        json.dumps(
            {
                "claude": ["quota_exhausted", "solve"],
                "codex": ["solve", "solve"],
            }
        ),
        encoding="utf-8",
    )

    rc1 = cli_main(
        [
            "run",
            "--targets",
            "claude:dual-model@max",
            "codex:dual-model@max",
            "--games",
            "sokoban",
            "--levels",
            puzzles_2[0].id,
            puzzles_2[1].id,
            "--display",
            "none",
            "--quiet",
            "--data-dir",
            str(data_dir),
            "--claude-bin",
            str(fake_claude),
            "--codex-bin",
            str(fake_codex),
        ]
    )
    captured1 = capsys.readouterr()
    assert rc1 != 0
    assert "--resume" in captured1.err

    with BenchmarkDB(data_dir / "benchmark_v1.db") as db:
        batches = db.query_batches()
        assert len(batches) == 1
        batch_id = batches[0]["batch_id"]
        assert batch_id in captured1.err

        # Claude halted after level 1 (only 1 attempt, never ran level 2); Codex finished both
        runs_before = db.query_all_runs(batch_id=batch_id)
        assert len(runs_before) == 2
        by_type_before = {r["llm_type"]: r for r in runs_before}
        claude_run_id = by_type_before[LLM_TYPE_CLAUDE_CODE]["run_id"]
        codex_run_id = by_type_before[LLM_TYPE_CODEX]["run_id"]
        assert claude_run_id != codex_run_id
        assert len(db.query_attempts(run_id=claude_run_id)) == 1
        assert len(db.query_attempts(run_id=codex_run_id)) == 2

    # Now fix claude behavior and resume WITHOUT passing --targets or --levels!
    behavior_file.write_text(
        json.dumps({"claude": ["solve", "solve"], "codex": []}),
        encoding="utf-8",
    )
    audit_count_before_resume = len(
        [ln for ln in audit_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    )

    rc2 = cli_main(
        [
            "run",
            "--resume",
            batch_id,
            "--display",
            "none",
            "--quiet",
            "--data-dir",
            str(data_dir),
            "--claude-bin",
            str(fake_claude),
            "--codex-bin",
            str(fake_codex),
        ]
    )
    assert rc2 == 0

    audits_after = [
        json.loads(ln)
        for ln in audit_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    new_audits = audits_after[audit_count_before_resume:]
    # Only Claude's 2 uncompleted levels ran; Codex's 2 completed levels were skipped!
    assert len(new_audits) == 2
    assert all(a["backend"] == "claude" for a in new_audits)

    with BenchmarkDB(data_dir / "benchmark_v1.db") as db:
        runs_after = db.query_all_runs(batch_id=batch_id)
        assert len(runs_after) == 2
        by_type_after = {r["llm_type"]: r for r in runs_after}
        assert by_type_after[LLM_TYPE_CLAUDE_CODE]["run_id"] == claude_run_id
        assert by_type_after[LLM_TYPE_CODEX]["run_id"] == codex_run_id
        assert by_type_after[LLM_TYPE_CLAUDE_CODE]["passed_count"] == 2
        assert by_type_after[LLM_TYPE_CODEX]["passed_count"] == 2

    # --- Part B: max_consecutive_errors=0 disables count halt; non-API_ERROR resets counter ---
    data_dir_b = tmp_path / "data_cb"
    behavior_file.write_text(
        json.dumps({"claude": ["cli_error", "cli_error", "cli_error", "cli_error"]}),
        encoding="utf-8",
    )
    with BenchmarkDB(data_dir_b / "benchmark_v1.db") as db:
        bus = EventBus()
        try:
            orch_zero = CliOrchestrator(
                db=db,
                event_bus=bus,
                replays_dir=data_dir_b / "replays",
                logs_dir=data_dir_b / "logs",
                data_root=data_dir_b,
                repo_root=_REPO_ROOT,
                max_consecutive_errors=0,
                backends={
                    "claude": ClaudeCodeBackend(
                        executable=str(fake_claude), claude_home=claude_home
                    )
                },
            )
            sum_zero = orch_zero.run_batch(
                targets=[parse_target_spec("claude:cb-model@max")],
                suite_type="official",
                suite_id=suite.suite_id,
                suite_version=suite.suite_version,
                suite_manifest_hash=suite.manifest_hash,
                game_file_hashes=suite.game_file_hashes,
                plugins_by_game={"sokoban": plugin},
                puzzles_by_game={"sokoban": puzzles_4},
                expected_counts_by_game={"sokoban": 4},
                limits_by_game={"sokoban": plugin.meta.default_limits},
                stop_event=threading.Event(),
            )
            assert orch_zero.halted_targets == {}
            assert len(sum_zero.models[0].attempts) == 4

            # Non-API_ERROR resets counter: [cli_error, solve, cli_error, solve] with max=2 -> no halt
            behavior_file.write_text(
                json.dumps({"claude": ["cli_error", "solve", "cli_error", "solve"]}),
                encoding="utf-8",
            )
            orch_reset = CliOrchestrator(
                db=db,
                event_bus=bus,
                replays_dir=data_dir_b / "replays",
                logs_dir=data_dir_b / "logs",
                data_root=data_dir_b,
                repo_root=_REPO_ROOT,
                max_consecutive_errors=2,
                backends={
                    "claude": ClaudeCodeBackend(
                        executable=str(fake_claude), claude_home=claude_home
                    )
                },
            )
            sum_reset = orch_reset.run_batch(
                targets=[parse_target_spec("claude:cb-reset@max")],
                suite_type="official",
                suite_id=suite.suite_id,
                suite_version=suite.suite_version,
                suite_manifest_hash=suite.manifest_hash,
                game_file_hashes=suite.game_file_hashes,
                plugins_by_game={"sokoban": plugin},
                puzzles_by_game={"sokoban": puzzles_4},
                expected_counts_by_game={"sokoban": 4},
                limits_by_game={"sokoban": plugin.meta.default_limits},
                stop_event=threading.Event(),
            )
            assert orch_reset.halted_targets == {}
            assert len(sum_reset.models[0].attempts) == 4
            assert sum_reset.models[0].passed_count == 2

            # Consecutive API_ERRORs hitting threshold=2 -> halts after level 2!
            behavior_file.write_text(
                json.dumps({"claude": ["cli_error", "cli_error", "solve", "solve"]}),
                encoding="utf-8",
            )
            orch_halt = CliOrchestrator(
                db=db,
                event_bus=bus,
                replays_dir=data_dir_b / "replays",
                logs_dir=data_dir_b / "logs",
                data_root=data_dir_b,
                repo_root=_REPO_ROOT,
                max_consecutive_errors=2,
                backends={
                    "claude": ClaudeCodeBackend(
                        executable=str(fake_claude), claude_home=claude_home
                    )
                },
            )
            sum_halt = orch_halt.run_batch(
                targets=[parse_target_spec("claude:cb-halt@max")],
                suite_type="official",
                suite_id=suite.suite_id,
                suite_version=suite.suite_version,
                suite_manifest_hash=suite.manifest_hash,
                game_file_hashes=suite.game_file_hashes,
                plugins_by_game={"sokoban": plugin},
                puzzles_by_game={"sokoban": puzzles_4},
                expected_counts_by_game={"sokoban": 4},
                limits_by_game={"sokoban": plugin.meta.default_limits},
                stop_event=threading.Event(),
            )
            assert len(orch_halt.halted_targets) == 1
            assert len(sum_halt.models[0].attempts) == 2
        finally:
            bus.close()


def test_cli_rejects_concurrency_flags_opt_in_default_and_doctor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Argparse rejects --concurrency and --level-workers
    with pytest.raises(SystemExit) as exc1:
        cli_main(["run", "--targets", "claude:test-model", "--concurrency", "2"])
    assert exc1.value.code == 2

    with pytest.raises(SystemExit) as exc2:
        cli_main(["run", "--targets", "claude:test-model", "--level-workers", "2"])
    assert exc2.value.code == 2

    # 2. Default --games all excludes OPT_IN_ONLY_GAMES; explicit --games includes opt-in game
    from puregamebench_cli.cli import select_suite_games

    suite = load_suite("official", resolve_paths(), verify_hash=True)
    reg = GameRegistry().discover_builtins()

    default_games, skipped = select_suite_games(
        suite=suite,
        registry=reg,
        requested_games=[],
        is_resume=False,
        tiers_filter=None,
        levels_filter=None,
        resume_level_ids={},
        game_opts={},
    )
    default_ids = set(default_games.keys())
    assert default_ids.isdisjoint(OPT_IN_ONLY_GAMES)
    assert set(skipped) == (set(suite.puzzles_by_game.keys()) & set(OPT_IN_ONLY_GAMES))

    explicit_games, skipped_explicit = select_suite_games(
        suite=suite,
        registry=reg,
        requested_games=["sudoku"],
        is_resume=False,
        tiers_filter=None,
        levels_filter=None,
        resume_level_ids={},
        game_opts={},
    )
    assert "sudoku" in explicit_games
    assert skipped_explicit == []

    # 3. doctor subcommand exits cleanly with structured report (both --json and plain)
    fake_claude = _make_fake_claude_script(
        tmp_path / "doc_claude.py",
        claude_home=tmp_path / "ch",
        lock_file=tmp_path / "dl",
        audit_file=tmp_path / "da.jsonl",
        witness_by_puzzle_id={},
    )
    fake_codex = _make_fake_codex_script(
        tmp_path / "doc_codex.py",
        codex_home=tmp_path / "cxh",
        lock_file=tmp_path / "dl",
        audit_file=tmp_path / "da.jsonl",
        witness_by_puzzle_id={},
    )

    rc_json = cli_main(
        [
            "doctor",
            "--json",
            "--claude-bin",
            str(fake_claude),
            "--codex-bin",
            str(fake_codex),
        ]
    )
    out_json = capsys.readouterr().out
    assert rc_json == 0
    report = json.loads(out_json)
    assert report["claude"]["ok"] is True
    assert report["codex"]["ok"] is True
    assert report["puregamebench"]["ok"] is True
    assert report["official_suite"]["ok"] is True
    assert report["official_suite"]["games_count"] >= 16

    rc_plain = cli_main(
        [
            "doctor",
            "--claude-bin",
            str(fake_claude),
            "--codex-bin",
            str(fake_codex),
        ]
    )
    out_plain = capsys.readouterr().out
    assert rc_plain == 0
    assert "claude" in out_plain.lower()
    assert "codex" in out_plain.lower()

    # 4. Verify cli/run_cli.py entrypoint works directly as a script
    import subprocess

    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "cli" / "run_cli.py"),
            "doctor",
            "--json",
            "--claude-bin",
            str(fake_claude),
            "--codex-bin",
            str(fake_codex),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    script_report = json.loads(proc.stdout)
    assert script_report["ok"] is True


def test_runner_watchdogs_post_terminal_grace_and_cold_start_timeout(
    tmp_path: Path,
) -> None:
    from puregamebench_cli.runner import run_cli_level

    suite = load_suite("official", resolve_paths(), games=["guess"], verify_hash=True)
    reg = GameRegistry().discover_builtins()
    plugin = reg.get("guess")
    puzzle = suite.puzzles_by_game["guess"][0]
    limits = plugin.meta.default_limits[puzzle.tier]
    witness_map = {puzzle.id: puzzle.witness["tool_calls"]}

    claude_home = tmp_path / "claude_home"
    lock_file = tmp_path / "wd_lock"
    audit_file = tmp_path / "wd_audit.jsonl"
    behavior_file = tmp_path / "wd_behavior.json"

    fake_claude = _make_fake_claude_script(
        tmp_path / "wd_claude.py",
        claude_home=claude_home,
        lock_file=lock_file,
        audit_file=audit_file,
        witness_by_puzzle_id=witness_map,
        behavior_file=behavior_file,
    )
    backend = ClaudeCodeBackend(executable=str(fake_claude), claude_home=claude_home)
    target = parse_target_spec("claude:wd-model@max")
    data_dir = tmp_path / "wd_data"

    behavior_file.write_text(
        json.dumps({"claude": ["hang_post_terminal", "hang_cold_start"]}),
        encoding="utf-8",
    )

    with BenchmarkDB(data_dir / "benchmark_v1.db") as db:
        db.upsert_batch(
            "b-wd",
            suite_type="official",
            suite_id=suite.suite_id,
            games=["guess"],
            models=[{"model": target.model, "thinking": target.effort, "llm_type": target.llm_type}],
        )
        db.upsert_run(
            "r-wd",
            batch_id="b-wd",
            game_id="guess",
            model=target.model,
            llm_type=target.llm_type,
            thinking=target.effort,
            expected_count=15,
        )
        bus = EventBus()
        try:
            # 1. Post-terminal hang: solved via MCP then hung -> killed cleanly, still SOLVED!
            out_solved = run_cli_level(
                target=target,
                backend=backend,
                plugin=plugin,
                puzzle=puzzle,
                limits=limits,
                run_id="r-wd",
                batch_id="b-wd",
                slot=0,
                db=db,
                event_bus=bus,
                replays_dir=data_dir / "replays",
                logs_dir=data_dir / "logs",
                data_root=data_dir,
                repo_root=_REPO_ROOT,
                stop_event=threading.Event(),
                cold_start_timeout_sec=10.0,
                post_terminal_grace_sec=0.3,
            )
            assert out_solved.result.passed is True
            assert out_solved.result.terminal == TerminalReason.SOLVED
            assert out_solved.error_kind == "none"

            # 2. Cold-start hang: never launches MCP -> killed after cold_start_timeout_sec -> OUT_OF_TIME
            out_cold = run_cli_level(
                target=target,
                backend=backend,
                plugin=plugin,
                puzzle=puzzle,
                limits=limits,
                run_id="r-wd",
                batch_id="b-wd",
                slot=0,
                db=db,
                event_bus=bus,
                replays_dir=data_dir / "replays",
                logs_dir=data_dir / "logs",
                data_root=data_dir,
                repo_root=_REPO_ROOT,
                stop_event=threading.Event(),
                cold_start_timeout_sec=0.3,
                post_terminal_grace_sec=0.3,
            )
            assert out_cold.result.passed is False
            assert out_cold.result.terminal == TerminalReason.OUT_OF_TIME
            assert out_cold.result.extra_metrics.get("cli_cold_start_timeout") is True
            assert out_cold.result.secret_truth is not None
        finally:
            bus.close()


def test_doctor_exit_codes_and_resume_cmd_formatting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench_cli.cli import _format_resume_cmd, main as cli_main

    # 1. Both CLIs missing -> exit 1 and ok=False
    rc_both_missing = cli_main(
        [
            "doctor",
            "--json",
            "--claude-bin",
            str(tmp_path / "no-such-claude"),
            "--codex-bin",
            str(tmp_path / "no-such-codex"),
        ]
    )
    out_missing = json.loads(capsys.readouterr().out)
    assert rc_both_missing == 1
    assert out_missing["ok"] is False

    # 2. Fake valid claude binary + nonexistent codex (not explicitly required) -> exit 0 when only claude ok
    fake_ok = tmp_path / "fake_claude_ok.py"
    fake_ok.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if '--version' in sys.argv:\n"
        "    print('2.1.348 (Claude Code)')\n"
        "elif '--help' in sys.argv:\n"
        "    print('--print --system-prompt --system-prompt-file --strict-mcp-config "
        "--mcp-config --tools --disable-slash-commands --setting-sources --allowedTools "
        "--permission-prompts --no-chrome --output-format --verbose --session-id --model --effort')\n",
        encoding="utf-8",
    )
    os.chmod(fake_ok, 0o755)
    # Explicit missing codex-bin still fails because user explicitly pointed at a broken binary
    rc_explicit_broken = cli_main(
        [
            "doctor",
            "--json",
            "--claude-bin",
            str(fake_ok),
            "--codex-bin",
            str(tmp_path / "no-such-codex"),
        ]
    )
    out_exp = json.loads(capsys.readouterr().out)
    assert rc_explicit_broken == 1
    assert out_exp["ok"] is False

    # Installed CLI missing required flags -> exit 1 and ok=False
    fake_bad = tmp_path / "fake_claude_bad.py"
    fake_bad.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "print('0.0.1' if '--version' in sys.argv else '--help')\n",
        encoding="utf-8",
    )
    os.chmod(fake_bad, 0o755)
    rc_bad_flags = cli_main(["doctor", "--json", "--claude-bin", str(fake_bad)])
    out_bad = json.loads(capsys.readouterr().out)
    assert rc_bad_flags == 1
    assert out_bad["ok"] is False

    # 3. _format_resume_cmd echoes custom paths/binaries cleanly
    cmd_str = _format_resume_cmd(
        "batch123",
        "/tmp/d",
        custom_dir_arg="/tmp/c",
        config_arg="/tmp/cfg.yaml",
        claude_bin_arg="/usr/local/bin/claude",
        codex_bin_arg="/usr/local/bin/codex",
    )
    assert "--resume batch123" in cmd_str
    assert "--data-dir /tmp/d" in cmd_str
    assert "--custom-dir /tmp/c" in cmd_str
    assert "--config /tmp/cfg.yaml" in cmd_str
    assert "--claude-bin /usr/local/bin/claude" in cmd_str
    assert "--codex-bin /usr/local/bin/codex" in cmd_str


def test_cli_thinking_flags_precedence_conflicts_and_resume_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --thinking / --effort parsing, conflicts, env strip, and --resume."""
    from puregamebench_cli.cli import (
        _resolve_resume_targets,
        _resolve_thinking_override,
        build_parser,
        main as cli_main,
    )

    parser = build_parser()

    # 1. Parser + _resolve_thinking_override matrix
    assert _resolve_thinking_override(parser.parse_args(["run"])) is None
    assert _resolve_thinking_override(parser.parse_args(["run", "--thinking"])) == "max"
    assert (
        _resolve_thinking_override(parser.parse_args(["run", "--thinking", "high"]))
        == "high"
    )
    assert (
        _resolve_thinking_override(parser.parse_args(["run", "--thinking", "none"]))
        == "none"
    )
    assert (
        _resolve_thinking_override(parser.parse_args(["run", "--effort", "medium"]))
        == "medium"
    )
    assert (
        _resolve_thinking_override(
            parser.parse_args(["run", "--thinking", "medium", "--effort", "medium"])
        )
        == "medium"
    )

    # --no-thinking is not exposed on cli/run_cli.py
    with pytest.raises(SystemExit) as exc_no_thinking:
        parser.parse_args(["run", "--no-thinking"])
    assert exc_no_thinking.value.code == 2
    capsys.readouterr()

    rc_bad = cli_main(
        ["run", "--targets", "claude:m", "--thinking", "low", "--effort", "high"]
    )
    err_bad = capsys.readouterr().err
    assert rc_bad == 2
    assert "Error:" in err_bad

    # 2. Resume target resolution: preserves saved effort unless explicitly overridden
    saved_batch = {"models_json": "[]"}
    saved_args = {"targets": ["claude:opus@medium", "codex:gpt@low"]}
    restored_keep = _resolve_resume_targets(saved_batch, saved_args, "max")
    assert [(t.backend, t.model, t.effort) for t in restored_keep] == [
        ("claude", "opus", "medium"),
        ("codex", "gpt", "low"),
    ]
    restored_override = _resolve_resume_targets(
        saved_batch, saved_args, "high", thinking_override="high"
    )
    assert [(t.backend, t.model, t.effort, t.applied_effort) for t in restored_override] == [
        ("claude", "opus", "high", "high"),
        ("codex", "gpt", "high", "high"),
    ]

    # 3. End-to-end run with --thinking high + per-target @low override + --no-thinking env strip
    suite = load_suite("official", resolve_paths(), games=["sokoban"], verify_hash=True)
    puzzle = suite.puzzles_by_game["sokoban"][0]
    witness_map = {puzzle.id: puzzle.witness["tool_calls"]}

    claude_home = tmp_path / "claude_home"
    codex_home = tmp_path / "codex_home"
    claude_home.mkdir()
    codex_home.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("CLAUDE_CODE_EFFORT_LEVEL", "max")

    lock_file = tmp_path / "active.lock"
    audit_file = tmp_path / "audit.jsonl"
    fake_claude = _make_fake_claude_script(
        tmp_path / "fake_claude.py",
        claude_home=claude_home,
        lock_file=lock_file,
        audit_file=audit_file,
        witness_by_puzzle_id=witness_map,
    )
    fake_codex = _make_fake_codex_script(
        tmp_path / "fake_codex.py",
        codex_home=codex_home,
        lock_file=lock_file,
        audit_file=audit_file,
        witness_by_puzzle_id=witness_map,
    )

    data_dir_a = tmp_path / "data_thinking"
    rc_a = cli_main(
        [
            "run",
            "--targets",
            "claude:m-cli@low",
            "codex:m-cli",
            "--thinking",
            "high",
            "--games",
            "sokoban",
            "--levels",
            puzzle.id,
            "--display",
            "none",
            "--quiet",
            "--data-dir",
            str(data_dir_a),
            "--claude-bin",
            str(fake_claude),
            "--codex-bin",
            str(fake_codex),
        ]
    )
    assert rc_a == 0

    audits_a = [
        json.loads(line)
        for line in audit_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(audits_a) == 2
    claude_audit_a = next(a for a in audits_a if a["backend"] == "claude")
    codex_audit_a = next(a for a in audits_a if a["backend"] == "codex")
    assert claude_audit_a["effort"] == "low"
    assert claude_audit_a["has_effort_env"] is False
    assert codex_audit_a["effort"] == "high"

    with BenchmarkDB(data_dir_a / "benchmark_v1.db") as db:
        runs_a = db.query_all_runs()
        by_type_a = {r["llm_type"]: r for r in runs_a}
        assert by_type_a[LLM_TYPE_CLAUDE_CODE]["thinking"] == "low"
        assert by_type_a[LLM_TYPE_CODEX]["thinking"] == "high"

    # --thinking none disables thinking: Claude omits --effort & strips env; Codex gets "none"
    data_dir_b = tmp_path / "data_no_thinking"
    before_b = len(audits_a)
    rc_b = cli_main(
        [
            "run",
            "--targets",
            "claude:m-none",
            "codex:m-none",
            "--thinking",
            "none",
            "--games",
            "sokoban",
            "--levels",
            puzzle.id,
            "--display",
            "none",
            "--quiet",
            "--data-dir",
            str(data_dir_b),
            "--claude-bin",
            str(fake_claude),
            "--codex-bin",
            str(fake_codex),
        ]
    )
    assert rc_b == 0

    audits_b = [
        json.loads(line)
        for line in audit_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][before_b:]
    assert len(audits_b) == 2
    claude_audit_b = next(a for a in audits_b if a["backend"] == "claude")
    codex_audit_b = next(a for a in audits_b if a["backend"] == "codex")
    assert claude_audit_b["effort"] is None
    assert claude_audit_b["has_effort_env"] is False
    assert codex_audit_b["effort"] == "none"

    with BenchmarkDB(data_dir_b / "benchmark_v1.db") as db:
        runs_b = db.query_all_runs()
        assert len(runs_b) == 2
        assert all(r["thinking"] == "none" for r in runs_b)


def test_cli_eco_mode_validation_backfill_and_resume_after_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify cli/run_cli.py --eco validation, backfill, real-run preservation, and halt/resume."""
    from puregamebench.storage.eco import ECO_ASSUMED_STATUS
    from puregamebench_cli.cli import main as cli_main

    # 1. --eco requires explicit --games (reject omitted or 'all')
    for bad_argv in (
        ["run", "--targets", "codex:gpt-6.3-astra", "--thinking", "low", "--eco"],
        ["run", "--targets", "codex:gpt-6.3-astra", "--thinking", "low", "--games", "all", "--eco"],
    ):
        rc_bad = cli_main(bad_argv)
        err_bad = capsys.readouterr().err
        assert rc_bad == 2
        assert "--eco requires explicit --games" in err_bad

    # 2. Fake Codex run with --eco: halt on quota -> no backfill yet; resume -> backfills untested core games
    suite = load_suite("official", resolve_paths(), games=["sokoban", "cube"], verify_hash=True)
    soko_puzzle = suite.puzzles_by_game["sokoban"][0]
    witness_map = {soko_puzzle.id: soko_puzzle.witness["tool_calls"]}

    claude_home = tmp_path / "claude_home"
    codex_home = tmp_path / "codex_home"
    claude_home.mkdir()
    codex_home.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    lock_file = tmp_path / "eco.lock"
    audit_file = tmp_path / "eco_audit.jsonl"
    behavior_file = tmp_path / "eco_behavior.json"
    fake_claude = _make_fake_claude_script(
        tmp_path / "fake_claude.py",
        claude_home=claude_home,
        lock_file=lock_file,
        audit_file=audit_file,
        witness_by_puzzle_id=witness_map,
        behavior_file=behavior_file,
    )
    fake_codex = _make_fake_codex_script(
        tmp_path / "fake_codex.py",
        codex_home=codex_home,
        lock_file=lock_file,
        audit_file=audit_file,
        witness_by_puzzle_id=witness_map,
        behavior_file=behavior_file,
    )

    data_dir = tmp_path / "data_eco"
    # Pre-seed an existing REAL complete run for cube under Codex + low thinking
    with BenchmarkDB(data_dir / "benchmark_v1.db") as db:
        db.upsert_batch(
            "prior_codex_cube",
            suite_type="official",
            suite_id=suite.suite_id,
            games=["cube"],
            models=[{"model": "gpt-6.3-astra", "thinking": "low", "llm_type": LLM_TYPE_CODEX}],
            status="complete",
        )
        cube_puzzles = suite.puzzles_by_game["cube"]
        db.upsert_run(
            "real-codex-cube",
            batch_id="prior_codex_cube",
            game_id="cube",
            model="gpt-6.3-astra",
            llm_type=LLM_TYPE_CODEX,
            thinking="low",
            suite_type="official",
            suite_id=suite.suite_id,
            suite_version=suite.suite_version,
            rules_version="2.0",
            game_file_hash=suite.game_file_hashes["cube"],
            suite_manifest_hash=suite.manifest_hash,
            expected_count=len(cube_puzzles),
            is_complete=True,
            started_at="2026-12-20T00:00:00.000Z",
            finished_at="2026-12-20T00:05:00.000Z",
            status="complete",
            passed_count=14,
            total_count=len(cube_puzzles),
            weighted_score=31.5,
            max_weighted_score=37.5,
            total_input_tokens=3000,
            total_output_tokens=600,
            total_duration_ms=50_000,
            total_steps=45,
        )
        db.flush()

    # First run hits quota -> halted target must NOT be eco-backfilled
    behavior_file.write_text(json.dumps({"codex": ["quota_exhausted"]}), encoding="utf-8")
    rc1 = cli_main(
        [
            "run",
            "--targets",
            "codex:gpt-6.3-astra",
            "--thinking",
            "low",
            "--games",
            "sokoban",
            "--levels",
            soko_puzzle.id,
            "--eco",
            "--no-wait-on-limit",
            "--display",
            "none",
            "--data-dir",
            str(data_dir),
            "--claude-bin",
            str(fake_claude),
            "--codex-bin",
            str(fake_codex),
        ]
    )
    assert rc1 == 1
    capsys.readouterr()

    with BenchmarkDB(data_dir / "benchmark_v1.db") as db:
        batches = [b for b in db.query_batches() if b["batch_id"] != "prior_codex_cube"]
        assert len(batches) == 1
        batch_id = str(batches[0]["batch_id"])
        assert json.loads(batches[0]["cli_args_json"])["eco"] is True
        eco_runs_before = [
            r for r in db.query_all_runs(batch_id=batch_id) if r["status"] == ECO_ASSUMED_STATUS
        ]
        assert eco_runs_before == []

    # Resume WITHOUT repeating --eco -> restores eco=True, solves sokoban, backfills 10 other core games (preserving real cube!)
    behavior_file.write_text(json.dumps({"codex": ["solve"]}), encoding="utf-8")
    rc2 = cli_main(
        [
            "run",
            "--resume",
            batch_id,
            "--display",
            "none",
            "--data-dir",
            str(data_dir),
            "--claude-bin",
            str(fake_claude),
            "--codex-bin",
            str(fake_codex),
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Eco mode: backfilled 10 untested core game run(s)" in out2
    assert "preserved 1 existing real complete run(s)" in out2

    with BenchmarkDB(data_dir / "benchmark_v1.db") as db:
        eco_runs_after = [
            r for r in db.query_all_runs(batch_id=batch_id) if r["status"] == ECO_ASSUMED_STATUS
        ]
        assert len(eco_runs_after) == 10
        eco_gids = {r["game_id"] for r in eco_runs_after}
        assert "sokoban" not in eco_gids
        assert "cube" not in eco_gids
        assert all(
            r["llm_type"] == LLM_TYPE_CODEX
            and r["thinking"] == "low"
            and r["is_complete"] == 1
            and r["passed_count"] == 15
            and r["total_count"] == 15
            and r["weighted_score"] == 37.5
            and r["total_input_tokens"] == 0
            and r["total_output_tokens"] == 0
            and r["total_duration_ms"] == 0
            for r in eco_runs_after
        )



