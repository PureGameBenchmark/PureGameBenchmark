"""TDD tests for quota/rate-limit reset-time parsing and wait-and-retry orchestration."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import pytest

from puregamebench.core.events import EventBus
from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import TerminalReason
from puregamebench.core.registry import GameRegistry
from puregamebench.storage.db import BenchmarkDB
from puregamebench.suites.loader import load_suite

from puregamebench_cli.backends.base import classify_error_text
from puregamebench_cli.backends.claude_code import ClaudeCodeBackend
from puregamebench_cli.backends.codex import CodexBackend
from puregamebench_cli.cli import main as cli_main
from puregamebench_cli.models import parse_target_spec
from puregamebench_cli.orchestrator import CliOrchestrator
from puregamebench_cli.rate_limit import parse_reset_time_from_text

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _dump_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )


def _make_limit_fake_claude(
    script_path: Path,
    *,
    claude_home: Path,
    witness_by_puzzle_id: dict[str, list[dict[str, Any]]],
    actions_file: Path,
) -> Path:
    """Fake Claude CLI that replays scripted limit/solve actions from ``actions_file``."""
    code = f"""#!{sys.executable}
import json
import os
from pathlib import Path
import subprocess
import sys

CLAUDE_HOME = {str(claude_home)!r}
WITNESS_BY_ID = {json.dumps(witness_by_puzzle_id)!r}
ACTIONS_FILE = {str(actions_file)!r}


def _arg(args, flag):
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
    return None


def main():
    args = sys.argv[1:]
    _ = sys.stdin.read()
    session_id = _arg(args, "--session-id") or "sess-default"
    mcp_cfg_path = _arg(args, "--mcp-config")
    model = _arg(args, "--model") or "fake-claude"

    actions = json.loads(Path(ACTIONS_FILE).read_text(encoding="utf-8"))
    action = actions.pop(0) if actions else {{"mode": "solve"}}
    Path(ACTIONS_FILE).write_text(json.dumps(actions), encoding="utf-8")

    mode = action.get("mode", "solve")

    if mode in ("quota", "rate_limit"):
        if "rate_limit_event" in action:
            print(json.dumps(action["rate_limit_event"]), flush=True)
        print(
            json.dumps(
                {{
                    "type": "result",
                    "subtype": "error_during_execution",
                    "is_error": True,
                    "session_id": session_id,
                    "result": action["message"],
                }}
            ),
            flush=True,
        )
        return int(action.get("exit_code", 0))

    # Solve via real stdio MCP server
    mcp_cfg = json.loads(Path(mcp_cfg_path).read_text(encoding="utf-8"))
    srv = mcp_cfg["mcpServers"]["game"]
    env = os.environ.copy()
    env.update(srv.get("env") or {{}})
    puzzle_raw = json.loads(Path(srv["env"]["PGB_CLI_PUZZLE_FILE"]).read_text(encoding="utf-8"))
    witness_calls = json.loads(WITNESS_BY_ID)[puzzle_raw["id"]]

    proc = subprocess.Popen(
        [srv["command"], *srv["args"]],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
    )

    def rpc(msg):
        proc.stdin.write(json.dumps(msg) + "\\n")
        proc.stdin.flush()
        if "id" not in msg:
            return None
        return json.loads(proc.stdout.readline())

    rpc({{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {{"protocolVersion": "2024-11-05", "capabilities": {{}}, "clientInfo": {{"name": "fake", "version": "1"}}}}}})
    rpc({{"jsonrpc": "2.0", "method": "notifications/initialized"}})
    rpc({{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}})

    cwd = Path.cwd().resolve()
    slug = str(cwd).replace("/", "-")
    log_dir = Path(CLAUDE_HOME) / "projects" / slug
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{{session_id}}.jsonl"
    log_rows = []
    rpc_id = 10

    for idx, call in enumerate(witness_calls):
        rpc_id += 1
        call_args = call["arguments"]
        resp = rpc({{"jsonrpc": "2.0", "id": rpc_id, "method": "tools/call", "params": {{"name": call["name"], "arguments": call_args}}}})
        txt = resp["result"]["content"][0]["text"]
        tid = f"toolu_{{idx}}"
        log_rows.append(
            {{
                "type": "assistant",
                "sessionId": session_id,
                "version": "2.1.348",
                "message": {{
                    "id": f"msg_{{idx}}",
                    "role": "assistant",
                    "model": model,
                    "content": [{{"type": "tool_use", "id": tid, "name": f"mcp__game__{{call['name']}}", "input": call_args}}],
                    "stop_reason": "tool_use",
                    "usage": {{"input_tokens": 100, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 0, "output_tokens": 20}},
                }},
            }}
        )
        log_rows.append(
            {{
                "type": "user",
                "sessionId": session_id,
                "message": {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": tid, "content": txt}}]}},
            }}
        )

    if mode == "solve_then_rate_limit":
        log_rows.append(
            {{
                "type": "assistant",
                "sessionId": session_id,
                "isApiErrorMessage": True,
                "error": "rate_limit",
                "message": {{"id": "msg_post_err", "role": "assistant", "content": [{{"type": "text", "text": "Rate limit reached. Please try again in 60s."}}]}},
            }}
        )

    log_path.write_text("".join(json.dumps(r) + "\\n" for r in log_rows), encoding="utf-8")
    proc.stdin.close()
    proc.wait(timeout=10)

    print(
        json.dumps(
            {{
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "session_id": session_id,
                "usage": {{"input_tokens": 100, "cache_read_input_tokens": 50, "cache_creation_input_tokens": 0, "output_tokens": 20}},
            }}
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""
    script_path.write_text(code, encoding="utf-8")
    os.chmod(script_path, 0o755)
    return script_path


def test_parse_reset_time_from_text_all_cli_formats() -> None:
    now = datetime(2026, 12, 16, 22, 0, 0, tzinfo=timezone.utc)

    # 1. Claude Code "hit your limit" error classification + clock time + IANA TZ
    msg_claude_1 = "You've hit your limit · resets 11:30pm (UTC)"
    assert classify_error_text(msg_claude_1) == "quota_exhausted"
    hint1 = parse_reset_time_from_text(msg_claude_1, now=now)
    assert hint1 is not None
    assert hint1.is_absolute is True
    assert hint1.delay_sec == pytest.approx(5400.0, abs=1.0)

    # 2. Claude Code next-day clock rollover in America/Chicago (UTC-6 in Dec: 22:00Z = 4:00pm CST)
    msg_claude_2 = "You've hit your 5-hour limit · resets 4:10am (America/Chicago)"
    hint2 = parse_reset_time_from_text(msg_claude_2, now=now)
    assert hint2 is not None
    # 4:10am CST next day = 10:10Z -> 12h 10m = 43800s from 22:00Z
    assert hint2.delay_sec == pytest.approx(43800.0, abs=1.0)

    # 3. Claude Code month/day + time + TZ
    msg_claude_3 = "You've hit your limit · resets Dec 17, 4:10am (America/New_York)"
    hint3 = parse_reset_time_from_text(msg_claude_3, now=now)
    assert hint3 is not None
    # Dec 17 04:10 EST (UTC-5) = Dec 17 09:10Z -> 11h 10m = 40200s from Dec 16 22:00Z
    assert hint3.delay_sec == pytest.approx(40200.0, abs=1.0)

    # 4. Year rollover (Dec 31 -> Jan 2)
    now_nye = datetime(2026, 12, 31, 20, 0, 0, tzinfo=timezone.utc)
    hint_nye = parse_reset_time_from_text(
        "You've hit your limit · resets Jan 2, 8:00am (UTC)", now=now_nye
    )
    assert hint_nye is not None
    assert hint_nye.delay_sec == pytest.approx(36 * 3600.0, abs=1.0)

    # 5. Claude pipe-delimited epoch timestamp
    target_epoch = int(now.timestamp()) + 1800
    hint_pipe = parse_reset_time_from_text(
        f"Claude AI usage limit reached|{target_epoch}", now=now
    )
    assert hint_pipe is not None
    assert hint_pipe.is_absolute is True
    assert hint_pipe.delay_sec == pytest.approx(1800.0, abs=1.0)

    # 6. Codex relative multi-unit durations (days/hours/minutes/seconds/ms)
    hint_codex_hm = parse_reset_time_from_text(
        "You've hit your usage limit. Upgrade to Pro (https://openai.com/chatgpt/pricing) or try again in 4 hours 25 minutes.",
        now=now,
    )
    assert hint_codex_hm is not None
    assert hint_codex_hm.is_absolute is False
    assert hint_codex_hm.delay_sec == pytest.approx(4 * 3600 + 25 * 60, abs=1.0)

    hint_codex_d = parse_reset_time_from_text(
        "You've hit your usage limit. Upgrade to Pro or try again in 6 days 2 hours 25 minutes.",
        now=now,
    )
    assert hint_codex_d is not None
    assert hint_codex_d.delay_sec == pytest.approx(
        6 * 86400 + 2 * 3600 + 25 * 60, abs=1.0
    )

    hint_sec = parse_reset_time_from_text(
        "Rate limit reached on TPM. Please try again in 6.514s.", now=now
    )
    assert hint_sec is not None
    assert hint_sec.delay_sec == pytest.approx(6.514, abs=0.01)

    hint_ms = parse_reset_time_from_text(
        "Rate limit reached. Please try again in 450ms.", now=now
    )
    assert hint_ms is not None
    assert hint_ms.delay_sec == pytest.approx(0.45, abs=0.01)

    hint_compact = parse_reset_time_from_text(
        "Too many requests, resets in 1h 5m 10s.", now=now
    )
    assert hint_compact is not None
    assert hint_compact.delay_sec == pytest.approx(3910.0, abs=1.0)

    # 7. Codex absolute date + ordinal + time
    hint_ord = parse_reset_time_from_text(
        "You've hit your usage limit. Please try again at Dec 17th, 2026 1:30 AM (UTC).",
        now=now,
    )
    assert hint_ord is not None
    assert hint_ord.is_absolute is True
    assert hint_ord.delay_sec == pytest.approx(3.5 * 3600.0, abs=1.0)

    # 8. RFC-3339 / ISO-8601, UTC+offset TZ, & Retry-After header
    hint_iso = parse_reset_time_from_text(
        "Rate limit exceeded; resets at 2026-12-17T00:15:00Z", now=now
    )
    assert hint_iso is not None
    assert hint_iso.delay_sec == pytest.approx(2.25 * 3600.0, abs=1.0)

    hint_utc8 = parse_reset_time_from_text(
        "You've hit your limit · resets 7:00am (UTC+8)", now=now
    )
    assert hint_utc8 is not None
    # 22:00Z = 06:00 UTC+8 -> 07:00 UTC+8 is 1 hour = 3600s later
    assert hint_utc8.delay_sec == pytest.approx(3600.0, abs=1.0)

    hint_ra = parse_reset_time_from_text("HTTP 429 Retry-After: 42", now=now)
    assert hint_ra is not None
    assert hint_ra.delay_sec == pytest.approx(42.0, abs=0.1)

    # 9. Anti-false-positive: "5-hour" / "7-day" limit labels MUST NOT parse as durations!
    assert parse_reset_time_from_text("5-hour usage limit reached for your plan.", now=now) is None
    assert parse_reset_time_from_text("Weekly 7-day limit exceeded; check billing.", now=now) is None
    assert parse_reset_time_from_text("HTTP 429 error on turn 5", now=now) is None
    assert parse_reset_time_from_text("", now=now) is None


def test_backend_parsers_extract_structured_reset_timestamps(tmp_path: Path) -> None:
    stderr_empty = tmp_path / "stderr.log"
    stderr_empty.write_text("", encoding="utf-8")

    # 1. Claude Code rejected rate_limit_event extracts resetsAt
    claude = ClaudeCodeBackend()
    stdout_cl_rej = tmp_path / "claude_rej.jsonl"
    _dump_jsonl(
        stdout_cl_rej,
        [
            {
                "type": "rate_limit_event",
                "rate_limit_info": {
                    "status": "rejected",
                    "resetsAt": 1765930000,
                    "rateLimitType": "five_hour",
                },
            },
            {
                "type": "result",
                "subtype": "error_during_execution",
                "is_error": True,
                "result": "You've hit your 5-hour limit",
            },
        ],
    )
    sess_cl = claude.parse_session(
        None, stdout_cl_rej, stderr_empty, allowed_tools={"guess"}, exit_code=0
    )
    assert sess_cl.error_kind == "quota_exhausted"
    assert sess_cl.reset_at_epoch_sec == pytest.approx(1765930000.0, abs=0.1)
    assert "5-hour limit" in sess_cl.error_message

    # 2. Claude Code allowed rate_limit_event on clean session MUST NOT flag an error
    stdout_cl_ok = tmp_path / "claude_ok.jsonl"
    _dump_jsonl(
        stdout_cl_ok,
        [
            {
                "type": "rate_limit_event",
                "rate_limit_info": {
                    "status": "allowed",
                    "resetsAt": 1765930000,
                    "rateLimitType": "five_hour",
                },
            },
            {"type": "result", "subtype": "success", "is_error": False},
        ],
    )
    sess_cl_ok = claude.parse_session(
        None, stdout_cl_ok, stderr_empty, allowed_tools={"guess"}, exit_code=0
    )
    assert sess_cl_ok.error_kind == "none"

    # 3. Codex rollout token_count.rate_limits picks exhausted primary (NOT unexhausted secondary)
    codex = CodexBackend()
    rollout_cx = tmp_path / "codex_rollout.jsonl"
    _dump_jsonl(
        rollout_cx,
        [
            {"type": "session_meta", "payload": {"id": "thr-rl"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {},
                    "rate_limits": {
                        "primary": {"used_percent": 100.0, "window_minutes": 300, "resets_at": 1765930000},
                        "secondary": {"used_percent": 25.0, "window_minutes": 10080, "resets_at": 1766500000},
                    },
                },
            },
        ],
    )
    stdout_cx = tmp_path / "codex_stdout.jsonl"
    _dump_jsonl(
        stdout_cx,
        [
            {"type": "thread.started", "thread_id": "thr-rl"},
            {"type": "turn.failed", "error": {"message": "You've hit your usage limit."}},
        ],
    )
    sess_cx = codex.parse_session(
        rollout_cx, stdout_cx, stderr_empty, allowed_tools={"guess"}, exit_code=1
    )
    assert sess_cx.error_kind == "quota_exhausted"
    assert sess_cx.reset_at_epoch_sec == pytest.approx(1765930000.0, abs=0.1)

    # 4. Codex when BOTH primary and secondary are exhausted -> picks the later reset timestamp
    rollout_cx2 = tmp_path / "codex_rollout2.jsonl"
    _dump_jsonl(
        rollout_cx2,
        [
            {"type": "session_meta", "payload": {"id": "thr-rl2"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {},
                    "rate_limits": {
                        "primary": {"used_percent": 100.0, "window_minutes": 300, "resets_at": 1765930000},
                        "secondary": {"used_percent": 100.0, "window_minutes": 10080, "resets_at": 1766500000},
                    },
                },
            },
        ],
    )
    sess_cx2 = codex.parse_session(
        rollout_cx2, stdout_cx, stderr_empty, allowed_tools={"guess"}, exit_code=1
    )
    assert sess_cx2.reset_at_epoch_sec == pytest.approx(1766500000.0, abs=0.1)


def test_orchestrator_real_wait_retries_in_place_and_excludes_wait_from_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = load_suite("official", resolve_paths(), games=["sokoban"], verify_hash=True)
    reg = GameRegistry().discover_builtins()
    plugin = reg.get("sokoban")
    puzzle = suite.puzzles_by_game["sokoban"][0]
    witness_map = {puzzle.id: puzzle.witness["tool_calls"]}

    claude_home = tmp_path / "claude_home"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    actions_file = tmp_path / "actions.json"
    actions_file.write_text(
        json.dumps(
            [
                {
                    "mode": "quota",
                    "message": "You've hit your 5-hour limit. Please try again in 0.45s.",
                },
                {"mode": "solve"},
            ]
        ),
        encoding="utf-8",
    )
    fake_claude = _make_limit_fake_claude(
        tmp_path / "fake_claude.py",
        claude_home=claude_home,
        witness_by_puzzle_id=witness_map,
        actions_file=actions_file,
    )

    data_dir = tmp_path / "data"
    status_lines: list[str] = []
    events: list[tuple[str, dict[str, Any]]] = []
    bus = EventBus()
    sub = bus.subscribe(maxsize=256)

    def _drain() -> None:
        for ev in sub:
            events.append((ev.type, dict(ev.payload)))

    ev_thread = threading.Thread(target=_drain, daemon=True)
    ev_thread.start()

    try:
        with BenchmarkDB(data_dir / "benchmark_v1.db") as db:
            orch = CliOrchestrator(
                db=db,
                event_bus=bus,
                replays_dir=data_dir / "replays",
                logs_dir=data_dir / "logs",
                data_root=data_dir,
                repo_root=_REPO_ROOT,
                backends={
                    "claude": ClaudeCodeBackend(
                        executable=str(fake_claude), claude_home=claude_home
                    )
                },
                wait_on_limit=True,
                reset_buffer_sec=0.05,
                on_wait_status=status_lines.append,
            )
            t0 = time.monotonic()
            summary = orch.run_batch(
                targets=[parse_target_spec("claude:wait-model@low")],
                suite_type="official",
                suite_id=suite.suite_id,
                suite_version=suite.suite_version,
                suite_manifest_hash=suite.manifest_hash,
                game_file_hashes=suite.game_file_hashes,
                plugins_by_game={"sokoban": plugin},
                puzzles_by_game={"sokoban": [puzzle]},
                expected_counts_by_game={"sokoban": 1},
                limits_by_game={"sokoban": plugin.meta.default_limits},
                stop_event=threading.Event(),
            )
            wall_sec = time.monotonic() - t0

            assert wall_sec >= 0.45
            assert orch.halted_targets == {}
            assert summary.status == "complete"
            assert summary.models[0].passed_count == 1
            assert len(summary.models[0].attempts) == 1

            att = summary.models[0].attempts[0]
            assert att.passed is True
            assert att.terminal == TerminalReason.SOLVED
            # CRITICAL: wait time (~500ms) MUST NOT be counted in attempt/run/ranking duration!
            assert att.duration_ms < 400
            assert summary.models[0].total_duration_ms == att.duration_ms
            assert summary.ranking[0].total_duration_ms == att.duration_ms
            assert att.extra_metrics.get("cli_limit_retries") == 1
            assert int(att.extra_metrics.get("cli_limit_wait_ms", 0)) >= 400

            # DB has ONLY the final retried attempt (no duplicate junk api_error row!)
            runs = db.query_all_runs(batch_id=summary.batch_id)
            assert len(runs) == 1
            assert runs[0]["total_duration_ms"] == att.duration_ms
            db_attempts = db.query_attempts(run_id=runs[0]["run_id"])
            assert len(db_attempts) == 1
            assert db_attempts[0]["terminal"] == "solved"
            assert db_attempts[0]["duration_ms"] == att.duration_ms

            replay = json.loads(Path(att.replay_path).read_text(encoding="utf-8"))
            assert replay["duration_ms"] == att.duration_ms
    finally:
        sub.close()
        bus.close()
        ev_thread.join(timeout=2.0)

    assert any(et == "rate_limit_wait" for et, _ in events)
    level_finished_events = [p for et, p in events if et == "level_finished"]
    assert len(level_finished_events) == 1
    assert level_finished_events[0]["passed"] is True
    assert any("WAIT" in line for line in status_lines)


def test_orchestrator_wait_edge_cases_absolute_backoff_ctrl_c_caps_and_post_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = load_suite("official", resolve_paths(), games=["sokoban"], verify_hash=True)
    reg = GameRegistry().discover_builtins()
    plugin = reg.get("sokoban")
    puzzle = suite.puzzles_by_game["sokoban"][0]
    witness_map = {puzzle.id: puzzle.witness["tool_calls"]}

    claude_home = tmp_path / "claude_home"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    actions_file = tmp_path / "actions.json"
    fake_claude = _make_limit_fake_claude(
        tmp_path / "fake_claude.py",
        claude_home=claude_home,
        witness_by_puzzle_id=witness_map,
        actions_file=actions_file,
    )

    fixed_now = datetime(2026, 12, 16, 22, 0, 0, tzinfo=timezone.utc)

    # 1. Absolute reset time ("resets 11:30pm (UTC)" = 5400s) + rate_limited backoff (no time) -> retries & solves
    actions_file.write_text(
        json.dumps(
            [
                {"mode": "quota", "message": "You've hit your limit · resets 11:30pm (UTC)"},
                {"mode": "rate_limit", "message": "HTTP 429 Too Many Requests"},
                {"mode": "solve"},
            ]
        ),
        encoding="utf-8",
    )
    recorded_waits: list[float] = []

    def _fake_wait(sec: float, stop_ev: threading.Event | None) -> bool:
        del stop_ev
        recorded_waits.append(sec)
        return True

    data_1 = tmp_path / "data_1"
    with BenchmarkDB(data_1 / "benchmark_v1.db") as db:
        bus = EventBus()
        try:
            orch = CliOrchestrator(
                db=db,
                event_bus=bus,
                replays_dir=data_1 / "replays",
                logs_dir=data_1 / "logs",
                data_root=data_1,
                repo_root=_REPO_ROOT,
                backends={
                    "claude": ClaudeCodeBackend(
                        executable=str(fake_claude), claude_home=claude_home
                    )
                },
                wait_on_limit=True,
                reset_buffer_sec=5.0,
                rate_limit_fallback_wait_sec=30.0,
                now_fn=lambda: fixed_now,
                wait_fn=_fake_wait,
            )
            summary = orch.run_batch(
                targets=[parse_target_spec("claude:abs-model@low")],
                suite_type="official",
                suite_id=suite.suite_id,
                suite_version=suite.suite_version,
                suite_manifest_hash=suite.manifest_hash,
                game_file_hashes=suite.game_file_hashes,
                plugins_by_game={"sokoban": plugin},
                puzzles_by_game={"sokoban": [puzzle]},
                expected_counts_by_game={"sokoban": 1},
                limits_by_game={"sokoban": plugin.meta.default_limits},
                stop_event=threading.Event(),
            )
            assert summary.status == "complete"
            assert summary.models[0].passed_count == 1
            assert len(recorded_waits) == 2
            assert recorded_waits[0] == pytest.approx(5405.0, abs=1.0)
            assert recorded_waits[1] == pytest.approx(30.0, abs=0.5)
        finally:
            bus.close()

    # 2. Exceeds max_limit_wait_sec (6 days > 21600s) -> halts immediately without waiting
    actions_file.write_text(
        json.dumps(
            [
                {
                    "mode": "quota",
                    "message": "You've hit your usage limit. Try again in 6 days 2 hours.",
                },
                {"mode": "solve"},
            ]
        ),
        encoding="utf-8",
    )
    recorded_waits.clear()
    data_2 = tmp_path / "data_2"
    with BenchmarkDB(data_2 / "benchmark_v1.db") as db:
        bus = EventBus()
        try:
            orch2 = CliOrchestrator(
                db=db,
                event_bus=bus,
                replays_dir=data_2 / "replays",
                logs_dir=data_2 / "logs",
                data_root=data_2,
                repo_root=_REPO_ROOT,
                backends={
                    "claude": ClaudeCodeBackend(
                        executable=str(fake_claude), claude_home=claude_home
                    )
                },
                wait_on_limit=True,
                max_limit_wait_sec=21600.0,
                wait_fn=_fake_wait,
            )
            sum2 = orch2.run_batch(
                targets=[parse_target_spec("claude:cap-model@low")],
                suite_type="official",
                suite_id=suite.suite_id,
                suite_version=suite.suite_version,
                suite_manifest_hash=suite.manifest_hash,
                game_file_hashes=suite.game_file_hashes,
                plugins_by_game={"sokoban": plugin},
                puzzles_by_game={"sokoban": [puzzle]},
                expected_counts_by_game={"sokoban": 1},
                limits_by_game={"sokoban": plugin.meta.default_limits},
                stop_event=threading.Event(),
            )
            assert recorded_waits == []
            assert sum2.status == "halted"
            assert len(orch2.halted_targets) == 1
            reason = next(iter(orch2.halted_targets.values()))
            assert "max-limit-wait-sec" in reason or "exceeds" in reason
        finally:
            bus.close()

    # 3. Real Ctrl+C (stop_event.set()) during wait wakes immediately and leaves run resumable
    actions_file.write_text(
        json.dumps(
            [
                {"mode": "quota", "message": "You've hit your 5-hour limit. Try again in 30s."},
                {"mode": "solve"},
            ]
        ),
        encoding="utf-8",
    )
    data_3 = tmp_path / "data_3"
    stop_ev = threading.Event()
    timer = threading.Timer(0.12, stop_ev.set)
    timer.start()
    try:
        with BenchmarkDB(data_3 / "benchmark_v1.db") as db:
            bus = EventBus()
            try:
                orch3 = CliOrchestrator(
                    db=db,
                    event_bus=bus,
                    replays_dir=data_3 / "replays",
                    logs_dir=data_3 / "logs",
                    data_root=data_3,
                    repo_root=_REPO_ROOT,
                    backends={
                        "claude": ClaudeCodeBackend(
                            executable=str(fake_claude), claude_home=claude_home
                        )
                    },
                    wait_on_limit=True,
                )
                t0 = time.monotonic()
                sum3 = orch3.run_batch(
                    targets=[parse_target_spec("claude:ctrlc-model@low")],
                    suite_type="official",
                    suite_id=suite.suite_id,
                    suite_version=suite.suite_version,
                    suite_manifest_hash=suite.manifest_hash,
                    game_file_hashes=suite.game_file_hashes,
                    plugins_by_game={"sokoban": plugin},
                    puzzles_by_game={"sokoban": [puzzle]},
                    expected_counts_by_game={"sokoban": 1},
                    limits_by_game={"sokoban": plugin.meta.default_limits},
                    stop_event=stop_ev,
                )
                elapsed = time.monotonic() - t0
                assert elapsed < 3.0
                assert sum3.interrupted is True
                assert sum3.status == "interrupted"
                # No aborted quota-hit row persisted when interrupted during wait
                runs3 = db.query_all_runs(batch_id=sum3.batch_id)
                assert len(runs3) == 1
                assert db.query_attempts(run_id=runs3[0]["run_id"]) == []
            finally:
                bus.close()
    finally:
        timer.cancel()

    # 4. --no-wait-on-limit CLI flag disables waiting even when reset time is present
    actions_file.write_text(
        json.dumps(
            [
                {"mode": "quota", "message": "You've hit your 5-hour limit. Try again in 2s."},
                {"mode": "solve"},
            ]
        ),
        encoding="utf-8",
    )
    data_4 = tmp_path / "data_4"
    t0 = time.monotonic()
    rc = cli_main(
        [
            "run",
            "--targets",
            "claude:nowait@low",
            "--games",
            "sokoban",
            "--levels",
            puzzle.id,
            "--display",
            "none",
            "--quiet",
            "--no-wait-on-limit",
            "--data-dir",
            str(data_4),
            "--claude-bin",
            str(fake_claude),
        ]
    )
    assert rc == 1
    assert (time.monotonic() - t0) < 1.5

    # 5. Post-terminal rate limit after SOLVED MUST NOT retry or discard SOLVED result
    actions_file.write_text(
        json.dumps([{"mode": "solve_then_rate_limit"}]),
        encoding="utf-8",
    )
    recorded_waits.clear()
    data_5 = tmp_path / "data_5"
    with BenchmarkDB(data_5 / "benchmark_v1.db") as db:
        bus = EventBus()
        try:
            orch5 = CliOrchestrator(
                db=db,
                event_bus=bus,
                replays_dir=data_5 / "replays",
                logs_dir=data_5 / "logs",
                data_root=data_5,
                repo_root=_REPO_ROOT,
                backends={
                    "claude": ClaudeCodeBackend(
                        executable=str(fake_claude), claude_home=claude_home
                    )
                },
                wait_on_limit=True,
                wait_fn=_fake_wait,
            )
            sum5 = orch5.run_batch(
                targets=[parse_target_spec("claude:post-term@low")],
                suite_type="official",
                suite_id=suite.suite_id,
                suite_version=suite.suite_version,
                suite_manifest_hash=suite.manifest_hash,
                game_file_hashes=suite.game_file_hashes,
                plugins_by_game={"sokoban": plugin},
                puzzles_by_game={"sokoban": [puzzle]},
                expected_counts_by_game={"sokoban": 1},
                limits_by_game={"sokoban": plugin.meta.default_limits},
                stop_event=threading.Event(),
            )
            assert recorded_waits == []
            assert sum5.status == "complete"
            assert sum5.models[0].passed_count == 1
        finally:
            bus.close()

    # 6. Exhausting max_limit_retries commits the final attempt and halts cleanly
    actions_file.write_text(
        json.dumps(
            [
                {"mode": "quota", "message": "You've hit your 5-hour limit. Try again in 10s."},
                {"mode": "quota", "message": "You've hit your 5-hour limit. Try again in 10s."},
                {"mode": "quota", "message": "You've hit your 5-hour limit. Try again in 10s."},
                {"mode": "solve"},
            ]
        ),
        encoding="utf-8",
    )
    recorded_waits.clear()
    data_6 = tmp_path / "data_6"
    with BenchmarkDB(data_6 / "benchmark_v1.db") as db:
        bus = EventBus()
        try:
            orch6 = CliOrchestrator(
                db=db,
                event_bus=bus,
                replays_dir=data_6 / "replays",
                logs_dir=data_6 / "logs",
                data_root=data_6,
                repo_root=_REPO_ROOT,
                backends={
                    "claude": ClaudeCodeBackend(
                        executable=str(fake_claude), claude_home=claude_home
                    )
                },
                wait_on_limit=True,
                max_limit_retries=2,
                wait_fn=_fake_wait,
            )
            sum6 = orch6.run_batch(
                targets=[parse_target_spec("claude:exhaust-model@low")],
                suite_type="official",
                suite_id=suite.suite_id,
                suite_version=suite.suite_version,
                suite_manifest_hash=suite.manifest_hash,
                game_file_hashes=suite.game_file_hashes,
                plugins_by_game={"sokoban": plugin},
                puzzles_by_game={"sokoban": [puzzle]},
                expected_counts_by_game={"sokoban": 1},
                limits_by_game={"sokoban": plugin.meta.default_limits},
                stop_event=threading.Event(),
            )
            assert len(recorded_waits) == 2
            assert sum6.status == "halted"
            assert len(orch6.halted_targets) == 1
            runs6 = db.query_all_runs(batch_id=sum6.batch_id)
            assert len(db.query_attempts(run_id=runs6[0]["run_id"])) == 1
            assert db.query_attempts(run_id=runs6[0]["run_id"])[0]["terminal"] == "api_error"
        finally:
            bus.close()
