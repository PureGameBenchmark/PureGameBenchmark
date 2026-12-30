"""TDD tests for quota/rate-limit reset-time parsing and wait-and-retry orchestration (v2)."""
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
from puregamebench.v2.baselines import load_v2_ref_steps, lookup_ref_steps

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
    attempt_log: Path,
) -> Path:
    code = f"""#!{sys.executable}
import json
import os
from pathlib import Path
import subprocess
import sys

CLAUDE_HOME = {str(claude_home)!r}
WITNESS_BY_ID = {json.dumps(witness_by_puzzle_id)!r}
ACTIONS_FILE = {str(actions_file)!r}
ATTEMPT_LOG = {str(attempt_log)!r}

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

    mcp_cfg = json.loads(Path(mcp_cfg_path).read_text(encoding="utf-8"))
    srv = mcp_cfg["mcpServers"]["game"]
    meta_raw = json.loads(srv["env"]["PGB_CLI_META_JSON"])
    with open(ATTEMPT_LOG, "a", encoding="utf-8") as af:
        af.write(json.dumps({{"attempt_id": meta_raw["attempt_id"], "mode": mode}}) + "\\n")

    if mode in ("quota", "rate_limit"):
        if "rate_limit_event" in action:
            print(json.dumps(action["rate_limit_event"]), flush=True)
        print(json.dumps({{"type": "result", "subtype": "error_during_execution", "is_error": True, "session_id": session_id, "result": action["message"]}}), flush=True)
        return int(action.get("exit_code", 0))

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

    rpc({{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {{"protocolVersion": "2024-11-05"}}}})
    rpc({{"jsonrpc": "2.0", "method": "notifications/initialized"}})
    rpc({{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}})

    slug = str(Path.cwd().resolve()).replace("/", "-")
    log_dir = Path(CLAUDE_HOME) / "projects" / slug
    log_dir.mkdir(parents=True, exist_ok=True)
    log_rows = []
    for idx, call in enumerate(witness_calls):
        resp = rpc({{"jsonrpc": "2.0", "id": 10 + idx, "method": "tools/call", "params": {{"name": call["name"], "arguments": call["arguments"]}}}})
        txt = resp["result"]["content"][0]["text"]
        tid = f"toolu_{{idx}}"
        log_rows.append({{"type": "assistant", "sessionId": session_id, "message": {{"id": f"msg_{{idx}}", "role": "assistant", "model": model, "content": [{{"type": "tool_use", "id": tid, "name": f"mcp__game__{{call['name']}}", "input": call["arguments"]}}], "stop_reason": "tool_use", "usage": {{"input_tokens": 100, "output_tokens": 20}}}}}})
        log_rows.append({{"type": "user", "sessionId": session_id, "message": {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": tid, "content": txt}}]}}}})

    if mode == "solve_then_rate_limit":
        log_rows.append({{"type": "assistant", "sessionId": session_id, "isApiErrorMessage": True, "error": "rate_limit", "message": {{"id": "msg_post", "role": "assistant", "content": [{{"type": "text", "text": "Rate limit reached. Please try again in 60s."}}]}}}})

    (log_dir / f"{{session_id}}.jsonl").write_text("".join(json.dumps(r) + "\\n" for r in log_rows), encoding="utf-8")
    proc.stdin.close()
    proc.wait(timeout=10)
    print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "session_id": session_id, "usage": {{"input_tokens": 100, "output_tokens": 20}}}}), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
"""
    script_path.write_text(code, encoding="utf-8")
    os.chmod(script_path, 0o755)
    return script_path


def test_parse_reset_time_from_text_all_cli_formats() -> None:
    fixed = datetime(2026, 12, 16, 22, 0, 0, tzinfo=timezone.utc)
    r1 = parse_reset_time_from_text("You've hit your limit · resets 11:30pm (UTC)", now=fixed)
    assert r1 is not None and r1.reset_at is not None
    assert (r1.reset_at - fixed).total_seconds() == pytest.approx(5400.0, abs=1.0)
    r2 = parse_reset_time_from_text("Please try again in 2m 15s.", now=fixed)
    assert r2 is not None and r2.reset_at is not None
    assert (r2.reset_at - fixed).total_seconds() == pytest.approx(135.0, abs=1.0)
    r3 = parse_reset_time_from_text("You've hit your usage limit. Try again in 6 days 2 hours.", now=fixed)
    assert r3 is not None and r3.reset_at is not None
    assert (r3.reset_at - fixed).total_seconds() == pytest.approx(6 * 86400 + 7200, abs=1.0)
    assert classify_error_text("You've hit your 5-hour usage limit") == "quota_exhausted"
    assert classify_error_text("HTTP 429 Too Many Requests") == "rate_limited"


def test_backend_parsers_extract_structured_reset_timestamps(tmp_path: Path) -> None:
    stderr_empty = tmp_path / "stderr.log"
    stderr_empty.write_text("", encoding="utf-8")

    # Claude rate_limit_event
    claude = ClaudeCodeBackend(claude_home=tmp_path / ".claude")
    stdout_cc = tmp_path / "cc.jsonl"
    _dump_jsonl(
        stdout_cc,
        [
            {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": 1766500123}},
            {"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "You've hit your limit"},
        ],
    )
    sess_cc = claude.parse_session(None, stdout_cc, stderr_empty, allowed_tools={"move"}, exit_code=0)
    assert sess_cc.reset_at_epoch_sec == pytest.approx(1766500123.0, abs=0.1)

    # Codex exhausted primary/secondary rate_limits
    codex = CodexBackend(codex_home=tmp_path / ".codex")
    stdout_cx = tmp_path / "cx.jsonl"
    _dump_jsonl(stdout_cx, [{"type": "turn.failed", "error": {"message": "usage limit reached"}}])
    rollout_cx = tmp_path / "cx_rollout.jsonl"
    _dump_jsonl(
        rollout_cx,
        [
            {"timestamp": "2026-12-16T00:00:00.000Z", "type": "session_meta", "payload": {"id": "t1"}},
            {
                "timestamp": "2026-12-16T00:00:01.000Z",
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "rate_limits": {
                        "primary": {"used_percent": 100.0, "window_minutes": 300, "resets_at": 1766400000},
                        "secondary": {"used_percent": 100.0, "window_minutes": 10080, "resets_at": 1766500000},
                    },
                },
            },
        ],
    )
    sess_cx = codex.parse_session(rollout_cx, stdout_cx, stderr_empty, allowed_tools={"propose"}, exit_code=1)
    assert sess_cx.reset_at_epoch_sec == pytest.approx(1766500000.0, abs=0.1)


def test_orchestrator_wait_allocates_fresh_attempt_id_and_excludes_wait_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = resolve_paths()
    suite = load_suite("official", paths, games=["sokoban"], verify_hash=True)
    ref_data, _ = load_v2_ref_steps(paths.official_dir)
    reg = GameRegistry().discover_builtins()
    plugin = reg.get("sokoban")
    puzzle = suite.puzzles_by_game["sokoban"][0]
    ref_steps = lookup_ref_steps(ref_data, "sokoban", puzzle.id)
    witness_map = {puzzle.id: puzzle.witness["tool_calls"]}

    claude_home = tmp_path / "claude_home"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    actions_file = tmp_path / "actions.json"
    attempt_log = tmp_path / "attempts.jsonl"
    actions_file.write_text(
        json.dumps(
            [
                {"mode": "quota", "message": "You've hit your 5-hour limit. Please try again in 0.45s."},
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
        attempt_log=attempt_log,
    )

    data_dir = tmp_path / "data"
    status_lines: list[str] = []
    events: list[tuple[str, dict[str, Any]]] = []
    bus = EventBus()
    sub = bus.subscribe(maxsize=256)
    ev_thread = threading.Thread(
        target=lambda: [events.append((ev.type, dict(ev.payload))) for ev in sub],
        daemon=True,
    )
    ev_thread.start()

    try:
        with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
            orch = CliOrchestrator(
                db=db,
                event_bus=bus,
                replays_dir=data_dir / "replays",
                logs_dir=data_dir / "logs",
                data_root=data_dir,
                repo_root=_REPO_ROOT,
                backends={"claude": ClaudeCodeBackend(executable=str(fake_claude), claude_home=claude_home)},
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
                expected_counts_by_game={"sokoban": 3},
                ref_steps_by_game={"sokoban": {1: ref_steps}},
                planned_indices_by_game={"sokoban": [1]},
                is_subset_by_game={"sokoban": True},
                stop_event=threading.Event(),
            )
            assert (time.monotonic() - t0) >= 0.45
            assert summary.status == "complete"
            assert orch.halted_targets == {}

            seen = [json.loads(ln) for ln in attempt_log.read_text(encoding="utf-8").splitlines()]
            assert len(seen) == 2
            assert seen[0]["attempt_id"] != seen[1]["attempt_id"]

            att = summary.models[0].attempts[0]
            assert att.passed is True
            assert att.attempt_id == seen[1]["attempt_id"]
            assert att.duration_ms < 400
            assert att.extra_metrics.get("cli_limit_retries") == 1
            assert int(att.extra_metrics.get("cli_limit_wait_ms", 0)) >= 400

            runs = db.query_all_runs(batch_id=summary.batch_id)
            assert len(runs) == 1
            db_atts = db.query_attempts(run_id=runs[0]["run_id"])
            assert len(db_atts) == 1
            assert db_atts[0]["reflection_calls"] == 0
            assert db_atts[0]["tool_calls"] == att.tool_calls
    finally:
        sub.close()
        bus.close()
        ev_thread.join(timeout=2.0)

    assert any(et == "rate_limit_wait" for et, _ in events)
    assert any("WAIT" in line for line in status_lines)


def test_orchestrator_wait_edge_cases_caps_ctrl_c_no_wait_and_post_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = resolve_paths()
    suite = load_suite("official", paths, games=["sokoban"], verify_hash=True)
    ref_data, _ = load_v2_ref_steps(paths.official_dir)
    reg = GameRegistry().discover_builtins()
    plugin = reg.get("sokoban")
    puzzle = suite.puzzles_by_game["sokoban"][0]
    ref_steps = lookup_ref_steps(ref_data, "sokoban", puzzle.id)
    witness_map = {puzzle.id: puzzle.witness["tool_calls"]}

    claude_home = tmp_path / "claude_home"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    actions_file = tmp_path / "actions.json"
    attempt_log = tmp_path / "attempts.jsonl"
    fake_claude = _make_limit_fake_claude(
        tmp_path / "fake_claude.py",
        claude_home=claude_home,
        witness_by_puzzle_id=witness_map,
        actions_file=actions_file,
        attempt_log=attempt_log,
    )
    fixed_now = datetime(2026, 12, 16, 22, 0, 0, tzinfo=timezone.utc)
    waits: list[float] = []

    def _run(tag: str, **kw: Any) -> tuple[Any, CliOrchestrator]:
        stop_ev = kw.pop("stop_event", threading.Event())
        data_dir = tmp_path / tag
        with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
            bus = EventBus()
            try:
                orch = CliOrchestrator(
                    db=db,
                    event_bus=bus,
                    replays_dir=data_dir / "replays",
                    logs_dir=data_dir / "logs",
                    data_root=data_dir,
                    repo_root=_REPO_ROOT,
                    backends={"claude": ClaudeCodeBackend(executable=str(fake_claude), claude_home=claude_home)},
                    wait_on_limit=True,
                    **kw,
                )
                s = orch.run_batch(
                    targets=[parse_target_spec(f"claude:{tag}@low")],
                    suite_type="official",
                    suite_id=suite.suite_id,
                    suite_version=suite.suite_version,
                    suite_manifest_hash=suite.manifest_hash,
                    game_file_hashes=suite.game_file_hashes,
                    plugins_by_game={"sokoban": plugin},
                    puzzles_by_game={"sokoban": [puzzle]},
                    expected_counts_by_game={"sokoban": 3},
                    ref_steps_by_game={"sokoban": {1: ref_steps}},
                    planned_indices_by_game={"sokoban": [1]},
                    is_subset_by_game={"sokoban": True},
                    stop_event=stop_ev,
                )
                return s, orch
            finally:
                bus.close()

    # 1. Absolute + backoff
    actions_file.write_text(json.dumps([{"mode": "quota", "message": "You've hit your limit · resets 11:30pm (UTC)"}, {"mode": "rate_limit", "message": "HTTP 429 Too Many Requests"}, {"mode": "solve"}]), encoding="utf-8")
    s1, _ = _run("abs", now_fn=lambda: fixed_now, wait_fn=lambda sec, _ev: (waits.append(sec) or True))
    assert s1.status == "complete" and len(waits) == 2

    # 2. Exceeds max_limit_wait_sec -> halts immediately
    waits.clear()
    actions_file.write_text(json.dumps([{"mode": "quota", "message": "You've hit your usage limit. Try again in 6 days 2 hours."}]), encoding="utf-8")
    s2, o2 = _run("cap", max_limit_wait_sec=21600.0, wait_fn=lambda sec, _ev: (waits.append(sec) or True))
    assert waits == [] and s2.status == "halted" and len(o2.halted_targets) == 1

    # 3. Ctrl+C during wait
    actions_file.write_text(json.dumps([{"mode": "quota", "message": "You've hit your 5-hour limit. Try again in 30s."}]), encoding="utf-8")
    stop_ev = threading.Event()
    timer = threading.Timer(0.12, stop_ev.set)
    timer.start()
    try:
        s3, _ = _run("ctrlc", stop_event=stop_ev)
        assert s3.interrupted is True and s3.status == "interrupted"
    finally:
        timer.cancel()

    # 4. --no-wait-on-limit CLI flag
    actions_file.write_text(json.dumps([{"mode": "quota", "message": "You've hit your 5-hour limit. Try again in 2s."}]), encoding="utf-8")
    rc = cli_main(["run", "--targets", "claude:nw@low", "--games", "sokoban", "--levels", puzzle.id, "--display", "none", "--quiet", "--no-wait-on-limit", "--data-dir", str(tmp_path / "nw"), "--claude-bin", str(fake_claude)])
    assert rc == 1

    # 5. Post-terminal rate limit after solve MUST NOT retry
    waits.clear()
    actions_file.write_text(json.dumps([{"mode": "solve_then_rate_limit"}]), encoding="utf-8")
    s5, _ = _run("post", wait_fn=lambda sec, _ev: (waits.append(sec) or True))
    assert waits == [] and s5.status == "complete" and s5.models[0].passed_count == 1
