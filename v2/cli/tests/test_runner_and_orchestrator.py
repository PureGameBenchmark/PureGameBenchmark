"""End-to-end WitnessBench v2 CLI tests using fake Claude Code and Codex subprocesses."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pytest

from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import TerminalReason
from puregamebench.storage.db import (
    LLM_TYPE_CLAUDE_CODE,
    LLM_TYPE_CODEX,
    BenchmarkDB,
)
from puregamebench.suites.loader import load_suite
from puregamebench.v2.adapters import chunk_witness_action
from puregamebench.v2.protocol import V2_RULES_VERSION, EpisodeResult

from puregamebench_cli.cli import _format_resume_cmd, main as cli_main

_REPO_ROOT = Path(__file__).resolve().parents[2]
_V1_SIBLING = _REPO_ROOT.parent / "v1"


def _witness_to_v2_calls(game_id: str, witness_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tc in witness_calls:
        for action in chunk_witness_action(game_id, tc["name"], tc["arguments"]):
            out.append({"name": action.action, "arguments": action.args})
    return out


def _write_fake_claude(
    script_path: Path,
    *,
    claude_home: Path,
    lock_file: Path,
    audit_file: Path,
    behavior_by_level: dict[str, str],
    calls_by_level: dict[str, list[dict[str, Any]]],
) -> Path:
    code = f"""#!{sys.executable}
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CLAUDE_HOME = {str(claude_home)!r}
LOCK_FILE = {str(lock_file)!r}
AUDIT_FILE = {str(audit_file)!r}
BEHAVIOR = {json.dumps(behavior_by_level)!r}
CALLS = {json.dumps(calls_by_level)!r}

def _arg(args, flag):
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
    return None

def main():
    args = sys.argv[1:]
    prompt = sys.stdin.read()
    session_id = _arg(args, "--session-id") or "sess-cc"
    mcp_cfg_path = _arg(args, "--mcp-config")
    model = _arg(args, "--model") or "fake-claude"
    mcp_cfg = json.loads(Path(mcp_cfg_path).read_text(encoding="utf-8"))
    srv = mcp_cfg["mcpServers"]["game"]
    puzzle_raw = json.loads(Path(srv["env"]["PGB_CLI_PUZZLE_FILE"]).read_text(encoding="utf-8"))
    level_id = puzzle_raw["id"]
    mode = json.loads(BEHAVIOR).get(level_id, "solve")
    calls = json.loads(CALLS).get(level_id, [])

    with open(LOCK_FILE, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with open(AUDIT_FILE, "a", encoding="utf-8") as af:
                af.write(json.dumps({{
                    "backend": "claude",
                    "level_id": level_id,
                    "mode": mode,
                    "mcp_pythonpath": srv["env"].get("PYTHONPATH", ""),
                    "parent_pythonpath": os.environ.get("PYTHONPATH", ""),
                    "prompt_has_code": "game3" in prompt or "game12" in prompt,
                    "pid": os.getpid(),
                }}) + "\\n")

            if mode == "stream_violation_with_child":
                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                with open(AUDIT_FILE, "a", encoding="utf-8") as af:
                    af.write(json.dumps({{"child_pid": child.pid, "level_id": level_id}}) + "\\n")
                print(json.dumps({{"type": "assistant", "sessionId": session_id, "message": {{"id": "m1", "content": [{{"type": "tool_use", "id": "b1", "name": "Bash", "input": {{"command": "ls"}}}}]}}}}), flush=True)
                time.sleep(60)
                return 0

            if mode == "early_exit":
                print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "session_id": session_id, "usage": {{"input_tokens": 10, "output_tokens": 5}}}}), flush=True)
                return 0

            if mode == "quota":
                print(json.dumps({{"type": "result", "subtype": "error_during_execution", "is_error": True, "session_id": session_id, "result": "You've hit your 5-hour usage limit"}}), flush=True)
                return 0

            env = os.environ.copy()
            env.update(srv["env"])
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
            used_calls = calls if mode == "solve" else calls[:1]
            if mode == "fail_budget":
                used_calls = [{{"name": "reset", "arguments": {{}}}}] * 300
            for idx, c in enumerate(used_calls, start=1):
                resp = rpc({{"jsonrpc": "2.0", "id": 10 + idx, "method": "tools/call", "params": {{"name": c["name"], "arguments": c["arguments"]}}}})
                txt = resp["result"]["content"][0]["text"]
                log_rows.append({{
                    "type": "assistant",
                    "sessionId": session_id,
                    "message": {{
                        "id": f"msg_{{idx}}",
                        "role": "assistant",
                        "model": model,
                        "content": [{{"type": "tool_use", "id": f"tu_{{idx}}", "name": f"mcp__game__{{c['name']}}", "input": c["arguments"]}}],
                        "usage": {{"input_tokens": 50, "output_tokens": 10}},
                    }},
                }})
                log_rows.append({{"type": "user", "sessionId": session_id, "message": {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": f"tu_{{idx}}", "content": txt}}]}}}})
            (log_dir / f"{{session_id}}.jsonl").write_text("".join(json.dumps(r) + "\\n" for r in log_rows), encoding="utf-8")
            if mode == "hang_after_init":
                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                with open(AUDIT_FILE, "a", encoding="utf-8") as af:
                    af.write(json.dumps({{"child_pid": child.pid, "mcp_pid": proc.pid, "level_id": level_id}}) + "\\n")
                time.sleep(60)
                return 0
            proc.stdin.close()
            proc.wait(timeout=10)
            print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "session_id": session_id, "usage": {{"input_tokens": 50, "output_tokens": 10}}}}), flush=True)
            return 0
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

if __name__ == "__main__":
    raise SystemExit(main())
"""
    script_path.write_text(code, encoding="utf-8")
    os.chmod(script_path, 0o755)
    return script_path


def _write_fake_codex(
    script_path: Path,
    *,
    codex_home: Path,
    lock_file: Path,
    audit_file: Path,
    calls_by_level: dict[str, list[dict[str, Any]]],
    missing_script_no_rollout: bool = False,
) -> Path:
    code = f"""#!{sys.executable}
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

CODEX_HOME = {str(codex_home)!r}
LOCK_FILE = {str(lock_file)!r}
AUDIT_FILE = {str(audit_file)!r}
CALLS = {json.dumps(calls_by_level)!r}
MISSING_SCRIPT = {bool(missing_script_no_rollout)!r}

def _collect_c_overrides(args):
    out = {{}}
    i = 0
    while i < len(args):
        if args[i] == "-c" and i + 1 < len(args):
            kv = args[i + 1]
            if "=" in kv:
                k, v = kv.split("=", 1)
                out[k] = v
            i += 2
        else:
            i += 1
    return out

def main():
    args = sys.argv[1:]
    _ = sys.stdin.read()
    ov = _collect_c_overrides(args)
    cmd = json.loads(ov["mcp_servers.game.command"])
    srv_args = json.loads(ov["mcp_servers.game.args"])
    py_path = json.loads(ov["mcp_servers.game.env.PYTHONPATH"])
    puzzle_file = json.loads(ov["mcp_servers.game.env.PGB_CLI_PUZZLE_FILE"])
    sidecar_file = json.loads(ov["mcp_servers.game.env.PGB_CLI_SIDECAR_FILE"])
    meta_json = json.loads(ov["mcp_servers.game.env.PGB_CLI_META_JSON"])
    level_id = json.loads(Path(puzzle_file).read_text(encoding="utf-8"))["id"]
    calls = json.loads(CALLS).get(level_id, [])

    with open(LOCK_FILE, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with open(AUDIT_FILE, "a", encoding="utf-8") as af:
                af.write(json.dumps({{"backend": "codex", "level_id": level_id, "mcp_pythonpath": py_path}}) + "\\n")
            env = os.environ.copy()
            env.update({{"PYTHONPATH": py_path, "PGB_CLI_PUZZLE_FILE": puzzle_file, "PGB_CLI_SIDECAR_FILE": sidecar_file, "PGB_CLI_META_JSON": meta_json}})
            proc = subprocess.Popen([cmd, *srv_args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True)
            def rpc(msg):
                proc.stdin.write(json.dumps(msg) + "\\n")
                proc.stdin.flush()
                if "id" not in msg:
                    return None
                return json.loads(proc.stdout.readline())

            rpc({{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {{"protocolVersion": "2024-11-05"}}}})
            rpc({{"jsonrpc": "2.0", "method": "notifications/initialized"}})
            rpc({{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}})
            for idx, c in enumerate(calls, start=1):
                rpc({{"jsonrpc": "2.0", "id": 10 + idx, "method": "tools/call", "params": {{"name": c["name"], "arguments": c["arguments"]}}}})
            proc.stdin.close()
            proc.wait(timeout=10)

            tid = f"thr-{{level_id}}"
            print(json.dumps({{"type": "thread.started", "thread_id": tid}}), flush=True)
            if MISSING_SCRIPT:
                print(json.dumps({{"type": "item.completed", "item": {{"id": "e1", "type": "tool_call", "tool": "exec"}}}}), flush=True)
            else:
                sess_dir = Path(CODEX_HOME) / "sessions"
                sess_dir.mkdir(parents=True, exist_ok=True)
                rollout = sess_dir / f"rollout-2026-{{tid}}.jsonl"
                rows = [{{"timestamp": "2026-12-16T00:00:00.000Z", "type": "session_meta", "payload": {{"id": tid}}}}]
                for idx, c in enumerate(calls, start=1):
                    rows.append({{"timestamp": "2026-12-16T00:00:01.000Z", "type": "response_item", "payload": {{"type": "custom_tool_call", "name": "exec", "call_id": f"ex_{{idx}}", "input": f"await tools.mcp__game__{{c['name']}}({{{{}}}})"}}}})
                    rows.append({{"timestamp": "2026-12-16T00:00:01.100Z", "type": "event_msg", "payload": {{"type": "item_completed", "item": {{"type": "McpToolCall", "id": f"m_{{idx}}", "server": "game", "tool": c["name"], "arguments": c["arguments"]}}}}}})
                rollout.write_text("".join(json.dumps(r) + "\\n" for r in rows), encoding="utf-8")
            print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 120, "cached_input_tokens": 40, "output_tokens": 30}}}}), flush=True)
            return 0
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

if __name__ == "__main__":
    raise SystemExit(main())
"""
    script_path.write_text(code, encoding="utf-8")
    os.chmod(script_path, 0o755)
    return script_path


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_fake_claude_and_codex_e2e_episode_isolation_and_manifest_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = resolve_paths()
    suite = load_suite("official", paths, games=["sokoban"], verify_hash=True)
    puzzles = suite.puzzles_by_game["sokoban"]
    assert len(puzzles) == 3
    calls_map = {p.id: _witness_to_v2_calls("sokoban", p.witness["tool_calls"]) for p in puzzles}

    claude_home = tmp_path / "claude_home"
    codex_home = tmp_path / "codex_home"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("PYTHONPATH", f"{_V1_SIBLING / 'src'}{os.pathsep}{_REPO_ROOT / 'src'}")

    lock_file = tmp_path / "serial.lock"
    audit_file = tmp_path / "audit.jsonl"
    fake_claude = _write_fake_claude(
        tmp_path / "fake_claude.py",
        claude_home=claude_home,
        lock_file=lock_file,
        audit_file=audit_file,
        behavior_by_level={},
        calls_by_level=calls_map,
    )
    fake_codex = _write_fake_codex(
        tmp_path / "fake_codex.py",
        codex_home=codex_home,
        lock_file=lock_file,
        audit_file=audit_file,
        calls_by_level=calls_map,
    )

    data_dir = tmp_path / "data"
    rc = cli_main(
        [
            "run",
            "--targets",
            "claude:opus@high",
            "codex:gpt@low",
            "--games",
            "sokoban",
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
    assert rc == 0

    audit_rows = [json.loads(ln) for ln in audit_file.read_text(encoding="utf-8").splitlines()]
    assert len(audit_rows) == 6
    for row in audit_rows:
        assert str(_REPO_ROOT / "cli") in row["mcp_pythonpath"]
        assert str(_REPO_ROOT / "src") in row["mcp_pythonpath"]
        assert str(_V1_SIBLING) not in row["mcp_pythonpath"]
        if row["backend"] == "claude":
            assert str(_V1_SIBLING) not in row["parent_pythonpath"]
            assert row["prompt_has_code"] is True

    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        runs = db.query_all_runs()
        assert len(runs) == 2
        for r in runs:
            assert r["benchmark_version"] == 2
            assert r["suite_manifest_hash"] == suite.manifest_hash
            assert r["rules_version"] == V2_RULES_VERSION
            assert r["is_complete"] == 1
            assert r["status"] == "complete"
            assert r["passed_count"] == 3
            assert r["total_count"] == 3
            assert r["reflection_calls"] == 0
            assert r["llm_type"] in (LLM_TYPE_CLAUDE_CODE, LLM_TYPE_CODEX)
            atts = db.query_attempts(run_id=r["run_id"])
            assert len(atts) == 3
            for att in atts:
                assert att["reflection_calls"] == 0
                assert att["tool_calls"] == len(calls_map[att["level_id"]])
                replay = json.loads((data_dir / att["replay_relpath"]).read_text(encoding="utf-8"))
                assert "reflections" not in replay
                assert replay["benchmark_version"] == 2


def test_streaming_violation_kills_process_group_and_complete_zero_score_no_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = resolve_paths()
    suite = load_suite("official", paths, games=["sokoban"], verify_hash=True)
    puzzles = suite.puzzles_by_game["sokoban"]
    calls_map = {p.id: _witness_to_v2_calls("sokoban", p.witness["tool_calls"]) for p in puzzles}

    claude_home = tmp_path / "claude_home"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    lock_file = tmp_path / "viol.lock"
    audit_file = tmp_path / "viol_audit.jsonl"
    # L1 passes, L2 triggers streaming Bash violation with lingering child process
    fake_claude = _write_fake_claude(
        tmp_path / "fake_claude_viol.py",
        claude_home=claude_home,
        lock_file=lock_file,
        audit_file=audit_file,
        behavior_by_level={puzzles[1].id: "stream_violation_with_child"},
        calls_by_level=calls_map,
    )

    data_dir = tmp_path / "data_viol"
    t0 = time.monotonic()
    rc = cli_main(
        [
            "run",
            "--targets",
            "claude:viol@high",
            "--games",
            "sokoban",
            "--display",
            "none",
            "--quiet",
            "--data-dir",
            str(data_dir),
            "--claude-bin",
            str(fake_claude),
        ]
    )
    elapsed = time.monotonic() - t0
    assert rc == 0
    assert elapsed < 10.0

    audit_rows = [json.loads(ln) for ln in audit_file.read_text(encoding="utf-8").splitlines()]
    # L3 must NOT have started!
    assert {r["level_id"] for r in audit_rows} == {puzzles[0].id, puzzles[1].id}
    child_pid = next(r["child_pid"] for r in audit_rows if "child_pid" in r)
    time.sleep(0.2)
    assert not _is_pid_alive(child_pid), f"Child PID {child_pid} survived violation kill!"

    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        runs = db.query_all_runs()
        assert len(runs) == 1
        r = runs[0]
        batch_id = r["batch_id"]
        assert r["status"] == "complete"
        assert r["is_complete"] == 1
        assert r["total_count"] == 3
        assert r["passed_count"] == 1
        assert r["stop_reason"] == "policy_violation"
        # L1 score preserved (>0), L2+L3 score 0 (<100)
        assert 0.0 < r["oae_score"] < 100.0
        atts = {a["level_id"]: a for a in db.query_attempts(run_id=r["run_id"])}
        assert json.loads(atts[puzzles[1].id]["extra_metrics_json"])["policy_violation"] is True

    # --resume MUST treat policy_violation as finished and NOT re-run it
    audit_file.write_text("", encoding="utf-8")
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
        ]
    )
    assert rc2 == 0
    assert audit_file.read_text(encoding="utf-8") == ""


def test_cli_exited_early_unverifiable_codex_exec_seeds_resume_and_cross_harness_reject(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = resolve_paths()
    suite = load_suite("official", paths, games=["sokoban"], verify_hash=True)
    puzzles = suite.puzzles_by_game["sokoban"]
    calls_map = {p.id: _witness_to_v2_calls("sokoban", p.witness["tool_calls"]) for p in puzzles}

    claude_home = tmp_path / "claude_home"
    codex_home = tmp_path / "codex_home"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    # 1. cli_exited_early on L1 -> complete, is_complete=1, total_count=3, score=0, no policy_violation, no L2
    audit_early = tmp_path / "audit_early.jsonl"
    fake_early = _write_fake_claude(
        tmp_path / "fake_early.py",
        claude_home=claude_home,
        lock_file=tmp_path / "early.lock",
        audit_file=audit_early,
        behavior_by_level={puzzles[0].id: "early_exit"},
        calls_by_level=calls_map,
    )
    data_early = tmp_path / "data_early"
    assert cli_main(
        [
            "run",
            "--targets",
            "claude:early@high",
            "--games",
            "sokoban",
            "--display",
            "none",
            "--quiet",
            "--data-dir",
            str(data_early),
            "--claude-bin",
            str(fake_early),
        ]
    ) == 0
    with BenchmarkDB(data_early / "benchmark_v2.db") as db:
        r = db.query_all_runs()[0]
        bid_early = r["batch_id"]
        assert r["status"] == "complete"
        assert r["is_complete"] == 1
        assert r["total_count"] == 3
        assert r["oae_score"] == 0.0
        assert r["stop_reason"] == "cli_exited_early"
        att = db.query_attempts(run_id=r["run_id"])[0]
        assert "policy_violation" not in json.loads(att["extra_metrics_json"])

    audit_early.write_text("", encoding="utf-8")
    assert cli_main(
        ["run", "--resume", bid_early, "--display", "none", "--quiet", "--data-dir", str(data_early), "--claude-bin", str(fake_early)]
    ) == 0
    assert audit_early.read_text(encoding="utf-8") == ""

    # 2. Unverifiable Codex exec (missing inline script + no rollout) MUST NOT be compliant pass
    fake_cx_unver = _write_fake_codex(
        tmp_path / "fake_cx_unver.py",
        codex_home=codex_home,
        lock_file=tmp_path / "cx.lock",
        audit_file=tmp_path / "cx_audit.jsonl",
        calls_by_level=calls_map,
        missing_script_no_rollout=True,
    )
    data_cx = tmp_path / "data_cx"
    assert cli_main(
        [
            "run",
            "--targets",
            "codex:unver@low",
            "--games",
            "sokoban",
            "--display",
            "none",
            "--quiet",
            "--data-dir",
            str(data_cx),
            "--codex-bin",
            str(fake_cx_unver),
        ]
    ) == 0
    with BenchmarkDB(data_cx / "benchmark_v2.db") as db:
        r = db.query_all_runs()[0]
        assert r["stop_reason"] == "policy_violation"
        assert r["passed_count"] == 0
        assert r["oae_score"] == 0.0
        assert r["is_complete"] == 1

    # 3. --seeds 2 and --resume distinguishes seed 0 (complete) vs seed 1 (interrupted)
    audit_seeds = tmp_path / "audit_seeds.jsonl"
    fake_solve = _write_fake_claude(
        tmp_path / "fake_solve.py",
        claude_home=claude_home,
        lock_file=tmp_path / "seeds.lock",
        audit_file=audit_seeds,
        behavior_by_level={},
        calls_by_level=calls_map,
    )
    data_seeds = tmp_path / "data_seeds"
    with BenchmarkDB(data_seeds / "benchmark_v2.db") as db:
        sink = db.as_v2_sink(
            suite_type="official",
            suite_id=suite.suite_id,
            suite_version=suite.suite_version,
            game_file_hashes=suite.game_file_hashes,
        )
        db.upsert_batch(
            "b_seeds",
            suite_type="official",
            suite_id=suite.suite_id,
            games=["sokoban"],
            models=[{"model": "seed-m", "thinking": "high", "llm_type": LLM_TYPE_CLAUDE_CODE, "backend": "claude"}],
            status="interrupted",
            cli_args={"targets": ["claude:seed-m@high"], "seeds": 2},
        )
        ep0 = EpisodeResult(
            run_id="r_seed0",
            batch_id="b_seeds",
            game_id="sokoban",
            seed=0,
            model="seed-m",
            thinking="high",
            llm_type=LLM_TYPE_CLAUDE_CODE,
            suite_manifest_hash=suite.manifest_hash,
            stop_reason="game_won",
            is_complete=True,
            oae_score=85.0,
            passed_count=3,
            total_count=3,
        )
        sink.on_episode_start(ep0)
        sink.on_episode_finished(ep0)
        ep1 = EpisodeResult(
            run_id="r_seed1",
            batch_id="b_seeds",
            game_id="sokoban",
            seed=1,
            model="seed-m",
            thinking="high",
            llm_type=LLM_TYPE_CLAUDE_CODE,
            suite_manifest_hash=suite.manifest_hash,
            stop_reason="interrupted",
            is_complete=False,
            oae_score=0.0,
            passed_count=0,
            total_count=3,
        )
        sink.on_episode_start(ep1)
        sink.on_episode_finished(ep1)

    assert cli_main(
        [
            "run",
            "--resume",
            "b_seeds",
            "--display",
            "none",
            "--quiet",
            "--data-dir",
            str(data_seeds),
            "--claude-bin",
            str(fake_solve),
        ]
    ) == 0
    # Only seed 1 (3 levels) should have run!
    ran_rows = [json.loads(ln) for ln in audit_seeds.read_text(encoding="utf-8").splitlines()]
    assert len(ran_rows) == 3

    # 4. Cross-harness resume: API batch rejected by run_cli.py --resume
    data_api = tmp_path / "data_api"
    with BenchmarkDB(data_api / "benchmark_v2.db") as db:
        db.upsert_batch(
            "b_api",
            suite_type="official",
            suite_id=suite.suite_id,
            games=["sokoban"],
            models=[{"model": "api-m", "thinking": "high", "llm_type": "openai_completion"}],
            status="interrupted",
        )
    assert cli_main(["run", "--resume", "b_api", "--display", "none", "--data-dir", str(data_api)]) == 1


def test_cli_flags_resume_hint_help_and_doctor(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _format_resume_cmd("abc123", None) == "python run_cli.py run --resume abc123"

    # Rejects removed --eco and --concurrency flags
    for bad_args in (
        ["run", "--targets", "claude:m", "--eco"],
        ["run", "--targets", "claude:m", "--concurrency", "2"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(bad_args)
        assert exc_info.value.code == 2

    # run_cli.py --help exits 0
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT / "cli"), str(_REPO_ROOT / "src")])
    help_res = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "cli" / "run_cli.py"), "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
    )
    assert help_res.returncode == 0

    # doctor reports 22 games / 66 puzzles
    fake_bin = tmp_path / "fake_claude_doc.py"
    fake_bin.write_text(
        f"#!{sys.executable}\nimport sys\nif '--version' in sys.argv: print('2.1.0')\nelif '--help' in sys.argv:\n"
        " print('--print --system-prompt --system-prompt-file --strict-mcp-config --mcp-config --tools --disable-slash-commands --setting-sources --allowedTools --permission-prompts --no-chrome --output-format --verbose --session-id --model --effort')\n",
        encoding="utf-8",
    )
    os.chmod(fake_bin, 0o755)
    fake_cx_doc = tmp_path / "fake_codex_doc.py"
    fake_cx_doc.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "if '--version' in sys.argv: print('0.178.0')\n"
        "elif '--help' in sys.argv:\n"
        " print('--config --ignore-user-config --ignore-rules --skip-git-repo-check --cd --sandbox --disable --json --model')\n"
        "elif 'features' in sys.argv:\n"
        " from puregamebench_cli.backends.codex import CODEX_DISABLED_FEATURES\n"
        " for f in CODEX_DISABLED_FEATURES: print(f'{f} true')\n",
        encoding="utf-8",
    )
    os.chmod(fake_cx_doc, 0o755)
    assert cli_main(["doctor", "--claude-bin", str(fake_bin), "--codex-bin", str(fake_cx_doc), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["official_suite"]["games_count"] == 22
    assert report["official_suite"]["puzzles_count"] == 66


def test_codex_rollout_violation_kills_process_group_during_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = tmp_path / "codex_home"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    audit_file = tmp_path / "rollout_viol_audit.jsonl"
    fake_codex = tmp_path / "fake_codex_rollout_viol.py"
    fake_codex.write_text(
        f"""#!{sys.executable}
import json, subprocess, sys, time
from pathlib import Path

_ = sys.stdin.read()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path({str(audit_file)!r}).write_text(json.dumps({{"child_pid": child.pid}}) + "\\n", encoding="utf-8")
tid = "thr-rollout-viol"
print(json.dumps({{"type": "thread.started", "thread_id": tid}}), flush=True)
sess_dir = Path({str(codex_home)!r}) / "sessions"
sess_dir.mkdir(parents=True, exist_ok=True)
rollout = sess_dir / f"rollout-2026-{{tid}}.jsonl"
rows = [
    {{"timestamp": "2026-12-16T00:00:00.000Z", "type": "session_meta", "payload": {{"id": tid}}}},
    {{"timestamp": "2026-12-16T00:00:01.000Z", "type": "response_item", "payload": {{"type": "custom_tool_call", "name": "exec", "call_id": "c_bad", "input": "await tools.exec_command({{cmd: 'ls'}})"}}}},
]
rollout.write_text("".join(json.dumps(r) + "\\n" for r in rows), encoding="utf-8")
time.sleep(60)
""",
        encoding="utf-8",
    )
    os.chmod(fake_codex, 0o755)

    data_dir = tmp_path / "data_rviol"
    t0 = time.monotonic()
    rc = cli_main(
        [
            "run",
            "--targets",
            "codex:rviol@high",
            "--games",
            "sokoban",
            "--display",
            "none",
            "--quiet",
            "--data-dir",
            str(data_dir),
            "--codex-bin",
            str(fake_codex),
        ]
    )
    elapsed = time.monotonic() - t0
    assert rc == 0
    assert elapsed < 10.0

    child_pid = json.loads(audit_file.read_text(encoding="utf-8").strip())["child_pid"]
    time.sleep(0.2)
    assert not _is_pid_alive(child_pid), f"Child PID {child_pid} survived rollout violation kill!"
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        runs = db.query_all_runs()
        assert len(runs) == 1
        assert runs[0]["stop_reason"] == "policy_violation"
        assert runs[0]["oae_score"] == 0.0


def test_resume_rejects_mismatched_subset_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench.v2.protocol import EpisodeCheckpoint, V2LevelAttemptRecord

    suite = load_suite("official", resolve_paths(), games=["sokoban"], verify_hash=True)
    puzzles = suite.puzzles_by_game["sokoban"]
    data_dir = tmp_path / "data_sub_mix"
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        sink = db.as_v2_sink(
            suite_type="official",
            suite_id=suite.suite_id,
            suite_version=suite.suite_version,
            game_file_hashes=suite.game_file_hashes,
        )
        db.upsert_batch(
            "b_sub_mix",
            suite_type="official",
            suite_id=suite.suite_id,
            games=["sokoban"],
            models=[{"model": "mix-m", "thinking": "high", "llm_type": LLM_TYPE_CLAUDE_CODE, "backend": "claude"}],
            status="interrupted",
            cli_args={"targets": ["claude:mix-m@high"], "seeds": 1},
        )
        ep = EpisodeResult(
            run_id="r_sub_mix",
            batch_id="b_sub_mix",
            game_id="sokoban",
            seed=0,
            model="mix-m",
            thinking="high",
            llm_type=LLM_TYPE_CLAUDE_CODE,
            suite_manifest_hash=suite.manifest_hash,
            stop_reason="interrupted",
            is_complete=False,
            oae_score=0.0,
            passed_count=0,
            total_count=3,
        )
        sink.on_episode_start(ep)
        att = V2LevelAttemptRecord(
            attempt_id="att_l2",
            run_id="r_sub_mix",
            game_id="sokoban",
            level_id=puzzles[1].id,
            level_index=2,
            puzzle_hash=puzzles[1].puzzle_hash,
            tier=puzzles[1].tier,
            passed=True,
            score_delta=100.0 * 2 / 6,
            oae_efficiency=1.0,
            ref_steps=10,
            steps=10,
            reflection_calls=0,
            reset_count=0,
            terminal=TerminalReason.SOLVED,
        )
        ckpt = EpisodeCheckpoint(
            next_level_index=3,
            rule_store={},
            used_reflections=0,
            completed_levels=[
                {
                    "level_index": 2,
                    "level_id": puzzles[1].id,
                    "oae_efficiency": 1.0,
                    "solved": True,
                    "score_delta": att.score_delta,
                    "steps": 10,
                    "reflection_calls": 0,
                    "reset_count": 0,
                    "duration_ms": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_tokens": 0,
                    "cache_creation_tokens": 0,
                    "truncated_turns": 0,
                }
            ],
            planned_level_indices=[2, 3],
            is_subset=True,
            suite_manifest_hash=suite.manifest_hash,
            game_file_hash=suite.game_file_hashes["sokoban"],
        )
        sink.on_level_attempt_finished("r_sub_mix", att, checkpoint=ckpt)

    marker = tmp_path / "fake_ran"
    fake_claude = tmp_path / "fake_claude_unused.py"
    fake_claude.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).write_text('ran')\nraise SystemExit(99)\n",
        encoding="utf-8",
    )
    os.chmod(fake_claude, 0o755)
    rc = cli_main(
        [
            "run",
            "--resume",
            "b_sub_mix",
            "--display",
            "none",
            "--quiet",
            "--data-dir",
            str(data_dir),
            "--claude-bin",
            str(fake_claude),
        ]
    )
    assert rc == 1
    assert "checkpoint" in capsys.readouterr().err
    assert not marker.exists()

    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        runs = db.query_all_runs()
        assert len(runs) == 1
        assert runs[0]["is_complete"] == 0
        assert runs[0]["oae_score"] == 0.0


def test_level_wall_clock_cap_kills_process_group_and_settles_level_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from puregamebench.core.events import EventBus
    from puregamebench.core.registry import GameRegistry
    from puregamebench.v2.baselines import load_v2_ref_steps, lookup_ref_steps
    from puregamebench.v2.protocol import V2_LEVEL_WALL_CLOCK_CAP
    from puregamebench_cli.backends.claude_code import ClaudeCodeBackend
    from puregamebench_cli.models import parse_target_spec
    from puregamebench_cli.orchestrator import CliOrchestrator

    assert V2_LEVEL_WALL_CLOCK_CAP == 1800

    paths = resolve_paths()
    suite = load_suite("official", paths, games=["sokoban"], verify_hash=True)
    puzzles = suite.puzzles_by_game["sokoban"]
    ref_data, _ = load_v2_ref_steps(paths.official_dir)
    ref_map = {idx: lookup_ref_steps(ref_data, "sokoban", p.id) for idx, p in enumerate(puzzles, start=1)}
    calls_map = {p.id: _witness_to_v2_calls("sokoban", p.witness["tool_calls"]) for p in puzzles}

    claude_home = tmp_path / "claude_home"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_home))
    audit_file = tmp_path / "timeout_audit.jsonl"
    fake_claude = _write_fake_claude(
        tmp_path / "fake_claude_timeout.py",
        claude_home=claude_home,
        lock_file=tmp_path / "timeout.lock",
        audit_file=audit_file,
        behavior_by_level={puzzles[1].id: "hang_after_init"},
        calls_by_level=calls_map,
    )

    data_dir = tmp_path / "data_timeout"
    bus = EventBus()
    started_events: list[dict[str, Any]] = []
    orig_publish = bus.publish

    def _capture_publish(event_type: str, payload: dict[str, Any]) -> Any:
        if event_type == "level_started":
            started_events.append(dict(payload))
        return orig_publish(event_type, payload)

    monkeypatch.setattr(bus, "publish", _capture_publish)

    registry = GameRegistry().discover_builtins()
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        default_orch = CliOrchestrator(
            db=db,
            event_bus=bus,
            replays_dir=data_dir / "replays",
            logs_dir=data_dir / "logs",
            data_root=data_dir,
            repo_root=_REPO_ROOT,
        )
        assert default_orch._level_wall_clock_cap_sec == float(V2_LEVEL_WALL_CLOCK_CAP)

        orch = CliOrchestrator(
            db=db,
            event_bus=bus,
            replays_dir=data_dir / "replays",
            logs_dir=data_dir / "logs",
            data_root=data_dir,
            repo_root=_REPO_ROOT,
            backends={"claude": ClaudeCodeBackend(executable=str(fake_claude))},
            level_wall_clock_cap_sec=1.0,
        )
        t0 = time.monotonic()
        summary = orch.run_batch(
            targets=[parse_target_spec("claude:timeout-m@high")],
            suite_type="official",
            suite_id=suite.suite_id,
            suite_version=suite.suite_version,
            suite_manifest_hash=suite.manifest_hash,
            game_file_hashes=suite.game_file_hashes,
            plugins_by_game={"sokoban": registry.get("sokoban")},
            puzzles_by_game={"sokoban": puzzles},
            expected_counts_by_game={"sokoban": len(puzzles)},
            ref_steps_by_game={"sokoban": ref_map},
        )
        elapsed = time.monotonic() - t0
        assert summary.status == "complete"
        assert elapsed < 10.0

        runs = db.query_all_runs()
        assert len(runs) == 1
        r = runs[0]
        batch_id = r["batch_id"]
        assert r["status"] == "complete"
        assert r["is_complete"] == 1
        assert r["total_count"] == 3
        assert r["passed_count"] == 1
        assert r["stop_reason"] == "level_timeout"
        assert 0.0 < r["oae_score"] < 100.0

        atts = {a["level_id"]: a for a in db.query_attempts(run_id=r["run_id"])}
        assert set(atts.keys()) == {puzzles[0].id, puzzles[1].id}
        assert atts[puzzles[0].id]["passed"] == 1
        l2_att = atts[puzzles[1].id]
        assert l2_att["passed"] == 0
        assert l2_att["terminal"] == TerminalReason.OUT_OF_TIME.value
        assert l2_att["score"] == 0.0
        l2_extra = json.loads(l2_att["extra_metrics_json"])
        assert l2_extra["cli_level_timeout"] is True
        assert "cli_error_kind" not in l2_extra

    assert len(started_events) == 2
    assert all(ev["max_duration_sec"] == 1 for ev in started_events)

    audit_rows = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    pid_rows = [row for row in audit_rows if "child_pid" in row]
    assert len(pid_rows) == 1
    time.sleep(0.2)
    assert not _is_pid_alive(pid_rows[0]["child_pid"]), "Child process survived level_timeout kill!"
    assert not _is_pid_alive(pid_rows[0]["mcp_pid"]), "MCP server survived level_timeout kill!"

    # --resume MUST treat level_timeout as completed and NOT re-run it
    audit_file.write_text("", encoding="utf-8")
    rc_resume = cli_main(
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
        ]
    )
    assert rc_resume == 0
    assert audit_file.read_text(encoding="utf-8") == ""
