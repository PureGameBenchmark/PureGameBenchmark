from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pytest

from puregamebench.core.events import EventBus
from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import PuzzleSpec, TerminalReason
from puregamebench.core.registry import GameRegistry
from puregamebench.display._state import LiveStateTracker
from puregamebench.suites.loader import load_suite

from puregamebench_cli.mcp_server import GameMcpServer
from puregamebench_cli.sidecar import (
    SidecarState,
    SidecarTailer,
    SidecarWriter,
    read_sidecar,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _worktree_env(extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT / "cli"), str(_REPO_ROOT / "src")])
    env.update(extra)
    return env


def _has_description_key(obj: Any) -> bool:
    if isinstance(obj, dict):
        if "description" in obj:
            return True
        return any(_has_description_key(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_description_key(v) for v in obj)
    return False


def test_mcp_handshake_and_all_22_games_pure_syntax_tools_list(tmp_path: Path) -> None:
    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()
    assert len(suite.puzzles_by_game) == 22

    expected_aliases = {
        "freecell": {"auto_sweep", "reset"},
        "dominosa": {"place_pair", "remove_pair", "reset"},
        "bridges": {"set_link", "reset"},
        "guess": {"propose", "reset"},
        "blackbox": {"toggle_mark", "reset"},
    }

    for game_id, puzzles in sorted(suite.puzzles_by_game.items()):
        raw = json.loads(json.dumps(dataclasses.asdict(puzzles[0])))
        puzzle = PuzzleSpec(**raw)

        sidecar_path = tmp_path / f"{game_id}.jsonl"
        server = GameMcpServer(
            puzzle=puzzle,
            sidecar=SidecarWriter(sidecar_path),
            meta={"attempt_id": f"att-{game_id}", "run_id": f"run-{game_id}"},
            registry=reg,
        )

        init_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
            }
        )
        assert init_resp is not None
        assert init_resp["result"]["protocolVersion"] == "2025-03-26"
        assert init_resp["result"]["capabilities"] == {"tools": {}}
        assert init_resp["result"]["serverInfo"]["name"] == "puregamebench-game"

        assert (
            server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
            is None
        )
        assert server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}}) == {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {},
        }

        list_resp = server.handle_message(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}
        )
        assert list_resp is not None
        tools = list_resp["result"]["tools"]
        tool_names = {t["name"] for t in tools}
        assert "reset" in tool_names
        if game_id in expected_aliases:
            assert expected_aliases[game_id].issubset(tool_names), f"{game_id}: {tool_names}"

        for tool in tools:
            assert tool["description"] == "", f"{game_id}:{tool['name']} has non-empty description"
            schema = tool["inputSchema"]
            assert isinstance(schema, dict)
            assert schema.get("type") == "object"
            assert "properties" in schema
            assert not _has_description_key(schema), f"{game_id}:{tool['name']} leaked description in inputSchema"

        # Expandable batch argument keys strip old v1 maxItems; fixed-length/non-batch arrays keep them.
        by_name = {t["name"]: t["inputSchema"] for t in tools}
        if game_id == "rush_hour":
            assert "maxItems" not in by_name["move"]["properties"]["moves"]
        elif game_id == "bridges":
            assert "maxItems" not in by_name["set_link"]["properties"]["links"]
        elif game_id == "klotski":
            assert "maxItems" not in by_name["move"]["properties"]["moves"]
        elif game_id == "flip":
            assert "maxItems" not in by_name["press"]["properties"]["cells"]
            assert by_name["press"]["properties"]["cells"]["items"]["maxItems"] == 2
        elif game_id == "guess":
            assert "maxItems" in by_name["propose"]["properties"]["code"]
        elif game_id == "blackbox":
            assert "maxItems" in by_name["submit"]["properties"]["atoms"]
            assert by_name["submit"]["properties"]["atoms"]["items"]["maxItems"] == 2
        elif game_id == "tangram":
            assert "maxItems" not in by_name["place"]["properties"]["pieces"]

        state = read_sidecar(sidecar_path)
        assert state.init_record is not None
        assert state.init_record["type"] == "init"
        assert state.init_record["max_steps"] == 300
        assert isinstance(state.init_record["initial_snapshot"], dict)
        assert isinstance(state.init_record["initial_ascii"], str)


def test_mcp_batch_over_16_budget_slice_solved_priority_and_lock(
    tmp_path: Path,
) -> None:
    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()

    # 1. Batch > 16 executes cleanly with plan_cap=None and slices strictly at remaining budget.
    soko_puzzle = suite.puzzles_by_game["sokoban"][0]
    soko_server = GameMcpServer(
        puzzle=soko_puzzle,
        sidecar=SidecarWriter(tmp_path / "soko_batch.jsonl"),
        meta={"attempt_id": "att-batch", "run_id": "run-batch"},
        max_steps=22,
        registry=reg,
    )
    resp_big = soko_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "move", "arguments": {"moves": "U" * 20}},
        }
    )
    assert resp_big is not None
    assert soko_server.total_steps == 20
    assert soko_server.terminal is None

    # Next batch of 10 slices cleanly to remaining 2 steps -> out_of_steps
    resp_slice = soko_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "move", "arguments": {"moves": "D" * 10}},
        }
    )
    assert resp_slice is not None
    assert soko_server.total_steps == 22
    assert soko_server.terminal == TerminalReason.OUT_OF_STEPS
    assert "[GAME_TERMINAL: out_of_steps]" in resp_slice["result"]["content"][0]["text"]

    # 2. Solving on exact final step (step 300): solved MUST beat out_of_steps!
    guess_puzzle = suite.puzzles_by_game["guess"][0]
    secret_code = list(guess_puzzle.witness["secret_code"])
    alt = [c for c in guess_puzzle.payload["colors"] if c != secret_code[0]][0]
    wrong_code = [alt] * len(secret_code)

    g_sidecar = tmp_path / "guess_300.jsonl"
    g_server = GameMcpServer(
        puzzle=guess_puzzle,
        sidecar=SidecarWriter(g_sidecar),
        meta={"attempt_id": "att-300", "run_id": "run-300"},
        max_steps=300,
        registry=reg,
    )
    # 299 wrong proposals (also proves no v1 chance exhaustion!)
    for i in range(299):
        r = g_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": i + 1,
                "method": "tools/call",
                "params": {"name": "propose", "arguments": {"code": wrong_code}},
            }
        )
        assert r is not None
        assert g_server.terminal is None
    assert g_server.total_steps == 299

    r_win = g_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 300,
            "method": "tools/call",
            "params": {"name": "propose", "arguments": {"code": secret_code}},
        }
    )
    assert r_win is not None
    assert g_server.total_steps == 300
    assert g_server.terminal == TerminalReason.SOLVED
    assert "[GAME_TERMINAL: solved]" in r_win["result"]["content"][0]["text"]

    # Terminal lock blocks further calls without changing counters
    r_lock = g_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 301,
            "method": "tools/call",
            "params": {"name": "propose", "arguments": {"code": wrong_code}},
        }
    )
    assert r_lock is not None
    assert r_lock["result"]["content"][0]["text"].startswith("Attempt has already ended (solved)")
    assert g_server.tool_calls_used == 300
    assert g_server.total_steps == 300

    state = read_sidecar(g_sidecar)
    assert state.final_record is not None
    assert state.final_record["terminal"] == "solved"
    assert state.final_record["passed"] is True
    assert state.final_record["steps"] == 300
    assert state.final_record["tool_calls"] == 300


def test_mcp_neutral_feedback_reset_and_single_attempt_restart_rejected(
    tmp_path: Path,
) -> None:
    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()

    # 1. Minesweeper mine hit -> STATE_RESET (no fatal OUT_OF_CHANCES), noop_reset costs 1 step
    ms_puzzle = suite.puzzles_by_game["minesweeper"][0]
    mr, mc = ms_puzzle.witness["mines"][0]
    ms_sidecar = tmp_path / "ms.jsonl"
    ms_server = GameMcpServer(
        puzzle=ms_puzzle,
        sidecar=SidecarWriter(ms_sidecar),
        meta={"attempt_id": "att-ms", "run_id": "run-ms"},
        registry=reg,
    )

    r_noop = ms_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "reset", "arguments": None},
        }
    )
    assert r_noop is not None
    assert "NOOP_RESET" in r_noop["result"]["content"][0]["text"]
    assert ms_server.total_steps == 1
    assert ms_server.reset_count == 1
    assert ms_server.terminal is None

    r_boom = ms_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "reveal", "arguments": {"cells": [[mr, mc]]}},
        }
    )
    assert r_boom is not None
    assert "STATE_RESET" in r_boom["result"]["content"][0]["text"]
    assert "[GAME_TERMINAL:" not in r_boom["result"]["content"][0]["text"]
    assert ms_server.terminal is None
    assert ms_server.reset_count == 2
    assert ms_server.total_steps == 2

    ms_state = read_sidecar(ms_sidecar)
    assert len(ms_state.tool_calls[1]["frames"]) >= 2

    # 2. Restarting GameMcpServer with the SAME attempt_id & sidecar MUST be rejected
    with pytest.raises(RuntimeError, match="attempt_id|already|reset"):
        GameMcpServer(
            puzzle=ms_puzzle,
            sidecar=SidecarWriter(ms_sidecar),
            meta={"attempt_id": "att-ms", "run_id": "run-ms"},
            registry=reg,
        )

    # 3. Blackbox failed submit -> SUBMIT_REJECTED (neutral, continues)
    bb_puzzle = suite.puzzles_by_game["blackbox"][0]
    true_atoms = [list(a) for a in bb_puzzle.witness["atoms"]]
    wrong_atoms = [
        [r, c] for r in range(8) for c in range(8) if [r, c] not in true_atoms
    ][: len(true_atoms)]
    bb_server = GameMcpServer(
        puzzle=bb_puzzle,
        sidecar=SidecarWriter(tmp_path / "bb.jsonl"),
        meta={"attempt_id": "att-bb", "run_id": "run-bb"},
        registry=reg,
    )
    r_sub = bb_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "submit", "arguments": {"atoms": wrong_atoms}},
        }
    )
    assert r_sub is not None
    assert "SUBMIT_REJECTED" in r_sub["result"]["content"][0]["text"]
    assert bb_server.terminal is None


def test_mcp_server_handles_string_null_and_broken_arguments(tmp_path: Path) -> None:
    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()
    puzzle = suite.puzzles_by_game["sokoban"][0]
    sidecar_path = tmp_path / "args_sidecar.jsonl"
    server = GameMcpServer(
        puzzle=puzzle,
        sidecar=SidecarWriter(sidecar_path),
        meta={"attempt_id": "att-args", "run_id": "run-args"},
        registry=reg,
    )

    resp_str = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "move", "arguments": '{"moves":"D"}'},
        }
    )
    assert resp_str is not None and resp_str["result"]["isError"] is False

    resp_null = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "reset", "arguments": None},
        }
    )
    assert resp_null is not None and resp_null["result"]["isError"] is False

    resp_bad = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "move", "arguments": '{"moves":'},
        }
    )
    assert resp_bad is not None and resp_bad["result"]["isError"] is True
    assert server.tool_calls_used == 3

    state = read_sidecar(sidecar_path)
    assert len(state.tool_calls) == 3
    assert state.tool_calls[2]["is_arg_error"] is True
    assert state.tool_calls[2]["steps_delta"] == 0


def test_read_sidecar_tolerates_truncated_tail_line_and_cleanup(tmp_path: Path) -> None:
    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()
    puzzle = suite.puzzles_by_game["guess"][0]
    sidecar_path = tmp_path / "truncated.jsonl"
    server = GameMcpServer(
        puzzle=puzzle,
        sidecar=SidecarWriter(sidecar_path),
        meta={"attempt_id": "att-trunc", "run_id": "run-trunc"},
        registry=reg,
    )

    secret_code = list(puzzle.witness["secret_code"])
    alt = [c for c in puzzle.payload["colors"] if c != secret_code[0]][0]
    server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "propose", "arguments": {"code": [alt] * len(secret_code)}},
        }
    )
    server.write_cleanup_if_needed()
    server.write_cleanup_if_needed()

    with open(sidecar_path, "a", encoding="utf-8") as f:
        f.write('\n{"type":"tool_call","call_seq":2')

    state = read_sidecar(sidecar_path)
    assert isinstance(state, SidecarState)
    assert state.malformed_lines == 1
    assert state.init_record is not None
    assert len(state.tool_calls) == 1
    assert state.final_record is None
    assert state.cleanup_record is not None
    assert state.cleanup_record["secret_truth"] == server.adapter.public_secret_truth()


def test_mcp_server_stdio_subprocess_roundtrip_and_restart_blocked(tmp_path: Path) -> None:
    suite = load_suite("official", resolve_paths())
    puzzle = suite.puzzles_by_game["sokoban"][0]

    puzzle_file = tmp_path / "puzzle.json"
    puzzle_file.write_text(
        json.dumps(dataclasses.asdict(puzzle), ensure_ascii=False),
        encoding="utf-8",
    )
    sidecar_file = tmp_path / "sidecar.jsonl"
    meta_json = json.dumps(
        {"attempt_id": "att-subproc", "run_id": "run-subproc", "max_steps": 300}
    )

    bus = EventBus()
    sub = bus.subscribe()
    tracker = LiveStateTracker()
    tracker.apply(
        "level_started",
        {
            "slot": 0,
            "run_id": "run-subproc",
            "attempt_id": "att-subproc",
            "game_id": puzzle.game_id,
            "level_id": puzzle.id,
            "max_steps": 300,
            "max_tool_calls": 0,
            "max_chances": 1,
        },
    )

    tailer = SidecarTailer(
        sidecar_file,
        bus,
        slot=0,
        run_id="run-subproc",
        attempt_id="att-subproc",
        game_id=puzzle.game_id,
        level_id=puzzle.id,
        poll_interval=0.05,
    )
    tailer.start()

    env = _worktree_env(
        {
            "PGB_CLI_PUZZLE_FILE": str(puzzle_file),
            "PGB_CLI_SIDECAR_FILE": str(sidecar_file),
            "PGB_CLI_META_JSON": meta_json,
        }
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "puregamebench_cli.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(tmp_path),
    )

    try:
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

        def send_and_recv(payload: dict[str, Any]) -> dict[str, Any]:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            assert line, f"Unexpected EOF; stderr={proc.stderr.read()!r}"
            return json.loads(line)

        r_init = send_and_recv(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            }
        )
        assert r_init["result"]["capabilities"] == {"tools": {}}
        r_list = send_and_recv({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tools = r_list["result"]["tools"]
        assert all(t["description"] == "" for t in tools)
        assert "reset" in {t["name"] for t in tools}

        r_call = send_and_recv(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "move", "arguments": {"moves": "D"}},
            }
        )
        assert r_call["result"]["isError"] is False
        proc.stdin.close()
        exit_code = proc.wait(timeout=10)
        assert exit_code == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        tailer.stop()

    events = []
    while True:
        ev = sub.get(timeout=0.01)
        if ev is None:
            break
        events.append(ev)
        tracker.apply(ev.type, ev.payload, seq=ev.seq)
    assert len([e for e in events if e.type == "frame_emitted"]) == 1

    # Second subprocess reusing same attempt_id + sidecar MUST fail non-zero!
    proc2 = subprocess.run(
        [sys.executable, "-m", "puregamebench_cli.mcp_server"],
        input="",
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        timeout=10,
    )
    assert proc2.returncode != 0
    assert "attempt" in proc2.stderr.lower() or "already" in proc2.stderr.lower()


def test_mcp_server_sigterm_writes_cleanup(tmp_path: Path) -> None:
    suite = load_suite("official", resolve_paths())
    puzzle = suite.puzzles_by_game["guess"][0]
    puzzle_file = tmp_path / "guess_puzzle.json"
    puzzle_file.write_text(
        json.dumps(dataclasses.asdict(puzzle), ensure_ascii=False),
        encoding="utf-8",
    )
    sidecar_file = tmp_path / "guess_sigterm.jsonl"
    meta_json = json.dumps({"attempt_id": "att-sigterm", "run_id": "run-sigterm"})

    proc = subprocess.Popen(
        [sys.executable, "-m", "puregamebench_cli.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_worktree_env(
            {
                "PGB_CLI_PUZZLE_FILE": str(puzzle_file),
                "PGB_CLI_SIDECAR_FILE": str(sidecar_file),
                "PGB_CLI_META_JSON": meta_json,
            }
        ),
        cwd=str(tmp_path),
    )

    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05"},
                }
            )
            + "\n"
        )
        proc.stdin.flush()
        assert json.loads(proc.stdout.readline())["id"] == 1
        proc.terminate()
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    deadline = time.monotonic() + 1.0
    state = read_sidecar(sidecar_file)
    while state.cleanup_record is None and time.monotonic() < deadline:
        time.sleep(0.02)
        state = read_sidecar(sidecar_file)

    assert state.init_record is not None
    assert state.final_record is None
    assert state.cleanup_record is not None
    assert state.cleanup_record["secret_truth"] is not None
    assert state.cleanup_record["final_snapshot"] is not None


def test_sidecar_tailer_waits_for_complete_lines_and_tracks_final(tmp_path: Path) -> None:
    sidecar_file = tmp_path / "streaming.jsonl"
    bus = EventBus()
    sub = bus.subscribe()
    tailer = SidecarTailer(
        sidecar_file,
        bus,
        slot=0,
        run_id="run-stream",
        attempt_id="att-stream",
        game_id="guess",
        level_id="guess-hard-01",
        poll_interval=0.02,
    )

    init_line = json.dumps({"type": "init", "t_mono_sec": 100.5, "t_epoch_ms": 1700000100500})
    partial_prefix = '{"type":"tool_call","call_seq":1,"tool_name":"propose",'
    with open(sidecar_file, "w", encoding="utf-8") as fh:
        fh.write(init_line + "\n")
        fh.write(partial_prefix)

    assert tailer.poll_once() == 1
    assert tailer.init_mono == 100.5
    assert tailer.init_epoch_ms == 1700000100500
    assert sub.get_nowait() is None

    partial_suffix = (
        '"action_label":"propose(...)","valid":true,"steps_delta":1,'
        '"steps_in_chance":1,"total_steps":1,"tool_calls_used":1,'
        '"chances_used":1,"reset_count":0,"chance_reset":false,"terminal":"solved",'
        '"frames":[{"ok":true}],"snapshot":{"ok":true},"ascii":"ok",'
        '"rich_markup":"ok","feedback_preview":"SOLVED","t_mono_sec":105.0,'
        '"t_epoch_ms":1700000105000}\n'
    )
    final_line = json.dumps(
        {
            "type": "final",
            "terminal": "solved",
            "t_mono_sec": 105.25,
            "t_epoch_ms": 1700000105250,
        }
    )
    with open(sidecar_file, "a", encoding="utf-8") as fh:
        fh.write(partial_suffix)
        fh.write(final_line + "\n")

    assert tailer.poll_once() == 2
    ev = sub.get_nowait()
    assert ev is not None and ev.type == "frame_emitted"
    assert ev.payload["tool_name"] == "propose"
    assert tailer.last_terminal == "solved"
    assert tailer.terminal_mono == 105.25
