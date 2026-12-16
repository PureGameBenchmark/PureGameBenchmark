from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from puregamebench.core.events import EventBus
from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import LevelLimits, PuzzleSpec, TerminalReason
from puregamebench.core.registry import GameRegistry
from puregamebench.display._state import LiveStateTracker
from puregamebench.suites.loader import load_suite

from puregamebench_cli.mcp_server import TERMINAL_PRIORITY, GameMcpServer
from puregamebench_cli.sidecar import (
    SidecarState,
    SidecarTailer,
    SidecarWriter,
    read_sidecar,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _worktree_env(extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    py_paths = [str(_REPO_ROOT / "cli"), str(_REPO_ROOT / "src")]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env.update(extra)
    return env


def test_mcp_handshake_and_all_19_games_tools_list(tmp_path: Path) -> None:
    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()
    assert len(suite.puzzles_by_game) == 19

    for game_id, puzzles in sorted(suite.puzzles_by_game.items()):
        original = puzzles[0]
        # Verify lossless JSON roundtrip contract (dataclasses.asdict -> PuzzleSpec(**raw))
        raw = json.loads(json.dumps(dataclasses.asdict(original)))
        puzzle = PuzzleSpec(**raw)
        plugin = reg.get(game_id)
        limits = plugin.meta.default_limits[puzzle.tier]

        sidecar_path = tmp_path / f"{game_id}.jsonl"
        server = GameMcpServer(
            puzzle=puzzle,
            limits=limits,
            sidecar=SidecarWriter(sidecar_path),
            meta={
                "attempt_id": f"att-{game_id}",
                "run_id": f"run-{game_id}",
                "limits": dataclasses.asdict(limits),
            },
            registry=reg,
        )

        # initialize echoes protocolVersion
        init_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
            }
        )
        assert init_resp is not None
        assert init_resp["jsonrpc"] == "2.0"
        assert init_resp["id"] == 1
        assert init_resp["result"]["protocolVersion"] == "2025-03-26"
        assert init_resp["result"]["capabilities"] == {"tools": {}}
        assert init_resp["result"]["serverInfo"]["name"] == "puregamebench-game"

        # notifications/initialized returns None
        assert (
            server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                }
            )
            is None
        )

        # ping returns {}
        ping_resp = server.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}}
        )
        assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

        # tools/list returns valid JSON schemas
        list_resp = server.handle_message(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}
        )
        assert list_resp is not None
        tools = list_resp["result"]["tools"]
        assert isinstance(tools, list) and len(tools) >= 1
        for tool in tools:
            assert isinstance(tool["name"], str) and tool["name"]
            assert isinstance(tool["description"], str)
            schema = tool["inputSchema"]
            assert isinstance(schema, dict)
            assert schema.get("type") == "object"
            assert "properties" in schema

        # Hidden-state games preserve puzzle.witness
        if game_id in ("blackbox", "guess", "minesweeper"):
            secret_truth = server.instance.public_secret_truth()
            assert isinstance(secret_truth, dict) and secret_truth

        # Init record already written to sidecar
        state = read_sidecar(sidecar_path)
        assert state.init_record is not None
        assert state.init_record["type"] == "init"
        assert isinstance(state.init_mono_sec, float)
        assert isinstance(state.init_epoch_ms, int)
        assert isinstance(state.init_record["initial_snapshot"], dict)
        assert isinstance(state.init_record["initial_ascii"], str)
        assert isinstance(state.init_record["initial_rich"], str)
        assert isinstance(state.init_record["tools"], list)


def test_mcp_server_enforces_budget_solved_priority_and_terminal_lock(
    tmp_path: Path,
) -> None:
    assert TERMINAL_PRIORITY[TerminalReason.SOLVED] == 0
    assert TERMINAL_PRIORITY[TerminalReason.SOLVED] < TERMINAL_PRIORITY[TerminalReason.DEADLOCK]
    assert TERMINAL_PRIORITY[TerminalReason.DEADLOCK] < TERMINAL_PRIORITY[TerminalReason.OUT_OF_STEPS]
    assert TERMINAL_PRIORITY[TerminalReason.OUT_OF_STEPS] < TERMINAL_PRIORITY[TerminalReason.OUT_OF_CHANCES]
    assert TERMINAL_PRIORITY[TerminalReason.OUT_OF_CHANCES] < TERMINAL_PRIORITY[TerminalReason.OUT_OF_CALLS]

    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()
    puzzle = suite.puzzles_by_game["guess"][0]
    secret_code = list(puzzle.witness["secret_code"])
    wrong_code = [secret_code[0]] * len(secret_code)
    if wrong_code == secret_code:
        # Pick any guaranteed-different guess from allowed colors
        alt = [c for c in puzzle.payload.get("colors", ["R", "G", "B", "Y", "P", "O"]) if c != secret_code[0]][0]
        wrong_code = [alt] * len(secret_code)

    # Set tight budget so call #2 hits BOTH max_tool_calls=2 AND max_steps=2 while solving!
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=2,
        max_steps=2,
        max_batch_size=1,
        max_chances=1,
    )
    sidecar_path = tmp_path / "guess_sidecar.jsonl"
    server = GameMcpServer(
        puzzle=puzzle,
        limits=limits,
        sidecar=SidecarWriter(sidecar_path),
        meta={"attempt_id": "att-1", "run_id": "run-1"},
        registry=reg,
    )

    # Call #1: non-winning guess
    resp1 = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "guess", "arguments": {"code": wrong_code}},
        }
    )
    assert resp1 is not None
    text1 = resp1["result"]["content"][0]["text"]
    assert "[GAME_TERMINAL:" not in text1
    assert server.terminal is None
    assert server.tool_calls_used == 1

    # Call #2: winning guess on the exact final allowed call & step
    resp2 = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "guess", "arguments": {"code": secret_code}},
        }
    )
    assert resp2 is not None
    assert resp2["result"]["isError"] is False
    text2 = resp2["result"]["content"][0]["text"]
    assert "[GAME_TERMINAL: solved]" in text2
    assert server.terminal == TerminalReason.SOLVED
    assert server.tool_calls_used == 2

    # Call #3: terminal lock blocks further execution without changing state/counters
    resp3 = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {"name": "guess", "arguments": {"code": wrong_code}},
        }
    )
    assert resp3 is not None
    assert resp3["result"]["isError"] is False
    text3 = resp3["result"]["content"][0]["text"]
    assert text3.startswith("Attempt has already ended (solved)")
    assert server.tool_calls_used == 2

    # write_cleanup_if_needed must be a no-op once final has been written
    server.write_cleanup_if_needed()

    state = read_sidecar(sidecar_path)
    assert state.init_record is not None
    assert len(state.tool_calls) == 2
    assert state.tool_calls[0]["terminal"] is None
    assert state.tool_calls[1]["terminal"] == "solved"
    assert state.final_record is not None
    assert state.cleanup_record is None
    assert state.final_record["terminal"] == "solved"
    assert state.final_record["passed"] is True
    assert state.final_record["tool_calls"] == 2
    assert isinstance(state.terminal_mono_sec, float)
    assert isinstance(state.terminal_epoch_ms, int)
    assert state.final_record["secret_truth"] == server.instance.public_secret_truth()
    assert state.final_record["final_snapshot"] == server.instance.snapshot(reveal_secret=True)

    # Also test OUT_OF_CHANCES via sokoban restart when max_chances=1
    soko_puzzle = suite.puzzles_by_game["sokoban"][0]
    soko_limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=50,
        max_batch_size=20,
        max_chances=1,
    )
    soko_sidecar = tmp_path / "soko_chances.jsonl"
    soko_server = GameMcpServer(
        puzzle=soko_puzzle,
        limits=soko_limits,
        sidecar=SidecarWriter(soko_sidecar),
        meta={"attempt_id": "att-2", "run_id": "run-2"},
        registry=reg,
    )
    restart_resp = soko_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {"name": "restart", "arguments": {}},
        }
    )
    assert restart_resp is not None
    assert "[GAME_TERMINAL: out_of_chances]" in restart_resp["result"]["content"][0]["text"]
    assert soko_server.terminal == TerminalReason.OUT_OF_CHANCES
    soko_state = read_sidecar(soko_sidecar)
    assert soko_state.final_record is not None
    assert soko_state.final_record["terminal"] == "out_of_chances"
    assert soko_state.final_record["chances_used"] == 1


def test_mcp_server_handles_string_and_null_arguments(tmp_path: Path) -> None:
    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()
    puzzle = suite.puzzles_by_game["sokoban"][0]
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=50,
        max_batch_size=20,
        max_chances=3,
    )
    sidecar_path = tmp_path / "args_sidecar.jsonl"
    server = GameMcpServer(
        puzzle=puzzle,
        limits=limits,
        sidecar=SidecarWriter(sidecar_path),
        meta={"attempt_id": "att-args", "run_id": "run-args"},
        registry=reg,
    )

    # JSON string arguments
    resp_str = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "move", "arguments": '{"moves":"D"}'},
        }
    )
    assert resp_str is not None
    assert "result" in resp_str
    assert resp_str["result"]["isError"] is False
    assert server.tool_calls_used == 1

    # None arguments (restart takes no required params)
    resp_null = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "restart", "arguments": None},
        }
    )
    assert resp_null is not None
    assert "result" in resp_null
    assert resp_null["result"]["isError"] is False
    assert server.tool_calls_used == 2

    # Broken JSON string arguments returns MCP isError, consumes call budget, and writes sidecar
    resp_bad = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "move", "arguments": '{"moves":'},
        }
    )
    assert resp_bad is not None
    assert "result" in resp_bad
    assert resp_bad["result"]["isError"] is True
    assert server.tool_calls_used == 3

    state = read_sidecar(sidecar_path)
    assert len(state.tool_calls) == 3
    assert state.tool_calls[0]["input"] == {"moves": "D"}
    assert state.tool_calls[1]["input"] == {}
    assert state.tool_calls[2]["input"] == {}
    assert state.tool_calls[2]["valid"] is False
    assert state.tool_calls[2]["is_arg_error"] is True
    assert state.tool_calls[2]["steps_delta"] == 0


def test_read_sidecar_tolerates_truncated_tail_line_and_cleanup(tmp_path: Path) -> None:
    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()
    puzzle = suite.puzzles_by_game["guess"][0]
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=10,
        max_batch_size=1,
        max_chances=1,
    )
    sidecar_path = tmp_path / "truncated.jsonl"
    server = GameMcpServer(
        puzzle=puzzle,
        limits=limits,
        sidecar=SidecarWriter(sidecar_path),
        meta={"attempt_id": "att-trunc", "run_id": "run-trunc"},
        registry=reg,
    )

    secret_code = list(puzzle.witness["secret_code"])
    alt = [c for c in puzzle.payload.get("colors", ["R", "G", "B", "Y", "P", "O"]) if c != secret_code[0]][0]
    server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "guess", "arguments": {"code": [alt] * len(secret_code)}},
        }
    )
    # Non-terminal EOF cleanup (calling twice must remain idempotent)
    server.write_cleanup_if_needed()
    server.write_cleanup_if_needed()

    # Append blank line and partial/corrupt trailing JSON line
    with open(sidecar_path, "a", encoding="utf-8") as f:
        f.write("\n")
        f.write('{"type":"tool_call","call_seq":2')

    state = read_sidecar(sidecar_path)
    assert isinstance(state, SidecarState)
    assert state.malformed_lines == 1
    assert state.init_record is not None
    assert len(state.tool_calls) == 1
    assert state.final_record is None
    assert state.terminal_mono_sec is None
    assert state.terminal_epoch_ms is None
    assert state.cleanup_record is not None
    assert state.cleanup_record["type"] == "cleanup"
    assert isinstance(state.cleanup_record["t_mono_sec"], float)
    assert isinstance(state.cleanup_record["t_epoch_ms"], int)
    assert state.cleanup_record["secret_truth"] == server.instance.public_secret_truth()
    assert state.cleanup_record["final_snapshot"] == server.instance.snapshot(reveal_secret=True)
    assert isinstance(state.cleanup_record["final_ascii"], str)
    assert isinstance(state.cleanup_record["final_rich"], str)


def test_mcp_server_stdio_subprocess_roundtrip(tmp_path: Path) -> None:
    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()
    puzzle = suite.puzzles_by_game["sokoban"][0]
    plugin = reg.get("sokoban")
    limits = plugin.meta.default_limits[puzzle.tier]

    puzzle_file = tmp_path / "puzzle.json"
    puzzle_file.write_text(
        json.dumps(dataclasses.asdict(puzzle), ensure_ascii=False),
        encoding="utf-8",
    )
    os.chmod(puzzle_file, 0o600)

    sidecar_file = tmp_path / "sidecar.jsonl"
    meta_json = json.dumps(
        {
            "attempt_id": "att-subproc",
            "run_id": "run-subproc",
            "limits": dataclasses.asdict(limits),
        }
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
            "max_steps": limits.max_steps,
            "max_tool_calls": limits.max_tool_calls,
            "max_chances": limits.max_chances,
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
            assert line, f"Unexpected EOF from MCP server; stderr={proc.stderr.read()!r}"
            assert line.endswith("\n")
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

        proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        proc.stdin.flush()

        r_list = send_and_recv(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        )
        tool_names = [t["name"] for t in r_list["result"]["tools"]]
        assert "move" in tool_names

        r_call = send_and_recv(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "move", "arguments": {"moves": "D"}},
            }
        )
        assert r_call["result"]["isError"] is False
        assert r_call["result"]["content"][0]["type"] == "text"

        # Close stdin to trigger clean EOF + cleanup snapshot
        proc.stdin.close()
        stderr_out = proc.stderr.read()
        exit_code = proc.wait(timeout=10)
        assert exit_code == 0, f"stderr={stderr_out!r}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        tailer.stop()

    # Check SidecarTailer state and EventBus frame_emitted payload
    assert isinstance(tailer.init_mono, float)
    assert isinstance(tailer.init_epoch_ms, int)
    assert tailer.last_terminal is None

    events = []
    while True:
        ev = sub.get(timeout=0.01)
        if ev is None:
            break
        events.append(ev)
        tracker.apply(ev.type, ev.payload, seq=ev.seq)

    frame_events = [e for e in events if e.type == "frame_emitted"]
    assert len(frame_events) == 1
    payload = frame_events[0].payload
    expected_keys = {
        "slot",
        "run_id",
        "attempt_id",
        "game_id",
        "level_id",
        "turn_idx",
        "tool_name",
        "action_label",
        "valid",
        "steps_delta",
        "steps_in_chance",
        "total_steps",
        "tool_calls_used",
        "chances_used",
        "chance_reset",
        "frames",
        "snapshot",
        "ascii",
        "rich_markup",
        "feedback_preview",
    }
    assert expected_keys.issubset(payload.keys())
    assert payload["tool_name"] == "move"
    assert payload["tool_calls_used"] == 1

    slot_state = tracker.slots[0]
    assert slot_state.tool_calls_used == 1
    assert isinstance(slot_state.snapshot, dict)
    assert slot_state.ascii
    assert len(slot_state.recent_frames) >= 1

    # Verify sidecar has init, tool_call, and cleanup records
    state = read_sidecar(sidecar_file)
    assert state.init_record is not None
    assert len(state.tool_calls) == 1
    assert state.final_record is None
    assert state.cleanup_record is not None
    assert isinstance(state.cleanup_record["final_snapshot"], dict)


def test_mcp_server_sigterm_writes_cleanup(tmp_path: Path) -> None:
    suite = load_suite("official", resolve_paths())
    reg = GameRegistry().discover_builtins()
    puzzle = suite.puzzles_by_game["guess"][0]
    limits = reg.get("guess").meta.default_limits[puzzle.tier]

    puzzle_file = tmp_path / "guess_puzzle.json"
    puzzle_file.write_text(
        json.dumps(dataclasses.asdict(puzzle), ensure_ascii=False),
        encoding="utf-8",
    )
    sidecar_file = tmp_path / "guess_sigterm.jsonl"
    meta_json = json.dumps(
        {
            "attempt_id": "att-sigterm",
            "run_id": "run-sigterm",
            "limits": dataclasses.asdict(limits),
        }
    )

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
        # Complete handshake so SIGTERM handler is active and server is waiting on stdin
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
        resp = json.loads(proc.stdout.readline())
        assert resp["id"] == 1

        proc.terminate()
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # Give filesystem brief grace if needed, though fsync already ran before exit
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


def test_sidecar_tailer_waits_for_complete_lines_and_tracks_final(
    tmp_path: Path,
) -> None:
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
        level_id="guess-easy-01",
        poll_interval=0.02,
    )

    # Write init record + an incomplete partial tool_call line (no trailing newline)
    init_line = json.dumps(
        {"type": "init", "t_mono_sec": 100.5, "t_epoch_ms": 1700000100500}
    )
    partial_prefix = '{"type":"tool_call","call_seq":1,"tool_name":"guess",'
    with open(sidecar_file, "w", encoding="utf-8") as fh:
        fh.write(init_line + "\n")
        fh.write(partial_prefix)

    # First poll consumes init ONLY, leaving partial_prefix unread
    assert tailer.poll_once() == 1
    assert tailer.init_mono == 100.5
    assert tailer.init_epoch_ms == 1700000100500
    assert sub.get_nowait() is None

    # Finish writing the tool_call line and a final record
    partial_suffix = (
        '"action_label":"guess(...)","valid":true,"steps_delta":1,'
        '"steps_in_chance":1,"total_steps":1,"tool_calls_used":1,'
        '"chances_used":1,"chance_reset":false,"terminal":"solved",'
        '"frames":[{"ok":true}],"snapshot":{"ok":true},"ascii":"ok",'
        '"rich_markup":"ok","feedback_preview":"Solved!","t_mono_sec":105.0,'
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
    assert ev is not None
    assert ev.type == "frame_emitted"
    assert ev.payload["tool_name"] == "guess"
    assert ev.payload["turn_idx"] == 1
    assert tailer.last_terminal == "solved"
    assert tailer.terminal_mono == 105.25
    assert tailer.terminal_epoch_ms == 1700000105250

