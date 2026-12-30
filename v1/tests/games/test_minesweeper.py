"""Unit, contract, hidden-state non-leakage, no-guess solver, and performance tests for puregamebench.games.minesweeper."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

from rich.console import Console

from puregamebench.core.config import ModelConfig
from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import ChatResponse, ToolCall
from puregamebench.core.paths import RuntimePaths
from puregamebench.core.protocol import (
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    Tier,
    VerifyResult,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.core.runner import run_level
from puregamebench.games.minesweeper import MinesweeperGame, MinesweeperPlugin
from puregamebench.games.minesweeper.engine import compute_board_fingerprint
from puregamebench.games.minesweeper.generator import (
    MINESWEEPER_TIER_SPECS,
    solve_minesweeper_logic,
)
from puregamebench.games.minesweeper.render import (
    build_minesweeper_snapshot,
    minesweeper_to_rich,
    render_minesweeper_ascii,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import read_replay
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _make_custom_puzzle(
    rows: int,
    cols: int,
    mines: list[list[int]],
    start: list[int],
    *,
    tier: Tier = "easy",
    primary: int = 1010,
    puzzle_id: str | None = None,
) -> PuzzleSpec:
    plugin = MinesweeperPlugin()
    sorted_mines = sorted([int(r), int(c)] for r, c in mines)
    payload = {
        "rows": rows,
        "cols": cols,
        "mine_count": len(sorted_mines),
        "start": [int(start[0]), int(start[1])],
        "board_fingerprint": compute_board_fingerprint(sorted_mines),
    }
    mine_set = {(r, c) for r, c in sorted_mines}
    safe_cells = [
        [r, c]
        for r in range(rows)
        for c in range(cols)
        if (r, c) not in mine_set and [r, c] != payload["start"]
    ]
    tool_calls = [
        {"name": "reveal", "arguments": {"cells": safe_cells[i : i + 64]}}
        for i in range(0, len(safe_cells), 64)
    ] or [{"name": "reveal", "arguments": {"cells": []}}]
    return PuzzleSpec(
        id=puzzle_id or f"minesweeper-{tier}-99",
        game_id="minesweeper",
        tier=tier,
        seed=1,
        payload=payload,
        witness={"mines": sorted_mines, "tool_calls": tool_calls},
        puzzle_hash=compute_puzzle_hash(
            "minesweeper", payload, plugin.meta.rules_version
        ),
        difficulty_metrics={"primary": primary},
    )


def _render_rich_str(renderable: Any) -> str:
    console = Console(force_terminal=True, width=100, record=True)
    with console.capture() as cap:
        console.print(renderable, end="")
    return cap.get()


def _assert_no_mines_key_anywhere(obj: Any) -> None:
    if isinstance(obj, dict):
        assert "mines" not in obj, f"Leaked 'mines' key in snapshot: {obj.keys()}"
        assert "secret" not in obj and "secret_truth" not in obj
        for val in obj.values():
            _assert_no_mines_key_anywhere(val)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_mines_key_anywhere(item)


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-minesweeper",
            llm_base_url="http://localhost:9999",
            llm_auth_token="tok",
            llm_type="openai_completion",
            thinking="none",
        )
        self._responses = list(responses)
        self._idx = 0

    def chat(self, messages, tools, **kwargs) -> ChatResponse:
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


# ---------------------------------------------------------------------------
# 1. Shared Game Contract & Pure-Python Engine Import Boundary
# ---------------------------------------------------------------------------


def test_minesweeper_contract_passes() -> None:
    assert_plugin_contract(MinesweeperPlugin(), timeout_per_puzzle=15.0)


def test_minesweeper_engine_uses_stdlib_only() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "minesweeper"
        / "engine.py"
    )
    tree = ast.parse(engine_path.read_text(encoding="utf-8"), filename=str(engine_path))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)

    for mod in imported_modules:
        root = mod.split(".")[0]
        assert root in sys.stdlib_module_names or root == "__future__", (
            f"Disallowed non-stdlib import in minesweeper/engine.py: {mod!r}"
        )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import importlib.util, sys, types",
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games.minesweeper'):",
                    "    m = types.ModuleType(pkg); m.__path__ = []; sys.modules[pkg] = m",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.minesweeper.engine', {str(engine_path)!r})",
                    "mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)",
                    "bad = [m for m in sys.modules if m.startswith(('rich','sqlite3','openai','anthropic','yaml','numpy','puregamebench.core'))]",
                    "assert not bad, bad",
                ]
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. Review Focus #2: Hidden-State Non-Leakage & Observational Equivalence
# ---------------------------------------------------------------------------


def test_hidden_mines_never_leaked_and_observational_equivalence() -> None:
    plugin = MinesweeperPlugin()
    assert plugin.meta.has_hidden_state is True

    # Two 6x6 boards with start=(0,0) and identical 0-cascade boundary clues,
    # differing ONLY in hidden mine placements deeper on the board.
    # Clues in rows 0..1 / cols 0..1 are all 0; mines at (0, 2) and (2, 0) bound the start floodfill.
    # Remaining 2 mines are placed in completely different hidden locations!
    mines_a = [[0, 2], [2, 0], [5, 5], [5, 4]]
    mines_b = [[0, 2], [2, 0], [4, 4], [3, 5]]
    puzzle_a = _make_custom_puzzle(6, 6, mines_a, [0, 0], tier="easy", puzzle_id="ms-a")
    puzzle_b = _make_custom_puzzle(6, 6, mines_b, [0, 0], tier="easy", puzzle_id="ms-b")
    assert puzzle_a.puzzle_hash != puzzle_b.puzzle_hash

    inst_a = plugin.create_instance(puzzle_a)
    inst_b = plugin.create_instance(puzzle_b)

    # Public truth returns exact mines
    assert inst_a.public_secret_truth() == {"mines": sorted(mines_a)}
    assert inst_b.public_secret_truth() == {"mines": sorted(mines_b)}
    assert inst_a.public_secret_truth() != inst_b.public_secret_truth()

    # Non-interference on initial public views
    assert inst_a.system_prompt() == inst_b.system_prompt()
    assert inst_a.initial_message() == inst_b.initial_message()
    assert inst_a.render_ascii() == inst_b.render_ascii()
    assert _render_rich_str(inst_a.render_rich()) == _render_rich_str(inst_b.render_rich())
    assert inst_a.snapshot(reveal_secret=False) == inst_b.snapshot(reveal_secret=False)

    # No 'mines' key or mine symbols or fingerprint anywhere before game over
    snap_a_false = inst_a.snapshot(reveal_secret=False)
    _assert_no_mines_key_anywhere(snap_a_false)
    assert snap_a_false["state"]["hit_mine"] is None
    assert puzzle_a.payload["board_fingerprint"] not in inst_a.initial_message()
    assert "*" not in inst_a.render_ascii()
    assert "X" not in inst_a.render_ascii()

    # snapshot(reveal_secret=True) exposes full sorted mines
    snap_a_true = inst_a.snapshot(reveal_secret=True)
    snap_b_true = inst_b.snapshot(reveal_secret=True)
    assert snap_a_true["state"]["mines"] == sorted(mines_a)
    assert snap_b_true["state"]["mines"] == sorted(mines_b)

    # Safe reveal whose local neighborhood has identical clues produces identical feedback & snapshot(False)
    # Wait: (0, 3) has clue 1 in A (from (0,2)), clue 1 in B (from (0,2))
    budget = StepBudget(remaining_steps=50, remaining_calls=50, max_batch_size=64)
    out_a = inst_a.apply_tool_call("reveal", {"cells": [[0, 3]]}, budget)
    out_b = inst_b.apply_tool_call("reveal", {"cells": [[0, 3]]}, budget)
    assert out_a.valid is True and out_b.valid is True
    assert out_a.feedback == out_b.feedback
    assert out_a.frames == out_b.frames
    _assert_no_mines_key_anywhere(out_a.frames[0])
    assert "*" not in out_a.feedback and "X" not in out_a.feedback

    # Explicit reveal_secret=True rendering shows '*' for hidden mines
    game_a = MinesweeperGame(6, 6, mines_a, [0, 0])
    ascii_secret = render_minesweeper_ascii(game_a, reveal_secret=True)
    assert ascii_secret.count("*") == 4
    assert "*" not in render_minesweeper_ascii(game_a, reveal_secret=False)
    rich_secret = _render_rich_str(minesweeper_to_rich(game_a, reveal_secret=True))
    assert "*" in rich_secret


# ---------------------------------------------------------------------------
# 3. Validation, Flag Guard & Zero Partial Mutation
# ---------------------------------------------------------------------------


def test_flag_guard_and_invalid_batch_zero_partial_mutation() -> None:
    plugin = MinesweeperPlugin()
    # 5x5 with mines at (0, 2), (2, 0), (4, 4); start at (0, 0) opens 2x2 top-left.
    puzzle = _make_custom_puzzle(5, 5, [[0, 2], [2, 0], [4, 4]], [0, 0], tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=100, remaining_calls=50, max_batch_size=64)

    # Flag (0, 2)
    f_out = inst.apply_tool_call("flag", {"cells": [[0, 2]]}, budget)
    assert f_out.valid is True
    assert f_out.steps_delta == 1
    assert [0, 2] in inst.snapshot()["state"]["flags"]

    before_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    before_ascii = inst.render_ascii()

    # Batch [safe (3, 0), flagged (0, 2)] MUST reject up front with ZERO partial mutation
    bad_rev = inst.apply_tool_call("reveal", {"cells": [[3, 0], [0, 2]]}, budget)
    assert bad_rev.valid is False
    assert bad_rev.steps_delta == 0
    assert bad_rev.terminal is None
    assert "flag" in bad_rev.feedback.lower()
    assert inst.snapshot(reveal_secret=False) == before_snap
    assert inst.render_ascii() == before_ascii

    # Reject malformed / bool / out-of-range / duplicate / already-revealed / already-flagged
    bad_calls = [
        ("unknown_tool", {}),
        ("reveal", {}),
        ("reveal", {"cells": []}),
        ("reveal", {"cells": "bad"}),
        ("reveal", {"cells": [[True, 0]]}),
        ("reveal", {"cells": [[0, False]]}),
        ("reveal", {"cells": [[-1, 0]]}),
        ("reveal", {"cells": [[5, 0]]}),
        ("reveal", {"cells": [[0, 5]]}),
        ("reveal", {"cells": [[0]]}),
        ("reveal", {"cells": [[0, 0]]}),  # already revealed by start
        ("reveal", {"cells": [[3, 0], [3, 0]]}),  # duplicate in batch
        ("reveal", {"cells": [[3, 0]], "extra": 1}),
        ("flag", {"cells": [[0, 0]]}),  # cannot flag revealed cell
        ("flag", {"cells": [[0, 2]]}),  # already flagged
        ("flag", {"cells": [[3, 0], [3, 0]]}),  # duplicate
        ("unflag", {"cells": [[3, 0]]}),  # not flagged
        ("unflag", {"cells": [[0, 0]]}),  # revealed, not flagged
        ("unflag", {"cells": [[0, 2], [0, 2]]}),  # duplicate
    ]
    for name, args in bad_calls:
        out = inst.apply_tool_call(name, args, budget)
        assert out.valid is False, f"Expected valid=False for {name}({args})"
        assert out.steps_delta == 0
        assert out.terminal is None
        assert inst.snapshot(reveal_secret=False) == before_snap

    # Unflagging (0, 2) works cleanly
    u_out = inst.apply_tool_call("unflag", {"cells": [[0, 2]]}, budget)
    assert u_out.valid is True
    assert u_out.steps_delta == 1
    assert inst.snapshot()["state"]["flags"] == []


def test_tools_schema_deepcopy() -> None:
    plugin = MinesweeperPlugin()
    puzzle = _make_custom_puzzle(5, 5, [[4, 4]], [0, 0], tier="easy")
    inst = plugin.create_instance(puzzle)

    t1 = inst.tools()
    t1[0]["name"] = "corrupted"
    t1[0]["parameters"]["properties"]["cells"]["maxItems"] = 1
    t2 = inst.tools()
    assert [t["name"] for t in t2] == ["reveal", "flag", "unflag"]
    assert t2[0]["parameters"]["properties"]["cells"]["maxItems"] == 64


# ---------------------------------------------------------------------------
# 4. Hit-Mine Immediate Stop, StepBudget Guard & Runner End-to-End
# ---------------------------------------------------------------------------


def test_hit_mine_stops_batch_immediately_and_sets_metrics() -> None:
    plugin = MinesweeperPlugin()
    # Mines at (0, 2), (2, 0), (4, 4); start at (0, 0) opens (0,0),(0,1),(1,0),(1,1)
    # Safe unrevealed: (0, 3), (4, 0); mine: (0, 2)
    puzzle = _make_custom_puzzle(5, 5, [[0, 2], [2, 0], [4, 4]], [0, 0], tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=50, remaining_calls=50, max_batch_size=64)

    out = inst.apply_tool_call(
        "reveal",
        {"cells": [[0, 3], [0, 2], [4, 0]]},  # [0,3]=safe, [0,2]=MINE, [4,0]=MUST NOT OPEN
        budget,
    )
    assert out.valid is True
    assert out.steps_delta == 2
    assert out.chance_reset is False
    assert out.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
    assert out.extra_metrics == {"hit_mine": [0, 2]}
    assert len(out.frames) == 1
    assert out.frames[0]["anim_hint"]["type"] == "explode"
    assert out.frames[0]["anim_hint"]["hit_mine"] == [0, 2]

    snap_false = inst.snapshot(reveal_secret=False)
    assert snap_false["state"]["visible"][0][3] is not None
    assert snap_false["state"]["visible"][4][0] is None  # trailing cell NEVER revealed!
    assert snap_false["state"]["hit_mine"] == [0, 2]
    assert snap_false["meta"]["failed"] is True
    assert snap_false["meta"]["solved"] is False
    _assert_no_mines_key_anywhere(snap_false)

    snap_true = inst.snapshot(reveal_secret=True)
    assert snap_true["state"]["mines"] == [[0, 2], [2, 0], [4, 4]]
    assert snap_true["state"]["hit_mine"] == [0, 2]

    # Subsequent tool calls after terminal state are rejected cleanly
    post = inst.apply_tool_call("reveal", {"cells": [[4, 0]]}, budget)
    assert post.valid is False
    assert post.steps_delta == 0


def test_step_budget_blocks_subsequent_reveals_and_last_step_solve_wins() -> None:
    plugin = MinesweeperPlugin()
    # 4x4 with 1 mine at (3, 3), start (0, 0) -> let's put mines at (0, 2), (2, 0), (2, 2)
    # Wait: let's make a board with exactly 2 unrevealed safe cells left!
    # 3x3 with mines at (0, 2), (2, 0), (2, 2): start (0, 0) has clue 0? No, (1, 1) touches (0,2), (2,0), (2,2)!
    # Better: 4x4 with mines at (2, 0), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3) -> start (0, 0) opens row 0 and row 1 completely!
    # What if 4x4 with mines at (0, 2), (2, 0), (2, 2), (3, 3):
    # start (0, 0) opens (0, 0)=0, (0, 1)=1, (1, 0)=1, (1, 1)=3.
    # Unrevealed safe cells: (0,3), (1,2), (1,3), (2,1), (2,3), (3,0), (3,1), (3,2).
    puzzle = _make_custom_puzzle(
        4, 4, [[0, 2], [2, 0], [2, 2], [3, 3]], [0, 0], tier="easy"
    )
    inst = plugin.create_instance(puzzle)

    # Zero remaining_steps rejected cleanly
    before = copy.deepcopy(inst.snapshot(reveal_secret=False))
    out_zero = inst.apply_tool_call(
        "reveal",
        {"cells": [[0, 3]]},
        StepBudget(remaining_steps=0, remaining_calls=10, max_batch_size=64),
    )
    assert out_zero.valid is False
    assert out_zero.steps_delta == 0
    assert inst.snapshot(reveal_secret=False) == before

    # remaining_steps=1 with [safe (0, 3), mine (0, 2)]: StepBudget stops before mine!
    out_cap = inst.apply_tool_call(
        "reveal",
        {"cells": [[0, 3], [0, 2]]},
        StepBudget(remaining_steps=1, remaining_calls=10, max_batch_size=64),
    )
    assert out_cap.valid is True
    assert out_cap.steps_delta == 1
    assert out_cap.terminal is None
    assert inst.snapshot()["state"]["hit_mine"] is None
    assert inst.snapshot()["state"]["visible"][0][3] is not None
    assert "budget" in out_cap.feedback.lower()

    # Now reveal all remaining safe cells except 2, then solve on exact last step with trailing mine!
    inst.apply_tool_call(
        "reveal",
        {"cells": [[1, 2], [1, 3], [2, 1], [2, 3], [3, 0]]},
        StepBudget(remaining_steps=20, remaining_calls=20, max_batch_size=64),
    )
    # Remaining safe cells: (3, 1), (3, 2). Call with [3,1], [3,2], [3,3](MINE!) on remaining_steps=2!
    out_win = inst.apply_tool_call(
        "reveal",
        {"cells": [[3, 1], [3, 2], [3, 3]]},
        StepBudget(remaining_steps=2, remaining_calls=0, max_batch_size=64),
    )
    assert out_win.valid is True
    assert out_win.steps_delta == 2
    assert out_win.terminal == TerminalReason.SOLVED
    assert inst.snapshot()["meta"]["solved"] is True
    assert inst.snapshot()["meta"]["failed"] is False
    assert inst.snapshot()["state"]["hit_mine"] is None


def test_minesweeper_runner_hit_mine_and_solve_persistence(tmp_path: Path) -> None:
    plugin = MinesweeperPlugin()
    puzzle = _make_custom_puzzle(
        4, 4, [[0, 2], [2, 0], [2, 2], [3, 3]], [0, 0], tier="easy"
    )
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=10,
        max_batch_size=64,
        max_chances=1,
    )
    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch(
            "b1", suite_type="custom", suite_id="c1", games=["minesweeper"], models=["m"]
        )
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="minesweeper",
            model="mock-minesweeper",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="c1",
            expected_count=2,
        )

        # Attempt 1: Hit mine -> FAILED_FINAL_ATTEMPT + hit_mine metric + secret_truth in replay
        c_boom = _ScriptedClient([
            ChatResponse(
                tool_calls=[
                    ToolCall(id="m1", name="reveal", input={"cells": [[0, 2]]})
                ],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            )
        ])
        res_boom = run_level(
            plugin,
            puzzle,
            c_boom,  # type: ignore[arg-type]
            limits,
            bus,
            0,
            "r1",
            data_dir / "logs",
            data_dir / "replays",
            db,
        )
        assert res_boom.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
        assert res_boom.passed is False
        assert res_boom.extra_metrics["hit_mine"] == [0, 2]
        assert res_boom.extra_metrics["base_score"] == 0.0
        assert res_boom.extra_metrics["speed_bonus"] == 0.0
        assert res_boom.secret_truth == {"mines": [[0, 2], [2, 0], [2, 2], [3, 3]]}
        replay = read_replay(data_dir / "replays", res_boom.attempt_id)
        assert replay["secret_truth"] == {"mines": [[0, 2], [2, 0], [2, 2], [3, 3]]}
        assert replay["final_snapshot"]["state"]["mines"] == [[0, 2], [2, 0], [2, 2], [3, 3]]
        assert replay["turns"][0]["frames"][0]["state"].get("mines") is None

        # Attempt 2: Solve all safe cells without flagging -> SOLVED
        safe_cells = [[0, 3], [1, 2], [1, 3], [2, 1], [2, 3], [3, 0], [3, 1], [3, 2]]
        c_win = _ScriptedClient([
            ChatResponse(
                tool_calls=[
                    ToolCall(id="w1", name="reveal", input={"cells": safe_cells})
                ],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            )
        ])
        res_win = run_level(
            plugin,
            puzzle,
            c_win,  # type: ignore[arg-type]
            limits,
            bus,
            0,
            "r1",
            data_dir / "logs",
            data_dir / "replays",
            db,
        )
        assert res_win.terminal == TerminalReason.SOLVED
        assert res_win.passed is True


# ---------------------------------------------------------------------------
# 5. Zero-Clue Floodfill & Same-Batch Cascade
# ---------------------------------------------------------------------------


def test_initial_zero_floodfill_and_same_batch_cascade() -> None:
    plugin = MinesweeperPlugin()
    # 5x5 with mine ONLY at (0, 2) and (1, 2) and (2, 2) — wait: put mines at (2, 0), (2, 1), (2, 2), (2, 3), (2, 4)?
    # Better: 5x5 with mine at (0, 2), (1, 2), (2, 0), (2, 1), (2, 2) -> start (0, 0) opens 2x2 top-left;
    # (0, 4) has 0 adjacent mines! Revealing [[0, 4], [1, 4]] triggers 0-cascade from (0,4) into (1,4).
    mines = [[0, 2], [1, 2], [2, 0], [2, 1], [2, 2]]
    puzzle = _make_custom_puzzle(5, 5, mines, [0, 0], tier="easy")
    inst = plugin.create_instance(puzzle)

    snap0 = inst.snapshot()
    assert snap0["state"]["visible"][0][0] == 0
    assert snap0["state"]["visible"][1][1] == 5
    assert snap0["meta"]["revealed_count"] == 4

    out = inst.apply_tool_call(
        "reveal",
        {"cells": [[0, 4], [1, 4]]},
        StepBudget(remaining_steps=50, remaining_calls=50, max_batch_size=64),
    )
    assert out.valid is True
    assert out.steps_delta == 1  # (1, 4) was opened by (0, 4)'s 0-floodfill
    assert inst.snapshot()["state"]["visible"][1][4] == 0
    assert len(out.frames[0]["anim_hint"]["cells"]) > 2


# ---------------------------------------------------------------------------
# 6. No-Guess Logic Solver & verify_puzzle Validation
# ---------------------------------------------------------------------------


def test_no_guess_solver_solves_subset_and_coupled_and_rejects_50_50() -> None:
    plugin = MinesweeperPlugin()

    # 1) Pure 50/50 guessing board MUST fail solver AND verify_puzzle!
    # 4x4 with mines at (0, 2), (2, 0), (2, 1), (2, 2), (3, 3)? No, classic isolated 50/50:
    # 4x4: mines at (1, 2), (2, 0), (2, 1), (2, 2) and (0, 3) vs (1, 3):
    # Wait: let's craft a textbook 50/50 corner:
    # 3x4 board, start (0, 0). Mines at (0, 2), (1, 2), (2, 2), (2, 3) vs (1, 3)?
    # Actually simplest 50/50: 4x4, start=(0,0), mines at (2,0),(2,1),(2,2),(2,3) + ONE mine at either (3,2) or (3,3)
    # Wait: a solid wall of mines at row 2 cuts off row 3 completely with 1 mine in row 3!
    # Both (3,0)..(3,3) are behind the wall: 1 remaining mine among 4 cells -> pure guess!
    wall_50_50 = [[2, 0], [2, 1], [2, 2], [2, 3], [3, 3]]
    res_wall = solve_minesweeper_logic(4, 4, wall_50_50, (0, 0))
    assert res_wall.solved is False

    # Construct 8x8 easy-sized 50/50 puzzle and confirm verify_puzzle rejects it
    wall_8x8 = [[6, c] for c in range(8)] + [[7, 6], [7, 7]]
    p_guess = _make_custom_puzzle(8, 8, wall_8x8, [0, 0], tier="easy", primary=1010)
    vr_guess = plugin.verify_puzzle(p_guess)
    assert vr_guess.ok is False
    assert any("guess" in err.lower() for err in vr_guess.errors)

    # 2) Subset-difference test (1-2-1 along row 0 of 4x4, wait: row 0-2, 3x5):
    # Let's build a 3x5 board where start=(0,0) -> mines at row 2? Wait:
    # 3x5: start=(0,0), mines at (2,1) and (2,3) -> row 0 and row 1 open up until col?
    # Let's place mines at (1,2), (2,0), (2,2), (2,4)? No:
    # Row 0: . . 1 |  wait:
    # On 4x5: mines at (2, 0), (2, 2), (2, 4) -> wait:
    # Row 0: 0 0 0 0 0 -> if row 0 is all 0, row 1 opens completely:
    # If mines are at (2, 1) and (2, 3) ONLY (on 3x5):
    # Row 0: (0,0)..(0,4) are all 0! Wait: (1,0)=1, (1,1)=1, (1,2)=2, (1,3)=1, (1,4)=1!
    # Look at (1,1)=1 seeing {(2,0),(2,1),(2,2)} and (1,0)=1 seeing {(2,0),(2,1)}:
    # A = {(2,0),(2,1)} has 1 mine; B = {(2,0),(2,1),(2,2)} has 1 mine -> B \ A = {(2,2)} is SAFE!
    # Neither (1,0) nor (1,1) nor any single clue can deduce anything alone (every clue is 1 with >=2 neighbors)!
    subset_res = solve_minesweeper_logic(3, 5, [[2, 1], [2, 3]], (0, 0))
    assert subset_res.solved is True
    assert subset_res.subset_rounds >= 1
    assert subset_res.coupled_rounds == 0

    # 3) Coupled / mine-count deduction test (unsolvable by Pass 1 + Pass 2 alone):
    coupled_mines = [[0, 2], [1, 4], [2, 4], [3, 1], [3, 3], [4, 1]]
    assert solve_minesweeper_logic(5, 5, coupled_mines, (0, 0), allow_coupled=False).solved is False
    coupled_res = solve_minesweeper_logic(5, 5, coupled_mines, (0, 0), allow_coupled=True)
    assert coupled_res.solved is True
    assert coupled_res.coupled_rounds >= 1
    p_valid = plugin.generate_puzzle("easy", random.Random(7), 1)
    assert plugin.verify_puzzle(p_valid).ok is True

    # Tampered hash, fingerprint, primary, start-adjacent mine
    assert plugin.verify_puzzle(
        PuzzleSpec(**{**p_valid.__dict__, "puzzle_hash": "0" * 64})
    ).ok is False
    assert plugin.verify_puzzle(
        PuzzleSpec(**{**p_valid.__dict__, "difficulty_metrics": {"primary": 2500}})
    ).ok is False
    bad_fp_payload = {**p_valid.payload, "board_fingerprint": "0" * 64}
    assert plugin.verify_puzzle(
        PuzzleSpec(
            **{
                **p_valid.__dict__,
                "payload": bad_fp_payload,
                "puzzle_hash": compute_puzzle_hash(
                    "minesweeper", bad_fp_payload, plugin.meta.rules_version
                ),
            }
        )
    ).ok is False


# ---------------------------------------------------------------------------
# 7. Snapshot Schema, Render, Deadline & 27-Puzzle Suite Benchmark
# ---------------------------------------------------------------------------


def test_render_and_snapshot_schema() -> None:
    plugin = MinesweeperPlugin()
    puzzle = _make_custom_puzzle(5, 5, [[0, 2], [2, 0], [4, 4]], [0, 0], tier="easy")
    inst = plugin.create_instance(puzzle)

    snap = inst.snapshot(reveal_secret=False)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "minesweeper"
    assert set(snap["state"].keys()) == {
        "rows",
        "cols",
        "mine_count",
        "visible",
        "flags",
        "hit_mine",
    }
    assert snap["state"]["rows"] == 5
    assert snap["state"]["cols"] == 5
    assert snap["state"]["mine_count"] == 3
    assert snap["state"]["flags"] == []
    assert snap["state"]["hit_mine"] is None
    assert set(snap["meta"].keys()) == {
        "revealed_count",
        "safe_total",
        "flags_count",
        "total_steps",
        "solved",
        "failed",
    }
    assert snap["meta"]["safe_total"] == 22
    assert snap["meta"]["revealed_count"] == 4
    assert snap["meta"]["solved"] is False
    assert snap["meta"]["failed"] is False
    assert snap["anim_hint"] == {"type": "idle"}

    ascii_str = inst.render_ascii()
    assert "." in ascii_str
    assert "#" in ascii_str

    budget = StepBudget(remaining_steps=50, remaining_calls=50, max_batch_size=64)
    out_flag = inst.apply_tool_call("flag", {"cells": [[0, 2]]}, budget)
    assert out_flag.frames[0]["anim_hint"] == {"type": "flag", "cells": [[0, 2]]}
    assert "F" in inst.render_ascii()

    out_unflag = inst.apply_tool_call("unflag", {"cells": [[0, 2]]}, budget)
    assert out_unflag.frames[0]["anim_hint"] == {"type": "unflag", "cells": [[0, 2]]}

    game = MinesweeperGame(5, 5, [[0, 2], [2, 0], [4, 4]], [0, 0])
    game.flag_cell(0, 2)
    built = build_minesweeper_snapshot(game, total_steps=1, reveal_secret=True)
    assert built["state"]["mines"] == [[0, 2], [2, 0], [4, 4]]
    rich_text = _render_rich_str(minesweeper_to_rich(game, reveal_secret=False))
    assert "F" in rich_text


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = MinesweeperPlugin()
    try:
        plugin.generate_puzzle(
            "hard",
            random.Random(1),
            1,
            deadline_mono=time.monotonic() - 0.01,
        )
    except TimeoutError:
        return
    raise AssertionError("Expected TimeoutError when deadline_mono is already expired.")


def test_generate_15_minesweeper_suite_under_budget(tmp_path: Path) -> None:
    registry = GameRegistry().discover_builtins()
    assert "minesweeper" in registry

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        registry,
        custom_dir,
        suite_type="custom",
        games=["minesweeper"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, (
        f"15-puzzle single-process minesweeper generation took {elapsed:.2f}s (target < 5s)"
    )

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["minesweeper"], verify_hash=True)
    puzzles = loaded.puzzles_by_game["minesweeper"]
    assert len(puzzles) == 15
    assert verify_suite(registry, loaded, require_official_counts=True) == []

    # Verify tier specs, monotonic primary bands, distinct hashes, and zero-guess solvability
    seen_hashes: set[str] = set()
    primaries: dict[Tier, list[int]] = {"easy": [], "medium": [], "hard": []}
    plugin = MinesweeperPlugin()
    for p in puzzles:
        assert p.puzzle_hash not in seen_hashes
        seen_hashes.add(p.puzzle_hash)
        rows, cols, mine_count = MINESWEEPER_TIER_SPECS[p.tier]
        assert p.payload["rows"] == rows
        assert p.payload["cols"] == cols
        assert p.payload["mine_count"] == mine_count
        assert len(p.witness["mines"]) == mine_count
        assert verify_witness_budget(plugin, p) == []
        res = solve_minesweeper_logic(
            rows,
            cols,
            p.witness["mines"],
            tuple(p.payload["start"]),
            allow_coupled=(p.tier != "easy"),
        )
        assert res.solved is True
        primaries[p.tier].append(int(p.difficulty_metrics["primary"]))

    assert 1000 <= min(primaries["easy"]) <= max(primaries["easy"]) <= 1999
    assert 2000 <= min(primaries["medium"]) <= max(primaries["medium"]) <= 2999
    assert 3000 <= min(primaries["hard"]) <= max(primaries["hard"]) <= 3999
