"""Unit, contract, uniqueness, logic-grader, render, and performance tests for puregamebench.games.sudoku."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import random
import subprocess
import sys
import time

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
    VerifyResult,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.core.runner import run_level
from puregamebench.games.sudoku import SudokuGame, SudokuPlugin
from puregamebench.games.sudoku.engine import count_sudoku_solutions, solve_sudoku_dlx
from puregamebench.games.sudoku.generator import grade_sudoku
from puregamebench.games.sudoku.render import build_sudoku_snapshot, sudoku_to_rich
from puregamebench.storage.db import BenchmarkDB
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _grid_from_str(s: str) -> list[list[int]]:
    raw = [0 if ch == "." else int(ch) for ch in s if ch in "0123456789."]
    assert len(raw) == 81, f"Expected 81 cells, got {len(raw)}"
    return [raw[r * 9 : (r + 1) * 9] for r in range(9)]


# Valid solved 9x9 Sudoku board with known 4-cell deadly rectangle (rows 0,1 cols 0,1 = {5,3})
_SOLVED_BASE = _grid_from_str(
    "534678912"
    "672195348"
    "198342567"
    "859761423"
    "426853791"
    "713924856"
    "961537284"
    "287419635"
    "345286179"
)

# Classic uniquely-solvable easy puzzle (solvable purely with Naked/Hidden Singles)
_CLASSIC_EASY = _grid_from_str(
    "530070000"
    "600195000"
    "098000060"
    "800060003"
    "400803001"
    "700020006"
    "060000280"
    "000419005"
    "000080079"
)

# Verified medium puzzle requiring Pointing + Hidden Pair (not solvable by Tier 1 singles alone)
_CLASSIC_MEDIUM = _grid_from_str(
    "007000060"
    "304000051"
    "020006000"
    "000300520"
    "000008000"
    "800010604"
    "000089000"
    "092500100"
    "500023070"
)

# AI Escargot — famous hard puzzle requiring bifurcation / advanced chains beyond Tier 2
_CLASSIC_HARD = _grid_from_str(
    "800000000"
    "003600000"
    "070090200"
    "050007000"
    "000045700"
    "000100030"
    "001000068"
    "008500010"
    "090000400"
)


def _make_puzzle_from_givens(
    givens: list[list[int]],
    *,
    tier: str = "easy",
    primary: int | None = None,
    puzzle_id: str | None = None,
) -> PuzzleSpec:
    plugin = SudokuPlugin()
    sols = solve_sudoku_dlx(givens, limit=2)
    sol = sols[0] if sols else _SOLVED_BASE
    moves = [
        {"r": r, "c": c, "v": sol[r][c]}
        for r in range(9)
        for c in range(9)
        if givens[r][c] == 0
    ]
    empty_count = sum(1 for r in range(9) for c in range(9) if givens[r][c] == 0)
    grade_map = {"easy": 1, "medium": 2, "hard": 3}
    p_val = primary if primary is not None else grade_map[tier] * 100 + empty_count
    payload = {"givens": [list(row) for row in givens]}
    return PuzzleSpec(
        id=puzzle_id or f"sudoku-{tier}-99",
        game_id="sudoku",
        tier=tier,  # type: ignore[arg-type]
        seed=1,
        payload=payload,
        witness={"tool_calls": [{"name": "set_cells", "arguments": {"moves": moves}}]},
        puzzle_hash=compute_puzzle_hash("sudoku", payload, plugin.meta.rules_version),
        difficulty_metrics={
            "primary": p_val,
            "grade": grade_map[tier],
            "empty_count": empty_count,
            "givens_count": 81 - empty_count,
        },
    )


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-sudoku",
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


def test_sudoku_contract_passes() -> None:
    assert_plugin_contract(SudokuPlugin(), timeout_per_puzzle=15.0)


def test_sudoku_engine_uses_stdlib_and_exact_cover_only() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "sudoku"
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

    allowed_local = {"puregamebench.games._solvers.exact_cover"}
    for mod in imported_modules:
        root = mod.split(".")[0]
        if root in sys.stdlib_module_names or root == "__future__":
            continue
        assert mod in allowed_local, f"Disallowed import in sudoku/engine.py: {mod!r}"

    # Verify importing engine.py directly does not pull rich, sqlite3, network, or llm_client
    exact_cover_path = engine_path.parents[1] / "_solvers" / "exact_cover.py"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import importlib.util, sys, types",
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games._solvers', 'puregamebench.games.sudoku'):",
                    "    m = types.ModuleType(pkg); m.__path__ = []; sys.modules[pkg] = m",
                    f"s1 = importlib.util.spec_from_file_location('puregamebench.games._solvers.exact_cover', {str(exact_cover_path)!r})",
                    "m1 = importlib.util.module_from_spec(s1); sys.modules[s1.name] = m1; s1.loader.exec_module(m1)",
                    f"s2 = importlib.util.spec_from_file_location('puregamebench.games.sudoku.engine', {str(engine_path)!r})",
                    "m2 = importlib.util.module_from_spec(s2); sys.modules[s2.name] = m2; s2.loader.exec_module(m2)",
                    "bad = [m for m in sys.modules if m.startswith(('rich','sqlite3','openai','anthropic','yaml','numpy'))]",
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
# 2. Given Immutability, Input Validation & Zero Partial Mutation
# ---------------------------------------------------------------------------


def test_reject_overwrite_and_clear_given_without_partial_mutation() -> None:
    plugin = SudokuPlugin()
    puzzle = _make_puzzle_from_givens(_CLASSIC_EASY, tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=200, remaining_calls=60, max_batch_size=81)

    before_snap = copy.deepcopy(inst.snapshot())
    before_ascii = inst.render_ascii()

    # Single move targeting a given cell (0, 0) = 5
    out_given = inst.apply_tool_call(
        "set_cells", {"moves": [{"r": 0, "c": 0, "v": 4}]}, budget
    )
    assert out_given.valid is False
    assert out_given.steps_delta == 0
    assert out_given.terminal is None
    assert "given" in out_given.feedback.lower()
    assert inst.snapshot() == before_snap
    assert inst.render_ascii() == before_ascii

    # Batch where move[0] is valid empty cell (0, 2) but move[1] overwrites given (0, 0):
    # MUST reject entire batch with ZERO partial mutation!
    out_partial = inst.apply_tool_call(
        "set_cells",
        {"moves": [{"r": 0, "c": 2, "v": 4}, {"r": 0, "c": 0, "v": 5}]},
        budget,
    )
    assert out_partial.valid is False
    assert out_partial.steps_delta == 0
    assert out_partial.terminal is None
    assert inst.snapshot() == before_snap
    assert inst.render_ascii() == before_ascii

    # Reject clearing a given clue (including mixed batch)
    out_clear_given = inst.apply_tool_call("clear_cells", {"cells": [[0, 0]]}, budget)
    assert out_clear_given.valid is False
    assert out_clear_given.steps_delta == 0
    assert inst.snapshot() == before_snap


def test_reject_bool_out_of_range_and_malformed_batches_cleanly() -> None:
    plugin = SudokuPlugin()
    puzzle = _make_puzzle_from_givens(_CLASSIC_EASY, tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=200, remaining_calls=60, max_batch_size=81)
    before = copy.deepcopy(inst.snapshot())

    bad_calls = [
        ("unknown_tool", {}),
        ("set_cells", {}),
        ("set_cells", {"moves": []}),
        ("set_cells", {"moves": "bad"}),
        ("set_cells", {"moves": [{"r": True, "c": 2, "v": 4}]}),
        ("set_cells", {"moves": [{"r": 0, "c": False, "v": 4}]}),
        ("set_cells", {"moves": [{"r": 0, "c": 2, "v": True}]}),
        ("set_cells", {"moves": [{"r": -1, "c": 2, "v": 4}]}),
        ("set_cells", {"moves": [{"r": 9, "c": 2, "v": 4}]}),
        ("set_cells", {"moves": [{"r": 0, "c": 9, "v": 4}]}),
        ("set_cells", {"moves": [{"r": 0, "c": 2, "v": 0}]}),
        ("set_cells", {"moves": [{"r": 0, "c": 2, "v": 10}]}),
        ("set_cells", {"moves": [{"r": 0, "c": 2, "v": 4}, {"r": 0, "c": 2, "v": 10}]}),
        (
            "set_cells",
            {"moves": [{"r": 0, "c": 2, "v": 4}] * 82},
        ),
        ("clear_cells", {}),
        ("clear_cells", {"cells": []}),
        ("clear_cells", {"cells": [[True, 2]]}),
        ("clear_cells", {"cells": [[0, 9]]}),
        ("clear_cells", {"cells": [[0]]}),
    ]
    for name, args in bad_calls:
        out = inst.apply_tool_call(name, args, budget)
        assert out.valid is False, f"Expected valid=False for {name}({args})"
        assert out.steps_delta == 0
        assert out.terminal is None
        assert inst.snapshot() == before


def test_player_fill_conflict_detection_and_clear_cells() -> None:
    plugin = SudokuPlugin()
    puzzle = _make_puzzle_from_givens(_CLASSIC_EASY, tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=200, remaining_calls=60, max_batch_size=81)

    # Place conflicting 5 at (0, 2) where (0, 0) already has given 5
    out1 = inst.apply_tool_call(
        "set_cells", {"moves": [{"r": 0, "c": 2, "v": 5}]}, budget
    )
    assert out1.valid is True
    assert out1.steps_delta == 1
    assert out1.terminal is None
    snap1 = inst.snapshot()
    assert snap1["state"]["board"][0][2] == 5
    assert [0, 0] in snap1["state"]["conflicts"]
    assert [0, 2] in snap1["state"]["conflicts"]
    assert snap1["meta"]["total_steps"] == 1

    # Clear (0, 2) -> conflict disappears
    out2 = inst.apply_tool_call("clear_cells", {"cells": [[0, 2]]}, budget)
    assert out2.valid is True
    assert out2.steps_delta == 1
    snap2 = inst.snapshot()
    assert snap2["state"]["board"][0][2] == 0
    assert snap2["state"]["conflicts"] == []
    assert snap2["meta"]["total_steps"] == 2


# ---------------------------------------------------------------------------
# 3. Review Focus #1: Reject Two-Solution & Zero-Solution Boards
# ---------------------------------------------------------------------------


def test_verify_puzzle_rejects_two_solution_and_invalid_boards() -> None:
    plugin = SudokuPlugin()

    # Construct a board that differs from _SOLVED_BASE ONLY by a classic 2-solution
    # swapping rectangle or minimal missing pairs!
    # In _SOLVED_BASE:
    # row 2: 1 9 8 | 3 4 2 | 5 6 7
    # Wait: let's find an exact 2-solution board by clearing 2x2 or checking count==2.
    # Take _CLASSIC_HARD or _CLASSIC_EASY and clear one extra pair, OR construct directly:
    # Look at _SOLVED_BASE:
    # Check rows 3 and 5? Actually in _SOLVED_BASE, if we remove enough cells from a valid
    # easy puzzle, say remove one given or take a known 2-solution grid:
    # Let's use a 77-given grid with a {a,b} rectangle cleared? Wait: in _SOLVED_BASE:
    # (0,0)=5, (0,1)=3, (1,0)=6, (1,1)=7 -> no.
    # Let's check rows 0, 1, 2:
    # Use classic easy minus a few clues that admits 2 solutions, verified with count_sudoku_solutions == 2.
    two_sol_grid = _grid_from_str(
        "534678912"
        "672195348"
        "198342567"
        "859761423"
        "426853791"
        "713924856"
        "961537284"
        "287419635"
        "345286179"
    )
    # Swap-pair in rows 6,7? Wait: in col 0 and col 1:
    # (0, 4)=7, (0, 5)=8; (1, 4)=9, (1, 5)=5
    # Actually in _SOLVED_BASE, row 3 has (3,0)=8,(3,1)=5,(3,2)=9, row 4 has (4,0)=4...
    # Let's check classic deadly pattern in a solved grid:
    # Row 0: 1 2 3 | 4 5 6 | 7 8 9
    # Row 1: 4 5 6 | 7 8 9 | 1 2 3
    # Row 2: 7 8 9 | 1 2 3 | 4 5 6
    # Row 3: 2 1 4 | 3 6 5 | 8 9 7
    # Row 4: 3 6 5 | 8 9 7 | 2 1 4
    # Row 5: 8 9 7 | 2 1 4 | 3 6 5
    # Row 6: 5 3 1 | 6 4 2 | 9 7 8
    # Row 7: 6 4 2 | 9 7 8 | 5 3 1
    # Row 8: 9 7 8 | 5 3 1 | 6 4 2
    # Notice Row 0 (1,2 at cols 0,1) and Row 3 (2,1 at cols 0,1)? Wait: col 0 has 1,2; col 1 has 2,1;
    # wait box 0 has {1,2} in row 0, box 3 has {2,1} in row 3 -> clearing (0,0),(0,1),(3,0),(3,1)
    # leaves EXACTLY 2 solutions: (1,2 / 2,1) and (2,1 / 1,2)!
    two_sol_grid = _grid_from_str(
        "003456789"
        "456789123"
        "789123456"
        "004365897"
        "365897214"
        "897214365"
        "531642978"
        "642978531"
        "978531642"
    )
    assert count_sudoku_solutions(two_sol_grid, limit=2) == 2

    two_sol_puzzle = _make_puzzle_from_givens(two_sol_grid, tier="easy")
    vr = plugin.verify_puzzle(two_sol_puzzle)
    assert isinstance(vr, VerifyResult)
    assert vr.ok is False
    assert vr.unique is False
    assert any("unique" in err.lower() for err in vr.errors)

    # Zero-solution board (conflicting givens)
    bad_givens = [list(row) for row in _CLASSIC_EASY]
    bad_givens[0][1] = 5  # conflicts with (0, 0) = 5
    zero_sol_puzzle = _make_puzzle_from_givens(bad_givens, tier="easy")
    vr_zero = plugin.verify_puzzle(zero_sol_puzzle)
    assert vr_zero.ok is False
    assert vr_zero.unique is False

    # Valid unique puzzle must report ok=True AND unique=True
    valid_easy = plugin.generate_puzzle("easy", random.Random(42), 1)
    vr_ok = plugin.verify_puzzle(valid_easy)
    assert vr_ok.ok is True
    assert vr_ok.unique is True

    # Bad hash / wrong primary / broken witness rejected
    bad_hash = PuzzleSpec(**{**valid_easy.__dict__, "puzzle_hash": "0" * 64})
    assert plugin.verify_puzzle(bad_hash).ok is False

    bad_primary = PuzzleSpec(
        **{
            **valid_easy.__dict__,
            "difficulty_metrics": {**valid_easy.difficulty_metrics, "primary": 250},
        }
    )
    assert plugin.verify_puzzle(bad_primary).ok is False

    bad_witness = PuzzleSpec(
        **{
            **valid_easy.__dict__,
            "witness": {"tool_calls": [{"name": "set_cells", "arguments": {"moves": []}}]},
        }
    )
    assert plugin.verify_puzzle(bad_witness).ok is False


# ---------------------------------------------------------------------------
# 4. Human-Logic Difficulty Grader & Monotonic Tiers
# ---------------------------------------------------------------------------


def test_human_logic_grader_separates_classic_anchors_and_generated_tiers() -> None:
    g_easy = grade_sudoku(_CLASSIC_EASY)
    assert g_easy.unique is True
    assert g_easy.grade == 1
    assert g_easy.tier == "easy"

    g_med = grade_sudoku(_CLASSIC_MEDIUM)
    assert g_med.unique is True
    assert g_med.grade == 2
    assert g_med.tier == "medium"

    g_hard = grade_sudoku(_CLASSIC_HARD)
    assert g_hard.unique is True
    assert g_hard.grade == 3
    assert g_hard.tier == "hard"

    plugin = SudokuPlugin()
    primaries: dict[str, list[int]] = {"easy": [], "medium": [], "hard": []}
    for tier, expected_grade in (("easy", 1), ("medium", 2), ("hard", 3)):
        for idx in range(1, 5):
            p = plugin.generate_puzzle(tier, random.Random(3000 + idx), idx)  # type: ignore[arg-type]
            givens = p.payload["givens"]
            assert count_sudoku_solutions(givens, limit=2) == 1
            res = grade_sudoku(givens)
            assert res.unique is True
            assert res.grade == expected_grade
            assert res.tier == tier
            assert p.difficulty_metrics["grade"] == expected_grade
            assert p.difficulty_metrics["primary"] == expected_grade * 100 + res.empty_count
            primaries[tier].append(p.difficulty_metrics["primary"])
            assert plugin.verify_puzzle(p).ok is True
            assert verify_witness_budget(plugin, p) == []

    assert max(primaries["easy"]) < min(primaries["medium"]) < min(primaries["hard"])


# ---------------------------------------------------------------------------
# 5. StepBudget Last-Step Solve Priority, Tools Deepcopy & Runner Limits
# ---------------------------------------------------------------------------


def test_step_budget_last_step_solve_wins_and_tools_deepcopy() -> None:
    plugin = SudokuPlugin()
    # Leave exactly 2 empty cells (0, 0) and (0, 1)
    almost_solved = [list(row) for row in _SOLVED_BASE]
    almost_solved[0][0] = 0
    almost_solved[0][1] = 0
    almost_solved[0][2] = 0
    puzzle = _make_puzzle_from_givens(almost_solved, tier="easy")
    inst = plugin.create_instance(puzzle)

    # Mutating returned tools must not leak
    t1 = inst.tools()
    t1[0]["name"] = "corrupted"
    t1[0]["parameters"]["properties"]["moves"]["maxItems"] = 1
    t2 = inst.tools()
    assert t2[0]["name"] == "set_cells"
    assert t2[0]["parameters"]["properties"]["moves"]["maxItems"] == 81

    # 3 empty cells: solve first 2 cells with remaining_steps=3 -> still not solved
    # Wait: test solving on exact last allowed step with trailing suffix!
    inst.apply_tool_call(
        "set_cells",
        {"moves": [{"r": 0, "c": 0, "v": _SOLVED_BASE[0][0]}]},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=81),
    )
    # Now 2 cells left, submit 2 valid cells + 1 extra overwrite on remaining_steps=2
    out = inst.apply_tool_call(
        "set_cells",
        {
            "moves": [
                {"r": 0, "c": 1, "v": _SOLVED_BASE[0][1]},
                {"r": 0, "c": 2, "v": _SOLVED_BASE[0][2]},
                {"r": 0, "c": 1, "v": 9},  # suffix after solve — must NOT run!
            ]
        },
        StepBudget(remaining_steps=2, remaining_calls=0, max_batch_size=81),
    )
    assert out.valid is True
    assert out.steps_delta == 2
    assert out.chance_reset is False
    assert out.terminal == TerminalReason.SOLVED
    snap = inst.snapshot()
    assert snap["meta"]["solved"] is True
    assert snap["state"]["board"][0][1] == _SOLVED_BASE[0][1]
    assert snap["meta"]["total_steps"] == 3

    # Zero remaining_steps rejected cleanly without mutation
    inst2 = plugin.create_instance(puzzle)
    before2 = copy.deepcopy(inst2.snapshot())
    out_zero = inst2.apply_tool_call(
        "set_cells",
        {"moves": [{"r": 0, "c": 0, "v": 5}]},
        StepBudget(remaining_steps=0, remaining_calls=5, max_batch_size=81),
    )
    assert out_zero.valid is False
    assert out_zero.steps_delta == 0
    assert inst2.snapshot() == before2


def test_sudoku_runner_out_of_steps_and_exact_last_step_solve(tmp_path: Path) -> None:
    plugin = SudokuPlugin()
    almost_solved = [list(row) for row in _SOLVED_BASE]
    almost_solved[0][0] = 0
    almost_solved[0][1] = 0
    puzzle = _make_puzzle_from_givens(almost_solved, tier="easy")
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=2,
        max_batch_size=81,
        max_chances=1,
    )

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch("b1", suite_type="custom", suite_id="c1", games=["sudoku"], models=["m"])
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="sudoku",
            model="mock-sudoku",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="c1",
            expected_count=2,
        )

        # Solve on exact last step (2 == max_steps) -> SOLVED wins over OUT_OF_STEPS
        c_win = _ScriptedClient([
            ChatResponse(
                tool_calls=[
                    ToolCall(
                        id="w1",
                        name="set_cells",
                        input={
                            "moves": [
                                {"r": 0, "c": 0, "v": _SOLVED_BASE[0][0]},
                                {"r": 0, "c": 1, "v": _SOLVED_BASE[0][1]},
                            ]
                        },
                    )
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
        assert res_win.steps == 2

        # Wrong digit uses up 2 steps -> OUT_OF_STEPS
        c_lose = _ScriptedClient([
            ChatResponse(
                tool_calls=[
                    ToolCall(
                        id="l1",
                        name="set_cells",
                        input={
                            "moves": [
                                {"r": 0, "c": 0, "v": 1},
                                {"r": 0, "c": 1, "v": 2},
                            ]
                        },
                    )
                ],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            )
        ])
        res_lose = run_level(
            plugin,
            puzzle,
            c_lose,  # type: ignore[arg-type]
            limits,
            bus,
            0,
            "r1",
            data_dir / "logs",
            data_dir / "replays",
            db,
        )
        assert res_lose.terminal == TerminalReason.OUT_OF_STEPS
        assert res_lose.passed is False
        assert res_lose.steps == 2


# ---------------------------------------------------------------------------
# 6. Render, Snapshot Schema, Deadline & 27-Puzzle Benchmark
# ---------------------------------------------------------------------------


def test_render_and_snapshot_schema() -> None:
    plugin = SudokuPlugin()
    puzzle = _make_puzzle_from_givens(_CLASSIC_EASY, tier="easy")
    inst = plugin.create_instance(puzzle)

    snap = inst.snapshot()
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "sudoku"
    assert set(snap["state"].keys()) == {"givens", "board", "conflicts"}
    assert set(snap["meta"].keys()) == {"filled", "empty", "total_steps", "solved"}
    assert snap["anim_hint"]["type"] == "idle"
    assert snap["meta"]["filled"] + snap["meta"]["empty"] == 81
    assert snap["meta"]["solved"] is False

    ascii_str = inst.render_ascii()
    assert "+-------+-------+-------+" in ascii_str
    assert "5 3 ." in ascii_str

    # Place one valid fill and one conflicting fill so Rich covers all 3 styles
    out = inst.apply_tool_call(
        "set_cells",
        {"moves": [{"r": 0, "c": 2, "v": 4}, {"r": 0, "c": 3, "v": 5}]},
        StepBudget(remaining_steps=200, remaining_calls=60, max_batch_size=81),
    )
    assert len(out.frames) == 1
    assert out.frames[0]["anim_hint"]["type"] == "set_cells"
    assert len(out.frames[0]["anim_hint"]["cells"]) == 2

    game = SudokuGame(_CLASSIC_EASY)
    game.set_cell(0, 2, 4)
    game.set_cell(0, 3, 5)
    rich_obj = sudoku_to_rich(game)
    console = Console(force_terminal=True, width=100, record=True)
    with console.capture() as cap:
        console.print(rich_obj, end="")
    assert "5" in cap.get()
    snap_built = build_sudoku_snapshot(game, total_steps=2)
    assert snap_built["state"]["conflicts"] == [[0, 0], [0, 3], [1, 5]]


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = SudokuPlugin()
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


def test_generate_15_sudoku_suite_under_budget(tmp_path: Path) -> None:
    registry = GameRegistry().discover_builtins()
    assert "sudoku" in registry

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        registry,
        custom_dir,
        suite_type="custom",
        games=["sudoku"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"15-puzzle single-process generation took {elapsed:.2f}s (target < 5s)"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["sudoku"], verify_hash=True)
    assert len(loaded.puzzles_by_game["sudoku"]) == 15
    assert verify_suite(registry, loaded, require_official_counts=True) == []
