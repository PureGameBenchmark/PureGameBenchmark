"""Unit, contract, DP line-solver soundness, 2x2 ambiguity, render, and suite tests for pattern (Nonogram)."""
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
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.core.runner import run_level
from puregamebench.games.pattern import (
    PatternGame,
    PatternPlugin,
    compute_clues_from_grid,
    compute_line_clue,
    count_solutions,
    propagate_line,
    validate_clues,
)
from puregamebench.games.pattern.generator import (
    PATTERN_TIER_SPECS,
    compute_pattern_primary,
)
from puregamebench.games.pattern.render import (
    build_pattern_snapshot,
    pattern_to_rich,
    render_pattern_ascii,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import read_replay
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _make_custom_puzzle(
    row_clues: list[list[int]],
    col_clues: list[list[int]],
    solution_grid: list[list[int]],
    *,
    tier: Tier = "easy",
    primary: int | None = None,
    puzzle_id: str | None = None,
    max_batch: int = 80,
) -> PuzzleSpec:
    plugin = PatternPlugin()
    rows = len(row_clues)
    cols = len(col_clues)
    payload = {
        "rows": rows,
        "cols": cols,
        "row_clues": [list(c) for c in row_clues],
        "col_clues": [list(c) for c in col_clues],
    }
    fill_cells = [
        {"r": r, "c": c, "state": "fill"}
        for r in range(rows)
        for c in range(cols)
        if solution_grid[r][c] == 1
    ]
    tool_calls = [
        {"name": "set_cells", "arguments": {"cells": fill_cells[i : i + max_batch]}}
        for i in range(0, len(fill_cells), max_batch)
    ]
    if not tool_calls:
        tool_calls = [{"name": "set_cells", "arguments": {"cells": [{"r": 0, "c": 0, "state": "empty"}]}}]

    solve_res = count_solutions(rows, cols, row_clues, col_clues, limit=2)
    p_val = (
        primary
        if primary is not None
        else compute_pattern_primary(tier, rows, cols, row_clues, col_clues, solve_res)
    )
    return PuzzleSpec(
        id=puzzle_id or f"pattern-{tier}-99",
        game_id="pattern",
        tier=tier,
        seed=1,
        payload=payload,
        witness={
            "solution": [list(r) for r in solution_grid],
            "tool_calls": tool_calls,
        },
        puzzle_hash=compute_puzzle_hash("pattern", payload, plugin.meta.rules_version),
        difficulty_metrics={
            "primary": p_val,
            "rows": rows,
            "cols": cols,
            "target_filled_count": sum(sum(c) for c in row_clues),
        },
    )


def _render_rich_str(renderable: Any) -> str:
    console = Console(force_terminal=True, width=120, record=True)
    with console.capture() as cap:
        console.print(renderable, end="")
    return cap.get()


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-pattern",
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


def test_pattern_contract_passes() -> None:
    assert_plugin_contract(PatternPlugin(), timeout_per_puzzle=15.0)


def test_pattern_engine_uses_only_stdlib() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "pattern"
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
            f"Disallowed non-stdlib import in pattern/engine.py: {mod!r}"
        )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import importlib.util, pathlib, sys, types",
                    f"root_src = pathlib.Path({str(engine_path.parents[3])!r})",
                    "sys.path.insert(0, str(root_src))",
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games.pattern'):",
                    "    m = types.ModuleType(pkg); m.__path__ = [str(root_src / pkg.replace('.', '/'))]; sys.modules[pkg] = m",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.pattern.engine', {str(engine_path)!r})",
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
# 2. Canonical [0] Clues, Clue Validation, & Empty/Clear Unfilled Equivalence
# ---------------------------------------------------------------------------


def test_canonical_empty_clue_is_zero_and_clue_validation() -> None:
    assert compute_line_clue([0, 0, 0, 0]) == [0]
    assert compute_line_clue(["clear", "empty", "clear"]) == [0]
    assert compute_line_clue(["fill", "fill", "empty", "fill", "clear"]) == [2, 1]

    sol_grid = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 0, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ]
    row_clues, col_clues = compute_clues_from_grid(sol_grid)
    assert row_clues == [[0], [3], [1, 1], [3], [0]]
    assert col_clues == [[0], [3], [1, 1], [3], [0]]

    # validate_clues must reject empty `[]`, mixed `[0, 1]`, bools, negative, over-length, sum mismatch
    for bad_rows, bad_cols in (
        ([[], [3], [1, 1], [3], [0]], col_clues),
        ([[0, 1], [3], [1, 1], [3], [0]], col_clues),
        ([[1, 0], [3], [1, 1], [3], [0]], col_clues),
        ([[-1], [3], [1, 1], [3], [0]], col_clues),
        ([[True], [3], [1, 1], [3], [0]], col_clues),
        ([[3, 3], [3], [1, 1], [3], [0]], col_clues),
        ([[0], [3], [1, 1], [3], [1]], col_clues),  # row sum != col sum
    ):
        try:
            validate_clues(5, 5, bad_rows, bad_cols)
            raise AssertionError(f"Expected ValueError for {(bad_rows, bad_cols)!r}")
        except ValueError:
            pass

    # Verify [0] row/col behavior in PatternInstance:
    # Leaving [0] rows/cols as 'clear' OR marking them 'empty' both solve once filled cells match!
    plugin = PatternPlugin()
    puzzle = _make_custom_puzzle(row_clues, col_clues, sol_grid, tier="easy")
    assert plugin.verify_puzzle(puzzle).ok is True

    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=80, remaining_calls=40, max_batch_size=80)
    # Mistakenly filling (0, 0) makes row 0 & col 0 unsatisfied
    out_bad_fill = inst.apply_tool_call(
        "set_cells", {"cells": [{"r": 0, "c": 0, "state": "fill"}]}, budget
    )
    assert out_bad_fill.valid is True
    assert out_bad_fill.terminal is None
    snap_bad = inst.snapshot(reveal_secret=False)
    assert snap_bad["state"]["row_satisfied"][0] is False
    assert snap_bad["state"]["col_satisfied"][0] is False

    # Marking (0, 0) back to 'empty' restores row 0 & col 0 satisfaction; then fill target cells -> SOLVED!
    fill_targets = [
        {"r": r, "c": c, "state": "fill"}
        for r in range(5)
        for c in range(5)
        if sol_grid[r][c] == 1
    ]
    out_solve = inst.apply_tool_call(
        "set_cells",
        {"cells": [{"r": 0, "c": 0, "state": "empty"}, *fill_targets]},
        budget,
    )
    assert out_solve.valid is True
    assert out_solve.terminal == TerminalReason.SOLVED
    assert inst.snapshot(reveal_secret=False)["meta"]["solved"] is True


# ---------------------------------------------------------------------------
# 3. Tool Validation, Atomicity, Duplicate Rejection, Budget Capping
# ---------------------------------------------------------------------------


def test_set_cells_atomic_validation_duplicates_and_budget_capping() -> None:
    plugin = PatternPlugin()
    sol_grid = [
        [1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 1],
        [0, 0, 0, 1, 1],
    ]
    row_clues, col_clues = compute_clues_from_grid(sol_grid)
    puzzle = _make_custom_puzzle(row_clues, col_clues, sol_grid, tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=80, remaining_calls=40, max_batch_size=80)
    before = copy.deepcopy(inst.snapshot(reveal_secret=False))

    # Tools deepcopy check
    t1 = inst.tools()
    assert [t["name"] for t in t1] == ["set_cells"]
    t1[0]["name"] = "MUTATED"
    assert inst.tools()[0]["name"] == "set_cells"

    invalid_payloads: list[tuple[str, dict[str, Any]]] = [
        ("unknown_tool", {"cells": [{"r": 0, "c": 0, "state": "fill"}]}),
        ("set_cells", {"cells": [{"r": 0, "c": 0, "state": "fill"}], "extra": 1}),
        ("set_cells", {"cells": []}),
        ("set_cells", {"cells": "not-a-list"}),
        ("set_cells", {"cells": [{"r": -1, "c": 0, "state": "fill"}]}),
        ("set_cells", {"cells": [{"r": 5, "c": 0, "state": "fill"}]}),
        ("set_cells", {"cells": [{"r": 0, "c": 5, "state": "fill"}]}),
        ("set_cells", {"cells": [{"r": True, "c": 0, "state": "fill"}]}),
        ("set_cells", {"cells": [{"r": 0, "c": False, "state": "fill"}]}),
        ("set_cells", {"cells": [{"r": 0, "c": 0, "state": "filled"}]}),
        ("set_cells", {"cells": [{"r": 0, "c": 0}]}),
        ("set_cells", {"cells": [{"r": 0, "c": 0, "state": "fill", "x": 1}]}),
        # Atomic: valid first cell + invalid second cell -> ZERO mutation
        (
            "set_cells",
            {
                "cells": [
                    {"r": 0, "c": 0, "state": "fill"},
                    {"r": 9, "c": 0, "state": "fill"},
                ]
            },
        ),
        # Duplicate (r, c) in same batch rejected atomically
        (
            "set_cells",
            {
                "cells": [
                    {"r": 0, "c": 0, "state": "fill"},
                    {"r": 0, "c": 0, "state": "empty"},
                ]
            },
        ),
        # Over-batch (> max_batch_size)
        (
            "set_cells",
            {
                "cells": [
                    {"r": i // 5, "c": i % 5, "state": "empty"} for i in range(25)
                ]
                + [{"r": 0, "c": 0, "state": "fill"}]
            },
        ),
    ]
    for tool_name, args in invalid_payloads:
        out = inst.apply_tool_call(tool_name, args, budget)
        assert out.valid is False, f"Expected invalid for {tool_name}({args})"
        assert out.steps_delta == 0
        assert out.frames == []
        assert inst.snapshot(reveal_secret=False) == before

    # Respect budget.max_batch_size when smaller than plugin max_batch_size
    small_budget = StepBudget(remaining_steps=80, remaining_calls=40, max_batch_size=2)
    out_over_small = inst.apply_tool_call(
        "set_cells",
        {
            "cells": [
                {"r": 0, "c": 0, "state": "fill"},
                {"r": 0, "c": 1, "state": "fill"},
                {"r": 1, "c": 0, "state": "fill"},
            ]
        },
        small_budget,
    )
    assert out_over_small.valid is False
    assert out_over_small.steps_delta == 0
    assert inst.snapshot(reveal_secret=False) == before

    # Budget capping: remaining_steps=2 on a 3-cell batch applies first 2 only
    fill_coords = [(r, c) for r in range(5) for c in range(5) if sol_grid[r][c] == 1]
    out_cap = inst.apply_tool_call(
        "set_cells",
        {
            "cells": [
                {"r": r, "c": c, "state": "fill"} for r, c in fill_coords[:3]
            ]
        },
        StepBudget(remaining_steps=2, remaining_calls=10, max_batch_size=80),
    )
    assert out_cap.valid is True
    assert out_cap.steps_delta == 2
    assert out_cap.terminal is None
    assert len(out_cap.frames) == 1
    assert inst.snapshot(reveal_secret=False)["meta"]["filled_count"] == 2

    # Finish remaining cells + trailing extra cell in same batch -> stops immediately at SOLVED
    remaining_cells = [
        {"r": r, "c": c, "state": "fill"} for r, c in fill_coords[2:]
    ] + [{"r": 0, "c": 4, "state": "empty"}]
    out_win = inst.apply_tool_call(
        "set_cells",
        {"cells": remaining_cells},
        StepBudget(remaining_steps=len(fill_coords) - 2, remaining_calls=10, max_batch_size=80),
    )
    assert out_win.valid is True
    assert out_win.terminal == TerminalReason.SOLVED
    assert out_win.steps_delta == len(fill_coords) - 2
    assert inst.snapshot(reveal_secret=False)["state"]["grid"][0][4] == "clear"

    # Calling after already solved is rejected cleanly
    out_after = inst.apply_tool_call(
        "set_cells", {"cells": [{"r": 0, "c": 0, "state": "clear"}]}, budget
    )
    assert out_after.valid is False
    assert out_after.steps_delta == 0


# ---------------------------------------------------------------------------
# 4. Review Focus #1: 2x2 Checkerboard Rejection & Exhaustive Solver Soundness
# ---------------------------------------------------------------------------


def test_checkerboard_2x2_rejected_as_multi_solution() -> None:
    plugin = PatternPlugin()
    row_clues = [[1], [1]]
    col_clues = [[1], [1]]
    sol_res = count_solutions(2, 2, row_clues, col_clues, limit=2)
    assert sol_res.complete is True
    assert sol_res.count == 2

    checker_puzzle = _make_custom_puzzle(
        row_clues,
        col_clues,
        [[1, 0], [0, 1]],
        tier="easy",
    )
    vr = plugin.verify_puzzle(checker_puzzle)
    assert vr.ok is False
    assert vr.unique is False
    assert any("unique" in err.lower() for err in vr.errors)


def _brute_force_line(clue: list[int], line: list[int]) -> tuple[list[int] | None, int]:
    """Exact O(2^L) reference oracle for single-line deduction."""
    length = len(line)
    valid_assigns: list[list[int]] = []
    for mask in range(1 << length):
        cand = [(mask >> i) & 1 for i in range(length)]
        if any(line[i] != -1 and cand[i] != line[i] for i in range(length)):
            continue
        if compute_line_clue(cand) == clue:
            valid_assigns.append(cand)
    if not valid_assigns:
        return None, 0
    forced: list[int] = []
    for i in range(length):
        vals = {a[i] for a in valid_assigns}
        forced.append(next(iter(vals)) if len(vals) == 1 else -1)
    return forced, len(valid_assigns)


def _brute_force_board(
    rows: int, cols: int, row_clues: list[list[int]], col_clues: list[list[int]]
) -> set[tuple[tuple[int, ...], ...]]:
    """Exact O(2^(rows*cols)) board solution enumerator for 3x3 / 4x4."""
    sols: set[tuple[tuple[int, ...], ...]] = set()
    total = rows * cols
    for mask in range(1 << total):
        grid = [
            [(mask >> (r * cols + c)) & 1 for c in range(cols)]
            for r in range(rows)
        ]
        if all(compute_line_clue(grid[r]) == row_clues[r] for r in range(rows)) and all(
            compute_line_clue([grid[r][c] for r in range(rows)]) == col_clues[c]
            for c in range(cols)
        ):
            sols.add(tuple(tuple(row) for row in grid))
    return sols


def test_dp_line_propagator_and_solver_match_exhaustive_brute_force() -> None:
    rng = random.Random(20260401)

    # 1) Exhaustive single-line check across lengths 1..8 and random partial constraints
    for _ in range(200):
        length = rng.randint(1, 8)
        base = [rng.randint(0, 1) for _ in range(length)]
        clue = compute_line_clue(base)
        if rng.random() < 0.2:
            # Occasionally test slightly modified/incompatible clue
            clue = compute_line_clue([1 - v for v in base])
        partial = [
            rng.choice([-1, -1, -1, 0, 1]) for _ in range(length)
        ]
        expected_forced, expected_cnt = _brute_force_line(clue, partial)
        got_line, changed = propagate_line(clue, partial)
        if expected_cnt == 0:
            assert got_line is None, f"Expected contradiction for clue={clue}, line={partial}"
            assert changed is False
        else:
            assert got_line == expected_forced, (
                f"Line DP mismatch for clue={clue}, line={partial}: got {got_line}, expected {expected_forced}"
            )
            assert changed == (got_line != partial)

    # 2) Exhaustive 3x3 and 4x4 board check (0, 1, 2+ solutions, including [0] lines)
    for rows, cols, trials in ((3, 3, 30), (4, 4, 25)):
        for trial in range(trials):
            grid = [
                [1 if rng.random() < 0.5 else 0 for _ in range(cols)]
                for _ in range(rows)
            ]
            row_clues, col_clues = compute_clues_from_grid(grid)
            if trial % 5 == 0:
                # Force an unsolvable clue tweak
                row_clues[0] = [cols] if row_clues[0] != [cols] else [0]
            brute = _brute_force_board(rows, cols, row_clues, col_clues)
            res_all = count_solutions(rows, cols, row_clues, col_clues, limit=200)
            assert res_all.complete is True
            assert res_all.aborted is False
            got_set = {tuple(tuple(r) for r in sol) for sol in res_all.solutions}
            assert got_set == brute
            assert res_all.count == len(brute)

            res_two = count_solutions(rows, cols, row_clues, col_clues, limit=2)
            assert res_two.complete is True
            assert res_two.count == min(2, len(brute))

    # 3) Soundness on abort: node_limit=1 on a branching ambiguous board must return aborted=True, NOT count=1!
    res_abort = count_solutions(
        2, 2, [[1], [1]], [[1], [1]], limit=2, node_limit=0
    )
    assert res_abort.complete is False
    assert res_abort.aborted is True
    assert res_abort.count != 1

    expired = time.monotonic() - 1.0
    res_timeout = count_solutions(
        2, 2, [[1], [1]], [[1], [1]], limit=2, deadline_mono=expired
    )
    assert res_timeout.complete is False
    assert res_timeout.aborted is True


def test_verify_puzzle_rejects_tampering_and_unsolvable() -> None:
    plugin = PatternPlugin()
    good = plugin.generate_puzzle("easy", random.Random(42), 1)
    vr_good = plugin.verify_puzzle(good)
    assert vr_good.ok is True
    assert vr_good.unique is True

    # Tampered hash
    bad_hash = copy.deepcopy(good)
    bad_hash.puzzle_hash = "0" * 64
    assert not plugin.verify_puzzle(bad_hash).ok

    # Tampered primary metric
    bad_primary = copy.deepcopy(good)
    bad_primary.difficulty_metrics["primary"] = 9999
    assert not plugin.verify_puzzle(bad_primary).ok

    # Unbalanced sum clues rejected
    unbalanced = copy.deepcopy(good)
    unbalanced.payload["row_clues"][0] = [good.payload["cols"]]
    unbalanced.payload["col_clues"][0] = [0]
    unbalanced.puzzle_hash = compute_puzzle_hash(
        "pattern", unbalanced.payload, plugin.meta.rules_version
    )
    vr_unbal = plugin.verify_puzzle(unbalanced)
    assert vr_unbal.ok is False

    # Balanced-sum yet unsolvable clues (1 row of all fills, yet col 0 needs 2 fills)
    r_cnt = good.payload["rows"]
    c_cnt = good.payload["cols"]
    unsolvable = copy.deepcopy(good)
    unsolvable.payload["row_clues"] = [[c_cnt]] + [[0]] * (r_cnt - 1)
    unsolvable.payload["col_clues"] = [[2], [c_cnt - 2]] + [[0]] * (c_cnt - 2)
    unsolvable.puzzle_hash = compute_puzzle_hash(
        "pattern", unsolvable.payload, plugin.meta.rules_version
    )
    vr_uns = plugin.verify_puzzle(unsolvable)
    assert vr_uns.ok is False
    assert vr_uns.unique is False

    # Wrong tier dimensions (5x5 marked as medium)
    wrong_tier = copy.deepcopy(good)
    wrong_tier.tier = "medium"
    assert not plugin.verify_puzzle(wrong_tier).ok


# ---------------------------------------------------------------------------
# 5. 3-Tier Generator Timing, Solver Regimes, & 27-Puzzle Suite Verification
# ---------------------------------------------------------------------------


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = PatternPlugin()
    expired = time.monotonic() - 1.0
    try:
        plugin.generate_puzzle("easy", random.Random(1), 1, deadline_mono=expired)
        raise AssertionError("Expected TimeoutError on expired deadline_mono")
    except TimeoutError:
        pass


def test_generate_15_pattern_suite_under_budget_and_tier_properties(
    tmp_path: Path,
) -> None:
    reg = GameRegistry().discover_builtins()
    assert "pattern" in reg

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        reg,
        custom_dir,
        suite_type="custom",
        games=["pattern"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, f"15 pattern puzzles took {elapsed:.2f}s (expected < 5.0s)"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["pattern"], verify_hash=True)
    puzzles = loaded.puzzles_by_game["pattern"]
    assert len(puzzles) == 15

    errors = verify_suite(reg, loaded, require_official_counts=True)
    assert not errors, f"verify_suite failed: {errors}"

    seen_hashes: set[str] = set()
    by_tier: dict[Tier, list[PuzzleSpec]] = {"easy": [], "medium": [], "hard": []}
    plugin = PatternPlugin()
    for p in puzzles:
        assert p.puzzle_hash not in seen_hashes
        seen_hashes.add(p.puzzle_hash)
        by_tier[p.tier].append(p)
        rows = p.payload["rows"]
        cols = p.payload["cols"]
        assert (rows, cols) in PATTERN_TIER_SPECS[p.tier]
        assert verify_witness_budget(plugin, p) == []

        solve_res = count_solutions(
            rows, cols, p.payload["row_clues"], p.payload["col_clues"], limit=2
        )
        assert solve_res.complete is True
        assert solve_res.count == 1

        if p.tier == "easy":
            assert 5 <= rows <= 7 and 5 <= cols <= 7
            assert solve_res.branches == 0
        elif p.tier == "medium":
            assert rows == 10 and cols == 10
            assert solve_res.branches == 0
            multi_run_lines = sum(
                1 for clue in p.payload["row_clues"] + p.payload["col_clues"] if len(clue) >= 2
            )
            assert multi_run_lines >= 4
        else:
            assert 12 <= rows <= 15 and 12 <= cols <= 15
            assert solve_res.branches >= 1 or solve_res.prop_waves >= 4

        assert p.difficulty_metrics["primary"] == compute_pattern_primary(
            p.tier,
            rows,
            cols,
            p.payload["row_clues"],
            p.payload["col_clues"],
            solve_res,
        )

    assert 1000 <= min(p.difficulty_metrics["primary"] for p in by_tier["easy"]) <= max(
        p.difficulty_metrics["primary"] for p in by_tier["easy"]
    ) <= 1999
    assert 2000 <= min(p.difficulty_metrics["primary"] for p in by_tier["medium"]) <= max(
        p.difficulty_metrics["primary"] for p in by_tier["medium"]
    ) <= 2999
    assert 3000 <= min(p.difficulty_metrics["primary"] for p in by_tier["hard"]) <= max(
        p.difficulty_metrics["primary"] for p in by_tier["hard"]
    ) <= 3999
    assert max(p.difficulty_metrics["primary"] for p in by_tier["easy"]) < min(
        p.difficulty_metrics["primary"] for p in by_tier["medium"]
    )
    assert max(p.difficulty_metrics["primary"] for p in by_tier["medium"]) < min(
        p.difficulty_metrics["primary"] for p in by_tier["hard"]
    )


# ---------------------------------------------------------------------------
# 6. Renderers (ASCII, Rich, Snapshot Schema) & Runner Persistence
# ---------------------------------------------------------------------------


def test_render_ascii_rich_snapshot_and_runner_persistence(tmp_path: Path) -> None:
    sol_grid = [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ]
    row_clues, col_clues = compute_clues_from_grid(sol_grid)
    game = PatternGame(3, 3, row_clues, col_clues)
    game.set_cell(1, 0, "fill")
    game.set_cell(1, 1, "fill")
    game.set_cell(1, 2, "fill")
    game.set_cell(0, 0, "empty")

    ascii_str = render_pattern_ascii(game)
    assert "#" in ascii_str
    assert "x" in ascii_str
    assert "." in ascii_str
    assert "3" in ascii_str

    rich_renderable = pattern_to_rich(game)
    assert _render_rich_str(rich_renderable).strip()

    snap = build_pattern_snapshot(game, total_steps=4)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "pattern"
    assert snap["state"]["rows"] == 3
    assert snap["state"]["cols"] == 3
    assert snap["state"]["row_clues"] == row_clues
    assert snap["state"]["col_clues"] == col_clues
    assert snap["state"]["grid"][0] == ["empty", "clear", "clear"]
    assert snap["state"]["grid"][1] == ["fill", "fill", "fill"]
    assert snap["state"]["row_satisfied"] == [False, True, False]
    assert snap["state"]["col_satisfied"] == [True, False, True]
    assert snap["meta"] == {
        "filled_count": 3,
        "empty_count": 1,
        "clear_count": 5,
        "target_filled_count": 5,
        "satisfied_rows": 1,
        "satisfied_cols": 2,
        "total_steps": 4,
        "solved": False,
    }
    assert snap["anim_hint"] == {"type": "idle"}

    # Runner persistence & replay check
    plugin = PatternPlugin()
    puzzle = _make_custom_puzzle(row_clues, col_clues, sol_grid, tier="easy")
    inst = plugin.create_instance(puzzle)
    assert inst.public_secret_truth() is None
    assert inst.snapshot(reveal_secret=False) == inst.snapshot(reveal_secret=True)

    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=20,
        max_batch_size=80,
        max_chances=1,
    )
    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch(
            "b1", suite_type="custom", suite_id="s1", games=["pattern"], models=["mock-pattern"]
        )
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="pattern",
            model="mock-pattern",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="s1",
            expected_count=1,
        )
        client = _ScriptedClient(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="set_cells",
                            input=puzzle.witness["tool_calls"][0]["arguments"],
                        )
                    ],
                    stop_reason="tool_use",
                    text="Filling all target cells.",
                    input_tokens=100,
                    output_tokens=20,
                )
            ]
        )
        res = run_level(
            plugin,
            puzzle,
            client,  # type: ignore[arg-type]
            limits,
            bus,
            0,
            "r1",
            data_dir / "logs",
            data_dir / "replays",
            db,
            batch_id="b1",
            data_dir=data_dir,
        )
        assert res.passed is True
        assert res.terminal == TerminalReason.SOLVED
        assert res.secret_truth is None
        replay = read_replay(data_dir / "replays", res.attempt_id)
        assert replay["final_snapshot"]["meta"]["solved"] is True
        assert replay["final_snapshot"]["meta"]["filled_count"] == 5
        assert len(replay["turns"][0]["frames"]) == 1
