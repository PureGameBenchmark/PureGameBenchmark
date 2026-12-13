"""Unit, contract, duplicate-pair, DLX uniqueness, render, and suite tests for dominosa."""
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
from puregamebench.games.dominosa import (
    DominosaGame,
    DominosaPlugin,
    canonical_value_pair,
    count_solutions,
    solve_dominosa_dlx,
    validate_dominosa_grid,
)
from puregamebench.games.dominosa.generator import (
    DOMINOSA_TIER_SPECS,
    compute_dominosa_primary,
)
from puregamebench.games.dominosa.render import (
    build_dominosa_snapshot,
    dominosa_to_rich,
    render_dominosa_ascii,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import read_replay
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _make_custom_puzzle(
    max_pip: int,
    grid: list[list[int]],
    witness_dominoes: list[list[int]],
    *,
    tier: Tier = "easy",
    primary: int | None = None,
    puzzle_id: str | None = None,
) -> PuzzleSpec:
    plugin = DominosaPlugin()
    rows = max_pip + 1
    cols = max_pip + 2
    payload = {
        "max_pip": max_pip,
        "rows": rows,
        "cols": cols,
        "grid": [list(row) for row in grid],
    }
    tool_calls = [
        {
            "name": "place_domino",
            "arguments": {
                "pairs": [
                    {"r1": d[0], "c1": d[1], "r2": d[2], "c2": d[3]}
                    for d in witness_dominoes
                ]
            },
        }
    ]
    p_val = (
        primary
        if primary is not None
        else compute_dominosa_primary(tier, max_pip, grid)
    )
    return PuzzleSpec(
        id=puzzle_id or f"dominosa-{tier}-99",
        game_id="dominosa",
        tier=tier,
        seed=1,
        payload=payload,
        witness={"dominoes": witness_dominoes, "tool_calls": tool_calls},
        puzzle_hash=compute_puzzle_hash("dominosa", payload, plugin.meta.rules_version),
        difficulty_metrics={
            "primary": p_val,
            "max_pip": max_pip,
            "rows": rows,
            "cols": cols,
            "total_dominoes": rows * cols // 2,
        },
    )


def _render_rich_str(renderable: Any) -> str:
    console = Console(force_terminal=True, width=100, record=True)
    with console.capture() as cap:
        console.print(renderable, end="")
    return cap.get()


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-dominosa",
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


def test_dominosa_contract_passes() -> None:
    assert_plugin_contract(DominosaPlugin(), timeout_per_puzzle=15.0)


def test_dominosa_engine_uses_only_stdlib_and_exact_cover() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "dominosa"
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
        if mod in allowed_local:
            continue
        root = mod.split(".")[0]
        assert root in sys.stdlib_module_names or root == "__future__", (
            f"Disallowed non-stdlib import in dominosa/engine.py: {mod!r}"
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
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games._solvers', 'puregamebench.games.dominosa'):",
                    "    m = types.ModuleType(pkg); m.__path__ = [str(root_src / pkg.replace('.', '/'))]; sys.modules[pkg] = m",
                    "ec_spec = importlib.util.spec_from_file_location('puregamebench.games._solvers.exact_cover', str(root_src / 'puregamebench/games/_solvers/exact_cover.py'))",
                    "ec_mod = importlib.util.module_from_spec(ec_spec); sys.modules[ec_spec.name] = ec_mod; ec_spec.loader.exec_module(ec_mod)",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.dominosa.engine', {str(engine_path)!r})",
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
# 2. Core Dominosa Rules: Adjacency, Overlap, Canonicalization, Remove
# ---------------------------------------------------------------------------


def test_dominosa_rejects_non_adjacent_oob_bool_and_cell_overlap() -> None:
    plugin = DominosaPlugin()
    # Unique N=1 (2x3) board:
    # 0 0 1
    # 1 1 0
    grid = [[0, 0, 1], [1, 1, 0]]
    sol = solve_dominosa_dlx(1, grid, limit=2)
    assert len(sol) == 1
    witness = [[p1[0], p1[1], p2[0], p2[1]] for p1, p2 in sol[0]]
    puzzle = _make_custom_puzzle(1, grid, witness)
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=30, remaining_calls=30, max_batch_size=30)
    before = copy.deepcopy(inst.snapshot(reveal_secret=False))

    invalid_batches = [
        [{"r1": 0, "c1": 0, "r2": 1, "c2": 1}],  # diagonal
        [{"r1": 0, "c1": 0, "r2": 0, "c2": 2}],  # distance 2
        [{"r1": 0, "c1": 0, "r2": 0, "c2": 0}],  # same cell
        [{"r1": 0, "c1": 0, "r2": 2, "c2": 0}],  # OOB row
        [{"r1": 0, "c1": 2, "r2": 0, "c2": 3}],  # OOB col
        [{"r1": True, "c1": 0, "r2": 0, "c2": 1}],  # bool
        [{"r1": 0, "c1": 0, "r2": 0, "c2": 1, "extra": 1}],  # extra key
        [{"r1": 0, "c1": 0, "r2": 0}],  # missing key
        [],  # empty batch
    ]
    for bad in invalid_batches:
        out = inst.apply_tool_call("place_domino", {"pairs": bad}, budget)
        assert out.valid is False
        assert out.steps_delta == 0
        assert out.frames == []
        assert inst.snapshot(reveal_secret=False) == before

    # Place (0, 1)-(0, 0) in reversed order -> canonicalized to (0, 0)-(0, 1)
    out_ok = inst.apply_tool_call(
        "place_domino",
        {"pairs": [{"r1": 0, "c1": 1, "r2": 0, "c2": 0}]},
        budget,
    )
    assert out_ok.valid is True
    assert out_ok.steps_delta == 1
    assert inst.snapshot(reveal_secret=False)["state"]["dominoes"] == [
        {"r1": 0, "c1": 0, "r2": 0, "c2": 1, "pair": [0, 0], "duplicate": False}
    ]

    # Single-cell overlap AND exact same cell pair rejected immediately
    for overlap in (
        [{"r1": 0, "c1": 0, "r2": 0, "c2": 1}],
        [{"r1": 0, "c1": 1, "r2": 1, "c2": 1}],
        [{"r1": 0, "c1": 0, "r2": 1, "c2": 0}],
    ):
        out_ov = inst.apply_tool_call("place_domino", {"pairs": overlap}, budget)
        assert out_ov.valid is False
        assert out_ov.steps_delta == 0
        assert len(inst.snapshot(reveal_secret=False)["state"]["dominoes"]) == 1

    # Mid-batch overlap: first item valid, second overlaps -> stops immediately
    out_mid = inst.apply_tool_call(
        "place_domino",
        {
            "pairs": [
                {"r1": 0, "c1": 2, "r2": 1, "c2": 2},  # valid (0,1)
                {"r1": 1, "c1": 1, "r2": 1, "c2": 2},  # overlaps (1,2)!
                {"r1": 1, "c1": 0, "r2": 1, "c2": 1},  # must NOT execute
            ]
        },
        budget,
    )
    assert out_mid.valid is False
    assert out_mid.steps_delta == 1
    assert len(out_mid.frames) == 1
    assert len(inst.snapshot(reveal_secret=False)["state"]["dominoes"]) == 2

    # Remove non-placed domino rejected atomically
    out_rem_bad = inst.apply_tool_call(
        "remove_domino",
        {"pairs": [{"r1": 1, "c1": 0, "r2": 1, "c2": 1}]},
        budget,
    )
    assert out_rem_bad.valid is False
    assert out_rem_bad.steps_delta == 0

    # Remove existing domino with reversed coordinates succeeds and frees cells
    out_rem = inst.apply_tool_call(
        "remove_domino",
        {"pairs": [{"r1": 1, "c1": 2, "r2": 0, "c2": 2}]},
        budget,
    )
    assert out_rem.valid is True
    assert out_rem.steps_delta == 1
    assert len(inst.snapshot(reveal_secret=False)["state"]["dominoes"]) == 1


# ---------------------------------------------------------------------------
# 3. Review Focus #4: Duplicate Pairs (1,2) vs (2,1) Must NOT Solve
# ---------------------------------------------------------------------------


def test_duplicate_value_pairs_unordered_12_and_21_never_solve() -> None:
    plugin = DominosaPlugin()
    assert canonical_value_pair(1, 2) == canonical_value_pair(2, 1) == (1, 2)

    # Verified unique 4x5 (N=3) grid whose top-left 2x2 is [[1, 2], [2, 1]].
    # Covering all 20 cells with (0,0)-(0,1)=(1,2) and (1,0)-(1,1)=(2,1) leaves zero
    # uncovered cells yet duplicates pair [1, 2] -> MUST NOT solve!
    grid = [
        [1, 2, 2, 0, 0],
        [2, 1, 2, 3, 1],
        [2, 3, 0, 3, 0],
        [3, 0, 3, 1, 1],
    ]
    unique_sol = solve_dominosa_dlx(3, grid, limit=2)
    assert len(unique_sol) == 1
    witness = [[p1[0], p1[1], p2[0], p2[1]] for p1, p2 in unique_sol[0]]

    dup_tiling = [
        (0, 0, 0, 1),  # (1, 2)
        (1, 0, 1, 1),  # (2, 1) -> canonical (1, 2) DUPLICATE!
        (0, 2, 1, 2),
        (0, 3, 0, 4),
        (1, 3, 1, 4),
        (2, 0, 3, 0),
        (2, 1, 3, 1),
        (2, 2, 3, 2),
        (2, 3, 3, 3),
        (2, 4, 3, 4),
    ]
    game = DominosaGame(3, grid)
    for r1, c1, r2, c2 in dup_tiling:
        game.place_domino(r1, c1, r2, c2)
    assert game.placed_count() == 10
    assert game.is_solved() is False
    assert [1, 2] in game.duplicate_pairs()

    # Verify full-board duplicate (1,2)+(2,1) through DominosaPlugin, then remove & solve!
    puzzle = _make_custom_puzzle(3, grid, witness, tier="easy")
    assert plugin.verify_puzzle(puzzle).ok is True
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=60, remaining_calls=40, max_batch_size=30)

    out_dup = inst.apply_tool_call(
        "place_domino",
        {
            "pairs": [
                {"r1": r1, "c1": c1, "r2": r2, "c2": c2}
                for r1, c1, r2, c2 in dup_tiling
            ]
        },
        budget,
    )
    assert out_dup.valid is True
    assert out_dup.terminal is None
    assert "duplicate" in out_dup.feedback.lower()
    snap_dup = inst.snapshot(reveal_secret=False)
    assert snap_dup["meta"]["placed_count"] == 10
    assert snap_dup["meta"]["total_dominoes"] == 10
    assert snap_dup["meta"]["solved"] is False
    assert [1, 2] in snap_dup["state"]["duplicate_pairs"]
    dup_flags = {
        (d["r1"], d["c1"], d["r2"], d["c2"]): d["duplicate"]
        for d in snap_dup["state"]["dominoes"]
    }
    assert dup_flags[(0, 0, 0, 1)] is True
    assert dup_flags[(1, 0, 1, 1)] is True

    # Remove all draft dominoes and place the true unique solution -> SOLVED!
    out_rem = inst.apply_tool_call(
        "remove_domino",
        {
            "pairs": [
                {"r1": r1, "c1": c1, "r2": r2, "c2": c2}
                for r1, c1, r2, c2 in dup_tiling
            ]
        },
        budget,
    )
    assert out_rem.valid is True
    out_solve = inst.apply_tool_call(
        "place_domino",
        {
            "pairs": [
                {"r1": d[0], "c1": d[1], "r2": d[2], "c2": d[3]} for d in witness
            ]
        },
        budget,
    )
    assert out_solve.valid is True
    assert out_solve.terminal == TerminalReason.SOLVED
    assert inst.snapshot(reveal_secret=False)["state"]["duplicate_pairs"] == []
    assert inst.snapshot(reveal_secret=False)["meta"]["solved"] is True


# ---------------------------------------------------------------------------
# 4. Exact Cover DLX Solver vs Exhaustive Reference & verify_puzzle Rejections
# ---------------------------------------------------------------------------


def _brute_force_dominosa(max_pip: int, grid: list[list[int]]) -> list[list[tuple[tuple[int, int], tuple[int, int]]]]:
    rows = max_pip + 1
    cols = max_pip + 2
    target_count = rows * cols // 2
    covered = [[False] * cols for _ in range(rows)]
    used_pairs: set[tuple[int, int]] = set()
    chosen: list[tuple[tuple[int, int], tuple[int, int]]] = []
    solutions: list[list[tuple[tuple[int, int], tuple[int, int]]]] = []

    def backtrack() -> None:
        if len(chosen) == target_count:
            solutions.append(sorted(chosen))
            return
        # Find first uncovered cell
        r0 = c0 = -1
        for r in range(rows):
            for c in range(cols):
                if not covered[r][c]:
                    r0, c0 = r, c
                    break
            if r0 != -1:
                break
        if r0 == -1:
            return
        covered[r0][c0] = True
        for dr, dc in ((0, 1), (1, 0)):
            nr, nc = r0 + dr, c0 + dc
            if 0 <= nr < rows and 0 <= nc < cols and not covered[nr][nc]:
                vp = canonical_value_pair(grid[r0][c0], grid[nr][nc])
                if vp not in used_pairs:
                    covered[nr][nc] = True
                    used_pairs.add(vp)
                    chosen.append(((r0, c0), (nr, nc)))
                    backtrack()
                    chosen.pop()
                    used_pairs.remove(vp)
                    covered[nr][nc] = False
        covered[r0][c0] = False

    backtrack()
    return sorted(solutions)


def test_dlx_solver_matches_exhaustive_brute_force_on_small_boards() -> None:
    rng = random.Random(2026)
    # Test N=1 (2x3) and N=2 (3x4) across 25 random boards (0, 1, 2+ solutions)
    for max_pip, trials in ((1, 10), (2, 15)):
        rows, cols = max_pip + 1, max_pip + 2
        for _ in range(trials):
            grid = [[rng.randint(0, max_pip) for _ in range(cols)] for _ in range(rows)]
            brute = _brute_force_dominosa(max_pip, grid)
            dlx_sols = sorted(solve_dominosa_dlx(max_pip, grid, limit=100))
            assert dlx_sols == brute
            res = count_solutions(max_pip, grid, limit=2)
            assert res.count == min(2, len(brute))

    # Explicit 2x3 2-solution board: [[0,0,1],[0,1,1]]
    two_sol_2x3 = [[0, 0, 1], [0, 1, 1]]
    assert count_solutions(1, two_sol_2x3, limit=2).count == 2


def test_verify_puzzle_rejects_two_solution_board_and_tampering() -> None:
    plugin = DominosaPlugin()

    two_sol_4x5 = [
        [1, 2, 3, 2, 1],
        [3, 3, 3, 2, 2],
        [0, 0, 1, 0, 0],
        [3, 0, 1, 1, 2],
    ]

    sols_two = solve_dominosa_dlx(3, two_sol_4x5, limit=2)
    assert len(sols_two) == 2
    assert sols_two[0] != sols_two[1]
    witness_two = [[p1[0], p1[1], p2[0], p2[1]] for p1, p2 in sols_two[0]]
    puz_two = _make_custom_puzzle(3, two_sol_4x5, witness_two, tier="easy")
    vr_two = plugin.verify_puzzle(puz_two)
    assert vr_two.ok is False
    assert vr_two.unique is False

    # Valid generated puzzle passes verify_puzzle
    good = plugin.generate_puzzle("easy", random.Random(42), 1)
    vr_good = plugin.verify_puzzle(good)
    assert vr_good.ok is True
    assert vr_good.unique is True

    # Tampered hash rejected
    bad_hash = copy.deepcopy(good)
    bad_hash.puzzle_hash = "0" * 64
    assert not plugin.verify_puzzle(bad_hash).ok

    # Wrong grid dimensions for tier rejected
    bad_dims = copy.deepcopy(good)
    bad_dims.payload["rows"] = 5
    bad_dims.puzzle_hash = compute_puzzle_hash("dominosa", bad_dims.payload, plugin.meta.rules_version)
    assert not plugin.verify_puzzle(bad_dims).ok

    # Out-of-range cell value rejected by validate_dominosa_grid
    try:
        validate_dominosa_grid(3, [[4, 0, 1, 2, 3]] + [[0, 1, 2, 3, 0]] * 3)
        raise AssertionError("Expected ValueError for pip > max_pip")
    except ValueError:
        pass

    # Tampered primary metric rejected
    bad_primary = copy.deepcopy(good)
    bad_primary.difficulty_metrics["primary"] = 9999
    assert not plugin.verify_puzzle(bad_primary).ok


# ---------------------------------------------------------------------------
# 5. StepBudget Capping, Solve on Exact Last Allowed Step, Tools Deepcopy
# ---------------------------------------------------------------------------


def test_step_budget_capping_and_solve_on_exact_last_allowed_step() -> None:
    plugin = DominosaPlugin()
    grid = [[0, 0, 1], [1, 1, 0]]
    sol = solve_dominosa_dlx(1, grid, limit=2)[0]
    witness = [[p1[0], p1[1], p2[0], p2[1]] for p1, p2 in sol]
    puzzle = _make_custom_puzzle(1, grid, witness)

    # tools() returns fresh deepcopy each call
    inst_t = plugin.create_instance(puzzle)
    t1 = inst_t.tools()
    assert [t["name"] for t in t1] == ["place_domino", "remove_domino"]
    t1[0]["name"] = "MUTATED"
    assert inst_t.tools()[0]["name"] == "place_domino"

    # Capping: remaining_steps=2 on 3-domino batch applies only first 2
    inst_cap = plugin.create_instance(puzzle)
    out_cap = inst_cap.apply_tool_call(
        "place_domino",
        {
            "pairs": [
                {"r1": d[0], "c1": d[1], "r2": d[2], "c2": d[3]}
                for d in witness
            ]
        },
        StepBudget(remaining_steps=2, remaining_calls=10, max_batch_size=30),
    )
    assert out_cap.valid is True
    assert out_cap.steps_delta == 2
    assert out_cap.terminal is None
    assert len(out_cap.frames) == 2

    # Exact last allowed step solves AND stops immediately before trailing batch items!
    last_d = witness[2]
    first_d = witness[0]
    out_last = inst_cap.apply_tool_call(
        "place_domino",
        {
            "pairs": [
                {"r1": last_d[0], "c1": last_d[1], "r2": last_d[2], "c2": last_d[3]},
                # trailing item (even an overlap) must NOT execute after SOLVED
                {"r1": first_d[0], "c1": first_d[1], "r2": first_d[2], "c2": first_d[3]},
            ]
        },
        StepBudget(remaining_steps=1, remaining_calls=1, max_batch_size=30),
    )
    assert out_last.valid is True
    assert out_last.steps_delta == 1
    assert out_last.terminal == TerminalReason.SOLVED
    assert len(out_last.frames) == 1
    assert inst_cap.snapshot(reveal_secret=False)["meta"]["solved"] is True

    # Calling after already solved is rejected cleanly
    out_after = inst_cap.apply_tool_call(
        "remove_domino",
        {"pairs": [{"r1": first_d[0], "c1": first_d[1], "r2": first_d[2], "c2": first_d[3]}]},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=30),
    )
    assert out_after.valid is False
    assert out_after.steps_delta == 0


# ---------------------------------------------------------------------------
# 6. Renderers (ASCII, Rich, Snapshot Schema) & Runner Persistence
# ---------------------------------------------------------------------------


def test_render_ascii_rich_and_snapshot_schema() -> None:
    grid = [[0, 0, 1], [1, 1, 0]]
    game = DominosaGame(1, grid)
    game.place_domino(0, 0, 1, 0)  # (0, 1)
    game.place_domino(0, 1, 1, 1)  # (0, 1) duplicate!
    game.place_domino(0, 2, 1, 2)  # (0, 1) duplicate!

    ascii_str = render_dominosa_ascii(game)
    assert "0" in ascii_str and "1" in ascii_str
    assert "|" in ascii_str or "!" in ascii_str

    # Also check horizontal link rendering
    game2 = DominosaGame(1, grid)
    game2.place_domino(0, 0, 0, 1)
    ascii_h = render_dominosa_ascii(game2)
    assert "---" in ascii_h and "[" in ascii_h and "]" in ascii_h

    rich_dup = dominosa_to_rich(game)
    assert _render_rich_str(rich_dup).strip()
    assert "red" in " ".join(str(sp.style) for sp in rich_dup.spans)

    snap = build_dominosa_snapshot(game, total_steps=3)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "dominosa"
    assert snap["state"]["rows"] == 2
    assert snap["state"]["cols"] == 3
    assert snap["state"]["max_pip"] == 1
    assert snap["state"]["grid"] == grid
    assert snap["state"]["duplicate_pairs"] == [[0, 1]]
    assert len(snap["state"]["dominoes"]) == 3
    assert all(d["duplicate"] is True for d in snap["state"]["dominoes"])
    assert snap["meta"] == {
        "placed_count": 3,
        "total_dominoes": 3,
        "total_steps": 3,
        "solved": False,
    }
    assert snap["anim_hint"] == {"type": "idle"}

    # has_hidden_state=False contract
    plugin = DominosaPlugin()
    sol = solve_dominosa_dlx(1, grid, limit=2)[0]
    puz = _make_custom_puzzle(1, grid, [[p1[0], p1[1], p2[0], p2[1]] for p1, p2 in sol])
    inst = plugin.create_instance(puz)
    assert inst.public_secret_truth() is None
    assert inst.snapshot(reveal_secret=False) == inst.snapshot(reveal_secret=True)


def test_dominosa_runner_persistence_and_replay(tmp_path: Path) -> None:
    plugin = DominosaPlugin()
    grid = [[0, 0, 1], [1, 1, 0]]
    sol = solve_dominosa_dlx(1, grid, limit=2)[0]
    witness = [[p1[0], p1[1], p2[0], p2[1]] for p1, p2 in sol]
    puzzle = _make_custom_puzzle(1, grid, witness)
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=20,
        max_batch_size=30,
        max_chances=1,
    )
    data_dir = tmp_path / "data"

    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch(
            "b1", suite_type="custom", suite_id="s1", games=["dominosa"], models=["mock-dominosa"]
        )
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="dominosa",
            model="mock-dominosa",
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
                            name="place_domino",
                            input={
                                "pairs": [
                                    {"r1": d[0], "c1": d[1], "r2": d[2], "c2": d[3]}
                                    for d in witness
                                ]
                            },
                        )
                    ],
                    stop_reason="tool_use",
                    text="Placing all 3 dominoes.",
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
        assert replay["final_snapshot"]["state"]["duplicate_pairs"] == []
        assert len(replay["turns"][0]["frames"]) == 3


# ---------------------------------------------------------------------------
# 7. 3-Tier Generator Timing, Deadline & 27-Puzzle Suite Verification
# ---------------------------------------------------------------------------


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = DominosaPlugin()
    expired = time.monotonic() - 1.0
    try:
        plugin.generate_puzzle("easy", random.Random(1), 1, deadline_mono=expired)
        raise AssertionError("Expected TimeoutError on expired deadline_mono")
    except TimeoutError:
        pass


def test_generate_15_dominosa_suite_under_budget(tmp_path: Path) -> None:
    reg = GameRegistry().discover_builtins()
    assert "dominosa" in reg

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        reg,
        custom_dir,
        suite_type="custom",
        games=["dominosa"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"15 dominosa puzzles took {elapsed:.2f}s (expected < 2.0s)"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["dominosa"], verify_hash=True)
    puzzles = loaded.puzzles_by_game["dominosa"]
    assert len(puzzles) == 15

    errors = verify_suite(reg, loaded, require_official_counts=True)
    assert not errors, f"verify_suite failed: {errors}"

    seen_hashes: set[str] = set()
    by_tier: dict[Tier, list[PuzzleSpec]] = {"easy": [], "medium": [], "hard": []}
    plugin = DominosaPlugin()
    for p in puzzles:
        assert p.puzzle_hash not in seen_hashes
        seen_hashes.add(p.puzzle_hash)
        by_tier[p.tier].append(p)
        exp_pip, exp_rows, exp_cols = DOMINOSA_TIER_SPECS[p.tier]
        assert p.payload["max_pip"] == exp_pip
        assert p.payload["rows"] == exp_rows
        assert p.payload["cols"] == exp_cols
        assert verify_witness_budget(plugin, p) == []
        sols = solve_dominosa_dlx(exp_pip, p.payload["grid"], limit=2)
        assert len(sols) == 1
        assert p.difficulty_metrics["primary"] == compute_dominosa_primary(
            p.tier, exp_pip, p.payload["grid"]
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
