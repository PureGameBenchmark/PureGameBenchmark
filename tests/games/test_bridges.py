"""Unit, contract, crossing, global connectivity, unique-solver, and suite tests for bridges."""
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
from puregamebench.games.bridges import (
    BridgesGame,
    BridgesPlugin,
    count_solutions,
    validate_islands,
)
from puregamebench.games.bridges.generator import (
    BRIDGES_TIER_SPECS,
    compute_bridges_primary,
)
from puregamebench.games.bridges.render import (
    bridges_to_rich,
    build_bridges_snapshot,
    render_bridges_ascii,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import read_replay
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _make_custom_puzzle(
    rows: int,
    cols: int,
    islands: list[list[int]],
    witness_bridges: list[list[int]],
    *,
    tier: Tier = "easy",
    primary: int = 1080,
    backtracks: int = 0,
    puzzle_id: str | None = None,
) -> PuzzleSpec:
    plugin = BridgesPlugin()
    sorted_islands = sorted([int(r), int(c), int(d)] for r, c, d in islands)
    payload = {
        "rows": rows,
        "cols": cols,
        "islands": sorted_islands,
    }
    tool_calls = [
        {
            "name": "set_bridge",
            "arguments": {
                "bridges": [
                    {"r1": b[0], "c1": b[1], "r2": b[2], "c2": b[3], "count": b[4]}
                    for b in witness_bridges
                ]
            },
        }
    ]
    return PuzzleSpec(
        id=puzzle_id or f"bridges-{tier}-99",
        game_id="bridges",
        tier=tier,
        seed=1,
        payload=payload,
        witness={"bridges": witness_bridges, "tool_calls": tool_calls},
        puzzle_hash=compute_puzzle_hash("bridges", payload, plugin.meta.rules_version),
        difficulty_metrics={
            "primary": primary,
            "rows": rows,
            "cols": cols,
            "island_count": len(sorted_islands),
            "backtracks": backtracks,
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
            llm_model="mock-bridges",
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


def test_bridges_contract_passes() -> None:
    assert_plugin_contract(BridgesPlugin(), timeout_per_puzzle=15.0)


def test_bridges_engine_uses_only_stdlib_and_union_find() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "bridges"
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

    allowed_local = {"puregamebench.games._solvers.union_find"}
    for mod in imported_modules:
        if mod in allowed_local:
            continue
        root = mod.split(".")[0]
        assert root in sys.stdlib_module_names or root == "__future__", (
            f"Disallowed non-stdlib import in bridges/engine.py: {mod!r}"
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
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games._solvers', 'puregamebench.games.bridges'):",
                    "    m = types.ModuleType(pkg); m.__path__ = [str(root_src / pkg.replace('.', '/'))]; sys.modules[pkg] = m",
                    "uf_spec = importlib.util.spec_from_file_location('puregamebench.games._solvers.union_find', str(root_src / 'puregamebench/games/_solvers/union_find.py'))",
                    "uf_mod = importlib.util.module_from_spec(uf_spec); sys.modules[uf_spec.name] = uf_mod; uf_spec.loader.exec_module(uf_mod)",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.bridges.engine', {str(engine_path)!r})",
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
# 2. Core Bridges Rules: Alignment, Intermediate Island, Crossing & Canonicalization
# ---------------------------------------------------------------------------


def test_bridges_rejects_diagonal_intermediate_oob_non_island_and_crossing() -> None:
    plugin = BridgesPlugin()
    # 5x5 layout:
    # (0, 0):1  (0, 2):2  (0, 4):1
    # (1, 0):1  ... Wait: (0,0) and (1,0) would be orthogonally adjacent!
    # Valid spaced islands (distance >= 2):
    # (0, 1):1   (2, 0):1   (2, 2):1   (2, 4):1   (4, 1):1   (4, 3):1
    islands = [
        [0, 1, 1],
        [2, 0, 1],
        [2, 2, 1],
        [2, 4, 1],
        [4, 1, 1],
        [4, 3, 1],
    ]
    puzzle = _make_custom_puzzle(
        5,
        5,
        islands,
        [[0, 1, 4, 1, 1]],
    )
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=50, remaining_calls=50, max_batch_size=40)
    before = copy.deepcopy(inst.snapshot(reveal_secret=False))

    # Diagonal rejected atomically
    out_diag = inst.apply_tool_call(
        "set_bridge",
        {"bridges": [{"r1": 0, "c1": 1, "r2": 2, "c2": 0, "count": 1}]},
        budget,
    )
    assert out_diag.valid is False
    assert out_diag.steps_delta == 0
    assert inst.snapshot(reveal_secret=False) == before

    # Spanning across intermediate island (2, 2) on (2, 0)-(2, 4) rejected atomically
    out_inter = inst.apply_tool_call(
        "set_bridge",
        {"bridges": [{"r1": 2, "c1": 0, "r2": 2, "c2": 4, "count": 1}]},
        budget,
    )
    assert out_inter.valid is False
    assert out_inter.steps_delta == 0
    assert inst.snapshot(reveal_secret=False) == before

    # Non-island endpoint, self-loop, out-of-bounds, bool, bad count, extra key
    invalid_batches = [
        [{"r1": 0, "c1": 1, "r2": 0, "c2": 3, "count": 1}],
        [{"r1": 0, "c1": 1, "r2": 0, "c2": 1, "count": 1}],
        [{"r1": 0, "c1": 1, "r2": 5, "c2": 1, "count": 1}],
        [{"r1": True, "c1": 1, "r2": 4, "c2": 1, "count": 1}],
        [{"r1": 0, "c1": 1, "r2": 4, "c2": 1, "count": 3}],
        [{"r1": 0, "c1": 1, "r2": 4, "c2": 1, "count": 1, "extra": 0}],
        [],
    ]
    for bad in invalid_batches:
        out = inst.apply_tool_call("set_bridge", {"bridges": bad}, budget)
        assert out.valid is False
        assert out.steps_delta == 0
        assert inst.snapshot(reveal_secret=False) == before

    # Place horizontal bridge (2, 0)-(2, 2) count=1
    out_h = inst.apply_tool_call(
        "set_bridge",
        {"bridges": [{"r1": 2, "c1": 2, "r2": 2, "c2": 0, "count": 1}]},
        budget,
    )
    assert out_h.valid is True
    assert out_h.steps_delta == 1
    # Canonicalized endpoint order (2, 0) -> (2, 2)
    assert inst.snapshot(reveal_secret=False)["state"]["bridges"] == [
        {"r1": 2, "c1": 0, "r2": 2, "c2": 2, "count": 1}
    ]

    # Perpendicular vertical bridge (0, 1)-(4, 1) crosses (2, 1) -> MUST BE REJECTED!
    for cnt in (1, 2):
        out_cross = inst.apply_tool_call(
            "set_bridge",
            {"bridges": [{"r1": 0, "c1": 1, "r2": 4, "c2": 1, "count": cnt}]},
            budget,
        )
        assert out_cross.valid is False
        assert out_cross.steps_delta == 0
        assert len(inst.snapshot(reveal_secret=False)["state"]["bridges"]) == 1

    # Batch: remove horizontal bridge (count=0) THEN place vertical bridge -> MUST SUCCEED!
    out_swap = inst.apply_tool_call(
        "set_bridge",
        {
            "bridges": [
                {"r1": 2, "c1": 0, "r2": 2, "c2": 2, "count": 0},
                {"r1": 4, "c1": 1, "r2": 0, "c2": 1, "count": 1},
            ]
        },
        budget,
    )
    assert out_swap.valid is True
    assert out_swap.steps_delta == 2
    assert len(out_swap.frames) == 2
    assert inst.snapshot(reveal_secret=False)["state"]["bridges"] == [
        {"r1": 0, "c1": 1, "r2": 4, "c2": 1, "count": 1}
    ]

    # Mid-batch crossing violation stops immediately AFTER applying earlier valid updates
    out_mid = inst.apply_tool_call(
        "set_bridge",
        {
            "bridges": [
                {"r1": 2, "c1": 2, "r2": 2, "c2": 4, "count": 1},  # valid
                {"r1": 2, "c1": 0, "r2": 2, "c2": 2, "count": 1},  # crosses (0,1)-(4,1)!
                {"r1": 4, "c1": 1, "r2": 4, "c2": 3, "count": 1},  # must NOT run
            ]
        },
        budget,
    )
    assert out_mid.valid is False
    assert out_mid.steps_delta == 1
    assert len(out_mid.frames) == 1
    assert inst.snapshot(reveal_secret=False)["state"]["bridges"] == [
        {"r1": 0, "c1": 1, "r2": 4, "c2": 1, "count": 1},
        {"r1": 2, "c1": 2, "r2": 2, "c2": 4, "count": 1},
    ]


# ---------------------------------------------------------------------------
# 3. Review Focus #2: Degree-Matched Disconnected Components MUST NOT Solve
# ---------------------------------------------------------------------------


def test_all_degrees_matched_but_two_disconnected_components_is_not_solved() -> None:
    plugin = BridgesPlugin()
    # 5x5 rectangle of 4 islands, each target deg=2:
    # (0, 0):2  ---  (0, 2):2
    # (2, 0):2  ---  (2, 2):2
    islands = [[0, 0, 2], [0, 2, 2], [2, 0, 2], [2, 2, 2]]
    witness_bridges = [
        [0, 0, 0, 2, 1],
        [0, 0, 2, 0, 1],
        [0, 2, 2, 2, 1],
        [2, 0, 2, 2, 1],
    ]
    puzzle = _make_custom_puzzle(5, 5, islands, witness_bridges)
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=40, remaining_calls=40, max_batch_size=40)

    # Put 2 parallel horizontal double-bridges: EVERY island has current==target==2,
    # YET there are 2 disconnected components! MUST NOT solve!
    out_disconn = inst.apply_tool_call(
        "set_bridge",
        {
            "bridges": [
                {"r1": 0, "c1": 0, "r2": 0, "c2": 2, "count": 2},
                {"r1": 2, "c1": 0, "r2": 2, "c2": 2, "count": 2},
            ]
        },
        budget,
    )
    assert out_disconn.valid is True
    assert out_disconn.terminal is None
    snap = inst.snapshot(reveal_secret=False)
    assert snap["meta"]["satisfied"] == 4
    assert snap["meta"]["total_islands"] == 4
    assert snap["meta"]["components"] == 2
    assert snap["meta"]["solved"] is False
    assert all(isl["current"] == isl["target"] for isl in snap["state"]["islands"])

    # Now rewire into a single connected 4-cycle -> SOLVED!
    out_conn = inst.apply_tool_call(
        "set_bridge",
        {
            "bridges": [
                {"r1": 0, "c1": 0, "r2": 0, "c2": 2, "count": 1},
                {"r1": 2, "c1": 0, "r2": 2, "c2": 2, "count": 1},
                {"r1": 0, "c1": 0, "r2": 2, "c2": 0, "count": 1},
                {"r1": 0, "c1": 2, "r2": 2, "c2": 2, "count": 1},
            ]
        },
        budget,
    )
    assert out_conn.valid is True
    assert out_conn.terminal == TerminalReason.SOLVED
    snap_solved = inst.snapshot(reveal_secret=False)
    assert snap_solved["meta"]["components"] == 1
    assert snap_solved["meta"]["solved"] is True


# ---------------------------------------------------------------------------
# 4. Unique Solver & verify_puzzle Rejection (2-Solution & Disconnected Boards)
# ---------------------------------------------------------------------------


def test_solver_detects_zero_unique_and_multiple_solutions() -> None:
    # 1) Unique solution: 4-island rectangle with deg=2 each (only 1-1-1-1 cycle is connected!)
    res_unique = count_solutions(
        5, 5, [[0, 0, 2], [0, 2, 2], [2, 0, 2], [2, 2, 2]], limit=2
    )
    assert res_unique.count == 1
    assert len(res_unique.solutions) == 1

    # 2) Two-solution board: 4-island square with deg=3 each!
    # Solution A: top=2, bottom=2, left=1, right=1
    # Solution B: top=1, bottom=1, left=2, right=2
    res_two = count_solutions(
        5, 5, [[0, 0, 3], [0, 2, 3], [2, 0, 3], [2, 2, 3]], limit=2
    )
    assert res_two.count == 2
    assert len(res_two.solutions) == 2
    assert res_two.solutions[0] != res_two.solutions[1]

    # 3) Disconnected-only degree-matchable islands -> 0 connected solutions!
    # (0,0)=2, (0,2)=2 and (2,1)=2, (2,3)=2 have NO vertical candidate edges between them.
    res_disconn = count_solutions(
        5, 5, [[0, 0, 2], [0, 2, 2], [2, 1, 2], [2, 3, 2]], limit=2
    )
    assert res_disconn.count == 0
    assert res_disconn.solutions == []


def test_solver_matches_exhaustive_brute_force_on_small_boards() -> None:
    from itertools import product

    from puregamebench.games._solvers.union_find import UnionFind
    from puregamebench.games.bridges import build_candidate_graph

    rng = random.Random(999)
    checked = 0
    while checked < 20:
        coords: list[tuple[int, int]] = []
        for _ in range(40):
            r, c = rng.randrange(5), rng.randrange(5)
            if all(abs(r - ir) + abs(c - ic) >= 2 for ir, ic in coords):
                coords.append((r, c))
            if len(coords) >= 6:
                break
        if len(coords) < 4:
            continue
        coords.sort()
        dummy = [(r, c, 1) for r, c in coords]
        graph = build_candidate_graph(dummy)
        m = len(graph.edges)
        if m == 0 or m > 9:
            continue

        # Pick a random valid connected non-crossing assignment to get realistic degrees
        chosen = [0] * m
        mask = 0
        for e in graph.edges:
            if not (mask & graph.cross_mask[e.index]):
                val = rng.choice((0, 1, 2))
                chosen[e.index] = val
                if val >= 1:
                    mask |= 1 << e.index
        degs = [0] * len(coords)
        for e in graph.edges:
            degs[e.u] += chosen[e.index]
            degs[e.v] += chosen[e.index]
        if any(d == 0 for d in degs):
            continue

        islands = [[r, c, degs[i]] for i, (r, c) in enumerate(coords)]
        brute: list[list[tuple[int, int, int, int, int]]] = []
        for assign in product((0, 1, 2), repeat=m):
            bmask = 0
            crossed = False
            b_degs = [0] * len(coords)
            uf = UnionFind(len(coords))
            for idx, val in enumerate(assign):
                if val >= 1:
                    if bmask & graph.cross_mask[idx]:
                        crossed = True
                        break
                    bmask |= 1 << idx
                    e = graph.edges[idx]
                    b_degs[e.u] += val
                    b_degs[e.v] += val
                    uf.union(e.u, e.v)
            if crossed or b_degs != degs or uf.component_count() != 1:
                continue
            sol = sorted(
                (e.r1, e.c1, e.r2, e.c2, assign[e.index])
                for e in graph.edges
                if assign[e.index] > 0
            )
            brute.append(sol)

        solver_res = count_solutions(5, 5, islands, limit=100)
        assert sorted(solver_res.solutions) == sorted(brute)
        assert solver_res.count == len(brute)
        checked += 1


def test_verify_puzzle_rejects_two_solution_board_and_tampering() -> None:
    plugin = BridgesPlugin()

    # Construct a 7x7, 8-island (valid easy tier size) board with 2 distinct connected solutions:
    # Ambiguous 4-square at (0,0)=3, (0,2)=3, (2,0)=3, (2,2)=3
    # plus a forced chain anchored at (4,4):
    # Wait: (0,0)=3,(0,2)=3,(2,0)=3,(2,2)=3 is isolated unless attached to the rest!
    # Attach (2,2) -> (2,4)=3 -> (4,4)=2 -> (4,6)=2 -> (6,6)=1? Wait:
    # Let's attach a tree tail from (2,2) -> (2,5):
    # Islands (8 total):
    # (0,0):3, (0,2):3, (2,0):3, (2,2):4, (2,5):3, (4,5):2, (4,2):2? Wait (4,2) would align with (2,2)!
    # Keep tail away from cols 0,2: (2,5):3 -> (0,5):1 and (2,5) -> (4,5):2 -> (4,3):1?
    # Let's check:
    # (0,0):3, (0,2):3, (2,0):3, (2,2):4
    # (2,5):3, (0,5):1, (4,5):2, (6,5):1
    # Check spacing: all distance >= 2.
    # Tail forced: (0,5):1-(2,5):1 (Wait (0,5) can align with (0,2)! Give (0,5) deg=1, wait (0,2)-(0,5) could take 1!).
    # Put tail on row 2 col 5, row 4 col 5, row 4 col 3, row 6 col 3:
    # Wait: (0,0):3, (0,2):3, (2,0):3, (2,2):4, (2,5):3, (4,5):2, (4,3):2, (6,3):1 -> wait deg sums: 3+3+3+4+3+2+2+1 = 21 (odd!).
    # Adjust (2,5):4 -> (4,5):2, (2,6)? No, just (2,5):2 -> (4,5):2 -> (4,3):2 -> (6,3):1 -> wait (2,2)-(2,5)=1, (2,5)-(4,5)=1, (4,5)-(4,3)=1, (4,3)-(6,3)=1 -> degs: (2,5):2, (4,5):2, (4,3):2, (6,3):1 => 3+3+3+4+2+2+2+1 = 20!
    # Check candidate edges: (0,5) doesn't exist. (4,3) aligns with NO island in col 3 or row 4 except (4,5).
    # (6,3) aligns with (4,3) only. (4,5) aligns with (2,5) and (4,3). (2,5) aligns with (2,2) and (4,5).
    # Wait: (2,2) has bridge to (2,5) = 1 (forced because tail has 7 total degree -> wait: (6,3)=1 -> (4,3)-(6,3)=1 -> (4,3)-(4,5)=1 -> (4,5)-(2,5)=1 -> (2,5)-(2,2)=1!).
    # So (2,2) uses 1 bridge to (2,5), leaving 3 bridges inside the 4-square {(0,0),(0,2),(2,0),(2,2)} which has TWO valid assignments!
    two_sol_islands = [
        [0, 0, 3],
        [0, 2, 3],
        [2, 0, 3],
        [2, 2, 4],
        [2, 5, 2],
        [4, 3, 2],
        [4, 5, 2],
        [6, 3, 1],
    ]
    two_sol_check = count_solutions(7, 7, two_sol_islands, limit=2)
    assert two_sol_check.count == 2
    two_sol_puzzle = _make_custom_puzzle(
        7,
        7,
        two_sol_islands,
        [list(b) for b in two_sol_check.solutions[0]],
        tier="easy",
        primary=1080 + two_sol_check.backtracks,
        backtracks=two_sol_check.backtracks,
    )
    vr_two = plugin.verify_puzzle(two_sol_puzzle)
    assert vr_two.ok is False
    assert vr_two.unique is False

    # Valid generated puzzle passes verify_puzzle
    good = plugin.generate_puzzle("easy", random.Random(42), 1)
    assert plugin.verify_puzzle(good).ok is True
    assert plugin.verify_puzzle(good).unique is True

    # Tampered hash
    bad_hash = copy.deepcopy(good)
    bad_hash.puzzle_hash = "0" * 64
    assert not plugin.verify_puzzle(bad_hash).ok

    # Adjacent islands (distance == 1) rejected
    adj_islands = [[0, 0, 1], [0, 1, 1]] + [[2 + i // 2 * 2, (i % 2) * 2, 1] for i in range(6)]
    adj_puzzle = _make_custom_puzzle(7, 7, adj_islands, [], tier="easy")
    assert not plugin.verify_puzzle(adj_puzzle).ok

    # Out-of-bounds island rejected by validate_islands
    try:
        validate_islands(7, 7, [[0, 7, 1], [0, 0, 1]])
        raise AssertionError("Expected ValueError for OOB island")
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
    plugin = BridgesPlugin()
    islands = [[0, 0, 2], [0, 2, 2], [2, 0, 2], [2, 2, 2]]
    witness = [
        [0, 0, 0, 2, 1],
        [0, 0, 2, 0, 1],
        [0, 2, 2, 2, 1],
        [2, 0, 2, 2, 1],
    ]
    puzzle = _make_custom_puzzle(5, 5, islands, witness)

    # tools() returns fresh deepcopy each call
    inst_t = plugin.create_instance(puzzle)
    t1 = inst_t.tools()
    assert [t["name"] for t in t1] == ["set_bridge"]
    t1[0]["name"] = "MUTATED"
    assert inst_t.tools()[0]["name"] == "set_bridge"

    # Capping: remaining_steps=2 on 4-bridge batch applies only first 2
    inst_cap = plugin.create_instance(puzzle)
    out_cap = inst_cap.apply_tool_call(
        "set_bridge",
        {
            "bridges": [
                {"r1": 0, "c1": 0, "r2": 0, "c2": 2, "count": 1},
                {"r1": 0, "c1": 0, "r2": 2, "c2": 0, "count": 1},
                {"r1": 0, "c1": 2, "r2": 2, "c2": 2, "count": 1},
                {"r1": 2, "c1": 0, "r2": 2, "c2": 2, "count": 1},
            ]
        },
        StepBudget(remaining_steps=2, remaining_calls=10, max_batch_size=40),
    )
    assert out_cap.valid is True
    assert out_cap.steps_delta == 2
    assert out_cap.terminal is None
    assert len(inst_cap.snapshot(reveal_secret=False)["state"]["bridges"]) == 2

    # Exact last allowed step solves AND stops immediately before trailing batch items!
    out_last = inst_cap.apply_tool_call(
        "set_bridge",
        {
            "bridges": [
                {"r1": 0, "c1": 2, "r2": 2, "c2": 2, "count": 1},
                {"r1": 2, "c1": 0, "r2": 2, "c2": 2, "count": 1},
                # trailing no-op/extra bridge that must NOT run after SOLVED
                {"r1": 0, "c1": 0, "r2": 0, "c2": 2, "count": 0},
            ]
        },
        StepBudget(remaining_steps=2, remaining_calls=1, max_batch_size=40),
    )
    assert out_last.valid is True
    assert out_last.steps_delta == 2
    assert out_last.terminal == TerminalReason.SOLVED
    assert len(out_last.frames) == 2
    assert inst_cap.snapshot(reveal_secret=False)["meta"]["solved"] is True

    # Calling after already solved is rejected cleanly
    out_after = inst_cap.apply_tool_call(
        "set_bridge",
        {"bridges": [{"r1": 0, "c1": 0, "r2": 0, "c2": 2, "count": 0}]},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=40),
    )
    assert out_after.valid is False
    assert out_after.steps_delta == 0


# ---------------------------------------------------------------------------
# 6. Renderers (ASCII, Rich, Snapshot Schema) & Runner Persistence
# ---------------------------------------------------------------------------


def test_render_ascii_rich_and_snapshot_schema() -> None:
    islands = [[0, 0, 2], [0, 2, 2], [2, 0, 2], [2, 2, 2]]
    game = BridgesGame(5, 5, islands)
    game.set_bridge(0, 0, 0, 2, 1)
    game.set_bridge(0, 0, 2, 0, 2)  # over-degree at (0, 0): current=3 > target=2

    ascii_str = render_bridges_ascii(game)
    assert "2" in ascii_str
    assert "---" in ascii_str
    assert "H" in ascii_str or "#" in ascii_str

    game.set_bridge(0, 2, 2, 2, 2)  # double horizontal check too
    game.set_bridge(2, 0, 2, 2, 0)
    game.set_bridge(0, 2, 2, 2, 0)
    game.set_bridge(0, 0, 0, 2, 2)
    assert "===" in render_bridges_ascii(game)

    rich_text = bridges_to_rich(game)
    rich_out = _render_rich_str(rich_text)
    assert rich_out.strip()
    # Check styled spans include green (satisfied (0,2)) and red (over-degree (0,0))
    span_styles = " ".join(str(sp.style) for sp in rich_text.spans)
    assert "green" in span_styles
    assert "red" in span_styles

    snap = build_bridges_snapshot(game, total_steps=5)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "bridges"
    assert snap["state"]["rows"] == 5
    assert snap["state"]["cols"] == 5
    assert len(snap["state"]["islands"]) == 4
    assert snap["state"]["islands"][0] == {
        "id": 0,
        "r": 0,
        "c": 0,
        "target": 2,
        "current": 4,
        "component": 0,
    }
    assert snap["meta"] == {
        "satisfied": 2,  # (0,2) and (2,0) each have current=2
        "total_islands": 4,
        "components": 2,  # {(0,0),(0,2),(2,0)} and {(2,2)}
        "total_steps": 5,
        "solved": False,
    }
    assert snap["anim_hint"] == {"type": "idle"}

    # has_hidden_state=False contract
    plugin = BridgesPlugin()
    puzzle = _make_custom_puzzle(5, 5, islands, [[0, 0, 0, 2, 1], [0, 0, 2, 0, 1], [0, 2, 2, 2, 1], [2, 0, 2, 2, 1]])
    inst = plugin.create_instance(puzzle)
    assert inst.public_secret_truth() is None
    assert inst.snapshot(reveal_secret=False) == inst.snapshot(reveal_secret=True)


def test_bridges_runner_persistence_and_replay(tmp_path: Path) -> None:
    plugin = BridgesPlugin()
    islands = [[0, 0, 2], [0, 2, 2], [2, 0, 2], [2, 2, 2]]
    witness = [
        [0, 0, 0, 2, 1],
        [0, 0, 2, 0, 1],
        [0, 2, 2, 2, 1],
        [2, 0, 2, 2, 1],
    ]
    puzzle = _make_custom_puzzle(5, 5, islands, witness)
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=20,
        max_batch_size=40,
        max_chances=1,
    )
    data_dir = tmp_path / "data"

    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch(
            "b1", suite_type="custom", suite_id="s1", games=["bridges"], models=["mock-bridges"]
        )
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="bridges",
            model="mock-bridges",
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
                            name="set_bridge",
                            input={
                                "bridges": [
                                    {"r1": b[0], "c1": b[1], "r2": b[2], "c2": b[3], "count": b[4]}
                                    for b in witness
                                ]
                            },
                        )
                    ],
                    stop_reason="tool_use",
                    text="Connecting all four islands.",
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
        assert replay["final_snapshot"]["meta"]["components"] == 1
        assert len(replay["turns"][0]["frames"]) == 4


# ---------------------------------------------------------------------------
# 7. 3-Tier Generator Timing, Deadline & 27-Puzzle Suite Verification
# ---------------------------------------------------------------------------


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = BridgesPlugin()
    expired = time.monotonic() - 1.0
    try:
        plugin.generate_puzzle("easy", random.Random(1), 1, deadline_mono=expired)
        raise AssertionError("Expected TimeoutError on expired deadline_mono")
    except TimeoutError:
        pass


def test_generate_15_bridges_suite_under_budget(tmp_path: Path) -> None:
    reg = GameRegistry().discover_builtins()
    assert "bridges" in reg

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        reg,
        custom_dir,
        suite_type="custom",
        games=["bridges"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"15 bridges puzzles took {elapsed:.2f}s (expected < 3.0s)"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["bridges"], verify_hash=True)
    puzzles = loaded.puzzles_by_game["bridges"]
    assert len(puzzles) == 15

    errors = verify_suite(reg, loaded, require_official_counts=True)
    assert not errors, f"verify_suite failed: {errors}"

    seen_hashes: set[str] = set()
    by_tier: dict[Tier, list[PuzzleSpec]] = {"easy": [], "medium": [], "hard": []}
    plugin = BridgesPlugin()
    for p in puzzles:
        assert p.puzzle_hash not in seen_hashes
        seen_hashes.add(p.puzzle_hash)
        by_tier[p.tier].append(p)
        exp_rows, exp_cols, min_isl, max_isl = BRIDGES_TIER_SPECS[p.tier]
        assert p.payload["rows"] == exp_rows
        assert p.payload["cols"] == exp_cols
        islands = p.payload["islands"]
        assert min_isl <= len(islands) <= max_isl
        # No orthogonally adjacent islands
        for i, (r1, c1, _) in enumerate(islands):
            for r2, c2, _ in islands[i + 1 :]:
                assert abs(r1 - r2) + abs(c1 - c2) >= 2
        assert verify_witness_budget(plugin, p) == []
        sol_res = count_solutions(exp_rows, exp_cols, islands, limit=2)
        assert sol_res.count == 1
        assert p.difficulty_metrics["primary"] == compute_bridges_primary(
            p.tier, len(islands), sol_res.backtracks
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
