"""Unit, contract, topology, unique-solver, brute-force, and suite tests for loopy."""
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
from puregamebench.games._solvers.union_find import UnionFind
from puregamebench.games.loopy import (
    LoopyGame,
    LoopyPlugin,
    count_solutions,
    validate_clues,
)
from puregamebench.games.loopy.generator import (
    LOOPY_TIER_SPECS,
    compute_loopy_primary,
)
from puregamebench.games.loopy.render import (
    build_loopy_snapshot,
    loopy_to_rich,
    render_loopy_ascii,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import read_replay
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _make_custom_puzzle(
    clues: list[list[int | None]],
    loop_edges: list[tuple[str, int, int]],
    *,
    tier: Tier = "easy",
    primary: int = 1050,
    backtracks: int = 0,
    puzzle_id: str | None = None,
) -> PuzzleSpec:
    plugin = LoopyPlugin()
    rows = len(clues)
    cols = len(clues[0])
    payload = {
        "rows": rows,
        "cols": cols,
        "clues": clues,
    }
    edge_dicts = [
        {"type": etype, "r": r, "c": c, "state": "on"}
        for etype, r, c in loop_edges
    ]
    tool_calls: list[dict[str, Any]] = []
    batch_size = plugin.meta.default_limits[tier].max_batch_size
    for start in range(0, len(edge_dicts), batch_size):
        tool_calls.append(
            {
                "name": "set_edges",
                "arguments": {"edges": edge_dicts[start : start + batch_size]},
            }
        )
    if not tool_calls:
        tool_calls = [{"name": "set_edges", "arguments": {"edges": []}}]
    return PuzzleSpec(
        id=puzzle_id or f"loopy-{tier}-99",
        game_id="loopy",
        tier=tier,
        seed=1,
        payload=payload,
        witness={
            "loop_edges": [[etype, r, c] for etype, r, c in loop_edges],
            "tool_calls": tool_calls,
        },
        puzzle_hash=compute_puzzle_hash("loopy", payload, plugin.meta.rules_version),
        difficulty_metrics={
            "primary": primary,
            "rows": rows,
            "cols": cols,
            "empty_clues": sum(1 for row in clues for v in row if v is None),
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
            llm_model="mock-loopy",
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


def test_loopy_contract_passes() -> None:
    assert_plugin_contract(LoopyPlugin(), timeout_per_puzzle=15.0)


def test_loopy_engine_uses_only_stdlib_and_union_find() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "loopy"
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
            f"Disallowed non-stdlib import in loopy/engine.py: {mod!r}"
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
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games._solvers', 'puregamebench.games.loopy'):",
                    "    m = types.ModuleType(pkg); m.__path__ = [str(root_src / pkg.replace('.', '/'))]; sys.modules[pkg] = m",
                    "uf_spec = importlib.util.spec_from_file_location('puregamebench.games._solvers.union_find', str(root_src / 'puregamebench/games/_solvers/union_find.py'))",
                    "uf_mod = importlib.util.module_from_spec(uf_spec); sys.modules[uf_spec.name] = uf_mod; uf_spec.loader.exec_module(uf_mod)",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.loopy.engine', {str(engine_path)!r})",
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
# 2. Coordinate Bounds, Atomic Upfront Validation, and Edge State Transitions
# ---------------------------------------------------------------------------


def test_loopy_edge_bounds_atomic_validation_and_states() -> None:
    plugin = LoopyPlugin()
    clues: list[list[int | None]] = [
        [3, 2, 0, None, None],
        [None, None, None, None, None],
        [None, None, None, None, None],
        [None, None, None, None, None],
        [None, None, None, None, None],
    ]
    puzzle = _make_custom_puzzle(
        clues,
        [("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("v", 0, 1)],
    )
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=50, remaining_calls=50, max_batch_size=60)
    before = copy.deepcopy(inst.snapshot(reveal_secret=False))

    invalid_batches: list[Any] = [
        [],
        [{"type": "h", "r": 5, "c": 5, "state": "on"}],  # h c=5 OOB (valid 0..4)
        [{"type": "h", "r": 6, "c": 0, "state": "on"}],  # h r=6 OOB (valid 0..5)
        [{"type": "v", "r": 5, "c": 0, "state": "on"}],  # v r=5 OOB (valid 0..4)
        [{"type": "v", "r": 0, "c": 6, "state": "on"}],  # v c=6 OOB (valid 0..5)
        [{"type": "h", "r": -1, "c": 0, "state": "on"}],
        [{"type": "h", "r": True, "c": 0, "state": "on"}],
        [{"type": "h", "r": 0, "c": False, "state": "on"}],
        [{"type": "d", "r": 0, "c": 0, "state": "on"}],
        [{"type": "h", "r": 0, "c": 0, "state": "invalid"}],
        [{"type": "h", "r": 0, "c": 0, "state": "on", "extra": 1}],
        [{"type": "h", "r": 0, "c": 0}],
        # Atomic: 1st valid + 2nd invalid must reject WHOLE batch with 0 mutations!
        [
            {"type": "h", "r": 0, "c": 0, "state": "on"},
            {"type": "v", "r": 5, "c": 0, "state": "on"},
        ],
    ]
    for bad in invalid_batches:
        out = inst.apply_tool_call("set_edges", {"edges": bad}, budget)
        assert out.valid is False
        assert out.steps_delta == 0
        assert out.terminal is None
        assert inst.snapshot(reveal_secret=False) == before

    # Valid boundary edges: h(5, 4) and v(4, 5)
    out_ok = inst.apply_tool_call(
        "set_edges",
        {
            "edges": [
                {"type": "h", "r": 5, "c": 4, "state": "on"},
                {"type": "v", "r": 4, "c": 5, "state": "off"},
                {"type": "h", "r": 5, "c": 4, "state": "clear"},
            ]
        },
        budget,
    )
    assert out_ok.valid is True
    assert out_ok.steps_delta == 3
    snap = inst.snapshot(reveal_secret=False)
    assert snap["state"]["h_edges"][5][4] == "clear"
    assert snap["state"]["v_edges"][4][5] == "off"
    assert snap["meta"]["on_count"] == 0


# ---------------------------------------------------------------------------
# 3. Review Focus #3: Disjoint Loops, Degree=3/4/1, Empty Loop MUST NOT Solve
# ---------------------------------------------------------------------------


def test_disjoint_loops_and_degree3_or_4_satisfying_all_clues_do_not_solve() -> None:
    plugin = LoopyPlugin()

    # Case A: Two disjoint closed loops satisfying EVERY clue on a 4x4 grid!
    # Loop 1: rectangle around (0,0)-(0,1)
    # Loop 2: rectangle around (3,0)-(3,1)
    clues_two_loops: list[list[int | None]] = [
        [3, 3, 1, 0],
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [3, 3, 1, 0],
    ]
    two_loop_edges = [
        # Loop 1
        ("h", 0, 0), ("h", 0, 1), ("v", 0, 2), ("h", 1, 1), ("h", 1, 0), ("v", 0, 0),
        # Loop 2
        ("h", 3, 0), ("h", 3, 1), ("v", 3, 2), ("h", 4, 1), ("h", 4, 0), ("v", 3, 0),
    ]
    game_two = LoopyGame(4, 4, clues_two_loops)
    for etype, r, c in two_loop_edges:
        game_two.set_edge(etype, r, c, "on")
    assert game_two.clued_satisfied_count() == game_two.clued_total_count() == 16
    assert game_two.is_solved() is False

    # Same via GameInstance tool call
    p_two = _make_custom_puzzle(clues_two_loops, two_loop_edges)
    inst_two = plugin.create_instance(p_two)
    out_two = inst_two.apply_tool_call(
        "set_edges",
        {"edges": [{"type": et, "r": r, "c": c, "state": "on"} for et, r, c in two_loop_edges]},
        StepBudget(remaining_steps=50, remaining_calls=50, max_batch_size=60),
    )
    assert out_two.valid is True
    assert out_two.terminal is None
    snap_two = inst_two.snapshot(reveal_secret=False)
    assert snap_two["meta"]["clued_satisfied"] == snap_two["meta"]["clued_total"]
    assert snap_two["meta"]["solved"] is False

    # Case B: Single connected graph satisfying ALL clues on 3x3, BUT vertices (0,1) and (2,1) have degree == 3!
    clues_deg3: list[list[int | None]] = [
        [3, 3, 1],
        [3, 3, 1],
        [1, 1, 0],
    ]
    game_deg3 = LoopyGame(3, 3, clues_deg3)
    deg3_edges = [
        ("h", 0, 0), ("h", 0, 1),
        ("v", 0, 0), ("v", 0, 1), ("v", 0, 2),
        ("v", 1, 0), ("v", 1, 1), ("v", 1, 2),
        ("h", 2, 0), ("h", 2, 1),
    ]
    for etype, r, c in deg3_edges:
        game_deg3.set_edge(etype, r, c, "on")
    assert game_deg3.clued_satisfied_count() == game_deg3.clued_total_count() == 9
    assert game_deg3.is_solved() is False
    snap_deg3 = build_loopy_snapshot(game_deg3, total_steps=10)
    assert [0, 1] in snap_deg3["state"]["invalid_vertices"]
    assert [2, 1] in snap_deg3["state"]["invalid_vertices"]

    # Case C: Degree-4 pinch vertex at (1, 1) satisfying ALL clues on 3x3
    clues_deg4: list[list[int | None]] = [
        [None, 2, 0],
        [2, None, None],
        [0, None, None],
    ]
    game_deg4 = LoopyGame(3, 3, clues_deg4)
    deg4_edges = [
        ("h", 0, 0), ("h", 1, 0), ("v", 0, 0), ("v", 0, 1),
        ("h", 1, 1), ("h", 2, 1), ("v", 1, 1), ("v", 1, 2),
    ]
    for etype, r, c in deg4_edges:
        game_deg4.set_edge(etype, r, c, "on")
    assert game_deg4.clued_satisfied_count() == game_deg4.clued_total_count() == 4
    assert game_deg4.is_solved() is False
    assert [1, 1] in build_loopy_snapshot(game_deg4, total_steps=8)["state"]["invalid_vertices"]

    # Case D: Dead-end vertex (degree == 1) and empty board (0 on-edges even if all clues 0)
    game_empty = LoopyGame(3, 3, [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    assert game_empty.is_solved() is False
    game_open = LoopyGame(3, 3, [[1, None, None], [None, None, None], [None, None, None]])
    game_open.set_edge("h", 0, 0, "on")
    assert game_open.is_solved() is False


# ---------------------------------------------------------------------------
# 4. Solver Soundness vs Exhaustive 3x3 Ground Truth & Multi-Solution Rejection
# ---------------------------------------------------------------------------


def _brute_force_3x3_solutions(clues: list[list[int | None]]) -> set[frozenset[tuple[str, int, int]]]:
    """Enumerate ALL 2^9 GF(2) cycle-space subgraphs of 3x3, filtering to single simple loops."""
    rows, cols = 3, 3
    solutions: set[frozenset[tuple[str, int, int]]] = set()

    for mask in range(1, 1 << 9):
        active: list[tuple[str, int, int]] = []
        vdeg = [[0] * (cols + 1) for _ in range(rows + 1)]
        cell_on = [[0] * cols for _ in range(rows)]
        uf = UnionFind((rows + 1) * (cols + 1))

        def cell_in(r: int, c: int) -> int:
            if 0 <= r < rows and 0 <= c < cols:
                return (mask >> (r * cols + c)) & 1
            return 0

        for r in range(rows + 1):
            for c in range(cols):
                if cell_in(r - 1, c) ^ cell_in(r, c):
                    active.append(("h", r, c))
                    u = r * (cols + 1) + c
                    v = r * (cols + 1) + c + 1
                    vdeg[r][c] += 1
                    vdeg[r][c + 1] += 1
                    uf.union(u, v)
                    if r > 0:
                        cell_on[r - 1][c] += 1
                    if r < rows:
                        cell_on[r][c] += 1

        for r in range(rows):
            for c in range(cols + 1):
                if cell_in(r, c - 1) ^ cell_in(r, c):
                    active.append(("v", r, c))
                    u = r * (cols + 1) + c
                    v = (r + 1) * (cols + 1) + c
                    vdeg[r][c] += 1
                    vdeg[r + 1][c] += 1
                    uf.union(u, v)
                    if c > 0:
                        cell_on[r][c - 1] += 1
                    if c < cols:
                        cell_on[r][c] += 1

        if not active:
            continue

        # Must have all active vertex degrees == 2 (no deg 4) and 1 connected component
        active_verts = [
            r * (cols + 1) + c
            for r in range(rows + 1)
            for c in range(cols + 1)
            if vdeg[r][c] > 0
        ]
        if any(vdeg[r][c] not in (0, 2) for r in range(rows + 1) for c in range(cols + 1)):
            continue
        roots = {uf.find(v) for v in active_verts}
        if len(roots) != 1:
            continue

        # Must match all non-None clues
        clues_ok = True
        for r in range(rows):
            for c in range(cols):
                if clues[r][c] is not None and cell_on[r][c] != clues[r][c]:
                    clues_ok = False
                    break
            if not clues_ok:
                break
        if clues_ok:
            solutions.add(frozenset(active))

    return solutions


def test_solver_matches_exhaustive_brute_force_on_3x3() -> None:
    rng = random.Random(20260303)
    # Build library of valid 3x3 single loops first
    valid_loops = list(_brute_force_3x3_solutions([[None] * 3 for _ in range(3)]))
    assert len(valid_loops) > 20

    for trial in range(50):
        base_loop = rng.choice(valid_loops)
        # Compute full clues for base_loop, then drop a random subset of clues
        full_clues: list[list[int | None]] = [[0] * 3 for _ in range(3)]
        for r in range(3):
            for c in range(3):
                cnt = (
                    (("h", r, c) in base_loop)
                    + (("h", r + 1, c) in base_loop)
                    + (("v", r, c) in base_loop)
                    + (("v", r, c + 1) in base_loop)
                )
                full_clues[r][c] = None if cnt == 4 else cnt

        clues: list[list[int | None]] = [list(row) for row in full_clues]
        if trial < 40:
            drop_k = rng.randint(1, 7)
            for r, c in rng.sample([(r, c) for r in range(3) for c in range(3)], drop_k):
                clues[r][c] = None
        else:
            # Also test 10 arbitrary conflicting clue boards
            clues[rng.randrange(3)][rng.randrange(3)] = 3
            clues[rng.randrange(3)][rng.randrange(3)] = 0

        brute = _brute_force_3x3_solutions(clues)
        res = count_solutions(3, 3, clues, limit=100)
        solver_sets = {frozenset(sol.loop_edges) for sol in res.solutions}
        assert solver_sets == brute, f"Mismatch on trial {trial} with clues={clues}"
        assert res.count == len(brute)


def test_verify_puzzle_rejects_multi_solution_and_tampering() -> None:
    plugin = LoopyPlugin()
    good = plugin.generate_puzzle("easy", random.Random(42), 1)
    vr_good = plugin.verify_puzzle(good)
    assert vr_good.ok is True
    assert vr_good.unique is True

    # Delete clues from a valid 5x5 puzzle until count_solutions(..., limit=2).count >= 2
    rows = good.payload["rows"]
    cols = good.payload["cols"]
    multi_clues = [list(row) for row in good.payload["clues"]]
    for r in range(rows):
        for c in range(cols):
            if multi_clues[r][c] is not None:
                multi_clues[r][c] = None
                if count_solutions(rows, cols, multi_clues, limit=2).count >= 2:
                    break
        if count_solutions(rows, cols, multi_clues, limit=2).count >= 2:
            break
    sol_res = count_solutions(rows, cols, multi_clues, limit=2)
    assert sol_res.count == 2

    multi_puzzle = _make_custom_puzzle(
        multi_clues,
        list(sol_res.solutions[0].loop_edges),
        tier="easy",
        primary=compute_loopy_primary(
            "easy",
            sum(1 for row in multi_clues for v in row if v is None),
            sol_res.backtracks,
        ),
        backtracks=sol_res.backtracks,
    )
    vr_multi = plugin.verify_puzzle(multi_puzzle)
    assert vr_multi.ok is False
    assert vr_multi.unique is False

    # Tampered hash
    bad_hash = copy.deepcopy(good)
    bad_hash.puzzle_hash = "0" * 64
    assert not plugin.verify_puzzle(bad_hash).ok

    # Tampered primary metric
    bad_primary = copy.deepcopy(good)
    bad_primary.difficulty_metrics["primary"] = 9999
    assert not plugin.verify_puzzle(bad_primary).ok

    # Invalid clue values rejected by validate_clues
    for bad_clues in (
        [[4, 0], [0, 0]],
        [[-1, 0], [0, 0]],
        [[True, 0], [0, 0]],
        [[0, 0], [0]],
    ):
        try:
            validate_clues(2, 2, bad_clues)
            raise AssertionError(f"Expected ValueError for {bad_clues!r}")
        except ValueError:
            pass


# ---------------------------------------------------------------------------
# 5. StepBudget Capping, Solve on Exact Last Allowed Step, Tools Deepcopy
# ---------------------------------------------------------------------------


def test_step_budget_capping_and_solve_on_exact_last_allowed_step() -> None:
    plugin = LoopyPlugin()
    clues: list[list[int | None]] = [
        [3, 2, 0, None, None],
        [None, None, None, None, None],
        [None, None, None, None, None],
        [None, None, None, None, None],
        [None, None, None, None, None],
    ]
    # Note: simple 1x1 loop around (0,0) satisfies (0,0)=3? Wait: 1x1 loop gives 4 edges!
    # Use clue 3 around 1x2 rectangle (0,0)-(0,1): wait (0,1) would also have 3!
    # Give (0,0)=3, (0,1)=3, (0,2)=0, (1,0)=1, (1,1)=1!
    clues = [
        [3, 3, 1, 0, 0],
        [1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    loop = [("h", 0, 0), ("h", 0, 1), ("v", 0, 2), ("h", 1, 1), ("h", 1, 0), ("v", 0, 0)]
    puzzle = _make_custom_puzzle(clues, loop)

    inst_t = plugin.create_instance(puzzle)
    t1 = inst_t.tools()
    assert [t["name"] for t in t1] == ["set_edges"]
    t1[0]["name"] = "MUTATED"
    assert inst_t.tools()[0]["name"] == "set_edges"

    # Capping: remaining_steps=4 applies only first 4 of 6 edges
    inst_cap = plugin.create_instance(puzzle)
    out_cap = inst_cap.apply_tool_call(
        "set_edges",
        {"edges": [{"type": et, "r": r, "c": c, "state": "on"} for et, r, c in loop]},
        StepBudget(remaining_steps=4, remaining_calls=10, max_batch_size=60),
    )
    assert out_cap.valid is True
    assert out_cap.steps_delta == 4
    assert out_cap.terminal is None
    assert inst_cap.snapshot(reveal_secret=False)["meta"]["on_count"] == 4

    # Solve on EXACT last allowed step (remaining_steps=2), ignoring trailing item!
    out_last = inst_cap.apply_tool_call(
        "set_edges",
        {
            "edges": [
                {"type": loop[4][0], "r": loop[4][1], "c": loop[4][2], "state": "on"},
                {"type": loop[5][0], "r": loop[5][1], "c": loop[5][2], "state": "on"},
                {"type": "h", "r": 0, "c": 0, "state": "clear"},  # MUST NOT run!
            ]
        },
        StepBudget(remaining_steps=2, remaining_calls=1, max_batch_size=60),
    )
    assert out_last.valid is True
    assert out_last.steps_delta == 2
    assert out_last.terminal == TerminalReason.SOLVED
    assert len(out_last.frames) == 2
    assert inst_cap.snapshot(reveal_secret=False)["meta"]["solved"] is True
    assert inst_cap.snapshot(reveal_secret=False)["meta"]["on_count"] == 6

    # Calling after already solved is rejected cleanly
    out_after = inst_cap.apply_tool_call(
        "set_edges",
        {"edges": [{"type": "h", "r": 0, "c": 0, "state": "clear"}]},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=60),
    )
    assert out_after.valid is False
    assert out_after.steps_delta == 0


# ---------------------------------------------------------------------------
# 6. Renderers (ASCII, Rich, Snapshot Schema) & Runner Persistence
# ---------------------------------------------------------------------------


def test_render_ascii_rich_and_snapshot_schema() -> None:
    clues: list[list[int | None]] = [
        [3, None, 0],
        [2, 1, None],
        [None, 2, 3],
    ]
    game = LoopyGame(3, 3, clues)
    game.set_edge("h", 0, 0, "on")
    game.set_edge("h", 0, 1, "off")
    game.set_edge("v", 0, 0, "on")
    game.set_edge("v", 0, 1, "on")
    game.set_edge("v", 0, 2, "off")
    # Create degree-3 vertex at (0, 1) and over-satisfied clue at (0, 2)=0 by turning on h(0, 2)?
    game.set_edge("h", 0, 2, "on")

    ascii_str = render_loopy_ascii(game)
    assert "+" in ascii_str
    assert "---" in ascii_str
    assert " x " in ascii_str
    assert "|" in ascii_str
    assert "x" in ascii_str
    assert " 3 " in ascii_str

    rich_text = loopy_to_rich(game)
    rich_out = _render_rich_str(rich_text)
    assert rich_out.strip()
    span_styles = " ".join(str(sp.style) for sp in rich_text.spans)
    assert "cyan" in span_styles or "green" in span_styles
    assert "red" in span_styles

    snap = build_loopy_snapshot(game, total_steps=6)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "loopy"
    assert snap["state"]["rows"] == 3
    assert snap["state"]["cols"] == 3
    assert snap["state"]["clues"] == clues
    assert len(snap["state"]["h_edges"]) == 4
    assert all(len(row) == 3 for row in snap["state"]["h_edges"])
    assert len(snap["state"]["v_edges"]) == 3
    assert all(len(row) == 4 for row in snap["state"]["v_edges"])
    assert [0, 2] in snap["state"]["invalid_cells"]
    assert snap["meta"] == {
        "on_count": 4,
        "clued_satisfied": 1,
        "clued_total": 6,
        "total_steps": 6,
        "solved": False,
    }
    assert snap["anim_hint"] == {"type": "idle"}

    # has_hidden_state=False invariant
    plugin = LoopyPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(7), 1)
    inst = plugin.create_instance(puzzle)
    assert inst.public_secret_truth() is None
    assert inst.snapshot(reveal_secret=False) == inst.snapshot(reveal_secret=True)


def test_loopy_runner_persistence_and_replay(tmp_path: Path) -> None:
    plugin = LoopyPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(11), 1)
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=100,
        max_batch_size=60,
        max_chances=1,
    )
    data_dir = tmp_path / "data"

    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch(
            "b1", suite_type="custom", suite_id="s1", games=["loopy"], models=["mock-loopy"]
        )
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="loopy",
            model="mock-loopy",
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
                            id=f"c{idx}",
                            name=tc["name"],
                            input=tc["arguments"],
                        )
                        for idx, tc in enumerate(puzzle.witness["tool_calls"])
                    ],
                    stop_reason="tool_use",
                    text="Drawing the unique loop.",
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
        assert len(replay["turns"][0]["frames"]) == len(puzzle.witness["loop_edges"])


# ---------------------------------------------------------------------------
# 7. 3-Tier Generator Timing, Deadline & 27-Puzzle Suite Verification
# ---------------------------------------------------------------------------


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = LoopyPlugin()
    expired = time.monotonic() - 1.0
    try:
        plugin.generate_puzzle("easy", random.Random(1), 1, deadline_mono=expired)
        raise AssertionError("Expected TimeoutError on expired deadline_mono")
    except TimeoutError:
        pass


def test_generate_15_loopy_suite_under_budget(tmp_path: Path) -> None:
    reg = GameRegistry().discover_builtins()
    assert "loopy" in reg

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        reg,
        custom_dir,
        suite_type="custom",
        games=["loopy"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 8.0, f"15 loopy puzzles took {elapsed:.2f}s (expected < 8.0s)"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["loopy"], verify_hash=True)
    puzzles = loaded.puzzles_by_game["loopy"]
    assert len(puzzles) == 15

    errors = verify_suite(reg, loaded, require_official_counts=True)
    assert not errors, f"verify_suite failed: {errors}"

    seen_hashes: set[str] = set()
    by_tier: dict[Tier, list[PuzzleSpec]] = {"easy": [], "medium": [], "hard": []}
    plugin = LoopyPlugin()
    for p in puzzles:
        assert p.puzzle_hash not in seen_hashes
        seen_hashes.add(p.puzzle_hash)
        by_tier[p.tier].append(p)
        allowed_dims = LOOPY_TIER_SPECS[p.tier]
        rows, cols = p.payload["rows"], p.payload["cols"]
        assert (rows, cols) in allowed_dims
        clues = p.payload["clues"]
        assert len(clues) == rows and all(len(r) == cols for r in clues)
        assert verify_witness_budget(plugin, p) == []
        sol_res = count_solutions(rows, cols, clues, limit=2)
        assert sol_res.count == 1
        empty_clues = sum(1 for row in clues for v in row if v is None)
        assert p.difficulty_metrics["primary"] == compute_loopy_primary(
            p.tier, empty_clues, sol_res.backtracks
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
