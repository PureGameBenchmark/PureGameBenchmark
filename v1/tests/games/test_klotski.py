"""Unit, contract, boundary, solver, render, and performance tests for puregamebench.games.klotski."""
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
from puregamebench.games.klotski import (
    PLUGIN,
    KlotskiGame,
    KlotskiInstance,
    KlotskiPlugin,
    get_plugin,
)
from puregamebench.games.klotski.engine import shortest_steps_bfs
from puregamebench.games.klotski.generator import KLOTSKI_STEP_BANDS
from puregamebench.games.klotski.render import (
    build_klotski_snapshot,
    klotski_to_rich,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _build_synthetic_pieces(
    c_pos: tuple[int, int],
    empties: tuple[tuple[int, int], tuple[int, int]],
    extra_pieces: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build a valid 5x4 Klotski board (area=18, 2 empties) filling free cells with 1x1 soldiers."""
    pieces: list[dict[str, Any]] = [
        {"id": "C", "r": c_pos[0], "c": c_pos[1], "h": 2, "w": 2}
    ]
    used_ids: set[str] = {"C"}
    occupied: set[tuple[int, int]] = {
        (c_pos[0] + dr, c_pos[1] + dc) for dr in (0, 1) for dc in (0, 1)
    }

    for item in extra_pieces or []:
        pieces.append(dict(item))
        used_ids.add(str(item["id"]))
        for dr in range(int(item["h"])):
            for dc in range(int(item["w"])):
                cell = (int(item["r"]) + dr, int(item["c"]) + dc)
                assert cell not in occupied, f"Overlapping test cell {cell}"
                occupied.add(cell)

    empty_set = set(empties)
    assert len(empty_set) == 2
    assert not (occupied & empty_set), f"Empties overlap occupied cells: {occupied & empty_set}"

    letters = [ch for ch in "ABDEFGHIJKLMNOPQRSTUVWXYZ" if ch not in used_ids]
    idx = 0
    for r in range(5):
        for c in range(4):
            if (r, c) in occupied or (r, c) in empty_set:
                continue
            pieces.append({"id": letters[idx], "r": r, "c": c, "h": 1, "w": 1})
            idx += 1
    return pieces


def _make_puzzle(
    pieces: list[dict[str, Any]],
    *,
    tier: Tier = "easy",
    witness_calls: list[dict[str, Any]] | None = None,
    primary: int | None = None,
    puzzle_id: str | None = None,
) -> PuzzleSpec:
    plugin = KlotskiPlugin()
    payload: dict[str, Any] = {
        "rows": 5,
        "cols": 4,
        "exit": [3, 1],
        "pieces": [dict(p) for p in pieces],
    }
    calls = witness_calls or [{"name": "move", "arguments": {"moves": [{"piece": "C", "dir": "D"}]}}]
    p_val = primary if primary is not None else 12
    return PuzzleSpec(
        id=puzzle_id or f"klotski-{tier}-99",
        game_id="klotski",
        tier=tier,
        seed=1,
        payload=payload,
        witness={"tool_calls": calls},
        puzzle_hash=compute_puzzle_hash("klotski", payload, plugin.meta.rules_version),
        difficulty_metrics={"primary": p_val},
    )


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-klotski",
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


def test_klotski_contract_passes() -> None:
    plugin = KlotskiPlugin()
    assert get_plugin() is PLUGIN
    assert plugin.meta.id == "klotski"
    assert plugin.meta.name == "Klotski"
    assert plugin.meta.phase == 2
    assert plugin.meta.category == "Sliding-Block Search"
    assert plugin.meta.has_hidden_state is False
    assert_plugin_contract(plugin, timeout_per_puzzle=15.0)


def test_klotski_engine_uses_stdlib_only() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "klotski"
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
            f"Disallowed non-stdlib import in klotski/engine.py: {mod!r}"
        )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import importlib.util, sys, types",
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games.klotski'):",
                    "    m = types.ModuleType(pkg); m.__path__ = []; sys.modules[pkg] = m",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.klotski.engine', {str(engine_path)!r})",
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
# 2. Review Focus #4: Exact Win Position (3, 1) & No Jump-Over / No OOB
# ---------------------------------------------------------------------------


def test_win_condition_only_at_exact_3_1() -> None:
    plugin = KlotskiPlugin()
    non_winning_c_positions = [
        ((3, 0), ((3, 2), (4, 2))),
        ((3, 2), ((3, 1), (4, 1))),
        ((2, 1), ((4, 1), (4, 2))),
        ((2, 0), ((4, 0), (4, 1))),
        ((2, 2), ((4, 2), (4, 3))),
        ((0, 1), ((4, 1), (4, 2))),
    ]
    for c_pos, empties in non_winning_c_positions:
        pieces = _build_synthetic_pieces(c_pos, empties)
        game = KlotskiGame(pieces)
        assert game.is_solved() is False, f"C at {c_pos} must NOT be solved!"
        inst = plugin.create_instance(_make_puzzle(pieces))
        assert inst.snapshot()["meta"]["solved"] is False

    # Slide C from (3, 0) -> (3, 1) solves and stops trailing move
    p_left = _make_puzzle(
        _build_synthetic_pieces((3, 0), ((3, 2), (4, 2))),
        witness_calls=[{"name": "move", "arguments": {"moves": [{"piece": "C", "dir": "R"}]}}],
    )
    inst_left = plugin.create_instance(p_left)
    out_left = inst_left.apply_tool_call(
        "move",
        {
            "moves": [
                {"piece": "C", "dir": "R", "steps": 1},
                {"piece": "C", "dir": "R", "steps": 1},  # trailing move after SOLVED must be ignored
            ]
        },
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=20),
    )
    assert out_left.valid is True
    assert out_left.steps_delta == 1
    assert out_left.terminal == TerminalReason.SOLVED
    assert len(out_left.frames) == 1
    assert inst_left.snapshot()["meta"]["solved"] is True

    # Slide C from (3, 2) -> (3, 1) solves
    p_right = _make_puzzle(_build_synthetic_pieces((3, 2), ((3, 1), (4, 1))))
    inst_right = plugin.create_instance(p_right)
    out_right = inst_right.apply_tool_call(
        "move",
        {"moves": [{"piece": "C", "dir": "L"}]},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=20),
    )
    assert out_right.valid is True
    assert out_right.steps_delta == 1
    assert out_right.terminal == TerminalReason.SOLVED

    # Slide C from (2, 1) -> (3, 1) solves
    p_up = _make_puzzle(_build_synthetic_pieces((2, 1), ((4, 1), (4, 2))))
    inst_up = plugin.create_instance(p_up)
    out_up = inst_up.apply_tool_call(
        "move",
        {"moves": [{"piece": "C", "dir": "D"}]},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=20),
    )
    assert out_up.valid is True
    assert out_up.steps_delta == 1
    assert out_up.terminal == TerminalReason.SOLVED


def test_reject_overlap_jump_over_and_out_of_bounds() -> None:
    plugin = KlotskiPlugin()
    budget = StepBudget(remaining_steps=50, remaining_calls=50, max_batch_size=20)

    # Row 0: A(0,0) .(0,1) B(0,2) .(0,3)
    # C at (1, 0), V1(2x1) at (1, 2)-(2, 2) -> wait: row 0 has 2 empties already!
    # Let's place A at (0,0), empty (0,1), B at (0,2), empty (0,3); C at (1,0)
    pieces = _build_synthetic_pieces(
        (1, 0),
        ((0, 1), (0, 3)),
        extra_pieces=[
            {"id": "A", "r": 0, "c": 0, "h": 1, "w": 1},
            {"id": "B", "r": 0, "c": 2, "h": 1, "w": 1},
        ],
    )
    inst = plugin.create_instance(_make_puzzle(pieces))
    before = copy.deepcopy(inst.snapshot())

    # 1. Jump-over: A at (0,0) -> (0,3) via steps=3 even though (0,3) is empty, because B blocks (0,2)!
    out_jump = inst.apply_tool_call(
        "move",
        {"moves": [{"piece": "A", "dir": "R", "steps": 3}]},
        budget,
    )
    assert out_jump.valid is False
    assert out_jump.steps_delta == 0
    assert out_jump.terminal is None
    assert inst.snapshot() == before

    # 2. Multi-step blocked on step 2: A at (0,0), (0,1) empty, (0,2) has B -> steps=2 must NOT partially move A!
    out_block2 = inst.apply_tool_call(
        "move",
        {"moves": [{"piece": "A", "dir": "R", "steps": 2}]},
        budget,
    )
    assert out_block2.valid is False
    assert out_block2.steps_delta == 0
    assert inst.snapshot() == before

    # 3. Adjacent collision: C at (1,0) trying U into row 0 (A at (0,0) blocks left half even though (0,1) empty)
    out_c_up = inst.apply_tool_call(
        "move",
        {"moves": [{"piece": "C", "dir": "U", "steps": 1}]},
        budget,
    )
    assert out_c_up.valid is False
    assert out_c_up.steps_delta == 0
    assert inst.snapshot() == before

    # 4. Out-of-bounds: A at (0,0) going L or U; B at (0,2) going R steps=2 (step 1 is (0,3), step 2 is col 4 OOB)
    for bad_move in (
        {"piece": "A", "dir": "L", "steps": 1},
        {"piece": "A", "dir": "U", "steps": 1},
        {"piece": "B", "dir": "R", "steps": 2},
        {"piece": "C", "dir": "L", "steps": 1},
        {"piece": "A", "dir": "R", "steps": 5},
    ):
        out_oob = inst.apply_tool_call("move", {"moves": [bad_move]}, budget)
        assert out_oob.valid is False, f"Expected OOB/blocked rejection for {bad_move}"
        assert out_oob.steps_delta == 0
        assert inst.snapshot() == before

    # 5. Valid 2-cell slide when both cells are empty (A slides R 1, then B slides R 1, OR test 2-cell unobstructed slide)
    # Place V1(2x1) at (1, 3)-(2, 3)? Wait: test unobstructed 2-cell slide cleanly on fresh board:
    # A(0,0), empty (0,1), empty (0,2) -> A slides R steps=2 -> lands at (0,2) in 2 steps!
    pieces_slide2 = _build_synthetic_pieces(
        (2, 0),
        ((0, 1), (0, 2)),
        extra_pieces=[{"id": "A", "r": 0, "c": 0, "h": 1, "w": 1}],
    )
    inst2 = plugin.create_instance(_make_puzzle(pieces_slide2))
    out_s2 = inst2.apply_tool_call(
        "move",
        {"moves": [{"piece": "A", "dir": "R", "steps": 2}]},
        budget,
    )
    assert out_s2.valid is True
    assert out_s2.steps_delta == 2
    assert len(out_s2.frames) == 2
    assert out_s2.frames[0]["anim_hint"] == {
        "type": "slide",
        "piece": "A",
        "dir": "R",
        "from": [0, 0],
        "to": [0, 1],
    }
    assert out_s2.frames[1]["anim_hint"] == {
        "type": "slide",
        "piece": "A",
        "dir": "R",
        "from": [0, 1],
        "to": [0, 2],
    }
    assert out_s2.frames[1]["meta"]["total_steps"] == 2
    assert inst2.snapshot()["state"]["grid"][0][2] == "A"
    assert inst2.snapshot()["state"]["grid"][0][0] is None

    # 6. Partial-edge block for 2x1 vertical piece sliding L/R or 2x2 sliding
    # V1(2x1) at (0,0)-(1,0), empty at (0,1), soldier at (1,1), empty at (4,3) -> V1 sliding R blocked at (1,1)!
    pieces_v_block = _build_synthetic_pieces(
        (2, 1),
        ((0, 1), (4, 3)),
        extra_pieces=[{"id": "V1", "r": 0, "c": 0, "h": 2, "w": 1}],
    )
    inst_v = plugin.create_instance(_make_puzzle(pieces_v_block))
    before_v = copy.deepcopy(inst_v.snapshot())
    out_v = inst_v.apply_tool_call(
        "move",
        {"moves": [{"piece": "V1", "dir": "R", "steps": 1}]},
        budget,
    )
    assert out_v.valid is False
    assert out_v.steps_delta == 0
    assert inst_v.snapshot() == before_v


# ---------------------------------------------------------------------------
# 3. Upfront Validation, Bool Rejection, Mid-Batch Stop & Runner Integration
# ---------------------------------------------------------------------------


def test_upfront_validation_bool_and_mid_batch_stop() -> None:
    plugin = KlotskiPlugin()
    # Row 0: A(0,0), empty(0,1), empty(0,2), B(0,3)
    pieces = _build_synthetic_pieces(
        (2, 0),
        ((0, 1), (0, 2)),
        extra_pieces=[
            {"id": "A", "r": 0, "c": 0, "h": 1, "w": 1},
            {"id": "B", "r": 0, "c": 3, "h": 1, "w": 1},
        ],
    )
    inst = plugin.create_instance(_make_puzzle(pieces))
    budget = StepBudget(remaining_steps=50, remaining_calls=50, max_batch_size=20)
    before = copy.deepcopy(inst.snapshot())

    bad_calls: list[tuple[str, Any]] = [
        ("unknown_tool", {}),
        ("restart", {}),
        ("move", {}),
        ("move", {"moves": []}),
        ("move", {"moves": "AR"}),
        ("move", {"moves": [{"piece": "A", "dir": "R"}], "extra": 1}),
        ("move", {"moves": [{"piece": "A", "dir": "R", "extra": 1}]}),
        ("move", {"moves": [{"piece": "A"}]}),
        ("move", {"moves": [{"dir": "R"}]}),
        ("move", {"moves": [{"piece": "ZZ", "dir": "R"}]}),
        ("move", {"moves": [{"piece": 123, "dir": "R"}]}),
        ("move", {"moves": [{"piece": "A", "dir": "X"}]}),
        ("move", {"moves": [{"piece": "A", "dir": "R", "steps": True}]}),
        ("move", {"moves": [{"piece": "A", "dir": "R", "steps": False}]}),
        ("move", {"moves": [{"piece": "A", "dir": "R", "steps": 0}]}),
        ("move", {"moves": [{"piece": "A", "dir": "R", "steps": -2}]}),
        ("move", {"moves": [{"piece": "A", "dir": "R", "steps": 1.5}]}),
        ("move", {"moves": [{"piece": "A", "dir": "R", "steps": None}]}),
        ("move", {"moves": [{"piece": "A", "dir": "R"}] * 21}),
        ("move", {"moves": [{"piece": "A", "dir": "R"}, {"piece": "NOPE", "dir": "L"}]}),
    ]
    for name, args in bad_calls:
        out = inst.apply_tool_call(name, args, budget)
        assert out.valid is False, f"Expected valid=False for {name}({args})"
        assert out.steps_delta == 0
        assert out.terminal is None
        assert inst.snapshot() == before

    # Lowercase + whitespace normalization works cleanly
    out_norm = inst.apply_tool_call(
        "move",
        {"moves": [{"piece": " a ", "dir": " r ", "steps": 1}]},
        budget,
    )
    assert out_norm.valid is True
    assert out_norm.steps_delta == 1
    assert inst.snapshot()["state"]["grid"][0][1] == "A"

    # Mid-batch failure: move[0] valid (B L steps=1 -> (0,2)), move[1] invalid (B L -> blocked by A at (0,1)),
    # move[2] valid (A L -> (0,0)) MUST NOT execute!
    out_mid = inst.apply_tool_call(
        "move",
        {
            "moves": [
                {"piece": "B", "dir": "L", "steps": 1},
                {"piece": "B", "dir": "L", "steps": 1},
                {"piece": "A", "dir": "L", "steps": 1},
            ]
        },
        budget,
    )
    assert out_mid.valid is False
    assert out_mid.steps_delta == 1
    assert len(out_mid.frames) == 1
    assert "move[1]" in out_mid.feedback.lower() or "1" in out_mid.feedback
    snap_mid = inst.snapshot()
    # A is still at (0,1), B is now at (0,2), empties at (0,0) and (0,3)
    assert snap_mid["state"]["grid"][0] == [None, "A", "B", None]

    # Zero remaining_steps rejected upfront without mutation
    out_zero = inst.apply_tool_call(
        "move",
        {"moves": [{"piece": "A", "dir": "L"}]},
        StepBudget(remaining_steps=0, remaining_calls=5, max_batch_size=20),
    )
    assert out_zero.valid is False
    assert out_zero.steps_delta == 0
    assert inst.snapshot() == snap_mid

    # Blocked multi-step with remaining_steps=1 STILL rejected upfront (no partial slide into block!)
    # Move A back to (0,0): now empties (0,1), (0,3); A(0,0) steps=3 hits B at (0,2)
    inst.apply_tool_call("move", {"moves": [{"piece": "A", "dir": "L"}]}, budget)
    snap_before_cap = copy.deepcopy(inst.snapshot())
    out_blocked_small_budget = inst.apply_tool_call(
        "move",
        {"moves": [{"piece": "A", "dir": "R", "steps": 2}]},  # (0,2) has B!
        StepBudget(remaining_steps=1, remaining_calls=5, max_batch_size=20),
    )
    assert out_blocked_small_budget.valid is False
    assert out_blocked_small_budget.steps_delta == 0
    assert inst.snapshot() == snap_before_cap

    # Unobstructed 2-cell slide with remaining_steps=1 executes 1 step cleanly
    # Move B back to (0,3): empties (0,1) and (0,2)
    inst.apply_tool_call("move", {"moves": [{"piece": "B", "dir": "R"}]}, budget)
    out_cap = inst.apply_tool_call(
        "move",
        {"moves": [{"piece": "A", "dir": "R", "steps": 2}]},
        StepBudget(remaining_steps=1, remaining_calls=5, max_batch_size=20),
    )
    assert out_cap.valid is True
    assert out_cap.steps_delta == 1
    assert out_cap.terminal is None
    assert len(out_cap.frames) == 1
    assert inst.snapshot()["state"]["grid"][0] == [None, "A", None, "B"]


def test_last_step_solve_tools_deepcopy_and_runner(tmp_path: Path) -> None:
    plugin = KlotskiPlugin()
    puzzle = _make_puzzle(_build_synthetic_pieces((2, 1), ((4, 1), (4, 2))))
    inst = plugin.create_instance(puzzle)

    t1 = inst.tools()
    t1[0]["name"] = "tampered"
    t1[0]["parameters"]["properties"]["moves"]["maxItems"] = 1
    t2 = inst.tools()
    assert [t["name"] for t in t2] == ["move"]
    assert t2[0]["parameters"]["properties"]["moves"]["maxItems"] == 20

    # Solve on exact last allowed step (remaining_steps=1)
    out = inst.apply_tool_call(
        "move",
        {"moves": [{"piece": "C", "dir": "D"}]},
        StepBudget(remaining_steps=1, remaining_calls=0, max_batch_size=20),
    )
    assert out.valid is True
    assert out.steps_delta == 1
    assert out.terminal == TerminalReason.SOLVED
    assert inst.snapshot()["meta"]["solved"] is True

    # Calling tools after SOLVED rejected without mutation
    post_solve = inst.apply_tool_call(
        "move",
        {"moves": [{"piece": "C", "dir": "U"}]},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=20),
    )
    assert post_solve.valid is False
    assert post_solve.steps_delta == 0

    # Runner test: exact last-step SOLVED vs OUT_OF_STEPS
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=1,
        max_batch_size=20,
        max_chances=1,
    )
    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch("b1", suite_type="custom", suite_id="c1", games=["klotski"], models=["m"])
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="klotski",
            model="mock-klotski",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="c1",
            expected_count=2,
        )

        c_win = _ScriptedClient([
            ChatResponse(
                tool_calls=[
                    ToolCall(id="w1", name="move", input={"moves": [{"piece": "C", "dir": "D"}]})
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
        assert res_win.steps == 1

        # Slide a soldier at (3,0) -> (4,1) instead? Let's slide soldier at (4,0) R into (4,1) -> OUT_OF_STEPS
        p_lose = _make_puzzle(
            _build_synthetic_pieces(
                (2, 1),
                ((4, 1), (4, 2)),
                extra_pieces=[{"id": "S1", "r": 4, "c": 0, "h": 1, "w": 1}],
            )
        )
        c_lose = _ScriptedClient([
            ChatResponse(
                tool_calls=[
                    ToolCall(id="l1", name="move", input={"moves": [{"piece": "S1", "dir": "R"}]})
                ],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            )
        ])
        res_lose = run_level(
            plugin,
            p_lose,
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
        assert res_lose.steps == 1


# ---------------------------------------------------------------------------
# 4. Exact BFS Solver, 3-Tier Generator, Verification & Renderers
# ---------------------------------------------------------------------------


def test_three_tier_bfs_shortest_steps_monotonic_and_classic() -> None:
    # Famous Classic Huarong Dao ("Hengdao Lima" / "Blade Drawn, Horse Ready"): exact single-cell shortest steps == 116
    classic_pieces = [
        {"id": "A", "r": 0, "c": 0, "h": 2, "w": 1},
        {"id": "C", "r": 0, "c": 1, "h": 2, "w": 2},
        {"id": "B", "r": 0, "c": 3, "h": 2, "w": 1},
        {"id": "D", "r": 2, "c": 0, "h": 2, "w": 1},
        {"id": "E", "r": 2, "c": 1, "h": 1, "w": 2},
        {"id": "F", "r": 2, "c": 3, "h": 2, "w": 1},
        {"id": "G", "r": 3, "c": 1, "h": 1, "w": 1},
        {"id": "H", "r": 3, "c": 2, "h": 1, "w": 1},
        {"id": "I", "r": 4, "c": 0, "h": 1, "w": 1},
        {"id": "J", "r": 4, "c": 3, "h": 1, "w": 1},
    ]
    classic_game = KlotskiGame(classic_pieces)
    assert shortest_steps_bfs(classic_game) == 116

    plugin = KlotskiPlugin()
    tier_primaries: dict[Tier, list[int]] = {"easy": [], "medium": [], "hard": []}

    for tier in ("easy", "medium", "hard"):
        lo, hi = KLOTSKI_STEP_BANDS[tier]  # type: ignore[index]
        for idx in range(1, 5):
            p = plugin.generate_puzzle(tier, random.Random(3000 + idx * 17), idx)  # type: ignore[arg-type]
            primary = p.difficulty_metrics["primary"]
            assert isinstance(primary, int) and not isinstance(primary, bool)
            assert lo <= primary <= hi, f"{tier} primary {primary} outside {lo}..{hi}"
            tier_primaries[tier].append(primary)

            game = KlotskiGame(p.payload["pieces"])
            assert game.is_solved() is False
            exact_min = shortest_steps_bfs(game)
            assert exact_min == primary, (
                f"{p.id}: BFS shortest={exact_min} != primary={primary}"
            )

            vr = plugin.verify_puzzle(p)
            assert vr.ok is True, vr.errors
            assert verify_witness_budget(plugin, p) == []

    # Non-overlapping tier bands: max(easy) < min(medium) and max(medium) < min(hard)
    assert max(tier_primaries["easy"]) < min(tier_primaries["medium"])
    assert max(tier_primaries["medium"]) < min(tier_primaries["hard"])

    # Verify rejection of tampered hash, out-of-band primary, and non-optimal primary
    sample = plugin.generate_puzzle("easy", random.Random(42), 1)
    bad_hash = PuzzleSpec(**{**sample.__dict__, "puzzle_hash": "0" * 64})
    assert plugin.verify_puzzle(bad_hash).ok is False

    bad_band_payload = copy.deepcopy(sample.payload)
    bad_prim = PuzzleSpec(
        **{
            **sample.__dict__,
            "difficulty_metrics": {"primary": 999},
            "puzzle_hash": compute_puzzle_hash("klotski", bad_band_payload, plugin.meta.rules_version),
        }
    )
    assert plugin.verify_puzzle(bad_prim).ok is False

    # Already-solved board rejected by verify_puzzle
    solved_pieces = _build_synthetic_pieces((3, 1), ((0, 0), (0, 1)))
    solved_puzzle = _make_puzzle(solved_pieces, primary=12)
    assert plugin.verify_puzzle(solved_puzzle).ok is False


def test_render_ascii_rich_snapshot_and_deadline_mono() -> None:
    plugin = KlotskiPlugin()
    p = plugin.generate_puzzle("easy", random.Random(77), 1)
    inst = plugin.create_instance(p)

    ascii_str = inst.render_ascii()
    assert "EXIT" in ascii_str
    assert "0 1 2 3" in ascii_str
    assert "C" in ascii_str
    assert "." in ascii_str

    console = Console(force_terminal=True, width=100, record=True)
    with console.capture() as cap:
        console.print(klotski_to_rich(KlotskiGame(p.payload["pieces"])), end="")
    assert cap.get().strip()

    snap = inst.snapshot(reveal_secret=False)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "klotski"
    assert snap["state"]["rows"] == 5
    assert snap["state"]["cols"] == 4
    assert snap["state"]["exit"] == [3, 1]
    assert len(snap["state"]["grid"]) == 5
    assert all(len(row) == 4 for row in snap["state"]["grid"])
    pieces = snap["state"]["pieces"]
    assert any(pc["id"] == "C" and pc["h"] == 2 and pc["w"] == 2 and pc["kind"] == "caocao" for pc in pieces)
    assert sum(pc["h"] * pc["w"] for pc in pieces) == 18
    assert snap["meta"] == {"total_steps": 0, "solved": False}
    assert snap["anim_hint"] == {"type": "idle"}
    assert inst.public_secret_truth() is None

    # First move from witness emits slide anim_hint
    first_call = p.witness["tool_calls"][0]
    first_move = first_call["arguments"]["moves"][0]
    out = inst.apply_tool_call(
        "move",
        {"moves": [first_move]},
        StepBudget(remaining_steps=100, remaining_calls=60, max_batch_size=20),
    )
    assert out.valid is True
    assert len(out.frames) >= 1
    hint = out.frames[0]["anim_hint"]
    assert hint["type"] == "slide"
    assert hint["piece"] == first_move["piece"]
    assert hint["dir"] == first_move["dir"]
    assert isinstance(hint["from"], list) and len(hint["from"]) == 2
    assert isinstance(hint["to"], list) and len(hint["to"]) == 2

    built = build_klotski_snapshot(KlotskiGame(p.payload["pieces"]), total_steps=5)
    assert built["meta"]["total_steps"] == 5

    # Expired deadline_mono raises TimeoutError
    try:
        plugin.generate_puzzle(
            "hard", random.Random(1), 1, deadline_mono=time.monotonic() - 1.0
        )
    except TimeoutError:
        pass
    else:
        raise AssertionError("Expected TimeoutError on expired deadline_mono.")


def test_generate_15_klotski_suite_under_budget(tmp_path: Path) -> None:
    reg = GameRegistry().discover_builtins()
    assert "klotski" in reg

    target = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        reg,
        target,
        suite_type="custom",
        games=["klotski"],
        per_tier=5,
        seed=20261205,
        per_puzzle_timeout_sec=15.0,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, f"15-puzzle Klotski suite generation took {elapsed:.2f}s >= 5.0s"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=target,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["klotski"], verify_hash=True)
    errors = verify_suite(reg, loaded, require_official_counts=True)
    assert errors == []

    puzzles = loaded.puzzles_by_game["klotski"]
    assert len(puzzles) == 15
    hashes = {pz.puzzle_hash for pz in puzzles}
    assert len(hashes) == 15, "Expected 15 distinct Klotski puzzles!"
