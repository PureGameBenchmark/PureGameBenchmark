"""Unit, contract, exact-Q(sqrt2), draft/submit, render, and performance tests for puregamebench.games.tangram."""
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
from puregamebench.games._solvers.exact_sqrt2 import (
    QSqrt2,
    parse_qsqrt2,
    polygon_area,
    rotate45,
    union_equals_target,
)
from puregamebench.games.tangram import (
    PLUGIN,
    TangramGame,
    TangramInstance,
    TangramPlugin,
    get_plugin,
)
from puregamebench.games.tangram.engine import (
    ALL_PIECE_IDS,
    BASE_PIECES,
    PIECE_AREAS,
    convex_hull,
    extract_union_boundary,
    transform_piece,
)
from puregamebench.games.tangram.generator import TANGRAM_PRIMARY_BANDS
from puregamebench.games.tangram.render import (
    build_tangram_snapshot,
    tangram_to_rich,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


# Classic 4x4 square solution (exact integer coordinates)
_CLASSIC_SQUARE_SOLUTION: list[dict[str, Any]] = [
    {"id": "LT1", "x": 0, "y": 0, "angle": 0},
    {"id": "LT2", "x": 0, "y": 4, "angle": 270},
    {"id": "MT", "x": 4, "y": 4, "angle": 180},
    {"id": "ST1", "x": 4, "y": 0, "angle": 90},
    {"id": "SQ", "x": 3, "y": 1, "angle": 0},
    {"id": "ST2", "x": 3, "y": 3, "angle": 180},
    {"id": "PL", "x": 0, "y": 4, "angle": 0, "flipped": True},
]

_CLASSIC_SQUARE_TARGET: list[list[str]] = [
    ["0", "0"],
    ["4", "0"],
    ["4", "4"],
    ["0", "4"],
]


def _make_puzzle(
    pieces: list[str],
    target: list[list[str]],
    solution: list[dict[str, Any]],
    *,
    tier: Tier = "hard",
    primary: int | None = None,
    puzzle_id: str | None = None,
) -> PuzzleSpec:
    plugin = TangramPlugin()
    payload: dict[str, Any] = {
        "pieces": list(pieces),
        "target": [list(pt) for pt in target],
    }
    p_val = primary if primary is not None else (1045 if tier == "easy" else (2400 if tier == "medium" else 3960))
    return PuzzleSpec(
        id=puzzle_id or f"tangram-{tier}-99",
        game_id="tangram",
        tier=tier,
        seed=1,
        payload=payload,
        witness={
            "tool_calls": [
                {"name": "place", "arguments": {"pieces": solution}},
                {"name": "submit", "arguments": {}},
            ]
        },
        puzzle_hash=compute_puzzle_hash("tangram", payload, plugin.meta.rules_version),
        difficulty_metrics={"primary": p_val, "piece_count": len(pieces)},
    )


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-tangram",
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
# 1. Shared Game Contract & Pure-Python Zero-Float Engine Import Boundary
# ---------------------------------------------------------------------------


def test_tangram_contract_passes() -> None:
    plugin = TangramPlugin()
    assert get_plugin() is PLUGIN
    assert plugin.meta.id == "tangram"
    assert plugin.meta.name == "Tangram"
    assert plugin.meta.phase == 2
    assert plugin.meta.category == "Discrete 2D Geometry"
    assert plugin.meta.version == "1.0"
    assert plugin.meta.rules_version == "1.0"
    assert plugin.meta.has_hidden_state is False
    assert_plugin_contract(plugin, timeout_per_puzzle=15.0)


def test_tangram_engine_uses_stdlib_and_exact_sqrt2_only_zero_floats() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "tangram"
        / "engine.py"
    )
    source = engine_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(engine_path))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
        elif isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Disallowed float literal in tangram/engine.py: {node.value!r}")
        elif isinstance(node, ast.Attribute) and node.attr == "to_float":
            raise AssertionError("Disallowed to_float() call inside tangram/engine.py")
        elif isinstance(node, ast.Name) and node.id == "float":
            raise AssertionError("Disallowed float() reference inside tangram/engine.py")

    allowed_local = {"puregamebench.games._solvers.exact_sqrt2"}
    for mod in imported_modules:
        if mod in allowed_local:
            continue
        root = mod.split(".")[0]
        assert root in sys.stdlib_module_names or root == "__future__", (
            f"Disallowed non-stdlib import in tangram/engine.py: {mod!r}"
        )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import importlib.util, sys, types",
                    "from pathlib import Path",
                    f"root = Path({str(Path(__file__).resolve().parents[2])!r}) / 'src'",
                    "sys.path.insert(0, str(root))",
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games.tangram'):",
                    "    m = types.ModuleType(pkg); m.__path__ = [str(root / pkg.replace('.', '/'))]; sys.modules[pkg] = m",
                    "import puregamebench.games._solvers.exact_sqrt2",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.tangram.engine', {str(engine_path)!r})",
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
# 2. Exact Q(sqrt2) Geometry, 45-deg Rotations & Review Focus #5
# ---------------------------------------------------------------------------


def test_exact_piece_areas_and_qsqrt2_45deg_transform() -> None:
    assert ALL_PIECE_IDS == ("LT1", "LT2", "MT", "ST1", "ST2", "SQ", "PL")
    assert sum(PIECE_AREAS[pid] for pid in ALL_PIECE_IDS) == 16
    assert PIECE_AREAS["LT1"] == 4
    assert PIECE_AREAS["LT2"] == 4
    assert PIECE_AREAS["MT"] == 2
    assert PIECE_AREAS["ST1"] == 1
    assert PIECE_AREAS["ST2"] == 1
    assert PIECE_AREAS["SQ"] == 2
    assert PIECE_AREAS["PL"] == 2
    for pid in ALL_PIECE_IDS:
        assert polygon_area(BASE_PIECES[pid]) == PIECE_AREAS[pid]

    # Classic 4x4 square solution passes exact union_equals_target
    polys = [
        transform_piece(
            item["id"],
            QSqrt2(item["x"], 0),
            QSqrt2(item["y"], 0),
            item["angle"],
            bool(item.get("flipped", False)),
        )
        for item in _CLASSIC_SQUARE_SOLUTION
    ]
    target = [(parse_qsqrt2(x), parse_qsqrt2(y)) for x, y in _CLASSIC_SQUARE_TARGET]
    ok, diag = union_equals_target(polys, target)
    assert ok is True, diag
    assert extract_union_boundary(polys) is not None

    # Rotate whole 4x4 classic square by 45° -> irrational Q(sqrt2) coordinates solve cleanly!
    rot_solution = []
    for item in _CLASSIC_SQUARE_SOLUTION:
        rx, ry = rotate45((QSqrt2(item["x"], 0), QSqrt2(item["y"], 0)), 1)
        rot_solution.append(
            {
                "id": item["id"],
                "x": rx.format_qsqrt2(),
                "y": ry.format_qsqrt2(),
                "angle": (item["angle"] + 45) % 360,
                **({"flipped": True} if item.get("flipped") else {}),
            }
        )
    rot_target = [
        [p[0].format_qsqrt2(), p[1].format_qsqrt2()]
        for p in (rotate45(pt, 1) for pt in target)
    ]
    rot_puzzle = _make_puzzle(list(ALL_PIECE_IDS), rot_target, rot_solution, tier="hard")
    plugin = TangramPlugin()
    assert plugin.verify_puzzle(rot_puzzle).ok is True
    assert verify_witness_budget(plugin, rot_puzzle) == []


def test_rejects_invalid_angles_non_pl_flip_and_bad_coords() -> None:
    plugin = TangramPlugin()
    puzzle = _make_puzzle(list(ALL_PIECE_IDS), _CLASSIC_SQUARE_TARGET, _CLASSIC_SQUARE_SOLUTION)
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=120, remaining_calls=60, max_batch_size=7)
    before = copy.deepcopy(inst.snapshot())

    # Review Focus #5: flipped=True on ANY piece other than PL MUST be rejected!
    for non_pl in ("LT1", "LT2", "MT", "ST1", "ST2", "SQ"):
        out_flip = inst.apply_tool_call(
            "place",
            {"pieces": [{"id": non_pl, "x": 0, "y": 0, "angle": 0, "flipped": True}]},
            budget,
        )
        assert out_flip.valid is False, f"flipped=True on {non_pl} must be rejected"
        assert out_flip.steps_delta == 0
        assert out_flip.terminal is None
        assert "PL" in out_flip.feedback
        assert inst.snapshot() == before

    # PL with flipped=True MUST be accepted
    out_pl = inst.apply_tool_call(
        "place",
        {"pieces": [{"id": "PL", "x": 0, "y": 4, "angle": 0, "flipped": True}]},
        budget,
    )
    assert out_pl.valid is True
    assert out_pl.steps_delta == 1

    before2 = copy.deepcopy(inst.snapshot())
    bad_calls: list[tuple[str, Any]] = [
        ("unknown_tool", {}),
        ("place", {}),
        ("place", {"pieces": []}),
        ("place", {"pieces": "LT1"}),
        ("place", {"pieces": [{"id": "LT1", "x": 0, "y": 0, "angle": 30}]}),
        ("place", {"pieces": [{"id": "LT1", "x": 0, "y": 0, "angle": 44}]}),
        ("place", {"pieces": [{"id": "LT1", "x": 0, "y": 0, "angle": -45}]}),
        ("place", {"pieces": [{"id": "LT1", "x": 0, "y": 0, "angle": 360}]}),
        ("place", {"pieces": [{"id": "LT1", "x": 0, "y": 0, "angle": True}]}),
        ("place", {"pieces": [{"id": "LT1", "x": 0, "y": 0, "angle": 45.0}]}),
        ("place", {"pieces": [{"id": "LT1", "x": 0, "y": 0, "angle": "45"}]}),
        ("place", {"pieces": [{"id": "LT1", "x": True, "y": 0, "angle": 0}]}),
        ("place", {"pieces": [{"id": "LT1", "x": 0, "y": False, "angle": 0}]}),
        ("place", {"pieces": [{"id": "LT1", "x": 1.5, "y": 0, "angle": 0}]}),
        ("place", {"pieces": [{"id": "LT1", "x": float("nan"), "y": 0, "angle": 0}]}),
        ("place", {"pieces": [{"id": "LT1", "x": float("inf"), "y": 0, "angle": 0}]}),
        ("place", {"pieces": [{"id": "LT1", "x": "s3", "y": 0, "angle": 0}]}),
        ("place", {"pieces": [{"id": "LT1", "x": "1/0", "y": 0, "angle": 0}]}),
        ("place", {"pieces": [{"id": "LT1", "x": "", "y": 0, "angle": 0}]}),
        ("place", {"pieces": [{"id": "LT1", "x": 0, "y": 0, "angle": 0, "flipped": 1}]}),
        ("place", {"pieces": [{"id": "LT1", "x": 0, "y": 0, "angle": 0, "extra": 1}]}),
        ("place", {"pieces": [{"id": "NOPE", "x": 0, "y": 0, "angle": 0}]}),
        (
            "place",
            {
                "pieces": [
                    {"id": "LT1", "x": 0, "y": 0, "angle": 0},
                    {"id": "LT1", "x": 1, "y": 0, "angle": 0},
                ]
            },
        ),
        ("remove", {}),
        ("remove", {"ids": []}),
        ("remove", {"ids": ["LT1"]}),  # not currently placed
        ("remove", {"ids": ["PL", "PL"]}),
        ("remove", {"ids": ["NOPE"]}),
        ("submit", {"extra": 1}),
    ]
    for name, args in bad_calls:
        out = inst.apply_tool_call(name, args, budget)
        assert out.valid is False, f"Expected valid=False for {name}({args})"
        assert out.steps_delta == 0
        assert out.terminal is None
        assert inst.snapshot() == before2

    # Clean canonical Q(sqrt2) strings like "2+s2", "1.5", "-s2", "(1+s2)/2" work!
    out_q = inst.apply_tool_call(
        "place",
        {"pieces": [{"id": "ST1", "x": "2+s2", "y": "1.5", "angle": 45}]},
        budget,
    )
    assert out_q.valid is True
    assert out_q.steps_delta == 1

    # Subset puzzle rejects placing pieces not required by that puzzle
    easy_gen = plugin.generate_puzzle("easy", random.Random(101), 1)
    missing_piece = next(pid for pid in ALL_PIECE_IDS if pid not in easy_gen.payload["pieces"])
    inst_easy = plugin.create_instance(easy_gen)
    out_unreq = inst_easy.apply_tool_call(
        "place",
        {"pieces": [{"id": missing_piece, "x": 0, "y": 0, "angle": 0}]},
        budget,
    )
    assert out_unreq.valid is False
    assert out_unreq.steps_delta == 0


def test_extract_union_boundary_rejects_overlap_pinch_disconnected_and_hole() -> None:
    # Overlapping interiors -> None
    p_a = transform_piece("LT1", 0, 0, 0, False)
    p_b = transform_piece("LT2", 1, 0, 0, False)
    assert extract_union_boundary([p_a, p_b]) is None

    # Disconnected components -> None
    p_far = transform_piece("ST1", 10, 10, 0, False)
    assert extract_union_boundary([p_a, p_far]) is None

    # Single-point pinch vertex -> None (two triangles touching only at (4, 0))
    p_pinch = transform_piece("ST1", 4, 0, 0, False)  # (4,0), (6,0), (5,1) meets LT1 (0,0)-(4,0)-(2,2) at (4,0)
    assert extract_union_boundary([p_a, p_pinch]) is None

    # Ring enclosing an empty interior hole -> None
    # Four 1x1-ish? Use 4 MT triangles around a 2x2 hollow square center:
    # [(0,0),(4,0),(2,2)] + ... wait: four STs around a sqrt(2) diamond hole!
    # ST at (0,0),0 -> [(0,0),(2,0),(1,1)]; ST at (2,0),90 -> [(2,0),(2,2),(1,1)]? That shares edge!
    # Put 4 MTs around a 2x2 hole [1..3]x[1..3]:
    # bottom: [(0,0),(4,0),(2,2)]? Use 4 MTs (legs 2,2):
    # bottom-left MT(0,0,0)=[(0,0),(2,0),(0,2)], bottom-right MT(4,0,90)=[(4,0),(4,2),(2,0)],
    # top-right MT(4,4,180)=[(4,4),(2,4),(4,2)], top-left MT(0,4,270)=[(0,4),(0,2),(2,4)] -> center diamond hole!
    #Wait: they touch at corners (2,0), (4,2), (2,4), (0,2) -> pinch + hole!
    # Pure hole without pinch (edge-sharing ring of 4 rectangles/squares):
    # 4 rectangles of 3x1 around 2x2? Use 4 identical shapes sharing full edges:
    # Two LT1+LT2 + MT+SQ+... e.g. 4x4 square minus center SQ [(1,1),(2,2),(1,3),(0,2)]?
    # Take classic 4x4 square solution WITHOUT SQ! That leaves an interior square hole [(2,2),(3,1),(4,2),(3,3)]!
    without_sq = [
        transform_piece(item["id"], QSqrt2(item["x"]), QSqrt2(item["y"]), item["angle"], bool(item.get("flipped", False)))
        for item in _CLASSIC_SQUARE_SOLUTION
        if item["id"] != "SQ"
    ]
    assert extract_union_boundary(without_sq) is None


# ---------------------------------------------------------------------------
# 3. Draft Semantics, 3-Submit Lifecycle & Runner Integration
# ---------------------------------------------------------------------------


def test_draft_allows_temporary_overlap_and_oob_and_remove() -> None:
    plugin = TangramPlugin()
    puzzle = _make_puzzle(list(ALL_PIECE_IDS), _CLASSIC_SQUARE_TARGET, _CLASSIC_SQUARE_SOLUTION)
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=120, remaining_calls=60, max_batch_size=7)

    # Place LT1 and LT2 overlapping on top of each other + ST1 out-of-bounds
    out = inst.apply_tool_call(
        "place",
        {
            "pieces": [
                {"id": "LT1", "x": 0, "y": 0, "angle": 0},
                {"id": "LT2", "x": 0, "y": 0, "angle": 0},
                {"id": "ST1", "x": 10, "y": 10, "angle": 0},
            ]
        },
        budget,
    )
    assert out.valid is True
    assert out.steps_delta == 3
    assert out.terminal is None
    snap = inst.snapshot()
    assert snap["meta"]["placed_count"] == 3
    by_id = {p["id"]: p for p in snap["state"]["placed"]}
    assert by_id["LT1"]["overlaps"] is True
    assert by_id["LT2"]["overlaps"] is True
    assert by_id["ST1"]["out_of_bounds"] is True

    # Remove ST1 from draft
    out_rm = inst.apply_tool_call("remove", {"ids": ["ST1"]}, budget)
    assert out_rm.valid is True
    assert out_rm.steps_delta == 1
    assert inst.snapshot()["meta"]["placed_count"] == 2
    assert out_rm.frames[-1]["anim_hint"]["type"] == "remove"

    # Update LT2 in-place via place() without removing first
    out_upd = inst.apply_tool_call(
        "place",
        {"pieces": [{"id": "LT2", "x": 0, "y": 4, "angle": 270}]},
        budget,
    )
    assert out_upd.valid is True
    assert out_upd.steps_delta == 1
    by_id2 = {p["id"]: p for p in inst.snapshot()["state"]["placed"]}
    assert by_id2["LT2"]["overlaps"] is False
    assert by_id2["LT1"]["overlaps"] is False


def test_submit_fails_twice_then_solves_on_third_or_fails_final() -> None:
    plugin = TangramPlugin()
    puzzle = _make_puzzle(list(ALL_PIECE_IDS), _CLASSIC_SQUARE_TARGET, _CLASSIC_SQUARE_SOLUTION)
    budget = StepBudget(remaining_steps=120, remaining_calls=60, max_batch_size=7)

    # Scenario A: fail 2 times, revise, succeed on 3rd submit -> SOLVED
    inst_a = plugin.create_instance(puzzle)
    # Submit 1: missing pieces (0 placed)
    s1 = inst_a.apply_tool_call("submit", {}, budget)
    assert s1.valid is True
    assert s1.steps_delta == 1
    assert s1.terminal is None
    assert "missing" in s1.feedback.lower()
    assert inst_a.snapshot()["state"]["submits_used"] == 1

    # Place all 7, but shift ST1 into overlap/OOB
    bad_sol = [dict(p) for p in _CLASSIC_SQUARE_SOLUTION]
    bad_sol[3]["x"] = 3
    p_bad = inst_a.apply_tool_call("place", {"pieces": bad_sol}, budget)
    assert p_bad.valid is True

    # Submit 2: overlaps & area/coverage failure, still non-terminal
    s2 = inst_a.apply_tool_call("submit", {}, budget)
    assert s2.valid is True
    assert s2.steps_delta == 1
    assert s2.terminal is None
    assert "overlap" in s2.feedback.lower()
    assert inst_a.snapshot()["state"]["submits_used"] == 2

    # Fix ST1 and Submit 3 -> SOLVED!
    p_fix = inst_a.apply_tool_call(
        "place", {"pieces": [{"id": "ST1", "x": 4, "y": 0, "angle": 90}]}, budget
    )
    assert p_fix.valid is True
    s3 = inst_a.apply_tool_call("submit", {}, budget)
    assert s3.valid is True
    assert s3.steps_delta == 1
    assert s3.terminal == TerminalReason.SOLVED
    assert inst_a.snapshot()["meta"]["solved"] is True
    assert inst_a.snapshot()["meta"]["failed"] is False

    # Scenario B: fail 3 times -> FAILED_FINAL_ATTEMPT
    inst_b = plugin.create_instance(puzzle)
    assert inst_b.apply_tool_call("submit", {}, budget).terminal is None
    assert inst_b.apply_tool_call("submit", {}, budget).terminal is None
    f3 = inst_b.apply_tool_call("submit", {}, budget)
    assert f3.valid is True
    assert f3.steps_delta == 1
    assert f3.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
    assert inst_b.snapshot()["meta"]["failed"] is True
    assert inst_b.snapshot()["meta"]["solved"] is False

    # Calling place/submit after terminal fails without mutation
    after = inst_b.apply_tool_call("submit", {}, budget)
    assert after.valid is False
    assert after.steps_delta == 0


def test_last_step_solve_tools_deepcopy_and_runner(tmp_path: Path) -> None:
    plugin = TangramPlugin()
    puzzle = _make_puzzle(list(ALL_PIECE_IDS), _CLASSIC_SQUARE_TARGET, _CLASSIC_SQUARE_SOLUTION)
    inst = plugin.create_instance(puzzle)

    t1 = inst.tools()
    t1[0]["name"] = "tampered"
    t1[0]["parameters"]["properties"]["pieces"]["maxItems"] = 1
    t2 = inst.tools()
    assert [t["name"] for t in t2] == ["place", "remove", "submit"]
    assert t2[0]["parameters"]["properties"]["pieces"]["maxItems"] == 7

    # Remaining_steps=1 when only submit remains -> SOLVED on exact last step
    inst.apply_tool_call(
        "place",
        {"pieces": _CLASSIC_SQUARE_SOLUTION},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=7),
    )
    out = inst.apply_tool_call(
        "submit",
        {},
        StepBudget(remaining_steps=1, remaining_calls=0, max_batch_size=7),
    )
    assert out.valid is True
    assert out.steps_delta == 1
    assert out.terminal == TerminalReason.SOLVED

    # Runner integration: 1) solve in 2 calls (8 steps), 2) 3rd failed submit -> FAILED_FINAL_ATTEMPT
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=15,
        max_batch_size=7,
        max_chances=1,
    )
    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch("b1", suite_type="custom", suite_id="c1", games=["tangram"], models=["m"])
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="tangram",
            model="mock-tangram",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="c1",
            expected_count=2,
        )

        c_win = _ScriptedClient([
            ChatResponse(
                tool_calls=[
                    ToolCall(id="w1", name="place", input={"pieces": _CLASSIC_SQUARE_SOLUTION})
                ],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            ),
            ChatResponse(
                tool_calls=[ToolCall(id="w2", name="submit", input={})],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            ),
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
        assert res_win.steps == 8

        c_fail = _ScriptedClient([
            ChatResponse(
                tool_calls=[ToolCall(id="f1", name="submit", input={})],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            ),
            ChatResponse(
                tool_calls=[ToolCall(id="f2", name="submit", input={})],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            ),
            ChatResponse(
                tool_calls=[ToolCall(id="f3", name="submit", input={})],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            ),
        ])
        res_fail = run_level(
            plugin,
            puzzle,
            c_fail,  # type: ignore[arg-type]
            limits,
            bus,
            0,
            "r1",
            data_dir / "logs",
            data_dir / "replays",
            db,
        )
        assert res_fail.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
        assert res_fail.passed is False
        assert res_fail.steps == 3


# ---------------------------------------------------------------------------
# 4. 3-Tier Generator, Strict Tier Bands, Verification & Renderers
# ---------------------------------------------------------------------------


def test_three_tier_piece_counts_geometry_and_verification() -> None:
    plugin = TangramPlugin()
    tier_primaries: dict[Tier, list[int]] = {"easy": [], "medium": [], "hard": []}

    for tier in ("easy", "medium", "hard"):
        lo, hi = TANGRAM_PRIMARY_BANDS[tier]  # type: ignore[index]
        for idx in range(1, 6):
            p = plugin.generate_puzzle(tier, random.Random(4000 + idx * 19), idx)  # type: ignore[arg-type]
            pieces = p.payload["pieces"]
            target = [(parse_qsqrt2(x), parse_qsqrt2(y)) for x, y in p.payload["target"]]
            hull = convex_hull(target)
            area = polygon_area(target)
            hull_area = polygon_area(hull)

            if tier == "easy":
                assert 4 <= len(pieces) <= 5, f"{p.id}: easy must have 4..5 pieces, got {len(pieces)}"
            else:
                assert len(pieces) == 7 and set(pieces) == set(ALL_PIECE_IDS), (
                    f"{p.id}: {tier} must use all 7 pieces"
                )
            if tier == "medium":
                assert len(target) >= 7
                assert area * 20 < hull_area * 17  # convexity < 0.85
            if tier == "hard":
                assert len(target) <= 6 or area * 20 >= hull_area * 17

            primary = p.difficulty_metrics["primary"]
            assert isinstance(primary, int) and not isinstance(primary, bool)
            assert lo <= primary <= hi, f"{p.id}: primary {primary} outside {lo}..{hi}"
            tier_primaries[tier].append(primary)

            vr = plugin.verify_puzzle(p)
            assert vr.ok is True, vr.errors
            assert verify_witness_budget(plugin, p) == []

    assert max(tier_primaries["easy"]) < min(tier_primaries["medium"])
    assert max(tier_primaries["medium"]) < min(tier_primaries["hard"])

    # Reject tampered hash, out-of-band primary, and bad piece counts for tier
    sample = plugin.generate_puzzle("easy", random.Random(42), 1)
    bad_hash = PuzzleSpec(**{**sample.__dict__, "puzzle_hash": "0" * 64})
    assert plugin.verify_puzzle(bad_hash).ok is False

    bad_prim = PuzzleSpec(
        **{
            **sample.__dict__,
            "difficulty_metrics": {"primary": 2500},
        }
    )
    assert plugin.verify_puzzle(bad_prim).ok is False

    bad_easy = _make_puzzle(list(ALL_PIECE_IDS), _CLASSIC_SQUARE_TARGET, _CLASSIC_SQUARE_SOLUTION, tier="easy", primary=1070)
    assert plugin.verify_puzzle(bad_easy).ok is False


def test_render_ascii_rich_snapshot_and_deadline_mono() -> None:
    plugin = TangramPlugin()
    p = plugin.generate_puzzle("easy", random.Random(77), 1)
    inst = plugin.create_instance(p)

    ascii_str = inst.render_ascii()
    assert "Target" in ascii_str
    assert "Required" in ascii_str

    console = Console(force_terminal=True, width=100, record=True)
    with console.capture() as cap:
        console.print(tangram_to_rich(TangramGame(p.payload["pieces"], p.payload["target"])), end="")
    assert cap.get().strip()

    snap = inst.snapshot(reveal_secret=False)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "tangram"
    assert isinstance(snap["state"]["target_xy"], list)
    assert snap["state"]["required_pieces"] == p.payload["pieces"]
    assert snap["state"]["placed"] == []
    assert snap["state"]["submits_used"] == 0
    assert snap["state"]["max_submits"] == 3
    assert snap["meta"] == {
        "placed_count": 0,
        "required_count": len(p.payload["pieces"]),
        "total_steps": 0,
        "solved": False,
        "failed": False,
    }
    assert snap["anim_hint"] == {"type": "idle"}
    assert inst.public_secret_truth() is None

    # Witness place + submit emits expected anim_hints
    place_call = p.witness["tool_calls"][0]
    out_p = inst.apply_tool_call(
        "place",
        place_call["arguments"],
        StepBudget(remaining_steps=120, remaining_calls=60, max_batch_size=7),
    )
    assert out_p.valid is True
    assert out_p.frames[-1]["anim_hint"]["type"] == "place"
    assert len(out_p.frames[-1]["state"]["placed"]) == len(p.payload["pieces"])

    out_s = inst.apply_tool_call(
        "submit",
        {},
        StepBudget(remaining_steps=110, remaining_calls=59, max_batch_size=7),
    )
    assert out_s.terminal == TerminalReason.SOLVED
    assert out_s.frames[-1]["anim_hint"]["type"] == "submit_pass"

    built = build_tangram_snapshot(
        TangramGame(p.payload["pieces"], p.payload["target"]),
        total_steps=3,
    )
    assert built["meta"]["total_steps"] == 3

    # Expired deadline_mono raises TimeoutError
    try:
        plugin.generate_puzzle(
            "medium", random.Random(1), 1, deadline_mono=time.monotonic() - 1.0
        )
    except TimeoutError:
        pass
    else:
        raise AssertionError("Expected TimeoutError on expired deadline_mono.")


def test_generate_15_tangram_suite_under_budget(tmp_path: Path) -> None:
    reg = GameRegistry().discover_builtins()
    assert "tangram" in reg

    target = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        reg,
        target,
        suite_type="custom",
        games=["tangram"],
        per_tier=5,
        seed=20261205,
        per_puzzle_timeout_sec=15.0,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, f"15-puzzle Tangram suite generation took {elapsed:.2f}s >= 5.0s"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=target,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["tangram"], verify_hash=True)
    errors = verify_suite(reg, loaded, require_official_counts=True)
    assert errors == []

    puzzles = loaded.puzzles_by_game["tangram"]
    assert len(puzzles) == 15
    hashes = {pz.puzzle_hash for pz in puzzles}
    assert len(hashes) == 15, "Expected 15 distinct Tangram puzzles!"

    easy_counts = {len(pz.payload["pieces"]) for pz in puzzles if pz.tier == "easy"}
    assert easy_counts == {4, 5}, f"Expected both 4- and 5-piece easy puzzles, got {easy_counts}"
