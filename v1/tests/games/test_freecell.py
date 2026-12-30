"""Unit, contract, supermove, auto-foundation, solver, render, and performance tests for puregamebench.games.freecell."""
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
from puregamebench.games.freecell import FreeCellGame, FreeCellPlugin
from puregamebench.games.freecell.render import (
    build_freecell_snapshot,
    freecell_to_rich,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _full_ordered_deck(max_rank: int) -> list[str]:
    ranks = {1: "A", 11: "J", 12: "Q", 13: "K"}
    cards: list[str] = []
    for suit in ("S", "H", "C", "D"):
        for r in range(1, max_rank + 1):
            r_str = ranks.get(r, str(r))
            cards.append(f"{r_str}{suit}")
    return cards


def _make_custom_puzzle(
    columns: list[list[str]],
    *,
    max_rank: int,
    tier: Tier = "easy",
    witness_calls: list[dict[str, Any]] | None = None,
    primary: int | None = None,
    puzzle_id: str | None = None,
) -> PuzzleSpec:
    plugin = FreeCellPlugin()
    payload = {
        "max_rank": max_rank,
        "columns": [list(col) for col in columns],
    }
    calls = witness_calls or [{"name": "auto_move_foundations", "arguments": {}}]
    p_val = primary if primary is not None else (1000 + 4 * max_rank)
    return PuzzleSpec(
        id=puzzle_id or f"freecell-{tier}-99",
        game_id="freecell",
        tier=tier,
        seed=1,
        payload=payload,
        witness={"tool_calls": calls},
        puzzle_hash=compute_puzzle_hash("freecell", payload, plugin.meta.rules_version),
        difficulty_metrics={"primary": p_val},
    )


def _almost_solved_rank1_columns() -> list[list[str]]:
    # 1-rank deck (4 cards: AS, AH, AC, AD)
    return [["AS"], ["AH"], ["AC"], ["AD"], [], [], [], []]


def _two_rank_columns() -> list[list[str]]:
    # 2-rank deck (8 cards): Aces buried under 2s so auto_move_foundations needs reveals or staged moves
    return [
        ["AS", "2S"],
        ["AH", "2H"],
        ["AC", "2C"],
        ["AD", "2D"],
        [],
        [],
        [],
        [],
    ]


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-freecell",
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


def test_freecell_contract_passes() -> None:
    assert_plugin_contract(FreeCellPlugin(), timeout_per_puzzle=15.0)


def test_freecell_engine_uses_stdlib_only() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "freecell"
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
            f"Disallowed non-stdlib import in freecell/engine.py: {mod!r}"
        )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import importlib.util, sys, types",
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games.freecell'):",
                    "    m = types.ModuleType(pkg); m.__path__ = []; sys.modules[pkg] = m",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.freecell.engine', {str(engine_path)!r})",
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
# 2. Review Focus #3: Exact Supermove Capacity & Empty Target Exclusion
# ---------------------------------------------------------------------------


def test_supermove_capacity_excludes_empty_target_column() -> None:
    # 6-rank deck (24 cards), exact permutation of A..6 x {S, H, C, D}.
    cols = [
        ["AS", "6S", "5S", "4H", "3C"],  # C0: tail 3 cards [5S, 4H, 3C] form alternating run; 6S->5S breaks color
        ["AH", "2H", "3H", "6H"],        # C1: tip 6H (can take 5S..3C when capacity >= 3)
        ["AC", "2C", "5C", "4C"],        # C2: after 4C->F0, tip is 5C (can take [4H, 3C] when capacity >= 2)
        ["AD", "2D", "3D", "4D"],        # C3
        ["2S", "3S", "4S"],              # C4
        ["5H", "6D", "5D"],              # C5: after 5D->F3, F3 holds 5D
        ["6C"],                          # C6: tip 6C (black 6, can take red 5D from F3)
        [],                              # C7: empty!
    ]
    game = FreeCellGame(cols, max_rank=6)

    # Occupy all 4 freecells so empty_freecells == 0, while C7 stays empty (1 empty column total).
    game.apply_move("C2", "F0", 1)
    game.apply_move("C3", "F1", 1)
    game.apply_move("C4", "F2", 1)
    game.apply_move("C5", "F3", 1)

    assert game.empty_freecell_count() == 0
    assert game.empty_column_count() == 1
    assert game.empty_column_count(exclude_loc="C7") == 0

    # Moving to NON-empty C1 or C2: empty_non_target_columns = 1 -> max = (1+0) * 2**1 = 2
    assert game.max_supermove_count("C1") == 2
    assert game.max_supermove_count("C2") == 2
    err_3 = game.validate_move("C0", "C1", count=3)
    assert err_3 is not None and (
        "capacity" in err_3.lower() or "supermove" in err_3.lower() or "max" in err_3.lower()
    )
    assert game.validate_move("C0", "C2", count=2) is None  # [4H, 3C] onto 5C allowed (count=2 <= 2)

    # Crucial bug-trap test: moving count=2 from C0 ([4H, 3C]) into EMPTY C7 MUST BE REJECTED
    # because C7 is excluded as dst -> max = (1+0) * 2**0 = 1!
    assert game.max_supermove_count("C7") == 1
    err_empty_dst = game.validate_move("C0", "C7", count=2)
    assert err_empty_dst is not None

    # Moving count=1 to empty C7 IS allowed
    assert game.validate_move("C0", "C7", count=1) is None

    # Free one freecell (move F3=5D onto C6=6C -> now 1 empty freecell, C7 still empty):
    game.apply_move("F3", "C6", 1)
    assert game.empty_freecell_count() == 1
    # Now to C7 (empty): empty_non_target_columns = 0 -> max = (1+1) * 2**0 = 2
    assert game.max_supermove_count("C7") == 2
    assert game.validate_move("C0", "C7", count=2) is None
    assert game.validate_move("C0", "C7", count=3) is not None
    # Now to non-empty C1 (tip 6H): empty_non_target_columns = 1 (C7) -> max = (1+1) * 2**1 = 4!
    assert game.max_supermove_count("C1") == 4
    # Even with capacity 4, moving 4 cards [6S, 5S, 4H, 3C] fails because 6S->5S is same color!
    assert game.validate_move("C0", "C7", count=4) is not None
    # Move 3-card run [5S, 4H, 3C] onto C1 (tip 6H) succeeds!
    moved = game.apply_move("C0", "C1", count=3)
    assert moved == ["5S", "4H", "3C"]
    assert game.columns[1][-4:] == ["6H", "5S", "4H", "3C"]
    assert game.columns[0] == ["AS", "6S"]

    # Now C0 has [AS, 6S] (non-alternating), capacity to C7 is 2 -> moving count=2 fails sequence check!
    assert game.max_supermove_count("C7") == 2
    err_seq = game.validate_move("C0", "C7", count=2)
    assert err_seq is not None and "sequence" in err_seq.lower()


def test_plugin_rejects_illegal_moves_without_mutation() -> None:
    plugin = FreeCellPlugin()
    cols = [
        ["AS", "6S", "5S", "4H", "3C"],
        ["AH", "2H", "3H", "6H"],
        ["AC", "2C", "4C", "5C"],
        ["AD", "2D", "3D", "4D"],
        ["2S", "3S", "4S"],
        ["5H", "6C", "5D"],
        ["6D"],
        [],
    ]
    puzzle = _make_custom_puzzle(cols, max_rank=6, tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=150, remaining_calls=80, max_batch_size=20)

    # Fill 4 freecells
    prep = inst.apply_tool_call(
        "move",
        {
            "moves": [
                {"src": "C2", "dst": "F0"},
                {"src": "C3", "dst": "F1"},
                {"src": "C4", "dst": "F2"},
                {"src": "C5", "dst": "F3"},
            ]
        },
        budget,
    )
    assert prep.valid is True
    assert prep.steps_delta == 4
    before = copy.deepcopy(inst.snapshot())

    illegal_cases = [
        # Supermove into empty C7 with count=2 when max_supermove("C7")==1
        [{"src": "C0", "dst": "C7", "count": 2}],
        # Supermove 3 cards to non-empty C1 when max_supermove("C1")==2
        [{"src": "C0", "dst": "C1", "count": 3}],
        # Non-alternating sequence in C0: [6S, 5S, 4H, 3C] (6S and 5S both black!)
        [{"src": "C0", "dst": "C7", "count": 4}],
        # Moving to occupied freecell
        [{"src": "C0", "dst": "F0", "count": 1}],
        # Moving count > 1 to freecell
        [{"src": "C0", "dst": "F0", "count": 2}],
        # Moving non-Ace (3C) to empty foundation H0
        [{"src": "C0", "dst": "H0"}],
        # Moving from empty column C7
        [{"src": "C7", "dst": "C1"}],
        # Wrong color/rank onto C1 (3C onto 6H)
        [{"src": "C0", "dst": "C1"}],
    ]
    for moves in illegal_cases:
        out = inst.apply_tool_call("move", {"moves": moves}, budget)
        assert out.valid is False, f"Expected valid=False for {moves}"
        assert out.steps_delta == 0
        assert out.terminal is None
        assert inst.snapshot() == before

    # Verify moving FROM foundation H0 is disallowed, plus wrong suit/rank onto H0
    cols2 = [
        ["AH", "AS"],
        ["3S", "3H"],
        ["AD", "3D"],
        ["2S", "3C"],
        ["2H"],
        ["2C"],
        ["2D"],
        ["AC"],
    ]
    p2 = _make_custom_puzzle(cols2, max_rank=3, tier="easy")
    inst2 = plugin.create_instance(p2)
    out_ace = inst2.apply_tool_call("move", {"moves": [{"src": "C0", "dst": "H0"}]}, budget)
    assert out_ace.valid is True
    before2 = copy.deepcopy(inst2.snapshot())
    for bad_h_moves in (
        [{"src": "H0", "dst": "C7"}],           # moving FROM foundation
        [{"src": "C0", "dst": "H0"}],           # AH (wrong suit) onto H0 holding AS
        [{"src": "C7", "dst": "H0"}],           # AC (wrong suit) onto H0 holding AS
        [{"src": "C1", "dst": "H0"}],           # 3H (wrong suit + rank) onto H0 holding AS
        [{"src": "C3", "dst": "H0", "count": 2}],  # count > 1 to foundation
    ):
        out_bad_h = inst2.apply_tool_call("move", {"moves": bad_h_moves}, budget)
        assert out_bad_h.valid is False
        assert out_bad_h.steps_delta == 0
        assert inst2.snapshot() == before2


# ---------------------------------------------------------------------------
# 3. Review Focus #3 / D7: NO Implicit Auto-Move + Explicit auto_move_foundations
# ---------------------------------------------------------------------------


def test_no_implicit_auto_move_to_foundations_on_move() -> None:
    plugin = FreeCellPlugin()
    # Expose AS, AC, AD immediately on C1, C2, C3, and expose AH after moving 2S off C0
    cols = [
        ["AH", "2S"],
        ["AS"],
        ["AC"],
        ["AD"],
        ["2H"],
        ["2C"],
        ["2D"],
        [],
    ]
    puzzle = _make_custom_puzzle(cols, max_rank=2, tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=150, remaining_calls=80, max_batch_size=20)

    # Move 2S to F0 -> exposes AH, plus AS/AC/AD are all exposed!
    # NONE of them may be silently moved to H0..H3!
    out1 = inst.apply_tool_call("move", {"moves": [{"src": "C0", "dst": "F0"}]}, budget)
    assert out1.valid is True
    assert out1.steps_delta == 1
    snap1 = inst.snapshot()
    assert snap1["state"]["foundations"] == [[], [], [], []]
    assert snap1["meta"]["foundation_count"] == 0

    # Even manually moving AS -> H0 must NOT silently cascade AH, AC, AD, 2S, ...
    out2 = inst.apply_tool_call("move", {"moves": [{"src": "C1", "dst": "H0"}]}, budget)
    assert out2.valid is True
    assert out2.steps_delta == 1
    snap2 = inst.snapshot()
    assert snap2["state"]["foundations"] == [["AS"], [], [], []]
    assert snap2["meta"]["foundation_count"] == 1


def test_explicit_auto_move_foundations_cascades_safe_only_and_respects_budget() -> None:
    plugin = FreeCellPlugin()
    # 4-rank deck (16 cards):
    # Expose AS, 2S, 3S, 4S, AH, AC, AD, 2H, 2C, 2D (some buried under safe cards).
    # Keep 3C buried under 4S? Let's craft so 4S is exposed while 3H is NOT on foundation (only AH, 2H, AD, 2D max -> min_opp=2):
    # With H=2, D=2, 3S IS safe (3 <= 2+1), while 4S is NOT safe (4 > 2+1)!
    cols = [
        ["AS"],
        ["2S"],
        ["AH"],
        ["AD"],
        ["2H", "3S"],       # 3S on top, 2H underneath
        ["2D", "4S"],       # 4S on top, 2D underneath -> initially 4S blocks 2D, wait! If 2D is buried, min_opp = 1 -> 3S is NOT safe!
        ["3H", "3C", "3D"],
        ["4H", "4C", "4D"],
    ]
    # Better setup so min_opp=2 happens during cascade, while 4S stays unsafe:
    cols = [
        ["3S", "2S", "AS"],  # C0: AS -> 2S safe immediately; 3S waits until H>=2 and D>=2!
        ["2H", "AH"],        # C1: AH, 2H safe
        ["2D", "AD"],        # C2: AD, 2D safe -> once 2H and 2D land, 3S becomes safe too!
        ["AC"],              # C3: AC safe
        ["4H", "4S"],        # C4: 4S exposed -> UNSAFE because H=2, D=2 (min_opp=2, 4 > 3)!
        ["3C", "2C"],        # C5: 2C safe, 3C unsafe (Wait: if H=2, D=2, 3C IS safe too! Put 3C under 4C)
        ["4C", "3H"],        # C6: 3H exposed -> unsafe if S/C min_opp < 2; wait if 2S and 2C are on foundations, 3H IS safe!
        ["4D", "3D"],        # C7: 3D exposed
    ]
    # Let's make 4S genuinely unsafe by holding 3H/3D? No, 4S only checks min(H, D) >= 3! Since 3H and 3D are both exposed here,
    # if 2S and 2C are on foundations, 3H and 3D would also auto-move, making min(H, D)=3 so 4S WOULD become safe!
    # To block 3H so min(H, D) stays 2: bury 3H under 4H!
    cols = [
        ["3S", "2S", "AS"],  # C0: AS, 2S, then 3S (once H=2, D=2)
        ["2H", "AH"],        # C1: AH, 2H
        ["2D", "AD"],        # C2: AD, 2D
        ["AC"],              # C3: AC
        ["2C", "4S"],        # C4: 4S exposed on top of 2C -> 4S is UNSAFE (min(H,D) <= 2 since 3H is buried)!
        ["3H", "4H"],        # C5: 4H blocks 3H -> H stays at 2!
        ["3C", "4C"],        # C6: 4C blocks 3C -> C stays at 1!
        ["3D", "4D"],        # C7: 4D blocks 3D -> D stays at 2!
    ]
    puzzle = _make_custom_puzzle(cols, max_rank=4, tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=150, remaining_calls=80, max_batch_size=20)

    out = inst.apply_tool_call("auto_move_foundations", {}, budget)
    assert out.valid is True
    assert out.terminal is None
    # Expected moved cards: AS, 2S, AH, 2H, AD, 2D, AC, and then 3S (8 cards)!
    # 4S, 4H, 4C, 4D must stay in C4..C7!
    assert out.steps_delta == 8
    assert len(out.frames) == 8
    for frame in out.frames:
        assert frame["anim_hint"]["type"] == "move_cards"
        assert len(frame["anim_hint"]["cards"]) == 1
        assert frame["anim_hint"]["dst"].startswith("H")

    snap = inst.snapshot()
    assert snap["meta"]["foundation_count"] == 8
    assert snap["meta"]["total_steps"] == 8
    assert snap["state"]["columns"][4] == ["2C", "4S"]
    assert snap["state"]["columns"][0] == []

    # Calling auto_move_foundations again when no safe cards exist -> valid no-op (0 steps)
    out_noop = inst.apply_tool_call("auto_move_foundations", {}, budget)
    assert out_noop.valid is True
    assert out_noop.steps_delta == 0
    assert out_noop.terminal is None
    assert inst.snapshot() == snap

    # Test StepBudget capping + SOLVED priority on exact last allowed step!
    p_solve = _make_custom_puzzle(_almost_solved_rank1_columns(), max_rank=1, tier="easy")
    inst_cap = plugin.create_instance(p_solve)
    out_cap = inst_cap.apply_tool_call(
        "auto_move_foundations",
        {},
        StepBudget(remaining_steps=2, remaining_calls=5, max_batch_size=20),
    )
    assert out_cap.valid is True
    assert out_cap.steps_delta == 2
    assert out_cap.terminal is None
    assert len(out_cap.frames) == 2

    out_win = inst_cap.apply_tool_call(
        "auto_move_foundations",
        {},
        StepBudget(remaining_steps=2, remaining_calls=0, max_batch_size=20),
    )
    assert out_win.valid is True
    assert out_win.steps_delta == 2
    assert out_win.terminal == TerminalReason.SOLVED
    assert inst_cap.snapshot()["meta"]["solved"] is True


# ---------------------------------------------------------------------------
# 4. Upfront Input Validation & Mid-Batch Stop Behavior
# ---------------------------------------------------------------------------


def test_upfront_validation_and_mid_batch_stop() -> None:
    plugin = FreeCellPlugin()
    puzzle = _make_custom_puzzle(_two_rank_columns(), max_rank=2, tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=150, remaining_calls=80, max_batch_size=20)
    before = copy.deepcopy(inst.snapshot())

    bad_calls: list[tuple[str, Any]] = [
        ("unknown_tool", {}),
        ("move", {}),
        ("move", {"moves": []}),
        ("move", {"moves": "C0->F0"}),
        ("move", {"moves": [{"src": "C0", "dst": "F0"}], "extra": 1}),
        ("move", {"moves": [{"src": "C0", "dst": "F0", "count": True}]}),
        ("move", {"moves": [{"src": "C0", "dst": "F0", "count": False}]}),
        ("move", {"moves": [{"src": "C0", "dst": "F0", "count": 0}]}),
        ("move", {"moves": [{"src": "C0", "dst": "F0", "count": None}]}),
        ("move", {"moves": [{"src": "C8", "dst": "F0"}]}),
        ("move", {"moves": [{"src": "C0", "dst": "F4"}]}),
        ("move", {"moves": [{"src": "C0", "dst": "C0"}]}),
        ("move", {"moves": [{"src": "H0", "dst": "F0"}]}),
        ("move", {"moves": [{"src": "C0", "dst": "F0"}] * 21}),
        ("auto_move_foundations", {"unexpected": 1}),
    ]
    for name, args in bad_calls:
        out = inst.apply_tool_call(name, args, budget)
        assert out.valid is False, f"Expected valid=False for {name}({args})"
        assert out.steps_delta == 0
        assert out.terminal is None
        assert inst.snapshot() == before

    # Mid-batch failure: move[0] valid (2S -> F0), move[1] invalid (2H -> F0 occupied),
    # move[2] valid (2C -> F1) MUST NOT execute!
    out_mid = inst.apply_tool_call(
        "move",
        {
            "moves": [
                {"src": "C0", "dst": "F0"},
                {"src": "C1", "dst": "F0"},  # F0 is now occupied!
                {"src": "C2", "dst": "F1"},  # trailing valid move must NOT execute!
            ]
        },
        budget,
    )
    assert out_mid.valid is False
    assert out_mid.steps_delta == 1
    assert len(out_mid.frames) == 1
    assert "move[1]" in out_mid.feedback.lower() or "1" in out_mid.feedback
    snap_mid = inst.snapshot()
    assert snap_mid["state"]["freecells"] == ["2S", None, None, None]
    assert snap_mid["state"]["columns"][2] == ["AC", "2C"]

    # Zero remaining_steps rejected upfront with no mutation
    out_zero = inst.apply_tool_call(
        "move",
        {"moves": [{"src": "C1", "dst": "F1"}]},
        StepBudget(remaining_steps=0, remaining_calls=5, max_batch_size=20),
    )
    assert out_zero.valid is False
    assert out_zero.steps_delta == 0
    assert inst.snapshot() == snap_mid

    # Mid-batch step budget cap on move(): 3 valid moves with remaining_steps=2 executes first 2
    out_cap = inst.apply_tool_call(
        "move",
        {
            "moves": [
                {"src": "C1", "dst": "F1"},
                {"src": "C2", "dst": "F2"},
                {"src": "C3", "dst": "F3"},
            ]
        },
        StepBudget(remaining_steps=2, remaining_calls=5, max_batch_size=20),
    )
    assert out_cap.valid is True
    assert out_cap.steps_delta == 2
    assert out_cap.terminal is None
    assert len(out_cap.frames) == 2
    assert inst.snapshot()["state"]["freecells"] == ["2S", "2H", "2C", None]


def test_step_budget_last_step_solve_and_tools_deepcopy() -> None:
    plugin = FreeCellPlugin()
    p = _make_custom_puzzle(_almost_solved_rank1_columns(), max_rank=1, tier="easy")
    inst = plugin.create_instance(p)

    t1 = inst.tools()
    t1[0]["name"] = "tampered"
    t1[0]["parameters"]["properties"]["moves"]["maxItems"] = 1
    t2 = inst.tools()
    assert [t["name"] for t in t2] == ["move", "auto_move_foundations"]
    assert t2[0]["parameters"]["properties"]["moves"]["maxItems"] == 20

    # Solve in 4 moves, with exact remaining_steps=4 and trailing move that must NOT execute
    out = inst.apply_tool_call(
        "move",
        {
            "moves": [
                {"src": "C0", "dst": "H0"},
                {"src": "C1", "dst": "H1"},
                {"src": "C2", "dst": "H2"},
                {"src": "C3", "dst": "H3"},
                {"src": "C4", "dst": "F0"},  # invalid trailing move after solve — ignored!
            ]
        },
        StepBudget(remaining_steps=4, remaining_calls=0, max_batch_size=20),
    )
    assert out.valid is True
    assert out.steps_delta == 4
    assert out.terminal == TerminalReason.SOLVED
    assert len(out.frames) == 4
    assert inst.snapshot()["meta"]["solved"] is True

    # Calling tools after SOLVED is rejected without mutation
    post_solve = inst.apply_tool_call(
        "auto_move_foundations",
        {},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=20),
    )
    assert post_solve.valid is False
    assert post_solve.steps_delta == 0


def test_freecell_runner_last_step_solve_and_out_of_steps(tmp_path: Path) -> None:
    plugin = FreeCellPlugin()
    puzzle = _make_custom_puzzle(_almost_solved_rank1_columns(), max_rank=1, tier="easy")
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=4,
        max_batch_size=20,
        max_chances=1,
    )
    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch("b1", suite_type="custom", suite_id="c1", games=["freecell"], models=["m"])
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="freecell",
            model="mock-freecell",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="c1",
            expected_count=2,
        )

        # Solve on exact last step (4 == max_steps) -> SOLVED wins over OUT_OF_STEPS
        c_win = _ScriptedClient([
            ChatResponse(
                tool_calls=[ToolCall(id="w1", name="auto_move_foundations", input={})],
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
        assert res_win.steps == 4

        # Shuffle 4 times without touching foundations -> OUT_OF_STEPS
        c_lose = _ScriptedClient([
            ChatResponse(
                tool_calls=[
                    ToolCall(
                        id="l1",
                        name="move",
                        input={
                            "moves": [
                                {"src": "C0", "dst": "F0"},
                                {"src": "C1", "dst": "F1"},
                                {"src": "C2", "dst": "F2"},
                                {"src": "C3", "dst": "F3"},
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
        assert res_lose.steps == 4


# ---------------------------------------------------------------------------
# 5. 3-Tier Deal Sizes (24 / 36 / 52), Generator, Verifier & Render
# ---------------------------------------------------------------------------


def test_three_tier_deals_24_36_52_and_verify_puzzle() -> None:
    plugin = FreeCellPlugin()
    expected = {
        "easy": (6, 24, 1000, 1999),
        "medium": (9, 36, 2000, 2999),
        "hard": (13, 52, 3000, 3999),
    }
    for tier, (exp_rank, exp_cards, lo, hi) in expected.items():
        p = plugin.generate_puzzle(tier, random.Random(2026 + exp_rank), 1)  # type: ignore[arg-type]
        assert p.payload["max_rank"] == exp_rank
        cols = p.payload["columns"]
        assert len(cols) == 8
        all_cards = [card for col in cols for card in col]
        assert len(all_cards) == exp_cards
        assert set(all_cards) == set(_full_ordered_deck(exp_rank))
        primary = p.difficulty_metrics["primary"]
        assert lo <= primary <= hi
        vr = plugin.verify_puzzle(p)
        assert vr.ok is True, vr.errors
        assert verify_witness_budget(plugin, p) == []

        # Tamper hash -> rejected
        bad_hash = PuzzleSpec(**{**p.__dict__, "puzzle_hash": "0" * 64})
        assert plugin.verify_puzzle(bad_hash).ok is False

        # Tamper primary -> rejected
        bad_prim = PuzzleSpec(
            **{**p.__dict__, "difficulty_metrics": {**p.difficulty_metrics, "primary": lo - 1}}
        )
        assert plugin.verify_puzzle(bad_prim).ok is False

        # Tamper witness -> rejected
        bad_witness = PuzzleSpec(
            **{
                **p.__dict__,
                "witness": {"tool_calls": [{"name": "move", "arguments": {"moves": [{"src": "C0", "dst": "F0"}]}}]},
            }
        )
        assert plugin.verify_puzzle(bad_witness).ok is False

    # Reject duplicate/missing cards in verify_puzzle
    bad_cols = [["AS", "AS"], ["AC"], ["AD"], ["2S"], ["2H"], ["2C"], ["2D"], []]
    p_dup = PuzzleSpec(
        id="freecell-easy-bad",
        game_id="freecell",
        tier="easy",
        seed=1,
        payload={"max_rank": 6, "columns": bad_cols},
        witness={"tool_calls": [{"name": "auto_move_foundations", "arguments": {}}]},
        puzzle_hash=compute_puzzle_hash(
            "freecell", {"max_rank": 6, "columns": bad_cols}, plugin.meta.rules_version
        ),
        difficulty_metrics={"primary": 1024},
    )
    vr_dup = plugin.verify_puzzle(p_dup)
    assert isinstance(vr_dup, VerifyResult) and vr_dup.ok is False


def test_render_snapshot_schema_and_deadline_mono() -> None:
    plugin = FreeCellPlugin()
    cols = _two_rank_columns()
    puzzle = _make_custom_puzzle(cols, max_rank=2, tier="easy")
    inst = plugin.create_instance(puzzle)

    assert inst.public_secret_truth() is None
    snap = inst.snapshot()
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "freecell"
    assert set(snap["state"].keys()) == {"max_rank", "freecells", "foundations", "columns"}
    assert set(snap["meta"].keys()) == {"foundation_count", "total_cards", "total_steps", "solved"}
    assert snap["state"]["max_rank"] == 2
    assert snap["state"]["freecells"] == [None, None, None, None]
    assert snap["state"]["foundations"] == [[], [], [], []]
    assert len(snap["state"]["columns"]) == 8
    assert snap["meta"] == {
        "foundation_count": 0,
        "total_cards": 8,
        "total_steps": 0,
        "solved": False,
    }
    assert snap["anim_hint"] == {"type": "idle"}

    ascii_str = inst.render_ascii()
    assert "F0" in ascii_str and "H0" in ascii_str and "C0" in ascii_str
    assert "2S" in ascii_str and "AS" in ascii_str

    rich_obj = freecell_to_rich(FreeCellGame(cols, max_rank=2))
    console = Console(force_terminal=True, width=100, record=True)
    with console.capture() as cap:
        console.print(rich_obj, end="")
    assert "2S" in cap.get()

    out = inst.apply_tool_call(
        "move",
        {"moves": [{"src": "C0", "dst": "F0"}]},
        StepBudget(remaining_steps=150, remaining_calls=80, max_batch_size=20),
    )
    assert len(out.frames) == 1
    assert out.frames[0]["anim_hint"] == {
        "type": "move_cards",
        "cards": ["2S"],
        "src": "C0",
        "dst": "F0",
    }

    built = build_freecell_snapshot(FreeCellGame(cols, max_rank=2), total_steps=3)
    assert built["meta"]["total_steps"] == 3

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


def test_generate_27_freecell_suite_under_budget(tmp_path: Path) -> None:
    registry = GameRegistry().discover_builtins()
    assert "freecell" in registry

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        registry,
        custom_dir,
        suite_type="custom",
        games=["freecell"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, f"15-puzzle single-process generation took {elapsed:.2f}s (target < 5s)"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["freecell"], verify_hash=True)
    assert len(loaded.puzzles_by_game["freecell"]) == 15
    assert verify_suite(registry, loaded, require_official_counts=True) == []
