"""Unit, contract, engine guard, reverse-jump generator, render, and suite tests for pegs."""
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
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    Tier,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.core.runner import run_level
from puregamebench.games.pegs import (
    CELL_EMPTY,
    CELL_PEG,
    CELL_VOID,
    DIRECTIONS,
    PegsGame,
    PegsPlugin,
)
from puregamebench.games.pegs.generator import (
    BOARD_VARIANTS,
    PEGS_TIER_SPECS,
    chunk_moves_to_tool_calls,
    compute_pegs_primary,
    make_variant_grid,
)
from puregamebench.games.pegs.render import (
    build_pegs_snapshot,
    pegs_to_rich,
    render_pegs_ascii,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import read_replay
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _render_rich_str(renderable: Any) -> str:
    console = Console(force_terminal=True, width=120, record=True)
    with console.capture() as cap:
        console.print(renderable, end="")
    return cap.get()


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-pegs",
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


def _make_custom_pegs_puzzle(
    grid: list[list[str]],
    target: list[int],
    moves: list[dict[str, Any]],
    *,
    variant: str = "cross_5x5",
    tier: Tier = "easy",
    primary: int | None = None,
    puzzle_id: str | None = None,
    witness_key: str = "arguments",
    max_batch_size: int = 35,
) -> PuzzleSpec:
    plugin = PegsPlugin()
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    game = PegsGame(rows, cols, grid, target, variant=variant)
    k_steps = game.peg_count() - 1
    p_val = (
        compute_pegs_primary(tier, game.hole_count, k_steps)
        if primary is None
        else primary
    )
    payload = {
        "rows": rows,
        "cols": cols,
        "variant": variant,
        "grid": [list(r) for r in grid],
        "target": list(target),
    }
    tool_calls = chunk_moves_to_tool_calls(
        moves, max_batch_size=max_batch_size, args_key=witness_key
    )
    return PuzzleSpec(
        id=puzzle_id or f"pegs-{tier}-99",
        game_id="pegs",
        tier=tier,
        seed=1,
        payload=payload,
        witness={
            "solution_steps": len(moves),
            "moves": [dict(m) for m in moves],
            "tool_calls": tool_calls,
        },
        puzzle_hash=compute_puzzle_hash("pegs", payload, plugin.meta.rules_version),
        difficulty_metrics={
            "primary": p_val,
            "rows": rows,
            "cols": cols,
            "variant": variant,
            "hole_count": game.hole_count,
            "initial_peg_count": game.peg_count(),
            "solution_steps": k_steps,
        },
    )


# ---------------------------------------------------------------------------
# 1. Shared Game Contract, Metadata, & Pure-Python Engine Import Boundary
# ---------------------------------------------------------------------------


def test_pegs_contract_passes() -> None:
    assert_plugin_contract(PegsPlugin(), timeout_per_puzzle=15.0)


def test_pegs_plugin_metadata_and_tools_isolation() -> None:
    plugin = PegsPlugin()
    assert plugin.meta.id == "pegs"
    assert plugin.meta.phase == 4
    assert plugin.meta.rules_version == "1.0"
    assert plugin.meta.has_hidden_state is False

    puzzle = plugin.generate_puzzle("easy", random.Random(42), 1)
    inst = plugin.create_instance(puzzle)
    assert inst.fixed_initial_context() is True
    assert inst.public_secret_truth() is None

    t1 = inst.tools()
    assert [t["name"] for t in t1] == ["jump"]
    t1[0]["name"] = "MUTATED"
    t1[0]["parameters"]["properties"]["moves"]["maxItems"] = 999
    t2 = inst.tools()
    assert t2[0]["name"] == "jump"
    assert t2[0]["parameters"]["properties"]["moves"]["maxItems"] == plugin.meta.default_limits["easy"].max_batch_size


def test_pegs_engine_uses_only_stdlib() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "pegs"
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
            f"Disallowed non-stdlib import in pegs/engine.py: {mod!r}"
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
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games.pegs'):",
                    "    m = types.ModuleType(pkg); m.__path__ = [str(root_src / pkg.replace('.', '/'))]; sys.modules[pkg] = m",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.pegs.engine', {str(engine_path)!r})",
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
# 2. Review Focus #3: Engine Guards & Atomic Jump Rejections
# ---------------------------------------------------------------------------


def test_engine_constructor_and_method_bounds_guards() -> None:
    grid = make_variant_grid("cross_5x5")
    grid[2][2] = CELL_PEG
    grid[2][3] = CELL_PEG
    game = PegsGame(5, 5, grid, [2, 4], variant="cross_5x5")
    assert game.cell(0, 0) == CELL_VOID
    assert game.cell(2, 2) == CELL_PEG
    assert game.cell(2, 4) == CELL_EMPTY
    assert game.is_playable(0, 0) is False
    assert game.is_playable(2, 2) is True

    bad_ctor_args: list[tuple[Any, ...]] = [
        (0, 5, grid, [2, 2], "cross_5x5"),
        (True, 5, grid, [2, 2], "cross_5x5"),
        (5, False, grid, [2, 2], "cross_5x5"),
        (5, 5, grid[:4], [2, 2], "cross_5x5"),
        (5, 5, [[CELL_EMPTY] * 4 for _ in range(5)], [2, 2], "cross_5x5"),
        (5, 5, [[CELL_EMPTY if (r, c) != (0, 0) else "invalid" for c in range(5)] for r in range(5)], [2, 2], "cross_5x5"),
        (5, 5, grid, [0, 0], "cross_5x5"),  # target on void cell!
        (5, 5, grid, [-1, 2], "cross_5x5"),  # target OOB
        (5, 5, grid, [True, 2], "cross_5x5"),  # bool target coord
        (5, 5, grid, [2], "cross_5x5"),
        (5, 5, grid, [2, 2], ""),
    ]
    for args in bad_ctor_args:
        try:
            PegsGame(*args)
            raise AssertionError(f"Expected ValueError for PegsGame{args!r}")
        except ValueError:
            pass

    for r, c in ((-1, 2), (5, 2), (2, -1), (2, 5), (True, 2), (2, False), ("2", 2)):
        for fn in (game.cell, game.is_playable):
            try:
                fn(r, c)  # type: ignore[arg-type]
                raise AssertionError(f"Expected ValueError for {fn.__name__}({r!r}, {c!r})")
            except ValueError:
                pass
        try:
            game.apply_jump(r, c, "R")  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for apply_jump({r!r}, {c!r}, 'R')")
        except ValueError:
            pass

    for bad_dir in ("u", "UL", "NE", "", None, 123):
        try:
            game.apply_jump(2, 2, bad_dir)  # type: ignore[arg-type]
            raise AssertionError(f"Expected ValueError for apply_jump(2, 2, {bad_dir!r})")
        except ValueError:
            pass


def test_jump_tool_rejects_all_invalid_cases_atomically() -> None:
    plugin = PegsPlugin()
    # 5x5 cross board crafted to hit every invalid jump failure mode:
    # - (0,0) is void
    # - (0,1) peg, (0,2) empty, (0,3) peg -> jumping from (0,1) R jumps over empty; jumping from (0,1) L lands OOB
    # - (1,0) peg, (1,1) empty
    # - (2,0) peg, (1,0) peg -> jumping (2,0) U lands on void (0,0)!
    # - (2,1) peg, (2,2) peg, (2,3) peg -> jumping (2,1) R lands on occupied peg (2,3)!
    # - (1,2) peg, (0,2) peg -> jumping (1,2) U lands OOB (-1,2)!
    # - (0,1) L: mid=(0,0) void, end=(0,-1) OOB; (1,0) U: mid=(0,0) void, end=(-1,0) OOB
    # - (3,0) peg, (2,0) peg -> wait, (1,0) is peg so (3,0) U lands on peg; (4,1) peg -> (4,1) L lands on void (4,0)? Wait (4,0) void! Let's make (4,2) peg, (4,1) peg -> (4,2) L lands on void (4,0)!
    grid = make_variant_grid("cross_5x5")
    grid[0][1] = CELL_PEG
    grid[0][2] = CELL_EMPTY
    grid[0][3] = CELL_PEG
    grid[1][0] = CELL_PEG
    grid[1][2] = CELL_PEG
    grid[2][0] = CELL_PEG
    grid[2][1] = CELL_PEG
    grid[2][2] = CELL_PEG
    grid[2][3] = CELL_PEG
    grid[3][2] = CELL_PEG
    grid[4][1] = CELL_PEG
    grid[4][2] = CELL_PEG
    # Also ensure at least one valid move exists: (2,3) D -> (3,3) empty? Let's put (3,3) empty, (4,3) empty, wait (2,2) D -> (3,2) peg -> (4,2) peg; (1,2) D -> (2,2) peg -> (3,2) peg... let's place (3,1) peg, (1,1) empty so (3,1) U -> (2,1) peg -> (1,1) empty is valid!
    grid[3][1] = CELL_PEG

    # Dummy witness for creating custom instance
    puzzle = _make_custom_pegs_puzzle(
        grid,
        [2, 2],
        [{"r": 3, "c": 1, "dir": "U"}],
        variant="cross_5x5",
        tier="easy",
    )
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=15, remaining_calls=20, max_batch_size=35)
    before = copy.deepcopy(inst.snapshot(reveal_secret=False))

    invalid_calls: list[tuple[str, dict[str, Any]]] = [
        ("unknown", {"moves": [{"r": 3, "c": 1, "dir": "U"}]}),
        ("jump", {"moves": [{"r": 3, "c": 1, "dir": "U"}], "extra": 1}),
        ("jump", {}),
        ("jump", {"moves": "31U"}),
        ("jump", {"moves": []}),
        ("jump", {"moves": [{"r": 3, "c": 1, "dir": "U"}] * 40}),  # > max_batch_size
        ("jump", {"moves": [{"r": 3, "c": 1}]}),  # missing dir
        ("jump", {"moves": [{"r": 3, "c": 1, "dir": "U", "steps": 1}]}),  # extra key
        ("jump", {"moves": [{"r": True, "c": 1, "dir": "U"}]}),  # bool r
        ("jump", {"moves": [{"r": 3, "c": False, "dir": "U"}]}),  # bool c
        ("jump", {"moves": [{"r": 3.0, "c": 1, "dir": "U"}]}),  # float
        ("jump", {"moves": [{"r": "3", "c": 1, "dir": "U"}]}),  # str
        ("jump", {"moves": [{"r": -1, "c": 1, "dir": "D"}]}),  # OOB start
        ("jump", {"moves": [{"r": 5, "c": 1, "dir": "U"}]}),  # OOB start
        ("jump", {"moves": [{"r": 0, "c": 0, "dir": "R"}]}),  # from void cell
        ("jump", {"moves": [{"r": 1, "c": 1, "dir": "D"}]}),  # from empty hole
        ("jump", {"moves": [{"r": 0, "c": 1, "dir": "R"}]}),  # over empty hole (0,2)
        ("jump", {"moves": [{"r": 1, "c": 0, "dir": "U"}]}),  # over void cell (0,0) & OOB end
        ("jump", {"moves": [{"r": 2, "c": 1, "dir": "R"}]}),  # landing on occupied peg (2,3)
        ("jump", {"moves": [{"r": 2, "c": 0, "dir": "U"}]}),  # landing on void cell (0,0)
        ("jump", {"moves": [{"r": 4, "c": 2, "dir": "L"}]}),  # landing on void cell (4,0)
        ("jump", {"moves": [{"r": 0, "c": 3, "dir": "U"}]}),  # mid OOB (-1,3)
        ("jump", {"moves": [{"r": 1, "c": 2, "dir": "D"}]}),  # landing on occupied (3,2)
        ("jump", {"moves": [{"r": 1, "c": 2, "dir": "R"}]}),  # over empty (1,3)
        # Landing OOB with valid peg mid: (0,2) peg? let's use (0,3) peg, (1,3) empty -> (0,1) L jumps over (0,0) void;
        # Wait: (4,1) peg, (3,1) peg -> (4,1) D goes OOB at mid (5,1), and (3,1) D -> mid (4,1) peg, end (5,1) OOB!
        ("jump", {"moves": [{"r": 3, "c": 1, "dir": "D"}]}),  # landing OOB (5,1)
        # Diagonal & unknown / lowercase directions
        ("jump", {"moves": [{"r": 3, "c": 1, "dir": "UL"}]}),
        ("jump", {"moves": [{"r": 3, "c": 1, "dir": "NE"}]}),
        ("jump", {"moves": [{"r": 3, "c": 1, "dir": "u"}]}),
        ("jump", {"moves": [{"r": 3, "c": 1, "dir": " U"}]}),
        ("jump", {"moves": [{"r": 3, "c": 1, "dir": ""}]}),
        ("jump", {"moves": [{"r": 3, "c": 1, "dir": 123}]}),
        # Atomic multi-move pre-simulation: valid first move, invalid second move -> ZERO mutation!
        (
            "jump",
            {
                "moves": [
                    {"r": 3, "c": 1, "dir": "U"},
                    {"r": 2, "c": 0, "dir": "U"},
                ]
            },
        ),
    ]

    for tool_name, args in invalid_calls:
        out = inst.apply_tool_call(tool_name, args, budget)
        assert out.valid is False, f"Expected invalid for {tool_name}({args})"
        assert out.steps_delta == 0
        assert out.terminal is None
        assert out.frames == []
        assert inst.snapshot(reveal_secret=False) == before, (
            f"State mutated after invalid call {tool_name}({args})"
        )

    # Verify distinct descriptive error messages for each Review Focus #3 failure mode
    specific_checks = [
        ({"moves": [{"r": 0, "c": 0, "dir": "R"}]}, "void"),
        ({"moves": [{"r": 1, "c": 1, "dir": "D"}]}, "empty"),
        ({"moves": [{"r": 0, "c": 1, "dir": "R"}]}, "empty"),
        ({"moves": [{"r": 1, "c": 0, "dir": "U"}]}, "void"),
        ({"moves": [{"r": 2, "c": 1, "dir": "R"}]}, "occupied"),
        ({"moves": [{"r": 2, "c": 0, "dir": "U"}]}, "void"),
        ({"moves": [{"r": 3, "c": 1, "dir": "D"}]}, "out of bounds"),
        ({"moves": [{"r": 3, "c": 1, "dir": "UL"}]}, "strict uppercase"),
        ({"moves": [{"r": 3, "c": 1, "dir": "u"}]}, "strict uppercase"),
    ]
    for args, expected_kw in specific_checks:
        out = inst.apply_tool_call("jump", args, budget)
        assert out.valid is False
        assert expected_kw in out.feedback.lower(), (
            f"Expected {expected_kw!r} in feedback for {args}, got: {out.feedback}"
        )

    # Respect smaller budget.max_batch_size
    out_small_batch = inst.apply_tool_call(
        "jump",
        {"moves": [{"r": 3, "c": 1, "dir": "U"}, {"r": 1, "c": 1, "dir": "R"}]},
        StepBudget(remaining_steps=15, remaining_calls=20, max_batch_size=1),
    )
    assert out_small_batch.valid is False
    assert out_small_batch.steps_delta == 0
    assert inst.snapshot(reveal_secret=False) == before

    # Respect zero remaining_steps
    out_no_steps = inst.apply_tool_call(
        "jump",
        {"moves": [{"r": 3, "c": 1, "dir": "U"}]},
        StepBudget(remaining_steps=0, remaining_calls=20, max_batch_size=35),
    )
    assert out_no_steps.valid is False
    assert out_no_steps.steps_delta == 0
    assert inst.snapshot(reveal_secret=False) == before


# ---------------------------------------------------------------------------
# 3. Terminal Conditions (SOLVED & BOTH DEADLOCK Cases), Early Stop, & Capping
# ---------------------------------------------------------------------------


def test_solved_early_stop_and_post_terminal_guard() -> None:
    plugin = PegsPlugin()
    # 3 pegs -> 2 moves to solve onto target [2, 2]:
    # pegs at (2, 0), (2, 1), (1, 2) -> move 1: (2,0) R -> (2,2); wait then pegs at (2,2) and (1,2) no!
    # Let's place pegs at (0, 2), (1, 2), (2, 1):
    # Wait: (0,2) D -> (2,2) leaves (2,2) & (2,1)? Still wrong, let's work backwards from [2,2]!
    # Reverse from (2,2):
    # rev1: (2,2) L -> (2,2) empty, (2,1) peg, (2,0) peg [fwd: (2,0) R]
    # rev2: (2,0) D -> (2,0) empty, (3,0) peg, (4,0)? void on cross_5x5, so use (2,1) D -> (2,1) empty, (3,1) peg, (4,1) peg [fwd: (4,1) U]
    # Start pegs: (2,0), (3,1), (4,1).
    # Fwd1: (4,1) U -> lands (2,1), removes (3,1). Pegs: (2,0), (2,1).
    # Fwd2: (2,0) R -> lands (2,2), removes (2,1). Pegs: (2,2) == target!
    grid = make_variant_grid("cross_5x5")
    grid[2][0] = CELL_PEG
    grid[3][1] = CELL_PEG
    grid[4][1] = CELL_PEG
    moves = [
        {"r": 4, "c": 1, "dir": "U"},
        {"r": 2, "c": 0, "dir": "R"},
    ]
    puzzle = _make_custom_pegs_puzzle(grid, [2, 2], moves, variant="cross_5x5", tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=15, remaining_calls=20, max_batch_size=35)

    # Pass 3 moves (3rd is trailing after solve, schema-valid) -> stops immediately at 2nd move!
    out = inst.apply_tool_call(
        "jump",
        {"moves": [*moves, {"r": 2, "c": 2, "dir": "L"}]},
        budget,
    )
    assert out.valid is True
    assert out.steps_delta == 2
    assert out.terminal == TerminalReason.SOLVED
    assert len(out.frames) == 2
    assert out.frames[0]["anim_hint"] == {
        "type": "jump",
        "moves": [{"from": [4, 1], "over": [3, 1], "to": [2, 1], "dir": "U"}],
    }
    assert out.frames[1]["anim_hint"] == {
        "type": "jump",
        "moves": [{"from": [2, 0], "over": [2, 1], "to": [2, 2], "dir": "R"}],
    }
    final_snap = inst.snapshot(reveal_secret=False)
    assert final_snap["meta"]["solved"] is True
    assert final_snap["meta"]["deadlock"] is False
    assert final_snap["meta"]["peg_count"] == 1
    assert final_snap["meta"]["legal_move_count"] == 0
    assert final_snap["state"]["grid"][2][2] == CELL_PEG

    # Further calls after SOLVED rejected cleanly
    out_after = inst.apply_tool_call("jump", {"moves": [{"r": 2, "c": 2, "dir": "U"}]}, budget)
    assert out_after.valid is False
    assert out_after.steps_delta == 0


def test_deadlock_two_isolated_pegs() -> None:
    plugin = PegsPlugin()
    # Pegs at (2, 0), (2, 1), and an isolated peg at (4, 3).
    # Jumping (2, 0) R -> lands at (2, 2), leaving 2 isolated pegs: (2, 2) and (4, 3)!
    grid = make_variant_grid("cross_5x5")
    grid[2][0] = CELL_PEG
    grid[2][1] = CELL_PEG
    grid[4][3] = CELL_PEG
    puzzle = _make_custom_pegs_puzzle(
        grid,
        [2, 2],
        [{"r": 2, "c": 0, "dir": "R"}],  # dummy moves for helper
        variant="cross_5x5",
        tier="easy",
    )
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=15, remaining_calls=20, max_batch_size=35)

    # Trailing move included to verify immediate stop upon DEADLOCK
    out = inst.apply_tool_call(
        "jump",
        {"moves": [{"r": 2, "c": 0, "dir": "R"}, {"r": 4, "c": 3, "dir": "U"}]},
        budget,
    )
    assert out.valid is True
    assert out.steps_delta == 1
    assert out.terminal == TerminalReason.DEADLOCK
    assert len(out.frames) == 1
    snap = inst.snapshot(reveal_secret=False)
    assert snap["meta"]["solved"] is False
    assert snap["meta"]["deadlock"] is True
    assert snap["meta"]["peg_count"] == 2
    assert snap["meta"]["legal_move_count"] == 0

    # Calling jump after DEADLOCK rejected cleanly
    out_after = inst.apply_tool_call("jump", {"moves": [{"r": 2, "c": 2, "dir": "L"}]}, budget)
    assert out_after.valid is False
    assert out_after.steps_delta == 0


def test_deadlock_single_peg_stranded_on_non_target_hole() -> None:
    plugin = PegsPlugin()
    # Target is [2, 2], pegs at (2, 0) and (2, 1).
    # Jumping (2, 1) L -> lands at (2, 2)?? No, (2, 1) L goes over (2, 0) -> OOB.
    # Put pegs at (2, 1) and (2, 2), target [0, 2].
    # Jumping (2, 1) R -> lands at (2, 3)! Now peg_count == 1, NOT at target [0, 2] -> DEADLOCK!
    grid = make_variant_grid("cross_5x5")
    grid[2][1] = CELL_PEG
    grid[2][2] = CELL_PEG
    puzzle = _make_custom_pegs_puzzle(
        grid,
        [0, 2],
        [{"r": 2, "c": 1, "dir": "R"}],
        variant="cross_5x5",
        tier="easy",
    )
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=15, remaining_calls=20, max_batch_size=35)

    out = inst.apply_tool_call("jump", {"moves": [{"r": 2, "c": 1, "dir": "R"}]}, budget)
    assert out.valid is True
    assert out.steps_delta == 1
    assert out.terminal == TerminalReason.DEADLOCK
    snap = inst.snapshot(reveal_secret=False)
    assert snap["meta"]["solved"] is False
    assert snap["meta"]["deadlock"] is True
    assert snap["meta"]["peg_count"] == 1
    assert snap["meta"]["legal_move_count"] == 0


def test_batch_step_budget_capping() -> None:
    plugin = PegsPlugin()
    grid = make_variant_grid("cross_5x5")
    grid[2][0] = CELL_PEG
    grid[3][1] = CELL_PEG
    grid[4][1] = CELL_PEG
    moves = [
        {"r": 4, "c": 1, "dir": "U"},
        {"r": 2, "c": 0, "dir": "R"},
    ]
    puzzle = _make_custom_pegs_puzzle(grid, [2, 2], moves, variant="cross_5x5", tier="easy")
    inst = plugin.create_instance(puzzle)

    out = inst.apply_tool_call(
        "jump",
        {"moves": moves},
        StepBudget(remaining_steps=1, remaining_calls=10, max_batch_size=35),
    )
    assert out.valid is True
    assert out.steps_delta == 1
    assert out.terminal is None
    assert len(out.frames) == 1
    assert inst.snapshot(reveal_secret=False)["meta"]["peg_count"] == 2


# ---------------------------------------------------------------------------
# 4. Rendering & Exact Snapshot Schema
# ---------------------------------------------------------------------------


def test_initial_message_ascii_rich_and_snapshot_schema() -> None:
    plugin = PegsPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(101), 1)
    inst = plugin.create_instance(puzzle)

    msg = inst.initial_message()
    ascii_board = inst.render_ascii()
    assert "c:" in ascii_board and "r0" in ascii_board
    assert "o" in ascii_board and ("T" in ascii_board or "O" in ascii_board)
    assert "Legend:" in ascii_board
    assert str(puzzle.payload["target"]) in msg or (
        f"({puzzle.payload['target'][0]}, {puzzle.payload['target'][1]})" in msg
    )
    assert _render_rich_str(inst.render_rich()).strip()

    snap = inst.snapshot(reveal_secret=False)
    assert snap == inst.snapshot(reveal_secret=True)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "pegs"
    assert snap["anim_hint"] == {"type": "idle"}

    state = snap["state"]
    assert set(state.keys()) == {"rows", "cols", "variant", "grid", "target"}
    assert state["rows"] == puzzle.payload["rows"]
    assert state["cols"] == puzzle.payload["cols"]
    assert state["variant"] == puzzle.payload["variant"]
    assert state["target"] == puzzle.payload["target"]

    meta = snap["meta"]
    assert set(meta.keys()) == {
        "peg_count",
        "initial_peg_count",
        "hole_count",
        "legal_move_count",
        "total_steps",
        "solved",
        "deadlock",
    }
    assert meta["total_steps"] == 0
    assert meta["solved"] is False
    assert meta["deadlock"] is False
    assert meta["peg_count"] == meta["initial_peg_count"]
    assert meta["legal_move_count"] >= 1

    # Direct render helpers
    game = PegsGame(
        puzzle.payload["rows"],
        puzzle.payload["cols"],
        puzzle.payload["grid"],
        puzzle.payload["target"],
        variant=puzzle.payload["variant"],
    )
    assert render_pegs_ascii(game) == ascii_board
    assert _render_rich_str(pegs_to_rich(game)).strip()
    assert build_pegs_snapshot(game, total_steps=0) == snap


# ---------------------------------------------------------------------------
# 5. Verification Tampering, Witness Formats, Chunking, Deadlines, & 27-Suite
# ---------------------------------------------------------------------------


def test_verify_puzzle_tampering_witness_input_and_chunking() -> None:
    plugin = PegsPlugin()
    good = plugin.generate_puzzle("easy", random.Random(42), 1)
    assert plugin.verify_puzzle(good).ok is True

    # Witness with "input" instead of "arguments" must verify cleanly
    p_input = copy.deepcopy(good)
    p_input.witness["tool_calls"] = [
        {"name": tc["name"], "input": tc["arguments"]}
        for tc in good.witness["tool_calls"]
    ]
    assert plugin.verify_puzzle(p_input).ok is True

    # Chunking witness moves into multiple tool_calls (e.g. chunk size 3) must verify cleanly
    p_chunked = copy.deepcopy(good)
    p_chunked.witness["tool_calls"] = chunk_moves_to_tool_calls(
        good.witness["moves"], max_batch_size=3
    )
    assert len(p_chunked.witness["tool_calls"]) >= 3
    assert plugin.verify_puzzle(p_chunked).ok is True

    # Non-dict payload must return VerifyResult(ok=False) cleanly without crashing
    bad_payload_type = copy.deepcopy(good)
    bad_payload_type.payload = ["not-a-dict"]  # type: ignore[assignment]
    vr_non_dict = plugin.verify_puzzle(bad_payload_type)
    assert vr_non_dict.ok is False

    # Tampered hash
    bad_hash = copy.deepcopy(good)
    bad_hash.puzzle_hash = "0" * 64
    assert not plugin.verify_puzzle(bad_hash).ok

    # Tampered primary
    bad_primary = copy.deepcopy(good)
    bad_primary.difficulty_metrics["primary"] = 9999
    assert not plugin.verify_puzzle(bad_primary).ok

    # Wrong tier (5x5 marked as hard)
    wrong_tier = copy.deepcopy(good)
    wrong_tier.tier = "hard"
    assert not plugin.verify_puzzle(wrong_tier).ok

    # Already-solved initial board rejected
    solved_grid = make_variant_grid("cross_5x5")
    solved_grid[2][2] = CELL_PEG
    solved_puzzle = _make_custom_pegs_puzzle(
        solved_grid, [2, 2], [{"r": 2, "c": 2, "dir": "U"}], variant="cross_5x5", tier="easy"
    )
    assert not plugin.verify_puzzle(solved_puzzle).ok

    # Already-deadlocked initial board rejected (2 isolated pegs, 0 legal moves)
    dead_grid = make_variant_grid("cross_5x5")
    dead_grid[0][1] = CELL_PEG
    dead_grid[4][3] = CELL_PEG
    dead_puzzle = _make_custom_pegs_puzzle(
        dead_grid, [2, 2], [{"r": 0, "c": 1, "dir": "D"}], variant="cross_5x5", tier="easy"
    )
    assert not plugin.verify_puzzle(dead_puzzle).ok

    # Tampered witness moves rejected
    bad_witness = copy.deepcopy(good)
    bad_witness.witness["tool_calls"] = [
        {"name": "jump", "arguments": {"moves": [{"r": 2, "c": 2, "dir": "U"}]}}
    ]
    assert not plugin.verify_puzzle(bad_witness).ok


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = PegsPlugin()
    expired = time.monotonic() - 1.0
    try:
        plugin.generate_puzzle("easy", random.Random(1), 1, deadline_mono=expired)
        raise AssertionError("Expected TimeoutError on expired deadline_mono")
    except TimeoutError:
        pass


def test_multi_seed_27_generation_and_tier_bands() -> None:
    plugin = PegsPlugin()
    for seed in (20261205, 42, 777, 999, 101):
        puzzles: list[PuzzleSpec] = []
        for offset, tier in ((0, "easy"), (30, "medium"), (60, "hard")):
            for idx in range(1, 10):
                p = plugin.generate_puzzle(tier, random.Random(seed * 100 + offset + idx), idx)
                vr = plugin.verify_puzzle(p)
                assert vr.ok is True, f"seed={seed} {p.id} verify errors: {vr.errors}"
                puzzles.append(p)
        assert len({p.puzzle_hash for p in puzzles}) == 27
        easy_p = [p.difficulty_metrics["primary"] for p in puzzles if p.tier == "easy"]
        med_p = [p.difficulty_metrics["primary"] for p in puzzles if p.tier == "medium"]
        hard_p = [p.difficulty_metrics["primary"] for p in puzzles if p.tier == "hard"]
        assert 1000 <= min(easy_p) <= max(easy_p) <= 1999
        assert 2000 <= min(med_p) <= max(med_p) <= 2999
        assert 3000 <= min(hard_p) <= max(hard_p) <= 3999
        assert max(easy_p) < min(med_p) < max(med_p) < min(hard_p)


def test_generate_15_pegs_suite_under_budget_and_variants(tmp_path: Path) -> None:
    reg = GameRegistry().discover_builtins()
    assert "pegs" in reg

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        reg,
        custom_dir,
        suite_type="custom",
        games=["pegs"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, f"15 pegs puzzles took {elapsed:.2f}s (expected < 5.0s)"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["pegs"], verify_hash=True)
    puzzles = loaded.puzzles_by_game["pegs"]
    assert len(puzzles) == 15

    errors = verify_suite(reg, loaded, require_official_counts=True)
    assert not errors, f"verify_suite failed: {errors}"

    plugin = PegsPlugin()
    by_tier: dict[Tier, list[PuzzleSpec]] = {"easy": [], "medium": [], "hard": []}
    for p in puzzles:
        by_tier[p.tier].append(p)
        assert verify_witness_budget(plugin, p) == []
        k_steps = p.difficulty_metrics["solution_steps"]
        lo_k, hi_k = PEGS_TIER_SPECS[p.tier]["k_range"]
        assert lo_k <= k_steps <= hi_k
        assert p.payload["variant"] in BOARD_VARIANTS
        assert p.payload["variant"] in PEGS_TIER_SPECS[p.tier]["variants"]

    # Hard tier must include both English (33 holes) and European (37 holes) crosses
    hard_variants = {p.payload["variant"] for p in by_tier["hard"]}
    assert hard_variants == {"english_7x7", "european_7x7"}


# ---------------------------------------------------------------------------
# 6. Runner Persistence & Replay Frame Verification (Solved & Deadlock)
# ---------------------------------------------------------------------------


def test_runner_persistence_and_replay_solved_and_deadlock(tmp_path: Path) -> None:
    plugin = PegsPlugin()
    puzzle_solve = plugin.generate_puzzle("easy", random.Random(101), 1)
    limits = plugin.meta.default_limits["easy"]

    # Deadlock puzzle: 1 move leaves 2 isolated pegs
    dead_grid = make_variant_grid("cross_5x5")
    dead_grid[2][0] = CELL_PEG
    dead_grid[2][1] = CELL_PEG
    dead_grid[4][3] = CELL_PEG
    puzzle_dead = _make_custom_pegs_puzzle(
        dead_grid, [2, 2], [{"r": 2, "c": 0, "dir": "R"}], variant="cross_5x5", tier="easy", puzzle_id="pegs-easy-98"
    )

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch(
            "b1", suite_type="custom", suite_id="s1", games=["pegs"], models=["mock-pegs"]
        )
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="pegs",
            model="mock-pegs",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="s1",
            expected_count=2,
        )

        # 1) Solved attempt
        solve_args = puzzle_solve.witness["tool_calls"][0]["arguments"]
        client_solve = _ScriptedClient(
            [
                ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="jump", input=solve_args)],
                    stop_reason="tool_use",
                    text="Executing full reverse-constructed solution.",
                    input_tokens=100,
                    output_tokens=20,
                )
            ]
        )
        res_solve = run_level(
            plugin,
            puzzle_solve,
            client_solve,  # type: ignore[arg-type]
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
        assert res_solve.passed is True
        assert res_solve.terminal == TerminalReason.SOLVED
        assert res_solve.secret_truth is None
        replay_s = read_replay(data_dir / "replays", res_solve.attempt_id)
        assert replay_s["final_snapshot"]["meta"]["solved"] is True
        assert replay_s["final_snapshot"]["meta"]["peg_count"] == 1
        assert len(replay_s["turns"][0]["frames"]) == len(solve_args["moves"])
        assert replay_s["turns"][0]["frames"][0]["anim_hint"]["type"] == "jump"

        # 2) Deadlock attempt
        client_dead = _ScriptedClient(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="c2",
                            name="jump",
                            input={"moves": [{"r": 2, "c": 0, "dir": "R"}]},
                        )
                    ],
                    stop_reason="tool_use",
                    text="Attempting jump into deadlock.",
                    input_tokens=50,
                    output_tokens=10,
                )
            ]
        )
        res_dead = run_level(
            plugin,
            puzzle_dead,
            client_dead,  # type: ignore[arg-type]
            limits,
            bus,
            1,
            "r1",
            data_dir / "logs",
            data_dir / "replays",
            db,
            batch_id="b1",
            data_dir=data_dir,
        )
        assert res_dead.passed is False
        assert res_dead.terminal == TerminalReason.DEADLOCK
        replay_d = read_replay(data_dir / "replays", res_dead.attempt_id)
        assert replay_d["final_snapshot"]["meta"]["deadlock"] is True
        assert replay_d["final_snapshot"]["meta"]["solved"] is False
