"""Unit, contract, exact GF(2) min-press solver, nullity guard, render, and suite tests for flip."""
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
from puregamebench.games.flip import (
    MAX_NULLITY,
    STANDARD_CROSS_OFFSETS,
    FlipGame,
    FlipPlugin,
    apply_press_mask,
    build_effect_masks,
    grid_to_mask,
    mask_to_grid,
    solve_gf2,
    validate_grid,
    validate_rule,
)
from puregamebench.games.flip.generator import (
    FLIP_TIER_SPECS,
    compute_flip_primary,
    try_build_candidate,
)
from puregamebench.games.flip.render import (
    build_flip_snapshot,
    flip_to_rich,
    render_flip_ascii,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import read_replay
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _make_custom_puzzle(
    rows: int,
    cols: int,
    grid: list[list[int]],
    rule_type: str = "cross",
    *,
    offsets: list[list[int]] | None = None,
    flip_map: list[list[list[list[int]]]] | None = None,
    tier: Tier = "easy",
    primary: int | None = None,
    puzzle_id: str | None = None,
    witness_key: str = "arguments",
) -> PuzzleSpec:
    plugin = FlipPlugin()
    payload: dict[str, Any] = {
        "rows": rows,
        "cols": cols,
        "grid": [list(r) for r in grid],
        "rule_type": rule_type,
    }
    if offsets is not None:
        payload["offsets"] = [list(o) for o in offsets]
    if flip_map is not None:
        payload["flip_map"] = [[[list(p) for p in cell] for cell in row] for row in flip_map]

    res = solve_gf2(rows, cols, grid, rule_type, offsets=offsets, flip_map=flip_map)
    min_cells = [list(rc) for rc in (res.min_cells or ())]
    min_presses = res.min_presses if res.min_presses is not None else 0
    lit_count = sum(sum(r) for r in grid)

    if primary is None:
        p_val = compute_flip_primary(
            tier,
            rows,
            cols,
            rule_type,
            res.rank,
            res.nullity,
            min_presses,
            lit_count,
        )
    else:
        p_val = primary

    call: dict[str, Any] = {"name": "press"}
    call[witness_key] = {"cells": min_cells}

    return PuzzleSpec(
        id=puzzle_id or f"flip-{tier}-99",
        game_id="flip",
        tier=tier,
        seed=1,
        payload=payload,
        witness={
            "min_presses": min_presses,
            "solution": min_cells,
            "tool_calls": [call] if min_cells else [],
        },
        puzzle_hash=compute_puzzle_hash("flip", payload, plugin.meta.rules_version),
        difficulty_metrics={
            "primary": p_val,
            "rows": rows,
            "cols": cols,
            "rule_type": rule_type,
            "rank": res.rank,
            "nullity": res.nullity,
            "min_presses": min_presses,
            "lit_count": lit_count,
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
            llm_model="mock-flip",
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


def _brute_force_solve_gf2(
    n: int, effect_masks: list[int], target_mask: int
) -> tuple[bool, int | None, int | None, list[int]]:
    """Exhaustive 2^n oracle returning (solvable, min_weight, best_mask, all_solutions)."""
    solutions: list[int] = []
    best_weight: int | None = None
    best_mask: int | None = None
    for mask in range(1 << n):
        cur = 0
        for j in range(n):
            if (mask >> j) & 1:
                cur ^= effect_masks[j]
        if cur == target_mask:
            solutions.append(mask)
            w = mask.bit_count()
            if best_weight is None or w < best_weight or (w == best_weight and mask < best_mask):
                best_weight = w
                best_mask = mask
    return bool(solutions), best_weight, best_mask, solutions


# ---------------------------------------------------------------------------
# 1. Shared Game Contract & Pure-Python Engine Import Boundary
# ---------------------------------------------------------------------------


def test_flip_contract_passes() -> None:
    assert_plugin_contract(FlipPlugin(), timeout_per_puzzle=15.0)


def test_flip_engine_uses_only_stdlib() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "flip"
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
            f"Disallowed non-stdlib import in flip/engine.py: {mod!r}"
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
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games.flip'):",
                    "    m = types.ModuleType(pkg); m.__path__ = [str(root_src / pkg.replace('.', '/'))]; sys.modules[pkg] = m",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.flip.engine', {str(engine_path)!r})",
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
# 2. Review Focus #2: Exact GF(2) Min-Press Solver, 5x5 Cross, & Nullity > 12
# ---------------------------------------------------------------------------


def test_5x5_standard_cross_rank_nullity_and_min_press_beats_rref_x0() -> None:
    rows, cols = 5, 5
    masks = build_effect_masks(rows, cols, "cross")

    # 1) Verify 5x5 standard cross has rank=23, nullity=2 (4 solutions per solvable coset)
    all_lit = [[1] * cols for _ in range(rows)]
    res_all = solve_gf2(rows, cols, all_lit, "cross")
    assert res_all.solvable is True
    assert res_all.rank == 23
    assert res_all.nullity == 2
    assert res_all.nullity_exceeded is False
    assert len(res_all.basis_masks) == 2
    assert res_all.min_presses is not None
    assert res_all.min_mask is not None

    # 2) Find/construct a 5x5 cross board where raw RREF particular solution x0 (free vars = 0)
    #    has STRICTLY LARGER Hamming weight than the optimal coset member!
    #    Pressing only a free-column cell (or a small subset hitting free columns) forces x0 to
    #    differ by a nonzero kernel vector of weight >= 8, yielding a strictly heavier x0.
    found_strict = False
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            b_mask = masks[idx]
            b_grid = mask_to_grid(b_mask, rows, cols)
            res = solve_gf2(rows, cols, b_grid, "cross")
            assert res.solvable is True
            assert res.rank == 23 and res.nullity == 2
            assert res.min_presses == 1
            assert res.particular_mask is not None
            x0_weight = res.particular_mask.bit_count()
            if x0_weight > res.min_presses:
                found_strict = True
                assert x0_weight >= 7
                # Verify all 4 coset members solve the board and min_presses matches exact minimum
                coset = [
                    res.particular_mask ^ (res.basis_masks[0] if (k & 1) else 0) ^ (res.basis_masks[1] if (k & 2) else 0)
                    for k in range(4)
                ]
                for sol_mask in coset:
                    assert apply_press_mask(b_mask, sol_mask, masks) == 0
                assert min(m.bit_count() for m in coset) == res.min_presses == 1
                break
        if found_strict:
            break
    assert found_strict, "Expected a 1-press 5x5 cross board where RREF x0 is strictly heavier than optimal"

    # 3) Multi-press 5x5 board where x0 is strictly heavier than optimal weight 3
    rng = random.Random(20261205)
    found_multi = False
    for _ in range(100):
        chosen = rng.sample(range(25), 3)
        press_mask = 0
        b_mask = 0
        for j in chosen:
            press_mask |= 1 << j
            b_mask ^= masks[j]
        res = solve_gf2(rows, cols, mask_to_grid(b_mask, rows, cols), "cross")
        assert res.solvable is True
        assert res.min_presses is not None and res.min_presses <= 3
        assert res.particular_mask is not None
        coset = [
            res.particular_mask ^ (res.basis_masks[0] if (k & 1) else 0) ^ (res.basis_masks[1] if (k & 2) else 0)
            for k in range(4)
        ]
        for sol_mask in coset:
            assert apply_press_mask(b_mask, sol_mask, masks) == 0
        assert res.min_presses == min(m.bit_count() for m in coset)
        if res.particular_mask.bit_count() > res.min_presses:
            found_multi = True
            break
    assert found_multi

    # 4) Verify an unsolvable 5x5 cross board (single corner lit tile (0, 0))
    single_corner = [[0] * cols for _ in range(rows)]
    single_corner[0][0] = 1
    res_uns = solve_gf2(rows, cols, single_corner, "cross")
    assert res_uns.solvable is False
    assert res_uns.rank == 23
    assert res_uns.nullity == 2
    assert res_uns.min_presses is None
    assert res_uns.min_mask is None


def test_gf2_solver_matches_exhaustive_brute_force_on_3x3_and_3x4() -> None:
    rng = random.Random(1337)
    configs: list[
        tuple[int, int, str, list[list[int]] | None, list[list[list[list[int]]]] | None, int]
    ] = [
        (3, 3, "cross", None, None, 0),
        (3, 4, "cross", None, None, 0),
        # Genuinely singular global neighborhood on 3x3: horizontal neighbors -> rank=6, nullity=3
        (3, 3, "neighborhood", [[0, -1], [0, 1]], None, 3),
        # Genuinely singular asymmetric neighborhood on 3x4: up/down/right -> rank=9, nullity=3
        (3, 4, "neighborhood", [[-1, 0], [1, 0], [0, 1]], None, 3),
    ]
    # Genuinely singular asymmetric per_cell matrix on 3x3:
    # c=0 and c=1 share identical columns [[r,0],[r,1]]; c=2 adds asymmetric cross-row toggle -> rank=6, nullity=3
    per_cell_3x3: list[list[list[list[int]]]] = []
    for r in range(3):
        row_list: list[list[list[int]]] = []
        for c in range(3):
            if c in (0, 1):
                row_list.append([[r, 0], [r, 1]])
            else:
                row_list.append([[r, 2], [(r + 1) % 3, 1]])
        per_cell_3x3.append(row_list)
    configs.append((3, 3, "per_cell", None, per_cell_3x3, 3))

    seen_singular = False
    seen_solvable_singular = False
    seen_unsolvable = False

    for rows, cols, rule_type, offsets, flip_map, expected_nullity in configs:
        n = rows * cols
        masks = build_effect_masks(rows, cols, rule_type, offsets=offsets, flip_map=flip_map)
        cfg_solvable = False
        cfg_unsolvable = False
        for _ in range(25):
            # Mix solvable (constructed from press mask) and arbitrary boards (often unsolvable when singular)
            if rng.random() < 0.6:
                pmask = rng.randrange(1 << n)
                tmask = apply_press_mask(0, pmask, masks)
            else:
                tmask = rng.randrange(1 << n)
            grid = mask_to_grid(tmask, rows, cols)
            res = solve_gf2(rows, cols, grid, rule_type, offsets=offsets, flip_map=flip_map)
            assert res.nullity == expected_nullity
            assert res.rank == n - expected_nullity
            if res.nullity > 0:
                seen_singular = True

            exp_solvable, exp_min_w, exp_best_mask, exp_all = _brute_force_solve_gf2(
                n, masks, tmask
            )
            assert res.solvable == exp_solvable
            if not exp_solvable:
                seen_unsolvable = True
                cfg_unsolvable = True
                assert res.min_presses is None
                assert res.min_mask is None
            else:
                cfg_solvable = True
                if res.nullity > 0:
                    seen_solvable_singular = True
                assert res.min_presses == exp_min_w
                assert res.min_mask == exp_best_mask
                assert apply_press_mask(tmask, res.min_mask, masks) == 0
                assert len(exp_all) == (1 << res.nullity)
                assert res.min_cells == tuple(
                    (idx // cols, idx % cols) for idx in range(n) if (exp_best_mask >> idx) & 1
                )
        assert cfg_solvable
        if expected_nullity > 0:
            assert cfg_unsolvable

    assert seen_singular
    assert seen_solvable_singular
    assert seen_unsolvable


def test_nullity_exceeding_12_rejected_by_solver_verify_and_generator(monkeypatch) -> None:
    rows, cols = 5, 5
    # Construct a 5x5 per_cell rule with rank <= 4 (nullity >= 21 > MAX_NULLITY=12):
    # every cell toggles only [0, 0] (plus itself only for cells in col 0 -> rank=5, nullity=20!)
    # Even simpler: every cell toggles ONLY [[0, 0]] -> rank = 1, nullity = 24!
    # Also test one where every cell toggles itself or shared pair -> rank = 4, nullity = 21.
    high_nullity_map: list[list[list[list[int]]]] = [
        [
            [[0, c % 4]] for c in range(cols)
        ]
        for _ in range(rows)
    ]
    # Board with bit (0, 0) lit -> solvable by pressing (0, 0), yet nullity = 25 - 4 = 21 > 12!
    grid = [[0] * cols for _ in range(rows)]
    grid[0][0] = 1

    res = solve_gf2(rows, cols, grid, "per_cell", flip_map=high_nullity_map, max_nullity=MAX_NULLITY)
    assert res.solvable is True
    assert res.rank == 4
    assert res.nullity == 21
    assert res.nullity > MAX_NULLITY
    assert res.nullity_exceeded is True
    assert res.min_presses is None
    assert res.min_mask is None
    assert res.min_cells is None

    # verify_puzzle must reject high-nullity puzzles even if hash & witness look valid!
    plugin = FlipPlugin()
    payload = {
        "rows": rows,
        "cols": cols,
        "grid": grid,
        "rule_type": "per_cell",
        "flip_map": high_nullity_map,
    }
    puzzle = PuzzleSpec(
        id="flip-hard-99",
        game_id="flip",
        tier="hard",
        seed=1,
        payload=payload,
        witness={
            "min_presses": 1,
            "solution": [[0, 0]],
            "tool_calls": [{"name": "press", "arguments": {"cells": [[0, 0]]}}],
        },
        puzzle_hash=compute_puzzle_hash("flip", payload, plugin.meta.rules_version),
        difficulty_metrics={"primary": 3100, "rows": 5, "cols": 5},
    )
    vr = plugin.verify_puzzle(puzzle)
    assert vr.ok is False
    assert any("nullity" in err.lower() for err in vr.errors)

    # Generator candidate builder must reject high-nullity rules directly
    cand = try_build_candidate(
        tier="hard",
        rows=5,
        cols=5,
        rule_type="per_cell",
        offsets=None,
        flip_map=high_nullity_map,
        rng=random.Random(7),
        index=1,
        rules_version=plugin.meta.rules_version,
        limits=plugin.meta.default_limits["hard"],
    )
    assert cand is None

    # Generator loop must reject high-nullity sampled rules and resample cleanly
    import puregamebench.games.flip.generator as gen_mod

    orig_sample = gen_mod._sample_rule_spec
    calls = {"n": 0}

    def _inject_high_nullity_first(tier: Tier, index: int, rng: random.Random, attempt: int):
        calls["n"] += 1
        if calls["n"] <= 3:
            return 5, 5, "per_cell", None, copy.deepcopy(high_nullity_map)
        return orig_sample(tier, index, rng, attempt)

    monkeypatch.setattr(gen_mod, "_sample_rule_spec", _inject_high_nullity_first)
    generated = plugin.generate_puzzle("hard", random.Random(42), 1)
    assert calls["n"] >= 4
    assert generated.difficulty_metrics["nullity"] <= MAX_NULLITY
    assert plugin.verify_puzzle(generated).ok is True


# ---------------------------------------------------------------------------
# 3. Engine Bounds Guards, Tool Validation, Atomicity, Duplicates, & Budget
# ---------------------------------------------------------------------------


def test_engine_bounds_and_validation_guards() -> None:
    valid_grid = [[0, 1], [1, 0]]
    game = FlipGame(2, 2, valid_grid, "cross")
    assert game.cell(0, 1) == 1
    assert game.lit_count() == 2

    # Invalid constructor args
    for bad_args in (
        (0, 2, valid_grid, "cross", None, None),
        (True, 2, valid_grid, "cross", None, None),
        (2, 2, [[0, 2], [1, 0]], "cross", None, None),
        (2, 2, [[0, True], [1, 0]], "cross", None, None),
        (2, 2, valid_grid, "unknown_rule", None, None),
        (2, 2, valid_grid, "cross", [[0, 0]], None),  # extraneous offsets for cross
        (2, 2, valid_grid, "neighborhood", [], None),
        (2, 2, valid_grid, "neighborhood", [[0, 0], [0, 0]], None),  # duplicate offset
        (2, 2, valid_grid, "neighborhood", [[True, 0]], None),
        (2, 2, valid_grid, "neighborhood", [[5, 5]], None),  # zero in-bounds targets for all cells
        (2, 2, valid_grid, "per_cell", None, [[[[0, 0]], []], [[[1, 0]], [[1, 1]]]]),  # empty cell
        (2, 2, valid_grid, "per_cell", None, [[[[0, 0], [0, 0]], [[0, 1]]], [[[1, 0]], [[1, 1]]]]),  # dup target
        (2, 2, valid_grid, "per_cell", None, [[[[0, 2]], [[0, 1]]], [[[1, 0]], [[1, 1]]]]),  # OOB target
    ):
        try:
            FlipGame(*bad_args)
            raise AssertionError(f"Expected ValueError for {bad_args!r}")
        except ValueError:
            pass

    # Public method bounds & non-bool guards
    for r, c in ((-1, 0), (2, 0), (0, -1), (0, 2), (True, 0), (0, False), ("0", 0)):
        for fn in (game.cell, game.affected_cells, game.press_cell):
            try:
                fn(r, c)  # type: ignore[arg-type]
                raise AssertionError(f"Expected ValueError for {fn.__name__}({r!r}, {c!r})")
            except ValueError:
                pass


def test_press_tool_validation_atomicity_duplicates_and_budget_capping() -> None:
    plugin = FlipPlugin()
    # 3x3 cross puzzle solved by pressing (0, 0) and (2, 2)
    masks = build_effect_masks(3, 3, "cross")
    tmask = masks[0] ^ masks[8]
    grid = mask_to_grid(tmask, 3, 3)
    puzzle = _make_custom_puzzle(3, 3, grid, "cross", tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=40, remaining_calls=30, max_batch_size=40)
    before = copy.deepcopy(inst.snapshot(reveal_secret=False))

    # Tools deepcopy check
    t1 = inst.tools()
    assert [t["name"] for t in t1] == ["press"]
    t1[0]["name"] = "MUTATED"
    assert inst.tools()[0]["name"] == "press"

    invalid_calls: list[tuple[str, dict[str, Any]]] = [
        ("unknown", {"cells": [[0, 0]]}),
        ("press", {"cells": [[0, 0]], "extra": 1}),
        ("press", {}),
        ("press", {"cells": "not-a-list"}),
        ("press", {"cells": []}),
        ("press", {"cells": [{"r": 0, "c": 0}]}),
        ("press", {"cells": [[0]]}),
        ("press", {"cells": [[0, 0, 0]]}),
        ("press", {"cells": [[-1, 0]]}),
        ("press", {"cells": [[3, 0]]}),
        ("press", {"cells": [[0, 3]]}),
        ("press", {"cells": [[True, 0]]}),
        ("press", {"cells": [[0, False]]}),
        # Atomic: valid first + invalid second -> ZERO mutation
        ("press", {"cells": [[0, 0], [9, 9]]}),
        # Duplicate [r, c] within single press() call rejected atomically
        ("press", {"cells": [[0, 0], [1, 1], [0, 0]]}),
        # Exceeds max_batch_size (40)
        ("press", {"cells": [[i // 3, i % 3] for i in range(9)] * 5}),
    ]
    for tool_name, args in invalid_calls:
        out = inst.apply_tool_call(tool_name, args, budget)
        assert out.valid is False, f"Expected invalid for {tool_name}({args})"
        assert out.steps_delta == 0
        assert out.frames == []
        assert inst.snapshot(reveal_secret=False) == before

    # Respect smaller budget.max_batch_size
    out_small = inst.apply_tool_call(
        "press",
        {"cells": [[0, 0], [2, 2]]},
        StepBudget(remaining_steps=40, remaining_calls=30, max_batch_size=1),
    )
    assert out_small.valid is False
    assert out_small.steps_delta == 0
    assert inst.snapshot(reveal_secret=False) == before

    # Cross-call XOR cancellation: press [1, 1] then press [1, 1] restores board
    out1 = inst.apply_tool_call("press", {"cells": [[1, 1]]}, budget)
    assert out1.valid is True and out1.steps_delta == 1 and out1.terminal is None
    assert inst.snapshot(reveal_secret=False)["state"]["grid"] != before["state"]["grid"]
    out2 = inst.apply_tool_call("press", {"cells": [[1, 1]]}, budget)
    assert out2.valid is True and out2.steps_delta == 1 and out2.terminal is None
    assert inst.snapshot(reveal_secret=False)["state"]["grid"] == before["state"]["grid"]

    # Budget capping: remaining_steps=1 on 2-cell batch executes first 1 only
    out_cap = inst.apply_tool_call(
        "press",
        {"cells": [[0, 0], [2, 2]]},
        StepBudget(remaining_steps=1, remaining_calls=10, max_batch_size=40),
    )
    assert out_cap.valid is True
    assert out_cap.steps_delta == 1
    assert out_cap.terminal is None
    assert len(out_cap.frames) == 1
    assert out_cap.frames[0]["anim_hint"]["pressed"] == [[0, 0]]

    # Solve with trailing extra cell in same batch -> stops immediately on SOLVED
    out_win = inst.apply_tool_call(
        "press",
        {"cells": [[2, 2], [1, 1]]},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=40),
    )
    assert out_win.valid is True
    assert out_win.steps_delta == 1
    assert out_win.terminal == TerminalReason.SOLVED
    assert out_win.frames[0]["anim_hint"]["pressed"] == [[2, 2]]
    assert inst.snapshot(reveal_secret=False)["meta"]["solved"] is True
    assert inst.snapshot(reveal_secret=False)["state"]["lit_count"] == 0

    # Calling after SOLVED rejected cleanly
    out_after = inst.apply_tool_call("press", {"cells": [[0, 0]]}, budget)
    assert out_after.valid is False
    assert out_after.steps_delta == 0


# ---------------------------------------------------------------------------
# 4. Rendering (Goal, Explicit Rules, ASCII, Rich, Snapshot Schema)
# ---------------------------------------------------------------------------


def test_initial_message_and_render_show_goal_and_explicit_rules() -> None:
    plugin = FlipPlugin()

    # 1) Standard cross
    p_cross = _make_custom_puzzle(3, 3, [[1, 1, 0], [1, 0, 0], [0, 0, 0]], "cross", tier="easy")
    i_cross = plugin.create_instance(p_cross)
    msg_cross = i_cross.initial_message()
    assert "0" in msg_cross and "1" in msg_cross
    assert "off" in msg_cross.lower()
    assert "[0, 0]" in msg_cross and "[-1, 0]" in msg_cross
    assert "+" in msg_cross  # stencil / grid box

    # 2) Global custom neighborhood
    offsets = [[0, 0], [-1, -1], [-1, 1], [1, -1], [1, 1]]
    masks_diag = build_effect_masks(4, 4, "neighborhood", offsets=offsets)
    p_nbr = _make_custom_puzzle(
        4, 4, mask_to_grid(masks_diag[5], 4, 4), "neighborhood", offsets=offsets, tier="medium"
    )
    i_nbr = plugin.create_instance(p_nbr)
    msg_nbr = i_nbr.initial_message()
    assert "[-1, -1]" in msg_nbr and "[1, 1]" in msg_nbr
    assert "neighborhood" in msg_nbr.lower()

    # 3) Per-cell explicit mapping must list EVERY cell (r, c) -> targets
    per_cell_3x3: list[list[list[list[int]]]] = []
    for r in range(3):
        row_l: list[list[list[int]]] = []
        for c in range(3):
            row_l.append(
                [[r, c], [(r + 1) % 3, c]] if [r, c] != [(r + 1) % 3, c] else [[r, c]]
            )
        per_cell_3x3.append(row_l)
    masks_pc = build_effect_masks(3, 3, "per_cell", flip_map=per_cell_3x3)
    p_pc = _make_custom_puzzle(
        3, 3, mask_to_grid(masks_pc[0], 3, 3), "per_cell", flip_map=per_cell_3x3, tier="hard"
    )
    i_pc = plugin.create_instance(p_pc)
    msg_pc = i_pc.initial_message()
    for r in range(3):
        for c in range(3):
            assert f"({r},{c}) ->" in msg_pc or f"({r}, {c}) ->" in msg_pc

    # Snapshot schema check on global & per_cell
    snap_nbr = i_nbr.snapshot(reveal_secret=False)
    assert snap_nbr["schema_version"] == 1
    assert snap_nbr["game_id"] == "flip"
    assert snap_nbr["state"]["rule_type"] == "neighborhood"
    assert snap_nbr["state"]["offsets"] == offsets
    assert "flip_map" not in snap_nbr["state"]
    assert snap_nbr["anim_hint"] == {"type": "idle"}

    snap_pc = i_pc.snapshot(reveal_secret=False)
    assert snap_pc["state"]["rule_type"] == "per_cell"
    assert snap_pc["state"]["flip_map"] == per_cell_3x3
    assert "offsets" not in snap_pc["state"]

    # Rich & ASCII
    game = FlipGame(3, 3, [[1, 1, 0], [1, 0, 0], [0, 0, 0]], "cross")
    assert "0" in render_flip_ascii(game) and "1" in render_flip_ascii(game)
    assert _render_rich_str(flip_to_rich(game)).strip()


# ---------------------------------------------------------------------------
# 5. Tampering Verification, Deadlines, & 27-Puzzle Suite Generation
# ---------------------------------------------------------------------------


def test_verify_puzzle_rejects_tampering_and_supports_witness_input() -> None:
    plugin = FlipPlugin()
    good = plugin.generate_puzzle("easy", random.Random(42), 1)
    assert plugin.verify_puzzle(good).ok is True

    # Witness using "input" instead of "arguments" must still verify
    p_input = copy.deepcopy(good)
    p_input.witness["tool_calls"] = [
        {"name": tc["name"], "input": tc["arguments"]} for tc in good.witness["tool_calls"]
    ]
    assert plugin.verify_puzzle(p_input).ok is True

    # Tampered hash
    bad_hash = copy.deepcopy(good)
    bad_hash.puzzle_hash = "0" * 64
    assert not plugin.verify_puzzle(bad_hash).ok

    # Tampered primary metric
    bad_primary = copy.deepcopy(good)
    bad_primary.difficulty_metrics["primary"] = 9999
    assert not plugin.verify_puzzle(bad_primary).ok

    # Wrong tier (4x4 cross marked as medium)
    wrong_tier = copy.deepcopy(good)
    wrong_tier.tier = "medium"
    assert not plugin.verify_puzzle(wrong_tier).ok

    # All-zero already-solved initial grid rejected
    all_zero = copy.deepcopy(good)
    all_zero.payload["grid"] = [[0] * 4 for _ in range(4)]
    all_zero.puzzle_hash = compute_puzzle_hash("flip", all_zero.payload, plugin.meta.rules_version)
    assert not plugin.verify_puzzle(all_zero).ok

    # Tampered witness solution rejected
    bad_sol = copy.deepcopy(good)
    bad_sol.witness["solution"] = [[0, 0]] * good.witness["min_presses"]
    assert not plugin.verify_puzzle(bad_sol).ok


def test_multi_seed_27_generation_and_monotonicity() -> None:
    plugin = FlipPlugin()
    for seed in (20261205, 42, 777, 999, 101):
        puzzles: list[PuzzleSpec] = []
        for offset, tier in ((0, "easy"), (30, "medium"), (60, "hard")):
            for idx in range(1, 10):
                p = plugin.generate_puzzle(tier, random.Random(seed * 100 + offset + idx), idx)
                assert plugin.verify_puzzle(p).ok is True
                puzzles.append(p)
        assert len({p.puzzle_hash for p in puzzles}) == 27
        easy_p = [p.difficulty_metrics["primary"] for p in puzzles if p.tier == "easy"]
        med_p = [p.difficulty_metrics["primary"] for p in puzzles if p.tier == "medium"]
        hard_p = [p.difficulty_metrics["primary"] for p in puzzles if p.tier == "hard"]
        assert max(easy_p) < min(med_p) < max(med_p) < min(hard_p)


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = FlipPlugin()
    expired = time.monotonic() - 1.0
    try:
        plugin.generate_puzzle("easy", random.Random(1), 1, deadline_mono=expired)
        raise AssertionError("Expected TimeoutError on expired deadline_mono")
    except TimeoutError:
        pass


def test_generate_15_flip_suite_under_budget_and_tier_properties(tmp_path: Path) -> None:
    reg = GameRegistry().discover_builtins()
    assert "flip" in reg

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        reg,
        custom_dir,
        suite_type="custom",
        games=["flip"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, f"15 flip puzzles took {elapsed:.2f}s (expected < 5.0s)"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["flip"], verify_hash=True)
    puzzles = loaded.puzzles_by_game["flip"]
    assert len(puzzles) == 15

    errors = verify_suite(reg, loaded, require_official_counts=True)
    assert not errors, f"verify_suite failed: {errors}"

    seen_hashes: set[str] = set()
    by_tier: dict[Tier, list[PuzzleSpec]] = {"easy": [], "medium": [], "hard": []}
    plugin = FlipPlugin()

    for p in puzzles:
        assert p.puzzle_hash not in seen_hashes
        seen_hashes.add(p.puzzle_hash)
        by_tier[p.tier].append(p)
        rows = p.payload["rows"]
        cols = p.payload["cols"]
        rule_type = p.payload["rule_type"]
        res = solve_gf2(
            rows,
            cols,
            p.payload["grid"],
            rule_type,
            offsets=p.payload.get("offsets"),
            flip_map=p.payload.get("flip_map"),
        )
        assert res.solvable is True
        assert res.nullity <= MAX_NULLITY
        assert res.nullity_exceeded is False
        assert res.min_presses is not None
        assert verify_witness_budget(plugin, p) == []

        if p.tier == "easy":
            assert (rows, cols) == (4, 4) and rule_type == "cross"
            assert res.rank == 12 and res.nullity == 4
            assert 3 <= res.min_presses <= 6
        elif p.tier == "medium":
            assert ((rows, cols) == (5, 5) and rule_type == "cross") or (
                (rows, cols) == (4, 4) and rule_type == "neighborhood"
            )
            assert res.nullity <= 8
            assert 5 <= res.min_presses <= 10
        else:
            assert (rows, cols) in ((5, 5), (6, 6))
            assert rule_type in ("neighborhood", "per_cell")
            assert res.nullity <= MAX_NULLITY
            assert 8 <= res.min_presses <= 18

    # Medium has both 5x5 cross and 4x4 neighborhood; hard has both neighborhood and per_cell
    med_rules = {p.payload["rule_type"] for p in by_tier["medium"]}
    assert med_rules == {"cross", "neighborhood"}
    hard_rules = {p.payload["rule_type"] for p in by_tier["hard"]}
    assert hard_rules == {"neighborhood", "per_cell"}
    hard_dims = {(p.payload["rows"], p.payload["cols"]) for p in by_tier["hard"]}
    assert hard_dims == {(5, 5), (6, 6)}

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
# 6. Runner Persistence & Replay Frame Verification
# ---------------------------------------------------------------------------


def test_runner_persistence_and_replay(tmp_path: Path) -> None:
    plugin = FlipPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(101), 1)
    inst = plugin.create_instance(puzzle)
    assert inst.public_secret_truth() is None
    assert inst.snapshot(reveal_secret=False) == inst.snapshot(reveal_secret=True)

    limits = plugin.meta.default_limits["easy"]
    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch(
            "b1", suite_type="custom", suite_id="s1", games=["flip"], models=["mock-flip"]
        )
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="flip",
            model="mock-flip",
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
                            name="press",
                            input=puzzle.witness["tool_calls"][0]["arguments"],
                        )
                    ],
                    stop_reason="tool_use",
                    text="Applying exact GF(2) minimal solution.",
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
        assert replay["final_snapshot"]["state"]["lit_count"] == 0
        assert len(replay["turns"][0]["frames"]) == 1
        hint = replay["turns"][0]["frames"][0]["anim_hint"]
        assert hint["type"] == "press"
        assert hint["pressed"] == puzzle.witness["tool_calls"][0]["arguments"]["cells"]
        assert isinstance(hint["flipped"], list) and len(hint["flipped"]) > 0
