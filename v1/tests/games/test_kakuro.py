"""Unit, soundness, contract, and anonymization tests for Kakuro (game17)."""
from __future__ import annotations

import copy
import json
import random
import re
import time
from typing import Any

import pytest
from rich.console import Console

from puregamebench.core.protocol import (
    DEFAULT_TIER_TIMEOUTS,
    GAME_PROMPT_CODES,
    StepBudget,
    TerminalReason,
    compute_puzzle_hash,
    game_prompt_code,
)
from puregamebench.games.kakuro import (
    PLUGIN,
    SUM_MASKS,
    KakuroGame,
    KakuroPlugin,
    SolveResult,
    count_solutions,
    get_plugin,
    validate_payload,
)
from puregamebench.games.kakuro.generator import KAKURO_TIER_SPECS
from puregamebench.games.kakuro.render import format_ascii_cell
from tests.games.contract import assert_plugin_contract

_FORBIDDEN_RE = re.compile(
    r"(?:"
    r"kakuro|cross[\s_-]*sums?|加算クロス|数和|"
    r"sudoku|\bcube\b|puregamebench|\bmarble\b|"
    r"yin[\s_-]*yang|yinyang|shiromaru|kuromaru|阴阳|"
    r"cuboro|gravity[\s_-]*maze|thinkfun|弹珠|"
    r"nonogram|picross|slitherlink|\bloopy\b|"
    r"hashiwokakero|\bhashi\b|dominosa|minesweeper|"
    r"sokoban|free[\s_-]*cell|klotski|tangram|black[\s_-]*box|"
    r"mastermind|lights[\s_-]*out|peg[\s_-]*solitaire|"
    r"rubik|singmaster|simon[\s_-]*tatham"
    r")",
    re.IGNORECASE,
)


def _brute_force_count(
    rows: int,
    cols: int,
    cells: list[list[dict[str, int] | None]],
    limit: int = 2,
) -> int:
    """Independent naive backtracking solver with ZERO sum-combination propagation."""
    _, runs, whites = validate_payload(rows, cols, cells)
    a_runs = [r for r in runs if r.direction == "across"]
    d_runs = [r for r in runs if r.direction == "down"]
    a_of: dict[tuple[int, int], int] = {}
    d_of: dict[tuple[int, int], int] = {}
    for i, run in enumerate(a_runs):
        for rc in run.cells:
            a_of[rc] = i
    for i, run in enumerate(d_runs):
        for rc in run.cells:
            d_of[rc] = i

    a_used = [0] * len(a_runs)
    d_used = [0] * len(d_runs)
    a_sum = [0] * len(a_runs)
    d_sum = [0] * len(d_runs)
    a_rem = [run.length for run in a_runs]
    d_rem = [run.length for run in d_runs]

    found = 0
    n = len(whites)

    def dfs(idx: int) -> None:
        nonlocal found
        if found >= limit:
            return
        if idx == n:
            found += 1
            return
        rc = whites[idx]
        ai = a_of[rc]
        di = d_of[rc]
        at = a_runs[ai].target
        dt = d_runs[di].target
        ar = a_rem[ai] - 1
        dr = d_rem[di] - 1

        for d in range(1, 10):
            bit = 1 << (d - 1)
            if (a_used[ai] & bit) or (d_used[di] & bit):
                continue
            nas = a_sum[ai] + d
            nds = d_sum[di] + d
            if nas > at or nds > dt:
                continue
            if ar == 0 and nas != at:
                continue
            if dr == 0 and nds != dt:
                continue
            # Minimal valid bounds only (1..9 without combo masks)
            if nas + ar * 9 < at or nds + dr * 9 < dt:
                continue
            a_used[ai] |= bit
            d_used[di] |= bit
            a_sum[ai] = nas
            d_sum[di] = nds
            a_rem[ai] = ar
            d_rem[di] = dr
            dfs(idx + 1)
            a_used[ai] ^= bit
            d_used[di] ^= bit
            a_sum[ai] -= d
            d_sum[di] -= d
            a_rem[ai] = ar + 1
            d_rem[di] = dr + 1
            if found >= limit:
                return

    dfs(0)
    return found


def _make_sample_3x3(
    a1: int = 3, a2: int = 7, d1: int = 4, d2: int = 6
) -> list[list[dict[str, int] | None]]:
    """Minimal 3x3 Kakuro board with 4 white cells (1,1)..(2,2)."""
    return [
        [{}, {"down": d1}, {"down": d2}],
        [{"across": a1}, None, None],
        [{"across": a2}, None, None],
    ]


def _make_sample_4x4_from_digits(
    mask: list[list[bool]], digits: list[list[int]]
) -> list[list[dict[str, int] | None]]:
    rows, cols = len(mask), len(mask[0])
    cells: list[list[dict[str, int] | None]] = [
        [None if mask[r][c] else {} for c in range(cols)] for r in range(rows)
    ]
    for r in range(1, rows):
        c = 1
        while c < cols:
            if not mask[r][c]:
                c += 1
                continue
            cc = c - 1
            total = 0
            while c < cols and mask[r][c]:
                total += digits[r][c]
                c += 1
            clue = cells[r][cc]
            assert isinstance(clue, dict)
            clue["across"] = total
    for c in range(1, cols):
        r = 1
        while r < rows:
            if not mask[r][c]:
                r += 1
                continue
            rr = r - 1
            total = 0
            while r < rows and mask[r][c]:
                total += digits[r][c]
                r += 1
            clue = cells[rr][c]
            assert isinstance(clue, dict)
            clue["down"] = total
    return cells


def test_kakuro_plugin_contract() -> None:
    assert_plugin_contract(KakuroPlugin())


def test_kakuro_meta_exports_and_limits() -> None:
    plugin = get_plugin()
    assert plugin is PLUGIN
    assert isinstance(plugin, KakuroPlugin)

    meta = plugin.meta
    assert meta.id == "kakuro"
    assert meta.name == "Kakuro"
    assert meta.phase == 5
    assert meta.category == "logic"
    assert meta.version == "1.0.0"
    assert meta.rules_version == "1.0"
    assert meta.has_hidden_state is False
    assert game_prompt_code("kakuro") == "game17"

    expected_limits = {
        "easy": (40, 100, 40),
        "medium": (80, 200, 60),
        "hard": (140, 320, 80),
    }
    for tier, (calls, steps, batch) in expected_limits.items():
        lim = meta.default_limits[tier]  # type: ignore[index]
        assert lim.max_duration_sec == DEFAULT_TIER_TIMEOUTS[tier] == 600  # type: ignore[index]
        assert lim.max_tool_calls == calls
        assert lim.max_steps == steps
        assert lim.max_batch_size == batch
        assert lim.max_chances == 1
        assert lim.max_empty_retries == 3

    puzzle = plugin.generate_puzzle("easy", random.Random(7), 1)
    inst = plugin.create_instance(puzzle)
    assert inst.fixed_initial_context() is True
    assert inst.public_secret_truth() is None


def test_sum_masks_and_payload_validation() -> None:
    # All 511 non-empty 9-bit subsets are partitioned across SUM_MASKS.
    all_masks = [m for group in SUM_MASKS.values() for m in group]
    assert len(all_masks) == 511
    assert len(set(all_masks)) == 511
    assert SUM_MASKS[(2, 3)] == (0b11,)
    assert SUM_MASKS[(2, 17)] == (0b110000000,)
    assert SUM_MASKS[(9, 45)] == (0b111111111,)

    # Valid minimal 3x3 board
    _, runs, whites = validate_payload(3, 3, _make_sample_3x3())
    assert len(runs) == 4
    assert len(whites) == 4

    # Reject white cell on row 0 or col 0
    bad_top = _make_sample_3x3()
    bad_top[0][1] = None
    with pytest.raises(ValueError):
        validate_payload(3, 3, bad_top)

    bad_left = _make_sample_3x3()
    bad_left[1][0] = None
    with pytest.raises(ValueError):
        validate_payload(3, 3, bad_left)

    # Reject run length 1
    len1: list[list[dict[str, int] | None]] = [
        [{}, {"down": 3}, {}],
        [{"across": 3}, None, {}],
        [{"across": 3}, None, {}],
    ]
    with pytest.raises(ValueError):
        validate_payload(3, 3, len1)

    # Reject run length 10
    cells_10: list[list[dict[str, int] | None]] = [
        [{}] + [{"down": 3} for _ in range(10)],
        [{"across": 45}] + [None] * 10,
        [{"across": 45}] + [None] * 10,
    ]
    with pytest.raises(ValueError):
        validate_payload(3, 11, cells_10)

    # Reject disconnected white islands (verified via UnionFind)
    disconnected: list[list[dict[str, int] | None]] = [
        [{}, {"down": 4}, {"down": 6}, {}, {}, {}],
        [{"across": 3}, None, None, {}, {}, {}],
        [{"across": 7}, None, None, {}, {"down": 4}, {"down": 6}],
        [{}, {}, {}, {"across": 3}, None, None],
        [{}, {}, {}, {"across": 7}, None, None],
    ]
    with pytest.raises(ValueError, match="connected"):
        validate_payload(5, 6, disconnected)

    # Reject orphan/dangling clue
    orphan = _make_sample_3x3()
    orphan[0][0] = {"across": 5}
    with pytest.raises(ValueError, match="Orphan"):
        validate_payload(3, 3, orphan)

    # Reject missing clue
    missing = _make_sample_3x3()
    missing[1][0] = {}
    with pytest.raises(ValueError, match="Missing"):
        validate_payload(3, 3, missing)

    # Reject bool clue, None clue value, extra key, out-of-range sum
    for bad_cell in (
        {"across": True},
        {"across": None},
        {"across": 3, "extra": 1},
        {"across": 2},
        {"across": 18},
    ):
        board = _make_sample_3x3()
        board[1][0] = bad_cell  # type: ignore[assignment]
        with pytest.raises(ValueError):
            validate_payload(3, 3, board)


def test_solver_matches_brute_force_on_small_boards() -> None:
    rng = random.Random(424242)

    # Curated masks for 4x4 (3x3 interior) and 5x5 (4x4 interior)
    masks_4x4 = [
        [
            [False, False, False, False],
            [False, True, True, False],
            [False, True, True, True],
            [False, False, True, True],
        ],
        [
            [False, False, False, False],
            [False, True, True, True],
            [False, True, True, True],
            [False, True, True, False],
        ],
        [
            [False, False, False, False],
            [False, True, True, True],
            [False, True, True, True],
            [False, True, True, True],
        ],
    ]

    masks_5x5 = [
        [
            [False, False, False, False, False],
            [False, True, True, False, False],
            [False, True, True, True, False],
            [False, False, True, True, True],
            [False, False, False, True, True],
        ],
        [
            [False, False, False, False, False],
            [False, False, True, True, True],
            [False, True, True, True, True],
            [False, True, True, True, False],
            [False, True, True, False, False],
        ],
        [
            [False, False, False, False, False],
            [False, True, True, True, False],
            [False, True, True, True, False],
            [False, True, True, True, True],
            [False, False, False, True, True],
        ],
    ]

    def random_fill(mask: list[list[bool]]) -> list[list[int]]:
        rows, cols = len(mask), len(mask[0])
        while True:
            grid = [[0] * cols for _ in range(rows)]
            ok = True
            for r in range(1, rows):
                for c in range(1, cols):
                    if not mask[r][c]:
                        continue
                    used: set[int] = set()
                    cc = c - 1
                    while cc >= 1 and mask[r][cc]:
                        used.add(grid[r][cc])
                        cc -= 1
                    rr = r - 1
                    while rr >= 1 and mask[rr][c]:
                        used.add(grid[rr][c])
                        rr -= 1
                    avail = [d for d in range(1, 10) if d not in used]
                    if not avail:
                        ok = False
                        break
                    # Bias slightly toward extremes to hit mix of unique and multi-solution
                    pool = avail + [d for d in avail if d in (1, 2, 8, 9)]
                    grid[r][c] = rng.choice(pool)
                if not ok:
                    break
            if ok:
                return grid

    seen_counts: set[int] = set()

    # 30 random 4x4 boards (including unsatisfiable perturbed clues)
    for i in range(30):
        mask = masks_4x4[i % len(masks_4x4)]
        sol = random_fill(mask)
        cells = _make_sample_4x4_from_digits(mask, sol)
        if i % 5 == 0:
            # Perturb one across clue by +1 or -1 to include 0-solution cases
            for r in range(1, 4):
                for c in range(4):
                    cell = cells[r][c]
                    if isinstance(cell, dict) and "across" in cell:
                        # Count run length
                        ln = 0
                        cc = c + 1
                        while cc < 4 and cells[r][cc] is None:
                            ln += 1
                            cc += 1
                        lo = ln * (ln + 1) // 2
                        hi = ln * (19 - ln) // 2
                        val = cell["across"]
                        cell["across"] = val + 1 if val < hi else max(lo, val - 1)
                        break
                else:
                    continue
                break

        fast = count_solutions(4, 4, cells, limit=2, node_limit=200_000)
        assert fast.completed is True
        bf = _brute_force_count(4, 4, cells, limit=2)
        assert fast.count == bf, f"4x4 mismatch on case {i}: fast={fast.count}, bf={bf}"
        seen_counts.add(fast.count)

    # Also cross-check limit=3 on 4x4
    for i in range(8):
        mask = masks_4x4[0]
        cells = _make_sample_4x4_from_digits(mask, random_fill(mask))
        fast3 = count_solutions(4, 4, cells, limit=3, node_limit=200_000)
        bf3 = _brute_force_count(4, 4, cells, limit=3)
        assert fast3.completed is True and fast3.count == bf3

    # 18 random 5x5 boards (including unsatisfiable perturbed clues)
    for i in range(18):
        mask = masks_5x5[i % len(masks_5x5)]
        sol = random_fill(mask)
        cells = _make_sample_4x4_from_digits(mask, sol)
        if i % 6 == 0:
            # Perturb clue to produce 0-solution case
            for r in range(1, 5):
                for c in range(5):
                    cell = cells[r][c]
                    if isinstance(cell, dict) and "across" in cell:
                        ln = 0
                        cc = c + 1
                        while cc < 5 and cells[r][cc] is None:
                            ln += 1
                            cc += 1
                        hi = ln * (19 - ln) // 2
                        lo = ln * (ln + 1) // 2
                        cell["across"] = (
                            cell["across"] + 1 if cell["across"] < hi else max(lo, cell["across"] - 1)
                        )
                        break
                else:
                    continue
                break
        fast = count_solutions(5, 5, cells, limit=2, node_limit=200_000)
        assert fast.completed is True
        bf = _brute_force_count(5, 5, cells, limit=2)
        assert fast.count == bf, f"5x5 mismatch on case {i}: fast={fast.count}, bf={bf}"
        seen_counts.add(fast.count)

    # Confirm our cross-check actually exercised 0, 1, and 2-solution outcomes!
    assert seen_counts == {0, 1, 2}, f"Expected all counts {{0,1,2}}, saw {seen_counts}"


def test_solver_node_limit_sets_completed_false() -> None:
    # A loose 4x4 board that requires branching: node_limit=0 must report completed=False.
    loose: list[list[dict[str, int] | None]] = [
        [{}, {"down": 15}, {"down": 15}, {"down": 15}],
        [{"across": 15}, None, None, None],
        [{"across": 15}, None, None, None],
        [{"across": 15}, None, None, None],
    ]
    res = count_solutions(4, 4, loose, limit=2, node_limit=0)
    assert isinstance(res, SolveResult)
    assert res.completed is False
    assert res.count == 0

    # Positional 4-arg SolveResult constructor works cleanly.
    sr = SolveResult(1, 3, 0, True)
    assert (sr.count, sr.prop_waves, sr.branches, sr.completed) == (1, 3, 0, True)


def test_tier_specs_primary_bands_and_verify_rejections() -> None:
    plugin = KakuroPlugin()
    rng = random.Random(2026)
    bounds = {"easy": (1000, 1999), "medium": (2000, 2999), "hard": (3000, 3999)}

    for tier in ("easy", "medium", "hard"):
        spec = KAKURO_TIER_SPECS[tier]
        for idx in (1, 5):
            puzzle = plugin.generate_puzzle(tier, rng, idx, deadline_mono=time.monotonic() + 15)
            vr = plugin.verify_puzzle(puzzle)
            assert vr.ok is True, f"{puzzle.id} failed: {vr.errors}"
            assert vr.unique is True

            rows = puzzle.payload["rows"]
            cols = puzzle.payload["cols"]
            assert (rows, cols) in spec.dims
            assert puzzle.difficulty_metrics["max_run_length"] <= spec.max_run_len
            lo, hi = bounds[tier]
            assert lo <= puzzle.difficulty_metrics["primary"] <= hi
            if tier == "easy":
                assert puzzle.difficulty_metrics["branches"] == 0

    # Tampered hash rejected
    easy_p = plugin.generate_puzzle("easy", random.Random(11), 1)
    bad_hash = copy.deepcopy(easy_p)
    bad_hash.puzzle_hash = "0" * 64
    vr_hash = plugin.verify_puzzle(bad_hash)
    assert vr_hash.ok is False

    # Multi-solution 5x5 board rejected with unique=False
    ambig_cells: list[list[dict[str, int] | None]] = [
        [{}, {"down": 15}, {"down": 15}, {"down": 15}, {}],
        [{"across": 15}, None, None, None, {}],
        [{"across": 15}, None, None, None, {}],
        [{"across": 15}, None, None, None, {}],
        [{}, {}, {}, {}, {}],
    ]
    ambig_payload = {"rows": 5, "cols": 5, "cells": ambig_cells}
    ambig_spec = copy.deepcopy(easy_p)
    ambig_spec.payload = ambig_payload
    ambig_spec.puzzle_hash = compute_puzzle_hash("kakuro", ambig_payload, "1.0")
    vr_ambig = plugin.verify_puzzle(ambig_spec)
    assert vr_ambig.ok is False
    assert vr_ambig.unique is False


def test_set_cells_atomic_rejection_noop_and_solve() -> None:
    plugin = KakuroPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(99), 1)
    inst = plugin.create_instance(puzzle)
    limits = plugin.meta.default_limits["easy"]
    budget = StepBudget(
        remaining_steps=limits.max_steps,
        remaining_calls=limits.max_tool_calls,
        max_batch_size=limits.max_batch_size,
    )

    rows = puzzle.payload["rows"]
    cols = puzzle.payload["cols"]
    cells = puzzle.payload["cells"]
    whites = [
        (r, c) for r in range(rows) for c in range(cols) if cells[r][c] is None
    ]
    wall_coord = next(
        (r, c) for r in range(rows) for c in range(cols) if cells[r][c] == {}
    )
    clue_coord = next(
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if isinstance(cells[r][c], dict) and cells[r][c]
    )
    w0, w1 = whites[0], whites[1]

    base_snap = copy.deepcopy(inst.snapshot())
    base_ascii = inst.render_ascii()

    bad_batches: list[dict[str, Any]] = [
        {},
        {"edits": []},
        {"edits": "nope"},
        {"edits": [{"r": w0[0], "c": w0[1], "value": 1}], "extra": 1},
        # bool rejection (paired with a valid first edit to prove atomicity!)
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5}, {"r": True, "c": w1[1], "value": 2}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5}, {"r": w1[0], "c": False, "value": 2}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5}, {"r": w1[0], "c": w1[1], "value": True}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": False}]},
        # Non-int types
        {"edits": [{"r": w0[0], "c": w0[1], "value": 1.0}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": "5"}]},
        # Out of range value & coords
        {"edits": [{"r": w0[0], "c": w0[1], "value": -1}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": 10}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5}, {"r": -1, "c": 1, "value": 2}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5}, {"r": rows, "c": 1, "value": 2}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5}, {"r": 1, "c": cols, "value": 2}]},
        # Wall & clue cells
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5}, {"r": wall_coord[0], "c": wall_coord[1], "value": 2}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5}, {"r": clue_coord[0], "c": clue_coord[1], "value": 2}]},
        # Duplicate (r, c) in same batch
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5}, {"r": w0[0], "c": w0[1], "value": 5}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5}, {"r": w0[0], "c": w0[1], "value": 6}]},
        # Missing/extra keys in edit item
        {"edits": [{"r": w0[0], "c": w0[1]}]},
        {"edits": [{"r": w0[0], "c": w0[1], "value": 5, "v": 5}]},
    ]

    for payload in bad_batches:
        out = inst.apply_tool_call("set_cells", payload, budget)
        assert out.valid is False, f"Expected rejection for {payload!r}"
        assert out.steps_delta == 0
        assert out.chance_reset is False
        assert out.terminal is None
        assert inst.snapshot() == base_snap
        assert inst.render_ascii() == base_ascii

    # Batch size overflow -> atomic reject
    tight_batch = StepBudget(remaining_steps=50, remaining_calls=10, max_batch_size=1)
    out_batch = inst.apply_tool_call(
        "set_cells",
        {"edits": [{"r": w0[0], "c": w0[1], "value": 3}, {"r": w1[0], "c": w1[1], "value": 4}]},
        tight_batch,
    )
    assert out_batch.valid is False and out_batch.steps_delta == 0
    assert inst.snapshot() == base_snap

    # Step budget overflow -> atomic reject (changed_count=2 > remaining_steps=1)
    tight_steps = StepBudget(remaining_steps=1, remaining_calls=10, max_batch_size=10)
    out_steps = inst.apply_tool_call(
        "set_cells",
        {"edits": [{"r": w0[0], "c": w0[1], "value": 3}, {"r": w1[0], "c": w1[1], "value": 4}]},
        tight_steps,
    )
    assert out_steps.valid is False and out_steps.steps_delta == 0
    assert inst.snapshot() == base_snap

    # Valid no-op on empty cell (value=0) -> valid=True, steps_delta=0 (even with remaining_steps=0)
    zero_steps = StepBudget(remaining_steps=0, remaining_calls=10, max_batch_size=10)
    noop_empty = inst.apply_tool_call(
        "set_cells", {"edits": [{"r": w0[0], "c": w0[1], "value": 0}]}, zero_steps
    )
    assert noop_empty.valid is True
    assert noop_empty.steps_delta == 0
    assert noop_empty.chance_reset is False
    assert inst.snapshot() == base_snap

    # Place one digit
    ok1 = inst.apply_tool_call(
        "set_cells", {"edits": [{"r": w0[0], "c": w0[1], "value": 7}]}, budget
    )
    assert ok1.valid is True and ok1.steps_delta == 1
    assert ok1.frames and ok1.frames[0]["anim_hint"]["type"] == "set_cells"
    assert ok1.frames[0]["anim_hint"]["cells"] == [
        {"r": w0[0], "c": w0[1], "value": 7, "prev": 0}
    ]

    # Repeat same digit -> no-op
    noop_same = inst.apply_tool_call(
        "set_cells", {"edits": [{"r": w0[0], "c": w0[1], "value": 7}]}, zero_steps
    )
    assert noop_same.valid is True and noop_same.steps_delta == 0

    # Mixed batch: 1 unchanged + 1 changed -> succeeds with remaining_steps=1 and steps_delta=1
    mixed = inst.apply_tool_call(
        "set_cells",
        {"edits": [{"r": w0[0], "c": w0[1], "value": 7}, {"r": w1[0], "c": w1[1], "value": 2}]},
        tight_steps,
    )
    assert mixed.valid is True and mixed.steps_delta == 1

    # Clear one cell back to 0
    clr = inst.apply_tool_call(
        "set_cells", {"edits": [{"r": w0[0], "c": w0[1], "value": 0}]}, budget
    )
    assert clr.valid is True and clr.steps_delta == 1
    assert inst.snapshot()["state"]["grid"][w0[0]][w0[1]] == 0

    # Solve with solution witness
    sol = puzzle.witness["solution"]
    all_edits = [{"r": r, "c": c, "value": sol[r][c]} for r, c in whites]
    solved_out = inst.apply_tool_call("set_cells", {"edits": all_edits}, budget)
    assert solved_out.valid is True
    assert solved_out.terminal == TerminalReason.SOLVED
    assert solved_out.frames[-1]["anim_hint"]["type"] == "solved"
    assert inst.snapshot()["meta"]["solved"] is True

    # Further edits after solved are rejected atomically
    post = inst.apply_tool_call(
        "set_cells", {"edits": [{"r": w0[0], "c": w0[1], "value": 0}]}, budget
    )
    assert post.valid is False and post.steps_delta == 0


def test_clear_board_semantics() -> None:
    plugin = KakuroPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(123), 1)
    inst = plugin.create_instance(puzzle)

    tool_names = {t["name"] for t in inst.tools()}
    assert tool_names == {"set_cells", "clear_board"}
    assert "reset" not in tool_names
    assert "restart" not in tool_names

    budget = StepBudget(remaining_steps=50, remaining_calls=20, max_batch_size=40)

    # Extra arguments rejected
    bad = inst.apply_tool_call("clear_board", {"foo": 1}, budget)
    assert bad.valid is False and bad.steps_delta == 0 and bad.chance_reset is False

    # Already empty -> no-op, steps_delta=0, chance_reset=False
    empty_out = inst.apply_tool_call("clear_board", {}, budget)
    assert empty_out.valid is True
    assert empty_out.steps_delta == 0
    assert empty_out.chance_reset is False
    assert empty_out.terminal is None

    # Fill 2 white cells
    cells = puzzle.payload["cells"]
    whites = [
        (r, c)
        for r in range(puzzle.payload["rows"])
        for c in range(puzzle.payload["cols"])
        if cells[r][c] is None
    ]
    inst.apply_tool_call(
        "set_cells",
        {"edits": [{"r": whites[0][0], "c": whites[0][1], "value": 4}, {"r": whites[1][0], "c": whites[1][1], "value": 5}]},
        budget,
    )
    filled_snap = copy.deepcopy(inst.snapshot())
    assert filled_snap["meta"]["filled_count"] == 2

    # Insufficient step budget -> atomic reject
    zero_budget = StepBudget(remaining_steps=0, remaining_calls=10, max_batch_size=40)
    rej = inst.apply_tool_call("clear_board", {}, zero_budget)
    assert rej.valid is False and rej.steps_delta == 0 and rej.chance_reset is False
    assert inst.snapshot() == filled_snap

    # Valid clear_board -> steps_delta=1, chance_reset=False, anim_hint="clear_board"
    cleared = inst.apply_tool_call("clear_board", {}, budget)
    assert cleared.valid is True
    assert cleared.steps_delta == 1
    assert cleared.chance_reset is False
    assert cleared.terminal is None
    assert cleared.frames and cleared.frames[0]["anim_hint"]["type"] == "clear_board"
    assert len(cleared.frames[0]["anim_hint"]["cells"]) == 2
    assert inst.snapshot()["meta"]["filled_count"] == 0
    assert inst.snapshot()["meta"]["total_steps"] == 3


def test_render_ascii_rich_and_snapshot_shape() -> None:
    assert format_ascii_cell({}, 0) == "#####"
    assert format_ascii_cell({"down": 16, "across": 7}, 0) == "16\\ 7"
    assert format_ascii_cell({"down": 16}, 0) == "16\\--"
    assert format_ascii_cell({"across": 7}, 0) == "--\\ 7"
    assert format_ascii_cell(None, 0) == "  .  "
    assert format_ascii_cell(None, 5) == "  5  "
    for s in (
        format_ascii_cell({}, 0),
        format_ascii_cell({"down": 16, "across": 7}, 0),
        format_ascii_cell({"down": 16}, 0),
        format_ascii_cell({"across": 7}, 0),
        format_ascii_cell(None, 0),
        format_ascii_cell(None, 5),
    ):
        assert len(s) == 5

    # Build a 3x3 instance and check conflict annotations (duplicate + over sum + wrong sum)
    game = KakuroGame(3, 3, _make_sample_3x3(a1=5, a2=7, d1=4, d2=8))
    game.set_value(1, 1, 3)
    game.set_value(1, 2, 3)  # duplicate 3 AND over sum 6 > 5
    game.set_value(2, 1, 2)  # down (0,1)=4 has 3+2=5 > 4
    game.set_value(2, 2, 1)  # across (2,0)=7 has 2+1=3 != 7 (wrong sum)

    from puregamebench.games.kakuro.render import (
        build_kakuro_snapshot,
        kakuro_to_rich,
        render_kakuro_ascii,
    )

    asc = render_kakuro_ascii(game)
    assert "c0" in asc and "c2" in asc
    assert "r0" in asc and "r2" in asc
    assert "#####" in asc
    assert " 4\\--" in asc
    assert "--\\ 5" in asc
    assert "  3  " in asc
    assert "duplicate 3" in asc
    assert "over sum" in asc
    assert "wrong sum" in asc

    snap = build_kakuro_snapshot(game, total_steps=4)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "kakuro"
    assert set(snap["state"].keys()) == {
        "rows",
        "cols",
        "cells",
        "grid",
        "conflicts",
        "satisfied_runs",
    }
    assert set(snap["meta"].keys()) == {
        "filled_count",
        "total_white",
        "satisfied_runs",
        "total_runs",
        "conflict_count",
        "total_steps",
        "solved",
    }
    assert snap["anim_hint"] == {"type": "idle"}
    assert snap["meta"]["conflict_count"] == 4
    assert snap["meta"]["solved"] is False

    console = Console(force_terminal=True, width=100, record=True)
    with console.capture() as cap:
        console.print(kakuro_to_rich(game), end="")
    assert "Conflicts: 4" in cap.get()


def test_strict_anonymization_all_surfaces() -> None:
    plugin = KakuroPlugin()
    code = game_prompt_code("kakuro")
    assert code == "game17"
    other_codes_re = re.compile(
        r"\b(?:"
        + "|".join(re.escape(c) for k, c in GAME_PROMPT_CODES.items() if k != "kakuro")
        + r")\b"
    )

    def assert_clean(text: str, puzzle_id: str, surface: str) -> None:
        assert puzzle_id.lower() not in text.lower(), f"{surface} leaked puzzle.id"
        m = _FORBIDDEN_RE.search(text)
        assert m is None, f"{surface} leaked forbidden term {m.group(0)!r}"
        mo = other_codes_re.search(text)
        assert mo is None, f"{surface} leaked other game code {mo.group(0)!r}"

    rng = random.Random(777)
    for tier in ("easy", "medium", "hard"):
        puzzle = plugin.generate_puzzle(tier, rng, 1, deadline_mono=time.monotonic() + 15)
        inst = plugin.create_instance(puzzle)
        sp = inst.system_prompt()
        im = inst.initial_message()
        asc = inst.render_ascii()
        tools_json = json.dumps(inst.tools(), ensure_ascii=False)

        assert re.search(r"\bgame17\b", sp), f"[{tier}] system_prompt missing game17"
        assert re.search(r"\bgame17\b", im), f"[{tier}] initial_message missing game17"

        for surface, blob in (
            ("system_prompt", sp),
            ("initial_message", im),
            ("render_ascii", asc),
            ("tools", tools_json),
        ):
            assert_clean(blob, puzzle.id, f"{tier}:{surface}")

        limits = plugin.meta.default_limits[tier]
        budget = StepBudget(
            remaining_steps=limits.max_steps,
            remaining_calls=limits.max_tool_calls,
            max_batch_size=limits.max_batch_size,
        )

        # Invalid tool & bad edit feedbacks
        err_unknown = inst.apply_tool_call("__unknown__", {}, budget)
        assert_clean(err_unknown.feedback, puzzle.id, f"{tier}:err_unknown")
        err_wall = inst.apply_tool_call(
            "set_cells", {"edits": [{"r": 0, "c": 0, "value": 1}]}, budget
        )
        assert_clean(err_wall.feedback, puzzle.id, f"{tier}:err_wall")

        # Partial edit + clear_board feedback
        w0 = next(
            (r, c)
            for r in range(puzzle.payload["rows"])
            for c in range(puzzle.payload["cols"])
            if puzzle.payload["cells"][r][c] is None
        )
        part = inst.apply_tool_call(
            "set_cells", {"edits": [{"r": w0[0], "c": w0[1], "value": 9}]}, budget
        )
        assert_clean(part.feedback, puzzle.id, f"{tier}:partial")
        clr = inst.apply_tool_call("clear_board", {}, budget)
        assert_clean(clr.feedback, puzzle.id, f"{tier}:clear_board")

        # Witness replay to SOLVED
        inst_solve = plugin.create_instance(puzzle)
        for tc in puzzle.witness["tool_calls"]:
            out = inst_solve.apply_tool_call(tc["name"], tc["arguments"], budget)
            assert_clean(out.feedback, puzzle.id, f"{tier}:solve_feedback")
        assert out.terminal == TerminalReason.SOLVED


def test_deadline_timeout() -> None:
    plugin = KakuroPlugin()
    with pytest.raises(TimeoutError):
        plugin.generate_puzzle(
            "hard", random.Random(1), 1, deadline_mono=time.monotonic() - 1.0
        )
