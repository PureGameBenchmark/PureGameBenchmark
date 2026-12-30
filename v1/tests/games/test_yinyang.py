"""Unit, brute-force soundness, atomicity, contract, and anti-leak tests for Yin-Yang (game18)."""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import replace
import json
import random
import re
import time

import pytest
from rich.console import Console

from puregamebench.core.protocol import (
    DEFAULT_TIER_TIMEOUTS,
    GAME_PROMPT_CODES,
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    compute_puzzle_hash,
    game_prompt_code,
)
from puregamebench.games.yinyang import (
    PLUGIN,
    SolveResult,
    YinYangGame,
    YinYangPlugin,
    count_solutions,
    get_plugin,
    validate_payload,
)
from puregamebench.games.yinyang.generator import YINYANG_TIER_SPECS
from tests.games.contract import assert_plugin_contract


# ---------------------------------------------------------------------------
# Naive rule-only brute-force enumerator (NO checkerboard/border/Tarjan rules)
# ---------------------------------------------------------------------------


def _is_valid_full_naive(board: list[str], rows: int, cols: int) -> bool:
    """Check raw Yin-Yang win conditions directly from first principles."""
    # No 2x2 monochrome block
    for r in range(rows - 1):
        base = r * cols
        for c in range(cols - 1):
            ch = board[base + c]
            if (
                board[base + c + 1] == ch
                and board[base + cols + c] == ch
                and board[base + cols + c + 1] == ch
            ):
                return False

    # Single 4-connected region for W and for B (both must be non-empty)
    for target in ("W", "B"):
        total = 0
        start = -1
        for i, ch in enumerate(board):
            if ch == target:
                total += 1
                if start == -1:
                    start = i
        if total == 0:
            return False
        seen = {start}
        q = deque([start])
        while q:
            u = q.popleft()
            ur, uc = divmod(u, cols)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = ur + dr, uc + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    ni = nr * cols + nc
                    if ni not in seen and board[ni] == target:
                        seen.add(ni)
                        q.append(ni)
        if len(seen) != total:
            return False
    return True


def _bruteforce_count(rows: int, cols: int, givens: list[str], limit: int = 2) -> int:
    """Exhaustively enumerate completions using ONLY the raw 2x2 monochrome definition."""
    board = [givens[r][c] for r in range(rows) for c in range(cols)]
    # Early check for already-filled monochrome 2x2
    for r in range(rows - 1):
        for c in range(cols - 1):
            ch = board[r * cols + c]
            if (
                ch != "."
                and board[r * cols + c + 1] == ch
                and board[(r + 1) * cols + c] == ch
                and board[(r + 1) * cols + c + 1] == ch
            ):
                return 0

    empties = [i for i, ch in enumerate(board) if ch == "."]
    n_empty = len(empties)

    # Precompute 2x2 checks that become complete as soon as empties[k] is assigned.
    pos_in_order = {idx: k for k, idx in enumerate(empties)}
    complete_quads: list[list[tuple[int, int, int, int]]] = [[] for _ in range(n_empty)]
    for r in range(rows - 1):
        for c in range(cols - 1):
            quad = (
                r * cols + c,
                r * cols + c + 1,
                (r + 1) * cols + c,
                (r + 1) * cols + c + 1,
            )
            last_k = -1
            for qidx in quad:
                if qidx in pos_in_order and pos_in_order[qidx] > last_k:
                    last_k = pos_in_order[qidx]
            if last_k >= 0:
                complete_quads[last_k].append(quad)

    found = 0

    def _rec(k: int) -> None:
        nonlocal found
        if found >= limit:
            return
        if k == n_empty:
            if _is_valid_full_naive(board, rows, cols):
                found += 1
            return
        idx = empties[k]
        quads_here = complete_quads[k]
        for ch in ("W", "B"):
            board[idx] = ch
            bad = False
            for a, b, c_, d in quads_here:
                if board[a] == ch and board[b] == ch and board[c_] == ch and board[d] == ch:
                    bad = True
                    break
            if not bad:
                _rec(k + 1)
                if found >= limit:
                    break
        board[idx] = "."

    _rec(0)
    return found


def _make_sample_puzzle(givens: list[str], tier: str = "easy") -> PuzzleSpec:
    rows = len(givens)
    cols = len(givens[0])
    payload = {"rows": rows, "cols": cols, "givens": givens}
    return PuzzleSpec(
        id=f"yinyang-{tier}-99",
        game_id="yinyang",
        tier=tier,  # type: ignore[arg-type]
        seed=1,
        payload=payload,
        witness={"tool_calls": []},
        puzzle_hash=compute_puzzle_hash("yinyang", payload, "1.0"),
        difficulty_metrics={"primary": 1100},
    )


# Valid 4x4 complete Yin-Yang solution:
#   W W W B
#   W B B B
#   W B W W
#   B B W B  <- wait (3,3)=B isolated! Use verified solution below:
#   W W W W  <- row 0
# Let's define an exact verified 4x4 solution:
#   W W B B
#   W B B W
#   W B W W
#   B B W W  <- (2,2)-(3,3) is 2x2 W! Instead:
#   W W W B
#   W B W B
#   W B B B
#   W W W B  <- check: W is C-shape (0,0..2),(1,0),(1,2),(2,0),(3,0..2) -> 9 cells, 1 comp!
#              B is (0,3),(1,3),(2,1..3),(3,3) -> 6 cells, 1 comp!
#              (3,2)=W, (3,3)=B. Check every 2x2: none all W or all B!
VALID_4X4 = [
    "WWWB",
    "WBWB",
    "WBBB",
    "WWWB",
]

# Valid 5x5 solution whose ENTIRE outer border is 'W'!
VALID_5X5_ALL_WHITE_BORDER = [
    "WWWWW",
    "WBBBW",
    "WWWBW",
    "WBBBW",
    "WWWWW",
]


# ---------------------------------------------------------------------------
# 1. Plugin Contract & Metadata
# ---------------------------------------------------------------------------


def test_plugin_contract_and_metadata() -> None:
    plugin = YinYangPlugin()
    assert get_plugin() is PLUGIN
    assert isinstance(PLUGIN, YinYangPlugin)

    meta = plugin.meta
    assert meta.id == "yinyang"
    assert meta.name == "Yin-Yang"
    assert meta.phase == 5
    assert meta.category == "logic"
    assert meta.version == "1.0.0"
    assert meta.rules_version == "1.0"
    assert meta.has_hidden_state is False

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

    assert_plugin_contract(plugin)


# ---------------------------------------------------------------------------
# 2. Brute-Force Soundness Cross-Checks (4x4 >= 30, 5x5 >= 20)
# ---------------------------------------------------------------------------


def test_solver_soundness_bruteforce_4x4() -> None:
    assert _is_valid_full_naive(list("".join(VALID_4X4)), 4, 4)

    # First collect a pool of all valid 4x4 solutions? Even simpler, enumerate a few seeds
    # plus completely random partial 4x4 boards spanning 0, 1, and >=2 solutions.
    rng = random.Random(20260404)
    all_4x4_sols: list[list[str]] = []
    empty_4 = ["...."] * 4
    seed_res = count_solutions(4, 4, empty_4, limit=200, collect_solutions=True)
    assert seed_res.count > 0
    all_4x4_sols = [list(s) for s in seed_res.solutions]

    seen_zero = 0
    seen_one = 0
    seen_multi = 0

    for i in range(45):
        if i < 20:
            # Pure random partial board (3 to 10 random clues)
            grid = [["."] * 4 for _ in range(4)]
            k = rng.randint(3, 10)
            for idx in rng.sample(range(16), k):
                r, c = divmod(idx, 4)
                grid[r][c] = rng.choice(("W", "B"))
        elif i < 38:
            # Masked real solution (4 to 12 clues) -> mixes count==1 and count==2
            base = rng.choice(all_4x4_sols)
            grid = [["."] * 4 for _ in range(4)]
            k = rng.randint(4, 12)
            for idx in rng.sample(range(16), k):
                r, c = divmod(idx, 4)
                grid[r][c] = base[r][c]
        else:
            # Single-color-only border partial boards (0 opposite-color clues on border)
            grid = [["."] * 4 for _ in range(4)]
            border_coords = (
                [(0, c) for c in range(4)]
                + [(r, 3) for r in range(1, 4)]
                + [(3, c) for c in range(2, -1, -1)]
                + [(r, 0) for r in range(2, 0, -1)]
            )
            only_col = rng.choice(("W", "B"))
            for r, c in rng.sample(border_coords, rng.randint(2, 5)):
                grid[r][c] = only_col
            for r, c in rng.sample([(1, 1), (1, 2), (2, 1), (2, 2)], rng.randint(0, 2)):
                grid[r][c] = rng.choice(("W", "B"))

        givens = ["".join(row) for row in grid]
        bf = _bruteforce_count(4, 4, givens, limit=2)
        res = count_solutions(4, 4, givens, limit=2)
        assert isinstance(res, SolveResult)
        assert res.completed is True
        assert res.count == bf, f"4x4 mismatch on case {i}: givens={givens}, solver={res.count}, bf={bf}"
        for sol in res.solutions:
            assert _is_valid_full_naive(list("".join(sol)), 4, 4)

        if bf == 0:
            seen_zero += 1
        elif bf == 1:
            seen_one += 1
        else:
            seen_multi += 1

    assert seen_zero >= 5 and seen_one >= 3 and seen_multi >= 5


def test_solver_soundness_bruteforce_5x5() -> None:
    assert _is_valid_full_naive(list("".join(VALID_5X5_ALL_WHITE_BORDER)), 5, 5)

    rng = random.Random(20260505)
    # Build diverse valid 5x5 solutions using our solver from random sparse seeds.
    pool_5: list[list[str]] = [VALID_5X5_ALL_WHITE_BORDER]
    for _ in range(40):
        g = [["."] * 5 for _ in range(5)]
        for idx in rng.sample(range(25), 5):
            r, c = divmod(idx, 5)
            g[r][c] = rng.choice(("W", "B"))
        r_seed = count_solutions(5, 5, ["".join(row) for row in g], limit=1)
        if r_seed.count == 1:
            pool_5.append(list(r_seed.solutions[0]))

    assert len(pool_5) >= 8

    seen_zero = 0
    seen_one = 0
    seen_multi = 0

    for i in range(28):
        if i < 10:
            # Random partial 5x5 boards (10 to 15 clues keeps brute force fast)
            grid = [["."] * 5 for _ in range(5)]
            for idx in rng.sample(range(25), rng.randint(10, 15)):
                r, c = divmod(idx, 5)
                grid[r][c] = rng.choice(("W", "B"))
        elif i < 23:
            # Masked real 5x5 solution (10 to 18 clues)
            base = rng.choice(pool_5)
            grid = [["."] * 5 for _ in range(5)]
            for idx in rng.sample(range(25), rng.randint(10, 18)):
                r, c = divmod(idx, 5)
                grid[r][c] = base[r][c]
        else:
            # Single-color-only outer border masked from all-white-border 5x5
            grid = [["."] * 5 for _ in range(5)]
            for r in range(1, 4):
                for c in range(1, 4):
                    if rng.random() < 0.78:
                        grid[r][c] = VALID_5X5_ALL_WHITE_BORDER[r][c]
            border_coords = (
                [(0, c) for c in range(5)]
                + [(r, 4) for r in range(1, 5)]
                + [(4, c) for c in range(3, -1, -1)]
                + [(r, 0) for r in range(3, 0, -1)]
            )
            for r, c in rng.sample(border_coords, rng.randint(3, 7)):
                grid[r][c] = "W"

        givens = ["".join(row) for row in grid]
        bf = _bruteforce_count(5, 5, givens, limit=2)
        res = count_solutions(5, 5, givens, limit=2)
        assert res.completed is True
        assert res.count == bf, f"5x5 mismatch on case {i}: givens={givens}, solver={res.count}, bf={bf}"
        for sol in res.solutions:
            assert _is_valid_full_naive(list("".join(sol)), 5, 5)

        if bf == 0:
            seen_zero += 1
        elif bf == 1:
            seen_one += 1
        else:
            seen_multi += 1

    assert seen_zero >= 3 and seen_one >= 3 and seen_multi >= 3


def test_solver_edge_cases_single_color_border_and_rules() -> None:
    # 1) Single color on outer border: (0,0)=W and (0,3)=W ONLY on border, while a valid
    #    solution places B on (0,1) and (0,2)!
    #    Valid 4x4:
    #      W B B W
    #      W B W W
    #      W B B W
    #      W W W W  <- check W: (0,0),(1,0),(2,0),(3,0..3),(2,3),(1,3),(0,3),(1,2) -> 1 comp!
    #                  check B: (0,1),(0,2),(1,1),(2,1),(2,2) -> 1 comp!
    #                  check 2x2: (2,2)=B so bottom-right ok; (0,1)=B so top-left ok!
    border_gap_b = [
        "WBBW",
        "WBWW",
        "WBBW",
        "WWWW",
    ]
    assert _is_valid_full_naive(list("".join(border_gap_b)), 4, 4)
    givens_single_border = [
        "W..W",
        ".BWW",
        ".BB.",
        "....",
    ]
    res = count_solutions(4, 4, givens_single_border, limit=2)
    bf = _bruteforce_count(4, 4, givens_single_border, limit=2)
    assert res.completed is True
    assert res.count == bf and res.count >= 1

    # 2) Single-color border on 5x5 must NOT force all empty border cells to 'W'
    #    (both all-W-border and B-touching-border solutions exist -> count == 2).
    givens_all_w_border_corners = [
        "W...W",
        ".BBB.",
        ".WWB.",
        ".BBB.",
        "W...W",
    ]
    res5 = count_solutions(5, 5, givens_all_w_border_corners, limit=2)
    assert res5.completed is True
    assert res5.count == _bruteforce_count(5, 5, givens_all_w_border_corners, limit=2) == 2

    # 2b) Entirely monochrome outer border solution itself IS valid and uniquely solved
    givens_full_w_border = [
        "WWWWW",
        "W.B.W",
        "W.W.W",
        "W.B.W",
        "WWWWW",
    ]
    res5_exact = count_solutions(5, 5, givens_full_w_border, limit=2)
    assert res5_exact.completed is True
    assert res5_exact.count == _bruteforce_count(5, 5, givens_full_w_border, limit=2)
    assert res5_exact.count >= 1
    assert count_solutions(5, 5, VALID_5X5_ALL_WHITE_BORDER, limit=2).count == 1

    # 3) 4-transition outer border (W, B, W, B clockwise) -> immediate contradiction, 0 branches
    alt_border = [
        "W..B",
        "....",
        "....",
        "B..W",
    ]
    res_alt = count_solutions(4, 4, alt_border, limit=2)
    assert res_alt.completed is True
    assert res_alt.count == 0
    assert res_alt.branches == 0

    # 4) 2x2 diagonal checkerboard -> immediate contradiction, 0 branches
    checker = [
        "....",
        ".WB.",
        ".BW.",
        "....",
    ]
    res_chk = count_solutions(4, 4, checker, limit=2)
    assert res_chk.completed is True
    assert res_chk.count == 0
    assert res_chk.branches == 0

    # 5) 2x2 checkerboard forcing + articulation-point + isolated-empty rules (0 branches)
    #    On VALID_4X4, removing (1,2)=W leaves (1,1)=B, (2,1)=B, (2,2)=B (3-of-a-kind) and
    #    removing (2,0)=W leaves (1,0)=W and (3,0)=W separated only by (2,0) (articulation point!).
    artic_board = [
        "WWWB",
        "WBWB",
        ".BBB",
        "WWWB",
    ]
    res_art = count_solutions(4, 4, artic_board, limit=2)
    assert res_art.completed is True and res_art.count == 1 and res_art.branches == 0
    assert list(res_art.solutions[0]) == VALID_4X4

    #    Removing (1,0)=W leaves (1,0) surrounded by (0,0)=W, (2,0)=W, (1,1)=B;
    #    removing (2,1)=B in VALID_4X4 has (1,1)=B, (2,2)=B, (1,2)=W -> diagonal B forces (2,1)=B!
    diag_board = [
        "WWWB",
        "WBWB",
        "W.BB",
        "WWWB",
    ]
    res_diag = count_solutions(4, 4, diag_board, limit=2)
    assert res_diag.completed is True and res_diag.count == 1 and res_diag.branches == 0
    assert list(res_diag.solutions[0]) == VALID_4X4

    #    Removing (0,0)=W leaves (0,0) with all orthogonal neighbors (0,1)=W, (1,0)=W while count(B)>=1
    iso_board = [
        ".WWB",
        "WBWB",
        "WBBB",
        "WWWB",
    ]
    res_iso = count_solutions(4, 4, iso_board, limit=2)
    assert res_iso.completed is True and res_iso.count == 1 and res_iso.branches == 0
    assert list(res_iso.solutions[0]) == VALID_4X4

    # 6) node_limit interruption reports completed=False (never falsely claims unique)
    res_cut = count_solutions(10, 10, ["." * 10 for _ in range(10)], limit=2, node_limit=1)
    assert res_cut.completed is False


# ---------------------------------------------------------------------------
# 3. Win Validation on Full Boards
# ---------------------------------------------------------------------------


def test_full_board_win_validation() -> None:
    # Valid 4x4
    g_ok = YinYangGame(4, 4, VALID_4X4)
    assert g_ok.is_solved() is True
    assert g_ok.violations_2x2() == []
    assert g_ok.white_components() == 1
    assert g_ok.black_components() == 1

    # Full 4x4 with 2x2 all-W monochrome block at (0, 0)
    mono_w = [
        "WWBB",
        "WWBB",
        "WBBB",
        "WWWB",
    ]
    g_mw = YinYangGame(4, 4, mono_w)
    assert g_mw.is_solved() is False
    assert [0, 0] in g_mw.violations_2x2()
    assert [0, 2] in g_mw.violations_2x2()

    # Full 4x4 with 2x2 all-B monochrome block
    mono_b = [
        "WWWB",
        "WBBB",
        "WBBB",
        "WWWB",
    ]
    g_mb = YinYangGame(4, 4, mono_b)
    assert g_mb.is_solved() is False
    assert g_mb.violations_2x2() == [[1, 1], [1, 2]]

    # Full 4x4 with zero 2x2 monochrome blocks, but disconnected W and B (stripes)
    stripes = [
        "WWWW",
        "BBBB",
        "WWWW",
        "BBBB",
    ]
    g_st = YinYangGame(4, 4, stripes)
    assert g_st.violations_2x2() == []
    assert g_st.white_components() == 2
    assert g_st.black_components() == 2
    assert g_st.is_solved() is False

    # Full 4x4 with W connected (1 comp) and B disconnected (2 comps), zero 2x2 violations
    disc_b = [
        "BWWB",
        "WWWB",
        "BWWB",
        "BBWB",
    ]
    # Wait (1,1)-(2,2) check: row1 W,W,W,B; row2 B,W,W,B -> (1,1)=W,(1,2)=W,(2,1)=W,(2,2)=W is 2x2 W.
    # Instead use clean 1-W-comp, 2-B-comp, 0-violation 4x4:
    #   B W W B
    #   W W B W
    #   W B W W
    #   B W W B  <- B has 6 comps, W has 1? No, checkerboard! Let's build exact:
    disc_b = [
        "BWWW",
        "BWBW",
        "WWBW",
        "WBBW",
    ]
    g_db = YinYangGame(4, 4, disc_b)
    assert g_db.violations_2x2() == []
    assert g_db.white_components() == 1
    assert g_db.black_components() == 2
    assert g_db.is_solved() is False

    # Mirror for disconnected W (2 comps), connected B (1 comp), zero 2x2 violations
    disc_w = [row.translate(str.maketrans("WB", "BW")) for row in disc_b]
    g_dw = YinYangGame(4, 4, disc_w)
    assert g_dw.violations_2x2() == []
    assert g_dw.white_components() == 2
    assert g_dw.black_components() == 1
    assert g_dw.is_solved() is False


# ---------------------------------------------------------------------------
# 4. Atomic Tool Validation, No-Op, Budget, Solve Trigger & clear_board()
# ---------------------------------------------------------------------------


def test_set_cells_atomic_rejections_and_noop_and_solve() -> None:
    plugin = YinYangPlugin()
    puzzle = _make_sample_puzzle(
        [
            "W..B",
            "WBWB",
            "WBBB",
            "WWWB",
        ]
    )
    inst = plugin.create_instance(puzzle)
    assert inst.fixed_initial_context() is True
    assert inst.public_secret_truth() is None

    budget = StepBudget(remaining_steps=10, remaining_calls=20, max_batch_size=10)
    snap_before = copy.deepcopy(inst.snapshot())
    ascii_before = inst.render_ascii()

    bad_calls: list[dict[str, object]] = [
        # Empty list
        {"edits": []},
        # bool coordinates mixed after a valid edit -> must reject atomically!
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": True, "c": 2, "color": "W"}]},
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": 0, "c": False, "color": "W"}]},
        # Non-int coords
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": 0.0, "c": 2, "color": "W"}]},
        {"edits": [{"r": "0", "c": 1, "color": "W"}]},
        # Out of bounds
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": -1, "c": 2, "color": "W"}]},
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": 4, "c": 2, "color": "W"}]},
        {"edits": [{"r": 0, "c": 4, "color": "W"}]},
        # Editing locked given cell after valid edit -> must reject atomically!
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": 0, "c": 0, "color": "B"}]},
        {"edits": [{"r": 0, "c": 0, "color": "clear"}]},
        # Invalid color
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": 0, "c": 2, "color": "w"}]},
        {"edits": [{"r": 0, "c": 1, "color": "."}]},
        {"edits": [{"r": 0, "c": 1, "color": "X"}]},
        {"edits": [{"r": 0, "c": 1, "color": True}]},
        # Duplicate (r, c) in same batch
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": 0, "c": 1, "color": "W"}]},
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": 0, "c": 1, "color": "B"}]},
        # Unexpected / missing keys
        {"edits": [{"r": 0, "c": 1, "color": "W", "extra": 1}]},
        {"edits": [{"r": 0, "c": 1}]},
        {"edits": [{"r": 0, "c": 1, "color": "W"}], "extra": True},
        {"cells": [{"r": 0, "c": 1, "color": "W"}]},
    ]

    for args in bad_calls:
        out = inst.apply_tool_call("set_cells", args, budget)
        assert out.valid is False, f"Expected reject for {args!r}"
        assert out.steps_delta == 0
        assert out.chance_reset is False
        assert out.terminal is None
        assert inst.snapshot() == snap_before, f"State mutated on rejected {args!r}"
        assert inst.render_ascii() == ascii_before

    # Exceeding budget.max_batch_size -> atomic reject
    tiny_batch = StepBudget(remaining_steps=10, remaining_calls=20, max_batch_size=1)
    out_mb = inst.apply_tool_call(
        "set_cells",
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": 0, "c": 2, "color": "W"}]},
        tiny_batch,
    )
    assert out_mb.valid is False and out_mb.steps_delta == 0
    assert inst.snapshot() == snap_before

    # Exceeding budget.remaining_steps -> atomic reject (NO partial update!)
    tiny_steps = StepBudget(remaining_steps=1, remaining_calls=20, max_batch_size=10)
    out_ms = inst.apply_tool_call(
        "set_cells",
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": 0, "c": 2, "color": "W"}]},
        tiny_steps,
    )
    assert out_ms.valid is False and out_ms.steps_delta == 0
    assert inst.snapshot() == snap_before

    # Valid no-op on empty cell (clear -> clear)
    out_noop = inst.apply_tool_call(
        "set_cells",
        {"edits": [{"r": 0, "c": 1, "color": "clear"}]},
        StepBudget(remaining_steps=0, remaining_calls=20, max_batch_size=10),
    )
    assert out_noop.valid is True
    assert out_noop.steps_delta == 0
    assert out_noop.chance_reset is False
    assert out_noop.terminal is None
    assert inst.snapshot() == snap_before

    # Mixed 1 real change + 1 no-op fits inside remaining_steps=1
    out_one = inst.apply_tool_call(
        "set_cells",
        {"edits": [{"r": 0, "c": 1, "color": "W"}, {"r": 0, "c": 2, "color": "clear"}]},
        tiny_steps,
    )
    assert out_one.valid is True
    assert out_one.steps_delta == 1
    assert out_one.terminal is None
    assert len(out_one.frames) == 1
    assert out_one.frames[0]["anim_hint"] == {
        "type": "set_cells",
        "cells": [{"r": 0, "c": 1, "color": "W", "prev": "."}],
    }

    # Final edit completes puzzle -> TerminalReason.SOLVED
    out_win = inst.apply_tool_call(
        "set_cells",
        {"edits": [{"r": 0, "c": 2, "color": "W"}]},
        budget,
    )
    assert out_win.valid is True
    assert out_win.steps_delta == 1
    assert out_win.chance_reset is False
    assert out_win.terminal == TerminalReason.SOLVED
    assert out_win.frames[0]["meta"]["solved"] is True
    assert out_win.frames[0]["anim_hint"]["type"] == "solved"

    # Subsequent calls rejected once solved
    out_after = inst.apply_tool_call("clear_board", {}, budget)
    assert out_after.valid is False and out_after.steps_delta == 0


def test_clear_board_chance_reset_false_and_no_reset_alias() -> None:
    plugin = YinYangPlugin()
    puzzle = _make_sample_puzzle(
        [
            "W..B",
            "WBWB",
            "WBBB",
            "WWWB",
        ]
    )
    inst = plugin.create_instance(puzzle)
    tool_names = {t["name"] for t in inst.tools()}
    assert tool_names == {"set_cells", "clear_board"}
    assert "reset" not in tool_names
    assert "restart" not in tool_names

    budget = StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=10)

    # No-op clear_board when nothing placed by player
    out_empty = inst.apply_tool_call("clear_board", {}, budget)
    assert out_empty.valid is True
    assert out_empty.steps_delta == 0
    assert out_empty.chance_reset is False
    assert out_empty.terminal is None

    # Extra arg rejected
    out_bad = inst.apply_tool_call("clear_board", {"all": True}, budget)
    assert out_bad.valid is False and out_bad.steps_delta == 0

    # Place two player marks
    out_put = inst.apply_tool_call(
        "set_cells",
        {"edits": [{"r": 0, "c": 1, "color": "B"}, {"r": 0, "c": 2, "color": "B"}]},
        budget,
    )
    assert out_put.valid is True and out_put.steps_delta == 2
    snap_filled = copy.deepcopy(inst.snapshot())

    # clear_board with remaining_steps=0 rejected atomically
    out_zero = inst.apply_tool_call(
        "clear_board",
        {},
        StepBudget(remaining_steps=0, remaining_calls=5, max_batch_size=10),
    )
    assert out_zero.valid is False and out_zero.steps_delta == 0
    assert inst.snapshot() == snap_filled

    # Valid clear_board resets player marks, keeps givens, costs 1 step, chance_reset is False
    out_clr = inst.apply_tool_call("clear_board", {}, budget)
    assert out_clr.valid is True
    assert out_clr.steps_delta == 1
    assert out_clr.chance_reset is False
    assert out_clr.terminal is None
    assert len(out_clr.frames) == 1
    assert out_clr.frames[0]["anim_hint"]["type"] == "clear_board"
    assert len(out_clr.frames[0]["anim_hint"]["cells"]) == 2
    assert inst.snapshot()["state"]["grid"] == [
        "W..B",
        "WBWB",
        "WBBB",
        "WWWB",
    ]
    assert inst.snapshot()["meta"]["total_steps"] == 3


# ---------------------------------------------------------------------------
# 5. Payload Validation, Tier Specs, Verify Failure & Deadline
# ---------------------------------------------------------------------------


def test_validate_payload_and_verify_puzzle_rejections() -> None:
    with pytest.raises(ValueError):
        validate_payload(3, 4, ["...."] * 3)
    with pytest.raises(ValueError):
        validate_payload(True, 4, ["...."])
    with pytest.raises(ValueError):
        validate_payload(4, 4, ["....", "...X", "....", "...."])
    with pytest.raises(ValueError):
        validate_payload(4, 4, ["...", "....", "....", "...."])

    plugin = YinYangPlugin()
    p_easy = plugin.generate_puzzle(
        "easy", random.Random(77), 1, deadline_mono=time.monotonic() + 15
    )
    vr_ok = plugin.verify_puzzle(p_easy)
    assert vr_ok.ok is True and vr_ok.unique is True

    # Tampered hash
    vr_hash = plugin.verify_puzzle(replace(p_easy, puzzle_hash="0" * 64))
    assert vr_hash.ok is False

    # Multi-solution board rejected with unique=False
    blank_payload = {"rows": 6, "cols": 6, "givens": ["." * 6 for _ in range(6)]}
    blank_spec = replace(
        p_easy,
        payload=blank_payload,
        puzzle_hash=compute_puzzle_hash("yinyang", blank_payload, "1.0"),
    )
    vr_multi = plugin.verify_puzzle(blank_spec)
    assert vr_multi.ok is False and vr_multi.unique is False

    # Expired deadline raises TimeoutError
    with pytest.raises(TimeoutError):
        plugin.generate_puzzle(
            "easy", random.Random(77), 1, deadline_mono=time.monotonic() - 1.0
        )


def test_tier_dimensions_branches_and_primary_ranges() -> None:
    plugin = YinYangPlugin()
    rng = random.Random(20261206)
    bands = {
        "easy": (6, 6, 1000, 1999),
        "medium": (8, 8, 2000, 2999),
        "hard": (10, 10, 3000, 3999),
    }
    for tier, (exp_r, exp_c, lo, hi) in bands.items():
        spec = YINYANG_TIER_SPECS[tier]  # type: ignore[index]
        assert (spec.rows, spec.cols) == (exp_r, exp_c)
        puzzle = plugin.generate_puzzle(
            tier, rng, 1, deadline_mono=time.monotonic() + 15  # type: ignore[arg-type]
        )
        assert puzzle.payload["rows"] == exp_r
        assert puzzle.payload["cols"] == exp_c
        primary = puzzle.difficulty_metrics["primary"]
        assert lo <= primary <= hi
        vr = plugin.verify_puzzle(puzzle)
        assert vr.ok is True and vr.unique is True
        if tier == "easy":
            res = count_solutions(exp_r, exp_c, puzzle.payload["givens"], limit=2)
            assert res.completed is True and res.count == 1 and res.branches == 0


# ---------------------------------------------------------------------------
# 6. Render ASCII / Rich & Snapshot Shape
# ---------------------------------------------------------------------------


def test_render_ascii_rich_and_snapshot_contract() -> None:
    plugin = YinYangPlugin()
    puzzle = _make_sample_puzzle(
        [
            "W..B",
            "WW.B",
            "WBBB",
            "WWWB",
        ]
    )
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=10)
    inst.apply_tool_call("set_cells", {"edits": [{"r": 0, "c": 1, "color": "W"}]}, budget)

    asc = inst.render_ascii()
    assert "[W]" in asc and "[B]" in asc
    assert " W " in asc and " . " in asc
    assert "r0" in asc and "r3" in asc
    assert "c0" in asc and "c3" in asc
    assert "Filled: 14/16" in asc
    assert "(0,0)" in asc  # 2x2 all-W violation at top-left (0, 0)
    assert "component" in asc

    console = Console(force_terminal=True, width=100, record=True)
    with console.capture() as cap:
        console.print(inst.render_rich(), end="")
    assert cap.get().strip()

    snap = inst.snapshot(reveal_secret=False)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "yinyang"
    assert set(snap["state"].keys()) == {
        "rows",
        "cols",
        "givens",
        "grid",
        "violations_2x2",
        "white_components",
        "black_components",
    }
    assert snap["state"]["violations_2x2"] == [[0, 0]]
    assert set(snap["meta"].keys()) == {
        "given_count",
        "filled_count",
        "empty_count",
        "total_cells",
        "white_count",
        "black_count",
        "violation_count",
        "total_steps",
        "solved",
    }
    assert snap["meta"]["given_count"] == 13
    assert snap["meta"]["filled_count"] == 14
    assert snap["meta"]["empty_count"] == 2
    assert snap["meta"]["total_cells"] == 16
    assert snap["meta"]["violation_count"] == 1
    assert snap["meta"]["total_steps"] == 1
    assert snap["meta"]["solved"] is False
    assert snap["anim_hint"] == {"type": "idle"}


# ---------------------------------------------------------------------------
# 7. Strict English Prompt Anonymization (Anti-Leak)
# ---------------------------------------------------------------------------

_FORBIDDEN_RE = re.compile(
    r"(?:yin[\s_-]*yang|yinyang|shiromaru|kuromaru|阴阳|"
    r"\bcube\b|puregamebench|\bmarble\b|"
    r"kakuro|cross[\s_-]*sums?|cuboro|gravity[\s_-]*maze|thinkfun|"
    r"sudoku|nonogram|picross|slitherlink|\bloopy\b|minesweeper|sokoban)",
    re.IGNORECASE,
)


def test_strict_english_prompt_anonymization() -> None:
    plugin = YinYangPlugin()
    code = game_prompt_code("yinyang")
    assert code == "game18"
    other_codes_re = re.compile(
        r"\b(?:"
        + "|".join(re.escape(c) for k, c in GAME_PROMPT_CODES.items() if k != "yinyang")
        + r")\b"
    )
    rng = random.Random(31415)

    for tier in ("easy", "medium", "hard"):
        puzzle = plugin.generate_puzzle(
            tier, rng, 1, deadline_mono=time.monotonic() + 15  # type: ignore[arg-type]
        )
        inst = plugin.create_instance(puzzle)
        sp = inst.system_prompt()
        im = inst.initial_message()
        asc = inst.render_ascii()
        tools_blob = json.dumps(inst.tools(), ensure_ascii=False)

        assert re.search(rf"\b{code}\b", sp)
        assert re.search(rf"\b{code}\b", im)
        assert not other_codes_re.search(sp)
        assert not other_codes_re.search(im)

        limits = plugin.meta.default_limits[tier]  # type: ignore[index]
        budget = StepBudget(
            remaining_steps=limits.max_steps,
            remaining_calls=limits.max_tool_calls,
            max_batch_size=limits.max_batch_size,
        )
        err_unknown = inst.apply_tool_call("__no_such_tool__", {}, budget).feedback
        err_bad = inst.apply_tool_call(
            "set_cells", {"edits": [{"r": True, "c": 0, "color": "W"}]}, budget
        ).feedback
        clr_noop = inst.apply_tool_call("clear_board", {}, budget).feedback

        # Place one cell and clear it
        first_edit = puzzle.witness["tool_calls"][0]["arguments"]["edits"][0]
        put_fb = inst.apply_tool_call("set_cells", {"edits": [first_edit]}, budget).feedback
        clr_fb = inst.apply_tool_call("clear_board", {}, budget).feedback

        # Replay full witness to SOLVED
        solved_fb = ""
        for tc in puzzle.witness["tool_calls"]:
            out = inst.apply_tool_call(tc["name"], tc["arguments"], budget)
            assert not _FORBIDDEN_RE.search(out.feedback)
            assert puzzle.id.lower() not in out.feedback.lower()
            if out.terminal == TerminalReason.SOLVED:
                solved_fb = out.feedback
                break
        assert solved_fb

        for surface, blob in (
            ("system_prompt", sp),
            ("initial_message", im),
            ("render_ascii", asc),
            ("tools", tools_blob),
            ("err_unknown", err_unknown),
            ("err_bad", err_bad),
            ("clr_noop", clr_noop),
            ("put_fb", put_fb),
            ("clr_fb", clr_fb),
            ("solved_fb", solved_fb),
        ):
            assert puzzle.id.lower() not in blob.lower(), f"{tier} {surface} leaked puzzle.id"
            m = _FORBIDDEN_RE.search(blob)
            assert m is None, f"{tier} {surface} leaked forbidden term {m.group(0)!r}"
            assert not other_codes_re.search(blob), f"{tier} {surface} leaked wrong gameN"
