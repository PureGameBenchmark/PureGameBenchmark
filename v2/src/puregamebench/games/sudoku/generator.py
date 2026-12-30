"""Human-logic Sudoku difficulty grader and fast unique-solution generator."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import random
import time
from typing import Any

from puregamebench.core.protocol import PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.sudoku.engine import (
    find_conflicts,
    solve_sudoku_dlx,
    validate_grid,
)

_ALL_MASK = 0x1FF
_DIGIT_BITS: tuple[int, ...] = tuple(1 << d for d in range(9))
_DIGIT_TO_BIT: tuple[int, ...] = (0,) + _DIGIT_BITS
_BIT_TO_DIGIT: dict[int, int] = {1 << d: d + 1 for d in range(9)}

_CELL_ROW: tuple[int, ...] = tuple(i // 9 for i in range(81))
_CELL_COL: tuple[int, ...] = tuple(i % 9 for i in range(81))
_CELL_BOX: tuple[int, ...] = tuple(((i // 9) // 3) * 3 + ((i % 9) // 3) for i in range(81))

_ROW_UNITS: tuple[tuple[int, ...], ...] = tuple(
    tuple(r * 9 + c for c in range(9)) for r in range(9)
)
_COL_UNITS: tuple[tuple[int, ...], ...] = tuple(
    tuple(r * 9 + c for r in range(9)) for c in range(9)
)
_BOX_UNITS: tuple[tuple[int, ...], ...] = tuple(
    tuple((br * 3 + dr) * 9 + (bc * 3 + dc) for dr in range(3) for dc in range(3))
    for br in range(3)
    for bc in range(3)
)
_ALL_UNITS: tuple[tuple[int, ...], ...] = _ROW_UNITS + _COL_UNITS + _BOX_UNITS
_LINE_UNITS: tuple[tuple[int, ...], ...] = _ROW_UNITS + _COL_UNITS
_UNIT_SETS: tuple[frozenset[int], ...] = tuple(frozenset(u) for u in _ALL_UNITS)
_LINE_SETS: tuple[frozenset[int], ...] = tuple(frozenset(u) for u in _LINE_UNITS)


def _build_peers() -> tuple[tuple[int, ...], ...]:
    peers: list[tuple[int, ...]] = []
    for i in range(81):
        r, c, b = _CELL_ROW[i], _CELL_COL[i], _CELL_BOX[i]
        pset = (set(_ROW_UNITS[r]) | set(_COL_UNITS[c]) | set(_BOX_UNITS[b])) - {i}
        peers.append(tuple(sorted(pset)))
    return tuple(peers)


_PEERS: tuple[tuple[int, ...], ...] = _build_peers()

SUDOKU_TIER_SPECS: dict[Tier, tuple[int, int, int]] = {
    # (grade, min_givens, max_givens)
    "easy": (1, 36, 44),
    "medium": (2, 26, 35),
    "hard": (3, 21, 31),
}

_TIER_TO_GRADE: dict[Tier, int] = {"easy": 1, "medium": 2, "hard": 3}
_GRADE_TO_TIER: dict[int, Tier] = {1: "easy", 2: "medium", 3: "hard"}


@dataclass(frozen=True)
class SudokuGradeResult:
    """Result of grading a 9x9 Sudoku puzzle with human-logic + DLX uniqueness check."""

    unique: bool
    grade: int | None
    tier: Tier | None
    techniques: tuple[str, ...]
    empty_count: int
    givens_count: int
    backtracks: int
    solution: list[list[int]] | None


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise TimeoutError(f"Sudoku generator exceeded deadline during {context}.")


def _init_solver_state(vals_in: Sequence[int]) -> tuple[list[int], list[int]] | None:
    vals = [0] * 81
    cands = [_ALL_MASK] * 81
    for i, v in enumerate(vals_in):
        if v == 0:
            continue
        bit = _DIGIT_TO_BIT[v]
        if not (cands[i] & bit):
            return None
        if not _assign(vals, cands, i, bit):
            return None
    return vals, cands


def _assign(vals: list[int], cands: list[int], idx: int, bit: int) -> bool:
    vals[idx] = _BIT_TO_DIGIT[bit]
    cands[idx] = 0
    inv = ~bit
    for p in _PEERS[idx]:
        if vals[p] == 0:
            new_m = cands[p] & inv
            if new_m == 0:
                return False
            cands[p] = new_m
        elif vals[p] == vals[idx]:
            return False
    return True


def _apply_tier1(
    vals: list[int], cands: list[int], techniques: list[str] | None
) -> tuple[bool, bool]:
    """Run Naked Singles and Hidden Singles; return (progressed, ok)."""
    progressed = False
    while True:
        step_prog = False
        # Naked singles
        for i in range(81):
            if vals[i] != 0:
                continue
            m = cands[i]
            if m == 0:
                return False, False
            if (m & (m - 1)) == 0:
                if not _assign(vals, cands, i, m):
                    return False, False
                if techniques is not None and "naked_single" not in techniques:
                    techniques.append("naked_single")
                step_prog = True
                progressed = True

        # Hidden singles
        for unit in _ALL_UNITS:
            seen_once = 0
            seen_twice = 0
            missing = _ALL_MASK
            for i in unit:
                v = vals[i]
                if v != 0:
                    missing &= ~_DIGIT_TO_BIT[v]
                else:
                    m = cands[i]
                    seen_twice |= seen_once & m
                    seen_once |= m
            if missing & ~seen_once:
                return False, False
            hidden = seen_once & ~seen_twice & missing
            if hidden:
                for i in unit:
                    if vals[i] != 0:
                        continue
                    hit = cands[i] & hidden
                    if hit:
                        if (hit & (hit - 1)) != 0:
                            return False, False
                        if not _assign(vals, cands, i, hit):
                            return False, False
                        if techniques is not None and "hidden_single" not in techniques:
                            techniques.append("hidden_single")
                        step_prog = True
                        progressed = True
        if not step_prog:
            break
    return progressed, True


def _apply_tier2(
    vals: list[int], cands: list[int], techniques: list[str] | None
) -> tuple[bool, bool]:
    """Run one Tier-2 deduction (Pointing, Box-Line, Naked/Hidden Pairs & Triples)."""
    # 1. Pointing Pairs/Triples (Box -> Line)
    for b, box in enumerate(_BOX_UNITS):
        missing = _ALL_MASK
        unsolved = []
        for i in box:
            if vals[i] != 0:
                missing &= ~_DIGIT_TO_BIT[vals[i]]
            else:
                unsolved.append(i)
        if len(unsolved) < 2:
            continue
        for bit in _DIGIT_BITS:
            if not (missing & bit):
                continue
            cells = [i for i in unsolved if cands[i] & bit]
            if len(cells) < 2:
                continue
            r0 = _CELL_ROW[cells[0]]
            if all(_CELL_ROW[i] == r0 for i in cells):
                changed = False
                inv = ~bit
                for j in _ROW_UNITS[r0]:
                    if _CELL_BOX[j] != b and vals[j] == 0 and (cands[j] & bit):
                        cands[j] &= inv
                        if cands[j] == 0:
                            return False, False
                        changed = True
                if changed:
                    if techniques is not None and "pointing" not in techniques:
                        techniques.append("pointing")
                    return True, True
            c0 = _CELL_COL[cells[0]]
            if all(_CELL_COL[i] == c0 for i in cells):
                changed = False
                inv = ~bit
                for j in _COL_UNITS[c0]:
                    if _CELL_BOX[j] != b and vals[j] == 0 and (cands[j] & bit):
                        cands[j] &= inv
                        if cands[j] == 0:
                            return False, False
                        changed = True
                if changed:
                    if techniques is not None and "pointing" not in techniques:
                        techniques.append("pointing")
                    return True, True

    # 2. Box-Line Reduction / Claiming (Line -> Box)
    for line, line_set in zip(_LINE_UNITS, _LINE_SETS):
        missing = _ALL_MASK
        unsolved = []
        for i in line:
            if vals[i] != 0:
                missing &= ~_DIGIT_TO_BIT[vals[i]]
            else:
                unsolved.append(i)
        if len(unsolved) < 2:
            continue
        for bit in _DIGIT_BITS:
            if not (missing & bit):
                continue
            cells = [i for i in unsolved if cands[i] & bit]
            if len(cells) < 2:
                continue
            b0 = _CELL_BOX[cells[0]]
            if all(_CELL_BOX[i] == b0 for i in cells):
                changed = False
                inv = ~bit
                for j in _BOX_UNITS[b0]:
                    if j not in line_set and vals[j] == 0 and (cands[j] & bit):
                        cands[j] &= inv
                        if cands[j] == 0:
                            return False, False
                        changed = True
                if changed:
                    if techniques is not None and "box_line" not in techniques:
                        techniques.append("box_line")
                    return True, True

    # 3. Naked Pairs & Naked Triples
    for unit in _ALL_UNITS:
        unsolved = [i for i in unit if vals[i] == 0]
        n = len(unsolved)
        if n <= 2:
            continue
        # Naked Pairs
        pair_cands = [(i, cands[i]) for i in unsolved if cands[i].bit_count() == 2]
        for a_idx in range(len(pair_cands)):
            ia, ma = pair_cands[a_idx]
            for b_idx in range(a_idx + 1, len(pair_cands)):
                ib, mb = pair_cands[b_idx]
                if ma == mb:
                    inv = ~ma
                    changed = False
                    for j in unsolved:
                        if j != ia and j != ib and (cands[j] & ma):
                            cands[j] &= inv
                            if cands[j] == 0:
                                return False, False
                            changed = True
                    if changed:
                        if techniques is not None and "naked_pair" not in techniques:
                            techniques.append("naked_pair")
                        return True, True

        # Naked Triples
        triple_cands = [
            (i, cands[i]) for i in unsolved if 2 <= cands[i].bit_count() <= 3
        ]
        if n > 3 and len(triple_cands) >= 3:
            m_len = len(triple_cands)
            for a_idx in range(m_len):
                ia, ma = triple_cands[a_idx]
                for b_idx in range(a_idx + 1, m_len):
                    ib, mb = triple_cands[b_idx]
                    mab = ma | mb
                    if mab.bit_count() > 3:
                        continue
                    for c_idx in range(b_idx + 1, m_len):
                        ic, mc = triple_cands[c_idx]
                        union = mab | mc
                        if union.bit_count() == 3:
                            inv = ~union
                            changed = False
                            for j in unsolved:
                                if j != ia and j != ib and j != ic and (cands[j] & union):
                                    cands[j] &= inv
                                    if cands[j] == 0:
                                        return False, False
                                    changed = True
                            if changed:
                                if (
                                    techniques is not None
                                    and "naked_triple" not in techniques
                                ):
                                    techniques.append("naked_triple")
                                return True, True

    # 4. Hidden Pairs & Hidden Triples
    for unit in _ALL_UNITS:
        unsolved = [i for i in unit if vals[i] == 0]
        n = len(unsolved)
        if n <= 2:
            continue
        pos_masks: list[tuple[int, int]] = []
        for d in range(9):
            bit = _DIGIT_BITS[d]
            pm = 0
            for k, cell_idx in enumerate(unsolved):
                if cands[cell_idx] & bit:
                    pm |= 1 << k
            if pm != 0 and pm.bit_count() >= 2:
                pos_masks.append((bit, pm))

        # Hidden Pairs
        p_len = len(pos_masks)
        for a_idx in range(p_len):
            bit1, pm1 = pos_masks[a_idx]
            if pm1.bit_count() != 2:
                continue
            for b_idx in range(a_idx + 1, p_len):
                bit2, pm2 = pos_masks[b_idx]
                if pm1 == pm2:
                    keep = bit1 | bit2
                    changed = False
                    for k, cell_idx in enumerate(unsolved):
                        if (pm1 & (1 << k)) and (cands[cell_idx] & ~keep):
                            cands[cell_idx] &= keep
                            if cands[cell_idx] == 0:
                                return False, False
                            changed = True
                    if changed:
                        if techniques is not None and "hidden_pair" not in techniques:
                            techniques.append("hidden_pair")
                        return True, True

        # Hidden Triples
        if n > 3:
            small_pos = [(b, pm) for b, pm in pos_masks if pm.bit_count() <= 3]
            s_len = len(small_pos)
            for a_idx in range(s_len):
                bit1, pm1 = small_pos[a_idx]
                for b_idx in range(a_idx + 1, s_len):
                    bit2, pm2 = small_pos[b_idx]
                    pm12 = pm1 | pm2
                    if pm12.bit_count() > 3:
                        continue
                    for c_idx in range(b_idx + 1, s_len):
                        bit3, pm3 = small_pos[c_idx]
                        u = pm12 | pm3
                        if u.bit_count() == 3:
                            keep = bit1 | bit2 | bit3
                            changed = False
                            for k, cell_idx in enumerate(unsolved):
                                if (u & (1 << k)) and (cands[cell_idx] & ~keep):
                                    cands[cell_idx] &= keep
                                    if cands[cell_idx] == 0:
                                        return False, False
                                    changed = True
                            if changed:
                                if (
                                    techniques is not None
                                    and "hidden_triple" not in techniques
                                ):
                                    techniques.append("hidden_triple")
                                return True, True

    return False, True


def _apply_tier3_logic(
    vals: list[int], cands: list[int], techniques: list[str] | None
) -> tuple[bool, bool]:
    """Run one Tier-3 deduction (X-Wing, XY-Wing); return (progressed, ok)."""
    # 1. X-Wing (rows then cols)
    for bit in _DIGIT_BITS:
        row_cols: list[tuple[int, int, int]] = []
        for r in range(9):
            cols = [c for c in range(9) if vals[r * 9 + c] == 0 and (cands[r * 9 + c] & bit)]
            if len(cols) == 2:
                row_cols.append((r, cols[0], cols[1]))
        for i in range(len(row_cols)):
            r1, c1, c2 = row_cols[i]
            for j in range(i + 1, len(row_cols)):
                r2, c1b, c2b = row_cols[j]
                if c1 == c1b and c2 == c2b:
                    inv = ~bit
                    changed = False
                    for r in range(9):
                        if r == r1 or r == r2:
                            continue
                        for c in (c1, c2):
                            idx = r * 9 + c
                            if vals[idx] == 0 and (cands[idx] & bit):
                                cands[idx] &= inv
                                if cands[idx] == 0:
                                    return False, False
                                changed = True
                    if changed:
                        if techniques is not None and "x_wing" not in techniques:
                            techniques.append("x_wing")
                        return True, True

        col_rows: list[tuple[int, int, int]] = []
        for c in range(9):
            rows = [r for r in range(9) if vals[r * 9 + c] == 0 and (cands[r * 9 + c] & bit)]
            if len(rows) == 2:
                col_rows.append((c, rows[0], rows[1]))
        for i in range(len(col_rows)):
            c1, r1, r2 = col_rows[i]
            for j in range(i + 1, len(col_rows)):
                c2, r1b, r2b = col_rows[j]
                if r1 == r1b and r2 == r2b:
                    inv = ~bit
                    changed = False
                    for c in range(9):
                        if c == c1 or c == c2:
                            continue
                        for r in (r1, r2):
                            idx = r * 9 + c
                            if vals[idx] == 0 and (cands[idx] & bit):
                                cands[idx] &= inv
                                if cands[idx] == 0:
                                    return False, False
                                changed = True
                    if changed:
                        if techniques is not None and "x_wing" not in techniques:
                            techniques.append("x_wing")
                        return True, True

    # 2. XY-Wing
    bivalues = [i for i in range(81) if vals[i] == 0 and cands[i].bit_count() == 2]
    bivalue_set = set(bivalues)
    for p in bivalues:
        mp = cands[p]
        x = mp & -mp
        y = mp ^ x
        p_bival_peers = [q for q in _PEERS[p] if q in bivalue_set]
        if len(p_bival_peers) < 2:
            continue
        x_wings = [a for a in p_bival_peers if (cands[a] & x) and not (cands[a] & y)]
        y_wings = [b for b in p_bival_peers if (cands[b] & y) and not (cands[b] & x)]
        for a in x_wings:
            z = cands[a] ^ x
            a_peers = set(_PEERS[a])
            for b in y_wings:
                if b == a or (cands[b] ^ y) != z:
                    continue
                common = (a_peers & set(_PEERS[b])) - {p}
                inv = ~z
                changed = False
                for q in common:
                    if vals[q] == 0 and (cands[q] & z):
                        cands[q] &= inv
                        if cands[q] == 0:
                            return False, False
                        changed = True
                if changed:
                    if techniques is not None and "xy_wing" not in techniques:
                        techniques.append("xy_wing")
                    return True, True

    return False, True


def _solve_tier1_flat(vals_in: Sequence[int]) -> bool:
    state = _init_solver_state(vals_in)
    if state is None:
        return False
    vals, cands = state
    _, ok = _apply_tier1(vals, cands, None)
    return ok and all(v != 0 for v in vals)


def _solve_tier2_flat(vals_in: Sequence[int]) -> bool:
    state = _init_solver_state(vals_in)
    if state is None:
        return False
    vals, cands = state
    while True:
        _, ok = _apply_tier1(vals, cands, None)
        if not ok:
            return False
        if all(v != 0 for v in vals):
            return True
        prog, ok = _apply_tier2(vals, cands, None)
        if not ok:
            return False
        if not prog:
            return False


def _fast_count_solutions(
    vals_in: Sequence[int],
    limit: int = 2,
    deadline_mono: float | None = None,
) -> int:
    """Fast bitmask MRV + Naked/Hidden-Single solution counter up to ``limit``."""
    state = _init_solver_state(vals_in)
    if state is None:
        return 0
    vals0, cands0 = state
    count = 0
    steps = 0

    def search(vals: list[int], cands: list[int]) -> None:
        nonlocal count, steps
        if count >= limit:
            return
        steps += 1
        if deadline_mono is not None and (steps & 127) == 0:
            _check_deadline(deadline_mono, "fast uniqueness check")

        _, ok = _apply_tier1(vals, cands, None)
        if not ok:
            return

        best_i = -1
        best_cnt = 10
        for i in range(81):
            if vals[i] == 0:
                cnt = cands[i].bit_count()
                if cnt == 0:
                    return
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_i = i
                    if cnt == 2:
                        break
        if best_i == -1:
            count += 1
            return

        m = cands[best_i]
        while m:
            bit = m & -m
            m ^= bit
            v_next = vals.copy()
            c_next = cands.copy()
            if _assign(v_next, c_next, best_i, bit):
                search(v_next, c_next)
                if count >= limit:
                    return

    search(vals0, cands0)
    return count


def grade_sudoku(
    givens: Sequence[Sequence[int]],
    *,
    deadline_mono: float | None = None,
) -> SudokuGradeResult:
    """Grade a 9x9 Sudoku puzzle strictly by human-logic tier and DLX uniqueness."""
    grid = validate_grid(givens, allow_conflicts=True)
    flat = [grid[r][c] for r in range(9) for c in range(9)]
    empty_count = sum(1 for v in flat if v == 0)
    givens_count = 81 - empty_count

    if find_conflicts(grid):
        return SudokuGradeResult(
            unique=False,
            grade=None,
            tier=None,
            techniques=(),
            empty_count=empty_count,
            givens_count=givens_count,
            backtracks=0,
            solution=None,
        )

    state = _init_solver_state(flat)
    if state is None:
        return SudokuGradeResult(
            unique=False,
            grade=None,
            tier=None,
            techniques=(),
            empty_count=empty_count,
            givens_count=givens_count,
            backtracks=0,
            solution=None,
        )

    vals, cands = state
    techniques: list[str] = []

    # Tier 1: Naked Singles + Hidden Singles
    _, ok = _apply_tier1(vals, cands, techniques)
    if not ok:
        return SudokuGradeResult(
            unique=False,
            grade=None,
            tier=None,
            techniques=tuple(techniques),
            empty_count=empty_count,
            givens_count=givens_count,
            backtracks=0,
            solution=None,
        )
    if all(v != 0 for v in vals):
        sol = [vals[r * 9 : (r + 1) * 9] for r in range(9)]
        return SudokuGradeResult(
            unique=True,
            grade=1,
            tier="easy",
            techniques=tuple(techniques),
            empty_count=empty_count,
            givens_count=givens_count,
            backtracks=0,
            solution=sol,
        )

    # Tier 2: Pointing + Box-Line + Naked/Hidden Pairs & Triples
    while True:
        _check_deadline(deadline_mono, "tier-2 grading")
        prog, ok = _apply_tier2(vals, cands, techniques)
        if not ok:
            return SudokuGradeResult(
                unique=False,
                grade=None,
                tier=None,
                techniques=tuple(techniques),
                empty_count=empty_count,
                givens_count=givens_count,
                backtracks=0,
                solution=None,
            )
        if not prog:
            break
        _, ok = _apply_tier1(vals, cands, techniques)
        if not ok:
            return SudokuGradeResult(
                unique=False,
                grade=None,
                tier=None,
                techniques=tuple(techniques),
                empty_count=empty_count,
                givens_count=givens_count,
                backtracks=0,
                solution=None,
            )
        if all(v != 0 for v in vals):
            sol = [vals[r * 9 : (r + 1) * 9] for r in range(9)]
            return SudokuGradeResult(
                unique=True,
                grade=2,
                tier="medium",
                techniques=tuple(techniques),
                empty_count=empty_count,
                givens_count=givens_count,
                backtracks=0,
                solution=sol,
            )

    # Tier 3: Verify strict uniqueness via DLX before finishing with Tier 3 logic / search
    dlx_sols = solve_sudoku_dlx(grid, limit=2, deadline_mono=deadline_mono)
    if len(dlx_sols) != 1:
        return SudokuGradeResult(
            unique=False,
            grade=None,
            tier=None,
            techniques=tuple(techniques),
            empty_count=empty_count,
            givens_count=givens_count,
            backtracks=0,
            solution=None,
        )

    # Try X-Wing / XY-Wing + Tier 1/2 propagation to record diagnostic techniques
    while True:
        _check_deadline(deadline_mono, "tier-3 grading")
        prog, ok = _apply_tier3_logic(vals, cands, techniques)
        if not ok or not prog:
            break
        while True:
            _, ok = _apply_tier1(vals, cands, techniques)
            if not ok or all(v != 0 for v in vals):
                break
            prog2, ok = _apply_tier2(vals, cands, techniques)
            if not ok or not prog2:
                break
        if all(v != 0 for v in vals):
            break

    backtracks = 0
    if not all(v != 0 for v in vals):
        techniques.append("backtracking")
        # Controlled MRV backtracking to measure branching depth
        def _count_bt(v_cur: list[int], c_cur: list[int]) -> bool:
            nonlocal backtracks
            _check_deadline(deadline_mono, "tier-3 backtracking")
            _, ok_t1 = _apply_tier1(v_cur, c_cur, None)
            if not ok_t1:
                return False
            best_i = -1
            best_cnt = 10
            for i in range(81):
                if v_cur[i] == 0:
                    cnt = c_cur[i].bit_count()
                    if cnt == 0:
                        return False
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best_i = i
                        if cnt == 2:
                            break
            if best_i == -1:
                return True
            m = c_cur[best_i]
            while m:
                bit = m & -m
                m ^= bit
                v_next = v_cur.copy()
                c_next = c_cur.copy()
                if _assign(v_next, c_next, best_i, bit):
                    if _count_bt(v_next, c_next):
                        return True
                    backtracks += 1
            return False

        _count_bt(vals, cands)

    return SudokuGradeResult(
        unique=True,
        grade=3,
        tier="hard",
        techniques=tuple(techniques),
        empty_count=empty_count,
        givens_count=givens_count,
        backtracks=backtracks,
        solution=dlx_sols[0],
    )


def _generate_random_solution(rng: random.Random) -> list[int]:
    """Generate a uniform-ish random valid completed 9x9 Sudoku board (flat 81 ints)."""
    vals = [0] * 81
    cands = [_ALL_MASK] * 81

    def solve(cur_vals: list[int], cur_cands: list[int]) -> list[int] | None:
        best_i = -1
        best_cnt = 10
        for i in range(81):
            if cur_vals[i] == 0:
                cnt = cur_cands[i].bit_count()
                if cnt == 0:
                    return None
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_i = i
                    if cnt == 1:
                        break
        if best_i == -1:
            return cur_vals

        m = cur_cands[best_i]
        bits: list[int] = []
        while m:
            b = m & -m
            m ^= b
            bits.append(b)
        rng.shuffle(bits)
        for b in bits:
            nv = cur_vals.copy()
            nc = cur_cands.copy()
            if _assign(nv, nc, best_i, b):
                res = solve(nv, nc)
                if res is not None:
                    return res
        return None

    sol = solve(vals, cands)
    if sol is None:
        raise RuntimeError("Failed to construct base solved Sudoku grid.")
    return sol


def _dig_easy(
    sol: list[int], rng: random.Random, deadline_mono: float | None
) -> list[int] | None:
    _, min_g, max_g = SUDOKU_TIER_SPECS["easy"]
    target_givens = rng.randint(min_g, max_g)
    board = sol.copy()
    givens_count = 81
    order = list(range(81))
    rng.shuffle(order)

    for idx in order:
        _check_deadline(deadline_mono, "digging easy puzzle")
        if givens_count <= target_givens:
            break
        saved = board[idx]
        board[idx] = 0
        if _solve_tier1_flat(board):
            givens_count -= 1
        else:
            board[idx] = saved

    if min_g <= givens_count <= max_g and _solve_tier1_flat(board):
        return board
    return None


def _dig_medium(
    sol: list[int], rng: random.Random, deadline_mono: float | None
) -> list[int] | None:
    _, min_g, max_g = SUDOKU_TIER_SPECS["medium"]
    target_givens = rng.randint(min_g, max_g)
    board = sol.copy()
    givens_count = 81
    order = list(range(81))
    rng.shuffle(order)

    # Phase A: dig quickly using Tier 1 while > 36 clues, then check uniqueness + Tier 2
    removed_stack: list[tuple[int, int]] = []
    for idx in order:
        _check_deadline(deadline_mono, "digging medium puzzle")
        saved = board[idx]
        board[idx] = 0
        # If it solves by Tier 1 or Tier 2, uniqueness is guaranteed without search!
        if givens_count > max_g + 4 and _solve_tier1_flat(board):
            givens_count -= 1
            removed_stack.append((idx, saved))
            continue
        if _fast_count_solutions(board, limit=2, deadline_mono=deadline_mono) == 1:
            givens_count -= 1
            removed_stack.append((idx, saved))
            if givens_count <= target_givens and not _solve_tier1_flat(board):
                if _solve_tier2_flat(board):
                    return board
        else:
            board[idx] = saved

    # If we dropped into grade 3 or stopped slightly above/below, restore from stack to hit grade 2
    if min_g <= givens_count <= max_g and not _solve_tier1_flat(board) and _solve_tier2_flat(board):
        return board

    while removed_stack and givens_count < max_g:
        _check_deadline(deadline_mono, "refining medium puzzle")
        idx, saved = removed_stack.pop()
        board[idx] = saved
        givens_count += 1
        if min_g <= givens_count <= max_g:
            if not _solve_tier1_flat(board) and _solve_tier2_flat(board):
                return board
            if _solve_tier1_flat(board):
                break
    return None


def _dig_hard(
    sol: list[int], rng: random.Random, deadline_mono: float | None
) -> list[int] | None:
    _, min_g, max_g = SUDOKU_TIER_SPECS["hard"]
    board = sol.copy()
    givens_count = 81
    order = list(range(81))
    rng.shuffle(order)

    for idx in order:
        _check_deadline(deadline_mono, "digging hard puzzle")
        saved = board[idx]
        board[idx] = 0
        # Fast filter: if still solvable by Tier 1 while > 34 clues, skip full search
        if givens_count > max_g + 5 and _solve_tier1_flat(board):
            givens_count -= 1
            continue
        if _fast_count_solutions(board, limit=2, deadline_mono=deadline_mono) == 1:
            givens_count -= 1
        else:
            board[idx] = saved

    if min_g <= givens_count <= max_g and not _solve_tier2_flat(board):
        return board
    return None


def chunk_sudoku_moves(
    moves: list[dict[str, int]], *, max_batch_size: int = 81
) -> list[dict[str, Any]]:
    """Split Sudoku cell assignments into ``set_cells`` tool call dicts within ``max_batch_size``."""
    if max_batch_size < 1:
        raise ValueError("max_batch_size must be >= 1")
    return [
        {
            "name": "set_cells",
            "arguments": {"moves": moves[i : i + max_batch_size]},
        }
        for i in range(0, len(moves), max_batch_size)
    ]


def generate_sudoku_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str = "1.0",
    max_batch_size: int = 81,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a single verified, uniquely-solvable, logic-graded Sudoku PuzzleSpec."""
    if tier not in SUDOKU_TIER_SPECS:
        raise ValueError(f"Unsupported Sudoku tier: {tier!r}")

    _check_deadline(deadline_mono, f"{tier}-{index:02d} init")
    puzzle_seed = rng.randint(1, 2**31 - 1)
    expected_grade = _TIER_TO_GRADE[tier]

    attempt = 0
    while True:
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt={attempt}")
        attempt += 1
        if deadline_mono is None and attempt > 400:
            raise RuntimeError(
                f"Failed to generate Sudoku {tier}-{index:02d} within 400 attempts."
            )

        sol_flat = _generate_random_solution(rng)
        if tier == "easy":
            board_flat = _dig_easy(sol_flat, rng, deadline_mono)
        elif tier == "medium":
            board_flat = _dig_medium(sol_flat, rng, deadline_mono)
        else:
            board_flat = _dig_hard(sol_flat, rng, deadline_mono)

        if board_flat is None:
            continue

        givens = [board_flat[r * 9 : (r + 1) * 9] for r in range(9)]
        grade_res = grade_sudoku(givens, deadline_mono=deadline_mono)
        if not grade_res.unique or grade_res.grade != expected_grade or grade_res.solution is None:
            continue

        # Double-check canonical DLX uniqueness across all tiers
        dlx_sols = solve_sudoku_dlx(givens, limit=2, deadline_mono=deadline_mono)
        if len(dlx_sols) != 1:
            continue

        sol_grid = dlx_sols[0]
        moves = [
            {"r": r, "c": c, "v": sol_grid[r][c]}
            for r in range(9)
            for c in range(9)
            if givens[r][c] == 0
        ]
        primary = expected_grade * 100 + grade_res.empty_count
        payload = {"givens": givens}
        witness = {
            "tool_calls": chunk_sudoku_moves(moves, max_batch_size=max_batch_size),
            "solution": sol_grid,
        }
        metrics: dict[str, Any] = {
            "primary": primary,
            "grade": expected_grade,
            "empty_count": grade_res.empty_count,
            "givens_count": grade_res.givens_count,
            "techniques": list(grade_res.techniques),
            "backtracks": grade_res.backtracks,
        }
        return PuzzleSpec(
            id=f"sudoku-{tier}-{index:02d}",
            game_id="sudoku",
            tier=tier,
            seed=puzzle_seed,
            payload=payload,
            witness=witness,
            puzzle_hash=compute_puzzle_hash("sudoku", payload, rules_version),
            difficulty_metrics=metrics,
        )
