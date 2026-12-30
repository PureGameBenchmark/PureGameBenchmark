"""Deterministic clean-room Kakuro generator with strict unique-solution verification."""
from __future__ import annotations

from dataclasses import dataclass
import random
import time

from puregamebench.core.protocol import (
    LevelLimits,
    PuzzleSpec,
    Tier,
    compute_puzzle_hash,
)
from puregamebench.games._solvers.union_find import UnionFind
from puregamebench.games.kakuro.engine import (
    ALL_DIGITS_MASK,
    SUM_MASKS,
    CellSpec,
    SolveResult,
    count_solutions,
    validate_payload,
)

VERIFY_NODE_LIMIT: int = 200_000
_SEARCH_NODE_LIMIT: dict[Tier, int] = {
    "easy": 120,
    "medium": 350,
    "hard": 600,
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}


@dataclass(frozen=True)
class KakuroTierSpec:
    """Configuration envelope for a Kakuro difficulty tier."""

    dims: tuple[tuple[int, int], ...]
    max_run_len: int
    min_ratio: float
    max_ratio: float
    require_zero_branches: bool
    min_waves_preferred: int
    polarity_strength: float
    max_repair_steps: int


KAKURO_TIER_SPECS: dict[Tier, KakuroTierSpec] = {
    "easy": KakuroTierSpec(
        dims=((5, 5), (6, 6)),
        max_run_len=4,
        min_ratio=0.44,
        max_ratio=0.62,
        require_zero_branches=True,
        min_waves_preferred=2,
        polarity_strength=0.68,
        max_repair_steps=28,
    ),
    "medium": KakuroTierSpec(
        dims=((7, 7), (8, 8)),
        max_run_len=5,
        min_ratio=0.49,
        max_ratio=0.66,
        require_zero_branches=False,
        min_waves_preferred=4,
        polarity_strength=0.60,
        max_repair_steps=44,
    ),
    "hard": KakuroTierSpec(
        dims=((9, 9), (10, 10)),
        max_run_len=6,
        min_ratio=0.50,
        max_ratio=0.68,
        require_zero_branches=False,
        min_waves_preferred=6,
        polarity_strength=0.56,
        max_repair_steps=64,
    ),
}

_MAX_TEMPLATE_ATTEMPTS = 400
_MAX_PUZZLE_ATTEMPTS = 400


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"Kakuro puzzle generation exceeded deadline ({context}).")


def compute_kakuro_primary(
    tier: Tier,
    rows: int,
    cols: int,
    num_runs: int,
    white_count: int,
    solve_res: SolveResult,
) -> int:
    """Compute deterministic tier-banded ``difficulty_metrics['primary']``."""
    offset = min(
        999,
        max(
            0,
            white_count * 4
            + num_runs * 3
            + solve_res.prop_waves * 6
            + solve_res.branches * 22
            + (rows + cols) * 2,
        ),
    )
    return _TIER_PRIMARY_BASE[tier] + offset


def _close_singletons(mask: list[list[bool]], rows: int, cols: int) -> None:
    """Iteratively darken any white cell lacking a horizontal or vertical white neighbor."""
    changed = True
    while changed:
        changed = False
        for r in range(1, rows):
            for c in range(1, cols):
                if not mask[r][c]:
                    continue
                has_h = (c > 1 and mask[r][c - 1]) or (c + 1 < cols and mask[r][c + 1])
                has_v = (r > 1 and mask[r - 1][c]) or (r + 1 < rows and mask[r + 1][c])
                if not (has_h and has_v):
                    mask[r][c] = False
                    changed = True


def _is_connected_white(mask: list[list[bool]], rows: int, cols: int) -> tuple[bool, int]:
    """Return ``(is_single_4_connected_component, white_count)`` via ``UnionFind``."""
    whites = [
        (r, c)
        for r in range(1, rows)
        for c in range(1, cols)
        if mask[r][c]
    ]
    if not whites:
        return False, 0
    uf: UnionFind[tuple[int, int]] = UnionFind(whites)
    white_set = set(whites)
    for r, c in whites:
        if (r + 1, c) in white_set:
            uf.union((r, c), (r + 1, c))
        if (r, c + 1) in white_set:
            uf.union((r, c), (r, c + 1))
    return uf.component_count() == 1, len(whites)


def _find_overlong_runs(
    mask: list[list[bool]], rows: int, cols: int, max_run_len: int
) -> list[list[tuple[int, int]]]:
    overlong: list[list[tuple[int, int]]] = []
    for r in range(1, rows):
        c = 1
        while c < cols:
            if not mask[r][c]:
                c += 1
                continue
            seg: list[tuple[int, int]] = []
            while c < cols and mask[r][c]:
                seg.append((r, c))
                c += 1
            if len(seg) > max_run_len:
                overlong.append(seg)
    for c in range(1, cols):
        r = 1
        while r < rows:
            if not mask[r][c]:
                r += 1
                continue
            seg = []
            while r < rows and mask[r][c]:
                seg.append((r, c))
                r += 1
            if len(seg) > max_run_len:
                overlong.append(seg)
    return overlong


def _mask_has_valid_runs(
    mask: list[list[bool]], rows: int, cols: int, max_run_len: int
) -> bool:
    for r in range(1, rows):
        c = 1
        while c < cols:
            if not mask[r][c]:
                c += 1
                continue
            start = c
            while c < cols and mask[r][c]:
                c += 1
            length = c - start
            if length < 2 or length > max_run_len:
                return False
    for c in range(1, cols):
        r = 1
        while r < rows:
            if not mask[r][c]:
                r += 1
                continue
            start = r
            while r < rows and mask[r][c]:
                r += 1
            length = r - start
            if length < 2 or length > max_run_len:
                return False
    return True


def _generate_template_mask(
    rows: int,
    cols: int,
    spec: KakuroTierSpec,
    rng: random.Random,
    deadline_mono: float | None,
) -> list[list[bool]]:
    """Construct a valid 180°-symmetric or semi-symmetric single-component white mask."""
    total_cells = rows * cols
    min_white = max(4, int(total_cells * spec.min_ratio))
    max_white = min((rows - 1) * (cols - 1), int(total_cells * spec.max_ratio))
    if min_white > max_white:
        min_white = max(4, max_white - 2)

    for attempt in range(_MAX_TEMPLATE_ATTEMPTS):
        if (attempt & 15) == 0:
            _check_deadline(deadline_mono, f"template {rows}x{cols}")

        symmetric = rng.random() < 0.72
        mask = [[False] * cols for _ in range(rows)]
        for r in range(1, rows):
            for c in range(1, cols):
                mask[r][c] = True

        target_white = rng.randint(min_white, max_white)
        failed = False

        # Phase 1: break every horizontal/vertical run exceeding max_run_len.
        while True:
            overlong = _find_overlong_runs(mask, rows, cols, spec.max_run_len)
            if not overlong:
                break
            max_len = max(len(seg) for seg in overlong)
            longest = [seg for seg in overlong if len(seg) == max_len]
            seg = rng.choice(longest)
            seg_len = len(seg)

            # Candidate split positions that avoid immediately leaving stub length 1
            # (both ends allowed when trimming keeps length >= 2; interior >= 2 from ends).
            split_indices = [
                i
                for i in range(seg_len)
                if (i == 0 or i >= 2) and (seg_len - 1 - i == 0 or seg_len - 1 - i >= 2)
            ]
            # Prefer interior splits first so we break long runs efficiently.
            interior = [i for i in split_indices if 2 <= i <= seg_len - 3]
            ends = [i for i in split_indices if i == 0 or i == seg_len - 1]
            rng.shuffle(interior)
            rng.shuffle(ends)
            ordered = interior + ends

            placed = False
            for idx in ordered:
                sr, sc = seg[idx]
                trial = [row.copy() for row in mask]
                trial[sr][sc] = False
                if symmetric:
                    trial[rows - sr][cols - sc] = False
                _close_singletons(trial, rows, cols)
                ok_conn, w_cnt = _is_connected_white(trial, rows, cols)
                if ok_conn and w_cnt >= min_white:
                    mask = trial
                    placed = True
                    break
            if not placed:
                # Retry once without symmetry constraint for this split.
                for idx in ordered:
                    sr, sc = seg[idx]
                    trial = [row.copy() for row in mask]
                    trial[sr][sc] = False
                    _close_singletons(trial, rows, cols)
                    ok_conn, w_cnt = _is_connected_white(trial, rows, cols)
                    if ok_conn and w_cnt >= min_white:
                        mask = trial
                        placed = True
                        break
            if not placed:
                failed = True
                break

        if failed:
            continue

        # Phase 2: carve additional dark walls toward target_white for variety.
        ok_conn, w_cnt = _is_connected_white(mask, rows, cols)
        if not ok_conn or w_cnt < min_white:
            continue

        carve_budget = (rows - 1) * (cols - 1)
        for _ in range(carve_budget):
            if w_cnt <= target_white:
                break
            candidates = [
                (r, c)
                for r in range(1, rows)
                for c in range(1, cols)
                if mask[r][c]
            ]
            if not candidates:
                break
            sr, sc = rng.choice(candidates)
            trial = [row.copy() for row in mask]
            trial[sr][sc] = False
            use_sym = symmetric and rng.random() < 0.85
            if use_sym:
                trial[rows - sr][cols - sc] = False
            _close_singletons(trial, rows, cols)
            ok2, w2 = _is_connected_white(trial, rows, cols)
            if ok2 and w2 >= min_white and _mask_has_valid_runs(
                trial, rows, cols, spec.max_run_len
            ):
                mask = trial
                w_cnt = w2

        if min_white <= w_cnt <= max_white and _mask_has_valid_runs(
            mask, rows, cols, spec.max_run_len
        ):
            ok_final, _ = _is_connected_white(mask, rows, cols)
            if ok_final:
                # Ensure all interior rows/cols are actively used (avoids wasted blank frame).
                rows_used = all(any(mask[r][1:]) for r in range(1, rows))
                cols_used = all(any(mask[r][c] for r in range(1, rows)) for c in range(1, cols))
                if rows_used and cols_used:
                    return mask

    # Guaranteed deterministic fallback (relax min_white slightly if needed, never invalid).
    mask = [[False] * cols for _ in range(rows)]
    for r in range(1, rows):
        for c in range(1, cols):
            mask[r][c] = True
    # Break diagonal staircase to keep every run <= max_run_len while preserving connectivity.
    step = spec.max_run_len
    for r in range(1, rows):
        for c in range(1, cols):
            if (r + c) % (step + 1) == 0 and (rows > 5 or cols > 5):
                trial = [row.copy() for row in mask]
                trial[r][c] = False
                _close_singletons(trial, rows, cols)
                ok_t, w_t = _is_connected_white(trial, rows, cols)
                if ok_t and w_t >= 8:
                    mask = trial
    if rows == 5 and cols == 5:
        mask[1][1] = False
        mask[4][4] = False
    _close_singletons(mask, rows, cols)
    ok_f, _ = _is_connected_white(mask, rows, cols)
    if ok_f and _mask_has_valid_runs(mask, rows, cols, spec.max_run_len):
        return mask
    raise RuntimeError(f"Failed to construct valid Kakuro template mask for {rows}x{cols}.")


def _extract_mask_runs(
    mask: list[list[bool]], rows: int, cols: int
) -> tuple[
    list[tuple[int, int, list[tuple[int, int]]]],
    list[tuple[int, int, list[tuple[int, int]]]],
    list[tuple[int, int]],
    dict[tuple[int, int], tuple[int, int]],
]:
    """Derive un-summed across runs, down runs, white list, and cell->(a_idx, d_idx)."""
    across: list[tuple[int, int, list[tuple[int, int]]]] = []
    down: list[tuple[int, int, list[tuple[int, int]]]] = []
    a_owner: dict[tuple[int, int], int] = {}
    d_owner: dict[tuple[int, int], int] = {}
    whites: list[tuple[int, int]] = []

    for r in range(1, rows):
        c = 1
        while c < cols:
            if not mask[r][c]:
                c += 1
                continue
            clue_c = c - 1
            seg: list[tuple[int, int]] = []
            while c < cols and mask[r][c]:
                seg.append((r, c))
                whites.append((r, c))
                c += 1
            idx = len(across)
            across.append((r, clue_c, seg))
            for rc in seg:
                a_owner[rc] = idx

    for c in range(1, cols):
        r = 1
        while r < rows:
            if not mask[r][c]:
                r += 1
                continue
            clue_r = r - 1
            seg = []
            while r < rows and mask[r][c]:
                seg.append((r, c))
                r += 1
            idx = len(down)
            down.append((clue_r, c, seg))
            for rc in seg:
                d_owner[rc] = idx

    owners = {rc: (a_owner[rc], d_owner[rc]) for rc in whites}
    return across, down, whites, owners


def _fill_digits_mrv(
    rows: int,
    cols: int,
    across: list[tuple[int, int, list[tuple[int, int]]]],
    down: list[tuple[int, int, list[tuple[int, int]]]],
    whites: list[tuple[int, int]],
    owners: dict[tuple[int, int], tuple[int, int]],
    polarity_strength: float,
    rng: random.Random,
) -> list[list[int]] | None:
    """Fill white cells with distinct-per-run digits 1..9 using spatially coherent bias.

    Using smooth low-vs-high polarity patches avoids mixing 1/2 with 8/9 in the same run
    (which would cancel out toward maximally ambiguous mid-range sums like 20 for len 4
    or 30 for len 6), yielding crisp, diverse clues across low, high, and bridge runs.
    """
    n = len(whites)
    a_used = [0] * len(across)
    d_used = [0] * len(down)
    vals = [0] * n
    cell_runs = [owners[rc] for rc in whites]

    # Sample 2..4 polarity anchors (+1 high digits, -1 low digits) across the interior.
    num_anchors = 2 if max(rows, cols) <= 6 else (3 if max(rows, cols) <= 8 else 4)
    signs = [1 if (i % 2 == 0) else -1 for i in range(num_anchors)]
    rng.shuffle(signs)
    anchors = [
        (
            rng.uniform(1.0, rows - 1.0),
            rng.uniform(1.0, cols - 1.0),
            signs[i],
        )
        for i in range(num_anchors)
    ]
    cell_polarity: list[float] = []
    for r, c in whites:
        num = 0.0
        den = 0.0
        for ar, ac, sign in anchors:
            dist2 = (r - ar) * (r - ar) + (c - ac) * (c - ac) + 0.65
            w = 1.0 / dist2
            num += w * sign
            den += w
        p = num / den
        # Gently sharpen toward {-1, +1} while keeping transition bridge cells varied.
        if abs(p) < 0.22:
            p = 0.28 if p >= 0 else -0.28
        cell_polarity.append(p * polarity_strength)

    backtracks = 0
    max_backtracks = 300

    def _order_digits(avail_mask: int, idx: int) -> list[int]:
        p = cell_polarity[idx]
        keyed: list[tuple[float, int]] = []
        m = avail_mask
        while m:
            bit = m & -m
            m ^= bit
            d = bit.bit_length()
            # d - 5 is in -4..+4; positive p favors high digits, negative favors low digits.
            w = (2.718281828 ** (p * (d - 5) * 0.85)) * rng.uniform(0.7, 1.4)
            keyed.append((rng.random() ** (1.0 / max(0.02, w)), d))
        keyed.sort(reverse=True)
        return [d for _, d in keyed]

    def _dfs(filled: int) -> bool:
        nonlocal backtracks
        if filled == n:
            return True
        best_i = -1
        best_cnt = 10
        best_avail = 0
        for i in range(n):
            if vals[i] != 0:
                continue
            ai, di = cell_runs[i]
            avail = ALL_DIGITS_MASK & ~(a_used[ai] | d_used[di])
            cnt = avail.bit_count()
            if cnt == 0:
                return False
            if cnt < best_cnt:
                best_cnt = cnt
                best_i = i
                best_avail = avail
                if cnt == 1:
                    break
        ai, di = cell_runs[best_i]
        for d in _order_digits(best_avail, best_i):
            bit = 1 << (d - 1)
            vals[best_i] = d
            a_used[ai] |= bit
            d_used[di] |= bit
            if _dfs(filled + 1):
                return True
            vals[best_i] = 0
            a_used[ai] ^= bit
            d_used[di] ^= bit
            backtracks += 1
            if backtracks > max_backtracks:
                return False
        return False

    if not _dfs(0):
        return None
    sol = [[0] * cols for _ in range(rows)]
    for (r, c), v in zip(whites, vals):
        sol[r][c] = v
    return sol


def _build_cells_from_solution(
    rows: int,
    cols: int,
    mask: list[list[bool]],
    across: list[tuple[int, int, list[tuple[int, int]]]],
    down: list[tuple[int, int, list[tuple[int, int]]]],
    sol: list[list[int]],
) -> list[list[CellSpec]]:
    cells: list[list[CellSpec]] = [
        [None if mask[r][c] else {} for c in range(cols)]
        for r in range(rows)
    ]
    for cr, cc, seg in across:
        clue = cells[cr][cc]
        assert isinstance(clue, dict)
        clue["across"] = sum(sol[r][c] for r, c in seg)
    for cr, cc, seg in down:
        clue = cells[cr][cc]
        assert isinstance(clue, dict)
        clue["down"] = sum(sol[r][c] for r, c in seg)
    return cells


def _combo_count(length: int, total: int) -> int:
    return len(SUM_MASKS.get((length, total), ()))


def _pick_tightening_edit(
    candidate_cells: list[tuple[int, int]],
    sol: list[list[int]],
    across: list[tuple[int, int, list[tuple[int, int]]]],
    down: list[tuple[int, int, list[tuple[int, int]]]],
    owners: dict[tuple[int, int], tuple[int, int]],
    rng: random.Random,
    *,
    strict_tighten: bool,
) -> tuple[int, int, int] | None:
    """Pick a valid single-cell digit change that tightens clue sum ambiguity."""
    pool = candidate_cells.copy()
    rng.shuffle(pool)
    scored: list[tuple[float, int, int, int]] = []

    for r, c in pool[:24]:
        old_d = sol[r][c]
        ai, di = owners[(r, c)]
        _, _, a_seg = across[ai]
        _, _, d_seg = down[di]

        used = 0
        a_sum = 0
        for rr, cc in a_seg:
            v = sol[rr][cc]
            a_sum += v
            if (rr, cc) != (r, c):
                used |= 1 << (v - 1)
        d_sum = 0
        for rr, cc in d_seg:
            v = sol[rr][cc]
            d_sum += v
            if (rr, cc) != (r, c):
                used |= 1 << (v - 1)

        old_score = _combo_count(len(a_seg), a_sum) + _combo_count(len(d_seg), d_sum)
        avail = ALL_DIGITS_MASK & ~used & ~(1 << (old_d - 1))
        while avail:
            bit = avail & -avail
            avail ^= bit
            new_d = bit.bit_length()
            new_a = a_sum - old_d + new_d
            new_d_sum = d_sum - old_d + new_d
            new_score = _combo_count(len(a_seg), new_a) + _combo_count(len(d_seg), new_d_sum)
            delta = new_score - old_score
            if strict_tighten and delta >= 0:
                continue
            noise = rng.uniform(0.0, 1.8)
            scored.append((delta + noise, r, c, new_d))

    if not scored:
        return None
    scored.sort(key=lambda item: item[0])
    top_k = min(3, len(scored))
    _, br, bc, bd = scored[rng.randrange(top_k)]
    return br, bc, bd


def _apply_solution_edit(
    r: int,
    c: int,
    new_d: int,
    sol: list[list[int]],
    cells: list[list[CellSpec]],
    across: list[tuple[int, int, list[tuple[int, int]]]],
    down: list[tuple[int, int, list[tuple[int, int]]]],
    owners: dict[tuple[int, int], tuple[int, int]],
) -> None:
    old_d = sol[r][c]
    diff = new_d - old_d
    sol[r][c] = new_d
    ai, di = owners[(r, c)]
    acr, acc, _ = across[ai]
    dcr, dcc, _ = down[di]
    a_cell = cells[acr][acc]
    d_cell = cells[dcr][dcc]
    assert isinstance(a_cell, dict) and isinstance(d_cell, dict)
    a_cell["across"] += diff
    d_cell["down"] += diff


def _loosest_cells(
    whites: list[tuple[int, int]],
    sol: list[list[int]],
    across: list[tuple[int, int, list[tuple[int, int]]]],
    down: list[tuple[int, int, list[tuple[int, int]]]],
    owners: dict[tuple[int, int], tuple[int, int]],
) -> list[tuple[int, int]]:
    a_amb = [_combo_count(len(seg), sum(sol[r][c] for r, c in seg)) for _, _, seg in across]
    d_amb = [_combo_count(len(seg), sum(sol[r][c] for r, c in seg)) for _, _, seg in down]
    ranked = sorted(
        whites,
        key=lambda rc: a_amb[owners[rc][0]] + d_amb[owners[rc][1]],
        reverse=True,
    )
    return ranked[: max(6, len(ranked) // 3)]


def generate_kakuro_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Deterministically generate a verified unique-solution Kakuro ``PuzzleSpec``."""
    if tier not in KAKURO_TIER_SPECS:
        raise ValueError(f"Unsupported Kakuro tier: {tier!r}")
    _check_deadline(deadline_mono, f"start {tier}-{index}")

    spec = KAKURO_TIER_SPECS[tier]
    # Balance both tier grid sizes across indices 1..5 (1..2 smaller, 3..5 larger).
    if len(spec.dims) == 2:
        rows, cols = spec.dims[0] if ((index - 1) % 5) < 2 else spec.dims[1]
    else:
        rows, cols = spec.dims[(index - 1) % len(spec.dims)]

    search_node_limit = _SEARCH_NODE_LIMIT[tier]
    puzzle_seed = rng.randint(1, 2**31 - 1)
    best_fallback: tuple[list[list[CellSpec]], list[list[int]], SolveResult] | None = None

    for attempt in range(_MAX_PUZZLE_ATTEMPTS):
        _check_deadline(deadline_mono, f"{tier}-{index} attempt {attempt}")

        mask = _generate_template_mask(rows, cols, spec, rng, deadline_mono)
        across, down, whites, owners = _extract_mask_runs(mask, rows, cols)
        sol = _fill_digits_mrv(
            rows, cols, across, down, whites, owners, spec.polarity_strength, rng
        )
        if sol is None:
            continue

        cells = _build_cells_from_solution(rows, cols, mask, across, down, sol)
        # Pre-tighten a few maximally loose cells on larger boards before running branch search.
        pre_steps = 0 if max(rows, cols) <= 6 else (4 if max(rows, cols) <= 8 else 10)
        for _ in range(pre_steps):
            loose = _loosest_cells(whites, sol, across, down, owners)
            pre_edit = _pick_tightening_edit(
                loose, sol, across, down, owners, rng, strict_tighten=True
            )
            if pre_edit is None:
                break
            _apply_solution_edit(
                pre_edit[0], pre_edit[1], pre_edit[2], sol, cells, across, down, owners
            )

        recent_edits: set[tuple[int, int, int]] = set()
        # Allow gradually higher node budget if a nearly-unique puzzle just needs light branching.
        stalled_uncompleted = 0

        for step in range(spec.max_repair_steps + 1):
            if (step & 3) == 0:
                _check_deadline(deadline_mono, f"{tier}-{index} repair {attempt}.{step}")

            res = count_solutions(
                rows,
                cols,
                cells,
                limit=2,
                node_limit=search_node_limit,
                deadline_mono=deadline_mono,
            )

            if res.completed and res.count == 1:
                if spec.require_zero_branches and res.branches > 0:
                    # Tighten a high-ambiguity cell to eliminate branching on easy tier.
                    loose = _loosest_cells(whites, sol, across, down, owners)
                    edit = _pick_tightening_edit(
                        loose, sol, across, down, owners, rng, strict_tighten=True
                    )
                    if edit is None or edit in recent_edits:
                        break
                    recent_edits.add(edit)
                    _apply_solution_edit(
                        edit[0], edit[1], edit[2], sol, cells, across, down, owners
                    )
                    continue

                # High-limit final exact uniqueness confirmation.
                confirm = count_solutions(
                    rows,
                    cols,
                    cells,
                    limit=2,
                    node_limit=VERIFY_NODE_LIMIT,
                    deadline_mono=deadline_mono,
                )
                if not (confirm.completed and confirm.count == 1):
                    break
                if spec.require_zero_branches and confirm.branches > 0:
                    break

                meets_pref = (
                    confirm.prop_waves >= spec.min_waves_preferred
                    or confirm.branches >= 1
                    or attempt >= 6
                )
                if meets_pref:
                    return _finalize_puzzle_spec(
                        tier=tier,
                        index=index,
                        seed=puzzle_seed,
                        rows=rows,
                        cols=cols,
                        cells=cells,
                        solve_res=confirm,
                        rules_version=rules_version,
                        limits=limits,
                    )
                if best_fallback is None or (
                    (confirm.branches, confirm.prop_waves)
                    > (best_fallback[2].branches, best_fallback[2].prop_waves)
                ):
                    best_fallback = (
                        [
                            [dict(cell) if cell is not None else None for cell in row]
                            for row in cells
                        ],
                        [row.copy() for row in sol],
                        confirm,
                    )
                break

            if step == spec.max_repair_steps:
                break

            if res.completed and res.count >= 2 and len(res.solutions) >= 2:
                stalled_uncompleted = 0
                s0, s1 = res.solutions[0], res.solutions[1]
                diff_cells = [(r, c) for r, c in whites if s0[r][c] != s1[r][c]]
                edit = _pick_tightening_edit(
                    diff_cells, sol, across, down, owners, rng, strict_tighten=False
                )
            else:
                stalled_uncompleted += 1
                if stalled_uncompleted >= 10:
                    break
                # Solver hit node_limit on a loose grid; tighten loosest runs.
                loose = _loosest_cells(whites, sol, across, down, owners)
                edit = _pick_tightening_edit(
                    loose, sol, across, down, owners, rng, strict_tighten=True
                )

            if edit is None or edit in recent_edits:
                break
            recent_edits.add(edit)
            _apply_solution_edit(
                edit[0], edit[1], edit[2], sol, cells, across, down, owners
            )

        if best_fallback is not None and attempt >= 6:
            fb_cells, _, fb_res = best_fallback
            return _finalize_puzzle_spec(
                tier=tier,
                index=index,
                seed=puzzle_seed,
                rows=rows,
                cols=cols,
                cells=fb_cells,
                solve_res=fb_res,
                rules_version=rules_version,
                limits=limits,
            )

    if best_fallback is not None:
        fb_cells, _, fb_res = best_fallback
        return _finalize_puzzle_spec(
            tier=tier,
            index=index,
            seed=puzzle_seed,
            rows=rows,
            cols=cols,
            cells=fb_cells,
            solve_res=fb_res,
            rules_version=rules_version,
            limits=limits,
        )

    raise RuntimeError(
        f"Failed to generate unique Kakuro puzzle for tier={tier!r} within "
        f"{_MAX_PUZZLE_ATTEMPTS} attempts."
    )


def _finalize_puzzle_spec(
    *,
    tier: Tier,
    index: int,
    seed: int,
    rows: int,
    cols: int,
    cells: list[list[CellSpec]],
    solve_res: SolveResult,
    rules_version: str,
    limits: LevelLimits,
) -> PuzzleSpec:
    canonical, runs, white_cells = validate_payload(rows, cols, cells)
    sol_tuple = solve_res.solutions[0]
    sol_grid = [list(row) for row in sol_tuple]

    edits = [
        {"r": r, "c": c, "value": sol_grid[r][c]}
        for r, c in white_cells
    ]
    batch_size = max(1, limits.max_batch_size)
    tool_calls = [
        {
            "name": "set_cells",
            "arguments": {"edits": edits[start : start + batch_size]},
        }
        for start in range(0, len(edits), batch_size)
    ]

    payload = {
        "rows": rows,
        "cols": cols,
        "cells": canonical,
    }
    puzzle_hash = compute_puzzle_hash("kakuro", payload, rules_version)
    primary = compute_kakuro_primary(
        tier, rows, cols, len(runs), len(white_cells), solve_res
    )
    across_count = sum(1 for run in runs if run.direction == "across")
    down_count = len(runs) - across_count

    return PuzzleSpec(
        id=f"kakuro-{tier}-{index:02d}",
        game_id="kakuro",
        tier=tier,
        seed=seed,
        payload=payload,
        witness={
            "solution": sol_grid,
            "tool_calls": tool_calls,
        },
        puzzle_hash=puzzle_hash,
        difficulty_metrics={
            "primary": primary,
            "rows": rows,
            "cols": cols,
            "white_cells": len(white_cells),
            "total_runs": len(runs),
            "across_runs": across_count,
            "down_runs": down_count,
            "max_run_length": max(run.length for run in runs),
            "prop_waves": solve_res.prop_waves,
            "branches": solve_res.branches,
            "white_ratio": round(len(white_cells) / (rows * cols), 4),
        },
    )
