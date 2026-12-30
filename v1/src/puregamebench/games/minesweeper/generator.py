"""Deterministic no-guess Minesweeper logic solver and 3-tier puzzle generator."""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import random
import time
from typing import Any

from puregamebench.core.protocol import (
    LevelLimits,
    PuzzleSpec,
    Tier,
    compute_puzzle_hash,
)
from puregamebench.games.minesweeper.engine import (
    compute_board_fingerprint,
    validate_mines_and_start,
)

MINESWEEPER_TIER_SPECS: dict[Tier, tuple[int, int, int]] = {
    "easy": (8, 8, 10),
    "medium": (12, 12, 24),
    "hard": (16, 16, 45),
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}


@dataclass(frozen=True)
class MinesweeperSolveResult:
    """Outcome and diagnostic breakdown of deterministic no-guess logic solving."""

    solved: bool
    trivial_rounds: int
    subset_rounds: int
    coupled_rounds: int
    deductions: int
    initial_open_count: int
    tool_calls: tuple[dict[str, Any], ...]


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise TimeoutError(f"Minesweeper generator exceeded deadline during {context}.")


@lru_cache(maxsize=16)
def _board_topology(rows: int, cols: int) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    n = rows * cols
    neigh_masks: list[int] = [0] * n
    neigh_lists: list[tuple[int, ...]] = []
    for idx in range(n):
        r, c = divmod(idx, cols)
        mask = 0
        nbrs: list[int] = []
        for dr in (-1, 0, 1):
            nr = r + dr
            if not (0 <= nr < rows):
                continue
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nc = c + dc
                if 0 <= nc < cols:
                    nidx = nr * cols + nc
                    mask |= 1 << nidx
                    nbrs.append(nidx)
        neigh_masks[idx] = mask
        neigh_lists.append(tuple(nbrs))
    return tuple(neigh_masks), tuple(neigh_lists)


def _flood_fill_mask(
    start_idx: int,
    revealed_mask: int,
    clues: list[int],
    neigh_masks: tuple[int, ...],
) -> int:
    bit0 = 1 << start_idx
    if revealed_mask & bit0:
        return revealed_mask
    revealed_mask |= bit0
    queue: deque[int] = deque([start_idx])
    while queue:
        u = queue.popleft()
        if clues[u] != 0:
            continue
        unopened = neigh_masks[u] & ~revealed_mask
        while unopened:
            b = unopened & -unopened
            unopened ^= b
            revealed_mask |= b
            queue.append(b.bit_length() - 1)
    return revealed_mask


def _solve_coupled_component(
    comp_vars: list[int],
    comp_cons: list[tuple[int, int]],
    *,
    deadline_mono: float | None,
    node_limit: int = 25000,
) -> tuple[bool, dict[int, tuple[int, int]]]:
    """Solve one connected frontier component via backtracking with propagation.

    Returns ``(completed, by_count)`` where ``by_count[m] = (always_one_mask, always_zero_mask)``
    in global cell bitmasks.
    """
    m = len(comp_vars)
    if m == 0 or m > 32:
        return False, {}

    var_to_local = {v: i for i, v in enumerate(comp_vars)}
    full_local_mask = (1 << m) - 1
    local_to_global_bits = [1 << v for v in comp_vars]

    # Map constraints to local bitmasks
    local_cons: list[tuple[int, int]] = []
    var_to_cons: list[list[int]] = [[] for _ in range(m)]
    for vm, k in comp_cons:
        lmask = 0
        t = vm
        while t:
            b = t & -t
            t ^= b
            li = var_to_local[b.bit_length() - 1]
            lmask |= 1 << li
        c_idx = len(local_cons)
        local_cons.append((lmask, k))
        t = lmask
        while t:
            b = t & -t
            t ^= b
            var_to_cons[b.bit_length() - 1].append(c_idx)

    # Order variables by descending constraint degree for strong propagation
    order = sorted(range(m), key=lambda i: -len(var_to_cons[i]))
    by_count_local: dict[int, list[int]] = {}
    nodes = 0
    aborted = False

    def propagate_and_search(assigned_mask: int, mines_mask: int) -> None:
        nonlocal nodes, aborted
        if aborted:
            return
        nodes += 1
        if (nodes & 255) == 0:
            _check_deadline(deadline_mono, "coupled component CSP")
        if nodes > node_limit:
            aborted = True
            return

        # Unit-propagate forced mines / forced safes across constraints
        while True:
            changed = False
            for cmask, target in local_cons:
                rem_target = target - (mines_mask & cmask).bit_count()
                if rem_target < 0:
                    return
                unassigned = cmask & ~assigned_mask
                un_cnt = unassigned.bit_count()
                if rem_target > un_cnt:
                    return
                if un_cnt == 0:
                    continue
                if rem_target == 0:
                    assigned_mask |= unassigned
                    changed = True
                elif rem_target == un_cnt:
                    assigned_mask |= unassigned
                    mines_mask |= unassigned
                    changed = True
            if not changed:
                break

        if assigned_mask == full_local_mask:
            cnt = mines_mask.bit_count()
            safe_mask = full_local_mask ^ mines_mask
            entry = by_count_local.get(cnt)
            if entry is None:
                by_count_local[cnt] = [mines_mask, safe_mask]
            else:
                entry[0] &= mines_mask
                entry[1] &= safe_mask
            return

        # Pick first unassigned variable (prefer highest-degree remaining in active order)
        pick = -1
        for v in order:
            if not (assigned_mask & (1 << v)):
                pick = v
                break
        bit = 1 << pick
        propagate_and_search(assigned_mask | bit, mines_mask)
        propagate_and_search(assigned_mask | bit, mines_mask | bit)

    propagate_and_search(0, 0)
    if aborted or not by_count_local:
        return False, {}

    by_count_global: dict[int, tuple[int, int]] = {}
    for cnt, (l_ones, l_zeros) in by_count_local.items():
        g_ones = 0
        g_zeros = 0
        t = l_ones
        while t:
            b = t & -t
            t ^= b
            g_ones |= local_to_global_bits[b.bit_length() - 1]
        t = l_zeros
        while t:
            b = t & -t
            t ^= b
            g_zeros |= local_to_global_bits[b.bit_length() - 1]
        by_count_global[cnt] = (g_ones, g_zeros)

    return True, by_count_global


def _run_coupled_pass(
    cons: dict[int, int],
    unknown_mask: int,
    rem_mines: int,
    *,
    deadline_mono: float | None,
) -> tuple[int, int]:
    """Run Pass 3: coupled connected-component CSP + global mine-count coupling."""
    if not cons:
        return 0, 0

    cons_list = list(cons.items())
    frontier_mask = 0
    for vm, _ in cons_list:
        frontier_mask |= vm

    # Build variable -> constraint adjacency to partition connected components
    var_to_cons: dict[int, list[int]] = {}
    for c_idx, (vm, _) in enumerate(cons_list):
        t = vm
        while t:
            b = t & -t
            t ^= b
            v = b.bit_length() - 1
            var_to_cons.setdefault(v, []).append(c_idx)

    visited_cons = [False] * len(cons_list)
    comp_results: list[tuple[bool, int, dict[int, tuple[int, int]]]] = []

    for start_c in range(len(cons_list)):
        if visited_cons[start_c]:
            continue
        q = deque([start_c])
        visited_cons[start_c] = True
        c_indices: list[int] = []
        v_mask = 0
        while q:
            ci = q.popleft()
            c_indices.append(ci)
            vm, _ = cons_list[ci]
            v_mask |= vm
            t = vm
            while t:
                b = t & -t
                t ^= b
                for nci in var_to_cons[b.bit_length() - 1]:
                    if not visited_cons[nci]:
                        visited_cons[nci] = True
                        q.append(nci)

        comp_vars: list[int] = []
        t = v_mask
        while t:
            b = t & -t
            t ^= b
            comp_vars.append(b.bit_length() - 1)
        comp_cons = [cons_list[ci] for ci in c_indices]
        completed, by_count = _solve_coupled_component(
            comp_vars, comp_cons, deadline_mono=deadline_mono
        )
        comp_results.append((completed, v_mask, by_count))

    safe_add = 0
    mine_add = 0
    all_completed = all(completed for completed, _, _ in comp_results)

    # First collect per-component deductions invariant across all mine counts
    for completed, v_mask, by_count in comp_results:
        if not completed or not by_count:
            continue
        all_ones = v_mask
        all_zeros = v_mask
        for g_ones, g_zeros in by_count.values():
            all_ones &= g_ones
            all_zeros &= g_zeros
        mine_add |= all_ones
        safe_add |= all_zeros

    # If all frontier components completed, couple their mine counts with remaining sea mines
    if all_completed and comp_results:
        k_comps = len(comp_results)
        sea_mask = unknown_mask & ~frontier_mask
        sea_size = sea_mask.bit_count()

        prefix: list[set[int]] = [{0}]
        for _, _, by_count in comp_results:
            prev = prefix[-1]
            nxt: set[int] = set()
            for s in prev:
                for mc in by_count:
                    if s + mc <= rem_mines:
                        nxt.add(s + mc)
            prefix.append(nxt)

        suffix: list[set[int]] = [set() for _ in range(k_comps + 1)]
        suffix[k_comps] = {0}
        for i in range(k_comps - 1, -1, -1):
            _, _, by_count = comp_results[i]
            nxt = suffix[i + 1]
            cur: set[int] = set()
            for s in nxt:
                for mc in by_count:
                    if s + mc <= rem_mines:
                        cur.add(s + mc)
            suffix[i] = cur

        feasible_sea_counts = {
            rem_mines - total for total in prefix[k_comps] if 0 <= rem_mines - total <= sea_size
        }
        if sea_size > 0 and feasible_sea_counts:
            if max(feasible_sea_counts) == 0:
                safe_add |= sea_mask
            elif min(feasible_sea_counts) == sea_size:
                mine_add |= sea_mask

        for i, (_, v_mask, by_count) in enumerate(comp_results):
            feasible_mcs: list[int] = []
            for mc in by_count:
                possible_else = False
                for lp in prefix[i]:
                    need = rem_mines - lp - mc
                    if need < 0:
                        continue
                    for rs in suffix[i + 1]:
                        m_sea = need - rs
                        if 0 <= m_sea <= sea_size:
                            possible_else = True
                            break
                    if possible_else:
                        break
                if possible_else:
                    feasible_mcs.append(mc)
            if feasible_mcs:
                f_ones = v_mask
                f_zeros = v_mask
                for mc in feasible_mcs:
                    g_ones, g_zeros = by_count[mc]
                    f_ones &= g_ones
                    f_zeros &= g_zeros
                mine_add |= f_ones
                safe_add |= f_zeros

    return safe_add, mine_add


def _run_subset_pass(cons: dict[int, int]) -> tuple[int, int, int]:
    """Run Pass 2: pairwise overlap inequality + 1-round derived subset reduction."""
    safe_add = 0
    mine_add = 0
    deductions = 0

    def scan_pairs(items: list[tuple[int, int]]) -> tuple[int, int, int]:
        s_acc = 0
        m_acc = 0
        d_acc = 0
        n_items = len(items)
        for i in range(n_items):
            m_a, k_a = items[i]
            for j in range(i + 1, n_items):
                m_b, k_b = items[j]
                if not (m_a & m_b):
                    continue
                a_only = m_a & ~m_b
                b_only = m_b & ~m_a
                cnt_a = a_only.bit_count()
                cnt_b = b_only.bit_count()
                if k_a - k_b == cnt_a:
                    m_acc |= a_only
                    s_acc |= b_only
                    d_acc += 1
                elif k_b - k_a == cnt_b:
                    m_acc |= b_only
                    s_acc |= a_only
                    d_acc += 1
        return s_acc, m_acc, d_acc

    items = list(cons.items())
    safe_add, mine_add, deductions = scan_pairs(items)
    if safe_add or mine_add:
        return safe_add, mine_add, deductions

    # Derive strict subset differences (A subset B -> B \ A) and recheck
    augmented = dict(cons)
    for i in range(len(items)):
        m_a, k_a = items[i]
        for j in range(i + 1, len(items)):
            m_b, k_b = items[j]
            if not (m_a & m_b):
                continue
            if (m_a & ~m_b) == 0 and m_b != m_a:
                diff = m_b & ~m_a
                rem = k_b - k_a
                if 0 <= rem <= diff.bit_count():
                    augmented.setdefault(diff, rem)
            elif (m_b & ~m_a) == 0 and m_a != m_b:
                diff = m_a & ~m_b
                rem = k_a - k_b
                if 0 <= rem <= diff.bit_count():
                    augmented.setdefault(diff, rem)
            if len(augmented) >= 256:
                break
        if len(augmented) >= 256:
            break

    if len(augmented) > len(cons):
        for vm, k in augmented.items():
            if k == 0:
                safe_add |= vm
                deductions += 1
            elif k == vm.bit_count():
                mine_add |= vm
                deductions += 1
        if safe_add or mine_add:
            return safe_add, mine_add, deductions
        return scan_pairs(list(augmented.items()))

    return 0, 0, 0


def solve_minesweeper_logic(
    rows: int,
    cols: int,
    mines: Sequence[Sequence[int]],
    start: Sequence[int],
    *,
    allow_coupled: bool = True,
    max_batch_size: int = 64,
    deadline_mono: float | None = None,
) -> MinesweeperSolveResult:
    """Solve a Minesweeper board purely deterministically (zero guessing)."""
    _check_deadline(deadline_mono, "solver entry")
    sorted_mines, (sr, sc) = validate_mines_and_start(
        rows, cols, mines, start, require_zero_start=True
    )
    n_cells = rows * cols
    all_mask = (1 << n_cells) - 1
    neigh_masks, neigh_lists = _board_topology(rows, cols)

    mine_mask = 0
    for mr, mc in sorted_mines:
        mine_mask |= 1 << (mr * cols + mc)
    mine_count = len(sorted_mines)
    safe_total = n_cells - mine_count

    clues = [0] * n_cells
    for idx in range(n_cells):
        if not (mine_mask & (1 << idx)):
            clues[idx] = (neigh_masks[idx] & mine_mask).bit_count()

    start_idx = sr * cols + sc
    revealed_mask = _flood_fill_mask(start_idx, 0, clues, neigh_masks)
    initial_open_count = revealed_mask.bit_count()

    known_mine_mask = 0
    trivial_rounds = 0
    subset_rounds = 0
    coupled_rounds = 0
    deductions = 0
    tool_calls: list[dict[str, Any]] = []

    def emit_safe_reveals(safe_mask: int) -> None:
        nonlocal revealed_mask
        to_open = safe_mask & ~revealed_mask
        batch: list[list[int]] = []
        while to_open:
            b = to_open & -to_open
            to_open ^= b
            if revealed_mask & b:
                continue
            idx = b.bit_length() - 1
            r, c = divmod(idx, cols)
            batch.append([r, c])
            revealed_mask = _flood_fill_mask(idx, revealed_mask, clues, neigh_masks)
            if len(batch) >= max_batch_size:
                tool_calls.append({"name": "reveal", "arguments": {"cells": batch}})
                batch = []
        if batch:
            tool_calls.append({"name": "reveal", "arguments": {"cells": batch}})

    while revealed_mask.bit_count() < safe_total:
        _check_deadline(deadline_mono, "solver loop")

        cons: dict[int, int] = {}
        t = revealed_mask
        while t:
            b = t & -t
            t ^= b
            p = b.bit_length() - 1
            clue = clues[p]
            if clue == 0:
                continue
            vm = neigh_masks[p] & ~(revealed_mask | known_mine_mask)
            if not vm:
                continue
            rem = clue - (neigh_masks[p] & known_mine_mask).bit_count()
            existing = cons.get(vm)
            if existing is not None and existing != rem:
                return MinesweeperSolveResult(
                    solved=False,
                    trivial_rounds=trivial_rounds,
                    subset_rounds=subset_rounds,
                    coupled_rounds=coupled_rounds,
                    deductions=deductions,
                    initial_open_count=initial_open_count,
                    tool_calls=tuple(tool_calls),
                )
            cons[vm] = rem

        # Pass 1: Single-constraint trivial rules + global remaining mine count
        safe_add = 0
        mine_add = 0
        pass1_deds = 0
        for vm, k in cons.items():
            if k == 0:
                safe_add |= vm
                pass1_deds += 1
            elif k == vm.bit_count():
                mine_add |= vm
                pass1_deds += 1

        unknown_mask = all_mask & ~(revealed_mask | known_mine_mask)
        rem_mines = mine_count - known_mine_mask.bit_count()
        if unknown_mask:
            if rem_mines == 0:
                safe_add |= unknown_mask
                pass1_deds += 1
            elif rem_mines == unknown_mask.bit_count():
                mine_add |= unknown_mask
                pass1_deds += 1

        if safe_add or mine_add:
            known_mine_mask |= mine_add
            deductions += pass1_deds
            trivial_rounds += 1
            if safe_add:
                emit_safe_reveals(safe_add)
            continue

        # Pass 2: Pairwise subset / overlap difference rules
        safe_add, mine_add, pass2_deds = _run_subset_pass(cons)
        if safe_add or mine_add:
            known_mine_mask |= mine_add
            deductions += max(1, pass2_deds)
            subset_rounds += 1
            if safe_add:
                emit_safe_reveals(safe_add)
            continue

        # Pass 3: Exact coupled connected-component CSP + global mine-count coupling
        if allow_coupled:
            safe_add, mine_add = _run_coupled_pass(
                cons, unknown_mask, rem_mines, deadline_mono=deadline_mono
            )
            if safe_add or mine_add:
                known_mine_mask |= mine_add
                deductions += 1
                coupled_rounds += 1
                if safe_add:
                    emit_safe_reveals(safe_add)
                continue

        # Unsolvable without guessing
        break

    return MinesweeperSolveResult(
        solved=(revealed_mask.bit_count() == safe_total),
        trivial_rounds=trivial_rounds,
        subset_rounds=subset_rounds,
        coupled_rounds=coupled_rounds,
        deductions=deductions,
        initial_open_count=initial_open_count,
        tool_calls=tuple(tool_calls),
    )


def compute_minesweeper_primary(tier: Tier, res: MinesweeperSolveResult) -> int:
    """Compute strictly tier-banded primary difficulty metric from deterministic solver stats."""
    base = _TIER_PRIMARY_BASE[tier]
    if tier == "easy":
        score = res.trivial_rounds * 8 + res.subset_rounds * 30 + res.deductions
    elif tier == "medium":
        score = (
            res.trivial_rounds * 6
            + res.subset_rounds * 25
            + res.coupled_rounds * 40
            + res.deductions
        )
    else:
        score = (
            res.trivial_rounds * 4
            + res.subset_rounds * 20
            + res.coupled_rounds * 35
            + res.deductions
        )
    return base + min(999, max(0, score))


def generate_minesweeper_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, verified zero-guess Minesweeper PuzzleSpec for ``tier``."""
    _check_deadline(deadline_mono, f"start of {tier}-{index:02d}")
    rows, cols, mine_count = MINESWEEPER_TIER_SPECS[tier]
    n_cells = rows * cols
    neigh_masks, _ = _board_topology(rows, cols)
    allow_coupled = tier != "easy"

    attempt = 0
    while True:
        attempt += 1
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")
        sr = rng.randrange(rows)
        sc = rng.randrange(cols)
        sidx = sr * cols + sc
        forbidden = neigh_masks[sidx] | (1 << sidx)
        pool = [idx for idx in range(n_cells) if not (forbidden & (1 << idx))]
        mine_indices = sorted(rng.sample(pool, mine_count))
        mines = [[idx // cols, idx % cols] for idx in mine_indices]
        start = [sr, sc]

        res = solve_minesweeper_logic(
            rows,
            cols,
            mines,
            start,
            allow_coupled=allow_coupled,
            max_batch_size=limits.max_batch_size,
            deadline_mono=deadline_mono,
        )
        if not res.solved:
            continue
        if not res.tool_calls or len(res.tool_calls) > limits.max_tool_calls:
            continue
        total_witness_steps = sum(len(tc["arguments"]["cells"]) for tc in res.tool_calls)
        if total_witness_steps > limits.max_steps:
            continue

        # Tier quality preferences (softened only after 40/60 attempts so extreme seeds stay fast)
        if tier == "easy":
            if res.coupled_rounds != 0:
                continue
        elif tier == "medium" and attempt <= 40:
            if res.subset_rounds < 1:
                continue
        elif tier == "hard" and attempt <= 60:
            if res.subset_rounds < 2 and res.coupled_rounds < 1:
                continue

        primary = compute_minesweeper_primary(tier, res)
        payload = {
            "rows": rows,
            "cols": cols,
            "mine_count": mine_count,
            "start": start,
            "board_fingerprint": compute_board_fingerprint(mines),
        }
        puzzle_hash = compute_puzzle_hash("minesweeper", payload, rules_version)
        return PuzzleSpec(
            id=f"minesweeper-{tier}-{index:02d}",
            game_id="minesweeper",
            tier=tier,
            seed=rng.randint(1, 2**31 - 1),
            payload=payload,
            witness={
                "mines": mines,
                "tool_calls": list(res.tool_calls),
            },
            puzzle_hash=puzzle_hash,
            difficulty_metrics={
                "primary": primary,
                "rows": rows,
                "cols": cols,
                "mine_count": mine_count,
                "trivial_rounds": res.trivial_rounds,
                "subset_rounds": res.subset_rounds,
                "coupled_rounds": res.coupled_rounds,
                "deductions": res.deductions,
                "initial_open": res.initial_open_count,
            },
        )
