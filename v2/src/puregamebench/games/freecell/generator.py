"""Fast heuristic FreeCell solver and 3-tier solvable deal generator."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import heapq
import random
import time
from typing import Any

from puregamebench.core.protocol import (
    LevelLimits,
    PuzzleSpec,
    Tier,
    compute_puzzle_hash,
)
from puregamebench.games.freecell.engine import (
    RANK_TO_STR,
    FreeCellGame,
    format_card,
    parse_card,
)

# Solver internal suit ordering: 0=S, 1=C (black -> bit1=0); 2=H, 3=D (red -> bit1=1)
_SOLVER_SUITS: tuple[str, ...] = ("S", "C", "H", "D")
_SUIT_TO_SID: dict[str, int] = {s: i for i, s in enumerate(_SOLVER_SUITS)}

FREECELL_TIER_SPECS: dict[Tier, dict[str, int]] = {
    "easy": {"max_rank": 6, "primary_base": 1000},
    "medium": {"max_rank": 9, "primary_base": 2000},
    "hard": {"max_rank": 13, "primary_base": 3000},
}


@dataclass(frozen=True)
class FreeCellSolveResult:
    """Outcome and action sequence produced by the pure-Python FreeCell solver."""

    solved: bool
    tool_calls: tuple[dict[str, Any], ...]
    steps: int
    expanded_nodes: int


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise TimeoutError(f"FreeCell generator exceeded deadline during {context}.")


def _card_to_int(rank: int, suit: str) -> int:
    return ((rank - 1) << 2) | _SUIT_TO_SID[suit]


def _can_stack_int(low: int, high: int) -> bool:
    return ((low ^ high) & 2) != 0 and (low >> 2) + 1 == (high >> 2)


def _auto_reduce_state(
    cols: list[tuple[int, ...]],
    freecells: list[int | None],
    f_ranks: list[int],
    f_slots: list[tuple[int, int] | None],
) -> int:
    """Apply FreeCellGame-identical safe foundation moves in-place; return count moved."""
    moved = 0
    while True:
        min_black = min(f_ranks[0], f_ranks[1])
        min_red = min(f_ranks[2], f_ranks[3])
        suit_slot: dict[int, int] = {}
        first_empty_h = -1
        for h_idx, slot in enumerate(f_slots):
            if slot is None:
                if first_empty_h == -1:
                    first_empty_h = h_idx
            else:
                suit_slot[slot[0]] = h_idx

        did_move = False

        # Scan F0..F3 first (matches FreeCellGame.find_next_safe_foundation_move)
        for f_idx, card in enumerate(freecells):
            if card is None:
                continue
            r = (card >> 2) + 1
            sid = card & 3
            if r != f_ranks[sid] + 1:
                continue
            min_opp = min_red if (sid & 2) == 0 else min_black
            if r <= 2 or r <= min_opp + 1:
                h_idx = suit_slot.get(sid) if r > 1 else suit_slot.get(sid, first_empty_h)
                if h_idx is None or h_idx < 0:
                    continue
                freecells[f_idx] = None
                f_ranks[sid] = r
                f_slots[h_idx] = (sid, r)
                moved += 1
                did_move = True
                break
        if did_move:
            continue

        # Then scan C0..C7
        for c_idx, col in enumerate(cols):
            if not col:
                continue
            card = col[-1]
            r = (card >> 2) + 1
            sid = card & 3
            if r != f_ranks[sid] + 1:
                continue
            min_opp = min_red if (sid & 2) == 0 else min_black
            if r <= 2 or r <= min_opp + 1:
                h_idx = suit_slot.get(sid) if r > 1 else suit_slot.get(sid, first_empty_h)
                if h_idx is None or h_idx < 0:
                    continue
                cols[c_idx] = col[:-1]
                f_ranks[sid] = r
                f_slots[h_idx] = (sid, r)
                moved += 1
                did_move = True
                break
        if not did_move:
            break

    return moved


def _tail_run_length(col: tuple[int, ...]) -> int:
    n = len(col)
    if n <= 1:
        return n
    run = 1
    for i in range(n - 1, 0, -1):
        if _can_stack_int(col[i], col[i - 1]):
            run += 1
        else:
            break
    return run


def _heuristic_score(
    cols: tuple[tuple[int, ...], ...],
    freecells: tuple[int | None, ...],
    f_ranks: tuple[int, int, int, int],
    *,
    total_cards: int,
    steps: int,
) -> float:
    remaining = total_cards - sum(f_ranks)
    if remaining == 0:
        return 0.0

    min_f = min(f_ranks)
    occupied_fc = sum(1 for c in freecells if c is not None)
    non_empty_cols = 0
    breaks = 0
    buried = 0.0
    ordered_bonus = 0.0

    for col in cols:
        n = len(col)
        if n == 0:
            continue
        non_empty_cols += 1
        run = _tail_run_length(col)
        if run > 1:
            ordered_bonus += (run - 1) * 0.75
        for idx in range(n):
            if idx + 1 < n and not _can_stack_int(col[idx + 1], col[idx]):
                breaks += 1
            rank = (col[idx] >> 2) + 1
            if rank <= min_f + 3:
                depth = n - 1 - idx
                buried += depth * (4 - max(0, rank - min_f)) * 0.9

    return (
        steps * 0.35
        + remaining * 12.0
        + breaks * 3.5
        + buried
        + occupied_fc * 2.8
        + non_empty_cols * 3.2
        - ordered_bonus
    )


def _canonical_key(
    cols: tuple[tuple[int, ...], ...],
    freecells: tuple[int | None, ...],
    f_ranks: tuple[int, int, int, int],
) -> tuple[Any, ...]:
    fc_key = tuple(sorted(c for c in freecells if c is not None))
    col_key = tuple(sorted(cols))
    return (f_ranks, fc_key, col_key)


def _pack_tool_calls(
    raw_actions: list[tuple[str, dict[str, Any] | None]],
    *,
    max_batch_size: int,
) -> tuple[dict[str, Any], ...]:
    tool_calls: list[dict[str, Any]] = []
    pending_moves: list[dict[str, Any]] = []

    def _flush_moves() -> None:
        nonlocal pending_moves
        for i in range(0, len(pending_moves), max_batch_size):
            tool_calls.append(
                {
                    "name": "move",
                    "arguments": {"moves": pending_moves[i : i + max_batch_size]},
                }
            )
        pending_moves = []

    for kind, move_dict in raw_actions:
        if kind == "auto":
            _flush_moves()
            tool_calls.append({"name": "auto_move_foundations", "arguments": {}})
        elif move_dict is not None:
            pending_moves.append(move_dict)

    _flush_moves()
    return tuple(tool_calls)


def solve_freecell(
    columns: Sequence[Sequence[str]],
    *,
    max_rank: int,
    max_steps: int,
    max_tool_calls: int,
    max_batch_size: int = 20,
    max_nodes: int = 4500,
    deadline_mono: float | None = None,
) -> FreeCellSolveResult:
    """Solve a FreeCell deal with best-first search and explicit auto-foundation macro steps."""
    total_cards = 4 * max_rank
    init_cols = [
        tuple(_card_to_int(*parse_card(card, max_rank=max_rank)) for card in col)
        for col in columns
    ]
    init_fc: list[int | None] = [None, None, None, None]
    init_f_ranks = [0, 0, 0, 0]
    init_f_slots: list[tuple[int, int] | None] = [None, None, None, None]

    root_auto = _auto_reduce_state(init_cols, init_fc, init_f_ranks, init_f_slots)
    root_cols = tuple(init_cols)
    root_fc = tuple(init_fc)
    root_ranks = (init_f_ranks[0], init_f_ranks[1], init_f_ranks[2], init_f_ranks[3])
    root_slots = tuple(init_f_slots)

    # Parent trail: (parent_idx, move_dict | None, had_auto)
    trail: list[tuple[int, dict[str, Any] | None, bool]] = [(-1, None, root_auto > 0)]
    states: list[
        tuple[
            tuple[tuple[int, ...], ...],
            tuple[int | None, ...],
            tuple[int, int, int, int],
            tuple[tuple[int, int] | None, ...],
            int,
        ]
    ] = [(root_cols, root_fc, root_ranks, root_slots, root_auto)]

    def _reconstruct(node_idx: int) -> tuple[tuple[dict[str, Any], ...], int]:
        rev: list[tuple[int, dict[str, Any] | None, bool]] = []
        cur = node_idx
        while cur != -1:
            rev.append(trail[cur])
            cur = trail[cur][0]
        rev.reverse()
        actions: list[tuple[str, dict[str, Any] | None]] = []
        for _, mv, had_auto in rev:
            if mv is not None:
                actions.append(("move", mv))
            if had_auto:
                actions.append(("auto", None))
        return _pack_tool_calls(actions, max_batch_size=max_batch_size), states[node_idx][4]

    if sum(root_ranks) == total_cards:
        if root_auto <= max_steps:
            tcs, steps = _reconstruct(0)
            if len(tcs) <= max_tool_calls:
                return FreeCellSolveResult(
                    solved=True, tool_calls=tcs, steps=steps, expanded_nodes=1
                )
        return FreeCellSolveResult(solved=False, tool_calls=(), steps=0, expanded_nodes=1)

    visited: set[tuple[Any, ...]] = {_canonical_key(root_cols, root_fc, root_ranks)}
    pq: list[tuple[float, int, int]] = []
    root_h = _heuristic_score(
        root_cols, root_fc, root_ranks, total_cards=total_cards, steps=root_auto
    )
    heapq.heappush(pq, (root_h, 0, 0))
    tie = 0
    expanded = 0

    while pq and expanded < max_nodes:
        _, _, idx = heapq.heappop(pq)
        expanded += 1
        if (expanded & 127) == 0:
            _check_deadline(deadline_mono, "best-first search")

        cols, freecells, f_ranks, f_slots, steps_so_far = states[idx]
        if steps_so_far >= max_steps:
            continue

        empty_fc_slots = [i for i, c in enumerate(freecells) if c is None]
        empty_col_slots = [i for i, col in enumerate(cols) if not col]
        n_empty_fc = len(empty_fc_slots)
        n_empty_cols = len(empty_col_slots)

        suit_slot: dict[int, int] = {}
        first_empty_h = -1
        for h_i, slot in enumerate(f_slots):
            if slot is None:
                if first_empty_h == -1:
                    first_empty_h = h_i
            else:
                suit_slot[slot[0]] = h_i

        candidates: list[
            tuple[
                dict[str, Any],
                list[tuple[int, ...]],
                list[int | None],
                list[int],
                list[tuple[int, int] | None],
            ]
        ] = []

        # 1. Manual foundation moves (for non-safe promotions if ever needed)
        for fi, card in enumerate(freecells):
            if card is None:
                continue
            r = (card >> 2) + 1
            sid = card & 3
            if r == f_ranks[sid] + 1:
                h_i = suit_slot.get(sid) if r > 1 else suit_slot.get(sid, first_empty_h)
                if h_i is not None and h_i >= 0:
                    nc = list(cols)
                    nf = list(freecells)
                    nr = list(f_ranks)
                    ns = list(f_slots)
                    nf[fi] = None
                    nr[sid] = r
                    ns[h_i] = (sid, r)
                    candidates.append(
                        ({"src": f"F{fi}", "dst": f"H{h_i}"}, nc, nf, nr, ns)
                    )

        for ci, col in enumerate(cols):
            if not col:
                continue
            card = col[-1]
            r = (card >> 2) + 1
            sid = card & 3
            if r == f_ranks[sid] + 1:
                h_i = suit_slot.get(sid) if r > 1 else suit_slot.get(sid, first_empty_h)
                if h_i is not None and h_i >= 0:
                    nc = list(cols)
                    nf = list(freecells)
                    nr = list(f_ranks)
                    ns = list(f_slots)
                    nc[ci] = col[:-1]
                    nr[sid] = r
                    ns[h_i] = (sid, r)
                    candidates.append(
                        ({"src": f"C{ci}", "dst": f"H{h_i}"}, nc, nf, nr, ns)
                    )

        # 2. Freecell -> Column
        for fi, card in enumerate(freecells):
            if card is None:
                continue
            for cj, dst_col in enumerate(cols):
                if dst_col and not _can_stack_int(card, dst_col[-1]):
                    continue
                if not dst_col and cj != empty_col_slots[0]:
                    continue
                nc = list(cols)
                nf = list(freecells)
                nr = list(f_ranks)
                ns = list(f_slots)
                nf[fi] = None
                nc[cj] = dst_col + (card,)
                candidates.append(
                    ({"src": f"F{fi}", "dst": f"C{cj}"}, nc, nf, nr, ns)
                )

        # 3. Column -> Column (including supermoves!)
        runs = [_tail_run_length(col) for col in cols]
        max_non_empty_cap = (1 + n_empty_fc) * (1 << n_empty_cols)
        max_empty_cap = (
            (1 + n_empty_fc) * (1 << (n_empty_cols - 1)) if n_empty_cols > 0 else 0
        )

        for ci, src_col in enumerate(cols):
            if not src_col:
                continue
            run = runs[ci]
            tip_rank = src_col[-1] >> 2
            for cj, dst_col in enumerate(cols):
                if ci == cj:
                    continue
                if dst_col:
                    dst_rank = dst_col[-1] >> 2
                    cnt = dst_rank - tip_rank
                    if 1 <= cnt <= run and cnt <= max_non_empty_cap:
                        top_moving = src_col[-cnt]
                        if _can_stack_int(top_moving, dst_col[-1]):
                            nc = list(cols)
                            nf = list(freecells)
                            nr = list(f_ranks)
                            ns = list(f_slots)
                            nc[ci] = src_col[:-cnt]
                            nc[cj] = dst_col + src_col[-cnt:]
                            mv: dict[str, Any] = {"src": f"C{ci}", "dst": f"C{cj}"}
                            if cnt > 1:
                                mv["count"] = cnt
                            candidates.append((mv, nc, nf, nr, ns))
                else:
                    if cj != empty_col_slots[0]:
                        continue
                    # Don't move an entire already-ordered column into an empty column
                    if run == len(src_col):
                        continue
                    cnt = min(run, max_empty_cap)
                    if cnt >= 1:
                        nc = list(cols)
                        nf = list(freecells)
                        nr = list(f_ranks)
                        ns = list(f_slots)
                        nc[ci] = src_col[:-cnt]
                        nc[cj] = src_col[-cnt:]
                        mv = {"src": f"C{ci}", "dst": f"C{cj}"}
                        if cnt > 1:
                            mv["count"] = cnt
                        candidates.append((mv, nc, nf, nr, ns))

        # 4. Column -> First Empty Freecell
        if empty_fc_slots:
            fi = empty_fc_slots[0]
            for ci, src_col in enumerate(cols):
                if not src_col:
                    continue
                nc = list(cols)
                nf = list(freecells)
                nr = list(f_ranks)
                ns = list(f_slots)
                nf[fi] = src_col[-1]
                nc[ci] = src_col[:-1]
                candidates.append(
                    ({"src": f"C{ci}", "dst": f"F{fi}"}, nc, nf, nr, ns)
                )

        for mv, nc, nf, nr, ns in candidates:
            auto_cnt = _auto_reduce_state(nc, nf, nr, ns)
            next_steps = steps_so_far + 1 + auto_cnt
            if next_steps > max_steps:
                continue

            t_cols = tuple(nc)
            t_fc = tuple(nf)
            t_ranks = (nr[0], nr[1], nr[2], nr[3])
            t_slots = tuple(ns)
            key = _canonical_key(t_cols, t_fc, t_ranks)
            if key in visited:
                continue
            visited.add(key)

            child_idx = len(states)
            states.append((t_cols, t_fc, t_ranks, t_slots, next_steps))
            trail.append((idx, mv, auto_cnt > 0))

            if sum(t_ranks) == total_cards:
                tcs, final_steps = _reconstruct(child_idx)
                if len(tcs) <= max_tool_calls:
                    return FreeCellSolveResult(
                        solved=True,
                        tool_calls=tcs,
                        steps=final_steps,
                        expanded_nodes=expanded,
                    )
                continue

            tie += 1
            score = _heuristic_score(
                t_cols,
                t_fc,
                t_ranks,
                total_cards=total_cards,
                steps=next_steps,
            )
            heapq.heappush(pq, (score, tie, child_idx))

    return FreeCellSolveResult(
        solved=False, tool_calls=(), steps=0, expanded_nodes=expanded
    )


def _deal_cards(max_rank: int, rng: random.Random) -> list[list[str]]:
    deck = [
        format_card(rank, suit)
        for suit in ("S", "H", "C", "D")
        for rank in range(1, max_rank + 1)
    ]
    rng.shuffle(deck)
    cols: list[list[str]] = [[] for _ in range(8)]
    for idx, card in enumerate(deck):
        cols[idx % 8].append(card)
    return cols


def generate_freecell_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, solver-verified solvable FreeCell puzzle for ``tier``."""
    spec = FREECELL_TIER_SPECS[tier]
    max_rank = spec["max_rank"]
    primary_base = spec["primary_base"]
    seed = rng.randrange(0, 2**31)
    deal_rng = random.Random(seed)
    max_nodes = 3500 if tier != "hard" else 5500

    while True:
        _check_deadline(deadline_mono, f"{tier}-{index:02d} deal search")
        columns = _deal_cards(max_rank, deal_rng)
        # Skip already-solved deals (impossible since cards are in columns, still sanity-check)
        game = FreeCellGame(columns, max_rank=max_rank)
        if game.is_solved():
            continue

        solve_res = solve_freecell(
            columns,
            max_rank=max_rank,
            max_steps=limits.max_steps,
            max_tool_calls=limits.max_tool_calls,
            max_batch_size=limits.max_batch_size,
            max_nodes=max_nodes,
            deadline_mono=deadline_mono,
        )
        if not solve_res.solved:
            continue

        payload: dict[str, Any] = {
            "max_rank": max_rank,
            "columns": columns,
        }
        puzzle_id = f"freecell-{tier}-{index:02d}"
        return PuzzleSpec(
            id=puzzle_id,
            game_id="freecell",
            tier=tier,
            seed=seed,
            payload=payload,
            witness={"tool_calls": list(solve_res.tool_calls)},
            puzzle_hash=compute_puzzle_hash("freecell", payload, rules_version),
            difficulty_metrics={
                "primary": primary_base + solve_res.steps,
                "max_rank": max_rank,
                "total_cards": 4 * max_rank,
                "witness_steps": solve_res.steps,
                "witness_tool_calls": len(solve_res.tool_calls),
                "solver_expanded_nodes": solve_res.expanded_nodes,
            },
        )
