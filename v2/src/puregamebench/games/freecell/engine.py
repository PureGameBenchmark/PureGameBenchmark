"""Pure Python stdlib FreeCell state machine, supermove validation, and safe foundation logic."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

SUITS: tuple[str, ...] = ("S", "H", "C", "D")
BLACK_SUITS: frozenset[str] = frozenset({"S", "C"})
RED_SUITS: frozenset[str] = frozenset({"H", "D"})

RANK_TO_STR: dict[int, str] = {
    1: "A",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "10",
    11: "J",
    12: "Q",
    13: "K",
}
STR_TO_RANK: dict[str, int] = {v: k for k, v in RANK_TO_STR.items()}

COLUMN_LOCS: tuple[str, ...] = tuple(f"C{i}" for i in range(8))
FREECELL_LOCS: tuple[str, ...] = tuple(f"F{i}" for i in range(4))
FOUNDATION_LOCS: tuple[str, ...] = tuple(f"H{i}" for i in range(4))
VALID_LOCS: frozenset[str] = frozenset(COLUMN_LOCS + FREECELL_LOCS + FOUNDATION_LOCS)

Card = tuple[int, str]


def is_int_not_bool(value: Any) -> bool:
    """Return True iff ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def card_color(suit: str) -> str:
    """Return ``'black'`` for Spades/Clubs or ``'red'`` for Hearts/Diamonds."""
    if suit in BLACK_SUITS:
        return "black"
    if suit in RED_SUITS:
        return "red"
    raise ValueError(f"Unknown card suit: {suit!r}")


def format_card(rank: int, suit: str) -> str:
    """Format a ``(rank, suit)`` pair into canonical string notation (e.g. ``'AS'``, ``'10H'``)."""
    if not is_int_not_bool(rank) or rank not in RANK_TO_STR:
        raise ValueError(f"Invalid card rank: {rank!r}")
    if suit not in SUITS:
        raise ValueError(f"Invalid card suit: {suit!r}")
    return f"{RANK_TO_STR[rank]}{suit}"


def parse_card(raw: Any, *, max_rank: int = 13) -> Card:
    """Parse a card string like ``'AS'``, ``'10H'``, ``'KD'`` into ``(rank, suit)``."""
    if not isinstance(raw, str):
        raise ValueError(f"Card must be a string, got {type(raw).__name__}.")
    text = raw.strip().upper()
    if len(text) < 2:
        raise ValueError(f"Invalid card notation: {raw!r}")
    suit = text[-1]
    rank_str = text[:-1]
    if suit not in SUITS:
        raise ValueError(f"Invalid suit in card {raw!r}; expected one of {SUITS}.")
    if rank_str not in STR_TO_RANK:
        raise ValueError(f"Invalid rank in card {raw!r}.")
    rank = STR_TO_RANK[rank_str]
    if rank > max_rank:
        raise ValueError(
            f"Card {raw!r} rank {rank} exceeds deck max_rank {max_rank}."
        )
    return rank, suit


def normalize_location(loc: Any) -> str:
    """Validate and canonicalize a FreeCell location code (``C0..C7``, ``F0..F3``, ``H0..H3``)."""
    if not isinstance(loc, str):
        raise ValueError(f"Location must be a string, got {type(loc).__name__}.")
    norm = loc.strip().upper()
    if norm not in VALID_LOCS:
        raise ValueError(
            f"Invalid location {loc!r}; expected C0..C7, F0..F3, or H0..H3."
        )
    return norm


def can_stack_tableau(moving_top: Card, target_bottom: Card) -> bool:
    """Return True if ``moving_top`` can legally rest on ``target_bottom`` in a column."""
    return (
        card_color(moving_top[1]) != card_color(target_bottom[1])
        and moving_top[0] + 1 == target_bottom[0]
    )


def is_valid_tableau_run(cards: Sequence[Card]) -> bool:
    """Return True if ``cards`` form a strictly descending alternating-color sequence."""
    for idx in range(len(cards) - 1):
        upper = cards[idx]
        lower = cards[idx + 1]
        if card_color(upper[1]) == card_color(lower[1]) or upper[0] != lower[0] + 1:
            return False
    return True


def expected_deck_cards(max_rank: int) -> set[Card]:
    """Return the exact set of ``4 * max_rank`` cards for ranks ``1..max_rank``."""
    return {(r, s) for s in SUITS for r in range(1, max_rank + 1)}


class FreeCellGame:
    """Deterministic FreeCell state machine with exact supermove limits and explicit foundation move."""

    def __init__(self, columns: Sequence[Sequence[Any]], max_rank: int = 13) -> None:
        if not is_int_not_bool(max_rank) or not (1 <= max_rank <= 13):
            raise ValueError(f"max_rank must be an integer in 1..13, got {max_rank!r}.")
        if not isinstance(columns, Sequence) or isinstance(columns, (str, bytes)) or len(columns) != 8:
            raise ValueError("FreeCell requires exactly 8 tableau columns.")

        parsed_cols: list[list[Card]] = []
        seen: set[Card] = set()
        for col_idx, raw_col in enumerate(columns):
            if not isinstance(raw_col, Sequence) or isinstance(raw_col, (str, bytes)):
                raise ValueError(f"Column C{col_idx} must be a sequence of card strings.")
            col: list[Card] = []
            for raw_card in raw_col:
                card = parse_card(raw_card, max_rank=max_rank)
                if card in seen:
                    raise ValueError(f"Duplicate card {format_card(*card)!r} in initial deal.")
                seen.add(card)
                col.append(card)
            parsed_cols.append(col)

        expected = expected_deck_cards(max_rank)
        if seen != expected:
            missing = sorted(format_card(*c) for c in (expected - seen))
            raise ValueError(
                f"Initial deal must contain all {4 * max_rank} cards for max_rank={max_rank}; "
                f"missing {missing[:5]}."
            )

        self._max_rank = max_rank
        self._columns: list[list[Card]] = parsed_cols
        self._freecells: list[Card | None] = [None, None, None, None]
        self._foundations: list[list[Card]] = [[], [], [], []]

    @property
    def max_rank(self) -> int:
        return self._max_rank

    @property
    def total_cards(self) -> int:
        return 4 * self._max_rank

    @property
    def columns(self) -> list[list[str]]:
        """Return deep copy of the 8 columns (index 0 = deepest, -1 = exposed playable)."""
        return [[format_card(*c) for c in col] for col in self._columns]

    @property
    def freecells(self) -> list[str | None]:
        """Return deep copy of the 4 free cells F0..F3."""
        return [format_card(*c) if c is not None else None for c in self._freecells]

    @property
    def foundations(self) -> list[list[str]]:
        """Return deep copy of the 4 foundations H0..H3 (bottom Ace to top card)."""
        return [[format_card(*c) for c in pile] for pile in self._foundations]

    def foundation_count(self) -> int:
        """Return total number of cards currently on foundations H0..H3."""
        return sum(len(pile) for pile in self._foundations)

    def is_solved(self) -> bool:
        """Return True when all ``4 * max_rank`` cards reside on foundations."""
        return self.foundation_count() == self.total_cards

    def empty_freecell_count(self) -> int:
        """Return number of currently empty free cells among F0..F3."""
        return sum(1 for cell in self._freecells if cell is None)

    def empty_column_count(self, exclude_loc: str | None = None) -> int:
        """Return number of empty columns among C0..C7, optionally excluding ``exclude_loc``."""
        exclude_idx: int | None = None
        if exclude_loc is not None and exclude_loc.startswith("C"):
            exclude_idx = int(exclude_loc[1:])
        return sum(
            1
            for idx, col in enumerate(self._columns)
            if idx != exclude_idx and not col
        )

    def max_supermove_count(self, dst_loc: str) -> int:
        """Compute max movable stack size ``(1 + empty_freecells) * 2**empty_non_target_columns``."""
        dst = normalize_location(dst_loc)
        if not dst.startswith("C"):
            return 1
        empty_fc = self.empty_freecell_count()
        empty_non_target = self.empty_column_count(exclude_loc=dst)
        return (1 + empty_fc) * (1 << empty_non_target)

    def _inspect_source(self, src: str, count: int) -> tuple[list[Card] | None, str | None]:
        if src.startswith("H"):
            return None, f"Moving cards out of foundation {src} is disallowed."
        if src.startswith("F"):
            idx = int(src[1:])
            card = self._freecells[idx]
            if card is None:
                return None, f"Holding cell {src} is empty."
            if count != 1:
                return None, f"Holding cell {src} only holds 1 card (got count={count})."
            return [card], None

        idx = int(src[1:])
        col = self._columns[idx]
        if len(col) < count:
            return None, f"Column {src} only has {len(col)} card(s); cannot move {count}."
        moving = col[-count:]
        if not is_valid_tableau_run(moving):
            return (
                None,
                f"Bottom {count} card(s) of {src} ({[format_card(*c) for c in moving]}) "
                "do not form a descending alternating-color sequence.",
            )
        return moving, None

    def validate_move(self, src_loc: Any, dst_loc: Any, count: Any = 1) -> str | None:
        """Return ``None`` if move is legal on the current board, else an error description."""
        try:
            src = normalize_location(src_loc)
            dst = normalize_location(dst_loc)
        except ValueError as exc:
            return str(exc)

        if src == dst:
            return f"Source and destination cannot be identical ({src})."
        if not is_int_not_bool(count) or count < 1:
            return f"count must be a positive integer, got {count!r}."

        moving, src_err = self._inspect_source(src, count)
        if src_err is not None or moving is None:
            return src_err or "Invalid source."

        if dst.startswith("F"):
            if count != 1:
                return f"Moving to holding cell {dst} requires count=1 (got {count})."
            d_idx = int(dst[1:])
            if self._freecells[d_idx] is not None:
                occupant = format_card(*self._freecells[d_idx])  # type: ignore[misc]
                return f"Holding cell {dst} is already occupied by {occupant}."
            return None

        if dst.startswith("H"):
            if count != 1:
                return f"Moving to foundation {dst} requires count=1 (got {count})."
            d_idx = int(dst[1:])
            pile = self._foundations[d_idx]
            card_r, card_s = moving[0]
            if not pile:
                if card_r != 1:
                    return (
                        f"Empty foundation {dst} only accepts an Ace (A), "
                        f"got {format_card(card_r, card_s)}."
                    )
                return None
            top_r, top_s = pile[-1]
            if card_s != top_s or card_r != top_r + 1:
                return (
                    f"Cannot place {format_card(card_r, card_s)} onto foundation {dst} "
                    f"(current top is {format_card(top_r, top_s)})."
                )
            return None

        # dst is a tableau column C0..C7
        empty_fc = self.empty_freecell_count()
        empty_non_target = self.empty_column_count(exclude_loc=dst)
        max_cap = (1 + empty_fc) * (1 << empty_non_target)
        if count > max_cap:
            return (
                f"Supermove capacity exceeded: moving {count} card(s) to {dst} exceeds "
                f"max {max_cap} = (1 + {empty_fc} empty holding cells) * 2^{empty_non_target} "
                "empty non-target columns."
            )

        d_idx = int(dst[1:])
        dst_col = self._columns[d_idx]
        if dst_col:
            dst_bottom = dst_col[-1]
            if not can_stack_tableau(moving[0], dst_bottom):
                return (
                    f"Cannot place {format_card(*moving[0])} onto {format_card(*dst_bottom)} "
                    f"in {dst}; must be opposite color and exactly 1 rank lower."
                )
        return None

    def apply_move(self, src_loc: Any, dst_loc: Any, count: Any = 1) -> list[str]:
        """Validate and execute one move (without implicit auto-moves to foundations)."""
        err = self.validate_move(src_loc, dst_loc, count)
        if err is not None:
            raise ValueError(err)

        src = normalize_location(src_loc)
        dst = normalize_location(dst_loc)
        n = int(count)

        if src.startswith("F"):
            s_idx = int(src[1:])
            card = self._freecells[s_idx]
            assert card is not None
            self._freecells[s_idx] = None
            moved = [card]
        else:
            s_idx = int(src[1:])
            moved = self._columns[s_idx][-n:]
            del self._columns[s_idx][-n:]

        if dst.startswith("F"):
            d_idx = int(dst[1:])
            self._freecells[d_idx] = moved[0]
        elif dst.startswith("H"):
            d_idx = int(dst[1:])
            self._foundations[d_idx].append(moved[0])
        else:
            d_idx = int(dst[1:])
            self._columns[d_idx].extend(moved)

        return [format_card(*c) for c in moved]

    def _foundation_state_maps(self) -> tuple[dict[str, int], dict[str, str], str | None]:
        suit_ranks: dict[str, int] = {s: 0 for s in SUITS}
        suit_locs: dict[str, str] = {}
        first_empty_h: str | None = None
        for h_idx in range(4):
            pile = self._foundations[h_idx]
            h_loc = f"H{h_idx}"
            if not pile:
                if first_empty_h is None:
                    first_empty_h = h_loc
            else:
                top_r, top_s = pile[-1]
                suit_ranks[top_s] = top_r
                suit_locs[top_s] = h_loc
        return suit_ranks, suit_locs, first_empty_h

    def find_next_safe_foundation_move(self) -> tuple[str, str, str] | None:
        """Return ``(card_str, src_loc, dst_loc)`` for the next safely auto-movable card, or None.

        Safe rule: an exposed card ``(rank, suit)`` whose rank equals ``foundation_rank[suit] + 1``
        is safe iff ``rank <= 2`` or ``rank <= min(opposite_color_foundation_ranks) + 1``.
        Scans ``F0..F3`` then ``C0..C7`` in deterministic order.
        """
        suit_ranks, suit_locs, first_empty_h = self._foundation_state_maps()
        min_red = min(suit_ranks["H"], suit_ranks["D"])
        min_black = min(suit_ranks["S"], suit_ranks["C"])

        def _match(card: Card, src_loc: str) -> tuple[str, str, str] | None:
            r, s = card
            if r != suit_ranks[s] + 1:
                return None
            min_opp = min_red if s in BLACK_SUITS else min_black
            if not (r <= 2 or r <= min_opp + 1):
                return None
            dst_loc = suit_locs.get(s) if r > 1 else (suit_locs.get(s) or first_empty_h)
            if dst_loc is None:
                return None
            return format_card(r, s), src_loc, dst_loc

        for f_idx, card in enumerate(self._freecells):
            if card is not None:
                hit = _match(card, f"F{f_idx}")
                if hit is not None:
                    return hit

        for c_idx, col in enumerate(self._columns):
            if col:
                hit = _match(col[-1], f"C{c_idx}")
                if hit is not None:
                    return hit

        return None

    def auto_move_foundations(
        self, max_moves: int | None = None
    ) -> list[tuple[str, str, str]]:
        """Greedily move all currently safe exposed cards onto foundations up to ``max_moves``."""
        moved: list[tuple[str, str, str]] = []
        while max_moves is None or len(moved) < max_moves:
            nxt = self.find_next_safe_foundation_move()
            if nxt is None:
                break
            card_str, src_loc, dst_loc = nxt
            self.apply_move(src_loc, dst_loc, 1)
            moved.append((card_str, src_loc, dst_loc))
        return moved

    def render_ascii(self) -> str:
        """Render crisp ASCII representation of freecells, foundations, and 8 columns."""
        fc_parts = [
            f"F{i}:[{format_card(*c) if c is not None else '.':>3}]"
            for i, c in enumerate(self._freecells)
        ]
        fd_parts = [
            f"H{i}:[{format_card(*pile[-1]) if pile else '.':>3}]"
            for i, pile in enumerate(self._foundations)
        ]
        lines = [
            "Holding:     " + "  ".join(fc_parts),
            "Foundations: " + "  ".join(fd_parts),
            "",
            "  " + "   ".join(f"C{i}" for i in range(8)),
            "-" * 40,
        ]
        max_len = max((len(col) for col in self._columns), default=0)
        if max_len == 0:
            lines.append("  (all tableau columns empty)")
        else:
            for row_idx in range(max_len):
                cells = []
                for col in self._columns:
                    if row_idx < len(col):
                        cells.append(f"{format_card(*col[row_idx]):>3}")
                    else:
                        cells.append("   ")
                lines.append(" " + "  ".join(cells))
        return "\n".join(lines)
