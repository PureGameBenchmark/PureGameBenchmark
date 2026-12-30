"""Pure Python stdlib Minesweeper board state machine, validation, and fingerprinting."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
import hashlib
import json
from typing import Any


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def iter_neighbors(r: int, c: int, rows: int, cols: int) -> Iterator[tuple[int, int]]:
    """Yield valid 8-connected neighbor coordinates around ``(r, c)``."""
    for dr in (-1, 0, 1):
        nr = r + dr
        if not (0 <= nr < rows):
            continue
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nc = c + dc
            if 0 <= nc < cols:
                yield nr, nc


def check_coord(r: Any, c: Any, rows: int, cols: int) -> tuple[int, int]:
    """Validate a 0-indexed board coordinate ``(r, c)`` without accepting bools."""
    if not _is_int_not_bool(r) or not (0 <= r < rows):
        raise ValueError(f"Row index out of range 0..{rows - 1}: {r!r}")
    if not _is_int_not_bool(c) or not (0 <= c < cols):
        raise ValueError(f"Column index out of range 0..{cols - 1}: {c!r}")
    return r, c


def compute_board_fingerprint(mines: Sequence[Sequence[int]]) -> str:
    """Compute a non-leaking salted SHA-256 fingerprint of sorted mine coordinates."""
    normalized = sorted([int(cell[0]), int(cell[1])] for cell in mines)
    canonical = json.dumps(normalized, separators=(",", ":"))
    return hashlib.sha256(f"minesweeper-board-v1:{canonical}".encode("utf-8")).hexdigest()


def validate_mines_and_start(
    rows: Any,
    cols: Any,
    mines: Any,
    start: Any,
    *,
    require_zero_start: bool = True,
) -> tuple[list[list[int]], tuple[int, int]]:
    """Validate dimensions, start coordinate, and mine coordinates."""
    if not _is_int_not_bool(rows) or rows < 1:
        raise ValueError(f"rows must be a positive integer, got {rows!r}")
    if not _is_int_not_bool(cols) or cols < 1:
        raise ValueError(f"cols must be a positive integer, got {cols!r}")
    if not isinstance(start, Sequence) or isinstance(start, (str, bytes)) or len(start) != 2:
        raise ValueError("start must be a 2-element [r, c] coordinate.")
    sr, sc = check_coord(start[0], start[1], rows, cols)

    if not isinstance(mines, Sequence) or isinstance(mines, (str, bytes)):
        raise ValueError("mines must be a sequence of [r, c] coordinates.")

    seen: set[tuple[int, int]] = set()
    normalized: list[tuple[int, int]] = []
    for idx, item in enumerate(mines):
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
            raise ValueError(f"mines[{idx}] must be a 2-element [r, c] coordinate.")
        mr, mc = check_coord(item[0], item[1], rows, cols)
        coord = (mr, mc)
        if coord in seen:
            raise ValueError(f"Duplicate mine coordinate at {coord}.")
        seen.add(coord)
        normalized.append(coord)

    if (sr, sc) in seen:
        raise ValueError(f"Start cell {(sr, sc)} cannot contain a mine.")
    if require_zero_start:
        for nr, nc in iter_neighbors(sr, sc, rows, cols):
            if (nr, nc) in seen:
                raise ValueError(
                    f"Start cell {(sr, sc)} must have 0 adjacent mines (found mine at {(nr, nc)})."
                )

    normalized.sort()
    return [[r, c] for r, c in normalized], (sr, sc)


class MinesweeperGame:
    """Stateful Minesweeper board keeping mine locations strictly private from public views."""

    def __init__(
        self,
        rows: int,
        cols: int,
        mines: Sequence[Sequence[int]],
        start: Sequence[int],
    ) -> None:
        sorted_mines, start_coord = validate_mines_and_start(
            rows, cols, mines, start, require_zero_start=True
        )
        self._rows = rows
        self._cols = cols
        self._start = start_coord
        self._mines_list: list[list[int]] = sorted_mines
        self._mines: frozenset[tuple[int, int]] = frozenset((r, c) for r, c in sorted_mines)
        self._safe_total = rows * cols - len(self._mines)

        clues: list[list[int]] = [[0] * cols for _ in range(rows)]
        for mr, mc in self._mines:
            clues[mr][mc] = -1
        for r in range(rows):
            for c in range(cols):
                if clues[r][c] == -1:
                    continue
                clues[r][c] = sum(
                    1 for nr, nc in iter_neighbors(r, c, rows, cols) if (nr, nc) in self._mines
                )
        self._clues: tuple[tuple[int, ...], ...] = tuple(tuple(row) for row in clues)

        self._revealed: list[list[bool]] = [[False] * cols for _ in range(rows)]
        self._revealed_count = 0
        self._flagged: set[tuple[int, int]] = set()
        self._hit_mine: tuple[int, int] | None = None

        # Pre-reveal the safe starting cell and its full zero-clue region.
        self._flood_reveal(start_coord[0], start_coord[1])

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def start(self) -> list[int]:
        return [self._start[0], self._start[1]]

    @property
    def mine_count(self) -> int:
        return len(self._mines)

    @property
    def safe_total(self) -> int:
        return self._safe_total

    @property
    def revealed_count(self) -> int:
        return self._revealed_count

    @property
    def flags_count(self) -> int:
        return len(self._flagged)

    @property
    def mines(self) -> list[list[int]]:
        """Return sorted hidden mine coordinates (for secret truth / reveal_secret=True only)."""
        return [list(pair) for pair in self._mines_list]

    @property
    def flags(self) -> list[list[int]]:
        return [[r, c] for r, c in sorted(self._flagged)]

    @property
    def hit_mine(self) -> list[int] | None:
        return [self._hit_mine[0], self._hit_mine[1]] if self._hit_mine is not None else None

    def is_revealed(self, r: int, c: int) -> bool:
        rr, cc = check_coord(r, c, self._rows, self._cols)
        return self._revealed[rr][cc]

    def is_flagged(self, r: int, c: int) -> bool:
        rr, cc = check_coord(r, c, self._rows, self._cols)
        return (rr, cc) in self._flagged

    def is_solved(self) -> bool:
        return self._hit_mine is None and self._revealed_count == self._safe_total

    def is_failed(self) -> bool:
        return self._hit_mine is not None

    def is_terminal(self) -> bool:
        return self.is_solved() or self.is_failed()

    def visible_grid(self) -> list[list[int | None]]:
        """Return public board clues (0..8 for revealed cells, None for unrevealed cells)."""
        return [
            [
                self._clues[r][c] if self._revealed[r][c] else None
                for c in range(self._cols)
            ]
            for r in range(self._rows)
        ]

    def _flood_reveal(self, sr: int, sc: int) -> list[dict[str, int]]:
        opened: list[dict[str, int]] = []
        queue: deque[tuple[int, int]] = deque([(sr, sc)])
        self._revealed[sr][sc] = True
        self._revealed_count += 1
        while queue:
            r, c = queue.popleft()
            clue = self._clues[r][c]
            opened.append({"r": r, "c": c, "value": clue})
            if clue == 0:
                for nr, nc in iter_neighbors(r, c, self._rows, self._cols):
                    if not self._revealed[nr][nc] and (nr, nc) not in self._flagged:
                        self._revealed[nr][nc] = True
                        self._revealed_count += 1
                        queue.append((nr, nc))
        return opened

    def reveal_cell(self, r: int, c: int) -> tuple[bool, list[dict[str, int]]]:
        """Reveal one unrevealed, unflagged cell. Returns (hit_mine, opened_cells)."""
        if self.is_terminal():
            raise ValueError("Game has already terminated.")
        rr, cc = check_coord(r, c, self._rows, self._cols)
        if (rr, cc) in self._flagged:
            raise ValueError(f"Cell ({rr}, {cc}) is flagged; unflag it first.")
        if self._revealed[rr][cc]:
            raise ValueError(f"Cell ({rr}, {cc}) is already revealed.")
        if (rr, cc) in self._mines:
            self._hit_mine = (rr, cc)
            return True, []
        return False, self._flood_reveal(rr, cc)

    def flag_cell(self, r: int, c: int) -> None:
        """Flag an unrevealed, unflagged cell."""
        if self.is_terminal():
            raise ValueError("Game has already terminated.")
        rr, cc = check_coord(r, c, self._rows, self._cols)
        if self._revealed[rr][cc]:
            raise ValueError(f"Cell ({rr}, {cc}) is already revealed.")
        if (rr, cc) in self._flagged:
            raise ValueError(f"Cell ({rr}, {cc}) is already flagged.")
        self._flagged.add((rr, cc))

    def unflag_cell(self, r: int, c: int) -> None:
        """Remove a flag from a currently flagged cell."""
        if self.is_terminal():
            raise ValueError("Game has already terminated.")
        rr, cc = check_coord(r, c, self._rows, self._cols)
        if (rr, cc) not in self._flagged:
            raise ValueError(f"Cell ({rr}, {cc}) is not flagged.")
        self._flagged.remove((rr, cc))

    def cell_symbol(self, r: int, c: int, *, reveal_secret: bool = False) -> str:
        """Return single-character display symbol for ``(r, c)``."""
        if self._revealed[r][c]:
            clue = self._clues[r][c]
            return "." if clue == 0 else str(clue)
        if self._hit_mine == (r, c):
            return "X"
        if reveal_secret and (r, c) in self._mines:
            return "*"
        if (r, c) in self._flagged:
            return "F"
        return "#"

    def render(self, *, reveal_secret: bool = False) -> str:
        """Render clean 0-indexed ASCII grid."""
        wide = self._cols > 10
        row_pad = 2 if self._rows > 10 else 1
        cell_w = 2 if wide else 1
        prefix = " " * (row_pad + 3)

        col_hdr = " ".join(f"{c:>{cell_w}}" for c in range(self._cols))
        border_w = len(col_hdr) + 2
        lines = [
            f"{prefix}{col_hdr}",
            f"{' ' * (row_pad + 1)}+{'-' * border_w}+",
        ]
        for r in range(self._rows):
            row_cells = " ".join(
                f"{self.cell_symbol(r, c, reveal_secret=reveal_secret):>{cell_w}}"
                for c in range(self._cols)
            )
            lines.append(f"{r:>{row_pad}} | {row_cells} |")
        lines.append(f"{' ' * (row_pad + 1)}+{'-' * border_w}+")
        return "\n".join(lines)
