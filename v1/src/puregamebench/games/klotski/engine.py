"""Pure-Python stdlib engine and canonical BFS solver for 5x4 Klotski."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from typing import Any

ROWS = 5
COLS = 4
EXIT_ROW = 3
EXIT_COL = 1
REQUIRED_OCCUPIED_AREA = 18  # 20 cells - 2 empty cells

DIRECTIONS: dict[str, tuple[int, int]] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}

# Shape-canonical cell encoding for 5x4 Klotski (row-major 20 bytes).
CELL_EMPTY = 0
CELL_C_TL = 1
CELL_C_TR = 2
CELL_C_BL = 3
CELL_C_BR = 4
CELL_V_TOP = 5
CELL_V_BOT = 6
CELL_H_LEFT = 7
CELL_H_RIGHT = 8
CELL_S = 9

# Horizontal mirror (c -> 3 - c) flips left/right halves of 2x2 and 1x2 blocks.
_MIRROR_MAP = bytes([0, 2, 1, 4, 3, 5, 6, 8, 7, 9])

_NON_C_IDS = "ABDEFGHIJKLMNOPQRSTUVWXYZ"

_DIMS_TO_KIND: dict[tuple[int, int], str] = {
    (2, 2): "caocao",
    (2, 1): "vertical",
    (1, 2): "horizontal",
    (1, 1): "soldier",
}


def is_int_not_bool(value: Any) -> bool:
    """Return True iff ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def piece_kind_for_dims(h: int, w: int) -> str:
    """Return canonical Klotski kind string for piece dimensions ``(h, w)``."""
    kind = _DIMS_TO_KIND.get((h, w))
    if kind is None:
        raise ValueError(
            f"Unsupported Klotski piece dimensions ({h}, {w}); "
            "expected (2,2), (2,1), (1,2), or (1,1)."
        )
    return kind


def mirror_state_bytes(b: bytes) -> bytes:
    """Return horizontally mirrored (c -> 3 - c) 20-byte Klotski board."""
    return bytes(
        [
            _MIRROR_MAP[b[3]],
            _MIRROR_MAP[b[2]],
            _MIRROR_MAP[b[1]],
            _MIRROR_MAP[b[0]],
            _MIRROR_MAP[b[7]],
            _MIRROR_MAP[b[6]],
            _MIRROR_MAP[b[5]],
            _MIRROR_MAP[b[4]],
            _MIRROR_MAP[b[11]],
            _MIRROR_MAP[b[10]],
            _MIRROR_MAP[b[9]],
            _MIRROR_MAP[b[8]],
            _MIRROR_MAP[b[15]],
            _MIRROR_MAP[b[14]],
            _MIRROR_MAP[b[13]],
            _MIRROR_MAP[b[12]],
            _MIRROR_MAP[b[19]],
            _MIRROR_MAP[b[18]],
            _MIRROR_MAP[b[17]],
            _MIRROR_MAP[b[16]],
        ]
    )


def canonicalize_state_bytes(b: bytes) -> bytes:
    """Return horizontal-mirror canonical 20-byte representation of ``b``."""
    m = mirror_state_bytes(b)
    return b if b <= m else m


def neighbors_canonical_bytes(b: bytes) -> list[bytes]:
    """Enumerate all valid single-cell slide transitions from 20-byte board ``b``."""
    e1 = b.index(CELL_EMPTY)
    e2 = b.index(CELL_EMPTY, e1 + 1)
    out: list[bytes] = []
    arr = list(b)

    for e in (e1, e2):
        r, c = divmod(e, COLS)
        # 1x1 soldier sliding into e
        if r > 0 and b[e - 4] == CELL_S:
            n = arr[:]
            n[e] = CELL_S
            n[e - 4] = CELL_EMPTY
            out.append(bytes(n))
        if r < 4 and b[e + 4] == CELL_S:
            n = arr[:]
            n[e] = CELL_S
            n[e + 4] = CELL_EMPTY
            out.append(bytes(n))
        if c > 0 and b[e - 1] == CELL_S:
            n = arr[:]
            n[e] = CELL_S
            n[e - 1] = CELL_EMPTY
            out.append(bytes(n))
        if c < 3 and b[e + 1] == CELL_S:
            n = arr[:]
            n[e] = CELL_S
            n[e + 1] = CELL_EMPTY
            out.append(bytes(n))
        # 2x1 vertical sliding down/up into e
        if r >= 2 and b[e - 4] == CELL_V_BOT:
            n = arr[:]
            n[e - 8] = CELL_EMPTY
            n[e - 4] = CELL_V_TOP
            n[e] = CELL_V_BOT
            out.append(bytes(n))
        if r <= 2 and b[e + 4] == CELL_V_TOP:
            n = arr[:]
            n[e] = CELL_V_TOP
            n[e + 4] = CELL_V_BOT
            n[e + 8] = CELL_EMPTY
            out.append(bytes(n))
        # 1x2 horizontal sliding right/left into e
        if c >= 2 and b[e - 1] == CELL_H_RIGHT:
            n = arr[:]
            n[e - 2] = CELL_EMPTY
            n[e - 1] = CELL_H_LEFT
            n[e] = CELL_H_RIGHT
            out.append(bytes(n))
        if c <= 1 and b[e + 1] == CELL_H_LEFT:
            n = arr[:]
            n[e] = CELL_H_LEFT
            n[e + 1] = CELL_H_RIGHT
            n[e + 2] = CELL_EMPTY
            out.append(bytes(n))

    # Horizontally adjacent empty pair (e1, e1+1) on the same row
    if e2 == e1 + 1 and (e1 & 3) < 3:
        r = e1 >> 2
        if r >= 1 and b[e1 - 4] == CELL_H_LEFT and b[e2 - 4] == CELL_H_RIGHT:
            n = arr[:]
            n[e1 - 4] = CELL_EMPTY
            n[e2 - 4] = CELL_EMPTY
            n[e1] = CELL_H_LEFT
            n[e2] = CELL_H_RIGHT
            out.append(bytes(n))
        if r <= 3 and b[e1 + 4] == CELL_H_LEFT and b[e2 + 4] == CELL_H_RIGHT:
            n = arr[:]
            n[e1] = CELL_H_LEFT
            n[e2] = CELL_H_RIGHT
            n[e1 + 4] = CELL_EMPTY
            n[e2 + 4] = CELL_EMPTY
            out.append(bytes(n))
        if r >= 2 and b[e1 - 4] == CELL_C_BL and b[e2 - 4] == CELL_C_BR:
            n = arr[:]
            n[e1 - 8] = CELL_EMPTY
            n[e2 - 8] = CELL_EMPTY
            n[e1 - 4] = CELL_C_TL
            n[e2 - 4] = CELL_C_TR
            n[e1] = CELL_C_BL
            n[e2] = CELL_C_BR
            out.append(bytes(n))
        if r <= 2 and b[e1 + 4] == CELL_C_TL and b[e2 + 4] == CELL_C_TR:
            n = arr[:]
            n[e1] = CELL_C_TL
            n[e2] = CELL_C_TR
            n[e1 + 4] = CELL_C_BL
            n[e2 + 4] = CELL_C_BR
            n[e1 + 8] = CELL_EMPTY
            n[e2 + 8] = CELL_EMPTY
            out.append(bytes(n))

    # Vertically adjacent empty pair (e1, e1+4) in the same column
    if e2 == e1 + 4:
        c = e1 & 3
        if c >= 1 and b[e1 - 1] == CELL_V_TOP and b[e2 - 1] == CELL_V_BOT:
            n = arr[:]
            n[e1 - 1] = CELL_EMPTY
            n[e2 - 1] = CELL_EMPTY
            n[e1] = CELL_V_TOP
            n[e2] = CELL_V_BOT
            out.append(bytes(n))
        if c <= 2 and b[e1 + 1] == CELL_V_TOP and b[e2 + 1] == CELL_V_BOT:
            n = arr[:]
            n[e1] = CELL_V_TOP
            n[e2] = CELL_V_BOT
            n[e1 + 1] = CELL_EMPTY
            n[e2 + 1] = CELL_EMPTY
            out.append(bytes(n))
        if c >= 2 and b[e1 - 1] == CELL_C_TR and b[e2 - 1] == CELL_C_BR:
            n = arr[:]
            n[e1 - 2] = CELL_EMPTY
            n[e2 - 2] = CELL_EMPTY
            n[e1 - 1] = CELL_C_TL
            n[e2 - 1] = CELL_C_BL
            n[e1] = CELL_C_TR
            n[e2] = CELL_C_BR
            out.append(bytes(n))
        if c <= 1 and b[e1 + 1] == CELL_C_TL and b[e2 + 1] == CELL_C_BL:
            n = arr[:]
            n[e1] = CELL_C_TL
            n[e2] = CELL_C_BL
            n[e1 + 1] = CELL_C_TR
            n[e2 + 1] = CELL_C_BR
            n[e1 + 2] = CELL_EMPTY
            n[e2 + 2] = CELL_EMPTY
            out.append(bytes(n))

    return out


def decode_pieces_from_bytes(b: bytes) -> list[dict[str, Any]]:
    """Decode a 20-byte board into deterministic piece dicts (``'C'`` + ``A, B, D...``)."""
    if len(b) != ROWS * COLS:
        raise ValueError(f"Expected 20-byte Klotski board, got length {len(b)}.")
    pieces: list[dict[str, Any]] = []
    next_idx = 0
    for idx, cell in enumerate(b):
        r, c = divmod(idx, COLS)
        if cell == CELL_C_TL:
            pieces.append({"id": "C", "r": r, "c": c, "h": 2, "w": 2, "kind": "caocao"})
        elif cell == CELL_V_TOP:
            pid = _NON_C_IDS[next_idx]
            next_idx += 1
            pieces.append({"id": pid, "r": r, "c": c, "h": 2, "w": 1, "kind": "vertical"})
        elif cell == CELL_H_LEFT:
            pid = _NON_C_IDS[next_idx]
            next_idx += 1
            pieces.append({"id": pid, "r": r, "c": c, "h": 1, "w": 2, "kind": "horizontal"})
        elif cell == CELL_S:
            pid = _NON_C_IDS[next_idx]
            next_idx += 1
            pieces.append({"id": pid, "r": r, "c": c, "h": 1, "w": 1, "kind": "soldier"})
    pieces.sort(key=lambda p: (0 if p["id"] == "C" else 1, p["r"], p["c"], p["id"]))
    return pieces


@dataclass(frozen=True)
class KlotskiPiece:
    """Immutable metadata and coordinates for one block on the 5x4 Klotski board."""

    id: str
    r: int
    c: int
    h: int
    w: int
    kind: str


class KlotskiGame:
    """Pure-Python 5x4 Klotski sliding-block puzzle engine."""

    rows: int = ROWS
    cols: int = COLS

    def __init__(self, pieces: list[dict[str, Any]]) -> None:
        if not isinstance(pieces, list) or not pieces:
            raise ValueError("Klotski pieces must be a non-empty list.")

        parsed: dict[str, KlotskiPiece] = {}
        grid: list[list[str | None]] = [[None for _ in range(COLS)] for _ in range(ROWS)]
        caocao_count = 0
        total_area = 0

        for idx, raw in enumerate(pieces):
            if not isinstance(raw, dict):
                raise ValueError(f"pieces[{idx}] must be a dict.")
            pid = raw.get("id")
            if (
                not isinstance(pid, str)
                or not (1 <= len(pid) <= 2)
                or not pid.isascii()
                or not pid.isalnum()
                or pid != pid.upper()
            ):
                raise ValueError(
                    f"pieces[{idx}]['id']={pid!r} must be a 1-2 char uppercase ASCII alphanumeric ID."
                )
            if pid in parsed:
                raise ValueError(f"Duplicate Klotski piece ID {pid!r}.")

            r = raw.get("r")
            c = raw.get("c")
            h = raw.get("h")
            w = raw.get("w")
            if not all(is_int_not_bool(v) for v in (r, c, h, w)):
                raise ValueError(f"pieces[{idx}] ({pid}) coordinates and size must be integers.")

            assert isinstance(r, int) and isinstance(c, int)
            assert isinstance(h, int) and isinstance(w, int)
            kind = piece_kind_for_dims(h, w)
            raw_kind = raw.get("kind")
            if raw_kind is not None and raw_kind != kind:
                raise ValueError(
                    f"pieces[{idx}] ({pid}) kind={raw_kind!r} does not match ({h}, {w})={kind!r}."
                )

            if (h, w) == (2, 2):
                if pid != "C":
                    raise ValueError(f"2x2 Cao Cao piece must have id='C', got {pid!r}.")
                caocao_count += 1
            elif pid == "C":
                raise ValueError(f"Piece id='C' must be 2x2, got ({h}, {w}).")

            if r < 0 or c < 0 or r + h > ROWS or c + w > COLS:
                raise ValueError(
                    f"Piece {pid!r} at ({r}, {c}) size ({h}x{w}) exceeds {ROWS}x{COLS} bounds."
                )

            for rr in range(r, r + h):
                for cc in range(c, c + w):
                    if grid[rr][cc] is not None:
                        raise ValueError(
                            f"Piece {pid!r} overlaps {grid[rr][cc]!r} at ({rr}, {cc})."
                        )
                    grid[rr][cc] = pid

            total_area += h * w
            parsed[pid] = KlotskiPiece(id=pid, r=r, c=c, h=h, w=w, kind=kind)

        if caocao_count != 1:
            raise ValueError(f"Board must contain exactly 1 2x2 'C' block, found {caocao_count}.")
        if total_area != REQUIRED_OCCUPIED_AREA:
            raise ValueError(
                f"Total block area must be {REQUIRED_OCCUPIED_AREA} (2 empty cells), got {total_area}."
            )

        self._pieces: dict[str, KlotskiPiece] = parsed
        self._grid: list[list[str | None]] = grid

    @property
    def pieces(self) -> dict[str, KlotskiPiece]:
        """Return shallow copy of current piece mapping."""
        return dict(self._pieces)

    def ordered_pieces(self) -> list[KlotskiPiece]:
        """Return pieces ordered deterministically ('C' first, then row-major)."""
        return sorted(
            self._pieces.values(),
            key=lambda p: (0 if p.id == "C" else 1, p.r, p.c, p.id),
        )

    def piece_pos(self, piece_id: str) -> tuple[int, int]:
        """Return current ``(r, c)`` top-left coordinate of ``piece_id``."""
        p = self._pieces[piece_id]
        return (p.r, p.c)

    def grid_rows(self) -> list[list[str | None]]:
        """Return a copy of the 5x4 cell grid (piece ID or None for empty)."""
        return [list(row) for row in self._grid]

    def is_solved(self) -> bool:
        """Return True iff the 2x2 'C' block sits at the exact exit slot (3, 1)."""
        caocao = self._pieces["C"]
        return caocao.r == EXIT_ROW and caocao.c == EXIT_COL

    def validate_slide(self, piece_id: str, direction: str, steps: int = 1) -> str | None:
        """Validate sliding ``piece_id`` by ``steps`` cells along ``direction`` without jumping."""
        if piece_id not in self._pieces:
            return f"Unknown piece {piece_id!r}."
        if direction not in DIRECTIONS:
            return f"Invalid direction {direction!r}; expected U, D, L, or R."
        if not is_int_not_bool(steps) or steps < 1:
            return f"Invalid steps {steps!r}; expected integer >= 1."

        p = self._pieces[piece_id]
        dr, dc = DIRECTIONS[direction]
        for step_i in range(1, steps + 1):
            nr = p.r + dr * step_i
            nc = p.c + dc * step_i
            if nr < 0 or nr + p.h > ROWS or nc < 0 or nc + p.w > COLS:
                return (
                    f"Out of bounds: sliding {piece_id} {direction} by {steps} "
                    f"exits the {ROWS}x{COLS} board at step {step_i}."
                )
            for rr in range(nr, nr + p.h):
                for cc in range(nc, nc + p.w):
                    occ = self._grid[rr][cc]
                    if occ is not None and occ != piece_id:
                        return (
                            f"Blocked: sliding {piece_id} {direction} by {steps} "
                            f"collides with {occ!r} at ({rr}, {cc}) on step {step_i}."
                        )
        return None

    def step_one(self, piece_id: str, direction: str) -> tuple[tuple[int, int], tuple[int, int]]:
        """Execute one single-cell slide of ``piece_id`` in ``direction``."""
        err = self.validate_slide(piece_id, direction, 1)
        if err is not None:
            raise ValueError(err)

        p = self._pieces[piece_id]
        dr, dc = DIRECTIONS[direction]
        nr, nc = p.r + dr, p.c + dc

        for rr in range(p.r, p.r + p.h):
            for cc in range(p.c, p.c + p.w):
                self._grid[rr][cc] = None
        for rr in range(nr, nr + p.h):
            for cc in range(nc, nc + p.w):
                self._grid[rr][cc] = piece_id

        self._pieces[piece_id] = KlotskiPiece(
            id=p.id, r=nr, c=nc, h=p.h, w=p.w, kind=p.kind
        )
        return (p.r, p.c), (nr, nc)

    def to_state_bytes(self) -> bytes:
        """Encode current board into the 20-byte shape-canonical state encoding."""
        arr = [CELL_EMPTY] * (ROWS * COLS)
        for p in self._pieces.values():
            idx = p.r * COLS + p.c
            if p.kind == "caocao":
                arr[idx] = CELL_C_TL
                arr[idx + 1] = CELL_C_TR
                arr[idx + 4] = CELL_C_BL
                arr[idx + 5] = CELL_C_BR
            elif p.kind == "vertical":
                arr[idx] = CELL_V_TOP
                arr[idx + 4] = CELL_V_BOT
            elif p.kind == "horizontal":
                arr[idx] = CELL_H_LEFT
                arr[idx + 1] = CELL_H_RIGHT
            else:
                arr[idx] = CELL_S
        return bytes(arr)

    def render_ascii(self) -> str:
        """Render clean 0-indexed 5x4 ASCII board with bottom-center EXIT and piece legend."""
        wide = any(len(pid) > 1 for pid in self._pieces)
        cell_w = 2 if wide else 1

        col_hdr = " ".join(f"{c:<{cell_w}}" for c in range(COLS))
        inner_w = len(col_hdr) + 2
        top_border = "  +" + "-" * inner_w + "+"

        if wide:
            bottom_border = "  +----=EXIT=---+"
        else:
            bottom_border = "  +--=EXIT=-+"

        lines: list[str] = [f"    {col_hdr}", top_border]
        for r in range(ROWS):
            cells = " ".join(
                f"{(self._grid[r][c] or '.'):<{cell_w}}" for c in range(COLS)
            )
            lines.append(f"{r} | {cells} |")
        lines.append(bottom_border)

        summary = " ".join(
            f"{p.id}({p.h}x{p.w})@({p.r},{p.c})" for p in self.ordered_pieces()
        )
        lines.append(f"Pieces: {summary}")
        return "\n".join(lines)


def shortest_steps_bfs(
    game: KlotskiGame, *, deadline_mono: float | None = None
) -> int | None:
    """Compute exact minimum single-cell slide steps to put 'C' at (3, 1)."""
    if game.is_solved():
        return 0
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError("Klotski BFS exceeded deadline_mono.")

    start = canonicalize_state_bytes(game.to_state_bytes())
    dist: dict[bytes, int] = {start: 0}
    queue: deque[bytes] = deque([start])
    pops = 0

    while queue:
        if deadline_mono is not None and (pops & 511) == 0:
            if time.monotonic() > deadline_mono:
                raise TimeoutError("Klotski BFS exceeded deadline_mono.")
        pops += 1
        cur = queue.popleft()
        d = dist[cur]
        if cur[13] == CELL_C_TL:  # (3, 1) -> row 3 * 4 + col 1 = 13
            return d
        nd = d + 1
        for nb in neighbors_canonical_bytes(cur):
            cnb = canonicalize_state_bytes(nb)
            if cnb not in dist:
                dist[cnb] = nd
                queue.append(cnb)
    return None
