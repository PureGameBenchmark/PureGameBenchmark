"""Pure-Python 8x8 axis-locked sliding puzzle engine (rush_hour / game21)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ROWS = 8
COLS = 8
EXIT_ROW = 3
EXIT_COL = 6  # Target 'X' (length 2, H) wins when sitting at (3, 6) occupying (3, 6..7).
TARGET_ID = "X"
MIN_VEHICLES = 10
MAX_VEHICLES = 19
_BLOCKING_IDS = frozenset(chr(code) for code in range(ord("A"), ord("R") + 1))

DIRECTIONS: dict[str, tuple[int, int]] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}

_PAYLOAD_KEYS = frozenset({"rows", "cols", "exit_row", "vehicles"})
_VEHICLE_KEYS = frozenset({"id", "r", "c", "length", "orient"})


def is_int_not_bool(value: Any) -> bool:
    """Return True iff ``value`` is an exact non-boolean int."""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class Vehicle:
    """Immutable descriptor of a single axis-locked sliding piece."""

    id: str
    r: int
    c: int
    length: int
    orient: str  # "H" or "V"

    def cells(self) -> list[tuple[int, int]]:
        if self.orient == "H":
            return [(self.r, self.c + off) for off in range(self.length)]
        return [(self.r + off, self.c) for off in range(self.length)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "r": self.r,
            "c": self.c,
            "length": self.length,
            "orient": self.orient,
        }


def _parse_vehicles(
    raw_vehicles: Any,
    *,
    require_unsolved: bool,
) -> list[Vehicle]:
    if not isinstance(raw_vehicles, list):
        raise ValueError("payload['vehicles'] must be a list.")
    if not (MIN_VEHICLES <= len(raw_vehicles) <= MAX_VEHICLES):
        raise ValueError(
            f"Expected {MIN_VEHICLES}..{MAX_VEHICLES} vehicles, got {len(raw_vehicles)}."
        )

    parsed: list[Vehicle] = []
    seen_ids: set[str] = set()
    occupied: dict[tuple[int, int], str] = {}
    target: Vehicle | None = None

    for idx, item in enumerate(raw_vehicles):
        if not isinstance(item, dict):
            raise ValueError(f"vehicles[{idx}] must be a dict.")
        if set(item.keys()) != _VEHICLE_KEYS:
            raise ValueError(
                f"vehicles[{idx}] must have exact keys {sorted(_VEHICLE_KEYS)}, "
                f"got {sorted(item.keys())}."
            )

        vid = item["id"]
        if not isinstance(vid, str) or (vid != TARGET_ID and vid not in _BLOCKING_IDS):
            raise ValueError(
                f"vehicles[{idx}].id={vid!r} must be 'X' or a single uppercase letter A..R."
            )
        if vid in seen_ids:
            raise ValueError(f"Duplicate vehicle id {vid!r}.")
        seen_ids.add(vid)

        r = item["r"]
        c = item["c"]
        length = item["length"]
        orient = item["orient"]
        if not (is_int_not_bool(r) and is_int_not_bool(c) and is_int_not_bool(length)):
            raise ValueError(f"vehicles[{idx}] r, c, and length must be non-bool integers.")
        if orient not in ("H", "V"):
            raise ValueError(f"vehicles[{idx}].orient={orient!r} must be 'H' or 'V'.")
        if length not in (2, 3):
            raise ValueError(f"vehicles[{idx}].length={length!r} must be 2 or 3.")

        if not (0 <= r < ROWS and 0 <= c < COLS):
            raise ValueError(f"vehicles[{idx}] ({vid}) start ({r}, {c}) out of 8x8 bounds.")
        if orient == "H" and c + length > COLS:
            raise ValueError(f"vehicles[{idx}] ({vid}) extends past col {COLS - 1}.")
        if orient == "V" and r + length > ROWS:
            raise ValueError(f"vehicles[{idx}] ({vid}) extends past row {ROWS - 1}.")

        v = Vehicle(id=vid, r=r, c=c, length=length, orient=orient)
        for cell in v.cells():
            if cell in occupied:
                raise ValueError(
                    f"Vehicle {vid!r} overlaps {occupied[cell]!r} at cell {cell}."
                )
            occupied[cell] = vid

        if vid == TARGET_ID:
            target = v
        parsed.append(v)

    if target is None:
        raise ValueError("Missing required target vehicle 'X'.")
    if target.orient != "H" or target.length != 2 or target.r != EXIT_ROW:
        raise ValueError(
            f"Target vehicle 'X' must be orient='H', length=2, r={EXIT_ROW}; got {target}."
        )
    if require_unsolved:
        if not (0 <= target.c <= 5):
            raise ValueError(
                f"Initial target vehicle 'X' column must be in 0..5, got {target.c}."
            )
    elif not (0 <= target.c <= EXIT_COL):
        raise ValueError(f"Target vehicle 'X' column out of bounds: {target.c}.")

    for v in parsed:
        if v.id != TARGET_ID and v.orient == "H" and v.r == EXIT_ROW and v.c > target.c:
            raise ValueError(
                f"Horizontal blocking vehicle {v.id!r} cannot sit right of 'X' on exit row {EXIT_ROW}."
            )

    return parsed


def validate_payload(payload: Any, *, require_unsolved: bool = True) -> list[Vehicle]:
    """Validate a rush_hour puzzle payload dict and return parsed Vehicles."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict.")
    if set(payload.keys()) != _PAYLOAD_KEYS:
        raise ValueError(
            f"payload must have exact keys {sorted(_PAYLOAD_KEYS)}, got {sorted(payload.keys())}."
        )
    rows = payload["rows"]
    cols = payload["cols"]
    exit_row = payload["exit_row"]
    if not (is_int_not_bool(rows) and is_int_not_bool(cols) and is_int_not_bool(exit_row)):
        raise ValueError("payload rows, cols, and exit_row must be non-bool integers.")
    if rows != ROWS or cols != COLS or exit_row != EXIT_ROW:
        raise ValueError(
            f"Expected fixed {ROWS}x{COLS} board with exit_row={EXIT_ROW}, "
            f"got {rows}x{cols} with exit_row={exit_row}."
        )
    return _parse_vehicles(payload["vehicles"], require_unsolved=require_unsolved)


def _vehicle_sort_key(vid: str) -> tuple[int, str]:
    return (0, "") if vid == TARGET_ID else (1, vid)


class RushHourGame:
    """Mutable 8x8 axis-locked sliding board state."""

    def __init__(
        self,
        vehicles: list[dict[str, Any]] | list[Vehicle],
        *,
        require_unsolved: bool = False,
    ) -> None:
        if vehicles and isinstance(vehicles[0], Vehicle):
            raw = [v.to_dict() for v in vehicles]  # type: ignore[union-attr]
        else:
            raw = list(vehicles)  # type: ignore[arg-type]
        parsed = _parse_vehicles(raw, require_unsolved=require_unsolved)
        self.rows = ROWS
        self.cols = COLS
        self.exit_row = EXIT_ROW
        self._vehicles: dict[str, Vehicle] = {v.id: v for v in parsed}
        self._grid: list[list[str | None]] = [
            [None for _ in range(COLS)] for _ in range(ROWS)
        ]
        for v in parsed:
            for r, c in v.cells():
                self._grid[r][c] = v.id

    @property
    def vehicles(self) -> dict[str, Vehicle]:
        return self._vehicles

    def ordered_vehicles(self) -> list[Vehicle]:
        return sorted(self._vehicles.values(), key=lambda v: _vehicle_sort_key(v.id))

    def is_solved(self) -> bool:
        target = self._vehicles[TARGET_ID]
        return target.r == EXIT_ROW and target.c == EXIT_COL

    def is_on_axis(self, piece_id: str, direction: str) -> bool:
        v = self._vehicles[piece_id]
        if v.orient == "H":
            return direction in ("L", "R")
        return direction in ("U", "D")

    def validate_slide(self, piece_id: str, direction: str, steps: int) -> str | None:
        """Return an error string if sliding ``piece_id`` by ``steps`` in ``direction`` fails."""
        v = self._vehicles[piece_id]
        if not self.is_on_axis(piece_id, direction):
            return f"piece {piece_id!r} ({v.orient}) cannot move {direction!r}."
        dr, dc = DIRECTIONS[direction]
        for step in range(1, steps + 1):
            nr = v.r + dr * step
            nc = v.c + dc * step
            if direction == "L":
                check_r, check_c = nr, nc
            elif direction == "R":
                check_r, check_c = nr, nc + v.length - 1
            elif direction == "U":
                check_r, check_c = nr, nc
            else:  # "D"
                check_r, check_c = nr + v.length - 1, nc
            if not (0 <= check_r < ROWS and 0 <= check_c < COLS):
                return f"goes out of bounds at step {step} ({check_r}, {check_c})."
            occupant = self._grid[check_r][check_c]
            if occupant is not None and occupant != piece_id:
                return f"blocked by piece {occupant!r} at ({check_r}, {check_c})."
        return None

    def apply_slide(
        self, piece_id: str, direction: str, steps: int
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Execute a validated whole slide and return ``(from_rc, to_rc)``."""
        v = self._vehicles[piece_id]
        dr, dc = DIRECTIONS[direction]
        for r, c in v.cells():
            self._grid[r][c] = None
        new_v = Vehicle(
            id=v.id,
            r=v.r + dr * steps,
            c=v.c + dc * steps,
            length=v.length,
            orient=v.orient,
        )
        self._vehicles[piece_id] = new_v
        for r, c in new_v.cells():
            self._grid[r][c] = piece_id
        return (v.r, v.c), (new_v.r, new_v.c)

    def render_ascii(self) -> str:
        """Render pure 8x8 board state with r0..r7, c0..c7, EXIT marker, and piece legend."""
        lines: list[str] = []
        lines.append("    " + " ".join(f"c{c}" for c in range(COLS)))
        lines.append("   +" + "-" * (COLS * 3) + "+")
        for r in range(ROWS):
            row_cells = " ".join(
                f" {self._grid[r][c] or '.'}" for c in range(COLS)
            )
            suffix = " => EXIT" if r == EXIT_ROW else ""
            lines.append(f"r{r} |{row_cells} |{suffix}")
        lines.append("   +" + "-" * (COLS * 3) + "+")
        legend = " ".join(
            f"{v.id}({v.orient},{v.length})@({v.r},{v.c})"
            for v in self.ordered_vehicles()
        )
        lines.append(f"Pieces: {legend}")
        return "\n".join(lines)
