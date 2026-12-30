"""Pure Python stdlib Black Box laser physics, state machine, and fingerprinting."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib
import json
from typing import Any


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_coord(r: Any, c: Any, rows: int, cols: int) -> tuple[int, int]:
    """Validate a 0-indexed board coordinate ``(r, c)`` without accepting bools."""
    if not _is_int_not_bool(r) or not (0 <= r < rows):
        raise ValueError(f"Row index out of range 0..{rows - 1}: {r!r}")
    if not _is_int_not_bool(c) or not (0 <= c < cols):
        raise ValueError(f"Column index out of range 0..{cols - 1}: {c!r}")
    return r, c


def validate_atoms(
    rows: Any,
    cols: Any,
    atoms: Any,
    *,
    expected_count: int | None = None,
) -> list[list[int]]:
    """Validate grid dimensions and distinct in-bounds atom coordinates."""
    if not _is_int_not_bool(rows) or rows < 1:
        raise ValueError(f"rows must be a positive integer, got {rows!r}")
    if not _is_int_not_bool(cols) or cols < 1:
        raise ValueError(f"cols must be a positive integer, got {cols!r}")
    if not isinstance(atoms, Sequence) or isinstance(atoms, (str, bytes)):
        raise ValueError("atoms must be a list of [r, c] coordinates.")

    seen: set[tuple[int, int]] = set()
    normalized: list[tuple[int, int]] = []
    for idx, item in enumerate(atoms):
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
            raise ValueError(f"atoms[{idx}] must be a 2-element [r, c] coordinate.")
        ar, ac = check_coord(item[0], item[1], rows, cols)
        coord = (ar, ac)
        if coord in seen:
            raise ValueError(f"Duplicate atom coordinate at {coord}.")
        seen.add(coord)
        normalized.append(coord)

    if expected_count is not None and len(normalized) != expected_count:
        raise ValueError(
            f"Expected exactly {expected_count} atom(s), got {len(normalized)}."
        )

    normalized.sort()
    return [[r, c] for r, c in normalized]


def compute_board_fingerprint(atoms: Sequence[Sequence[int]]) -> str:
    """Compute a non-leaking salted SHA-256 fingerprint of sorted atom coordinates."""
    normalized = sorted([int(cell[0]), int(cell[1])] for cell in atoms)
    canonical = json.dumps(normalized, separators=(",", ":"))
    return hashlib.sha256(f"blackbox-board-v1:{canonical}".encode("utf-8")).hexdigest()


def all_ports(rows: int, cols: int) -> list[str]:
    """Return all border port names in canonical T, B, L, R order."""
    return (
        [f"T{c}" for c in range(cols)]
        + [f"B{c}" for c in range(cols)]
        + [f"L{r}" for r in range(rows)]
        + [f"R{r}" for r in range(rows)]
    )


def parse_port(port: Any, rows: int, cols: int) -> tuple[str, int, int, int, int]:
    """Parse a border port string into ``(canon_port, entry_r, entry_c, dr, dc)``."""
    if not isinstance(port, str):
        raise ValueError(f"Port must be a string, got {type(port).__name__}.")
    raw = port.strip().upper()
    if len(raw) < 2 or raw[0] not in ("T", "B", "L", "R"):
        raise ValueError(
            f"Invalid port {port!r}; expected T0..T{cols - 1}, B0..B{cols - 1}, "
            f"L0..L{rows - 1}, or R0..R{rows - 1}."
        )
    edge = raw[0]
    idx_str = raw[1:]
    if not (idx_str.isascii() and idx_str.isdigit()):
        raise ValueError(f"Invalid port index in {port!r}.")
    if len(idx_str) > 1 and idx_str.startswith("0"):
        raise ValueError(f"Leading zeros are not allowed in port {port!r}.")
    idx = int(idx_str)

    if edge == "T":
        if not (0 <= idx < cols):
            raise ValueError(f"Top port index out of range 0..{cols - 1}: {port!r}")
        return f"T{idx}", -1, idx, 1, 0
    if edge == "B":
        if not (0 <= idx < cols):
            raise ValueError(f"Bottom port index out of range 0..{cols - 1}: {port!r}")
        return f"B{idx}", rows, idx, -1, 0
    if edge == "L":
        if not (0 <= idx < rows):
            raise ValueError(f"Left port index out of range 0..{rows - 1}: {port!r}")
        return f"L{idx}", idx, -1, 0, 1
    if not (0 <= idx < rows):
        raise ValueError(f"Right port index out of range 0..{rows - 1}: {port!r}")
    return f"R{idx}", idx, cols, 0, -1


def opposite_port(port: str, rows: int, cols: int) -> str:
    """Return the straight-across border port opposite ``port``."""
    canon, _, _, _, _ = parse_port(port, rows, cols)
    edge, idx = canon[0], canon[1:]
    if edge == "T":
        return f"B{idx}"
    if edge == "B":
        return f"T{idx}"
    if edge == "L":
        return f"R{idx}"
    return f"L{idx}"


def _exit_port_name(r: int, c: int, dr: int, dc: int) -> str:
    if dr == -1:
        return f"T{c}"
    if dr == 1:
        return f"B{c}"
    if dc == -1:
        return f"L{r}"
    return f"R{r}"


@dataclass(frozen=True)
class RayTrace:
    """Deterministic trace outcome and ordered grid/port path of a single laser ray."""

    port: str
    result: str
    exit_port: str | None
    path: list[list[int]]


def trace_ray(
    rows: int,
    cols: int,
    atoms: Iterable[Sequence[int]] | set[tuple[int, int]],
    port: str,
) -> RayTrace:
    """Trace a Black Box laser beam fired into ``port`` under exact classic physics."""
    canon_port, r, c, dr, dc = parse_port(port, rows, cols)
    atom_set: set[tuple[int, int]] = {(int(item[0]), int(item[1])) for item in atoms}
    path: list[list[int]] = [[r, c]]

    # 1. Direct hit check FIRST (even at entry border cell).
    nr, nc = r + dr, c + dc
    if (nr, nc) in atom_set:
        path.append([nr, nc])
        return RayTrace(port=canon_port, result="HIT", exit_port=None, path=path)

    # 2. Edge reflection check while still outside the box.
    lr, lc = -dc, dr
    rr, rc = dc, -dr
    if (nr + lr, nc + lc) in atom_set or (nr + rr, nc + rc) in atom_set:
        return RayTrace(port=canon_port, result="REFLECT", exit_port=None, path=path)

    # 3. Step inside box and trace until exit, hit, or cycle guard.
    r, c = nr, nc
    path.append([r, c])
    visited: set[tuple[int, int, int, int]] = set()

    while True:
        state = (r, c, dr, dc)
        if state in visited:
            return RayTrace(port=canon_port, result="REFLECT", exit_port=None, path=path)
        visited.add(state)

        nr, nc = r + dr, c + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            out_port = _exit_port_name(r, c, dr, dc)
            path.append([nr, nc])
            if out_port == canon_port:
                return RayTrace(port=canon_port, result="REFLECT", exit_port=None, path=path)
            return RayTrace(
                port=canon_port,
                result=f"EXIT:{out_port}",
                exit_port=out_port,
                path=path,
            )

        if (nr, nc) in atom_set:
            path.append([nr, nc])
            return RayTrace(port=canon_port, result="HIT", exit_port=None, path=path)

        lr, lc = -dc, dr
        rr, rc = dc, -dr
        hit_left = (nr + lr, nc + lc) in atom_set
        hit_right = (nr + rr, nc + rc) in atom_set

        if hit_left and hit_right:
            # Both diagonals blocked -> 180-degree bounce; re-check in place.
            dr, dc = -dr, -dc
        elif hit_left:
            # Front-left blocked -> turn 90 degrees right; re-check in place.
            dr, dc = rr, rc
        elif hit_right:
            # Front-right blocked -> turn 90 degrees left; re-check in place.
            dr, dc = lr, lc
        else:
            r, c = nr, nc
            path.append([r, c])


def all_port_signature(
    rows: int,
    cols: int,
    atoms: Iterable[Sequence[int]] | set[tuple[int, int]],
) -> dict[str, str]:
    """Compute the full border-port laser outcome mapping for observational equivalence."""
    atom_set = {(int(item[0]), int(item[1])) for item in atoms}
    return {
        port: trace_ray(rows, cols, atom_set, port).result
        for port in all_ports(rows, cols)
    }


def count_non_trivial_outcomes(
    rows: int, cols: int, sig: dict[str, str]
) -> tuple[int, int, int, int]:
    """Return ``(non_trivial, hits, reflects, detours)`` across all border ports."""
    hits = 0
    reflects = 0
    detours = 0
    for port, outcome in sig.items():
        if outcome == "HIT":
            hits += 1
        elif outcome == "REFLECT":
            reflects += 1
        elif outcome.startswith("EXIT:"):
            exit_p = outcome.split(":", 1)[1]
            if exit_p != opposite_port(port, rows, cols):
                detours += 1
    return hits + reflects + detours, hits, reflects, detours


class BlackBoxGame:
    """Stateful Black Box game keeping true atoms and ray paths strictly private."""

    def __init__(
        self,
        rows: int,
        cols: int,
        atoms: Sequence[Sequence[int]],
        *,
        max_rays: int,
    ) -> None:
        if not _is_int_not_bool(max_rays) or max_rays < 1:
            raise ValueError(f"max_rays must be a positive integer, got {max_rays!r}")
        sorted_atoms = validate_atoms(rows, cols, atoms)
        self._rows = int(rows)
        self._cols = int(cols)
        self._atoms = sorted_atoms
        self._atom_set = {(r, c) for r, c in sorted_atoms}
        self._atom_count = len(sorted_atoms)
        self._max_rays = int(max_rays)
        self._true_signature = all_port_signature(self._rows, self._cols, self._atom_set)

        self._guesses: set[tuple[int, int]] = set()
        self._fired_rays: list[dict[str, Any]] = []
        self._fired_by_port: dict[str, dict[str, Any]] = {}
        self._port_marks: dict[str, dict[str, Any]] = {}
        self._next_detour_id = 1

        self._submitted_atoms: list[list[int]] | None = None
        self._solved = False
        self._failed = False
        self._exact_match: bool | None = None

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def atom_count(self) -> int:
        return self._atom_count

    @property
    def max_rays(self) -> int:
        return self._max_rays

    @property
    def rays_used(self) -> int:
        return len(self._fired_by_port)

    @property
    def remaining_rays(self) -> int:
        return max(0, self._max_rays - len(self._fired_by_port))

    @property
    def guesses(self) -> list[list[int]]:
        return [[r, c] for r, c in sorted(self._guesses)]

    @property
    def guesses_count(self) -> int:
        return len(self._guesses)

    @property
    def submitted_atoms(self) -> list[list[int]] | None:
        if self._submitted_atoms is None:
            return None
        return [list(coord) for coord in self._submitted_atoms]

    @property
    def exact_match(self) -> bool | None:
        return self._exact_match

    def is_solved(self) -> bool:
        return self._solved

    def is_failed(self) -> bool:
        return self._failed

    def is_terminal(self) -> bool:
        return self._solved or self._failed

    def is_port_fired(self, port: str) -> bool:
        canon, _, _, _, _ = parse_port(port, self._rows, self._cols)
        return canon in self._fired_by_port

    def is_guessed(self, r: int, c: int) -> bool:
        return (r, c) in self._guesses

    def has_atom_secret(self, r: int, c: int) -> bool:
        """Private helper used ONLY by secret-enabled renderers/truth inspection."""
        return (r, c) in self._atom_set

    def secret_atoms(self) -> list[list[int]]:
        """Return sorted secret atom coordinates (ONLY for truth/reveal_secret=True)."""
        return [list(coord) for coord in self._atoms]

    def secret_ray_paths(self) -> list[dict[str, Any]]:
        """Return fired rays with full interior path (ONLY for reveal_secret=True)."""
        return [
            {
                "port": rec["port"],
                "result": rec["result"],
                "exit_port": rec["exit_port"],
                "detour_id": rec["detour_id"],
                "path": [list(pt) for pt in rec["path"]],
            }
            for rec in self._fired_rays
        ]

    def public_rays(self) -> list[dict[str, Any]]:
        """Return fired rays WITHOUT internal paths or atom coordinates."""
        return [
            {
                "port": rec["port"],
                "result": rec["result"],
                "exit_port": rec["exit_port"],
                "detour_id": rec["detour_id"],
            }
            for rec in self._fired_rays
        ]

    def public_port_marks(self) -> dict[str, dict[str, Any]]:
        """Return public port outcome annotations in canonical port order."""
        ordered: dict[str, dict[str, Any]] = {}
        for port in all_ports(self._rows, self._cols):
            mark = self._port_marks.get(port)
            if mark is not None:
                ordered[port] = dict(mark)
        return ordered

    def port_marker_label(self, port: str) -> str:
        """Return compact board marker label ('H', 'R', detour int str, or '.')."""
        mark = self._port_marks.get(port)
        if mark is None:
            return "."
        return str(mark["label"])

    def fire_port(self, port: str) -> tuple[dict[str, Any], bool]:
        """Fire a laser at ``port`` (or return cached outcome without spending budget)."""
        if self.is_terminal():
            raise RuntimeError("Game has already ended.")
        canon, _, _, _, _ = parse_port(port, self._rows, self._cols)
        existing = self._fired_by_port.get(canon)
        if existing is not None:
            return (
                {
                    "port": existing["port"],
                    "result": existing["result"],
                    "exit_port": existing["exit_port"],
                    "detour_id": existing["detour_id"],
                },
                True,
            )

        if self.rays_used >= self._max_rays:
            raise ValueError(
                f"Ray budget exhausted ({self.rays_used}/{self._max_rays})."
            )

        traced = trace_ray(self._rows, self._cols, self._atom_set, canon)
        detour_id: int | None = None
        if traced.result == "HIT":
            self._port_marks[canon] = {
                "outcome": "HIT",
                "label": "H",
                "detour_id": None,
                "exit_port": None,
            }
        elif traced.result == "REFLECT":
            self._port_marks[canon] = {
                "outcome": "REFLECT",
                "label": "R",
                "detour_id": None,
                "exit_port": None,
            }
        else:
            assert traced.exit_port is not None
            prior_mark = self._port_marks.get(canon) or self._port_marks.get(traced.exit_port)
            if prior_mark is not None and prior_mark.get("detour_id") is not None:
                detour_id = int(prior_mark["detour_id"])
            else:
                detour_id = self._next_detour_id
                self._next_detour_id += 1
            label = str(detour_id)
            self._port_marks[canon] = {
                "outcome": f"EXIT:{traced.exit_port}",
                "label": label,
                "detour_id": detour_id,
                "exit_port": traced.exit_port,
            }
            self._port_marks[traced.exit_port] = {
                "outcome": f"EXIT:{canon}",
                "label": label,
                "detour_id": detour_id,
                "exit_port": canon,
            }

        internal_rec = {
            "port": traced.port,
            "result": traced.result,
            "exit_port": traced.exit_port,
            "detour_id": detour_id,
            "path": [list(pt) for pt in traced.path],
        }
        self._fired_rays.append(internal_rec)
        self._fired_by_port[canon] = internal_rec
        return (
            {
                "port": traced.port,
                "result": traced.result,
                "exit_port": traced.exit_port,
                "detour_id": detour_id,
            },
            False,
        )

    def toggle_guess(self, r: Any, c: Any) -> bool:
        """Toggle draft atom marker at ``(r, c)``; returns True if now marked."""
        if self.is_terminal():
            raise RuntimeError("Game has already ended.")
        coord = check_coord(r, c, self._rows, self._cols)
        if coord in self._guesses:
            self._guesses.remove(coord)
            return False
        self._guesses.add(coord)
        return True

    def submit(self, atoms: Any) -> tuple[bool, bool]:
        """Single-shot terminal evaluation using observational equivalence."""
        if self.is_terminal():
            raise RuntimeError("Game has already ended.")
        validated = validate_atoms(
            self._rows, self._cols, atoms, expected_count=self._atom_count
        )
        submitted_sig = all_port_signature(self._rows, self._cols, validated)
        exact = validated == self._atoms
        solved = submitted_sig == self._true_signature

        self._submitted_atoms = validated
        self._exact_match = exact
        self._solved = solved
        self._failed = not solved
        return solved, exact
