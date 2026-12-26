"""Core engine, payload validator, and exact canonical BFS solver for atomix (game20)."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import time
from typing import Any

VALID_KINDS: frozenset[str] = frozenset({"A", "B", "C", "D"})
BOND_ORDER: str = "NESW"
BOND_DELTAS: dict[str, tuple[int, int]] = {
    "N": (-1, 0),
    "E": (0, 1),
    "S": (1, 0),
    "W": (0, -1),
}
BOND_OPPOSITE: dict[str, str] = {"N": "S", "E": "W", "S": "N", "W": "E"}

DIRECTIONS: dict[str, tuple[int, int]] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}
DIR_LIST: tuple[str, ...] = ("U", "D", "L", "R")
DIR_DELTAS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIR_OPP: tuple[int, ...] = (1, 0, 3, 2)


def is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def canonical_bonds(bonds: str) -> str:
    return "".join(ch for ch in BOND_ORDER if ch in bonds)


def _is_valid_canonical_bonds(bonds: Any) -> bool:
    if not isinstance(bonds, str) or not bonds:
        return False
    if any(ch not in BOND_DELTAS for ch in bonds):
        return False
    return len(set(bonds)) == len(bonds) and bonds == canonical_bonds(bonds)


def validate_payload(payload: Any) -> list[str]:
    """Validate all atomix payload invariants and return a list of error strings."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["payload must be a dict."]

    rows = payload.get("rows")
    cols = payload.get("cols")
    walls = payload.get("walls")
    pieces = payload.get("pieces")
    target = payload.get("target")

    if not is_strict_int(rows) or not is_strict_int(cols) or rows < 3 or cols < 3:
        return ["rows and cols must be integers >= 3."]

    if not isinstance(walls, list) or len(walls) != rows:
        return [f"walls must be a list of {rows} strings."]
    for r, row_str in enumerate(walls):
        if not isinstance(row_str, str) or len(row_str) != cols:
            return [f"walls[{r}] must be a string of length {cols}."]
        if any(ch not in ("#", ".") for ch in row_str):
            return [f"walls[{r}] contains invalid tile character; only '#' and '.' allowed."]

    for c in range(cols):
        if walls[0][c] != "#" or walls[rows - 1][c] != "#":
            errors.append("Outer perimeter walls must be '#'.")
            break
    else:
        for r in range(rows):
            if walls[r][0] != "#" or walls[r][cols - 1] != "#":
                errors.append("Outer perimeter walls must be '#'.")
                break

    if not isinstance(pieces, list) or not pieces:
        errors.append("pieces must be a non-empty list.")
        return errors

    expected_ids = [f"P{i}" for i in range(1, len(pieces) + 1)]
    seen_ids: set[str] = set()
    seen_pos: set[tuple[int, int]] = set()
    piece_classes: Counter[tuple[str, str]] = Counter()

    for idx, p in enumerate(pieces):
        if not isinstance(p, dict):
            errors.append(f"pieces[{idx}] must be an object.")
            continue
        pid = p.get("id")
        kind = p.get("kind")
        bonds = p.get("bonds")
        pr = p.get("r")
        pc = p.get("c")

        if not isinstance(pid, str) or pid not in expected_ids or pid in seen_ids:
            errors.append(f"pieces[{idx}] has invalid or duplicate id {pid!r}; expected {expected_ids}.")
        else:
            seen_ids.add(pid)
        if not isinstance(kind, str) or kind not in VALID_KINDS:
            errors.append(f"pieces[{idx}] has invalid kind {kind!r}.")
        if not _is_valid_canonical_bonds(bonds):
            errors.append(f"pieces[{idx}] has invalid non-canonical bonds {bonds!r}.")
        if not is_strict_int(pr) or not is_strict_int(pc):
            errors.append(f"pieces[{idx}] coordinates must be integers.")
        elif not (0 <= pr < rows and 0 <= pc < cols) or walls[pr][pc] != ".":
            errors.append(f"pieces[{idx}] at ({pr}, {pc}) must be on in-bounds open floor '.'.")
        elif (pr, pc) in seen_pos:
            errors.append(f"pieces[{idx}] has duplicate position ({pr}, {pc}).")
        else:
            seen_pos.add((pr, pc))
        if isinstance(kind, str) and isinstance(bonds, str):
            piece_classes[(kind, bonds)] += 1

    if not isinstance(target, list) or len(target) != len(pieces):
        errors.append("target must be a list with the same length as pieces.")
        return errors

    target_by_pos: dict[tuple[int, int], tuple[str, str]] = {}
    target_classes: Counter[tuple[str, str]] = Counter()
    drs: list[int] = []
    dcs: list[int] = []

    for idx, t in enumerate(target):
        if not isinstance(t, dict):
            errors.append(f"target[{idx}] must be an object.")
            continue
        kind = t.get("kind")
        bonds = t.get("bonds")
        dr = t.get("dr")
        dc = t.get("dc")
        if not isinstance(kind, str) or kind not in VALID_KINDS:
            errors.append(f"target[{idx}] has invalid kind {kind!r}.")
        if not _is_valid_canonical_bonds(bonds):
            errors.append(f"target[{idx}] has invalid non-canonical bonds {bonds!r}.")
        if not is_strict_int(dr) or not is_strict_int(dc):
            errors.append(f"target[{idx}] offsets must be integers.")
            continue
        drs.append(dr)
        dcs.append(dc)
        if (dr, dc) in target_by_pos:
            errors.append(f"target[{idx}] has duplicate offset ({dr}, {dc}).")
        else:
            target_by_pos[(dr, dc)] = (str(kind), str(bonds))
        if isinstance(kind, str) and isinstance(bonds, str):
            target_classes[(kind, bonds)] += 1

    if drs and (min(drs) != 0 or min(dcs) != 0):
        errors.append("target must be normalized with min(dr) == 0 and min(dc) == 0.")

    if piece_classes != target_classes:
        errors.append("target (kind, bonds) multiset does not match pieces.")

    if len(target_by_pos) == len(target) and target_by_pos:
        # 4-neighbor connectivity check
        start = next(iter(target_by_pos))
        visited = {start}
        queue = deque([start])
        while queue:
            cr, cc = queue.popleft()
            for dd_r, dd_c in BOND_DELTAS.values():
                nxt = (cr + dd_r, cc + dd_c)
                if nxt in target_by_pos and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        if len(visited) != len(target_by_pos):
            errors.append("target must form a single connected component.")

        # Reciprocal bond connector check
        for (cr, cc), (_, bonds) in target_by_pos.items():
            if not _is_valid_canonical_bonds(bonds):
                continue
            for d_ch, (dd_r, dd_c) in BOND_DELTAS.items():
                nbr_pos = (cr + dd_r, cc + dd_c)
                nbr = target_by_pos.get(nbr_pos)
                has_bond = d_ch in bonds
                nbr_has_opp = nbr is not None and BOND_OPPOSITE[d_ch] in nbr[1]
                if has_bond and not nbr_has_opp:
                    errors.append(
                        f"target node at ({cr}, {cc}) has dangling or non-reciprocal bond {d_ch!r}."
                    )
                elif (not has_bond) and nbr is not None and nbr_has_opp:
                    errors.append(
                        f"target node at ({cr}, {cc}) missing reciprocal bond {d_ch!r} to {nbr_pos}."
                    )

    return errors


def compute_matched_count(
    walls: list[str],
    pieces: list[dict[str, Any]],
    target: list[dict[str, Any]],
) -> int:
    """Return max matching (kind, bonds) count over valid all-floor target translations."""
    rows = len(walls)
    cols = len(walls[0]) if rows else 0
    if not target or not pieces:
        return 0
    max_dr = max(t["dr"] for t in target)
    max_dc = max(t["dc"] for t in target)
    if max_dr >= rows or max_dc >= cols:
        return 0

    piece_map = {(p["r"], p["c"]): (p["kind"], p["bonds"]) for p in pieces}
    target_items = [(t["dr"], t["dc"], t["kind"], t["bonds"]) for t in target]
    best = 0
    for ar in range(rows - max_dr):
        for ac in range(cols - max_dc):
            valid_anchor = True
            matched = 0
            for dr, dc, kind, bonds in target_items:
                nr, nc = ar + dr, ac + dc
                if walls[nr][nc] != ".":
                    valid_anchor = False
                    break
                if piece_map.get((nr, nc)) == (kind, bonds):
                    matched += 1
            if valid_anchor and matched > best:
                best = matched
    return best


@dataclass(frozen=True)
class SlideResult:
    piece: str
    direction: str
    moved: bool
    from_pos: tuple[int, int]
    to_pos: tuple[int, int]
    distance: int
    obstacle: str | None


class AtomixGame:
    """Stateful atomix board supporting continuous slides and O(k) win detection."""

    def __init__(self, payload: dict[str, Any]) -> None:
        errs = validate_payload(payload)
        if errs:
            raise ValueError(f"Invalid atomix payload: {'; '.join(errs)}")
        self.rows: int = payload["rows"]
        self.cols: int = payload["cols"]
        self.walls: tuple[str, ...] = tuple(payload["walls"])
        self.target: tuple[dict[str, Any], ...] = tuple(dict(t) for t in payload["target"])
        self._target_sig: frozenset[tuple[int, int, str, str]] = frozenset(
            (t["dr"], t["dc"], t["kind"], t["bonds"]) for t in self.target
        )
        self._initial_pieces: tuple[dict[str, Any], ...] = tuple(
            dict(p) for p in payload["pieces"]
        )
        self.pieces: list[dict[str, Any]] = [dict(p) for p in self._initial_pieces]
        self._by_id: dict[str, dict[str, Any]] = {p["id"]: p for p in self.pieces}
        self._occ: dict[tuple[int, int], str] = {
            (p["r"], p["c"]): p["id"] for p in self.pieces
        }

    def restart(self) -> None:
        self.pieces = [dict(p) for p in self._initial_pieces]
        self._by_id = {p["id"]: p for p in self.pieces}
        self._occ = {(p["r"], p["c"]): p["id"] for p in self.pieces}

    def piece_ids(self) -> tuple[str, ...]:
        return tuple(p["id"] for p in self.pieces)

    def slide(self, piece_id: str, direction: str) -> SlideResult:
        if piece_id not in self._by_id:
            raise ValueError(f"Unknown piece {piece_id!r}.")
        if direction not in DIRECTIONS:
            raise ValueError(f"Invalid direction {direction!r}.")
        p = self._by_id[piece_id]
        dr, dc = DIRECTIONS[direction]
        fr, fc = p["r"], p["c"]
        cr, cc = fr, fc
        obstacle: str | None = None
        while True:
            nr, nc = cr + dr, cc + dc
            if self.walls[nr][nc] == "#":
                obstacle = "wall"
                break
            blocker = self._occ.get((nr, nc))
            if blocker is not None:
                obstacle = blocker
                break
            cr, cc = nr, nc

        dist = abs(cr - fr) + abs(cc - fc)
        if dist == 0:
            return SlideResult(
                piece=piece_id,
                direction=direction,
                moved=False,
                from_pos=(fr, fc),
                to_pos=(fr, fc),
                distance=0,
                obstacle=obstacle,
            )

        del self._occ[(fr, fc)]
        p["r"] = cr
        p["c"] = cc
        self._occ[(cr, cc)] = piece_id
        return SlideResult(
            piece=piece_id,
            direction=direction,
            moved=True,
            from_pos=(fr, fc),
            to_pos=(cr, cc),
            distance=dist,
            obstacle=None,
        )

    def is_solved(self) -> bool:
        min_r = min(p["r"] for p in self.pieces)
        min_c = min(p["c"] for p in self.pieces)
        cur = frozenset(
            (p["r"] - min_r, p["c"] - min_c, p["kind"], p["bonds"])
            for p in self.pieces
        )
        return cur == self._target_sig

    def matched_count(self) -> int:
        return compute_matched_count(list(self.walls), self.pieces, list(self.target))

    def state_pieces(self) -> list[dict[str, Any]]:
        return [dict(p) for p in self.pieces]


class SearchBoard:
    """Compact flat-cell representation for exact canonical forward and reverse BFS."""

    def __init__(
        self,
        walls: list[str] | tuple[str, ...],
        target: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    ) -> None:
        self.rows = len(walls)
        self.cols = len(walls[0])
        self.walls = tuple(walls)
        self.target = tuple(target)

        cell_to_idx: dict[tuple[int, int], int] = {}
        idx_to_cell: list[tuple[int, int]] = []
        for r in range(self.rows):
            for c in range(self.cols):
                if walls[r][c] == ".":
                    cell_to_idx[(r, c)] = len(idx_to_cell)
                    idx_to_cell.append((r, c))

        self.cell_to_idx = cell_to_idx
        self.idx_to_cell = tuple(idx_to_cell)
        self.num_cells = len(idx_to_cell)

        # Group target nodes by sorted equivalence class (kind, bonds).
        classes: dict[tuple[str, str], list[tuple[int, int]]] = {}
        for t in target:
            key = (t["kind"], t["bonds"])
            classes.setdefault(key, []).append((t["dr"], t["dc"]))
        sorted_keys = sorted(classes)
        self.class_keys: tuple[tuple[str, str], ...] = tuple(sorted_keys)

        slices: list[tuple[int, int]] = []
        piece_cls: list[int] = []
        offset = 0
        for cls_idx, key in enumerate(sorted_keys):
            count = len(classes[key])
            slices.append((offset, offset + count))
            piece_cls.extend([cls_idx] * count)
            offset += count
        self.cls_slices: tuple[tuple[int, int], ...] = tuple(slices)
        self.piece_cls: tuple[int, ...] = tuple(piece_cls)
        self.num_pieces = offset

        # Precompute neighbor index (-1 for wall) and sliding rays per direction.
        nbr: list[list[int]] = [[-1] * 4 for _ in range(self.num_cells)]
        rays: list[list[tuple[int, ...]]] = [[() for _ in range(4)] for _ in range(self.num_cells)]
        for f, (r, c) in enumerate(idx_to_cell):
            for d_idx, (dr, dc) in enumerate(DIR_DELTAS):
                nr, nc = r + dr, c + dc
                nbr[f][d_idx] = cell_to_idx.get((nr, nc), -1)
                step_cells: list[int] = []
                cr, cc = nr, nc
                while (cr, cc) in cell_to_idx:
                    step_cells.append(cell_to_idx[(cr, cc)])
                    cr += dr
                    cc += dc
                rays[f][d_idx] = tuple(step_cells)
        self.nbr: tuple[tuple[int, ...], ...] = tuple(tuple(row) for row in nbr)
        self.rays: tuple[tuple[tuple[int, ...], ...], ...] = tuple(
            tuple(row) for row in rays
        )

        # Precompute all valid floor translations of target as canonical goal states.
        max_dr = max(t["dr"] for t in target)
        max_dc = max(t["dc"] for t in target)
        goals: list[tuple[int, ...]] = []
        for ar in range(self.rows - max_dr):
            for ac in range(self.cols - max_dc):
                coords: list[int] = []
                ok = True
                for key in sorted_keys:
                    cls_cells: list[int] = []
                    for dr, dc in classes[key]:
                        idx = cell_to_idx.get((ar + dr, ac + dc))
                        if idx is None:
                            ok = False
                            break
                        cls_cells.append(idx)
                    if not ok:
                        break
                    cls_cells.sort()
                    coords.extend(cls_cells)
                if ok:
                    goals.append(tuple(coords))
        goals.sort()
        self.goal_states: tuple[tuple[int, ...], ...] = tuple(dict.fromkeys(goals))
        self.goal_set: frozenset[tuple[int, ...]] = frozenset(self.goal_states)

    def canonicalize_pieces(self, pieces: list[dict[str, Any]]) -> tuple[int, ...]:
        buckets: dict[tuple[str, str], list[int]] = {k: [] for k in self.class_keys}
        for p in pieces:
            buckets[(p["kind"], p["bonds"])].append(self.cell_to_idx[(p["r"], p["c"])])
        coords: list[int] = []
        for k in self.class_keys:
            b = buckets[k]
            b.sort()
            coords.extend(b)
        return tuple(coords)

    def _replace_and_sort(
        self, state: tuple[int, ...], piece_idx: int, new_cell: int
    ) -> tuple[int, ...]:
        lo, hi = self.cls_slices[self.piece_cls[piece_idx]]
        if hi - lo == 1:
            lst = list(state)
            lst[piece_idx] = new_cell
            return tuple(lst)
        lst = list(state)
        lst[piece_idx] = new_cell
        sub = lst[lo:hi]
        sub.sort()
        lst[lo:hi] = sub
        return tuple(lst)

    def forward_neighbors(
        self, state: tuple[int, ...]
    ) -> list[tuple[tuple[int, ...], int, int, int]]:
        """Yield (next_state, from_cell, to_cell, dir_idx) for all valid slides."""
        occ = 0
        for cell in state:
            occ |= 1 << cell
        out: list[tuple[tuple[int, ...], int, int, int]] = []
        rays = self.rays
        for i, pos in enumerate(state):
            pos_rays = rays[pos]
            for d_idx in range(4):
                dest = pos
                for nxt in pos_rays[d_idx]:
                    if (occ >> nxt) & 1:
                        break
                    dest = nxt
                if dest != pos:
                    out.append((self._replace_and_sort(state, i, dest), pos, dest, d_idx))
        return out

    def reverse_neighbors(
        self, state: tuple[int, ...]
    ) -> list[tuple[tuple[int, ...], int, int, int]]:
        """Yield (prev_state, forward_from_cell, forward_to_cell, dir_idx).

        Piece at pos arrived by sliding in dir_idx iff pos + delta(dir_idx) is a wall
        or occupied by another piece; it could have started at any contiguous empty
        cell along -dir_idx.
        """
        occ = 0
        for cell in state:
            occ |= 1 << cell
        out: list[tuple[tuple[int, ...], int, int, int]] = []
        nbr = self.nbr
        rays = self.rays
        for i, pos in enumerate(state):
            pos_nbr = nbr[pos]
            pos_rays = rays[pos]
            for d_idx in range(4):
                stop_cell = pos_nbr[d_idx]
                if stop_cell != -1 and not ((occ >> stop_cell) & 1):
                    continue
                for prev in pos_rays[DIR_OPP[d_idx]]:
                    if (occ >> prev) & 1:
                        break
                    out.append((self._replace_and_sort(state, i, prev), prev, pos, d_idx))
        return out

    def replay_canonical_moves(
        self,
        initial_pieces: list[dict[str, Any]],
        moves: list[tuple[int, int, int]],
    ) -> list[tuple[str, str]]:
        """Convert (from_cell, to_cell, dir_idx) slides into concrete (piece_id, dir)."""
        occ_id: dict[int, str] = {
            self.cell_to_idx[(p["r"], p["c"])]: p["id"] for p in initial_pieces
        }
        out: list[tuple[str, str]] = []
        for from_cell, to_cell, d_idx in moves:
            pid = occ_id.pop(from_cell)
            occ_id[to_cell] = pid
            out.append((pid, DIR_LIST[d_idx]))
        return out


def solve_optimal(
    payload: dict[str, Any],
    *,
    max_states: int = 200_000,
    deadline_mono: float | None = None,
) -> list[tuple[str, str]] | None:
    """Exact forward canonical BFS returning shortest (piece_id, dir) list or None.

    Raises RuntimeError if max_states is exceeded before closing the search, or
    TimeoutError if deadline_mono is reached.
    """
    board = SearchBoard(payload["walls"], payload["target"])
    start = board.canonicalize_pieces(payload["pieces"])
    if start in board.goal_set:
        return []
    if not board.goal_states:
        return None

    parent: dict[tuple[int, ...], tuple[tuple[int, ...], int, int, int] | None] = {
        start: None
    }
    queue = deque([start])
    ticks = 0
    while queue:
        ticks += 1
        if deadline_mono is not None and (ticks & 255) == 0 and time.monotonic() >= deadline_mono:
            raise TimeoutError("atomix forward BFS exceeded deadline.")
        cur = queue.popleft()
        for nxt, from_cell, to_cell, d_idx in board.forward_neighbors(cur):
            if nxt in parent:
                continue
            parent[nxt] = (cur, from_cell, to_cell, d_idx)
            if nxt in board.goal_set:
                chain: list[tuple[int, int, int]] = []
                node = nxt
                while True:
                    rec = parent[node]
                    if rec is None:
                        break
                    prev, fc, tc, di = rec
                    chain.append((fc, tc, di))
                    node = prev
                chain.reverse()
                return board.replay_canonical_moves(payload["pieces"], chain)
            if len(parent) > max_states:
                raise RuntimeError(
                    f"atomix forward BFS exceeded state cap ({max_states})."
                )
            queue.append(nxt)
    return None
