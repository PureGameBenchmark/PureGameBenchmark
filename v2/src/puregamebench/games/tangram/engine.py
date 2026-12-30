"""Pure-Python exact Q(sqrt(2)) Tangram engine with zero floating-point arithmetic."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from puregamebench.games._solvers.exact_sqrt2 import (
    Point2,
    QSqrt2,
    _orient,
    _point_on_segment,
    _segments_properly_intersect,
    format_qsqrt2,
    parse_qsqrt2,
    polygon_area,
    polygon_contained_in,
    polygon_signed_area2,
    polygons_overlap_interior,
    rotate45,
    union_equals_target,
)

ALL_PIECE_IDS: tuple[str, ...] = ("LT1", "LT2", "MT", "ST1", "ST2", "SQ", "PL")

_ZERO = QSqrt2(0, 0)
_ONE = QSqrt2(1, 0)


def _qpt(x: int, y: int) -> Point2:
    return (QSqrt2(x, 0), QSqrt2(y, 0))


# Base local vertices in strict CCW order at scale where full 7-piece square is 4x4 (area 16).
BASE_PIECES: dict[str, tuple[Point2, ...]] = {
    "LT1": (_qpt(0, 0), _qpt(4, 0), _qpt(2, 2)),
    "LT2": (_qpt(0, 0), _qpt(4, 0), _qpt(2, 2)),
    "MT": (_qpt(0, 0), _qpt(2, 0), _qpt(0, 2)),
    "ST1": (_qpt(0, 0), _qpt(2, 0), _qpt(1, 1)),
    "ST2": (_qpt(0, 0), _qpt(2, 0), _qpt(1, 1)),
    "SQ": (_qpt(0, 0), _qpt(1, 1), _qpt(0, 2), _qpt(-1, 1)),
    "PL": (_qpt(0, 0), _qpt(2, 0), _qpt(3, 1), _qpt(1, 1)),
}

PIECE_AREAS: dict[str, int] = {
    "LT1": 4,
    "LT2": 4,
    "MT": 2,
    "ST1": 1,
    "ST2": 1,
    "SQ": 2,
    "PL": 2,
}

PIECE_LABELS: dict[str, str] = {
    "LT1": "Large Triangle 1 (legs 2*s2, hyp 4, area 4)",
    "LT2": "Large Triangle 2 (legs 2*s2, hyp 4, area 4)",
    "MT": "Medium Triangle (legs 2, hyp 2*s2, area 2)",
    "ST1": "Small Triangle 1 (legs s2, hyp 2, area 1)",
    "ST2": "Small Triangle 2 (legs s2, hyp 2, area 1)",
    "SQ": "Square (side s2, area 2)",
    "PL": "Parallelogram (sides 2 & s2, area 2; only flippable piece)",
}

VALID_ANGLES: tuple[int, ...] = (0, 45, 90, 135, 180, 225, 270, 315)
MAX_SUBMITS = 3


def is_int_not_bool(val: object) -> bool:
    """Return True iff ``val`` is an ``int`` and not a ``bool``."""
    return isinstance(val, int) and not isinstance(val, bool)


def parse_coord(val: Any) -> QSqrt2:
    """Parse an exact integer or Q(sqrt(2)) string coordinate, rejecting bools and floats."""
    if isinstance(val, bool):
        raise ValueError("Coordinate cannot be a boolean.")
    if isinstance(val, QSqrt2):
        return val
    if isinstance(val, int):
        return QSqrt2(val, 0)
    if isinstance(val, str):
        return parse_qsqrt2(val)
    raise ValueError(
        f"Coordinate must be an integer or exact Q(sqrt(2)) string (e.g. '2+s2', '1.5', '-s2'), got {type(val).__name__} ({val!r})."
    )


def validate_angle(angle: Any) -> int:
    """Validate that ``angle`` is an integer (non-bool) multiple of 45 in 0..315."""
    if not is_int_not_bool(angle) or angle < 0 or angle >= 360 or angle % 45 != 0:
        raise ValueError(
            f"Invalid angle {angle!r}: must be an integer multiple of 45 in 0..315 (0, 45, 90, 135, 180, 225, 270, 315)."
        )
    return int(angle)


def normalize_piece_id(raw_id: Any) -> str:
    """Normalize a piece ID string to canonical uppercase token."""
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError(f"Piece ID must be a non-empty string, got {raw_id!r}.")
    pid = raw_id.strip().upper()
    if pid not in BASE_PIECES:
        raise ValueError(f"Unknown piece ID {raw_id!r}; expected one of {list(ALL_PIECE_IDS)}.")
    return pid


def transform_piece(
    piece_id: str,
    x: QSqrt2 | int,
    y: QSqrt2 | int,
    angle: int,
    flipped: bool = False,
) -> tuple[Point2, ...]:
    """Compute exact Q(sqrt(2)) world vertices via ``translate(x, y) o rotate45(angle // 45) o flip_if_PL(flipped)``.

    Returned vertices are always ordered counter-clockwise.
    """
    if piece_id not in BASE_PIECES:
        raise ValueError(f"Unknown piece ID {piece_id!r}.")
    if not isinstance(flipped, bool):
        raise ValueError(f"'flipped' must be a boolean, got {flipped!r}.")
    if flipped and piece_id != "PL":
        raise ValueError(
            f"Piece {piece_id!r} cannot be flipped (flipped=True is ONLY allowed for 'PL', the parallelogram)."
        )
    ang = validate_angle(angle)
    qx = parse_coord(x)
    qy = parse_coord(y)
    steps = ang // 45

    pts: list[Point2] = []
    for lx, ly in BASE_PIECES[piece_id]:
        p_flip = (lx, -ly) if flipped else (lx, ly)
        rx, ry = rotate45(p_flip, steps)
        pts.append((rx + qx, ry + qy))
    if flipped:
        pts.reverse()
    return tuple(pts)


@dataclass(frozen=True, slots=True)
class TangramPlacement:
    """Exact Q(sqrt(2)) placement of one tangram piece on the draft canvas."""

    id: str
    x: QSqrt2
    y: QSqrt2
    angle: int
    flipped: bool
    vertices: tuple[Point2, ...]

    @classmethod
    def from_raw(
        cls,
        piece_id: Any,
        x: Any,
        y: Any,
        angle: Any,
        flipped: Any = False,
    ) -> TangramPlacement:
        pid = normalize_piece_id(piece_id)
        if not isinstance(flipped, bool):
            raise ValueError(f"'flipped' for piece {pid!r} must be a boolean, got {flipped!r}.")
        if flipped and pid != "PL":
            raise ValueError(
                f"Piece {pid!r} cannot be flipped (flipped=True is ONLY allowed for 'PL', the parallelogram)."
            )
        ang = validate_angle(angle)
        qx = parse_coord(x)
        qy = parse_coord(y)
        verts = transform_piece(pid, qx, qy, ang, flipped=flipped)
        return cls(id=pid, x=qx, y=qy, angle=ang, flipped=flipped, vertices=verts)

    def to_tool_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "x": format_qsqrt2(self.x),
            "y": format_qsqrt2(self.y),
            "angle": self.angle,
        }
        if self.flipped:
            d["flipped"] = True
        return d


def _cross(o: Point2, a: Point2, b: Point2) -> QSqrt2:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull(poly: Sequence[Point2]) -> tuple[Point2, ...]:
    """Compute exact Q(sqrt(2)) convex hull (Andrew's monotone chain, CCW)."""
    pts = sorted(set(poly))
    if len(pts) <= 2:
        return tuple(pts)
    lower: list[Point2] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p).sign() <= 0:
            lower.pop()
        lower.append(p)
    upper: list[Point2] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p).sign() <= 0:
            upper.pop()
        upper.append(p)
    return tuple(lower[:-1] + upper[:-1])


def exact_scaled_ratio(num: QSqrt2, den: QSqrt2, scale: int) -> int:
    """Compute ``floor(scale * num / den)`` in exact Q(sqrt(2)) via integer binary search."""
    if den <= 0 or scale <= 0:
        return 0
    if num <= 0:
        return 0
    target = num * scale
    if target >= den * scale:
        return scale
    lo, hi = 0, scale
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if den * mid <= target:
            lo = mid
        else:
            hi = mid - 1
    return lo


def is_simple_ccw_polygon(poly: Sequence[Point2]) -> bool:
    """Return True iff ``poly`` is a non-self-intersecting CCW simple polygon."""
    n = len(poly)
    if n < 3 or len(set(poly)) != n:
        return False
    if polygon_signed_area2(poly) <= 0:
        return False
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        if a == b:
            return False
        for j in range(i + 1, n):
            c = poly[j]
            d = poly[(j + 1) % n]
            is_adj_next = j == i + 1
            is_adj_wrap = i == 0 and j == n - 1
            if is_adj_next:
                # Adjacent (a->b) and (b->d): disallow fold-back overlap
                if _orient(a, b, d) == 0 and (
                    _point_on_segment(d, a, b) or _point_on_segment(a, b, d)
                ):
                    return False
                continue
            if is_adj_wrap:
                # Adjacent (c->a) and (a->b): disallow fold-back overlap
                if _orient(c, a, b) == 0 and (
                    _point_on_segment(b, c, a) or _point_on_segment(c, a, b)
                ):
                    return False
                continue
            if _segments_properly_intersect(a, b, c, d):
                return False
            if (
                _point_on_segment(a, c, d)
                or _point_on_segment(b, c, d)
                or _point_on_segment(c, a, b)
                or _point_on_segment(d, a, b)
            ):
                return False
    return True


def _canonical_cycle_start(poly: Sequence[Point2]) -> tuple[Point2, ...]:
    if not poly:
        return ()
    min_idx = min(range(len(poly)), key=lambda i: poly[i])
    return tuple(poly[min_idx:]) + tuple(poly[:min_idx])


def extract_union_boundary(polys: Sequence[Sequence[Point2]]) -> tuple[Point2, ...] | None:
    """Extract exact single simple CCW outer polygon of interior-disjoint ``polys``.

    Returns ``None`` if interiors overlap, edges form holes or multiple components,
    or the boundary has pinch (degree >= 4) vertices.
    """
    if not polys:
        return None

    ccw_polys: list[tuple[Point2, ...]] = []
    expected_area2 = _ZERO
    all_vertices: set[Point2] = set()
    for raw in polys:
        area2 = polygon_signed_area2(raw)
        if area2 == 0:
            return None
        norm = tuple(raw) if area2 > 0 else tuple(reversed(raw))
        expected_area2 = expected_area2 + abs(area2)
        ccw_polys.append(norm)
        all_vertices.update(norm)

    # Group directed edges by undirected supporting line:
    # Non-vertical: (1, slope, intercept) parameterized by x
    # Vertical:     (0, x0, 0)            parameterized by y
    line_segments: dict[tuple[int, QSqrt2, QSqrt2], list[tuple[QSqrt2, QSqrt2, int]]] = {}
    for poly in ccw_polys:
        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            dx = b[0] - a[0]
            dy = b[1] - a[1]
            if dx == 0 and dy == 0:
                return None
            if dx != 0:
                slope = dy / dx
                intercept = a[1] - slope * a[0]
                key = (1, slope, intercept)
                t0, t1 = a[0], b[0]
            else:
                key = (0, a[0], _ZERO)
                t0, t1 = a[1], b[1]
            if t1 > t0:
                seg = (t0, t1, 1)
            else:
                seg = (t1, t0, -1)
            line_segments.setdefault(key, []).append(seg)

    # Cancel overlapping opposing edges and detect overlap/pinch vertices cleanly
    surviving_edges: list[tuple[Point2, Point2]] = []
    for key, segs in line_segments.items():
        kind, p1, p2 = key
        coords: set[QSqrt2] = set()
        for lo, hi, _ in segs:
            coords.add(lo)
            coords.add(hi)
        # Include any polygon vertex lying on this supporting line to detect T-junction pinch points
        if kind == 1:
            for vx, vy in all_vertices:
                if vy == p1 * vx + p2:
                    coords.add(vx)
        else:
            for vx, vy in all_vertices:
                if vx == p1:
                    coords.add(vy)

        sorted_coords = sorted(coords)
        for idx in range(len(sorted_coords) - 1):
            c0 = sorted_coords[idx]
            c1 = sorted_coords[idx + 1]
            if c0 == c1:
                continue
            net = 0
            for lo, hi, direction in segs:
                if lo <= c0 and c1 <= hi:
                    net += direction
            if net == 0:
                continue
            if net not in (-1, 1):
                # Same-side overlap on an edge implies overlapping piece interiors
                return None
            if kind == 1:
                pt0 = (c0, p1 * c0 + p2)
                pt1 = (c1, p1 * c1 + p2)
            else:
                pt0 = (p1, c0)
                pt1 = (p1, c1)
            surviving_edges.append((pt0, pt1) if net == 1 else (pt1, pt0))

    if len(surviving_edges) < 3:
        return None

    out_adj: dict[Point2, Point2] = {}
    in_deg: dict[Point2, int] = {}
    for u, v in surviving_edges:
        if u in out_adj:
            # Pinch vertex (out-degree >= 2)
            return None
        out_adj[u] = v
        in_deg[v] = in_deg.get(v, 0) + 1
        in_deg.setdefault(u, 0)

    if any(in_deg.get(u, 0) != 1 for u in out_adj) or len(in_deg) != len(out_adj):
        return None

    start = min(out_adj.keys())
    cycle: list[Point2] = []
    cur = start
    for _ in range(len(surviving_edges)):
        cycle.append(cur)
        cur = out_adj[cur]
        if cur == start:
            break
    if cur != start or len(cycle) != len(surviving_edges):
        # Multiple components or holes
        return None

    # Merge collinear consecutive edges
    simplified: list[Point2] = []
    m = len(cycle)
    for i in range(m):
        prev_pt = cycle[(i - 1) % m]
        cur_pt = cycle[i]
        next_pt = cycle[(i + 1) % m]
        if _orient(prev_pt, cur_pt, next_pt) != 0:
            simplified.append(cur_pt)

    if len(simplified) < 3:
        return None
    if polygon_signed_area2(simplified) != expected_area2:
        return None
    if not is_simple_ccw_polygon(simplified):
        return None
    return _canonical_cycle_start(simplified)


def parse_target_polygon(raw_target: Any) -> tuple[Point2, ...]:
    """Parse and validate ``payload['target']`` as a simple CCW Q(sqrt(2)) polygon."""
    if not isinstance(raw_target, list) or len(raw_target) < 3:
        raise ValueError("Target polygon must be a list of at least 3 [x, y] vertices.")
    pts: list[Point2] = []
    for idx, item in enumerate(raw_target):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Target vertex[{idx}] must be a 2-element [x, y] pair.")
        pts.append((parse_coord(item[0]), parse_coord(item[1])))
    if not is_simple_ccw_polygon(pts):
        raise ValueError("Target vertices do not form a non-self-intersecting CCW simple polygon.")
    return tuple(pts)


def parse_required_pieces(raw_pieces: Any) -> tuple[str, ...]:
    """Parse and validate ``payload['pieces']`` into canonical ordered unique piece IDs."""
    if not isinstance(raw_pieces, list) or not raw_pieces:
        raise ValueError("Puzzle payload 'pieces' must be a non-empty list of piece IDs.")
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in raw_pieces:
        pid = normalize_piece_id(raw)
        if pid in seen:
            raise ValueError(f"Duplicate piece ID {pid!r} in puzzle payload.")
        seen.add(pid)
        ordered.append(pid)
    # Sort canonically according to ALL_PIECE_IDS order
    order_idx = {pid: i for i, pid in enumerate(ALL_PIECE_IDS)}
    ordered.sort(key=lambda p: order_idx[p])
    return tuple(ordered)


class TangramGame:
    """Exact Q(sqrt(2)) stateful draft-and-submit Tangram puzzle engine."""

    def __init__(
        self,
        required_pieces: Sequence[str],
        raw_target: Any,
        *,
        max_submits: int = MAX_SUBMITS,
    ) -> None:
        self.required_pieces: tuple[str, ...] = parse_required_pieces(list(required_pieces))
        self.required_set: frozenset[str] = frozenset(self.required_pieces)
        self.target: tuple[Point2, ...] = parse_target_polygon(raw_target)
        self.target_area: QSqrt2 = polygon_area(self.target)
        expected_area = QSqrt2(sum(PIECE_AREAS[pid] for pid in self.required_pieces), 0)
        if self.target_area != expected_area:
            raise ValueError(
                f"Target polygon area ({format_qsqrt2(self.target_area)}) does not match "
                f"required piece areas ({format_qsqrt2(expected_area)})."
            )
        self.max_submits: int = max_submits
        self.submits_used: int = 0
        self.solved: bool = False
        self.failed: bool = False
        self.draft: dict[str, TangramPlacement] = {}
        self._draft_rev: int = 0
        self._cached_status_rev: int = -1
        self._cached_status: dict[str, Any] | None = None

    def is_terminal(self) -> bool:
        return self.solved or self.failed

    def ordered_placed(self) -> list[TangramPlacement]:
        return [self.draft[pid] for pid in self.required_pieces if pid in self.draft]

    def missing_pieces(self) -> list[str]:
        return [pid for pid in self.required_pieces if pid not in self.draft]

    def place_pieces(self, placements: Sequence[TangramPlacement]) -> list[str]:
        """Insert or update validated placements on the draft canvas."""
        changed: list[str] = []
        for pl in placements:
            if pl.id not in self.required_set:
                raise ValueError(
                    f"Piece {pl.id!r} is not part of this puzzle; required: {list(self.required_pieces)}."
                )
            self.draft[pl.id] = pl
            changed.append(pl.id)
        if changed:
            self._draft_rev += 1
        return changed

    def remove_pieces(self, piece_ids: Sequence[str]) -> list[str]:
        """Remove validated currently-placed piece IDs from the draft canvas."""
        removed: list[str] = []
        for pid in piece_ids:
            if pid not in self.draft:
                raise ValueError(f"Piece {pid!r} is not currently placed on the draft.")
            del self.draft[pid]
            removed.append(pid)
        if removed:
            self._draft_rev += 1
        return removed

    def draft_status(self) -> dict[str, Any]:
        """Evaluate current draft overlaps, out-of-bounds pieces, missing pieces, and area diff."""
        if self._cached_status is not None and self._cached_status_rev == self._draft_rev:
            return self._cached_status

        placed = self.ordered_placed()
        placed_ids = [p.id for p in placed]
        polys = [p.vertices for p in placed]
        missing = self.missing_pieces()

        ok_union, union_diag = union_equals_target(polys, self.target)
        overlap_pairs: list[tuple[str, str]] = [
            (placed_ids[i], placed_ids[j]) for i, j in union_diag["overlaps"]
        ]
        oob_ids: list[str] = [placed_ids[i] for i in union_diag["out_of_bounds"]]
        overlapping_set: set[str] = set()
        for a, b in overlap_pairs:
            overlapping_set.add(a)
            overlapping_set.add(b)

        result = {
            "ok": bool((not missing) and ok_union),
            "placed_ids": placed_ids,
            "missing": missing,
            "overlaps": overlap_pairs,
            "overlapping_ids": overlapping_set,
            "out_of_bounds": oob_ids,
            "out_of_bounds_set": set(oob_ids),
            "area_diff": union_diag["area_diff"],
        }
        self._cached_status = result
        self._cached_status_rev = self._draft_rev
        return result

    def submit_attempt(self) -> tuple[bool, dict[str, Any]]:
        """Consume 1 submit attempt and verify exact Q(sqrt(2)) union coverage."""
        if self.is_terminal():
            raise ValueError("Game has already reached a terminal state.")
        if self.submits_used >= self.max_submits:
            raise ValueError("No submit attempts remaining.")

        self.submits_used += 1
        diag = self.draft_status()
        if diag["ok"]:
            self.solved = True
            return True, diag
        if self.submits_used >= self.max_submits:
            self.failed = True
        return False, diag
