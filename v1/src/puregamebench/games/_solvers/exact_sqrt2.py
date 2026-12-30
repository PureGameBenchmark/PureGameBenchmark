"""Exact algebraic arithmetic in Q(sqrt(2)) and zero-float 2D polygon geometry.

All coordinates and geometric predicates operate strictly in Q(sqrt(2)) without
floating-point rounding. ``to_float()`` is provided solely for 3D rendering
serialization. Simple-polygon operations assume non-self-intersecting boundaries.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
import re
from typing import Any, TypeAlias


def _coerce_fraction(val: int | Fraction) -> Fraction:
    if isinstance(val, bool):
        raise TypeError("Boolean cannot be coerced to Fraction")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    raise TypeError(f"Expected int or Fraction, got {type(val).__name__}")


@dataclass(frozen=True, slots=True)
class QSqrt2:
    """Exact number of the form ``a + b * sqrt(2)`` with rational ``a, b``."""

    a: Fraction = Fraction(0)
    b: Fraction = Fraction(0)

    def __post_init__(self) -> None:
        if isinstance(self.a, QSqrt2):
            if self.b != 0:
                raise TypeError("Cannot combine QSqrt2 with non-zero b argument")
            object.__setattr__(self, "a", self.a.a)
            object.__setattr__(self, "b", self.a.b)
            return
        object.__setattr__(self, "a", _coerce_fraction(self.a))
        object.__setattr__(self, "b", _coerce_fraction(self.b))

    @classmethod
    def coerce(cls, val: QSqrt2 | int | Fraction) -> QSqrt2:
        if isinstance(val, QSqrt2):
            return val
        return cls(_coerce_fraction(val), Fraction(0))

    def sign(self) -> int:
        """Return -1, 0, or 1 indicating the exact sign without floats."""
        a, b = self.a, self.b
        if a == 0 and b == 0:
            return 0
        if b == 0:
            return 1 if a > 0 else -1
        if a == 0:
            return 1 if b > 0 else -1
        if a > 0 and b > 0:
            return 1
        if a < 0 and b < 0:
            return -1
        # Opposite signs: compare |a| vs |b|*sqrt(2) by exact squaring a^2 vs 2*b^2.
        a2 = a * a
        two_b2 = 2 * b * b
        if a > 0:  # b < 0 -> a + b*s2 > 0 iff a^2 > 2*b^2
            return 1 if a2 > two_b2 else (-1 if a2 < two_b2 else 0)
        # a < 0, b > 0 -> a + b*s2 > 0 iff 2*b^2 > a^2
        return 1 if two_b2 > a2 else (-1 if two_b2 < a2 else 0)

    def __bool__(self) -> bool:
        return self.a != 0 or self.b != 0

    def __neg__(self) -> QSqrt2:
        return QSqrt2(-self.a, -self.b)

    def __pos__(self) -> QSqrt2:
        return self

    def __abs__(self) -> QSqrt2:
        return self if self.sign() >= 0 else -self

    def __add__(self, other: object) -> QSqrt2:
        if not isinstance(other, (QSqrt2, int, Fraction)) or isinstance(other, bool):
            return NotImplemented
        o = QSqrt2.coerce(other)
        return QSqrt2(self.a + o.a, self.b + o.b)

    def __radd__(self, other: object) -> QSqrt2:
        return self.__add__(other)

    def __sub__(self, other: object) -> QSqrt2:
        if not isinstance(other, (QSqrt2, int, Fraction)) or isinstance(other, bool):
            return NotImplemented
        o = QSqrt2.coerce(other)
        return QSqrt2(self.a - o.a, self.b - o.b)

    def __rsub__(self, other: object) -> QSqrt2:
        if not isinstance(other, (QSqrt2, int, Fraction)) or isinstance(other, bool):
            return NotImplemented
        o = QSqrt2.coerce(other)
        return QSqrt2(o.a - self.a, o.b - self.b)

    def __mul__(self, other: object) -> QSqrt2:
        if not isinstance(other, (QSqrt2, int, Fraction)) or isinstance(other, bool):
            return NotImplemented
        o = QSqrt2.coerce(other)
        return QSqrt2(
            self.a * o.a + 2 * self.b * o.b,
            self.a * o.b + self.b * o.a,
        )

    def __rmul__(self, other: object) -> QSqrt2:
        return self.__mul__(other)

    def __truediv__(self, other: object) -> QSqrt2:
        if not isinstance(other, (QSqrt2, int, Fraction)) or isinstance(other, bool):
            return NotImplemented
        o = QSqrt2.coerce(other)
        denom = o.a * o.a - 2 * o.b * o.b
        if denom == 0:
            raise ZeroDivisionError("Division by zero in QSqrt2")
        return QSqrt2(
            (self.a * o.a - 2 * self.b * o.b) / denom,
            (self.b * o.a - self.a * o.b) / denom,
        )

    def __rtruediv__(self, other: object) -> QSqrt2:
        if not isinstance(other, (QSqrt2, int, Fraction)) or isinstance(other, bool):
            return NotImplemented
        return QSqrt2.coerce(other).__truediv__(self)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QSqrt2):
            return self.a == other.a and self.b == other.b
        if isinstance(other, (int, Fraction)) and not isinstance(other, bool):
            return self.b == 0 and self.a == other
        return False

    def __hash__(self) -> int:
        if self.b == 0:
            return hash(self.a)
        return hash((self.a, self.b))

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, (QSqrt2, int, Fraction)) or isinstance(other, bool):
            return NotImplemented
        return (self - QSqrt2.coerce(other)).sign() < 0

    def __le__(self, other: object) -> bool:
        if not isinstance(other, (QSqrt2, int, Fraction)) or isinstance(other, bool):
            return NotImplemented
        return (self - QSqrt2.coerce(other)).sign() <= 0

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, (QSqrt2, int, Fraction)) or isinstance(other, bool):
            return NotImplemented
        return (self - QSqrt2.coerce(other)).sign() > 0

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, (QSqrt2, int, Fraction)) or isinstance(other, bool):
            return NotImplemented
        return (self - QSqrt2.coerce(other)).sign() >= 0

    def to_float(self) -> float:
        """Convert to IEEE-754 float strictly for 3D rendering serialization."""
        return float(self.a) + float(self.b) * math.sqrt(2.0)

    def format_qsqrt2(self) -> str:
        """Format as compact canonical string parseable by ``parse_qsqrt2``."""
        return format_qsqrt2(self)

    def __str__(self) -> str:
        return self.format_qsqrt2()


Point2: TypeAlias = tuple[QSqrt2, QSqrt2]

_ZERO = QSqrt2(0, 0)
_ONE = QSqrt2(1, 0)
_SQRT2 = QSqrt2(0, 1)
_HALF_SQRT2 = QSqrt2(0, Fraction(1, 2))

_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(?P<S2>s2|S2|√2|sqrt\s*\(\s*2\s*\)|sqrt2)"
    r"|(?P<NUM>[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
    r"|(?P<OP>[+\-*/()])"
    r")"
)


def as_qsqrt2(val: QSqrt2 | int | Fraction) -> QSqrt2:
    """Coerce ``QSqrt2 | int | Fraction`` into ``QSqrt2``."""
    return QSqrt2.coerce(val)


def _format_fraction(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _format_sqrt2_mag(b: Fraction) -> str:
    if b == 1:
        return "s2"
    if b.numerator == 1:
        return f"s2/{b.denominator}"
    if b.denominator == 1:
        return f"{b.numerator}*s2"
    return f"{b.numerator}/{b.denominator}*s2"


def format_qsqrt2(val: QSqrt2 | int | Fraction) -> str:
    """Format a ``QSqrt2`` (or rational) value into a compact canonical string."""
    q = QSqrt2.coerce(val)
    if q.b == 0:
        return _format_fraction(q.a)
    mag = _format_sqrt2_mag(abs(q.b))
    if q.a == 0:
        return mag if q.b > 0 else f"-{mag}"
    op = "+" if q.b > 0 else "-"
    return f"{_format_fraction(q.a)}{op}{mag}"


def parse_qsqrt2(s: str) -> QSqrt2:
    """Parse a compact ``Q(sqrt(2))`` string such as ``"2+s2"`` or ``"-1.5"``."""
    if not isinstance(s, str):
        raise ValueError(f"Expected string for parse_qsqrt2, got {type(s).__name__}")
    text = s.strip()
    if not text:
        raise ValueError("Empty QSqrt2 string")

    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(text)
    while pos < n:
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise ValueError(f"Invalid QSqrt2 syntax near {text[pos:]!r} in {s!r}")
        kind = match.lastgroup
        assert kind is not None
        tokens.append((kind, match.group(kind)))
        pos = match.end()

    idx = 0
    tlen = len(tokens)

    def parse_expr() -> QSqrt2:
        val = parse_term()
        while idx < tlen and tokens[idx][0] == "OP" and tokens[idx][1] in ("+", "-"):
            op = tokens[idx][1]
            _advance()
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> QSqrt2:
        val = parse_unary()
        while idx < tlen and tokens[idx][0] == "OP" and tokens[idx][1] in ("*", "/"):
            op = tokens[idx][1]
            _advance()
            rhs = parse_unary()
            if op == "*":
                val = val * rhs
            else:
                try:
                    val = val / rhs
                except ZeroDivisionError as exc:
                    raise ValueError(f"Division by zero in {s!r}") from exc
        return val

    def parse_unary() -> QSqrt2:
        if idx < tlen and tokens[idx][0] == "OP" and tokens[idx][1] in ("+", "-"):
            op = tokens[idx][1]
            _advance()
            inner = parse_unary()
            return inner if op == "+" else -inner
        return parse_atom()

    def parse_atom() -> QSqrt2:
        if idx >= tlen:
            raise ValueError(f"Unexpected end of QSqrt2 expression {s!r}")
        kind, tok = tokens[idx]
        if kind == "NUM":
            _advance()
            num = Fraction(tok)
            if idx < tlen and tokens[idx][0] == "S2":
                _advance()
                return QSqrt2(Fraction(0), num)
            return QSqrt2(num, Fraction(0))
        if kind == "S2":
            _advance()
            return _SQRT2
        if kind == "OP" and tok == "(":
            _advance()
            inner = parse_expr()
            if idx >= tlen or tokens[idx] != ("OP", ")"):
                raise ValueError(f"Unmatched '(' in QSqrt2 expression {s!r}")
            _advance()
            return inner
        raise ValueError(f"Unexpected token {tok!r} in QSqrt2 expression {s!r}")

    def _advance() -> None:
        nonlocal idx
        idx += 1

    result = parse_expr()
    if idx != tlen:
        raise ValueError(f"Unexpected trailing token {tokens[idx][1]!r} in {s!r}")
    return result


def rotate45(pt: Point2, steps: int) -> Point2:
    """Rotate ``pt`` counter-clockwise by ``steps * 45`` degrees in exact Q(sqrt(2))."""
    x = as_qsqrt2(pt[0])
    y = as_qsqrt2(pt[1])
    k = steps % 8
    if k == 0:
        return (x, y)
    if k == 1:
        return ((x - y) * _HALF_SQRT2, (x + y) * _HALF_SQRT2)
    if k == 2:
        return (-y, x)
    if k == 3:
        return ((-x - y) * _HALF_SQRT2, (x - y) * _HALF_SQRT2)
    if k == 4:
        return (-x, -y)
    if k == 5:
        return ((-x + y) * _HALF_SQRT2, (-x - y) * _HALF_SQRT2)
    if k == 6:
        return (y, -x)
    return ((x + y) * _HALF_SQRT2, (-x + y) * _HALF_SQRT2)


def _orient(a: Point2, b: Point2, c: Point2) -> int:
    return ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).sign()


def _point_on_segment(p: Point2, a: Point2, b: Point2) -> bool:
    if _orient(a, b, p) != 0:
        return False
    min_x, max_x = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
    min_y, max_y = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
    return min_x <= p[0] <= max_x and min_y <= p[1] <= max_y


def _segments_properly_intersect(a: Point2, b: Point2, c: Point2, d: Point2) -> bool:
    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _bbox(poly: Sequence[Point2]) -> tuple[QSqrt2, QSqrt2, QSqrt2, QSqrt2]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), max(xs), min(ys), max(ys))


def polygon_signed_area2(poly: Sequence[Point2]) -> QSqrt2:
    """Return exact ``2 * signed_area`` via shoelace formula (positive if CCW)."""
    n = len(poly)
    if n < 3:
        return _ZERO
    total = _ZERO
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        total = total + (x1 * y2 - x2 * y1)
    return total


def polygon_area(poly: Sequence[Point2]) -> QSqrt2:
    """Return exact unsigned polygon area."""
    return abs(polygon_signed_area2(poly)) / 2


def point_in_polygon(pt: Point2, poly: Sequence[Point2]) -> int:
    """Test point vs simple polygon: ``1`` inside, ``0`` boundary, ``-1`` outside."""
    n = len(poly)
    if n == 0:
        return -1
    if n == 1:
        return 0 if pt == poly[0] else -1
    if n == 2:
        return 0 if _point_on_segment(pt, poly[0], poly[1]) else -1

    px, py = pt
    for i in range(n):
        if _point_on_segment(pt, poly[i], poly[(i + 1) % n]):
            return 0

    inside = False
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if (ay > py) != (by > py):
            lhs = (px - ax) * (by - ay)
            rhs = (py - ay) * (bx - ax)
            if (by > ay and lhs < rhs) or (by < ay and lhs > rhs):
                inside = not inside
    return 1 if inside else -1


def _segment_split_params(
    a: Point2, b: Point2, poly: Sequence[Point2]
) -> list[QSqrt2]:
    """Return sorted unique t in [0, 1] where segment a->b meets edges of poly."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    if dx == 0 and dy == 0:
        return [_ZERO]

    ts: list[QSqrt2] = [_ZERO, _ONE]
    n = len(poly)
    for i in range(n):
        c = poly[i]
        d = poly[(i + 1) % n]
        ex = d[0] - c[0]
        ey = d[1] - c[1]
        denom = dx * ey - dy * ex
        cax = c[0] - a[0]
        cay = c[1] - a[1]
        if denom != 0:
            t = (cax * ey - cay * ex) / denom
            u = (cax * dy - cay * dx) / denom
            if _ZERO <= t <= _ONE and _ZERO <= u <= _ONE:
                ts.append(t)
        elif _orient(a, b, c) == 0:
            if dx != 0:
                tc = cax / dx
                td = (d[0] - a[0]) / dx
            else:
                tc = cay / dy
                td = (d[1] - a[1]) / dy
            if _ZERO < tc < _ONE:
                ts.append(tc)
            if _ZERO < td < _ONE:
                ts.append(td)

    ts.sort()
    unique: list[QSqrt2] = [ts[0]]
    for t in ts[1:]:
        if t != unique[-1]:
            unique.append(t)
    return unique


def _interior_point(poly: Sequence[Point2]) -> Point2 | None:
    """Find a point guaranteed strictly inside a non-degenerate simple polygon."""
    n = len(poly)
    if n < 3 or polygon_signed_area2(poly) == 0:
        return None
    ys = sorted({p[1] for p in poly})
    for k in range(len(ys) - 1):
        y_mid = (ys[k] + ys[k + 1]) / 2
        xs: list[QSqrt2] = []
        for i in range(n):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % n]
            if (ay > y_mid) != (by > y_mid):
                x_int = ax + (y_mid - ay) * (bx - ax) / (by - ay)
                xs.append(x_int)
        xs.sort()
        for j in range(0, len(xs) - 1, 2):
            if xs[j] < xs[j + 1]:
                candidate = ((xs[j] + xs[j + 1]) / 2, y_mid)
                if point_in_polygon(candidate, poly) == 1:
                    return candidate
    return None


def _edge_midpoints_vs_polygon(
    poly_src: Sequence[Point2], poly_dst: Sequence[Point2]
) -> list[int]:
    """Return point_in_polygon classifications for split midpoints of poly_src edges."""
    results: list[int] = []
    n = len(poly_src)
    for i in range(n):
        a = poly_src[i]
        b = poly_src[(i + 1) % n]
        ts = _segment_split_params(a, b, poly_dst)
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        for k in range(len(ts) - 1):
            t_mid = (ts[k] + ts[k + 1]) / 2
            mid = (a[0] + t_mid * dx, a[1] + t_mid * dy)
            results.append(point_in_polygon(mid, poly_dst))
    return results


def polygons_overlap_interior(
    poly_a: Sequence[Point2], poly_b: Sequence[Point2]
) -> bool:
    """Return True iff open interiors of simple polygons ``poly_a`` and ``poly_b`` overlap.

    Touching solely along a shared edge or shared vertex returns ``False``.
    """
    if polygon_signed_area2(poly_a) == 0 or polygon_signed_area2(poly_b) == 0:
        return False

    min_ax, max_ax, min_ay, max_ay = _bbox(poly_a)
    min_bx, max_bx, min_by, max_by = _bbox(poly_b)
    if max_ax <= min_bx or max_bx <= min_ax or max_ay <= min_by or max_by <= min_ay:
        return False

    na = len(poly_a)
    nb = len(poly_b)
    for i in range(na):
        a1, a2 = poly_a[i], poly_a[(i + 1) % na]
        for j in range(nb):
            if _segments_properly_intersect(a1, a2, poly_b[j], poly_b[(j + 1) % nb]):
                return True

    if any(point_in_polygon(v, poly_b) == 1 for v in poly_a):
        return True
    if any(point_in_polygon(v, poly_a) == 1 for v in poly_b):
        return True

    if 1 in _edge_midpoints_vs_polygon(poly_a, poly_b):
        return True
    if 1 in _edge_midpoints_vs_polygon(poly_b, poly_a):
        return True

    pt_a = _interior_point(poly_a)
    if pt_a is not None and point_in_polygon(pt_a, poly_b) == 1:
        return True
    pt_b = _interior_point(poly_b)
    if pt_b is not None and point_in_polygon(pt_b, poly_a) == 1:
        return True

    return False


def polygon_contained_in(
    inner: Sequence[Point2], outer: Sequence[Point2]
) -> bool:
    """Return True iff simple polygon ``inner`` lies wholly within closure of ``outer``."""
    if polygon_signed_area2(inner) == 0 or polygon_signed_area2(outer) == 0:
        return False

    min_ix, max_ix, min_iy, max_iy = _bbox(inner)
    min_ox, max_ox, min_oy, max_oy = _bbox(outer)
    if min_ix < min_ox or max_ix > max_ox or min_iy < min_oy or max_iy > max_oy:
        return False

    if any(point_in_polygon(v, outer) < 0 for v in inner):
        return False

    ni = len(inner)
    no = len(outer)
    for i in range(ni):
        a1, a2 = inner[i], inner[(i + 1) % ni]
        for j in range(no):
            if _segments_properly_intersect(a1, a2, outer[j], outer[(j + 1) % no]):
                return False

    if -1 in _edge_midpoints_vs_polygon(inner, outer):
        return False

    pt = _interior_point(inner)
    if pt is None or point_in_polygon(pt, outer) != 1:
        return False

    return True


def union_equals_target(
    pieces: Sequence[Sequence[Point2]],
    target: Sequence[Point2],
) -> tuple[bool, dict[str, Any]]:
    """Prove whether non-overlapping ``pieces`` cover simple polygon ``target`` exactly.

    Returns ``(ok, diagnostics)`` where ``diagnostics`` contains:
      - ``"overlaps"``: sorted pairs ``(i, j)`` of pieces with overlapping interiors
      - ``"out_of_bounds"``: sorted piece indices not contained in ``target``
      - ``"area_diff"``: ``QSqrt2`` equal to ``sum(area(piece)) - area(target)``
    """
    target_area = polygon_area(target)
    total_piece_area = _ZERO
    out_of_bounds: list[int] = []
    overlaps: list[tuple[int, int]] = []

    for idx, piece in enumerate(pieces):
        total_piece_area = total_piece_area + polygon_area(piece)
        if target_area == 0 or not polygon_contained_in(piece, target):
            out_of_bounds.append(idx)

    n = len(pieces)
    for i in range(n):
        for j in range(i + 1, n):
            if polygons_overlap_interior(pieces[i], pieces[j]):
                overlaps.append((i, j))

    area_diff = total_piece_area - target_area
    ok = (
        target_area > 0
        and not overlaps
        and not out_of_bounds
        and area_diff == 0
    )
    return ok, {
        "overlaps": overlaps,
        "out_of_bounds": out_of_bounds,
        "area_diff": area_diff,
    }
