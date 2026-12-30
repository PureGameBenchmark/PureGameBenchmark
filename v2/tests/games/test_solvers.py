"""Tests for pure-Python shared solver utilities under puregamebench.games._solvers."""
from __future__ import annotations

from fractions import Fraction
import time

import pytest

from puregamebench.core.registry import GameRegistry
from puregamebench.games._solvers import (
    Point2,
    QSqrt2,
    UnionFind,
    count_solutions,
    format_qsqrt2,
    parse_qsqrt2,
    point_in_polygon,
    polygon_signed_area2,
    polygons_overlap_interior,
    rotate45,
    solve_exact_cover,
    union_equals_target,
)


# ---------------------------------------------------------------------------
# Exact Cover (DLX)
# ---------------------------------------------------------------------------


def test_exact_cover_zero_solutions() -> None:
    cols = ["A", "B", "C"]
    rows = [
        ["A", "B"],
        ["B", "C"],
    ]
    assert solve_exact_cover(cols, rows, limit=2) == []
    assert count_solutions(cols, rows, limit=2) == 0


def test_exact_cover_unique_solution_knuth_example() -> None:
    cols = [1, 2, 3, 4, 5, 6, 7]
    rows = [
        [1, 4, 7],
        [1, 4],
        [4, 5, 7],
        [3, 5, 6],
        [2, 3, 6, 7],
        [2, 7],
    ]
    sols = solve_exact_cover(cols, rows, limit=2)
    assert len(sols) == 1
    assert sorted(sols[0]) == [1, 3, 5]
    assert count_solutions(cols, rows, limit=2) == 1


def test_exact_cover_multiple_solutions_and_limit_truncation() -> None:
    cols = 4
    rows = [
        [0, 1],
        [2, 3],
        [0, 2],
        [1, 3],
        [0, 3],
        [1, 2],
    ]
    sols_2 = solve_exact_cover(cols, rows, limit=2)
    assert len(sols_2) == 2
    assert count_solutions(cols, rows, limit=2) == 2

    sols_1 = solve_exact_cover(cols, rows, limit=1)
    assert len(sols_1) == 1

    sols_all = solve_exact_cover(cols, rows, limit=10)
    assert len(sols_all) == 3
    for sol in sols_all:
        covered = [c for r_idx in sol for c in rows[r_idx]]
        assert sorted(covered) == [0, 1, 2, 3]


def test_exact_cover_mapping_rows_returns_keys() -> None:
    cols = ["c0", "c1", "c2"]
    rows = {
        101: ["c0", "c1"],
        202: ["c2"],
        303: ["c0", "c2"],
    }
    sols = solve_exact_cover(cols, rows, limit=2)
    assert len(sols) == 1
    assert sorted(sols[0]) == [101, 202]


def test_exact_cover_secondary_columns() -> None:
    cols = ["p0", "p1"]
    sec = ["s0"]
    rows = [
        ["p0", "s0"],
        ["p1", "s0"],
        ["p1"],
    ]
    sols = solve_exact_cover(cols, rows, limit=5, secondary_columns=sec)
    assert len(sols) == 1
    assert sorted(sols[0]) == [0, 2]


def test_exact_cover_empty_columns_and_validation() -> None:
    assert solve_exact_cover(0, [], limit=2) == [[]]
    assert solve_exact_cover([], [], limit=0) == []

    with pytest.raises(ValueError):
        solve_exact_cover(-1, [])
    with pytest.raises(ValueError):
        solve_exact_cover(["a", "a"], [])
    with pytest.raises(ValueError):
        solve_exact_cover(["a"], [["a", "missing"]])


def test_exact_cover_deadline_raises_timeout() -> None:
    cols = list(range(12))
    rows = [[i] for i in range(12)]
    expired = time.monotonic() - 1.0
    with pytest.raises(TimeoutError):
        solve_exact_cover(cols, rows, limit=2, deadline_mono=expired)

    # Active backtracking timeout on odd-sized complete-graph matching (0 solutions, huge tree)
    odd_cols = list(range(19))
    odd_rows = [[i, j] for i in range(19) for j in range(i + 1, 19)]
    with pytest.raises(TimeoutError):
        solve_exact_cover(odd_cols, odd_rows, limit=1, deadline_mono=time.monotonic() + 0.005)


def test_exact_cover_9x9_sudoku_unique() -> None:
    # Classic 9x9 Sudoku (AI Escargot / hard unique puzzle)
    puzzle = (
        "800000000"
        "003600000"
        "070090200"
        "050007000"
        "000045700"
        "000100030"
        "001000068"
        "008500010"
        "090000400"
    )
    cols = list(range(324))
    rows: dict[tuple[int, int, int], list[int]] = {}
    for r in range(9):
        for c in range(9):
            ch = int(puzzle[r * 9 + c])
            b = (r // 3) * 3 + (c // 3)
            vals = [ch] if ch else list(range(1, 10))
            for v in vals:
                d = v - 1
                rows[(r, c, v)] = [
                    r * 9 + c,
                    81 + r * 9 + d,
                    162 + c * 9 + d,
                    243 + b * 9 + d,
                ]
    sols = solve_exact_cover(cols, rows, limit=2)
    assert len(sols) == 1
    assert len(sols[0]) == 81


def test_exact_cover_4x4_sudoku_unique() -> None:
    # 4x4 Sudoku: cell (16) + row-val (16) + col-val (16) + box-val (16) = 64 cols
    givens = {
        (0, 0): 1,
        (1, 2): 2,
        (2, 1): 3,
        (3, 3): 4,
    }
    cols = list(range(64))
    rows: dict[tuple[int, int, int], list[int]] = {}
    for r in range(4):
        for c in range(4):
            b = (r // 2) * 2 + (c // 2)
            vals = [givens[(r, c)]] if (r, c) in givens else [1, 2, 3, 4]
            for v in vals:
                d = v - 1
                rows[(r, c, v)] = [
                    r * 4 + c,
                    16 + r * 4 + d,
                    32 + c * 4 + d,
                    48 + b * 4 + d,
                ]
    sols = solve_exact_cover(cols, rows, limit=2)
    assert len(sols) == 1
    assert len(sols[0]) == 16


# ---------------------------------------------------------------------------
# UnionFind
# ---------------------------------------------------------------------------


def test_union_find_int_and_hashable_items() -> None:
    uf_int = UnionFind(5)
    assert len(uf_int) == 5
    assert uf_int.component_count() == 5
    assert uf_int.union(0, 1) is True
    assert uf_int.union(0, 1) is False
    assert uf_int.connected(0, 1) is True
    assert uf_int.connected(0, 2) is False
    assert uf_int.find(0) == uf_int.find(1)
    assert uf_int.component_count() == 4

    uf_str = UnionFind(["a", "b", "c", "d"])
    assert "a" in uf_str
    assert "z" not in uf_str
    assert uf_str.union("a", "b") is True
    assert uf_str.union("c", "d") is True
    assert uf_str.component_count() == 2
    comps = [sorted(c) for c in uf_str.components()]
    assert sorted(comps) == [["a", "b"], ["c", "d"]]
    assert uf_str.union("b", "c") is True
    assert uf_str.component_count() == 1
    assert sorted(uf_str.components()[0]) == ["a", "b", "c", "d"]


def test_union_find_deep_chain_and_errors() -> None:
    n = 1500
    uf = UnionFind(n)
    for i in range(n - 1):
        assert uf.union(i, i + 1) is True
    assert uf.component_count() == 1
    assert uf.connected(0, n - 1) is True
    assert uf.find(0) == uf.find(n - 1)

    with pytest.raises(ValueError):
        UnionFind(-3)
    with pytest.raises(KeyError):
        uf.find(9999)


# ---------------------------------------------------------------------------
# QSqrt2 & Exact Geometry
# ---------------------------------------------------------------------------


def test_qsqrt2_exact_arithmetic_and_ordering() -> None:
    s2 = QSqrt2(0, 1)
    assert s2 * s2 == 2
    assert (1 + s2) * (1 - s2) == -1
    assert (QSqrt2(3, 1) / QSqrt2(1, 1)) == QSqrt2(-1, 2)
    assert (QSqrt2(-1, 0) / QSqrt2(1, 1)) == QSqrt2(1, -1)
    assert QSqrt2(1, 1).to_float() == pytest.approx(1.0 + 2**0.5)
    assert abs(QSqrt2(1, -1)) == QSqrt2(-1, 1)
    assert QSqrt2(2, 0) == 2
    assert QSqrt2(Fraction(3, 2), 0) == Fraction(3, 2)
    assert hash(QSqrt2(2, 0)) == hash(2)
    assert hash(QSqrt2(Fraction(3, 2), 0)) == hash(Fraction(3, 2))
    assert len({QSqrt2(2, 0), 2, Fraction(4, 2)}) == 1

    # Pell convergents around sqrt(2): 577/408 > sqrt(2), 1393/985 < sqrt(2)
    assert QSqrt2(Fraction(577, 408), 0) > s2
    assert QSqrt2(Fraction(1393, 985), 0) < s2
    # Very large rational approximation where float64 loses precision (53 bits)
    # p/q where p^2 - 2*q^2 = 1 -> p/q > sqrt(2) even when float(p/q) == math.sqrt(2)
    p, q = 3, 2
    for _ in range(20):
        p, q = 3 * p + 4 * q, 2 * p + 3 * q
    assert QSqrt2(Fraction(p, q), 0) > s2
    assert QSqrt2(Fraction(p, q), -1) > 0

    with pytest.raises(ZeroDivisionError):
        _ = s2 / 0
    with pytest.raises(TypeError):
        QSqrt2(0.5, 0)  # type: ignore[arg-type]


def test_qsqrt2_parse_and_format() -> None:
    cases = {
        "0": QSqrt2(0, 0),
        "2": QSqrt2(2, 0),
        "-1.5": QSqrt2(Fraction(-3, 2), 0),
        "3/2": QSqrt2(Fraction(3, 2), 0),
        "s2": QSqrt2(0, 1),
        "-s2": QSqrt2(0, -1),
        "2*s2": QSqrt2(0, 2),
        "2s2": QSqrt2(0, 2),
        "2+s2": QSqrt2(2, 1),
        "1.5-0.5*s2": QSqrt2(Fraction(3, 2), Fraction(-1, 2)),
        "1+s2/2": QSqrt2(1, Fraction(1, 2)),
        "  1.5 - 0.5 * s2  ": QSqrt2(Fraction(3, 2), Fraction(-1, 2)),
        "(1+s2)/2": QSqrt2(Fraction(1, 2), Fraction(1, 2)),
    }
    for text, expected in cases.items():
        parsed = parse_qsqrt2(text)
        assert parsed == expected
        formatted = parsed.format_qsqrt2()
        assert formatted == format_qsqrt2(parsed)
        assert parse_qsqrt2(formatted) == expected

    for bad in ["", "   ", "abc", "s3", "1+", "1/0", "2 3", "1.2.3"]:
        with pytest.raises(ValueError):
            parse_qsqrt2(bad)


def test_rotate45_eight_steps_exact_identity() -> None:
    pts: list[Point2] = [
        (QSqrt2(1, 0), QSqrt2(0, 0)),
        (QSqrt2(2, 1), QSqrt2(Fraction(-3, 2), Fraction(1, 2))),
        (QSqrt2(0, 0), QSqrt2(0, 0)),
    ]
    for pt in pts:
        cur = pt
        for _ in range(8):
            cur = rotate45(cur, 1)
        assert cur == pt

    assert rotate45((QSqrt2(1, 0), QSqrt2(0, 0)), 1) == (
        QSqrt2(0, Fraction(1, 2)),
        QSqrt2(0, Fraction(1, 2)),
    )
    assert rotate45((QSqrt2(1, 0), QSqrt2(0, 0)), 2) == (QSqrt2(0, 0), QSqrt2(1, 0))
    assert rotate45(pts[1], -1) == rotate45(pts[1], 7)


def _pts(coords: list[tuple[int | str | Fraction, int | str | Fraction]]) -> list[Point2]:
    out: list[Point2] = []
    for x, y in coords:
        qx = parse_qsqrt2(x) if isinstance(x, str) else QSqrt2(x, 0)
        qy = parse_qsqrt2(y) if isinstance(y, str) else QSqrt2(y, 0)
        out.append((qx, qy))
    return out


def test_point_in_polygon_and_area() -> None:
    # Concave L-shape
    l_shape = _pts([(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)])
    assert polygon_signed_area2(l_shape) == QSqrt2(24, 0)
    assert polygon_signed_area2(list(reversed(l_shape))) == QSqrt2(-24, 0)

    assert point_in_polygon((QSqrt2(1), QSqrt2(1)), l_shape) == 1
    assert point_in_polygon((QSqrt2(1), QSqrt2(3)), l_shape) == 1
    # Ray through reflex vertex (2, 2) and horizontal edge (4, 2)-(2, 2)
    assert point_in_polygon((QSqrt2(1), QSqrt2(2)), l_shape) == 1
    assert point_in_polygon((QSqrt2(3), QSqrt2(2)), l_shape) == 0
    assert point_in_polygon((QSqrt2(2), QSqrt2(2)), l_shape) == 0
    assert point_in_polygon((QSqrt2(3), QSqrt2(3)), l_shape) == -1
    assert point_in_polygon((QSqrt2(0), QSqrt2(2)), l_shape) == 0


def test_polygons_overlap_interior_touching_vs_overlapping() -> None:
    tri_a = _pts([(0, 0), (2, 0), (1, 1)])
    # Shares full edge (0,0)-(2,0) on opposite side
    tri_shared_edge = _pts([(0, 0), (1, -1), (2, 0)])
    assert polygons_overlap_interior(tri_a, tri_shared_edge) is False

    # Shares only vertex (2, 0)
    tri_shared_vertex = _pts([(2, 0), (4, 0), (3, 1)])
    assert polygons_overlap_interior(tri_a, tri_shared_vertex) is False

    # Squares touching along partial edge
    sq_a = _pts([(0, 0), (2, 0), (2, 2), (0, 2)])
    sq_partial = _pts([(2, 1), (4, 1), (4, 3), (2, 3)])
    assert polygons_overlap_interior(sq_a, sq_partial) is False

    # Overlapping triangles
    tri_overlap = _pts([(1, 0), (3, 0), (2, 1)])
    assert polygons_overlap_interior(tri_a, tri_overlap) is True

    # Identical polygons
    assert polygons_overlap_interior(tri_a, tri_a) is True

    # Inscribed diamond with all vertices on midpoints of outer square edges
    diamond = _pts([(1, 0), (2, 1), (1, 2), (0, 1)])
    assert polygons_overlap_interior(sq_a, diamond) is True

    # Concave L-shape and square sitting strictly inside its external notch
    l_shape = _pts([(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)])
    notch_sq = _pts([(2, 2), (4, 2), (4, 4), (2, 4)])
    assert polygons_overlap_interior(l_shape, notch_sq) is False

    # Concave C-shape and bar bridging across its interior
    c_shape = _pts([(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (4, 3), (4, 4), (0, 4)])
    bridge_bar = _pts([(0, 1), (2, 1), (2, 3), (0, 3)])
    assert polygons_overlap_interior(c_shape, bridge_bar) is True


def _standard_7_tangram_pieces() -> tuple[list[list[Point2]], list[Point2]]:
    target = _pts([(0, 0), (4, 0), (4, 4), (0, 4)])
    pieces = [
        _pts([(0, 0), (4, 0), (2, 2)]),          # Large triangle 1
        _pts([(0, 0), (2, 2), (0, 4)]),          # Large triangle 2
        _pts([(2, 4), (4, 4), (4, 2)]),          # Medium triangle
        _pts([(4, 0), (4, 2), (3, 1)]),          # Small triangle 1
        _pts([(3, 1), (4, 2), (3, 3), (2, 2)]),  # Square
        _pts([(2, 2), (3, 3), (1, 3)]),          # Small triangle 2
        _pts([(0, 4), (1, 3), (3, 3), (2, 4)]),  # Parallelogram
    ]
    return pieces, target


def test_union_equals_target_standard_7_tangram() -> None:
    pieces, target = _standard_7_tangram_pieces()
    ok, diag = union_equals_target(pieces, target)
    assert ok is True
    assert diag["overlaps"] == []
    assert diag["out_of_bounds"] == []
    assert diag["area_diff"] == 0

    # Rotate all pieces and target by 45 degrees -> irrational Q(sqrt2) coords!
    rot_target = [rotate45(p, 1) for p in target]
    rot_pieces = [[rotate45(p, 1) for p in poly] for poly in pieces]
    ok_rot, diag_rot = union_equals_target(rot_pieces, rot_target)
    assert ok_rot is True
    assert diag_rot["overlaps"] == []
    assert diag_rot["out_of_bounds"] == []
    assert diag_rot["area_diff"] == 0


def test_union_equals_target_detects_overlap_gap_and_concave_escape() -> None:
    pieces, target = _standard_7_tangram_pieces()

    # Missing piece -> area shortfall
    ok_missing, diag_missing = union_equals_target(pieces[:-1], target)
    assert ok_missing is False
    assert diag_missing["area_diff"] == QSqrt2(-2, 0)

    # Shift small triangle 1 by (-1, 0) -> overlaps square & large triangle
    shifted = list(pieces)
    shifted[3] = [(x - 1, y) for x, y in shifted[3]]
    ok_ov, diag_ov = union_equals_target(shifted, target)
    assert ok_ov is False
    assert len(diag_ov["overlaps"]) >= 1

    # Same total area and all inside target, yet overlapping -> False
    sq_target = _pts([(0, 0), (4, 0), (4, 4), (0, 4)])
    p1 = _pts([(0, 0), (2, 0), (2, 4), (0, 4)])
    p2 = _pts([(1, 0), (3, 0), (3, 4), (1, 4)])
    ok_same_area, diag_same_area = union_equals_target([p1, p2], sq_target)
    assert ok_same_area is False
    assert diag_same_area["area_diff"] == 0
    assert diag_same_area["out_of_bounds"] == []
    assert diag_same_area["overlaps"] == [(0, 1)]

    # Concave target where a piece spans across external notch
    l_target = _pts([(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)])
    bad_tri = _pts([(4, 2), (2, 4), (2, 2)])  # all 3 vertices on target boundary, hypotenuse cuts outside!
    ok_concave, diag_concave = union_equals_target([bad_tri], l_target)
    assert ok_concave is False
    assert 0 in diag_concave["out_of_bounds"]


def test_registry_discover_builtins_skips_solvers() -> None:
    registry = GameRegistry().discover_builtins()
    ids = {p.meta.id for p in registry.list_all()}
    assert "_solvers" not in ids
    assert {"sokoban", "cube", "bridge_lab"}.issubset(ids)
