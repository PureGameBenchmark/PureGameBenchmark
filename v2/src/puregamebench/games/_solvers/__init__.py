"""Shared pure-Python solver utilities for PureGameBenchmark games."""
from __future__ import annotations

from puregamebench.games._solvers.exact_cover import count_solutions, solve_exact_cover
from puregamebench.games._solvers.exact_sqrt2 import (
    Point2,
    QSqrt2,
    as_qsqrt2,
    format_qsqrt2,
    parse_qsqrt2,
    point_in_polygon,
    polygon_area,
    polygon_contained_in,
    polygon_signed_area2,
    polygons_overlap_interior,
    rotate45,
    union_equals_target,
)
from puregamebench.games._solvers.union_find import UnionFind

__all__ = [
    "Point2",
    "QSqrt2",
    "UnionFind",
    "as_qsqrt2",
    "count_solutions",
    "format_qsqrt2",
    "parse_qsqrt2",
    "point_in_polygon",
    "polygon_area",
    "polygon_contained_in",
    "polygon_signed_area2",
    "polygons_overlap_interior",
    "rotate45",
    "solve_exact_cover",
    "union_equals_target",
]
