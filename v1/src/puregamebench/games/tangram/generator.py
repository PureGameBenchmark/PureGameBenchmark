"""Fast exact Q(sqrt(2)) 3-tier Tangram puzzle generator."""
from __future__ import annotations

from collections.abc import Sequence
import random
import time
from typing import Any

from puregamebench.core.protocol import PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games._solvers.exact_sqrt2 import (
    Point2,
    QSqrt2,
    format_qsqrt2,
    polygon_area,
    polygons_overlap_interior,
    rotate45,
    union_equals_target,
)
from puregamebench.games.tangram.engine import (
    ALL_PIECE_IDS,
    PIECE_AREAS,
    TangramPlacement,
    convex_hull,
    exact_scaled_ratio,
    extract_union_boundary,
    transform_piece,
)

TANGRAM_PRIMARY_BANDS: dict[Tier, tuple[int, int]] = {
    "easy": (1000, 1999),
    "medium": (2000, 2999),
    "hard": (3000, 3999),
}

_ZERO = QSqrt2(0, 0)
_SIXTEEN = QSqrt2(16, 0)

# Precompute distinct rotated/flipped local piece variants & edges for fast snapping.
def _build_piece_variants() -> dict[
    str, list[tuple[int, bool, tuple[Point2, ...], list[tuple[Point2, Point2, Point2]]]]
]:
    variants: dict[
        str, list[tuple[int, bool, tuple[Point2, ...], list[tuple[Point2, Point2, Point2]]]]
    ] = {}
    for pid in ALL_PIECE_IDS:
        seen_rels: set[tuple[Point2, ...]] = set()
        entries: list[tuple[int, bool, tuple[Point2, ...], list[tuple[Point2, Point2, Point2]]]] = []
        flip_opts = (False, True) if pid == "PL" else (False,)
        for fl in flip_opts:
            for ang in range(0, 360, 45):
                poly = transform_piece(pid, 0, 0, ang, fl)
                dx, dy = poly[0]
                rel = tuple((x - dx, y - dy) for x, y in poly)
                if rel in seen_rels:
                    continue
                seen_rels.add(rel)
                n = len(poly)
                edges = [
                    (
                        poly[i],
                        poly[(i + 1) % n],
                        (poly[i][0] - poly[(i + 1) % n][0], poly[i][1] - poly[(i + 1) % n][1]),
                    )
                    for i in range(n)
                ]
                entries.append((ang, fl, poly, edges))
        variants[pid] = entries
    return variants


_PIECE_VARIANTS = _build_piece_variants()

# Verified classic convex 7-piece Tangram archetypes (all 7 pieces, convexity = 1.0, area = 16).
# Each tuple: (shape_family, [(piece_id, x_int, y_int, angle, flipped), ...])
_CONVEX_ARCHETYPES: tuple[tuple[str, tuple[tuple[str, int, int, int, bool], ...]], ...] = (
    (
        "square",
        (
            ("LT1", 0, 0, 0, False),
            ("LT2", 0, 4, 270, False),
            ("MT", 4, 4, 180, False),
            ("ST1", 4, 0, 90, False),
            ("ST2", 3, 3, 180, False),
            ("SQ", 3, 1, 0, False),
            ("PL", 0, 4, 0, True),
        ),
    ),
    (
        "rectangle",
        (
            ("LT1", 4, 4, 270, False),
            ("LT2", 0, 4, 0, False),
            ("MT", 4, 4, 180, False),
            ("ST1", 4, 0, 90, False),
            ("ST2", 3, 3, 180, False),
            ("SQ", 4, 2, 90, False),
            ("PL", 3, 3, 180, True),
        ),
    ),
    (
        "triangle",
        (
            ("LT1", 4, 4, 270, False),
            ("LT2", 8, 4, 180, False),
            ("MT", 4, 4, 180, False),
            ("ST1", 4, 0, 90, False),
            ("ST2", 3, 3, 180, False),
            ("SQ", 4, 2, 90, False),
            ("PL", 3, 3, 180, True),
        ),
    ),
    (
        "hexagon",
        (
            ("LT1", 2, 2, 0, False),
            ("LT2", 6, 2, 180, False),
            ("MT", 2, 0, 0, False),
            ("ST1", 2, 0, 90, False),
            ("ST2", 3, 3, 180, False),
            ("SQ", 1, 1, 0, False),
            ("PL", 1, 3, 0, False),
        ),
    ),
    (
        "pentagon",
        (
            ("LT1", 0, 0, 0, False),
            ("LT2", 0, 4, 270, False),
            ("MT", 1, 3, 0, False),
            ("ST1", 1, 3, 90, False),
            ("ST2", 4, 2, 180, False),
            ("SQ", 4, 0, 0, False),
            ("PL", 1, 3, 0, True),
        ),
    ),
    (
        "parallelogram_a",
        (
            ("LT1", 4, 4, 270, False),
            ("LT2", 4, 0, 0, False),
            ("MT", 4, 4, 180, False),
            ("ST1", 4, 0, 90, False),
            ("ST2", 3, 3, 180, False),
            ("SQ", 4, 2, 90, False),
            ("PL", 3, 3, 180, True),
        ),
    ),
    (
        "iso_trapezoid",
        (
            ("LT1", 4, 6, 270, False),
            ("LT2", 6, 0, 90, False),
            ("MT", 4, 6, 180, False),
            ("ST1", 4, 2, 90, False),
            ("ST2", 3, 5, 180, False),
            ("SQ", 4, 4, 90, False),
            ("PL", 3, 5, 180, True),
        ),
    ),
    (
        "right_trapezoid_a",
        (
            ("LT1", 6, 0, 90, False),
            ("LT2", 2, 0, 0, False),
            ("MT", 4, 4, 270, False),
            ("ST1", 1, 1, 0, False),
            ("ST2", 4, 2, 90, False),
            ("SQ", 3, 1, 0, False),
            ("PL", 3, 1, 180, False),
        ),
    ),
    (
        "right_trapezoid_b",
        (
            ("LT1", 6, 2, 180, False),
            ("LT2", 0, 0, 0, False),
            ("MT", 5, 3, 90, False),
            ("ST1", 5, 5, 270, False),
            ("ST2", 2, 2, 0, False),
            ("SQ", 5, 3, 270, False),
            ("PL", 3, 3, 0, True),
        ),
    ),
    (
        "convex_quad",
        (
            ("LT1", 4, 4, 180, False),
            ("LT2", 0, 4, 270, False),
            ("MT", 3, 5, 90, False),
            ("ST1", 3, 7, 270, False),
            ("ST2", 0, 4, 0, False),
            ("SQ", 3, 5, 270, False),
            ("PL", 1, 5, 0, True),
        ),
    ),
    (
        "parallelogram_b",
        (
            ("LT1", 0, 4, 0, False),
            ("LT2", 0, 8, 270, False),
            ("MT", 4, 4, 180, False),
            ("ST1", 4, 0, 90, False),
            ("ST2", 3, 3, 180, False),
            ("SQ", 4, 2, 90, False),
            ("PL", 3, 3, 180, True),
        ),
    ),
)


def _check_deadline(deadline_mono: float | None) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError("Tangram puzzle generation exceeded deadline_mono.")


def _same_direction(u: Point2, v: Point2) -> bool:
    if u[0] * v[1] - u[1] * v[0] != 0:
        return False
    return (u[0] * v[0] + u[1] * v[1]) > 0


def _snap_assembly(
    piece_ids: Sequence[str],
    rng: random.Random,
    *,
    allow_45_root: bool = True,
    prefer_compact: bool = False,
    deadline_mono: float | None = None,
) -> tuple[list[TangramPlacement], tuple[Point2, ...]] | None:
    """Assemble ``piece_ids`` edge-to-edge into a single hole-free simple polygon."""
    _check_deadline(deadline_mono)
    root_angles = (0, 45, 90, 135, 180, 225, 270, 315) if allow_45_root else (0, 90, 180, 270)
    ang0 = rng.choice(root_angles)
    fl0 = piece_ids[0] == "PL" and rng.choice((False, True))
    pl0 = TangramPlacement.from_raw(piece_ids[0], 0, 0, ang0, fl0)
    placed: list[TangramPlacement] = [pl0]
    polys: list[tuple[Point2, ...]] = [pl0.vertices]
    boundary = extract_union_boundary(polys)
    if boundary is None:
        return None

    for pid in piece_ids[1:]:
        _check_deadline(deadline_mono)
        n = len(boundary)
        candidates: list[tuple[QSqrt2, QSqrt2, int, bool, tuple[Point2, ...]]] = []
        seen: set[tuple[int, bool, QSqrt2, QSqrt2]] = set()
        for bi in range(n):
            u = boundary[bi]
            v = boundary[(bi + 1) % n]
            bvec = (v[0] - u[0], v[1] - u[1])
            for ang, fl, lpoly, ledges in _PIECE_VARIANTS[pid]:
                for p0, p1, pvec in ledges:
                    if not _same_direction(bvec, pvec):
                        continue
                    tx1, ty1 = u[0] - p1[0], u[1] - p1[1]
                    tx2, ty2 = v[0] - p0[0], v[1] - p0[1]
                    offsets = [(tx1, ty1)]
                    if (tx2, ty2) != (tx1, ty1):
                        offsets.append((tx2, ty2))
                    for tx, ty in offsets:
                        key = (ang, fl, tx, ty)
                        if key not in seen:
                            seen.add(key)
                            candidates.append((tx, ty, ang, fl, lpoly))

        if not candidates:
            return None

        if prefer_compact:
            bxs = [pt[0] for pt in boundary]
            bys = [pt[1] for pt in boundary]
            bminx, bmaxx = min(bxs), max(bxs)
            bminy, bmaxy = min(bys), max(bys)
            pre_bbox: list[tuple[QSqrt2, float, QSqrt2, QSqrt2, int, bool, tuple[Point2, ...]]] = []
            for tx, ty, ang, fl, lpoly in candidates:
                wxs = [px + tx for px, _ in lpoly]
                wys = [py + ty for _, py in lpoly]
                bbox_a = (max(bmaxx, *wxs) - min(bminx, *wxs)) * (
                    max(bmaxy, *wys) - min(bminy, *wys)
                )
                pre_bbox.append((bbox_a, rng.random(), tx, ty, ang, fl, lpoly))
            pre_bbox.sort(key=lambda item: (item[0], item[1]))
            scored: list[tuple[QSqrt2, QSqrt2, float, QSqrt2, QSqrt2, int, bool, tuple[Point2, ...]]] = []
            for bbox_a, rval, tx, ty, ang, fl, lpoly in pre_bbox[:16]:
                wpts = [(px + tx, py + ty) for px, py in lpoly]
                hull_a = polygon_area(convex_hull([*boundary, *wpts]))
                scored.append((hull_a, bbox_a, rval, tx, ty, ang, fl, lpoly))
            scored.sort(key=lambda item: (item[0], item[1], item[2]))
            ordered = [item[3:] for item in scored]
        else:
            rng.shuffle(candidates)
            ordered = candidates

        chosen: tuple[QSqrt2, QSqrt2, int, bool, tuple[Point2, ...], tuple[Point2, ...]] | None = None
        for tx, ty, ang, fl, lpoly in ordered:
            _check_deadline(deadline_mono)
            wpoly = tuple((px + tx, py + ty) for px, py in lpoly)
            if any(polygons_overlap_interior(wpoly, op) for op in polys):
                continue
            next_bd = extract_union_boundary([*polys, wpoly])
            if next_bd is not None:
                chosen = (tx, ty, ang, fl, wpoly, next_bd)
                break

        if chosen is None:
            return None

        tx, ty, ang, fl, wpoly, next_bd = chosen
        placed.append(TangramPlacement(id=pid, x=tx, y=ty, angle=ang, flipped=fl, vertices=wpoly))
        polys.append(wpoly)
        boundary = next_bd

    return placed, boundary


def _mirror_placement_x(pl: TangramPlacement) -> TangramPlacement:
    """Reflect a placement across the x-axis ``(x, y) -> (x, -y)`` using valid Tangram transforms."""
    pid, x, y, ang, fl = pl.id, pl.x, pl.y, pl.angle, pl.flipped
    if pid == "PL":
        new_ang = (-ang) % 360
        return TangramPlacement.from_raw(pid, x, -y, new_ang, not fl)
    if pid in ("LT1", "LT2"):
        rx, ry = rotate45((QSqrt2(4, 0), _ZERO), -ang // 45)
        return TangramPlacement.from_raw(pid, x + rx, -y + ry, (180 - ang) % 360, False)
    if pid in ("ST1", "ST2"):
        rx, ry = rotate45((QSqrt2(2, 0), _ZERO), -ang // 45)
        return TangramPlacement.from_raw(pid, x + rx, -y + ry, (180 - ang) % 360, False)
    if pid == "MT":
        return TangramPlacement.from_raw(pid, x, -y, (270 - ang) % 360, False)
    # SQ
    return TangramPlacement.from_raw(pid, x, -y, (180 - ang) % 360, False)


def _rotate_placement_45(pl: TangramPlacement, steps: int) -> TangramPlacement:
    rx, ry = rotate45((pl.x, pl.y), steps)
    new_ang = (pl.angle + steps * 45) % 360
    return TangramPlacement.from_raw(pl.id, rx, ry, new_ang, pl.flipped)


def _normalize_to_first_quadrant(
    placements: Sequence[TangramPlacement],
    boundary: Sequence[Point2],
) -> tuple[list[TangramPlacement], tuple[Point2, ...]]:
    min_x = min(pt[0] for pt in boundary)
    min_y = min(pt[1] for pt in boundary)
    norm_placed = [
        TangramPlacement.from_raw(
            pl.id, pl.x - min_x, pl.y - min_y, pl.angle, pl.flipped
        )
        for pl in placements
    ]
    order_idx = {pid: idx for idx, pid in enumerate(ALL_PIECE_IDS)}
    norm_placed.sort(key=lambda p: order_idx[p.id])
    norm_bd = extract_union_boundary([p.vertices for p in norm_placed])
    assert norm_bd is not None
    return norm_placed, norm_bd


def _compute_metrics(
    tier: Tier,
    piece_ids: Sequence[str],
    target: Sequence[Point2],
    shape_family: str,
) -> dict[str, Any]:
    area = polygon_area(target)
    hull_area = polygon_area(convex_hull(target))
    nv = len(target)
    convexity_pct = exact_scaled_ratio(area, hull_area, 100)

    if tier == "easy":
        # concavity_score in 0..900 -> primary in 1040..1999
        concavity_ratio_500 = exact_scaled_ratio(hull_area - area, hull_area, 500)
        concavity_score = min(900, concavity_ratio_500 + nv * 5)
        primary = 1000 + 10 * len(piece_ids) + concavity_score
    elif tier == "medium":
        # compactness_score in 0..999 -> primary in 2000..2999
        comp_ratio_800 = exact_scaled_ratio(area, hull_area, 800)
        compactness_score = min(999, comp_ratio_800 + max(0, 16 - nv) * 10)
        primary = 2000 + compactness_score
    else:
        # hard: compactness_score in 0..999 -> primary in 3000..3999
        comp_ratio_900 = exact_scaled_ratio(area, hull_area, 900)
        compactness_score = min(999, comp_ratio_900 + max(0, 8 - nv) * 15)
        primary = 3000 + compactness_score

    return {
        "primary": primary,
        "piece_count": len(piece_ids),
        "vertex_count": nv,
        "convexity_pct": convexity_pct,
        "shape_family": shape_family,
    }


def _generate_easy(
    rng: random.Random,
    index: int,
    deadline_mono: float | None,
) -> tuple[list[TangramPlacement], tuple[Point2, ...], str]:
    target_count = 4 if index % 2 == 1 else 5
    allow_45 = (index % 3 == 0)
    for _ in range(120):
        _check_deadline(deadline_mono)
        subset = rng.sample(ALL_PIECE_IDS, target_count)
        rng.shuffle(subset)
        res = _snap_assembly(
            subset,
            rng,
            allow_45_root=allow_45,
            prefer_compact=False,
            deadline_mono=deadline_mono,
        )
        if res is None:
            continue
        placed, bd = res
        placed, bd = _normalize_to_first_quadrant(placed, bd)
        ok, _ = union_equals_target([p.vertices for p in placed], bd)
        if ok:
            return placed, bd, f"subset_{target_count}"
    raise RuntimeError("Failed to generate valid easy tangram puzzle.")


def _generate_medium(
    rng: random.Random,
    deadline_mono: float | None,
) -> tuple[list[TangramPlacement], tuple[Point2, ...], str]:
    for _ in range(120):
        _check_deadline(deadline_mono)
        order = list(ALL_PIECE_IDS)
        rng.shuffle(order)
        res = _snap_assembly(
            order,
            rng,
            allow_45_root=True,
            prefer_compact=False,
            deadline_mono=deadline_mono,
        )
        if res is None:
            continue
        placed, bd = res
        hull_area = polygon_area(convex_hull(bd))
        # Multi-corner indented / concave silhouette: >= 7 vertices and convexity < 0.85
        if len(bd) >= 7 and _SIXTEEN * 20 < hull_area * 17:
            placed, bd = _normalize_to_first_quadrant(placed, bd)
            ok, _ = union_equals_target([p.vertices for p in placed], bd)
            if ok:
                return placed, bd, "concave_7"
    raise RuntimeError("Failed to generate valid medium tangram puzzle.")


def _generate_hard(
    rng: random.Random,
    index: int,
    deadline_mono: float | None,
) -> tuple[list[TangramPlacement], tuple[Point2, ...], str]:
    _check_deadline(deadline_mono)
    # Index 9 (and every 10th) tries dynamic compact near-convex generation first for extra variety
    if index % 9 == 0:
        for _ in range(25):
            _check_deadline(deadline_mono)
            order = ["LT1", "LT2", "MT", "SQ", "PL", "ST1", "ST2"]
            # Perturb tail order for shape variety while keeping LTs anchored compactly
            tail = order[2:]
            rng.shuffle(tail)
            order = order[:2] + tail
            res = _snap_assembly(
                order,
                rng,
                allow_45_root=True,
                prefer_compact=True,
                deadline_mono=deadline_mono,
            )
            if res is None:
                continue
            placed, bd = res
            hull_area = polygon_area(convex_hull(bd))
            if len(bd) <= 6 or _SIXTEEN * 20 >= hull_area * 17:
                placed, bd = _normalize_to_first_quadrant(placed, bd)
                ok, _ = union_equals_target([p.vertices for p in placed], bd)
                if ok:
                    return placed, bd, "compact_7"

    arch_idx = (index - 1) % len(_CONVEX_ARCHETYPES)
    family, raw_items = _CONVEX_ARCHETYPES[arch_idx]
    placed = [
        TangramPlacement.from_raw(pid, x, y, ang, fl)
        for pid, x, y, ang, fl in raw_items
    ]
    if rng.choice((False, True)):
        placed = [_mirror_placement_x(pl) for pl in placed]
    rot_steps = rng.randrange(8)
    if rot_steps:
        placed = [_rotate_placement_45(pl, rot_steps) for pl in placed]

    bd = extract_union_boundary([pl.vertices for pl in placed])
    assert bd is not None, f"Broken archetype {family!r}"
    placed, bd = _normalize_to_first_quadrant(placed, bd)
    ok, diag = union_equals_target([pl.vertices for pl in placed], bd)
    assert ok, f"Archetype {family!r} failed union_equals_target: {diag}"
    return placed, bd, family


def generate_tangram_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str = "1.0",
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, exact Q(sqrt(2)) Tangram PuzzleSpec for ``tier``."""
    _check_deadline(deadline_mono)
    puzzle_seed = rng.getrandbits(32)

    if tier == "easy":
        placed, target_bd, family = _generate_easy(rng, index, deadline_mono)
    elif tier == "medium":
        placed, target_bd, family = _generate_medium(rng, deadline_mono)
    elif tier == "hard":
        placed, target_bd, family = _generate_hard(rng, index, deadline_mono)
    else:
        raise ValueError(f"Unsupported Tangram tier: {tier!r}")

    piece_ids = [pl.id for pl in placed]
    target_q = [[format_qsqrt2(x), format_qsqrt2(y)] for x, y in target_bd]
    payload: dict[str, Any] = {
        "pieces": piece_ids,
        "target": target_q,
    }
    witness: dict[str, Any] = {
        "tool_calls": [
            {
                "name": "place",
                "arguments": {"pieces": [pl.to_tool_dict() for pl in placed]},
            },
            {"name": "submit", "arguments": {}},
        ]
    }
    metrics = _compute_metrics(tier, piece_ids, target_bd, family)
    return PuzzleSpec(
        id=f"tangram-{tier}-{index:02d}",
        game_id="tangram",
        tier=tier,
        seed=puzzle_seed,
        payload=payload,
        witness=witness,
        puzzle_hash=compute_puzzle_hash("tangram", payload, rules_version),
        difficulty_metrics=metrics,
    )
