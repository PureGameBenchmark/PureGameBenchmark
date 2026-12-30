"""Deterministic 3-tier generator for marble_run (game19) 3D voxel track puzzles."""
from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Any

from puregamebench.core.protocol import (
    LevelLimits,
    PuzzleSpec,
    Tier,
    compute_puzzle_hash,
)
from puregamebench.games.marble_run.engine import (
    BLOCK_KINDS,
    Coord3D,
    FACE_DELTAS,
    GoalSpec,
    HORIZ_FACES,
    MarbleRunGame,
    OPPOSITE_FACE,
    PlacedBlock,
    StartSpec,
    drop_rot_for_entry,
    ramp_rot_for_exit,
    rotate_face,
    simulate_layout,
    straight_rot_for_face,
    turn_rot_for_faces,
)


@dataclass(frozen=True)
class MarbleRunTierSpec:
    """Tier configuration parameters for marble_run puzzle generation."""

    rows: int
    cols: int
    layers: int
    max_momentum: int
    min_checkpoints: int
    max_checkpoints: int
    min_decoys: int
    max_decoys: int
    min_drops: int
    min_track_blocks: int
    min_turns: int
    max_total_blocks: int
    min_extra_obstacles: int
    max_extra_obstacles: int
    require_double_cross: bool
    primary_base: int
    decoy_pool: tuple[str, ...]


MARBLE_RUN_TIER_SPECS: dict[Tier, MarbleRunTierSpec] = {
    "easy": MarbleRunTierSpec(
        rows=4,
        cols=4,
        layers=3,
        max_momentum=3,
        min_checkpoints=0,
        max_checkpoints=0,
        min_decoys=0,
        max_decoys=0,
        min_drops=2,
        min_track_blocks=6,
        min_turns=2,
        max_total_blocks=24,
        min_extra_obstacles=1,
        max_extra_obstacles=3,
        require_double_cross=False,
        primary_base=1000,
        decoy_pool=(),
    ),
    "medium": MarbleRunTierSpec(
        rows=5,
        cols=5,
        layers=4,
        max_momentum=4,
        min_checkpoints=1,
        max_checkpoints=2,
        min_decoys=0,
        max_decoys=1,
        min_drops=3,
        min_track_blocks=10,
        min_turns=3,
        max_total_blocks=48,
        min_extra_obstacles=3,
        max_extra_obstacles=6,
        require_double_cross=False,
        primary_base=2000,
        decoy_pool=("straight", "turn", "spacer"),
    ),
    "hard": MarbleRunTierSpec(
        rows=6,
        cols=6,
        layers=5,
        max_momentum=7,
        min_checkpoints=2,
        max_checkpoints=3,
        min_decoys=1,
        max_decoys=2,
        min_drops=4,
        min_track_blocks=15,
        min_turns=5,
        max_total_blocks=84,
        min_extra_obstacles=5,
        max_extra_obstacles=10,
        require_double_cross=True,
        primary_base=3000,
        decoy_pool=("straight", "turn", "drop", "ramp", "spacer"),
    ),
}

_MAX_ATTEMPTS = 2500


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"marble_run puzzle generation exceeded deadline ({context}).")


def compute_marble_run_primary(tier: Tier, payload: dict[str, Any]) -> int:
    """Compute strictly tier-banded numeric ``difficulty_metrics['primary']``."""
    spec = MARBLE_RUN_TIER_SPECS[tier]
    rows = int(payload["rows"])
    cols = int(payload["cols"])
    layers = int(payload["layers"])
    inv = payload["inventory"]
    track_blocks = sum(
        int(inv[k]) for k in ("straight", "turn", "drop", "ramp", "cross")
    )
    spacers = int(inv["spacer"])
    crosses = int(inv["cross"])
    checkpoints = len(payload["checkpoints"])
    obstacles = len(payload["obstacles"])

    offset = (
        rows * cols * layers
        + track_blocks * 11
        + spacers * 3
        + crosses * 40
        + checkpoints * 32
        + obstacles * 5
    )
    offset = max(0, min(999, offset))
    return spec.primary_base + offset


def _step_rc(r: int, c: int, face: str) -> tuple[int, int]:
    dr, dc, _ = FACE_DELTAS[face]
    return (r + dr, c + dc)


def _in_rc(r: int, c: int, rows: int, cols: int) -> bool:
    return 0 <= r < rows and 0 <= c < cols


def _build_double_cross_layer(
    rows: int,
    cols: int,
    z: int,
    entry_rc: tuple[int, int],
    fixed_exit_dir: str | None,
    blocked_rc: set[tuple[int, int]],
    rng: random.Random,
) -> tuple[dict[Coord3D, PlacedBlock], tuple[int, int], str, list[Coord3D]] | None:
    """Construct a same-layer track performing a real orthogonal double-traversal of a ``cross``.

    Assumes ``max_momentum >= 7`` starting at ``entry_rc`` (``start`` if ``fixed_exit_dir``
    is set, otherwise a ``ramp`` placed at ``entry_rc``).
    Returns ``(layer_blocks, end_rc, end_arrival_face, loop_turn_coords)`` where
    ``end_rc`` is left unassigned so the caller places either ``drop`` (z > 0) or ``goal`` (z == 0).
    """
    dirs = [fixed_exit_dir] if fixed_exit_dir is not None else list(HORIZ_FACES)
    rng.shuffle(dirs)
    side_rots = [90, 270]
    rng.shuffle(side_rots)
    lead_steps = [1, 2]
    rng.shuffle(lead_steps)

    er, ec = entry_rc
    for d_in in dirs:
        for k in lead_steps:
            # Build optional pre-cross straight segment (k=1: adjacent, k=2: 1 straight)
            pre_cells: list[tuple[int, int]] = []
            cur_r, cur_c = er, ec
            ok = True
            for _ in range(k - 1):
                cur_r, cur_c = _step_rc(cur_r, cur_c, d_in)
                if not _in_rc(cur_r, cur_c, rows, cols) or (cur_r, cur_c) in blocked_rc:
                    ok = False
                    break
                pre_cells.append((cur_r, cur_c))
            if not ok:
                continue

            xr, xc = _step_rc(cur_r, cur_c, d_in)
            if not _in_rc(xr, xc, rows, cols) or (xr, xc) in blocked_rc:
                continue

            for srot in side_rots:
                d_side = rotate_face(d_in, srot)
                d_back = OPPOSITE_FACE[d_in]
                d_out = OPPOSITE_FACE[d_side]

                p1 = _step_rc(xr, xc, d_in)
                p2 = _step_rc(p1[0], p1[1], d_side)
                p3 = _step_rc(p2[0], p2[1], d_back)
                p_out = _step_rc(xr, xc, d_out)

                used = {entry_rc, *pre_cells, (xr, xc), p1, p2, p3, p_out}
                expected_count = 1 + len(pre_cells) + 5
                if len(used) != expected_count:
                    continue
                if any(
                    not _in_rc(rr, cc, rows, cols) or (rr, cc) in blocked_rc
                    for rr, cc in (p1, p2, p3, p_out)
                ):
                    continue

                layer_blocks: dict[Coord3D, PlacedBlock] = {}
                if fixed_exit_dir is None:
                    layer_blocks[(er, ec, z)] = PlacedBlock("ramp", ramp_rot_for_exit(d_in))
                for pr, pc in pre_cells:
                    layer_blocks[(pr, pc, z)] = PlacedBlock(
                        "straight", straight_rot_for_face(d_in)
                    )

                layer_blocks[(xr, xc, z)] = PlacedBlock("cross", 0)
                layer_blocks[(p1[0], p1[1], z)] = PlacedBlock(
                    "turn", turn_rot_for_faces(d_back, d_side)
                )
                layer_blocks[(p2[0], p2[1], z)] = PlacedBlock(
                    "turn", turn_rot_for_faces(d_out, d_back)
                )
                layer_blocks[(p3[0], p3[1], z)] = PlacedBlock(
                    "turn", turn_rot_for_faces(d_in, d_out)
                )
                loop_turns = [
                    (p1[0], p1[1], z),
                    (p2[0], p2[1], z),
                    (p3[0], p3[1], z),
                ]

                # When k == 1, we arrive at p_out with momentum == 1 (1 optional extra step).
                if k == 1 and rng.random() < 0.55:
                    ext_dirs = [d_out, rotate_face(d_out, 90), rotate_face(d_out, 270)]
                    rng.shuffle(ext_dirs)
                    for d_ext in ext_dirs:
                        p_ext = _step_rc(p_out[0], p_out[1], d_ext)
                        if (
                            _in_rc(p_ext[0], p_ext[1], rows, cols)
                            and p_ext not in blocked_rc
                            and p_ext not in used
                        ):
                            arr_at_out = OPPOSITE_FACE[d_out]
                            if d_ext == d_out:
                                layer_blocks[(p_out[0], p_out[1], z)] = PlacedBlock(
                                    "straight", straight_rot_for_face(d_out)
                                )
                            else:
                                layer_blocks[(p_out[0], p_out[1], z)] = PlacedBlock(
                                    "turn", turn_rot_for_faces(arr_at_out, d_ext)
                                )
                            return (
                                layer_blocks,
                                p_ext,
                                OPPOSITE_FACE[d_ext],
                                loop_turns,
                            )

                return (
                    layer_blocks,
                    p_out,
                    OPPOSITE_FACE[d_out],
                    loop_turns,
                )
    return None


def _build_normal_layer(
    rows: int,
    cols: int,
    z: int,
    entry_rc: tuple[int, int],
    fixed_exit_dir: str | None,
    blocked_rc: set[tuple[int, int]],
    min_steps: int,
    max_steps: int,
    prefer_turn: bool,
    rng: random.Random,
) -> tuple[dict[Coord3D, PlacedBlock], tuple[int, int], str] | None:
    """Build a non-self-intersecting horizontal track segment on layer ``z``.

    Returns ``(layer_blocks, end_rc, end_arrival_face)`` with ``end_rc`` unassigned.
    """
    target_steps = rng.randint(min_steps, max_steps)
    er, ec = entry_rc

    def _dfs(
        cur_r: int,
        cur_c: int,
        cur_dir: str,
        step_idx: int,
        visited: set[tuple[int, int]],
        trail: list[tuple[int, int, str, str]],
    ) -> tuple[list[tuple[int, int, str, str]], tuple[int, int], str] | None:
        nr, nc = _step_rc(cur_r, cur_c, cur_dir)
        if not _in_rc(nr, nc, rows, cols) or (nr, nc) in blocked_rc or (nr, nc) in visited:
            return None
        arrival = OPPOSITE_FACE[cur_dir]
        if step_idx == target_steps:
            return (trail, (nr, nc), arrival)

        turns = [rotate_face(cur_dir, 90), rotate_face(cur_dir, 270)]
        rng.shuffle(turns)
        if prefer_turn and rng.random() < 0.72:
            candidates = [*turns, cur_dir]
        else:
            candidates = [cur_dir, *turns]
            rng.shuffle(candidates)

        visited.add((nr, nc))
        for ndir in candidates:
            trail.append((nr, nc, arrival, ndir))
            res = _dfs(nr, nc, ndir, step_idx + 1, visited, trail)
            if res is not None:
                return res
            trail.pop()
        visited.remove((nr, nc))
        return None

    start_dirs = [fixed_exit_dir] if fixed_exit_dir is not None else list(HORIZ_FACES)
    rng.shuffle(start_dirs)
    for sdir in start_dirs:
        visited = {entry_rc}
        found = _dfs(er, ec, sdir, 1, visited, [])
        if found is None:
            continue
        trail, end_rc, end_arrival = found
        layer_blocks: dict[Coord3D, PlacedBlock] = {}
        if fixed_exit_dir is None:
            layer_blocks[(er, ec, z)] = PlacedBlock("ramp", ramp_rot_for_exit(sdir))
        for rr, cc, arr_f, ex_f in trail:
            if ex_f == OPPOSITE_FACE[arr_f]:
                layer_blocks[(rr, cc, z)] = PlacedBlock(
                    "straight", straight_rot_for_face(ex_f)
                )
            else:
                layer_blocks[(rr, cc, z)] = PlacedBlock(
                    "turn", turn_rot_for_faces(arr_f, ex_f)
                )
        return layer_blocks, end_rc, end_arrival
    return None


def _add_minimal_spacers(
    layers: int,
    fixed: set[Coord3D],
    blocks: dict[Coord3D, PlacedBlock],
) -> None:
    """Fill every unsupported cell below a placed block with a ``spacer``."""
    for z in range(layers - 1, 0, -1):
        for r, c, bz in list(blocks.keys()):
            if bz != z:
                continue
            below = (r, c, z - 1)
            if below not in fixed and below not in blocks:
                blocks[below] = PlacedBlock("spacer", 0)


def _add_supported_obstacles(
    spec: MarbleRunTierSpec,
    start: StartSpec,
    goal: GoalSpec,
    obstacles: set[Coord3D],
    blocks: dict[Coord3D, PlacedBlock],
    rng: random.Random,
) -> None:
    """Add ground-supported obstacle pillars in completely unoccupied columns."""
    occupied_cols: set[tuple[int, int]] = {
        (start.r, start.c),
        (goal.r, goal.c),
    }
    for r, c, _ in blocks:
        occupied_cols.add((r, c))

    free_cols = [
        (r, c)
        for r in range(spec.rows)
        for c in range(spec.cols)
        if (r, c) not in occupied_cols
    ]
    if not free_cols:
        return

    # Prefer columns close to the bounding box / midpoint between start and goal to block shortcuts.
    mid_r = 0.5 * (start.r + goal.r)
    mid_c = 0.5 * (start.c + goal.c)
    rng.shuffle(free_cols)
    free_cols.sort(
        key=lambda rc: abs(rc[0] - mid_r) + abs(rc[1] - mid_c) + rng.uniform(0.0, 1.5)
    )

    target = rng.randint(spec.min_extra_obstacles, spec.max_extra_obstacles)
    added = 0
    max_h = max(1, spec.layers - 1)
    for r, c in free_cols:
        if added >= target:
            break
        remaining = target - added
        height = rng.randint(1, min(max_h, remaining))
        for z in range(height):
            obstacles.add((r, c, z))
            added += 1


def _try_generate_candidate(
    tier: Tier,
    spec: MarbleRunTierSpec,
    limits: LevelLimits,
    rng: random.Random,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]] | None:
    rows, cols, layers = spec.rows, spec.cols, spec.layers
    sr = rng.randrange(rows)
    sc = rng.randrange(cols)
    valid_exits = [
        f for f in HORIZ_FACES if _in_rc(*_step_rc(sr, sc, f), rows, cols)
    ]
    if not valid_exits:
        return None
    start_exit = rng.choice(valid_exits)
    start = StartSpec(sr, sc, layers - 1, start_exit)

    obstacles: set[Coord3D] = {(sr, sc, z) for z in range(layers - 1)}
    blocked_rc: set[tuple[int, int]] = {(sr, sc)}

    cross_z: int | None = None
    if spec.require_double_cross:
        # Favor lower/mid layers (0..2) to keep spacer support compact while varying layout.
        cross_z = rng.choice([0, 1, 1, 2, 2, 3])

    blocks: dict[Coord3D, PlacedBlock] = {}
    loop_turns_all: list[Coord3D] = []
    cur_rc = (sr, sc)
    goal: GoalSpec | None = None

    for z in range(layers - 1, -1, -1):
        is_top = z == layers - 1
        fixed_exit = start_exit if is_top else None

        if cross_z is not None and z == cross_z:
            built = _build_double_cross_layer(
                rows, cols, z, cur_rc, fixed_exit, blocked_rc, rng
            )
            if built is None:
                return None
            layer_blocks, end_rc, end_arrival, loop_turns = built
            blocks.update(layer_blocks)
            loop_turns_all.extend(loop_turns)
        else:
            # Allow occasional stacked multi-layer drop shaft on medium/hard (non-top, non-bottom).
            if (
                not is_top
                and z > 0
                and tier in ("medium", "hard")
                and rng.random() < 0.14
            ):
                shaft_rot = rng.choice((0, 90, 180, 270))
                blocks[(cur_rc[0], cur_rc[1], z)] = PlacedBlock("drop", shaft_rot)
                continue

            # Allow occasional top-entry goal (G<T) on easy/medium for variety.
            if (
                not is_top
                and z == 0
                and tier in ("easy", "medium")
                and rng.random() < 0.15
                and abs(cur_rc[0] - sr) + abs(cur_rc[1] - sc) >= 2
            ):
                goal = GoalSpec(cur_rc[0], cur_rc[1], 0, "T")
                break

            if tier == "easy":
                lo, hi = 2, min(3, spec.max_momentum)
            elif tier == "medium":
                lo, hi = 2, min(4, spec.max_momentum)
            else:
                lo, hi = 2, min(4, spec.max_momentum)

            built_norm = _build_normal_layer(
                rows,
                cols,
                z,
                cur_rc,
                fixed_exit,
                blocked_rc,
                lo,
                hi,
                prefer_turn=True,
                rng=rng,
            )
            if built_norm is None:
                return None
            layer_blocks, end_rc, end_arrival = built_norm
            blocks.update(layer_blocks)

        if z > 0:
            blocks[(end_rc[0], end_rc[1], z)] = PlacedBlock(
                "drop", drop_rot_for_entry(end_arrival)
            )
            cur_rc = end_rc
        else:
            goal = GoalSpec(end_rc[0], end_rc[1], 0, end_arrival)

    if goal is None or goal.coord == start.coord:
        return None
    if abs(goal.r - start.r) + abs(goal.c - start.c) < 2 and tier == "easy":
        return None

    track_coords = list(blocks.keys())
    turn_count = sum(1 for blk in blocks.values() if blk.kind == "turn")
    if len(track_coords) < spec.min_track_blocks or turn_count < spec.min_turns:
        return None

    # Fill minimal spacer support underneath elevated track blocks.
    fixed_base = {start.coord, goal.coord} | obstacles
    _add_minimal_spacers(layers, fixed_base, blocks)

    if len(blocks) > spec.max_total_blocks:
        return None

    # Add ground-supported obstacle pillars in unoccupied columns.
    _add_supported_obstacles(spec, start, goal, obstacles, blocks, rng)

    # Select checkpoints among player track blocks (never spacers).
    cp_count = rng.randint(spec.min_checkpoints, spec.max_checkpoints)
    checkpoints: list[Coord3D] = []
    used_layers: set[int] = set()
    if cp_count > 0:
        if spec.require_double_cross and loop_turns_all:
            # Force traversal through the 2x2 double-cross loop!
            loop_pick = rng.choice(loop_turns_all)
            checkpoints.append(loop_pick)
            used_layers.add(loop_pick[2])

        non_start_adj = _step_rc(start.r, start.c, start.exit_face)
        candidates = [
            coord
            for coord in track_coords
            if coord not in checkpoints
            and coord != (non_start_adj[0], non_start_adj[1], start.z)
        ]
        rng.shuffle(candidates)
        # Prefer spreading checkpoints across distinct layers and turns/ramps/crosses.
        candidates.sort(
            key=lambda c: (
                0 if c[2] not in used_layers else 1,
                0 if blocks[c].kind in ("turn", "cross", "ramp") else 1,
            )
        )
        for coord in candidates:
            if len(checkpoints) >= cp_count:
                break
            checkpoints.append(coord)
            used_layers.add(coord[2])

    if not (spec.min_checkpoints <= len(checkpoints) <= spec.max_checkpoints):
        return None

    checkpoints_sorted = sorted(checkpoints, key=lambda t: (t[2], t[0], t[1]))
    obstacles_sorted = sorted(obstacles, key=lambda t: (t[2], t[0], t[1]))

    # Compute exact inventory + optional decoys.
    inventory: dict[str, int] = {k: 0 for k in BLOCK_KINDS}
    for blk in blocks.values():
        inventory[blk.kind] += 1

    decoy_count = rng.randint(spec.min_decoys, spec.max_decoys)
    for _ in range(decoy_count):
        if spec.decoy_pool:
            dk = rng.choice(spec.decoy_pool)
            inventory[dk] += 1

    if tier == "easy" and inventory["cross"] != 0:
        return None

    # Verify empty board fails simulate().
    empty_sim = simulate_layout(
        rows,
        cols,
        layers,
        spec.max_momentum,
        start,
        goal,
        obstacles,
        set(checkpoints_sorted),
        {},
    )
    if empty_sim.ok:
        return None

    # Verify full witness layout solves and meets all structural constraints.
    win_sim = simulate_layout(
        rows,
        cols,
        layers,
        spec.max_momentum,
        start,
        goal,
        obstacles,
        set(checkpoints_sorted),
        blocks,
    )
    if not win_sim.ok:
        return None
    if win_sim.drops_count < spec.min_drops:
        return None
    if spec.require_double_cross and len(win_sim.double_crossed) < 1:
        return None

    payload: dict[str, Any] = {
        "rows": rows,
        "cols": cols,
        "layers": layers,
        "max_momentum": spec.max_momentum,
        "start": start.to_dict(),
        "goal": goal.to_dict(),
        "obstacles": [{"r": r, "c": c, "z": z} for r, c, z in obstacles_sorted],
        "checkpoints": [{"r": r, "c": c, "z": z} for r, c, z in checkpoints_sorted],
        "inventory": inventory,
    }

    # Build witness sorted by ascending z so every chunk is independently ground-supported.
    ordered_blocks = [
        {"r": r, "c": c, "z": z, "kind": blk.kind, "rot": blk.rot}
        for (r, c, z), blk in sorted(
            blocks.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])
        )
    ]
    batch_sz = max(1, limits.max_batch_size)
    tool_calls: list[dict[str, Any]] = []
    for offset in range(0, len(ordered_blocks), batch_sz):
        chunk = ordered_blocks[offset : offset + batch_sz]
        tool_calls.append({"name": "place_blocks", "arguments": {"blocks": chunk}})
    tool_calls.append({"name": "simulate", "arguments": {}})

    total_steps = len(ordered_blocks) + 1
    if len(tool_calls) > limits.max_tool_calls or total_steps > limits.max_steps:
        return None

    # Double-check via full MarbleRunGame validation/replay.
    game = MarbleRunGame(payload)
    for tc in tool_calls[:-1]:
        items = [
            (b["r"], b["c"], b["z"], b["kind"], b["rot"])
            for b in tc["arguments"]["blocks"]
        ]
        _, err = game.place_blocks(items)
        if err is not None:
            return None
    final_sim = game.simulate()
    if not final_sim.ok:
        return None

    metrics: dict[str, Any] = {
        "primary": compute_marble_run_primary(tier, payload),
        "rows": rows,
        "cols": cols,
        "layers": layers,
        "max_momentum": spec.max_momentum,
        "track_blocks": len(track_coords),
        "spacer_blocks": sum(1 for b in blocks.values() if b.kind == "spacer"),
        "decoy_blocks": decoy_count,
        "obstacles": len(obstacles_sorted),
        "checkpoints": len(checkpoints_sorted),
        "drops": final_sim.drops_count,
        "double_crosses": len(final_sim.double_crossed),
        "path_nodes": len(final_sim.path),
    }
    return payload, tool_calls, metrics


def generate_marble_run_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Deterministically generate and self-verify one ``marble_run`` puzzle."""
    spec = MARBLE_RUN_TIER_SPECS.get(tier)
    if spec is None:
        raise ValueError(f"Unsupported marble_run tier: {tier!r}.")

    puzzle_seed = rng.randrange(0, 2**31)
    local_rng = random.Random(puzzle_seed)

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if attempt == 1 or attempt % 16 == 0:
            _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")
        result = _try_generate_candidate(tier, spec, limits, local_rng)
        if result is None:
            continue
        payload, tool_calls, metrics = result
        puzzle_hash = compute_puzzle_hash("marble_run", payload, rules_version)
        return PuzzleSpec(
            id=f"marble_run-{tier}-{index:02d}",
            game_id="marble_run",
            tier=tier,
            seed=puzzle_seed,
            payload=payload,
            witness={"tool_calls": tool_calls},
            puzzle_hash=puzzle_hash,
            difficulty_metrics=metrics,
        )

    raise RuntimeError(
        f"Failed to generate marble_run puzzle for tier={tier!r} after {_MAX_ATTEMPTS} attempts."
    )
