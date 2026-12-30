"""Pure-Python 3D voxel track assembly state machine for marble_run (game19)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

Coord3D = tuple[int, int, int]

HORIZ_FACES: tuple[str, ...] = ("N", "E", "S", "W")
ALL_FACES: tuple[str, ...] = ("N", "E", "S", "W", "T", "B")
GOAL_ENTRY_FACES: tuple[str, ...] = ("N", "E", "S", "W", "T")
VALID_ROTATIONS: tuple[int, ...] = (0, 90, 180, 270)
BLOCK_KINDS: tuple[str, ...] = (
    "straight",
    "turn",
    "drop",
    "ramp",
    "cross",
    "spacer",
)
FAILURE_REASONS: tuple[str, ...] = (
    "out_of_bounds",
    "empty_cell",
    "hit_obstacle",
    "blocked_face",
    "out_of_momentum",
    "wrong_goal_face",
    "missing_checkpoints",
)

FACE_DELTAS: dict[str, tuple[int, int, int]] = {
    "N": (-1, 0, 0),
    "E": (0, 1, 0),
    "S": (1, 0, 0),
    "W": (0, -1, 0),
    "T": (0, 0, 1),
    "B": (0, 0, -1),
}

OPPOSITE_FACE: dict[str, str] = {
    "N": "S",
    "S": "N",
    "E": "W",
    "W": "E",
    "T": "B",
    "B": "T",
}

_BASE_CHANNELS: dict[str, dict[str, str]] = {
    "straight": {"W": "E", "E": "W"},
    "turn": {"N": "E", "E": "N"},
    "drop": {"W": "B", "T": "B"},
    "ramp": {"T": "E"},
    "cross": {"W": "E", "E": "W", "N": "S", "S": "N"},
    "spacer": {},
}


def is_strict_int(value: Any) -> bool:
    """Return True if ``value`` is an ``int`` and explicitly NOT a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def rotate_face(face: str, rot: int) -> str:
    """Rotate a face clockwise (top-down: N -> E -> S -> W -> N) by ``rot`` degrees."""
    if not is_strict_int(rot) or rot not in VALID_ROTATIONS:
        raise ValueError(f"Invalid rotation {rot!r}; must be one of {VALID_ROTATIONS}.")
    if face in ("T", "B"):
        return face
    if face not in HORIZ_FACES:
        raise ValueError(f"Invalid face {face!r}; must be one of {ALL_FACES}.")
    idx = HORIZ_FACES.index(face)
    return HORIZ_FACES[(idx + rot // 90) % 4]


def normalize_rot(kind: str, rot: int) -> int:
    """Return canonical rotation for ``kind`` given a valid rotation in {0, 90, 180, 270}."""
    if kind not in _BASE_CHANNELS:
        raise ValueError(f"Unknown block kind {kind!r}; expected one of {BLOCK_KINDS}.")
    if not is_strict_int(rot) or rot not in VALID_ROTATIONS:
        raise ValueError(f"Invalid rotation {rot!r}; expected one of {VALID_ROTATIONS}.")
    if kind in ("cross", "spacer"):
        return 0
    if kind == "straight":
        return rot % 180
    return rot


def _build_channel_table() -> dict[tuple[str, int], dict[str, str]]:
    table: dict[tuple[str, int], dict[str, str]] = {}
    for kind, base_map in _BASE_CHANNELS.items():
        for rot in VALID_ROTATIONS:
            rotated = {
                rotate_face(entry, rot): rotate_face(exit_f, rot)
                for entry, exit_f in base_map.items()
            }
            table[(kind, rot)] = rotated
    return table


_CHANNEL_TABLE: dict[tuple[str, int], dict[str, str]] = _build_channel_table()


def block_channels(kind: str, rot: int = 0) -> dict[str, str]:
    """Return ``entry_face -> exit_face`` mapping for ``(kind, rot)``."""
    if kind not in _BASE_CHANNELS:
        raise ValueError(f"Unknown block kind {kind!r}.")
    if not is_strict_int(rot) or rot not in VALID_ROTATIONS:
        raise ValueError(f"Invalid rotation {rot!r}.")
    return dict(_CHANNEL_TABLE[(kind, rot)])


def block_exit_face(kind: str, rot: int, entry_face: str) -> str | None:
    """Return exit face when entering ``(kind, rot)`` through ``entry_face``, or None."""
    return _CHANNEL_TABLE[(kind, rot)].get(entry_face)


def turn_rot_for_faces(face_a: str, face_b: str) -> int:
    """Return the unique ``turn`` rotation connecting two perpendicular horizontal faces."""
    target = {face_a, face_b}
    for rot in VALID_ROTATIONS:
        ch = _CHANNEL_TABLE[("turn", rot)]
        if set(ch.keys()) == target:
            return rot
    raise ValueError(f"No turn block connects faces {face_a!r} and {face_b!r}.")


def drop_rot_for_entry(entry_face: str) -> int:
    """Return the ``drop`` rotation accepting horizontal entry on ``entry_face``."""
    for rot in VALID_ROTATIONS:
        if _CHANNEL_TABLE[("drop", rot)].get(entry_face) == "B":
            return rot
    raise ValueError(f"No drop block accepts horizontal entry face {entry_face!r}.")


def ramp_rot_for_exit(exit_face: str) -> int:
    """Return the ``ramp`` rotation exiting horizontally on ``exit_face``."""
    for rot in VALID_ROTATIONS:
        if _CHANNEL_TABLE[("ramp", rot)].get("T") == exit_face:
            return rot
    raise ValueError(f"No ramp block exits through face {exit_face!r}.")


def straight_rot_for_face(face: str) -> int:
    """Return canonical ``straight`` rotation (0 for W-E, 90 for N-S)."""
    if face in ("W", "E"):
        return 0
    if face in ("N", "S"):
        return 90
    raise ValueError(f"No straight block aligns with face {face!r}.")


@dataclass(frozen=True)
class StartSpec:
    """Fixed launcher voxel."""

    r: int
    c: int
    z: int
    exit_face: str

    @property
    def coord(self) -> Coord3D:
        return (self.r, self.c, self.z)

    def to_dict(self) -> dict[str, Any]:
        return {"r": self.r, "c": self.c, "z": self.z, "exit_face": self.exit_face}


@dataclass(frozen=True)
class GoalSpec:
    """Fixed catch-gate target voxel."""

    r: int
    c: int
    z: int
    entry_face: str

    @property
    def coord(self) -> Coord3D:
        return (self.r, self.c, self.z)

    def to_dict(self) -> dict[str, Any]:
        return {"r": self.r, "c": self.c, "z": self.z, "entry_face": self.entry_face}


@dataclass(frozen=True)
class PlacedBlock:
    """Single player-placed 1x1x1 voxel track block (with canonical rotation)."""

    kind: str
    rot: int


@dataclass(frozen=True)
class SimStep:
    """Single node along a deterministic sphere simulation trajectory."""

    r: int
    c: int
    z: int
    entry_face: str | None
    exit_face: str | None
    momentum: int

    @property
    def coord(self) -> Coord3D:
        return (self.r, self.c, self.z)

    def to_dict(self) -> dict[str, Any]:
        return {
            "r": self.r,
            "c": self.c,
            "z": self.z,
            "entry_face": self.entry_face,
            "exit_face": self.exit_face,
            "momentum": self.momentum,
        }


@dataclass(frozen=True)
class SimResult:
    """Outcome of one deterministic sphere simulation run."""

    ok: bool
    reason: str
    path: tuple[SimStep, ...]
    checkpoints_hit: tuple[Coord3D, ...]
    missing_checkpoints: tuple[Coord3D, ...]
    stop_voxel: Coord3D
    stop_face: str | None
    target_voxel: Coord3D | None
    final_momentum: int
    double_crossed: tuple[Coord3D, ...]
    drops_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "checkpoints_hit": [
                {"r": r, "c": c, "z": z} for r, c, z in self.checkpoints_hit
            ],
            "stop_voxel": {
                "r": self.stop_voxel[0],
                "c": self.stop_voxel[1],
                "z": self.stop_voxel[2],
            },
            "stop_face": self.stop_face,
            "final_momentum": self.final_momentum,
            "path": [step.to_dict() for step in self.path],
        }


@dataclass(frozen=True)
class ParsedPayload:
    """Validated immutable puzzle payload."""

    rows: int
    cols: int
    layers: int
    max_momentum: int
    start: StartSpec
    goal: GoalSpec
    obstacles: tuple[Coord3D, ...]
    checkpoints: tuple[Coord3D, ...]
    inventory: dict[str, int]


def _check_coord_dict(
    raw: Any,
    label: str,
    rows: int,
    cols: int,
    layers: int,
    extra_required: set[str] | None = None,
) -> Coord3D:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a dict.")
    expected = {"r", "c", "z"} | (extra_required or set())
    keys = set(raw.keys())
    if keys != expected:
        raise ValueError(f"{label} must have exact keys {sorted(expected)}, got {sorted(keys)}.")
    r, c, z = raw["r"], raw["c"], raw["z"]
    if not (is_strict_int(r) and is_strict_int(c) and is_strict_int(z)):
        raise ValueError(f"{label} coordinates must be integers (not bool).")
    if not (0 <= r < rows and 0 <= c < cols and 0 <= z < layers):
        raise ValueError(
            f"{label} coordinate ({r}, {c}, {z}) out of bounds for {rows}x{cols}x{layers}."
        )
    return (r, c, z)


def check_fixed_support(fixed: set[Coord3D]) -> list[Coord3D]:
    """Return sorted list of fixed coordinates with z > 0 lacking support directly beneath."""
    unsupported = [
        (r, c, z) for (r, c, z) in fixed if z > 0 and (r, c, z - 1) not in fixed
    ]
    unsupported.sort()
    return unsupported


def check_blocks_support(
    fixed: set[Coord3D],
    blocks: dict[Coord3D, PlacedBlock],
) -> list[Coord3D]:
    """Return sorted list of placed block coordinates with z > 0 lacking support below."""
    unsupported: list[Coord3D] = []
    for r, c, z in blocks:
        if z > 0:
            below = (r, c, z - 1)
            if below not in fixed and below not in blocks:
                unsupported.append((r, c, z))
    unsupported.sort()
    return unsupported


def validate_payload(payload: Any) -> ParsedPayload:
    """Validate and parse a raw ``marble_run`` puzzle payload dict."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict.")
    required_top = {
        "rows",
        "cols",
        "layers",
        "max_momentum",
        "start",
        "goal",
        "obstacles",
        "checkpoints",
        "inventory",
    }
    missing = required_top - set(payload.keys())
    if missing:
        raise ValueError(f"payload missing required keys: {sorted(missing)}.")
    extra = set(payload.keys()) - required_top
    if extra:
        raise ValueError(f"payload has unexpected keys: {sorted(extra)}.")

    rows = payload["rows"]
    cols = payload["cols"]
    layers = payload["layers"]
    max_momentum = payload["max_momentum"]
    for name, val, lo in (
        ("rows", rows, 2),
        ("cols", cols, 2),
        ("layers", layers, 1),
        ("max_momentum", max_momentum, 1),
    ):
        if not is_strict_int(val) or val < lo:
            raise ValueError(f"payload[{name!r}] must be an integer >= {lo}, got {val!r}.")

    sr, sc, sz = _check_coord_dict(
        payload["start"], "start", rows, cols, layers, {"exit_face"}
    )
    exit_face = payload["start"]["exit_face"]
    if not isinstance(exit_face, str) or exit_face not in HORIZ_FACES:
        raise ValueError(
            f"start.exit_face={exit_face!r} must be one of {HORIZ_FACES}."
        )
    start = StartSpec(sr, sc, sz, exit_face)

    gr, gc, gz = _check_coord_dict(
        payload["goal"], "goal", rows, cols, layers, {"entry_face"}
    )
    entry_face = payload["goal"]["entry_face"]
    if not isinstance(entry_face, str) or entry_face not in GOAL_ENTRY_FACES:
        raise ValueError(
            f"goal.entry_face={entry_face!r} must be one of {GOAL_ENTRY_FACES}."
        )
    goal = GoalSpec(gr, gc, gz, entry_face)
    if start.coord == goal.coord:
        raise ValueError("start and goal cannot occupy the same voxel.")

    raw_obstacles = payload["obstacles"]
    if not isinstance(raw_obstacles, list):
        raise ValueError("obstacles must be a list.")
    obstacles: list[Coord3D] = []
    seen_obs: set[Coord3D] = set()
    for idx, item in enumerate(raw_obstacles):
        coord = _check_coord_dict(item, f"obstacles[{idx}]", rows, cols, layers)
        if coord == start.coord or coord == goal.coord:
            raise ValueError(f"obstacles[{idx}] overlaps start or goal at {coord}.")
        if coord in seen_obs:
            raise ValueError(f"obstacles[{idx}] duplicates coordinate {coord}.")
        seen_obs.add(coord)
        obstacles.append(coord)

    fixed: set[Coord3D] = {start.coord, goal.coord} | seen_obs
    unsupported_fixed = check_fixed_support(fixed)
    if unsupported_fixed:
        raise ValueError(f"Fixed elements lack ground support: {unsupported_fixed}.")

    raw_checkpoints = payload["checkpoints"]
    if not isinstance(raw_checkpoints, list):
        raise ValueError("checkpoints must be a list.")
    checkpoints: list[Coord3D] = []
    seen_cp: set[Coord3D] = set()
    for idx, item in enumerate(raw_checkpoints):
        coord = _check_coord_dict(item, f"checkpoints[{idx}]", rows, cols, layers)
        if coord in fixed:
            raise ValueError(f"checkpoints[{idx}] overlaps fixed element at {coord}.")
        if coord in seen_cp:
            raise ValueError(f"checkpoints[{idx}] duplicates coordinate {coord}.")
        seen_cp.add(coord)
        checkpoints.append(coord)

    raw_inv = payload["inventory"]
    if not isinstance(raw_inv, dict):
        raise ValueError("inventory must be a dict.")
    if set(raw_inv.keys()) != set(BLOCK_KINDS):
        raise ValueError(
            f"inventory must contain exact keys {list(BLOCK_KINDS)}, got {sorted(raw_inv.keys())}."
        )
    inventory: dict[str, int] = {}
    for kind in BLOCK_KINDS:
        count = raw_inv[kind]
        if not is_strict_int(count) or count < 0:
            raise ValueError(f"inventory[{kind!r}] must be a non-negative integer, got {count!r}.")
        inventory[kind] = count

    return ParsedPayload(
        rows=rows,
        cols=cols,
        layers=layers,
        max_momentum=max_momentum,
        start=start,
        goal=goal,
        obstacles=tuple(sorted(obstacles, key=lambda t: (t[2], t[0], t[1]))),
        checkpoints=tuple(sorted(checkpoints, key=lambda t: (t[2], t[0], t[1]))),
        inventory=inventory,
    )


def simulate_layout(
    rows: int,
    cols: int,
    layers: int,
    max_momentum: int,
    start: StartSpec,
    goal: GoalSpec,
    obstacles: set[Coord3D],
    checkpoints: set[Coord3D],
    blocks: dict[Coord3D, PlacedBlock],
) -> SimResult:
    """Run the deterministic discrete sphere transition simulation.

    Guarantee: ``(z, momentum)`` strictly decreases on every transition, so
    termination is mathematically bounded by ``layers * (max_momentum + 1) - 1``
    transitions with zero possibility of loops.
    """
    path: list[SimStep] = []
    hit_cps: set[Coord3D] = set()
    cross_axes: dict[Coord3D, set[str]] = {}
    drops_count = 0

    cur_r, cur_c, cur_z = start.r, start.c, start.z
    cur_entry: str | None = None
    cur_exit: str = start.exit_face
    momentum = max_momentum

    def _finish(
        ok: bool,
        reason: str,
        stop_voxel: Coord3D,
        stop_face: str | None,
        target_voxel: Coord3D | None,
        final_momentum: int,
    ) -> SimResult:
        sorted_hit = tuple(sorted(hit_cps, key=lambda t: (t[2], t[0], t[1])))
        missing = tuple(sorted(checkpoints - hit_cps, key=lambda t: (t[2], t[0], t[1])))
        dbl = tuple(
            sorted(
                (c for c, axes in cross_axes.items() if len(axes) == 2),
                key=lambda t: (t[2], t[0], t[1]),
            )
        )
        return SimResult(
            ok=ok,
            reason=reason,
            path=tuple(path),
            checkpoints_hit=sorted_hit,
            missing_checkpoints=missing,
            stop_voxel=stop_voxel,
            stop_face=stop_face,
            target_voxel=target_voxel,
            final_momentum=final_momentum,
            double_crossed=dbl,
            drops_count=drops_count,
        )

    # Hard upper bound derived from strict lexicographic decrease of (z, momentum).
    max_transitions = layers * (max_momentum + 1)
    for _ in range(max_transitions + 1):
        if cur_exit == "B":
            # Vertical drop: requires 0 momentum, restores full max_momentum.
            path.append(SimStep(cur_r, cur_c, cur_z, cur_entry, "B", momentum))
            nr, nc, nz = cur_r, cur_c, cur_z - 1
            next_entry = "T"
            next_momentum = max_momentum
            if not (0 <= nr < rows and 0 <= nc < cols and 0 <= nz < layers):
                return _finish(
                    False,
                    "out_of_bounds",
                    (cur_r, cur_c, cur_z),
                    "B",
                    (nr, nc, nz),
                    momentum,
                )
            drops_count += 1
        else:
            # Uniform horizontal rule (includes first exit from start and exits from ramp).
            if momentum < 1:
                path.append(SimStep(cur_r, cur_c, cur_z, cur_entry, None, momentum))
                return _finish(
                    False,
                    "out_of_momentum",
                    (cur_r, cur_c, cur_z),
                    cur_exit,
                    None,
                    momentum,
                )
            path.append(SimStep(cur_r, cur_c, cur_z, cur_entry, cur_exit, momentum))
            dr, dc, dz = FACE_DELTAS[cur_exit]
            nr, nc, nz = cur_r + dr, cur_c + dc, cur_z + dz
            next_entry = OPPOSITE_FACE[cur_exit]
            next_momentum = momentum - 1
            if not (0 <= nr < rows and 0 <= nc < cols and 0 <= nz < layers):
                return _finish(
                    False,
                    "out_of_bounds",
                    (cur_r, cur_c, cur_z),
                    cur_exit,
                    (nr, nc, nz),
                    next_momentum,
                )

        ncoord = (nr, nc, nz)

        if ncoord == goal.coord:
            path.append(SimStep(nr, nc, nz, next_entry, None, next_momentum))
            if next_entry != goal.entry_face:
                return _finish(
                    False,
                    "wrong_goal_face",
                    ncoord,
                    next_entry,
                    ncoord,
                    next_momentum,
                )
            if hit_cps != checkpoints:
                return _finish(
                    False,
                    "missing_checkpoints",
                    ncoord,
                    next_entry,
                    ncoord,
                    next_momentum,
                )
            return _finish(
                True,
                "solved",
                ncoord,
                next_entry,
                ncoord,
                next_momentum,
            )

        if ncoord in obstacles or ncoord == start.coord:
            path.append(SimStep(nr, nc, nz, next_entry, None, next_momentum))
            return _finish(
                False,
                "hit_obstacle",
                ncoord,
                next_entry,
                ncoord,
                next_momentum,
            )

        blk = blocks.get(ncoord)
        if blk is None:
            path.append(SimStep(nr, nc, nz, next_entry, None, next_momentum))
            return _finish(
                False,
                "empty_cell",
                ncoord,
                next_entry,
                ncoord,
                next_momentum,
            )

        next_exit = block_exit_face(blk.kind, blk.rot, next_entry)
        if next_exit is None:
            path.append(SimStep(nr, nc, nz, next_entry, None, next_momentum))
            return _finish(
                False,
                "blocked_face",
                ncoord,
                next_entry,
                ncoord,
                next_momentum,
            )

        if ncoord in checkpoints:
            hit_cps.add(ncoord)
        if blk.kind == "cross":
            axis = "WE" if next_entry in ("W", "E") else "NS"
            cross_axes.setdefault(ncoord, set()).add(axis)

        cur_r, cur_c, cur_z = nr, nc, nz
        cur_entry = next_entry
        cur_exit = next_exit
        momentum = next_momentum

    raise RuntimeError("Simulation invariant violated: exceeded finite (z, momentum) bound.")


class MarbleRunGame:
    """Mutable state container for one 3D voxel track assembly puzzle."""

    def __init__(self, payload: dict[str, Any]) -> None:
        parsed = validate_payload(payload)
        self.rows: int = parsed.rows
        self.cols: int = parsed.cols
        self.layers: int = parsed.layers
        self.max_momentum: int = parsed.max_momentum
        self.start: StartSpec = parsed.start
        self.goal: GoalSpec = parsed.goal
        self.obstacles: tuple[Coord3D, ...] = parsed.obstacles
        self.obstacle_set: set[Coord3D] = set(parsed.obstacles)
        self.checkpoints: tuple[Coord3D, ...] = parsed.checkpoints
        self.checkpoint_set: set[Coord3D] = set(parsed.checkpoints)
        self.fixed_set: set[Coord3D] = {self.start.coord, self.goal.coord} | self.obstacle_set
        self.initial_inventory: dict[str, int] = dict(parsed.inventory)

        self._blocks: dict[Coord3D, PlacedBlock] = {}
        self._inventory_remaining: dict[str, int] = dict(parsed.inventory)
        self._last_sim: SimResult | None = None
        self._solved: bool = False

    def in_bounds(self, r: int, c: int, z: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols and 0 <= z < self.layers

    def fixed_kind_at(self, coord: Coord3D) -> str | None:
        if coord == self.start.coord:
            return "start"
        if coord == self.goal.coord:
            return "goal"
        if coord in self.obstacle_set:
            return "obstacle"
        return None

    def get_block(self, coord: Coord3D) -> PlacedBlock | None:
        return self._blocks.get(coord)

    def blocks_copy(self) -> dict[Coord3D, PlacedBlock]:
        return dict(self._blocks)

    def blocks_list(self) -> list[dict[str, Any]]:
        """Return placed blocks deterministically sorted by ``(z, r, c)``."""
        return [
            {"r": r, "c": c, "z": z, "kind": blk.kind, "rot": blk.rot}
            for (r, c, z), blk in sorted(
                self._blocks.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])
            )
        ]

    def obstacles_list(self) -> list[dict[str, int]]:
        return [{"r": r, "c": c, "z": z} for r, c, z in self.obstacles]

    def checkpoints_list(self) -> list[dict[str, int]]:
        return [{"r": r, "c": c, "z": z} for r, c, z in self.checkpoints]

    def inventory_remaining_copy(self) -> dict[str, int]:
        return {k: self._inventory_remaining[k] for k in BLOCK_KINDS}

    def placed_count(self) -> int:
        return len(self._blocks)

    def remaining_inventory_total(self) -> int:
        return sum(self._inventory_remaining.values())

    @property
    def last_sim(self) -> SimResult | None:
        return self._last_sim

    def is_solved(self) -> bool:
        return self._solved

    def place_blocks(
        self,
        items: list[tuple[int, int, int, str, int]],
        *,
        max_step_changes: int | None = None,
    ) -> tuple[list[dict[str, Any]] | None, str | None]:
        """Atomically validate and apply a batch of ``(r, c, z, kind, rot)`` placements.

        Supports unordered vertical stacking inside one batch and in-place replacement
        with full inventory refund/deduction across the entire batch before checking
        negative stock or floating blocks.
        """
        cand_blocks = dict(self._blocks)
        cand_inv = dict(self._inventory_remaining)
        changed: list[dict[str, Any]] = []
        seen: set[Coord3D] = set()

        for idx, (r, c, z, kind, rot) in enumerate(items):
            if not (is_strict_int(r) and is_strict_int(c) and is_strict_int(z)):
                return None, f"blocks[{idx}]: coordinates must be integers (not bool)."
            if not self.in_bounds(r, c, z):
                return (
                    None,
                    f"blocks[{idx}]: coordinate ({r}, {c}, {z}) is out of bounds "
                    f"(valid r: 0..{self.rows - 1}, c: 0..{self.cols - 1}, z: 0..{self.layers - 1}).",
                )
            if not isinstance(kind, str) or kind not in _BASE_CHANNELS:
                return (
                    None,
                    f"blocks[{idx}]: invalid kind {kind!r}; expected one of {list(BLOCK_KINDS)}.",
                )
            if not is_strict_int(rot) or rot not in VALID_ROTATIONS:
                return (
                    None,
                    f"blocks[{idx}]: invalid rot {rot!r}; expected one of {list(VALID_ROTATIONS)}.",
                )
            coord = (r, c, z)
            if coord in seen:
                return None, f"blocks[{idx}]: duplicate coordinate ({r}, {c}, {z}) in batch."
            seen.add(coord)

            fixed_kind = self.fixed_kind_at(coord)
            if fixed_kind is not None:
                return (
                    None,
                    f"blocks[{idx}]: cannot overwrite fixed {fixed_kind} voxel at ({r}, {c}, {z}).",
                )

            norm_rot = normalize_rot(kind, rot)
            old = cand_blocks.get(coord)
            if old is not None:
                if old.kind == kind and old.rot == norm_rot:
                    continue
                cand_inv[old.kind] += 1
                cand_inv[kind] -= 1
                cand_blocks[coord] = PlacedBlock(kind, norm_rot)
                changed.append({"r": r, "c": c, "z": z})
            else:
                cand_inv[kind] -= 1
                cand_blocks[coord] = PlacedBlock(kind, norm_rot)
                changed.append({"r": r, "c": c, "z": z})

        shortages = [
            f"{kind} (short by {-cand_inv[kind]})"
            for kind in BLOCK_KINDS
            if cand_inv[kind] < 0
        ]
        if shortages:
            return (
                None,
                "Insufficient inventory for batch: " + ", ".join(shortages) + ".",
            )

        unsupported = check_blocks_support(self.fixed_set, cand_blocks)
        if unsupported:
            coords_str = ", ".join(f"({r},{c},{z})" for r, c, z in unsupported[:6])
            extra = f" (+{len(unsupported) - 6} more)" if len(unsupported) > 6 else ""
            return (
                None,
                f"Floating block(s) with no support directly underneath: {coords_str}{extra}.",
            )

        if max_step_changes is not None and len(changed) > max_step_changes:
            return (
                None,
                f"Batch requires {len(changed)} step(s), exceeding remaining step budget ({max_step_changes}).",
            )

        if changed:
            self._blocks = cand_blocks
            self._inventory_remaining = cand_inv
            self._last_sim = None
        return changed, None

    def remove_blocks(
        self,
        coords: list[tuple[int, int, int]],
        *,
        max_step_changes: int | None = None,
    ) -> tuple[list[dict[str, int]] | None, str | None]:
        """Atomically validate and remove a batch of player-placed blocks."""
        cand_blocks = dict(self._blocks)
        cand_inv = dict(self._inventory_remaining)
        removed: list[dict[str, int]] = []
        seen: set[Coord3D] = set()

        for idx, (r, c, z) in enumerate(coords):
            if not (is_strict_int(r) and is_strict_int(c) and is_strict_int(z)):
                return None, f"cells[{idx}]: coordinates must be integers (not bool)."
            if not self.in_bounds(r, c, z):
                return (
                    None,
                    f"cells[{idx}]: coordinate ({r}, {c}, {z}) is out of bounds "
                    f"(valid r: 0..{self.rows - 1}, c: 0..{self.cols - 1}, z: 0..{self.layers - 1}).",
                )
            coord = (r, c, z)
            if coord in seen:
                return None, f"cells[{idx}]: duplicate coordinate ({r}, {c}, {z}) in batch."
            seen.add(coord)

            fixed_kind = self.fixed_kind_at(coord)
            if fixed_kind is not None:
                return (
                    None,
                    f"cells[{idx}]: cannot remove fixed {fixed_kind} voxel at ({r}, {c}, {z}).",
                )

            old = cand_blocks.pop(coord, None)
            if old is None:
                return (
                    None,
                    f"cells[{idx}]: no player-placed block at ({r}, {c}, {z}).",
                )
            cand_inv[old.kind] += 1
            removed.append({"r": r, "c": c, "z": z})

        unsupported = check_blocks_support(self.fixed_set, cand_blocks)
        if unsupported:
            coords_str = ", ".join(f"({r},{c},{z})" for r, c, z in unsupported[:6])
            extra = f" (+{len(unsupported) - 6} more)" if len(unsupported) > 6 else ""
            return (
                None,
                "Removal would leave unsupported floating block(s): "
                f"{coords_str}{extra}. Remove upper blocks in the same call.",
            )

        if max_step_changes is not None and len(removed) > max_step_changes:
            return (
                None,
                f"Batch requires {len(removed)} step(s), exceeding remaining step budget ({max_step_changes}).",
            )

        self._blocks = cand_blocks
        self._inventory_remaining = cand_inv
        self._last_sim = None
        return removed, None

    def clear_board(self) -> list[dict[str, int]]:
        """Remove all player-placed blocks and restore the full initial inventory."""
        removed = [
            {"r": r, "c": c, "z": z}
            for r, c, z in sorted(
                self._blocks.keys(), key=lambda t: (t[2], t[0], t[1])
            )
        ]
        self._blocks.clear()
        self._inventory_remaining = dict(self.initial_inventory)
        self._last_sim = None
        return removed

    def simulate(self) -> SimResult:
        """Simulate the sphere trajectory on the current layout."""
        res = simulate_layout(
            rows=self.rows,
            cols=self.cols,
            layers=self.layers,
            max_momentum=self.max_momentum,
            start=self.start,
            goal=self.goal,
            obstacles=self.obstacle_set,
            checkpoints=self.checkpoint_set,
            blocks=self._blocks,
        )
        self._last_sim = res
        if res.ok:
            self._solved = True
        return res
