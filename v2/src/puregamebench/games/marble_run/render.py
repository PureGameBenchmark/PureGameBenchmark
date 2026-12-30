"""ASCII/Rich rendering, schema_version=1 snapshots, and frame sampling for marble_run."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.marble_run.engine import (
    BLOCK_KINDS,
    Coord3D,
    MarbleRunGame,
    PlacedBlock,
    SimResult,
    SimStep,
    normalize_rot,
)

MAX_SIM_FRAMES = 32

_TURN_TOKENS: dict[int, str] = {
    0: "TNE",
    90: "TES",
    180: "TSW",
    270: "TWN",
}

_DROP_TOKENS: dict[int, str] = {
    0: "DWv",
    90: "DNv",
    180: "DEv",
    270: "DSv",
}

_RAMP_TOKENS: dict[int, str] = {
    0: "RvE",
    90: "RvS",
    180: "RvW",
    270: "RvN",
}


def block_token(kind: str, rot: int) -> str:
    """Return the unambiguous 3-character ASCII code for a placed block."""
    norm = normalize_rot(kind, rot)
    if kind == "straight":
        return "ST-" if norm == 0 else "ST|"
    if kind == "turn":
        return _TURN_TOKENS[norm]
    if kind == "drop":
        return _DROP_TOKENS[norm]
    if kind == "ramp":
        return _RAMP_TOKENS[norm]
    if kind == "cross":
        return "CRS"
    if kind == "spacer":
        return "SPC"
    raise ValueError(f"Unknown block kind {kind!r}.")


def cell_token(game: MarbleRunGame, coord: Coord3D) -> str:
    """Return the 3-character ASCII token for voxel ``coord``."""
    if coord == game.start.coord:
        return f"S>{game.start.exit_face}"
    if coord == game.goal.coord:
        return f"G<{game.goal.entry_face}"
    if coord in game.obstacle_set:
        return "OBS"
    blk = game.get_block(coord)
    if blk is not None:
        return block_token(blk.kind, blk.rot)
    if coord in game.checkpoint_set:
        return "(*)"
    return " . "


def format_sim_trace(sim: SimResult, *, max_nodes: int | None = None) -> str:
    """Format a compact, strictly anonymized English trajectory trace string."""
    parts: list[str] = []
    steps = sim.path
    if max_nodes is not None and len(steps) > max_nodes:
        head = steps[: max_nodes - 2]
        tail = steps[-1:]
        seq: list[SimStep | None] = [*head, None, *tail]
    else:
        seq = list(steps)

    for step in seq:
        if step is None:
            parts.append("...")
            continue
        if step.entry_face is None and step.exit_face is not None:
            parts.append(f"({step.r},{step.c},{step.z})[exit={step.exit_face},m={step.momentum}]")
        elif step.entry_face is not None and step.exit_face is not None:
            parts.append(
                f"({step.r},{step.c},{step.z})[{step.entry_face}->{step.exit_face},m={step.momentum}]"
            )
        elif step.entry_face is not None:
            parts.append(f"({step.r},{step.c},{step.z})[in={step.entry_face},m={step.momentum}]")
        else:
            parts.append(f"({step.r},{step.c},{step.z})[m={step.momentum}]")
    return " -> ".join(parts)


def format_sim_summary(sim: SimResult) -> str:
    """Format a single-line summary of the last simulation result."""
    sr, sc, sz = sim.stop_voxel
    transitions = max(0, len(sim.path) - 1)
    if sim.ok:
        return (
            f"OK (solved at ({sr},{sc},{sz}) via {sim.stop_face}, "
            f"momentum={sim.final_momentum}, transitions={transitions})"
        )
    if sim.reason == "out_of_bounds" and sim.target_voxel is not None:
        tr, tc, tz = sim.target_voxel
        return (
            f"FAIL reason=out_of_bounds exiting ({sr},{sc},{sz}) via {sim.stop_face} "
            f"toward ({tr},{tc},{tz}), momentum={sim.final_momentum}"
        )
    if sim.reason == "out_of_momentum":
        return (
            f"FAIL reason=out_of_momentum at ({sr},{sc},{sz}) trying to exit {sim.stop_face}, "
            f"momentum={sim.final_momentum}"
        )
    if sim.reason == "missing_checkpoints":
        miss = ", ".join(f"({r},{c},{z})" for r, c, z in sim.missing_checkpoints)
        return (
            f"FAIL reason=missing_checkpoints at goal ({sr},{sc},{sz}) via {sim.stop_face}; "
            f"missed: {miss}"
        )
    face_txt = f" via {sim.stop_face}" if sim.stop_face is not None else ""
    return (
        f"FAIL reason={sim.reason} at ({sr},{sc},{sz}){face_txt}, "
        f"momentum={sim.final_momentum}"
    )


def render_marble_run_ascii(game: MarbleRunGame) -> str:
    """Render layer-by-layer 2D ASCII grids (z = layers-1..0) plus inventory & status."""
    lines: list[str] = []
    row_lbl_w = max(2, len(f"r{game.rows - 1}"))
    inner_w = game.cols * 4 - 1
    header_pad = " " * (row_lbl_w + 2)
    col_header = header_pad + " ".join(f"c{c:<2}" for c in range(game.cols)).rstrip()
    border = " " * (row_lbl_w + 1) + "+" + "-" * inner_w + "+"

    for z in range(game.layers - 1, -1, -1):
        tag = ""
        if z == game.layers - 1 and game.layers > 1:
            tag = " (top)"
        elif z == 0:
            tag = " (ground)"
        lines.append(f"Layer z={z}{tag}:")
        lines.append(col_header)
        lines.append(border)
        for r in range(game.rows):
            toks = [cell_token(game, (r, c, z)) for c in range(game.cols)]
            lines.append(f"{f'r{r}':<{row_lbl_w}} |{' '.join(toks)}|")
        lines.append(border)

    lines.append(
        f"Start: ({game.start.r},{game.start.c},{game.start.z}) exit={game.start.exit_face} | "
        f"Goal: ({game.goal.r},{game.goal.c},{game.goal.z}) entry={game.goal.entry_face} | "
        f"Max momentum: {game.max_momentum}"
    )

    inv = game.inventory_remaining_copy()
    inv_parts = ", ".join(f"{k}={inv[k]}" for k in BLOCK_KINDS)
    lines.append(
        f"Inventory left: {inv_parts} "
        f"(total={game.remaining_inventory_total()}, placed={game.placed_count()})"
    )

    last_sim = game.last_sim
    hit_set = set(last_sim.checkpoints_hit) if last_sim is not None else set()
    if game.checkpoints:
        cp_items: list[str] = []
        for coord in game.checkpoints:
            blk = game.get_block(coord)
            occ = block_token(blk.kind, blk.rot) if blk is not None else "empty"
            status = "hit" if coord in hit_set else "pending"
            cp_items.append(f"({coord[0]},{coord[1]},{coord[2]})[{occ}:{status}]")
        lines.append(
            f"Checkpoints ({len(hit_set)}/{len(game.checkpoints)} hit): "
            + ", ".join(cp_items)
        )
    else:
        lines.append("Checkpoints: none")

    if last_sim is not None:
        lines.append(f"Last simulate: {format_sim_summary(last_sim)}")
        lines.append(f"Trace: {format_sim_trace(last_sim)}")
    else:
        lines.append("Last simulate: none")

    return "\n".join(lines)


def _token_style(
    game: MarbleRunGame,
    coord: Coord3D,
    on_trace: set[Coord3D],
    stop_coord: Coord3D | None,
    sim_ok: bool,
) -> str:
    if coord == game.start.coord:
        return "bold bright_cyan"
    if coord == game.goal.coord:
        return "bold bright_green"
    if coord in game.obstacle_set:
        return "bold bright_black"
    if stop_coord == coord and not sim_ok:
        return "bold bright_red"
    blk: PlacedBlock | None = game.get_block(coord)
    if blk is not None:
        if coord in on_trace and sim_ok:
            return "bold bright_green"
        if blk.kind == "straight":
            return "bold yellow" if coord in on_trace else "yellow"
        if blk.kind == "turn":
            return "bold bright_yellow" if coord in on_trace else "yellow"
        if blk.kind == "drop":
            return "bold magenta"
        if blk.kind == "ramp":
            return "bold bright_blue"
        if blk.kind == "cross":
            return "bold bright_yellow"
        return "dim yellow"
    if coord in game.checkpoint_set:
        return "bold bright_yellow"
    return "dim white"


def marble_run_to_rich(game: MarbleRunGame) -> Text:
    """Render a colored Rich representation of all 3D layers and status lines."""
    t = Text()
    last_sim = game.last_sim
    on_trace: set[Coord3D] = (
        {s.coord for s in last_sim.path} if last_sim is not None else set()
    )
    stop_coord: Coord3D | None = last_sim.stop_voxel if last_sim is not None else None
    sim_ok = bool(last_sim and last_sim.ok)

    row_lbl_w = max(2, len(f"r{game.rows - 1}"))
    inner_w = game.cols * 4 - 1
    header_pad = " " * (row_lbl_w + 2)
    col_header = header_pad + " ".join(f"c{c:<2}" for c in range(game.cols)).rstrip()
    border = " " * (row_lbl_w + 1) + "+" + "-" * inner_w + "+\n"

    for z in range(game.layers - 1, -1, -1):
        tag = ""
        if z == game.layers - 1 and game.layers > 1:
            tag = " (top)"
        elif z == 0:
            tag = " (ground)"
        t.append(f"Layer z={z}{tag}:\n", style="bold bright_white")
        t.append(col_header + "\n", style="dim cyan")
        t.append(border, style="dim white")
        for r in range(game.rows):
            t.append(f"{f'r{r}':<{row_lbl_w}} ", style="dim cyan")
            t.append("|", style="dim white")
            for c in range(game.cols):
                coord = (r, c, z)
                tok = cell_token(game, coord)
                style = _token_style(game, coord, on_trace, stop_coord, sim_ok)
                t.append(tok, style=style)
                if c < game.cols - 1:
                    t.append(" ")
            t.append("|\n", style="dim white")
        t.append(border, style="dim white")

    inv = game.inventory_remaining_copy()
    inv_parts = ", ".join(f"{k}={inv[k]}" for k in BLOCK_KINDS)
    t.append(
        f"Start: ({game.start.r},{game.start.c},{game.start.z}) exit={game.start.exit_face} | ",
        style="bright_cyan",
    )
    t.append(
        f"Goal: ({game.goal.r},{game.goal.c},{game.goal.z}) entry={game.goal.entry_face} | ",
        style="bright_green",
    )
    t.append(f"Max momentum: {game.max_momentum}\n", style="bright_white")
    t.append(
        f"Inventory: {inv_parts} (placed={game.placed_count()})\n",
        style="dim white",
    )
    if game.checkpoints:
        hit_set = set(last_sim.checkpoints_hit) if last_sim is not None else set()
        t.append(
            f"Checkpoints: {len(hit_set)}/{len(game.checkpoints)} hit\n",
            style="bold bright_green" if len(hit_set) == len(game.checkpoints) else "yellow",
        )
    if last_sim is not None:
        t.append(
            f"Last simulate: {format_sim_summary(last_sim)}\n",
            style="bold bright_green" if last_sim.ok else "bold red",
        )
    return t


def _ball_pos_for_step(step: SimStep, idx: int, total: int) -> dict[str, float]:
    progress = round(idx / max(1, total - 1), 4)
    return {
        "x": float(step.c),
        "y": float(step.r),
        "z": float(step.z),
        "progress": progress,
    }


def _uniform_pick(items: list[int], count: int) -> list[int]:
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    m = len(items)
    picked: list[int] = []
    used: set[int] = set()
    for j in range(count):
        pos = round(j * (m - 1) / (count - 1))
        val = items[pos]
        if val not in used:
            used.add(val)
            picked.append(val)
    if len(picked) < count:
        for val in items:
            if val not in used:
                used.add(val)
                picked.append(val)
                if len(picked) >= count:
                    break
    return sorted(picked)


def select_key_frame_indices(
    game: MarbleRunGame,
    path: tuple[SimStep, ...],
    max_frames: int = MAX_SIM_FRAMES,
) -> list[int]:
    """Select ``1 <= len <= max_frames`` path indices keeping key track nodes.

    Always preserves start (``0``) and final (``len(path) - 1``) nodes, prioritizes
    checkpoints and every ``turn`` / ``drop`` / ``ramp`` / ``cross`` node, and
    uniformly downsamples intermediate ``straight`` nodes when ``len(path) > max_frames``.
    """
    n = len(path)
    if n == 0 or max_frames <= 0:
        return []
    if n <= max_frames:
        return list(range(n))
    if max_frames == 1:
        return [n - 1]
    if max_frames == 2:
        return [0, n - 1]

    tier_must: set[int] = {0, n - 1}
    tier_high: list[int] = []  # checkpoints, cross, drop, ramp
    tier_turn: list[int] = []  # turn
    tier_straight: list[int] = []  # straight and any other intermediate node

    for i in range(1, n - 1):
        coord = path[i].coord
        blk = game.get_block(coord)
        kind = blk.kind if blk is not None else None
        if coord in game.checkpoint_set or kind in ("cross", "drop", "ramp"):
            tier_high.append(i)
        elif kind == "turn":
            tier_turn.append(i)
        else:
            tier_straight.append(i)

    selected: set[int] = set(tier_must)
    for bucket in (tier_high, tier_turn, tier_straight):
        slots = max_frames - len(selected)
        if slots <= 0:
            break
        if len(bucket) <= slots:
            selected.update(bucket)
        else:
            selected.update(_uniform_pick(bucket, slots))

    return sorted(selected)


def build_marble_run_snapshot(
    game: MarbleRunGame,
    *,
    sim_count: int,
    total_steps: int,
    anim_hint: dict[str, Any] | None = None,
    ball_pos: dict[str, float] | None = None,
    solved_override: bool | None = None,
    checkpoints_hit_override: int | None = None,
) -> dict[str, Any]:
    """Serialize ``marble_run`` state into the standard ``schema_version=1`` snapshot."""
    last_sim = game.last_sim
    sim_dict = last_sim.to_dict() if last_sim is not None else None

    if ball_pos is None and last_sim is not None and last_sim.path:
        last_idx = len(last_sim.path) - 1
        ball_pos = _ball_pos_for_step(last_sim.path[last_idx], last_idx, len(last_sim.path))

    cp_hit = (
        checkpoints_hit_override
        if checkpoints_hit_override is not None
        else (len(last_sim.checkpoints_hit) if last_sim is not None else 0)
    )
    solved = game.is_solved() if solved_override is None else solved_override

    return {
        "schema_version": 1,
        "game_id": "marble_run",
        "state": {
            "rows": game.rows,
            "cols": game.cols,
            "layers": game.layers,
            "max_momentum": game.max_momentum,
            "start": game.start.to_dict(),
            "goal": game.goal.to_dict(),
            "obstacles": game.obstacles_list(),
            "checkpoints": game.checkpoints_list(),
            "blocks": game.blocks_list(),
            "inventory_remaining": game.inventory_remaining_copy(),
            "last_sim": sim_dict,
            "ball_pos": ball_pos,
        },
        "meta": {
            "placed_count": game.placed_count(),
            "remaining_total": game.remaining_inventory_total(),
            "checkpoints_total": len(game.checkpoints),
            "checkpoints_hit": cp_hit,
            "sim_count": sim_count,
            "total_steps": total_steps,
            "solved": solved,
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }


def build_marble_run_frames(
    game: MarbleRunGame,
    sim: SimResult,
    *,
    sim_count: int,
    total_steps: int,
    max_frames: int = MAX_SIM_FRAMES,
) -> list[dict[str, Any]]:
    """Build ``1 <= len(frames) <= max_frames`` animation snapshots for ``simulate()``."""
    path = sim.path
    sim_path_dicts = [step.to_dict() for step in path]
    if not path:
        return [
            build_marble_run_snapshot(
                game,
                sim_count=sim_count,
                total_steps=total_steps,
                anim_hint={
                    "type": "solved" if sim.ok else "simulate",
                    "sim_path": sim_path_dicts,
                },
                ball_pos=None,
            )
        ]

    indices = select_key_frame_indices(game, path, max_frames=max_frames)
    total = len(path)
    frames: list[dict[str, Any]] = []
    # Precompute cumulative checkpoints hit up to each path index.
    cum_hits: list[int] = []
    seen_cp: set[Coord3D] = set()
    for step in path:
        if step.coord in game.checkpoint_set:
            blk = game.get_block(step.coord)
            if blk is not None and step.entry_face is not None and step.exit_face is not None:
                seen_cp.add(step.coord)
        cum_hits.append(len(seen_cp))
    # Ensure final index reflects exact SimResult checkpoint count (handles out_of_momentum on checkpoint).
    cum_hits[-1] = len(sim.checkpoints_hit)

    for k, idx in enumerate(indices):
        is_last = k == len(indices) - 1
        hint_type = "solved" if (sim.ok and is_last) else "simulate"
        frames.append(
            build_marble_run_snapshot(
                game,
                sim_count=sim_count,
                total_steps=total_steps,
                anim_hint={"type": hint_type, "sim_path": sim_path_dicts},
                ball_pos=_ball_pos_for_step(path[idx], idx, total),
                solved_override=sim.ok and is_last,
                checkpoints_hit_override=cum_hits[idx],
            )
        )
    return frames
