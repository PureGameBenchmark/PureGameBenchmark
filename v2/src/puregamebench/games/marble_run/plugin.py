"""GamePlugin and GameInstance implementation for marble_run (game19)."""
from __future__ import annotations

import copy
import random
from typing import Any

from puregamebench.core.protocol import (
    DEFAULT_TIER_TIMEOUTS,
    GameMeta,
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    StepOutcome,
    TerminalReason,
    Tier,
    VerifyResult,
    compute_puzzle_hash,
    game_prompt_code,
)
from puregamebench.games.marble_run.engine import (
    BLOCK_KINDS,
    MarbleRunGame,
    VALID_ROTATIONS,
    is_strict_int,
    validate_payload,
)
from puregamebench.games.marble_run.generator import (
    MARBLE_RUN_TIER_SPECS,
    compute_marble_run_primary,
    generate_marble_run_puzzle,
)
from puregamebench.games.marble_run.render import (
    build_marble_run_frames,
    build_marble_run_snapshot,
    format_sim_summary,
    marble_run_to_rich,
    render_marble_run_ascii,
)

_RULES_VERSION = "1.0"
_GAME_CODE = game_prompt_code("marble_run")

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=30,
        max_steps=120,
        max_batch_size=24,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=50,
        max_steps=220,
        max_batch_size=36,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=80,
        max_steps=340,
        max_batch_size=48,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_SYSTEM_PROMPT = """\
You are playing {game_code} (a {rows}×{cols}×{layers} 3D modular voxel track assembly puzzle).
Goal: place single-voxel (1×1×1) track blocks from your inventory so that when you call `simulate`, the launched sphere rolls from `start` through every checkpoint (if any) and enters `goal` through its required `entry_face`.

Coordinates & Faces (0-indexed `(r, c, z)`):
- `r` in `0..{max_r}`: `N` is `r-1`, `S` is `r+1`.
- `c` in `0..{max_c}`: `W` is `c-1`, `E` is `c+1`.
- `z` in `0..{max_z}`: `z=0` is the ground floor; gravity drops along `z -> z-1`.
- 6 voxel faces: `N`, `E`, `S`, `W`, `T` (top, entering from `z+1`), `B` (bottom, exiting to `z-1`).
- Opposite faces: `N<->S`, `E<->W`, `T<->B`.
- Rotation `rot` is clockwise top-down (`N -> E -> S -> W -> N`), allowed values: `0`, `90`, `180`, `270` (default `0`).

Track Block Kinds (`entry_face -> exit_face` and 3-char ASCII token):
- `straight` (bidirectional flat channel): `rot=0/180` -> `W<->E` (`ST-`), `rot=90/270` -> `N<->S` (`ST|`).
- `turn` (bidirectional 90-deg flat corner): `rot=0` -> `N<->E` (`TNE`), `rot=90` -> `E<->S` (`TES`), `rot=180` -> `S<->W` (`TSW`), `rot=270` -> `W<->N` (`TWN`).
- `drop` (funnel into bottom shaft; `T->B` is ALWAYS open so stacking forms multi-layer shafts): `rot=0` -> `W->B, T->B` (`DWv`), `rot=90` -> `N->B, T->B` (`DNv`), `rot=180` -> `E->B, T->B` (`DEv`), `rot=270` -> `S->B, T->B` (`DSv`).
- `ramp` (catches sphere from top and launches horizontally): `rot=0` -> `T->E` (`RvE`), `rot=90` -> `T->S` (`RvS`), `rot=180` -> `T->W` (`RvW`), `rot=270` -> `T->N` (`RvN`).
- `cross` (two independent non-mixing horizontal channels; can be crossed up to twice, once per axis): `W<->E` and `N<->S` (`CRS`, normalized `rot=0`).
- `spacer` (solid support block with no channels): none (`SPC`, normalized `rot=0`).

Fixed Voxels & Legend:
- `S>X`: fixed `start` voxel exiting face `X` (`N/E/S/W`). Re-entering its exterior counts as `hit_obstacle`.
- `G<X`: fixed `goal` voxel requiring entry through face `X` (`N/E/S/W/T`).
- `OBS`: fixed solid obstacle voxel (impassable, but CAN support placed blocks above it).
- `(*)`: unfilled checkpoint voxel. Checkpoints are buildable empty spaces; place a track block there so the sphere passes through every checkpoint before entering `goal`.
- ` . `: empty buildable voxel.

Support Rule (No Floating Blocks):
- Every placed block at `z > 0` MUST have `(r, c, z-1)` occupied by `start`, `goal`, `OBS`, or another placed block.
- Validated atomically AFTER applying the entire batch:
  - In `place_blocks`, you may stack blocks in any order within a single call.
  - In `remove_blocks`, removing a lower support fails unless all unsupported upper blocks are also removed in the same call.

Sphere Momentum & Transition Physics (Max momentum = {max_momentum}):
- The sphere starts inside `start` with `momentum = {max_momentum}` and exits via `start.exit_face`.
- Uniform horizontal step rule (applies to the FIRST step leaving `start`, leaving `ramp`, and every horizontal step in `N/E/S/W`): requires `momentum >= 1` (otherwise stops with `out_of_momentum`), enters the neighbor voxel through the opposite face, and decrements `momentum -= 1`. Thus entering the first voxel adjacent to `start` (or `ramp`) has `momentum = {first_step_momentum}`.
- Vertical drop rule (`exit_face == "B"`): requires `0` momentum (`momentum == 0` is legal!), enters `(r, c, z-1)` via `"T"`, and RESTORES full `momentum = {max_momentum}`.
- Because `(z, momentum)` strictly decreases on every transition, every simulation terminates in finitely many steps with no loops.
- Entering `goal` with `entry_face == goal.entry_face` after visiting all checkpoints solves the level (`SOLVED`).
- Possible failure reasons: `out_of_bounds`, `empty_cell`, `hit_obstacle`, `blocked_face`, `out_of_momentum`, `wrong_goal_face`, `missing_checkpoints`.

Tools (all validation is atomic; invalid calls consume 0 steps and leave the board unchanged):
- `place_blocks(blocks)`: place or replace 1..{max_batch_size} unique `{{r, c, z, kind, rot?}}` blocks (`steps_delta` = number of changed voxels; in-place replacement refunds the old block to inventory).
- `remove_blocks(cells)`: remove 1..{max_batch_size} unique player-placed `{{r, c, z}}` blocks (`steps_delta` = number removed).
- `simulate()`: run the deterministic sphere simulation (`steps_delta = 1`).
- `clear_board()`: remove all player-placed blocks and restore full inventory (`steps_delta = 1` if any removed, else `0`; does not reset your chance).

Limits: {max_steps} total steps, {max_tool_calls} tool calls, {timeout_minutes} minutes."""


def _build_tools_schema(
    rows: int, cols: int, layers: int, max_batch: int
) -> list[dict[str, Any]]:
    return [
        {
            "name": "place_blocks",
            "description": (
                f"Atomically place or replace 1..{max_batch} unique 1x1x1 track blocks. "
                "Supports unordered vertical stacking inside one batch and in-place replacement "
                "(refunding the replaced block to inventory)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "blocks": {
                        "type": "array",
                        "description": "Non-empty list of unique {r, c, z, kind, rot?} placements.",
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": {
                            "type": "object",
                            "properties": {
                                "r": {"type": "integer", "minimum": 0, "maximum": rows - 1},
                                "c": {"type": "integer", "minimum": 0, "maximum": cols - 1},
                                "z": {"type": "integer", "minimum": 0, "maximum": layers - 1},
                                "kind": {"type": "string", "enum": list(BLOCK_KINDS)},
                                "rot": {
                                    "type": "integer",
                                    "enum": list(VALID_ROTATIONS),
                                    "description": "Optional clockwise top-down rotation in degrees (default 0).",
                                },
                            },
                            "required": ["r", "c", "z", "kind"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["blocks"],
                "additionalProperties": False,
            },
        },
        {
            "name": "remove_blocks",
            "description": (
                f"Atomically remove 1..{max_batch} unique player-placed track blocks. "
                "Rejected if any remaining upper block would lose support directly beneath it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cells": {
                        "type": "array",
                        "description": "Non-empty list of unique {r, c, z} voxels to clear.",
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": {
                            "type": "object",
                            "properties": {
                                "r": {"type": "integer", "minimum": 0, "maximum": rows - 1},
                                "c": {"type": "integer", "minimum": 0, "maximum": cols - 1},
                                "z": {"type": "integer", "minimum": 0, "maximum": layers - 1},
                            },
                            "required": ["r", "c", "z"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["cells"],
                "additionalProperties": False,
            },
        },
        {
            "name": "simulate",
            "description": (
                "Launch the sphere from start and run the deterministic physics trace "
                "(costs 1 step). Returns full step-by-step path and solves the puzzle if "
                "all checkpoints are visited and goal is entered through its required face."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
        {
            "name": "clear_board",
            "description": (
                "Remove all player-placed blocks and restore the full initial inventory "
                "(costs 1 step if non-empty, else 0; does not consume a chance)."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    ]


class MarbleRunInstance:
    """Stateful per-attempt GameInstance for ``marble_run`` (``game19``)."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError("Puzzle payload must be a dict.")
        self._puzzle = puzzle
        self._limits = limits
        self._game = MarbleRunGame(puzzle.payload)
        self._total_steps = 0
        self._sim_count = 0
        self._tools_template = _build_tools_schema(
            self._game.rows,
            self._game.cols,
            self._game.layers,
            limits.max_batch_size,
        )

    def system_prompt(self) -> str:
        timeout_minutes = max(1, round(self._limits.max_duration_sec / 60))
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
            rows=self._game.rows,
            cols=self._game.cols,
            layers=self._game.layers,
            max_r=self._game.rows - 1,
            max_c=self._game.cols - 1,
            max_z=self._game.layers - 1,
            max_momentum=self._game.max_momentum,
            first_step_momentum=self._game.max_momentum - 1,
            max_batch_size=self._limits.max_batch_size,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        cp_total = len(self._game.checkpoints)
        cp_hit = (
            len(self._game.last_sim.checkpoints_hit)
            if self._game.last_sim is not None
            else 0
        )
        return (
            f"Placed: {self._game.placed_count()} · "
            f"Inventory left: {self._game.remaining_inventory_total()} · "
            f"Checkpoints: {cp_hit}/{cp_total} · "
            f"Simulations: {self._sim_count} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        cp_n = len(self._game.checkpoints)
        cp_note = f", checkpoints={cp_n}" if cp_n > 0 else ""
        return (
            f"{_GAME_CODE} {self._game.rows}×{self._game.cols}×{self._game.layers} "
            f"(max_momentum={self._game.max_momentum}{cp_note}).\n"
            f"{render_marble_run_ascii(self._game)}\n"
            f"{self._status_line(self._limits.max_tool_calls)}\n"
            "Begin."
        )

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._tools_template)

    def _current_snapshot(
        self,
        *,
        anim_hint: dict[str, Any] | None = None,
        ball_pos: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        return build_marble_run_snapshot(
            self._game,
            sim_count=self._sim_count,
            total_steps=self._total_steps,
            anim_hint=anim_hint,
            ball_pos=ball_pos,
        )

    def _error_outcome(self, msg: str, budget: StepBudget) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{render_marble_run_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
            chance_reset=False,
        )

    def _effective_max_batch(self, budget: StepBudget) -> int:
        raw_b = int(budget.max_batch_size)
        return min(self._limits.max_batch_size, max(0, raw_b))

    def _handle_place_blocks(
        self, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        extra = set(arguments.keys()) - {"blocks"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for place_blocks: {sorted(extra)}.", budget
            )
        if "blocks" not in arguments:
            return self._error_outcome("Missing required argument 'blocks'.", budget)
        raw_blocks = arguments["blocks"]
        if not isinstance(raw_blocks, list):
            return self._error_outcome(
                "'blocks' must be a non-empty list of {r, c, z, kind, rot?} objects.",
                budget,
            )
        if not raw_blocks:
            return self._error_outcome(
                "'blocks' must contain at least 1 block placement.", budget
            )
        max_batch = self._effective_max_batch(budget)
        if len(raw_blocks) > max_batch:
            return self._error_outcome(
                f"Too many blocks in batch ({len(raw_blocks)}); max {max_batch} per call.",
                budget,
            )

        required_keys = {"r", "c", "z", "kind"}
        allowed_keys = {"r", "c", "z", "kind", "rot"}
        parsed_items: list[tuple[int, int, int, str, int]] = []
        for idx, item in enumerate(raw_blocks):
            if not isinstance(item, dict):
                return self._error_outcome(
                    f"blocks[{idx}] must be an object with keys r, c, z, kind (and optional rot).",
                    budget,
                )
            keys = set(item.keys())
            missing = required_keys - keys
            if missing:
                return self._error_outcome(
                    f"blocks[{idx}] missing required keys: {sorted(missing)}.", budget
                )
            bad_keys = keys - allowed_keys
            if bad_keys:
                return self._error_outcome(
                    f"blocks[{idx}] has unexpected keys: {sorted(bad_keys)}.", budget
                )
            r, c, z, kind = item["r"], item["c"], item["z"], item["kind"]
            rot = item["rot"] if "rot" in item else 0
            if not (is_strict_int(r) and is_strict_int(c) and is_strict_int(z)):
                return self._error_outcome(
                    f"blocks[{idx}]: r, c, z must be integers (not booleans).", budget
                )
            if not is_strict_int(rot) or rot not in VALID_ROTATIONS:
                return self._error_outcome(
                    f"blocks[{idx}]: rot={rot!r} must be one of {list(VALID_ROTATIONS)}.",
                    budget,
                )
            if not isinstance(kind, str) or kind not in BLOCK_KINDS:
                return self._error_outcome(
                    f"blocks[{idx}]: kind={kind!r} must be one of {list(BLOCK_KINDS)}.",
                    budget,
                )
            parsed_items.append((r, c, z, kind, rot))

        changed, err = self._game.place_blocks(
            parsed_items, max_step_changes=max(0, int(budget.remaining_steps))
        )
        if err is not None or changed is None:
            return self._error_outcome(err or "Invalid place_blocks batch.", budget)

        delta = len(changed)
        if delta == 0:
            frame = self._current_snapshot(anim_hint={"type": "idle"})
            return StepOutcome(
                feedback=(
                    "No changes (all specified voxels already hold identical blocks).\n"
                    f"{render_marble_run_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=True,
                chance_reset=False,
                frames=[frame],
                action_label="place_blocks(no-op)",
            )

        self._total_steps += delta
        frame = self._current_snapshot(
            anim_hint={"type": "place", "changed": changed}
        )
        noun = "block" if delta == 1 else "blocks"
        return StepOutcome(
            feedback=(
                f"Placed/updated {delta} {noun}.\n"
                f"{render_marble_run_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=delta,
            valid=True,
            chance_reset=False,
            frames=[frame],
            action_label=f"place_blocks({delta})",
        )

    def _handle_remove_blocks(
        self, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        extra = set(arguments.keys()) - {"cells"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for remove_blocks: {sorted(extra)}.", budget
            )
        if "cells" not in arguments:
            return self._error_outcome("Missing required argument 'cells'.", budget)
        raw_cells = arguments["cells"]
        if not isinstance(raw_cells, list):
            return self._error_outcome(
                "'cells' must be a non-empty list of {r, c, z} objects.", budget
            )
        if not raw_cells:
            return self._error_outcome(
                "'cells' must contain at least 1 coordinate to remove.", budget
            )
        max_batch = self._effective_max_batch(budget)
        if len(raw_cells) > max_batch:
            return self._error_outcome(
                f"Too many cells in batch ({len(raw_cells)}); max {max_batch} per call.",
                budget,
            )

        required_keys = {"r", "c", "z"}
        coords: list[tuple[int, int, int]] = []
        for idx, item in enumerate(raw_cells):
            if not isinstance(item, dict):
                return self._error_outcome(
                    f"cells[{idx}] must be an object with keys r, c, z.", budget
                )
            keys = set(item.keys())
            missing = required_keys - keys
            if missing:
                return self._error_outcome(
                    f"cells[{idx}] missing required keys: {sorted(missing)}.", budget
                )
            bad_keys = keys - required_keys
            if bad_keys:
                return self._error_outcome(
                    f"cells[{idx}] has unexpected keys: {sorted(bad_keys)}.", budget
                )
            r, c, z = item["r"], item["c"], item["z"]
            if not (is_strict_int(r) and is_strict_int(c) and is_strict_int(z)):
                return self._error_outcome(
                    f"cells[{idx}]: r, c, z must be integers (not booleans).", budget
                )
            coords.append((r, c, z))

        removed, err = self._game.remove_blocks(
            coords, max_step_changes=max(0, int(budget.remaining_steps))
        )
        if err is not None or removed is None:
            return self._error_outcome(err or "Invalid remove_blocks batch.", budget)

        delta = len(removed)
        self._total_steps += delta
        frame = self._current_snapshot(
            anim_hint={"type": "remove", "changed": removed}
        )
        noun = "block" if delta == 1 else "blocks"
        return StepOutcome(
            feedback=(
                f"Removed {delta} {noun} and returned to inventory.\n"
                f"{render_marble_run_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=delta,
            valid=True,
            chance_reset=False,
            frames=[frame],
            action_label=f"remove_blocks({delta})",
        )

    def _handle_simulate(
        self, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if arguments:
            return self._error_outcome(
                f"Unexpected arguments for simulate: {sorted(arguments.keys())}.",
                budget,
            )
        if budget.remaining_steps < 1:
            return self._error_outcome(
                "No steps remaining in step budget to run simulate.", budget
            )

        sim = self._game.simulate()
        self._sim_count += 1
        self._total_steps += 1
        frames = build_marble_run_frames(
            self._game,
            sim,
            sim_count=self._sim_count,
            total_steps=self._total_steps,
        )
        transitions = max(0, len(sim.path) - 1)
        cp_total = len(self._game.checkpoints)
        cp_hit = len(sim.checkpoints_hit)

        if sim.ok:
            cp_msg = (
                f" and hit all {cp_hit}/{cp_total} checkpoint(s)"
                if cp_total > 0
                else ""
            )
            return StepOutcome(
                feedback=(
                    f"Solved! The sphere reached goal "
                    f"({self._game.goal.r},{self._game.goal.c},{self._game.goal.z}) "
                    f"via face {sim.stop_face}{cp_msg} in {transitions} transition(s) "
                    f"(remaining momentum={sim.final_momentum}).\n"
                    f"{render_marble_run_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=1,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=frames,
                action_label="simulate(solved)",
            )

        return StepOutcome(
            feedback=(
                f"Simulation failed: {format_sim_summary(sim)}.\n"
                f"Checkpoints hit: {cp_hit}/{cp_total}.\n"
                f"{render_marble_run_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=1,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=f"simulate({sim.reason})",
        )

    def _handle_clear_board(
        self, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if arguments:
            return self._error_outcome(
                f"Unexpected arguments for clear_board: {sorted(arguments.keys())}.",
                budget,
            )
        if self._game.placed_count() == 0:
            frame = self._current_snapshot(anim_hint={"type": "clear_board", "changed": []})
            return StepOutcome(
                feedback=(
                    "Board is already empty; no changes made.\n"
                    f"{render_marble_run_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=True,
                chance_reset=False,
                frames=[frame],
                action_label="clear_board(empty)",
            )

        if budget.remaining_steps < 1:
            return self._error_outcome(
                "No steps remaining in step budget to clear board.", budget
            )

        removed = self._game.clear_board()
        self._total_steps += 1
        frame = self._current_snapshot(
            anim_hint={"type": "clear_board", "changed": removed}
        )
        return StepOutcome(
            feedback=(
                f"Cleared {len(removed)} placed block(s) and restored full inventory.\n"
                f"{render_marble_run_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=1,
            valid=True,
            chance_reset=False,
            frames=[frame],
            action_label=f"clear_board({len(removed)})",
        )

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome(
                "Invalid tool arguments; expected a JSON object.", budget
            )
        if name == "place_blocks":
            return self._handle_place_blocks(arguments, budget)
        if name == "remove_blocks":
            return self._handle_remove_blocks(arguments, budget)
        if name == "simulate":
            return self._handle_simulate(arguments, budget)
        if name == "clear_board":
            return self._handle_clear_board(arguments, budget)
        return self._error_outcome(
            f"Unknown tool {name!r}. Valid tools: 'place_blocks', 'remove_blocks', "
            "'simulate', 'clear_board'.",
            budget,
        )

    def render_ascii(self) -> str:
        return render_marble_run_ascii(self._game)

    def render_rich(self) -> Any:
        return marble_run_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class MarbleRunPlugin:
    """Registered opt-in GamePlugin for ``marble_run`` (``game19``)."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="marble_run",
            name="Marble Run",
            phase=5,
            category="spatial",
            version="1.0.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> MarbleRunInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported marble_run tier: {puzzle.tier!r}")
        return MarbleRunInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported marble_run tier: {tier!r}")
        return generate_marble_run_puzzle(
            tier,
            rng,
            index,
            rules_version=self.meta.rules_version,
            limits=limits,
            deadline_mono=deadline_mono,
        )

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        errors: list[str] = []
        if puzzle.game_id != self.meta.id:
            errors.append(
                f"Expected game_id 'marble_run', got {puzzle.game_id!r}."
            )
        spec = MARBLE_RUN_TIER_SPECS.get(puzzle.tier)
        if spec is None:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        if not isinstance(puzzle.payload, dict) or not isinstance(puzzle.witness, dict):
            errors.append("payload and witness must be dicts.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        try:
            parsed = validate_payload(puzzle.payload)
        except ValueError as exc:
            errors.append(f"Invalid payload: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if (parsed.rows, parsed.cols, parsed.layers) != (
            spec.rows,
            spec.cols,
            spec.layers,
        ):
            errors.append(
                f"Tier {puzzle.tier!r} expects {spec.rows}x{spec.cols}x{spec.layers}, "
                f"got {parsed.rows}x{parsed.cols}x{parsed.layers}."
            )
        if parsed.max_momentum != spec.max_momentum:
            errors.append(
                f"Tier {puzzle.tier!r} expects max_momentum={spec.max_momentum}, "
                f"got {parsed.max_momentum}."
            )
        if not (spec.min_checkpoints <= len(parsed.checkpoints) <= spec.max_checkpoints):
            errors.append(
                f"Tier {puzzle.tier!r} expects {spec.min_checkpoints}..{spec.max_checkpoints} "
                f"checkpoints, got {len(parsed.checkpoints)}."
            )
        if puzzle.tier == "easy" and parsed.inventory["cross"] != 0:
            errors.append("Easy tier must not include cross blocks.")

        expected_primary = compute_marble_run_primary(puzzle.tier, puzzle.payload)
        primary = (
            puzzle.difficulty_metrics.get("primary")
            if isinstance(puzzle.difficulty_metrics, dict)
            else None
        )
        if primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )
        elif not (spec.primary_base <= expected_primary <= spec.primary_base + 999):
            errors.append(
                f"difficulty_metrics['primary']={expected_primary} outside "
                f"{spec.primary_base}..{spec.primary_base + 999}."
            )

        # Empty board must NOT solve.
        empty_game = MarbleRunGame(puzzle.payload)
        if empty_game.simulate().ok:
            errors.append("Empty board already satisfies simulate().")

        tool_calls = puzzle.witness.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            errors.append("witness['tool_calls'] must be a non-empty list.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        limits = self.meta.default_limits[puzzle.tier]
        inst = self.create_instance(puzzle)
        steps_used = 0
        calls_used = 0
        terminal: TerminalReason | None = None

        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or not isinstance(tc.get("name"), str):
                errors.append(f"witness tool_calls[{idx}] must be a dict with 'name'.")
                break
            args = tc.get("arguments") if "arguments" in tc else tc.get("input", {})
            if not isinstance(args, dict):
                errors.append(f"witness tool_calls[{idx}] missing dict arguments.")
                break
            calls_used += 1
            budget = StepBudget(
                remaining_steps=max(0, limits.max_steps - steps_used),
                remaining_calls=max(0, limits.max_tool_calls - calls_used),
                max_batch_size=limits.max_batch_size,
            )
            outcome = inst.apply_tool_call(tc["name"], args, budget)
            if not outcome.valid:
                errors.append(f"witness tool_calls[{idx}] rejected: {outcome.feedback}")
                break
            steps_used += max(0, outcome.steps_delta)
            if outcome.terminal is not None:
                terminal = outcome.terminal
                break

        if terminal != TerminalReason.SOLVED:
            errors.append(f"witness did not solve puzzle (terminal={terminal!r}).")
        else:
            last_sim = inst._game.last_sim
            if last_sim is None:
                errors.append("witness solved without recorded simulation result.")
            else:
                if last_sim.drops_count < spec.min_drops:
                    errors.append(
                        f"witness drops ({last_sim.drops_count}) < min_drops ({spec.min_drops})."
                    )
                if spec.require_double_cross and len(last_sim.double_crossed) < 1:
                    errors.append(
                        "hard tier witness must perform at least 1 real double-traversal of a cross block."
                    )

        if calls_used > limits.max_tool_calls:
            errors.append(
                f"witness calls ({calls_used}) exceed max_tool_calls ({limits.max_tool_calls})."
            )
        if steps_used > limits.max_steps:
            errors.append(
                f"witness steps ({steps_used}) exceed max_steps ({limits.max_steps})."
            )

        return VerifyResult(ok=not errors, errors=errors, unique=None)


PLUGIN = MarbleRunPlugin()


def get_plugin() -> MarbleRunPlugin:
    """Return the singleton MarbleRunPlugin instance."""
    return PLUGIN
