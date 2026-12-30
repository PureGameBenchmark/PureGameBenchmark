"""Rush Hour (game21) GamePlugin and GameInstance implementation."""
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
from puregamebench.games.rush_hour.engine import (
    DIRECTIONS,
    EXIT_COL,
    EXIT_ROW,
    TARGET_ID,
    RushHourGame,
    is_int_not_bool,
    validate_payload,
)
from puregamebench.games.rush_hour.generator import (
    RUSH_HOUR_SLIDE_BANDS,
    RUSH_HOUR_VEHICLE_COUNTS,
    generate_rush_hour_puzzle,
    shortest_slides_bfs,
)
from puregamebench.games.rush_hour.render import (
    build_rush_hour_snapshot,
    rush_hour_to_rich,
)

_RULES_VERSION = "1.0"
_VERSION = "1.0.0"
_MAX_BATCH_SIZE = 20

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=60,
        max_steps=90,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=100,
        max_steps=160,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=160,
        max_steps=280,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("rush_hour")

_SYSTEM_PROMPT = """\
You are playing {game_code} (8x8 axis-locked sliding-piece puzzle).
Goal: slide rectangular axis-locked pieces inside the 8-row x 8-column grid (rows 0..7, cols 0..7, top-left (0, 0)) until the horizontal 1x2 target piece ('X') reaches (3, 6), occupying (3, 6) and (3, 7) flush with the right-edge EXIT on row 3.

Board & Pieces:
- Cells show a piece ID ('X' for the target piece, 'A'..'R' for other sliding pieces) or '.' for empty space.
- There are no interior static walls.
- Every piece has fixed orientation ('H' horizontal or 'V' vertical) and fixed length (2 or 3 cells).
- Horizontal pieces ('H') slide ONLY 'L' (-col) or 'R' (+col). Vertical pieces ('V') slide ONLY 'U' (-row) or 'D' (+row).

Tool & Movement Rules:
- `move(moves)`: submit 1 to {max_batch_size} sequential slide entries `{{piece, dir, steps?}}`.
  - `piece`: piece ID (e.g. "X", "A").
  - `dir`: direction — `U` (-row), `D` (+row), `L` (-col), `R` (+col).
  - `steps`: strict integer >= 1 (default 1).
- Step counting: **1 valid unobstructed multi-cell slide move (`steps = k >= 1`) = 1 step** (regardless of distance `k`).
- Orientation lock: any off-axis direction (`H` given `U`/`D`, `V` given `L`/`R`) rejects the entire call upfront with 0 steps charged and no board change.
- Collision & bounds: every intermediate and final cell along `1..steps` must stay within 0..7 and be unoccupied (no jumping over or partial sliding). A failing slide stops the batch without moving that piece while keeping earlier valid slides in the same call.
- Early stop: batch execution stops immediately when 'X' lands at (3, 6) (SOLVED), at the first blocked slide, or when the step budget runs out.
- Budget: up to {max_steps} slide steps, {max_tool_calls} tool calls, {timeout_minutes} minutes (1 chance; no restart)."""

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "move",
        "description": (
            "Execute 1 to 20 sequential axis-locked slide entries {piece, dir, steps?} "
            f"on the 8x8 {_GAME_CODE} grid. "
            "1 valid unobstructed multi-cell slide (any steps >= 1) counts as 1 step. "
            "Off-axis directions reject the entire call upfront with 0 steps charged. "
            "No jumping or partial sliding; stops immediately on collision, budget cap, or when 'X' reaches (3, 6)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "moves": {
                    "type": "array",
                    "description": (
                        "Non-empty list of {piece, dir, steps?} slide entries "
                        "(steps defaults to 1)."
                    ),
                    "minItems": 1,
                    "maxItems": _MAX_BATCH_SIZE,
                    "items": {
                        "type": "object",
                        "properties": {
                            "piece": {
                                "type": "string",
                                "description": "Piece ID to slide ('X' or 'A'..'R').",
                            },
                            "dir": {
                                "type": "string",
                                "enum": ["U", "D", "L", "R"],
                                "description": "Slide direction: U (-row), D (+row), L (-col), R (+col).",
                            },
                            "steps": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Cells to slide in dir (default 1; 1 whole slide counts as 1 step).",
                            },
                        },
                        "required": ["piece", "dir"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["moves"],
            "additionalProperties": False,
        },
    }
]


class RushHourInstance:
    """Stateful single-chance GameInstance for rush_hour (game21)."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        vehicles = validate_payload(puzzle.payload, require_unsolved=True)
        self._puzzle = puzzle
        self._limits = limits
        self._game = RushHourGame(vehicles, require_unsolved=True)
        self._total_steps = 0
        self._last_anim_hint: dict[str, Any] = {"type": "idle"}

    def system_prompt(self) -> str:
        timeout_minutes = max(1, round(self._limits.max_duration_sec / 60))
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
            max_batch_size=self._limits.max_batch_size,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        target = self._game.vehicles[TARGET_ID]
        return (
            f"Target ('X') at ({target.r}, {target.c}) -> goal ({EXIT_ROW}, {EXIT_COL}) · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"Initial 8x8 {_GAME_CODE} grid (top-left (0, 0), exit on row {EXIT_ROW} at ({EXIT_ROW}, {EXIT_COL})):\n"
            f"{self._game.render_ascii()}\n"
            f"{self._status_line(self._limits.max_tool_calls)}\n"
            "Begin."
        )

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return copy.deepcopy(_TOOLS_SCHEMA)

    def _current_snapshot(
        self, *, anim_hint: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return build_rush_hour_snapshot(
            self._game,
            total_steps=self._total_steps,
            anim_hint=copy.deepcopy(
                self._last_anim_hint if anim_hint is None else anim_hint
            ),
        )

    def _error_outcome(
        self,
        msg: str,
        budget: StepBudget,
        *,
        steps_delta: int = 0,
        frames: list[dict[str, Any]] | None = None,
        action_label: str = "",
    ) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{self._game.render_ascii()}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=steps_delta,
            valid=False,
            chance_reset=False,
            terminal=None,
            frames=frames or [],
            action_label=action_label,
        )

    def _validate_moves_upfront(
        self, moves_raw: Any, max_batch: int
    ) -> tuple[list[tuple[str, str, int]] | None, str | None]:
        if not isinstance(moves_raw, list):
            return None, "'moves' must be a non-empty list of {piece, dir, steps?} entries."
        if not moves_raw:
            return None, "'moves' must contain at least 1 slide entry."
        if len(moves_raw) > max_batch:
            return None, f"Too many move entries ({len(moves_raw)}); max {max_batch} per call."

        valid_vehicles = self._game.vehicles
        validated: list[tuple[str, str, int]] = []
        for idx, item in enumerate(moves_raw):
            if not isinstance(item, dict):
                return None, f"moves[{idx}] must be a {{piece, dir, steps?}} object."
            extra = set(item.keys()) - {"piece", "dir", "steps"}
            if extra:
                return None, f"moves[{idx}] has unexpected keys: {sorted(extra)}."
            if "piece" not in item or "dir" not in item:
                return None, f"moves[{idx}] must contain 'piece' and 'dir'."

            raw_piece = item["piece"]
            if not isinstance(raw_piece, str) or not raw_piece.strip():
                return None, f"moves[{idx}].piece={raw_piece!r} must be a non-empty string."
            piece_id = raw_piece.strip().upper()
            if piece_id not in valid_vehicles:
                return None, f"moves[{idx}]: unknown piece {raw_piece!r}."

            raw_dir = item["dir"]
            if not isinstance(raw_dir, str):
                return None, f"moves[{idx}].dir={raw_dir!r} must be U, D, L, or R."
            direction = raw_dir.strip().upper()
            if direction not in DIRECTIONS:
                return None, f"moves[{idx}].dir={raw_dir!r} must be U, D, L, or R."

            if not self._game.is_on_axis(piece_id, direction):
                orient = valid_vehicles[piece_id].orient
                allowed = "L/R" if orient == "H" else "U/D"
                return (
                    None,
                    f"moves[{idx}]: off-axis direction {direction!r} for piece {piece_id!r} "
                    f"(orient={orient}, allowed: {allowed}).",
                )

            steps = item["steps"] if "steps" in item else 1
            if not is_int_not_bool(steps) or steps < 1:
                return None, f"moves[{idx}].steps={steps!r} must be an integer >= 1."

            validated.append((piece_id, direction, steps))
        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("Invalid tool arguments; expected JSON object.", budget)
        if name != "move":
            return self._error_outcome(f"Unknown tool {name!r}. Use 'move'.", budget)

        extra = set(arguments.keys()) - {"moves"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for move: {sorted(extra)}.", budget
            )

        max_batch = min(self._limits.max_batch_size, int(budget.max_batch_size))
        validated, err = self._validate_moves_upfront(arguments.get("moves"), max_batch)
        if err is not None or validated is None:
            return self._error_outcome(err or "Invalid moves.", budget)
        if budget.remaining_steps <= 0:
            return self._error_outcome("No steps remaining in step budget.", budget)

        limit = min(len(validated), int(budget.remaining_steps))
        executed_slides = 0
        frames: list[dict[str, Any]] = []
        summaries: list[str] = []

        for idx in range(limit):
            piece_id, direction, slide_steps = validated[idx]
            slide_err = self._game.validate_slide(piece_id, direction, slide_steps)
            if slide_err is not None:
                prefix = (
                    f"Executed first {executed_slides} slide(s), stopped at "
                    if executed_slides > 0
                    else ""
                )
                return self._error_outcome(
                    f"{prefix}move[{idx}] ({piece_id} {direction}x{slide_steps}): {slide_err}",
                    budget,
                    steps_delta=executed_slides,
                    frames=frames,
                    action_label=f"move({executed_slides} ok, failed at {idx})",
                )

            pos_from, pos_to = self._game.apply_slide(piece_id, direction, slide_steps)
            executed_slides += 1
            self._total_steps += 1
            solved_now = self._game.is_solved()
            hint: dict[str, Any] = {
                "type": "solved" if solved_now else "move",
                "moves": [
                    {
                        "id": piece_id,
                        "from": [pos_from[0], pos_from[1]],
                        "to": [pos_to[0], pos_to[1]],
                    }
                ],
            }
            self._last_anim_hint = hint
            frames.append(self._current_snapshot(anim_hint=hint))
            summaries.append(
                f"{piece_id}:{direction}"
                if slide_steps == 1
                else f"{piece_id}:{direction}x{slide_steps}"
            )
            if solved_now:
                break

        action_label = f"move({'; '.join(summaries)})"
        if self._game.is_solved():
            return StepOutcome(
                feedback=(
                    f"Solved! Target ('X') reached ({EXIT_ROW}, {EXIT_COL}) after "
                    f"{executed_slides} slide step(s) ({'; '.join(summaries)}).\n"
                    f"{self._game.render_ascii()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed_slides,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=frames,
                action_label=action_label,
            )

        suffix = (
            f" (step budget reached: {executed_slides}/{len(validated)} requested slide(s))"
            if executed_slides < len(validated)
            else ""
        )
        return StepOutcome(
            feedback=(
                f"Executed {executed_slides} slide step(s){suffix}: {'; '.join(summaries)}.\n"
                f"{self._game.render_ascii()}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=executed_slides,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=action_label,
        )

    def render_ascii(self) -> str:
        return self._game.render_ascii()

    def render_rich(self) -> Any:
        return rush_hour_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class RushHourPlugin:
    """Registered GamePlugin for 3-tier fixed 8x8 rush_hour (game21)."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="rush_hour",
            name="Rush Hour",
            phase=6,
            category="Axis-Locked Slide Search",
            version=_VERSION,
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> RushHourInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported rush_hour tier: {puzzle.tier!r}")
        return RushHourInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported rush_hour tier: {tier!r}")
        return generate_rush_hour_puzzle(
            tier,
            rng,
            index,
            rules_version=self.meta.rules_version,
            max_batch_size=limits.max_batch_size,
            deadline_mono=deadline_mono,
        )

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        errors: list[str] = []
        if puzzle.game_id != self.meta.id:
            errors.append(f"Expected game_id 'rush_hour', got {puzzle.game_id!r}.")
        if puzzle.tier not in RUSH_HOUR_SLIDE_BANDS:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        try:
            vehicles = validate_payload(puzzle.payload, require_unsolved=True)
            game = RushHourGame(vehicles, require_unsolved=True)
        except ValueError as exc:
            errors.append(f"Invalid rush_hour payload: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        v_lo, v_hi = RUSH_HOUR_VEHICLE_COUNTS[puzzle.tier]
        if not (v_lo <= len(vehicles) <= v_hi):
            errors.append(
                f"Vehicle count ({len(vehicles)}) outside {puzzle.tier} band {v_lo}..{v_hi}."
            )

        lo, hi = RUSH_HOUR_SLIDE_BANDS[puzzle.tier]
        primary = (
            puzzle.difficulty_metrics.get("primary")
            if isinstance(puzzle.difficulty_metrics, dict)
            else None
        )
        if not is_int_not_bool(primary) or not (lo <= primary <= hi):
            errors.append(
                f"difficulty_metrics['primary']={primary!r} outside {puzzle.tier} band {lo}..{hi}."
            )

        tool_calls = (
            puzzle.witness.get("tool_calls") if isinstance(puzzle.witness, dict) else None
        )
        if not isinstance(tool_calls, list) or not tool_calls:
            errors.append("witness['tool_calls'] must be a non-empty list.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        limits = self.meta.default_limits[puzzle.tier]
        inst = self.create_instance(puzzle)
        steps_used = 0
        calls_used = 0
        terminal: TerminalReason | None = None

        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or tc.get("name") != "move":
                errors.append(f"witness tool_calls[{idx}] must call 'move'.")
                break
            args = tc.get("arguments")
            if not isinstance(args, dict):
                errors.append(f"witness tool_calls[{idx}] missing arguments dict.")
                break
            calls_used += 1
            budget = StepBudget(
                remaining_steps=max(0, limits.max_steps - steps_used),
                remaining_calls=max(0, limits.max_tool_calls - calls_used),
                max_batch_size=limits.max_batch_size,
            )
            outcome = inst.apply_tool_call("move", args, budget)
            if not outcome.valid:
                errors.append(f"witness tool_calls[{idx}] rejected: {outcome.feedback}")
                break
            steps_used += max(0, outcome.steps_delta)
            if outcome.terminal is not None:
                terminal = outcome.terminal
                break

        if terminal != TerminalReason.SOLVED:
            errors.append(f"witness did not solve puzzle (terminal={terminal!r}).")
        if calls_used > limits.max_tool_calls:
            errors.append(
                f"witness calls ({calls_used}) exceed max_tool_calls ({limits.max_tool_calls})."
            )
        if steps_used > limits.max_steps:
            errors.append(
                f"witness steps ({steps_used}) exceed max_steps ({limits.max_steps})."
            )
        if is_int_not_bool(primary) and steps_used != primary:
            errors.append(
                f"witness steps ({steps_used}) != difficulty_metrics['primary'] ({primary})."
            )

        if not errors:
            exact_min = shortest_slides_bfs(game)
            if exact_min is None:
                errors.append("Initial rush_hour board is unsolvable by forward BFS.")
            elif exact_min != primary:
                errors.append(
                    f"BFS shortest slides ({exact_min}) != difficulty_metrics['primary'] ({primary})."
                )

        return VerifyResult(ok=not errors, errors=errors, unique=None)


PLUGIN = RushHourPlugin()


def get_plugin() -> RushHourPlugin:
    """Return the singleton RushHourPlugin instance."""
    return PLUGIN
