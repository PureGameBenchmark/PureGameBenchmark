"""Klotski GamePlugin and GameInstance implementation."""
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
from puregamebench.games.klotski.engine import (
    COLS,
    DIRECTIONS,
    EXIT_COL,
    EXIT_ROW,
    ROWS,
    KlotskiGame,
    is_int_not_bool,
    shortest_steps_bfs,
)
from puregamebench.games.klotski.generator import (
    KLOTSKI_STEP_BANDS,
    generate_klotski_puzzle,
)
from puregamebench.games.klotski.render import (
    build_klotski_snapshot,
    klotski_to_rich,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 20

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=60,
        max_steps=100,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=100,
        max_steps=180,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=160,
        max_steps=320,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("klotski")

_SYSTEM_PROMPT = """\
You are playing {game_code} (5x4 sliding-block puzzle).
Goal: slide blocks within the 5-row x 4-column board (rows 0..4, cols 0..3, top-left (0, 0)) until the 2x2 target block ('C') sits at top-left (3, 1), occupying rows 3..4 and cols 1..2 at the bottom-center EXIT.

Board & Pieces:
- Grid cells hold a piece ID (e.g. 'C', 'A', 'B', ...) or '.' for an empty cell (always 2 empty cells).
- Block types: 'C' is 2x2 (unique target), plus 2x1 vertical, 1x2 horizontal, and 1x1 unit blocks.

Tool & Movement Rules:
- `move(moves)`: submit 1 to {max_batch_size} sequential slide items `{{piece, dir, steps?}}`.
  - `piece`: block ID to slide (e.g. "C", "A").
  - `dir`: direction — `U` (up, -row), `D` (down, +row), `L` (left, -col), `R` (right, +col).
  - `steps`: integer >= 1 (default 1).
- Step counting: **1 single-cell slide = 1 step** (sliding a block `steps=k` cells counts as `k` steps).
- Collision & bounds: a multi-cell slide (`steps >= 2`) executes 1 cell at a time and is strictly rejected without moving that block if ANY intermediate or final cell goes out of bounds or collides with another block (blocks can NEVER jump over or overlap other blocks).
- Early stop: batch execution stops immediately once `'C'` reaches `(3, 1)` (SOLVED), at the first blocked move (earlier valid moves in the batch are kept), or when step budget runs out.
- Budget: up to {max_steps} total single-cell steps, {max_tool_calls} tool calls, {timeout_minutes} minutes (1 chance; no restart)."""

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "move",
        "description": (
            "Execute 1 to 20 sequential block slides {piece, dir, steps?} "
            f"on the 5x4 {_GAME_CODE} board. "
            "Each single-cell slide counts as 1 step (so steps=k counts as k steps). "
            "Slides 1 cell at a time and rejects out-of-bounds or overlapping/jump-over moves. "
            "Stops immediately if 'C' reaches (3, 1) or at the first blocked move."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "moves": {
                    "type": "array",
                    "description": (
                        "Non-empty list of {piece, dir, steps?} slide objects "
                        "(steps defaults to 1)."
                    ),
                    "minItems": 1,
                    "maxItems": _MAX_BATCH_SIZE,
                    "items": {
                        "type": "object",
                        "properties": {
                            "piece": {
                                "type": "string",
                                "description": "Piece ID to slide (e.g. 'C', 'A', 'B').",
                            },
                            "dir": {
                                "type": "string",
                                "enum": ["U", "D", "L", "R"],
                                "description": "Slide direction: U (-row), D (+row), L (-col), R (+col).",
                            },
                            "steps": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Number of single-cell slides in dir (default 1; counts as steps steps).",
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


class KlotskiInstance:
    """Stateful per-attempt Klotski GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError(f"Klotski puzzle {puzzle.id!r} missing payload dict.")
        pieces = puzzle.payload.get("pieces")
        if pieces is None:
            raise ValueError(f"Klotski puzzle {puzzle.id!r} missing payload['pieces'].")
        self._puzzle = puzzle
        self._limits = limits
        self._game = KlotskiGame(pieces)
        self._total_steps = 0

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
        c_r, c_c = self._game.piece_pos("C")
        return (
            f"Target ('C') at ({c_r}, {c_c}) -> target ({EXIT_ROW}, {EXIT_COL}) · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"Initial 5x4 {_GAME_CODE} board (top-left (0, 0), exit at ({EXIT_ROW}, {EXIT_COL})):\n"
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
        return build_klotski_snapshot(
            self._game,
            total_steps=self._total_steps,
            anim_hint=anim_hint,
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
            frames=frames or [],
            action_label=action_label,
        )

    def _validate_moves_upfront(
        self, moves_raw: Any, max_batch: int
    ) -> tuple[list[tuple[str, str, int]] | None, str | None]:
        if not isinstance(moves_raw, list):
            return None, "'moves' must be a non-empty list of {piece, dir, steps?} objects."
        if not moves_raw:
            return None, "'moves' must contain at least 1 slide."
        if len(moves_raw) > max_batch:
            return None, f"Too many move items ({len(moves_raw)}); max {max_batch} per call."

        valid_pieces = self._game.pieces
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
            if piece_id not in valid_pieces:
                return None, f"moves[{idx}]: unknown piece {raw_piece!r}."

            raw_dir = item["dir"]
            if not isinstance(raw_dir, str):
                return None, f"moves[{idx}].dir={raw_dir!r} must be U, D, L, or R."
            direction = raw_dir.strip().upper()
            if direction not in DIRECTIONS:
                return None, f"moves[{idx}].dir={raw_dir!r} must be U, D, L, or R."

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

        max_batch = min(self._limits.max_batch_size, max(1, int(budget.max_batch_size)))
        validated, err = self._validate_moves_upfront(arguments.get("moves"), max_batch)
        if err is not None or validated is None:
            return self._error_outcome(err or "Invalid moves.", budget)
        if budget.remaining_steps <= 0:
            return self._error_outcome("No steps remaining in step budget.", budget)

        requested_total_steps = sum(s for _, _, s in validated)
        steps_executed = 0
        frames: list[dict[str, Any]] = []
        summaries: list[str] = []

        for idx, (piece_id, direction, slide_steps) in enumerate(validated):
            slide_err = self._game.validate_slide(piece_id, direction, slide_steps)
            if slide_err is not None:
                prefix = (
                    f"Executed first {steps_executed} step(s), stopped at "
                    if steps_executed > 0
                    else ""
                )
                return self._error_outcome(
                    f"{prefix}move[{idx}] ({piece_id} {direction}x{slide_steps}): {slide_err}",
                    budget,
                    steps_delta=steps_executed,
                    frames=frames,
                    action_label=f"move({steps_executed} ok, failed at {idx})",
                )

            remaining_left = budget.remaining_steps - steps_executed
            if remaining_left <= 0:
                break

            actual_cells = min(slide_steps, remaining_left)
            did = 0
            for _ in range(actual_cells):
                pos_from, pos_to = self._game.step_one(piece_id, direction)
                did += 1
                steps_executed += 1
                self._total_steps += 1
                frames.append(
                    self._current_snapshot(
                        anim_hint={
                            "type": "slide",
                            "piece": piece_id,
                            "dir": direction,
                            "from": [pos_from[0], pos_from[1]],
                            "to": [pos_to[0], pos_to[1]],
                        }
                    )
                )
                if self._game.is_solved():
                    break

            summaries.append(f"{piece_id}:{direction}" if did == 1 else f"{piece_id}:{direction}x{did}")
            if self._game.is_solved() or steps_executed >= budget.remaining_steps:
                break

        action_label = f"move({'; '.join(summaries)})"
        if self._game.is_solved():
            return StepOutcome(
                feedback=(
                    f"Solved! Target ('C') reached ({EXIT_ROW}, {EXIT_COL}) after "
                    f"{steps_executed} step(s) ({'; '.join(summaries)}).\n"
                    f"{self._game.render_ascii()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=steps_executed,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=frames,
                action_label=action_label,
            )

        suffix = (
            f" (step budget reached: {steps_executed}/{requested_total_steps} requested step(s))"
            if steps_executed < requested_total_steps
            else ""
        )
        return StepOutcome(
            feedback=(
                f"Executed {steps_executed} step(s){suffix}: {'; '.join(summaries)}.\n"
                f"{self._game.render_ascii()}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=steps_executed,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=action_label,
        )

    def render_ascii(self) -> str:
        return self._game.render_ascii()

    def render_rich(self) -> Any:
        return klotski_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class KlotskiPlugin:
    """Registered GamePlugin for 3-tier 5x4 Klotski."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="klotski",
            name="Klotski",
            phase=2,
            category="Sliding-Block Search",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> KlotskiInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Klotski tier: {puzzle.tier!r}")
        return KlotskiInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Klotski tier: {tier!r}")
        return generate_klotski_puzzle(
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
            errors.append(f"Expected game_id 'klotski', got {puzzle.game_id!r}.")
        if puzzle.tier not in KLOTSKI_STEP_BANDS:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        if not isinstance(puzzle.payload, dict):
            errors.append("payload must be a dict.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if puzzle.payload.get("rows") != ROWS or puzzle.payload.get("cols") != COLS:
            errors.append(
                f"Expected rows={ROWS}, cols={COLS}, got "
                f"rows={puzzle.payload.get('rows')!r}, cols={puzzle.payload.get('cols')!r}."
            )
        if puzzle.payload.get("exit") != [EXIT_ROW, EXIT_COL]:
            errors.append(
                f"Expected exit=[{EXIT_ROW}, {EXIT_COL}], got {puzzle.payload.get('exit')!r}."
            )

        raw_pieces = puzzle.payload.get("pieces")
        try:
            game = KlotskiGame(raw_pieces)  # type: ignore[arg-type]
        except ValueError as exc:
            errors.append(f"Invalid Klotski payload: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if game.is_solved():
            errors.append("Initial Klotski board must not already be solved.")

        lo, hi = KLOTSKI_STEP_BANDS[puzzle.tier]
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
            exact_min = shortest_steps_bfs(game)
            if exact_min is None:
                errors.append("Initial Klotski board is unsolvable by BFS.")
            elif exact_min != primary:
                errors.append(
                    f"BFS shortest steps ({exact_min}) != difficulty_metrics['primary'] ({primary})."
                )

        return VerifyResult(ok=not errors, errors=errors, unique=None)


PLUGIN = KlotskiPlugin()


def get_plugin() -> KlotskiPlugin:
    """Return the singleton KlotskiPlugin instance."""
    return PLUGIN
