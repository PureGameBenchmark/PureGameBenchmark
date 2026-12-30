"""Sudoku GamePlugin and GameInstance implementation."""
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
from puregamebench.games.sudoku.engine import (
    SudokuGame,
    find_conflicts,
    solve_sudoku_dlx,
    validate_grid,
)
from puregamebench.games.sudoku.generator import (
    SUDOKU_TIER_SPECS,
    generate_sudoku_puzzle,
    grade_sudoku,
)
from puregamebench.games.sudoku.render import build_sudoku_snapshot, sudoku_to_rich

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 81
_TIER_EXPECTED_GRADE: dict[Tier, int] = {"easy": 1, "medium": 2, "hard": 3}

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=60,
        max_steps=200,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=60,
        max_steps=200,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=60,
        max_steps=200,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("sudoku")

_SYSTEM_PROMPT = """\
You are playing {game_code} (a 9×9 grid puzzle).
Goal: fill every empty cell (`.`) with a digit from 1 to 9 so that each row (0..8), each column (0..8), and each 3×3 box contains every digit 1..9 exactly once.

Coordinates & State:
- Coordinates are 0-indexed `(r, c)` with `(0, 0)` at the top-left (`r` = row 0..8, `c` = col 0..8).
- Given clue cells are immutable and cannot be overwritten or cleared.
- You may place digits into multiple cells per call and overwrite or clear your own previously placed cells if you notice a conflict or mistake.

Tools:
- `set_cells(moves)`: submit a list of `{{r, c, v}}` assignments (`r` in 0..8, `c` in 0..8, `v` in 1..9), up to {max_batch_size} cells per call.
- `clear_cells(cells)`: submit a list of `[r, c]` coordinates to clear back to empty (0), up to {max_batch_size} cells per call.

Limits & Scoring:
- Each cell write or clear executed counts as 1 step. You have at most {max_steps} total steps, {max_tool_calls} tool calls, and {timeout_minutes} minutes.
- Invalid tool calls (out-of-range coordinates/values, invalid types, or targeting immutable given clues) consume a tool call and apply zero changes.
- Completing a valid conflict-free 9×9 board solves the puzzle immediately (any trailing moves in the same batch after completion are not executed)."""

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "set_cells",
        "description": (
            "Place digits 1..9 into one or more empty or player-filled cells "
            "(up to 81 per call). Immutable given clue cells cannot be overwritten."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "moves": {
                    "type": "array",
                    "description": (
                        "Non-empty list of cell assignments {r, c, v} with 0-indexed "
                        "row r (0..8), column c (0..8), and digit v (1..9)."
                    ),
                    "minItems": 1,
                    "maxItems": _MAX_BATCH_SIZE,
                    "items": {
                        "type": "object",
                        "properties": {
                            "r": {"type": "integer", "minimum": 0, "maximum": 8},
                            "c": {"type": "integer", "minimum": 0, "maximum": 8},
                            "v": {"type": "integer", "minimum": 1, "maximum": 9},
                        },
                        "required": ["r", "c", "v"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["moves"],
            "additionalProperties": False,
        },
    },
    {
        "name": "clear_cells",
        "description": (
            "Clear one or more player-filled cells back to empty (0). "
            "Immutable given clue cells cannot be cleared."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "cells": {
                    "type": "array",
                    "description": (
                        "Non-empty list of [r, c] coordinates with 0-indexed "
                        "row r (0..8) and column c (0..8)."
                    ),
                    "minItems": 1,
                    "maxItems": _MAX_BATCH_SIZE,
                    "items": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0, "maximum": 8},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                }
            },
            "required": ["cells"],
            "additionalProperties": False,
        },
    },
]


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class SudokuInstance:
    """Stateful per-attempt Sudoku GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        raw_givens = puzzle.payload.get("givens")
        if raw_givens is None:
            raise ValueError(f"Sudoku puzzle {puzzle.id!r} missing payload['givens'].")
        self._puzzle = puzzle
        self._limits = limits
        self._game = SudokuGame(raw_givens)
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
        conflicts = self._game.conflicts()
        conflict_text = (
            f"Conflicts at: {', '.join(f'({r}, {c})' for r, c in conflicts)}."
            if conflicts
            else "No conflicts."
        )
        return (
            f"Filled: {self._game.filled_count()}/81 · "
            f"Empty: {self._game.empty_count()} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}.\n"
            f"{conflict_text}"
        )

    def initial_message(self) -> str:
        return (
            f"Initial 9×9 {_GAME_CODE} board (0-indexed top-left (0, 0), '.' = empty):\n"
            f"{self._game.render()}\n"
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
        return build_sudoku_snapshot(
            self._game,
            total_steps=self._total_steps,
            anim_hint=anim_hint,
        )

    def _error_outcome(self, msg: str, budget: StepBudget) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{self._game.render()}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
        )

    def _validate_set_moves(
        self, moves_raw: Any, max_batch: int
    ) -> tuple[list[tuple[int, int, int]] | None, str | None]:
        if not isinstance(moves_raw, list):
            return None, "'moves' must be a non-empty list of {r, c, v} objects."
        if not moves_raw:
            return None, "'moves' must contain at least 1 assignment."
        if len(moves_raw) > max_batch:
            return None, f"Too many moves ({len(moves_raw)}); max {max_batch} per call."

        validated: list[tuple[int, int, int]] = []
        for idx, item in enumerate(moves_raw):
            if not isinstance(item, dict):
                return None, f"moves[{idx}] must be a {{r, c, v}} object."
            extra = set(item.keys()) - {"r", "c", "v"}
            if extra:
                return None, f"moves[{idx}] has unexpected keys: {sorted(extra)}."
            if "r" not in item or "c" not in item or "v" not in item:
                return None, f"moves[{idx}] must contain 'r', 'c', and 'v'."
            r, c, v = item["r"], item["c"], item["v"]
            if not _is_int_not_bool(r) or not (0 <= r < 9):
                return None, f"moves[{idx}].r={r!r} must be an integer in 0..8."
            if not _is_int_not_bool(c) or not (0 <= c < 9):
                return None, f"moves[{idx}].c={c!r} must be an integer in 0..8."
            if not _is_int_not_bool(v) or not (1 <= v <= 9):
                return None, f"moves[{idx}].v={v!r} must be an integer in 1..9."
            if self._game.is_given(r, c):
                return None, f"moves[{idx}] targets immutable given clue at ({r}, {c})."
            validated.append((r, c, v))
        return validated, None

    def _validate_clear_cells(
        self, cells_raw: Any, max_batch: int
    ) -> tuple[list[tuple[int, int]] | None, str | None]:
        if not isinstance(cells_raw, list):
            return None, "'cells' must be a non-empty list of [r, c] coordinates."
        if not cells_raw:
            return None, "'cells' must contain at least 1 [r, c] coordinate."
        if len(cells_raw) > max_batch:
            return None, f"Too many cells ({len(cells_raw)}); max {max_batch} per call."

        validated: list[tuple[int, int]] = []
        for idx, item in enumerate(cells_raw):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return None, f"cells[{idx}] must be a 2-element [r, c] pair."
            r, c = item[0], item[1]
            if not _is_int_not_bool(r) or not (0 <= r < 9):
                return None, f"cells[{idx}][0]={r!r} must be an integer in 0..8."
            if not _is_int_not_bool(c) or not (0 <= c < 9):
                return None, f"cells[{idx}][1]={c!r} must be an integer in 0..8."
            if self._game.is_given(r, c):
                return None, f"cells[{idx}] targets immutable given clue at ({r}, {c})."
            validated.append((r, c))
        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if not isinstance(arguments, dict):
            return self._error_outcome("invalid tool arguments; expected JSON object.", budget)

        max_batch = min(_MAX_BATCH_SIZE, max(1, int(budget.max_batch_size)))

        if name == "set_cells":
            extra = set(arguments.keys()) - {"moves"}
            if extra:
                return self._error_outcome(
                    f"Unexpected arguments for set_cells: {sorted(extra)}.", budget
                )
            validated_moves, err = self._validate_set_moves(arguments.get("moves"), max_batch)
            if err is not None or validated_moves is None:
                return self._error_outcome(err or "invalid moves", budget)
            if budget.remaining_steps <= 0:
                return self._error_outcome("no steps remaining in step budget.", budget)

            limit = min(len(validated_moves), budget.remaining_steps)
            executed = 0
            hint_cells: list[dict[str, int]] = []
            for r, c, v in validated_moves[:limit]:
                prev = self._game.set_cell(r, c, v)
                executed += 1
                self._total_steps += 1
                hint_cells.append({"r": r, "c": c, "v": v, "prev": prev})
                if self._game.is_solved():
                    break

            frame = self._current_snapshot(
                anim_hint={"type": "set_cells", "cells": hint_cells}
            )
            action_label = f"set_cells({executed} cell{'s' if executed != 1 else ''})"

            if self._game.is_solved():
                return StepOutcome(
                    feedback=(
                        f"Solved! Placed {executed} cell(s) and completed {_GAME_CODE}.\n"
                        f"{self._game.render()}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=executed,
                    valid=True,
                    chance_reset=False,
                    terminal=TerminalReason.SOLVED,
                    frames=[frame],
                    action_label=action_label,
                )

            suffix = (
                f" (step budget reached; applied first {executed} of {len(validated_moves)})"
                if executed < len(validated_moves)
                else ""
            )
            return StepOutcome(
                feedback=(
                    f"Updated {executed} cell(s){suffix}.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[frame],
                action_label=action_label,
            )

        if name == "clear_cells":
            extra = set(arguments.keys()) - {"cells"}
            if extra:
                return self._error_outcome(
                    f"Unexpected arguments for clear_cells: {sorted(extra)}.", budget
                )
            validated_cells, err = self._validate_clear_cells(arguments.get("cells"), max_batch)
            if err is not None or validated_cells is None:
                return self._error_outcome(err or "invalid cells", budget)
            if budget.remaining_steps <= 0:
                return self._error_outcome("no steps remaining in step budget.", budget)

            limit = min(len(validated_cells), budget.remaining_steps)
            executed = 0
            hint_cells = []
            for r, c in validated_cells[:limit]:
                prev = self._game.clear_cell(r, c)
                executed += 1
                self._total_steps += 1
                hint_cells.append({"r": r, "c": c, "v": 0, "prev": prev})

            frame = self._current_snapshot(
                anim_hint={"type": "clear_cells", "cells": hint_cells}
            )
            action_label = f"clear_cells({executed} cell{'s' if executed != 1 else ''})"
            suffix = (
                f" (step budget reached; cleared first {executed} of {len(validated_cells)})"
                if executed < len(validated_cells)
                else ""
            )
            return StepOutcome(
                feedback=(
                    f"Cleared {executed} cell(s){suffix}.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[frame],
                action_label=action_label,
            )

        return self._error_outcome(
            f"Unknown tool {name!r}. Use 'set_cells' or 'clear_cells'.", budget
        )

    def render_ascii(self) -> str:
        return self._game.render()

    def render_rich(self) -> Any:
        return sudoku_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class SudokuPlugin:
    """Registered GamePlugin for 9x9 Sudoku."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="sudoku",
            name="Sudoku",
            phase=2,
            category="Constraint Propagation",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> SudokuInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Sudoku tier: {puzzle.tier!r}")
        return SudokuInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Sudoku tier: {tier!r}")
        return generate_sudoku_puzzle(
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
            errors.append(f"Expected game_id 'sudoku', got {puzzle.game_id!r}.")
        if puzzle.tier not in SUDOKU_TIER_SPECS:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        raw_givens = puzzle.payload.get("givens") if isinstance(puzzle.payload, dict) else None
        if raw_givens is None:
            errors.append("payload['givens'] is missing.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        try:
            givens = validate_grid(raw_givens, allow_conflicts=True)
        except ValueError as exc:
            errors.append(f"Invalid payload['givens']: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if find_conflicts(givens):
            errors.append("Initial givens contain conflicting clues.")
            return VerifyResult(ok=False, errors=errors, unique=False)

        empty_count = sum(1 for r in range(9) for c in range(9) if givens[r][c] == 0)
        if empty_count == 0:
            errors.append("Initial Sudoku board must not already be solved.")

        # Enforce strict unique solution via DLX exact cover (limit=2)
        dlx_sols = solve_sudoku_dlx(givens, limit=2)
        if len(dlx_sols) != 1:
            errors.append(
                f"Puzzle does not have a unique solution (found {len(dlx_sols)} solution(s) with limit=2)."
            )
            return VerifyResult(ok=False, errors=errors, unique=False)

        # Verify human-logic difficulty grade and monotonic primary metric
        expected_grade = _TIER_EXPECTED_GRADE[puzzle.tier]
        grade_res = grade_sudoku(givens)
        if not grade_res.unique or grade_res.grade is None:
            errors.append("Human-logic grader failed to confirm unique solvable puzzle.")
            return VerifyResult(ok=False, errors=errors, unique=False)
        if grade_res.grade != expected_grade:
            errors.append(
                f"Tier {puzzle.tier!r} expects logic grade {expected_grade}, got {grade_res.grade} "
                f"(tier={grade_res.tier!r})."
            )

        expected_primary = expected_grade * 100 + empty_count
        primary = puzzle.difficulty_metrics.get("primary")
        if primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

        # Verify witness replays cleanly onto the unique solution within limits
        tool_calls = (
            puzzle.witness.get("tool_calls") if isinstance(puzzle.witness, dict) else None
        )
        if not isinstance(tool_calls, list) or not tool_calls:
            errors.append("witness['tool_calls'] must be a non-empty list.")
            return VerifyResult(ok=False, errors=errors, unique=True)

        limits = self.meta.default_limits[puzzle.tier]
        if len(tool_calls) > limits.max_tool_calls:
            errors.append(
                f"witness tool_calls count ({len(tool_calls)}) exceeds max_tool_calls ({limits.max_tool_calls})."
            )

        game = SudokuGame(givens)
        total_steps = 0
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or tc.get("name") not in ("set_cells", "clear_cells"):
                errors.append(
                    f"witness tool_calls[{idx}] must call 'set_cells' or 'clear_cells'."
                )
                break
            args = tc.get("arguments")
            if not isinstance(args, dict):
                errors.append(f"witness tool_calls[{idx}] missing arguments dict.")
                break
            if tc["name"] == "set_cells":
                moves = args.get("moves")
                if not isinstance(moves, list) or not moves or len(moves) > limits.max_batch_size:
                    errors.append(f"witness tool_calls[{idx}] has invalid 'moves' batch.")
                    break
                try:
                    for mv in moves:
                        if not isinstance(mv, dict):
                            raise ValueError("move entry must be a dict")
                        game.set_cell(mv["r"], mv["c"], mv["v"])
                        total_steps += 1
                        if game.is_solved():
                            break
                except (KeyError, TypeError, ValueError) as exc:
                    errors.append(f"witness tool_calls[{idx}] failed: {exc}")
                    break
            else:
                cells = args.get("cells")
                if not isinstance(cells, list) or not cells or len(cells) > limits.max_batch_size:
                    errors.append(f"witness tool_calls[{idx}] has invalid 'cells' batch.")
                    break
                try:
                    for pair in cells:
                        game.clear_cell(pair[0], pair[1])
                        total_steps += 1
                except (IndexError, TypeError, ValueError) as exc:
                    errors.append(f"witness tool_calls[{idx}] failed: {exc}")
                    break
            if game.is_solved():
                break

        if not game.is_solved():
            errors.append("witness did not reach a solved Sudoku board.")
        elif total_steps > limits.max_steps:
            errors.append(
                f"witness steps ({total_steps}) exceed tier max_steps ({limits.max_steps})."
            )

        return VerifyResult(ok=not errors, errors=errors, unique=True)


PLUGIN = SudokuPlugin()


def get_plugin() -> SudokuPlugin:
    """Return the singleton SudokuPlugin instance."""
    return PLUGIN
