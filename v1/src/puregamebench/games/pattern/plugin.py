"""Pattern (Nonogram) GamePlugin and GameInstance implementation."""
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
from puregamebench.games.pattern.engine import (
    CELL_STATES,
    PatternGame,
    count_solutions,
    validate_clues,
)
from puregamebench.games.pattern.generator import (
    PATTERN_TIER_SPECS,
    compute_pattern_primary,
    generate_pattern_puzzle,
)
from puregamebench.games.pattern.render import (
    build_pattern_snapshot,
    pattern_to_rich,
    render_pattern_ascii,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 80

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=40,
        max_steps=100,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=80,
        max_steps=200,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=140,
        max_steps=400,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("pattern")

_SYSTEM_PROMPT = """\
You are playing {game_code} (a {rows}×{cols} logic puzzle).
Goal: mark cells as `"fill"` (`#`) so that in every row `0..{max_r}` (left-to-right) and every column `0..{max_c}` (top-to-bottom), the consecutive runs of `"fill"` cells match the given run-length clues in exact order.

Rules & Legend:
- Coordinates are 0-indexed `(r, c)` with `(0, 0)` at top-left (`0 <= r <= {max_r}`, `0 <= c <= {max_c}`).
- Canonical empty clue `[0]` means ZERO `"fill"` cells in that row or column.
- Cells left `"clear"` (`.`) or marked `"empty"` (`x`) both count as unfilled; `"empty"` is a scratchpad mark to help deduction.
- Board legend: `#` = fill, `x` = empty, `.` = clear (unknown), `*` = line clue currently satisfied.

Tool:
- `set_cells(cells)`: update 1..{max_batch_size} unique `(r, c)` cells `{{r, c, state}}` where `state` is `"fill"`, `"empty"`, or `"clear"`.
  - Input validation is atomic upfront (out-of-bounds, duplicate `(r, c)`, or invalid types reject the whole call with zero changes).
  - Execution stops immediately when all row and column clues are simultaneously satisfied (`SOLVED`).

Limits: {max_steps} total steps, {max_tool_calls} tool calls, {timeout_minutes} minutes."""


def _build_tools_schema(rows: int, cols: int, max_batch: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "set_cells",
            "description": (
                f"Set 1..{max_batch} unique (r, c) cells to 'fill', 'empty', or 'clear'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cells": {
                        "type": "array",
                        "description": (
                            "Non-empty list of unique {r, c, state} cell updates."
                        ),
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": {
                            "type": "object",
                            "properties": {
                                "r": {"type": "integer", "minimum": 0, "maximum": rows - 1},
                                "c": {"type": "integer", "minimum": 0, "maximum": cols - 1},
                                "state": {
                                    "type": "string",
                                    "enum": ["fill", "empty", "clear"],
                                },
                            },
                            "required": ["r", "c", "state"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["cells"],
                "additionalProperties": False,
            },
        }
    ]


class PatternInstance:
    """Stateful per-attempt Pattern (Nonogram) GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError(f"Pattern puzzle {puzzle.id!r} missing payload dict.")
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        row_clues = puzzle.payload.get("row_clues")
        col_clues = puzzle.payload.get("col_clues")
        if rows is None or cols is None or row_clues is None or col_clues is None:
            raise ValueError(
                f"Pattern puzzle {puzzle.id!r} missing rows/cols/row_clues/col_clues."
            )
        self._puzzle = puzzle
        self._limits = limits
        self._game = PatternGame(rows, cols, row_clues, col_clues)
        self._total_steps = 0
        self._tools_template = _build_tools_schema(
            self._game.rows, self._game.cols, limits.max_batch_size
        )

    def system_prompt(self) -> str:
        timeout_minutes = max(1, round(self._limits.max_duration_sec / 60))
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
            rows=self._game.rows,
            cols=self._game.cols,
            max_r=self._game.rows - 1,
            max_c=self._game.cols - 1,
            max_batch_size=self._limits.max_batch_size,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        row_sat = sum(1 for ok in self._game.row_satisfied() if ok)
        col_sat = sum(1 for ok in self._game.col_satisfied() if ok)
        return (
            f"Filled: {self._game.filled_count()}/{self._game.target_filled_count} · "
            f"Rows satisfied: {row_sat}/{self._game.rows} · "
            f"Cols satisfied: {col_sat}/{self._game.cols} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"{_GAME_CODE} {self._game.rows}×{self._game.cols} "
            f"(target filled cells: {self._game.target_filled_count}).\n"
            f"{render_pattern_ascii(self._game)}\n"
            f"{self._status_line(self._limits.max_tool_calls)}\n"
            "Begin."
        )

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._tools_template)

    def _current_snapshot(
        self, *, anim_hint: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return build_pattern_snapshot(
            self._game,
            total_steps=self._total_steps,
            anim_hint=anim_hint,
        )

    def _error_outcome(self, msg: str, budget: StepBudget) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{render_pattern_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
        )

    def _validate_cells_upfront(
        self, cells_raw: Any, max_batch: int
    ) -> tuple[list[tuple[int, int, str]] | None, str | None]:
        if not isinstance(cells_raw, list):
            return None, "'cells' must be a non-empty list of {r, c, state} objects."
        if not cells_raw:
            return None, "'cells' must contain at least 1 cell update."
        if len(cells_raw) > max_batch:
            return None, f"Too many cell updates ({len(cells_raw)}); max {max_batch} per call."

        required_keys = {"r", "c", "state"}
        validated: list[tuple[int, int, str]] = []
        seen_coords: set[tuple[int, int]] = set()

        for idx, item in enumerate(cells_raw):
            if not isinstance(item, dict):
                return None, f"cells[{idx}] must be a {{r, c, state}} object."
            extra = set(item.keys()) - required_keys
            if extra:
                return None, f"cells[{idx}] has unexpected keys: {sorted(extra)}."
            missing = required_keys - set(item.keys())
            if missing:
                return None, f"cells[{idx}] missing required keys: {sorted(missing)}."

            r, c, state = item["r"], item["c"], item["state"]
            coord_err = self._game.validate_cell_coords(r, c)
            if coord_err is not None:
                return None, f"cells[{idx}]: {coord_err}"
            if state not in CELL_STATES:
                return (
                    None,
                    f"cells[{idx}].state={state!r} must be one of {CELL_STATES}.",
                )
            coord = (r, c)
            if coord in seen_coords:
                return (
                    None,
                    f"cells[{idx}]: duplicate coordinate ({r}, {c}) in batch.",
                )
            seen_coords.add(coord)
            validated.append((r, c, state))

        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("invalid tool arguments; expected JSON object.", budget)
        if name != "set_cells":
            return self._error_outcome(f"Unknown tool {name!r}. Use 'set_cells'.", budget)

        extra = set(arguments.keys()) - {"cells"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for set_cells: {sorted(extra)}.", budget
            )

        max_batch = min(self._limits.max_batch_size, max(1, int(budget.max_batch_size)))
        validated, err = self._validate_cells_upfront(arguments.get("cells"), max_batch)
        if err is not None or validated is None:
            return self._error_outcome(err or "invalid cells", budget)
        if budget.remaining_steps <= 0:
            return self._error_outcome("No steps remaining in step budget.", budget)

        executed = 0
        hint_cells: list[dict[str, Any]] = []
        budget_stopped = False

        for r, c, state in validated:
            if executed >= budget.remaining_steps:
                budget_stopped = True
                break
            prev_state = self._game.set_cell(r, c, state)
            executed += 1
            self._total_steps += 1
            hint_cells.append(
                {"r": r, "c": c, "state": state, "prev_state": prev_state}
            )
            if self._game.is_solved():
                break

        frame = self._current_snapshot(
            anim_hint={"type": "set_cells", "cells": hint_cells}
        )
        action_label = f"set_cells({executed} cell{'s' if executed != 1 else ''})"

        if self._game.is_solved():
            return StepOutcome(
                feedback=(
                    f"Solved! Matched all {self._game.rows} row clues and "
                    f"{self._game.cols} column clues after {executed} update(s).\n"
                    f"{render_pattern_ascii(self._game)}\n"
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
            f" (step budget reached; applied first {executed} of {len(validated)})"
            if budget_stopped
            else ""
        )
        return StepOutcome(
            feedback=(
                f"Updated {executed} cell(s){suffix}.\n"
                f"{render_pattern_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=executed,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=[frame],
            action_label=action_label,
        )

    def render_ascii(self) -> str:
        return render_pattern_ascii(self._game)

    def render_rich(self) -> Any:
        return pattern_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class PatternPlugin:
    """Registered GamePlugin for Pattern (Nonogram) with DP unique-solution verification."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="pattern",
            name="Pattern",
            phase=4,
            category="Line Deduction & Tomography",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> PatternInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Pattern tier: {puzzle.tier!r}")
        return PatternInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Pattern tier: {tier!r}")
        return generate_pattern_puzzle(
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
            errors.append(f"Expected game_id 'pattern', got {puzzle.game_id!r}.")
        if puzzle.tier not in PATTERN_TIER_SPECS:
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

        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        raw_row_clues = puzzle.payload.get("row_clues")
        raw_col_clues = puzzle.payload.get("col_clues")

        try:
            row_clues, col_clues = validate_clues(rows, cols, raw_row_clues, raw_col_clues)
        except ValueError as exc:
            errors.append(f"Invalid payload clues/dimensions: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        allowed_dims = PATTERN_TIER_SPECS[puzzle.tier]
        if (rows, cols) not in allowed_dims:
            errors.append(
                f"Tier {puzzle.tier!r} expects dims in {allowed_dims}, got ({rows!r}, {cols!r})."
            )

        solve_res = count_solutions(rows, cols, row_clues, col_clues, limit=2)
        if solve_res.aborted or not solve_res.complete:
            errors.append("Solver aborted before completing uniqueness check.")
            return VerifyResult(ok=False, errors=errors, unique=None)
        if solve_res.count != 1:
            errors.append(
                f"Puzzle does not have a unique solution (found {solve_res.count} solution(s) with limit=2)."
            )
            return VerifyResult(ok=False, errors=errors, unique=False)

        sol_grid = solve_res.solutions[0]
        expected_primary = compute_pattern_primary(
            puzzle.tier, rows, cols, row_clues, col_clues, solve_res
        )
        primary = (
            puzzle.difficulty_metrics.get("primary")
            if isinstance(puzzle.difficulty_metrics, dict)
            else None
        )
        if primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

        witness_sol = puzzle.witness.get("solution")
        if witness_sol is not None and witness_sol != sol_grid:
            errors.append("witness['solution'] does not match the unique solution.")

        tool_calls = puzzle.witness.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            errors.append("witness['tool_calls'] must be a non-empty list.")
            return VerifyResult(ok=False, errors=errors, unique=True)

        limits = self.meta.default_limits[puzzle.tier]
        inst = self.create_instance(puzzle)
        steps_used = 0
        calls_used = 0
        terminal: TerminalReason | None = None

        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or tc.get("name") != "set_cells":
                errors.append(f"witness tool_calls[{idx}] must call 'set_cells'.")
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
        if calls_used > limits.max_tool_calls:
            errors.append(
                f"witness calls ({calls_used}) exceed max_tool_calls ({limits.max_tool_calls})."
            )
        if steps_used > limits.max_steps:
            errors.append(
                f"witness steps ({steps_used}) exceed max_steps ({limits.max_steps})."
            )

        return VerifyResult(ok=not errors, errors=errors, unique=True)


PLUGIN = PatternPlugin()


def get_plugin() -> PatternPlugin:
    """Return the singleton PatternPlugin instance."""
    return PLUGIN
