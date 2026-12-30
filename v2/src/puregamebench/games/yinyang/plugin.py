"""Yin-Yang (game18) GamePlugin and GameInstance implementation."""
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
from puregamebench.games.yinyang.engine import (
    VALID_EDIT_COLORS,
    YinYangGame,
    count_solutions,
    validate_payload,
)
from puregamebench.games.yinyang.generator import (
    FINAL_VERIFY_NODE_LIMIT,
    YINYANG_TIER_SPECS,
    compute_yinyang_primary,
    generate_yinyang_puzzle,
)
from puregamebench.games.yinyang.render import (
    build_yinyang_snapshot,
    render_yinyang_ascii,
    yinyang_to_rich,
)

_RULES_VERSION = "1.0"
_GAME_CODE = game_prompt_code("yinyang")

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=40,
        max_steps=100,
        max_batch_size=40,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=80,
        max_steps=200,
        max_batch_size=60,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=140,
        max_steps=320,
        max_batch_size=80,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_SYSTEM_PROMPT = """\
You are playing {game_code} (a {rows}×{cols} two-color grid logic puzzle).
Goal: fill every empty cell on the board with either `"W"` (white) or `"B"` (black) so that all rules below hold simultaneously.

Rules:
- Coordinates are 0-indexed `(r, c)` with `(0, 0)` at the top-left (`0 <= r <= {max_r}`, `0 <= c <= {max_c}`).
- Initial given cells shown in brackets (`[W]`, `[B]`) are locked and cannot be edited or cleared.
- Every cell must be filled (`W` or `B`; no empty `.` cells remaining).
- All `W` cells must form a SINGLE 4-connected region (orthogonally connected: up, down, left, right; diagonals do not connect).
- All `B` cells must form a SINGLE 4-connected region (orthogonally connected).
- No 2×2 subgrid may have all four cells the same color (no 2×2 all-`W` block and no 2×2 all-`B` block).

Board Legend:
- `[W]` / `[B]` = locked given cell (white / black)
- ` W ` / ` B ` = player-placed cell (white / black)
- ` . ` = empty cell

Tools:
- `set_cells(edits)`: update 1..{max_batch_size} unique editable `(r, c)` cells via `{{r, c, color}}` where `color` is `"W"`, `"B"`, or `"clear"`.
  - Validation is strictly atomic: out-of-bounds or non-integer/boolean coordinates, locked given cells, invalid colors, duplicate `(r, c)` within the same batch, empty `edits`, exceeding the batch size limit, or exceeding remaining steps reject the entire call with zero state changes and `0` steps consumed.
  - Only cells whose value actually changes count toward your step budget; valid no-op calls cost `0` steps.
  - The puzzle finishes immediately (`SOLVED`) as soon as every cell is filled and all rules hold.
- `clear_board()`: reset all non-given player cells back to empty (`.`). Costs `1` step if at least one cell changes, or `0` steps if no player cells are set.

Limits: {max_steps} total steps, {max_tool_calls} tool calls, {timeout_minutes} minutes."""


def _build_tools_schema(rows: int, cols: int, max_batch: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "set_cells",
            "description": (
                f"Atomically update 1..{max_batch} unique non-given (r, c) cells "
                "to 'W' (white), 'B' (black), or 'clear' (empty)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "edits": {
                        "type": "array",
                        "description": (
                            "Non-empty list of unique editable {r, c, color} cell updates."
                        ),
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": {
                            "type": "object",
                            "properties": {
                                "r": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": rows - 1,
                                },
                                "c": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": cols - 1,
                                },
                                "color": {
                                    "type": "string",
                                    "enum": list(VALID_EDIT_COLORS),
                                },
                            },
                            "required": ["r", "c", "color"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["edits"],
                "additionalProperties": False,
            },
        },
        {
            "name": "clear_board",
            "description": (
                "Reset all non-given player-placed cells to empty ('.'). "
                "Costs 1 step if any cell changes, otherwise 0 steps."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    ]


class YinYangInstance:
    """Stateful per-attempt GameInstance for game18."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError("Puzzle payload must be a dict.")
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        givens = puzzle.payload.get("givens")
        self._puzzle = puzzle
        self._limits = limits
        self._game = YinYangGame(rows, cols, givens)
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

    def _budget_line(self, remaining_calls: int) -> str:
        return (
            f"Steps used: {self._total_steps}/{self._limits.max_steps} | "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        empty_count = self._game.total_cells - self._game.given_count
        return (
            f"{_GAME_CODE} {self._game.rows}×{self._game.cols} "
            f"({self._game.given_count} locked givens, {empty_count} empty cells to fill).\n"
            f"{render_yinyang_ascii(self._game)}\n"
            f"{self._budget_line(self._limits.max_tool_calls)}\n"
            "Begin."
        )

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._tools_template)

    def _current_snapshot(
        self, *, anim_hint: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return build_yinyang_snapshot(
            self._game,
            total_steps=self._total_steps,
            anim_hint=anim_hint,
        )

    def _error_outcome(self, msg: str, budget: StepBudget) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{render_yinyang_ascii(self._game)}\n"
                f"{self._budget_line(budget.remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
            chance_reset=False,
            terminal=None,
        )

    def _validate_edits_upfront(
        self, edits_raw: Any, max_batch: int
    ) -> tuple[list[tuple[int, int, str]] | None, str | None]:
        if not isinstance(edits_raw, list):
            return None, "'edits' must be a non-empty list of {r, c, color} objects."
        if len(edits_raw) == 0:
            return None, "'edits' must contain at least 1 cell update."
        if len(edits_raw) > max_batch:
            return (
                None,
                f"Too many cell edits ({len(edits_raw)}); max {max_batch} per call.",
            )

        required_keys = {"r", "c", "color"}
        validated: list[tuple[int, int, str]] = []
        seen: set[tuple[int, int]] = set()

        for idx, item in enumerate(edits_raw):
            if not isinstance(item, dict):
                return None, f"edits[{idx}] must be a {{r, c, color}} object."
            keys = set(item.keys())
            extra = keys - required_keys
            if extra:
                return None, f"edits[{idx}] has unexpected keys: {sorted(extra)}."
            missing = required_keys - keys
            if missing:
                return None, f"edits[{idx}] missing required keys: {sorted(missing)}."

            r = item["r"]
            c = item["c"]
            color = item["color"]

            coord_err = self._game.validate_coord(r, c)
            if coord_err is not None:
                return None, f"edits[{idx}]: {coord_err}"
            if self._game.is_given(r, c):
                return (
                    None,
                    f"edits[{idx}]: cell ({r}, {c}) is a locked given and cannot be edited.",
                )
            if not isinstance(color, str) or color not in VALID_EDIT_COLORS:
                return (
                    None,
                    f"edits[{idx}].color={color!r} must be one of 'W', 'B', 'clear'.",
                )
            coord = (r, c)
            if coord in seen:
                return (
                    None,
                    f"edits[{idx}]: duplicate coordinate ({r}, {c}) in batch.",
                )
            seen.add(coord)
            target_ch = "." if color == "clear" else color
            validated.append((r, c, target_ch))

        return validated, None

    def _handle_set_cells(
        self, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        extra = set(arguments.keys()) - {"edits"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for set_cells: {sorted(extra)}.", budget
            )
        if "edits" not in arguments:
            return self._error_outcome(
                "Missing required argument 'edits' for set_cells.", budget
            )

        max_batch = min(self._limits.max_batch_size, int(budget.max_batch_size))
        validated, err = self._validate_edits_upfront(arguments["edits"], max_batch)
        if err is not None or validated is None:
            return self._error_outcome(err or "invalid edits.", budget)

        changed_count = self._game.preview_changed_count(validated)
        if changed_count > budget.remaining_steps:
            return self._error_outcome(
                f"Batch requires {changed_count} step(s), exceeding remaining step "
                f"budget ({budget.remaining_steps}); no cells were changed.",
                budget,
            )

        if changed_count == 0:
            return StepOutcome(
                feedback=(
                    "No changes applied (all requested cells already had those values).\n"
                    f"{render_yinyang_ascii(self._game)}\n"
                    f"{self._budget_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[],
                action_label="set_cells(0 changes)",
            )

        hint_cells = self._game.apply_edits(validated)
        self._total_steps += changed_count
        solved = self._game.is_solved()
        hint_type = "solved" if solved else "set_cells"
        frame = self._current_snapshot(
            anim_hint={"type": hint_type, "cells": hint_cells}
        )
        noun = "cell" if changed_count == 1 else "cells"
        action_label = f"set_cells({changed_count} {noun})"

        if solved:
            return StepOutcome(
                feedback=(
                    f"Solved! All {self._game.total_cells} cells are filled with one "
                    "4-connected W region, one 4-connected B region, and zero 2×2 "
                    f"same-color blocks ({changed_count} {noun} updated).\n"
                    f"{render_yinyang_ascii(self._game)}\n"
                    f"{self._budget_line(budget.remaining_calls)}"
                ),
                steps_delta=changed_count,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=[frame],
                action_label=action_label,
            )

        return StepOutcome(
            feedback=(
                f"Updated {changed_count} {noun}.\n"
                f"{render_yinyang_ascii(self._game)}\n"
                f"{self._budget_line(budget.remaining_calls)}"
            ),
            steps_delta=changed_count,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=[frame],
            action_label=action_label,
        )

    def _handle_clear_board(
        self, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if arguments:
            return self._error_outcome(
                f"Unexpected arguments for clear_board: {sorted(arguments.keys())}.",
                budget,
            )

        to_clear = self._game.player_filled_count()
        if to_clear == 0:
            return StepOutcome(
                feedback=(
                    "No changes applied (board already has no player-placed cells).\n"
                    f"{render_yinyang_ascii(self._game)}\n"
                    f"{self._budget_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[],
                action_label="clear_board(0 changes)",
            )

        if budget.remaining_steps < 1:
            return self._error_outcome(
                "clear_board requires 1 step, but remaining step budget is 0; "
                "no cells were changed.",
                budget,
            )

        hint_cells = self._game.clear_non_givens()
        self._total_steps += 1
        frame = self._current_snapshot(
            anim_hint={"type": "clear_board", "cells": hint_cells}
        )
        noun = "cell" if len(hint_cells) == 1 else "cells"
        return StepOutcome(
            feedback=(
                f"Cleared {len(hint_cells)} player-placed {noun} (givens preserved).\n"
                f"{render_yinyang_ascii(self._game)}\n"
                f"{self._budget_line(budget.remaining_calls)}"
            ),
            steps_delta=1,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=[frame],
            action_label="clear_board",
        )

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome(
                "Invalid tool arguments; expected JSON object.", budget
            )
        if name == "set_cells":
            return self._handle_set_cells(arguments, budget)
        if name == "clear_board":
            return self._handle_clear_board(arguments, budget)
        return self._error_outcome(
            f"Unknown tool {name!r}. Use 'set_cells' or 'clear_board'.", budget
        )

    def render_ascii(self) -> str:
        return render_yinyang_ascii(self._game)

    def render_rich(self) -> Any:
        return yinyang_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class YinYangPlugin:
    """Registered GamePlugin for Yin-Yang (game18) with unique-solution verification."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="yinyang",
            name="Yin-Yang",
            phase=5,
            category="logic",
            version="1.0.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> YinYangInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Yin-Yang tier: {puzzle.tier!r}")
        return YinYangInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Yin-Yang tier: {tier!r}")
        return generate_yinyang_puzzle(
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
            errors.append(f"Expected game_id 'yinyang', got {puzzle.game_id!r}.")
        if puzzle.tier not in YINYANG_TIER_SPECS:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if not isinstance(puzzle.payload, dict) or not isinstance(puzzle.witness, dict):
            errors.append("payload and witness must be dicts.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        raw_rows = puzzle.payload.get("rows")
        raw_cols = puzzle.payload.get("cols")
        raw_givens = puzzle.payload.get("givens")
        try:
            rows, cols, givens = validate_payload(raw_rows, raw_cols, raw_givens)
        except ValueError as exc:
            errors.append(f"Invalid payload: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        extra_keys = set(puzzle.payload.keys()) - {"rows", "cols", "givens"}
        if extra_keys:
            errors.append(f"Unexpected payload keys: {sorted(extra_keys)}.")

        spec = YINYANG_TIER_SPECS[puzzle.tier]
        if (rows, cols) != (spec.rows, spec.cols):
            errors.append(
                f"Tier {puzzle.tier!r} expects ({spec.rows}, {spec.cols}), "
                f"got ({rows}, {cols})."
            )

        solve_res = count_solutions(
            rows,
            cols,
            givens,
            limit=2,
            node_limit=FINAL_VERIFY_NODE_LIMIT,
            collect_solutions=True,
        )
        if not solve_res.completed:
            errors.append("Solver hit node_limit before completing uniqueness proof.")
            return VerifyResult(ok=False, errors=errors, unique=None)
        if solve_res.count != 1:
            errors.append(
                f"Puzzle is not uniquely solvable (found {solve_res.count} solution(s) with limit=2)."
            )
            return VerifyResult(ok=False, errors=errors, unique=False)
        if spec.require_zero_branches and solve_res.branches != 0:
            errors.append(
                f"Easy tier requires branches == 0, got {solve_res.branches}."
            )

        sol_rows = list(solve_res.solutions[0])
        given_count = sum(1 for row in givens for ch in row if ch != ".")
        expected_primary = compute_yinyang_primary(
            puzzle.tier, rows, cols, given_count, solve_res.prop_waves, solve_res.branches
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
        if witness_sol is not None and witness_sol != sol_rows:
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
            if not isinstance(tc, dict) or tc.get("name") not in (
                "set_cells",
                "clear_board",
            ):
                errors.append(
                    f"witness tool_calls[{idx}] must call 'set_cells' or 'clear_board'."
                )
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
                errors.append(
                    f"witness tool_calls[{idx}] rejected: {outcome.feedback}"
                )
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


PLUGIN = YinYangPlugin()


def get_plugin() -> YinYangPlugin:
    """Return the singleton YinYangPlugin instance."""
    return PLUGIN
