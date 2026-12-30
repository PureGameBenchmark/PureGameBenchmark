"""Kakuro GamePlugin and GameInstance implementation (prompt code: game17)."""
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
from puregamebench.games.kakuro.engine import (
    KakuroGame,
    count_solutions,
    is_int_not_bool,
    validate_payload,
)
from puregamebench.games.kakuro.generator import (
    KAKURO_TIER_SPECS,
    VERIFY_NODE_LIMIT,
    compute_kakuro_primary,
    generate_kakuro_puzzle,
)
from puregamebench.games.kakuro.render import (
    build_kakuro_snapshot,
    kakuro_to_rich,
    render_kakuro_ascii,
)

_RULES_VERSION = "1.0"
_GAME_CODE = game_prompt_code("kakuro")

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

_TIER_PRIMARY_BOUNDS: dict[Tier, tuple[int, int]] = {
    "easy": (1000, 1999),
    "medium": (2000, 2999),
    "hard": (3000, 3999),
}

_SYSTEM_PROMPT = """\
You are playing {game_code} (a {rows}×{cols} digit-total grid puzzle).
Goal: fill every empty white cell (`.`) with a digit from 1 to 9 so that every horizontal (across) run and every vertical (down) run satisfies both conditions:
1. All digits inside the same run are strictly distinct (no repeated digit within a single run).
2. The digits in the run add up to the target total shown in its adjacent dark clue cell.

Board Layout & Notation:
- Coordinates are 0-indexed `(r, c)` with `(0, 0)` at top-left (`0 <= r <= {max_r}`, `0 <= c <= {max_c}`). Row 0 and column 0 contain only dark walls or clue cells.
- Each 5-character cell uses one of these formats:
  - `#####` : solid dark wall (cannot be edited).
  - `d\\a`   : dark clue cell (cannot be edited). The value `d` before `\\` is the downward total for the consecutive white cells directly below; the value `a` after `\\` is the rightward total for the consecutive white cells directly to the right. `--` indicates no clue in that direction (e.g. `16\\ 7`, `16\\--`, `--\\ 7`).
  - `  .  ` : empty fillable white cell.
  - `  5  ` : fillable white cell currently holding digit `5`.
- Every fillable white cell belongs to exactly one horizontal run and one vertical run. Every run has length 2 to 9.
- A digit may repeat elsewhere in the same row or column when separated by at least one dark wall or clue cell.
- Beneath the grid, every currently unsatisfied run is listed as `A(r,c)=T` (horizontal run to the right of clue `(r, c)`) or `D(r,c)=T` (vertical run below clue `(r, c)`), with any violations labeled (`duplicate`, `over sum`, `wrong sum`).

Tools:
- `set_cells(edits)`: apply 1..{max_batch_size} unique `{{r, c, value}}` edits on fillable white cells (`value` in `1..9` places a digit; `0` clears a cell to empty).
  - Validation is strictly atomic: any invalid type, out-of-bounds coordinate, dark wall or clue coordinate, duplicate `(r, c)` in the batch, empty batch, batch size above {max_batch_size}, or number of changed cells exceeding remaining steps rejects the entire call with zero state changes and `0` steps charged.
  - `steps_delta` equals the number of cells whose value actually changes (a valid call with zero changed cells is a no-op costing `0` steps).
  - Completing all white cells with every run satisfied solves the puzzle immediately.
- `clear_board()`: clear all fillable white cells back to empty (`0`). Costs `1` step if at least one cell was filled, or `0` steps if already empty. Does not consume a chance.

Limits: {max_steps} total steps, {max_tool_calls} tool calls, {timeout_minutes} minutes."""


def _build_tools_schema(rows: int, cols: int, max_batch: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "set_cells",
            "description": (
                f"Assign digits 1..9 or clear (0) on 1..{max_batch} unique fillable white "
                "(r, c) cells. Validation is atomic; only changed cells count toward steps."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "edits": {
                        "type": "array",
                        "description": (
                            "Non-empty list of unique {r, c, value} objects targeting white cells "
                            "(value 1..9 sets a digit, 0 clears)."
                        ),
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": {
                            "type": "object",
                            "properties": {
                                "r": {"type": "integer", "minimum": 0, "maximum": rows - 1},
                                "c": {"type": "integer", "minimum": 0, "maximum": cols - 1},
                                "value": {"type": "integer", "minimum": 0, "maximum": 9},
                            },
                            "required": ["r", "c", "value"],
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
                "Clear all fillable white cells back to empty (0). "
                "Costs 1 step if any cell changed (0 if already empty); does not consume a chance."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    ]


class KakuroInstance:
    """Stateful per-attempt GameInstance for Kakuro (exposed as game17)."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError(f"Puzzle {puzzle.id!r} missing payload dict.")
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        cells = puzzle.payload.get("cells")
        if rows is None or cols is None or cells is None:
            raise ValueError(f"Puzzle {puzzle.id!r} payload missing rows/cols/cells.")
        self._puzzle = puzzle
        self._limits = limits
        self._game = KakuroGame(rows, cols, cells)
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
        run_statuses, conflicts, _ = self._game.evaluate_runs_detailed()
        sat_runs = sum(1 for st in run_statuses if st["satisfied"])
        return (
            f"Filled: {self._game.filled_count()}/{self._game.total_white()} · "
            f"Runs satisfied: {sat_runs}/{len(run_statuses)} · "
            f"Conflicts: {len(conflicts)} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"{_GAME_CODE} {self._game.rows}×{self._game.cols} "
            f"(fillable cells: {self._game.total_white()}, runs: {len(self._game.runs)}).\n"
            f"{render_kakuro_ascii(self._game)}\n"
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
        return build_kakuro_snapshot(
            self._game,
            total_steps=self._total_steps,
            anim_hint=anim_hint,
        )

    def _error_outcome(self, msg: str, budget: StepBudget) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{render_kakuro_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
            chance_reset=False,
        )

    def _validate_edits_upfront(
        self, edits_raw: Any, max_batch: int
    ) -> tuple[list[tuple[int, int, int]] | None, str | None]:
        if not isinstance(edits_raw, list):
            return None, "'edits' must be a non-empty list of {r, c, value} objects."
        if not edits_raw:
            return None, "'edits' must contain at least 1 cell edit."
        if len(edits_raw) > max_batch:
            return None, f"Too many edits ({len(edits_raw)}); max {max_batch} per call."

        required_keys = {"r", "c", "value"}
        validated: list[tuple[int, int, int]] = []
        seen_coords: set[tuple[int, int]] = set()

        for idx, item in enumerate(edits_raw):
            if not isinstance(item, dict):
                return None, f"edits[{idx}] must be a {{r, c, value}} object."
            keys = set(item.keys())
            extra = keys - required_keys
            if extra:
                return None, f"edits[{idx}] has unexpected keys: {sorted(extra)}."
            missing = required_keys - keys
            if missing:
                return None, f"edits[{idx}] missing required keys: {sorted(missing)}."

            r, c, value = item["r"], item["c"], item["value"]
            if not is_int_not_bool(r) or not (0 <= r < self._game.rows):
                return (
                    None,
                    f"edits[{idx}].r={r!r} must be an integer in 0..{self._game.rows - 1}.",
                )
            if not is_int_not_bool(c) or not (0 <= c < self._game.cols):
                return (
                    None,
                    f"edits[{idx}].c={c!r} must be an integer in 0..{self._game.cols - 1}.",
                )
            if not is_int_not_bool(value) or not (0 <= value <= 9):
                return (
                    None,
                    f"edits[{idx}].value={value!r} must be an integer in 0..9.",
                )

            if not self._game.is_white(r, c):
                spec = self._game.get_cell_spec(r, c)
                kind = "clue cell" if spec else "dark wall"
                return None, f"edits[{idx}] targets non-editable {kind} at ({r}, {c})."

            coord = (r, c)
            if coord in seen_coords:
                return None, f"edits[{idx}] has duplicate coordinate ({r}, {c}) in batch."
            seen_coords.add(coord)
            validated.append((r, c, value))

        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome(
                "Invalid tool arguments; expected a JSON object.", budget
            )

        if name == "set_cells":
            extra = set(arguments.keys()) - {"edits"}
            if extra:
                return self._error_outcome(
                    f"Unexpected arguments for set_cells: {sorted(extra)}.", budget
                )
            if "edits" not in arguments:
                return self._error_outcome("Missing required argument 'edits'.", budget)

            max_batch = min(self._limits.max_batch_size, max(0, int(budget.max_batch_size)))
            validated, err = self._validate_edits_upfront(arguments["edits"], max_batch)
            if err is not None or validated is None:
                return self._error_outcome(err or "Invalid edits.", budget)

            changed: list[tuple[int, int, int, int]] = []
            for r, c, value in validated:
                prev = self._game.get_value(r, c)
                if prev != value:
                    changed.append((r, c, value, prev))

            if len(changed) > budget.remaining_steps:
                return self._error_outcome(
                    f"Batch requires {len(changed)} step(s), exceeding remaining step budget "
                    f"({budget.remaining_steps}). No cells were modified.",
                    budget,
                )

            if not changed:
                return StepOutcome(
                    feedback=(
                        "No changes applied (all targeted cells already held those values).\n"
                        f"{render_kakuro_ascii(self._game)}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=0,
                    valid=True,
                    chance_reset=False,
                    terminal=None,
                    frames=[],
                    action_label="set_cells(no-op)",
                )

            hint_cells: list[dict[str, int]] = []
            for r, c, value, prev in changed:
                self._game.set_value(r, c, value)
                hint_cells.append({"r": r, "c": c, "value": value, "prev": prev})
            delta = len(changed)
            self._total_steps += delta

            solved = self._game.is_solved()
            frame = self._current_snapshot(
                anim_hint={
                    "type": "solved" if solved else "set_cells",
                    "cells": hint_cells,
                }
            )
            action_label = f"set_cells({delta} cell{'s' if delta != 1 else ''})"

            if solved:
                return StepOutcome(
                    feedback=(
                        f"Solved! All {len(self._game.runs)} runs satisfied after {delta} "
                        f"update(s) in {_GAME_CODE}.\n"
                        f"{render_kakuro_ascii(self._game)}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=delta,
                    valid=True,
                    chance_reset=False,
                    terminal=TerminalReason.SOLVED,
                    frames=[frame],
                    action_label=action_label,
                )

            unchanged_note = (
                f" ({len(validated) - delta} unchanged)"
                if len(validated) > delta
                else ""
            )
            return StepOutcome(
                feedback=(
                    f"Updated {delta} cell(s){unchanged_note}.\n"
                    f"{render_kakuro_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=delta,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[frame],
                action_label=action_label,
            )

        if name == "clear_board":
            if arguments:
                return self._error_outcome(
                    f"Unexpected arguments for clear_board: {sorted(arguments.keys())}.",
                    budget,
                )
            if self._game.filled_count() == 0:
                return StepOutcome(
                    feedback=(
                        "Board is already empty (no changes).\n"
                        f"{render_kakuro_ascii(self._game)}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=0,
                    valid=True,
                    chance_reset=False,
                    terminal=None,
                    frames=[],
                    action_label="clear_board(no-op)",
                )
            if budget.remaining_steps < 1:
                return self._error_outcome(
                    "Insufficient step budget to clear the board (requires 1 step). "
                    "No cells were modified.",
                    budget,
                )
            cleared = self._game.clear_all()
            self._total_steps += 1
            frame = self._current_snapshot(
                anim_hint={"type": "clear_board", "cells": cleared}
            )
            return StepOutcome(
                feedback=(
                    f"Cleared {len(cleared)} filled cell(s).\n"
                    f"{render_kakuro_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=1,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[frame],
                action_label=f"clear_board({len(cleared)} cell{'s' if len(cleared) != 1 else ''})",
            )

        return self._error_outcome(
            f"Unknown tool {name!r}. Use 'set_cells' or 'clear_board'.", budget
        )

    def render_ascii(self) -> str:
        return render_kakuro_ascii(self._game)

    def render_rich(self) -> Any:
        return kakuro_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class KakuroPlugin:
    """Registered GamePlugin for Kakuro with exact unique-solution verification."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="kakuro",
            name="Kakuro",
            phase=5,
            category="logic",
            version="1.0.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> KakuroInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Kakuro tier: {puzzle.tier!r}")
        return KakuroInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Kakuro tier: {tier!r}")
        return generate_kakuro_puzzle(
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
            errors.append(f"Expected game_id 'kakuro', got {puzzle.game_id!r}.")
        if puzzle.tier not in KAKURO_TIER_SPECS:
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

        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        raw_cells = puzzle.payload.get("cells")

        try:
            canonical_cells, runs, white_cells = validate_payload(rows, cols, raw_cells)
        except ValueError as exc:
            errors.append(f"Invalid payload: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        spec = KAKURO_TIER_SPECS[puzzle.tier]
        if (rows, cols) not in spec.dims:
            errors.append(
                f"Tier {puzzle.tier!r} expects dims in {spec.dims}, got ({rows!r}, {cols!r})."
            )
        max_len = max(run.length for run in runs)
        if max_len > spec.max_run_len:
            errors.append(
                f"Tier {puzzle.tier!r} max run length is {spec.max_run_len}, got {max_len}."
            )

        solve_res = count_solutions(
            rows, cols, canonical_cells, limit=2, node_limit=VERIFY_NODE_LIMIT
        )
        if not solve_res.completed:
            errors.append("Solver did not complete uniqueness check within node limit.")
            return VerifyResult(ok=False, errors=errors, unique=None)
        if solve_res.count != 1:
            errors.append(
                f"Puzzle does not have a unique solution "
                f"(found {solve_res.count} solution(s) with limit=2)."
            )
            return VerifyResult(ok=False, errors=errors, unique=False)

        if spec.require_zero_branches and solve_res.branches != 0:
            errors.append(
                f"Tier {puzzle.tier!r} requires branches == 0, got {solve_res.branches}."
            )

        expected_primary = compute_kakuro_primary(
            puzzle.tier, rows, cols, len(runs), len(white_cells), solve_res
        )
        primary = (
            puzzle.difficulty_metrics.get("primary")
            if isinstance(puzzle.difficulty_metrics, dict)
            else None
        )
        lo, hi = _TIER_PRIMARY_BOUNDS[puzzle.tier]
        if not is_int_not_bool(primary) or not (lo <= primary <= hi):
            errors.append(
                f"difficulty_metrics['primary']={primary!r} outside tier band {lo}..{hi}."
            )
        elif primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

        sol_grid = [list(row) for row in solve_res.solutions[0]]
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
            if not isinstance(tc, dict) or tc.get("name") not in ("set_cells", "clear_board"):
                errors.append(f"witness tool_calls[{idx}] has invalid tool name.")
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


PLUGIN = KakuroPlugin()


def get_plugin() -> KakuroPlugin:
    """Return the singleton KakuroPlugin instance."""
    return PLUGIN
