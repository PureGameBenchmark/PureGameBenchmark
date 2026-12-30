"""Flip (Lights Out) GamePlugin and GameInstance implementation."""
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
from puregamebench.games.flip.engine import (
    MAX_NULLITY,
    FlipGame,
    _is_int_not_bool,
    solve_gf2,
    validate_grid,
    validate_rule,
)
from puregamebench.games.flip.generator import (
    FLIP_TIER_SPECS,
    compute_flip_primary,
    generate_flip_puzzle,
)
from puregamebench.games.flip.render import (
    build_flip_snapshot,
    flip_to_rich,
    render_flip_ascii,
    render_flip_rule_description,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 40

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=30,
        max_steps=40,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=50,
        max_steps=80,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=90,
        max_steps=160,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("flip")

_SYSTEM_PROMPT = """\
You are playing {game_code} (a {rows}×{cols} GF(2) logic puzzle).
Goal: turn ALL tiles OFF (`0`) so that every cell on the board is `0` (`lit_count == 0`).

Rules & Legend:
- Coordinates are 0-indexed `[r, c]` with `[0, 0]` at top-left (`0 <= r <= {max_r}`, `0 <= c <= {max_c}`).
- Board legend: `1` = ON (lit), `0` = OFF (dark).
- Pressing a tile toggles (`0 <-> 1`) a specific set of tiles determined by the active rule shown in the initial puzzle specification.
- Order does not matter (toggling happens modulo 2); pressing the same tile twice cancels out.

Tool:
- `press(cells)`: press 1..{max_batch_size} unique `[r, c]` tiles in sequence.
  - Validation is atomic upfront: out-of-bounds, booleans, malformed `[r, c]`, or duplicate `[r, c]` within the same call are rejected with zero board changes.
  - To undo an earlier press, press that tile again in a subsequent call.
  - Execution stops immediately as soon as all tiles are OFF (`SOLVED`).

Limits: {max_steps} total steps, {max_tool_calls} tool calls, {timeout_minutes} minutes."""


def _build_tools_schema(max_batch: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "press",
            "description": (
                f"Press 1..{max_batch} unique [r, c] tiles in sequence. "
                "Each press toggles that tile and its defined rule neighborhood (0 <-> 1). "
                "Duplicate [r, c] within a single call are rejected atomically; "
                "to undo an earlier press, press that tile in a subsequent call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cells": {
                        "type": "array",
                        "description": (
                            "Non-empty list of unique [r, c] 0-indexed integer coordinates."
                        ),
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "integer"},
                        },
                    }
                },
                "required": ["cells"],
                "additionalProperties": False,
            },
        }
    ]


class FlipInstance:
    """Stateful per-attempt Flip (Lights Out) GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError(f"Flip puzzle {puzzle.id!r} missing payload dict.")
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        grid = puzzle.payload.get("grid")
        rule_type = puzzle.payload.get("rule_type")
        offsets = puzzle.payload.get("offsets")
        flip_map = puzzle.payload.get("flip_map")
        if rows is None or cols is None or grid is None or rule_type is None:
            raise ValueError(
                f"Flip puzzle {puzzle.id!r} missing rows/cols/grid/rule_type."
            )
        self._puzzle = puzzle
        self._limits = limits
        self._game = FlipGame(
            rows, cols, grid, rule_type, offsets=offsets, flip_map=flip_map
        )
        self._total_steps = 0
        self._tools_template = _build_tools_schema(limits.max_batch_size)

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
        total = self._game.rows * self._game.cols
        return (
            f"Lit (1): {self._game.lit_count()}/{total} · "
            f"Off (0): {self._game.off_count()}/{total} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"{_GAME_CODE} {self._game.rows}×{self._game.cols} — "
            "Goal: turn ALL tiles OFF (0).\n"
            f"{render_flip_rule_description(self._game)}\n\n"
            f"{render_flip_ascii(self._game)}\n"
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
        return build_flip_snapshot(
            self._game,
            total_steps=self._total_steps,
            anim_hint=anim_hint,
        )

    def _error_outcome(self, msg: str, budget: StepBudget) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{render_flip_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
        )

    def _validate_cells_upfront(
        self, cells_raw: Any, max_batch: int
    ) -> tuple[list[tuple[int, int]] | None, str | None]:
        if not isinstance(cells_raw, list):
            return None, "'cells' must be a non-empty list of [r, c] coordinates."
        if not cells_raw:
            return None, "'cells' must contain at least 1 [r, c] coordinate."
        if len(cells_raw) > max_batch:
            return (
                None,
                f"Too many cells ({len(cells_raw)}); max {max_batch} per call.",
            )

        validated: list[tuple[int, int]] = []
        seen_coords: set[tuple[int, int]] = set()

        for idx, item in enumerate(cells_raw):
            if not isinstance(item, list) or len(item) != 2:
                return None, f"cells[{idx}] must be a 2-element [r, c] list."
            r, c = item[0], item[1]
            coord_err = self._game.validate_cell_coords(r, c)
            if coord_err is not None:
                return None, f"cells[{idx}]: {coord_err}"
            coord = (int(r), int(c))
            if coord in seen_coords:
                return (
                    None,
                    f"cells[{idx}]: duplicate coordinate [{r}, {c}] in batch.",
                )
            seen_coords.add(coord)
            validated.append(coord)

        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome(
                "invalid tool arguments; expected JSON object.", budget
            )
        if name != "press":
            return self._error_outcome(
                f"Unknown tool {name!r}. Use 'press'.", budget
            )

        extra = set(arguments.keys()) - {"cells"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for press: {sorted(extra)}.", budget
            )

        max_batch = min(
            self._limits.max_batch_size, max(1, int(budget.max_batch_size))
        )
        validated, err = self._validate_cells_upfront(
            arguments.get("cells"), max_batch
        )
        if err is not None or validated is None:
            return self._error_outcome(err or "invalid cells", budget)
        if budget.remaining_steps <= 0:
            return self._error_outcome(
                "No steps remaining in step budget.", budget
            )

        before_grid = self._game.grid_copy()
        executed = 0
        pressed: list[list[int]] = []
        budget_stopped = False

        for r, c in validated:
            if executed >= budget.remaining_steps:
                budget_stopped = True
                break
            self._game.press_cell(r, c)
            executed += 1
            self._total_steps += 1
            pressed.append([r, c])
            if self._game.is_solved():
                break

        after_grid = self._game.grid_copy()
        flipped = [
            [r, c]
            for r in range(self._game.rows)
            for c in range(self._game.cols)
            if before_grid[r][c] != after_grid[r][c]
        ]

        frame = self._current_snapshot(
            anim_hint={
                "type": "press",
                "pressed": pressed,
                "flipped": flipped,
            }
        )
        action_label = f"press({executed} tile{'s' if executed != 1 else ''})"

        if self._game.is_solved():
            return StepOutcome(
                feedback=(
                    f"Solved! All tiles turned OFF (0) after {executed} press(es).\n"
                    f"{render_flip_ascii(self._game)}\n"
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
                f"Pressed {executed} tile(s){suffix}; {len(flipped)} tile(s) net-flipped.\n"
                f"{render_flip_ascii(self._game)}\n"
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
        return render_flip_ascii(self._game)

    def render_rich(self) -> Any:
        return flip_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


def _validate_tier_shape(
    tier: Tier, rows: int, cols: int, rule_type: str
) -> str | None:
    if tier == "easy":
        if (rows, cols) != (4, 4) or rule_type != "cross":
            return f"Tier 'easy' expects 4x4 'cross', got {rows}x{cols} {rule_type!r}."
        return None
    if tier == "medium":
        ok = ((rows, cols) == (5, 5) and rule_type == "cross") or (
            (rows, cols) == (4, 4) and rule_type == "neighborhood"
        )
        if not ok:
            return (
                "Tier 'medium' expects 5x5 'cross' or 4x4 'neighborhood', "
                f"got {rows}x{cols} {rule_type!r}."
            )
        return None
    if (rows, cols) not in ((5, 5), (6, 6)) or rule_type not in (
        "neighborhood",
        "per_cell",
    ):
        return (
            "Tier 'hard' expects 5x5 or 6x6 with 'neighborhood' or 'per_cell', "
            f"got {rows}x{cols} {rule_type!r}."
        )
    return None


class FlipPlugin:
    """Registered GamePlugin for Flip (Lights Out) with exact GF(2) min-press verification."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="flip",
            name="Flip",
            phase=4,
            category="GF(2) Linear Algebra & Toggle Puzzles",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> FlipInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Flip tier: {puzzle.tier!r}")
        return FlipInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Flip tier: {tier!r}")
        return generate_flip_puzzle(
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
            errors.append(f"Expected game_id 'flip', got {puzzle.game_id!r}.")
        if puzzle.tier not in FLIP_TIER_SPECS:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        if not isinstance(puzzle.payload, dict) or not isinstance(
            puzzle.witness, dict
        ):
            errors.append("payload and witness must be dicts.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        raw_grid = puzzle.payload.get("grid")
        raw_rule_type = puzzle.payload.get("rule_type")
        raw_offsets = puzzle.payload.get("offsets")
        raw_flip_map = puzzle.payload.get("flip_map")

        try:
            grid = validate_grid(rows, cols, raw_grid)
            rule_type, offsets, flip_map = validate_rule(
                rows, cols, raw_rule_type, offsets=raw_offsets, flip_map=raw_flip_map
            )
        except ValueError as exc:
            errors.append(f"Invalid payload: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        lit_count = sum(val for row in grid for val in row)
        if lit_count == 0:
            errors.append("Initial grid cannot already be all-OFF (0).")
            return VerifyResult(ok=False, errors=errors, unique=None)

        shape_err = _validate_tier_shape(puzzle.tier, int(rows), int(cols), rule_type)
        if shape_err is not None:
            errors.append(shape_err)

        tier_max_nullity = min(
            MAX_NULLITY, int(FLIP_TIER_SPECS[puzzle.tier]["max_nullity"])
        )
        solve_res = solve_gf2(
            int(rows),
            int(cols),
            grid,
            rule_type,
            offsets=offsets,
            flip_map=flip_map,
            max_nullity=tier_max_nullity,
        )
        if not solve_res.solvable:
            errors.append("Board has no GF(2) solution under active rule.")
            return VerifyResult(ok=False, errors=errors, unique=False)
        if solve_res.nullity_exceeded or solve_res.min_presses is None:
            errors.append(
                f"Rule nullity ({solve_res.nullity}) exceeds limit ({tier_max_nullity})."
            )
            return VerifyResult(ok=False, errors=errors, unique=None)

        expected_primary = compute_flip_primary(
            puzzle.tier,
            int(rows),
            int(cols),
            rule_type,
            solve_res.rank,
            solve_res.nullity,
            solve_res.min_presses,
            lit_count,
        )
        primary = (
            puzzle.difficulty_metrics.get("primary")
            if isinstance(puzzle.difficulty_metrics, dict)
            else None
        )
        if not _is_int_not_bool(primary) or primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

        witness_min = puzzle.witness.get("min_presses")
        if witness_min is not None and (
            not _is_int_not_bool(witness_min) or witness_min != solve_res.min_presses
        ):
            errors.append(
                f"witness['min_presses']={witness_min!r} != exact {solve_res.min_presses}."
            )

        witness_sol = puzzle.witness.get("solution")
        if witness_sol is not None:
            sol_game = FlipGame(
                int(rows), int(cols), grid, rule_type, offsets=offsets, flip_map=flip_map
            )
            if not isinstance(witness_sol, list) or len(witness_sol) != solve_res.min_presses:
                errors.append(
                    f"witness['solution'] must list {solve_res.min_presses} unique [r, c] cells."
                )
            else:
                seen_sol: set[tuple[int, int]] = set()
                sol_valid = True
                for item in witness_sol:
                    if not isinstance(item, list) or len(item) != 2:
                        sol_valid = False
                        break
                    r_s, c_s = item[0], item[1]
                    if sol_game.validate_cell_coords(r_s, c_s) is not None:
                        sol_valid = False
                        break
                    coord = (int(r_s), int(c_s))
                    if coord in seen_sol:
                        sol_valid = False
                        break
                    seen_sol.add(coord)
                    sol_game.press_cell(coord[0], coord[1])
                if not sol_valid or not sol_game.is_solved():
                    errors.append("witness['solution'] does not solve the puzzle.")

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
            if not isinstance(tc, dict) or tc.get("name") != "press":
                errors.append(f"witness tool_calls[{idx}] must call 'press'.")
                break
            args = (
                tc.get("arguments") if "arguments" in tc else tc.get("input")
            )
            if not isinstance(args, dict):
                errors.append(
                    f"witness tool_calls[{idx}] missing arguments/input dict."
                )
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
            errors.append(
                f"witness did not solve puzzle (terminal={terminal!r})."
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


PLUGIN = FlipPlugin()


def get_plugin() -> FlipPlugin:
    """Return the singleton FlipPlugin instance."""
    return PLUGIN
