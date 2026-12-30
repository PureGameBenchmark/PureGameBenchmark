"""Dominosa GamePlugin and GameInstance implementation."""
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
from puregamebench.games.dominosa.engine import (
    DominosaGame,
    _is_int_not_bool,
    solve_dominosa_dlx,
    validate_dominosa_grid,
)
from puregamebench.games.dominosa.generator import (
    DOMINOSA_TIER_SPECS,
    compute_dominosa_primary,
    generate_dominosa_puzzle,
)
from puregamebench.games.dominosa.render import (
    build_dominosa_snapshot,
    dominosa_to_rich,
    render_dominosa_ascii,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 30

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=40,
        max_steps=60,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=60,
        max_steps=100,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=100,
        max_steps=180,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("dominosa")

_SYSTEM_PROMPT = """\
You are playing {game_code} on a {rows}×{cols} 0-indexed pip grid (pip values 0..{max_pip}).
Goal: partition all {cell_count} cells into {total_dominoes} orthogonally adjacent dominoes so that every unordered value pair {{(a, b) | 0 <= a <= b <= {max_pip}}} is used EXACTLY ONCE.

Important Rules & Canonicalization:
- Top-left is `(0, 0)`, `r` in `0..{max_r}`, `c` in `0..{max_c}`.
- Each domino must cover two orthogonally adjacent cells (`abs(r1 - r2) + abs(c1 - c2) == 1`).
- Domino value pairs are UNORDERED: `(a, b)` and `(b, a)` represent the SAME domino pair (e.g. `(1, 2)` and `(2, 1)` are identical!).
- Overlapping already-covered cells, non-adjacent pairs, or out-of-bounds coordinates are rejected immediately.
- Placing a duplicate value pair IS allowed as a working draft (marked with `!` and listed in `Duplicate pairs`), but the puzzle is NOT solved while any pair is duplicated — remove misplaced dominoes with `remove_domino` to fix conflicts.

Tools:
- `place_domino(pairs)`: place 1..{max_batch_size} dominoes `{{r1, c1, r2, c2}}`. Within a batch, execution stops at the first cell-overlap error or immediately upon solving (`SOLVED`).
- `remove_domino(pairs)`: remove 1..{max_batch_size} currently placed dominoes matching `{{r1, c1, r2, c2}}` (endpoint order does not matter).

Limits: {max_steps} total steps, {max_tool_calls} tool calls, {timeout_minutes} minutes."""


def _build_tools_schema(rows: int, cols: int, max_batch: int) -> list[dict[str, Any]]:
    max_r = rows - 1
    max_c = cols - 1
    pair_item = {
        "type": "object",
        "properties": {
            "r1": {"type": "integer", "minimum": 0, "maximum": max_r},
            "c1": {"type": "integer", "minimum": 0, "maximum": max_c},
            "r2": {"type": "integer", "minimum": 0, "maximum": max_r},
            "c2": {"type": "integer", "minimum": 0, "maximum": max_c},
        },
        "required": ["r1", "c1", "r2", "c2"],
        "additionalProperties": False,
    }
    return [
        {
            "name": "place_domino",
            "description": (
                f"Place 1..{max_batch} orthogonally adjacent dominoes {{r1, c1, r2, c2}} on uncovered cells. "
                "Duplicate value pairs are allowed as a draft with warnings; cell overlaps stop the batch."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pairs": {
                        "type": "array",
                        "description": "Non-empty list of {r1, c1, r2, c2} cell pairs to cover.",
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": pair_item,
                    }
                },
                "required": ["pairs"],
                "additionalProperties": False,
            },
        },
        {
            "name": "remove_domino",
            "description": (
                f"Remove 1..{max_batch} currently placed dominoes matching {{r1, c1, r2, c2}}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pairs": {
                        "type": "array",
                        "description": "Non-empty list of currently placed {r1, c1, r2, c2} dominoes to remove.",
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": copy.deepcopy(pair_item),
                    }
                },
                "required": ["pairs"],
                "additionalProperties": False,
            },
        },
    ]


class DominosaInstance:
    """Stateful per-attempt Dominosa GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError(f"Dominosa puzzle {puzzle.id!r} missing payload dict.")
        max_pip = puzzle.payload.get("max_pip")
        grid = puzzle.payload.get("grid")
        if max_pip is None or grid is None:
            raise ValueError(
                f"Dominosa puzzle {puzzle.id!r} missing max_pip/grid in payload."
            )
        self._puzzle = puzzle
        self._limits = limits
        self._game = DominosaGame(max_pip, grid)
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
            max_pip=self._game.max_pip,
            cell_count=self._game.rows * self._game.cols,
            total_dominoes=self._game.total_dominoes,
            max_r=self._game.rows - 1,
            max_c=self._game.cols - 1,
            max_batch_size=self._limits.max_batch_size,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        rem = self._game.remaining_pairs()
        dups = self._game.duplicate_pairs()
        rem_str = ", ".join(f"({a},{b})" for a, b in rem) if rem else "none"
        dup_str = (
            f" · Warning duplicate pairs: {', '.join(f'({a},{b})' for a, b in dups)}"
            if dups
            else ""
        )
        return (
            f"Placed: {self._game.placed_count()}/{self._game.total_dominoes} · "
            f"Remaining pairs ({len(rem)}): {rem_str}{dup_str} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"{_GAME_CODE} {self._game.rows}×{self._game.cols} (pips 0..{self._game.max_pip}, "
            f"{self._game.total_dominoes} unique unordered dominoes).\n"
            f"{render_dominosa_ascii(self._game)}\n"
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
        return build_dominosa_snapshot(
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
                f"{render_dominosa_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=steps_delta,
            valid=False,
            frames=frames or [],
            action_label=action_label,
        )

    def _validate_pairs_upfront(
        self,
        pairs_raw: Any,
        max_batch: int,
        *,
        require_placed: bool = False,
    ) -> tuple[list[tuple[tuple[int, int], tuple[int, int]]] | None, str | None]:
        if not isinstance(pairs_raw, list):
            return None, "'pairs' must be a non-empty list of {r1, c1, r2, c2} objects."
        if not pairs_raw:
            return None, "'pairs' must contain at least 1 domino pair."
        if len(pairs_raw) > max_batch:
            return None, f"Too many pairs ({len(pairs_raw)}); max {max_batch} per call."

        required_keys = {"r1", "c1", "r2", "c2"}
        validated: list[tuple[tuple[int, int], tuple[int, int]]] = []
        seen_remove: set[tuple[tuple[int, int], tuple[int, int]]] = set()

        for idx, item in enumerate(pairs_raw):
            if not isinstance(item, dict):
                return None, f"pairs[{idx}] must be a {{r1, c1, r2, c2}} object."
            extra = set(item.keys()) - required_keys
            if extra:
                return None, f"pairs[{idx}] has unexpected keys: {sorted(extra)}."
            missing = required_keys - set(item.keys())
            if missing:
                return None, f"pairs[{idx}] missing required keys: {sorted(missing)}."

            coords, err = self._game.validate_pair_coords(
                item["r1"], item["c1"], item["r2"], item["c2"]
            )
            if err is not None or coords is None:
                return None, f"pairs[{idx}]: {err}"

            if require_placed:
                if not self._game.is_placed(coords[0], coords[1]):
                    return (
                        None,
                        f"pairs[{idx}]: no domino is currently placed at "
                        f"({coords[0][0]},{coords[0][1]})-({coords[1][0]},{coords[1][1]}).",
                    )
                if coords in seen_remove:
                    return (
                        None,
                        f"pairs[{idx}]: duplicate domino "
                        f"({coords[0][0]},{coords[0][1]})-({coords[1][0]},{coords[1][1]}) in remove_domino.",
                    )
                seen_remove.add(coords)

            validated.append(coords)

        return validated, None

    def _apply_place_domino(
        self,
        validated: list[tuple[tuple[int, int], tuple[int, int]]],
        budget: StepBudget,
    ) -> StepOutcome:
        executed = 0
        frames: list[dict[str, Any]] = []
        summaries: list[str] = []
        budget_stopped = False

        for idx, (p1, p2) in enumerate(validated):
            if executed >= budget.remaining_steps:
                budget_stopped = True
                break

            overlap_err = self._game.validate_place(p1, p2)
            if overlap_err is not None:
                prefix = (
                    f"Executed first {executed} placement(s), stopped at "
                    if executed > 0
                    else ""
                )
                return self._error_outcome(
                    f"{prefix}pairs[{idx}] ({p1[0]},{p1[1]})-({p2[0]},{p2[1]}): {overlap_err}",
                    budget,
                    steps_delta=executed,
                    frames=frames,
                    action_label=f"place_domino({executed} ok, overlap at {idx})",
                )

            val_pair, is_dup = self._game.place_domino(p1[0], p1[1], p2[0], p2[1])
            executed += 1
            self._total_steps += 1
            dup_tag = " [DUP]" if is_dup else ""
            summaries.append(
                f"({p1[0]},{p1[1]})-({p2[0]},{p2[1]})=[{val_pair[0]},{val_pair[1]}]{dup_tag}"
            )
            frames.append(
                self._current_snapshot(
                    anim_hint={
                        "type": "place_domino",
                        "r1": p1[0],
                        "c1": p1[1],
                        "r2": p2[0],
                        "c2": p2[1],
                        "pair": [val_pair[0], val_pair[1]],
                        "duplicate": is_dup,
                    }
                )
            )
            if self._game.is_solved():
                break

        action_label = f"place_domino({executed} pair{'s' if executed != 1 else ''})"
        if self._game.is_solved():
            return StepOutcome(
                feedback=(
                    f"Solved! Covered all {self._game.rows * self._game.cols} cells with all "
                    f"{self._game.total_dominoes} unique domino pairs.\n"
                    f"{render_dominosa_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=frames,
                action_label=action_label,
            )

        suffix = (
            f" (step budget reached; applied first {executed} of {len(validated)})"
            if budget_stopped
            else ""
        )
        return StepOutcome(
            feedback=(
                f"Placed {executed} domino(es){suffix}: {', '.join(summaries[:8])}"
                + ("..." if len(summaries) > 8 else "")
                + ".\n"
                + f"{render_dominosa_ascii(self._game)}\n"
                + self._status_line(budget.remaining_calls)
            ),
            steps_delta=executed,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=action_label,
        )

    def _apply_remove_domino(
        self,
        validated: list[tuple[tuple[int, int], tuple[int, int]]],
        budget: StepBudget,
    ) -> StepOutcome:
        executed = 0
        frames: list[dict[str, Any]] = []
        summaries: list[str] = []
        budget_stopped = False

        for p1, p2 in validated:
            if executed >= budget.remaining_steps:
                budget_stopped = True
                break

            val_pair = self._game.remove_domino(p1[0], p1[1], p2[0], p2[1])
            executed += 1
            self._total_steps += 1
            summaries.append(
                f"({p1[0]},{p1[1]})-({p2[0]},{p2[1]})=[{val_pair[0]},{val_pair[1]}]"
            )
            frames.append(
                self._current_snapshot(
                    anim_hint={
                        "type": "remove_domino",
                        "r1": p1[0],
                        "c1": p1[1],
                        "r2": p2[0],
                        "c2": p2[1],
                        "pair": [val_pair[0], val_pair[1]],
                    }
                )
            )

        action_label = f"remove_domino({executed} pair{'s' if executed != 1 else ''})"
        suffix = (
            f" (step budget reached; removed first {executed} of {len(validated)})"
            if budget_stopped
            else ""
        )
        return StepOutcome(
            feedback=(
                f"Removed {executed} domino(es){suffix}: {', '.join(summaries[:8])}"
                + ("..." if len(summaries) > 8 else "")
                + ".\n"
                + f"{render_dominosa_ascii(self._game)}\n"
                + self._status_line(budget.remaining_calls)
            ),
            steps_delta=executed,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=action_label,
        )

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("invalid tool arguments; expected JSON object.", budget)
        if name not in ("place_domino", "remove_domino"):
            return self._error_outcome(
                f"Unknown tool {name!r}. Use 'place_domino' or 'remove_domino'.",
                budget,
            )

        extra = set(arguments.keys()) - {"pairs"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for {name}: {sorted(extra)}.", budget
            )

        max_batch = min(self._limits.max_batch_size, max(1, int(budget.max_batch_size)))
        validated, err = self._validate_pairs_upfront(
            arguments.get("pairs"),
            max_batch,
            require_placed=(name == "remove_domino"),
        )
        if err is not None or validated is None:
            return self._error_outcome(err or "invalid pairs", budget)
        if budget.remaining_steps <= 0:
            return self._error_outcome("No steps remaining in step budget.", budget)

        if name == "place_domino":
            return self._apply_place_domino(validated, budget)
        return self._apply_remove_domino(validated, budget)

    def render_ascii(self) -> str:
        return render_dominosa_ascii(self._game)

    def render_rich(self) -> Any:
        return dominosa_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class DominosaPlugin:
    """Registered GamePlugin for Dominosa with strict DLX unique-solution verification."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="dominosa",
            name="Dominosa",
            phase=3,
            category="Discrete Geometry & Exact Cover",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> DominosaInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Dominosa tier: {puzzle.tier!r}")
        return DominosaInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Dominosa tier: {tier!r}")
        return generate_dominosa_puzzle(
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
            errors.append(f"Expected game_id 'dominosa', got {puzzle.game_id!r}.")
        if puzzle.tier not in DOMINOSA_TIER_SPECS:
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

        exp_pip, exp_rows, exp_cols = DOMINOSA_TIER_SPECS[puzzle.tier]
        max_pip = puzzle.payload.get("max_pip")
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        raw_grid = puzzle.payload.get("grid")
        if (
            not _is_int_not_bool(max_pip)
            or not _is_int_not_bool(rows)
            or not _is_int_not_bool(cols)
            or (max_pip, rows, cols) != (exp_pip, exp_rows, exp_cols)
        ):
            errors.append(
                f"Tier {puzzle.tier!r} expects (max_pip={exp_pip}, rows={exp_rows}, cols={exp_cols}), "
                f"got ({max_pip!r}, {rows!r}, {cols!r})."
            )
            return VerifyResult(ok=False, errors=errors, unique=None)

        try:
            grid = validate_dominosa_grid(exp_pip, raw_grid)
        except ValueError as exc:
            errors.append(f"Invalid payload['grid']: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        sols = solve_dominosa_dlx(exp_pip, grid, limit=2)
        if len(sols) != 1:
            errors.append(
                f"Puzzle does not have a unique solution (found {len(sols)} solution(s) with limit=2)."
            )
            return VerifyResult(ok=False, errors=errors, unique=False)

        sol = sols[0]
        expected_primary = compute_dominosa_primary(puzzle.tier, exp_pip, grid)
        primary = (
            puzzle.difficulty_metrics.get("primary")
            if isinstance(puzzle.difficulty_metrics, dict)
            else None
        )
        if primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

        witness_dominoes = puzzle.witness.get("dominoes")
        if witness_dominoes is not None:
            expected_list = [[p1[0], p1[1], p2[0], p2[1]] for p1, p2 in sol]
            if witness_dominoes != expected_list:
                errors.append("witness['dominoes'] does not match the unique solution.")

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
                "place_domino",
                "remove_domino",
            ):
                errors.append(
                    f"witness tool_calls[{idx}] must call 'place_domino' or 'remove_domino'."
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


PLUGIN = DominosaPlugin()


def get_plugin() -> DominosaPlugin:
    """Return the singleton DominosaPlugin instance."""
    return PLUGIN
