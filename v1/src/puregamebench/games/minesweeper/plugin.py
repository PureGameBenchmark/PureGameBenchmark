"""Minesweeper GamePlugin and GameInstance implementation."""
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
from puregamebench.games.minesweeper.engine import (
    MinesweeperGame,
    compute_board_fingerprint,
    validate_mines_and_start,
)
from puregamebench.games.minesweeper.generator import (
    MINESWEEPER_TIER_SPECS,
    compute_minesweeper_primary,
    generate_minesweeper_puzzle,
    solve_minesweeper_logic,
)
from puregamebench.games.minesweeper.render import (
    build_minesweeper_snapshot,
    minesweeper_to_rich,
    render_minesweeper_ascii,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 64

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=60,
        max_steps=120,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=90,
        max_steps=260,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=120,
        max_steps=450,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("minesweeper")

_SYSTEM_PROMPT = """\
You are playing deterministic no-guess {game_code} on a {rows}×{cols} grid with {mine_count} hidden mines.
Goal: safely reveal all {safe_total} non-mine cells without triggering any mine. This board is guaranteed solvable purely by logic from the starting opening without guessing.

Coordinates & Board Legend:
- Coordinates are 0-indexed `[r, c]` with `[0, 0]` at the top-left (`r` in 0..{max_r}, `c` in 0..{max_c}).
- `#`: unrevealed hidden cell
- `F`: flagged cell (protected from accidental reveal)
- `.`: revealed safe cell with 0 adjacent mines
- `1`–`8`: revealed safe cell showing the exact count of mines among its 8 neighbors

Tools:
- `reveal(cells)`: reveal one or more unrevealed, unflagged `[r, c]` cells (up to {max_batch_size} per call). Revealing a `0` cell automatically cascades across connected `0` cells.
- `flag(cells)`: place flags on unrevealed `[r, c]` cells to mark deduced mines and prevent accidental clicks.
- `unflag(cells)`: remove flags from currently flagged `[r, c]` cells.

Limits & Failure Rules:
- Each executed cell reveal/flag/unflag counts as 1 step (auto-cascaded cells cost 0 extra steps). Budget: {max_steps} steps, {max_tool_calls} tool calls, {timeout_minutes} minutes.
- Invalid batches (wrong types, out-of-range coordinates, duplicates, revealing flagged or already-revealed cells) fail validation with 0 changes and 0 steps consumed.
- Revealing a mine terminates the game immediately with failure (any trailing cells in the batch are not executed).
- Revealing the final safe cell wins immediately (flagging all mines is optional)."""


def _build_tools_schema(max_r: int, max_c: int, max_batch: int) -> list[dict[str, Any]]:
    max_coord = max(max_r, max_c)
    coord_array = {
        "type": "array",
        "description": (
            f"Non-empty list of [r, c] coordinates (0 <= r <= {max_r}, 0 <= c <= {max_c})."
        ),
        "minItems": 1,
        "maxItems": max_batch,
        "items": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": max_coord},
            "minItems": 2,
            "maxItems": 2,
        },
    }
    return [
        {
            "name": "reveal",
            "description": (
                f"Safely reveal one or more unrevealed, unflagged [r, c] cells (up to {max_batch} per call). "
                "Stepping on a mine ends the attempt immediately."
            ),
            "parameters": {
                "type": "object",
                "properties": {"cells": copy.deepcopy(coord_array)},
                "required": ["cells"],
                "additionalProperties": False,
            },
        },
        {
            "name": "flag",
            "description": (
                f"Flag one or more unrevealed [r, c] cells as suspected mines (up to {max_batch} per call)."
            ),
            "parameters": {
                "type": "object",
                "properties": {"cells": copy.deepcopy(coord_array)},
                "required": ["cells"],
                "additionalProperties": False,
            },
        },
        {
            "name": "unflag",
            "description": (
                f"Remove flags from one or more currently flagged [r, c] cells (up to {max_batch} per call)."
            ),
            "parameters": {
                "type": "object",
                "properties": {"cells": copy.deepcopy(coord_array)},
                "required": ["cells"],
                "additionalProperties": False,
            },
        },
    ]


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class MinesweeperInstance:
    """Stateful per-attempt Minesweeper GameInstance with strict hidden-state isolation."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict) or not isinstance(puzzle.witness, dict):
            raise ValueError(f"Minesweeper puzzle {puzzle.id!r} missing payload/witness dict.")
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        start = puzzle.payload.get("start")
        mines = puzzle.witness.get("mines")
        if rows is None or cols is None or start is None or mines is None:
            raise ValueError(
                f"Minesweeper puzzle {puzzle.id!r} missing rows/cols/start or witness['mines']."
            )
        self._puzzle = puzzle
        self._limits = limits
        self._game = MinesweeperGame(rows, cols, mines, start)
        self._total_steps = 0
        self._tools_template = _build_tools_schema(
            self._game.rows - 1, self._game.cols - 1, limits.max_batch_size
        )

    def system_prompt(self) -> str:
        timeout_minutes = max(1, round(self._limits.max_duration_sec / 60))
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
            rows=self._game.rows,
            cols=self._game.cols,
            mine_count=self._game.mine_count,
            safe_total=self._game.safe_total,
            max_r=self._game.rows - 1,
            max_c=self._game.cols - 1,
            max_batch_size=self._limits.max_batch_size,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        return (
            f"Revealed: {self._game.revealed_count}/{self._game.safe_total} safe · "
            f"Flags: {self._game.flags_count}/{self._game.mine_count} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        sr, sc = self._game.start
        return (
            f"{_GAME_CODE} {self._game.rows}×{self._game.cols} ({self._game.mine_count} mines). "
            f"Safe zero-clue start [{sr}, {sc}] is already opened:\n"
            f"{render_minesweeper_ascii(self._game, reveal_secret=False)}\n"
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
        reveal_secret: bool = False,
        anim_hint: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return build_minesweeper_snapshot(
            self._game,
            total_steps=self._total_steps,
            reveal_secret=reveal_secret,
            anim_hint=anim_hint,
        )

    def _error_outcome(self, msg: str, budget: StepBudget) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{render_minesweeper_ascii(self._game, reveal_secret=False)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
        )

    def _validate_cells_batch(
        self, cells_raw: Any, max_batch: int, *, mode: str
    ) -> tuple[list[tuple[int, int]] | None, str | None]:
        if not isinstance(cells_raw, list):
            return None, "'cells' must be a non-empty list of [r, c] coordinates."
        if not cells_raw:
            return None, "'cells' must contain at least 1 [r, c] coordinate."
        if len(cells_raw) > max_batch:
            return None, f"Too many cells ({len(cells_raw)}); max {max_batch} per call."

        rows, cols = self._game.rows, self._game.cols
        validated: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for idx, item in enumerate(cells_raw):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return None, f"cells[{idx}] must be a 2-element [r, c] coordinate."
            r, c = item[0], item[1]
            if not _is_int_not_bool(r) or not (0 <= r < rows):
                return None, f"cells[{idx}][0]={r!r} must be an integer in 0..{rows - 1}."
            if not _is_int_not_bool(c) or not (0 <= c < cols):
                return None, f"cells[{idx}][1]={c!r} must be an integer in 0..{cols - 1}."
            coord = (r, c)
            if coord in seen:
                return None, f"Duplicate coordinate ({r}, {c}) in 'cells' batch."
            seen.add(coord)

            if mode == "reveal":
                if self._game.is_flagged(r, c):
                    return (
                        None,
                        f"Cell ({r}, {c}) is flagged; unflag it first before revealing.",
                    )
                if self._game.is_revealed(r, c):
                    return None, f"Cell ({r}, {c}) is already revealed."
            elif mode == "flag":
                if self._game.is_revealed(r, c):
                    return None, f"Cell ({r}, {c}) is already revealed and cannot be flagged."
                if self._game.is_flagged(r, c):
                    return None, f"Cell ({r}, {c}) is already flagged."
            elif mode == "unflag":
                if not self._game.is_flagged(r, c):
                    return None, f"Cell ({r}, {c}) is not flagged."
            validated.append(coord)

        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_terminal():
            return self._error_outcome("Game has already ended.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("invalid tool arguments; expected JSON object.", budget)
        if name not in ("reveal", "flag", "unflag"):
            return self._error_outcome(
                f"Unknown tool {name!r}. Use 'reveal', 'flag', or 'unflag'.", budget
            )

        extra = set(arguments.keys()) - {"cells"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for {name}: {sorted(extra)}.", budget
            )

        max_batch = min(self._limits.max_batch_size, max(1, int(budget.max_batch_size)))
        validated, err = self._validate_cells_batch(
            arguments.get("cells"), max_batch, mode=name
        )
        if err is not None or validated is None:
            return self._error_outcome(err or "invalid cells", budget)
        if budget.remaining_steps <= 0:
            return self._error_outcome("no steps remaining in step budget.", budget)

        if name == "reveal":
            executed = 0
            opened_all: list[dict[str, int]] = []
            hit_coord: list[int] | None = None
            budget_stopped = False

            for r, c in validated:
                if self._game.is_revealed(r, c):
                    # Opened mid-batch by an earlier 0-clue cascade; safe no-op.
                    continue
                if executed >= budget.remaining_steps:
                    budget_stopped = True
                    break
                hit, newly_opened = self._game.reveal_cell(r, c)
                executed += 1
                self._total_steps += 1
                if hit:
                    hit_coord = [r, c]
                    break
                opened_all.extend(newly_opened)
                if self._game.is_solved():
                    break

            if hit_coord is not None:
                frame = self._current_snapshot(
                    reveal_secret=False,
                    anim_hint={
                        "type": "explode",
                        "hit_mine": hit_coord,
                        "revealed": opened_all,
                    },
                )
                return StepOutcome(
                    feedback=(
                        f"BOOM! Hit a mine at ({hit_coord[0]}, {hit_coord[1]}) — attempt failed.\n"
                        f"{render_minesweeper_ascii(self._game, reveal_secret=False)}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=executed,
                    valid=True,
                    chance_reset=False,
                    terminal=TerminalReason.FAILED_FINAL_ATTEMPT,
                    frames=[frame],
                    action_label=f"reveal({executed} -> BOOM at ({hit_coord[0]}, {hit_coord[1]}))",
                    extra_metrics={"hit_mine": hit_coord},
                )

            frame = self._current_snapshot(
                reveal_secret=False,
                anim_hint={"type": "reveal", "cells": opened_all},
            )
            if self._game.is_solved():
                return StepOutcome(
                    feedback=(
                        f"Solved! Revealed {len(opened_all)} cell(s) and cleared all safe squares.\n"
                        f"{render_minesweeper_ascii(self._game, reveal_secret=False)}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=executed,
                    valid=True,
                    chance_reset=False,
                    terminal=TerminalReason.SOLVED,
                    frames=[frame],
                    action_label=f"reveal({executed} -> solved)",
                )

            suffix = (
                f" (step budget reached; executed {executed} of {len(validated)} requested)"
                if budget_stopped
                else ""
            )
            return StepOutcome(
                feedback=(
                    f"Revealed {len(opened_all)} cell(s) in {executed} step(s){suffix}.\n"
                    f"{render_minesweeper_ascii(self._game, reveal_secret=False)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[frame],
                action_label=f"reveal({executed} cell{'s' if executed != 1 else ''})",
            )

        # flag / unflag
        limit = min(len(validated), budget.remaining_steps)
        applied = validated[:limit]
        for r, c in applied:
            if name == "flag":
                self._game.flag_cell(r, c)
            else:
                self._game.unflag_cell(r, c)
        executed = len(applied)
        self._total_steps += executed
        frame = self._current_snapshot(
            reveal_secret=False,
            anim_hint={"type": name, "cells": [[r, c] for r, c in applied]},
        )
        suffix = (
            f" (step budget reached; applied {executed} of {len(validated)})"
            if executed < len(validated)
            else ""
        )
        verb = "Flagged" if name == "flag" else "Unflagged"
        return StepOutcome(
            feedback=(
                f"{verb} {executed} cell(s){suffix}.\n"
                f"{render_minesweeper_ascii(self._game, reveal_secret=False)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=executed,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=[frame],
            action_label=f"{name}({executed} cell{'s' if executed != 1 else ''})",
        )

    def render_ascii(self) -> str:
        return render_minesweeper_ascii(self._game, reveal_secret=False)

    def render_rich(self) -> Any:
        return minesweeper_to_rich(self._game, reveal_secret=False)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return self._current_snapshot(reveal_secret=reveal_secret)

    def public_secret_truth(self) -> dict[str, Any] | None:
        return {"mines": self._game.mines}


class MinesweeperPlugin:
    """Registered GamePlugin for deterministic no-guess Minesweeper."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="minesweeper",
            name="Minesweeper",
            phase=2,
            category="Probabilistic & Set Logic",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=True,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> MinesweeperInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Minesweeper tier: {puzzle.tier!r}")
        return MinesweeperInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Minesweeper tier: {tier!r}")
        return generate_minesweeper_puzzle(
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
            errors.append(f"Expected game_id 'minesweeper', got {puzzle.game_id!r}.")
        if puzzle.tier not in MINESWEEPER_TIER_SPECS:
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

        exp_rows, exp_cols, exp_mines = MINESWEEPER_TIER_SPECS[puzzle.tier]
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        mine_count = puzzle.payload.get("mine_count")
        start = puzzle.payload.get("start")
        board_fp = puzzle.payload.get("board_fingerprint")
        raw_mines = puzzle.witness.get("mines")

        if (rows, cols, mine_count) != (exp_rows, exp_cols, exp_mines):
            errors.append(
                f"Tier {puzzle.tier!r} expects ({exp_rows}, {exp_cols}, {exp_mines}), "
                f"got ({rows!r}, {cols!r}, {mine_count!r})."
            )
            return VerifyResult(ok=False, errors=errors, unique=None)

        try:
            mines, start_coord = validate_mines_and_start(
                rows, cols, raw_mines, start, require_zero_start=True
            )
        except ValueError as exc:
            errors.append(f"Invalid board/start/mines: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if len(mines) != exp_mines:
            errors.append(f"Expected {exp_mines} mines, got {len(mines)}.")
        expected_fp = compute_board_fingerprint(mines)
        if board_fp != expected_fp:
            errors.append("payload['board_fingerprint'] mismatch.")

        limits = self.meta.default_limits[puzzle.tier]
        solve_res = solve_minesweeper_logic(
            exp_rows,
            exp_cols,
            mines,
            start_coord,
            allow_coupled=(puzzle.tier != "easy"),
            max_batch_size=limits.max_batch_size,
        )
        if not solve_res.solved:
            errors.append("Board requires guessing; deterministic logic solver could not solve.")
        elif puzzle.tier == "easy" and solve_res.coupled_rounds > 0:
            errors.append("Easy tier board must not require coupled Tank CSP logic.")

        expected_primary = compute_minesweeper_primary(puzzle.tier, solve_res)
        primary = puzzle.difficulty_metrics.get("primary")
        if primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

        tool_calls = puzzle.witness.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            errors.append("witness['tool_calls'] must be a non-empty list.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        inst = self.create_instance(puzzle)
        steps_used = 0
        calls_used = 0
        terminal: TerminalReason | None = None
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or tc.get("name") not in ("reveal", "flag", "unflag"):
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

        return VerifyResult(ok=not errors, errors=errors, unique=None)


PLUGIN = MinesweeperPlugin()


def get_plugin() -> MinesweeperPlugin:
    """Return the singleton MinesweeperPlugin instance."""
    return PLUGIN
