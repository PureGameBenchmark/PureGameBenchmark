"""GamePlugin and GameInstance implementation for atomix (game20)."""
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
from puregamebench.games.atomix.engine import (
    DIRECTIONS,
    AtomixGame,
    solve_optimal,
    validate_payload,
)
from puregamebench.games.atomix.generator import (
    ATOMIX_TIER_SPECS,
    generate_atomix_puzzle,
)
from puregamebench.games.atomix.render import (
    atomix_to_rich,
    build_atomix_snapshot,
    render_atomix_ascii,
)

_RULES_VERSION = "1.0"
_GAME_CODE = game_prompt_code("atomix")

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=60,
        max_steps=80,
        max_batch_size=20,
        max_chances=3,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=90,
        max_steps=140,
        max_batch_size=20,
        max_chances=3,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=140,
        max_steps=220,
        max_batch_size=20,
        max_chances=3,
        max_empty_retries=3,
    ),
}

_SYSTEM_PROMPT = """\
You are playing {game_code}. Goal: slide all numbered pieces across the walled grid until they simultaneously match the Target Pattern at any valid floor translation.

Rules:
- Grid tiles: `##` = wall, `..` = open floor, `P1`..`Pk` = movable pieces.
- Each piece has a type (`A`, `B`, `C`, or `D`) and fixed directional connectors from `N`, `E`, `S`, `W` (e.g., `A[E,W]`).
- Orientation is fixed (rotations do NOT match). Pieces with identical `(type, connectors)` are interchangeable.
- Coordinates are 0-indexed `(row, col)` with top-left at `(0, 0)`.
- Sliding a piece in `U` (-row), `D` (+row), `L` (-col), or `R` (+col) moves it continuously across `..` until stopped by a wall (`##`) or another piece.
- Each slide that moves at least 1 cell costs 1 step.
- If a slide moves 0 cells (immediately blocked), it costs 0 steps, halts the remaining entries in that batch immediately, preserves any earlier slides executed in the same call, and reports the blocked index, piece, and obstacle.
- Matching the Target Pattern solves the puzzle immediately.

Tools:
- `slide`: submit 1 to {max_batch_size} sequential `{{piece, dir}}` actions.
- `restart`: abandon the current chance and reset all pieces to their starting coordinates (consumes 1 chance, 0 steps).

Budgets:
- Up to {max_chances} chances per puzzle, {max_steps} steps per chance, and {max_tool_calls} total tool calls.
- Exhausting the step budget for a chance resets the board and consumes 1 chance.
- Only `slide` and `restart` are available. Respond with tool calls directly and concisely."""

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "slide",
        "description": (
            "Execute 1 to 20 sequential {piece, dir} sliding actions. Each piece slides "
            "continuously until stopped by a wall or another piece (1 step each). Stops "
            "immediately on victory or at the first 0-distance blocked slide (0 steps charged "
            "for the blocked slide; earlier valid slides in the batch remain applied)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "moves": {
                    "type": "array",
                    "description": "1 to 20 sequential {piece, dir} slide instructions.",
                    "minItems": 1,
                    "maxItems": 20,
                    "items": {
                        "type": "object",
                        "properties": {
                            "piece": {
                                "type": "string",
                                "description": "Piece ID such as P1, P2, ...",
                            },
                            "dir": {
                                "type": "string",
                                "enum": ["U", "D", "L", "R"],
                                "description": "Cardinal slide direction: U, D, L, or R.",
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
    },
    {
        "name": "restart",
        "description": "Reset all pieces to their initial positions and consume 1 chance.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


class AtomixInstance:
    """Stateful per-attempt atomix (game20) GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        self._puzzle = puzzle
        self._limits = limits
        self._game = AtomixGame(puzzle.payload)
        self._valid_pieces = frozenset(self._game.piece_ids())
        self._chances_used = 1
        self._steps_in_chance = 0
        self._total_steps = 0
        self._solved = False
        self._last_anim_hint: dict[str, Any] = {"type": "idle"}

    def system_prompt(self) -> str:
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
            max_batch_size=self._limits.max_batch_size,
            max_chances=self._limits.max_chances,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
        )

    def _status_line(self, remaining_calls: int) -> str:
        return (
            f"Chance {self._chances_used}/{self._limits.max_chances} · "
            f"Steps in chance: {self._steps_in_chance}/{self._limits.max_steps} · "
            f"Remaining tool calls: {remaining_calls}"
        )

    def initial_message(self) -> str:
        return (
            f"{_GAME_CODE} initial board ({self._game.rows}x{self._game.cols}, 0-indexed top-left (0, 0)):\n"
            f"{render_atomix_ascii(self._game)}\n"
            f"{self._status_line(self._limits.max_tool_calls)}\n"
            "Begin."
        )

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return copy.deepcopy(_TOOLS_SCHEMA)

    def _current_snapshot(
        self, anim_hint: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return build_atomix_snapshot(
            self._game,
            chances_used=self._chances_used,
            max_chances=self._limits.max_chances,
            steps_in_chance=self._steps_in_chance,
            total_steps=self._total_steps,
            solved=self._solved,
            anim_hint=anim_hint if anim_hint is not None else self._last_anim_hint,
        )

    def _invalid(self, message: str, remaining_calls: int) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"{message}\n"
                f"{render_atomix_ascii(self._game)}\n"
                f"{self._status_line(remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
            chance_reset=False,
            terminal=None,
        )

    def _reset_chance(self, reason: str) -> dict[str, Any]:
        self._game.restart()
        self._steps_in_chance = 0
        self._chances_used += 1
        self._last_anim_hint = {"type": "restart", "reason": reason}
        return self._current_snapshot()

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if not isinstance(arguments, dict):
            return self._invalid("Invalid tool arguments: expected object.", budget.remaining_calls)

        if self._solved:
            return self._invalid("Puzzle is already solved; no further actions accepted.", budget.remaining_calls)

        if name == "restart":
            if arguments:
                return self._invalid(
                    f"Unexpected arguments for restart: {sorted(arguments)}.",
                    budget.remaining_calls,
                )
            reset_frame = self._reset_chance("restart")
            return StepOutcome(
                feedback=(
                    "Chance abandoned; board reset to initial layout.\n"
                    f"{render_atomix_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=True,
                chance_reset=True,
                terminal=None,
                frames=[reset_frame],
                action_label="restart",
            )

        if name != "slide":
            return self._invalid(
                f"Unknown tool {name!r}. Use 'slide' or 'restart'.",
                budget.remaining_calls,
            )

        if set(arguments.keys()) != {"moves"}:
            return self._invalid(
                "Invalid arguments for slide: expected exact key {'moves'}.",
                budget.remaining_calls,
            )

        moves = arguments.get("moves")
        if not isinstance(moves, list) or not moves:
            return self._invalid(
                "Invalid 'moves': expected a non-empty list of {piece, dir} objects.",
                budget.remaining_calls,
            )

        max_batch = min(20, budget.max_batch_size)
        if len(moves) > max_batch:
            return self._invalid(
                f"Batch length {len(moves)} exceeds limit {max_batch}.",
                budget.remaining_calls,
            )

        parsed: list[tuple[str, str]] = []
        for idx, entry in enumerate(moves, start=1):
            if not isinstance(entry, dict) or set(entry.keys()) != {"piece", "dir"}:
                return self._invalid(
                    f"Invalid move entry at index {idx}: expected exact keys {{'piece', 'dir'}}.",
                    budget.remaining_calls,
                )
            pid = entry.get("piece")
            direction = entry.get("dir")
            if not isinstance(pid, str) or pid not in self._valid_pieces:
                return self._invalid(
                    f"Invalid move entry at index {idx}: unknown piece {pid!r}.",
                    budget.remaining_calls,
                )
            if not isinstance(direction, str) or direction not in DIRECTIONS:
                return self._invalid(
                    f"Invalid move entry at index {idx}: invalid direction {direction!r}; use U/D/L/R.",
                    budget.remaining_calls,
                )
            parsed.append((pid, direction))

        if budget.remaining_steps <= 0:
            return self._invalid(
                "No steps remaining in current chance.",
                budget.remaining_calls,
            )

        limit = min(len(parsed), budget.remaining_steps)
        executed = 0
        frames: list[dict[str, Any]] = []
        action_parts: list[str] = []

        for idx, (pid, direction) in enumerate(parsed[:limit], start=1):
            res = self._game.slide(pid, direction)
            if not res.moved:
                skipped = len(parsed) - idx
                label = f"slide({','.join(action_parts)})" if action_parts else "slide(blocked)"
                msg = (
                    f"Blocked at move {idx} ({pid} {direction}): stopped by {res.obstacle} "
                    f"at distance 0 (0 steps charged for blocked move; {skipped} remaining move(s) halted; "
                    f"{executed} prior slide(s) applied)."
                )
                return StepOutcome(
                    feedback=(
                        f"{msg}\n"
                        f"{render_atomix_ascii(self._game)}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=executed,
                    valid=False,
                    chance_reset=False,
                    terminal=None,
                    frames=frames,
                    action_label=label,
                )

            executed += 1
            self._steps_in_chance += 1
            self._total_steps += 1
            action_parts.append(f"{pid}:{direction}")
            solved_now = self._game.is_solved()
            if solved_now:
                self._solved = True
            self._last_anim_hint = {
                "type": "solved" if solved_now else "slide",
                "path": [
                    {
                        "id": pid,
                        "from": [res.from_pos[0], res.from_pos[1]],
                        "to": [res.to_pos[0], res.to_pos[1]],
                    }
                ],
            }
            frames.append(self._current_snapshot())
            if solved_now:
                return StepOutcome(
                    feedback=(
                        f"Executed {executed} slide(s). Solved! Target Pattern matched "
                        f"(chance {self._chances_used}/{self._limits.max_chances}, "
                        f"steps in chance: {self._steps_in_chance})."
                    ),
                    steps_delta=executed,
                    valid=True,
                    chance_reset=False,
                    terminal=TerminalReason.SOLVED,
                    frames=frames,
                    action_label=f"slide({','.join(action_parts)})",
                )

        if executed >= budget.remaining_steps:
            frames.append(self._reset_chance("steps_exhausted"))
            return StepOutcome(
                feedback=(
                    f"Executed {executed} slide(s). Step budget for this chance exhausted; "
                    "chance ended and board reset.\n"
                    f"{render_atomix_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=True,
                terminal=None,
                frames=frames,
                action_label=f"slide({','.join(action_parts)})",
            )

        return StepOutcome(
            feedback=(
                f"Executed {executed} slide(s).\n"
                f"{render_atomix_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=executed,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=f"slide({','.join(action_parts)})",
        )

    def render_ascii(self) -> str:
        return render_atomix_ascii(self._game)

    def render_rich(self) -> Any:
        return atomix_to_rich(render_atomix_ascii(self._game))

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class AtomixPlugin:
    """Registered GamePlugin for atomix (game20)."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="atomix",
            name="Atomix",
            phase=6,
            category="spatial_planning",
            version="1.0.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> AtomixInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported atomix tier: {puzzle.tier!r}")
        return AtomixInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported atomix tier: {tier!r}")
        return generate_atomix_puzzle(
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
            errors.append(f"Expected game_id 'atomix', got {puzzle.game_id!r}.")
        if puzzle.tier not in ATOMIX_TIER_SPECS:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        payload_errors = validate_payload(puzzle.payload)
        if payload_errors:
            errors.extend(payload_errors)
            return VerifyResult(ok=False, errors=errors)

        game = AtomixGame(puzzle.payload)
        if game.is_solved():
            errors.append("Initial board must not already be solved.")

        spec = ATOMIX_TIER_SPECS[puzzle.tier]
        min_r = min(r for r, _ in spec.board_sizes)
        max_r = max(r for r, _ in spec.board_sizes)
        min_c = min(c for _, c in spec.board_sizes)
        max_c = max(c for _, c in spec.board_sizes)
        if not (min_r <= game.rows <= max_r and min_c <= game.cols <= max_c):
            errors.append(
                f"Board size ({game.rows}x{game.cols}) outside {puzzle.tier} bounds "
                f"({min_r}..{max_r} x {min_c}..{max_c})."
            )
        if len(game.pieces) not in spec.piece_counts:
            errors.append(
                f"Piece count ({len(game.pieces)}) outside {puzzle.tier} allowed counts "
                f"{spec.piece_counts}."
            )

        lo, hi = spec.optimal_band
        primary = puzzle.difficulty_metrics.get("primary")
        if (
            not isinstance(primary, int)
            or isinstance(primary, bool)
            or not (lo <= primary <= hi)
        ):
            errors.append(
                f"difficulty_metrics['primary']={primary!r} outside {puzzle.tier} band {lo}..{hi}."
            )

        if not errors:
            try:
                optimal = solve_optimal(puzzle.payload, max_states=200_000)
            except RuntimeError as exc:
                errors.append(str(exc))
                optimal = None
            if optimal is None:
                if not errors:
                    errors.append("Puzzle is unsolvable.")
            else:
                opt_len = len(optimal)
                if not (lo <= opt_len <= hi):
                    errors.append(
                        f"Exact shortest path length {opt_len} outside {puzzle.tier} band {lo}..{hi}."
                    )
                if isinstance(primary, int) and opt_len != primary:
                    errors.append(
                        f"Exact shortest path length ({opt_len}) != difficulty_metrics['primary'] ({primary})."
                    )

        # Replay witness within tier limits.
        tool_calls = (
            puzzle.witness.get("tool_calls") if isinstance(puzzle.witness, dict) else None
        )
        if not isinstance(tool_calls, list) or not tool_calls:
            errors.append("witness['tool_calls'] must be a non-empty list.")
            return VerifyResult(ok=False, errors=errors)

        limits = self.meta.default_limits[puzzle.tier]
        inst = self.create_instance(puzzle)
        steps_used = 0
        calls_used = 0
        solved = False
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or tc.get("name") != "slide":
                errors.append(f"witness tool_calls[{idx}] must call 'slide'.")
                break
            calls_used += 1
            if calls_used > limits.max_tool_calls:
                errors.append("witness exceeded max_tool_calls.")
                break
            args = tc.get("arguments")
            if not isinstance(args, dict):
                errors.append(f"witness tool_calls[{idx}] missing dict arguments.")
                break
            budget = StepBudget(
                remaining_steps=max(0, limits.max_steps - steps_used),
                remaining_calls=max(0, limits.max_tool_calls - calls_used),
                max_batch_size=limits.max_batch_size,
            )
            outcome = inst.apply_tool_call("slide", args, budget)
            if not outcome.valid or outcome.chance_reset:
                errors.append(f"witness tool_calls[{idx}] failed: {outcome.feedback.splitlines()[0]}")
                break
            steps_used += outcome.steps_delta
            if outcome.terminal == TerminalReason.SOLVED:
                solved = True
                break

        if not errors and not solved:
            errors.append("witness did not reach SOLVED state.")

        return VerifyResult(ok=not errors, errors=errors)


PLUGIN = AtomixPlugin()


def get_plugin() -> AtomixPlugin:
    """Return the singleton AtomixPlugin instance."""
    return PLUGIN
