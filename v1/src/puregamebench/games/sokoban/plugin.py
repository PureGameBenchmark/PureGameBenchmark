"""Sokoban GamePlugin and GameInstance implementation."""
from __future__ import annotations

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
from puregamebench.games.sokoban.engine import (
    BOX,
    BOX_ON_GOAL,
    DIRECTIONS,
    GOAL,
    PLAYER,
    PLAYER_ON_GOAL,
    VALID_SYMBOLS,
    SokobanGame,
)
from puregamebench.games.sokoban.generator import PUSH_BANDS, generate_sokoban_puzzle
from puregamebench.games.sokoban.render import (
    build_sokoban_snapshot,
    format_sokoban_moves,
    sokoban_to_rich,
)

_RULES_VERSION = "1.0"

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=90,
        max_steps=160,
        max_batch_size=20,
        max_chances=3,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=90,
        max_steps=160,
        max_batch_size=20,
        max_chances=3,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=90,
        max_steps=200,
        max_batch_size=20,
        max_chances=3,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("sokoban")

_SYSTEM_PROMPT = """\
You are playing {game_code}. Goal: push every box ($) onto a goal square (.).

Symbols:
- # = wall
- _ = empty floor
- . = goal
- $ = box (not on goal)
- @ = player (not on goal)
- * = box on goal
- + = player on goal
Coordinates are 0-indexed (row, col) with top-left at (0, 0).

Tools:
- move: submit 1 to 20 sequential steps using U (up, -row), D (down, +row), L (left, -col), R (right, +col), e.g. "RRUL". Walking into a box pushes it 1 cell forward if the square beyond is free. You cannot pull boxes or push two boxes at once. If a step is blocked by a wall or immovable box, you stay in place, it still counts as 1 step, and the rest of the batch stops immediately.
- restart: abandon the current chance and reset the board to the initial layout (consumes 1 chance).

Rules:
- You have up to {max_chances} chances per puzzle, up to {max_steps} steps per chance, and up to {max_tool_calls} total tool calls.
- If a push creates a provable deadlock (a state from which the puzzle can never be solved), the current chance ends immediately and the board resets to the initial layout.
- Exhausting the per-chance step budget also ends the current chance and resets the board.
- Getting all boxes onto goals solves the puzzle immediately. Fewer chances and fewer total steps are better.
- You only have the move and restart tools (no code execution, file access, or network). Submit actions directly without lengthy commentary."""

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "move",
        "description": (
            "Execute 1 to 20 sequential steps (U/D/L/R) and return the updated board. "
            "Stops early if a step is blocked, triggers a deadlock, or solves the puzzle."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "moves": {
                    "type": "string",
                    "description": '1 to 20 steps composed of U, D, L, R, e.g. "RRUL".',
                }
            },
            "required": ["moves"],
        },
    },
    {
        "name": "restart",
        "description": "Abandon the current chance and reset the board to the initial layout.",
        "parameters": {"type": "object", "properties": {}},
    },
]


class SokobanInstance:
    """Stateful per-attempt Sokoban GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        raw_grid = puzzle.payload.get("grid")
        if not isinstance(raw_grid, list) or not raw_grid:
            raise ValueError(f"Sokoban puzzle {puzzle.id!r} missing non-empty payload['grid'].")
        self._puzzle = puzzle
        self._limits = limits
        self._game = SokobanGame([str(row) for row in raw_grid])
        self._chances_used = 1
        self._steps_in_chance = 0
        self._total_steps = 0
        self._pushes_in_chance = 0

    def system_prompt(self) -> str:
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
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
            f"{self._game.render()}\n"
            f"{self._status_line(self._limits.max_tool_calls)}\n"
            "Begin."
        )

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return [dict(t) for t in _TOOLS_SCHEMA]

    def _current_snapshot(
        self,
        *,
        anim_hint: dict[str, Any] | None = None,
        deadlock_override: bool | None = None,
    ) -> dict[str, Any]:
        return build_sokoban_snapshot(
            self._game,
            steps_in_chance=self._steps_in_chance,
            total_steps=self._total_steps,
            chances_used=self._chances_used,
            max_chances=self._limits.max_chances,
            pushes=self._pushes_in_chance,
            anim_hint=anim_hint,
            deadlock_override=deadlock_override,
        )

    def _reset_chance(self, reason: str) -> dict[str, Any]:
        self._game.restart()
        self._steps_in_chance = 0
        self._pushes_in_chance = 0
        self._chances_used += 1
        return self._current_snapshot(
            anim_hint={"type": "reset", "reason": reason},
            deadlock_override=False,
        )

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if not isinstance(arguments, dict):
            return StepOutcome(
                feedback=f"Invalid tool arguments: expected object.\n{self._game.render()}\n{self._status_line(budget.remaining_calls)}",
                steps_delta=0,
                valid=False,
            )

        if name == "restart":
            reset_frame = self._reset_chance("restart")
            feedback = (
                f"Chance abandoned; board reset to initial layout.\n"
                f"{self._game.render()}\n"
                f"{self._status_line(budget.remaining_calls)}"
            )
            return StepOutcome(
                feedback=feedback,
                steps_delta=0,
                valid=True,
                chance_reset=True,
                frames=[reset_frame],
                action_label="restart",
            )

        if name != "move":
            return StepOutcome(
                feedback=(
                    f"Unknown tool {name!r}. Use 'move' or 'restart'.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        moves_raw = arguments.get("moves")
        if not isinstance(moves_raw, str):
            return StepOutcome(
                feedback=(
                    "Invalid 'moves': expected a U/D/L/R string.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        try:
            parsed = SokobanGame.parse_directions(moves_raw)
        except ValueError as exc:
            return StepOutcome(
                feedback=(
                    f"Invalid move format ({exc}). Use U, D, L, R characters.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        batch_len = len(parsed)
        if batch_len == 0:
            return StepOutcome(
                feedback=(
                    "No moves provided. Submit 1 to 20 U/D/L/R moves.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        if batch_len > budget.max_batch_size:
            return StepOutcome(
                feedback=(
                    f"Max {budget.max_batch_size} moves per call; got {batch_len}. "
                    "Submit fewer moves.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        if budget.remaining_steps <= 0:
            return StepOutcome(
                feedback=(
                    "No steps remaining in current chance.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        steps_executed = 0
        boxes_pushed = 0
        blocked_at: int | None = None
        deadlock = False
        frames: list[dict[str, Any]] = []
        limit = min(batch_len, budget.remaining_steps)

        for idx, direction in enumerate(parsed[:limit], start=1):
            p_from = [self._game.player[0], self._game.player[1]]
            dr, dc = DIRECTIONS[direction]
            pushed = self._game.step(direction)
            steps_executed += 1
            self._steps_in_chance += 1
            self._total_steps += 1

            if pushed is None:
                blocked_at = idx
                frames.append(
                    self._current_snapshot(
                        anim_hint={
                            "type": "step",
                            "step_index": idx,
                            "total_batch_steps": limit,
                            "direction": direction,
                            "player_from": p_from,
                            "player_to": p_from,
                            "pushed": False,
                            "box_from": None,
                            "box_to": None,
                            "blocked": True,
                        },
                        deadlock_override=False,
                    )
                )
                break

            p_to = [self._game.player[0], self._game.player[1]]
            box_from: list[int] | None = None
            box_to: list[int] | None = None
            if pushed:
                boxes_pushed += 1
                self._pushes_in_chance += 1
                box_from = list(p_to)
                box_to = [p_to[0] + dr, p_to[1] + dc]

            solved_now = self._game.is_solved()
            deadlock_now = (not solved_now) and pushed and self._game.is_deadlock()
            frames.append(
                self._current_snapshot(
                    anim_hint={
                        "type": "step",
                        "step_index": idx,
                        "total_batch_steps": limit,
                        "direction": direction,
                        "player_from": p_from,
                        "player_to": p_to,
                        "pushed": pushed,
                        "box_from": box_from,
                        "box_to": box_to,
                        "blocked": False,
                    },
                    deadlock_override=deadlock_now,
                )
            )
            if solved_now:
                break
            if deadlock_now:
                deadlock = True
                break

        action_label = f"move({format_sokoban_moves(''.join(parsed[:steps_executed]))})"
        feedback_parts = [f"Executed {steps_executed} step(s) (pushed {boxes_pushed} time(s))."]
        if blocked_at is not None:
            skipped = batch_len - blocked_at
            feedback_parts.append(
                f"Blocked at step {blocked_at}; stopped remaining {skipped} step(s)."
            )

        if self._game.is_solved():
            feedback_parts.append(
                f"Solved! All boxes are on goals (chance {self._chances_used}/{self._limits.max_chances}, "
                f"steps in chance: {self._steps_in_chance})."
            )
            return StepOutcome(
                feedback="\n".join(feedback_parts),
                steps_delta=steps_executed,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=frames,
                action_label=action_label,
                extra_metrics={"pushes": self._pushes_in_chance},
            )

        if deadlock:
            dead_step = blocked_at if blocked_at is not None else steps_executed
            feedback_parts.append(
                f"Step {dead_step} triggered a deadlock; chance ended and board reset."
            )
            frames.append(self._reset_chance("deadlock"))
            feedback_parts.append(self._game.render())
            feedback_parts.append(self._status_line(budget.remaining_calls))
            return StepOutcome(
                feedback="\n".join(feedback_parts),
                steps_delta=steps_executed,
                valid=True,
                chance_reset=True,
                terminal=None,
                frames=frames,
                action_label=action_label,
            )

        if steps_executed >= budget.remaining_steps:
            feedback_parts.append(
                "Step budget for this chance exhausted; chance ended and board reset."
            )
            frames.append(self._reset_chance("steps_exhausted"))
            feedback_parts.append(self._game.render())
            feedback_parts.append(self._status_line(budget.remaining_calls))
            return StepOutcome(
                feedback="\n".join(feedback_parts),
                steps_delta=steps_executed,
                valid=True,
                chance_reset=True,
                terminal=None,
                frames=frames,
                action_label=action_label,
            )

        feedback_parts.append(self._game.render())
        feedback_parts.append(self._status_line(budget.remaining_calls))
        return StepOutcome(
            feedback="\n".join(feedback_parts),
            steps_delta=steps_executed,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=action_label,
        )

    def render_ascii(self) -> str:
        return self._game.render()

    def render_rich(self) -> Any:
        return sokoban_to_rich(self._game.render())

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class SokobanPlugin:
    """Registered GamePlugin for Sokoban."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="sokoban",
            name="Sokoban",
            phase=1,
            category="spatial_planning",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> SokobanInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Sokoban tier: {puzzle.tier!r}")
        return SokobanInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Sokoban tier: {tier!r}")
        return generate_sokoban_puzzle(
            tier,
            rng,
            index,
            rules_version=self.meta.rules_version,
            max_steps_cap=limits.max_steps,
            max_batch_size=limits.max_batch_size,
            deadline_mono=deadline_mono,
        )

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        errors: list[str] = []
        if puzzle.game_id != self.meta.id:
            errors.append(f"Expected game_id 'sokoban', got {puzzle.game_id!r}.")
        if puzzle.tier not in PUSH_BANDS:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        raw_grid = puzzle.payload.get("grid")
        if not isinstance(raw_grid, list) or not raw_grid or not all(
            isinstance(r, str) and r for r in raw_grid
        ):
            errors.append("payload['grid'] must be a non-empty list of non-empty strings.")
            return VerifyResult(ok=False, errors=errors)

        widths = {len(r) for r in raw_grid}
        if len(widths) != 1:
            errors.append("payload['grid'] rows must have equal length.")

        players = 0
        boxes = 0
        goals = 0
        for r, row in enumerate(raw_grid):
            for c, ch in enumerate(row):
                if ch not in VALID_SYMBOLS:
                    errors.append(f"Invalid Sokoban symbol {ch!r} at ({r}, {c}).")
                if ch in (PLAYER, PLAYER_ON_GOAL):
                    players += 1
                if ch in (BOX, BOX_ON_GOAL):
                    boxes += 1
                if ch in (GOAL, BOX_ON_GOAL, PLAYER_ON_GOAL):
                    goals += 1

        if players != 1:
            errors.append(f"Board must contain exactly 1 player, found {players}.")
        if boxes == 0 or boxes != goals:
            errors.append(f"Board boxes ({boxes}) must be > 0 and equal goals ({goals}).")

        if errors:
            return VerifyResult(ok=False, errors=errors)

        game = SokobanGame(raw_grid)
        if game.is_solved():
            errors.append("Initial board must not already be solved.")
        if game.is_deadlock():
            errors.append("Initial board is already deadlocked.")

        lo, hi = PUSH_BANDS[puzzle.tier]
        primary = puzzle.difficulty_metrics.get("primary")
        if (
            not isinstance(primary, int)
            or isinstance(primary, bool)
            or not (lo <= primary <= hi)
        ):
            errors.append(
                f"difficulty_metrics['primary']={primary!r} outside {puzzle.tier} push band {lo}..{hi}."
            )

        tool_calls = puzzle.witness.get("tool_calls") if isinstance(puzzle.witness, dict) else None
        if not isinstance(tool_calls, list) or not tool_calls:
            errors.append("witness['tool_calls'] must be a non-empty list.")
            return VerifyResult(ok=False, errors=errors)

        limits = self.meta.default_limits[puzzle.tier]
        total_pushes = 0
        total_steps = 0
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or tc.get("name") != "move":
                errors.append(f"witness tool_calls[{idx}] must call 'move'.")
                break
            args = tc.get("arguments")
            moves_str = args.get("moves") if isinstance(args, dict) else None
            if not isinstance(moves_str, str) or not moves_str:
                errors.append(f"witness tool_calls[{idx}] missing non-empty 'moves'.")
                break
            try:
                parsed = SokobanGame.parse_directions(moves_str)
            except ValueError as exc:
                errors.append(f"witness tool_calls[{idx}] invalid moves: {exc}")
                break
            if len(parsed) > limits.max_batch_size:
                errors.append(
                    f"witness tool_calls[{idx}] exceeds max_batch_size={limits.max_batch_size}."
                )
                break
            res = game.move(moves_str)
            total_steps += res.steps_executed
            total_pushes += res.boxes_pushed
            if res.blocked_at is not None or res.deadlock:
                errors.append(
                    f"witness tool_calls[{idx}] hit blocked={res.blocked_at}/deadlock={res.deadlock}."
                )
                break

        if not errors:
            if not game.is_solved():
                errors.append("witness did not reach solved state.")
            elif total_steps > limits.max_steps:
                errors.append(
                    f"witness steps ({total_steps}) exceed tier max_steps ({limits.max_steps})."
                )
            elif isinstance(primary, int) and total_pushes != primary:
                errors.append(
                    f"witness pushes ({total_pushes}) != difficulty_metrics['primary'] ({primary})."
                )

        return VerifyResult(ok=not errors, errors=errors)


PLUGIN = SokobanPlugin()


def get_plugin() -> SokobanPlugin:
    """Return the singleton SokobanPlugin instance."""
    return PLUGIN
