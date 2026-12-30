"""FreeCell GamePlugin and GameInstance implementation."""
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
from puregamebench.games.freecell.engine import (
    FreeCellGame,
    is_int_not_bool,
    normalize_location,
)
from puregamebench.games.freecell.generator import (
    FREECELL_TIER_SPECS,
    generate_freecell_puzzle,
)
from puregamebench.games.freecell.render import (
    build_freecell_snapshot,
    freecell_to_rich,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 20

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=80,
        max_steps=150,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=120,
        max_steps=250,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=180,
        max_steps=400,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("freecell")

_SYSTEM_PROMPT = """\
You are playing deterministic {game_code} with a {total_cards}-card deck (ranks {rank_range} in 4 suits: S=Spades, C=Clubs [black]; H=Hearts, D=Diamonds [red]).
Goal: move all {total_cards} cards onto the 4 foundation piles `H0..H3` in ascending suit order (`A` up to `{max_rank_label}`).

Locations & Display:
- Tableau columns: `C0..C7` (8 columns). In the board display, cards are stacked top-to-bottom: the top row is deepest in the column, and the bottom-most card of each column is the exposed playable tip.
- Holding cells: `F0..F3` (4 temporary single-card holding cells).
- Foundations: `H0..H3` (4 goal piles; any Ace `A` may start an empty `H*`, and subsequent cards must match that pile's suit and be `top_rank + 1`).

Movement & Supermove Rules:
- Single card to `F*`: target holding cell must be empty (`count` must be 1).
- Single card to `H*`: must be `A` on empty `H*` or same suit `rank + 1` on non-empty `H*` (`count` must be 1). Moving cards OUT of `H0..H3` is disallowed.
- Tableau stack (`count >= 1`, default 1) from `src` (`C*` or `F*`) to `dst` (`C*`):
  1. The bottom `count` exposed cards of `src` must form a strictly descending alternating-color run (e.g., `6H, 5S, 4D`).
  2. If `dst` is non-empty, its exposed bottom card must be opposite color and `rank + 1` above the moved run's top card.
  3. Supermove capacity limit: `count <= (1 + empty_holding_cells) * (2 ** empty_non_target_columns)`, where `empty_non_target_columns` EXCLUDES `dst` itself if `dst` is empty.
- NO implicit auto-move: `move(...)` NEVER silently sends cards to `H0..H3`. Call `auto_move_foundations()` explicitly whenever you want safe exposed cards moved to foundations.

Tools:
- `move(moves)`: execute 1 to {max_batch_size} sequential `{{src, dst, count?}}` moves. Stops immediately if the puzzle is solved or if a move in the batch is illegal (trailing moves are not executed).
- `auto_move_foundations()`: greedily move all currently safe exposed cards (`rank <= 2` or `rank <= min(opposite-color foundation ranks) + 1`) to `H0..H3`, counting 1 step per card moved.

Limits:
- Each move in `move` counts as 1 step (regardless of `count`), and each card moved by `auto_move_foundations()` counts as 1 step.
- Budget: {max_steps} steps, {max_tool_calls} tool calls, {timeout_minutes} minutes."""

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "move",
        "description": (
            f"Execute 1 to 20 sequential {_GAME_CODE} moves "
            "{src, dst, count?} across "
            "C0..C7, F0..F3, and H0..H3. Does NOT auto-move safe cards to foundations."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "moves": {
                    "type": "array",
                    "description": (
                        "Non-empty list of {src, dst, count?} move objects "
                        "(count defaults to 1)."
                    ),
                    "minItems": 1,
                    "maxItems": _MAX_BATCH_SIZE,
                    "items": {
                        "type": "object",
                        "properties": {
                            "src": {
                                "type": "string",
                                "description": "Source location: C0..C7 or F0..F3.",
                            },
                            "dst": {
                                "type": "string",
                                "description": "Destination location: C0..C7, F0..F3, or H0..H3.",
                            },
                            "count": {
                                "type": "integer",
                                "minimum": 1,
                                "description": "Number of cards to move from C* to C* (default 1).",
                            },
                        },
                        "required": ["src", "dst"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["moves"],
            "additionalProperties": False,
        },
    },
    {
        "name": "auto_move_foundations",
        "description": (
            "Greedily move all exposed safe cards (Aces, 2s, or cards with rank <= "
            "min(opposite-color foundation ranks) + 1) to H0..H3, counting 1 step per card."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


def _rank_label(rank: int) -> str:
    return {1: "A", 11: "J", 12: "Q", 13: "K"}.get(rank, str(rank))


class FreeCellInstance:
    """Stateful per-attempt FreeCell GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError(f"FreeCell puzzle {puzzle.id!r} missing payload dict.")
        max_rank = puzzle.payload.get("max_rank")
        columns = puzzle.payload.get("columns")
        if max_rank is None or columns is None:
            raise ValueError(
                f"FreeCell puzzle {puzzle.id!r} missing payload['max_rank'] or payload['columns']."
            )
        self._puzzle = puzzle
        self._limits = limits
        self._game = FreeCellGame(columns, max_rank=max_rank)
        self._total_steps = 0

    def system_prompt(self) -> str:
        timeout_minutes = max(1, round(self._limits.max_duration_sec / 60))
        max_rank_label = _rank_label(self._game.max_rank)
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
            total_cards=self._game.total_cards,
            rank_range=f"A..{max_rank_label}",
            max_rank_label=max_rank_label,
            max_batch_size=self._limits.max_batch_size,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        return (
            f"Foundations: {self._game.foundation_count()}/{self._game.total_cards} · "
            f"Empty holding cells: {self._game.empty_freecell_count()}/4 · "
            f"Empty columns: {self._game.empty_column_count()}/8 · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"Initial {_GAME_CODE} deal ({self._game.total_cards} cards, ranks A..{_rank_label(self._game.max_rank)}):\n"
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
        return build_freecell_snapshot(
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
            return None, "'moves' must be a non-empty list of {src, dst, count?} objects."
        if not moves_raw:
            return None, "'moves' must contain at least 1 move."
        if len(moves_raw) > max_batch:
            return None, f"Too many moves ({len(moves_raw)}); max {max_batch} per call."

        validated: list[tuple[str, str, int]] = []
        for idx, item in enumerate(moves_raw):
            if not isinstance(item, dict):
                return None, f"moves[{idx}] must be a {{src, dst, count?}} object."
            extra = set(item.keys()) - {"src", "dst", "count"}
            if extra:
                return None, f"moves[{idx}] has unexpected keys: {sorted(extra)}."
            if "src" not in item or "dst" not in item:
                return None, f"moves[{idx}] must contain 'src' and 'dst'."

            try:
                src = normalize_location(item["src"])
                dst = normalize_location(item["dst"])
            except ValueError as exc:
                return None, f"moves[{idx}]: {exc}"

            if src == dst:
                return None, f"moves[{idx}]: source and destination cannot both be {src}."
            if src.startswith("H"):
                return None, f"moves[{idx}]: moving cards out of foundation {src} is disallowed."

            count = item.get("count", 1) if "count" in item else 1
            if not is_int_not_bool(count) or count < 1:
                return None, f"moves[{idx}].count={count!r} must be an integer >= 1."
            if (dst.startswith("F") or dst.startswith("H") or src.startswith("F")) and count != 1:
                return (
                    None,
                    f"moves[{idx}]: count must be 1 when moving from/to {src}->{dst} (got {count}).",
                )

            validated.append((src, dst, count))
        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("invalid tool arguments; expected JSON object.", budget)

        max_batch = min(self._limits.max_batch_size, max(1, int(budget.max_batch_size)))

        if name == "move":
            extra = set(arguments.keys()) - {"moves"}
            if extra:
                return self._error_outcome(
                    f"Unexpected arguments for move: {sorted(extra)}.", budget
                )
            validated, err = self._validate_moves_upfront(arguments.get("moves"), max_batch)
            if err is not None or validated is None:
                return self._error_outcome(err or "invalid moves", budget)
            if budget.remaining_steps <= 0:
                return self._error_outcome("no steps remaining in step budget.", budget)

            executed = 0
            frames: list[dict[str, Any]] = []
            moved_summaries: list[str] = []
            limit = min(len(validated), budget.remaining_steps)

            for idx, (src, dst, count) in enumerate(validated[:limit]):
                move_err = self._game.validate_move(src, dst, count)
                if move_err is not None:
                    prefix = (
                        f"Executed first {executed} move(s), stopped at "
                        if executed > 0
                        else ""
                    )
                    return self._error_outcome(
                        f"{prefix}move[{idx}] ({src} -> {dst}, count={count}): {move_err}",
                        budget,
                        steps_delta=executed,
                        frames=frames,
                        action_label=f"move({executed} ok, failed at {idx})",
                    )

                moved_cards = self._game.apply_move(src, dst, count)
                executed += 1
                self._total_steps += 1
                moved_summaries.append(f"{','.join(moved_cards)}:{src}->{dst}")
                frames.append(
                    self._current_snapshot(
                        anim_hint={
                            "type": "move_cards",
                            "cards": moved_cards,
                            "src": src,
                            "dst": dst,
                        }
                    )
                )
                if self._game.is_solved():
                    break

            action_label = f"move({executed} move{'s' if executed != 1 else ''})"
            if self._game.is_solved():
                return StepOutcome(
                    feedback=(
                        f"Solved! Executed {executed} move(s) ({'; '.join(moved_summaries)}) "
                        "and completed all foundations.\n"
                        f"{self._game.render_ascii()}\n"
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
                f" (step budget reached; executed first {executed} of {len(validated)})"
                if executed < len(validated)
                else ""
            )
            return StepOutcome(
                feedback=(
                    f"Executed {executed} move(s){suffix}: {'; '.join(moved_summaries)}.\n"
                    f"{self._game.render_ascii()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=frames,
                action_label=action_label,
            )

        if name == "auto_move_foundations":
            if arguments:
                return self._error_outcome(
                    f"Unexpected arguments for auto_move_foundations: {sorted(arguments.keys())}.",
                    budget,
                )
            if budget.remaining_steps <= 0:
                return self._error_outcome("no steps remaining in step budget.", budget)

            moved_items: list[tuple[str, str, str]] = []
            frames = []
            for _ in range(budget.remaining_steps):
                nxt = self._game.find_next_safe_foundation_move()
                if nxt is None:
                    break
                card_str, src_loc, dst_loc = nxt
                self._game.apply_move(src_loc, dst_loc, 1)
                self._total_steps += 1
                moved_items.append((card_str, src_loc, dst_loc))
                frames.append(
                    self._current_snapshot(
                        anim_hint={
                            "type": "move_cards",
                            "cards": [card_str],
                            "src": src_loc,
                            "dst": dst_loc,
                        }
                    )
                )
                if self._game.is_solved():
                    break

            executed = len(moved_items)
            if executed == 0:
                return StepOutcome(
                    feedback=(
                        "No safe cards available to auto-move to foundations.\n"
                        f"{self._game.render_ascii()}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=0,
                    valid=True,
                    chance_reset=False,
                    terminal=None,
                    frames=[self._current_snapshot(anim_hint={"type": "idle"})],
                    action_label="auto_move_foundations(0)",
                )

            summary = ", ".join(f"{c}:{s}->{d}" for c, s, d in moved_items)
            action_label = f"auto_move_foundations({executed})"
            if self._game.is_solved():
                return StepOutcome(
                    feedback=(
                        f"Solved! Auto-moved {executed} safe card(s) to foundations ({summary}).\n"
                        f"{self._game.render_ascii()}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=executed,
                    valid=True,
                    chance_reset=False,
                    terminal=TerminalReason.SOLVED,
                    frames=frames,
                    action_label=action_label,
                )

            hit_budget = (
                executed >= budget.remaining_steps
                and self._game.find_next_safe_foundation_move() is not None
            )
            suffix = " (step budget reached)" if hit_budget else ""
            return StepOutcome(
                feedback=(
                    f"Auto-moved {executed} safe card(s) to foundations{suffix}: {summary}.\n"
                    f"{self._game.render_ascii()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=frames,
                action_label=action_label,
            )

        return self._error_outcome(
            f"Unknown tool {name!r}. Use 'move' or 'auto_move_foundations'.", budget
        )

    def render_ascii(self) -> str:
        return self._game.render_ascii()

    def render_rich(self) -> Any:
        return freecell_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class FreeCellPlugin:
    """Registered GamePlugin for 3-tier FreeCell."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="freecell",
            name="FreeCell",
            phase=2,
            category="Deterministic Long-Horizon Planning",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> FreeCellInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported FreeCell tier: {puzzle.tier!r}")
        return FreeCellInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported FreeCell tier: {tier!r}")
        return generate_freecell_puzzle(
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
            errors.append(f"Expected game_id 'freecell', got {puzzle.game_id!r}.")
        if puzzle.tier not in FREECELL_TIER_SPECS:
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

        spec = FREECELL_TIER_SPECS[puzzle.tier]
        exp_rank = spec["max_rank"]
        raw_rank = puzzle.payload.get("max_rank")
        raw_cols = puzzle.payload.get("columns")
        if raw_rank != exp_rank:
            errors.append(
                f"Tier {puzzle.tier!r} expects max_rank={exp_rank}, got {raw_rank!r}."
            )
            return VerifyResult(ok=False, errors=errors, unique=None)

        try:
            game = FreeCellGame(raw_cols, max_rank=exp_rank)  # type: ignore[arg-type]
        except ValueError as exc:
            errors.append(f"Invalid FreeCell payload: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if game.is_solved():
            errors.append("Initial FreeCell deal must not already be solved.")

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
            if not isinstance(tc, dict) or tc.get("name") not in (
                "move",
                "auto_move_foundations",
            ):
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

        expected_primary = spec["primary_base"] + steps_used
        primary = puzzle.difficulty_metrics.get("primary") if isinstance(puzzle.difficulty_metrics, dict) else None
        if primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

        return VerifyResult(ok=not errors, errors=errors, unique=None)


PLUGIN = FreeCellPlugin()


def get_plugin() -> FreeCellPlugin:
    """Return the singleton FreeCellPlugin instance."""
    return PLUGIN
