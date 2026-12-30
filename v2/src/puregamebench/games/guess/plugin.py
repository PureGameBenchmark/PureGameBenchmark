"""Guess (Mastermind) GamePlugin and GameInstance implementation."""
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
from puregamebench.games.guess.engine import (
    COLOR_NAMES,
    GuessGame,
    compute_code_fingerprint,
    is_int_not_bool,
    validate_code,
)
from puregamebench.games.guess.generator import (
    GUESS_TIER_SPECS,
    compute_guess_primary,
    generate_guess_puzzle,
)
from puregamebench.games.guess.render import (
    build_guess_snapshot,
    guess_to_rich,
    render_guess_ascii,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 1

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    tier: LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS[tier],
        max_tool_calls=20,
        max_steps=10,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    )
    for tier in ("easy", "medium", "hard")
}

_GAME_CODE = game_prompt_code("guess")

_SYSTEM_PROMPT = """\
You are playing {game_code}, a hidden-code deduction game.
Goal: deduce the secret {length}-peg color sequence in at most {max_guesses} valid guesses.

Configuration & Color Palette ({num_colors} uppercase single-letter codes):
- Peg positions: {length} ordered slots (indices 0..{max_idx}).
- Allowed colors: {color_legend}.
- Duplicate colors: {duplicate_rule}.

Exact Scoring:
Each valid guess returns `(black, white)` printed as `B:<black> W:<white>`:
- `black` (exact match): number of positions where your guess peg has the exact same color in the exact same position as the secret code.
- `white` (color-only match): number of remaining unmatched pegs whose color matches a remaining unmatched peg in the secret code at a different position. Exact (`black`) matches are removed first, and each secret peg can contribute to at most one `black` or `white` peg (never double-counted).

Tool & Budget Rules:
- `guess(code)`: submit a list of exactly {length} uppercase color codes (e.g. {example_code}).
- Invalid tool calls (wrong length, unknown color, lowercase/non-string values, or duplicate colors when duplicates are not allowed) are rejected cleanly with 0 guesses consumed and 0 steps deducted.
- Each valid guess consumes 1 step and 1 guess out of {max_guesses} max guesses.
- Reaching `black == {length}` wins immediately (`SOLVED`), even on guess {max_guesses}/{max_guesses}.
- Failing to match on guess {max_guesses}/{max_guesses} ends the game (`OUT_OF_STEPS`).
- Limits: {max_guesses} guesses max ({max_steps} steps), {max_tool_calls} tool calls, {timeout_minutes} minutes."""


def _build_tools_schema(
    length: int, colors: list[str], allow_duplicates: bool
) -> list[dict[str, Any]]:
    dup_note = (
        "Duplicate colors ARE allowed."
        if allow_duplicates
        else "All colors in your guess MUST be distinct (duplicate colors are NOT allowed)."
    )
    return [
        {
            "name": "guess",
            "description": (
                f"Submit one {length}-peg sequence guess using uppercase color codes {colors}. "
                f"{dup_note} Returns (exact_black, color_only_white) feedback."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "array",
                        "description": (
                            f"Exact list of {length} uppercase color strings from {colors}. "
                            f"{dup_note}"
                        ),
                        "minItems": length,
                        "maxItems": length,
                        "items": {
                            "type": "string",
                            "enum": list(colors),
                        },
                    }
                },
                "required": ["code"],
                "additionalProperties": False,
            },
        }
    ]


class GuessInstance:
    """Stateful per-attempt Guess (Mastermind) GameInstance with hidden-state isolation."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict) or not isinstance(puzzle.witness, dict):
            raise ValueError(f"Guess puzzle {puzzle.id!r} missing payload/witness dict.")
        length = puzzle.payload.get("length")
        colors = puzzle.payload.get("colors")
        allow_duplicates = puzzle.payload.get("allow_duplicates")
        max_guesses = puzzle.payload.get("max_guesses")
        secret_code = puzzle.witness.get("secret_code")
        if (
            not is_int_not_bool(length)
            or colors is None
            or not isinstance(allow_duplicates, bool)
            or not is_int_not_bool(max_guesses)
            or secret_code is None
        ):
            raise ValueError(
                f"Guess puzzle {puzzle.id!r} missing length/colors/allow_duplicates/max_guesses or witness['secret_code']."
            )
        if not isinstance(secret_code, (list, tuple)) or len(secret_code) != length:
            raise ValueError(
                f"Guess puzzle {puzzle.id!r} witness['secret_code'] length does not match payload['length']."
            )

        self._puzzle = puzzle
        self._limits = limits
        self._game = GuessGame(
            secret_code,
            colors=colors,
            allow_duplicates=allow_duplicates,
            max_guesses=max_guesses,
        )
        self._total_steps = 0
        self._tools_template = _build_tools_schema(
            self._game.length,
            self._game.colors,
            self._game.allow_duplicates,
        )

    def system_prompt(self) -> str:
        timeout_minutes = max(1, round(self._limits.max_duration_sec / 60))
        colors = self._game.colors
        color_legend = ", ".join(f"`{c}`={COLOR_NAMES[c]}" for c in colors)
        duplicate_rule = (
            "ARE allowed (colors may appear multiple times in the secret code and guesses)"
            if self._game.allow_duplicates
            else "are NOT allowed (all pegs in the secret code and every guess must be distinct)"
        )
        example = colors[: self._game.length]
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
            length=self._game.length,
            max_idx=self._game.length - 1,
            max_guesses=self._game.max_guesses,
            num_colors=len(colors),
            color_legend=color_legend,
            duplicate_rule=duplicate_rule,
            example_code=example,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        return (
            f"Guesses: {self._game.guesses_used}/{self._game.max_guesses} · "
            f"Remaining: {self._game.remaining_guesses} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        colors_desc = ", ".join(f"{c}={COLOR_NAMES[c]}" for c in self._game.colors)
        dup_note = (
            "Duplicates ALLOWED"
            if self._game.allow_duplicates
            else "Duplicates NOT allowed (all pegs must be distinct)"
        )
        return (
            f"{_GAME_CODE} — {self._game.length} pegs, "
            f"{len(self._game.colors)} colors ({colors_desc}), "
            f"{dup_note}, max {self._game.max_guesses} guesses.\n"
            f"{render_guess_ascii(self._game, reveal_secret=False)}\n"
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
        return build_guess_snapshot(
            self._game,
            total_steps=self._total_steps,
            reveal_secret=reveal_secret,
            anim_hint=anim_hint,
        )

    def _error_outcome(self, msg: str, budget: StepBudget) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{render_guess_ascii(self._game, reveal_secret=False)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
        )

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_terminal():
            return self._error_outcome("Game has already ended.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("invalid tool arguments; expected JSON object.", budget)
        if name != "guess":
            return self._error_outcome(f"Unknown tool {name!r}. Use 'guess'.", budget)

        extra = set(arguments.keys()) - {"code"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for guess: {sorted(extra)}.", budget
            )
        if "code" not in arguments:
            return self._error_outcome("guess requires 'code' list.", budget)

        raw_code = arguments["code"]
        if not isinstance(raw_code, list):
            return self._error_outcome("'code' must be a list of uppercase color strings.", budget)

        try:
            validated_code = validate_code(
                raw_code,
                length=self._game.length,
                colors=self._game.colors,
                allow_duplicates=self._game.allow_duplicates,
            )
        except ValueError as exc:
            return self._error_outcome(str(exc), budget)

        if budget.remaining_steps <= 0:
            return self._error_outcome("no steps remaining in step budget.", budget)

        rec = self._game.submit_guess(validated_code)
        self._total_steps += 1
        black = int(rec["black"])
        white = int(rec["white"])
        row = int(rec["row"])
        code_str = " ".join(rec["code"])
        metrics = {
            "guesses_used": row,
            "black": black,
            "white": white,
        }
        frame = self._current_snapshot(
            reveal_secret=False,
            anim_hint={
                "type": "guess",
                "row": row,
                "code": list(rec["code"]),
                "black": black,
                "white": white,
                "solved": bool(rec["solved"]),
                "failed": bool(rec["failed"]),
            },
        )

        if rec["solved"]:
            return StepOutcome(
                feedback=(
                    f"Solved in {row}/{self._game.max_guesses} guess(es)! "
                    f"Guess #{row}: [{code_str}] -> {black} black (exact), {white} white (color-only) "
                    f"(B:{black} W:{white}).\n"
                    f"{render_guess_ascii(self._game, reveal_secret=False)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=1,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=[frame],
                action_label=f"guess({','.join(rec['code'])} -> B:{black} W:{white} SOLVED)",
                extra_metrics=metrics,
            )

        if rec["failed"]:
            return StepOutcome(
                feedback=(
                    f"Out of guesses ({row}/{self._game.max_guesses})! "
                    f"Guess #{row}: [{code_str}] -> {black} black (exact), {white} white (color-only) "
                    f"(B:{black} W:{white}).\n"
                    f"{render_guess_ascii(self._game, reveal_secret=False)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=1,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.OUT_OF_STEPS,
                frames=[frame],
                action_label=f"guess({','.join(rec['code'])} -> B:{black} W:{white} OUT_OF_STEPS)",
                extra_metrics=metrics,
            )

        return StepOutcome(
            feedback=(
                f"Guess #{row}: [{code_str}] -> {black} black (exact), {white} white (color-only) "
                f"(B:{black} W:{white}). {self._game.remaining_guesses} guess(es) remaining.\n"
                f"{render_guess_ascii(self._game, reveal_secret=False)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=1,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=[frame],
            action_label=f"guess({','.join(rec['code'])} -> B:{black} W:{white})",
            extra_metrics=metrics,
        )

    def render_ascii(self) -> str:
        return render_guess_ascii(self._game, reveal_secret=False)

    def render_rich(self) -> Any:
        return guess_to_rich(self._game, reveal_secret=False)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return self._current_snapshot(reveal_secret=reveal_secret)

    def public_secret_truth(self) -> dict[str, Any] | None:
        return {"secret_code": self._game.secret_code_truth()}


class GuessPlugin:
    """Registered GamePlugin for Guess (Mastermind)."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="guess",
            name="Guess",
            phase=3,
            category="Information Gain & Hypothesis Elimination",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=True,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> GuessInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Guess tier: {puzzle.tier!r}")
        return GuessInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Guess tier: {tier!r}")
        return generate_guess_puzzle(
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
            errors.append(f"Expected game_id 'guess', got {puzzle.game_id!r}.")
        if puzzle.tier not in GUESS_TIER_SPECS:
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

        if "secret_code" in puzzle.payload or "secret" in puzzle.payload:
            errors.append("payload must NOT contain hidden 'secret_code'.")

        exp_len, exp_colors, exp_allow_dup, exp_max_guesses = GUESS_TIER_SPECS[puzzle.tier]
        length = puzzle.payload.get("length")
        colors = puzzle.payload.get("colors")
        allow_dup = puzzle.payload.get("allow_duplicates")
        max_guesses = puzzle.payload.get("max_guesses")
        code_fp = puzzle.payload.get("code_fingerprint")
        raw_secret = puzzle.witness.get("secret_code")

        if (
            not is_int_not_bool(length)
            or length != exp_len
            or colors != list(exp_colors)
            or allow_dup is not exp_allow_dup
            or not is_int_not_bool(max_guesses)
            or max_guesses != exp_max_guesses
        ):
            errors.append(
                f"Tier {puzzle.tier!r} expects (length={exp_len}, colors={list(exp_colors)}, "
                f"allow_duplicates={exp_allow_dup}, max_guesses={exp_max_guesses}), "
                f"got (length={length!r}, colors={colors!r}, allow_duplicates={allow_dup!r}, "
                f"max_guesses={max_guesses!r})."
            )
            return VerifyResult(ok=False, errors=errors, unique=None)

        try:
            secret_code = validate_code(
                raw_secret,
                length=exp_len,
                colors=exp_colors,
                allow_duplicates=exp_allow_dup,
            )
        except ValueError as exc:
            errors.append(f"Invalid witness['secret_code']: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if code_fp != compute_code_fingerprint(secret_code):
            errors.append("payload['code_fingerprint'] mismatch.")

        expected_primary = compute_guess_primary(puzzle.tier, secret_code)
        primary = puzzle.difficulty_metrics.get("primary")
        if primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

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
            if not isinstance(tc, dict) or tc.get("name") != "guess":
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


PLUGIN = GuessPlugin()


def get_plugin() -> GuessPlugin:
    """Return the singleton GuessPlugin instance."""
    return PLUGIN
