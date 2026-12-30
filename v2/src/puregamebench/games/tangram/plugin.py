"""Tangram GamePlugin and GameInstance implementation."""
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
from puregamebench.games._solvers.exact_sqrt2 import format_qsqrt2, polygon_area
from puregamebench.games.tangram.engine import (
    ALL_PIECE_IDS,
    MAX_SUBMITS,
    PIECE_AREAS,
    PIECE_LABELS,
    VALID_ANGLES,
    TangramGame,
    TangramPlacement,
    convex_hull,
    is_int_not_bool,
    normalize_piece_id,
)
from puregamebench.games.tangram.generator import (
    TANGRAM_PRIMARY_BANDS,
    generate_tangram_puzzle,
)
from puregamebench.games.tangram.render import (
    build_tangram_snapshot,
    render_tangram_ascii,
    tangram_to_rich,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 7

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
        max_tool_calls=60,
        max_steps=120,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=60,
        max_steps=120,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("tangram")

_SYSTEM_PROMPT = """\
You are playing {game_code} (exact Q(sqrt(2)) 2D polygon tiling).
Goal: arrange all required pieces so their union covers the exact target silhouette polygon with zero interior overlap, zero protrusion outside the target, and exact total area match.

Canonical Base Pieces (unit scale where full 7-piece square is 4x4, area 16; vertices at angle=0, flipped=false):
- `LT1`, `LT2` (Large Right Triangles, legs 2*s2, hyp 4, area 4): [(0, 0), (4, 0), (2, 2)]
- `MT` (Medium Right Triangle, legs 2, hyp 2*s2, area 2): [(0, 0), (2, 0), (0, 2)]
- `ST1`, `ST2` (Small Right Triangles, legs s2, hyp 2, area 1): [(0, 0), (2, 0), (1, 1)]
- `SQ` (Square, side s2, area 2): [(0, 0), (1, 1), (0, 2), (-1, 1)]
- `PL` (Parallelogram, sides 2 & s2, area 2): [(0, 0), (2, 0), (3, 1), (1, 1)]

Exact Transform Formula:
  world(lx, ly) = translate(x, y) o rotate45(angle // 45) o flip_if_PL(flipped)
1. `flip_if_PL(flipped)`: ONLY `'PL'` may pass `flipped=true`, which reflects `(lx, ly) -> (lx, -ly)` across the local x-axis BEFORE rotation. Passing `flipped=true` for any other piece is strictly rejected.
2. `rotate45(angle // 45)`: counter-clockwise rotation by `angle` degrees (`angle` MUST be an integer multiple of 45 in 0..315: 0, 45, 90, 135, 180, 225, 270, 315). For 45 deg CCW: `(x', y') = ((x - y) * s2/2, (x + y) * s2/2)`.
3. `translate(x, y)`: exact Q(sqrt(2)) coordinates supplied as integers or canonical strings (`"0"`, `"2+s2"`, `"1.5"`, `"-s2"`, `"(1+s2)/2"`). Never pass floating-point numbers or booleans.
Worked example: `PL` with `x="0", y="4", angle=0, flipped=true` reflects `[(0,0),(2,0),(3,1),(1,1)]` to `[(0,0),(2,0),(3,-1),(1,-1)]` and translates to `[(0,4),(2,4),(3,3),(1,3)]`.

Tools & Draft/Submit Rules:
- `place(pieces)`: place or update 1 to {max_batch_size} piece objects `{{id, x, y, angle, flipped?}}` on the working draft canvas. Temporary overlaps or out-of-bounds positions are ALLOWED in the draft so you can iterate freely. Counts 1 step per piece placed/updated.
- `remove(ids)`: remove 1 to {max_batch_size} currently placed pieces from the draft canvas. Counts 1 step per piece removed.
- `submit()`: verify the current draft with exact zero-float Q(sqrt(2)) geometry. Counts 1 step.
  - Up to {max_submits} submit attempts are allowed per puzzle:
  - Passing ends immediately as SOLVED.
  - Attempt 1 or 2 failing returns exact diagnostics (`missing`, `overlaps`, `out_of_bounds`, `area_diff`) so you can revise with `place`/`remove` and resubmit.
  - Failing on attempt {max_submits} ends the level as FAILED_FINAL_ATTEMPT.
- Budget: up to {max_steps} total steps, {max_tool_calls} tool calls, {timeout_minutes} minutes (1 chance)."""

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "place",
        "description": (
            "Place or update 1 to 7 pieces on the working draft canvas using exact "
            "integer or Q(sqrt(2)) string coordinates (e.g. '2+s2', '1.5', '-s2') and 45-degree "
            "CCW angles (0..315). Temporary overlaps and out-of-bounds placements are allowed in "
            "the draft. Only 'PL' may set flipped=true."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pieces": {
                    "type": "array",
                    "description": "Non-empty list of {id, x, y, angle, flipped?} piece placements.",
                    "minItems": 1,
                    "maxItems": _MAX_BATCH_SIZE,
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {
                                "type": "string",
                                "enum": list(ALL_PIECE_IDS),
                                "description": "Piece ID.",
                            },
                            "x": {
                                "anyOf": [{"type": "string"}, {"type": "integer"}],
                                "description": "Exact X translation in Q(sqrt(2)) (int or string like '0', '2+s2', '1.5', '-s2').",
                            },
                            "y": {
                                "anyOf": [{"type": "string"}, {"type": "integer"}],
                                "description": "Exact Y translation in Q(sqrt(2)) (int or string like '0', '2+s2', '1.5', '-s2').",
                            },
                            "angle": {
                                "type": "integer",
                                "enum": list(VALID_ANGLES),
                                "description": "CCW rotation angle in degrees (integer multiple of 45 in 0..315).",
                            },
                            "flipped": {
                                "type": "boolean",
                                "description": "Reflect local (x, y) -> (x, -y) before rotating. ONLY allowed for 'PL'.",
                            },
                        },
                        "required": ["id", "x", "y", "angle"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["pieces"],
            "additionalProperties": False,
        },
    },
    {
        "name": "remove",
        "description": "Remove 1 to 7 currently placed pieces from the working draft canvas.",
        "parameters": {
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "description": "Non-empty list of currently placed piece IDs to remove.",
                    "minItems": 1,
                    "maxItems": _MAX_BATCH_SIZE,
                    "items": {
                        "type": "string",
                        "enum": list(ALL_PIECE_IDS),
                    },
                }
            },
            "required": ["ids"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit",
        "description": (
            "Submit the current draft layout for exact zero-float Q(sqrt(2)) union-coverage "
            "verification. Up to 3 submits allowed; the 3rd failed submit ends the level."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


class TangramInstance:
    """Stateful per-attempt Tangram GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError(f"Tangram puzzle {puzzle.id!r} missing payload dict.")
        pieces = puzzle.payload.get("pieces")
        target = puzzle.payload.get("target")
        if pieces is None or target is None:
            raise ValueError(
                f"Tangram puzzle {puzzle.id!r} payload must contain 'pieces' and 'target'."
            )
        self._puzzle = puzzle
        self._limits = limits
        self._game = TangramGame(pieces, target, max_submits=MAX_SUBMITS)
        self._total_steps = 0

    def system_prompt(self) -> str:
        timeout_minutes = max(1, round(self._limits.max_duration_sec / 60))
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
            max_batch_size=self._limits.max_batch_size,
            max_submits=self._game.max_submits,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        return (
            f"Placed: {len(self._game.draft)}/{len(self._game.required_pieces)} · "
            f"Submits: {self._game.submits_used}/{self._game.max_submits} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        piece_lines = [
            f"  - {pid}: {PIECE_LABELS[pid]}" for pid in self._game.required_pieces
        ]
        target_str = ", ".join(
            f"({format_qsqrt2(x)}, {format_qsqrt2(y)})" for x, y in self._game.target
        )
        return (
            f"{_GAME_CODE} (tier={self._puzzle.tier}):\n"
            f"Required pieces ({len(self._game.required_pieces)}):\n"
            + "\n".join(piece_lines)
            + f"\nTarget polygon vertices (CCW, exact Q(sqrt(2)), area={format_qsqrt2(self._game.target_area)}):\n"
            f"  [{target_str}]\n\n"
            f"{render_tangram_ascii(self._game)}\n"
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
        return build_tangram_snapshot(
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
                f"{render_tangram_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=steps_delta,
            valid=False,
            frames=frames or [],
            action_label=action_label,
        )

    def _validate_place_upfront(
        self, raw_pieces: Any, max_batch: int
    ) -> tuple[list[TangramPlacement] | None, str | None]:
        if not isinstance(raw_pieces, list):
            return None, "'pieces' must be a non-empty list of {id, x, y, angle, flipped?} objects."
        if not raw_pieces:
            return None, "'pieces' must contain at least 1 piece placement."
        if len(raw_pieces) > max_batch:
            return None, f"Too many pieces ({len(raw_pieces)}); max {max_batch} per call."

        seen_ids: set[str] = set()
        validated: list[TangramPlacement] = []
        for idx, item in enumerate(raw_pieces):
            if not isinstance(item, dict):
                return None, f"pieces[{idx}] must be a {{id, x, y, angle, flipped?}} object."
            extra = set(item.keys()) - {"id", "x", "y", "angle", "flipped"}
            if extra:
                return None, f"pieces[{idx}] has unexpected keys: {sorted(extra)}."
            for req in ("id", "x", "y", "angle"):
                if req not in item:
                    return None, f"pieces[{idx}] missing required key {req!r}."

            flipped = item["flipped"] if "flipped" in item else False
            try:
                pl = TangramPlacement.from_raw(
                    item["id"],
                    item["x"],
                    item["y"],
                    item["angle"],
                    flipped=flipped,
                )
            except ValueError as exc:
                return None, f"pieces[{idx}]: {exc}"

            if pl.id not in self._game.required_set:
                return (
                    None,
                    f"pieces[{idx}]: piece {pl.id!r} is not required for this puzzle "
                    f"(required: {list(self._game.required_pieces)}).",
                )
            if pl.id in seen_ids:
                return None, f"Duplicate piece ID {pl.id!r} in place() call."
            seen_ids.add(pl.id)
            validated.append(pl)

        return validated, None

    def _validate_remove_upfront(
        self, raw_ids: Any, max_batch: int
    ) -> tuple[list[str] | None, str | None]:
        if not isinstance(raw_ids, list):
            return None, "'ids' must be a non-empty list of piece ID strings."
        if not raw_ids:
            return None, "'ids' must contain at least 1 piece ID."
        if len(raw_ids) > max_batch:
            return None, f"Too many piece IDs ({len(raw_ids)}); max {max_batch} per call."

        seen_ids: set[str] = set()
        validated: list[str] = []
        for idx, raw_id in enumerate(raw_ids):
            try:
                pid = normalize_piece_id(raw_id)
            except ValueError as exc:
                return None, f"ids[{idx}]: {exc}"
            if pid not in self._game.required_set:
                return (
                    None,
                    f"ids[{idx}]: piece {pid!r} is not part of this puzzle "
                    f"(required: {list(self._game.required_pieces)}).",
                )
            if pid in seen_ids:
                return None, f"Duplicate piece ID {pid!r} in remove() call."
            if pid not in self._game.draft:
                return None, f"ids[{idx}]: piece {pid!r} is not currently placed on the draft."
            seen_ids.add(pid)
            validated.append(pid)

        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_terminal():
            return self._error_outcome("Puzzle has already ended.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("Invalid tool arguments; expected JSON object.", budget)

        max_batch = min(self._limits.max_batch_size, max(1, int(budget.max_batch_size)))

        if name == "place":
            extra = set(arguments.keys()) - {"pieces"}
            if extra:
                return self._error_outcome(
                    f"Unexpected arguments for place: {sorted(extra)}.", budget
                )
            validated, err = self._validate_place_upfront(arguments.get("pieces"), max_batch)
            if err is not None or validated is None:
                return self._error_outcome(err or "Invalid piece placements.", budget)
            if budget.remaining_steps <= 0:
                return self._error_outcome("No steps remaining in step budget.", budget)

            limit = min(len(validated), budget.remaining_steps)
            batch = validated[:limit]
            changed = self._game.place_pieces(batch)
            executed = len(changed)
            self._total_steps += executed

            status = self._game.draft_status()
            notes: list[str] = []
            if status["overlaps"]:
                notes.append(f"draft overlaps={status['overlaps']}")
            if status["out_of_bounds"]:
                notes.append(f"draft out_of_bounds={status['out_of_bounds']}")
            if status["missing"]:
                notes.append(f"unplaced={status['missing']}")
            note_str = f" ({'; '.join(notes)})" if notes else " (draft clean; ready to submit)"
            cap_note = (
                f" [step budget capped: {executed}/{len(validated)} placed]"
                if executed < len(validated)
                else ""
            )

            frame = self._current_snapshot(
                anim_hint={"type": "place", "pieces": list(changed)}
            )
            return StepOutcome(
                feedback=(
                    f"Placed/updated {executed} piece(s): {', '.join(changed)}{cap_note}{note_str}.\n"
                    f"{render_tangram_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[frame],
                action_label=f"place({','.join(changed)})",
            )

        if name == "remove":
            extra = set(arguments.keys()) - {"ids"}
            if extra:
                return self._error_outcome(
                    f"Unexpected arguments for remove: {sorted(extra)}.", budget
                )
            validated_ids, err = self._validate_remove_upfront(arguments.get("ids"), max_batch)
            if err is not None or validated_ids is None:
                return self._error_outcome(err or "Invalid piece IDs.", budget)
            if budget.remaining_steps <= 0:
                return self._error_outcome("No steps remaining in step budget.", budget)

            limit = min(len(validated_ids), budget.remaining_steps)
            removed = self._game.remove_pieces(validated_ids[:limit])
            executed = len(removed)
            self._total_steps += executed
            cap_note = (
                f" [step budget capped: {executed}/{len(validated_ids)} removed]"
                if executed < len(validated_ids)
                else ""
            )
            frame = self._current_snapshot(
                anim_hint={"type": "remove", "pieces": list(removed)}
            )
            return StepOutcome(
                feedback=(
                    f"Removed {executed} piece(s): {', '.join(removed)}{cap_note}.\n"
                    f"{render_tangram_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[frame],
                action_label=f"remove({','.join(removed)})",
            )

        if name == "submit":
            extra = set(arguments.keys())
            if extra:
                return self._error_outcome(
                    f"Unexpected arguments for submit: {sorted(extra)}.", budget
                )
            if budget.remaining_steps <= 0:
                return self._error_outcome("No steps remaining in step budget.", budget)
            if self._game.submits_used >= self._game.max_submits:
                return self._error_outcome("No submit attempts remaining.", budget)

            passed, diag = self._game.submit_attempt()
            self._total_steps += 1
            attempt_no = self._game.submits_used

            if passed:
                frame = self._current_snapshot(
                    anim_hint={"type": "submit_pass", "submits_used": attempt_no}
                )
                return StepOutcome(
                    feedback=(
                        f"Solved on submit attempt {attempt_no}/{self._game.max_submits}! "
                        "Exact Q(sqrt(2)) union matches target silhouette with zero overlaps.\n"
                        f"{render_tangram_ascii(self._game)}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=1,
                    valid=True,
                    chance_reset=False,
                    terminal=TerminalReason.SOLVED,
                    frames=[frame],
                    action_label=f"submit(attempt={attempt_no}, solved)",
                )

            area_diff_str = format_qsqrt2(diag["area_diff"])
            diag_parts = [
                f"missing={diag['missing']}",
                f"overlaps={[list(pair) for pair in diag['overlaps']]}",
                f"out_of_bounds={diag['out_of_bounds']}",
                f"area_diff={area_diff_str}",
            ]
            diag_text = ", ".join(diag_parts)
            frame = self._current_snapshot(
                anim_hint={
                    "type": "submit_fail",
                    "submits_used": attempt_no,
                    "missing": list(diag["missing"]),
                    "overlaps": [list(pair) for pair in diag["overlaps"]],
                    "out_of_bounds": list(diag["out_of_bounds"]),
                    "area_diff": area_diff_str,
                }
            )
            if self._game.failed:
                return StepOutcome(
                    feedback=(
                        f"Submit attempt {attempt_no}/{self._game.max_submits} failed ({diag_text}). "
                        "No submit attempts remain.\n"
                        f"{render_tangram_ascii(self._game)}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=1,
                    valid=True,
                    chance_reset=False,
                    terminal=TerminalReason.FAILED_FINAL_ATTEMPT,
                    frames=[frame],
                    action_label=f"submit(attempt={attempt_no}, failed_final)",
                )

            left = self._game.max_submits - attempt_no
            return StepOutcome(
                feedback=(
                    f"Submit attempt {attempt_no}/{self._game.max_submits} failed ({diag_text}). "
                    f"{left} submit attempt(s) remaining—revise your draft with place()/remove() and resubmit.\n"
                    f"{render_tangram_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=1,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[frame],
                action_label=f"submit(attempt={attempt_no}, retry)",
            )

        return self._error_outcome(
            f"Unknown tool {name!r}. Use 'place', 'remove', or 'submit'.", budget
        )

    def render_ascii(self) -> str:
        return render_tangram_ascii(self._game)

    def render_rich(self) -> Any:
        return tangram_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class TangramPlugin:
    """Registered GamePlugin for 3-tier exact Q(sqrt(2)) Tangram."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="tangram",
            name="Tangram",
            phase=2,
            category="Discrete 2D Geometry",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> TangramInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Tangram tier: {puzzle.tier!r}")
        return TangramInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        if tier not in self.meta.default_limits:
            raise ValueError(f"Unsupported Tangram tier: {tier!r}")
        return generate_tangram_puzzle(
            tier,
            rng,
            index,
            rules_version=self.meta.rules_version,
            deadline_mono=deadline_mono,
        )

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        errors: list[str] = []
        if puzzle.game_id != self.meta.id:
            errors.append(f"Expected game_id 'tangram', got {puzzle.game_id!r}.")
        if puzzle.tier not in TANGRAM_PRIMARY_BANDS:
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

        raw_pieces = puzzle.payload.get("pieces")
        raw_target = puzzle.payload.get("target")
        try:
            game = TangramGame(raw_pieces, raw_target)  # type: ignore[arg-type]
        except ValueError as exc:
            errors.append(f"Invalid Tangram payload: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        # Tier structural constraints (Spec D16)
        n_pieces = len(game.required_pieces)
        if puzzle.tier == "easy":
            if not (4 <= n_pieces <= 5):
                errors.append(f"Easy tier requires 4..5 pieces, got {n_pieces}.")
        else:
            if n_pieces != 7 or game.required_set != frozenset(ALL_PIECE_IDS):
                errors.append(f"{puzzle.tier} tier requires all 7 pieces, got {list(game.required_pieces)}.")

        hull_area = polygon_area(convex_hull(game.target))
        if puzzle.tier == "medium":
            if len(game.target) < 7 or not (game.target_area * 20 < hull_area * 17):
                errors.append(
                    "Medium tier requires multi-corner concave target (vertices >= 7 and convexity < 0.85)."
                )
        elif puzzle.tier == "hard":
            if len(game.target) > 6 and game.target_area * 20 < hull_area * 17:
                errors.append(
                    "Hard tier requires compact/near-convex target (vertices <= 6 or convexity >= 0.85)."
                )

        lo, hi = TANGRAM_PRIMARY_BANDS[puzzle.tier]
        primary = (
            puzzle.difficulty_metrics.get("primary")
            if isinstance(puzzle.difficulty_metrics, dict)
            else None
        )
        if not is_int_not_bool(primary) or not (lo <= primary <= hi):
            errors.append(
                f"difficulty_metrics['primary']={primary!r} outside {puzzle.tier} band {lo}..{hi}."
            )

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
            if not isinstance(tc, dict) or not isinstance(tc.get("name"), str):
                errors.append(f"witness tool_calls[{idx}] missing tool name.")
                break
            args = tc.get("arguments")
            if args is None:
                args = {}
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


PLUGIN = TangramPlugin()


def get_plugin() -> TangramPlugin:
    """Return the singleton TangramPlugin instance."""
    return PLUGIN
