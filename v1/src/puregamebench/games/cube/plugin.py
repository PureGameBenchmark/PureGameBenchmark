"""Rubik's Cube GamePlugin and GameInstance implementation."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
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
from puregamebench.games.cube.engine import (
    FACES,
    CubeGame,
    has_redundant_moves,
    is_valid_move,
)
from puregamebench.games.cube.generator import (
    CUBE_TIER_SPECS,
    exact_distance_2x2,
    generate_cube_puzzle,
    min_distance_gt_3_3x3,
    primary_metric,
)
from puregamebench.games.cube.render import (
    build_cube_snapshot,
    cube_to_rich,
    format_cube_moves,
    make_rotate_hint,
)

_RULES_VERSION = "1.0"

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=40,
        max_steps=100,
        max_batch_size=20,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=60,
        max_steps=200,
        max_batch_size=20,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=60,
        max_steps=200,
        max_batch_size=20,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("cube")

_SYSTEM_PROMPT_2 = """\
You are playing {game_code} (2×2×2). The goal is to make each of the six faces a single color.
Solve freely from the supplied state. There is no prescribed method or intermediate objective. Only full restoration counts.
State format: the six faces U R F D L B, each with 4 cells written as 2 rows (rows separated by " / "), each row left to right, all as seen looking straight at the face from outside. The top edge of U touches B, the top edge of D touches F, and the top edge of F, R, B and L touches U. Each letter is the color of that sticker, using U R F D L B for the six colors (colors, not positions). A 2×2 has no center pieces and no fixed reference: it counts as solved as soon as each of the six faces is a single color, whichever color ends up on which face.
Neighbors of each face (up/down/left/right): U:B/F/L/R  R:U/D/F/B  F:U/D/L/R  D:F/B/L/R  L:U/D/B/F  B:U/D/R/L.
The 4 cells of each face are numbered 1–4, row by row, left to right (row 1: 1 2; row 2: 3 4).
Move notation: U R F D L B turn that face 90° clockwise as seen from outside; a trailing ' means 90° counterclockwise and a trailing 2 means 180°. Every move, 180° included, counts as 1 move. Whole-puzzle rotations are not allowed.
Use the apply_moves tool to make moves (space-separated, at most {max_batch_size} per call); it returns the full state after the moves. You may call it as many times as you like, observing and adjusting as you go, until {game_code} is solved.
Limits: at most {max_steps} moves, {max_tool_calls} tool calls, and {timeout_minutes} minutes for the entire attempt. Generated tokens (reasoning included) are recorded for statistics only, with no cumulative token limit. Invalid calls consume a call and apply no moves. No reset is available. Full restoration ends the attempt immediately, including within a batch; the remaining suffix is not executed. No final submission is required. Every attempt counts; partial structures earn no points."""

_SYSTEM_PROMPT_3 = """\
You are playing {game_code} (3×3×3). The goal is to make each of the six faces a single color.
Solve freely from the supplied state. There is no prescribed method or intermediate objective. Only full restoration counts.
State format: the six faces U R F D L B, each with 9 cells written as 3 rows (rows separated by " / "), each row left to right, all as seen looking straight at the face from outside. The top edge of U touches B, the top edge of D touches F, and the top edge of F, R, B and L touches U. Each letter says which face's center color that sticker has (a color, not a position); center pieces never move.
Neighbors of each face (up/down/left/right): U:B/F/L/R  R:U/D/F/B  F:U/D/L/R  D:F/B/L/R  L:U/D/B/F  B:U/D/R/L.
The 9 cells of each face are numbered 1–9, row by row, left to right (row 1: 1 2 3; row 2: 4 5 6; row 3: 7 8 9); the center is 5.
Move notation: U R F D L B turn that face 90° clockwise as seen from outside; a trailing ' means 90° counterclockwise and a trailing 2 means 180°. Every move, 180° included, counts as 1 move. Whole-puzzle rotations and middle-layer turns are not allowed.
Use the apply_moves tool to make moves (space-separated, at most {max_batch_size} per call); it returns the full state after the moves. You may call it as many times as you like, observing and adjusting as you go, until {game_code} is solved.
Limits: at most {max_steps} moves, {max_tool_calls} tool calls, and {timeout_minutes} minutes for the entire attempt. Generated tokens (reasoning included) are recorded for statistics only, with no cumulative token limit. Invalid calls consume a call and apply no moves. No reset is available. Full restoration ends the attempt immediately, including within a batch; the remaining suffix is not executed. No final submission is required. Every attempt counts; partial structures earn no points."""

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "apply_moves",
        "description": (
            f"Apply {_GAME_CODE} moves in order and return the resulting state. "
            "moves is a space-separated list of moves, e.g. \"R U R' U'\", "
            "at most 20 per call."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "moves": {
                    "type": "string",
                    "description": (
                        "Space-separated face turns from U, R, F, D, L, B with "
                        "optional ' or 2 suffix, at most 20 per call."
                    ),
                }
            },
            "required": ["moves"],
        },
    }
]


class CubeInstance:
    """Stateful per-attempt Rubik's Cube GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        raw_size = puzzle.payload.get("size")
        if not isinstance(raw_size, int) or isinstance(raw_size, bool) or raw_size not in (2, 3):
            raise ValueError(
                f"Cube puzzle {puzzle.id!r} invalid payload['size']={raw_size!r}; expected 2 or 3."
            )
        raw_state = puzzle.payload.get("state")
        if not isinstance(raw_state, str):
            raise ValueError(f"Cube puzzle {puzzle.id!r} missing string payload['state'].")

        self._puzzle = puzzle
        self._limits = limits
        self._size = raw_size
        self._game = CubeGame(size=raw_size)
        self._game.load_state(raw_state)
        self._moves_used = 0

    def system_prompt(self) -> str:
        tmpl = _SYSTEM_PROMPT_2 if self._size == 2 else _SYSTEM_PROMPT_3
        timeout_minutes = max(1, round(self._limits.max_duration_sec / 60))
        return tmpl.format(
            game_code=_GAME_CODE,
            max_batch_size=self._limits.max_batch_size,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        solved = "yes" if self._game.is_solved() else "no"
        return (
            f"Solved: {solved}. "
            f"Moves used: {self._moves_used}/{self._limits.max_steps}. "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"Current state of {_GAME_CODE}:\n"
            f"{self._game.render()}\n"
            f"{self._status_line(self._limits.max_tool_calls)}\n"
            "Please begin."
        )

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return copy.deepcopy(_TOOLS_SCHEMA)

    def _current_snapshot(
        self, *, anim_hint: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return build_cube_snapshot(
            self._game,
            moves_used=self._moves_used,
            max_moves=self._limits.max_steps,
            anim_hint=anim_hint,
        )

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if not isinstance(arguments, dict):
            return StepOutcome(
                feedback=(
                    "Error: invalid tool arguments; expected JSON object.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        if name != "apply_moves":
            return StepOutcome(
                feedback=(
                    f"Unknown tool: {name}. Please use apply_moves.\n"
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
                    "Error: 'moves' must be a space-separated string.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        tokens = moves_raw.split()
        if not tokens:
            return StepOutcome(
                feedback=(
                    "Error: no moves provided. Submit 1 to 20 space-separated moves.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        if len(tokens) > budget.max_batch_size:
            return StepOutcome(
                feedback=(
                    f"Error: too many moves ({len(tokens)}), "
                    f"at most {budget.max_batch_size} per call.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        for token in tokens:
            if not is_valid_move(token, self._size, allow_extended=False):
                if token and token[0] in "MESxyz":
                    err = "Middle-layer and whole-puzzle rotations are not allowed."
                else:
                    err = f"Invalid move token: {token!r}"
                return StepOutcome(
                    feedback=f"Error: {err}\n{self._status_line(budget.remaining_calls)}",
                    steps_delta=0,
                    valid=False,
                )

        if budget.remaining_steps <= 0:
            return StepOutcome(
                feedback=(
                    "Error: no moves remaining in step budget.\n"
                    f"{self._game.render()}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=False,
            )

        limit = min(len(tokens), budget.remaining_steps)
        executed = 0
        frames: list[dict[str, Any]] = []
        for idx, token in enumerate(tokens[:limit], start=1):
            self._game.step_token(token, allow_extended=False)
            executed += 1
            self._moves_used += 1
            frames.append(
                self._current_snapshot(
                    anim_hint=make_rotate_hint(
                        token,
                        self._size,
                        step_index=idx,
                        total_batch_steps=limit,
                    )
                )
            )
            if self._game.is_solved():
                break

        executed_str = " ".join(tokens[:executed])
        action_label = f"apply_moves({format_cube_moves(executed_str)})"

        if self._game.is_solved():
            return StepOutcome(
                feedback=(
                    f"{self._game.render()}\n"
                    "Solved!\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=frames,
                action_label=action_label,
            )

        suffix = ""
        if executed < len(tokens):
            suffix = f" (move limit reached; only the first {executed} were applied)"
        plural = "s" if executed != 1 else ""
        return StepOutcome(
            feedback=(
                f"Applied {executed} move{plural}{suffix}.\n"
                f"{self._game.render()}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=executed,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=action_label,
        )

    def render_ascii(self) -> str:
        return self._game.render()

    def render_rich(self) -> Any:
        return cube_to_rich(self._game.render())

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class CubePlugin:
    """Registered GamePlugin for 2x2 and 3x3 Rubik's Cube."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="cube",
            name="Rubik's Cube",
            phase=1,
            category="spatial_group_theory",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> CubeInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Cube tier: {puzzle.tier!r}")
        return CubeInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Cube tier: {tier!r}")
        return generate_cube_puzzle(
            tier,
            rng,
            index,
            rules_version=self.meta.rules_version,
            max_batch_size=limits.max_batch_size,
            deadline_mono=deadline_mono,
        )

    def filter_puzzles(
        self,
        puzzles: Sequence[PuzzleSpec],
        game_opts: dict[str, str],
    ) -> list[PuzzleSpec]:
        """Filter cube puzzles by ``--game-opt size=2|3`` (or legacy ``mode=2|3``)."""
        if "size" in game_opts:
            raw_size = str(game_opts["size"]).strip()
        elif "mode" in game_opts:
            raw_size = str(game_opts["mode"]).strip()
        else:
            return list(puzzles)

        if raw_size not in ("2", "3"):
            return []
        want_size = int(raw_size)
        return [p for p in puzzles if p.payload.get("size") == want_size]

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        errors: list[str] = []
        if puzzle.game_id != self.meta.id:
            errors.append(f"Expected game_id 'cube', got {puzzle.game_id!r}.")
        if puzzle.tier not in CUBE_TIER_SPECS:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        expected_size, depth_min, depth_max = CUBE_TIER_SPECS[puzzle.tier]
        size = puzzle.payload.get("size")
        if not isinstance(size, int) or isinstance(size, bool) or size != expected_size:
            errors.append(
                f"Tier {puzzle.tier!r} requires payload['size'] == {expected_size}, got {size!r}."
            )
            return VerifyResult(ok=False, errors=errors)

        state_str = puzzle.payload.get("state")
        expected_len = 6 * size * size
        if not isinstance(state_str, str) or len(state_str) != expected_len:
            errors.append(
                f"payload['state'] must be a string of length {expected_len}."
            )
            return VerifyResult(ok=False, errors=errors)
        if any(ch not in FACES for ch in state_str):
            errors.append("payload['state'] contains invalid color character.")
            return VerifyResult(ok=False, errors=errors)

        counts = Counter(state_str)
        if any(counts.get(f, 0) != size * size for f in FACES):
            errors.append(
                f"payload['state'] must have exactly {size * size} stickers of each color."
            )
        if size == 3:
            for idx, face in enumerate(FACES):
                center = state_str[idx * 9 + 4]
                if center != face:
                    errors.append(
                        f"3x3 face {face} center sticker must be {face!r}, got {center!r}."
                    )

        if errors:
            return VerifyResult(ok=False, errors=errors)

        game = CubeGame(size=size)
        game.load_state(state_str)
        if game.is_solved():
            errors.append("Initial cube state must not already be solved.")

        depth = puzzle.difficulty_metrics.get("depth")
        primary = puzzle.difficulty_metrics.get("primary")
        dm_size = puzzle.difficulty_metrics.get("size")
        if dm_size != size:
            errors.append(
                f"difficulty_metrics['size']={dm_size!r} != payload['size']={size!r}."
            )
        if (
            not isinstance(depth, int)
            or isinstance(depth, bool)
            or not (depth_min <= depth <= depth_max)
        ):
            errors.append(
                f"difficulty_metrics['depth']={depth!r} outside {puzzle.tier} band {depth_min}..{depth_max}."
            )
        elif primary != primary_metric(size, depth):
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {primary_metric(size, depth)}."
            )

        if size == 2:
            exact_d = exact_distance_2x2(state_str)
            if exact_d is None or not (depth_min <= exact_d <= depth_max):
                errors.append(
                    f"2x2 exact BFS distance {exact_d!r} outside {depth_min}..{depth_max}."
                )
            elif isinstance(depth, int) and exact_d != depth:
                errors.append(
                    f"2x2 exact BFS distance {exact_d} != difficulty_metrics['depth'] {depth}."
                )
            claimed_exact = puzzle.difficulty_metrics.get("exact_distance")
            if claimed_exact is not None and claimed_exact != exact_d:
                errors.append(
                    f"difficulty_metrics['exact_distance']={claimed_exact!r} != {exact_d!r}."
                )
        else:
            if not min_distance_gt_3_3x3(state_str):
                errors.append("3x3 state collapsed to distance <= 3.")

        tool_calls = (
            puzzle.witness.get("tool_calls") if isinstance(puzzle.witness, dict) else None
        )
        if not isinstance(tool_calls, list) or not tool_calls:
            errors.append("witness['tool_calls'] must be a non-empty list.")
            return VerifyResult(ok=False, errors=errors)

        limits = self.meta.default_limits[puzzle.tier]
        if len(tool_calls) > limits.max_tool_calls:
            errors.append(
                f"witness tool_calls count ({len(tool_calls)}) exceeds max_tool_calls ({limits.max_tool_calls})."
            )

        all_tokens: list[str] = []
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or tc.get("name") != "apply_moves":
                errors.append(f"witness tool_calls[{idx}] must call 'apply_moves'.")
                break
            args = tc.get("arguments")
            moves_str = args.get("moves") if isinstance(args, dict) else None
            if not isinstance(moves_str, str) or not moves_str.strip():
                errors.append(f"witness tool_calls[{idx}] missing non-empty 'moves'.")
                break
            tokens = moves_str.split()
            if len(tokens) > limits.max_batch_size:
                errors.append(
                    f"witness tool_calls[{idx}] exceeds max_batch_size={limits.max_batch_size}."
                )
                break
            if any(not is_valid_move(tok, size, allow_extended=False) for tok in tokens):
                errors.append(f"witness tool_calls[{idx}] contains invalid move token.")
                break
            res = game.apply_moves(moves_str, allow_extended=False)
            if res.error is not None or res.moves_executed != len(tokens):
                errors.append(
                    f"witness tool_calls[{idx}] failed or stopped early (error={res.error!r}, executed={res.moves_executed}/{len(tokens)})."
                )
                break
            all_tokens.extend(tokens)

        if not errors:
            if has_redundant_moves(all_tokens):
                errors.append("witness contains redundant same-face or canceling same-axis moves.")
            if not game.is_solved():
                errors.append("witness did not reach solved state.")
            elif len(all_tokens) > limits.max_steps:
                errors.append(
                    f"witness moves ({len(all_tokens)}) exceed tier max_steps ({limits.max_steps})."
                )
            elif isinstance(depth, int) and len(all_tokens) != depth:
                errors.append(
                    f"witness moves ({len(all_tokens)}) != difficulty_metrics['depth'] ({depth})."
                )

        return VerifyResult(ok=not errors, errors=errors)


PLUGIN = CubePlugin()


def get_plugin() -> CubePlugin:
    """Return the singleton CubePlugin instance."""
    return PLUGIN
