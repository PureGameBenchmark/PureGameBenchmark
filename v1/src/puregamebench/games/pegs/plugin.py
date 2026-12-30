"""Pegs (Peg Solitaire) GamePlugin and GameInstance implementation."""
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
from puregamebench.games.pegs.engine import (
    CELL_VOID,
    DIRECTIONS,
    PegsGame,
    is_int_not_bool,
)
from puregamebench.games.pegs.generator import (
    BOARD_VARIANTS,
    PEGS_TIER_SPECS,
    compute_pegs_primary,
    generate_pegs_puzzle,
    make_variant_grid,
)
from puregamebench.games.pegs.render import (
    build_pegs_snapshot,
    pegs_to_rich,
    render_pegs_ascii,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 35

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=20,
        max_steps=15,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=35,
        max_steps=25,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=50,
        max_steps=40,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("pegs")

_SYSTEM_PROMPT = """\
You are playing {game_code} (a {rows}×{cols} board puzzle).
Goal: finish with EXACTLY 1 peg remaining on the board, resting on the target hole `[{target_r}, {target_c}]`.

Board & Legend:
- Coordinates are 0-indexed `[r, c]` with `[0, 0]` at top-left (`0 <= r <= {max_r}`, `0 <= c <= {max_c}`).
- `o` = occupied peg, `.` = empty hole, `T` = empty target hole, `O` = peg currently on target hole, space = void (outside wall / non-playable).
- Every legal jump removes 1 peg, so a puzzle starting with {initial_pegs} pegs requires exactly {required_jumps} jumps.

Jump Rules & Tool:
- `jump(moves)`: execute 1..{max_batch_size} sequential orthogonal peg jumps `{{r, c, dir}}`.
  - `dir` MUST be strict uppercase `'U'` (-row), `'D'` (+row), `'L'` (-col), or `'R'` (+col); diagonal or lowercase directions are rejected.
  - A jump from `(r, c)` in `dir` is legal iff `(r, c)` has a peg, the adjacent cell `(r + dr, c + dc)` has a peg, and the landing cell `(r + 2*dr, c + 2*dc)` is an empty playable hole (not void, not occupied, in bounds).
  - Batch execution is pre-simulated atomically up to remaining step budget: if any executed move is illegal, the entire call is rejected with zero board changes.
  - Execution stops immediately upon reaching SOLVED (1 peg at target) or DEADLOCK (0 legal jumps remaining while not solved).

Limits: {max_steps} total steps, {max_tool_calls} tool calls, {timeout_minutes} minutes (1 chance; no reset)."""


def _build_tools_schema(max_r: int, max_c: int, max_batch: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "jump",
            "description": (
                f"Execute 1..{max_batch} sequential orthogonal peg jumps {{r, c, dir}}. "
                "A peg at (r, c) jumps over an adjacent peg in strict uppercase dir "
                "('U', 'D', 'L', or 'R') into an empty playable hole 2 cells away, "
                "removing the jumped-over peg. Atomic pre-simulation rejects illegal batches "
                "with zero board changes; stops immediately on SOLVED or DEADLOCK."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "moves": {
                        "type": "array",
                        "description": (
                            f"Non-empty list of 1..{max_batch} sequential {{r, c, dir}} jump objects."
                        ),
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": {
                            "type": "object",
                            "properties": {
                                "r": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": max_r,
                                    "description": f"0-indexed row of jumping peg (0..{max_r}).",
                                },
                                "c": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": max_c,
                                    "description": f"0-indexed column of jumping peg (0..{max_c}).",
                                },
                                "dir": {
                                    "type": "string",
                                    "enum": ["U", "D", "L", "R"],
                                    "description": "Strict uppercase orthogonal direction: U, D, L, or R.",
                                },
                            },
                            "required": ["r", "c", "dir"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["moves"],
                "additionalProperties": False,
            },
        }
    ]


class PegsInstance:
    """Stateful per-attempt Peg Solitaire GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError(f"Pegs puzzle {puzzle.id!r} missing payload dict.")
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        grid = puzzle.payload.get("grid")
        target = puzzle.payload.get("target")
        variant = puzzle.payload.get("variant", "custom")
        if rows is None or cols is None or grid is None or target is None:
            raise ValueError(
                f"Pegs puzzle {puzzle.id!r} missing rows/cols/grid/target."
            )
        self._puzzle = puzzle
        self._limits = limits
        self._game = PegsGame(rows, cols, grid, target, variant=variant)
        self._total_steps = 0
        self._tools_template = _build_tools_schema(
            self._game.rows - 1,
            self._game.cols - 1,
            limits.max_batch_size,
        )

    def system_prompt(self) -> str:
        timeout_minutes = max(1, round(self._limits.max_duration_sec / 60))
        tr, tc = self._game.target
        init_pegs = self._game.initial_peg_count
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
            rows=self._game.rows,
            cols=self._game.cols,
            target_r=tr,
            target_c=tc,
            max_r=self._game.rows - 1,
            max_c=self._game.cols - 1,
            initial_pegs=init_pegs,
            required_jumps=max(0, init_pegs - 1),
            max_batch_size=self._limits.max_batch_size,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        tr, tc = self._game.target
        return (
            f"Pegs: {self._game.peg_count()}/{self._game.initial_peg_count} · "
            f"Target: [{tr}, {tc}] · "
            f"Legal moves: {len(self._game.legal_moves())} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        tr, tc = self._game.target
        return (
            f"{_GAME_CODE} ({self._game.rows}×{self._game.cols}) — "
            f"Target hole: [{tr}, {tc}].\n"
            f"{render_pegs_ascii(self._game)}\n"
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
        return build_pegs_snapshot(
            self._game,
            total_steps=self._total_steps,
            anim_hint=anim_hint,
        )

    def _error_outcome(self, msg: str, budget: StepBudget) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{render_pegs_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
        )

    def _validate_moves_schema(
        self, moves_raw: Any, max_batch: int
    ) -> tuple[list[tuple[int, int, str]] | None, str | None]:
        if not isinstance(moves_raw, list):
            return None, "'moves' must be a non-empty list of {r, c, dir} objects."
        if not moves_raw:
            return None, "'moves' must contain at least 1 jump move."
        if len(moves_raw) > max_batch:
            return None, f"Too many moves ({len(moves_raw)}); max {max_batch} per call."

        validated: list[tuple[int, int, str]] = []
        for idx, item in enumerate(moves_raw):
            if not isinstance(item, dict):
                return None, f"moves[{idx}] must be a {{r, c, dir}} object."
            extra = set(item.keys()) - {"r", "c", "dir"}
            if extra:
                return None, f"moves[{idx}] has unexpected keys: {sorted(extra)}."
            if "r" not in item or "c" not in item or "dir" not in item:
                return None, f"moves[{idx}] must contain 'r', 'c', and 'dir'."

            r_val, c_val = item["r"], item["c"]
            coord_err = self._game.validate_cell_coords(r_val, c_val)
            if coord_err is not None:
                return None, f"moves[{idx}]: {coord_err}"

            dir_val = item["dir"]
            if not isinstance(dir_val, str) or dir_val not in DIRECTIONS:
                return (
                    None,
                    f"moves[{idx}].dir={dir_val!r} must be strict uppercase 'U', 'D', 'L', or 'R'.",
                )

            validated.append((int(r_val), int(c_val), dir_val))

        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if self._game.is_deadlock():
            return self._error_outcome("Puzzle is already in deadlock.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("Invalid tool arguments; expected JSON object.", budget)
        if name != "jump":
            return self._error_outcome(f"Unknown tool {name!r}. Use 'jump'.", budget)

        extra = set(arguments.keys()) - {"moves"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for jump: {sorted(extra)}.", budget
            )

        if not is_int_not_bool(budget.max_batch_size) or budget.max_batch_size < 1:
            return self._error_outcome("Batch size budget must be >= 1.", budget)
        max_batch = min(self._limits.max_batch_size, int(budget.max_batch_size))

        validated, err = self._validate_moves_schema(arguments.get("moves"), max_batch)
        if err is not None or validated is None:
            return self._error_outcome(err or "invalid moves", budget)
        if not is_int_not_bool(budget.remaining_steps) or budget.remaining_steps <= 0:
            return self._error_outcome("No steps remaining in step budget.", budget)

        # Atomic pre-simulation up to remaining_steps, stopping on SOLVED or DEADLOCK
        limit = min(len(validated), int(budget.remaining_steps))
        sim = self._game.copy()
        exec_count = 0
        for idx, (r, c, d) in enumerate(validated[:limit]):
            jump_err = sim.validate_jump(r, c, d)
            if jump_err is not None:
                return self._error_outcome(
                    f"move[{idx}] ({r}, {c}, {d!r}): {jump_err}",
                    budget,
                )
            sim.apply_jump(r, c, d)
            exec_count += 1
            if sim.is_solved() or sim.is_deadlock():
                break

        budget_stopped = (
            len(validated) > int(budget.remaining_steps)
            and exec_count == limit
            and not sim.is_solved()
            and not sim.is_deadlock()
        )

        # Commit validated move sequence to live game state and emit 1 frame per jump
        frames: list[dict[str, Any]] = []
        summaries: list[str] = []
        for r, c, d in validated[:exec_count]:
            (sr, sc), (mr, mc), (er, ec) = self._game.apply_jump(r, c, d)
            self._total_steps += 1
            summaries.append(f"({sr},{sc}):{d}")
            frames.append(
                self._current_snapshot(
                    anim_hint={
                        "type": "jump",
                        "moves": [
                            {
                                "from": [sr, sc],
                                "over": [mr, mc],
                                "to": [er, ec],
                                "dir": d,
                            }
                        ],
                    }
                )
            )

        action_label = f"jump({exec_count} move{'s' if exec_count != 1 else ''})"

        if self._game.is_solved():
            tr, tc = self._game.target
            return StepOutcome(
                feedback=(
                    f"Solved! Executed {exec_count} jump(s) ({'; '.join(summaries)}) "
                    f"with final peg at target [{tr}, {tc}].\n"
                    f"{render_pegs_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=exec_count,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=frames,
                action_label=action_label,
            )

        if self._game.is_deadlock():
            tr, tc = self._game.target
            pegs_left = self._game.peg_count()
            reason_detail = (
                f"Only 1 peg remains, stranded off target [{tr}, {tc}]."
                if pegs_left == 1
                else f"{pegs_left} pegs remain with 0 legal jumps."
            )
            return StepOutcome(
                feedback=(
                    f"Deadlock after {exec_count} jump(s) ({'; '.join(summaries)})! "
                    f"{reason_detail}\n"
                    f"{render_pegs_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=exec_count,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.DEADLOCK,
                frames=frames,
                action_label=action_label,
            )

        suffix = (
            f" (step budget reached; executed first {exec_count} of {len(validated)})"
            if budget_stopped
            else ""
        )
        return StepOutcome(
            feedback=(
                f"Executed {exec_count} jump(s){suffix}: {'; '.join(summaries)}.\n"
                f"{render_pegs_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=exec_count,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=action_label,
        )

    def render_ascii(self) -> str:
        return render_pegs_ascii(self._game)

    def render_rich(self) -> Any:
        return pegs_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


def _validate_tier_shape(tier: Tier, game: PegsGame) -> str | None:
    spec = PEGS_TIER_SPECS[tier]
    expected_dims = spec["dims"]
    if (game.rows, game.cols) != expected_dims:
        return f"Tier {tier!r} expects {expected_dims[0]}x{expected_dims[1]}, got {game.rows}x{game.cols}."
    if game.variant not in spec["variants"]:
        return f"Tier {tier!r} expects variant in {spec['variants']}, got {game.variant!r}."
    if game.variant in BOARD_VARIANTS:
        template = make_variant_grid(game.variant)
        grid = game.grid_copy()
        for r in range(game.rows):
            for c in range(game.cols):
                is_void_tmpl = template[r][c] == CELL_VOID
                is_void_actual = grid[r][c] == CELL_VOID
                if is_void_tmpl != is_void_actual:
                    return (
                        f"Board void mask mismatch for variant {game.variant!r} at ({r}, {c})."
                    )
    return None


class PegsPlugin:
    """Registered GamePlugin for Peg Solitaire (pegs)."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="pegs",
            name="Pegs",
            phase=4,
            category="Combinatorial Solitaire & State-Space Search",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> PegsInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Pegs tier: {puzzle.tier!r}")
        return PegsInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Pegs tier: {tier!r}")
        return generate_pegs_puzzle(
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
            errors.append(f"Expected game_id 'pegs', got {puzzle.game_id!r}.")
        if puzzle.tier not in PEGS_TIER_SPECS:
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
        raw_grid = puzzle.payload.get("grid")
        raw_target = puzzle.payload.get("target")
        raw_variant = puzzle.payload.get("variant")
        if raw_variant is None:
            errors.append("payload missing 'variant'.")
            return VerifyResult(ok=False, errors=errors, unique=None)

        try:
            game = PegsGame(rows, cols, raw_grid, raw_target, variant=raw_variant)  # type: ignore[arg-type]
        except ValueError as exc:
            errors.append(f"Invalid payload: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if game.is_solved():
            errors.append("Initial Pegs board must not already be solved.")
            return VerifyResult(ok=False, errors=errors, unique=None)
        if game.peg_count() < 2 or len(game.legal_moves()) == 0:
            errors.append("Initial Pegs board must have >= 2 pegs and >= 1 legal move (not deadlocked).")
            return VerifyResult(ok=False, errors=errors, unique=None)

        shape_err = _validate_tier_shape(puzzle.tier, game)
        if shape_err is not None:
            errors.append(shape_err)

        k_steps = game.peg_count() - 1
        expected_primary = compute_pegs_primary(puzzle.tier, game.hole_count, k_steps)
        primary = (
            puzzle.difficulty_metrics.get("primary")
            if isinstance(puzzle.difficulty_metrics, dict)
            else None
        )
        if not is_int_not_bool(primary) or primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

        witness_steps = puzzle.witness.get("solution_steps")
        if witness_steps is not None and (
            not is_int_not_bool(witness_steps) or witness_steps != k_steps
        ):
            errors.append(
                f"witness['solution_steps']={witness_steps!r} != exact {k_steps}."
            )

        witness_moves = puzzle.witness.get("moves")
        if witness_moves is not None:
            if not isinstance(witness_moves, list) or len(witness_moves) != k_steps:
                errors.append(
                    f"witness['moves'] must have exact length {k_steps}."
                )
            else:
                sim = game.copy()
                moves_ok = True
                for m_idx, mv in enumerate(witness_moves):
                    if not isinstance(mv, dict) or set(mv.keys()) != {"r", "c", "dir"}:
                        errors.append(
                            f"witness moves[{m_idx}] must be a {{r, c, dir}} dict."
                        )
                        moves_ok = False
                        break
                    try:
                        sim.apply_jump(mv["r"], mv["c"], mv["dir"])  # type: ignore[arg-type]
                    except ValueError as exc:
                        errors.append(f"witness moves[{m_idx}] illegal: {exc}")
                        moves_ok = False
                        break
                if moves_ok and not sim.is_solved():
                    errors.append("witness['moves'] did not reach SOLVED state.")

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
            if not isinstance(tc, dict) or tc.get("name") != "jump":
                errors.append(f"witness tool_calls[{idx}] must call 'jump'.")
                break
            args = tc.get("arguments") if "arguments" in tc else tc.get("input")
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
        if steps_used != k_steps:
            errors.append(
                f"witness steps ({steps_used}) != required jumps ({k_steps})."
            )

        return VerifyResult(ok=not errors, errors=errors, unique=None)


PLUGIN = PegsPlugin()


def get_plugin() -> PegsPlugin:
    """Return the singleton PegsPlugin instance."""
    return PLUGIN
