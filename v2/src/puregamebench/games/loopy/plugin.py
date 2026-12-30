"""Loopy (Slitherlink) GamePlugin and GameInstance implementation."""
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
from puregamebench.games.loopy.engine import (
    EDGE_STATES,
    LoopyGame,
    count_solutions,
    validate_clues,
)
from puregamebench.games.loopy.generator import (
    LOOPY_TIER_SPECS,
    compute_loopy_primary,
    generate_loopy_puzzle,
)
from puregamebench.games.loopy.render import (
    build_loopy_snapshot,
    loopy_to_rich,
    render_loopy_ascii,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 60

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=60,
        max_steps=160,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=100,
        max_steps=280,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=150,
        max_steps=450,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("loopy")

_SYSTEM_PROMPT = """\
You are playing {game_code} on a {rows}×{cols} 0-indexed grid of numbered cells.
Goal: draw a SINGLE non-intersecting closed loop along the grid edges so that:
1. Every clued cell `(r, c)` has exact `"on"` edge count equal to its clue (`0..3`). Unclued cells may have any count (`0..4`).
2. Every vertex touched by any `"on"` edge has exact `"on"`-degree `2` (no dead ends of degree 1, no branches of degree 3 or 4).
3. All `"on"` edges form ONE single connected closed loop (2+ disjoint closed loops or 0 edges is NOT solved!).

Coordinates & Board Legend:
- Cells: `0 <= r <= {max_cell_r}`, `0 <= c <= {max_cell_c}`.
- Horizontal edges `h(r, c)`: `0 <= r <= {rows}`, `0 <= c <= {max_cell_c}` (connects vertex `(r, c)` to `(r, c+1)`, top edge of cell `(r, c)` or bottom edge when `r={rows}`).
- Vertical edges `v(r, c)`: `0 <= r <= {max_cell_r}`, `0 <= c <= {cols}` (connects vertex `(r, c)` to `(r+1, c)`, left edge of cell `(r, c)` or right edge when `c={cols}`).
- ASCII symbols: `+` vertices; `---` / ` x ` / `   ` for horizontal `on` / `off` / `clear`; `|` / `x` / ` ` for vertical `on` / `off` / `clear`; centered digits `0..3` for clues.

Tool:
- `set_edges(edges)`: submit a list of 1..{max_batch_size} edge updates `{{type, r, c, state}}` where `type` is `"h"` or `"v"` and `state` is `"on"`, `"off"`, or `"clear"`.
  - Input validation is atomic upfront across the whole batch.
  - Execution stops immediately when the puzzle reaches `SOLVED` (skipping trailing items).

Limits: {max_steps} total steps, {max_tool_calls} tool calls, {timeout_minutes} minutes."""


def _build_tools_schema(rows: int, cols: int, max_batch: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "set_edges",
            "description": (
                f"Set horizontal ('h') or vertical ('v') edge states ('on', 'off', or 'clear') "
                f"for 1..{max_batch} grid edges per call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "edges": {
                        "type": "array",
                        "description": (
                            "Non-empty list of edge updates {type, r, c, state}. "
                            "h(r,c) has 0<=r<=rows, 0<=c<cols; v(r,c) has 0<=r<rows, 0<=c<=cols."
                        ),
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string", "enum": ["h", "v"]},
                                "r": {"type": "integer", "minimum": 0, "maximum": rows},
                                "c": {"type": "integer", "minimum": 0, "maximum": cols},
                                "state": {
                                    "type": "string",
                                    "enum": ["on", "off", "clear"],
                                },
                            },
                            "required": ["type", "r", "c", "state"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["edges"],
                "additionalProperties": False,
            },
        }
    ]


class LoopyInstance:
    """Stateful per-attempt Loopy (Slitherlink) GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError(f"Loopy puzzle {puzzle.id!r} missing payload dict.")
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        clues = puzzle.payload.get("clues")
        if rows is None or cols is None or clues is None:
            raise ValueError(
                f"Loopy puzzle {puzzle.id!r} missing rows/cols/clues in payload."
            )
        self._puzzle = puzzle
        self._limits = limits
        self._game = LoopyGame(rows, cols, clues)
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
            max_cell_r=self._game.rows - 1,
            max_cell_c=self._game.cols - 1,
            max_batch_size=self._limits.max_batch_size,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        sat = self._game.clued_satisfied_count()
        tot = self._game.clued_total_count()
        on_cnt = self._game.on_count()
        comps = self._game.loop_component_count()
        inv_v = self._game.invalid_vertices()
        inv_c = self._game.invalid_cells()
        err_bits: list[str] = []
        if inv_v:
            err_bits.append(
                "Invalid vertices: " + ", ".join(f"({vr},{vc})" for vr, vc in inv_v[:6])
            )
        if inv_c:
            err_bits.append(
                "Invalid cells: " + ", ".join(f"({r},{c})" for r, c in inv_c[:6])
            )
        err_text = f" · {' | '.join(err_bits)}" if err_bits else ""
        return (
            f"Clues satisfied: {sat}/{tot} · Loop edges: {on_cnt} · "
            f"Components: {comps}{err_text} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"{_GAME_CODE} {self._game.rows}×{self._game.cols} "
            f"({self._game.clued_total_count()} clued cells; draw 1 single closed loop).\n"
            f"{render_loopy_ascii(self._game)}\n"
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
        return build_loopy_snapshot(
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
                f"{render_loopy_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=steps_delta,
            valid=False,
            frames=frames or [],
            action_label=action_label,
        )

    def _validate_edges_upfront(
        self, edges_raw: Any, max_batch: int
    ) -> tuple[list[tuple[str, int, int, str]] | None, str | None]:
        if not isinstance(edges_raw, list):
            return None, "'edges' must be a non-empty list of {type, r, c, state} objects."
        if not edges_raw:
            return None, "'edges' must contain at least 1 edge update."
        if len(edges_raw) > max_batch:
            return None, f"Too many edge updates ({len(edges_raw)}); max {max_batch} per call."

        required_keys = {"type", "r", "c", "state"}
        validated: list[tuple[str, int, int, str]] = []
        for idx, item in enumerate(edges_raw):
            if not isinstance(item, dict):
                return None, f"edges[{idx}] must be a {{type, r, c, state}} object."
            extra = set(item.keys()) - required_keys
            if extra:
                return None, f"edges[{idx}] has unexpected keys: {sorted(extra)}."
            missing = required_keys - set(item.keys())
            if missing:
                return None, f"edges[{idx}] missing required keys: {sorted(missing)}."

            etype, r, c, state = item["type"], item["r"], item["c"], item["state"]
            coord_err = self._game.validate_edge_coords(etype, r, c)
            if coord_err is not None:
                return None, f"edges[{idx}]: {coord_err}"
            if state not in EDGE_STATES:
                return (
                    None,
                    f"edges[{idx}].state={state!r} must be one of {EDGE_STATES}.",
                )
            validated.append((etype, r, c, state))
        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("invalid tool arguments; expected JSON object.", budget)
        if name != "set_edges":
            return self._error_outcome(f"Unknown tool {name!r}. Use 'set_edges'.", budget)

        extra = set(arguments.keys()) - {"edges"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for set_edges: {sorted(extra)}.", budget
            )

        max_batch = min(self._limits.max_batch_size, max(1, int(budget.max_batch_size)))
        validated, err = self._validate_edges_upfront(arguments.get("edges"), max_batch)
        if err is not None or validated is None:
            return self._error_outcome(err or "invalid edges", budget)
        if budget.remaining_steps <= 0:
            return self._error_outcome("No steps remaining in step budget.", budget)

        executed = 0
        frames: list[dict[str, Any]] = []
        summaries: list[str] = []
        budget_stopped = False

        for etype, r, c, state in validated:
            if executed >= budget.remaining_steps:
                budget_stopped = True
                break

            prev_state = self._game.set_edge(etype, r, c, state)
            executed += 1
            self._total_steps += 1
            summaries.append(f"{etype}({r},{c})={state}")
            frames.append(
                self._current_snapshot(
                    anim_hint={
                        "type": "set_edge",
                        "edge_type": etype,
                        "r": r,
                        "c": c,
                        "state": state,
                        "prev_state": prev_state,
                    }
                )
            )
            if self._game.is_solved():
                break

        action_label = f"set_edges({executed} update{'s' if executed != 1 else ''})"
        if self._game.is_solved():
            return StepOutcome(
                feedback=(
                    f"Solved! Formed a single valid closed loop of {self._game.on_count()} edges "
                    f"satisfying all {self._game.clued_total_count()} clues after {executed} update(s).\n"
                    f"{render_loopy_ascii(self._game)}\n"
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
                f"Applied {executed} edge update(s){suffix}: {', '.join(summaries[:8])}"
                + ("..." if len(summaries) > 8 else "")
                + ".\n"
                + f"{render_loopy_ascii(self._game)}\n"
                + self._status_line(budget.remaining_calls)
            ),
            steps_delta=executed,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=action_label,
        )

    def render_ascii(self) -> str:
        return render_loopy_ascii(self._game)

    def render_rich(self) -> Any:
        return loopy_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class LoopyPlugin:
    """Registered GamePlugin for Loopy (Slitherlink) with unique-solution verification."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="loopy",
            name="Loopy",
            phase=3,
            category="Topological Loop Reasoning",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> LoopyInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Loopy tier: {puzzle.tier!r}")
        return LoopyInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Loopy tier: {tier!r}")
        return generate_loopy_puzzle(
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
            errors.append(f"Expected game_id 'loopy', got {puzzle.game_id!r}.")
        if puzzle.tier not in LOOPY_TIER_SPECS:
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

        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        raw_clues = puzzle.payload.get("clues")
        allowed_dims = LOOPY_TIER_SPECS[puzzle.tier]
        if (rows, cols) not in allowed_dims:
            errors.append(
                f"Tier {puzzle.tier!r} expects dims in {allowed_dims}, got ({rows!r}, {cols!r})."
            )
            return VerifyResult(ok=False, errors=errors, unique=None)

        try:
            clues = validate_clues(rows, cols, raw_clues)
        except ValueError as exc:
            errors.append(f"Invalid payload['clues']: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        solve_res = count_solutions(rows, cols, clues, limit=2)
        if solve_res.count != 1:
            errors.append(
                f"Puzzle does not have a unique solution (found {solve_res.count} solution(s) with limit=2)."
            )
            return VerifyResult(ok=False, errors=errors, unique=False)

        sol = solve_res.solutions[0]
        check_game = LoopyGame(rows, cols, clues)
        for etype, r, c in sol.loop_edges:
            check_game.set_edge(etype, r, c, "on")
        if not check_game.is_solved():
            errors.append("Unique solution failed LoopyGame.is_solved() single-loop check.")

        empty_clues = sum(1 for row in clues for v in row if v is None)
        expected_primary = compute_loopy_primary(
            puzzle.tier, empty_clues, solve_res.backtracks
        )
        primary = (
            puzzle.difficulty_metrics.get("primary")
            if isinstance(puzzle.difficulty_metrics, dict)
            else None
        )
        if primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

        witness_edges = puzzle.witness.get("loop_edges")
        if witness_edges is not None:
            expected_list = [[et, r, c] for et, r, c in sol.loop_edges]
            if witness_edges != expected_list:
                errors.append("witness['loop_edges'] does not match the unique solution.")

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
            if not isinstance(tc, dict) or tc.get("name") != "set_edges":
                errors.append(f"witness tool_calls[{idx}] must call 'set_edges'.")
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


PLUGIN = LoopyPlugin()


def get_plugin() -> LoopyPlugin:
    """Return the singleton LoopyPlugin instance."""
    return PLUGIN
