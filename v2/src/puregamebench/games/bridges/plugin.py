"""Bridges (Hashiwokakero) GamePlugin and GameInstance implementation."""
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
from puregamebench.games._solvers.union_find import UnionFind
from puregamebench.games.bridges.engine import (
    BridgesGame,
    _is_int_not_bool,
    count_solutions,
    validate_islands,
)
from puregamebench.games.bridges.generator import (
    BRIDGES_TIER_SPECS,
    compute_bridges_primary,
    generate_bridges_puzzle,
)
from puregamebench.games.bridges.render import (
    bridges_to_rich,
    build_bridges_snapshot,
    render_bridges_ascii,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 40

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=50,
        max_steps=100,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=80,
        max_steps=180,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=120,
        max_steps=300,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("bridges")

_SYSTEM_PROMPT = """\
You are playing {game_code} on a {rows}×{cols} 0-indexed grid with {island_count} islands.
Goal: connect all islands with horizontal and vertical bridges so that:
1. Each island's total incident bridges equals its clue number (1..8).
2. Each pair of orthogonally aligned islands with NO intermediate island between them may have 0, 1, or 2 bridges.
3. Bridges cannot cross other bridges or pass through any intermediate island.
4. ALL islands must form a SINGLE connected component (all degrees satisfied in 2+ disconnected groups is NOT solved!).

Coordinates & Board Legend:
- Top-left is `(0, 0)`, `r` in `0..{max_r}`, `c` in `0..{max_c}`.
- Digits `1..8` mark islands; `.` marks water; `-` / `=` mark single/double horizontal bridges; `|` / `H` mark single/double vertical bridges.

Tool:
- `set_bridge(bridges)`: submit a list of 1..{max_batch_size} bridge updates `{{r1, c1, r2, c2, count}}` where `count` is `0` (remove), `1` (single), or `2` (double).
  - Endpoints are undirected (canonicalized automatically) and are applied sequentially in batch order.
  - Removing a crossing bridge (`count: 0`) earlier in a batch allows placing a perpendicular bridge later in the same batch.
  - Any perpendicular crossing stops execution at the violating item.
  - Solving the board stops execution immediately (`SOLVED`) without running trailing batch items.

Limits: {max_steps} total steps, {max_tool_calls} tool calls, {timeout_minutes} minutes."""


def _build_tools_schema(rows: int, cols: int, max_batch: int) -> list[dict[str, Any]]:
    max_r = rows - 1
    max_c = cols - 1
    return [
        {
            "name": "set_bridge",
            "description": (
                f"Set bridge counts (0, 1, or 2) between pairs of orthogonally aligned islands "
                f"with no intermediate island between them (1..{max_batch} updates per call)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "bridges": {
                        "type": "array",
                        "description": (
                            "Non-empty list of bridge updates {r1, c1, r2, c2, count} "
                            "(count: 0=remove, 1=single, 2=double)."
                        ),
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": {
                            "type": "object",
                            "properties": {
                                "r1": {"type": "integer", "minimum": 0, "maximum": max_r},
                                "c1": {"type": "integer", "minimum": 0, "maximum": max_c},
                                "r2": {"type": "integer", "minimum": 0, "maximum": max_r},
                                "c2": {"type": "integer", "minimum": 0, "maximum": max_c},
                                "count": {"type": "integer", "minimum": 0, "maximum": 2},
                            },
                            "required": ["r1", "c1", "r2", "c2", "count"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["bridges"],
                "additionalProperties": False,
            },
        }
    ]


class BridgesInstance:
    """Stateful per-attempt Bridges GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict):
            raise ValueError(f"Bridges puzzle {puzzle.id!r} missing payload dict.")
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        islands = puzzle.payload.get("islands")
        if rows is None or cols is None or islands is None:
            raise ValueError(
                f"Bridges puzzle {puzzle.id!r} missing rows/cols/islands in payload."
            )
        self._puzzle = puzzle
        self._limits = limits
        self._game = BridgesGame(rows, cols, islands)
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
            island_count=self._game.island_count,
            max_r=self._game.rows - 1,
            max_c=self._game.cols - 1,
            max_batch_size=self._limits.max_batch_size,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        degrees = self._game.island_degrees()
        _, comp_count = self._game.components()
        satisfied = 0
        over: list[str] = []
        for idx, (r, c, target) in enumerate(self._game.islands):
            cur = degrees[idx]
            if cur == target:
                satisfied += 1
            elif cur > target:
                over.append(f"({r},{c}) {cur}/{target}")
        over_text = f" · Over-degree: {', '.join(over)}" if over else ""
        return (
            f"Satisfied: {satisfied}/{self._game.island_count} · "
            f"Components: {comp_count}{over_text} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"{_GAME_CODE} {self._game.rows}×{self._game.cols} "
            f"({self._game.island_count} islands; connect all into 1 component).\n"
            f"{render_bridges_ascii(self._game)}\n"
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
        return build_bridges_snapshot(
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
                f"{render_bridges_ascii(self._game)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=steps_delta,
            valid=False,
            frames=frames or [],
            action_label=action_label,
        )

    def _validate_bridges_upfront(
        self, bridges_raw: Any, max_batch: int
    ) -> tuple[list[tuple[int, int, int, int, int]] | None, str | None]:
        if not isinstance(bridges_raw, list):
            return None, "'bridges' must be a non-empty list of {r1, c1, r2, c2, count} objects."
        if not bridges_raw:
            return None, "'bridges' must contain at least 1 bridge update."
        if len(bridges_raw) > max_batch:
            return None, f"Too many bridge items ({len(bridges_raw)}); max {max_batch} per call."

        validated: list[tuple[int, int, int, int, int]] = []
        required_keys = {"r1", "c1", "r2", "c2", "count"}
        for idx, item in enumerate(bridges_raw):
            if not isinstance(item, dict):
                return None, f"bridges[{idx}] must be a {{r1, c1, r2, c2, count}} object."
            extra = set(item.keys()) - required_keys
            if extra:
                return None, f"bridges[{idx}] has unexpected keys: {sorted(extra)}."
            missing = required_keys - set(item.keys())
            if missing:
                return None, f"bridges[{idx}] missing required keys: {sorted(missing)}."

            r1, c1, r2, c2, count = (
                item["r1"],
                item["c1"],
                item["r2"],
                item["c2"],
                item["count"],
            )
            if not _is_int_not_bool(count) or count not in (0, 1, 2):
                return None, f"bridges[{idx}].count={count!r} must be integer 0, 1, or 2."

            edge, err = self._game.resolve_candidate_edge(r1, c1, r2, c2)
            if err is not None or edge is None:
                return None, f"bridges[{idx}]: {err}"

            validated.append((edge.r1, edge.c1, edge.r2, edge.c2, count))

        return validated, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_solved():
            return self._error_outcome("Puzzle is already solved.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("invalid tool arguments; expected JSON object.", budget)
        if name != "set_bridge":
            return self._error_outcome(
                f"Unknown tool {name!r}. Use 'set_bridge'.", budget
            )

        extra = set(arguments.keys()) - {"bridges"}
        if extra:
            return self._error_outcome(
                f"Unexpected arguments for set_bridge: {sorted(extra)}.", budget
            )

        max_batch = min(self._limits.max_batch_size, max(1, int(budget.max_batch_size)))
        validated, err = self._validate_bridges_upfront(arguments.get("bridges"), max_batch)
        if err is not None or validated is None:
            return self._error_outcome(err or "invalid bridges", budget)
        if budget.remaining_steps <= 0:
            return self._error_outcome("No steps remaining in step budget.", budget)

        executed = 0
        frames: list[dict[str, Any]] = []
        summaries: list[str] = []
        budget_stopped = False

        for idx, (r1, c1, r2, c2, count) in enumerate(validated):
            if executed >= budget.remaining_steps:
                budget_stopped = True
                break

            cross_err = self._game.validate_set_bridge(r1, c1, r2, c2, count)
            if cross_err is not None:
                prefix = (
                    f"Executed first {executed} update(s), stopped at "
                    if executed > 0
                    else ""
                )
                return self._error_outcome(
                    f"{prefix}bridges[{idx}] ({r1},{c1})-({r2},{c2})={count}: {cross_err}",
                    budget,
                    steps_delta=executed,
                    frames=frames,
                    action_label=f"set_bridge({executed} ok, crossing at {idx})",
                )

            prev_count = self._game.set_bridge(r1, c1, r2, c2, count)
            executed += 1
            self._total_steps += 1
            summaries.append(f"({r1},{c1})-({r2},{c2}):{count}")
            frames.append(
                self._current_snapshot(
                    anim_hint={
                        "type": "set_bridge",
                        "r1": r1,
                        "c1": c1,
                        "r2": r2,
                        "c2": c2,
                        "count": count,
                        "prev_count": prev_count,
                    }
                )
            )
            if self._game.is_solved():
                break

        action_label = f"set_bridge({executed} update{'s' if executed != 1 else ''})"
        if self._game.is_solved():
            return StepOutcome(
                feedback=(
                    f"Solved! Connected all {self._game.island_count} islands into a single component "
                    f"with exact degrees after {executed} bridge update(s).\n"
                    f"{render_bridges_ascii(self._game)}\n"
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
                f"Applied {executed} bridge update(s){suffix}: {', '.join(summaries[:8])}"
                + ("..." if len(summaries) > 8 else "")
                + ".\n"
                + f"{render_bridges_ascii(self._game)}\n"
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
        return render_bridges_ascii(self._game)

    def render_rich(self) -> Any:
        return bridges_to_rich(self._game)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class BridgesPlugin:
    """Registered GamePlugin for Bridges (Hashiwokakero) with unique-solution verification."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="bridges",
            name="Bridges",
            phase=3,
            category="Graph Theory & Global Connectivity",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> BridgesInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Bridges tier: {puzzle.tier!r}")
        return BridgesInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Bridges tier: {tier!r}")
        return generate_bridges_puzzle(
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
            errors.append(f"Expected game_id 'bridges', got {puzzle.game_id!r}.")
        if puzzle.tier not in BRIDGES_TIER_SPECS:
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

        exp_rows, exp_cols, min_isl, max_isl = BRIDGES_TIER_SPECS[puzzle.tier]
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        raw_islands = puzzle.payload.get("islands")
        if (rows, cols) != (exp_rows, exp_cols):
            errors.append(
                f"Tier {puzzle.tier!r} expects ({exp_rows}, {exp_cols}), got ({rows!r}, {cols!r})."
            )
            return VerifyResult(ok=False, errors=errors, unique=None)

        try:
            islands = validate_islands(exp_rows, exp_cols, raw_islands)
        except ValueError as exc:
            errors.append(f"Invalid payload['islands']: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if not (min_isl <= len(islands) <= max_isl):
            errors.append(
                f"Tier {puzzle.tier!r} expects {min_isl}..{max_isl} islands, got {len(islands)}."
            )

        solve_res = count_solutions(exp_rows, exp_cols, islands, limit=2)
        if solve_res.count != 1:
            errors.append(
                f"Puzzle does not have a unique solution (found {solve_res.count} solution(s) with limit=2)."
            )
            return VerifyResult(ok=False, errors=errors, unique=False)

        # Verify single connected component of the unique solution using UnionFind.
        coord_to_idx = {(r, c): idx for idx, (r, c, _) in enumerate(islands)}
        uf = UnionFind(len(islands))
        for r1, c1, r2, c2, cnt in solve_res.solutions[0]:
            if cnt >= 1:
                uf.union(coord_to_idx[(r1, c1)], coord_to_idx[(r2, c2)])
        if uf.component_count() != 1:
            errors.append(
                f"Unique solution is not singly connected (components={uf.component_count()})."
            )

        expected_primary = compute_bridges_primary(
            puzzle.tier, len(islands), solve_res.backtracks
        )
        primary = puzzle.difficulty_metrics.get("primary")
        if primary != expected_primary:
            errors.append(
                f"difficulty_metrics['primary']={primary!r} != expected {expected_primary}."
            )

        witness_bridges = puzzle.witness.get("bridges")
        if witness_bridges is not None:
            norm_sol = [list(b) for b in solve_res.solutions[0]]
            if witness_bridges != norm_sol:
                errors.append("witness['bridges'] does not match the unique solution.")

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
            if not isinstance(tc, dict) or tc.get("name") != "set_bridge":
                errors.append(f"witness tool_calls[{idx}] must call 'set_bridge'.")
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


PLUGIN = BridgesPlugin()


def get_plugin() -> BridgesPlugin:
    """Return the singleton BridgesPlugin instance."""
    return PLUGIN
