"""Baba Is You (game22) GamePlugin and GameInstance implementation."""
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
from puregamebench.games.baba_is_you.engine import (
    DIRECTIONS,
    BabaIsYouGame,
    has_pending_step0_effects,
    is_solved_state,
    _props_map,
)
from puregamebench.games.baba_is_you.generator import (
    TIER_BANDS,
    TIER_GRID_BOUNDS,
    generate_baba_puzzle,
    solve_exact_bfs,
    validate_baba_payload,
)
from puregamebench.games.baba_is_you.render import (
    baba_to_rich,
    build_baba_snapshot,
    render_baba_ascii,
)

_RULES_VERSION = "1.0"
_MAX_BATCH = 20

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=60,
        max_steps=120,
        max_batch_size=_MAX_BATCH,
        max_chances=3,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=90,
        max_steps=200,
        max_batch_size=_MAX_BATCH,
        max_chances=3,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=140,
        max_steps=300,
        max_batch_size=_MAX_BATCH,
        max_chances=3,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("baba_is_you")

_SYSTEM_PROMPT = """\
You are playing {game_code}, a grid puzzle with dynamic pushable word rules.
Goal: manipulate word blocks and objects so that at least one YOU object reaches or holds WIN.

Vocabulary:
- Nouns: AGENT, WALL, ROCK, KEY, DOOR, FLAG, LAVA
- Connector: IS
- Properties: YOU, WIN, STOP, PUSH, DEFEAT, OPEN, SHUT

Cell legend (fixed 5-character width):
- Empty floor: "  .  "
- Physical objects: " agt " (AGENT), " ### " (WALL), " rck " (ROCK), " key " (KEY), " dor " (DOOR), " flg " (FLAG), " lav " (LAVA)
- Word blocks (always PUSH, immune to conversion/destruction): [AGT], [WAL], [RCK], [KEY], [DOR], [FLG], [LAV], [IS ], [YOU], [WIN], [STP], [PSH], [DFT], [OPN], [SHT]
- Coordinates are 0-indexed (row, col) with top-left at (0, 0). Any cell holding 2+ items is also listed under "Stacked Cells:".

Active rules:
- Every contiguous 3-cell horizontal (left-to-right) or vertical (top-to-bottom) sequence of word blocks forms an active rule:
  - NOUN IS PROPERTY grants that property to all physical objects of that noun.
  - NOUN_A IS NOUN_B converts all NOUN_A objects into NOUN_B in a single pass per step (using alphabetically first NOUN_B if multiple apply), unless NOUN_A IS NOUN_A is also active.
- Chained triples (e.g., N1 IS N2 IS P) activate every valid 3-cell rule simultaneously.

Step resolution (per U/D/L/R):
1. All YOU objects move simultaneously front-to-back along the direction. PUSH overrides STOP. Word blocks are always PUSH.
2. An OPEN object and a SHUT object meeting destroy each other in pairs (even if SHUT is also STOP); if all incoming movers into a cell are consumed, pushing halts there without moving objects behind it. Failed pushes do not consume pairs.
3. Re-parse rules from word blocks, apply single-pass NOUN_A IS NOUN_B conversions (respecting NOUN_A IS NOUN_A), then pair any co-located OPEN and SHUT objects.
4. Destroy any YOU object holding DEFEAT or sharing a cell with DEFEAT.
5. Win immediately if any surviving YOU object holds WIN or shares a cell with WIN.
6. If zero YOU objects remain, the chance resets automatically to the initial board (consumes 1 chance).

Tools:
- move: submit 1 to 20 U/D/L/R steps, e.g. "RRUL". If a step is blocked (nothing moved and no pair consumed), it still costs 1 step and stops the rest of the batch.
- restart: abandon the current chance and reset the board to the initial layout (consumes 1 chance).

Limits: up to {max_chances} chances, {max_steps} steps per chance, {max_tool_calls} tool calls total.
You only have the move and restart tools (no code execution, file access, or network). Submit actions directly without lengthy commentary."""

_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "move",
        "description": (
            "Execute 1 to 20 sequential U/D/L/R steps and return the updated board. "
            "Stops early on a blocked step, automatic reset, or win."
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
            "additionalProperties": False,
        },
    },
    {
        "name": "restart",
        "description": "Abandon the current chance and reset the board to the initial layout.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


class BabaIsYouInstance:
    """Stateful per-attempt GameInstance for baba_is_you (game22)."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        payload = puzzle.payload
        if not isinstance(payload, dict):
            raise ValueError(f"Puzzle {puzzle.id!r} payload must be a dict.")
        self._puzzle = puzzle
        self._limits = limits
        self._game = BabaIsYouGame(
            payload["rows"], payload["cols"], payload["objects"]
        )
        self._chances_used = 1
        self._steps_in_chance = 0
        self._total_steps = 0
        self._solved = False
        self._last_anim_hint: dict[str, Any] = {"type": "idle"}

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
            f"{_GAME_CODE} initial board ({self._game.rows}x{self._game.cols}, "
            f"0-indexed top-left (0, 0)):\n"
            f"{render_baba_ascii(self._game)}\n"
            f"{self._status_line(self._limits.max_tool_calls)}\n"
            "Begin."
        )

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return [dict(t) for t in _TOOLS_SCHEMA]

    def _snapshot(self, anim_hint: dict[str, Any] | None = None) -> dict[str, Any]:
        hint = self._last_anim_hint if anim_hint is None else anim_hint
        return build_baba_snapshot(
            self._game,
            chances_used=self._chances_used,
            max_chances=self._limits.max_chances,
            steps_in_chance=self._steps_in_chance,
            total_steps=self._total_steps,
            solved=self._solved,
            anim_hint=hint,
        )

    def _invalid(self, msg: str, remaining_calls: int) -> StepOutcome:
        return StepOutcome(
            feedback=f"{msg}\n{render_baba_ascii(self._game)}\n{self._status_line(remaining_calls)}",
            steps_delta=0,
            valid=False,
            chance_reset=False,
            terminal=None,
        )

    def _reset_chance(self, anim_type: str, reason: str) -> dict[str, Any]:
        self._game.restart()
        self._steps_in_chance = 0
        self._chances_used += 1
        hint: dict[str, Any] = {"type": anim_type, "reason": reason}
        self._last_anim_hint = hint
        return self._snapshot(hint)

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._solved:
            return self._invalid("Puzzle is already solved.", budget.remaining_calls)
        if not isinstance(arguments, dict):
            return self._invalid(
                "Invalid tool arguments: expected an object.", budget.remaining_calls
            )

        if name == "restart":
            if arguments:
                return self._invalid(
                    "Invalid 'restart' arguments: unexpected keys.",
                    budget.remaining_calls,
                )
            frame = self._reset_chance("restart", "restart")
            return StepOutcome(
                feedback=(
                    "Chance abandoned; board reset to initial layout.\n"
                    f"{render_baba_ascii(self._game)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=0,
                valid=True,
                chance_reset=True,
                terminal=None,
                frames=[frame],
                action_label="restart",
            )

        if name != "move":
            return self._invalid(
                f"Unknown tool {name!r}. Use 'move' or 'restart'.",
                budget.remaining_calls,
            )

        if set(arguments.keys()) != {"moves"}:
            return self._invalid(
                "Invalid 'move' arguments: expected only 'moves'.",
                budget.remaining_calls,
            )

        moves_raw = arguments["moves"]
        if not isinstance(moves_raw, str):
            return self._invalid(
                "Invalid 'moves': expected a non-empty U/D/L/R string.",
                budget.remaining_calls,
            )

        moves = moves_raw.upper()
        if not moves:
            return self._invalid(
                "No moves provided. Submit 1 to 20 U/D/L/R characters.",
                budget.remaining_calls,
            )

        max_allowed = min(_MAX_BATCH, budget.max_batch_size)
        if len(moves) > max_allowed:
            return self._invalid(
                f"Batch too long ({len(moves)}); max {max_allowed} moves per call.",
                budget.remaining_calls,
            )

        if any(ch not in DIRECTIONS for ch in moves):
            return self._invalid(
                "Invalid direction character in 'moves'. Use only U, D, L, R.",
                budget.remaining_calls,
            )

        if budget.remaining_steps <= 0:
            return self._invalid(
                "No steps remaining in current chance.", budget.remaining_calls
            )

        limit = min(len(moves), budget.remaining_steps)
        steps_executed = 0
        blocked_at: int | None = None
        soft_lock = False
        frames: list[dict[str, Any]] = []

        for idx, ch in enumerate(moves[:limit], start=1):
            res = self._game.step(ch)
            steps_executed += 1
            self._steps_in_chance += 1
            self._total_steps += 1

            hint: dict[str, Any] = {
                "type": "solved" if res.solved else ("soft_lock" if res.soft_lock else "move"),
                "direction": ch,
                "step_index": idx,
                "total_batch_steps": limit,
                "blocked": res.blocked,
            }
            if res.transformed:
                hint["transformed"] = list(res.transformed)
            if res.consumed:
                hint["consumed"] = list(res.consumed)
            if res.defeated:
                hint["defeated"] = list(res.defeated)

            if res.solved:
                self._solved = True
                self._last_anim_hint = hint
                frames.append(self._snapshot(hint))
                break

            if res.soft_lock:
                soft_lock = True
                reset_frame = self._reset_chance("soft_lock", "no_you")
                if res.transformed:
                    reset_frame["anim_hint"]["transformed"] = list(res.transformed)
                if res.consumed:
                    reset_frame["anim_hint"]["consumed"] = list(res.consumed)
                if res.defeated:
                    reset_frame["anim_hint"]["defeated"] = list(res.defeated)
                self._last_anim_hint = reset_frame["anim_hint"]
                frames.append(reset_frame)
                break

            self._last_anim_hint = hint
            frames.append(self._snapshot(hint))
            if res.blocked:
                blocked_at = idx
                break

        action_label = f"move({moves[:steps_executed]})"
        parts = [f"Executed {steps_executed} step(s)."]
        if blocked_at is not None:
            parts.append(
                f"Blocked at step {blocked_at}; stopped remaining {len(moves) - blocked_at} step(s)."
            )

        if self._solved:
            parts.append(
                f"Solved! (chance {self._chances_used}/{self._limits.max_chances}, "
                f"steps in chance: {self._steps_in_chance})."
            )
            parts.append(render_baba_ascii(self._game))
            return StepOutcome(
                feedback="\n".join(parts),
                steps_delta=steps_executed,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=frames,
                action_label=action_label,
            )

        if soft_lock:
            parts.append(
                "Zero YOU objects remained; chance ended and board reset to initial layout."
            )
            parts.append(render_baba_ascii(self._game))
            parts.append(self._status_line(budget.remaining_calls))
            return StepOutcome(
                feedback="\n".join(parts),
                steps_delta=steps_executed,
                valid=True,
                chance_reset=True,
                terminal=None,
                frames=frames,
                action_label=action_label,
            )

        if steps_executed >= budget.remaining_steps:
            reset_frame = self._reset_chance("restart", "steps_exhausted")
            frames.append(reset_frame)
            parts.append(
                "Step budget for this chance exhausted; chance ended and board reset."
            )
            parts.append(render_baba_ascii(self._game))
            parts.append(self._status_line(budget.remaining_calls))
            return StepOutcome(
                feedback="\n".join(parts),
                steps_delta=steps_executed,
                valid=True,
                chance_reset=True,
                terminal=None,
                frames=frames,
                action_label=action_label,
            )

        parts.append(render_baba_ascii(self._game))
        parts.append(self._status_line(budget.remaining_calls))
        return StepOutcome(
            feedback="\n".join(parts),
            steps_delta=steps_executed,
            valid=True,
            chance_reset=False,
            terminal=None,
            frames=frames,
            action_label=action_label,
        )

    def render_ascii(self) -> str:
        return render_baba_ascii(self._game)

    def render_rich(self) -> Any:
        return baba_to_rich(render_baba_ascii(self._game))

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return self._snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class BabaIsYouPlugin:
    """Registered GamePlugin for baba_is_you (game22)."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="baba_is_you",
            name="Baba Is You",
            phase=6,
            category="meta_rule",
            version="1.0.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> BabaIsYouInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported baba_is_you tier: {puzzle.tier!r}")
        return BabaIsYouInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported baba_is_you tier: {tier!r}")
        return generate_baba_puzzle(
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
            errors.append(f"Expected game_id 'baba_is_you', got {puzzle.game_id!r}.")
        if puzzle.tier not in TIER_BANDS:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        payload_errors = validate_baba_payload(puzzle.payload)
        if payload_errors:
            errors.extend(payload_errors)
            return VerifyResult(ok=False, errors=errors)

        rows = puzzle.payload["rows"]
        cols = puzzle.payload["cols"]
        (r_lo, r_hi), (c_lo, c_hi) = TIER_GRID_BOUNDS[puzzle.tier]
        if not (r_lo <= rows <= r_hi and c_lo <= cols <= c_hi):
            errors.append(
                f"Grid {rows}x{cols} outside {puzzle.tier} bounds {r_lo}..{r_hi} x {c_lo}..{c_hi}."
            )

        game = BabaIsYouGame(rows, cols, puzzle.payload["objects"])
        if game.you_count < 1:
            errors.append("Initial state must have you_count >= 1.")
        if is_solved_state(game.state_key, _props_map(game.active_rules)):
            errors.append("Initial state must not already be solved.")
        for reason in has_pending_step0_effects(game.state_key, rows, cols):
            errors.append(reason)

        lo, hi = TIER_BANDS[puzzle.tier]
        primary = puzzle.difficulty_metrics.get("primary")
        if (
            isinstance(primary, bool)
            or not isinstance(primary, int)
            or not (lo <= primary <= hi)
        ):
            errors.append(
                f"difficulty_metrics['primary']={primary!r} outside {puzzle.tier} band {lo}..{hi}."
            )

        if errors:
            return VerifyResult(ok=False, errors=errors)

        # Exact canonical BFS optimality check
        opt_path, hit_cap = solve_exact_bfs(
            rows, cols, game.state_key, max_depth=hi
        )
        if hit_cap:
            errors.append("Exact BFS hit deterministic expansion cap.")
            return VerifyResult(ok=False, errors=errors)
        if opt_path is None:
            errors.append("Puzzle is unsolvable within tier optimal-step bound.")
            return VerifyResult(ok=False, errors=errors)
        d_star = len(opt_path)
        if not (lo <= d_star <= hi):
            errors.append(f"Exact optimal steps {d_star} outside {puzzle.tier} band {lo}..{hi}.")
        elif d_star != primary:
            errors.append(
                f"difficulty_metrics['primary'] ({primary}) != exact shortest path ({d_star})."
            )

        # Uniform 3-tier restricted-BFS non-triviality check
        triv_path, triv_cap = solve_exact_bfs(
            rows, cols, game.state_key, max_depth=d_star, restricted=True
        )
        if triv_cap:
            errors.append("Restricted BFS hit deterministic expansion cap.")
        elif triv_path is not None:
            errors.append(
                f"Puzzle is trivial: solvable in {len(triv_path)} <= {d_star} steps "
                "without changing active_rules or consuming an OPEN/SHUT pair."
            )

        # Witness replay check within LevelLimits
        tool_calls = puzzle.witness.get("tool_calls") if isinstance(puzzle.witness, dict) else None
        if not isinstance(tool_calls, list) or not tool_calls:
            errors.append("witness['tool_calls'] must be a non-empty list.")
            return VerifyResult(ok=False, errors=errors)

        limits = self.meta.default_limits[puzzle.tier]
        inst = self.create_instance(puzzle)
        steps_in_chance = 0
        calls_used = 0
        solved = False
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict) or tc.get("name") != "move":
                errors.append(f"witness tool_calls[{idx}] must call 'move'.")
                break
            args = tc.get("arguments")
            if not isinstance(args, dict):
                errors.append(f"witness tool_calls[{idx}] missing arguments dict.")
                break
            calls_used += 1
            budget = StepBudget(
                remaining_steps=max(0, limits.max_steps - steps_in_chance),
                remaining_calls=max(0, limits.max_tool_calls - calls_used),
                max_batch_size=limits.max_batch_size,
            )
            out = inst.apply_tool_call("move", args, budget)
            if not out.valid:
                errors.append(f"witness tool_calls[{idx}] invalid: {out.feedback.splitlines()[0]}")
                break
            if out.chance_reset:
                errors.append(f"witness tool_calls[{idx}] unexpectedly triggered chance_reset.")
                break
            steps_in_chance += max(0, int(out.steps_delta))
            if out.terminal == TerminalReason.SOLVED:
                solved = True
                break

        if not errors:
            if not solved:
                errors.append("witness did not reach SOLVED state.")
            elif steps_in_chance != d_star:
                errors.append(
                    f"witness steps ({steps_in_chance}) != exact shortest path ({d_star})."
                )
            elif steps_in_chance > limits.max_steps:
                errors.append(
                    f"witness steps ({steps_in_chance}) exceed max_steps ({limits.max_steps})."
                )

        return VerifyResult(ok=not errors, errors=errors)


PLUGIN = BabaIsYouPlugin()


def get_plugin() -> BabaIsYouPlugin:
    """Return the singleton BabaIsYouPlugin instance."""
    return PLUGIN
