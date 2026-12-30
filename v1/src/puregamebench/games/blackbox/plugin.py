"""Black Box GamePlugin and GameInstance implementation."""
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
from puregamebench.games.blackbox.engine import (
    BlackBoxGame,
    all_port_signature,
    check_coord,
    compute_board_fingerprint,
    count_non_trivial_outcomes,
    parse_port,
    validate_atoms,
)
from puregamebench.games.blackbox.generator import (
    BLACKBOX_TIER_SPECS,
    compute_blackbox_primary,
    generate_blackbox_puzzle,
)
from puregamebench.games.blackbox.render import (
    blackbox_to_rich,
    build_blackbox_snapshot,
    render_blackbox_ascii,
)

_RULES_VERSION = "1.0"
_MAX_BATCH_SIZE = 20

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=40,
        max_steps=60,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=56,
        max_steps=80,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=56,
        max_steps=80,
        max_batch_size=_MAX_BATCH_SIZE,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("blackbox")

_SYSTEM_PROMPT = """\
You are playing {game_code} on a {rows}×{cols} hidden grid containing {atom_count} hidden atoms.
Goal: fire laser beams from border ports to deduce atom locations, then submit your {atom_count} coordinates `[r, c]`.

Coordinates & Border Ports:
- Interior cells are 0-indexed `[r, c]` (`0 <= r <= {max_r}`, `0 <= c <= {max_c}`).
- Top edge ports: `T0`..`T{max_c}` (aim South into column `c`).
- Bottom edge ports: `B0`..`B{max_c}` (aim North into column `c`).
- Left edge ports: `L0`..`L{max_r}` (aim East into row `r`).
- Right edge ports: `R0`..`R{max_r}` (aim West into row `r`).

Exact Laser Physics:
1. Direct Hit (`HIT`, marker `H`): if the cell directly in front of the beam contains an atom, the ray is absorbed (`HIT`) — even right at the border entry cell.
2. Edge Reflection (`REFLECT`, marker `R`): before entering the box, if either diagonal-front cell beside the entry cell holds an atom (and the entry cell itself has no atom), the ray reflects immediately (`REFLECT`) without entering.
3. Deflection & 180° Bounce: inside the box, if the cell ahead is empty:
   - If BOTH front-left and front-right diagonal cells hold atoms, the ray reverses 180°.
   - If ONLY front-left holds an atom, the ray turns 90° right; if ONLY front-right holds an atom, it turns 90° left (re-checking the new heading before stepping).
   - If a ray exits at the same port it entered, the outcome is `REFLECT`; otherwise `EXIT:<port>` (paired detour numbers `1`, `2`, ... mark both ends).

Tools:
- `fire(ports)`: fire 1..{max_batch_size} border ports. Maximum budget: {max_rays} distinct rays total! Re-firing an already-fired port returns its cached result at 0 ray cost.
- `toggle_guess(r, c)`: optional draft notebook toggle (`?` marker on board) for tracking candidate atoms.
- `submit(atoms)`: **SINGLE-SHOT FINAL SUBMISSION** of exactly {atom_count} distinct `[r, c]` coordinates.
  - Wins (`SOLVED`) if your submitted atom set produces the exact same laser outcome across ALL {port_count} border ports as the hidden atoms (observationally equivalent placements are accepted!).
  - Any mismatch ends the attempt IMMEDIATELY with failure (`FAILED_FINAL_ATTEMPT`) — no second submission is allowed!

Limits: {max_rays} rays max, {max_steps} steps, {max_tool_calls} tool calls, {timeout_minutes} minutes."""


def _build_tools_schema(
    rows: int, cols: int, atom_count: int, max_batch: int, max_rays: int
) -> list[dict[str, Any]]:
    max_r = rows - 1
    max_c = cols - 1
    max_coord = max(max_r, max_c)
    return [
        {
            "name": "fire",
            "description": (
                f"Fire laser rays from 1 to {max_batch} border ports (e.g. 'T0', 'L2', 'B3', 'R1'). "
                f"Returns HIT, REFLECT, or EXIT:<port>. Max total distinct rays: {max_rays}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ports": {
                        "type": "array",
                        "description": (
                            f"Non-empty list of border port IDs (T0..T{max_c}, B0..B{max_c}, "
                            f"L0..L{max_r}, R0..R{max_r})."
                        ),
                        "minItems": 1,
                        "maxItems": max_batch,
                        "items": {"type": "string", "minLength": 2, "maxLength": 4},
                    }
                },
                "required": ["ports"],
                "additionalProperties": False,
            },
        },
        {
            "name": "toggle_guess",
            "description": (
                "Optional notebook tool: toggle a '?' candidate marker at interior cell [r, c]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "r": {"type": "integer", "minimum": 0, "maximum": max_r},
                    "c": {"type": "integer", "minimum": 0, "maximum": max_c},
                },
                "required": ["r", "c"],
                "additionalProperties": False,
            },
        },
        {
            "name": "submit",
            "description": (
                f"SINGLE-SHOT FINAL SUBMISSION of {atom_count} distinct [r, c] atom coordinates. "
                "Solved if observationally equivalent across all border ports; wrong submission ends the game immediately!"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "atoms": {
                        "type": "array",
                        "description": f"Exact list of {atom_count} distinct [r, c] coordinates.",
                        "minItems": atom_count,
                        "maxItems": atom_count,
                        "items": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 0, "maximum": max_coord},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                    }
                },
                "required": ["atoms"],
                "additionalProperties": False,
            },
        },
    ]


class BlackBoxInstance:
    """Stateful per-attempt Black Box GameInstance with strict hidden-state isolation."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        if not isinstance(puzzle.payload, dict) or not isinstance(puzzle.witness, dict):
            raise ValueError(f"Black Box puzzle {puzzle.id!r} missing payload/witness dict.")
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        max_rays = puzzle.payload.get("max_rays")
        atoms = puzzle.witness.get("atoms")
        if rows is None or cols is None or max_rays is None or atoms is None:
            raise ValueError(
                f"Black Box puzzle {puzzle.id!r} missing rows/cols/max_rays or witness['atoms']."
            )
        self._puzzle = puzzle
        self._limits = limits
        self._game = BlackBoxGame(rows, cols, atoms, max_rays=max_rays)
        self._total_steps = 0
        self._tools_template = _build_tools_schema(
            self._game.rows,
            self._game.cols,
            self._game.atom_count,
            limits.max_batch_size,
            self._game.max_rays,
        )

    def system_prompt(self) -> str:
        timeout_minutes = max(1, round(self._limits.max_duration_sec / 60))
        return _SYSTEM_PROMPT.format(
            game_code=_GAME_CODE,
            rows=self._game.rows,
            cols=self._game.cols,
            atom_count=self._game.atom_count,
            max_r=self._game.rows - 1,
            max_c=self._game.cols - 1,
            port_count=2 * (self._game.rows + self._game.cols),
            max_batch_size=self._limits.max_batch_size,
            max_rays=self._game.max_rays,
            max_steps=self._limits.max_steps,
            max_tool_calls=self._limits.max_tool_calls,
            timeout_minutes=timeout_minutes,
        )

    def _status_line(self, remaining_calls: int) -> str:
        return (
            f"Rays used: {self._game.rays_used}/{self._game.max_rays} · "
            f"Guesses marked: {self._game.guesses_count}/{self._game.atom_count} · "
            f"Steps used: {self._total_steps}/{self._limits.max_steps} · "
            f"Tool calls left: {remaining_calls}."
        )

    def initial_message(self) -> str:
        return (
            f"{_GAME_CODE} {self._game.rows}×{self._game.cols} "
            f"({self._game.atom_count} hidden atoms, max {self._game.max_rays} rays).\n"
            f"{render_blackbox_ascii(self._game, reveal_secret=False)}\n"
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
        return build_blackbox_snapshot(
            self._game,
            total_steps=self._total_steps,
            reveal_secret=reveal_secret,
            anim_hint=anim_hint,
        )

    def _error_outcome(self, msg: str, budget: StepBudget) -> StepOutcome:
        return StepOutcome(
            feedback=(
                f"Error: {msg}\n"
                f"{render_blackbox_ascii(self._game, reveal_secret=False)}\n"
                f"{self._status_line(budget.remaining_calls)}"
            ),
            steps_delta=0,
            valid=False,
        )

    def _validate_fire_ports(
        self, ports_raw: Any, max_batch: int
    ) -> tuple[list[str] | None, str | None]:
        if not isinstance(ports_raw, list):
            return None, "'ports' must be a non-empty list of border port strings."
        if not ports_raw:
            return None, "'ports' must contain at least 1 border port."
        if len(ports_raw) > max_batch:
            return None, f"Too many ports ({len(ports_raw)}); max {max_batch} per call."

        canon_ports: list[str] = []
        seen: set[str] = set()
        for idx, raw in enumerate(ports_raw):
            try:
                canon, _, _, _, _ = parse_port(raw, self._game.rows, self._game.cols)
            except ValueError as exc:
                return None, f"ports[{idx}]: {exc}"
            if canon in seen:
                return None, f"Duplicate port {canon!r} in 'ports' batch."
            seen.add(canon)
            canon_ports.append(canon)
        return canon_ports, None

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if self._game.is_terminal():
            return self._error_outcome("Game has already ended.", budget)
        if not isinstance(arguments, dict):
            return self._error_outcome("invalid tool arguments; expected JSON object.", budget)

        if name == "fire":
            extra = set(arguments.keys()) - {"ports"}
            if extra:
                return self._error_outcome(
                    f"Unexpected arguments for fire: {sorted(extra)}.", budget
                )
            max_batch = min(self._limits.max_batch_size, max(1, int(budget.max_batch_size)))
            canon_ports, err = self._validate_fire_ports(arguments.get("ports"), max_batch)
            if err is not None or canon_ports is None:
                return self._error_outcome(err or "invalid ports", budget)

            new_ports = [p for p in canon_ports if not self._game.is_port_fired(p)]
            if self._game.rays_used + len(new_ports) > self._game.max_rays:
                return self._error_outcome(
                    f"Ray budget exceeded: {self._game.rays_used}/{self._game.max_rays} used, "
                    f"{len(new_ports)} new ray(s) requested exceeds remaining "
                    f"{self._game.remaining_rays}. Use submit(atoms) to finish.",
                    budget,
                )
            if new_ports and budget.remaining_steps <= 0:
                return self._error_outcome("no steps remaining in step budget.", budget)

            executed = 0
            frames: list[dict[str, Any]] = []
            lines: list[str] = []
            budget_stopped = False

            for port in canon_ports:
                is_new = not self._game.is_port_fired(port)
                if is_new and executed >= budget.remaining_steps:
                    budget_stopped = True
                    break
                rec, cached = self._game.fire_port(port)
                if not cached:
                    executed += 1
                    self._total_steps += 1
                frames.append(
                    self._current_snapshot(
                        reveal_secret=False,
                        anim_hint={
                            "type": "fire",
                            "port": rec["port"],
                            "result": rec["result"],
                            "exit_port": rec["exit_port"],
                            "detour_id": rec["detour_id"],
                            "cached": cached,
                        },
                    )
                )
                detail = rec["result"]
                if rec["detour_id"] is not None:
                    detail = f"{detail} (detour #{rec['detour_id']})"
                if cached:
                    detail = f"{detail} [cached; 0 rays spent]"
                lines.append(f"- {rec['port']} -> {detail}")

            suffix = (
                f" (step budget reached; fired {executed} new ray(s))"
                if budget_stopped
                else ""
            )
            return StepOutcome(
                feedback=(
                    f"Fired {len(lines)} port(s) ({executed} new ray(s)){suffix}:\n"
                    + "\n".join(lines)
                    + "\n"
                    + f"{render_blackbox_ascii(self._game, reveal_secret=False)}\n"
                    + self._status_line(budget.remaining_calls)
                ),
                steps_delta=executed,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=frames,
                action_label=f"fire({','.join(canon_ports)})",
            )

        if name == "toggle_guess":
            extra = set(arguments.keys()) - {"r", "c"}
            if extra:
                return self._error_outcome(
                    f"Unexpected arguments for toggle_guess: {sorted(extra)}.", budget
                )
            if "r" not in arguments or "c" not in arguments:
                return self._error_outcome(
                    "toggle_guess requires both integer 'r' and 'c'.", budget
                )
            try:
                r, c = check_coord(
                    arguments["r"], arguments["c"], self._game.rows, self._game.cols
                )
            except ValueError as exc:
                return self._error_outcome(str(exc), budget)
            if budget.remaining_steps <= 0:
                return self._error_outcome("no steps remaining in step budget.", budget)

            marked = self._game.toggle_guess(r, c)
            self._total_steps += 1
            frame = self._current_snapshot(
                reveal_secret=False,
                anim_hint={"type": "toggle_guess", "cell": [r, c], "marked": marked},
            )
            verb = "Marked" if marked else "Unmarked"
            return StepOutcome(
                feedback=(
                    f"{verb} guess at [{r}, {c}].\n"
                    f"{render_blackbox_ascii(self._game, reveal_secret=False)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=1,
                valid=True,
                chance_reset=False,
                terminal=None,
                frames=[frame],
                action_label=f"toggle_guess({r},{c}->{'on' if marked else 'off'})",
            )

        if name == "submit":
            extra = set(arguments.keys()) - {"atoms"}
            if extra:
                return self._error_outcome(
                    f"Unexpected arguments for submit: {sorted(extra)}.", budget
                )
            if "atoms" not in arguments:
                return self._error_outcome("submit requires 'atoms' list.", budget)
            try:
                validated_atoms = validate_atoms(
                    self._game.rows,
                    self._game.cols,
                    arguments["atoms"],
                    expected_count=self._game.atom_count,
                )
            except ValueError as exc:
                return self._error_outcome(str(exc), budget)
            if budget.remaining_steps <= 0:
                return self._error_outcome("no steps remaining in step budget.", budget)

            solved, exact = self._game.submit(validated_atoms)
            self._total_steps += 1
            metrics = {
                "exact_match": exact,
                "rays_fired": self._game.rays_used,
            }
            if solved:
                frame = self._current_snapshot(
                    reveal_secret=False,
                    anim_hint={
                        "type": "submit_pass",
                        "submitted_atoms": self._game.submitted_atoms,
                        "exact_match": exact,
                    },
                )
                return StepOutcome(
                    feedback=(
                        f"Solved! Submitted placement matches all {2 * (self._game.rows + self._game.cols)} "
                        f"border port signatures (exact_match={exact}, rays_fired={self._game.rays_used}).\n"
                        f"{render_blackbox_ascii(self._game, reveal_secret=False)}\n"
                        f"{self._status_line(budget.remaining_calls)}"
                    ),
                    steps_delta=1,
                    valid=True,
                    chance_reset=False,
                    terminal=TerminalReason.SOLVED,
                    frames=[frame],
                    action_label=f"submit(solved, exact={exact})",
                    extra_metrics=metrics,
                )

            frame = self._current_snapshot(
                reveal_secret=False,
                anim_hint={
                    "type": "submit_fail",
                    "submitted_atoms": self._game.submitted_atoms,
                },
            )
            return StepOutcome(
                feedback=(
                    "Failed! Submitted placement does not produce the matching border port laser signature. "
                    "Single-shot submission exhausted — attempt ended.\n"
                    f"{render_blackbox_ascii(self._game, reveal_secret=False)}\n"
                    f"{self._status_line(budget.remaining_calls)}"
                ),
                steps_delta=1,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.FAILED_FINAL_ATTEMPT,
                frames=[frame],
                action_label="submit(failed_final)",
                extra_metrics=metrics,
            )

        return self._error_outcome(
            f"Unknown tool {name!r}. Use 'fire', 'toggle_guess', or 'submit'.", budget
        )

    def render_ascii(self) -> str:
        return render_blackbox_ascii(self._game, reveal_secret=False)

    def render_rich(self) -> Any:
        return blackbox_to_rich(self._game, reveal_secret=False)

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return self._current_snapshot(reveal_secret=reveal_secret)

    def public_secret_truth(self) -> dict[str, Any] | None:
        return {"atoms": self._game.secret_atoms()}


class BlackBoxPlugin:
    """Registered GamePlugin for Black Box with observational equivalence grading."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="blackbox",
            name="Black Box",
            phase=3,
            category="Active Experimentation & Causal Inference",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=True,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def create_instance(self, puzzle: PuzzleSpec) -> BlackBoxInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Black Box tier: {puzzle.tier!r}")
        return BlackBoxInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        limits = self.meta.default_limits.get(tier)
        if limits is None:
            raise ValueError(f"Unsupported Black Box tier: {tier!r}")
        return generate_blackbox_puzzle(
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
            errors.append(f"Expected game_id 'blackbox', got {puzzle.game_id!r}.")
        if puzzle.tier not in BLACKBOX_TIER_SPECS:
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

        if "atoms" in puzzle.payload:
            errors.append("payload must NOT contain hidden 'atoms'.")

        exp_rows, exp_cols, allowed_counts, exp_max_rays = BLACKBOX_TIER_SPECS[puzzle.tier]
        rows = puzzle.payload.get("rows")
        cols = puzzle.payload.get("cols")
        atom_count = puzzle.payload.get("atom_count")
        max_rays = puzzle.payload.get("max_rays")
        board_fp = puzzle.payload.get("board_fingerprint")
        raw_atoms = puzzle.witness.get("atoms")

        if (rows, cols, max_rays) != (exp_rows, exp_cols, exp_max_rays):
            errors.append(
                f"Tier {puzzle.tier!r} expects ({exp_rows}, {exp_cols}, max_rays={exp_max_rays}), "
                f"got ({rows!r}, {cols!r}, max_rays={max_rays!r})."
            )
            return VerifyResult(ok=False, errors=errors, unique=None)

        if atom_count not in allowed_counts:
            errors.append(
                f"Tier {puzzle.tier!r} expects atom_count in {allowed_counts}, got {atom_count!r}."
            )
            return VerifyResult(ok=False, errors=errors, unique=None)

        try:
            atoms = validate_atoms(exp_rows, exp_cols, raw_atoms, expected_count=atom_count)
        except ValueError as exc:
            errors.append(f"Invalid witness['atoms']: {exc}")
            return VerifyResult(ok=False, errors=errors, unique=None)

        if board_fp != compute_board_fingerprint(atoms):
            errors.append("payload['board_fingerprint'] mismatch.")

        sig = all_port_signature(exp_rows, exp_cols, atoms)
        non_trivial, _, _, _ = count_non_trivial_outcomes(exp_rows, exp_cols, sig)
        if non_trivial < 1:
            errors.append("Degenerate board with 0 non-trivial laser outcomes.")

        expected_primary = compute_blackbox_primary(puzzle.tier, atom_count, non_trivial)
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
            if not isinstance(tc, dict) or tc.get("name") not in ("fire", "toggle_guess", "submit"):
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


PLUGIN = BlackBoxPlugin()


def get_plugin() -> BlackBoxPlugin:
    """Return the singleton BlackBoxPlugin instance."""
    return PLUGIN
