"""Bridge Lab GamePlugin and GameInstance implementation."""
from __future__ import annotations

import copy
import json
import math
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
from puregamebench.games.bridge_lab.engine import AnalysisResult, analyze_bridge
from puregamebench.games.bridge_lab.generator import (
    TIER_PRIMARY_BANDS,
    generate_bridge_puzzle,
)
from puregamebench.games.bridge_lab.render import (
    bridge_to_ascii,
    bridge_to_rich,
    build_bridge_frames,
    build_bridge_snapshot,
    format_feedback_en,
    translate_issue_en,
)

_RULES_VERSION = "1.0"

_DEFAULT_LIMITS: dict[Tier, LevelLimits] = {
    "easy": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["easy"],
        max_tool_calls=2,
        max_steps=2,
        max_batch_size=1,
        max_chances=1,
        max_empty_retries=3,
    ),
    "medium": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["medium"],
        max_tool_calls=2,
        max_steps=2,
        max_batch_size=1,
        max_chances=1,
        max_empty_retries=3,
    ),
    "hard": LevelLimits(
        max_duration_sec=DEFAULT_TIER_TIMEOUTS["hard"],
        max_tool_calls=2,
        max_steps=2,
        max_batch_size=1,
        max_chances=1,
        max_empty_retries=3,
    ),
}

_GAME_CODE = game_prompt_code("bridge_lab")

_SYSTEM_PROMPT = (
    f"You are competing in {_GAME_CODE}, a 2D structural engineering task, "
    "not acting as a coding assistant.\n"
    """\
Goal: submit a structurally valid bridge design that allows vehicles to pass all public load, kinematics, and clearance checks while minimizing total material cost. Passing takes priority over cost; only the platform structural analyzer determines pass or fail.

Rules:
- All numeric values are synthetic benchmark parameters in SI units (m, N, Pa, kg), not real-world engineering standards. +x is right, +y is up.
- You have only one tool, `submit`, to submit a complete design. You have no trial simulator, code execution, file access, or network access. Never claim to have run external simulations.
- You have at most 2 submission attempts per level. Attempt 1 is analyzed immediately: if it passes, the level ends as solved; if it fails (including geometry/schema violations or numerical instability), you receive the first failure diagnostic and have 1 opportunity to submit a complete revised design. Attempt 2 is final—if it fails or is invalid, the level ends immediately. Invalid bridge designs consume an attempt.
- Diagnostics report only the first failure event or validation issues—never subsequent hypothetical frames, full internal force envelopes, or reference solutions. Checks use quasi-static linear elastic proxies and do not simulate dynamic fracture or vehicle inertia.
- The frozen public problem specification is given in the first user message. Do NOT resubmit or alter the problem's fixed deckNodes, fixedMembers, supports, or anchorNodes; submit only your added nodes, members, and `mechanism` / `assembly` when specified by the problem.
- For `damage` levels, the intact bridge and every residual bridge obtained by removing any single added member must remain stable and pass all checks.
- For `mechanism` (`cargo-lift`) levels, specify `mechanism: {"actuator_node": ..., "open_deg": <int>}` connecting the ground anchor to a bridge node with the hydraulic cylinder, satisfying length, stroke, interference, and dock alignment checks over the full lift-unload-lower-return sequence.
- For twin-leaf `assembly` (`drawbridge` / `three-docks`) levels, root `nodes` and `members` must be empty arrays `[]`, and `assembly.left`, `assembly.right`, and `assembly.stages` must contain each leaf's local-coordinate design and stage angles/order/actions. Each leaf is independently supported by its own pivot and cylinder; tip docking aligns roads without transferring structural force across leaves.
- Provide a brief English summary in `explanation` (for logging only; not scored). Do not output unexpected extra fields."""
)

_SUBMIT_DESCRIPTION = (
    "Submit a complete bridge design for immediate structural analysis. "
    "If the 1st submission fails, the first failure diagnostic is returned and you get "
    "at most 1 complete revision. Passing or failing the 2nd submission ends the level."
)


def _node_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "x_m": {"type": "number"},
            "y_m": {"type": "number"},
        },
        "required": ["id", "x_m", "y_m"],
        "additionalProperties": False,
    }


def _member_schema(build_profiles: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "a": {"type": "string"},
            "b": {"type": "string"},
            "profile": {"type": "string", "enum": list(build_profiles)},
        },
        "required": ["id", "a", "b", "profile"],
        "additionalProperties": False,
    }


def _mechanism_schema(mech: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "actuator_node": {"type": "string"},
            "open_deg": {
                "type": "number",
                "minimum": mech.get("minAngle_deg", 0),
                "maximum": mech.get("maxAngle_deg", 80),
            },
        },
        "required": ["actuator_node", "open_deg"],
        "additionalProperties": False,
    }


def _leaf_design_schema(leaf_problem: dict[str, Any]) -> dict[str, Any]:
    build_profiles = list(leaf_problem.get("buildProfiles", []))
    mech = leaf_problem.get("mechanism")
    props: dict[str, Any] = {
        "nodes": {"type": "array", "items": _node_schema()},
        "members": {"type": "array", "items": _member_schema(build_profiles)},
    }
    required = ["nodes", "members"]
    if mech:
        props["mechanism"] = _mechanism_schema(mech)
        required.append("mechanism")
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def _make_tools(problem: dict[str, Any]) -> list[dict[str, Any]]:
    """Build submit tool with nested JSON schema derived from the problem definition."""
    build_profiles = list(problem.get("buildProfiles", []))
    adv = problem.get("advanced", {})
    kind = adv.get("kind", "")

    if kind == "assembly":
        leaves = adv.get("leaves", [])
        max_stages = adv.get("maxStages", 10)
        stage_actions = ["ship", "cross", "transfer", "deliver", "reset"]
        design_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "nodes": {"type": "array", "items": {}, "maxItems": 0},
                "members": {"type": "array", "items": {}, "maxItems": 0},
                "assembly": {
                    "type": "object",
                    "properties": {
                        "left": _leaf_design_schema(
                            leaves[0]["problem"] if len(leaves) > 0 else {}
                        ),
                        "right": _leaf_design_schema(
                            leaves[1]["problem"] if len(leaves) > 1 else {}
                        ),
                        "stages": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "angles_deg": {
                                        "type": "array",
                                        "items": {"type": "number", "minimum": 0, "maximum": 80},
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                    "order": {
                                        "type": "array",
                                        "items": {"type": "string", "enum": ["left", "right"]},
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                    "action": {"type": "string", "enum": stage_actions},
                                },
                                "required": ["angles_deg", "order", "action"],
                                "additionalProperties": False,
                            },
                            "minItems": 1,
                            "maxItems": max_stages,
                        },
                    },
                    "required": ["left", "right", "stages"],
                    "additionalProperties": False,
                },
            },
            "required": ["nodes", "members", "assembly"],
            "additionalProperties": False,
        }
    else:
        mech = problem.get("mechanism") or adv.get("mechanism")
        props: dict[str, Any] = {
            "nodes": {"type": "array", "items": _node_schema()},
            "members": {"type": "array", "items": _member_schema(build_profiles)},
        }
        required = ["nodes", "members"]
        if mech:
            props["mechanism"] = _mechanism_schema(mech)
            required.append("mechanism")
        design_schema = {
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": False,
        }

    return [
        {
            "name": "submit",
            "description": _SUBMIT_DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "design": design_schema,
                    "explanation": {"type": "string"},
                },
                "required": ["design", "explanation"],
                "additionalProperties": False,
            },
        }
    ]


def _strip_internal_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _strip_internal_fields(v)
            for k, v in value.items()
            if k not in ("version", "generatorVersion")
        }
    if isinstance(value, list):
        return [_strip_internal_fields(item) for item in value]
    return value


def extract_public_problem(problem: dict[str, Any]) -> dict[str, Any]:
    """Strip internal-only fields recursively before presenting the problem to the model."""
    return _strip_internal_fields(problem)


def _resolve_problem_dict(payload: dict[str, Any]) -> dict[str, Any]:
    prob = payload.get("problem") if "problem" in payload else payload
    if not isinstance(prob, dict) or "deckNodes" not in prob or "fixedMembers" not in prob:
        raise ValueError("Bridge Lab puzzle payload missing valid problem specification.")
    return prob


def _safe_seq_len(val: Any) -> int:
    return len(val) if isinstance(val, (list, tuple)) else 0


class BridgeLabInstance:
    """Stateful per-attempt Bridge Lab GameInstance."""

    def __init__(self, puzzle: PuzzleSpec, limits: LevelLimits) -> None:
        self._puzzle = puzzle
        self._limits = limits
        self._problem = copy.deepcopy(_resolve_problem_dict(puzzle.payload))
        self._attempts_used = 0
        self._solved = False
        self._last_design: dict[str, Any] | None = None
        self._last_result: AnalysisResult | None = None
        self._last_trace: list[dict[str, Any]] = []

    def system_prompt(self) -> str:
        return _SYSTEM_PROMPT

    def initial_message(self) -> str:
        adv = self._problem.get("advanced") or {}
        kind = (
            "mechanism"
            if self._problem.get("mechanism")
            else str(adv.get("kind") or "static")
        )
        title = str(self._problem.get("title", _GAME_CODE))
        span_m = self._problem.get("span_m", "")
        budget = self._problem.get("budget", "")
        public = extract_public_problem(self._problem)
        sections = [
            f"{_GAME_CODE} | Level: {title} | Kind: {kind} | Span: {span_m} m | Budget: {budget}",
            (
                f"This is attempt 1 of {self._limits.max_steps}. "
                "No diagnostics yet. Call `submit` with your complete bridge design."
            ),
            "Frozen public problem specification (authoritative input):",
            json.dumps(public, ensure_ascii=False),
        ]
        return "\n\n".join(sections)

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return copy.deepcopy(_make_tools(self._problem))

    def _current_snapshot(self) -> dict[str, Any]:
        ratios: dict[str, float] | None = None
        front_m: float | None = None
        axle_xs: list[float] | None = None
        if self._last_trace:
            ff = self._last_result.first_failure if self._last_result else None
            idx = (
                min(int(ff["frame"]), len(self._last_trace) - 1)
                if ff and "frame" in ff
                else len(self._last_trace) - 1
            )
            fr = self._last_trace[idx]
            ratios = fr.get("ratios")
            front_m = fr.get("front_m")
            axle_xs = fr.get("axle_xs")

        hint: dict[str, Any]
        if self._last_result is None:
            hint = {"type": "idle", "phase": "idle"}
        elif self._last_result.passed:
            hint = {"type": "pass", "phase": "verdict", "front_m": front_m}
        else:
            hint = {"type": "fail", "phase": "verdict", "front_m": front_m}

        return build_bridge_snapshot(
            self._problem,
            design=self._last_design,
            result=self._last_result,
            attempts_used=self._attempts_used,
            max_attempts=self._limits.max_steps,
            ratios=ratios,
            front_m=front_m,
            axle_xs=axle_xs,
            anim_hint=hint,
        )

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if not isinstance(arguments, dict):
            return StepOutcome(
                feedback="Error: tool arguments must be a JSON object.",
                steps_delta=0,
                valid=False,
            )

        if name != "submit":
            return StepOutcome(
                feedback=f"Unknown tool: {name!r}. Please use `submit`.",
                steps_delta=0,
                valid=False,
            )

        if "design" not in arguments or not isinstance(arguments.get("design"), dict):
            return StepOutcome(
                feedback="Error: missing or invalid 'design' object in submit arguments.",
                steps_delta=0,
                valid=False,
            )

        if (
            "explanation" in arguments
            and arguments["explanation"] is not None
            and not isinstance(arguments["explanation"], str)
        ):
            return StepOutcome(
                feedback="Error: 'explanation' must be a string.",
                steps_delta=0,
                valid=False,
            )

        if (
            self._solved
            or self._attempts_used >= self._limits.max_steps
            or budget.remaining_steps <= 0
        ):
            return StepOutcome(
                feedback="Error: no submission attempts remaining.",
                steps_delta=0,
                valid=False,
            )

        design = copy.deepcopy(arguments["design"])
        trace: list[dict[str, Any]] = []
        try:
            result = analyze_bridge(self._problem, design, trace=trace)
        except Exception as exc:
            result = AnalysisResult(
                passed=False,
                valid=False,
                first_failure=None,
                cost=0.0,
                issues=[translate_issue_en(str(exc)) or "Design analysis failed."],
            )

        self._attempts_used += 1
        self._last_design = design
        self._last_result = result
        self._last_trace = trace
        self._solved = bool(result.passed)

        feedback = format_feedback_en(result, self._problem)
        frames = build_bridge_frames(
            self._problem,
            design,
            trace,
            result,
            attempts_used=self._attempts_used,
            max_attempts=self._limits.max_steps,
        )

        if isinstance(design.get("assembly"), dict):
            asm = design["assembly"]
            left = asm.get("left") if isinstance(asm.get("left"), dict) else {}
            right = asm.get("right") if isinstance(asm.get("right"), dict) else {}
            n_nodes = _safe_seq_len(left.get("nodes")) + _safe_seq_len(right.get("nodes"))
            n_members = _safe_seq_len(left.get("members")) + _safe_seq_len(right.get("members"))
        else:
            n_nodes = _safe_seq_len(design.get("nodes"))
            n_members = _safe_seq_len(design.get("members"))
        action_label = (
            f"submit(attempt={self._attempts_used}, {n_nodes} nodes, {n_members} members)"
        )

        if result.passed:
            return StepOutcome(
                feedback=feedback,
                steps_delta=1,
                valid=True,
                chance_reset=False,
                terminal=TerminalReason.SOLVED,
                frames=frames,
                action_label=action_label,
                extra_metrics={"cost": float(result.cost)},
            )

        is_final = (
            self._attempts_used >= self._limits.max_steps
            or budget.remaining_steps <= 1
        )
        if is_final:
            feedback = f"{feedback}\nFinal submission failed; no attempts remain."
            terminal: TerminalReason | None = TerminalReason.FAILED_FINAL_ATTEMPT
        else:
            feedback = (
                f"{feedback}\nAttempt {self._attempts_used} of {self._limits.max_steps} failed. "
                "You have 1 revision remaining—submit a complete revised design "
                "(including unchanged nodes and members)."
            )
            terminal = None

        return StepOutcome(
            feedback=feedback,
            steps_delta=1,
            valid=bool(result.valid),
            chance_reset=False,
            terminal=terminal,
            frames=frames,
            action_label=action_label,
        )

    def render_ascii(self) -> str:
        return bridge_to_ascii(
            self._problem,
            design=self._last_design,
            trace=self._last_trace,
            result=self._last_result,
            attempts_used=self._attempts_used,
            max_attempts=self._limits.max_steps,
        )

    def render_rich(self) -> Any:
        return bridge_to_rich(
            self._problem,
            design=self._last_design,
            trace=self._last_trace,
            result=self._last_result,
            attempts_used=self._attempts_used,
            max_attempts=self._limits.max_steps,
        )

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        del reveal_secret
        return self._current_snapshot()

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class BridgeLabPlugin:
    """Registered GamePlugin for Bridge Lab structural engineering."""

    def __init__(self) -> None:
        self.meta = GameMeta(
            id="bridge_lab",
            name="Bridge Lab",
            phase=1,
            category="structural_mechanics",
            version="1.0",
            rules_version=_RULES_VERSION,
            has_hidden_state=False,
            default_limits=dict(_DEFAULT_LIMITS),
        )

    def format_feedback_en(
        self, result: AnalysisResult, problem: dict[str, Any] | None = None
    ) -> str:
        """Translate engine AnalysisResult diagnostics into English feedback."""
        return format_feedback_en(result, problem)

    def create_instance(self, puzzle: PuzzleSpec) -> BridgeLabInstance:
        limits = self.meta.default_limits.get(puzzle.tier)
        if limits is None:
            raise ValueError(f"Unsupported Bridge Lab tier: {puzzle.tier!r}")
        return BridgeLabInstance(puzzle, limits)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        if tier not in self.meta.default_limits:
            raise ValueError(f"Unsupported Bridge Lab tier: {tier!r}")
        return generate_bridge_puzzle(
            tier,
            rng,
            index,
            deadline_mono=deadline_mono,
        )

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        errors: list[str] = []
        if puzzle.game_id != self.meta.id:
            errors.append(f"Expected game_id 'bridge_lab', got {puzzle.game_id!r}.")
        if puzzle.tier not in TIER_PRIMARY_BANDS:
            errors.append(f"Invalid tier {puzzle.tier!r}.")
            return VerifyResult(ok=False, errors=errors)

        expected_hash = compute_puzzle_hash(
            self.meta.id, puzzle.payload, self.meta.rules_version
        )
        if puzzle.puzzle_hash != expected_hash:
            errors.append("puzzle_hash mismatch.")

        try:
            problem = _resolve_problem_dict(puzzle.payload)
        except ValueError as exc:
            errors.append(str(exc))
            return VerifyResult(ok=False, errors=errors)

        for req_key in (
            "span_m",
            "deckNodes",
            "fixedMembers",
            "supports",
            "profiles",
            "buildProfiles",
            "deck",
            "axles",
            "budget",
        ):
            if req_key not in problem:
                errors.append(f"Problem payload missing required key {req_key!r}.")

        raw_primary = puzzle.difficulty_metrics.get("primary")
        lo, hi = TIER_PRIMARY_BANDS[puzzle.tier]
        if (
            not isinstance(raw_primary, (int, float))
            or isinstance(raw_primary, bool)
            or not math.isfinite(float(raw_primary))
            or not (lo <= float(raw_primary) < hi)
        ):
            errors.append(
                f"difficulty_metrics['primary']={raw_primary!r} outside {puzzle.tier} band [{lo}, {hi})."
            )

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

        if not errors:
            last_tc = tool_calls[-1]
            args = (
                last_tc.get("arguments") if isinstance(last_tc, dict) else None
            )
            design = args.get("design") if isinstance(args, dict) else None
            if not isinstance(last_tc, dict) or last_tc.get("name") != "submit" or not isinstance(design, dict):
                errors.append("Final witness tool call must invoke submit(design=...).")
            else:
                res = analyze_bridge(problem, design)
                if not res.valid or not res.passed:
                    errors.append(
                        f"Witness design failed analyze_bridge(): {format_feedback_en(res, problem)}"
                    )
                else:
                    ref_cost = puzzle.difficulty_metrics.get("reference_cost")
                    if isinstance(ref_cost, (int, float)) and not isinstance(ref_cost, bool):
                        if abs(float(ref_cost) - float(res.cost)) > 1e-4:
                            errors.append(
                                f"difficulty_metrics['reference_cost']={ref_cost} != analyzed cost {res.cost}."
                            )

        return VerifyResult(ok=not errors, errors=errors)


PLUGIN = BridgeLabPlugin()


def get_plugin() -> BridgeLabPlugin:
    """Return the singleton BridgeLabPlugin instance."""
    return PLUGIN
