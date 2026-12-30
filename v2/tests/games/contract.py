"""Reusable parameterized contract test harness for all PureGameBenchmark GamePlugins."""
from __future__ import annotations

import copy
import json
import math
import random
import time
from typing import Any

from rich.console import Console

from puregamebench.core.protocol import (
    GameInstance,
    GamePlugin,
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    StepOutcome,
    TerminalReason,
    Tier,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import check_monotonic_tiers, verify_witness_budget


def _assert_json_serializable(value: Any, context: str) -> str:
    try:
        return json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"{context} is not strictly JSON-serializable: {exc}") from exc


def _assert_snapshot_shape(snap: Any, expected_game_id: str, context: str) -> dict[str, Any]:
    assert isinstance(snap, dict), f"{context} must be a dict, got {type(snap).__name__}."
    assert snap.get("schema_version") == 1, (
        f"{context}['schema_version'] must be 1, got {snap.get('schema_version')!r}."
    )
    assert snap.get("game_id") == expected_game_id, (
        f"{context}['game_id']={snap.get('game_id')!r} != {expected_game_id!r}."
    )
    state = snap.get("state")
    assert isinstance(state, dict), f"{context}['state'] must be a dict, got {type(state).__name__}."
    _assert_json_serializable(snap, context)
    return snap


def _bad_value_for_schema(prop_schema: Any) -> Any:
    if not isinstance(prop_schema, dict):
        return None
    ptype = prop_schema.get("type")
    if ptype == "string":
        return 12345
    if ptype in ("integer", "number"):
        return "not-a-number"
    if ptype == "boolean":
        return "not-a-boolean"
    if ptype == "array":
        return "not-a-list"
    if ptype == "object":
        return ["not-an-object"]
    return None


def _check_hidden_state_non_leakage(
    plugin: GamePlugin,
    instance: GameInstance,
    snap_false: dict[str, Any],
    snap_true: dict[str, Any],
) -> None:
    truth = instance.public_secret_truth()
    if not plugin.meta.has_hidden_state:
        assert truth is None, (
            f"[{plugin.meta.id}] has_hidden_state=False requires public_secret_truth() is None, "
            f"got {truth!r}."
        )
        return

    assert isinstance(truth, dict) and len(truth) > 0, (
        f"[{plugin.meta.id}] has_hidden_state=True requires non-empty dict from public_secret_truth()."
    )
    _assert_json_serializable(truth, f"[{plugin.meta.id}] public_secret_truth()")
    assert snap_false != snap_true, (
        f"[{plugin.meta.id}] snapshot(reveal_secret=False) must differ from snapshot(reveal_secret=True)."
    )

    state_false = snap_false.get("state", {})
    assert "secret" not in snap_false and "secret_truth" not in snap_false, (
        f"[{plugin.meta.id}] snapshot(reveal_secret=False) leaked 'secret'/'secret_truth'."
    )
    initial_msg = instance.initial_message()
    ascii_str = instance.render_ascii()
    for key, secret_val in truth.items():
        if key in snap_false:
            assert snap_false[key] != secret_val, (
                f"[{plugin.meta.id}] snapshot(reveal_secret=False)[{key!r}] leaked truth."
            )
        if isinstance(state_false, dict) and key in state_false:
            assert state_false[key] != secret_val, (
                f"[{plugin.meta.id}] snapshot(reveal_secret=False)['state'][{key!r}] leaked truth."
            )
        if isinstance(secret_val, str) and len(secret_val) >= 3:
            assert secret_val not in initial_msg, (
                f"[{plugin.meta.id}] initial_message() leaked secret string {key!r}."
            )
            assert secret_val not in ascii_str, (
                f"[{plugin.meta.id}] render_ascii() leaked secret string {key!r}."
            )


def _check_invalid_tool_calls(plugin: GamePlugin, puzzle: PuzzleSpec) -> None:
    limits = plugin.meta.default_limits[puzzle.tier]
    inst = plugin.create_instance(puzzle)
    before_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    before_ascii = inst.render_ascii()
    budget = StepBudget(
        remaining_steps=limits.max_steps,
        remaining_calls=limits.max_tool_calls,
        max_batch_size=limits.max_batch_size,
    )

    unknown_out = inst.apply_tool_call("__invalid_contract_tool__", {}, budget)
    assert isinstance(unknown_out, StepOutcome)
    assert unknown_out.valid is False, f"[{plugin.meta.id}] unknown tool must return valid=False."
    assert unknown_out.steps_delta == 0, f"[{plugin.meta.id}] unknown tool must return steps_delta=0."
    assert unknown_out.terminal is None, f"[{plugin.meta.id}] unknown tool must not terminate game."
    assert inst.snapshot(reveal_secret=False) == before_snap, (
        f"[{plugin.meta.id}] unknown tool mutated snapshot state."
    )
    assert inst.render_ascii() == before_ascii, (
        f"[{plugin.meta.id}] unknown tool mutated render_ascii()."
    )

    for tool in inst.tools():
        name = tool["name"]
        params = tool.get("parameters") or tool.get("input_schema") or {}
        required = params.get("required") or []
        props = params.get("properties") or {}
        if not required:
            continue

        # Missing required parameter(s)
        missing_out = inst.apply_tool_call(name, {}, budget)
        assert missing_out.valid is False, (
            f"[{plugin.meta.id}] {name}({{}}) missing required {required} must return valid=False."
        )
        assert missing_out.steps_delta == 0
        assert missing_out.terminal is None
        assert inst.snapshot(reveal_secret=False) == before_snap
        assert inst.render_ascii() == before_ascii

        # Wrong type for first required parameter
        req_key = required[0]
        bad_val = _bad_value_for_schema(props.get(req_key))
        if bad_val is not None:
            bad_out = inst.apply_tool_call(name, {req_key: bad_val}, budget)
            assert bad_out.valid is False, (
                f"[{plugin.meta.id}] {name}({{{req_key!r}: {bad_val!r}}}) must return valid=False."
            )
            assert bad_out.steps_delta == 0
            assert bad_out.terminal is None
            assert inst.snapshot(reveal_secret=False) == before_snap
            assert inst.render_ascii() == before_ascii


def _check_reset_idempotency(plugin: GamePlugin, puzzle: PuzzleSpec) -> None:
    limits = plugin.meta.default_limits[puzzle.tier]
    inst = plugin.create_instance(puzzle)
    tool_names = {t["name"] for t in inst.tools()}
    reset_name = "restart" if "restart" in tool_names else ("reset" if "reset" in tool_names else None)
    if reset_name is None:
        return

    initial_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    initial_ascii = inst.render_ascii()
    budget = StepBudget(
        remaining_steps=limits.max_steps,
        remaining_calls=limits.max_tool_calls,
        max_batch_size=limits.max_batch_size,
    )

    out1 = inst.apply_tool_call(reset_name, {}, budget)
    assert out1.valid is True
    assert out1.steps_delta == 0
    assert out1.chance_reset is True
    assert inst.render_ascii() == initial_ascii
    assert inst.snapshot(reveal_secret=False)["state"] == initial_snap["state"]

    out2 = inst.apply_tool_call(reset_name, {}, budget)
    assert out2.valid is True
    assert out2.steps_delta == 0
    assert out2.chance_reset is True
    assert inst.render_ascii() == initial_ascii
    assert inst.snapshot(reveal_secret=False)["state"] == initial_snap["state"]


def _check_witness_frames_and_solve(plugin: GamePlugin, puzzle: PuzzleSpec) -> None:
    budget_errors = verify_witness_budget(plugin, puzzle)
    assert not budget_errors, "; ".join(budget_errors)

    limits = plugin.meta.default_limits[puzzle.tier]
    inst = plugin.create_instance(puzzle)
    steps_in_chance = 0
    calls_used = 0
    final_terminal: TerminalReason | None = None

    for idx, call in enumerate(puzzle.witness["tool_calls"]):
        calls_used += 1
        budget = StepBudget(
            remaining_steps=max(0, limits.max_steps - steps_in_chance),
            remaining_calls=max(0, limits.max_tool_calls - calls_used),
            max_batch_size=limits.max_batch_size,
        )
        args = call.get("arguments") if "arguments" in call else call.get("input", {})
        outcome = inst.apply_tool_call(call["name"], args or {}, budget)
        assert isinstance(outcome.feedback, str) and outcome.feedback.strip(), (
            f"[{plugin.meta.id}:{puzzle.id}] witness call[{idx}] returned empty feedback."
        )
        for f_idx, frame in enumerate(outcome.frames):
            _assert_snapshot_shape(
                frame,
                plugin.meta.id,
                f"[{plugin.meta.id}:{puzzle.id}] witness call[{idx}].frames[{f_idx}]",
            )
        if outcome.chance_reset:
            steps_in_chance = 0
        else:
            steps_in_chance += max(0, int(outcome.steps_delta))
        if outcome.terminal is not None:
            final_terminal = TerminalReason(outcome.terminal)
            break

    assert final_terminal == TerminalReason.SOLVED, (
        f"[{plugin.meta.id}:{puzzle.id}] expected witness replay to reach SOLVED, got {final_terminal!r}."
    )
    _assert_snapshot_shape(
        inst.snapshot(reveal_secret=False),
        plugin.meta.id,
        f"[{plugin.meta.id}:{puzzle.id}] post-solve snapshot(reveal_secret=False)",
    )
    _assert_snapshot_shape(
        inst.snapshot(reveal_secret=True),
        plugin.meta.id,
        f"[{plugin.meta.id}:{puzzle.id}] post-solve snapshot(reveal_secret=True)",
    )


def assert_plugin_contract(
    plugin: GamePlugin,
    tiers: tuple[Tier, ...] = ("easy", "medium", "hard"),
    seed: int = 101,
    timeout_per_puzzle: float = 15.0,
) -> None:
    """Verify full GamePlugin / GameInstance / Suite / Snapshot contract."""
    assert isinstance(plugin, GamePlugin), f"{type(plugin).__name__} must implement GamePlugin."
    meta = plugin.meta
    assert isinstance(meta.id, str) and meta.id
    assert isinstance(meta.name, str) and meta.name
    assert meta.phase in (1, 2, 3, 4, 5, 6)
    assert isinstance(meta.category, str) and meta.category
    assert isinstance(meta.version, str) and meta.version
    assert isinstance(meta.rules_version, str) and meta.rules_version
    assert isinstance(meta.has_hidden_state, bool)

    for tier in tiers:
        assert tier in meta.default_limits, f"[{meta.id}] missing default_limits for tier {tier!r}."
        lim = meta.default_limits[tier]
        assert isinstance(lim, LevelLimits)
        assert lim.max_duration_sec > 0
        assert lim.max_tool_calls > 0
        assert lim.max_steps > 0
        assert lim.max_batch_size > 0
        assert lim.max_chances >= 1

    if type(plugin).__module__.startswith("puregamebench.games."):
        reg = GameRegistry().discover_builtins()
        assert meta.id in reg, f"[{meta.id}] not discovered by GameRegistry().discover_builtins()."
        assert type(reg.get(meta.id)) is type(plugin)

    primaries_by_tier: dict[Tier, list[float]] = {"easy": [], "medium": [], "hard": []}
    first_puzzle: PuzzleSpec | None = None

    for tier_idx, tier in enumerate(tiers):
        deadline_mono = time.monotonic() + timeout_per_puzzle
        t_start = time.monotonic()
        puzzle = plugin.generate_puzzle(
            tier, random.Random(seed + tier_idx), 1, deadline_mono=deadline_mono
        )
        elapsed = time.monotonic() - t_start
        assert elapsed <= timeout_per_puzzle, (
            f"[{meta.id}:{tier}] generate_puzzle took {elapsed:.2f}s > {timeout_per_puzzle:.2f}s."
        )
        if tier_idx == 0:
            first_puzzle = puzzle

        assert isinstance(puzzle, PuzzleSpec)
        assert puzzle.id == f"{meta.id}-{tier}-01"
        assert puzzle.game_id == meta.id
        assert puzzle.tier == tier
        expected_hash = compute_puzzle_hash(meta.id, puzzle.payload, meta.rules_version)
        assert puzzle.puzzle_hash == expected_hash

        vr = plugin.verify_puzzle(puzzle)
        assert vr.ok, f"[{meta.id}:{puzzle.id}] verify_puzzle failed: {vr.errors}"

        raw_primary = puzzle.difficulty_metrics.get("primary")
        assert (
            isinstance(raw_primary, (int, float))
            and not isinstance(raw_primary, bool)
            and math.isfinite(float(raw_primary))
        ), f"[{meta.id}:{puzzle.id}] invalid difficulty_metrics['primary']={raw_primary!r}."
        primaries_by_tier[tier].append(float(raw_primary))

        # Determinism on create_instance
        inst1 = plugin.create_instance(puzzle)
        inst2 = plugin.create_instance(puzzle)
        assert isinstance(inst1, GameInstance)
        assert isinstance(inst1.system_prompt(), str) and inst1.system_prompt().strip()
        assert isinstance(inst1.initial_message(), str) and inst1.initial_message().strip()
        assert isinstance(inst1.fixed_initial_context(), bool)
        assert inst1.initial_message() == inst2.initial_message()

        tools = inst1.tools()
        assert isinstance(tools, list) and len(tools) >= 1
        for tool in tools:
            assert isinstance(tool, dict)
            assert isinstance(tool.get("name"), str) and tool["name"]
            assert isinstance(tool.get("description"), str) and tool["description"]
            schema = tool.get("parameters") or tool.get("input_schema")
            assert isinstance(schema, dict)

        ascii1 = inst1.render_ascii()
        ascii2 = inst2.render_ascii()
        assert isinstance(ascii1, str) and ascii1.strip()
        assert ascii1 == ascii2

        console = Console(force_terminal=True, width=100, record=True)
        with console.capture() as cap:
            console.print(inst1.render_rich(), end="")
        assert cap.get().strip(), f"[{meta.id}:{puzzle.id}] render_rich() produced empty output."

        snap_false = _assert_snapshot_shape(
            inst1.snapshot(reveal_secret=False), meta.id, f"[{meta.id}:{puzzle.id}] snapshot(False)"
        )
        snap_false_2 = _assert_snapshot_shape(
            inst2.snapshot(reveal_secret=False), meta.id, f"[{meta.id}:{puzzle.id}] snapshot2(False)"
        )
        assert snap_false == snap_false_2, (
            f"[{meta.id}:{puzzle.id}] create_instance is not deterministic."
        )
        snap_true = _assert_snapshot_shape(
            inst1.snapshot(reveal_secret=True), meta.id, f"[{meta.id}:{puzzle.id}] snapshot(True)"
        )

        _check_hidden_state_non_leakage(plugin, inst1, snap_false, snap_true)
        _check_invalid_tool_calls(plugin, puzzle)
        _check_reset_idempotency(plugin, puzzle)
        _check_witness_frames_and_solve(plugin, puzzle)

    if first_puzzle is not None:
        again = plugin.generate_puzzle(
            tiers[0],
            random.Random(seed),
            1,
            deadline_mono=time.monotonic() + timeout_per_puzzle,
        )
        assert again.puzzle_hash == first_puzzle.puzzle_hash, (
            f"[{meta.id}] generate_puzzle is not deterministic for same seed."
        )
        assert again.payload == first_puzzle.payload

    if len(tiers) >= 2:
        mono_errors = check_monotonic_tiers(meta.id, primaries_by_tier)
        assert not mono_errors, "; ".join(mono_errors)


class ScriptedReflectionClient:
    """Minimal scripted LLM client returning ``<meta>`` + ``<plan>`` replies for v2 runner tests."""

    def __init__(self, plans: list[list[dict[str, Any]]]) -> None:
        self._plans = list(plans)
        self.calls: int = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **_: Any,
    ) -> Any:
        from puregamebench.core.llm_client import ChatResponse

        if self.calls >= len(self._plans):
            raise AssertionError(f"ScriptedReflectionClient exhausted after {self.calls} call(s).")
        plan = self._plans[self.calls]
        self.calls += 1
        return ChatResponse(
            tool_calls=[],
            stop_reason="end_turn",
            text=f"<meta>step {self.calls}</meta>\n<plan>{json.dumps(plan)}</plan>",
            input_tokens=100,
            output_tokens=20,
        )


def run_v2_plan_episode(
    plugin: GamePlugin,
    puzzle: PuzzleSpec,
    plans: list[list[dict[str, Any]]],
    data_dir: Any,
    *,
    ref_steps: int = 1,
    batch_id: str = "b1",
    model_name: str = "mock-v2",
    db: Any = None,
    event_bus: Any = None,
) -> Any:
    """Run a single-level v2 WitnessBench episode through ``V2GameAdapter`` and ``run_v2_episode``."""
    from puregamebench.v2.adapters import V2GameAdapter
    from puregamebench.v2.runner import run_v2_episode

    sink = (
        db.as_v2_sink(
            suite_type="custom",
            suite_id="c1",
            suite_version="custom",
            game_file_hashes={plugin.meta.id: "gh-test"},
        )
        if db is not None
        else None
    )
    return run_v2_episode(
        batch_id=batch_id,
        game_id=plugin.meta.id,
        puzzles=[puzzle],
        ref_steps_by_level={1: max(1, int(ref_steps))},
        llm_client=ScriptedReflectionClient(plans),
        adapter_factory=lambda p: V2GameAdapter(plugin, p),
        data_dir=data_dir,
        model_name=model_name,
        thinking="none",
        llm_type="openai_completion",
        sink=sink,
        event_bus=event_bus,
        weight_sum=1,
        is_subset=True,
    )
