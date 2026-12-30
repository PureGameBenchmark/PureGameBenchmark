"""Unit and integration tests for runner.py and orchestrator.py."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import threading
import time
from typing import Any

import pytest

from puregamebench.core.config import ModelConfig
from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import (
    ChatResponse,
    ContextLengthError,
    DeadlineExceededError,
    RunCancelledError,
    ToolCall,
)
from puregamebench.core.orchestrator import (
    BatchSummary,
    ModelBatchStats,
    Orchestrator,
    RankedModel,
    SuiteMeta,
    compute_ranking,
)
from puregamebench.core.protocol import (
    GameMeta,
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    StepOutcome,
    TerminalReason,
    Tier,
    VerifyResult,
    compute_puzzle_hash,
)
from puregamebench.core.runner import LevelAttemptResult, run_level
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import read_replay


# ---------------------------------------------------------------------------
# Fake GamePlugin & Mock LLMClient helpers
# ---------------------------------------------------------------------------


def _make_limits(
    *,
    max_duration_sec: float = 60.0,
    max_tool_calls: int = 20,
    max_steps: int = 20,
    max_batch_size: int = 10,
    max_chances: int = 1,
    max_empty_retries: int = 3,
) -> LevelLimits:
    return LevelLimits(
        max_duration_sec=max_duration_sec,  # type: ignore[arg-type]
        max_tool_calls=max_tool_calls,
        max_steps=max_steps,
        max_batch_size=max_batch_size,
        max_chances=max_chances,
        max_empty_retries=max_empty_retries,
    )


def _make_puzzle(
    level_id: str = "fake-easy-01",
    game_id: str = "fake_game",
    tier: Tier = "easy",
    target_steps: int = 3,
    secret_code: str = "S3CR3T",
) -> PuzzleSpec:
    payload = {"target_steps": target_steps, "level_id": level_id}
    return PuzzleSpec(
        id=level_id,
        game_id=game_id,
        tier=tier,
        seed=42,
        payload=payload,
        witness={"steps": target_steps},
        puzzle_hash=compute_puzzle_hash(game_id, payload, "1.0"),
        difficulty_metrics={"primary": 1},
    )


class FakeGameInstance:
    def __init__(self, puzzle: PuzzleSpec, handler=None) -> None:
        self.puzzle = puzzle
        self._handler = handler
        self.steps = 0
        self.calls_received: list[tuple[str, dict[str, Any], StepBudget]] = []
        self.reveal_flags_during_play: list[bool] = []
        self.secret_code = f"secret-{puzzle.id}"

    def system_prompt(self) -> str:
        return "You are playing FakeGame."

    def initial_message(self) -> str:
        return f"Solve puzzle {self.puzzle.id}."

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "move",
                "description": "Execute N steps",
                "parameters": {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "required": ["count"],
                },
            },
            {
                "name": "restart",
                "description": "Reset current chance",
                "parameters": {"type": "object", "properties": {}},
            },
        ]

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        # Store copy of budget before mutating state
        self.calls_received.append(
            (
                name,
                dict(arguments),
                StepBudget(
                    remaining_steps=budget.remaining_steps,
                    remaining_calls=budget.remaining_calls,
                    max_batch_size=budget.max_batch_size,
                ),
            )
        )
        if self._handler is not None:
            return self._handler(self, name, arguments, budget)

        if name == "restart":
            self.steps = 0
            return StepOutcome(
                feedback="Chance reset.",
                steps_delta=0,
                valid=True,
                chance_reset=True,
                action_label="restart",
                frames=[{"schema_version": 1, "game_id": self.puzzle.game_id, "state": {"steps": 0}}],
            )

        requested = int(arguments.get("count", 1))
        executed = min(requested, budget.remaining_steps)
        self.steps += executed
        target = int(self.puzzle.payload.get("target_steps", 3))
        solved = self.steps >= target
        return StepOutcome(
            feedback=f"Executed {executed} steps (total {self.steps}/{target}).",
            steps_delta=executed,
            valid=True,
            terminal=TerminalReason.SOLVED if solved else None,
            action_label=f"move({executed})",
            frames=[
                {"schema_version": 1, "game_id": self.puzzle.game_id, "state": {"steps": self.steps}}
            ],
            extra_metrics={"progress": self.steps},
        )

    def render_ascii(self) -> str:
        return f"steps={self.steps}"

    def render_rich(self) -> str:
        return f"[bold]steps={self.steps}[/bold]"

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        self.reveal_flags_during_play.append(reveal_secret)
        snap: dict[str, Any] = {
            "schema_version": 1,
            "game_id": self.puzzle.game_id,
            "state": {"steps": self.steps, "level_id": self.puzzle.id},
            "meta": {"tier": self.puzzle.tier},
        }
        if reveal_secret:
            snap["secret"] = self.secret_code
        return snap

    def public_secret_truth(self) -> dict[str, Any] | None:
        return {"secret": self.secret_code}


class FakeGamePlugin:
    def __init__(
        self,
        game_id: str = "fake_game",
        limits_by_tier: dict[Tier, LevelLimits] | None = None,
        handler=None,
    ) -> None:
        default = _make_limits()
        self.meta = GameMeta(
            id=game_id,
            name="Fake Game",
            phase=1,
            category="test",
            version="1.0",
            rules_version="1.0",
            has_hidden_state=True,
            default_limits=limits_by_tier
            or {"easy": default, "medium": default, "hard": default},
        )
        self._handler = handler
        self.instances: list[FakeGameInstance] = []

    def create_instance(self, puzzle: PuzzleSpec) -> FakeGameInstance:
        inst = FakeGameInstance(puzzle, handler=self._handler)
        self.instances.append(inst)
        return inst

    def generate_puzzle(
        self, tier: Tier, rng: random.Random, index: int, deadline_mono: float | None = None
    ) -> PuzzleSpec:
        return _make_puzzle(f"{self.meta.id}-{tier}-{index:02d}", self.meta.id, tier)

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        return VerifyResult(ok=True)


class ScriptedLLMClient:
    """Mock LLMClient that executes scripted responses or callables with zero network."""

    def __init__(
        self,
        config: ModelConfig,
        script: list[Any] | None = None,
        chat_fn=None,
    ) -> None:
        self.config = config
        self._script = list(script or [])
        self._chat_fn = chat_fn
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int | None = None,
        on_token=None,
        on_token_counts=None,
        deadline_mono: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> ChatResponse:
        with self._lock:
            call_idx = len(self.calls)
            self.calls.append(
                {
                    "messages": json.loads(json.dumps(messages)),
                    "tools": tools,
                    "deadline_mono": deadline_mono,
                    "stop_event": stop_event,
                }
            )
        if self._chat_fn is not None:
            return self._chat_fn(
                call_idx=call_idx,
                messages=messages,
                tools=tools,
                on_token=on_token,
                on_token_counts=on_token_counts,
                deadline_mono=deadline_mono,
                stop_event=stop_event,
            )
        item = self._script[call_idx]
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(
                messages=messages,
                on_token=on_token,
                on_token_counts=on_token_counts,
                deadline_mono=deadline_mono,
                stop_event=stop_event,
            )
        if on_token and item.text:
            on_token(item.text)
        if on_token_counts:
            on_token_counts(item.input_tokens, item.output_tokens)
        return item


def _model_cfg(name: str = "fake-model", thinking: str = "none", max_ctx: int | None = None) -> ModelConfig:
    return ModelConfig(
        llm_model=name,
        llm_base_url="http://localhost:9999",
        llm_auth_token="test-token",
        llm_type="anthropic_message",
        thinking=thinking,
        max_context_tokens=max_ctx,
    )


def _setup_env(tmp_path: Path):
    data_dir = tmp_path / "data"
    logs_dir = data_dir / "logs"
    replays_dir = data_dir / "replays"
    db = BenchmarkDB(data_dir / "benchmark.db")
    bus = EventBus()
    return data_dir, logs_dir, replays_dir, db, bus


def _seed_batch_and_run(db: BenchmarkDB, batch_id: str = "b1", run_id: str = "r1") -> None:
    db.upsert_batch(batch_id, suite_type="official", suite_id="v0.1", games=["fake_game"], models=["m1"])
    db.upsert_run(
        run_id,
        batch_id=batch_id,
        game_id="fake_game",
        model="fake-model",
        llm_type="anthropic_message",
        thinking="none",
        suite_type="official",
        suite_id="v0.1",
        expected_count=1,
    )


# ---------------------------------------------------------------------------
# 1. StepBudget & Terminal Priority Tests
# ---------------------------------------------------------------------------


def test_step_budget_clamps_oversized_batch_and_last_step_solve_wins(tmp_path: Path) -> None:
    _, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    with db, bus:
        _seed_batch_and_run(db)
        plugin = FakeGamePlugin()
        puzzle = _make_puzzle(target_steps=3)
        limits = _make_limits(max_steps=3, max_tool_calls=1, max_batch_size=20)
        client = ScriptedLLMClient(
            _model_cfg(),
            script=[
                ChatResponse(
                    tool_calls=[ToolCall(id="tc1", name="move", input={"count": 10})],
                    stop_reason="tool_use",
                    input_tokens=100,
                    output_tokens=20,
                    cache_read_tokens=40,
                    cache_creation_tokens=10,
                    text="Moving 10 steps.",
                    reasoning_excerpt="Need 3 steps",
                )
            ],
        )

        res = run_level(
            plugin,
            puzzle,
            client,
            limits,
            bus,
            slot=0,
            run_id="r1",
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            db=db,
            stop_event=None,
        )

        inst = plugin.instances[0]
        assert len(inst.calls_received) == 1
        _, _, budget = inst.calls_received[0]
        assert budget.remaining_steps == 3
        assert budget.remaining_calls == 0
        assert budget.max_batch_size == 20
        assert res.steps == 3
        assert res.tool_calls == 1
        assert res.terminal == TerminalReason.SOLVED
        assert res.passed is True
        assert res.score == 1.25
        assert res.extra_metrics["base_score"] == 1.0
        assert res.extra_metrics["speed_bonus"] == 0.25
        assert res.extra_metrics["speed_factor"] == 1.0


@pytest.mark.parametrize(
    ("outcome_terminal", "steps_delta", "chance_reset", "max_chances", "max_calls", "expected_terminal"),
    [
        (TerminalReason.SOLVED, 3, True, 1, 1, TerminalReason.SOLVED),
        (TerminalReason.DEADLOCK, 3, True, 1, 1, TerminalReason.DEADLOCK),
        (TerminalReason.FAILED_FINAL_ATTEMPT, 3, True, 1, 1, TerminalReason.FAILED_FINAL_ATTEMPT),
        (TerminalReason.OUT_OF_CHANCES, 3, False, 1, 1, TerminalReason.OUT_OF_STEPS),
        (None, 0, True, 1, 1, TerminalReason.OUT_OF_CHANCES),
        (None, 1, False, 1, 1, TerminalReason.OUT_OF_CALLS),
    ],
)
def test_terminal_priority_order(
    tmp_path: Path,
    outcome_terminal: TerminalReason | None,
    steps_delta: int,
    chance_reset: bool,
    max_chances: int,
    max_calls: int,
    expected_terminal: TerminalReason,
) -> None:
    """Verify exact priority: solved > deadlock/failed_final_attempt > out_of_steps > out_of_chances > out_of_calls."""
    _, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)

    def handler(inst, name, args, budget):
        return StepOutcome(
            feedback="done",
            steps_delta=steps_delta,
            chance_reset=chance_reset,
            terminal=outcome_terminal,
        )

    with db, bus:
        _seed_batch_and_run(db)
        plugin = FakeGamePlugin(handler=handler)
        puzzle = _make_puzzle()
        limits = _make_limits(max_steps=3, max_chances=max_chances, max_tool_calls=max_calls)
        client = ScriptedLLMClient(
            _model_cfg(),
            script=[
                ChatResponse(
                    tool_calls=[ToolCall(id="tc1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=50,
                    output_tokens=10,
                )
            ],
        )
        res = run_level(
            plugin, puzzle, client, limits, bus, 0, "r1", logs_dir, replays_dir, db, None
        )
        assert res.terminal == expected_terminal
        assert res.passed is (expected_terminal == TerminalReason.SOLVED)


def test_multi_tool_call_stops_execution_on_terminal_and_pairs_all_results(tmp_path: Path) -> None:
    """When turn has 3 tool_use calls and call 1 solves, calls 2-3 do not execute but receive 'Attempt has ended.'."""
    _, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    with db, bus:
        _seed_batch_and_run(db)
        plugin = FakeGamePlugin()
        puzzle = _make_puzzle(target_steps=2)
        limits = _make_limits(max_steps=10, max_tool_calls=10)
        client = ScriptedLLMClient(
            _model_cfg(),
            script=[
                ChatResponse(
                    tool_calls=[
                        ToolCall(id="tc-1", name="move", input={"count": 2}),
                        ToolCall(id="tc-2", name="move", input={"count": 5}),
                        ToolCall(id="tc-3", name="restart", input={}),
                    ],
                    stop_reason="tool_use",
                    input_tokens=80,
                    output_tokens=30,
                )
            ],
        )

        res = run_level(
            plugin, puzzle, client, limits, bus, 0, "r1", logs_dir, replays_dir, db, None
        )
        inst = plugin.instances[0]
        assert len(inst.calls_received) == 1
        assert res.tool_calls == 1
        assert res.steps == 2
        assert res.terminal == TerminalReason.SOLVED

        replay = read_replay(replays_dir, res.attempt_id)
        assert len(replay["turns"]) == 1
        tcalls = replay["turns"][0]["tool_calls"]
        assert [tc["id"] for tc in tcalls] == ["tc-1", "tc-2", "tc-3"]
        assert tcalls[0]["executed"] is True
        assert tcalls[1]["executed"] is False
        assert tcalls[2]["executed"] is False
        assert tcalls[1]["result"] == "Attempt has ended."
        assert tcalls[2]["result"] == "Attempt has ended."


def test_chance_reset_resets_steps_in_chance_but_accumulates_total_steps(tmp_path: Path) -> None:
    _, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    with db, bus:
        _seed_batch_and_run(db)
        plugin = FakeGamePlugin()
        puzzle = _make_puzzle(target_steps=3)
        limits = _make_limits(max_steps=4, max_chances=2, max_tool_calls=10)
        client = ScriptedLLMClient(
            _model_cfg(),
            script=[
                # Chance 1: use 3 steps (not enough if target was reset, wait: target=3, so use 2 steps first!)
                ChatResponse(
                    tool_calls=[ToolCall(id="t1", name="move", input={"count": 2})],
                    stop_reason="tool_use",
                    input_tokens=40,
                    output_tokens=10,
                ),
                # Reset chance -> steps_in_chance becomes 0, chances_used becomes 2
                ChatResponse(
                    tool_calls=[ToolCall(id="t2", name="restart", input={})],
                    stop_reason="tool_use",
                    input_tokens=50,
                    output_tokens=10,
                ),
                # Chance 2: use 3 steps -> budget.remaining_steps must be 4 (not 2!) and total_steps == 5
                ChatResponse(
                    tool_calls=[ToolCall(id="t3", name="move", input={"count": 3})],
                    stop_reason="tool_use",
                    input_tokens=60,
                    output_tokens=15,
                ),
            ],
        )

        res = run_level(
            plugin, puzzle, client, limits, bus, 0, "r1", logs_dir, replays_dir, db, None
        )
        inst = plugin.instances[0]
        assert inst.calls_received[2][2].remaining_steps == 4
        assert res.terminal == TerminalReason.SOLVED
        assert res.steps == 5
        assert res.chances_used == 2


# ---------------------------------------------------------------------------
# 2. Persistence Commit Order & Events & Context Overflow
# ---------------------------------------------------------------------------


def test_write_replay_oserror_prevents_sqlite_attempt_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import puregamebench.core.runner as runner_mod

    _, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(runner_mod, "write_replay_atomic", fail_write)

    with db, bus:
        _seed_batch_and_run(db)
        plugin = FakeGamePlugin()
        puzzle = _make_puzzle(target_steps=1)
        client = ScriptedLLMClient(
            _model_cfg(),
            script=[
                ChatResponse(
                    tool_calls=[ToolCall(id="t1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=20,
                    output_tokens=5,
                )
            ],
        )
        with pytest.raises(OSError, match="disk full"):
            run_level(
                plugin,
                puzzle,
                client,
                _make_limits(),
                bus,
                0,
                "r1",
                logs_dir,
                replays_dir,
                db,
                None,
            )

        assert db.query_attempts(run_id="r1") == []


def test_context_length_error_shrinks_and_overflow_terminates_cleanly(tmp_path: Path) -> None:
    _, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    with db, bus:
        _seed_batch_and_run(db, "b1", "r-shrink")
        sub = bus.subscribe(maxsize=256)
        plugin = FakeGamePlugin()
        puzzle = _make_puzzle(target_steps=5)
        limits = _make_limits(max_steps=10, max_tool_calls=10)

        call_counter = {"turn3_failed": False}

        def chat_fn(*, call_idx, messages, **kwargs):
            if call_idx == 0:
                return ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=100,
                    output_tokens=10,
                )
            if call_idx == 1:
                return ChatResponse(
                    tool_calls=[ToolCall(id="c2", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=200,
                    output_tokens=10,
                )
            if call_idx == 2 and not call_counter["turn3_failed"]:
                call_counter["turn3_failed"] = True
                raise ContextLengthError("prompt too long")
            # Retried turn 3 after shrinking: verify truncation notice present and only 1 prior turn left
            user_msgs = [m for m in messages if m.get("role") == "user"]
            assert any("History Truncated" in str(m.get("content")) for m in user_msgs)
            return ChatResponse(
                tool_calls=[ToolCall(id="c3", name="move", input={"count": 3})],
                stop_reason="tool_use",
                input_tokens=120,
                output_tokens=15,
            )

        client = ScriptedLLMClient(_model_cfg(), chat_fn=chat_fn)
        res = run_level(
            plugin, puzzle, client, limits, bus, 0, "r-shrink", logs_dir, replays_dir, db, None
        )
        assert res.terminal == TerminalReason.SOLVED
        assert res.truncated_turns == 1

        events = sub.drain()
        assert any(e.type == "turn_truncated" and e.payload["total_truncated_turns"] == 1 for e in events)
        # Ensure all EventBus payloads are strictly JSON-serializable
        for ev in events:
            json.dumps(ev.payload)

        # Verify raw JSONL contains truncation record & replay does NOT expose raw messages
        raw_lines = [json.loads(line) for line in res.raw_log_path.read_text(encoding="utf-8").splitlines()]
        assert any(r["record_type"] == "truncation" for r in raw_lines)
        replay = read_replay(replays_dir, res.attempt_id)
        assert "messages" not in replay
        assert replay["secret_truth"] == {"secret": f"secret-{puzzle.id}"}
        assert replay["turns"][-1]["truncated_before_turn"] == 1
        # During gameplay, snapshot(reveal_secret=True) was only called at the very end
        inst = plugin.instances[0]
        assert inst.reveal_flags_during_play[:-1] and all(
            f is False for f in inst.reveal_flags_during_play[:-1]
        )
        assert inst.reveal_flags_during_play[-1] is True

        # Now verify ContextOverflowError when shrink cannot drop below 1 turn
        db.upsert_run("r-ovf", batch_id="b1", game_id="fake_game", model="fake-model", expected_count=1)
        ovf_client = ScriptedLLMClient(_model_cfg(), script=[ContextLengthError("too huge even at turn 1")])
        res_ovf = run_level(
            plugin, puzzle, ovf_client, limits, bus, 0, "r-ovf", logs_dir, replays_dir, db, None
        )
        assert res_ovf.terminal == TerminalReason.CONTEXT_OVERFLOW
        assert res_ovf.passed is False


# ---------------------------------------------------------------------------
# 3. Monotonic Deadline & Stream Abort with Partial Token Preservation
# ---------------------------------------------------------------------------


def test_monotonic_deadline_aborts_slow_stream_and_preserves_tokens(tmp_path: Path) -> None:
    _, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    with db, bus:
        _seed_batch_and_run(db)
        plugin = FakeGamePlugin()
        puzzle = _make_puzzle(target_steps=5)
        limits = _make_limits(max_duration_sec=0.05)

        def slow_chat(*, call_idx, messages, tools, on_token, on_token_counts, deadline_mono, stop_event):
            assert deadline_mono is not None
            if on_token_counts:
                on_token_counts(240, 45)
            if on_token:
                on_token("thinking...")
            # Simulate slow chunks exceeding 0.05s deadline
            while time.monotonic() < deadline_mono:
                time.sleep(0.01)
            raise DeadlineExceededError("Level deadline exceeded")

        client = ScriptedLLMClient(_model_cfg(), chat_fn=slow_chat)
        res = run_level(
            plugin, puzzle, client, limits, bus, 0, "r1", logs_dir, replays_dir, db, None
        )
        assert res.terminal == TerminalReason.OUT_OF_TIME
        assert res.passed is False
        assert res.input_tokens == 240
        assert res.output_tokens == 45
        attempts = db.query_attempts(run_id="r1")
        assert len(attempts) == 1
        assert attempts[0]["terminal"] == "out_of_time"
        assert attempts[0]["input_tokens"] == 240
        assert attempts[0]["output_tokens"] == 45


def test_empty_response_limit_terminates(tmp_path: Path) -> None:
    _, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    with db, bus:
        _seed_batch_and_run(db)
        plugin = FakeGamePlugin()
        puzzle = _make_puzzle()
        limits = _make_limits(max_empty_retries=2)
        client = ScriptedLLMClient(
            _model_cfg(),
            script=[
                ChatResponse(tool_calls=[], stop_reason="end_turn", input_tokens=20, output_tokens=5, text="hmm"),
                ChatResponse(tool_calls=[], stop_reason="end_turn", input_tokens=30, output_tokens=5, text="still thinking"),
            ],
        )
        res = run_level(
            plugin, puzzle, client, limits, bus, 0, "r1", logs_dir, replays_dir, db, None
        )
        assert res.terminal == TerminalReason.EMPTY_RESPONSE_LIMIT
        assert res.input_tokens == 50
        assert res.output_tokens == 10


# ---------------------------------------------------------------------------
# 4. compute_ranking Tie-Breaking & Interrupted Intersection Tests
# ---------------------------------------------------------------------------


def _attempt(
    game_id: str,
    level_id: str,
    *,
    tier: Tier = "easy",
    passed: bool = True,
    terminal: TerminalReason = TerminalReason.SOLVED,
    input_tokens: int = 100,
    cache_read: int = 0,
    cache_creation: int = 0,
    output_tokens: int = 20,
    duration_ms: int = 100,
    steps: int = 5,
) -> LevelAttemptResult:
    score = {"easy": 1.0, "medium": 2.0, "hard": 3.0}[tier] if passed else 0.0
    return LevelAttemptResult(
        attempt_id=f"att-{game_id}-{level_id}",
        run_id="r",
        game_id=game_id,
        level_id=level_id,
        puzzle_hash=f"ph-{level_id}",
        tier=tier,
        passed=passed,
        score=score,
        terminal=terminal,
        steps=steps,
        tool_calls=1,
        chances_used=1,
        input_tokens=input_tokens,
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_creation,
        output_tokens=output_tokens,
        duration_ms=duration_ms,
        truncated_turns=0,
        replay_relpath=None,
        raw_log_relpath=None,
    )


def test_compute_ranking_tiebreakers_and_identity() -> None:
    entries = [
        ModelBatchStats(
            model="claude",
            thinking="none",
            weighted_score=5.0,
            max_weighted_score=6.0,
            passed_count=3,
            completed_count=4,
            total_count=4,
            total_input_tokens=500,  # incl cache
            total_output_tokens=100,  # total=600
            total_duration_ms=1000,
            total_steps=20,
        ),
        ModelBatchStats(
            model="claude",
            thinking="max",  # separate identity!
            weighted_score=5.0,
            max_weighted_score=6.0,
            passed_count=3,
            completed_count=4,
            total_count=4,
            total_input_tokens=400,
            total_output_tokens=100,  # total=500 -> beats thinking="none"
            total_duration_ms=1200,
            total_steps=30,
        ),
        ModelBatchStats(
            model="gpt",
            thinking="none",
            weighted_score=5.0,
            max_weighted_score=6.0,
            passed_count=3,
            completed_count=4,
            total_count=4,
            total_input_tokens=400,
            total_output_tokens=100,  # same 500 tok, faster duration 900ms!
            total_duration_ms=900,
            total_steps=40,
        ),
        ModelBatchStats(
            model="deepseek",
            thinking="none",
            weighted_score=5.0,
            max_weighted_score=6.0,
            passed_count=3,
            completed_count=4,
            total_count=4,
            total_input_tokens=400,
            total_output_tokens=100,  # same 500 tok, same 900ms, fewer steps (25 < 40)!
            total_duration_ms=900,
            total_steps=25,
        ),
        ModelBatchStats(
            model="deepseek-tie",
            thinking="none",
            weighted_score=5.0,
            max_weighted_score=6.0,
            passed_count=3,
            completed_count=4,
            total_count=4,
            total_input_tokens=400,
            total_output_tokens=100,
            total_duration_ms=900,
            total_steps=25,  # exact 4-way tie with deepseek!
        ),
    ]
    ranked = compute_ranking(entries)
    assert [(r.rank, r.model, r.thinking) for r in ranked] == [
        (1, "deepseek", "none"),
        (1, "deepseek-tie", "none"),
        (3, "gpt", "none"),
        (4, "claude", "max"),
        (5, "claude", "none"),
    ]


def test_compute_ranking_interrupted_uses_common_level_intersection() -> None:
    # Model A completed 5 levels: l1+l2 took 200 tok, l3..l5 took 800 tok -> 1000 tok total.
    # Model B completed 2 levels: l1+l2 took 300 tok -> 300 tok total.
    # Over the common 2-level intersection, Model A wins (200 < 300) and retains completed_count=5!
    stats_a = ModelBatchStats(
        model="model-A",
        thinking="none",
        attempts=[
            _attempt("g1", "l1", input_tokens=80, output_tokens=20),
            _attempt("g1", "l2", input_tokens=80, output_tokens=20),
            _attempt("g1", "l3", input_tokens=200, output_tokens=50),
            _attempt("g1", "l4", input_tokens=200, output_tokens=50),
            _attempt("g1", "l5", input_tokens=250, output_tokens=50),
        ],
    )
    stats_b = ModelBatchStats(
        model="model-B",
        thinking="none",
        attempts=[
            _attempt("g1", "l1", input_tokens=120, output_tokens=30),
            _attempt("g1", "l2", input_tokens=120, output_tokens=30),
        ],
    )
    common = {("g1", "l1"), ("g1", "l2")}
    ranked = compute_ranking([stats_a, stats_b], common_level_keys=common)
    assert len(ranked) == 2
    assert ranked[0].rank == 1
    assert ranked[0].model == "model-A"
    assert ranked[0].total_tokens == 200
    assert ranked[0].evaluated_count == 2
    assert ranked[0].completed_count == 5

    assert ranked[1].rank == 2
    assert ranked[1].model == "model-B"
    assert ranked[1].total_tokens == 300
    assert ranked[1].evaluated_count == 2
    assert ranked[1].completed_count == 2


# ---------------------------------------------------------------------------
# 5. Orchestrator 3-Way Concurrency, Interrupt, and --resume Tests
# ---------------------------------------------------------------------------


def test_orchestrator_3_way_concurrency_queueing_and_client_isolation(tmp_path: Path) -> None:
    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    puzzles = [_make_puzzle("fake-easy-01", target_steps=1)]
    models = [_model_cfg(f"m{i}") for i in range(4)]

    lock = threading.Lock()
    active_count = 0
    max_active = 0
    three_entered = threading.Barrier(3, timeout=5.0)
    client_ids_by_model: dict[str, int] = {}
    slots_seen: list[int] = []

    def client_factory(cfg: ModelConfig):
        def chat_fn(**kwargs):
            nonlocal active_count, max_active
            with lock:
                active_count += 1
                max_active = max(max_active, active_count)
                cur_max = max_active
            try:
                if cfg.llm_model in ("m0", "m1", "m2") and cur_max <= 3:
                    # Wait until first 3 models are simultaneously active
                    try:
                        three_entered.wait(timeout=2.0)
                    except threading.BrokenBarrierError:
                        pass
                time.sleep(0.02)
                return ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=50 + int(cfg.llm_model[1:]),
                    output_tokens=10,
                )
            finally:
                with lock:
                    active_count -= 1

        client = ScriptedLLMClient(cfg, chat_fn=chat_fn)
        with lock:
            client_ids_by_model[cfg.llm_model] = id(client)
        return client

    with db, bus:
        sub = bus.subscribe(maxsize=512)
        orch = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=client_factory,
            data_dir=data_dir,
        )
        summary = orch.run_batch(
            models=models,
            games_and_puzzles=[(plugin, puzzles)],
            suite_meta=SuiteMeta(
                suite_type="official",
                suite_id="v0.1",
                suite_version="v0.1",
                game_file_hashes={"fake_game": "hash-1"},
            ),
            display_concurrency=3,
        )

        assert isinstance(summary, BatchSummary)
        assert summary.status == "complete"
        assert summary.interrupted is False
        assert max_active == 3
        assert len(set(client_ids_by_model.values())) == 4
        assert len(summary.ranking) == 4
        assert [r.model for r in summary.ranking] == ["m0", "m1", "m2", "m3"]

        events = sub.drain()
        slot_events = [e for e in events if e.type == "slot_assigned"]
        slots_seen = [e.payload["slot"] for e in slot_events]
        assert len(slot_events) == 4
        assert all(s in (0, 1, 2) for s in slots_seen)
        assert events[0].type == "batch_started"
        assert events[-1].type == "batch_finished"
        assert len(events[-1].payload["ranking"]) == 4

        runs = db.query_all_runs(batch_id=summary.batch_id)
        assert len(runs) == 4
        assert all(r["is_complete"] is True for r in runs)


def test_orchestrator_stop_event_stops_queue_flushes_and_ranks_intersection(tmp_path: Path) -> None:
    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    puzzles = [
        _make_puzzle("fake-easy-01", target_steps=1),
        _make_puzzle("fake-easy-02", target_steps=1),
        _make_puzzle("fake-easy-03", target_steps=1),
    ]
    models = [_model_cfg("fast"), _model_cfg("slow"), _model_cfg("queued-1"), _model_cfg("queued-2")]
    stop_event = threading.Event()
    started_models: list[str] = []
    lock = threading.Lock()

    slow_hit_l2 = threading.Event()
    fast_entered_l3 = threading.Event()

    def client_factory(cfg: ModelConfig):
        with lock:
            started_models.append(cfg.llm_model)

        def chat_fn(*, call_idx, messages, **kwargs):
            user_txt = str(messages[1].get("content", "")) if len(messages) >= 2 else ""
            if cfg.llm_model == "slow" and "fake-easy-02" in user_txt:
                fast_entered_l3.wait(timeout=2.0)
                slow_hit_l2.set()
                stop_event.set()
                raise RunCancelledError("ctrl+c")
            if cfg.llm_model == "fast":
                if "fake-easy-01" in user_txt:
                    return ChatResponse(
                        tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                        stop_reason="tool_use",
                        input_tokens=15,
                        output_tokens=5,
                    )
                if "fake-easy-02" in user_txt:
                    return ChatResponse(
                        tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                        stop_reason="tool_use",
                        input_tokens=400,
                        output_tokens=100,
                    )
                # On level 3, signal fast finished l1+l2 and wait until slow triggers stop_event
                fast_entered_l3.set()
                slow_hit_l2.wait(timeout=2.0)
                return ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=10,
                    output_tokens=5,
                )
            return ChatResponse(
                tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                stop_reason="tool_use",
                input_tokens=30,
                output_tokens=10,
            )

        return ScriptedLLMClient(cfg, chat_fn=chat_fn)

    with db, bus:
        sub = bus.subscribe(maxsize=512)
        orch = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=client_factory,
            data_dir=data_dir,
        )
        summary = orch.run_batch(
            models=models,
            games_and_puzzles=[(plugin, puzzles)],
            suite_meta={"suite_type": "official", "suite_id": "v0.1", "suite_version": "v0.1"},
            display_concurrency=2,
            stop_event=stop_event,
        )

        assert summary.interrupted is True
        assert summary.status == "interrupted"
        assert summary.common_level_keys == {("fake_game", "fake-easy-01")}
        # Queued models must NOT start once stop_event is set
        assert "queued-1" not in started_models
        assert "queued-2" not in started_models

        by_model = {r.model: r for r in summary.ranking}
        assert by_model["fast"].rank == 1
        assert by_model["fast"].total_tokens == 20
        assert by_model["fast"].completed_count == 2
        assert by_model["fast"].evaluated_count == 1
        assert by_model["slow"].rank == 2
        assert by_model["slow"].total_tokens == 40
        assert by_model["slow"].completed_count == 1
        assert by_model["slow"].evaluated_count == 1
        assert by_model["queued-1"].completed_count == 0
        assert by_model["queued-2"].completed_count == 0

        events = sub.drain()
        assert events[-1].type == "batch_finished"
        assert events[-1].payload["interrupted"] is True
        batch_row = db.get_batch(summary.batch_id)
        assert batch_row is not None
        assert batch_row["status"] == "interrupted"


def test_orchestrator_resume_skips_completed_and_reruns_api_error_and_interrupted(
    tmp_path: Path,
) -> None:
    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    puzzles = [
        _make_puzzle("fake-easy-01", tier="easy", target_steps=1),
        _make_puzzle("fake-medium-01", tier="medium", target_steps=1),
        _make_puzzle("fake-hard-01", tier="hard", target_steps=1),
    ]
    models = [_model_cfg("m1")]

    # First run: l1 -> solved, l2 -> api_error, l3 -> interrupted
    stop1 = threading.Event()
    calls_run1: list[str] = []

    def factory_run1(cfg: ModelConfig):
        def chat_fn(*, messages, **kwargs):
            user_txt = str(messages[1].get("content", ""))
            if "fake-easy-01" in user_txt:
                calls_run1.append("fake-easy-01")
                return ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=100,
                    output_tokens=20,
                )
            if "fake-medium-01" in user_txt:
                calls_run1.append("fake-medium-01")
                raise RuntimeError("503 upstream failure")
            calls_run1.append("fake-hard-01")
            stop1.set()
            raise RunCancelledError("Ctrl+C")

        return ScriptedLLMClient(cfg, chat_fn=chat_fn)

    with db, bus:
        orch1 = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=factory_run1,
            data_dir=data_dir,
        )
        summary1 = orch1.run_batch(
            models=models,
            games_and_puzzles=[(plugin, puzzles)],
            suite_meta=SuiteMeta(
                suite_type="official",
                suite_id="v0.1",
                suite_version="v0.1",
                game_file_hashes={"fake_game": "gh-1"},
            ),
            stop_event=stop1,
        )

        assert calls_run1 == ["fake-easy-01", "fake-medium-01", "fake-hard-01"]
        assert summary1.interrupted is True
        runs1 = db.query_all_runs(batch_id=summary1.batch_id)
        assert len(runs1) == 1
        assert runs1[0]["is_complete"] is False

        # Second run (--resume): MUST skip fake-easy-01, ONLY re-run fake-medium-01 & fake-hard-01!
        calls_run2: list[str] = []

        def factory_run2(cfg: ModelConfig):
            def chat_fn(*, messages, **kwargs):
                user_txt = str(messages[1].get("content", ""))
                for lid in ("fake-easy-01", "fake-medium-01", "fake-hard-01"):
                    if lid in user_txt:
                        calls_run2.append(lid)
                return ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=150,
                    output_tokens=30,
                )

            return ScriptedLLMClient(cfg, chat_fn=chat_fn)

        orch2 = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=factory_run2,
            data_dir=data_dir,
        )
        summary2 = orch2.run_batch(
            models=models,
            games_and_puzzles=[(plugin, puzzles)],
            suite_meta=SuiteMeta(
                suite_type="official",
                suite_id="v0.1",
                suite_version="v0.1",
                game_file_hashes={"fake_game": "gh-1"},
            ),
            resume_batch_id=summary1.batch_id,
        )

        assert calls_run2 == ["fake-medium-01", "fake-hard-01"]
        assert summary2.batch_id == summary1.batch_id
        assert summary2.interrupted is False
        assert summary2.status == "complete"

        runs2 = db.query_all_runs(batch_id=summary1.batch_id)
        assert len(runs2) == 1
        assert runs2[0]["is_complete"] is True
        assert runs2[0]["passed_count"] == 3
        assert runs2[0]["total_count"] == 3
        assert runs2[0]["weighted_score"] == 7.5
        assert runs2[0]["max_weighted_score"] == 7.5
        assert runs2[0]["rules_version"] == "2.0"
        assert runs2[0]["total_input_tokens"] == 100 + 150 + 150
        assert runs2[0]["total_output_tokens"] == 20 + 30 + 30

        assert len(summary2.ranking) == 1
        assert summary2.ranking[0].passed_count == 3
        assert summary2.ranking[0].weighted_score == 7.5


def test_compute_ranking_and_interrupt_do_not_rank_zero_eval_queued_model_first(
    tmp_path: Path,
) -> None:
    """Queued unstarted (0-evaluated) models must rank below active 0-score models."""
    # Direct compute_ranking check
    started_a = ModelBatchStats(
        model="started-a",
        thinking="none",
        attempts=[
            _attempt(
                "fake_game",
                "fake-easy-01",
                passed=False,
                terminal=TerminalReason.DEADLOCK,
                input_tokens=100,
                output_tokens=20,
            )
        ],
    )
    started_b = ModelBatchStats(
        model="started-b",
        thinking="none",
        attempts=[
            _attempt(
                "fake_game",
                "fake-easy-01",
                passed=False,
                terminal=TerminalReason.DEADLOCK,
                input_tokens=60,
                output_tokens=20,
            )
        ],
    )
    queued_unstarted = ModelBatchStats(model="queued-never-started", thinking="none")

    ranked = compute_ranking(
        [started_a, started_b, queued_unstarted],
        common_level_keys={("fake_game", "fake-easy-01")},
    )
    assert [(r.rank, r.model, r.evaluated_count) for r in ranked] == [
        (1, "started-b", 1),
        (2, "started-a", 1),
        (3, "queued-never-started", 0),
    ]

    # End-to-end Orchestrator check with display_concurrency=2, 3 models
    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)

    def deadlock_handler(inst, name, args, budget):
        return StepOutcome(
            feedback="Deadlock.",
            steps_delta=1,
            terminal=TerminalReason.DEADLOCK,
        )

    plugin = FakeGamePlugin(handler=deadlock_handler)
    puzzles = [
        _make_puzzle("fake-easy-01", target_steps=1),
        _make_puzzle("fake-easy-02", target_steps=1),
    ]
    models = [_model_cfg("active-high"), _model_cfg("active-low"), _model_cfg("queued")]
    stop_event = threading.Event()
    slow_hit_l2 = threading.Event()
    high_entered_l2 = threading.Event()

    def client_factory(cfg: ModelConfig):
        def chat_fn(*, messages, **kwargs):
            user_txt = str(messages[1].get("content", "")) if len(messages) >= 2 else ""
            if cfg.llm_model == "active-low" and "fake-easy-02" in user_txt:
                high_entered_l2.wait(timeout=2.0)
                slow_hit_l2.set()
                stop_event.set()
                raise RunCancelledError("ctrl+c")
            if cfg.llm_model == "active-high" and "fake-easy-02" in user_txt:
                high_entered_l2.set()
                slow_hit_l2.wait(timeout=2.0)
            tok = 200 if cfg.llm_model == "active-high" else 50
            return ChatResponse(
                tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                stop_reason="tool_use",
                input_tokens=tok,
                output_tokens=10,
            )

        return ScriptedLLMClient(cfg, chat_fn=chat_fn)

    with db, bus:
        orch = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=client_factory,
            data_dir=data_dir,
        )
        summary = orch.run_batch(
            models=models,
            games_and_puzzles=[(plugin, puzzles)],
            suite_meta=SuiteMeta(suite_type="official", suite_id="v0.1"),
            display_concurrency=2,
            stop_event=stop_event,
        )

        assert summary.interrupted is True
        assert summary.common_level_keys == {("fake_game", "fake-easy-01")}
        by_model = {r.model: r for r in summary.ranking}
        assert by_model["active-low"].rank == 1
        assert by_model["active-high"].rank == 2
        assert by_model["queued"].rank == 3
        assert by_model["queued"].evaluated_count == 0


def test_resume_with_concurrent_stop_event_keeps_completed_games_complete_and_loads_history(
    tmp_path: Path,
) -> None:
    """Concurrent stop_event on another model must not mark completed resumed games interrupted or skip history."""
    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    g1 = FakeGamePlugin("game_one")
    g2 = FakeGamePlugin("game_two")
    g3 = FakeGamePlugin("game_three")
    p1 = [_make_puzzle("g1-easy-01", game_id="game_one", target_steps=1)]
    p2 = [_make_puzzle("g2-easy-01", game_id="game_two", target_steps=1)]
    p3 = [_make_puzzle("g3-easy-01", game_id="game_three", target_steps=1)]
    models = [_model_cfg("m1"), _model_cfg("m2")]

    # Run 1: m1 completes g1 and g3, fails g2 with api_error; m2 completes g1 and g2, fails g3 with api_error.
    def factory_run1(cfg: ModelConfig):
        def chat_fn(*, messages, **kwargs):
            user_txt = str(messages[1].get("content", ""))
            if cfg.llm_model == "m1" and "g2-easy-01" in user_txt:
                raise RuntimeError("transient m1 g2 failure")
            if cfg.llm_model == "m2" and "g3-easy-01" in user_txt:
                raise RuntimeError("transient m2 g3 failure")
            return ChatResponse(
                tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                stop_reason="tool_use",
                input_tokens=40,
                output_tokens=10,
            )

        return ScriptedLLMClient(cfg, chat_fn=chat_fn)

    with db, bus:
        orch1 = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=factory_run1,
            data_dir=data_dir,
        )
        summary1 = orch1.run_batch(
            models=models,
            games_and_puzzles=[(g1, p1), (g2, p2), (g3, p3)],
            suite_meta=SuiteMeta(suite_type="official", suite_id="v0.1"),
            display_concurrency=2,
        )

        # Run 2 (--resume): m1 finishes g2-easy-01 cleanly and THEN m2 triggers stop2 in g3-easy-01
        # (Wait: force m2 to hit stop2 while m1 is on g2's boundary, OR m1 solves g2 after stop2?
        # Here m2 pauses until m1 starts g2, m1 solves g2, then m2 triggers stop2 BEFORE m1 checks g3!)
        stop2 = threading.Event()
        m1_g2_done = threading.Event()
        stop2_set = threading.Event()

        # Also hook event_bus or db to synchronize m1 leaving g2 and entering g3?
        # Simpler: inspect m1's run_level return by letting m1 finish g2, then sleep 0 before g3 via a thin plugin hook or test both:
        # Actually, test TWO concurrent races cleanly:
        # 1) m2 sets stop2 INSIDE m1's g2-easy-01 right AFTER m1 returns ChatResponse? No, runner checks stop2 after chat!
        #    Wait: inside instance.apply_tool_call! When m1 executes g2-easy-01 apply_tool_call -> m1_g2_applied.set(), wait stop2_set.wait()!
        #    That simulates stop_event firing RIGHT AFTER m1's final puzzle of g2 is solved, BEFORE run_status & g3 check!
        m1_g2_applied = threading.Event()

        orig_create = g2.create_instance

        def race_create_g2(puzzle: PuzzleSpec):
            inst = orig_create(puzzle)
            orig_apply = inst.apply_tool_call

            def wrapped_apply(name, arguments, budget):
                out = orig_apply(name, arguments, budget)
                m1_g2_applied.set()
                stop2_set.wait(timeout=2.0)
                return out

            inst.apply_tool_call = wrapped_apply  # type: ignore[method-assign]
            return inst

        g2.create_instance = race_create_g2  # type: ignore[method-assign]

        def factory_run2(cfg: ModelConfig):
            def chat_fn(*, messages, **kwargs):
                user_txt = str(messages[1].get("content", ""))
                if cfg.llm_model == "m2" and "g3-easy-01" in user_txt:
                    m1_g2_applied.wait(timeout=2.0)
                    stop2.set()
                    stop2_set.set()
                    raise RunCancelledError("ctrl+c from m2")
                return ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=50,
                    output_tokens=15,
                )

            return ScriptedLLMClient(cfg, chat_fn=chat_fn)

        sub = bus.subscribe(maxsize=512)
        orch2 = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=factory_run2,
            data_dir=data_dir,
        )
        summary2 = orch2.run_batch(
            models=models,
            games_and_puzzles=[(g1, p1), (g2, p2), (g3, p3)],
            suite_meta=SuiteMeta(suite_type="official", suite_id="v0.1"),
            display_concurrency=2,
            resume_batch_id=summary1.batch_id,
            stop_event=stop2,
        )

        # m1 completed ALL 3 games cleanly even though stop2 fired right after m1 solved g2!
        m1_runs = {
            r["game_id"]: r
            for r in db.query_all_runs(batch_id=summary1.batch_id, model="m1")
        }
        assert m1_runs["game_one"]["status"] == "complete"
        assert m1_runs["game_one"]["is_complete"] is True
        assert m1_runs["game_two"]["status"] == "complete"
        assert m1_runs["game_two"]["is_complete"] is True
        assert m1_runs["game_three"]["status"] == "complete"
        assert m1_runs["game_three"]["is_complete"] is True

        m1_stats = next(s for s in summary2.models if s.model == "m1")
        assert m1_stats.completed_count == 3
        assert len(m1_stats.attempts) == 3

        events = sub.drain()
        m1_finished = [
            e for e in events if e.type == "model_finished" and e.payload["model"] == "m1"
        ][-1]
        assert m1_finished.payload["status"] == "complete"

        # Now also verify: when m1 IS interrupted in g1 during --resume, already-completed g3 history still loads!
        g2.create_instance = orig_create  # restore
        stop3 = threading.Event()
        # Reset m1's g1 to api_error so g1 needs re-running while g2 and g3 are complete
        g1_run_id = m1_runs["game_one"]["run_id"]
        db.record_attempt(
            "att-m1-g1-err",
            run_id=g1_run_id,
            game_id="game_one",
            level_id="g1-easy-01",
            puzzle_hash=p1[0].puzzle_hash,
            tier="easy",
            passed=False,
            score=0.0,
            terminal=TerminalReason.API_ERROR,
            finished_at="2099-01-01T00:00:00Z",
        )
        db.flush()

        def factory_run3(cfg: ModelConfig):
            def chat_fn(*, messages, **kwargs):
                stop3.set()
                raise RunCancelledError("ctrl+c in g1")

            return ScriptedLLMClient(cfg, chat_fn=chat_fn)

        orch3 = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=factory_run3,
            data_dir=data_dir,
        )
        summary3 = orch3.run_batch(
            models=[_model_cfg("m1")],
            games_and_puzzles=[(g1, p1), (g2, p2), (g3, p3)],
            suite_meta=SuiteMeta(suite_type="official", suite_id="v0.1"),
            resume_batch_id=summary1.batch_id,
            stop_event=stop3,
        )
        m1_s3 = summary3.models[0]
        # g2 and g3 historical completed attempts must still be present even though g1 was interrupted!
        assert m1_s3.completed_count == 2
        assert {(a.game_id, a.level_id) for a in m1_s3.attempts if a.passed} == {
            ("game_two", "g2-easy-01"),
            ("game_three", "g3-easy-01"),
        }


def test_orchestrator_uncaught_worker_exception_does_not_mark_batch_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uncaught worker exceptions must mark batch 'failed' (never 'complete') before re-raising."""
    import puregamebench.core.runner as runner_mod

    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    puzzles = [_make_puzzle("fake-easy-01", target_steps=1)]
    models = [_model_cfg("m1")]

    def fail_write(*args, **kwargs):
        raise OSError("simulated replay disk failure")

    monkeypatch.setattr(runner_mod, "write_replay_atomic", fail_write)

    def client_factory(cfg: ModelConfig):
        return ScriptedLLMClient(
            cfg,
            script=[
                ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=20,
                    output_tokens=5,
                )
            ],
        )

    with db, bus:
        sub = bus.subscribe(maxsize=256)
        orch = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=client_factory,
            data_dir=data_dir,
        )
        with pytest.raises(OSError, match="simulated replay disk failure"):
            orch.run_batch(
                models=models,
                games_and_puzzles=[(plugin, puzzles)],
                suite_meta=SuiteMeta(suite_type="official", suite_id="v0.1"),
            )

        batches = db.query_batches()
        assert len(batches) == 1
        assert batches[0]["status"] == "failed"
        assert orch.last_batch_id == batches[0]["batch_id"]

        runs = db.query_all_runs(batch_id=batches[0]["batch_id"])
        assert len(runs) == 1
        assert runs[0]["status"] != "running"
        assert runs[0]["is_complete"] is False

        events = sub.drain()
        finished_ev = next(e for e in events if e.type == "batch_finished")
        assert finished_ev.payload["status"] == "failed"
        assert "simulated replay disk failure" in str(finished_ev.payload.get("error"))


def test_orchestrator_resume_subset_preserves_max_weighted_score(tmp_path: Path) -> None:
    """Resuming a multi-level run with --levels subset keeps max_weighted_score >= weighted_score."""
    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    p_easy = _make_puzzle("fake-easy-01", tier="easy", target_steps=1)
    p_hard = _make_puzzle("fake-hard-01", tier="hard", target_steps=1)
    models = [_model_cfg("m1")]

    def client_factory_initial(cfg: ModelConfig):
        def chat_fn(messages, **_kwargs):
            sys_and_user = json.dumps(messages)
            if "fake-easy-01" in sys_and_user:
                return ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=10,
                    output_tokens=5,
                )
            raise RuntimeError("transient outage on hard level")

        return ScriptedLLMClient(cfg, chat_fn=chat_fn)

    def client_factory_resume(cfg: ModelConfig):
        return ScriptedLLMClient(
            cfg,
            script=[
                ChatResponse(
                    tool_calls=[ToolCall(id="c2", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=10,
                    output_tokens=5,
                )
            ],
        )

    with db, bus:
        orch1 = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=client_factory_initial,
            data_dir=data_dir,
        )
        s1 = orch1.run_batch(
            models=models,
            games_and_puzzles=[(plugin, [p_easy, p_hard])],
            suite_meta=SuiteMeta(
                suite_type="official",
                suite_id="v1.0",
                expected_counts={"fake_game": 2},
            ),
        )
        assert s1.models[0].weighted_score == pytest.approx(1.25)
        assert s1.models[0].max_weighted_score == pytest.approx(5.0)

        # Resume with ONLY the hard level filtered (subset --levels fake-hard-01)
        orch2 = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=client_factory_resume,
            data_dir=data_dir,
        )
        s2 = orch2.run_batch(
            models=models,
            games_and_puzzles=[(plugin, [p_hard])],
            suite_meta=SuiteMeta(
                suite_type="official",
                suite_id="v1.0",
                expected_counts={"fake_game": 2},
            ),
            resume_batch_id=s1.batch_id,
        )
        runs = db.query_all_runs(batch_id=s1.batch_id)
        assert len(runs) == 1
        assert runs[0]["weighted_score"] == pytest.approx(5.0)
        assert runs[0]["max_weighted_score"] >= runs[0]["weighted_score"]
        assert runs[0]["max_weighted_score"] == pytest.approx(5.0)
        assert s2.models[0].max_weighted_score == pytest.approx(5.0)


def test_runner_deadline_exceeded_logs_partial_stream_diagnostics(tmp_path: Path) -> None:
    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    puzzle = _make_puzzle("fake-easy-01", target_steps=1)

    class _SlowClient:
        config = _model_cfg("slow-stream")

        def chat(self, messages, tools, *, on_token=None, on_token_counts=None, **kwargs):
            if on_token_counts:
                on_token_counts(1631, 1)
            if on_token:
                on_token("partial ")
                on_token("reasoning")
            raise DeadlineExceededError("timeout")

    with db, bus:
        _seed_batch_and_run(db, batch_id="b-diag", run_id="r-diag")
        res = run_level(
            plugin=plugin,
            puzzle=puzzle,
            client=_SlowClient(),  # type: ignore[arg-type]
            limits=LevelLimits(max_duration_sec=10, max_tool_calls=5, max_steps=5, max_batch_size=5),
            event_bus=bus,
            db=db,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            data_dir=data_dir,
            batch_id="b-diag",
            run_id="r-diag",
            slot=0,
            level_index=1,
            levels_total=1,
        )
        assert res.terminal == TerminalReason.OUT_OF_TIME
        log_path = data_dir / res.raw_log_relpath
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ev = [r for r in records if r.get("record_type") == "deadline_exceeded"][0]
        assert ev["partial_input_tokens"] == 1631
        assert ev["partial_output_tokens"] == 1
        assert ev["stream_chunks"] == 2
        assert ev["partial_chars"] == len("partial reasoning")
        assert ev["partial_excerpt"] == "partial reasoning"
        assert ev["elapsed_ms"] >= 0
        assert ev["idle_since_last_chunk_ms"] >= 0


def test_runner_retries_transient_midstream_disconnect_and_logs_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import puregamebench.core.runner as runner_mod

    monkeypatch.setattr(runner_mod, "_TRANSIENT_BACKOFF_SECS", (0.0, 0.0))
    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    puzzle = _make_puzzle("fake-easy-01", target_steps=1)

    class _RemoteProtocolError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    calls = 0

    class _FlakyClient:
        config = _model_cfg("flaky-stream")

        def chat(self, messages, tools, *, on_token=None, on_token_counts=None, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                if on_token:
                    on_token("partial ")
                try:
                    raise _RemoteProtocolError("peer closed connection")
                except _RemoteProtocolError as root:
                    raise APIConnectionError("Connection error.") from root
            return ChatResponse(
                tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                stop_reason="tool_use",
                input_tokens=50,
                output_tokens=10,
            )

    with db, bus:
        _seed_batch_and_run(db, batch_id="b-retry", run_id="r-retry")
        res = run_level(
            plugin=plugin,
            puzzle=puzzle,
            client=_FlakyClient(),  # type: ignore[arg-type]
            limits=LevelLimits(max_duration_sec=30, max_tool_calls=5, max_steps=5, max_batch_size=5),
            event_bus=bus,
            db=db,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            data_dir=data_dir,
            batch_id="b-retry",
            run_id="r-retry",
            slot=0,
            level_index=1,
            levels_total=1,
        )
        assert calls == 2
        assert res.terminal == TerminalReason.SOLVED
        assert res.passed is True
        log_path = data_dir / res.raw_log_relpath
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        retries = [r for r in records if r.get("record_type") == "api_retry"]
        assert len(retries) == 1
        assert retries[0]["error_type"] == "APIConnectionError"
        assert "peer closed connection" in retries[0]["error_cause"]
        assert retries[0]["stream_chunks"] == 1
        assert retries[0]["partial_chars"] == len("partial ")


def test_runner_speed_bonus_excludes_api_retry_overhead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wasted stream duration and backoff sleep from api_retry must not penalize speed bonus."""
    import puregamebench.core.runner as runner_mod

    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    puzzle = _make_puzzle("fake-medium-01", tier="medium", target_steps=1)

    clock = [1000.0]
    monkeypatch.setattr(runner_mod.time, "monotonic", lambda: clock[0])

    def _fake_sleep(sec: float, _stop: Any = None) -> bool:
        clock[0] += float(sec)
        return False

    monkeypatch.setattr(runner_mod, "_sleep_interruptible", _fake_sleep)
    monkeypatch.setattr(runner_mod, "_TRANSIENT_BACKOFF_SECS", (2.0, 5.0))

    calls = 0

    class APIConnectionError(Exception):
        pass

    class _FlakySlowClient:
        model = "fake-model"
        thinking = "none"

        def chat(self, messages: Any, tools: Any, on_token: Any = None, **kwargs: Any) -> ChatResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                clock[0] += 35.0  # wasted time before mid-stream disconnect
                raise APIConnectionError("Connection error.")
            clock[0] += 10.0  # actual solving call duration (<= 30s tier)
            return ChatResponse(
                tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                stop_reason="tool_use",
                input_tokens=50,
                output_tokens=10,
            )

    with db, bus:
        _seed_batch_and_run(db, batch_id="b-retry-spd", run_id="r-retry-spd")
        res = run_level(
            plugin=plugin,
            puzzle=puzzle,
            client=_FlakySlowClient(),  # type: ignore[arg-type]
            limits=LevelLimits(max_duration_sec=600, max_tool_calls=5, max_steps=5, max_batch_size=5),
            event_bus=bus,
            db=db,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            data_dir=data_dir,
            batch_id="b-retry-spd",
            run_id="r-retry-spd",
            slot=0,
            level_index=1,
            levels_total=1,
        )
        assert calls == 2
        assert res.passed is True
        # Total wall duration = 35 + 2 + 10 = 47s (>30s), effective = 10s (<=30s -> f=1.0 -> 2.50)
        assert res.duration_ms == 47_000
        assert res.extra_metrics["api_retry_overhead_ms"] == 37_000
        assert res.extra_metrics["effective_duration_ms"] == 10_000
        assert res.extra_metrics["base_score"] == 2.0
        assert res.extra_metrics["speed_bonus"] == 0.5
        assert res.extra_metrics["speed_factor"] == 1.0
        assert res.score == 2.5


def test_orchestrator_v2_rules_version_isolates_from_v1_leaderboard(tmp_path: Path) -> None:
    """New runs record rules_version='2.0' and stay strictly isolated from historical '1.0' runs."""
    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    p_easy = _make_puzzle("fake-easy-01", tier="easy", target_steps=1)
    p_med = _make_puzzle("fake-medium-01", tier="medium", target_steps=1)
    p_hard = _make_puzzle("fake-hard-01", tier="hard", target_steps=1)

    class _InstantSolveClient:
        model = "v2-model"
        thinking = "max"

        def chat(self, messages: Any, tools: Any, **kwargs: Any) -> ChatResponse:
            return ChatResponse(
                tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            )

    with db, bus:
        # Historical v1.0 official complete run
        db.upsert_batch("b-v1", suite_type="official", suite_id="v1.0", games=["fake_game"], models=[], status="complete")
        db.upsert_run(
            "r-v1",
            batch_id="b-v1",
            game_id="fake_game",
            model="v1-model",
            llm_type="openai_completion",
            thinking="max",
            suite_type="official",
            suite_id="v1.0",
            suite_version="v1.0",
            rules_version="1.0",
            game_file_hash="hash-abc",
            suite_manifest_hash="man-abc",
            expected_count=3,
            is_complete=True,
            status="complete",
            passed_count=3,
            total_count=3,
            weighted_score=6.0,
            max_weighted_score=6.0,
            finished_at="2026-12-05T00:00:00+00:00",
        )
        orch = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=lambda _cfg: _InstantSolveClient(),  # type: ignore[arg-type,return-value]
            data_dir=data_dir,
        )
        mcfg = _model_cfg("v2-model")
        mcfg.thinking = "max"
        orch.run_batch(
            models=[mcfg],
            games_and_puzzles=[(plugin, [p_easy, p_med, p_hard])],
            suite_meta=SuiteMeta(
                suite_type="official",
                suite_id="v1.0",
                suite_version="v1.0",
                game_file_hashes={"fake_game": "hash-abc"},
                manifest_hash="man-abc",
                expected_counts={"fake_game": 3},
            ),
        )
        board = db.query_official_leaderboard(suite_version="v1.0")
        assert len(board["groups"]) == 2
        by_rv = {g["rules_version"]: g for g in board["groups"]}
        assert set(by_rv.keys()) == {"1.0", "2.0"}
        assert by_rv["2.0"]["leaderboard"][0]["model"] == "v2-model"
        assert by_rv["2.0"]["leaderboard"][0]["weighted_score"] == 7.5
        assert by_rv["2.0"]["leaderboard"][0]["max_weighted_score"] == 7.5
        assert by_rv["1.0"]["leaderboard"][0]["model"] == "v1-model"
        assert by_rv["1.0"]["leaderboard"][0]["weighted_score"] == 6.0
        assert by_rv["1.0"]["leaderboard"][0]["max_weighted_score"] == 6.0


def test_runner_forwards_attempt_id_as_session_id_across_turns(tmp_path: Path) -> None:
    """run_level passes a stable per-attempt session_id on every turn for OpenRouter sticky routing."""
    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    puzzle = _make_puzzle("fake-easy-sid", tier="easy", target_steps=2)
    seen_session_ids: list[str | None] = []

    class _SessionAwareClient:
        def __init__(self) -> None:
            self.config = _model_cfg("anthropic/claude-opus-5.5")
            self._turn = 0

        def chat(self, messages: Any, tools: Any, **kwargs: Any) -> ChatResponse:
            seen_session_ids.append(kwargs.get("session_id"))
            self._turn += 1
            return ChatResponse(
                tool_calls=[ToolCall(id=f"tc_{self._turn}", name="move", input={"count": 1})],
                stop_reason="tool_use",
                input_tokens=100,
                output_tokens=10,
                cache_read_tokens=80 if self._turn > 1 else 0,
                cache_creation_tokens=100 if self._turn == 1 else 0,
            )

    with db, bus:
        db.upsert_batch("b-sid", suite_type="custom", suite_id="c-sid", games=["fake_game"], models=["anthropic/claude-opus-5.5"])
        db.upsert_run(
            "r-sid",
            batch_id="b-sid",
            game_id="fake_game",
            model="anthropic/claude-opus-5.5",
            llm_type="openai_completion",
            thinking="max",
            suite_type="custom",
            suite_id="c-sid",
            suite_version="1.0",
            rules_version="2.0",
            game_file_hash="h",
            suite_manifest_hash="m",
            expected_count=1,
        )
        res = run_level(
            plugin=plugin,
            puzzle=puzzle,
            client=_SessionAwareClient(),  # type: ignore[arg-type]
            limits=_make_limits(),
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            run_id="r-sid",
            slot=0,
            data_dir=data_dir,
        )
        assert res.passed is True
        assert res.cache_read_tokens == 80
        assert res.cache_creation_tokens == 100
        assert len(seen_session_ids) == 2
        assert seen_session_ids == [res.attempt_id, res.attempt_id]
        assert isinstance(res.attempt_id, str) and len(res.attempt_id) > 0


def test_runner_executes_qwen4_inline_xml_tool_calls_over_sse_wire(tmp_path: Path) -> None:
    """End-to-end wire + runner test: SSE stream emitting raw `</think><tool_call>` XML executes moves."""
    import httpx2
    import openai
    from puregamebench.core.llm_client import LLMClient

    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    plugin = FakeGamePlugin()
    puzzle = _make_puzzle("fake-easy-qwen4", tier="easy", target_steps=2)
    captured_payloads: list[dict[str, Any]] = []

    def _sse_body(chunks: list[str], prompt_tokens: int, completion_tokens: int) -> bytes:
        events: list[str] = []
        for idx, text in enumerate(chunks):
            is_last = idx == len(chunks) - 1
            payload = {
                "id": f"chatcmpl-qwen4-{len(captured_payloads)}",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "RadixArk/Qwen4-35B-A3B-NVFP4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": text} if idx == 0 else {"content": text},
                        "finish_reason": "stop" if is_last else None,
                    }
                ],
            }
            events.append(f"data: {json.dumps(payload)}\n\n")
        usage_payload = {
            "id": f"chatcmpl-qwen4-{len(captured_payloads)}",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "RadixArk/Qwen4-35B-A3B-NVFP4",
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        events.append(f"data: {json.dumps(usage_payload)}\n\n")
        events.append("data: [DONE]\n\n")
        return "".join(events).encode("utf-8")

    def _handler(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(payload)
        if len(captured_payloads) == 1:
            body = _sse_body(
                [
                    "Secret thinking turn one.</think>Moving one step.",
                    "<tool_call>\n<function=move>\n<parameter=count>\n1\n</parameter>\n</function>\n</tool_call>",
                ],
                prompt_tokens=300,
                completion_tokens=40,
            )
        else:
            body = _sse_body(
                [
                    "Second turn thought.</think>",
                    "<tool_call>\n<function=move>\n<parameter=count>\n1\n</parameter>\n</function>\n</tool_call>",
                ],
                prompt_tokens=360,
                completion_tokens=30,
            )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body,
            request=request,
        )

    client = object.__new__(LLMClient)
    client.config = ModelConfig(
        llm_model="RadixArk/Qwen4-35B-A3B-NVFP4",
        llm_base_url="http://127.0.0.1:30000/v1/",
        llm_auth_token="local-key",
        llm_type="openai_completion",
        thinking="max",
    )
    client._client = openai.OpenAI(
        base_url="http://127.0.0.1:30000/v1",
        api_key="local-key",
        http_client=httpx2.Client(transport=httpx2.MockTransport(_handler)),
    )

    with db, bus:
        db.upsert_batch(
            "b-qwen4",
            suite_type="custom",
            suite_id="c-qwen4",
            games=["fake_game"],
            models=["RadixArk/Qwen4-35B-A3B-NVFP4"],
        )
        db.upsert_run(
            "r-qwen4",
            batch_id="b-qwen4",
            game_id="fake_game",
            model="RadixArk/Qwen4-35B-A3B-NVFP4",
            llm_type="openai_completion",
            thinking="max",
            suite_type="custom",
            suite_id="c-qwen4",
            suite_version="1.0",
            rules_version="2.0",
            game_file_hash="h",
            suite_manifest_hash="m",
            expected_count=1,
        )
        res = run_level(
            plugin=plugin,
            puzzle=puzzle,
            client=client,
            limits=_make_limits(),
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            run_id="r-qwen4",
            slot=0,
            data_dir=data_dir,
        )
        assert res.passed is True
        assert res.steps == 2
        assert res.tool_calls == 2
        assert len(captured_payloads) == 2

        turn2_msgs = captured_payloads[1]["messages"]
        asst_msgs = [m for m in turn2_msgs if m.get("role") == "assistant"]
        tool_msgs = [m for m in turn2_msgs if m.get("role") == "tool"]
        assert len(asst_msgs) == 1
        assert len(tool_msgs) == 1
        assert asst_msgs[0]["content"] == "Moving one step."
        assert len(asst_msgs[0]["tool_calls"]) == 1
        tc_wire = asst_msgs[0]["tool_calls"][0]
        assert tc_wire["function"]["name"] == "move"
        assert json.loads(tc_wire["function"]["arguments"]) == {"count": 1}
        assert tool_msgs[0]["tool_call_id"] == tc_wire["id"]

        serialized_turn2 = json.dumps(turn2_msgs, ensure_ascii=False)
        assert "Secret thinking turn one." not in serialized_turn2
        assert "<tool_call>" not in serialized_turn2
        assert "</think>" not in serialized_turn2


def test_orchestrator_resume_seeds_live_display_progress(tmp_path: Path) -> None:
    """Resuming a batch seeds model_started + LiveStateTracker/TUI with prior skipped levels only."""
    from io import StringIO
    from rich.console import Console
    from puregamebench.display._state import LiveStateTracker
    from puregamebench.display.tui import TUI

    def _g1_handler(inst, name, arguments, budget):
        if name == "deadlock":
            return StepOutcome(
                feedback="Deadlocked.",
                steps_delta=1,
                valid=True,
                terminal=TerminalReason.DEADLOCK,
                action_label="deadlock",
            )
        inst.steps += int(arguments.get("count", 1))
        target = int(inst.puzzle.payload.get("target_steps", 3))
        return StepOutcome(
            feedback="Moved.",
            steps_delta=int(arguments.get("count", 1)),
            valid=True,
            terminal=TerminalReason.SOLVED if inst.steps >= target else None,
            action_label="move",
        )

    data_dir, logs_dir, replays_dir, db, bus = _setup_env(tmp_path)
    g1 = FakeGamePlugin("game_one", handler=_g1_handler)
    g2 = FakeGamePlugin("game_two")
    p1 = [
        _make_puzzle("g1-easy-01", game_id="game_one", tier="easy", target_steps=1),
        _make_puzzle("g1-medium-01", game_id="game_one", tier="medium", target_steps=2),
    ]
    p2 = [
        _make_puzzle("g2-easy-01", game_id="game_two", tier="easy", target_steps=1),
        _make_puzzle("g2-hard-01", game_id="game_two", tier="hard", target_steps=1),
    ]
    models = [_model_cfg("m-resume")]

    # Run 1: g1-easy-01 solved, g1-medium-01 deadlock (invalid/give_up -> non-pass completed),
    # g2-easy-01 solved, g2-hard-01 api_error (must be retried on resume and NOT seeded).
    def factory_run1(cfg: ModelConfig):
        def chat_fn(*, messages, **kwargs):
            user_txt = str(messages[1].get("content", ""))
            if "g1-medium-01" in user_txt:
                return ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="deadlock", input={})],
                    stop_reason="tool_use",
                    input_tokens=200,
                    cache_read_tokens=50,
                    cache_creation_tokens=10,
                    output_tokens=40,
                )
            if "g2-hard-01" in user_txt:
                raise RuntimeError("transient api error on g2-hard-01")
            return ChatResponse(
                tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                stop_reason="tool_use",
                input_tokens=100,
                cache_read_tokens=20,
                cache_creation_tokens=5,
                output_tokens=25,
            )

        return ScriptedLLMClient(cfg, chat_fn=chat_fn)

    with db, bus:
        orch1 = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=factory_run1,
            data_dir=data_dir,
        )
        summary1 = orch1.run_batch(
            models=models,
            games_and_puzzles=[(g1, p1), (g2, p2)],
            suite_meta=SuiteMeta(suite_type="official", suite_id="v0.1"),
        )
        # Seed non-zero tokens/duration on the failed g2-hard-01 attempt to prove it is excluded from resume seed.
        g2_runs = db.query_all_runs(batch_id=summary1.batch_id, game_id="game_two")
        assert len(g2_runs) == 1
        db.record_attempt(
            attempt_id="att-g2-hard-err-with-tok",
            run_id=g2_runs[0]["run_id"],
            game_id="game_two",
            level_id="g2-hard-01",
            puzzle_hash=p2[1].puzzle_hash,
            tier="hard",
            passed=False,
            score=0.0,
            terminal=TerminalReason.API_ERROR,
            steps=3,
            input_tokens=9999,
            cache_read_tokens=888,
            cache_creation_tokens=77,
            output_tokens=555,
            duration_ms=44444,
            finished_at="2099-01-01T00:00:00Z",
        )
        db.flush()

        # Run 2 (--resume): inspect live events, LiveStateTracker, and TUI mid-run (before level_finished).
        sub = bus.subscribe(maxsize=256)
        tracker = LiveStateTracker()
        tui = TUI(bus, console=Console(file=StringIO(), width=120, height=40, force_terminal=False))

        def factory_run2(cfg: ModelConfig):
            def chat_fn(*, messages, **kwargs):
                return ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="move", input={"count": 1})],
                    stop_reason="tool_use",
                    input_tokens=300,
                    cache_read_tokens=120,
                    cache_creation_tokens=30,
                    output_tokens=60,
                )

            return ScriptedLLMClient(cfg, chat_fn=chat_fn)

        orch2 = Orchestrator(
            db=db,
            event_bus=bus,
            logs_dir=logs_dir,
            replays_dir=replays_dir,
            client_factory=factory_run2,
            data_dir=data_dir,
        )
        summary2 = orch2.run_batch(
            models=models,
            games_and_puzzles=[(g1, p1), (g2, p2)],
            suite_meta=SuiteMeta(suite_type="official", suite_id="v0.1"),
            resume_batch_id=summary1.batch_id,
        )

        # Replay recorded events step-by-step into tracker + TUI and verify mid-run and post-level states.
        events = []
        while True:
            ev = sub.get(timeout=0.01)
            if ev is None:
                break
            events.append(ev)
        sub.close()

        snap_after_model_started = None
        snap_during_level = None
        tui_during_level = ""
        snap_after_level_finished = None
        for ev in events:
            tracker.apply(ev.type, ev.payload, seq=ev.seq)
            tui.handle_event(ev)
            if ev.type == "model_started":
                snap_after_model_started = tracker.snapshot_slot(0)
            elif ev.type == "level_started":
                snap_during_level = tracker.snapshot_slot(0)
                buf = StringIO()
                Console(file=buf, width=120, height=40, force_terminal=False).print(tui.render())
                tui_during_level = buf.getvalue()
            elif ev.type == "level_finished":
                snap_after_level_finished = tracker.snapshot_slot(0)

        snap_final = tracker.snapshot_slot(0)
        m_stats = summary2.models[0]

        # Prior 3 completed levels: g1-easy-01 (1.25, 100/20/5/25), g1-medium-01 (0.0, 200/50/10/40), g2-easy-01 (1.25, 100/20/5/25)
        assert snap_after_model_started is not None
        assert snap_after_model_started["passed_levels"] == 2
        assert snap_after_model_started["completed_levels"] == 3
        assert snap_after_model_started["weighted_score"] == pytest.approx(2.5)
        assert snap_after_model_started["max_weighted_score"] == pytest.approx(8.75)
        assert snap_after_model_started["model_input_tokens"] == 400
        assert snap_after_model_started["model_cache_read_tokens"] == 90
        assert snap_after_model_started["model_cache_creation_tokens"] == 20
        assert snap_after_model_started["model_output_tokens"] == 90

        # During the retried g2-hard-01 level (before level_finished), TUI must already show Pass 2/3 Score 2.50.
        assert snap_during_level is not None
        assert snap_during_level["current_level"]["level_id"] == "g2-hard-01"
        assert "Pass 2/3 Score 2.50" in tui_during_level

        # Right after level_finished (BEFORE model_finished!), totals must match final stats with zero double-counting.
        assert snap_after_level_finished is not None
        assert snap_after_level_finished["passed_levels"] == m_stats.passed_count == 3
        assert snap_after_level_finished["completed_levels"] == m_stats.completed_count == 4
        assert snap_after_level_finished["weighted_score"] == pytest.approx(m_stats.weighted_score)
        assert snap_after_level_finished["model_input_tokens"] == m_stats.total_input_tokens == 700
        assert snap_after_level_finished["model_cache_read_tokens"] == m_stats.cache_read_tokens == 210
        assert snap_after_level_finished["model_cache_creation_tokens"] == m_stats.cache_creation_tokens == 50
        assert snap_after_level_finished["model_output_tokens"] == m_stats.total_output_tokens == 150
        assert snap_after_level_finished["model_duration_ms"] == m_stats.total_duration_ms
        assert snap_after_level_finished["model_steps"] == m_stats.total_steps

        # Final snapshot after model_finished stays identical.
        assert snap_final["passed_levels"] == m_stats.passed_count
        assert snap_final["completed_levels"] == m_stats.completed_count
        assert snap_final["weighted_score"] == pytest.approx(m_stats.weighted_score)
        assert snap_final["model_input_tokens"] == m_stats.total_input_tokens
        assert snap_final["model_cache_read_tokens"] == m_stats.cache_read_tokens
        assert snap_final["model_cache_creation_tokens"] == m_stats.cache_creation_tokens
        assert snap_final["model_output_tokens"] == m_stats.total_output_tokens
