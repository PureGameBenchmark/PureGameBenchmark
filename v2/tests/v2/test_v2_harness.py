"""TDD tests for puregamebench.v2 stateless reflection harness (Ticket 04)."""
from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any

import pytest

from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import ChatResponse, RunCancelledError
from puregamebench.core.protocol import PuzzleSpec, TerminalReason
from puregamebench.display._state import LiveStateTracker
from puregamebench.v2.protocol import (
    AtomicStepResult,
    EpisodeCheckpoint,
    EpisodeResult,
    PlanAction,
    PlanExecutionResult,
    V2LevelAttemptRecord,
)


class TestRuleStore:
    def test_delete_before_add_cap_dedup_and_short_filter(self) -> None:
        from puregamebench.v2.knowledge import RuleStore

        store = RuleStore()
        _, added, notices = store.apply_edits(
            deletes=[],
            adds=["ok", "Moving U shifts cursor up", "moving u shifts cursor up", "Wall blocks motion"],
            level_index=1,
        )
        assert added == ["Moving U shifts cursor up", "Wall blocks motion"]
        assert len(notices) == 2  # short "ok" ignored + case-insensitive duplicate ignored
        assert [r.id for r in store.rules] == [1, 2]

        # Delete happens before add, and max 2 adds apply per call
        deleted, added2, notices2 = store.apply_edits(
            deletes=[1, 99],
            adds=["Rule three alpha", "Rule four beta", "Rule five gamma"],
            level_index=1,
        )
        assert deleted == [1]
        assert added2 == ["Rule three alpha", "Rule four beta"]
        assert len(notices2) == 2  # unknown delete 99 + 3rd add dropped
        assert [r.text for r in store.rules] == [
            "Wall blocks motion",
            "Rule three alpha",
            "Rule four beta",
        ]

    def test_max_15_rules_enforced_and_carry_over_preserves_text_verbatim(self) -> None:
        from puregamebench.v2.knowledge import RuleStore

        store = RuleStore()
        for i in range(7):
            store.apply_edits([], [f"Coord ({i}, 0) stays valid", f"Offset [0, -{i}] works"], level_index=1)
        # 14 rules now; adding 2 should keep only the 15th rule and notice the overflow
        _, added, notices = store.apply_edits(
            [],
            ["Final rule slot fifteen", "Overflow rule sixteen"],
            level_index=1,
        )
        assert added == ["Final rule slot fifteen"]
        assert len(store.rules) == 15
        assert any("15" in n for n in notices)

        # Carry over keeps coordinates/tuples verbatim and marks carried=True
        store.carry_over()
        assert len(store.rules) == 15
        assert all(r.carried for r in store.rules)
        assert store.rules[0].text == "Coord (0, 0) stays valid"
        assert store.rules[1].text == "Offset [0, -0] works"

        # Dict round-trip preserves exact IDs, carried flags, and next_id
        restored = RuleStore.from_dict(store.to_dict())
        assert restored.to_dict() == store.to_dict()
        _, added_after, _ = restored.apply_edits([1], ["Fresh level-2 rule"], level_index=2)
        assert added_after == ["Fresh level-2 rule"]
        assert restored.rules[-1].id == 16
        assert restored.rules[-1].carried is False
        assert restored.rules[-1].origin_level == 2


class TestParseReflectionReply:
    def test_extracts_meta_edits_and_last_closed_fenced_plan(self) -> None:
        from puregamebench.v2.parse import parse_reflection_reply
        from puregamebench.v2.protocol import PlanAction

        reply = """
        <meta>First draft</meta>
        <plan>[{"action": "wrong", "args": {}}]</plan>
        <meta>Refined hypothesis</meta>
        <delete>2</delete>
        <delete>bad</delete>
        <add>Up arrow moves cursor north</add>
        <keep/>
        <plan>
        ```json
        [
          {"action": "move", "args": {"dir": "U"}},
          {"action": "reset"},
          {"bad": true}
        ]
        ```
        </plan>
        """
        parsed = parse_reflection_reply(reply)
        assert parsed.meta == "Refined hypothesis"
        assert parsed.deletes == [2]
        assert parsed.adds == ["Up arrow moves cursor north"]
        assert parsed.plan == [
            PlanAction(action="move", args={"dir": "U"}),
            PlanAction(action="reset", args={}),
        ]
        assert parsed.has_valid_plan is True
        assert len(parsed.notices) == 2  # invalid delete + malformed plan item

    def test_malformed_empty_or_missing_plan_never_raises(self) -> None:
        from puregamebench.v2.parse import parse_reflection_reply

        for raw in ["", "   ", "<add>Rule kept anyway</add>", "<plan>{not json}</plan>", "<plan>[]</plan>", "<plan>[{\"action\": \"x\"}", None]:
            parsed = parse_reflection_reply(raw)  # type: ignore[arg-type]
            assert parsed.has_valid_plan is False
            assert parsed.plan == []
            assert parsed.notices

        kept = parse_reflection_reply("<add>Rule kept anyway</add>")
        assert kept.adds == ["Rule kept anyway"]

    def test_meta_mentioning_plan_tag_and_deep_json_do_not_break_parser(self) -> None:
        from puregamebench.v2.parse import parse_reflection_reply
        from puregamebench.v2.protocol import PlanAction

        reply = (
            "<meta>My previous <plan> failed at step 2; revising.</meta>"
            '<plan>[{"action": "move", "args": {"dir": "U"}}]</plan>'
        )
        parsed = parse_reflection_reply(reply)
        assert parsed.has_valid_plan is True
        assert parsed.plan == [PlanAction(action="move", args={"dir": "U"})]

        deep = "<plan>" + ("[" * 2000) + ("]" * 2000) + "</plan>"
        parsed_deep = parse_reflection_reply(deep)
        assert parsed_deep.has_valid_plan is False
        assert parsed_deep.notices


class TestHistoryAndPrompts:
    def test_windows_cap_at_20_and_5_and_usage_rates(self) -> None:
        from puregamebench.v2.history import (
            ActionUsageSummary,
            ObservationWindow,
            TrialMemory,
        )

        obs = ObservationWindow(max_items=20)
        usage = ActionUsageSummary()
        trials = TrialMemory(max_items=5)
        for i in range(25):
            changed = i % 2 == 0
            obs.record(action="move", args={"i": i}, state_changed=changed, feedback=f"fb-{i}")
            usage.record("move", state_changed=changed)
        for i in range(7):
            trials.record(action="submit", summary=f"fail-{i}")

        obs_text = obs.format_for_prompt()
        assert "fb-0" not in obs_text
        assert "fb-4" not in obs_text
        assert "fb-5" in obs_text
        assert "fb-24" in obs_text

        usage_text = usage.format_for_prompt()
        assert "move" in usage_text
        assert "calls=25" in usage_text

        trial_text = trials.format_for_prompt()
        assert "fail-1" not in trial_text
        assert "fail-2" in trial_text
        assert "fail-6" in trial_text

    def test_build_reflection_messages_is_stateless_and_uses_prompt_code(self) -> None:
        from puregamebench.v2.history import (
            ActionUsageSummary,
            ObservationWindow,
            TrialMemory,
        )
        from puregamebench.v2.knowledge import RuleStore
        from puregamebench.v2.prompts import TRUNCATED_NOTICE, build_reflection_messages

        store = RuleStore()
        store.apply_edits([], ["Action move updates grid"], level_index=1)
        store.carry_over()

        messages = build_reflection_messages(
            game_id="minesweeper",
            level_index=2,
            levels_total=3,
            level_steps=42,
            max_steps=300,
            used_reflections=6,
            max_reflections=150,
            action_schemas=[{"action": "reveal", "args": {"r": "int", "c": "int"}}],
            state_text="GRID 2x2",
            observation_window=ObservationWindow(),
            action_usage=ActionUsageSummary(),
            trial_memory=TrialMemory(),
            rule_store=store,
            notices=[TRUNCATED_NOTICE],
        )

        assert len(messages) == 2
        assert [m["role"] for m in messages] == ["system", "user"]
        combined = messages[0]["content"] + "\n" + messages[1]["content"]
        assert "game6" in combined
        assert "minesweeper" not in combined.lower()
        assert "Level 2/3" in messages[1]["content"]
        assert "42/300" in messages[1]["content"]
        assert "6/150" in messages[1]["content"]
        assert "[carried] Action move updates grid" in messages[1]["content"]
        assert TRUNCATED_NOTICE in messages[1]["content"]
        assert "## Episode Progress" in messages[1]["content"]
        assert "## Current State" in messages[1]["content"]
        assert "## Action Usage Summary" in messages[1]["content"]
        assert "## Recent Observations (last 20 atomic steps)" in messages[1]["content"]
        assert "## Current Rule Book (1/15 rules)" in messages[1]["content"]
        assert "## Harness Notices" in messages[1]["content"]
        assert "## Recent Rejected Attempts / Resets" in messages[1]["content"]
        assert "## Output Format" in messages[1]["content"]


def _puzzle(level_id: str, game_id: str = "cube") -> PuzzleSpec:
    return PuzzleSpec(
        id=level_id,
        game_id=game_id,
        tier="hard",
        seed=0,
        payload={},
        witness={},
        puzzle_hash=f"hash-{level_id}",
        difficulty_metrics={"primary": 100},
    )


class _ScriptedAdapter:
    """Fake V2EnvAdapter implementing the full protocol for runner tests."""

    def __init__(
        self,
        puzzle: PuzzleSpec,
        *,
        solve_on_call: int | None = 1,
        steps_per_call: int = 2,
        auto_reset_on_call: int | None = None,
    ) -> None:
        self.puzzle = puzzle
        self._solve_on_call = solve_on_call
        self._steps_per_call = steps_per_call
        self._auto_reset_on_call = auto_reset_on_call
        self._calls = 0

    def action_schemas(self) -> list[dict[str, Any]]:
        return [
            {"action": "move", "args": {"dir": "U|D|L|R"}},
            {"action": "reset", "args": {}},
        ]

    def render_neutral_state(self) -> str:
        return f"BOARD {self.puzzle.id} calls={self._calls}"

    def render_neutral_rich(self) -> str:
        return f"[bold]BOARD[/bold] {self.puzzle.id}"

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return {"level": self.puzzle.id, "calls": self._calls, "reveal": reveal_secret}

    def public_secret_truth(self) -> dict[str, Any] | None:
        return {"answer": "secret"} if self._calls > 0 else None

    def execute_plan(
        self, actions: list[PlanAction], remaining_level_steps: int
    ) -> PlanExecutionResult:
        self._calls += 1
        consumed = min(self._steps_per_call, max(0, remaining_level_steps))
        solved = self._solve_on_call is not None and self._calls >= self._solve_on_call
        auto_reset = self._auto_reset_on_call == self._calls
        steps = [
            AtomicStepResult(
                action=actions[0].action,
                args=actions[0].args,
                feedback="STATE_RESET" if auto_reset else "OK (moved)",
                steps_delta=consumed,
                valid=True,
                state_changed=not auto_reset,
                auto_reset=auto_reset,
                noop_reset=(actions[0].action == "reset" and self._calls == 1),
                solved=solved,
                frames=[{"frame_call": self._calls, "level": self.puzzle.id}],
                action_label=actions[0].action,
            )
        ]
        return PlanExecutionResult(
            steps=steps,
            steps_consumed=consumed,
            solved=solved,
            auto_reset=auto_reset,
        )


class _ScriptedLLM:
    def __init__(self, responses: list[ChatResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        self.calls.append({"messages": messages, "tools": tools, "kwargs": kwargs})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _RecordingSink:
    def __init__(self) -> None:
        self.started: list[EpisodeResult] = []
        self.attempts: list[tuple[str, V2LevelAttemptRecord]] = []
        self.checkpoints: list[tuple[str, EpisodeCheckpoint]] = []
        self.finished: list[EpisodeResult] = []

    def on_episode_start(self, episode: EpisodeResult) -> None:
        self.started.append(episode)

    def on_level_attempt_finished(
        self,
        run_id: str,
        attempt: V2LevelAttemptRecord,
        *,
        checkpoint: EpisodeCheckpoint | None = None,
    ) -> None:
        self.attempts.append((run_id, attempt))
        if checkpoint is not None:
            self.checkpoints.append((run_id, checkpoint))

    def on_episode_checkpoint(self, run_id: str, checkpoint: EpisodeCheckpoint) -> None:
        self.checkpoints.append((run_id, checkpoint))

    def on_episode_finished(self, episode: EpisodeResult) -> None:
        self.finished.append(episode)


def _reply(text: str, *, stop_reason: str = "end_turn", in_tok: int = 10, out_tok: int = 5) -> ChatResponse:
    return ChatResponse(
        tool_calls=[],
        stop_reason=stop_reason,
        input_tokens=in_tok,
        output_tokens=out_tok,
        text=text,
    )


class TestRunV2Episode:
    def test_three_level_serial_win_carries_rules_and_aligns_one_based_replay(
        self, tmp_path: Path
    ) -> None:
        from puregamebench.v2.runner import run_v2_episode

        puzzles = [_puzzle("cube-hard-01"), _puzzle("cube-hard-02"), _puzzle("cube-hard-03")]
        adapters = {
            "cube-hard-01": _ScriptedAdapter(puzzles[0], solve_on_call=1, steps_per_call=2),
            "cube-hard-02": _ScriptedAdapter(puzzles[1], solve_on_call=2, steps_per_call=2),
            "cube-hard-03": _ScriptedAdapter(puzzles[2], solve_on_call=1, steps_per_call=1),
        }
        llm = _ScriptedLLM(
            [
                _reply('<meta>L1 solve</meta><add>Alpha rule (0, 1)</add><plan>[{"action":"move","args":{"dir":"U"}}]</plan>'),
                _reply('<meta>L2 probe</meta><keep/><plan>[{"action":"move","args":{"dir":"R"}}]</plan>'),
                _reply('<meta>L2 solve</meta><add>Beta rule level 2</add><plan>[{"action":"move","args":{"dir":"D"}}]</plan>'),
                _reply('<meta>L3 solve</meta><keep/><plan>[{"action":"move","args":{"dir":"L"}}]</plan>'),
            ]
        )
        sink = _RecordingSink()
        bus = EventBus()
        sub = bus.subscribe()

        ep = run_v2_episode(
            batch_id="b_win",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 2, 2: 4, 3: 2},
            llm_client=llm,
            adapter_factory=lambda p: adapters[p.id],
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="low",
            llm_type="openai_completion",
            sink=sink,
            event_bus=bus,
        )
        events = sub.drain()
        bus.close()

        # Stateless 2-message calls with tools=None, <=65536 output cap, and 30m level wall-clock deadline
        assert len(llm.calls) == 4
        for call in llm.calls:
            assert len(call["messages"]) == 2
            assert call["tools"] is None
            assert call["kwargs"]["max_tokens"] == 65536
            assert call["kwargs"]["deadline_mono"] is not None
            assert call["kwargs"]["deadline_mono"] > 0
        # Rule carried verbatim into L2 prompt
        assert "[carried] Alpha rule (0, 1)" in llm.calls[1]["messages"][1]["content"]

        # Episode metrics & sink lifecycle
        assert ep.run_id.startswith("v2_")
        assert ep.stop_reason == "game_won"
        assert ep.is_complete is True
        assert ep.passed_count == 3
        assert ep.total_count == 3
        assert ep.oae_score == 100.0
        assert ep.total_steps == 7
        assert ep.reflection_calls == 4
        assert len(sink.started) == 1
        assert len(sink.attempts) == 3
        assert len(sink.checkpoints) == 3
        assert len(sink.finished) == 1
        assert round(sum(a.score_delta for a in ep.attempts), 4) == ep.oae_score
        assert all(a.attempt_id.startswith("v2_") for a in ep.attempts)

        # Replay L2 has 1-based call_idx === turn_idx (1, 2) and full v2 metadata
        l2_attempt = ep.attempts[1]
        replay_l2 = json.loads((tmp_path / "data" / "replays" / f"{l2_attempt.attempt_id}.json").read_text())
        assert replay_l2["benchmark_version"] == 2
        assert replay_l2["level_index"] == 2
        assert replay_l2["ref_steps"] == 4
        assert replay_l2["oae_efficiency"] == 1.0
        assert replay_l2["reflection_calls"] == 2
        assert [r["call_idx"] for r in replay_l2["reflections"]] == [1, 2]
        assert [t["turn_idx"] for t in replay_l2["turns"]] == [1, 2]
        assert (tmp_path / "data" / "logs" / f"{l2_attempt.attempt_id}.jsonl").is_file()

        # LiveStateTracker compatibility: summed level_finished.score == 100.0
        dstate = LiveStateTracker()
        for ev in events:
            dstate.apply(ev.type, ev.payload, ev.seq)
        assert round(dstate.slots[0].weighted_score, 4) == 100.0
        assert dstate.slots[0].passed_levels == 3

    def test_level_budget_aborts_episode_without_running_later_levels(self, tmp_path: Path) -> None:
        from puregamebench.v2.runner import run_v2_episode

        puzzles = [_puzzle("cube-hard-01"), _puzzle("cube-hard-02"), _puzzle("cube-hard-03")]
        llm = _ScriptedLLM(
            [_reply('<meta>burn</meta><plan>[{"action":"move","args":{"dir":"U"}}]</plan>') for _ in range(25)]
        )
        sink = _RecordingSink()

        ep = run_v2_episode(
            batch_id="b_steps",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 10, 2: 10, 3: 10},
            llm_client=llm,
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=None, steps_per_call=16),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
            sink=sink,
        )

        assert ep.stop_reason == "level_budget"
        assert ep.is_complete is True
        assert ep.passed_count == 0
        assert ep.total_count == 3
        assert ep.total_steps == 300
        assert ep.oae_score == 0.0
        assert len(ep.attempts) == 1  # L2 and L3 never executed
        assert ep.attempts[0].terminal == TerminalReason.OUT_OF_STEPS

    def test_call_budget_aborts_episode_at_60_reflections(self, tmp_path: Path) -> None:
        from puregamebench.v2.runner import run_v2_episode

        puzzles = [_puzzle("cube-easy-01"), _puzzle("cube-medium-01"), _puzzle("cube-hard-01")]
        llm = _ScriptedLLM([_reply('<meta>wait</meta><plan>[{"action":"move","args":{"dir":"U"}}]</plan>')])
        # Resume right after L1 solved with 59 reflections already spent
        cp = EpisodeCheckpoint(
            next_level_index=2,
            rule_store={"next_id": 1, "rules": []},
            used_reflections=59,
            completed_levels=[
                {
                    "level_index": 1,
                    "level_id": "cube-easy-01",
                    "oae_efficiency": 1.0,
                    "solved": True,
                    "score_delta": 16.6667,
                    "steps": 10,
                    "ref_steps": 10,
                    "reflection_calls": 59,
                    "reset_count": 0,
                }
            ],
        )

        ep = run_v2_episode(
            batch_id="b_calls",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 10, 2: 10, 3: 10},
            llm_client=llm,
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=None, steps_per_call=1),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
            resume_checkpoint=cp,
        )

        assert ep.stop_reason == "call_budget"
        assert ep.is_complete is True
        assert ep.reflection_calls == 60
        assert ep.passed_count == 1
        assert ep.oae_score == 16.6667
        assert len(ep.attempts) == 1
        assert ep.attempts[0].level_index == 2
        assert ep.attempts[0].terminal == TerminalReason.OUT_OF_CALLS

    def test_level_wall_clock_timeout_aborts_episode_as_complete_out_of_time(
        self, tmp_path: Path
    ) -> None:
        from puregamebench.core.llm_client import DeadlineExceededError
        from puregamebench.v2.runner import run_v2_episode

        puzzles = [_puzzle("cube-easy-01"), _puzzle("cube-medium-01"), _puzzle("cube-hard-01")]
        llm = _ScriptedLLM(
            [
                _reply('<plan>[{"action":"move","args":{"dir":"U"}}]</plan>'),
                DeadlineExceededError("Level deadline exceeded"),
            ]
        )

        ep = run_v2_episode(
            batch_id="b_timeout",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 2, 2: 2, 3: 2},
            llm_client=llm,
            adapter_factory=lambda p: _ScriptedAdapter(
                p, solve_on_call=1 if p.id == "cube-easy-01" else None, steps_per_call=2
            ),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
        )

        assert ep.stop_reason == "level_timeout"
        assert ep.is_complete is True
        assert ep.passed_count == 1
        assert ep.oae_score == 16.6667
        assert len(ep.attempts) == 2
        assert ep.attempts[1].level_index == 2
        assert ep.attempts[1].passed is False
        assert ep.attempts[1].terminal == TerminalReason.OUT_OF_TIME

    def test_truncation_missing_plan_rule_edit_reset_counter_and_invalid_abort(
        self, tmp_path: Path
    ) -> None:
        from puregamebench.v2.prompts import TRUNCATED_NOTICE
        from puregamebench.v2.runner import run_v2_episode

        puzzles = [_puzzle("cube-hard-01"), _puzzle("cube-hard-02"), _puzzle("cube-hard-03")]
        llm = _ScriptedLLM(
            [
                # 1. Truncated: must NOT apply rule or consume steps
                _reply('<add>Truncated bad rule</add><plan>[{"action":"move","args":{"dir":"U"}}]</plan>', stop_reason="max_tokens"),
                # 2. Missing plan: MUST still apply closed <add>, invalid count -> 2
                _reply('<add>Kept from no-plan turn</add>'),
                # 3. Valid plan resets consecutive_invalid back to 0
                _reply('<meta>reset counter</meta><plan>[{"action":"move","args":{"dir":"U"}}]</plan>'),
                # 4..8. 5 consecutive invalid replies -> invalid_reply_limit
                _reply("no plan 1"),
                _reply("<plan>bad json</plan>"),
                _reply("<plan>[]</plan>"),
                _reply("cut off", stop_reason="max_tokens"),
                _reply("no plan 5"),
            ]
        )

        ep = run_v2_episode(
            batch_id="b_invalid",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 10, 2: 10, 3: 10},
            llm_client=llm,
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=None, steps_per_call=1),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
        )

        assert ep.stop_reason == "invalid_reply_limit"
        assert ep.is_complete is True
        assert ep.total_steps == 1  # only turn 3 executed
        assert ep.reflection_calls == 8
        assert TRUNCATED_NOTICE in llm.calls[1]["messages"][1]["content"]
        assert "Truncated bad rule" not in llm.calls[2]["messages"][1]["content"]
        assert "Kept from no-plan turn" in llm.calls[2]["messages"][1]["content"]
        assert ep.attempts[0].terminal == TerminalReason.EMPTY_RESPONSE_LIMIT

    def test_api_error_interrupted_and_subset_are_incomplete(self, tmp_path: Path) -> None:
        from puregamebench.v2.runner import run_v2_episode

        puzzles = [_puzzle("cube-hard-01"), _puzzle("cube-hard-02"), _puzzle("cube-hard-03")]

        ep_err = run_v2_episode(
            batch_id="b_err",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 10, 2: 10, 3: 10},
            llm_client=_ScriptedLLM([RuntimeError("upstream 500")]),
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=None),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
        )
        assert ep_err.stop_reason == "api_error"
        assert ep_err.is_complete is False
        assert ep_err.attempts[0].terminal == TerminalReason.API_ERROR

        stop = threading.Event()
        stop.set()
        ep_int = run_v2_episode(
            batch_id="b_int",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 10, 2: 10, 3: 10},
            llm_client=_ScriptedLLM([RunCancelledError("cancelled")]),
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=None),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
            stop_event=stop,
        )
        assert ep_int.stop_reason == "interrupted"
        assert ep_int.is_complete is False

        # Subset run (--levels): keeps W=6 with original level_index=2, marked is_complete=False
        ep_sub = run_v2_episode(
            batch_id="b_sub",
            game_id="cube",
            puzzles=[puzzles[1]],
            level_indices=[2],
            weight_sum=6,
            is_subset=True,
            ref_steps_by_level={2: 2},
            llm_client=_ScriptedLLM([_reply('<plan>[{"action":"move","args":{"dir":"U"}}]</plan>')]),
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=1, steps_per_call=2),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
        )
        assert ep_sub.stop_reason == "game_won"
        assert ep_sub.is_complete is False
        assert ep_sub.oae_score == 33.3333

    def test_resume_from_level_checkpoint_skips_completed_l1_and_restores_rules(
        self, tmp_path: Path
    ) -> None:
        from puregamebench.v2.runner import run_v2_episode

        puzzles = [_puzzle("cube-hard-01"), _puzzle("cube-hard-02"), _puzzle("cube-hard-03")]
        cp = EpisodeCheckpoint(
            next_level_index=2,
            rule_store={
                "next_id": 2,
                "rules": [{"id": 1, "text": "Carried L1 rule", "origin_level": 1, "carried": True}],
            },
            used_reflections=5,
            completed_levels=[
                {
                    "level_index": 1,
                    "level_id": "cube-hard-01",
                    "oae_efficiency": 1.0,
                    "solved": True,
                    "score_delta": 16.6667,
                    "steps": 4,
                    "ref_steps": 4,
                    "reflection_calls": 5,
                    "reset_count": 1,
                }
            ],
        )
        llm = _ScriptedLLM(
            [
                _reply('<plan>[{"action":"move","args":{"dir":"U"}}]</plan>'),
                _reply('<plan>[{"action":"move","args":{"dir":"R"}}]</plan>'),
            ]
        )

        ep = run_v2_episode(
            batch_id="b_resume",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 4, 2: 2, 3: 2},
            llm_client=llm,
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=1, steps_per_call=2),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
            run_id="v2_resumed_run",
            resume_checkpoint=cp,
        )

        assert ep.run_id == "v2_resumed_run"
        assert ep.stop_reason == "game_won"
        assert ep.is_complete is True
        assert ep.passed_count == 3
        assert ep.oae_score == 100.0
        assert ep.total_steps == 8
        assert ep.reflection_calls == 7
        assert ep.run_id == "v2_resumed_run"
        assert ep.stop_reason == "game_won"
        assert ep.is_complete is True
        assert ep.passed_count == 3
        assert ep.oae_score == 100.0
        assert ep.total_steps == 8
        assert ep.reflection_calls == 7
        assert [a.level_index for a in ep.attempts] == [2, 3]
        assert "[carried] Carried L1 rule" in llm.calls[0]["messages"][1]["content"]
        assert "Episode Reflections: 5/60" in llm.calls[0]["messages"][1]["content"]

    def test_mismatched_subset_checkpoint_restarts_cleanly_and_hash_mismatch_raises(
        self, tmp_path: Path
    ) -> None:
        from puregamebench.v2.runner import run_v2_episode

        puzzles = [_puzzle("cube-hard-01"), _puzzle("cube-hard-02"), _puzzle("cube-hard-03")]
        subset_ckpt = EpisodeCheckpoint(
            next_level_index=4,
            rule_store={"next_id": 2, "rules": [{"id": 1, "text": "L3 only", "origin_level": 3, "carried": False}]},
            used_reflections=1,
            completed_levels=[{"level_index": 3, "level_id": "cube-hard-03", "oae_efficiency": 1.0, "solved": True}],
            planned_level_indices=[3],
            is_subset=True,
            suite_manifest_hash="mh1",
            game_file_hash="gh1",
        )
        llm = _ScriptedLLM([_reply('<plan>[{"action":"move","args":{"dir":"U"}}]</plan>') for _ in range(3)])
        ep = run_v2_episode(
            batch_id="b_mismatch",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 2, 2: 2, 3: 2},
            llm_client=llm,
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=1, steps_per_call=2),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
            suite_manifest_hash="mh1",
            game_file_hash="gh1",
            resume_checkpoint=subset_ckpt,
        )
        assert [a.level_index for a in ep.attempts] == [1, 2, 3]
        assert ep.passed_count == 3
        assert "L3 only" not in llm.calls[0]["messages"][0]["content"] + llm.calls[0]["messages"][1]["content"]

        with pytest.raises(ValueError, match="suite_manifest_hash"):
            run_v2_episode(
                batch_id="b_hash",
                game_id="cube",
                puzzles=puzzles,
                ref_steps_by_level={1: 2, 2: 2, 3: 2},
                llm_client=_ScriptedLLM([]),
                adapter_factory=lambda p: _ScriptedAdapter(p),
                data_dir=tmp_path / "data",
                model_name="mock-model",
                thinking="none",
                llm_type="openai_completion",
                suite_manifest_hash="mh_different",
                game_file_hash="gh1",
                resume_checkpoint=subset_ckpt,
            )

    def test_resume_from_fully_completed_l3_checkpoint_finishes_without_rerunning(
        self, tmp_path: Path
    ) -> None:
        from puregamebench.v2.runner import run_v2_episode

        puzzles = [_puzzle("cube-hard-01"), _puzzle("cube-hard-02"), _puzzle("cube-hard-03")]
        cp = EpisodeCheckpoint(
            next_level_index=4,
            rule_store={"next_id": 1, "rules": []},
            used_reflections=6,
            completed_levels=[
                {
                    "level_index": i,
                    "level_id": f"cube-hard-0{i}",
                    "oae_efficiency": 1.0,
                    "solved": True,
                    "score_delta": 16.6667 if i < 3 else 33.3333,
                    "steps": 4,
                    "ref_steps": 4,
                    "reflection_calls": 2,
                    "reset_count": 0,
                }
                for i in (1, 2, 3)
            ],
            planned_level_indices=[1, 2, 3],
            is_subset=False,
            suite_manifest_hash="mh_full",
            game_file_hash="gh_full",
        )
        llm = _ScriptedLLM([])

        ep = run_v2_episode(
            batch_id="b_resume_full",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 4, 2: 4, 3: 4},
            llm_client=llm,
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=1, steps_per_call=4),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
            suite_manifest_hash="mh_full",
            game_file_hash="gh_full",
            run_id="v2_done_ckpt",
            resume_checkpoint=cp,
        )

        assert ep.run_id == "v2_done_ckpt"
        assert ep.stop_reason == "game_won"
        assert ep.is_complete is True
        assert ep.passed_count == 3
        assert ep.oae_score == 100.0
        assert ep.attempts == []
        assert llm.calls == []

    def test_call_budget_exhausted_on_l1_solve_does_not_create_empty_l2_attempt_and_logs_atomic_steps(
        self, tmp_path: Path
    ) -> None:
        from puregamebench.v2.runner import run_v2_episode

        puzzles = [_puzzle("cube-hard-01"), _puzzle("cube-hard-02"), _puzzle("cube-hard-03")]
        # Start on L2 with 60 reflections already spent -> must stop before L2 attempt is created
        ckpt = EpisodeCheckpoint(
            next_level_index=2,
            rule_store={"next_id": 1, "rules": []},
            used_reflections=60,
            completed_levels=[
                {
                    "level_index": 1,
                    "level_id": "cube-hard-01",
                    "oae_efficiency": 1.0,
                    "solved": True,
                    "steps": 2,
                    "ref_steps": 2,
                    "reflection_calls": 60,
                    "truncated_turns": 1,
                }
            ],
            planned_level_indices=[1, 2, 3],
            is_subset=False,
        )
        ep = run_v2_episode(
            batch_id="b_cap",
            game_id="cube",
            puzzles=puzzles,
            ref_steps_by_level={1: 2, 2: 2, 3: 2},
            llm_client=_ScriptedLLM([]),
            adapter_factory=lambda p: _ScriptedAdapter(p),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
            resume_checkpoint=ckpt,
        )
        assert ep.stop_reason == "call_budget"
        assert ep.is_complete is True
        assert ep.attempts == []
        assert ep.truncated_levels == 1

        # Verify raw JSONL audit log records atomic_steps and attempt timestamps/truncated_turns
        ep2 = run_v2_episode(
            batch_id="b_log",
            game_id="cube",
            puzzles=[puzzles[0]],
            ref_steps_by_level={1: 2},
            llm_client=_ScriptedLLM(
                [
                    _reply("cut", stop_reason="max_tokens"),
                    _reply('<plan>[{"action":"move","args":{"dir":"U"}}]</plan>'),
                ]
            ),
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=1, steps_per_call=2),
            data_dir=tmp_path / "data",
            model_name="mock-model",
            thinking="none",
            llm_type="openai_completion",
        )
        att = ep2.attempts[0]
        assert att.truncated_turns == 1
        assert ep2.truncated_levels == 1
        assert att.started_at and att.finished_at
        lines = [json.loads(line) for line in (tmp_path / "data" / att.log_path).read_text().splitlines()]
        assert lines[1]["metadata"]["atomic_steps"][0]["name"] == "move"


class TestRunV2Batch:
    def test_batch_runs_multi_seed_concurrently_with_locked_sink_and_events(
        self, tmp_path: Path
    ) -> None:
        from puregamebench.v2.runner import V2EpisodeTask, run_v2_batch

        puzzles = [_puzzle("cube-hard-01"), _puzzle("cube-hard-02"), _puzzle("cube-hard-03")]
        tasks = [
            V2EpisodeTask(
                game_id="cube",
                puzzles=puzzles,
                ref_steps_by_level={1: 2, 2: 2, 3: 2},
                model_name="model-a",
                thinking="low",
                llm_type="openai_completion",
                seed=seed,
            )
            for seed in (0, 1, 2)
        ]
        sink = _RecordingSink()
        bus = EventBus()
        sub = bus.subscribe()

        results = run_v2_batch(
            tasks,
            batch_id="b_multi",
            data_dir=tmp_path / "data",
            adapter_factory=lambda p: _ScriptedAdapter(p, solve_on_call=1, steps_per_call=2),
            llm_client_factory=lambda _t: _ScriptedLLM(
                [
                    _reply('<plan>[{"action":"move","args":{"dir":"U"}}]</plan>'),
                    _reply('<plan>[{"action":"move","args":{"dir":"U"}}]</plan>'),
                    _reply('<plan>[{"action":"move","args":{"dir":"U"}}]</plan>'),
                ]
            ),
            concurrency=3,
            sink=sink,
            event_bus=bus,
        )
        events = sub.drain()
        bus.close()

        assert [r.seed for r in results] == [0, 1, 2]
        assert all(r.stop_reason == "game_won" and r.oae_score == 100.0 for r in results)
        assert len({r.run_id for r in results}) == 3
        assert len(sink.started) == 3
        assert len(sink.finished) == 3
        assert len(sink.attempts) == 9
        event_types = [e.type for e in events]
        assert event_types[0] == "batch_started"
        assert event_types[-1] == "batch_finished"
        assert event_types.count("model_started") == 3
        assert event_types.count("model_finished") == 3
        mf = next(e.payload for e in events if e.type == "model_finished")
        assert mf["model"] == "model-a"
        assert mf["thinking"] == "low"
        assert mf["total_count"] == 3
        bf = events[-1].payload
        assert bf["status"] == "complete"
        assert bf["interrupted"] is False

    def test_batch_short_circuits_queued_tasks_when_stop_event_set(self, tmp_path: Path) -> None:
        from puregamebench.v2.runner import V2EpisodeTask, run_v2_batch

        puzzles = [_puzzle("cube-hard-01")]
        stop = threading.Event()
        stop.set()
        called = {"llm": 0}
        bus = EventBus()
        sub = bus.subscribe()

        results = run_v2_batch(
            [
                V2EpisodeTask(
                    game_id="cube",
                    puzzles=puzzles,
                    ref_steps_by_level={1: 2},
                    model_name="m",
                    thinking="none",
                    llm_type="openai_completion",
                )
            ],
            batch_id="b_stop",
            data_dir=tmp_path / "data",
            adapter_factory=lambda p: _ScriptedAdapter(p),
            llm_client_factory=lambda _t: called.__setitem__("llm", called["llm"] + 1),
            stop_event=stop,
            event_bus=bus,
        )
        events = sub.drain()
        bus.close()

        assert called["llm"] == 0
        assert results[0].stop_reason == "interrupted"
        assert results[0].attempts == []
        assert events[-1].payload["status"] == "interrupted"
        assert events[-1].payload["interrupted"] is True

    def test_reflection_meta_truncated_in_replay_but_full_in_raw_jsonl(self, tmp_path: Path) -> None:
        from puregamebench.storage.replay import DEFAULT_EXCERPT_LIMIT
        from puregamebench.v2.runner import run_v2_episode

        long_meta = "M" * (DEFAULT_EXCERPT_LIMIT + 750)
        llm = _ScriptedLLM(
            [
                ChatResponse(
                    tool_calls=[],
                    stop_reason="end_turn",
                    input_tokens=10,
                    output_tokens=5,
                    text=f'<meta>{long_meta}</meta><plan>[{{"action": "solve", "args": {{}}}}]</plan>',
                )
            ]
        )
        res = run_v2_episode(
            batch_id="b_trunc_meta",
            game_id="cube",
            puzzles=[_puzzle("cube-hard-01")],
            ref_steps_by_level={1: 1},
            llm_client=llm,
            adapter_factory=lambda p: _ScriptedAdapter(p),
            data_dir=tmp_path / "data",
            model_name="m",
            thinking="none",
            llm_type="openai_completion",
            weight_sum=1,
            is_subset=True,
        )
        att = res.attempts[0]
        replay = json.loads((tmp_path / "data" / att.replay_path).read_text(encoding="utf-8"))
        assert len(replay["reflections"][0]["meta"]) == DEFAULT_EXCERPT_LIMIT
        raw_lines = (tmp_path / "data" / att.log_path).read_text(encoding="utf-8").splitlines()
        raw_entry = json.loads(raw_lines[0])
        assert len(raw_entry["metadata"]["meta"]) == len(long_meta)
