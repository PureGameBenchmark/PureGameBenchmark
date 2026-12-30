"""Tests for v2 dual-version path routing, text-only LLM chat, and v2 protocol seams."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from puregamebench.core.config import ModelConfig
from puregamebench.core.llm_client import LLMClient
from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import PuzzleSpec, Tier


class TestDualVersionPaths:
    def test_v2_default_paths_and_no_ver_param(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import inspect

        sig = inspect.signature(resolve_paths)
        assert "ver" not in sig.parameters
        with pytest.raises(TypeError):
            resolve_paths(ver=1)  # type: ignore[call-arg]

        # Explicit data_dir is used directly without appending /v2.
        data_dir = tmp_path / "custom_data"
        paths = resolve_paths(data_dir=data_dir)
        assert paths.db_path == data_dir.resolve() / "benchmark_v2.db"
        assert paths.site_dir == data_dir.resolve() / "site"
        assert paths.logs_dir == data_dir.resolve() / "logs"
        assert paths.replays_dir == data_dir.resolve() / "replays"

        # Default data_dir routes to <project_root>/data/v2 and ignores cwd/config.yaml.
        fake_cwd = tmp_path / "cwd"
        fake_cwd.mkdir()
        (fake_cwd / "config.yaml").write_text("[]\n", encoding="utf-8")
        monkeypatch.delenv("PGB_DATA_DIR", raising=False)
        monkeypatch.chdir(fake_cwd)
        default_paths = resolve_paths()
        assert default_paths.data_dir.name == "v2"
        assert default_paths.data_dir.parent.name == "data"
        assert default_paths.config_path != (fake_cwd / "config.yaml").resolve()


def _make_llm_client(
    llm_type: str,
    model: str = "test-model",
    thinking: str = "high",
) -> tuple[LLMClient, MagicMock]:
    client = object.__new__(LLMClient)
    client.config = ModelConfig(
        llm_model=model,
        llm_base_url="https://api.example.com",
        llm_auth_token="sk-test",
        llm_type=llm_type,
        thinking=thinking,
    )
    client._anthropic_cache_control_unsupported = False
    client._anthropic_thinking_display_unsupported = False
    client._resolved_openai_effort = None
    mock_sdk = MagicMock()
    client._client = mock_sdk
    return client, mock_sdk


_SAMPLE_MESSAGES = [
    {"role": "system", "content": "Think carefully."},
    {"role": "user", "content": "State: ."},
]

_SAMPLE_TOOLS = [
    {
        "name": "move",
        "description": "Move one step.",
        "parameters": {"type": "object", "properties": {"dir": {"type": "string"}}},
    }
]


class TestTextOnlyLLMClient:
    @pytest.mark.parametrize("tools_arg", [None, []])
    def test_anthropic_omits_tools_preserves_thinking_and_max_tokens(
        self, tools_arg: list[dict[str, object]] | None
    ) -> None:
        client, mock_sdk = _make_llm_client("anthropic_message", model="claude-sonnet-5-5")
        events = [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(usage=SimpleNamespace(input_tokens=12, output_tokens=0)),
            ),
            SimpleNamespace(
                type="content_block_start",
                index=0,
                content_block=SimpleNamespace(type="thinking", thinking="", signature=""),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="thinking_delta", thinking="deducing rule"),
            ),
            SimpleNamespace(
                type="content_block_start",
                index=1,
                content_block=SimpleNamespace(type="text", text=""),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=1,
                delta=SimpleNamespace(type="text_delta", text="<meta>partial"),
            ),
            SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="max_tokens"),
                usage=SimpleNamespace(output_tokens=30),
            ),
        ]
        mock_sdk.beta.messages.create.return_value = iter(events)

        resp = client.chat(_SAMPLE_MESSAGES, tools=tools_arg)

        sent_kwargs = mock_sdk.beta.messages.create.call_args.kwargs
        assert "tools" not in sent_kwargs
        assert resp.stop_reason == "max_tokens"
        assert resp.reasoning_excerpt == "deducing rule"
        assert resp.text == "<meta>partial"
        assert resp.tool_calls == []

    @pytest.mark.parametrize("tools_arg", [None, []])
    def test_openai_completion_omits_tools_preserves_reasoning_and_length_stop(
        self, tools_arg: list[dict[str, object]] | None
    ) -> None:
        client, mock_sdk = _make_llm_client("openai_completion", model="o3-mini")
        mock_sdk.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(
                        content="<plan>[]</plan>",
                        reasoning_content="testing hypothesis",
                        tool_calls=None,
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=15, completion_tokens=40),
        )

        resp = client.chat(_SAMPLE_MESSAGES, tools=tools_arg)

        sent_kwargs = mock_sdk.chat.completions.create.call_args.kwargs
        assert "tools" not in sent_kwargs
        assert resp.stop_reason == "max_tokens"
        assert resp.reasoning_excerpt == "testing hypothesis"
        assert resp.text == "<plan>[]</plan>"
        assert resp.tool_calls == []

    @pytest.mark.parametrize("tools_arg", [None, []])
    def test_openai_response_omits_tools_and_tool_choice_preserves_reasoning_and_incomplete(
        self, tools_arg: list[dict[str, object]] | None
    ) -> None:
        client, mock_sdk = _make_llm_client("openai_response", model="gpt-5")
        mock_sdk.responses.create.return_value = SimpleNamespace(
            status="incomplete",
            output=[
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "analyzing state"}],
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "<meta>cut off"}],
                },
            ],
            usage=SimpleNamespace(input_tokens=20, output_tokens=50),
        )

        resp = client.chat(_SAMPLE_MESSAGES, tools=tools_arg)

        sent_kwargs = mock_sdk.responses.create.call_args.kwargs
        assert "tools" not in sent_kwargs
        assert "tool_choice" not in sent_kwargs
        assert resp.stop_reason == "max_tokens"
        assert resp.reasoning_excerpt == "analyzing state"
        assert resp.text == "<meta>cut off"
        assert resp.tool_calls == []

    def test_non_empty_tools_preserved_on_wire_for_all_protocols(self) -> None:
        ant_client, ant_sdk = _make_llm_client("anthropic_message", model="claude-sonnet-5-5", thinking="none")
        ant_sdk.messages.create.return_value = iter(
            [
                SimpleNamespace(
                    type="message_delta",
                    delta=SimpleNamespace(stop_reason="end_turn"),
                    usage=SimpleNamespace(output_tokens=1),
                )
            ]
        )
        ant_client.chat(_SAMPLE_MESSAGES, tools=_SAMPLE_TOOLS)
        assert ant_sdk.messages.create.call_args.kwargs["tools"][0]["name"] == "move"

        cc_client, cc_sdk = _make_llm_client("openai_completion", model="gpt-4o", thinking="none")
        cc_sdk.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="ok", tool_calls=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )
        cc_client.chat(_SAMPLE_MESSAGES, tools=_SAMPLE_TOOLS)
        assert cc_sdk.chat.completions.create.call_args.kwargs["tools"][0]["function"]["name"] == "move"

        rsp_client, rsp_sdk = _make_llm_client("openai_response", model="gpt-5", thinking="none")
        rsp_sdk.responses.create.return_value = SimpleNamespace(
            status="completed",
            output=[],
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )
        rsp_client.chat(_SAMPLE_MESSAGES, tools=_SAMPLE_TOOLS)
        rsp_kwargs = rsp_sdk.responses.create.call_args.kwargs
        assert rsp_kwargs["tools"][0]["name"] == "move"
        assert rsp_kwargs["tool_choice"] == "required"


def _make_puzzle(puzzle_id: str, tier: Tier, primary: int | float) -> PuzzleSpec:
    return PuzzleSpec(
        id=puzzle_id,
        game_id="cube",
        tier=tier,
        seed=0,
        payload={},
        witness={},
        puzzle_hash=f"hash-{puzzle_id}",
        difficulty_metrics={"primary": primary},
    )


class TestV2ConstantsAndSelectLevels:
    def test_constants_match_frozen_witnessbench_contract(self) -> None:
        from puregamebench.v2 import protocol as v2p

        assert v2p.V2_RULES_VERSION == "v2-oae-1.0"
        assert v2p.V2_SUITE_VERSION == "v2.0"
        assert v2p.V2_LEVELS_PER_GAME == 3
        assert v2p.V2_TIER_LADDER == ("easy", "medium", "hard")
        assert v2p.V2_MAX_STEPS_PER_LEVEL == 300
        assert v2p.V2_MAX_REFLECTIONS_PER_EPISODE == 60
        assert v2p.V2_PLAN_CAP == 16
        assert v2p.V2_MAX_RULES == 15
        assert v2p.V2_MAX_NEW_RULES_PER_CALL == 2
        assert v2p.V2_MAX_CONSECUTIVE_INVALID == 5
        assert v2p.V2_LEVEL_WALL_CLOCK_CAP == 1800
        assert v2p.V2_MAX_OUTPUT_TOKENS == 65536
        assert v2p.V2_EFFICIENCY_CAP == 1.15
        assert v2p.V2_OFFICIAL_WEIGHT_SUM == 6

    def test_select_v2_levels_picks_hardest_per_tier_in_ladder_order(self) -> None:
        from puregamebench.v2.protocol import select_v2_levels

        puzzles = [
            _make_puzzle("cube-easy-01", "easy", 5),
            _make_puzzle("cube-easy-02", "easy", 8),
            _make_puzzle("cube-medium-01", "medium", 50),
            _make_puzzle("cube-medium-02", "medium", 75),
            _make_puzzle("cube-hard-01", "hard", 112),
            _make_puzzle("cube-hard-04", "hard", 114),
            _make_puzzle("cube-hard-05", "hard", 114),
        ]

        selected = select_v2_levels(puzzles)

        # Picks max by (primary, id) within each tier: easy -> medium -> hard
        assert [p.id for p in selected] == [
            "cube-easy-02",
            "cube-medium-02",
            "cube-hard-05",
        ]

    def test_select_v2_levels_handles_missing_tiers(self) -> None:
        from puregamebench.v2.protocol import select_v2_levels

        puzzles = [
            _make_puzzle("custom-easy-01", "easy", 10),
            _make_puzzle("custom-hard-02", "hard", 55.5),
            _make_puzzle("custom-hard-01", "hard", 42.0),
        ]

        selected = select_v2_levels(puzzles)
        assert [p.id for p in selected] == ["custom-easy-01", "custom-hard-02"]


class TestV2OAEScoring:
    def test_level_score_boundaries(self) -> None:
        from puregamebench.v2.protocol import compute_oae_level_score

        assert compute_oae_level_score(ref_steps=10, agent_steps=10, solved=False) == 0.0
        assert compute_oae_level_score(ref_steps=10, agent_steps=10, solved=True) == 1.0
        assert compute_oae_level_score(ref_steps=10, agent_steps=20, solved=True) == 0.25
        assert compute_oae_level_score(ref_steps=1, agent_steps=2, solved=True) == 0.25
        assert compute_oae_level_score(ref_steps=10, agent_steps=5, solved=True) == 1.15
        assert compute_oae_level_score(ref_steps=10, agent_steps=0, solved=True) == 1.15

        with pytest.raises(ValueError, match="ref_steps"):
            compute_oae_level_score(ref_steps=0, agent_steps=5, solved=True)

    def test_game_score_caps_and_cross_level_compensation(self) -> None:
        from puregamebench.v2.protocol import compute_oae_game_score

        l1_only = compute_oae_game_score([(1, 1.15, True)])
        assert l1_only == 16.6667
        assert round(l1_only, 2) == 16.67

        l1_l2 = compute_oae_game_score([(1, 1.15, True), (2, 1.15, True)])
        assert l1_l2 == 50.0

        all_solved = compute_oae_game_score(
            [(1, 1.15, True), (2, 1.15, True), (3, 1.15, True)]
        )
        assert all_solved == 100.0

        # L1 surplus (0.15) compensates L2 deficit (2 * 0.075 = 0.15), capped at 50.0;
        # unsolved L3 contributes 0 even if caller supplies bogus nonzero efficiency.
        compensated = compute_oae_game_score(
            [(1, 1.15, True), (2, 0.925, True), (3, 1.0, False)]
        )
        assert compensated == 50.0

        partial_eff = compute_oae_game_score([(1, 1.15, True), (2, 0.5, True)])
        assert partial_eff == 35.8333

    def test_subset_keeps_denominator_6_and_custom_uses_dynamic_weight_sum(self) -> None:
        from puregamebench.v2.protocol import compute_oae_game_score, oae_weight_sum

        assert oae_weight_sum(1) == 1
        assert oae_weight_sum(2) == 3
        assert oae_weight_sum(3) == 6
        with pytest.raises(ValueError, match="level_count"):
            oae_weight_sum(0)

        # Official --levels subset keeps fixed W=6 with original level_index
        assert compute_oae_game_score([(3, 1.0, True)]) == 50.0
        assert compute_oae_game_score([(2, 1.0, True)]) == 33.3333

        # Custom K=1 and K=2 suites use W=K*(K+1)/2
        assert compute_oae_game_score([(1, 1.0, True)], weight_sum=oae_weight_sum(1)) == 100.0
        assert compute_oae_game_score([(1, 1.0, True)], weight_sum=oae_weight_sum(2)) == 33.3333
        assert (
            compute_oae_game_score(
                [(1, 1.0, True), (2, 1.0, True)], weight_sum=oae_weight_sum(2)
            )
            == 100.0
        )

    def test_marginal_deltas_sum_equals_game_score(self) -> None:
        from puregamebench.v2.protocol import (
            compute_oae_game_score,
            compute_oae_marginal_deltas,
            oae_weight_sum,
        )

        cases = [
            ([(1, 1.0, True), (2, 1.0, True), (3, 1.0, True)], 6),
            ([(1, 1.15, True), (2, 0.925, True), (3, 0.25, True)], 6),
            ([(1, 0.8, True), (2, 0.0, False)], 6),
            ([(1, 1.15, True), (2, 0.6, True)], oae_weight_sum(2)),
        ]
        for outcomes, weight_sum in cases:
            deltas = compute_oae_marginal_deltas(outcomes, weight_sum=weight_sum)
            total = compute_oae_game_score(outcomes, weight_sum=weight_sum)
            assert len(deltas) == len(outcomes)
            assert round(sum(deltas), 4) == total


class TestV2SharedContracts:
    def test_stop_reasons_and_terminal_mapping_match_spec(self) -> None:
        from puregamebench.core.protocol import TerminalReason
        from puregamebench.v2.protocol import (
            V2_COMPLETE_STOP_REASONS,
            V2_STOP_REASONS,
            V2_STOP_TO_TERMINAL,
        )

        assert V2_STOP_REASONS == frozenset(
            {
                "game_won",
                "level_budget",
                "call_budget",
                "level_timeout",
                "invalid_reply_limit",
                "policy_violation",
                "cli_exited_early",
                "api_error",
                "interrupted",
            }
        )
        assert V2_COMPLETE_STOP_REASONS == frozenset(
            {
                "game_won",
                "level_budget",
                "call_budget",
                "level_timeout",
                "invalid_reply_limit",
                "policy_violation",
                "cli_exited_early",
            }
        )
        assert V2_STOP_TO_TERMINAL == {
            "game_won": TerminalReason.SOLVED,
            "level_budget": TerminalReason.OUT_OF_STEPS,
            "call_budget": TerminalReason.OUT_OF_CALLS,
            "level_timeout": TerminalReason.OUT_OF_TIME,
            "invalid_reply_limit": TerminalReason.EMPTY_RESPONSE_LIMIT,
            "policy_violation": TerminalReason.FAILED_FINAL_ATTEMPT,
            "cli_exited_early": TerminalReason.FAILED_FINAL_ATTEMPT,
            "api_error": TerminalReason.API_ERROR,
            "interrupted": TerminalReason.INTERRUPTED,
        }

    def test_reflection_record_requires_one_based_call_idx(self) -> None:
        from puregamebench.v2.protocol import ReflectionRecord

        rec = ReflectionRecord(call_idx=1, meta="probe", added_rules=["rule A"])
        assert rec.call_idx == 1
        assert rec.deleted_rules == []
        assert rec.rules_after == []
        assert rec.plan_actions == []

        with pytest.raises(ValueError, match="1-based"):
            ReflectionRecord(call_idx=0)

    def test_runtime_checkable_adapter_and_persistence_sink_protocols(self) -> None:
        from puregamebench.core.protocol import TerminalReason
        from puregamebench.v2.protocol import (
            AtomicStepResult,
            EpisodeCheckpoint,
            EpisodeResult,
            PlanAction,
            PlanExecutionResult,
            V2EnvAdapter,
            V2LevelAttemptRecord,
            V2PersistenceSink,
        )

        class _StubAdapter:
            def action_schemas(self) -> list[dict[str, object]]:
                return [{"action": "reset", "args": {}}]

            def render_neutral_state(self) -> str:
                return "."

            def render_neutral_rich(self) -> str:
                return "."

            def snapshot(self, reveal_secret: bool = False) -> dict[str, object]:
                return {"reveal": reveal_secret}

            def public_secret_truth(self) -> dict[str, object] | None:
                return None

            def execute_plan(
                self, actions: list[PlanAction], remaining_level_steps: int
            ) -> PlanExecutionResult:
                step = AtomicStepResult(
                    action=actions[0].action,
                    args=actions[0].args,
                    feedback="OK",
                )
                return PlanExecutionResult(steps=[step], steps_consumed=1)

        class _StubSink:
            def on_episode_start(self, episode: EpisodeResult) -> None:
                return None

            def on_level_attempt_finished(
                self, run_id: str, attempt: V2LevelAttemptRecord
            ) -> None:
                return None

            def on_episode_checkpoint(
                self, run_id: str, checkpoint: EpisodeCheckpoint
            ) -> None:
                return None

            def on_episode_finished(self, episode: EpisodeResult) -> None:
                return None

        adapter = _StubAdapter()
        sink = _StubSink()
        assert isinstance(adapter, V2EnvAdapter)
        assert isinstance(sink, V2PersistenceSink)

        ep = EpisodeResult(
            run_id="v2_abc",
            batch_id="batch-1",
            game_id="cube",
            seed=0,
            model="m",
            thinking="none",
            llm_type="openai_completion",
            stop_reason="level_budget",
            is_complete=True,
            oae_score=16.6667,
            passed_count=1,
            attempts=[
                V2LevelAttemptRecord(
                    attempt_id="v2_lvl1",
                    run_id="v2_abc",
                    game_id="cube",
                    level_id="cube-hard-01",
                    level_index=1,
                    puzzle_hash="h1",
                    tier="hard",
                    passed=True,
                    score_delta=16.6667,
                    oae_efficiency=1.0,
                    ref_steps=12,
                    steps=12,
                    reflection_calls=3,
                    reset_count=0,
                    terminal=TerminalReason.SOLVED,
                )
            ],
            checkpoint=EpisodeCheckpoint(
                next_level_index=2,
                rule_store={"rules": []},
                used_reflections=3,
                completed_levels=[{"level_index": 1, "solved": True}],
            ),
        )
        assert ep.rules_version == "v2-oae-1.0"
        assert ep.total_count == 3
        assert ep.truncated_levels == 0
        assert ep.attempts[0].truncated_turns == 0
        assert ep.attempts[0].tool_calls is None
        assert ep.attempts[0].extra_metrics == {}
        assert ep.attempts[0].started_at == ""
        assert ep.attempts[0].finished_at == ""
        assert ep.checkpoint.planned_level_indices == []
        assert ep.checkpoint.is_subset is False
        assert ep.checkpoint.suite_manifest_hash == ""
        assert ep.checkpoint.game_file_hash == ""

        import inspect

        exec_sig = inspect.signature(V2EnvAdapter.execute_plan)
        assert "plan_cap" in exec_sig.parameters
        assert exec_sig.parameters["plan_cap"].kind is inspect.Parameter.KEYWORD_ONLY
        sink_sig = inspect.signature(V2PersistenceSink.on_level_attempt_finished)
        assert "checkpoint" in sink_sig.parameters
        assert sink_sig.parameters["checkpoint"].kind is inspect.Parameter.KEYWORD_ONLY
        assert sink_sig.parameters["checkpoint"].default is None
