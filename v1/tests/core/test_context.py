"""Unit tests for puregamebench.core.context (512K turn-atomic ContextManager)."""
from __future__ import annotations

import json
import math
import pytest

from puregamebench.core.context import (
    GLOBAL_MAX_CONTEXT_TOKENS,
    SAFETY_MARGIN,
    ContextManager,
    ContextOverflowError,
    TurnRecord,
)
from puregamebench.core.llm_client import (
    _convert_messages_to_anthropic,
    _convert_messages_to_openai_chat,
    _convert_messages_to_openai_response,
)


def _anthropic_turn(idx: int, payload_chars: int = 300, *, multi_call: bool = False) -> tuple[dict, dict]:
    """Create an Anthropic-style turn with native thinking+signature and tool_use/tool_result."""
    filler = "a" * payload_chars
    blocks = [
        {"type": "thinking", "thinking": f"reasoning-{idx}-{filler}", "signature": f"sig_{idx}"},
        {"type": "text", "text": f"step {idx}"},
        {"type": "tool_use", "id": f"call_{idx}_a", "name": "move", "input": {"dir": "U", "pad": filler}},
    ]
    results = [{"type": "tool_result", "tool_use_id": f"call_{idx}_a", "content": f"ok_{idx}_a_{filler}"}]
    if multi_call:
        blocks.append({"type": "tool_use", "id": f"call_{idx}_b", "name": "move", "input": {"dir": "R"}})
        results.append({"type": "tool_result", "tool_use_id": f"call_{idx}_b", "content": f"ok_{idx}_b"})
    return {"role": "assistant", "content": blocks}, {"role": "user", "content": results}


def _openai_chat_turn(idx: int, payload_chars: int = 300) -> tuple[dict, dict]:
    """Create an OpenAI Chat raw_assistant_message turn with content=None and reasoning_content."""
    filler = "b" * payload_chars
    assistant_msg = {
        "role": "assistant",
        "content": None,
        "reasoning_content": f"chain-{idx}-{filler}",
        "tool_calls": [
            {
                "id": f"oai_call_{idx}",
                "type": "function",
                "function": {"name": "move", "arguments": json.dumps({"dir": "L", "pad": filler})},
            }
        ],
    }
    tool_result_msg = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": f"oai_call_{idx}", "content": f"res_{idx}_{filler}"}],
    }
    return assistant_msg, tool_result_msg


def _openai_response_turn(idx: int, payload_chars: int = 300) -> tuple[dict, dict]:
    """Create an OpenAI Responses raw_assistant_message turn with output items."""
    filler = "c" * payload_chars
    assistant_msg = {
        "role": "assistant",
        "output": [
            {"type": "reasoning", "id": f"rs_{idx}", "summary": [{"type": "summary_text", "text": f"plan-{idx}"}]},
            {
                "type": "function_call",
                "call_id": f"resp_call_{idx}",
                "name": "move",
                "arguments": json.dumps({"dir": "D", "pad": filler}),
            },
        ],
    }
    tool_result_msg = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": f"resp_call_{idx}", "content": f"out_{idx}_{filler}"}],
    }
    return assistant_msg, tool_result_msg


def _count_notice_occurrences(messages: list[dict]) -> list[str]:
    found: list[str] = []
    for msg in messages:
        serialized = json.dumps(msg, ensure_ascii=False)
        count = serialized.count("[History Truncated:")
        for _ in range(count):
            found.append(serialized)
    return found


class TestEffectiveLimitAndThreshold:
    def test_constants_and_effective_limit(self) -> None:
        assert GLOBAL_MAX_CONTEXT_TOKENS == 512_000
        assert SAFETY_MARGIN == pytest.approx(0.05)

        cm_default = ContextManager("sys", "init", [])
        assert cm_default.effective_limit() == 512_000

        cm_large = ContextManager("sys", "init", [], model_max_context=1_000_000, output_reserve=32_000)
        assert cm_large.effective_limit() == 512_000

        cm_200k = ContextManager("sys", "init", [], model_max_context=200_000, output_reserve=32_000)
        assert cm_200k.effective_limit() == 168_000

    @pytest.mark.parametrize(
        ("model_max_context", "output_reserve"),
        [(32_000, 32_000), (16_000, 32_000), (0, 0)],
    )
    def test_non_positive_effective_limit_raises_overflow_immediately(
        self, model_max_context: int, output_reserve: int
    ) -> None:
        cm = ContextManager(
            "sys",
            "init",
            [],
            model_max_context=model_max_context,
            output_reserve=output_reserve,
        )
        assert cm.effective_limit() <= 0
        with pytest.raises(ContextOverflowError):
            cm.build_messages()

    def test_512k_trigger_threshold_at_486_400(self) -> None:
        # 512_000 * (1 - 0.05) == 486_400
        cm_under = ContextManager("sys", "init", [], model_max_context=None)
        a1, r1 = _anthropic_turn(1, payload_chars=10)
        a2, r2 = _anthropic_turn(2, payload_chars=10)
        cm_under.append_turn(a1, r1, reported_input_tokens=480_000)
        cm_under.append_turn(a2, r2, reported_input_tokens=485_000)
        msgs_under, trunc_under = cm_under.build_messages()
        assert trunc_under == 0
        assert cm_under.total_truncated_turns == 0
        assert len(msgs_under) == 6  # system, init, a1, r1, a2, r2

        # Cross 486_400 (while staying under 512_000): must trigger truncation of turn 1
        cm_over = ContextManager("sys", "init", [], model_max_context=None)
        b1, s1 = _anthropic_turn(1, payload_chars=9_000)  # > 3000 est tokens
        b2, s2 = _anthropic_turn(2, payload_chars=6_000)  # > 2000 est tokens
        cm_over.append_turn(b1, s1, reported_input_tokens=480_000)
        cm_over.append_turn(b2, s2, reported_input_tokens=485_000)
        # anchor = 485_000 + turn2.est_tokens (> 486_400) -> drops turn 1 -> <= 486_400
        msgs_over, trunc_over = cm_over.build_messages()
        assert trunc_over == 1
        assert cm_over.total_truncated_turns == 1
        assert len(_count_notice_occurrences(msgs_over)) == 1

    def test_200k_with_output_reserve_trigger_threshold_at_159_600(self) -> None:
        # 200_000 - 32_000 = 168_000; 168_000 * 0.95 = 159_600
        cm = ContextManager("sys", "init", [], model_max_context=200_000, output_reserve=32_000)
        a1, r1 = _anthropic_turn(1, payload_chars=6_000)
        a2, r2 = _anthropic_turn(2, payload_chars=3_000)
        cm.append_turn(a1, r1, reported_input_tokens=150_000)
        cm.append_turn(a2, r2, reported_input_tokens=158_000)
        msgs, trunc = cm.build_messages()
        assert trunc == 1
        assert cm.total_truncated_turns == 1
        assert len(_count_notice_occurrences(msgs)) == 1


class TestTruncationHysteresis:
    def test_after_one_truncation_next_turns_below_threshold_do_not_retruncate(self) -> None:
        from puregamebench.core.context import TRUNCATE_TARGET_RATIO

        assert 0 < TRUNCATE_TARGET_RATIO < 1
        # Limit 20_000 -> threshold 19_000; each turn ~750 tokens
        cm = ContextManager("System instructions", "Initial puzzle state", [], model_max_context=20_000)
        threshold = cm._trigger_threshold(cm.effective_limit())
        for idx in range(1, 41):
            a_msg, r_msg = _anthropic_turn(idx, payload_chars=600)
            cm.append_turn(a_msg, r_msg)

        msgs, first_truncated = cm.build_messages()
        assert first_truncated > 0
        assert cm._current_estimated_tokens() <= int(threshold * TRUNCATE_TARGET_RATIO)
        notice_content = msgs[1]["content"]
        assert len(_count_notice_occurrences(msgs)) == 1

        for idx in range(41, 44):
            a_msg, r_msg = _anthropic_turn(idx, payload_chars=600)
            cm.append_turn(a_msg, r_msg)
            assert cm._current_estimated_tokens() <= threshold
            msgs_k, newly = cm.build_messages()
            assert newly == 0
            assert cm.total_truncated_turns == first_truncated
            assert msgs_k[1]["content"] == notice_content
            # Prefix (system + leading user + retained turns) is byte-identical to the previous build
            assert msgs_k[: len(msgs)] == msgs
            msgs = msgs_k


class TestFirstTurnAccounting:
    def test_first_turn_includes_system_tools_and_initial_user(self) -> None:
        # Tools alone push first turn over 1_000 token limit
        huge_tools = [{"name": "move", "description": "x" * 3_500, "parameters": {"type": "object"}}]
        cm_tools = ContextManager("sys", "init", huge_tools, model_max_context=1_000)
        with pytest.raises(ContextOverflowError):
            cm_tools.build_messages()

        # System prompt pushes first turn over limit
        cm_sys = ContextManager("s" * 3_500, "init", [], model_max_context=1_000)
        with pytest.raises(ContextOverflowError):
            cm_sys.build_messages()

        # Initial user message pushes first turn over limit
        cm_init = ContextManager("sys", "u" * 3_500, [], model_max_context=1_000)
        with pytest.raises(ContextOverflowError):
            cm_init.build_messages()

    def test_fixed_head_plus_latest_turn_exceeding_limit_raises_overflow(self) -> None:
        cm = ContextManager("sys", "init", [], model_max_context=1_000)
        a1, r1 = _anthropic_turn(1, payload_chars=100)
        a2, r2 = _anthropic_turn(2, payload_chars=4_000)  # latest turn alone > 1_000 tokens
        cm.append_turn(a1, r1)
        cm.append_turn(a2, r2)
        with pytest.raises(ContextOverflowError):
            cm.build_messages()


class TestTurnAtomicTruncation:
    def test_ten_turns_overflow_keeps_atomic_pairs_single_notice_and_latest_turn(self) -> None:
        # Limit 2_000 -> threshold 1_900; each turn ~750 tokens
        cm = ContextManager("System instructions", "Initial puzzle state", [], model_max_context=2_000)

        for idx in range(1, 11):
            a_msg, r_msg = _anthropic_turn(idx, payload_chars=600)
            cm.append_turn(a_msg, r_msg)

        msgs, newly_truncated = cm.build_messages()
        assert newly_truncated > 0
        assert cm.total_truncated_turns == newly_truncated
        assert cm.total_truncated_turns < 10  # at least 1 turn retained

        # Single truncation notice only
        expected_notice = (
            f"[History Truncated: the earliest {cm.total_truncated_turns} turn(s) were omitted "
            "because total input exceeded the context token limit.]"
        )
        notices = _count_notice_occurrences(msgs)
        assert len(notices) == 1
        assert expected_notice in msgs[1]["content"]
        assert "Initial puzzle state" in msgs[1]["content"]

        # Verify retained turns are complete atomic pairs with thinking blocks preserved
        retained_turns = msgs[2:]
        assert len(retained_turns) >= 2
        assert len(retained_turns) % 2 == 0
        for i in range(0, len(retained_turns), 2):
            asst = retained_turns[i]
            usr = retained_turns[i + 1]
            assert asst["role"] == "assistant"
            assert usr["role"] == "user"
            thinking_blocks = [b for b in asst["content"] if b.get("type") == "thinking"]
            assert len(thinking_blocks) == 1
            assert thinking_blocks[0]["signature"].startswith("sig_")
            tool_use_ids = [b["id"] for b in asst["content"] if b.get("type") == "tool_use"]
            tool_result_ids = [b["tool_use_id"] for b in usr["content"] if b.get("type") == "tool_result"]
            assert tool_use_ids == tool_result_ids

        # Calling build_messages again after enough new turns to re-cross the threshold
        # (hysteresis leaves headroom for one extra turn) still leaves only 1 notice
        for idx in (11, 12):
            a_more, r_more = _anthropic_turn(idx, payload_chars=600)
            cm.append_turn(a_more, r_more)
        msgs2, newly2 = cm.build_messages()
        assert newly2 >= 1
        assert cm.total_truncated_turns == newly_truncated + newly2
        assert len(_count_notice_occurrences(msgs2)) == 1
        expected_notice2 = (
            f"[History Truncated: the earliest {cm.total_truncated_turns} turn(s) were omitted "
            "because total input exceeded the context token limit.]"
        )
        assert expected_notice2 in msgs2[1]["content"]

    def test_fixed_initial_false_omits_initial_user_msg_after_truncation(self) -> None:
        cm = ContextManager(
            "System instructions",
            "Transient initial state",
            [],
            fixed_initial=False,
            model_max_context=1_800,
        )
        for idx in range(1, 5):
            a_msg, r_msg = _anthropic_turn(idx, payload_chars=500)
            cm.append_turn(a_msg, r_msg)

        msgs, newly = cm.build_messages()
        assert newly >= 1
        assert msgs[0] == {"role": "system", "content": "System instructions"}
        assert msgs[1] == {
            "role": "user",
            "content": (
                f"[History Truncated: the earliest {cm.total_truncated_turns} turn(s) were omitted "
                "because total input exceeded the context token limit.]"
            ),
        }
        assert "Transient initial state" not in json.dumps(msgs)
        assert msgs[2]["role"] == "assistant"

    def test_plain_text_empty_retry_turn_kept_atomically_paired(self) -> None:
        # Retention: turn 1 dropped, empty-retry (assistant, user) pair both kept together
        cm = ContextManager("sys", "init", [], model_max_context=2_200)
        a1, r1 = _anthropic_turn(1, payload_chars=900)
        empty_asst = {"role": "assistant", "content": "I am pondering without calling a tool."}
        empty_user = {"role": "user", "content": "Reminder: please invoke a game tool."}
        a3, r3 = _anthropic_turn(3, payload_chars=1_200)

        cm.append_turn(a1, r1)
        cm.append_turn(empty_asst, empty_user)
        cm.append_turn(a3, r3)

        msgs, newly = cm.build_messages()
        assert newly == 1
        assert len(msgs) == 6  # system, init+notice, empty_asst, empty_user, a3, r3
        assert msgs[2]["content"] == "I am pondering without calling a tool."
        assert msgs[3]["content"] == "Reminder: please invoke a game tool."
        ant = _convert_messages_to_anthropic(msgs)
        roles = [m["role"] for m in ant]
        for prev_role, next_role in zip(roles, roles[1:]):
            assert prev_role != next_role

        # Eviction: when empty-retry turn itself is truncated, both messages vanish together
        a4, r4 = _anthropic_turn(4, payload_chars=1_200)
        cm.append_turn(a4, r4)
        msgs2, newly2 = cm.build_messages()
        assert newly2 >= 1
        serialized = json.dumps(msgs2)
        assert "pondering without calling a tool" not in serialized
        assert "Reminder: please invoke a game tool" not in serialized
        ant2 = _convert_messages_to_anthropic(msgs2)
        for prev_m, next_m in zip(ant2, ant2[1:]):
            assert prev_m["role"] != next_m["role"]


class TestApiAnchorAndUtf8Estimator:
    def test_utf8_bytes_conservative_estimation_and_turn_record(self) -> None:
        # 3000 CJK chars == 9000 UTF-8 bytes -> >= 3000 tokens (whereas len(str)/3 would be 1000)
        cjk_text = "棋" * 3_000
        cm = ContextManager("sys", "init", [], model_max_context=2_500)
        a1 = {"role": "assistant", "content": cjk_text}
        r1 = {"role": "user", "content": "ok"}
        cm.append_turn(a1, r1)
        with pytest.raises(ContextOverflowError):
            cm.build_messages()

        cm2 = ContextManager("sys", "init", [], model_max_context=20_000)
        cm2.append_turn({"role": "assistant", "content": "hi"}, {"role": "user", "content": "ok"})
        # TurnRecord exists and est_tokens reflects conservative UTF-8 byte count
        rec = cm2._turns[0]
        assert isinstance(rec, TurnRecord)
        assert rec.turn_idx == 1
        assert rec.est_tokens >= math.ceil(len(json.dumps(rec.assistant_msg).encode("utf-8")) / 3.0)

    def test_anchor_recalculates_conservatively_across_truncation(self) -> None:
        cm = ContextManager("sys", "init", [], model_max_context=10_000)
        a1, r1 = _anthropic_turn(1, payload_chars=50)
        a2, r2 = _anthropic_turn(2, payload_chars=50)
        a3, r3 = _anthropic_turn(3, payload_chars=50)
        cm.append_turn(a1, r1, reported_input_tokens=4_000)
        cm.append_turn(a2, r2, reported_input_tokens=8_000)
        # Turn 2 -> 3 pushes anchor over 9_500 threshold even though local bytes are tiny
        cm.append_turn(a3, r3, reported_input_tokens=9_400)
        msgs, newly = cm.build_messages()
        assert newly >= 1
        assert len(_count_notice_occurrences(msgs)) == 1

    def test_anchor_scales_proportionally_under_high_bpe_density_without_false_overflow(
        self,
    ) -> None:
        # model_max_context=10_000, output_reserve=0 -> limit=10_000, threshold=9_500, target=7_125
        cm = ContextManager("sys", "init", [], model_max_context=10_000, output_reserve=0)
        head_toks = cm._head_tokens()

        # ~800 local est_tokens per turn (~1160 ASCII chars each in assistant + tool_result),
        # while upstream BPE density is 2.2x (~1800 real tokens per turn << 10_000 limit).
        def _dense_turn(idx: int) -> tuple[dict[str, str], dict[str, str]]:
            board = ("+---" * 280) + f"#{idx}"
            return (
                {"role": "assistant", "content": board},
                {"role": "user", "content": board},
            )

        sample_a, sample_r = _dense_turn(0)
        sample_est = (
            math.ceil(len(json.dumps(sample_a).encode("utf-8")) / 3.0)
            + 8
            + math.ceil(len(json.dumps(sample_r).encode("utf-8")) / 3.0)
            + 8
        )
        assert 750 <= sample_est <= 850
        real_per_turn = int(round(sample_est * 2.2))
        assert 1_650 <= real_per_turn <= 1_900

        # Append 11 turns where real BPE density is 2.2x local est_tokens:
        # subtracting raw est_tokens would leave >10_000 residual in _anchor_input_tokens
        # even after dropping down to 1 turn and falsely raise ContextOverflowError.
        for idx in range(1, 12):
            a_msg, r_msg = _dense_turn(idx)
            reported_in = head_toks + (idx - 1) * real_per_turn
            cm.append_turn(a_msg, r_msg, reported_input_tokens=reported_in)

        msgs, newly = cm.build_messages()
        retained_turns = (len(msgs) - 2) // 2
        assert newly >= 7
        assert retained_turns >= 2
        assert cm._anchor_input_tokens is not None
        assert cm._anchor_input_tokens <= 7_125
        # Proportional scaling: (10 * real_per_turn + 1 * sample_est) * (retained_turns / 11)
        anchor_turns_before = 10 * real_per_turn + cm._turns[-1].est_tokens
        expected_turn_anchor = anchor_turns_before * (retained_turns / 11)
        actual_turn_anchor = cm._anchor_input_tokens - cm._head_tokens()
        assert abs(actual_turn_anchor - expected_turn_anchor) <= 15


class TestForceShrinkOnApiError:
    def test_force_shrink_beyond_three_calls_down_to_one_turn_then_raises(self) -> None:
        # 128K / unconfigured context where upstream rejects before 512K threshold
        cm = ContextManager("System", "Initial puzzle", [], model_max_context=None)
        for idx in range(1, 16):
            a_msg, r_msg = _anthropic_turn(idx, payload_chars=200)
            cm.append_turn(a_msg, r_msg, reported_input_tokens=idx * 8_000)

        shrink_calls = 0
        retained_counts: list[int] = []
        while True:
            try:
                removed = cm.force_shrink_on_api_error()
            except ContextOverflowError:
                break
            assert removed >= 1
            shrink_calls += 1
            msgs, newly = cm.build_messages()
            assert newly == 0
            assert len(_count_notice_occurrences(msgs)) == 1
            retained_turns = (len(msgs) - 2) // 2
            retained_counts.append(retained_turns)
            assert retained_turns >= 1

        # Must allow more than 3 consecutive shrinks and reach exactly 1 retained turn before raising
        assert shrink_calls > 3
        assert retained_counts[-1] == 1
        assert cm.total_truncated_turns == 14

        # One more call when only 1 turn remains raises ContextOverflowError
        with pytest.raises(ContextOverflowError):
            cm.force_shrink_on_api_error()

    def test_force_shrink_with_zero_turns_raises_overflow(self) -> None:
        cm = ContextManager("sys", "init", [])
        with pytest.raises(ContextOverflowError):
            cm.force_shrink_on_api_error()


class TestThreeProtocolConvertersIntegration:
    @pytest.mark.parametrize("fixed_initial", [True, False])
    @pytest.mark.parametrize("protocol", ["anthropic_message", "openai_completion", "openai_response"])
    def test_truncated_history_valid_across_all_three_converters(
        self, protocol: str, fixed_initial: bool
    ) -> None:
        cm = ContextManager(
            "You are a puzzle solver.",
            "Puzzle grid: ...",
            [{"name": "move", "description": "make a move", "parameters": {"type": "object"}}],
            fixed_initial=fixed_initial,
            model_max_context=2_400,
        )

        for idx in range(1, 9):
            if protocol == "anthropic_message":
                a_msg, r_msg = _anthropic_turn(idx, payload_chars=450, multi_call=(idx % 2 == 0))
            elif protocol == "openai_completion":
                a_msg, r_msg = _openai_chat_turn(idx, payload_chars=450)
            else:
                a_msg, r_msg = _openai_response_turn(idx, payload_chars=450)
            cm.append_turn(a_msg, r_msg)

        msgs, newly = cm.build_messages()
        assert newly >= 1
        assert len(_count_notice_occurrences(msgs)) == 1

        # 1. Anthropic converter: strict user/assistant alternation + 100% tool_use/tool_result pairing
        ant = _convert_messages_to_anthropic(msgs)
        assert ant[0]["role"] == "user"
        for prev_m, next_m in zip(ant, ant[1:]):
            assert prev_m["role"] != next_m["role"], f"Consecutive {prev_m['role']} messages in Anthropic output"
        ant_use_ids: list[str] = []
        ant_res_ids: list[str] = []
        for idx, m in enumerate(ant):
            content = m.get("content")
            if isinstance(content, list):
                uses = [b["id"] for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
                res = [b["tool_use_id"] for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
                if uses:
                    assert m["role"] == "assistant"
                    ant_use_ids.extend(uses)
                    # Immediately followed by matching user tool_result
                    next_res = [
                        b["tool_use_id"]
                        for b in ant[idx + 1]["content"]
                        if isinstance(b, dict) and b.get("type") == "tool_result"
                    ]
                    assert next_res == uses
                if res:
                    assert m["role"] == "user"
                    ant_res_ids.extend(res)
        assert len(ant_use_ids) >= 1
        assert ant_use_ids == ant_res_ids

        # 2. OpenAI Chat converter: every tool_call id paired immediately with role="tool"
        oai_chat = _convert_messages_to_openai_chat(msgs)
        assert oai_chat[0]["role"] == "system"
        chat_call_ids: list[str] = []
        chat_tool_ids: list[str] = []
        i = 0
        while i < len(oai_chat):
            m = oai_chat[i]
            assert m["role"] != "tool", f"Orphaned tool message at index {i}"
            tcs = m.get("tool_calls") or []
            if tcs:
                ids = [tc["id"] for tc in tcs]
                chat_call_ids.extend(ids)
                for offset, expected_id in enumerate(ids, start=1):
                    tool_msg = oai_chat[i + offset]
                    assert tool_msg["role"] == "tool"
                    assert tool_msg["tool_call_id"] == expected_id
                    chat_tool_ids.append(tool_msg["tool_call_id"])
                i += len(ids) + 1
                continue
            i += 1
        assert len(chat_call_ids) >= 1
        assert chat_call_ids == chat_tool_ids

        # 3. OpenAI Responses converter: every function_call call_id paired with function_call_output
        oai_resp = _convert_messages_to_openai_response(msgs)
        assert oai_resp[0]["role"] == "system"
        resp_call_ids: list[str] = []
        resp_out_ids: list[str] = []
        pending: list[str] = []
        for item in oai_resp:
            itype = item.get("type")
            if itype == "function_call":
                cid = item["call_id"]
                resp_call_ids.append(cid)
                pending.append(cid)
            elif itype == "function_call_output":
                cid = item["call_id"]
                assert pending, f"Orphaned function_call_output {cid}"
                assert cid == pending.pop(0)
                resp_out_ids.append(cid)
        assert not pending
        assert len(resp_call_ids) >= 1
        assert resp_call_ids == resp_out_ids

    def test_native_tool_role_and_function_call_output_turns_pair_across_converters(self) -> None:
        cm = ContextManager("sys", "init", [], model_max_context=1_800)
        # Native OpenAI Chat role="tool" turn
        cm.append_turn(
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "r1",
                "tool_calls": [
                    {"id": "nat_1", "type": "function", "function": {"name": "move", "arguments": '{"pad":"' + ("x" * 2_700) + '"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "nat_1", "name": "move", "content": "ok1"},
        )
        # Native OpenAI Responses function_call_output turn
        cm.append_turn(
            {
                "role": "assistant",
                "output": [
                    {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "r2"}]},
                    {"type": "function_call", "call_id": "nat_2", "name": "move", "arguments": '{"pad":"' + ("y" * 2_700) + '"}'},
                ],
            },
            {"type": "function_call_output", "call_id": "nat_2", "output": "ok2"},
        )

        msgs, newly = cm.build_messages()
        assert newly == 1
        ant = _convert_messages_to_anthropic(msgs)
        assert ant[0]["role"] == "user"
        assert ant[1]["content"][0]["id"] == "nat_2"
        assert ant[2]["content"][0]["tool_use_id"] == "nat_2"

        oai_chat = _convert_messages_to_openai_chat(msgs)
        assert oai_chat[2]["tool_calls"][0]["id"] == "nat_2"
        assert oai_chat[3]["tool_call_id"] == "nat_2"

        oai_resp = _convert_messages_to_openai_response(msgs)
        assert all(item.get("type") != "reasoning" for item in oai_resp)
        assert oai_resp[2]["call_id"] == "nat_2"
        assert oai_resp[3]["call_id"] == "nat_2"
