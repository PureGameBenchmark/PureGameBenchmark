"""Unit tests for puregamebench.core.llm_client."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx2
import openai
import pytest

from puregamebench.core.config import ModelConfig
from puregamebench.core.llm_client import (
    ChatResponse,
    ContextLengthError,
    DeadlineExceededError,
    LLMClient,
    RunCancelledError,
    ToolCall,
    _classify_context_error,
    _convert_messages_to_anthropic,
    _convert_messages_to_openai_chat,
    _convert_messages_to_openai_response,
    _default_max_tokens,
    _openai_base_url,
    _parse_tool_arguments,
)


def _ant_bad_request(message: str, *, status_code: int = 400, body: object | None = None) -> anthropic.BadRequestError:
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx2.Response(status_code=status_code, request=req)
    return anthropic.BadRequestError(message, response=resp, body=body)


def _oai_bad_request(message: str, *, status_code: int = 400, body: object | None = None) -> openai.BadRequestError:
    req = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp = httpx2.Response(status_code=status_code, request=req)
    return openai.BadRequestError(message, response=resp, body=body)


class _ClosingStream:
    """Stub stream iterator tracking close() calls and optionally sleeping/triggering callbacks."""

    def __init__(self, items: list[object], *, sleep_per_item: float = 0.0, on_yield=None) -> None:
        self._items = items
        self._sleep_per_item = sleep_per_item
        self._on_yield = on_yield
        self.closed = False
        self.close_calls = 0

    def __iter__(self):
        for idx, item in enumerate(self._items):
            if self._sleep_per_item > 0:
                time.sleep(self._sleep_per_item)
            if self._on_yield is not None:
                self._on_yield(idx, item)
            yield item

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1


def _make_client(
    llm_type: str,
    model: str = "test-model",
    thinking: str = "none",
    max_output_tokens: int | None = None,
    base_url: str = "https://api.example.com",
) -> tuple[LLMClient, MagicMock]:
    client = object.__new__(LLMClient)
    client.config = ModelConfig(
        llm_model=model,
        llm_base_url=base_url,
        llm_auth_token="sk-test",
        llm_type=llm_type,
        thinking=thinking,
        max_output_tokens=max_output_tokens,
    )
    mock_sdk = MagicMock()
    client._client = mock_sdk
    return client, mock_sdk


class TestHelpersAndExports:
    def test_helpers_and_response_defaults(self) -> None:
        assert _openai_base_url("https://api.deepseek.com/") == "https://api.deepseek.com/v1"
        assert _openai_base_url("https://open.bigmodel.cn/api/paas/v4/") == "https://open.bigmodel.cn/api/paas/v4"
        assert _parse_tool_arguments('{"moves": "R U"}') == {"moves": "R U"}
        assert _parse_tool_arguments("{broken") == {}
        assert _default_max_tokens("claude-opus-5-5") == 128000
        assert _default_max_tokens("deepseek-reasoner") == 393216

        resp = ChatResponse(tool_calls=[ToolCall(id="1", name="m", input={})], stop_reason="tool_use", input_tokens=10, output_tokens=5)
        assert resp.text == ""
        assert resp.reasoning_excerpt == ""
        assert resp.cache_read_tokens == 0
        assert resp.cache_creation_tokens == 0
        assert resp.raw_assistant_message is None

        assert issubclass(ContextLengthError, RuntimeError)
        assert issubclass(DeadlineExceededError, TimeoutError)
        assert issubclass(RunCancelledError, RuntimeError)


class TestAnthropicUsageAndErrors:
    def test_anthropic_stream_sums_cache_tokens_into_input_tokens(self) -> None:
        client, mock_sdk = _make_client("anthropic_message", model="claude-sonnet-5-5")
        events = [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    usage=SimpleNamespace(
                        input_tokens=100,
                        cache_read_input_tokens=400,
                        cache_creation_input_tokens=50,
                    )
                ),
            ),
            SimpleNamespace(
                type="content_block_start",
                index=0,
                content_block=SimpleNamespace(type="text", text=""),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="text_delta", text="Done."),
            ),
            SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn"),
                usage=SimpleNamespace(
                    output_tokens=25,
                    input_tokens=None,
                    cache_read_input_tokens=None,
                    cache_creation_input_tokens=None,
                ),
            ),
        ]
        mock_sdk.messages.create.return_value = _ClosingStream(events)

        counts: list[tuple[int, int]] = []
        resp = client.chat(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            [],
            on_token_counts=lambda i, o: counts.append((i, o)),
        )
        assert resp.input_tokens == 550
        assert resp.cache_read_tokens == 400
        assert resp.cache_creation_tokens == 50
        assert resp.output_tokens == 25
        assert resp.text == "Done."
        assert counts == [(550, 0), (550, 25)]

    def test_anthropic_non_stream_message_sums_cache_tokens_and_preserves_blocks(self) -> None:
        client, mock_sdk = _make_client("anthropic_message", model="claude-sonnet-5-5", thinking="max")
        mock_sdk.beta.messages.create.return_value = SimpleNamespace(
            stop_reason="tool_use",
            usage=SimpleNamespace(
                input_tokens=120,
                cache_read_input_tokens=300,
                cache_creation_input_tokens=80,
                output_tokens=40,
            ),
            content=[
                SimpleNamespace(type="thinking", thinking="plan move", signature="sig_nonstream"),
                SimpleNamespace(type="redacted_thinking", data="redacted_payload"),
                SimpleNamespace(type="text", text="Calling move."),
                SimpleNamespace(type="tool_use", id="tu_ns_1", name="move", input={"moves": "R"}),
            ],
        )

        resp = client.chat(
            [{"role": "user", "content": "go"}],
            [{"name": "move", "parameters": {"type": "object"}}],
        )
        assert resp.input_tokens == 500
        assert resp.cache_read_tokens == 300
        assert resp.cache_creation_tokens == 80
        assert resp.output_tokens == 40
        assert resp.reasoning_excerpt == "plan move"
        assert resp.tool_calls == [ToolCall(id="tu_ns_1", name="move", input={"moves": "R"})]
        assert resp.raw_assistant_message == {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan move", "signature": "sig_nonstream"},
                {"type": "redacted_thinking", "data": "redacted_payload"},
                {"type": "text", "text": "Calling move."},
                {"type": "tool_use", "id": "tu_ns_1", "name": "move", "input": {"moves": "R"}},
            ],
        }

    def test_anthropic_context_length_bad_request_raises_without_stripping_thinking(self) -> None:
        client, mock_sdk = _make_client("anthropic_message", model="claude-opus-5-5", thinking="max")
        mock_sdk.beta.messages.create.side_effect = _ant_bad_request(
            "prompt is too long: 215000 tokens > 200000 maximum",
            body={"type": "error", "error": {"type": "invalid_request_error", "message": "prompt is too long"}},
        )

        with pytest.raises(ContextLengthError):
            client.chat(
                [{"role": "user", "content": "huge prompt"}],
                [{"name": "move", "parameters": {"type": "object"}}],
            )
        mock_sdk.beta.messages.create.assert_called_once()
        mock_sdk.messages.create.assert_not_called()

    def test_anthropic_unrelated_bad_request_does_not_strip_thinking(self) -> None:
        client, mock_sdk = _make_client("anthropic_message", model="claude-opus-5-5", thinking="max")
        mock_sdk.beta.messages.create.side_effect = _ant_bad_request(
            "messages.0.content: invalid tool_use block schema"
        )

        with pytest.raises(anthropic.BadRequestError):
            client.chat(
                [{"role": "user", "content": "hi"}],
                [{"name": "move", "parameters": {"type": "object"}}],
            )
        mock_sdk.messages.create.assert_not_called()

    def test_anthropic_explicit_unsupported_thinking_falls_back_with_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        client, mock_sdk = _make_client("anthropic_message", model="claude-legacy", thinking="max")
        body = {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "invalid parameter: thinking is not supported for this model"},
        }
        mock_sdk.beta.messages.create.side_effect = _ant_bad_request(
            f"Error code: 400 - {body}",
            body=body,
        )
        mock_sdk.messages.create.return_value = _ClosingStream(
            [
                SimpleNamespace(
                    type="message_start",
                    message=SimpleNamespace(usage=SimpleNamespace(input_tokens=10, cache_read_input_tokens=0, cache_creation_input_tokens=0)),
                ),
                SimpleNamespace(
                    type="content_block_start",
                    index=0,
                    content_block=SimpleNamespace(type="text", text="ok"),
                ),
                SimpleNamespace(
                    type="message_delta",
                    delta=SimpleNamespace(stop_reason="end_turn"),
                    usage=SimpleNamespace(output_tokens=2),
                ),
            ]
        )

        resp = client.chat([{"role": "user", "content": "hi"}], [])
        assert resp.text == "ok"
        sent_kwargs = mock_sdk.messages.create.call_args.kwargs
        assert "thinking" not in sent_kwargs
        assert "betas" not in sent_kwargs
        assert any("Thinking not supported" in rec.message for rec in caplog.records)

    @pytest.mark.parametrize(
        "err_msg",
        [
            "thinking block signature mismatch",
            "max_tokens must be greater than thinking.budget_tokens",
            "Expected thinking block in assistant message",
        ],
    )
    def test_anthropic_bad_request_with_invalid_request_error_type_does_not_strip_thinking(
        self, err_msg: str
    ) -> None:
        client, mock_sdk = _make_client("anthropic_message", model="claude-opus-5-5", thinking="max")
        body = {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": err_msg},
        }
        mock_sdk.beta.messages.create.side_effect = _ant_bad_request(
            f"Error code: 400 - {body}",
            body=body,
        )

        with pytest.raises(anthropic.BadRequestError):
            client.chat(
                [{"role": "user", "content": "hi"}],
                [{"name": "move", "parameters": {"type": "object"}}],
            )
        mock_sdk.beta.messages.create.assert_called_once()
        mock_sdk.messages.create.assert_not_called()

    def test_anthropic_backtick_max_tokens_exceed_context_limit_raises_context_length_error(
        self,
    ) -> None:
        client, mock_sdk = _make_client("anthropic_message", model="claude-opus-5-5", thinking="max")
        msg = "input length and `max_tokens` exceed context limit: 180000 + 131072 > 200000"
        body = {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": msg},
        }
        mock_sdk.beta.messages.create.side_effect = _ant_bad_request(
            f"Error code: 400 - {body}",
            body=body,
        )

        with pytest.raises(ContextLengthError):
            client.chat(
                [{"role": "user", "content": "hi"}],
                [{"name": "move", "parameters": {"type": "object"}}],
            )
        mock_sdk.beta.messages.create.assert_called_once()
        mock_sdk.messages.create.assert_not_called()


class TestOpenAIContextErrors:
    def test_openai_completion_context_length_does_not_retry_without_stream_options(self) -> None:
        client, mock_sdk = _make_client("openai_completion", model="deepseek-reasoner", thinking="max")
        mock_sdk.chat.completions.create.side_effect = _oai_bad_request(
            "This model's maximum context length is 128000 tokens.",
            body={"error": {"code": "context_length_exceeded", "message": "maximum context length"}},
        )

        with pytest.raises(ContextLengthError):
            client.chat(
                [{"role": "user", "content": "too long"}],
                [{"name": "move", "parameters": {"type": "object"}}],
                on_token=lambda _: None,
            )
        mock_sdk.chat.completions.create.assert_called_once()

    def test_openai_response_context_length_error_streaming_and_non_streaming(self) -> None:
        client, mock_sdk = _make_client("openai_response", model="o3", thinking="max")
        mock_sdk.responses.create.side_effect = _oai_bad_request(
            "Input exceeds the context window of this model.",
            body={"error": {"code": "context_length_exceeded"}},
        )
        with pytest.raises(ContextLengthError):
            client.chat([{"role": "user", "content": "too long"}], [])

        mock_sdk.responses.create.side_effect = None
        mock_sdk.responses.create.return_value = _ClosingStream(
            [
                SimpleNamespace(
                    type="response.failed",
                    response=SimpleNamespace(
                        error=SimpleNamespace(code="context_length_exceeded", message="context length exceeded")
                    ),
                )
            ]
        )
        with pytest.raises(ContextLengthError):
            client.chat([{"role": "user", "content": "too long"}], [], on_token=lambda _: None)


class TestMultiTurnReasoningContinuation:
    def test_anthropic_two_turn_streaming_preserves_thinking_signature_and_redacted_block(self) -> None:
        client, mock_sdk = _make_client("anthropic_message", model="claude-opus-5-5", thinking="max")

        turn1_events = [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=50, cache_read_input_tokens=0, cache_creation_input_tokens=0)
                ),
            ),
            SimpleNamespace(
                type="content_block_start",
                index=0,
                content_block=SimpleNamespace(type="thinking", thinking="", signature=""),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="thinking_delta", thinking="Check box reachability."),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="signature_delta", signature="sig_turn1_xyz"),
            ),
            SimpleNamespace(
                type="content_block_start",
                index=1,
                content_block=SimpleNamespace(type="redacted_thinking", data="redacted_blob_1"),
            ),
            SimpleNamespace(
                type="content_block_start",
                index=2,
                content_block=SimpleNamespace(type="text", text=""),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=2,
                delta=SimpleNamespace(type="text_delta", text="Moving right."),
            ),
            SimpleNamespace(
                type="content_block_start",
                index=3,
                content_block=SimpleNamespace(type="tool_use", id="tu_ant_1", name="move", input={}),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=3,
                delta=SimpleNamespace(type="input_json_delta", partial_json='{"moves": "R"}'),
            ),
            SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="tool_use"),
                usage=SimpleNamespace(output_tokens=18),
            ),
        ]
        turn2_events = [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    usage=SimpleNamespace(input_tokens=90, cache_read_input_tokens=40, cache_creation_input_tokens=0)
                ),
            ),
            SimpleNamespace(
                type="content_block_start",
                index=0,
                content_block=SimpleNamespace(type="text", text=""),
            ),
            SimpleNamespace(
                type="content_block_delta",
                index=0,
                delta=SimpleNamespace(type="text_delta", text="Solved."),
            ),
            SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn"),
                usage=SimpleNamespace(output_tokens=5),
            ),
        ]
        mock_sdk.beta.messages.create.side_effect = [_ClosingStream(turn1_events), _ClosingStream(turn2_events)]

        tools = [{"name": "move", "parameters": {"type": "object"}}]
        streamed_tokens: list[str] = []
        messages = [
            {"role": "system", "content": "Solve sokoban."},
            {"role": "user", "content": "Start"},
        ]

        resp1 = client.chat(messages, tools, on_token=streamed_tokens.append)
        assert "sig_turn1_xyz" not in "".join(streamed_tokens)
        assert resp1.reasoning_excerpt == "Check box reachability."
        assert resp1.tool_calls == [ToolCall(id="tu_ant_1", name="move", input={"moves": "R"})]
        assert resp1.raw_assistant_message is not None

        messages.append(resp1.raw_assistant_message)
        messages.append(
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_ant_1", "content": "Moved right."}],
            }
        )

        resp2 = client.chat(messages, tools, on_token=streamed_tokens.append)
        assert resp2.text == "Solved."

        assert resp1.raw_assistant_message["content"] == [
            {"type": "thinking", "thinking": "Check box reachability.", "signature": "sig_turn1_xyz"},
            {"type": "redacted_thinking", "data": "redacted_blob_1"},
            {"type": "text", "text": "Moving right."},
            {"type": "tool_use", "id": "tu_ant_1", "name": "move", "input": {"moves": "R"}},
        ]
        turn1_kwargs = mock_sdk.beta.messages.create.call_args_list[0].kwargs
        assert turn1_kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert turn1_kwargs["output_config"] == {"effort": "max"}

        turn2_sent_msgs = mock_sdk.beta.messages.create.call_args_list[1].kwargs["messages"]
        assert turn2_sent_msgs[1]["role"] == "assistant"
        assert turn2_sent_msgs[1]["content"] == [
            {"type": "text", "text": "Moving right."},
            {"type": "tool_use", "id": "tu_ant_1", "name": "move", "input": {"moves": "R"}},
        ]
        assert turn2_sent_msgs[2] == {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_ant_1", "content": "Moved right."}],
        }

    def test_openai_completion_two_turn_streaming_preserves_reasoning_content(self) -> None:
        client, mock_sdk = _make_client("openai_completion", model="deepseek-reasoner", thinking="max")

        turn1_chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=None, reasoning_content="Think ", tool_calls=None),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="",
                            reasoning_content="about U.",
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id="call_ds_1",
                                    function=SimpleNamespace(name="move", arguments='{"moves": "U"}'),
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[],
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=20,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=30),
                ),
            ),
        ]
        turn2_chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="Done.", reasoning_content=None, tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=140, completion_tokens=5),
            )
        ]
        mock_sdk.chat.completions.create.side_effect = [_ClosingStream(turn1_chunks), _ClosingStream(turn2_chunks)]

        tools = [{"name": "move", "parameters": {"type": "object"}}]
        messages = [
            {"role": "system", "content": "Solve."},
            {"role": "user", "content": "Board"},
        ]

        tokens: list[str] = []
        resp1 = client.chat(messages, tools, on_token=tokens.append)
        assert resp1.reasoning_excerpt == "Think about U."
        assert resp1.input_tokens == 100
        assert resp1.cache_read_tokens == 30
        assert resp1.raw_assistant_message == {
            "role": "assistant",
            "content": None,
            "reasoning_content": "Think about U.",
            "tool_calls": [
                {
                    "id": "call_ds_1",
                    "type": "function",
                    "function": {"name": "move", "arguments": '{"moves": "U"}'},
                }
            ],
        }

        messages.append(resp1.raw_assistant_message)
        messages.append(
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_ds_1", "content": "Moved up."}],
            }
        )

        resp2 = client.chat(messages, tools, on_token=tokens.append)
        assert resp2.text == "Done."

        turn2_msgs = mock_sdk.chat.completions.create.call_args_list[1].kwargs["messages"]
        assert turn2_msgs[2]["role"] == "assistant"
        assert "reasoning_content" not in turn2_msgs[2]
        assert turn2_msgs[2]["tool_calls"][0]["id"] == "call_ds_1"
        assert turn2_msgs[3] == {"role": "tool", "tool_call_id": "call_ds_1", "content": "Moved up."}

    def test_openai_response_two_turn_streaming_preserves_reasoning_item(self) -> None:
        client, mock_sdk = _make_client("openai_response", model="o3", thinking="max")

        turn1_events = [
            SimpleNamespace(
                type="response.output_item.added",
                item=SimpleNamespace(type="reasoning", id="rs_1", summary=[]),
            ),
            SimpleNamespace(
                type="response.reasoning_summary_text.delta",
                item_id="rs_1",
                delta="Analyze corner pieces.",
            ),
            SimpleNamespace(
                type="response.output_item.done",
                item=SimpleNamespace(
                    type="reasoning",
                    id="rs_1",
                    summary=[SimpleNamespace(type="summary_text", text="Analyze corner pieces.")],
                    encrypted_content="enc_oai_rs1",
                    status="completed",
                ),
            ),
            SimpleNamespace(
                type="response.output_item.added",
                item=SimpleNamespace(
                    type="function_call",
                    id="fc_1",
                    call_id="call_oai_1",
                    name="apply_moves",
                    arguments="",
                ),
            ),
            SimpleNamespace(
                type="response.function_call_arguments.delta",
                item_id="fc_1",
                delta='{"moves": "R U"}',
            ),
            SimpleNamespace(
                type="response.output_item.done",
                item=SimpleNamespace(
                    type="function_call",
                    id="fc_1",
                    call_id="call_oai_1",
                    name="apply_moves",
                    arguments='{"moves": "R U"}',
                    status="completed",
                ),
            ),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="completed",
                    usage=SimpleNamespace(
                        input_tokens=80,
                        output_tokens=22,
                        input_tokens_details=SimpleNamespace(cached_tokens=16),
                    ),
                ),
            ),
        ]
        turn2_events = [
            SimpleNamespace(
                type="response.output_text.delta",
                delta="Cube solved.",
            ),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="completed",
                    usage=SimpleNamespace(input_tokens=120, output_tokens=6),
                ),
            ),
        ]
        mock_sdk.responses.create.side_effect = [_ClosingStream(turn1_events), _ClosingStream(turn2_events)]

        tools = [{"name": "apply_moves", "parameters": {"type": "object"}}]
        messages = [
            {"role": "system", "content": "Solve cube."},
            {"role": "user", "content": "Scrambled"},
        ]

        tokens: list[str] = []
        resp1 = client.chat(messages, tools, on_token=tokens.append)
        assert resp1.reasoning_excerpt == "Analyze corner pieces."
        assert resp1.cache_read_tokens == 16
        assert resp1.tool_calls == [ToolCall(id="call_oai_1", name="apply_moves", input={"moves": "R U"})]
        assert resp1.raw_assistant_message is not None

        messages.append(resp1.raw_assistant_message)
        messages.append(
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_oai_1", "content": "Applied."}],
            }
        )

        resp2 = client.chat(messages, tools, on_token=tokens.append)
        assert resp2.text == "Cube solved."

        assert resp1.raw_assistant_message["output"][0] == {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "Analyze corner pieces."}],
            "encrypted_content": "enc_oai_rs1",
            "status": "completed",
        }
        turn2_input = mock_sdk.responses.create.call_args_list[1].kwargs["input"]
        assert all(item.get("type") != "reasoning" for item in turn2_input)
        assert turn2_input[2]["type"] == "function_call"
        assert turn2_input[2]["call_id"] == "call_oai_1"
        assert turn2_input[3] == {
            "type": "function_call_output",
            "call_id": "call_oai_1",
            "output": "Applied.",
        }

    def test_reasoning_excerpt_truncated_to_2000_while_raw_message_stays_full(self) -> None:
        client, mock_sdk = _make_client("openai_completion", model="deepseek-reasoner", thinking="max")
        long_reasoning = "R" * 2500
        mock_sdk.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="ok", reasoning_content=long_reasoning, tool_calls=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

        resp = client.chat([{"role": "user", "content": "hi"}], [])
        assert len(resp.reasoning_excerpt) == 2000
        assert resp.raw_assistant_message is not None
        assert len(resp.raw_assistant_message["reasoning_content"]) == 2500

    def test_non_streaming_openai_response_and_stream_options_fallback(self) -> None:
        client, mock_sdk = _make_client("openai_response", model="o3", thinking="max")
        mock_sdk.responses.create.return_value = SimpleNamespace(
            status="completed",
            usage=SimpleNamespace(
                input_tokens=60,
                output_tokens=15,
                input_tokens_details=SimpleNamespace(cached_tokens=20),
            ),
            output=[
                SimpleNamespace(
                    type="reasoning",
                    id="rs_ns_1",
                    summary=[SimpleNamespace(type="summary_text", text="Non-stream reasoning.")],
                    encrypted_content="enc_ns",
                ),
                SimpleNamespace(
                    type="function_call",
                    id="fc_ns_1",
                    call_id="call_ns_1",
                    name="move",
                    arguments='{"moves": "L"}',
                ),
            ],
        )
        resp = client.chat(
            [{"role": "user", "content": "hi"}],
            [{"name": "move", "parameters": {"type": "object"}}],
        )
        assert resp.reasoning_excerpt == "Non-stream reasoning."
        assert resp.cache_read_tokens == 20
        assert resp.raw_assistant_message == {
            "role": "assistant",
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_ns_1",
                    "summary": [{"type": "summary_text", "text": "Non-stream reasoning."}],
                    "encrypted_content": "enc_ns",
                },
                {
                    "type": "function_call",
                    "id": "fc_ns_1",
                    "call_id": "call_ns_1",
                    "name": "move",
                    "arguments": '{"moves": "L"}',
                },
            ],
        }

        chat_client, chat_sdk = _make_client("openai_completion", model="custom-proxy")
        chat_sdk.chat.completions.create.side_effect = [
            _oai_bad_request("Unrecognized request argument supplied: stream_options"),
            _ClosingStream(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(content="fallback ok", tool_calls=None),
                                finish_reason="stop",
                            )
                        ],
                        usage=None,
                    )
                ]
            ),
        ]
        chat_resp = chat_client.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
        assert chat_resp.text == "fallback ok"
        assert chat_sdk.chat.completions.create.call_count == 2
        assert "stream_options" not in chat_sdk.chat.completions.create.call_args_list[1].kwargs


class TestDeadlineAndStopCancellation:
    def test_preflight_deadline_and_stop_event_abort_before_sdk_call(self) -> None:
        client, mock_sdk = _make_client("anthropic_message")

        with pytest.raises(DeadlineExceededError):
            client.chat(
                [{"role": "user", "content": "hi"}],
                [],
                deadline_mono=time.monotonic() - 0.01,
            )
        mock_sdk.messages.create.assert_not_called()

        stop_ev = threading.Event()
        stop_ev.set()
        with pytest.raises(RunCancelledError):
            client.chat(
                [{"role": "user", "content": "hi"}],
                [],
                stop_event=stop_ev,
            )
        mock_sdk.messages.create.assert_not_called()

    @pytest.mark.parametrize(
        "llm_type,sdk_attr",
        [
            ("anthropic_message", "messages"),
            ("openai_completion", "chat"),
            ("openai_response", "responses"),
        ],
    )
    def test_streaming_deadline_exceeded_closes_stream(self, llm_type: str, sdk_attr: str) -> None:
        client, mock_sdk = _make_client(llm_type)
        if llm_type == "anthropic_message":
            items = [
                SimpleNamespace(
                    type="content_block_delta",
                    index=0,
                    delta=SimpleNamespace(type="text_delta", text="a"),
                )
                for _ in range(10)
            ]
            stream = _ClosingStream(items, sleep_per_item=0.02)
            mock_sdk.messages.create.return_value = stream
            create_mock = mock_sdk.messages.create
        elif llm_type == "openai_completion":
            items = [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="a", reasoning_content=None, tool_calls=None),
                            finish_reason=None,
                        )
                    ],
                    usage=None,
                )
                for _ in range(10)
            ]
            stream = _ClosingStream(items, sleep_per_item=0.02)
            mock_sdk.chat.completions.create.return_value = stream
            create_mock = mock_sdk.chat.completions.create
        else:
            items = [
                SimpleNamespace(type="response.output_text.delta", delta="a")
                for _ in range(10)
            ]
            stream = _ClosingStream(items, sleep_per_item=0.02)
            mock_sdk.responses.create.return_value = stream
            create_mock = mock_sdk.responses.create

        deadline = time.monotonic() + 0.05
        with pytest.raises(DeadlineExceededError):
            client.chat(
                [{"role": "user", "content": "hi"}],
                [],
                on_token=lambda _: None,
                deadline_mono=deadline,
            )
        assert stream.closed is True
        assert create_mock.call_args.kwargs["timeout"] >= 1.0

    @pytest.mark.parametrize(
        "llm_type",
        ["anthropic_message", "openai_completion", "openai_response"],
    )
    def test_streaming_stop_event_closes_stream_and_raises_run_cancelled(self, llm_type: str) -> None:
        client, mock_sdk = _make_client(llm_type)
        stop_ev = threading.Event()

        def _trigger_stop(idx: int, _item: object) -> None:
            if idx == 1:
                stop_ev.set()

        if llm_type == "anthropic_message":
            items = [
                SimpleNamespace(
                    type="content_block_delta",
                    index=0,
                    delta=SimpleNamespace(type="text_delta", text="a"),
                )
                for _ in range(5)
            ]
            stream = _ClosingStream(items, on_yield=_trigger_stop)
            mock_sdk.messages.create.return_value = stream
        elif llm_type == "openai_completion":
            items = [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="a", reasoning_content=None, tool_calls=None),
                            finish_reason=None,
                        )
                    ],
                    usage=None,
                )
                for _ in range(5)
            ]
            stream = _ClosingStream(items, on_yield=_trigger_stop)
            mock_sdk.chat.completions.create.return_value = stream
        else:
            items = [
                SimpleNamespace(type="response.output_text.delta", delta="a")
                for _ in range(5)
            ]
            stream = _ClosingStream(items, on_yield=_trigger_stop)
            mock_sdk.responses.create.return_value = stream

        with pytest.raises(RunCancelledError):
            client.chat(
                [{"role": "user", "content": "hi"}],
                [],
                on_token=lambda _: None,
                stop_event=stop_ev,
            )
        assert stream.closed is True


class TestMessageConverters:
    def test_all_three_converters_preserve_tool_call_and_result_pairing(self) -> None:
        history = [
            {"role": "system", "content": "System instructions"},
            {"role": "user", "content": "Initial puzzle"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Step 1", "signature": "sig_1"},
                    {"type": "tool_use", "id": "call_1", "name": "move", "input": {"moves": "R"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "call_1", "content": "Moved"},
                ],
            },
        ]

        ant = _convert_messages_to_anthropic(history)
        assert all(m["role"] != "system" for m in ant)
        assert ant[1]["content"] == [
            {"type": "tool_use", "id": "call_1", "name": "move", "input": {"moves": "R"}}
        ]
        assert ant[2]["content"][0]["tool_use_id"] == "call_1"

        oai_chat = _convert_messages_to_openai_chat(history)
        assert oai_chat[0] == {"role": "system", "content": "System instructions"}
        assert "reasoning_content" not in oai_chat[2]
        assert oai_chat[2]["tool_calls"][0]["id"] == "call_1"
        assert oai_chat[3] == {"role": "tool", "tool_call_id": "call_1", "content": "Moved"}

        oai_resp = _convert_messages_to_openai_response(history)
        assert oai_resp[0] == {"role": "system", "content": "System instructions"}
        assert oai_resp[2] == {
            "type": "function_call",
            "call_id": "call_1",
            "name": "move",
            "arguments": json.dumps({"moves": "R"}),
        }
        assert oai_resp[3] == {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "Moved",
        }

        # OpenAI Chat & Responses raw_assistant_message convert cleanly across all 3 converters
        oai_chat_raw_history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "thought",
                "tool_calls": [
                    {
                        "id": "call_chat_1",
                        "type": "function",
                        "function": {"name": "move", "arguments": '{"moves": "U"}'},
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_chat_1", "content": "ok"}],
            },
        ]
        assert _convert_messages_to_anthropic(oai_chat_raw_history)[1]["content"][0]["id"] == "call_chat_1"
        assert _convert_messages_to_openai_response(oai_chat_raw_history)[2]["call_id"] == "call_chat_1"

        oai_resp_raw_history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "output": [
                    {"type": "reasoning", "id": "rs_x", "summary": [{"type": "summary_text", "text": "plan"}]},
                    {"type": "function_call", "call_id": "call_r_1", "name": "move", "arguments": '{"moves": "D"}'},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_r_1", "content": "ok"}],
            },
        ]
        assert _convert_messages_to_anthropic(oai_resp_raw_history)[1]["content"][0]["id"] == "call_r_1"
        oai_chat_from_resp = _convert_messages_to_openai_chat(oai_resp_raw_history)
        assert oai_chat_from_resp[2]["tool_calls"][0]["id"] == "call_r_1"
        assert "reasoning_content" not in oai_chat_from_resp[2]

    def test_openai_chat_converter_preserves_native_tool_role_and_translates_function_call_output(
        self,
    ) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_native_1",
                        "type": "function",
                        "function": {"name": "move", "arguments": '{"moves": "R"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_native_1",
                "name": "move",
                "content": "ok",
            },
            {
                "type": "function_call_output",
                "call_id": "call_resp_2",
                "output": "done",
            },
        ]
        converted = _convert_messages_to_openai_chat(msgs)
        assert converted[3] == {
            "role": "tool",
            "tool_call_id": "call_native_1",
            "name": "move",
            "content": "ok",
        }
        assert converted[4] == {
            "role": "tool",
            "tool_call_id": "call_resp_2",
            "content": "done",
        }


def test_openai_response_completed_preserves_multiple_function_calls_and_reasoning() -> None:
    client, mock_sdk = _make_client("openai_response", model="gpt-5", thinking="max")
    completed_resp = SimpleNamespace(
        status="completed",
        usage=SimpleNamespace(
            input_tokens=40,
            output_tokens=20,
            input_tokens_details=SimpleNamespace(cached_tokens=5),
        ),
        output=[
            SimpleNamespace(
                type="reasoning",
                id="rs_1",
                summary=[SimpleNamespace(type="summary_text", text="first thought ")],
            ),
            SimpleNamespace(
                type="reasoning",
                id="rs_2",
                summary=[SimpleNamespace(type="summary_text", text="second thought")],
            ),
            SimpleNamespace(
                type="function_call",
                id="fc_1",
                call_id="call_a",
                name="a",
                arguments='{"x": 1}',
            ),
            SimpleNamespace(
                type="function_call",
                id="fc_2",
                call_id="call_b",
                name="b",
                arguments='{"y": 2}',
            ),
        ],
    )
    mock_sdk.responses.create.return_value = _ClosingStream(
        [SimpleNamespace(type="response.completed", response=completed_resp)]
    )

    resp = client.chat([{"role": "user", "content": "go"}], [], on_token=lambda _: None)
    assert [tc.name for tc in resp.tool_calls] == ["a", "b"]
    assert [tc.id for tc in resp.tool_calls] == ["call_a", "call_b"]
    assert [tc.input for tc in resp.tool_calls] == [{"x": 1}, {"y": 2}]
    assert len(resp.raw_assistant_message["output"]) == 4
    assert "first thought" in resp.reasoning_excerpt
    assert "second thought" in resp.reasoning_excerpt


def test_anthropic_converter_strips_unsigned_thinking_and_keeps_non_empty_content() -> None:
    history = [
        {"role": "user", "content": "start"},
        # Truncated mid-thinking on max_tokens with 0 tool calls (alone -> fallback text)
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "partial truncated thought..."},
            ],
        },
        {"role": "user", "content": "Please call a tool."},
        # Unsigned thinking alongside text + redacted_thinking + signed thinking
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "unsigned 2", "signature": ""},
                {"type": "redacted_thinking", "data": "enc_payload_123"},
                {"type": "thinking", "thinking": "signed ok", "signature": "sig_valid"},
                {"type": "text", "text": "let me move"},
            ],
        },
    ]

    ant = _convert_messages_to_anthropic(history)
    assert ant[1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "(no tool call)"}],
    }
    assert ant[3] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "let me move"},
        ],
    }


def test_openai_response_completed_only_stream_extracts_message_text() -> None:
    client, mock_sdk = _make_client("openai_response", model="gpt-5", thinking="none")
    completed_resp = SimpleNamespace(
        status="completed",
        usage=SimpleNamespace(
            input_tokens=20,
            output_tokens=10,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
        ),
        output=[
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[
                    SimpleNamespace(type="output_text", text="Hello "),
                    SimpleNamespace(type="text", text="world!"),
                ],
            )
        ],
    )
    mock_sdk.responses.create.return_value = _ClosingStream(
        [SimpleNamespace(type="response.completed", response=completed_resp)]
    )

    resp = client.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
    assert resp.text == "Hello world!"
    assert resp.tool_calls == []


def test_rate_limit_429_and_tpm_not_misclassified_as_context_error() -> None:
    err_429 = RuntimeError("Too many tokens per minute. Retry after 10s.")
    err_429.status_code = 429  # type: ignore[attr-defined]
    assert _classify_context_error(err_429) is False

    err_tpm = RuntimeError("Too many tokens per minute. Retry after 10s.")
    assert _classify_context_error(err_tpm) is False

    err_code = RuntimeError("Too many tokens")
    err_code.code = "rate_limit_exceeded"  # type: ignore[attr-defined]
    assert _classify_context_error(err_code) is False

    req = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    oai_rl = openai.RateLimitError(
        "Too many tokens per minute",
        response=httpx2.Response(status_code=429, request=req),
        body={"error": {"code": "rate_limit_exceeded", "message": "Too many tokens"}},
    )
    assert _classify_context_error(oai_rl) is False

    ant_rl = anthropic.RateLimitError(
        "Too many tokens per minute",
        response=httpx2.Response(status_code=429, request=req),
        body={"type": "error", "error": {"type": "rate_limit_error", "message": "Too many tokens"}},
    )
    assert _classify_context_error(ant_rl) is False

    # Real context errors remain classified as True
    assert _classify_context_error(_ant_bad_request("prompt is too long")) is True
    err_413 = RuntimeError("Entity too large")
    err_413.status_code = 413  # type: ignore[attr-defined]
    assert _classify_context_error(err_413) is True
    assert _classify_context_error(RuntimeError("too many tokens in prompt")) is True
    assert _classify_context_error(
        _oai_bad_request("limit", body={"error": {"code": "context_length_exceeded"}})
    ) is True

    # Streamed response.failed / error rate-limit events must NOT raise ContextLengthError
    client, mock_sdk = _make_client("openai_response", model="gpt-5")
    mock_sdk.responses.create.return_value = _ClosingStream(
        [
            SimpleNamespace(
                type="response.failed",
                response=SimpleNamespace(
                    error=SimpleNamespace(
                        code="rate_limit_exceeded",
                        message="Too many tokens per minute. Retry after 10s.",
                    )
                ),
            )
        ]
    )
    with pytest.raises(RuntimeError) as exc_info:
        client.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
    assert not isinstance(exc_info.value, ContextLengthError)

    mock_sdk.responses.create.return_value = _ClosingStream(
        [
            SimpleNamespace(
                type="error",
                code="rate_limit_exceeded",
                message="Too many tokens per minute. Retry after 10s.",
            )
        ]
    )
    with pytest.raises(RuntimeError) as exc_info2:
        client.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
    assert not isinstance(exc_info2.value, ContextLengthError)


def test_anthropic_thinking_none_sends_disabled_with_unsupported_fallback() -> None:
    client, mock_sdk = _make_client("anthropic_message", model="claude-opus-5-5", thinking="none")
    ok_stream = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(
                    input_tokens=20,
                    cache_read_input_tokens=0,
                    cache_creation_input_tokens=0,
                )
            ),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=5),
        ),
    ]
    mock_sdk.messages.create.return_value = _ClosingStream(ok_stream)
    client.chat([{"role": "user", "content": "hi"}], [])
    sent = mock_sdk.messages.create.call_args.kwargs
    assert sent["thinking"] == {"type": "disabled"}

    # Older endpoint rejecting thinking={"type": "disabled"} falls back without thinking
    mock_sdk.messages.create.reset_mock()
    err = _ant_bad_request(
        "thinking is not supported for this model",
        body={"error": {"type": "invalid_request_error", "message": "thinking is not supported for this model"}},
    )
    mock_sdk.messages.create.side_effect = [err, _ClosingStream(ok_stream)]
    resp = client.chat([{"role": "user", "content": "hi"}], [])
    assert resp.output_tokens == 5
    assert mock_sdk.messages.create.call_count == 2
    assert mock_sdk.messages.create.call_args_list[0].kwargs["thinking"] == {"type": "disabled"}
    assert "thinking" not in mock_sdk.messages.create.call_args_list[1].kwargs


def test_anthropic_message_delta_replaces_cache_tuple_without_double_counting() -> None:
    client, mock_sdk = _make_client("anthropic_message", model="claude-opus-5-5", thinking="none")
    mock_sdk.messages.create.return_value = _ClosingStream(
        [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    usage=SimpleNamespace(
                        input_tokens=404,
                        cache_read_input_tokens=None,
                        cache_creation_input_tokens=1967,
                    )
                ),
            ),
            SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason="end_turn"),
                usage=SimpleNamespace(
                    input_tokens=404,
                    cache_read_input_tokens=1967,
                    cache_creation_input_tokens=None,
                    output_tokens=51,
                ),
            ),
        ]
    )
    resp = client.chat([{"role": "user", "content": "hi"}], [])
    assert resp.cache_read_tokens == 1967
    assert resp.cache_creation_tokens == 0
    assert resp.input_tokens == 2371
    assert resp.output_tokens == 51


def test_anthropic_unsupported_effort_only_falls_back_preserving_thinking() -> None:
    client, mock_sdk = _make_client("anthropic_message", model="claude-sonnet-4", thinking="max")
    ok_stream = [
        SimpleNamespace(
            type="message_start",
            message=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=10, cache_read_input_tokens=0, cache_creation_input_tokens=0)
            ),
        ),
        SimpleNamespace(
            type="message_delta",
            delta=SimpleNamespace(stop_reason="end_turn"),
            usage=SimpleNamespace(output_tokens=3),
        ),
    ]
    err = _ant_bad_request(
        "output_config.effort is not supported for this model",
        body={"error": {"type": "invalid_request_error", "message": "output_config: extra inputs are not permitted"}},
    )
    mock_sdk.beta.messages.create.side_effect = [err, _ClosingStream(ok_stream)]
    resp = client.chat([{"role": "user", "content": "hi"}], [])
    assert resp.output_tokens == 3
    assert mock_sdk.beta.messages.create.call_count == 2
    assert mock_sdk.beta.messages.create.call_args_list[0].kwargs["output_config"] == {"effort": "max"}
    second_kwargs = mock_sdk.beta.messages.create.call_args_list[1].kwargs
    assert "output_config" not in second_kwargs
    assert second_kwargs["thinking"] == {"type": "adaptive", "display": "summarized"}


def test_effort_levels_and_no_thinking_across_protocols_and_cli() -> None:
    from puregamebench import cli
    from puregamebench.core.config import normalize_thinking_profile

    # Config normalization
    assert normalize_thinking_profile(None, None) == "max"
    assert normalize_thinking_profile(False, None) == "none"
    assert normalize_thinking_profile(True, "high") == "high"
    assert normalize_thinking_profile(None, "xhigh") == "xhigh"
    with pytest.raises(ValueError):
        normalize_thinking_profile("none", "high")
    with pytest.raises(ValueError):
        normalize_thinking_profile("low", "high")
    with pytest.raises(ValueError):
        normalize_thinking_profile("turbo", None)

    # CLI parser & override resolution
    parser = cli.build_parser()
    assert cli._resolve_thinking_override(parser.parse_args(["run"])) is None
    assert cli._resolve_thinking_override(parser.parse_args(["run", "--no-thinking"])) == "none"
    assert cli._resolve_thinking_override(parser.parse_args(["run", "--effort", "high"])) == "high"
    assert cli._resolve_thinking_override(parser.parse_args(["run", "--thinking", "low"])) == "low"
    assert cli._resolve_thinking_override(parser.parse_args(["run", "--thinking"])) == "max"
    with pytest.raises(ValueError):
        cli._resolve_thinking_override(parser.parse_args(["run", "--no-thinking", "--effort", "low"]))
    with pytest.raises(ValueError):
        cli._resolve_thinking_override(parser.parse_args(["run", "--thinking", "none", "--effort", "medium"]))
    with pytest.raises(ValueError):
        cli._resolve_thinking_override(parser.parse_args(["run", "--thinking", "low", "--effort", "high"]))

    # Anthropic custom effort
    ant_client, ant_sdk = _make_client("anthropic_message", model="claude-opus-5-5", thinking="high")
    ant_sdk.beta.messages.create.return_value = _ClosingStream([])
    ant_client.chat([{"role": "user", "content": "hi"}], [])
    assert ant_sdk.beta.messages.create.call_args.kwargs["output_config"] == {"effort": "high"}

    # OpenAI Chat custom effort & thinking=none with 400 fallback
    oai_client, oai_sdk = _make_client("openai_completion", model="deepseek-flash", thinking="medium")
    oai_sdk.chat.completions.create.return_value = _ClosingStream([])
    oai_client.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
    assert oai_sdk.chat.completions.create.call_args.kwargs["reasoning_effort"] == "medium"

    oai_none, oai_none_sdk = _make_client("openai_completion", model="gpt-4o", thinking="none")
    err = _oai_bad_request(
        "Unrecognized request argument supplied: reasoning_effort",
        body={"error": {"message": "reasoning_effort is not supported for this model"}},
    )
    oai_none_sdk.chat.completions.create.side_effect = [err, _ClosingStream([])]
    oai_none.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
    assert oai_none_sdk.chat.completions.create.call_args_list[0].kwargs["reasoning_effort"] == "none"
    assert "reasoning_effort" not in oai_none_sdk.chat.completions.create.call_args_list[1].kwargs

    # OpenAI Responses custom effort & thinking=none with 400 fallback
    resp_client, resp_sdk = _make_client("openai_response", model="gpt-6.2-sol", thinking="xhigh")
    resp_sdk.responses.create.return_value = _ClosingStream([])
    resp_client.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
    assert resp_sdk.responses.create.call_args.kwargs["reasoning"] == {"effort": "xhigh"}

    resp_none, resp_none_sdk = _make_client("openai_response", model="o3", thinking="none")
    r_err = _oai_bad_request(
        "Invalid value for reasoning.effort",
        body={"error": {"message": "invalid value for reasoning effort: none is not supported"}},
    )
    resp_none_sdk.responses.create.side_effect = [r_err, _ClosingStream([])]
    resp_none.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
    assert resp_none_sdk.responses.create.call_args_list[0].kwargs["reasoning"] == {"effort": "none"}
    assert "reasoning" not in resp_none_sdk.responses.create.call_args_list[1].kwargs


def test_codex_sol_audit_fixes_haiku_json_sanitization_and_bridge_overflow(
    tmp_path: Path,
) -> None:
    from puregamebench.core.llm_client import _default_max_tokens, _parse_tool_arguments
    from puregamebench.games.bridge_lab.render import _safe_added_nodes
    from puregamebench.storage.replay import write_replay_atomic
    from puregamebench.storage.trajectory import RawTrajectoryWriter

    assert _default_max_tokens("claude-haiku-4-5") == 64000
    assert _default_max_tokens("claude-opus-5-5") == 128000

    # Non-finite JSON numbers and lone surrogates are rejected at tool-argument boundary
    assert _parse_tool_arguments('{"x": 1e400}') == {}
    assert _parse_tool_arguments('{"x": Infinity}') == {}
    assert _parse_tool_arguments('{"s": "\\ud800"}') == {}
    assert _parse_tool_arguments({"x": float("nan")}) == {}
    assert _parse_tool_arguments('{"ok": 42}') == {"ok": 42}

    # Replay writer forbids NaN/Infinity and escapes lone surrogates
    rep_path = write_replay_atomic(
        tmp_path,
        "att-clean",
        {"bad_num": float("inf"), "bad_str": "hi\ud800there", "turns": []},
    )
    loaded = json.loads(rep_path.read_text(encoding="utf-8"))
    assert loaded["bad_num"] is None
    assert loaded["bad_str"] == "hi?there"

    # Trajectory writer does not crash with UnicodeEncodeError on lone surrogates
    traj_path = tmp_path / "t.jsonl"
    with RawTrajectoryWriter(traj_path) as tw:
        tw.log_event("note", {"bad": "x\ud800y"})
    assert "x?y" in traj_path.read_text(encoding="utf-8")

    # Bridge Lab _safe_added_nodes skips huge integers instead of raising OverflowError
    assert _safe_added_nodes([{"id": "N1", "x_m": 10**400, "y_m": 0}, {"id": "N2", "x_m": 1, "y_m": 2}]) == [
        {"id": "N2", "x_m": 1.0, "y_m": 2.0}
    ]


class TestGeminiOpenAICompat:
    def test_default_max_tokens_for_gemini_families(self) -> None:
        from puregamebench.core.llm_client import _default_max_tokens

        assert _default_max_tokens("gemini-2.5-pro") == 65536
        assert _default_max_tokens("gemini-3-pro") == 65536
        assert _default_max_tokens("gemini-4-hydrogen") == 65536

    def test_list_error_body_formatting_and_context_classification(self) -> None:
        from puregamebench.core.llm_client import _classify_context_error, format_api_error

        err = _oai_bad_request(
            "Error code: 400",
            body=[
                {
                    "error": {
                        "code": 400,
                        "message": "Invalid reasoning_effort: max. Valid values are: high, low, medium, minimal, none, xhigh",
                        "status": "INVALID_ARGUMENT",
                    }
                }
            ],
        )
        formatted = format_api_error(err)
        assert "INVALID_ARGUMENT" in formatted
        assert "Invalid reasoning_effort: max" in formatted

        ctx_err = _oai_bad_request(
            "Error code: 400",
            body=[{"error": {"code": 400, "message": "maximum context length exceeded", "status": "INVALID_ARGUMENT"}}],
        )
        assert _classify_context_error(ctx_err) is True

    def test_reasoning_effort_step_down_and_per_client_cache(self) -> None:
        # Streaming: max -> xhigh (from Gemini list error), turn 2 reuses cached xhigh
        client, mock_sdk = _make_client("openai_completion", model="gemini-4-hydrogen", thinking="max")
        err_max = _oai_bad_request(
            "Error code: 400",
            body=[
                {
                    "error": {
                        "code": 400,
                        "message": "Invalid reasoning_effort: max. Valid values are: high, low, medium, minimal, none, xhigh",
                        "status": "INVALID_ARGUMENT",
                    }
                }
            ],
        )
        ok_chunk = SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )
        mock_sdk.chat.completions.create.side_effect = [
            err_max,
            _ClosingStream([ok_chunk]),
            _ClosingStream([ok_chunk]),
        ]
        client.chat([{"role": "user", "content": "t1"}], [], on_token=lambda _: None)
        client.chat([{"role": "user", "content": "t2"}], [], on_token=lambda _: None)
        efforts = [c.kwargs.get("reasoning_effort") for c in mock_sdk.chat.completions.create.call_args_list]
        assert efforts == ["max", "xhigh", "xhigh"]

        # Chained fallback: max -> xhigh -> high when model rejects XHIGH thinking level
        c2, sdk2 = _make_client("openai_completion", model="gemini-4-lite", thinking="max")
        err_xhigh = _oai_bad_request(
            "Error code: 400",
            body=[{"error": {"code": 400, "message": "Thinking level XHIGH is not supported for this model."}}],
        )
        sdk2.chat.completions.create.side_effect = [err_max, err_xhigh, _ClosingStream([ok_chunk])]
        c2.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
        assert [c.kwargs.get("reasoning_effort") for c in sdk2.chat.completions.create.call_args_list] == [
            "max",
            "xhigh",
            "high",
        ]

        # Valid-values list skips unsupported xhigh directly to high
        c3, sdk3 = _make_client("openai_completion", model="gemini-2.5-pro", thinking="max")
        err_no_xhigh = _oai_bad_request(
            "Error code: 400",
            body=[{"error": {"code": 400, "message": "Invalid reasoning_effort: max. Valid values are: high, low, medium, none"}}],
        )
        sdk3.chat.completions.create.side_effect = [err_no_xhigh, _ClosingStream([ok_chunk])]
        c3.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
        assert [c.kwargs.get("reasoning_effort") for c in sdk3.chat.completions.create.call_args_list] == [
            "max",
            "high",
        ]

        # Non-streaming: minimal -> low on thinking-level rejection
        c4, sdk4 = _make_client("openai_completion", model="gemini-4-hydrogen", thinking="minimal")
        err_min = _oai_bad_request(
            "Error code: 400",
            body=[{"error": {"code": 400, "message": "Thinking level MINIMAL is not supported for this model."}}],
        )
        non_stream_resp = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="ok", tool_calls=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=40),
        )
        sdk4.chat.completions.create.side_effect = [err_min, non_stream_resp]
        resp4 = c4.chat([{"role": "user", "content": "hi"}], [])
        assert [c.kwargs.get("reasoning_effort") for c in sdk4.chat.completions.create.call_args_list] == [
            "minimal",
            "low",
        ]
        assert resp4.output_tokens == 30  # total_tokens (40) - prompt_tokens (10)

    def test_streaming_null_index_parallel_and_fragmented_tool_calls_with_thought_signature(self) -> None:
        from puregamebench.core.llm_client import (
            _convert_messages_to_anthropic,
            _convert_messages_to_openai_chat,
            _convert_messages_to_openai_response,
        )

        client, mock_sdk = _make_client("openai_completion", model="gemini-4-hydrogen", thinking="low")
        sig = {"google": {"thought_signature": "EqNH_TEST_SIG"}}
        chunks = [
            # Empty placeholder delta with index=None should be ignored
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[SimpleNamespace(index=None, id=None, function=None)],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            # First parallel call (index=None, carries thought_signature, fragmented args)
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=None,
                                    id="call_1",
                                    function=SimpleNamespace(name="ping", arguments='{"x":'),
                                    extra_content=sig,
                                )
                            ],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=94, completion_tokens=12, total_tokens=142),
            ),
            # Continuation fragment with index=None and id=None
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=None,
                                    id=None,
                                    function=SimpleNamespace(name=None, arguments="1}"),
                                )
                            ],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            # Second parallel call in a later chunk with distinct id, index=None, no signature
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=None,
                                    id="call_2",
                                    function=SimpleNamespace(name="ping", arguments='{"x":2}'),
                                )
                            ],
                        ),
                        finish_reason=None,
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=94, completion_tokens=24, total_tokens=154),
            ),
            # Gemini streaming sends finish_reason="stop" after emitting tool_calls
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=None), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=1071, completion_tokens=184, total_tokens=4764),
            ),
        ]
        mock_sdk.chat.completions.create.return_value = _ClosingStream(chunks)

        resp = client.chat([{"role": "user", "content": "ping twice"}], [], on_token=lambda _: None)
        assert resp.stop_reason == "tool_use"
        assert resp.input_tokens == 1071
        assert resp.output_tokens == 3693  # 4764 - 1071 (includes hidden thinking tokens)
        assert len(resp.tool_calls) == 2
        assert resp.tool_calls[0].id == "call_1"
        assert resp.tool_calls[0].name == "ping"
        assert resp.tool_calls[0].input == {"x": 1}
        assert resp.tool_calls[0].extra_content == sig
        assert resp.tool_calls[1].id == "call_2"
        assert resp.tool_calls[1].input == {"x": 2}
        assert resp.tool_calls[1].extra_content is None

        # Raw assistant message preserves extra_content for OpenAI Chat only
        assert resp.raw_assistant_message is not None
        assistant_msg = resp.raw_assistant_message
        oai_msgs = _convert_messages_to_openai_chat([assistant_msg])
        assert oai_msgs[0]["tool_calls"][0]["extra_content"] == sig
        assert "extra_content" not in oai_msgs[0]["tool_calls"][1]

        ant_msgs = _convert_messages_to_anthropic([assistant_msg])
        assert "extra_content" not in ant_msgs[0]["content"][0]

        resp_msgs = _convert_messages_to_openai_response([assistant_msg])
        assert "extra_content" not in resp_msgs[0]

        # Raw assistant message also preserves extra_content only where present
        assert resp.raw_assistant_message["tool_calls"][0]["extra_content"] == sig
        assert "extra_content" not in resp.raw_assistant_message["tool_calls"][1]

    def test_non_streaming_extracts_extra_content_from_model_extra_and_usage_guard(self) -> None:
        client, mock_sdk = _make_client("openai_completion", model="gemini-4-hydrogen", thinking="low")
        sig = {"google": {"thought_signature": "SIG_NONSTREAM"}}
        tc_obj = SimpleNamespace(
            id="call_ns_1",
            function=SimpleNamespace(name="ping", arguments='{"x":7}'),
            model_extra={"extra_content": sig},
        )
        mock_sdk.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=None, tool_calls=[tc_obj]))],
            # Missing prompt_tokens must NOT attribute total_tokens to output_tokens
            usage=SimpleNamespace(prompt_tokens=None, completion_tokens=15, total_tokens=200),
        )
        resp = client.chat([{"role": "user", "content": "ping"}], [])
        assert resp.stop_reason == "tool_use"
        assert resp.tool_calls[0].extra_content == sig
        assert resp.output_tokens == 15


class TestOpenRouterAndAnthropicPromptCaching:
    def test_openrouter_claude_chat_completion_sends_cache_control_session_id_and_tracks_cache_writes(
        self,
    ) -> None:
        client, mock_sdk = _make_client(
            "openai_completion",
            model="anthropic/claude-opus-5.5",
            thinking="max",
            base_url="https://openrouter.ai/api/v1/",
        )
        # Streaming turn 1: cache write via model_extra fallback
        turn1_chunks = [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")],
                usage=None,
            ),
            SimpleNamespace(
                choices=[],
                usage=SimpleNamespace(
                    prompt_tokens=2210,
                    completion_tokens=40,
                    total_tokens=2250,
                    prompt_tokens_details=SimpleNamespace(
                        cached_tokens=0,
                        model_extra={"cache_write_tokens": 2100},
                    ),
                ),
            ),
        ]
        mock_sdk.chat.completions.create.return_value = _ClosingStream(turn1_chunks)
        resp1 = client.chat(
            [{"role": "system", "content": "rules"}, {"role": "user", "content": "go"}],
            [],
            on_token=lambda _: None,
            session_id="attempt-abc-123",
        )
        assert resp1.input_tokens == 2210
        assert resp1.cache_read_tokens == 0
        assert resp1.cache_creation_tokens == 2100
        sent_stream_kwargs = mock_sdk.chat.completions.create.call_args.kwargs
        assert sent_stream_kwargs["extra_body"] == {
            "cache_control": {"type": "ephemeral"},
            "session_id": "attempt-abc-123",
        }

        # Non-streaming turn 2: cache read + direct attribute cache_write_tokens
        mock_sdk.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="done", tool_calls=None))],
            usage=SimpleNamespace(
                prompt_tokens=3000,
                completion_tokens=25,
                total_tokens=3025,
                prompt_tokens_details=SimpleNamespace(cached_tokens=2100, cache_write_tokens=800),
            ),
        )
        resp2 = client.chat(
            [{"role": "system", "content": "rules"}, {"role": "user", "content": "next"}],
            [],
            session_id="attempt-abc-123",
        )
        assert resp2.input_tokens == 3000
        assert resp2.cache_read_tokens == 2100
        assert resp2.cache_creation_tokens == 800
        sent_ns_kwargs = mock_sdk.chat.completions.create.call_args.kwargs
        assert sent_ns_kwargs["extra_body"] == {
            "cache_control": {"type": "ephemeral"},
            "session_id": "attempt-abc-123",
        }

    def test_openrouter_non_claude_and_non_openrouter_extra_body_boundaries(self) -> None:
        # OpenRouter non-Claude: session_id only, no cache_control
        or_ds, mock_or_ds = _make_client(
            "openai_completion",
            model="deepseek/deepseek-v4.1-flash",
            base_url="https://openrouter.ai/api/v1/",
        )
        mock_or_ds.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="hi", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
        )
        or_ds.chat([{"role": "user", "content": "hi"}], [], session_id="sess-ds")
        assert mock_or_ds.chat.completions.create.call_args.kwargs["extra_body"] == {"session_id": "sess-ds"}

        # Blank or missing session_id on non-Claude OpenRouter omits extra_body entirely
        or_ds.chat([{"role": "user", "content": "hi"}], [], session_id="   ")
        assert "extra_body" not in mock_or_ds.chat.completions.create.call_args.kwargs

        # Non-OpenRouter endpoint never receives OpenRouter extra_body even for Claude model IDs
        proxy, mock_proxy = _make_client(
            "openai_completion",
            model="anthropic/claude-opus-5.5",
            base_url="https://www.sudocode.vip",
        )
        mock_proxy.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="hi", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
        )
        proxy.chat([{"role": "user", "content": "hi"}], [], session_id="sess-proxy")
        assert "extra_body" not in mock_proxy.chat.completions.create.call_args.kwargs

    def test_openrouter_responses_api_sends_cache_control_and_tracks_cache_writes(self) -> None:
        client, mock_sdk = _make_client(
            "openai_response",
            model="anthropic/claude-opus-5.5",
            thinking="max",
            base_url="https://openrouter.ai/api/v1/",
        )
        long_sid = "s" * 300
        # Non-streaming
        mock_sdk.responses.create.return_value = SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="message", role="assistant", content=[SimpleNamespace(type="output_text", text="ok")])],
            usage=SimpleNamespace(
                input_tokens=1500,
                output_tokens=20,
                input_tokens_details=SimpleNamespace(cached_tokens=1000, cache_write_tokens=450),
            ),
        )
        resp = client.chat([{"role": "user", "content": "hi"}], [], session_id=long_sid)
        assert resp.input_tokens == 1500
        assert resp.cache_read_tokens == 1000
        assert resp.cache_creation_tokens == 450
        assert mock_sdk.responses.create.call_args.kwargs["extra_body"] == {
            "cache_control": {"type": "ephemeral"},
            "session_id": "s" * 256,
        }

        # Streaming
        stream_events = [
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    status="completed",
                    output=[SimpleNamespace(type="message", role="assistant", content=[SimpleNamespace(type="output_text", text="ok")])],
                    usage=SimpleNamespace(
                        input_tokens=1800,
                        output_tokens=30,
                        input_tokens_details=SimpleNamespace(cached_tokens=1200, cache_write_tokens=500),
                    ),
                ),
            )
        ]
        mock_sdk.responses.create.return_value = _ClosingStream(stream_events)
        resp_s = client.chat(
            [{"role": "user", "content": "hi"}],
            [],
            on_token=lambda _: None,
            session_id="resp-sess",
        )
        assert resp_s.cache_read_tokens == 1200
        assert resp_s.cache_creation_tokens == 500
        assert mock_sdk.responses.create.call_args.kwargs["extra_body"] == {
            "cache_control": {"type": "ephemeral"},
            "session_id": "resp-sess",
        }

    def test_anthropic_message_cache_control_scope(self) -> None:
        stream_ok = lambda: _ClosingStream(
            [
                SimpleNamespace(
                    type="message_start",
                    message=SimpleNamespace(
                        usage=SimpleNamespace(input_tokens=10, cache_read_input_tokens=0, cache_creation_input_tokens=0)
                    ),
                ),
                SimpleNamespace(type="message_delta", delta=SimpleNamespace(stop_reason="end_turn"), usage=SimpleNamespace(output_tokens=2)),
            ]
        )

        # OpenRouter anthropic_message: top-level cache_control + extra_body.session_id
        or_ant, mock_or_ant = _make_client(
            "anthropic_message",
            model="anthropic/claude-opus-5.5",
            base_url="https://openrouter.ai/api",
        )
        mock_or_ant.messages.create.return_value = stream_ok()
        or_ant.chat([{"role": "user", "content": "hi"}], [], session_id="ant-or-1")
        kw = mock_or_ant.messages.create.call_args.kwargs
        assert kw["cache_control"] == {"type": "ephemeral"}
        assert kw["extra_body"] == {"session_id": "ant-or-1"}

        # Direct api.anthropic.com: top-level cache_control, no OpenRouter session_id
        direct_ant, mock_direct = _make_client(
            "anthropic_message",
            model="claude-opus-5-5",
            base_url="https://api.anthropic.com",
        )
        mock_direct.messages.create.return_value = stream_ok()
        direct_ant.chat([{"role": "user", "content": "hi"}], [], session_id="ant-direct-1")
        kw_direct = mock_direct.messages.create.call_args.kwargs
        assert kw_direct["cache_control"] == {"type": "ephemeral"}
        assert "extra_body" not in kw_direct

        # Third-party Anthropic-compatible proxy serving Claude: top-level cache_control, no OpenRouter session_id
        generic_ant, mock_generic = _make_client(
            "anthropic_message",
            model="claude-opus-5-5",
            base_url="https://www.sudocode.us",
        )
        mock_generic.messages.create.return_value = stream_ok()
        generic_ant.chat([{"role": "user", "content": "hi"}], [], session_id="ant-generic-1")
        kw_generic = mock_generic.messages.create.call_args.kwargs
        assert kw_generic["cache_control"] == {"type": "ephemeral"}
        assert "extra_body" not in kw_generic

        # Non-Claude model on anthropic_message proxy: neither cache_control nor session_id
        non_claude_ant, mock_non_claude = _make_client(
            "anthropic_message",
            model="deepseek-v4-flash",
            base_url="https://www.sudocode.us",
        )
        mock_non_claude.messages.create.return_value = stream_ok()
        non_claude_ant.chat([{"role": "user", "content": "hi"}], [], session_id="ant-non-claude-1")
        kw_non_claude = mock_non_claude.messages.create.call_args.kwargs
        assert "cache_control" not in kw_non_claude
        assert "extra_body" not in kw_non_claude

    def test_openrouter_wire_payload_serializes_top_level_cache_control_and_session_id(self) -> None:
        captured: list[tuple[str, dict[str, object]]] = []

        def _handler(request: httpx2.Request) -> httpx2.Response:
            payload = json.loads(request.content.decode("utf-8"))
            captured.append((str(request.url), payload))
            if str(request.url).endswith("/messages"):
                sse = (
                    "event: message_start\n"
                    'data: {"type":"message_start","message":{"id":"msg_wire_1","type":"message",'
                    '"role":"assistant","content":[],"model":"anthropic/claude-opus-5.5",'
                    '"stop_reason":null,"stop_sequence":null,'
                    '"usage":{"input_tokens":100,"output_tokens":0,'
                    '"cache_creation_input_tokens":600,"cache_read_input_tokens":0}}}\n\n'
                    "event: content_block_start\n"
                    'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                    "event: content_block_delta\n"
                    'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n'
                    "event: content_block_stop\n"
                    'data: {"type":"content_block_stop","index":0}\n\n'
                    "event: message_delta\n"
                    'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},'
                    '"usage":{"output_tokens":10}}\n\n'
                    "event: message_stop\n"
                    'data: {"type":"message_stop"}\n\n'
                )
                return httpx2.Response(
                    200,
                    content=sse.encode("utf-8"),
                    headers={"content-type": "text/event-stream"},
                    request=request,
                )
            body = {
                "id": "chatcmpl-wire-1",
                "object": "chat.completion",
                "created": 1,
                "model": "anthropic/claude-opus-5.5",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 700,
                    "completion_tokens": 10,
                    "total_tokens": 710,
                    "prompt_tokens_details": {
                        "cached_tokens": 500,
                        "cache_write_tokens": 200,
                    },
                },
            }
            return httpx2.Response(200, json=body, request=request)

        http_client = httpx2.Client(transport=httpx2.MockTransport(_handler))

        # OpenRouter OpenAI Chat Completions wire verification
        oai_client = object.__new__(LLMClient)
        oai_client.config = ModelConfig(
            llm_model="anthropic/claude-opus-5.5",
            llm_base_url="https://openrouter.ai/api/v1/",
            llm_auth_token="sk-or-test",
            llm_type="openai_completion",
            thinking="none",
        )
        oai_client._client = openai.OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key="sk-or-test",
            http_client=http_client,
        )
        oai_resp = oai_client.chat(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            [],
            session_id="wire-sess-1",
        )
        assert oai_resp.input_tokens == 700
        assert oai_resp.cache_read_tokens == 500
        assert oai_resp.cache_creation_tokens == 200

        # OpenRouter Anthropic Messages wire verification
        ant_client = object.__new__(LLMClient)
        ant_client.config = ModelConfig(
            llm_model="anthropic/claude-opus-5.5",
            llm_base_url="https://openrouter.ai/api",
            llm_auth_token="sk-or-test",
            llm_type="anthropic_message",
            thinking="none",
        )
        ant_client._client = anthropic.Anthropic(
            base_url="https://openrouter.ai/api",
            api_key="sk-or-test",
            http_client=http_client,
        )
        ant_resp = ant_client.chat(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            [],
            session_id="wire-sess-2",
        )
        assert ant_resp.input_tokens == 700
        assert ant_resp.cache_creation_tokens == 600

        assert len(captured) == 2
        assert captured[0][1]["cache_control"] == {"type": "ephemeral"}
        assert captured[0][1]["session_id"] == "wire-sess-1"
        assert captured[1][1]["cache_control"] == {"type": "ephemeral"}
        assert captured[1][1]["session_id"] == "wire-sess-2"

    def test_openrouter_and_direct_openai_gpt_sends_prompt_cache_key_within_64_chars(self) -> None:
        long_sid = "k" * 100

        # OpenRouter openai/gpt-6.2-sol (Chat Completions): prompt_cache_key (<=64) + session_id (no cache_control)
        or_gpt, mock_or_gpt = _make_client(
            "openai_completion",
            model="openai/gpt-6.2-sol",
            thinking="max",
            base_url="https://openrouter.ai/api/v1/",
        )
        mock_or_gpt.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok", tool_calls=None))],
            usage=SimpleNamespace(
                prompt_tokens=1800,
                completion_tokens=40,
                total_tokens=1840,
                prompt_tokens_details=SimpleNamespace(cached_tokens=1200, cache_write_tokens=600),
            ),
        )
        resp = or_gpt.chat([{"role": "user", "content": "hi"}], [], session_id=long_sid)
        assert resp.cache_read_tokens == 1200
        assert resp.cache_creation_tokens == 600
        kw = mock_or_gpt.chat.completions.create.call_args.kwargs
        assert kw["prompt_cache_key"] == "k" * 64
        assert kw["extra_body"] == {"session_id": long_sid}

        # OpenRouter openai/gpt-6.2-sol (Responses API)
        or_resp, mock_or_resp = _make_client(
            "openai_response",
            model="openai/gpt-6.2-sol",
            thinking="max",
            base_url="https://openrouter.ai/api/v1/",
        )
        mock_or_resp.responses.create.return_value = SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="message", role="assistant", content=[SimpleNamespace(type="output_text", text="ok")])],
            usage=SimpleNamespace(
                input_tokens=1800,
                output_tokens=20,
                input_tokens_details=SimpleNamespace(cached_tokens=1100, cache_write_tokens=700),
            ),
        )
        or_resp.chat([{"role": "user", "content": "hi"}], [], session_id="attempt-sol-1")
        rkw = mock_or_resp.responses.create.call_args.kwargs
        assert rkw["prompt_cache_key"] == "attempt-sol-1"
        assert rkw["extra_body"] == {"session_id": "attempt-sol-1"}

        # Direct api.openai.com: prompt_cache_key only, no OpenRouter extra_body
        direct_gpt, mock_direct_gpt = _make_client(
            "openai_completion",
            model="gpt-6.2-sol",
            base_url="https://api.openai.com/v1",
        )
        mock_direct_gpt.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=5),
        )
        direct_gpt.chat([{"role": "user", "content": "hi"}], [], session_id="attempt-direct-1")
        dkw = mock_direct_gpt.chat.completions.create.call_args.kwargs
        assert dkw["prompt_cache_key"] == "attempt-direct-1"
        assert "extra_body" not in dkw

        # Third-party proxy: neither prompt_cache_key nor extra_body
        proxy_gpt, mock_proxy_gpt = _make_client(
            "openai_completion",
            model="gpt-6.2-sol",
            base_url="https://www.sudocode.vip",
        )
        mock_proxy_gpt.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=5),
        )
        proxy_gpt.chat([{"role": "user", "content": "hi"}], [], session_id="attempt-proxy-1")
        pkw = mock_proxy_gpt.chat.completions.create.call_args.kwargs
        assert "prompt_cache_key" not in pkw
        assert "extra_body" not in pkw

    def test_openrouter_gpt_wire_payload_serializes_prompt_cache_key_and_session_id(self) -> None:
        captured: list[tuple[str, dict[str, object]]] = []

        def _handler(request: httpx2.Request) -> httpx2.Response:
            payload = json.loads(request.content.decode("utf-8"))
            captured.append((str(request.url), payload))
            if str(request.url).endswith("/responses"):
                body = {
                    "id": "resp_wire_gpt",
                    "object": "response",
                    "status": "completed",
                    "model": "openai/gpt-6.2-sol",
                    "output": [
                        {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 1600,
                        "output_tokens": 10,
                        "total_tokens": 1610,
                        "input_tokens_details": {"cached_tokens": 1200, "cache_write_tokens": 400},
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                }
            else:
                body = {
                    "id": "chatcmpl-wire-gpt",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "openai/gpt-6.2-sol",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "ok"},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1600,
                        "completion_tokens": 10,
                        "total_tokens": 1610,
                        "prompt_tokens_details": {"cached_tokens": 1200, "cache_write_tokens": 400},
                    },
                }
            return httpx2.Response(200, json=body, request=request)

        http_client = httpx2.Client(transport=httpx2.MockTransport(_handler))
        for llm_type in ("openai_completion", "openai_response"):
            client = object.__new__(LLMClient)
            client.config = ModelConfig(
                llm_model="openai/gpt-6.2-sol",
                llm_base_url="https://openrouter.ai/api/v1/",
                llm_auth_token="sk-or-test",
                llm_type=llm_type,
                thinking="none",
            )
            client._client = openai.OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key="sk-or-test",
                http_client=http_client,
            )
            resp = client.chat([{"role": "user", "content": "hi"}], [], session_id="sol-attempt-42")
            assert resp.input_tokens == 1600
            assert resp.cache_read_tokens == 1200
            assert resp.cache_creation_tokens == 400

        assert len(captured) == 2
        for _, payload in captured:
            assert payload["prompt_cache_key"] == "sol-attempt-42"
            assert payload["session_id"] == "sol-attempt-42"
            assert "cache_control" not in payload

    def test_minimax_official_endpoints_send_prompt_cache_key_and_parse_cached_tokens(self) -> None:
        # Official MiniMax domains (cn / io / minimaxi.com) send prompt_cache_key (<=64) without extra_body
        long_sid = "m" * 90
        for base_url in (
            "https://api.minimax.cn/v1",
            "https://api.minimax.io/v1/",
            "https://api.minimaxi.com/v1",
        ):
            client, mock_sdk = _make_client(
                "openai_completion",
                model="MiniMax-M4",
                thinking="max",
                base_url=base_url,
            )
            mock_sdk.chat.completions.create.return_value = iter(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(
                                    content=None,
                                    reasoning_content="think",
                                    tool_calls=[
                                        SimpleNamespace(
                                            index=0,
                                            id="call_mm_1",
                                            function=SimpleNamespace(name="fire", arguments='{"ports":["T0"]}'),
                                        )
                                    ],
                                ),
                                finish_reason="tool_calls",
                            )
                        ],
                        usage=None,
                    ),
                    SimpleNamespace(
                        choices=[],
                        usage=SimpleNamespace(
                            prompt_tokens=1992,
                            completion_tokens=130,
                            total_tokens=2122,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=1612),
                        ),
                    ),
                ]
            )
            tokens: list[str] = []
            resp = client.chat(
                [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
                [{"name": "fire", "description": "fire", "parameters": {"type": "object"}}],
                on_token=tokens.append,
                session_id=long_sid,
            )
            assert resp.input_tokens == 1992
            assert resp.output_tokens == 130
            assert resp.cache_read_tokens == 1612
            assert resp.cache_creation_tokens == 0
            kw = mock_sdk.chat.completions.create.call_args.kwargs
            assert kw["prompt_cache_key"] == "m" * 64
            assert kw["stream"] is True
            assert kw["stream_options"] == {"include_usage": True}
            assert kw["reasoning_effort"] == "max"
            assert "extra_body" not in kw

        # Lookalike host must NOT receive prompt_cache_key
        fake_client, mock_fake = _make_client(
            "openai_completion",
            model="MiniMax-M4",
            base_url="https://api.notminimax.cn/v1",
        )
        mock_fake.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=5),
        )
        fake_client.chat([{"role": "user", "content": "hi"}], [], session_id="attempt-mm-fake")
        assert "prompt_cache_key" not in mock_fake.chat.completions.create.call_args.kwargs

    def test_minimax_wire_payload_serializes_prompt_cache_key_for_chat_and_responses(self) -> None:
        captured: list[tuple[str, dict[str, object]]] = []

        def _handler(request: httpx2.Request) -> httpx2.Response:
            payload = json.loads(request.content.decode("utf-8"))
            captured.append((str(request.url), payload))
            if str(request.url).endswith("/responses"):
                body = {
                    "id": "resp_mm_1",
                    "object": "response",
                    "status": "completed",
                    "model": "MiniMax-M4",
                    "output": [
                        {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 1580,
                        "output_tokens": 149,
                        "total_tokens": 1729,
                        "input_tokens_details": {"cached_tokens": 1536},
                    },
                }
            else:
                body = {
                    "id": "chatcmpl-mm-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "MiniMax-M4",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "ok"},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1606,
                        "completion_tokens": 60,
                        "total_tokens": 1666,
                        "prompt_tokens_details": {"cached_tokens": 1604},
                    },
                }
            return httpx2.Response(200, json=body, request=request)

        http_client = httpx2.Client(transport=httpx2.MockTransport(_handler))
        for llm_type in ("openai_completion", "openai_response"):
            client = object.__new__(LLMClient)
            client.config = ModelConfig(
                llm_model="MiniMax-M4",
                llm_base_url="https://api.minimax.cn/v1",
                llm_auth_token="sk-mm-test",
                llm_type=llm_type,
                thinking="max",
            )
            client._client = openai.OpenAI(
                base_url="https://api.minimax.cn/v1",
                api_key="sk-mm-test",
                http_client=http_client,
            )
            resp = client.chat([{"role": "user", "content": "hi"}], [], session_id="mm-attempt-7")
            assert resp.cache_read_tokens in (1536, 1604)

        assert len(captured) == 2
        for _, payload in captured:
            assert payload["prompt_cache_key"] == "mm-attempt-7"
            assert "session_id" not in payload
            assert "cache_control" not in payload


class TestInlineThinkAndToolCallFallback:
    """Fallback parsing for local OpenAI-compatible servers (e.g. Qwen4 on SGLang/vLLM)
    that emit raw `</think>` and `<tool_call>` XML/JSON blocks inside `content` instead
    of structured `reasoning_content` / `tool_calls`.
    """

    def test_streaming_qwen4_unopened_think_and_parallel_xml_tool_calls(self) -> None:
        tools = [
            {
                "name": "fire",
                "description": "Fire laser beams",
                "parameters": {
                    "type": "object",
                    "properties": {"ports": {"type": "array", "items": {"type": "string"}}},
                    "required": ["ports"],
                },
            }
        ]
        # Exact pattern observed from RadixArk/Qwen4-35B-A3B-NVFP4 on http://127.0.0.1:30000/v1/
        chunks_text = [
            "We need to solve a 7x7 puzzle. Let's fire all 28 rays in two batches.",
            "</think>Starting with the full port set.",
            '<tool_call>\n<function=fire>\n<parameter=ports>\n["T0", "T1", "T2"]\n</parameter>\n</function>\n</tool_call>',
            '<tool_call>\n<function=fire>\n<parameter=ports>\n["R0", "R1"]\n</parameter>\n</function>\n</tool_call>',
        ]

        def _make_chunk(content: str, finish_reason: str | None = None) -> SimpleNamespace:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=content, reasoning_content=None, tool_calls=None),
                        finish_reason=finish_reason,
                    )
                ],
                usage=None,
            )

        stream = _ClosingStream(
            [
                *[_make_chunk(part) for part in chunks_text[:-1]],
                _make_chunk(chunks_text[-1], finish_reason="stop"),
                SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(prompt_tokens=1475, completion_tokens=1827),
                ),
            ]
        )
        client, mock_sdk = _make_client(
            "openai_completion",
            model="RadixArk/Qwen4-35B-A3B-NVFP4",
            base_url="http://127.0.0.1:30000/v1/",
        )
        mock_sdk.chat.completions.create.return_value = stream

        tokens: list[str] = []
        resp = client.chat(
            [{"role": "user", "content": "start"}],
            tools,
            on_token=tokens.append,
        )

        assert resp.stop_reason == "tool_use"
        assert len(resp.tool_calls) == 2
        assert resp.tool_calls[0].name == "fire"
        assert resp.tool_calls[0].input == {"ports": ["T0", "T1", "T2"]}
        assert resp.tool_calls[1].name == "fire"
        assert resp.tool_calls[1].input == {"ports": ["R0", "R1"]}
        assert resp.tool_calls[0].id and resp.tool_calls[1].id
        assert resp.tool_calls[0].id != resp.tool_calls[1].id
        assert resp.text == "Starting with the full port set."
        assert "We need to solve a 7x7 puzzle" in resp.reasoning_excerpt
        assert "</think>" not in resp.text
        assert "<tool_call>" not in resp.text
        assert resp.raw_assistant_message is not None
        assert "We need to solve a 7x7 puzzle" in resp.raw_assistant_message["reasoning_content"]
        assert len(resp.raw_assistant_message["tool_calls"]) == 2

        # Next turn history built from ChatResponse must NOT leak prior thinking or raw XML.
        next_turn_msgs = _convert_messages_to_openai_chat(
            [
                {"role": "user", "content": "start"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": resp.text},
                        *[
                            {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.input}
                            for tc in resp.tool_calls
                        ],
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": tc.id, "content": "ok"}
                        for tc in resp.tool_calls
                    ],
                },
            ]
        )
        asst = next_turn_msgs[1]
        assert asst["role"] == "assistant"
        assert asst["content"] == "Starting with the full port set."
        assert "reasoning_content" not in asst
        assert len(asst["tool_calls"]) == 2
        assert next_turn_msgs[2]["role"] == "tool"
        assert next_turn_msgs[2]["tool_call_id"] == resp.tool_calls[0].id

    def test_ignores_example_tool_calls_and_literal_closing_tag_inside_thinking(self) -> None:
        tools = [
            {
                "name": "fire",
                "description": "Fire laser beams",
                "parameters": {
                    "type": "object",
                    "properties": {"ports": {"type": "array", "items": {"type": "string"}}},
                    "required": ["ports"],
                },
            }
        ]
        # Reproduces log 2d62899f Turn 3 where thinking discusses malformed <tool_call> examples
        # and even mentions </think> literally before emitting the real closing </think> + call.
        content = (
            "Earlier I wrote something like:\n"
            "<tool_call>\n<function=fire.fire>\n<parameter=ports>[\"BAD\"]</parameter>\n</function>\n</tool_call>\n"
            "Also I should finish with </think> before calling:\n"
            "<tool_call>\n<function=fire>\n<parameter=ports>[\"FAKE\"]\n"
            "Okay, let's actually call fire now.</think>"
            '<tool_call>\n<function=fire>\n<parameter=ports>\n["T0", "B4"]\n</parameter>\n</function>\n</tool_call>'
        )
        fake_resp = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=content, reasoning_content=None, tool_calls=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=500, completion_tokens=100),
        )
        client, mock_sdk = _make_client("openai_completion", model="RadixArk/Qwen4-35B-A3B-NVFP4")
        mock_sdk.chat.completions.create.return_value = fake_resp

        resp = client.chat([{"role": "user", "content": "continue"}], tools)
        assert resp.stop_reason == "tool_use"
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "fire"
        assert resp.tool_calls[0].input == {"ports": ["T0", "B4"]}
        assert resp.text == ""
        assert "fire.fire" in resp.reasoning_excerpt

    def test_xml_parameter_type_coercion_all_game_schema_types_and_zero_args(self) -> None:
        tools = [
            {
                "name": "toggle_guess",
                "parameters": {
                    "type": "object",
                    "properties": {"r": {"type": "integer"}, "c": {"type": "integer"}},
                },
            },
            {
                "name": "submit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "design": {"type": "object"},
                        "explanation": {"type": "string"},
                        "force": {"type": "boolean"},
                        "weight": {"type": "number"},
                    },
                },
            },
            {
                "name": "apply_moves",
                "parameters": {
                    "type": "object",
                    "properties": {"moves": {"type": "string"}},
                },
            },
            {
                "name": "restart",
                "parameters": {"type": "object", "properties": {}},
            },
        ]
        content = (
            "<think>\nCheck every parameter type carefully.\n</think>\n"
            "<tool_call>\n<function=toggle_guess>\n<parameter=r>\n2\n</parameter>\n<parameter=c>\n4\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=submit>\n"
            '<parameter=design>\n{"nodes": [[0, 0], [1, 0]], "edges": [[0, 1]]}\n</parameter>\n'
            "<parameter=explanation>\n123\nLine two with a < b\n</parameter>\n"
            "<parameter=force>\ntrue\n</parameter>\n"
            "<parameter=weight>\n3.5\n</parameter>\n"
            "</function>\n</tool_call>\n"
            "<tool_call>\n<function=apply_moves>\n<parameter=moves>\ntrue\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=restart>\n</function>\n</tool_call>"
        )
        fake_resp = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=content, reasoning_content=None, tool_calls=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=80),
        )
        client, mock_sdk = _make_client("openai_completion", model="RadixArk/Qwen4-35B-A3B-NVFP4")
        mock_sdk.chat.completions.create.return_value = fake_resp

        resp = client.chat([{"role": "user", "content": "play"}], tools)
        assert resp.stop_reason == "tool_use"
        assert resp.reasoning_excerpt == "Check every parameter type carefully."
        assert resp.text == ""
        assert [tc.name for tc in resp.tool_calls] == ["toggle_guess", "submit", "apply_moves", "restart"]
        assert resp.tool_calls[0].input == {"r": 2, "c": 4}
        assert resp.tool_calls[1].input == {
            "design": {"nodes": [[0, 0], [1, 0]], "edges": [[0, 1]]},
            "explanation": "123\nLine two with a < b",
            "force": True,
            "weight": 3.5,
        }
        # Explicit string schema must NOT coerce "true" into bool True
        assert resp.tool_calls[2].input == {"moves": "true"}
        assert isinstance(resp.tool_calls[2].input["moves"], str)
        assert resp.tool_calls[3].input == {}

    def test_hermes_json_tool_call_fallback_and_structured_tool_calls_untouched(self) -> None:
        tools = [
            {
                "name": "fire",
                "parameters": {"type": "object", "properties": {"ports": {"type": "array"}}},
            }
        ]
        # 1. Hermes / Qwen2.5-3 JSON inside <tool_call>...</tool_call>
        json_content = (
            'Reasoning here.</think><tool_call>\n'
            '{"name": "fire", "arguments": {"ports": ["L0", "L1"]}}\n'
            "</tool_call>"
        )
        fake_resp_json = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=json_content, reasoning_content=None, tool_calls=None),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40),
        )
        client, mock_sdk = _make_client("openai_completion", model="Qwen3-32B")
        mock_sdk.chat.completions.create.return_value = fake_resp_json
        resp = client.chat([{"role": "user", "content": "go"}], tools)
        assert resp.stop_reason == "tool_use"
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "fire"
        assert resp.tool_calls[0].input == {"ports": ["L0", "L1"]}
        assert resp.reasoning_excerpt == "Reasoning here."
        assert resp.text == ""

        # 2. When server already returns structured tool_calls + reasoning_content, do NOT re-parse content
        structured_tc = SimpleNamespace(
            id="call_native_1",
            function=SimpleNamespace(name="fire", arguments='{"ports": ["T0"]}'),
        )
        fake_resp_native = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content='Note: <tool_call>\n<function=fire>\n<parameter=ports>["BAD"]</parameter>\n</function>\n</tool_call>',
                        reasoning_content="native thinking",
                        tool_calls=[structured_tc],
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40),
        )
        mock_sdk.chat.completions.create.return_value = fake_resp_native
        resp_native = client.chat([{"role": "user", "content": "go"}], tools)
        assert len(resp_native.tool_calls) == 1
        assert resp_native.tool_calls[0].id == "call_native_1"
        assert resp_native.tool_calls[0].input == {"ports": ["T0"]}
        assert resp_native.reasoning_excerpt == "native thinking"

    def test_rejects_non_finite_json_and_strips_think_even_without_tool_call(self) -> None:
        tools = [
            {
                "name": "fire",
                "parameters": {"type": "object", "properties": {"ports": {"type": "array"}}},
            }
        ]
        # 1. Thinking-only + plain text response (no tool call): still strips thinking from text
        text_only_resp = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content="Long internal monologue...</think>I need to think more.",
                        reasoning_content=None,
                        tool_calls=None,
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40),
        )
        client, mock_sdk = _make_client("openai_completion", model="RadixArk/Qwen4-35B-A3B-NVFP4")
        mock_sdk.chat.completions.create.return_value = text_only_resp
        resp = client.chat([{"role": "user", "content": "hi"}], tools)
        assert resp.tool_calls == []
        assert resp.stop_reason == "end_turn"
        assert resp.text == "I need to think more."
        assert resp.reasoning_excerpt == "Long internal monologue..."

        # 2. Truncated / unclosed <tool_call> is not emitted as garbage, and NaN is rejected
        nan_resp = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="length",
                    message=SimpleNamespace(
                        content=(
                            'plan</think><tool_call>\n<function=fire>\n<parameter=ports>\n[NaN]\n</parameter>\n</function>\n</tool_call>'
                            '<tool_call>\n<function=fire>\n<parameter=ports>\n["T0"'
                        ),
                        reasoning_content=None,
                        tool_calls=None,
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40),
        )
        mock_sdk.chat.completions.create.return_value = nan_resp
        resp2 = client.chat([{"role": "user", "content": "hi"}], tools)
        # First call had [NaN] (not valid JSON; kept as raw string rather than NaN float); second unclosed call skipped.
        assert len(resp2.tool_calls) == 1
        assert resp2.tool_calls[0].input["ports"] == "[NaN]"
        assert resp2.stop_reason == "max_tokens"


class TestGoogleGeminiThinkingConfigAndAbort:
    _GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

    def test_google_gemini_sends_thinking_config_with_include_thoughts_and_maps_max_to_xhigh(
        self,
    ) -> None:
        ok_chunk = SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )
        # 1. thinking="max" on Google Gemini endpoint -> thinking_level="xhigh" + include_thoughts=True, no reasoning_effort
        client, mock_sdk = _make_client(
            "openai_completion",
            model="gemini-4-hydrogen",
            thinking="max",
            base_url=self._GEMINI_URL,
        )
        mock_sdk.chat.completions.create.return_value = _ClosingStream([ok_chunk])
        client.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
        sent = mock_sdk.chat.completions.create.call_args.kwargs
        assert "reasoning_effort" not in sent
        assert sent["extra_body"] == {
            "extra_body": {
                "google": {
                    "thinking_config": {
                        "thinking_level": "xhigh",
                        "include_thoughts": True,
                    }
                }
            }
        }

        # 2. thinking="high" -> thinking_level="high" + include_thoughts=True
        c_high, sdk_high = _make_client(
            "openai_completion",
            model="gemini-4-hydrogen",
            thinking="high",
            base_url=self._GEMINI_URL,
        )
        sdk_high.chat.completions.create.return_value = _ClosingStream([ok_chunk])
        c_high.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
        sent_high = sdk_high.chat.completions.create.call_args.kwargs
        assert "reasoning_effort" not in sent_high
        assert sent_high["extra_body"]["extra_body"]["google"]["thinking_config"] == {
            "thinking_level": "high",
            "include_thoughts": True,
        }

        # 3. thinking="none" -> keeps reasoning_effort="none", no invalid thinking_level="none"
        c_none, sdk_none = _make_client(
            "openai_completion",
            model="gemini-4-hydrogen",
            thinking="none",
            base_url=self._GEMINI_URL,
        )
        sdk_none.chat.completions.create.return_value = _ClosingStream([ok_chunk])
        c_none.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
        sent_none = sdk_none.chat.completions.create.call_args.kwargs
        assert sent_none.get("reasoning_effort") == "none"
        assert "extra_body" not in sent_none

        # 4. OpenRouter Gemini model does NOT inject Google's double-nested extra_body
        c_or, sdk_or = _make_client(
            "openai_completion",
            model="google/gemini-4-hydrogen",
            thinking="max",
            base_url="https://openrouter.ai/api/v1/",
        )
        sdk_or.chat.completions.create.return_value = _ClosingStream([ok_chunk])
        c_or.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None, session_id="sid-1")
        sent_or = sdk_or.chat.completions.create.call_args.kwargs
        assert sent_or.get("reasoning_effort") == "max"
        assert sent_or.get("extra_body") == {"session_id": "sid-1"}

    def test_google_gemini_thinking_config_step_down_and_caching(self) -> None:
        ok_chunk = SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )
        err_xhigh = _oai_bad_request(
            "Error code: 400",
            body=[
                {
                    "error": {
                        "code": 400,
                        "message": "Thinking level XHIGH is not supported for this model. Please retry with other thinking level.",
                        "status": "INVALID_ARGUMENT",
                    }
                }
            ],
        )
        client, mock_sdk = _make_client(
            "openai_completion",
            model="gemini-4-carbon",
            thinking="max",
            base_url=self._GEMINI_URL,
        )
        mock_sdk.chat.completions.create.side_effect = [
            err_xhigh,
            _ClosingStream([ok_chunk]),
            _ClosingStream([ok_chunk]),
        ]
        client.chat([{"role": "user", "content": "t1"}], [], on_token=lambda _: None)
        client.chat([{"role": "user", "content": "t2"}], [], on_token=lambda _: None)
        levels = [
            c.kwargs["extra_body"]["extra_body"]["google"]["thinking_config"]["thinking_level"]
            for c in mock_sdk.chat.completions.create.call_args_list
        ]
        assert levels == ["xhigh", "high", "high"]
        assert all("reasoning_effort" not in c.kwargs for c in mock_sdk.chat.completions.create.call_args_list)

        # Non-streaming: minimal -> low step-down inside thinking_config
        err_min = _oai_bad_request(
            "Error code: 400",
            body=[
                {
                    "error": {
                        "code": 400,
                        "message": "Thinking level MINIMAL is not supported for this model. Please retry with other thinking level.",
                        "status": "INVALID_ARGUMENT",
                    }
                }
            ],
        )
        non_stream_resp = SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )
        c2, sdk2 = _make_client(
            "openai_completion",
            model="gemini-4-hydrogen",
            thinking="minimal",
            base_url=self._GEMINI_URL,
        )
        sdk2.chat.completions.create.side_effect = [err_min, non_stream_resp]
        c2.chat([{"role": "user", "content": "hi"}], [])
        levels2 = [
            c.kwargs["extra_body"]["extra_body"]["google"]["thinking_config"]["thinking_level"]
            for c in sdk2.chat.completions.create.call_args_list
        ]
        assert levels2 == ["minimal", "low"]

        # If thinking_config field itself is rejected on an older endpoint, fall back to omitting thinking_config
        err_field = _oai_bad_request(
            "Error code: 400",
            body=[{"error": {"code": 400, "message": 'Unknown name "thinking_config": Cannot find field.'}}],
        )
        c3, sdk3 = _make_client(
            "openai_completion",
            model="gemini-legacy",
            thinking="high",
            base_url=self._GEMINI_URL,
        )
        sdk3.chat.completions.create.side_effect = [err_field, _ClosingStream([ok_chunk])]
        c3.chat([{"role": "user", "content": "hi"}], [], on_token=lambda _: None)
        assert "extra_body" not in sdk3.chat.completions.create.call_args_list[1].kwargs

    def test_google_gemini_streaming_thought_deltas_closing_tag_and_live_usage(self) -> None:
        client, mock_sdk = _make_client(
            "openai_completion",
            model="gemini-4-hydrogen",
            thinking="max",
            base_url=self._GEMINI_URL,
        )
        sig = {"google": {"thought_signature": "SIG_HYDROGEN_1"}}
        chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="<thought>**Analyzing the board**\n\nChecking ports.\n\n",
                            tool_calls=None,
                            model_extra={"extra_content": {"google": {"thought": True}}},
                        ),
                        finish_reason=None,
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=1229, completion_tokens=0, total_tokens=6360),
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="**Planning firings**\n\nFiring T1 and T3.\n\n",
                            tool_calls=None,
                            model_extra={"extra_content": {"google": {"thought": True}}},
                        ),
                        finish_reason=None,
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=1229, completion_tokens=0, total_tokens=9255),
            ),
            # Closing </thought> arrives on the tool-call chunk WITHOUT google.thought=True
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="</thought>",
                            tool_calls=[
                                SimpleNamespace(
                                    index=None,
                                    id="call_1",
                                    function=SimpleNamespace(name="fire", arguments='{"ports":["T1","T3"]}'),
                                    model_extra={"extra_content": sig},
                                )
                            ],
                            model_extra={},
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content=None, tool_calls=None, model_extra={}),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=1229, completion_tokens=38, total_tokens=9293),
            ),
        ]
        mock_sdk.chat.completions.create.return_value = _ClosingStream(chunks)

        streamed_tokens: list[str] = []
        token_counts: list[tuple[int, int]] = []
        resp = client.chat(
            [{"role": "user", "content": "start"}],
            [{"name": "fire", "parameters": {"type": "object", "properties": {"ports": {"type": "array"}}}}],
            on_token=streamed_tokens.append,
            on_token_counts=lambda i, o: token_counts.append((i, o)),
        )
        assert resp.stop_reason == "tool_use"
        assert resp.text == ""
        assert "<thought>" not in resp.reasoning_excerpt
        assert "</thought>" not in resp.reasoning_excerpt
        assert resp.reasoning_excerpt.startswith("**Analyzing the board**")
        assert "**Planning firings**" in resp.reasoning_excerpt
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "fire"
        assert resp.tool_calls[0].input == {"ports": ["T1", "T3"]}
        assert resp.tool_calls[0].extra_content == sig
        # Live streamed tokens included thoughts without raw wrapper tags
        joined_stream = "".join(streamed_tokens)
        assert "**Analyzing the board**" in joined_stream
        assert "<thought>" not in joined_stream
        assert "</thought>" not in joined_stream
        # Live token counts progressed during thinking
        assert token_counts == [(1229, 5131), (1229, 8026), (1229, 8064)]
        # Raw message keeps reasoning_content for local audit log, content=None so Turn 2 never leaks </thought>
        assert resp.raw_assistant_message is not None
        assert resp.raw_assistant_message["content"] is None
        assert "reasoning_content" in resp.raw_assistant_message
        next_turn_msgs = _convert_messages_to_openai_chat([resp.raw_assistant_message])
        assert next_turn_msgs[0]["content"] is None
        assert "reasoning_content" not in next_turn_msgs[0]
        assert next_turn_msgs[0]["tool_calls"][0]["extra_content"] == sig

        # Streaming text-after-</thought> cleanly splits thought vs visible text
        text_chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="<thought>**Calc**\n\n17 * 23 = 391.\n\n",
                            tool_calls=None,
                            model_extra={"extra_content": {"google": {"thought": True}}},
                        ),
                        finish_reason=None,
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="</thought>391",
                            tool_calls=None,
                            model_extra={},
                        ),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=50, completion_tokens=4, total_tokens=112),
            ),
        ]
        mock_sdk.chat.completions.create.return_value = _ClosingStream(text_chunks)
        streamed2: list[str] = []
        resp2 = client.chat([{"role": "user", "content": "17*23"}], [], on_token=streamed2.append)
        assert resp2.text == "391"
        assert resp2.reasoning_excerpt == "**Calc**\n\n17 * 23 = 391."
        assert "<thought>" not in "".join(streamed2)
        assert "</thought>" not in "".join(streamed2)
        assert "391" in "".join(streamed2)

    def test_google_gemini_non_streaming_thought_block_extraction(self) -> None:
        client, mock_sdk = _make_client(
            "openai_completion",
            model="gemini-4-hydrogen",
            thinking="low",
            base_url=self._GEMINI_URL,
        )
        # 1. Text-only response with <thought>...</thought>391
        mock_sdk.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content="<thought>**Product Calculation**\n\n340 + 51 = 391.\n\n</thought>391",
                        tool_calls=None,
                        model_extra={"extra_content": {"google": {"thought": True}}},
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=4, total_tokens=113),
        )
        resp = client.chat([{"role": "user", "content": "17*23"}], [])
        assert resp.text == "391"
        assert resp.reasoning_excerpt == "**Product Calculation**\n\n340 + 51 = 391."
        assert resp.output_tokens == 63

        # 2. Tool-call response with <thought>...</thought> and empty visible text
        sig = {"google": {"thought_signature": "SIG_NS"}}
        mock_sdk.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content="<thought>**Calling ping**\n\nProceeding.\n\n</thought>",
                        tool_calls=[
                            SimpleNamespace(
                                id="call_ns",
                                function=SimpleNamespace(name="ping", arguments='{"msg":"hi"}'),
                                model_extra={"extra_content": sig},
                            )
                        ],
                        model_extra={"extra_content": {"google": {"thought": True}}},
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=87, completion_tokens=17, total_tokens=127),
        )
        resp2 = client.chat([{"role": "user", "content": "ping"}], [])
        assert resp2.text == ""
        assert resp2.reasoning_excerpt == "**Calling ping**\n\nProceeding."
        assert resp2.tool_calls[0].extra_content == sig
        assert resp2.raw_assistant_message is not None
        assert resp2.raw_assistant_message["content"] is None

    def test_stop_event_aborts_blocking_http_request_promptly(self) -> None:
        import socket

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        accepted = threading.Event()
        release = threading.Event()

        def _hang_server() -> None:
            try:
                conn, _ = srv.accept()
                accepted.set()
                release.wait(timeout=5.0)
                conn.close()
            except OSError:
                pass

        server_thread = threading.Thread(target=_hang_server, daemon=True)
        server_thread.start()

        cfg = ModelConfig(
            llm_model="gemini-4-hydrogen",
            llm_base_url=f"http://127.0.0.1:{port}/v1",
            llm_auth_token="test-key",
            llm_type="openai_completion",
            thinking="high",
        )
        client = LLMClient(cfg)
        stop_event = threading.Event()

        def _trigger_cancel() -> None:
            accepted.wait(timeout=2.0)
            time.sleep(0.15)
            stop_event.set()

        cancel_thread = threading.Thread(target=_trigger_cancel, daemon=True)
        cancel_thread.start()

        t0 = time.monotonic()
        try:
            with pytest.raises(RunCancelledError):
                client.chat(
                    [{"role": "user", "content": "hi"}],
                    [],
                    on_token=lambda _: None,
                    deadline_mono=time.monotonic() + 10.0,
                    stop_event=stop_event,
                )
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0, f"Expected prompt cancellation, took {elapsed:.2f}s"
        finally:
            release.set()
            srv.close()
            client._client.close()


class TestAnthropicMessageRelayCompatibility:
    def test_anthropic_base_url_strips_trailing_v1(self) -> None:
        from puregamebench.core.llm_client import _anthropic_base_url

        assert _anthropic_base_url("https://www.sudocode.us") == "https://www.sudocode.us"
        assert _anthropic_base_url("https://www.sudocode.us/") == "https://www.sudocode.us"
        assert _anthropic_base_url("https://www.sudocode.us/v1") == "https://www.sudocode.us"
        assert _anthropic_base_url("https://www.sudocode.us/v1/") == "https://www.sudocode.us"
        assert _anthropic_base_url("https://openrouter.ai/api") == "https://openrouter.ai/api"
        assert _anthropic_base_url("https://openrouter.ai/api/v1/") == "https://openrouter.ai/api"
        assert _anthropic_base_url("https://proxy.example/anthropic/") == "https://proxy.example/anthropic"

    def test_anthropic_unsupported_cache_control_falls_back_and_caches(self) -> None:
        client, mock_sdk = _make_client(
            "anthropic_message",
            model="claude-opus-5-5",
            thinking="max",
            base_url="https://proxy.example",
        )
        ok_stream = lambda: _ClosingStream(
            [
                SimpleNamespace(
                    type="message_start",
                    message=SimpleNamespace(
                        usage=SimpleNamespace(input_tokens=20, cache_read_input_tokens=0, cache_creation_input_tokens=0)
                    ),
                ),
                SimpleNamespace(
                    type="message_delta",
                    delta=SimpleNamespace(stop_reason="end_turn"),
                    usage=SimpleNamespace(output_tokens=5),
                ),
            ]
        )
        err = _ant_bad_request(
            "cache_control: extra inputs are not permitted",
            body={"error": {"type": "invalid_request_error", "message": "cache_control: extra inputs are not permitted"}},
        )
        mock_sdk.beta.messages.create.side_effect = [err, ok_stream(), ok_stream()]

        r1 = client.chat([{"role": "user", "content": "turn1"}], [])
        assert r1.output_tokens == 5
        assert mock_sdk.beta.messages.create.call_count == 2
        first_kw = mock_sdk.beta.messages.create.call_args_list[0].kwargs
        second_kw = mock_sdk.beta.messages.create.call_args_list[1].kwargs
        assert first_kw["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in second_kw
        assert second_kw["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert second_kw["output_config"] == {"effort": "max"}

        # Turn 2 skips cache_control directly without another 400
        r2 = client.chat([{"role": "user", "content": "turn2"}], [])
        assert r2.output_tokens == 5
        assert mock_sdk.beta.messages.create.call_count == 3
        third_kw = mock_sdk.beta.messages.create.call_args_list[2].kwargs
        assert "cache_control" not in third_kw

    def test_anthropic_unsupported_thinking_display_falls_back_and_caches(self) -> None:
        client, mock_sdk = _make_client(
            "anthropic_message",
            model="claude-opus-4-6",
            thinking="max",
            base_url="https://www.sudocode.us",
        )
        ok_stream = lambda: _ClosingStream(
            [
                SimpleNamespace(
                    type="message_start",
                    message=SimpleNamespace(
                        usage=SimpleNamespace(input_tokens=20, cache_read_input_tokens=0, cache_creation_input_tokens=0)
                    ),
                ),
                SimpleNamespace(
                    type="message_delta",
                    delta=SimpleNamespace(stop_reason="end_turn"),
                    usage=SimpleNamespace(output_tokens=7),
                ),
            ]
        )
        err = _ant_bad_request(
            "thinking.display: extra inputs are not permitted",
            body={"error": {"type": "invalid_request_error", "message": "thinking.display: extra inputs are not permitted"}},
        )
        mock_sdk.beta.messages.create.side_effect = [err, ok_stream(), ok_stream()]

        r1 = client.chat([{"role": "user", "content": "turn1"}], [])
        assert r1.output_tokens == 7
        assert mock_sdk.beta.messages.create.call_count == 2
        first_kw = mock_sdk.beta.messages.create.call_args_list[0].kwargs
        second_kw = mock_sdk.beta.messages.create.call_args_list[1].kwargs
        assert first_kw["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert second_kw["thinking"] == {"type": "adaptive"}
        assert second_kw["output_config"] == {"effort": "max"}
        assert second_kw["cache_control"] == {"type": "ephemeral"}

        # Turn 2 remembers display is unsupported and omits it up front
        r2 = client.chat([{"role": "user", "content": "turn2"}], [])
        assert r2.output_tokens == 7
        assert mock_sdk.beta.messages.create.call_count == 3
        third_kw = mock_sdk.beta.messages.create.call_args_list[2].kwargs
        assert third_kw["thinking"] == {"type": "adaptive"}

    def test_anthropic_cache_control_and_display_step_down_sequentially(self) -> None:
        client, mock_sdk = _make_client(
            "anthropic_message",
            model="claude-opus-5-5",
            thinking="max",
            base_url="https://proxy.example",
        )
        ok_stream = _ClosingStream(
            [
                SimpleNamespace(
                    type="message_start",
                    message=SimpleNamespace(
                        usage=SimpleNamespace(input_tokens=15, cache_read_input_tokens=0, cache_creation_input_tokens=0)
                    ),
                ),
                SimpleNamespace(
                    type="message_delta",
                    delta=SimpleNamespace(stop_reason="end_turn"),
                    usage=SimpleNamespace(output_tokens=4),
                ),
            ]
        )
        err_cc = _ant_bad_request(
            "unknown field cache_control",
            body={"error": {"type": "invalid_request_error", "message": "unknown field: cache_control"}},
        )
        err_disp = _ant_bad_request(
            "thinking.display is not supported",
            body={"error": {"type": "invalid_request_error", "message": "thinking.display is not supported"}},
        )
        mock_sdk.beta.messages.create.side_effect = [err_cc, err_disp, ok_stream]

        resp = client.chat([{"role": "user", "content": "hi"}], [])
        assert resp.output_tokens == 4
        assert mock_sdk.beta.messages.create.call_count == 3
        final_kw = mock_sdk.beta.messages.create.call_args_list[2].kwargs
        assert "cache_control" not in final_kw
        assert final_kw["thinking"] == {"type": "adaptive"}
        assert final_kw["output_config"] == {"effort": "max"}


def test_chat_max_tokens_clamps_higher_config_and_preserves_lower_config() -> None:
    captured: list[int | None] = []

    client_high, _ = _make_client(
        "openai_completion",
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        max_output_tokens=393216,
    )
    client_high._chat_openai_completion = lambda msgs, tools, max_tok, **kw: (  # type: ignore[method-assign]
        captured.append(max_tok)
        or ChatResponse(tool_calls=[], stop_reason="end_turn", input_tokens=1, output_tokens=1, text="ok")
    )
    client_high.chat([{"role": "user", "content": "hi"}], max_tokens=65536)

    client_low, _ = _make_client(
        "openai_completion",
        model="custom-small",
        max_output_tokens=32768,
    )
    client_low._chat_openai_completion = lambda msgs, tools, max_tok, **kw: (  # type: ignore[method-assign]
        captured.append(max_tok)
        or ChatResponse(tool_calls=[], stop_reason="end_turn", input_tokens=1, output_tokens=1, text="ok")
    )
    client_low.chat([{"role": "user", "content": "hi"}], max_tokens=65536)

    assert captured == [65536, 32768]
