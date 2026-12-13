"""Ported legacy regression tests from tests/test_common.py targeting puregamebench.core/display."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from puregamebench.core.config import (
    ModelConfig,
    _resolve_auth_token,
    filter_models,
    load_models,
    parse_model_entries,
    parse_module_mode,
    sanitize_filename,
)
from puregamebench.core.llm_client import (
    LLMClient,
    _openai_base_url,
    _parse_tool_arguments,
)
from puregamebench.display.tui import _truncate_head, _truncate_tail


def test_parse_module_mode_empty_and_valid() -> None:
    assert parse_module_mode("") == {}
    assert parse_module_mode(None) == {}
    assert parse_module_mode("mode:3:level:3x01,3x02") == {
        "mode": "3",
        "level": "3x01,3x02",
    }
    with pytest.raises(ValueError):
        parse_module_mode("odd_token")


def test_resolve_auth_token_edge_cases() -> None:
    assert _resolve_auth_token(None) == ""
    assert _resolve_auth_token("   ") == ""
    assert _resolve_auth_token("sk-literal-123") == "sk-literal-123"

    os.environ["_PGB_TEST_TOKEN"] = "secret-xyz"
    try:
        assert _resolve_auth_token("${_PGB_TEST_TOKEN}") == "secret-xyz"
        assert _resolve_auth_token("_PGB_TEST_TOKEN") == "secret-xyz"
        assert _resolve_auth_token("${_PGB_UNSET_VAR_999}") == ""
    finally:
        os.environ.pop("_PGB_TEST_TOKEN", None)


def test_load_models_empty_and_non_list_invalid(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.yaml"
    empty_path.write_text("", encoding="utf-8")
    assert load_models(empty_path) == []

    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text("key: value\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_models(bad_path)


def test_sanitize_filename_edge_cases() -> None:
    assert sanitize_filename("org/model:latest") == "org_model_latest"
    assert sanitize_filename("../../../etc/passwd") == "etc_passwd"
    assert sanitize_filename("   ") == "unnamed"


def test_filter_models_comma_separated() -> None:
    cfgs = [
        ModelConfig("a,b", "https://x", "k", "openai_completion"),
        ModelConfig("c", "https://x", "k", "openai_completion"),
    ]
    assert [m.llm_model for m in filter_models(cfgs, [])] == ["c"]
    assert [m.llm_model for m in filter_models(cfgs, ["b"])] == ["b"]
    with pytest.raises(SystemExit):
        filter_models(cfgs, ["nonexistent"])


def test_parse_model_entries_and_alias_with_llm_prov(tmp_path: Path) -> None:
    import json
    from puregamebench import cli
    import run as legacy_run

    assert parse_model_entries("deepseek-ai/DeepSeek-V4.1-Flash(deepseek-flash)") == [
        ("deepseek-ai/DeepSeek-V4.1-Flash", ("deepseek-flash",))
    ]
    assert parse_model_entries("org/m1(a1, a2), org/m2(b), plain") == [
        ("org/m1", ("a1", "a2")),
        ("org/m2", ("b",)),
        ("plain", ()),
    ]
    assert parse_model_entries("weird()") == [("weird()", ())]

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
- llm_model: deepseek-ai/DeepSeek-V4.1-Flash(deepseek-flash)
  llm_base_url: https://api.siliconflow.cn/v1/
  llm_auth_token: tok-sc
  llm_type: openai_completion
  llm_prov: " scflow "
- llm_model: deepseek-flash
  llm_base_url: https://api.deepseek.com/
  llm_auth_token: tok-ds
  llm_type: openai_completion
  llm_prov: deepseek
- llm_model: org/m1(alias1),org/m2(alias2)
  llm_base_url: https://sudo.example
  llm_auth_token: tok-sudo
  llm_type: openai_completion
  llm_prov: sudo
- llm_model: plain-model
  llm_base_url: https://plain.example
  llm_auth_token: tok-plain
  llm_type: openai_completion
  llm_prov: ""
""".lstrip(),
        encoding="utf-8",
    )
    loaded = load_models(cfg_file)
    assert [m.llm_prov for m in loaded] == ["scflow", "deepseek", "sudo", None]

    # Without --prov: first match wins, alias resolves to real API model name
    first = filter_models(loaded, ["deepseek-flash"])
    assert len(first) == 1
    assert first[0].llm_model == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert first[0].llm_prov == "scflow"
    assert first[0].llm_base_url == "https://api.siliconflow.cn/v1/"

    # Direct real name also works
    by_real = filter_models(loaded, ["deepseek-ai/DeepSeek-V4.1-Flash"])
    assert by_real[0].llm_model == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert by_real[0].llm_prov == "scflow"

    # Inline @prov matches alias and resolves to real model name
    sc = filter_models(loaded, ["deepseek-flash@scflow"])
    assert sc[0].llm_model == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert sc[0].llm_prov == "scflow"

    # Inline @deepseek skips scflow and selects official endpoint
    ds = filter_models(loaded, ["deepseek-flash@deepseek"])
    assert ds[0].llm_model == "deepseek-flash"
    assert ds[0].llm_prov == "deepseek"
    assert ds[0].llm_base_url == "https://api.deepseek.com/"

    # Real name of scflow does NOT match under @deepseek
    with pytest.raises(SystemExit, match="deepseek"):
        filter_models(loaded, ["deepseek-ai/DeepSeek-V4.1-Flash@deepseek"])

    # Invalid empty model or empty provider around '@'
    with pytest.raises(SystemExit, match="invalid model selector"):
        filter_models(loaded, ["deepseek-flash@"])
    with pytest.raises(SystemExit, match="invalid model selector"):
        filter_models(loaded, ["@deepseek"])

    # Mix multiple providers in a single --models list (with and without @prov)
    mixed = filter_models(
        loaded,
        ["deepseek-flash@deepseek", "deepseek-flash@scflow", "alias2@sudo", "plain-model"],
    )
    assert [(m.llm_model, m.llm_prov) for m in mixed] == [
        ("deepseek-flash", "deepseek"),
        ("deepseek-ai/DeepSeek-V4.1-Flash", "scflow"),
        ("org/m2", "sudo"),
        ("plain-model", None),
    ]

    # Literal model IDs containing '@' (e.g. Vertex snapshots) still match verbatim first
    vertex = [ModelConfig("claude-3-5-sonnet@20241022", "https://v", "k", "anthropic_message", llm_prov="gcp")]
    assert filter_models(vertex, ["claude-3-5-sonnet@20241022"])[0].llm_model == "claude-3-5-sonnet@20241022"
    assert filter_models(vertex, ["claude-3-5-sonnet@20241022@gcp"])[0].llm_model == "claude-3-5-sonnet@20241022"

    # Comma-separated entry with alias resolves each item to its real model name
    comma_sel = filter_models(loaded, ["alias1@sudo", "org/m2@sudo", "alias2@sudo"])
    assert [(m.llm_model, m.llm_prov) for m in comma_sel] == [
        ("org/m1", "sudo"),
        ("org/m2", "sudo"),
        ("org/m2", "sudo"),
    ]

    # Multiple YAML entries sharing the same llm_prov (with mixed aliased & plain tokens)
    shared_prov = [
        ModelConfig("org/c1(c-fast),plain-c2", "https://sudo.example", "k", "anthropic_message", llm_prov="sudo"),
        ModelConfig("org/g1(g-pro),org/g2(g-mini)", "https://sudo.example", "k", "openai_completion", llm_prov="sudo"),
    ]
    picked = filter_models(shared_prov, ["c-fast@sudo", "plain-c2@sudo", "g-mini@sudo"])
    assert [(m.llm_model, m.llm_type) for m in picked] == [
        ("org/c1", "anthropic_message"),
        ("plain-c2", "anthropic_message"),
        ("org/g2", "openai_completion"),
    ]

    # requested=[] (--models all) strips alias to real name and skips multi-model entries
    all_default = filter_models(loaded, [])
    assert [(m.llm_model, m.llm_prov) for m in all_default] == [
        ("deepseek-ai/DeepSeek-V4.1-Flash", "scflow"),
        ("deepseek-flash", "deepseek"),
        ("plain-model", None),
    ]

    # Invalid llm_prov type raises ValueError
    bad_prov = tmp_path / "bad_prov.yaml"
    bad_prov.write_text(
        "- llm_model: m\n  llm_base_url: https://x\n  llm_type: openai_completion\n  llm_prov: 123\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="llm_prov"):
        load_models(bad_prov)

    # CLI removed --prov; inline model@prov works with --resume and legacy run.py
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--models", "deepseek-flash", "--prov", "deepseek"])

    saved_json = json.dumps(
        [{"model": "deepseek-flash", "thinking": "low", "llm_type": "openai_completion"}]
    )
    resumed_ds = cli._resolve_resume_models(loaded, saved_json, ["deepseek-flash@deepseek"], None)
    assert resumed_ds[0].llm_prov == "deepseek"
    assert resumed_ds[0].llm_model == "deepseek-flash"
    assert resumed_ds[0].thinking == "low"

    resumed_sc = cli._resolve_resume_models(loaded, saved_json, ["deepseek-flash@scflow"], None)
    assert resumed_sc[0].llm_prov == "scflow"
    assert resumed_sc[0].llm_model == "deepseek-ai/DeepSeek-V4.1-Flash"

    pgb_argv, help_text = legacy_run.translate_legacy_args(
        ["--module", "cube", "--models", "deepseek-flash@deepseek"]
    )
    assert help_text is None
    assert pgb_argv[pgb_argv.index("--models") + 1] == "deepseek-flash@deepseek"


def test_llm_price_parsing_binding_and_final_report_costs(tmp_path: Path) -> None:
    import json
    from puregamebench import cli
    from puregamebench.core.config import (
        build_model_price_map,
        compute_token_cost_usd,
        parse_price_entries,
    )
    from puregamebench.core.orchestrator import BatchSummary, ModelBatchStats, compute_ranking
    from puregamebench.display.tui import fmt_cost_usd, render_podium_ascii

    assert parse_price_entries(None) == []
    assert parse_price_entries("0.15/0.60") == [(0.15, 0.6)]
    assert parse_price_entries("4/20, 8/20, 2/10", model_count=3) == [
        (4.0, 20.0),
        (8.0, 20.0),
        (2.0, 10.0),
    ]
    assert parse_price_entries("1.5/7.5", model_count=3) == [(1.5, 7.5)]

    with pytest.raises(ValueError, match="price pair"):
        parse_price_entries("4/20,8/20", model_count=3)
    with pytest.raises(ValueError, match="non-negative"):
        parse_price_entries("-1/2")
    with pytest.raises(ValueError, match="numeric"):
        parse_price_entries("abc/2")
    with pytest.raises(ValueError, match="expected"):
        parse_price_entries("123")

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
- llm_model: deepseek-ai/DeepSeek-V4.1-Flash(deepseek-flash)
  llm_base_url: https://api.siliconflow.cn/v1/
  llm_auth_token: tok-sc
  llm_type: openai_completion
  llm_prov: scflow
  llm_price: 0.15/0.60
- llm_model: claude-opus-5-5,claude-fable-5-2,claude-sonnet-5-5
  llm_base_url: https://sudocode.run
  llm_auth_token: tok-cl
  llm_type: anthropic_message
  llm_prov: sudo
  llm_price: 4/20,8/20,2/10
- llm_model: gemini-4-neon,gemini-4-hydrogen,gemini-4-carbon
  llm_base_url: https://generativelanguage.googleapis.com/v1beta/openai/
  llm_auth_token: tok-gm
  llm_type: openai_completion
  llm_prov: google
  llm_price: 3/15,1.5/7.5,4/20
- llm_model: unpriced-model
  llm_base_url: https://x
  llm_auth_token: tok-u
  llm_type: openai_completion
""".lstrip(),
        encoding="utf-8",
    )
    loaded = load_models(cfg_file)
    assert (loaded[0].input_price_per_1m, loaded[0].output_price_per_1m) == (0.15, 0.6)
    assert loaded[1].input_price_per_1m is None  # multi-model until selected

    sel = filter_models(loaded, ["deepseek-flash", "claude-fable-5-2", "gemini-4-hydrogen", "unpriced-model"])
    assert [(m.llm_model, m.input_price_per_1m, m.output_price_per_1m, m.llm_price) for m in sel] == [
        ("deepseek-ai/DeepSeek-V4.1-Flash", 0.15, 0.6, "0.15/0.6"),
        ("claude-fable-5-2", 8.0, 20.0, "8/20"),
        ("gemini-4-hydrogen", 1.5, 7.5, "1.5/7.5"),
        ("unpriced-model", None, None, None),
    ]

    pmap = build_model_price_map(loaded)
    assert pmap["deepseek-flash"] == (0.15, 0.6)
    assert pmap["deepseek-ai/DeepSeek-V4.1-Flash"] == (0.15, 0.6)
    assert pmap["gemini-4-hydrogen"] == (1.5, 7.5)
    assert "unpriced-model" not in pmap

    # Cost arithmetic: 288,648 * 1.5 / 1e6 + 505,213 * 7.5 / 1e6 = 0.432972 + 3.7890975 = 4.2220695 -> 4.22207
    in_c, out_c, tot_c = compute_token_cost_usd(288_648, 505_213, 1.5, 7.5)
    assert in_c == pytest.approx(0.432972)
    assert out_c == pytest.approx(3.789098)
    assert tot_c == pytest.approx(4.22207)
    assert compute_token_cost_usd(100, 200, None, 1.0) == (None, None, None)

    stats = [
        ModelBatchStats(
            model="deepseek-flash",
            thinking="max",
            llm_type="openai_completion",
            passed_count=9,
            completed_count=9,
            total_count=9,
            weighted_score=21.75,
            max_weighted_score=22.5,
            total_input_tokens=100_000,
            total_output_tokens=200_000,
            input_price_per_1m=0.15,
            output_price_per_1m=0.60,
            input_cost_usd=0.015,
            output_cost_usd=0.12,
            total_cost_usd=0.135,
        ),
        ModelBatchStats(
            model="unpriced-model",
            thinking="max",
            llm_type="openai_completion",
            passed_count=1,
            completed_count=1,
            total_count=9,
            weighted_score=1.0,
            max_weighted_score=22.5,
            total_input_tokens=10_000,
            total_output_tokens=10_000,
        ),
    ]
    ranking = compute_ranking(stats)
    assert ranking[0].input_cost_usd == pytest.approx(0.015)
    assert ranking[0].output_cost_usd == pytest.approx(0.12)
    assert ranking[0].total_cost_usd == pytest.approx(0.135)
    assert ranking[1].total_cost_usd is None

    podium = render_podium_ascii(ranking)
    assert "Cost" in podium
    assert "$0.1350" in podium
    assert "Total Estimated Cost: $0.1350 USD (priced 1/2 models)" in podium
    assert fmt_cost_usd(None) == "-"
    assert fmt_cost_usd(0.0) == "$0.00"
    assert fmt_cost_usd(4.22207) == "$4.22"

    # Without any prices, podium omits Cost column for backward compatibility
    podium_no_cost = render_podium_ascii([ranking[1]])
    assert "Cost" not in podium_no_cost

    # --export-json payload carries total_cost_usd + per-model breakdown
    summary_path = tmp_path / "summary.json"
    cli._write_summary_json(
        summary_path,
        BatchSummary(
            batch_id="b1",
            status="complete",
            interrupted=False,
            suite_type="official",
            suite_id="v1.1",
            games=["kakuro"],
            models=stats,
            ranking=ranking,
        ),
    )
    written = json.loads(summary_path.read_text(encoding="utf-8"))
    assert written["total_cost_usd"] == pytest.approx(0.135)
    assert written["ranking"][0]["total_cost_usd"] == pytest.approx(0.135)
    assert written["models"][0]["input_cost_usd"] == pytest.approx(0.015)
    assert written["models"][0]["output_cost_usd"] == pytest.approx(0.12)
    assert written["models"][1]["total_cost_usd"] is None


def test_openai_base_url_and_parse_tool_arguments() -> None:
    assert _openai_base_url("https://api.deepseek.com/") == "https://api.deepseek.com/v1"
    assert _openai_base_url("https://api.openai.com") == "https://api.openai.com/v1"
    assert _openai_base_url("https://api.openai.com/v1/") == "https://api.openai.com/v1"
    assert (
        _openai_base_url("https://open.bigmodel.cn/api/paas/v4/")
        == "https://open.bigmodel.cn/api/paas/v4"
    )
    assert (
        _openai_base_url("https://generativelanguage.googleapis.com/v1beta/openai")
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    assert _parse_tool_arguments('{"moves": "R U"}') == {"moves": "R U"}
    assert _parse_tool_arguments("{broken") == {}
    assert _parse_tool_arguments(None) == {}


def test_stream_openai_completion_requests_usage_and_parses_tool_calls() -> None:
    client = object.__new__(LLMClient)
    client.config = ModelConfig(
        "gpt-4o", "https://api.openai.com/v1", "k", "openai_completion"
    )
    mock_sdk = MagicMock()
    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="thinking ",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="tc_1",
                                function=SimpleNamespace(name="move", arguments='{"moves":'),
                            )
                        ],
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
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(name=None, arguments='"RR"}'),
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
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30),
        ),
    ]
    mock_sdk.chat.completions.create.return_value = iter(chunks)
    client._client = mock_sdk

    seen_tokens: list[str] = []
    seen_counts: list[tuple[int, int]] = []
    resp = client._chat_openai_completion(
        [{"role": "user", "content": "hi"}],
        [{"name": "move", "parameters": {"type": "object"}}],
        max_tokens=100,
        on_token=seen_tokens.append,
        on_token_counts=lambda i, o: seen_counts.append((i, o)),
    )
    call_kwargs = mock_sdk.chat.completions.create.call_args.kwargs
    assert call_kwargs.get("stream_options") == {"include_usage": True}
    assert resp.input_tokens == 120
    assert resp.output_tokens == 30
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].input == {"moves": "RR"}
    assert seen_counts == [(120, 30)]


def test_stream_openai_response_standard_event_name_and_item_id() -> None:
    client = object.__new__(LLMClient)
    client.config = ModelConfig("o3", "https://api.openai.com/v1", "k", "openai_response")
    mock_sdk = MagicMock()
    events = [
        SimpleNamespace(
            type="response.output_item.added",
            item=SimpleNamespace(
                type="function_call",
                id="fc_item_1",
                call_id="call_abc",
                name="apply_moves",
                arguments="",
            ),
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            item_id="fc_item_1",
            delta='{"moves": "R U"}',
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(
                status="completed",
                usage=SimpleNamespace(input_tokens=50, output_tokens=12),
            ),
        ),
    ]
    mock_sdk.responses.create.return_value = iter(events)
    client._client = mock_sdk

    resp = client._chat_openai_response(
        [{"role": "user", "content": "solve"}],
        [{"name": "apply_moves", "parameters": {"type": "object"}}],
        max_tokens=100,
        on_token=lambda _: None,
    )
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_abc"
    assert resp.tool_calls[0].name == "apply_moves"
    assert resp.tool_calls[0].input == {"moves": "R U"}
    assert resp.input_tokens == 50
    assert resp.output_tokens == 12


def test_non_streaming_openai_handles_none_usage_and_bad_json() -> None:
    client = object.__new__(LLMClient)
    client.config = ModelConfig(
        "gpt-4o", "https://api.openai.com/v1", "k", "openai_completion"
    )
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="1",
                            function=SimpleNamespace(name="move", arguments="{bad"),
                        )
                    ],
                ),
            )
        ],
        usage=None,
    )
    client._client = mock_sdk
    resp = client._chat_openai_completion(
        [{"role": "user", "content": "hi"}],
        [{"name": "move", "parameters": {"type": "object"}}],
        max_tokens=100,
    )
    assert resp.input_tokens == 0
    assert resp.output_tokens == 0
    assert resp.tool_calls[0].input == {}


def test_anthropic_multiple_system_messages_concatenated() -> None:
    client = object.__new__(LLMClient)
    client.config = ModelConfig(
        "claude-sonnet", "https://api.anthropic.com", "k", "anthropic_message"
    )
    assert client.config.thinking == "max"
    mock_sdk = MagicMock()
    mock_sdk.beta.messages.create.return_value = iter([])
    client._client = mock_sdk

    client._chat_anthropic(
        [
            {"role": "system", "content": "sys-1"},
            {"role": "system", "content": "sys-2"},
            {"role": "user", "content": "hi"},
        ],
        [],
        max_tokens=100,
    )
    sent_kwargs = mock_sdk.beta.messages.create.call_args.kwargs
    assert sent_kwargs["system"] == "sys-1\n\nsys-2"
    assert sent_kwargs["output_config"] == {"effort": "max"}


def test_tui_truncation_shows_ellipsis() -> None:
    head = _truncate_head("A" * 500, 120)
    tail = _truncate_tail("A" * 500, 120)
    assert len(head) == 120 and head.endswith("…")
    assert len(tail) == 120 and tail.startswith("…")
