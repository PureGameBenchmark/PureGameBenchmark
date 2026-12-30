from __future__ import annotations

import pytest

from puregamebench_cli.models import (
    AGENT_CLAUDE,
    AGENT_CODEX,
    AGENT_PGB,
    LLM_TYPE_CLAUDE_CODE,
    LLM_TYPE_CODEX,
    VALID_EFFORTS,
    CliTarget,
    agent_label_for_llm_type,
    map_effort_for_backend,
    normalize_tool_name,
    parse_target_spec,
)
from puregamebench_cli.prompt import (
    CLAUDE_SYSTEM_PROMPT,
    CODEX_SYSTEM_PROMPT,
    build_task_prompt,
    system_prompt_for_backend,
)
from puregamebench.core.paths import resolve_paths
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import load_suite


def test_effort_mapping_and_agent_labels() -> None:
    assert LLM_TYPE_CLAUDE_CODE == "claude_code_cli"
    assert LLM_TYPE_CODEX == "codex_cli"
    assert (AGENT_PGB, AGENT_CLAUDE, AGENT_CODEX) == ("PGB", "Claude", "Codex")
    assert VALID_EFFORTS == (
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )

    assert agent_label_for_llm_type(LLM_TYPE_CLAUDE_CODE) == AGENT_CLAUDE
    assert agent_label_for_llm_type(" CLAUDE_CODE_CLI ") == AGENT_CLAUDE
    assert agent_label_for_llm_type(LLM_TYPE_CODEX) == AGENT_CODEX
    assert agent_label_for_llm_type("codex_cli") == AGENT_CODEX
    assert agent_label_for_llm_type("openai_completion") == AGENT_PGB
    assert agent_label_for_llm_type("anthropic_message") == AGENT_PGB
    assert agent_label_for_llm_type("openai_response") == AGENT_PGB
    assert agent_label_for_llm_type("") == AGENT_PGB
    assert agent_label_for_llm_type(None) == AGENT_PGB

    assert map_effort_for_backend("codex", "max") == "xhigh"
    assert map_effort_for_backend("codex", "xhigh") == "xhigh"
    assert map_effort_for_backend("codex", "high") == "high"
    assert map_effort_for_backend("codex", "medium") == "medium"
    assert map_effort_for_backend("codex", "low") == "low"
    assert map_effort_for_backend("codex", "minimal") == "minimal"
    assert map_effort_for_backend("codex", "none") == "none"

    assert map_effort_for_backend("claude", "max") == "max"
    assert map_effort_for_backend("claude", "xhigh") == "xhigh"
    assert map_effort_for_backend("claude", "high") == "high"
    assert map_effort_for_backend("claude", "medium") == "medium"
    assert map_effort_for_backend("claude", "low") == "low"
    assert map_effort_for_backend("claude", "minimal") == "low"
    assert map_effort_for_backend("claude", "none") is None

    with pytest.raises(ValueError):
        map_effort_for_backend("codex", "ultra")
    with pytest.raises(ValueError):
        map_effort_for_backend("claude", "ultra")
    with pytest.raises(ValueError):
        map_effort_for_backend("agy", "max")  # type: ignore[arg-type]


def test_parse_target_spec_edge_cases() -> None:
    t1 = parse_target_spec("cc:claude-opus-5-5", default_effort="max")
    assert isinstance(t1, CliTarget)
    assert (
        t1.backend,
        t1.model,
        t1.effort,
        t1.applied_effort,
        t1.llm_type,
        t1.agent,
    ) == (
        "claude",
        "claude-opus-5-5",
        "max",
        "max",
        LLM_TYPE_CLAUDE_CODE,
        "Claude",
    )

    t2 = parse_target_spec("cx:openai:gpt-6.2-sol@max")
    assert (
        t2.backend,
        t2.model,
        t2.effort,
        t2.applied_effort,
        t2.llm_type,
        t2.agent,
    ) == (
        "codex",
        "openai:gpt-6.2-sol",
        "max",
        "xhigh",
        LLM_TYPE_CODEX,
        "Codex",
    )

    t3 = parse_target_spec("claude:my@model@high")
    assert (t3.model, t3.effort, t3.applied_effort) == ("my@model", "high", "high")

    t4 = parse_target_spec("claude:my@model", default_effort="none")
    assert (t4.model, t4.effort, t4.applied_effort) == ("my@model", "none", None)

    t5 = parse_target_spec("codex:gpt-5.4@minimal")
    assert (t5.backend, t5.model, t5.effort, t5.applied_effort) == (
        "codex",
        "gpt-5.4",
        "minimal",
        "minimal",
    )

    t6 = parse_target_spec("claude:claude-sonnet@minimal")
    assert (t6.effort, t6.applied_effort) == ("minimal", "low")

    with pytest.raises(ValueError):
        parse_target_spec("agy:gemini-4")
    with pytest.raises(ValueError):
        parse_target_spec("claude:")
    with pytest.raises(ValueError):
        parse_target_spec("claude:@max")
    with pytest.raises(ValueError):
        parse_target_spec("claude-opus-5-5")
    with pytest.raises(ValueError):
        parse_target_spec("claude:opus", default_effort="ultra")


def test_normalize_tool_name_whitelist() -> None:
    allowed = {"move", "submit"}
    assert normalize_tool_name("mcp__game__move", allowed_tools=allowed) == (
        True,
        "move",
    )
    assert normalize_tool_name("game.submit", allowed_tools=allowed) == (
        True,
        "submit",
    )
    assert normalize_tool_name("game:move", allowed_tools=allowed) == (True, "move")
    assert normalize_tool_name("mcp__other__move", allowed_tools=allowed) == (
        False,
        "mcp__other__move",
    )
    assert normalize_tool_name("mcp__game__unknown", allowed_tools=allowed) == (
        False,
        "mcp__game__unknown",
    )
    assert normalize_tool_name("mcp__game__", allowed_tools=allowed) == (
        False,
        "mcp__game__",
    )
    assert normalize_tool_name("Bash", allowed_tools=allowed) == (False, "Bash")
    assert normalize_tool_name("web_search", allowed_tools=allowed) == (
        False,
        "web_search",
    )
    assert normalize_tool_name("move", allowed_tools=allowed) == (False, "move")
    assert normalize_tool_name(
        "move", allowed_tools=allowed, allow_unprefixed=True
    ) == (True, "move")
    assert normalize_tool_name(
        "Bash", allowed_tools=allowed, allow_unprefixed=True
    ) == (False, "Bash")
    assert normalize_tool_name(
        "mcp__other__move", allowed_tools=None, allow_unprefixed=True
    ) == (False, "mcp__other__move")
    assert normalize_tool_name(
        "mcp__custom__submit", server_name="custom", allowed_tools=allowed
    ) == (True, "submit")
    assert normalize_tool_name("", allowed_tools=allowed) == (False, "")


def test_system_and_task_prompts_neutral() -> None:
    expected_claude = (
        "Solve the given puzzle using the provided game tools.\n"
        "Follow the game rules and submit a valid solution.\n"
    )
    expected_codex = (
        "Solve the given puzzle using the provided game tools.\n"
        "Follow the game rules and submit a valid solution.\n"
        "Do not use web search, file search, shell commands, solver scripts/loops, or any non-game tools. "
        "Use only direct calls to the provided game tools.\n"
    )
    assert CLAUDE_SYSTEM_PROMPT == expected_claude
    assert CODEX_SYSTEM_PROMPT == expected_codex
    assert system_prompt_for_backend("claude") == expected_claude
    assert system_prompt_for_backend("codex") == expected_codex

    with pytest.raises(ValueError):
        system_prompt_for_backend("agy")  # type: ignore[arg-type]

    reg = GameRegistry().discover_builtins()
    suite = load_suite("official", resolve_paths())
    puzzle = suite.puzzles_by_game["sokoban"][0]
    inst = reg.get("sokoban").create_instance(puzzle)
    prompt = build_task_prompt(inst)
    assert inst.system_prompt() in prompt
    assert inst.initial_message() in prompt
    assert "[GAME_TERMINAL:" in prompt
    assert "mcp__game__" in prompt
    assert "move" in prompt
    assert "sokoban" not in prompt.lower()

    # Check neutrality across games whose real names are distinct from tool names.
    forbidden_names = {
        "sokoban": "sokoban",
        "minesweeper": "minesweeper",
        "sudoku": "sudoku",
        "freecell": "freecell",
        "klotski": "klotski",
        "blackbox": "blackbox",
        "dominosa": "dominosa",
        "kakuro": "kakuro",
        "yinyang": "yinyang",
        "tangram": "tangram",
    }
    for game_id, forbidden in forbidden_names.items():
        g_inst = reg.get(game_id).create_instance(suite.puzzles_by_game[game_id][0])
        g_prompt = build_task_prompt(g_inst)
        assert g_inst.system_prompt() in g_prompt
        assert g_inst.initial_message() in g_prompt
        assert "[GAME_TERMINAL:" in g_prompt
        assert forbidden not in g_prompt.lower()
