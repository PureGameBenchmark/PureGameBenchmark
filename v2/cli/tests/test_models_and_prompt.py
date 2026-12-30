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
from puregamebench.core.protocol import game_prompt_code
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import load_suite
from puregamebench.v2.adapters import V2GameAdapter
import re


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
    claude_sys = system_prompt_for_backend("claude")
    codex_sys = system_prompt_for_backend("codex")
    assert CLAUDE_SYSTEM_PROMPT == claude_sys
    assert CODEX_SYSTEM_PROMPT == codex_sys
    assert "non-game tools" in codex_sys.lower()
    assert "rules" not in claude_sys.lower()
    assert "rules" not in codex_sys.lower()
    assert "goal" not in claude_sys.lower()
    assert "goal" not in codex_sys.lower()

    with pytest.raises(ValueError):
        system_prompt_for_backend("agy")  # type: ignore[arg-type]

    forbidden_name_re = re.compile(
        r"(?:"
        r"bridge[\s_-]*lab|poly[\s_-]*bridge|puregamebench|"
        r"rubik|singmaster|\bcube\b|sokoban|free[\s_-]*cell|klotski|hua[\s_-]*rong|"
        r"minesweeper|sudoku|tangram|black[\s_-]*box|hashiwokakero|\bhashi\b|"
        r"dominosa|mastermind|slitherlink|\bloopy\b|lights[\s_-]*out|nonogram|picross|"
        r"peg[\s_-]*solitaire|kakuro|yin[\s_-]*yang|yinyang|\bmarble\b|cuboro|"
        r"atomix|molecules?|rush[\s_-]*hour|baba[\s_-]*is[\s_-]*you|\bbaba\b"
        r")",
        re.IGNORECASE,
    )
    scoped_forbidden_res = {
        "atomix": re.compile(r"(?:\batoms?\b|chemical|water|ethanol)", re.IGNORECASE),
        "rush_hour": re.compile(r"(?:\btraffic\b|\bparking\b|red\s*car|\bcars?\b|\btrucks?\b)", re.IGNORECASE),
        "minesweeper": re.compile(r"\bmines?\b", re.IGNORECASE),
        "pegs": re.compile(r"\bpegs?\b", re.IGNORECASE),
        "dominosa": re.compile(r"\bdomino(?:es)?\b", re.IGNORECASE),
        "freecell": re.compile(r"\bfoundations?\b", re.IGNORECASE),
        "bridge_lab": re.compile(r"(?:\bbridge\b|\bdrawbridge\b|\brules\b)", re.IGNORECASE),
        "guess": re.compile(r"(?:\bguess(?:es)?\b|\bblack\b|\bwhite\b)", re.IGNORECASE),
        "yinyang": re.compile(r"(?:2x2|\bcomponents?\b)", re.IGNORECASE),
        "marble_run": re.compile(r"(?:\bsphere\b|\bgoal\b|\breason=|\bhit\):|\bpending\])", re.IGNORECASE),
        "tangram": re.compile(r"(?:large\s+triangle|flippable|\[overlap|\[oob|'\.'=target|'\*'=overlap)", re.IGNORECASE),
        "blackbox": re.compile(r"(?:\blaser\b|\brays?\b|\bcached\b|\bdetour\b)", re.IGNORECASE),
        "bridges": re.compile(r"\bbridges?\b", re.IGNORECASE),
        "pattern": re.compile(r"(?:^\s*sat:|\|\s*\*)", re.IGNORECASE | re.MULTILINE),
    }

    reg = GameRegistry().discover_builtins()
    suite = load_suite("official", resolve_paths())
    checked = 0
    for game_id, puzzles in sorted(suite.puzzles_by_game.items()):
        plugin = reg.get(game_id)
        for level_idx, puzzle in enumerate(puzzles, start=1):
            checked += 1
            inst = plugin.create_instance(puzzle)
            adapter = V2GameAdapter(plugin, puzzle)
            prompt = build_task_prompt(
                adapter,
                server_name="game",
                max_steps=300,
                level_index=level_idx,
                levels_total=len(puzzles),
            )
            assert game_prompt_code(game_id) in prompt
            assert "300" in prompt
            assert "[GAME_TERMINAL:" in prompt
            assert "mcp__game__" in prompt
            assert adapter.render_neutral_state() in prompt
            assert inst.system_prompt() not in prompt
            assert inst.initial_message() not in prompt
            assert puzzle.id.lower() not in prompt.lower()
            assert forbidden_name_re.search(prompt) is None, f"{game_id}:{puzzle.id} leaked name"
            scoped = scoped_forbidden_res.get(game_id)
            if scoped is not None:
                assert scoped.search(prompt) is None, f"{game_id}:{puzzle.id} leaked scoped term"
            if game_id == "tangram":
                assert "Primitives:" in prompt
            elif game_id == "blackbox":
                assert "Submit count:" in prompt
            elif game_id == "bridge_lab":
                assert "{" in prompt
    assert checked == 66
