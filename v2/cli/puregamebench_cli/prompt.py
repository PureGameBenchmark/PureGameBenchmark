"""Minimal system prompts and anonymous protocol-only task prompts for CLI backends."""
from __future__ import annotations

from typing import Literal

from puregamebench.core.protocol import game_prompt_code
from puregamebench.v2.adapters import V2GameAdapter
from puregamebench.v2.protocol import V2_LEVELS_PER_GAME, V2_MAX_STEPS_PER_LEVEL

CLAUDE_SYSTEM_PROMPT: str = (
    "Discover the hidden mechanics of an unknown interactive environment using only the provided MCP tools.\n"
    "Observe feedback carefully, form testable hypotheses, and reach a valid completion.\n"
)

CODEX_SYSTEM_PROMPT: str = (
    "Discover the hidden mechanics of an unknown interactive environment using only the provided MCP tools.\n"
    "Observe feedback carefully, form testable hypotheses, and reach a valid completion.\n"
    "Do not use web search, file search, shell commands, solver scripts/loops, or any non-game tools. "
    "Use only direct calls to the provided game tools.\n"
)


def system_prompt_for_backend(backend: Literal["claude", "codex"]) -> str:
    """Return the minimal system prompt for the given CLI backend."""
    norm = (backend or "").strip().lower()
    if norm == "claude":
        return CLAUDE_SYSTEM_PROMPT
    if norm == "codex":
        return CODEX_SYSTEM_PROMPT
    raise ValueError(
        f"Unsupported backend {backend!r}; expected 'claude' or 'codex'."
    )


def build_task_prompt(
    adapter: V2GameAdapter,
    server_name: str = "game",
    *,
    max_steps: int = V2_MAX_STEPS_PER_LEVEL,
    level_index: int = 1,
    levels_total: int = V2_LEVELS_PER_GAME,
) -> str:
    """Assemble the anonymous per-level WitnessBench task prompt passed over stdin.

    Only protocol metadata, hypothesis-testing guidance, atomic step budget,
    MCP call instructions, and ``V2GameAdapter.render_neutral_state()`` are included.
    """
    code = game_prompt_code(adapter.game_id)
    schemas = adapter.action_schemas()
    tool_names = [
        str(tool["name"])
        for tool in schemas
        if isinstance(tool, dict) and tool.get("name")
    ]
    prefix = f"mcp__{server_name}__"
    if tool_names:
        tools_list = ", ".join(tool_names)
        tool_line = (
            f"Tool protocol: Call the provided MCP server `{server_name}` tools "
            f"({tools_list}); your client may expose them with the `{prefix}` "
            f"prefix (for example `{prefix}{tool_names[0]}`)."
        )
    else:
        tool_line = (
            f"Tool protocol: Use only the tools provided by the `{server_name}` "
            "MCP server."
        )

    state_text = adapter.render_neutral_state()
    return (
        f"Task: {code} | Level {level_index}/{levels_total} | "
        f"Budget: {max_steps} atomic steps\n\n"
        "You are interacting with an unknown environment purely from observation "
        "and action feedback.\n"
        "Core priors:\n"
        "- P1 Objectness: identify distinct symbols, entities, and structures.\n"
        "- P2 Agentness: test which elements respond to each action.\n"
        "- P3 Numbers: track counters, numeric readouts, and coordinates.\n"
        "- P4 Geometry: attend to adjacency, boundaries, symmetry, and alignment.\n"
        "Loop: Observe -> Hypothesize -> Predict -> Act -> Verify.\n"
        "Constraints:\n"
        f"- Each level has a budget of {max_steps} atomic steps. Batch arguments expand "
        "into atomic actions and are sliced to the remaining budget.\n"
        "- Every executed action consumes at least 1 step. `reset` returns the board "
        "to its initial state without refunding steps (even if already at initial state).\n"
        "- If a response says `STATE_RESET`, the board returned to its initial state "
        "and you can continue experimenting within your remaining step budget.\n\n"
        f"## Initial State\n{state_text}\n\n"
        f"{tool_line}\n"
        "Use only these provided MCP tools and do not invoke any non-game tools.\n"
        "Once a tool response contains `[GAME_TERMINAL: ...]`, stop calling tools "
        "immediately and reply with a brief final message.\n"
    )
