"""Minimal system prompts and neutral task prompt assembly for CLI backends."""
from __future__ import annotations

from typing import Literal

from puregamebench.core.protocol import GameInstance

CLAUDE_SYSTEM_PROMPT: str = (
    "Solve the given puzzle using the provided game tools.\n"
    "Follow the game rules and submit a valid solution.\n"
)

CODEX_SYSTEM_PROMPT: str = (
    "Solve the given puzzle using the provided game tools.\n"
    "Follow the game rules and submit a valid solution.\n"
    "Do not use web search, file search, shell commands, solver scripts/loops, or any non-game tools. "
    "Use only direct calls to the provided game tools.\n"
)


def system_prompt_for_backend(backend: Literal["claude", "codex"]) -> str:
    """Return the exact ``benchmark.md`` system prompt for the given CLI backend."""
    norm = (backend or "").strip().lower()
    if norm == "claude":
        return CLAUDE_SYSTEM_PROMPT
    if norm == "codex":
        return CODEX_SYSTEM_PROMPT
    raise ValueError(
        f"Unsupported backend {backend!r}; expected 'claude' or 'codex'."
    )


def build_task_prompt(instance: GameInstance, server_name: str = "game") -> str:
    """Assemble the neutral per-level task prompt passed to the CLI over stdin."""
    rules_part = instance.system_prompt()
    initial_part = instance.initial_message()
    tool_names = [
        str(tool["name"])
        for tool in instance.tools()
        if isinstance(tool, dict) and tool.get("name")
    ]
    prefix = f"mcp__{server_name}__"
    if tool_names:
        tools_list = ", ".join(tool_names)
        line1 = (
            f"Tool protocol: Call the provided MCP server `{server_name}` tools "
            f"({tools_list}); your client may expose them with the `{prefix}` "
            f"prefix (for example `{prefix}{tool_names[0]}`)."
        )
    else:
        line1 = (
            f"Tool protocol: Use only the tools provided by the `{server_name}` "
            "MCP server."
        )
    footer = (
        f"{line1}\n"
        "Use only these provided puzzle tools and do not invoke any non-game tools.\n"
        "Once a tool response contains `[GAME_TERMINAL: ...]`, stop calling tools "
        "immediately and reply with a brief final message."
    )
    return f"{rules_part}\n\n{initial_part}\n\n{footer}\n"
