"""Core constants, target parsing, effort mapping, and tool-name normalization."""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal

LLM_TYPE_CLAUDE_CODE: str = "claude_code_cli"
LLM_TYPE_CODEX: str = "codex_cli"

AGENT_PGB: str = "PGB"
AGENT_CLAUDE: str = "Claude"
AGENT_CODEX: str = "Codex"

VALID_EFFORTS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

BackendName = Literal["claude", "codex"]

_BACKEND_ALIASES: dict[str, BackendName] = {
    "claude": "claude",
    "cc": "claude",
    "codex": "codex",
    "cx": "codex",
}


def agent_label_for_llm_type(llm_type: str | None) -> str:
    """Map persisted ``runs.llm_type`` to canonical leaderboard ``Agent`` label."""
    val = (llm_type or "").strip().lower()
    if val == LLM_TYPE_CLAUDE_CODE:
        return AGENT_CLAUDE
    if val == LLM_TYPE_CODEX:
        return AGENT_CODEX
    return AGENT_PGB


def map_effort_for_backend(
    backend: BackendName, effort: str
) -> str | None:
    """Map a logical effort level to the backend-native reasoning effort flag value."""
    norm_backend = (backend or "").strip().lower()
    if norm_backend not in ("claude", "codex"):
        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'claude' or 'codex'."
        )
    norm_effort = (effort or "").strip().lower()
    if norm_effort not in VALID_EFFORTS:
        raise ValueError(
            f"Invalid effort {effort!r}; expected one of {', '.join(VALID_EFFORTS)}."
        )

    if norm_backend == "codex":
        if norm_effort == "max":
            return "xhigh"
        return norm_effort

    # Claude Code supports: low | medium | high | xhigh | max
    if norm_effort == "none":
        return None
    if norm_effort == "minimal":
        return "low"
    return norm_effort


@dataclass(frozen=True)
class CliTarget:
    """Normalized evaluation target parsed from ``<backend>:<model>[@<effort>]``."""

    backend: BackendName
    model: str
    effort: str
    llm_type: str
    agent: str
    applied_effort: str | None


def parse_target_spec(spec: str, default_effort: str = "max") -> CliTarget:
    """Parse ``<backend>:<model>[@<effort>]`` into a validated ``CliTarget``.

    Splits backend on the first ``:`` (aliases ``claude|cc`` and ``codex|cx``).
    If ``rest`` contains ``@`` and the suffix after the last ``@`` is in
    ``VALID_EFFORTS``, splits that suffix as the target effort; otherwise keeps
    ``rest`` intact as the model name and uses ``default_effort``.
    """
    raw = (spec or "").strip()
    if ":" not in raw:
        raise ValueError(
            f"Invalid target spec {spec!r}; expected '<backend>:<model>[@<effort>]'."
        )

    norm_default = (default_effort or "").strip().lower()
    if norm_default not in VALID_EFFORTS:
        raise ValueError(
            f"Invalid default effort {default_effort!r}; "
            f"expected one of {', '.join(VALID_EFFORTS)}."
        )

    raw_backend, rest = raw.split(":", 1)
    backend = _BACKEND_ALIASES.get(raw_backend.strip().lower())
    if backend is None:
        raise ValueError(
            f"Unknown backend {raw_backend!r} in target spec {spec!r}; "
            "expected one of claude, cc, codex, cx."
        )

    rest = rest.strip()
    model = rest
    effort = norm_default
    if "@" in rest:
        candidate_model, candidate_effort = rest.rsplit("@", 1)
        norm_cand = candidate_effort.strip().lower()
        if norm_cand in VALID_EFFORTS:
            model = candidate_model.strip()
            effort = norm_cand

    if not model:
        raise ValueError(f"Empty model name in target spec {spec!r}.")

    llm_type = LLM_TYPE_CLAUDE_CODE if backend == "claude" else LLM_TYPE_CODEX
    agent = AGENT_CLAUDE if backend == "claude" else AGENT_CODEX
    applied_effort = map_effort_for_backend(backend, effort)
    return CliTarget(
        backend=backend,
        model=model,
        effort=effort,
        llm_type=llm_type,
        agent=agent,
        applied_effort=applied_effort,
    )


def normalize_tool_name(
    raw_name: str,
    server_name: str = "game",
    allowed_tools: Collection[str] | None = None,
    *,
    allow_unprefixed: bool = False,
) -> tuple[bool, str]:
    """Audit and normalize an MCP/CLI tool call name against the game whitelist.

    By default (``allow_unprefixed=False``), only names explicitly prefixed with
    ``mcp__<server_name>__``, ``<server_name>.``, or ``<server_name>:`` are
    accepted as belonging to the isolated game MCP server. When ``allowed_tools``
    is provided, the stripped tool name must also be a member of ``allowed_tools``.
    """
    name = (raw_name or "").strip()
    if not name:
        return (False, "")

    prefixes = (
        f"mcp__{server_name}__",
        f"{server_name}.",
        f"{server_name}:",
    )
    for prefix in prefixes:
        if name.startswith(prefix):
            tool = name[len(prefix) :]
            if not tool:
                return (False, name)
            if allowed_tools is not None and tool not in allowed_tools:
                return (False, name)
            return (True, tool)

    if allow_unprefixed:
        if name.startswith("mcp__") or "." in name or ":" in name:
            return (False, name)
        if allowed_tools is not None and name not in allowed_tools:
            return (False, name)
        return (True, name)

    return (False, name)
