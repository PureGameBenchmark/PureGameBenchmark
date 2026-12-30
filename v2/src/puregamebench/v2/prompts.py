"""Stateless two-message reflection prompt builder for WitnessBench v2."""
from __future__ import annotations

from collections.abc import Sequence
import json
from typing import Any

from puregamebench.core.protocol import game_prompt_code
from puregamebench.v2.history import ActionUsageSummary, ObservationWindow, TrialMemory
from puregamebench.v2.knowledge import RuleStore
from puregamebench.v2.protocol import (
    V2_MAX_NEW_RULES_PER_CALL,
    V2_MAX_RULES,
    V2_PLAN_CAP,
)

TRUNCATED_NOTICE = (
    "Previous reply hit max_tokens and was truncated. No rule edits or plan actions "
    "were applied, and no board steps were consumed. Keep <meta> and <plan> concise."
)


def _build_system_prompt(action_schemas: Sequence[dict[str, Any]]) -> str:
    schema_json = json.dumps(list(action_schemas), ensure_ascii=False, indent=2)
    return (
        "You are an experimental agent discovering the hidden mechanics of an unknown "
        "interactive environment purely from observation and action feedback.\n\n"
        "Core priors:\n"
        "- P1 Objectness: identify distinct symbols, entities, and structures.\n"
        "- P2 Agentness: test which elements respond to each action.\n"
        "- P3 Numbers: track counters, numeric readouts, and coordinates.\n"
        "- P4 Geometry: attend to adjacency, boundaries, symmetry, and alignment.\n"
        "Loop: Observe -> Hypothesize -> Predict -> Act -> Verify.\n\n"
        "Hard constraints:\n"
        f"- Rule book capacity: at most {V2_MAX_RULES} rules; at most "
        f"{V2_MAX_NEW_RULES_PER_CALL} <add> edits apply per reflection.\n"
        f"- Plan length: at most {V2_PLAN_CAP} atomic steps execute per <plan>.\n"
        "- Keep each rule to one concise, testable sentence. Avoid repeating identical "
        "no-change actions.\n"
        "- Meta-action `reset` returns the current level board to its initial state "
        "without refunding level steps or clearing your rule book.\n\n"
        "Available action syntax (JSON array items inside <plan>):\n"
        f"{schema_json}"
    )


def build_reflection_messages(
    *,
    game_id: str,
    level_index: int,
    levels_total: int,
    level_steps: int,
    max_steps: int,
    used_reflections: int,
    max_reflections: int,
    action_schemas: Sequence[dict[str, Any]],
    state_text: str,
    observation_window: ObservationWindow,
    action_usage: ActionUsageSummary,
    trial_memory: TrialMemory,
    rule_store: RuleStore,
    notices: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Build the stateless ``[system_msg, user_msg]`` pair for one reflection call."""
    code = game_prompt_code(game_id)
    notice_text = "\n".join(f"- {n}" for n in notices) if notices else "(none)"
    user_content = (
        f"## Episode Progress\n"
        f"Game: {code} | Level {level_index}/{levels_total} | "
        f"Level Steps: {level_steps}/{max_steps} | "
        f"Episode Reflections: {used_reflections}/{max_reflections}\n\n"
        f"## Current State\n"
        f"{state_text}\n\n"
        f"## Action Usage Summary\n"
        f"{action_usage.format_for_prompt()}\n\n"
        f"## Recent Observations (last 20 atomic steps)\n"
        f"{observation_window.format_for_prompt()}\n\n"
        f"## Current Rule Book ({len(rule_store.rules)}/{rule_store.max_rules} rules)\n"
        f"{rule_store.format_for_prompt()}\n\n"
        f"## Harness Notices\n"
        f"{notice_text}\n\n"
        f"## Recent Rejected Attempts / Resets\n"
        f"{trial_memory.format_for_prompt()}\n\n"
        "## Output Format\n"
        "Reply with:\n"
        "<meta>Brief analysis, prediction, and test goal</meta>\n"
        "Optional rule edits: <delete>id</delete>, <add>one concise rule</add>, or <keep/>\n"
        '<plan>[{"action": "<name>", "args": {...}}, ...]</plan>'
    )
    return [
        {"role": "system", "content": _build_system_prompt(action_schemas)},
        {"role": "user", "content": user_content},
    ]
