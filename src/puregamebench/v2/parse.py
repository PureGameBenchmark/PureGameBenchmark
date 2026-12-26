"""Total, exception-free XML-tag and JSON plan parser for v2 reflection replies."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any

from puregamebench.v2.protocol import PlanAction

_META_RE = re.compile(r"<meta>(.*?)</meta>", re.IGNORECASE | re.DOTALL)
_DELETE_RE = re.compile(r"<delete>(.*?)</delete>", re.IGNORECASE | re.DOTALL)
_ADD_RE = re.compile(r"<add>(.*?)</add>", re.IGNORECASE | re.DOTALL)
_KEEP_RE = re.compile(r"<keep\s*/?>", re.IGNORECASE)
_PLAN_RE = re.compile(r"<plan>((?:(?!<plan>).)*?)</plan>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class ParsedReflection:
    """Structured result extracted from one raw LLM reflection reply."""

    meta: str = ""
    deletes: list[int] = field(default_factory=list)
    adds: list[str] = field(default_factory=list)
    keep: bool = False
    plan: list[PlanAction] = field(default_factory=list)
    has_valid_plan: bool = False
    notices: list[str] = field(default_factory=list)


def _strip_code_fence(raw: str) -> str:
    match = _FENCE_RE.match(raw)
    return match.group(1) if match else raw.strip()


def parse_reflection_reply(raw_text: str | None) -> ParsedReflection:
    """Parse ``<meta>``, ``<delete>``, ``<add>``, ``<keep/>``, and last closed ``<plan>``.

    Never raises on malformed or empty input; invalid items are recorded in ``notices``.
    """
    text = raw_text if isinstance(raw_text, str) else ""
    notices: list[str] = []

    metas = _META_RE.findall(text)
    meta = metas[-1].strip() if metas else ""

    deletes: list[int] = []
    for raw_del in _DELETE_RE.findall(text):
        cleaned = raw_del.strip()
        try:
            rule_id = int(cleaned)
        except ValueError:
            notices.append(f"Ignored invalid <delete>{cleaned}</delete>: expected integer id.")
            continue
        if rule_id < 1:
            notices.append(f"Ignored invalid <delete>{rule_id}</delete>: id must be >= 1.")
            continue
        deletes.append(rule_id)

    adds = [item.strip() for item in _ADD_RE.findall(text)]
    keep = bool(_KEEP_RE.search(text))

    plan_matches = _PLAN_RE.findall(text)
    if not plan_matches:
        notices.append("Missing closed <plan>...</plan> block.")
        return ParsedReflection(
            meta=meta,
            deletes=deletes,
            adds=adds,
            keep=keep,
            plan=[],
            has_valid_plan=False,
            notices=notices,
        )

    plan_body = _strip_code_fence(plan_matches[-1])
    try:
        loaded: Any = json.loads(plan_body)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        msg = exc.msg if isinstance(exc, json.JSONDecodeError) else str(exc)
        notices.append(f"Invalid JSON inside <plan>: {msg}.")
        return ParsedReflection(
            meta=meta,
            deletes=deletes,
            adds=adds,
            keep=keep,
            plan=[],
            has_valid_plan=False,
            notices=notices,
        )

    if not isinstance(loaded, list):
        notices.append("Invalid <plan>: expected a JSON array of action objects.")
        return ParsedReflection(
            meta=meta,
            deletes=deletes,
            adds=adds,
            keep=keep,
            plan=[],
            has_valid_plan=False,
            notices=notices,
        )

    plan: list[PlanAction] = []
    for idx, item in enumerate(loaded):
        if not isinstance(item, dict):
            notices.append(f"Skipped <plan>[{idx}]: expected object.")
            continue
        action_name = item.get("action")
        raw_args = item.get("args", {})
        if not isinstance(action_name, str) or not action_name.strip():
            notices.append(f"Skipped <plan>[{idx}]: missing non-empty 'action' string.")
            continue
        if not isinstance(raw_args, dict):
            notices.append(f"Skipped <plan>[{idx}]: 'args' must be a JSON object.")
            continue
        plan.append(PlanAction(action=action_name.strip(), args=dict(raw_args)))

    if not plan:
        notices.append("Empty or unexecutable <plan>: no valid actions parsed.")

    return ParsedReflection(
        meta=meta,
        deletes=deletes,
        adds=adds,
        keep=keep,
        plan=plan,
        has_valid_plan=bool(plan),
        notices=notices,
    )
