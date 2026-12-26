"""Explicit bounded RuleStore with verbatim cross-level carry-over for v2."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from puregamebench.v2.protocol import V2_MAX_NEW_RULES_PER_CALL, V2_MAX_RULES

_MIN_RULE_LEN = 4  # Ignore <= 3 character empty/trivial rules.


@dataclass
class RuleEntry:
    """Single rule entry inside ``RuleStore``."""

    id: int
    text: str
    origin_level: int
    carried: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "origin_level": self.origin_level,
            "carried": self.carried,
        }


class RuleStore:
    """Ordered rule book capped at 15 rules with at most 2 new rules per reflection."""

    def __init__(
        self,
        rules: Sequence[RuleEntry] = (),
        *,
        next_id: int = 1,
        max_rules: int = V2_MAX_RULES,
        max_new_per_call: int = V2_MAX_NEW_RULES_PER_CALL,
    ) -> None:
        self.rules: list[RuleEntry] = list(rules)
        self._next_id = max(next_id, max((r.id for r in self.rules), default=0) + 1)
        self.max_rules = max_rules
        self.max_new_per_call = max_new_per_call

    def apply_edits(
        self,
        deletes: Sequence[int],
        adds: Sequence[str],
        *,
        level_index: int,
    ) -> tuple[list[int], list[str], list[str]]:
        """Apply ``<delete>`` edits first, then ``<add>`` edits within limits.

        Returns ``(deleted_ids, added_texts, notices)``.
        """
        deleted_ids: list[int] = []
        added_texts: list[str] = []
        notices: list[str] = []

        seen_deletes: set[int] = set()
        for rule_id in deletes:
            if rule_id in seen_deletes:
                continue
            seen_deletes.add(rule_id)
            idx = next((i for i, r in enumerate(self.rules) if r.id == rule_id), None)
            if idx is None:
                notices.append(f"Ignored <delete>{rule_id}</delete>: rule id not found.")
                continue
            self.rules.pop(idx)
            deleted_ids.append(rule_id)

        existing_lower = {r.text.casefold() for r in self.rules}
        for raw_text in adds:
            clean = raw_text.strip()
            if len(clean) < _MIN_RULE_LEN:
                notices.append(f"Ignored <add>{clean}</add>: rule must be at least {_MIN_RULE_LEN} chars.")
                continue
            key = clean.casefold()
            if key in existing_lower:
                notices.append(f"Ignored duplicate rule: {clean!r}.")
                continue
            if len(added_texts) >= self.max_new_per_call:
                notices.append(
                    f"Dropped <add> (per-call limit {self.max_new_per_call}): {clean!r}."
                )
                continue
            if len(self.rules) >= self.max_rules:
                notices.append(
                    f"Dropped <add> (rule book full at {self.max_rules}): {clean!r}."
                )
                continue
            entry = RuleEntry(
                id=self._next_id,
                text=clean,
                origin_level=level_index,
                carried=False,
            )
            self._next_id += 1
            self.rules.append(entry)
            existing_lower.add(key)
            added_texts.append(clean)

        return deleted_ids, added_texts, notices

    def carry_over(self, next_level: int) -> None:
        """Preserve every rule verbatim across level transitions, marking ``carried=True``."""
        _ = next_level
        for entry in self.rules:
            entry.carried = True

    def to_dicts(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.rules]

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_id": self._next_id,
            "rules": self.to_dicts(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> RuleStore:
        if not data:
            return cls()
        raw_rules = data.get("rules") or []
        entries = [
            RuleEntry(
                id=int(item["id"]),
                text=str(item["text"]),
                origin_level=int(item.get("origin_level", 1)),
                carried=bool(item.get("carried", False)),
            )
            for item in raw_rules
        ]
        next_id = int(data.get("next_id", max((r.id for r in entries), default=0) + 1))
        return cls(rules=entries, next_id=next_id)

    def format_for_prompt(self) -> str:
        if not self.rules:
            return "(empty)"
        lines: list[str] = []
        for entry in self.rules:
            prefix = "[carried] " if entry.carried else ""
            lines.append(f"[{entry.id}] {prefix}{entry.text}")
        return "\n".join(lines)
