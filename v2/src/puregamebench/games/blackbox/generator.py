"""Fast pure-Python Black Box puzzle generator across 3 difficulty tiers."""
from __future__ import annotations

import random
import time

from puregamebench.core.protocol import LevelLimits, PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.blackbox.engine import (
    all_port_signature,
    all_ports,
    compute_board_fingerprint,
    count_non_trivial_outcomes,
    opposite_port,
)

# (rows, cols, allowed_atom_counts, max_rays)
BLACKBOX_TIER_SPECS: dict[Tier, tuple[int, int, tuple[int, ...], int]] = {
    "easy": (5, 5, (3,), 20),
    "medium": (7, 7, (4, 5), 28),
    "hard": (8, 8, (5, 6), 24),
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"Black Box puzzle generation exceeded deadline ({context}).")


def compute_blackbox_primary(
    tier: Tier, atom_count: int, non_trivial_outcomes: int
) -> int:
    """Compute strictly tier-banded numeric difficulty_metrics['primary']."""
    base = _TIER_PRIMARY_BASE[tier]
    if tier == "easy":
        return base + min(999, max(0, non_trivial_outcomes))
    return base + min(999, max(0, atom_count * 10 + non_trivial_outcomes))


def _pick_informative_ports(
    rows: int, cols: int, sig: dict[str, str], max_rays: int
) -> list[str]:
    """Select up to 4 varied sample ports for witness replay coverage."""
    ports = all_ports(rows, cols)
    detours = [
        p
        for p in ports
        if sig[p].startswith("EXIT:") and sig[p].split(":", 1)[1] != opposite_port(p, rows, cols)
    ]
    reflects = [p for p in ports if sig[p] == "REFLECT"]
    hits = [p for p in ports if sig[p] == "HIT"]
    straights = [p for p in ports if p not in detours and p not in reflects and p not in hits]

    chosen: list[str] = []
    for bucket in (detours, reflects, hits, straights):
        if bucket and bucket[0] not in chosen:
            chosen.append(bucket[0])
    for bucket in (detours, hits, reflects, straights):
        for p in bucket:
            if len(chosen) >= min(4, max_rays):
                break
            if p not in chosen:
                chosen.append(p)
        if len(chosen) >= min(4, max_rays):
            break
    return chosen[: min(4, max_rays)]


def generate_blackbox_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, verified Black Box PuzzleSpec for ``tier``."""
    del limits  # Witness fires at most 4 rays + 1 submit, well inside LevelLimits.
    _check_deadline(deadline_mono, f"start of {tier}-{index:02d}")
    if tier not in BLACKBOX_TIER_SPECS:
        raise ValueError(f"Unsupported Black Box tier: {tier!r}")

    rows, cols, atom_choices, max_rays = BLACKBOX_TIER_SPECS[tier]
    all_coords = [(r, c) for r in range(rows) for c in range(cols)]
    min_detours_pref = {"easy": 2, "medium": 4, "hard": 6}[tier]
    min_interior_pref = {"easy": 1, "medium": 2, "hard": 2}[tier]

    attempt = 0
    while True:
        attempt += 1
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")

        atom_count = atom_choices[0] if len(atom_choices) == 1 else rng.choice(atom_choices)
        chosen = sorted(rng.sample(all_coords, atom_count))
        atoms = [[r, c] for r, c in chosen]
        sig = all_port_signature(rows, cols, atoms)
        non_trivial, hits, reflects, detours = count_non_trivial_outcomes(rows, cols, sig)

        if non_trivial < 2:
            continue
        if attempt <= 80:
            interior = sum(
                1 for r, c in chosen if 0 < r < rows - 1 and 0 < c < cols - 1
            )
            if hits < 1 or detours < min_detours_pref or interior < min_interior_pref:
                continue

        primary = compute_blackbox_primary(tier, atom_count, non_trivial)
        payload = {
            "rows": rows,
            "cols": cols,
            "atom_count": atom_count,
            "max_rays": max_rays,
            "board_fingerprint": compute_board_fingerprint(atoms),
        }
        puzzle_hash = compute_puzzle_hash("blackbox", payload, rules_version)

        sample_ports = _pick_informative_ports(rows, cols, sig, max_rays)
        tool_calls = []
        if sample_ports:
            tool_calls.append({"name": "fire", "arguments": {"ports": sample_ports}})
        tool_calls.append({"name": "submit", "arguments": {"atoms": atoms}})

        return PuzzleSpec(
            id=f"blackbox-{tier}-{index:02d}",
            game_id="blackbox",
            tier=tier,
            seed=rng.randint(1, 2**31 - 1),
            payload=payload,
            witness={
                "atoms": atoms,
                "tool_calls": tool_calls,
            },
            puzzle_hash=puzzle_hash,
            difficulty_metrics={
                "primary": primary,
                "rows": rows,
                "cols": cols,
                "atom_count": atom_count,
                "max_rays": max_rays,
                "non_trivial_outcomes": non_trivial,
                "hits": hits,
                "reflects": reflects,
                "detours": detours,
            },
        )
