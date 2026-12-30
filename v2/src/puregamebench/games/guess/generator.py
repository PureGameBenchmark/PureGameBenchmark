"""Fast pure-Python Guess (Mastermind) puzzle generator across 3 difficulty tiers."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import random
import time

from puregamebench.core.protocol import LevelLimits, PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.guess.engine import (
    ALL_COLORS,
    compute_code_fingerprint,
    validate_code,
)

# (length, colors, allow_duplicates, max_guesses)
GUESS_TIER_SPECS: dict[Tier, tuple[int, tuple[str, ...], bool, int]] = {
    "easy": (4, ALL_COLORS[:6], False, 10),
    "medium": (5, ALL_COLORS[:7], True, 10),
    "hard": (6, ALL_COLORS, True, 10),
}

_TIER_PRIMARY_BASE: dict[Tier, int] = {
    "easy": 1000,
    "medium": 2000,
    "hard": 3000,
}


def _check_deadline(deadline_mono: float | None, context: str) -> None:
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise TimeoutError(f"Guess puzzle generation exceeded deadline ({context}).")


def compute_guess_primary(tier: Tier, secret_code: Sequence[str]) -> int:
    """Compute strictly tier-banded deterministic difficulty_metrics['primary']."""
    if tier not in GUESS_TIER_SPECS:
        raise ValueError(f"Unsupported Guess tier: {tier!r}")
    exp_len, exp_colors, exp_dup, _ = GUESS_TIER_SPECS[tier]
    code = validate_code(
        list(secret_code),
        length=exp_len,
        colors=exp_colors,
        allow_duplicates=exp_dup,
    )
    color_rank = {color: idx for idx, color in enumerate(exp_colors)}
    counts = Counter(code)
    distinct_count = len(counts)
    repeat_count = len(code) - distinct_count
    max_mult = max(counts.values())
    adjacent_repeats = sum(1 for a, b in zip(code, code[1:]) if a == b)
    rank_sum = sum(color_rank[c] for c in code)
    inversions = sum(
        1
        for i in range(len(code))
        for j in range(i + 1, len(code))
        if color_rank[code[i]] > color_rank[code[j]]
    )

    base = _TIER_PRIMARY_BASE[tier]
    if tier == "easy":
        metric = distinct_count * 10 + rank_sum * 5 + inversions
    else:
        metric = (
            repeat_count * 30
            + (max_mult - 1) * 20
            + adjacent_repeats * 10
            + rank_sum * 3
            + inversions
        )
    return base + min(999, max(0, metric))


def generate_guess_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    rules_version: str,
    limits: LevelLimits,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a deterministic, verified Guess (Mastermind) PuzzleSpec for ``tier``."""
    del limits  # Witness submits exact secret_code in 1 guess, well inside LevelLimits.
    _check_deadline(deadline_mono, f"start of {tier}-{index:02d}")
    if tier not in GUESS_TIER_SPECS:
        raise ValueError(f"Unsupported Guess tier: {tier!r}")

    length, colors, allow_duplicates, max_guesses = GUESS_TIER_SPECS[tier]

    attempt = 0
    while True:
        attempt += 1
        _check_deadline(deadline_mono, f"{tier}-{index:02d} attempt {attempt}")

        if not allow_duplicates:
            secret_code = list(rng.sample(colors, length))
        else:
            secret_code = [rng.choice(colors) for _ in range(length)]
            distinct_count = len(set(secret_code))
            if distinct_count < 2:
                continue
            if attempt <= 50 and distinct_count == length:
                # Prefer codes with >= 1 repeated color so medium/hard exercise duplicate scoring.
                continue

        counts = Counter(secret_code)
        primary = compute_guess_primary(tier, secret_code)
        payload = {
            "length": length,
            "colors": list(colors),
            "allow_duplicates": allow_duplicates,
            "max_guesses": max_guesses,
            "code_fingerprint": compute_code_fingerprint(secret_code),
        }
        puzzle_hash = compute_puzzle_hash("guess", payload, rules_version)

        return PuzzleSpec(
            id=f"guess-{tier}-{index:02d}",
            game_id="guess",
            tier=tier,
            seed=rng.randint(1, 2**31 - 1),
            payload=payload,
            witness={
                "secret_code": secret_code,
                "tool_calls": [
                    {"name": "guess", "arguments": {"code": list(secret_code)}}
                ],
            },
            puzzle_hash=puzzle_hash,
            difficulty_metrics={
                "primary": primary,
                "length": length,
                "num_colors": len(colors),
                "allow_duplicates": allow_duplicates,
                "max_guesses": max_guesses,
                "distinct_colors": len(counts),
                "repeat_count": length - len(counts),
                "max_multiplicity": max(counts.values()),
            },
        )
