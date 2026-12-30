"""Core protocol types, constants, and puzzle hashing for PureGameBenchmark."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import hashlib
import json
import random
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from rich.console import RenderableType

Tier = Literal["easy", "medium", "hard"]

TIER_WEIGHTS: dict[Tier, int] = {
    "easy": 1,
    "medium": 2,
    "hard": 3,
}

SCORING_RULES_VERSION: str = "2.0"

OFFICIAL_SUITE_VERSION: str = "v1.3"
OFFICIAL_PUZZLES_PER_TIER: int = 5
OFFICIAL_PUZZLES_PER_GAME: int = OFFICIAL_PUZZLES_PER_TIER * 3

SPEED_BONUS_RATIO: float = 0.25

# Non-uniform step schedule for speed bonus factor f(t) within the 10-minute (600s) cap:
# <=30s: 1.0, <=60s: 0.8, <=120s: 0.6, <=240s: 0.4, <=420s: 0.2, <=600s: 0.0.
SPEED_BONUS_STEPS: tuple[tuple[int, float], ...] = (
    (30, 1.0),
    (60, 0.8),
    (120, 0.6),
    (240, 0.4),
    (420, 0.2),
    (600, 0.0),
)

TIER_MAX_SCORES: dict[Tier, float] = {
    tier: round(weight * (1.0 + SPEED_BONUS_RATIO), 4)
    for tier, weight in TIER_WEIGHTS.items()
}

DEFAULT_TIER_TIMEOUTS: dict[Tier, int] = {
    "easy": 600,
    "medium": 600,
    "hard": 600,
}

# Saturated low-differentiation or expansion opt-in games excluded from default /
# ``--games all`` runs and from v2.0 full official leaderboard totals; run only when
# explicitly named via ``--games``.
OPT_IN_ONLY_GAMES: frozenset[str] = frozenset(
    {
        "atomix",
        "baba_is_you",
        "bridges",
        "dominosa",
        "flip",
        "kakuro",
        "marble_run",
        "rush_hour",
        "sudoku",
        "yinyang",
    }
)

# Historical frozen official suite game rosters so earlier cohort runs (e.g. v1.0 16-game,
# v1.1 19-game, or v1.2 19-game records in local SQLite DBs) retain exact full-board /
# partial-board semantics after suites/official/manifest.json advances to v1.3+.
ORIGINAL_V1_0_GAMES: frozenset[str] = frozenset(
    {
        "blackbox",
        "bridge_lab",
        "bridges",
        "cube",
        "dominosa",
        "flip",
        "freecell",
        "guess",
        "klotski",
        "loopy",
        "minesweeper",
        "pattern",
        "pegs",
        "sokoban",
        "sudoku",
        "tangram",
    }
)

ORIGINAL_V1_1_GAMES: frozenset[str] = ORIGINAL_V1_0_GAMES | frozenset(
    {"kakuro", "yinyang", "marble_run"}
)

ORIGINAL_V1_2_GAMES: frozenset[str] = ORIGINAL_V1_1_GAMES

HISTORICAL_OFFICIAL_MANIFEST_GAMES: dict[str, frozenset[str]] = {
    "v1.0": ORIGINAL_V1_0_GAMES,
    "v1.1": ORIGINAL_V1_1_GAMES,
    "v1.2": ORIGINAL_V1_2_GAMES,
}

# Fixed pre-generated neutral codes presented to LLMs in prompts/tool descriptions/feedback
# so real game names and classic puzzle aliases are never disclosed. Internal game_id, CLI,
# DB, replays, and immutable official puzzle SHA-256 hashes remain unchanged.
GAME_PROMPT_CODES: dict[str, str] = {
    "bridge_lab": "game1",
    "cube": "game2",
    "sokoban": "game3",
    "freecell": "game4",
    "klotski": "game5",
    "minesweeper": "game6",
    "sudoku": "game7",
    "tangram": "game8",
    "blackbox": "game9",
    "bridges": "game10",
    "dominosa": "game11",
    "guess": "game12",
    "loopy": "game13",
    "flip": "game14",
    "pattern": "game15",
    "pegs": "game16",
    "kakuro": "game17",
    "yinyang": "game18",
    "marble_run": "game19",
    "atomix": "game20",
    "rush_hour": "game21",
    "baba_is_you": "game22",
}


def game_prompt_code(game_id: str) -> str:
    """Return the pre-assigned neutral prompt label (e.g. ``'game1'``) for ``game_id``."""
    try:
        return GAME_PROMPT_CODES[game_id]
    except KeyError as exc:
        raise KeyError(
            f"No pre-assigned prompt code in GAME_PROMPT_CODES for game_id={game_id!r}."
        ) from exc


def is_v2_scoring_rules(rules_version: str) -> bool:
    """Return True for v2.0 scoring cohorts (10m cap, speed bonus, 12 default core games)."""
    return rules_version == SCORING_RULES_VERSION or rules_version.endswith(
        f"/score-{SCORING_RULES_VERSION}"
    )


def effective_rules_version(game_rules_version: str) -> str:
    """Map plugin puzzle rules_version to run-level cohort version for leaderboard isolation.

    Keeping ``plugin.meta.rules_version == "1.0"`` preserves immutable official v1.0 puzzle
    SHA-256 hashes while isolating v2.0 (10m cap + speed bonus) runs from legacy v1.0 runs.
    """
    if game_rules_version == "1.0":
        return SCORING_RULES_VERSION
    return f"{game_rules_version}/score-{SCORING_RULES_VERSION}"


def compute_speed_factor(
    effective_duration_sec: float,
    max_duration_sec: float = 600.0,
) -> float:
    """Return speed bonus multiplier f(t) in [0.0, 1.0] for a solved attempt."""
    if max_duration_sec <= 0:
        return 0.0
    t = max(0.0, float(effective_duration_sec))
    if t > max_duration_sec:
        return 0.0
    for limit_sec, factor in SPEED_BONUS_STEPS:
        if t <= limit_sec:
            return factor
    return 0.0


def compute_level_score(
    tier: Tier,
    passed: bool,
    effective_duration_ms: int,
    max_duration_sec: int = 600,
) -> tuple[float, float, float, float]:
    """Compute ``(total_score, base_score, speed_bonus, speed_factor)`` for an attempt.

    Unpassed attempts always score 0. Solved attempts earn base weight ``w`` plus up to
    ``0.25 * w`` speed bonus (20% of the tier's max score: easy 0.25, medium 0.50, hard 0.75).
    """
    if not passed:
        return (0.0, 0.0, 0.0, 0.0)
    base = float(TIER_WEIGHTS[tier])
    eff_sec = max(0.0, float(effective_duration_ms) / 1000.0)
    cap_sec = float(max_duration_sec) if max_duration_sec > 0 else 600.0
    factor = compute_speed_factor(eff_sec, cap_sec)
    bonus = round(base * SPEED_BONUS_RATIO * factor, 4)
    total = round(base + bonus, 4)
    return (total, base, bonus, factor)


class TerminalReason(StrEnum):
    """Canonical terminal reasons for a single level attempt."""

    SOLVED = "solved"
    OUT_OF_CALLS = "out_of_calls"
    OUT_OF_STEPS = "out_of_steps"
    OUT_OF_TIME = "out_of_time"
    OUT_OF_CHANCES = "out_of_chances"
    DEADLOCK = "deadlock"
    FAILED_FINAL_ATTEMPT = "failed_final_attempt"
    CONTEXT_OVERFLOW = "context_overflow"
    EMPTY_RESPONSE_LIMIT = "empty_response_limit"
    API_ERROR = "api_error"
    INTERRUPTED = "interrupted"


@dataclass
class LevelLimits:
    """Resource and budget limits for a single puzzle tier."""

    max_duration_sec: int
    max_tool_calls: int
    max_steps: int
    max_batch_size: int = 20
    max_chances: int = 1
    max_empty_retries: int = 3


@dataclass
class StepBudget:
    """Remaining budget passed into GameInstance.apply_tool_call."""

    remaining_steps: int
    remaining_calls: int
    max_batch_size: int


@dataclass
class StepOutcome:
    """Result returned by GameInstance.apply_tool_call for one tool call."""

    feedback: str
    steps_delta: int = 0
    valid: bool = True
    chance_reset: bool = False
    terminal: TerminalReason | None = None
    frames: list[dict[str, Any]] = field(default_factory=list)
    action_label: str = ""
    extra_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class PuzzleSpec:
    """Self-contained puzzle specification stored in suites and passed to plugins.

    Convention: every game plugin MUST set a numeric (``int | float``)
    ``difficulty_metrics["primary"]`` key so ``verify_suite`` can check
    ``easy < medium < hard`` difficulty monotonicity uniformly across all games.
    """

    id: str
    game_id: str
    tier: Tier
    seed: int
    payload: dict[str, Any]
    witness: dict[str, Any]
    puzzle_hash: str
    difficulty_metrics: dict[str, Any]
    legacy_id: str | None = None


@dataclass
class VerifyResult:
    """Validation result returned by GamePlugin.verify_puzzle."""

    ok: bool
    errors: list[str] = field(default_factory=list)
    unique: bool | None = None


@dataclass
class GameMeta:
    """Static metadata describing a registered game plugin."""

    id: str
    name: str
    phase: int
    category: str
    version: str
    rules_version: str
    has_hidden_state: bool
    default_limits: dict[Tier, LevelLimits]


@runtime_checkable
class GameInstance(Protocol):
    """Stateful per-attempt game session protocol."""

    def system_prompt(self) -> str: ...

    def initial_message(self) -> str: ...

    def fixed_initial_context(self) -> bool:
        """Return True if initial_message() should stay pinned in the context header."""
        ...

    def tools(self) -> list[dict[str, Any]]: ...

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome: ...

    def render_ascii(self) -> str: ...

    def render_rich(self) -> RenderableType: ...

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]: ...

    def public_secret_truth(self) -> dict[str, Any] | None: ...


@runtime_checkable
class GamePlugin(Protocol):
    """Game plugin factory and suite generator/verifier protocol."""

    meta: GameMeta

    def create_instance(self, puzzle: PuzzleSpec) -> GameInstance: ...

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec: ...

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult: ...


def compute_puzzle_hash(
    game_id: str, payload: dict[str, Any], rules_version: str
) -> str:
    """Compute canonical SHA-256 hex digest for (game_id, payload, rules_version)."""
    canonical = json.dumps(
        {
            "game_id": game_id,
            "payload": payload,
            "rules_version": rules_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
