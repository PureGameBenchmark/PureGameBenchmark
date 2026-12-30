"""Frozen constants, OAE scoring, level selection, and shared seams for v2."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from puregamebench.core.protocol import PuzzleSpec, TerminalReason, Tier

if TYPE_CHECKING:
    from rich.console import RenderableType

V2_RULES_VERSION: str = "v2-oae-1.0"
V2_SUITE_VERSION: str = "v2.0"

V2_LEVELS_PER_GAME: int = 3
V2_TIER_LADDER: tuple[Tier, ...] = ("easy", "medium", "hard")
V2_MAX_STEPS_PER_LEVEL: int = 300
V2_MAX_REFLECTIONS_PER_EPISODE: int = 60
V2_PLAN_CAP: int = 16
V2_MAX_RULES: int = 15
V2_MAX_NEW_RULES_PER_CALL: int = 2
V2_MAX_CONSECUTIVE_INVALID: int = 5
V2_LEVEL_WALL_CLOCK_CAP: int = 1800
V2_MAX_OUTPUT_TOKENS: int = 65536

V2_EFFICIENCY_CAP: float = 1.15
V2_OFFICIAL_WEIGHT_SUM: int = 6

V2StopReason = Literal[
    "game_won",
    "level_budget",
    "call_budget",
    "level_timeout",
    "invalid_reply_limit",
    "policy_violation",
    "cli_exited_early",
    "api_error",
    "interrupted",
]

V2_STOP_REASONS: frozenset[V2StopReason] = frozenset(
    {
        "game_won",
        "level_budget",
        "call_budget",
        "level_timeout",
        "invalid_reply_limit",
        "policy_violation",
        "cli_exited_early",
        "api_error",
        "interrupted",
    }
)

# Stop reasons that represent a finished 3-level episode (is_complete=1 in benchmark_v2.db).
V2_COMPLETE_STOP_REASONS: frozenset[V2StopReason] = frozenset(
    {
        "game_won",
        "level_budget",
        "call_budget",
        "level_timeout",
        "invalid_reply_limit",
        "policy_violation",
        "cli_exited_early",
    }
)

# Maps v2 episode stop reasons to canonical TerminalReason values for level_attempts compatibility.
V2_STOP_TO_TERMINAL: dict[V2StopReason, TerminalReason] = {
    "game_won": TerminalReason.SOLVED,
    "level_budget": TerminalReason.OUT_OF_STEPS,
    "call_budget": TerminalReason.OUT_OF_CALLS,
    "level_timeout": TerminalReason.OUT_OF_TIME,
    "invalid_reply_limit": TerminalReason.EMPTY_RESPONSE_LIMIT,
    "policy_violation": TerminalReason.FAILED_FINAL_ATTEMPT,
    "cli_exited_early": TerminalReason.FAILED_FINAL_ATTEMPT,
    "api_error": TerminalReason.API_ERROR,
    "interrupted": TerminalReason.INTERRUPTED,
}


def _level_sort_key(puzzle: PuzzleSpec) -> tuple[float, str]:
    return (float(puzzle.difficulty_metrics["primary"]), puzzle.id)


def select_v2_levels(puzzles: Sequence[PuzzleSpec]) -> list[PuzzleSpec]:
    """Select the hardest puzzle from each tier in ``easy -> medium -> hard`` order as L1..L3."""
    selected: list[PuzzleSpec] = []
    for tier in V2_TIER_LADDER:
        candidates = [p for p in puzzles if p.tier == tier]
        if candidates:
            selected.append(max(candidates, key=_level_sort_key))
    return selected


def oae_weight_sum(level_count: int = V2_LEVELS_PER_GAME) -> int:
    """Return ``1 + 2 + ... + level_count`` (official 3-level suite yields ``6``)."""
    if level_count <= 0:
        raise ValueError(f"level_count must be positive, got {level_count!r}")
    return level_count * (level_count + 1) // 2


def compute_oae_level_score(ref_steps: int, agent_steps: int, solved: bool) -> float:
    """Compute per-level OAE efficiency score in ``[0.0, 1.15]``."""
    if not solved:
        return 0.0
    if ref_steps <= 0:
        raise ValueError(f"ref_steps must be positive, got {ref_steps!r}")
    effective_steps = max(1, int(agent_steps))
    return min((float(ref_steps) / float(effective_steps)) ** 2, V2_EFFICIENCY_CAP)


def compute_oae_game_score(
    level_outcomes: Sequence[tuple[int, float, bool]],
    *,
    weight_sum: int = V2_OFFICIAL_WEIGHT_SUM,
) -> float:
    """Compute game OAE score in ``[0.0, 100.0]`` from ``(level_index, efficiency, solved)``.

    Official suites (including ``--levels`` subsets) keep ``weight_sum=6``; custom suites
    with ``K`` levels pass ``weight_sum=oae_weight_sum(K)``.
    """
    if weight_sum <= 0:
        raise ValueError(f"weight_sum must be positive, got {weight_sum!r}")
    weighted_eff = 0.0
    weighted_solved = 0.0
    for level_index, efficiency, solved in level_outcomes:
        if level_index <= 0:
            raise ValueError(f"level_index must be positive, got {level_index!r}")
        if solved:
            clamped_eff = min(max(0.0, float(efficiency)), V2_EFFICIENCY_CAP)
            weighted_eff += level_index * clamped_eff
            weighted_solved += level_index
    ratio = min(weighted_eff / weight_sum, weighted_solved / weight_sum)
    return round(100.0 * ratio, 4)


def compute_oae_marginal_deltas(
    level_outcomes: Sequence[tuple[int, float, bool]],
    *,
    weight_sum: int = V2_OFFICIAL_WEIGHT_SUM,
) -> list[float]:
    """Return marginal ``Score_g`` deltas whose sum equals ``compute_oae_game_score``."""
    deltas: list[float] = []
    prefix: list[tuple[int, float, bool]] = []
    prev_score = 0.0
    for outcome in level_outcomes:
        prefix.append(outcome)
        curr_score = compute_oae_game_score(prefix, weight_sum=weight_sum)
        deltas.append(round(curr_score - prev_score, 4))
        prev_score = curr_score
    return deltas


@dataclass(frozen=True)
class PlanAction:
    """Single parsed action item from a reflection ``<plan>`` JSON array."""

    action: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class AtomicStepResult:
    """Outcome of executing one atomic step through a ``V2EnvAdapter``."""

    action: str
    args: dict[str, Any]
    feedback: str
    steps_delta: int = 1
    valid: bool = True
    state_changed: bool = False
    auto_reset: bool = False
    noop_reset: bool = False
    solved: bool = False
    frames: list[dict[str, Any]] = field(default_factory=list)
    action_label: str = ""
    extra_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlanExecutionResult:
    """Aggregated outcome of executing one ``<plan>`` within the remaining step cap."""

    steps: list[AtomicStepResult] = field(default_factory=list)
    steps_consumed: int = 0
    solved: bool = False
    auto_reset: bool = False
    truncated: bool = False
    notices: list[str] = field(default_factory=list)


@dataclass
class ReflectionRecord:
    """Single stateless reflection record stored in replay ``reflections[]``.

    ``call_idx`` is strictly 1-based within a single level (``1..K``) to align 1:1
    with ``ReplayTurn.turn_idx``.
    """

    call_idx: int
    meta: str = ""
    added_rules: list[str] = field(default_factory=list)
    deleted_rules: list[int] = field(default_factory=list)
    rules_after: list[dict[str, Any]] = field(default_factory=list)
    plan_actions: list[dict[str, Any]] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    steps_executed: int = 0
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        if self.call_idx < 1:
            raise ValueError(
                f"ReflectionRecord.call_idx must be 1-based (>= 1), got {self.call_idx!r}."
            )


@dataclass
class V2LevelAttemptRecord:
    """Completed or aborted single-level attempt record for persistence."""

    attempt_id: str
    run_id: str
    game_id: str
    level_id: str
    level_index: int
    puzzle_hash: str
    tier: Tier
    passed: bool
    score_delta: float
    oae_efficiency: float
    ref_steps: int
    steps: int
    reflection_calls: int
    reset_count: int
    terminal: TerminalReason
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    replay_path: str = ""
    log_path: str = ""
    error_message: str | None = None
    truncated_turns: int = 0
    started_at: str = ""
    finished_at: str = ""
    tool_calls: int | None = None
    extra_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeCheckpoint:
    """Level-boundary checkpoint serialized into ``runs.episode_state_json`` for resume."""

    next_level_index: int
    rule_store: dict[str, Any]
    used_reflections: int
    completed_levels: list[dict[str, Any]] = field(default_factory=list)
    planned_level_indices: list[int] = field(default_factory=list)
    is_subset: bool = False
    suite_manifest_hash: str = ""
    game_file_hash: str = ""


@dataclass
class EpisodeResult:
    """Aggregate result of one ``(model, thinking, llm_type, game_id, seed)`` episode."""

    run_id: str
    batch_id: str
    game_id: str
    seed: int
    model: str
    thinking: str
    llm_type: str
    rules_version: str = V2_RULES_VERSION
    suite_manifest_hash: str = ""
    stop_reason: V2StopReason = "game_won"
    is_complete: bool = True
    oae_score: float = 0.0
    passed_count: int = 0
    total_count: int = V2_LEVELS_PER_GAME
    total_steps: int = 0
    reflection_calls: int = 0
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    truncated_levels: int = 0
    attempts: list[V2LevelAttemptRecord] = field(default_factory=list)
    checkpoint: EpisodeCheckpoint | None = None
    error_message: str | None = None


@runtime_checkable
class V2EnvAdapter(Protocol):
    """Semi-implicit WitnessBench adapter wrapping one v1 game level instance."""

    def action_schemas(self) -> list[dict[str, Any]]: ...

    def render_neutral_state(self) -> str: ...

    def render_neutral_rich(self) -> RenderableType: ...

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]: ...

    def public_secret_truth(self) -> dict[str, Any] | None: ...

    def execute_plan(
        self,
        actions: Sequence[PlanAction],
        remaining_level_steps: int,
        *,
        plan_cap: int | None = V2_PLAN_CAP,
    ) -> PlanExecutionResult: ...


@runtime_checkable
class V2PersistenceSink(Protocol):
    """Narrow persistence callback interface injected into the v2 episode runner."""

    def on_episode_start(self, episode: EpisodeResult) -> None: ...

    def on_level_attempt_finished(
        self,
        run_id: str,
        attempt: V2LevelAttemptRecord,
        *,
        checkpoint: EpisodeCheckpoint | None = None,
    ) -> None: ...

    def on_episode_checkpoint(
        self, run_id: str, checkpoint: EpisodeCheckpoint
    ) -> None: ...

    def on_episode_finished(self, episode: EpisodeResult) -> None: ...
