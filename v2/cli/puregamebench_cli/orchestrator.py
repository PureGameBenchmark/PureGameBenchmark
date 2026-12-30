"""Strictly single-instance sequential Episode orchestrator for WitnessBench v2 CLI agents."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from puregamebench.core.config import compute_token_cost_usd
from puregamebench.core.events import EventBus
from puregamebench.core.protocol import GamePlugin, PuzzleSpec, TerminalReason
from puregamebench.storage.db import BenchmarkDB
from puregamebench.v2.protocol import (
    V2_COMPLETE_STOP_REASONS,
    V2_LEVEL_WALL_CLOCK_CAP,
    V2_MAX_STEPS_PER_LEVEL,
    V2_OFFICIAL_WEIGHT_SUM,
    V2_RULES_VERSION,
    EpisodeCheckpoint,
    EpisodeResult,
    V2LevelAttemptRecord,
    V2StopReason,
    compute_oae_game_score,
    oae_weight_sum,
)

from puregamebench_cli.backends.base import CliBackend, get_backend
from puregamebench_cli.models import (
    BackendName,
    CliTarget,
    agent_label_for_llm_type,
)
from puregamebench_cli.rate_limit import (
    LimitWaitPlan,
    compute_limit_wait_plan,
    format_wait_duration,
)
from puregamebench_cli.runner import run_cli_level


@dataclass
class CliRankedModel:
    """Leaderboard-style summary row compatible with ``render_podium_ascii``."""

    rank: int
    model: str
    thinking: str
    llm_type: str
    agent: str
    weighted_score: float
    max_weighted_score: float
    passed_count: int
    completed_count: int
    total_count: int
    total_input_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_duration_ms: int
    total_steps: int
    input_price_per_1m: float | None = None
    output_price_per_1m: float | None = None
    input_cost_usd: float | None = None
    output_cost_usd: float | None = None
    total_cost_usd: float | None = None


@dataclass
class CliModelBatchStats:
    """Aggregated v2 episode stats for one CLI target across games and seeds."""

    model: str
    thinking: str
    llm_type: str
    agent: str
    episodes: list[EpisodeResult] = field(default_factory=list)
    attempts: list[V2LevelAttemptRecord] = field(default_factory=list)
    passed_count: int = 0
    completed_count: int = 0
    total_count: int = 0
    weighted_score: float = 0.0
    max_weighted_score: float = 0.0
    total_input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    total_output_tokens: int = 0
    total_duration_ms: int = 0
    total_steps: int = 0
    truncated_levels: int = 0
    input_price_per_1m: float | None = None
    output_price_per_1m: float | None = None
    input_cost_usd: float | None = None
    output_cost_usd: float | None = None
    total_cost_usd: float | None = None

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens


@dataclass
class CliBatchSummary:
    """Top-level return value of ``CliOrchestrator.run_batch``."""

    batch_id: str
    status: str
    interrupted: bool
    suite_type: str
    suite_id: str
    games: list[str]
    seeds: int
    models: list[CliModelBatchStats]
    ranking: list[CliRankedModel]
    started_at: str
    finished_at: str


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _target_key(target: CliTarget) -> str:
    return f"{target.backend}:{target.model}@{target.effort}"


def _build_model_stats(
    target: CliTarget,
    episodes: Sequence[EpisodeResult],
    attempts: Sequence[V2LevelAttemptRecord],
    model_price_map: Mapping[str, tuple[float, float]],
) -> CliModelBatchStats:
    by_game: dict[str, list[float]] = {}
    for ep in episodes:
        by_game.setdefault(ep.game_id, []).append(float(ep.oae_score))
    mean_oae = (
        round(
            sum(sum(vals) / len(vals) for vals in by_game.values()) / len(by_game),
            4,
        )
        if by_game
        else 0.0
    )
    passed_count = sum(ep.passed_count for ep in episodes)
    total_count = sum(ep.total_count for ep in episodes)
    completed_count = sum(
        ep.total_count if ep.is_complete else ep.passed_count for ep in episodes
    )
    total_in = sum(ep.input_tokens for ep in episodes)
    cache_read = sum(ep.cache_read_tokens for ep in episodes)
    cache_create = sum(ep.cache_creation_tokens for ep in episodes)
    total_out = sum(ep.output_tokens for ep in episodes)
    total_dur = sum(ep.duration_ms for ep in episodes)
    total_steps = sum(ep.total_steps for ep in episodes)
    trunc = sum(ep.truncated_levels for ep in episodes)

    price_pair = model_price_map.get(target.model)
    in_price = price_pair[0] if price_pair is not None else None
    out_price = price_pair[1] if price_pair is not None else None
    in_cost, out_cost, tot_cost = compute_token_cost_usd(
        total_in, total_out, in_price, out_price
    )
    return CliModelBatchStats(
        model=target.model,
        thinking=target.effort,
        llm_type=target.llm_type,
        agent=target.agent,
        episodes=list(episodes),
        attempts=list(attempts),
        passed_count=passed_count,
        completed_count=completed_count,
        total_count=total_count,
        weighted_score=mean_oae,
        max_weighted_score=100.0,
        total_input_tokens=total_in,
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_create,
        total_output_tokens=total_out,
        total_duration_ms=total_dur,
        total_steps=total_steps,
        truncated_levels=trunc,
        input_price_per_1m=in_price,
        output_price_per_1m=out_price,
        input_cost_usd=in_cost,
        output_cost_usd=out_cost,
        total_cost_usd=tot_cost,
    )


def compute_cli_ranking(stats_list: Sequence[CliModelBatchStats]) -> list[CliRankedModel]:
    """Rank CLI targets by OAE score while preserving distinct ``(model, thinking, agent)``."""
    ordered = sorted(
        stats_list,
        key=lambda s: (
            -float(s.weighted_score),
            -int(s.passed_count),
            int(s.total_steps),
            int(s.total_duration_ms),
            s.model,
            s.thinking,
            s.agent or agent_label_for_llm_type(s.llm_type),
        ),
    )
    ranked: list[CliRankedModel] = []
    prev_key: tuple[float, int] | None = None
    prev_rank = 0
    for idx, s in enumerate(ordered, start=1):
        tie_key = (round(float(s.weighted_score), 4), int(s.passed_count))
        rank = prev_rank if (prev_key is not None and tie_key == prev_key) else idx
        prev_key = tie_key
        prev_rank = rank
        ranked.append(
            CliRankedModel(
                rank=rank,
                model=s.model,
                thinking=s.thinking,
                llm_type=s.llm_type,
                agent=s.agent or agent_label_for_llm_type(s.llm_type),
                weighted_score=s.weighted_score,
                max_weighted_score=s.max_weighted_score,
                passed_count=s.passed_count,
                completed_count=s.completed_count,
                total_count=s.total_count,
                total_input_tokens=s.total_input_tokens,
                cache_read_tokens=s.cache_read_tokens,
                cache_creation_tokens=s.cache_creation_tokens,
                total_output_tokens=s.total_output_tokens,
                total_tokens=s.total_tokens,
                total_duration_ms=s.total_duration_ms,
                total_steps=s.total_steps,
                input_price_per_1m=s.input_price_per_1m,
                output_price_per_1m=s.output_price_per_1m,
                input_cost_usd=s.input_cost_usd,
                output_cost_usd=s.output_cost_usd,
                total_cost_usd=s.total_cost_usd,
            )
        )
    return ranked


def _outcome_tuples_from_completed(
    completed_levels: Sequence[Mapping[str, Any]],
) -> list[tuple[int, float, bool]]:
    return [
        (
            int(item["level_index"]),
            float(item.get("oae_efficiency", 0.0)),
            bool(item.get("solved", False)),
        )
        for item in completed_levels
    ]


def _sum_completed(completed_levels: Sequence[Mapping[str, Any]], key: str) -> int:
    return sum(int(item.get(key) or 0) for item in completed_levels)


def _episode_from_existing_run(
    row: Mapping[str, Any],
    *,
    batch_id: str,
    target: CliTarget,
    game_id: str,
    seed: int,
    expected_count: int,
) -> EpisodeResult:
    stop_raw = str(row.get("stop_reason") or "game_won")
    stop_reason: V2StopReason = (
        stop_raw if stop_raw in V2_COMPLETE_STOP_REASONS else "game_won"  # type: ignore[assignment]
    )
    return EpisodeResult(
        run_id=str(row["run_id"]),
        batch_id=batch_id,
        game_id=game_id,
        seed=seed,
        model=target.model,
        thinking=target.effort,
        llm_type=target.llm_type,
        rules_version=str(row.get("rules_version") or V2_RULES_VERSION),
        suite_manifest_hash=str(row.get("suite_manifest_hash") or ""),
        stop_reason=stop_reason,
        is_complete=bool(row.get("is_complete")),
        oae_score=float(row.get("oae_score") or row.get("weighted_score") or 0.0),
        passed_count=int(row.get("passed_count") or 0),
        total_count=int(row.get("total_count") or expected_count),
        total_steps=int(row.get("total_steps") or 0),
        reflection_calls=0,
        duration_ms=int(row.get("total_duration_ms") or 0),
        input_tokens=int(row.get("total_input_tokens") or 0),
        output_tokens=int(row.get("total_output_tokens") or 0),
        cache_read_tokens=int(row.get("cache_read_tokens") or 0),
        cache_creation_tokens=int(row.get("cache_creation_tokens") or 0),
        truncated_levels=int(row.get("truncated_levels") or 0),
    )


class CliOrchestrator:
    """Strictly single-instance sequential v2 Episode orchestrator (zero concurrency)."""

    def __init__(
        self,
        db: BenchmarkDB,
        event_bus: EventBus,
        replays_dir: Path | str,
        logs_dir: Path | str,
        data_root: Path | str | None,
        repo_root: Path | str,
        *,
        max_consecutive_errors: int = 3,
        keep_sandbox: bool = False,
        backends: Mapping[BackendName, CliBackend] | None = None,
        model_price_map: Mapping[str, tuple[float, float]] | None = None,
        cold_start_timeout_sec: float = 45.0,
        level_wall_clock_cap_sec: float | None = V2_LEVEL_WALL_CLOCK_CAP,
        post_terminal_grace_sec: float = 15.0,
        wait_on_limit: bool = True,
        max_limit_wait_sec: float = 21600.0,
        max_limit_retries: int = 5,
        reset_buffer_sec: float = 5.0,
        rate_limit_fallback_wait_sec: float = 30.0,
        quota_fallback_wait_sec: float = 0.0,
        on_wait_status: Callable[[str], None] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        wait_fn: Callable[[float, threading.Event | None], bool] | None = None,
    ) -> None:
        self._db = db
        self._event_bus = event_bus
        self._replays_dir = Path(replays_dir)
        self._logs_dir = Path(logs_dir)
        self._data_root = Path(data_root) if data_root is not None else None
        self._repo_root = Path(repo_root).resolve()
        self._max_consecutive_errors = max(0, int(max_consecutive_errors))
        self._keep_sandbox = bool(keep_sandbox)
        self._backends: dict[BackendName, CliBackend] = dict(backends) if backends else {}
        self._model_price_map: dict[str, tuple[float, float]] = (
            dict(model_price_map) if model_price_map else {}
        )
        self._cold_start_timeout_sec = float(cold_start_timeout_sec)
        self._level_wall_clock_cap_sec = (
            float(level_wall_clock_cap_sec)
            if (level_wall_clock_cap_sec is not None and level_wall_clock_cap_sec > 0)
            else None
        )
        self._post_terminal_grace_sec = float(post_terminal_grace_sec)
        self._wait_on_limit = bool(wait_on_limit)
        self._max_limit_wait_sec = max(0.0, float(max_limit_wait_sec))
        self._max_limit_retries = max(0, int(max_limit_retries))
        self._reset_buffer_sec = max(0.0, float(reset_buffer_sec))
        self._rate_limit_fallback_wait_sec = max(0.0, float(rate_limit_fallback_wait_sec))
        self._quota_fallback_wait_sec = max(0.0, float(quota_fallback_wait_sec))
        self._on_wait_status = on_wait_status
        self._now_fn = now_fn
        self._wait_fn = wait_fn
        self._last_batch_id: str | None = None
        self._halted_targets: dict[str, str] = {}

    @property
    def last_batch_id(self) -> str | None:
        return self._last_batch_id

    @property
    def halted_targets(self) -> dict[str, str]:
        return dict(self._halted_targets)

    def _resolve_backend(self, name: BackendName) -> CliBackend:
        if name not in self._backends:
            self._backends[name] = get_backend(name)
        return self._backends[name]

    def _sleep_for_limit(
        self,
        *,
        batch_id: str,
        slot: int,
        run_id: str,
        target: CliTarget,
        game_id: str,
        level_id: str,
        error_kind: str,
        plan: LimitWaitPlan,
        retry_num: int,
        stop_event: threading.Event | None,
    ) -> tuple[bool, int]:
        reset_at_iso = (
            plan.reset_at.astimezone(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
            if plan.reset_at is not None
            else ""
        )
        wait_label = format_wait_duration(plan.wait_sec)

        def _publish_wait(phase: str, remaining_sec: float) -> None:
            self._event_bus.publish(
                "rate_limit_wait",
                {
                    "batch_id": batch_id,
                    "slot": slot,
                    "run_id": run_id,
                    "game_id": game_id,
                    "level_id": level_id,
                    "model": target.model,
                    "thinking": target.effort,
                    "llm_type": target.llm_type,
                    "agent": target.agent,
                    "error_kind": error_kind,
                    "attempt_retry": retry_num,
                    "max_retries": self._max_limit_retries,
                    "wait_sec": round(plan.wait_sec, 3),
                    "remaining_sec": round(max(0.0, remaining_sec), 3),
                    "reset_at": reset_at_iso,
                    "source": plan.source,
                    "phase": phase,
                },
            )

        _publish_wait("waiting", plan.wait_sec)
        if self._on_wait_status is not None:
            self._on_wait_status(
                f"[slot {slot}] WAIT {target.backend}:{target.model} {game_id}/{level_id} "
                f"({error_kind}): sleeping {wait_label} (retry {retry_num}/{self._max_limit_retries})"
            )

        if self._wait_fn is not None:
            completed = bool(self._wait_fn(plan.wait_sec, stop_event))
            waited_ms = int(round(plan.wait_sec * 1000.0)) if completed else 0
        else:
            t_start = time.monotonic()
            deadline = t_start + plan.wait_sec
            completed = True
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                if stop_event is not None and stop_event.is_set():
                    completed = False
                    break
                chunk = min(remaining, 1.0 if remaining <= 10.0 else 5.0)
                if stop_event is not None:
                    if stop_event.wait(chunk):
                        completed = False
                        break
                else:
                    time.sleep(chunk)
            waited_ms = max(0, int(round((time.monotonic() - t_start) * 1000.0)))

        _publish_wait("resuming" if completed else "interrupted", 0.0)
        return completed, waited_ms

    def _run_episode(
        self,
        *,
        slot: int,
        sink: Any,
        target: CliTarget,
        batch_id: str,
        game_id: str,
        seed: int,
        plugin: GamePlugin,
        puzzles: Sequence[PuzzleSpec],
        planned_indices: Sequence[int],
        ref_steps_by_level: Mapping[int, int],
        expected_count: int,
        weight_sum: int,
        is_subset: bool,
        max_steps: int,
        suite_manifest_hash: str,
        game_file_hash: str,
        is_resume: bool,
        stop_event: threading.Event | None,
    ) -> tuple[EpisodeResult, list[V2LevelAttemptRecord], bool, str | None, str]:
        """Run one ``(target, game_id, seed)`` episode.

        Returns ``(episode, new_attempts, halted, halt_reason, last_error_kind)``.
        """
        resume_checkpoint: EpisodeCheckpoint | None = None
        run_id = str(uuid.uuid4())
        if is_resume:
            existing = self._db.get_v2_resume_state(
                batch_id,
                model=target.model,
                thinking=target.effort,
                llm_type=target.llm_type,
                game_id=game_id,
                seed=seed,
            )
            if existing is not None:
                if int(existing.get("is_complete") or 0) == 1 or str(
                    existing.get("status") or ""
                ) == "complete":
                    ep = _episode_from_existing_run(
                        existing,
                        batch_id=batch_id,
                        target=target,
                        game_id=game_id,
                        seed=seed,
                        expected_count=expected_count,
                    )
                    return (ep, [], False, None, "none")
                run_id = str(existing["run_id"])
                resume_checkpoint = existing.get("checkpoint")

        completed_levels: list[dict[str, Any]] = []
        if resume_checkpoint is not None:
            planned_list = [int(i) for i in planned_indices]
            ckpt_planned = [int(i) for i in resume_checkpoint.planned_level_indices]
            done_indices = [
                int(item["level_index"]) for item in resume_checkpoint.completed_levels
            ]
            if (
                bool(resume_checkpoint.is_subset) != bool(is_subset)
                or ckpt_planned != planned_list
                or str(resume_checkpoint.suite_manifest_hash or "")
                != str(suite_manifest_hash or "")
                or str(resume_checkpoint.game_file_hash or "")
                != str(game_file_hash or "")
                or done_indices != planned_list[: len(done_indices)]
            ):
                raise ValueError(
                    f"Cannot resume {game_id!r} (run_id={run_id}): checkpoint does not match "
                    f"current suite/plan/prefix (subset={resume_checkpoint.is_subset}->{is_subset}, "
                    f"planned={ckpt_planned}->{planned_list}, done={done_indices})."
                )
            completed_levels = [dict(item) for item in resume_checkpoint.completed_levels]
        completed_level_indices = {int(item["level_index"]) for item in completed_levels}

        ep_start = EpisodeResult(
            run_id=run_id,
            batch_id=batch_id,
            game_id=game_id,
            seed=seed,
            model=target.model,
            thinking=target.effort,
            llm_type=target.llm_type,
            rules_version=V2_RULES_VERSION,
            suite_manifest_hash=suite_manifest_hash,
            stop_reason="interrupted",
            is_complete=False,
            total_count=expected_count,
            reflection_calls=0,
        )
        sink.on_episode_start(ep_start)

        new_attempts: list[V2LevelAttemptRecord] = []
        latest_checkpoint: EpisodeCheckpoint | None = resume_checkpoint
        stop_reason: V2StopReason | None = None
        halt_reason: str | None = None
        last_error_kind = "none"
        error_message: str | None = None

        for pos, (level_index, puzzle) in enumerate(zip(planned_indices, puzzles)):
            if level_index in completed_level_indices:
                continue
            if stop_event is not None and stop_event.is_set():
                stop_reason = "interrupted"
                break

            ref_steps = int(ref_steps_by_level[level_index])
            prior_outcomes = _outcome_tuples_from_completed(completed_levels)
            has_next = pos + 1 < len(puzzles)
            next_idx = planned_indices[pos + 1] if has_next else level_index + 1

            def _build_ckpt(att: V2LevelAttemptRecord) -> EpisodeCheckpoint:
                updated_completed = [
                    *completed_levels,
                    {
                        "level_index": level_index,
                        "level_id": puzzle.id,
                        "oae_efficiency": att.oae_efficiency,
                        "solved": True,
                        "score_delta": att.score_delta,
                        "steps": att.steps,
                        "reflection_calls": 0,
                        "reset_count": att.reset_count,
                        "duration_ms": att.duration_ms,
                        "input_tokens": att.input_tokens,
                        "output_tokens": att.output_tokens,
                        "cache_read_tokens": att.cache_read_tokens,
                        "cache_creation_tokens": att.cache_creation_tokens,
                        "truncated_turns": att.truncated_turns,
                    },
                ]
                return EpisodeCheckpoint(
                    next_level_index=next_idx,
                    rule_store={},
                    used_reflections=0,
                    completed_levels=updated_completed,
                    planned_level_indices=list(planned_indices),
                    is_subset=is_subset,
                    suite_manifest_hash=suite_manifest_hash,
                    game_file_hash=game_file_hash,
                )

            limit_retries_done = 0
            fallback_backoff_count = 0
            limit_wait_ms_total = 0
            wait_skip_reason = ""
            interrupted_during_wait = False
            allow_wait = self._wait_on_limit and self._max_limit_retries > 0

            outcome = None
            while True:
                if stop_event is not None and stop_event.is_set():
                    interrupted_during_wait = True
                    break

                outcome = run_cli_level(
                    target=target,
                    backend=self._resolve_backend(target.backend),
                    plugin=plugin,
                    puzzle=puzzle,
                    run_id=run_id,
                    batch_id=batch_id,
                    slot=slot,
                    sink=sink,
                    event_bus=self._event_bus,
                    replays_dir=self._replays_dir,
                    logs_dir=self._logs_dir,
                    data_root=self._data_root,
                    repo_root=self._repo_root,
                    stop_event=stop_event,
                    level_index=level_index,
                    levels_total=expected_count,
                    ref_steps=ref_steps,
                    weight_sum=weight_sum,
                    prior_outcomes=prior_outcomes,
                    max_steps=max_steps,
                    checkpoint_builder=_build_ckpt,
                    keep_sandbox=self._keep_sandbox,
                    cold_start_timeout_sec=self._cold_start_timeout_sec,
                    level_wall_clock_cap_sec=self._level_wall_clock_cap_sec,
                    post_terminal_grace_sec=self._post_terminal_grace_sec,
                    defer_persist_on_limit=allow_wait,
                    prior_limit_retries=limit_retries_done,
                    prior_limit_wait_ms=limit_wait_ms_total,
                )
                if (
                    allow_wait
                    and outcome.attempt.terminal == TerminalReason.API_ERROR
                    and outcome.error_kind in ("quota_exhausted", "rate_limited")
                ):
                    now_dt = (
                        self._now_fn()
                        if self._now_fn is not None
                        else datetime.now(timezone.utc)
                    )
                    plan = compute_limit_wait_plan(
                        error_kind=outcome.error_kind,
                        error_message=outcome.error_message,
                        reset_at_epoch_sec=outcome.reset_at_epoch_sec,
                        retry_after_sec=outcome.retry_after_sec,
                        retry_index=limit_retries_done,
                        backoff_index=fallback_backoff_count,
                        max_limit_retries=self._max_limit_retries,
                        max_limit_wait_sec=self._max_limit_wait_sec,
                        reset_buffer_sec=self._reset_buffer_sec,
                        rate_limit_fallback_wait_sec=self._rate_limit_fallback_wait_sec,
                        quota_fallback_wait_sec=self._quota_fallback_wait_sec,
                        now=now_dt,
                    )
                    if plan.should_wait:
                        completed, waited_ms = self._sleep_for_limit(
                            batch_id=batch_id,
                            slot=slot,
                            run_id=run_id,
                            target=target,
                            game_id=game_id,
                            level_id=puzzle.id,
                            error_kind=outcome.error_kind,
                            plan=plan,
                            retry_num=limit_retries_done + 1,
                            stop_event=stop_event,
                        )
                        if not completed:
                            interrupted_during_wait = True
                            break
                        limit_retries_done += 1
                        if plan.source in ("rate_limit_backoff", "quota_fallback"):
                            fallback_backoff_count += 1
                        else:
                            fallback_backoff_count = 0
                        limit_wait_ms_total += waited_ms
                        continue
                    wait_skip_reason = plan.skip_reason

                outcome.commit()
                break

            if interrupted_during_wait or outcome is None:
                stop_reason = "interrupted"
                break

            att = outcome.attempt
            new_attempts.append(att)
            last_error_kind = outcome.error_kind

            if att.passed:
                latest_checkpoint = _build_ckpt(att)
                completed_levels = list(latest_checkpoint.completed_levels)
                completed_level_indices.add(level_index)
                continue

            # Any non-passing level immediately ends this Episode (never launches L2/L3).
            error_message = outcome.error_message or None
            if outcome.policy_violation:
                stop_reason = "policy_violation"
            elif outcome.stop_reason is not None:
                stop_reason = outcome.stop_reason
            elif att.terminal == TerminalReason.OUT_OF_STEPS:
                stop_reason = "level_budget"
            elif att.terminal == TerminalReason.OUT_OF_TIME:
                stop_reason = "level_timeout"
            elif att.terminal == TerminalReason.INTERRUPTED:
                stop_reason = "interrupted"
            elif att.terminal == TerminalReason.API_ERROR:
                stop_reason = "api_error"
            else:
                stop_reason = "cli_exited_early"

            if att.terminal == TerminalReason.API_ERROR and (
                outcome.error_kind in ("quota_exhausted", "auth_failed")
                or (
                    outcome.error_kind == "rate_limited"
                    and "exceeds" in wait_skip_reason
                )
            ):
                detail_parts = [p for p in (wait_skip_reason, outcome.error_message[:160]) if p]
                detail = f": {' | '.join(detail_parts)}" if detail_parts else ""
                halt_reason = f"{outcome.error_kind}{detail}"
            break

        if stop_reason is None:
            stop_reason = "game_won"

        is_complete = (stop_reason in V2_COMPLETE_STOP_REASONS) and (not is_subset)
        final_outcomes = _outcome_tuples_from_completed(completed_levels)
        oae_score = compute_oae_game_score(final_outcomes, weight_sum=weight_sum)
        # Include token/step/duration totals from failed attempt as well as passed levels.
        failed_tail = [a for a in new_attempts if not a.passed]
        episode = EpisodeResult(
            run_id=run_id,
            batch_id=batch_id,
            game_id=game_id,
            seed=seed,
            model=target.model,
            thinking=target.effort,
            llm_type=target.llm_type,
            rules_version=V2_RULES_VERSION,
            suite_manifest_hash=suite_manifest_hash,
            stop_reason=stop_reason,
            is_complete=is_complete,
            oae_score=oae_score,
            passed_count=len(completed_levels),
            total_count=expected_count,
            total_steps=_sum_completed(completed_levels, "steps") + sum(a.steps for a in failed_tail),
            reflection_calls=0,
            duration_ms=_sum_completed(completed_levels, "duration_ms") + sum(a.duration_ms for a in failed_tail),
            input_tokens=_sum_completed(completed_levels, "input_tokens") + sum(a.input_tokens for a in failed_tail),
            output_tokens=_sum_completed(completed_levels, "output_tokens") + sum(a.output_tokens for a in failed_tail),
            cache_read_tokens=_sum_completed(completed_levels, "cache_read_tokens") + sum(a.cache_read_tokens for a in failed_tail),
            cache_creation_tokens=_sum_completed(completed_levels, "cache_creation_tokens") + sum(a.cache_creation_tokens for a in failed_tail),
            truncated_levels=_sum_completed(completed_levels, "truncated_turns") + sum(a.truncated_turns for a in failed_tail),
            attempts=new_attempts,
            checkpoint=latest_checkpoint,
            error_message=error_message,
        )
        sink.on_episode_finished(episode)
        return (episode, new_attempts, halt_reason is not None, halt_reason, last_error_kind)

    def run_batch(
        self,
        *,
        targets: Sequence[CliTarget],
        suite_type: str,
        suite_id: str,
        suite_version: str,
        suite_manifest_hash: str,
        game_file_hashes: Mapping[str, str],
        plugins_by_game: Mapping[str, GamePlugin],
        puzzles_by_game: Mapping[str, Sequence[PuzzleSpec]],
        expected_counts_by_game: Mapping[str, int],
        ref_steps_by_game: Mapping[str, Mapping[int, int]],
        planned_indices_by_game: Mapping[str, Sequence[int]] | None = None,
        is_subset_by_game: Mapping[str, bool] | None = None,
        weight_sum_by_game: Mapping[str, int] | None = None,
        seeds: int = 1,
        max_steps: int = V2_MAX_STEPS_PER_LEVEL,
        stop_event: threading.Event | None = None,
        resume_batch_id: str | None = None,
        cli_args_meta: dict[str, Any] | None = None,
    ) -> CliBatchSummary:
        """Execute a strictly single-instance sequential v2 CLI evaluation batch."""
        self._halted_targets = {}
        target_list = list(targets)
        game_ids = [gid for gid, ps in puzzles_by_game.items() if ps]
        seed_count = max(1, int(seeds))
        is_resume = resume_batch_id is not None
        batch_id = resume_batch_id or uuid.uuid4().hex[:16]
        self._last_batch_id = batch_id

        existing_batch = self._db.get_batch(batch_id) if is_resume else None
        started_at = (
            str(existing_batch["started_at"])
            if (existing_batch and existing_batch.get("started_at"))
            else _utc_now_iso()
        )

        saved_cli_args: dict[str, Any] | None = None
        if not (is_resume and existing_batch is not None):
            saved_cli_args = dict(cli_args_meta or {})
            saved_cli_args.setdefault("targets", [_target_key(t) for t in target_list])
            saved_cli_args.setdefault("seeds", seed_count)
            saved_cli_args.setdefault(
                "level_ids_by_game",
                {gid: [p.id for p in puzzles_by_game[gid]] for gid in game_ids},
            )

        models_meta = [
            {
                "model": t.model,
                "thinking": t.effort,
                "llm_type": t.llm_type,
                "agent": t.agent,
                "backend": t.backend,
            }
            for t in target_list
        ]

        self._db.upsert_batch(
            batch_id,
            suite_type=suite_type,
            suite_id=suite_id,
            games=None if (is_resume and existing_batch is not None) else game_ids,
            models=None if (is_resume and existing_batch is not None) else models_meta,
            status="running",
            started_at=None if (is_resume and existing_batch is not None) else started_at,
            cli_args=saved_cli_args,
        )

        sink = self._db.as_v2_sink(
            suite_type=suite_type,
            suite_id=suite_id,
            suite_version=suite_version,
            game_file_hashes=game_file_hashes,
        )

        total_levels_per_target = sum(len(puzzles_by_game[gid]) for gid in game_ids) * seed_count
        self._event_bus.publish(
            "batch_started",
            {
                "batch_id": batch_id,
                "suite_type": suite_type,
                "suite_id": suite_id,
                "suite_version": suite_version,
                "games": game_ids,
                "models": models_meta,
                "display_concurrency": 1,
                "resumed": is_resume,
                "total_levels": total_levels_per_target,
                "seeds": seed_count,
            },
        )

        stats_list: list[CliModelBatchStats] = []
        interrupted = False
        worker_error: BaseException | None = None

        for target in target_list:
            t_key = _target_key(target)
            ep_results: list[EpisodeResult] = []
            att_results: list[V2LevelAttemptRecord] = []
            target_halted = False
            target_interrupted = False
            consecutive_api_errors = 0

            self._event_bus.publish(
                "slot_assigned",
                {
                    "batch_id": batch_id,
                    "slot": 0,
                    "model": target.model,
                    "thinking": target.effort,
                    "llm_type": target.llm_type,
                    "agent": target.agent,
                },
            )
            self._event_bus.publish(
                "model_started",
                {
                    "batch_id": batch_id,
                    "slot": 0,
                    "model": target.model,
                    "thinking": target.effort,
                    "llm_type": target.llm_type,
                    "agent": target.agent,
                    "games": list(game_ids),
                    "total_levels": total_levels_per_target,
                    "max_weighted_score": 100.0,
                },
            )

            try:
                for game_id in game_ids:
                    if target_halted or target_interrupted:
                        break
                    plugin = plugins_by_game[game_id]
                    puzzles = list(puzzles_by_game[game_id])
                    expected_count = int(expected_counts_by_game.get(game_id, len(puzzles)))
                    planned_indices = list(
                        planned_indices_by_game[game_id]
                        if (planned_indices_by_game and game_id in planned_indices_by_game)
                        else range(1, len(puzzles) + 1)
                    )
                    is_subset = bool(
                        is_subset_by_game.get(game_id, False)
                        if is_subset_by_game
                        else len(puzzles) < expected_count
                    )
                    default_weight = (
                        V2_OFFICIAL_WEIGHT_SUM
                        if suite_type == "official"
                        else oae_weight_sum(expected_count)
                    )
                    weight_sum = int(
                        weight_sum_by_game.get(game_id, default_weight)
                        if weight_sum_by_game
                        else default_weight
                    )
                    ref_map = ref_steps_by_game[game_id]
                    gf_hash = str(game_file_hashes.get(game_id, ""))

                    for seed in range(seed_count):
                        if stop_event is not None and stop_event.is_set():
                            target_interrupted = True
                            interrupted = True
                            break

                        ep, new_atts, halted, halt_reason, _err_kind = self._run_episode(
                            slot=0,
                            sink=sink,
                            target=target,
                            batch_id=batch_id,
                            game_id=game_id,
                            seed=seed,
                            plugin=plugin,
                            puzzles=puzzles,
                            planned_indices=planned_indices,
                            ref_steps_by_level=ref_map,
                            expected_count=expected_count,
                            weight_sum=weight_sum,
                            is_subset=is_subset,
                            max_steps=max_steps,
                            suite_manifest_hash=suite_manifest_hash,
                            game_file_hash=gf_hash,
                            is_resume=is_resume,
                            stop_event=stop_event,
                        )
                        ep_results.append(ep)
                        att_results.extend(new_atts)

                        if ep.stop_reason == "interrupted":
                            target_interrupted = True
                            interrupted = True
                            break

                        if halted and halt_reason:
                            self._halted_targets[t_key] = halt_reason
                            target_halted = True
                            break

                        if ep.stop_reason == "api_error":
                            consecutive_api_errors += 1
                            if (
                                self._max_consecutive_errors > 0
                                and consecutive_api_errors >= self._max_consecutive_errors
                            ):
                                self._halted_targets[t_key] = (
                                    f"consecutive_api_errors "
                                    f"({consecutive_api_errors}/{self._max_consecutive_errors})"
                                )
                                target_halted = True
                                break
                        else:
                            consecutive_api_errors = 0
            except BaseException as exc:  # noqa: BLE001
                worker_error = exc

            stats = _build_model_stats(target, ep_results, att_results, self._model_price_map)
            stats_list.append(stats)

            model_status = (
                "interrupted"
                if target_interrupted
                else ("halted" if target_halted else "complete")
            )
            self._event_bus.publish(
                "model_finished",
                {
                    "batch_id": batch_id,
                    "slot": 0,
                    "model": target.model,
                    "thinking": target.effort,
                    "llm_type": target.llm_type,
                    "agent": target.agent,
                    "status": model_status,
                    "passed_count": stats.passed_count,
                    "completed_count": stats.completed_count,
                    "total_count": stats.total_count,
                    "weighted_score": stats.weighted_score,
                    "max_weighted_score": stats.max_weighted_score,
                    "total_input_tokens": stats.total_input_tokens,
                    "cache_read_tokens": stats.cache_read_tokens,
                    "cache_creation_tokens": stats.cache_creation_tokens,
                    "total_output_tokens": stats.total_output_tokens,
                    "total_tokens": stats.total_tokens,
                    "total_duration_ms": stats.total_duration_ms,
                    "total_steps": stats.total_steps,
                    "input_cost_usd": stats.input_cost_usd,
                    "output_cost_usd": stats.output_cost_usd,
                    "total_cost_usd": stats.total_cost_usd,
                },
            )
            if worker_error is not None:
                break

        ranking = compute_cli_ranking(stats_list)
        if worker_error is not None:
            batch_status = "failed"
        elif interrupted:
            batch_status = "interrupted"
        elif self._halted_targets:
            batch_status = "halted"
        else:
            batch_status = "complete"
        finished_at = _utc_now_iso()

        self._db.upsert_batch(
            batch_id,
            status=batch_status,
            finished_at=finished_at,
            ranking=[asdict(r) for r in ranking],
        )
        self._db.flush()

        finished_payload: dict[str, Any] = {
            "batch_id": batch_id,
            "status": batch_status,
            "interrupted": interrupted,
            "halted_targets": dict(self._halted_targets),
            "ranking": [asdict(r) for r in ranking],
        }
        if worker_error is not None:
            finished_payload["error"] = str(worker_error)
        self._event_bus.publish("batch_finished", finished_payload)

        if worker_error is not None:
            raise worker_error

        return CliBatchSummary(
            batch_id=batch_id,
            status=batch_status,
            interrupted=interrupted,
            suite_type=suite_type,
            suite_id=suite_id,
            games=game_ids,
            seeds=seed_count,
            models=stats_list,
            ranking=ranking,
            started_at=started_at,
            finished_at=finished_at,
        )
