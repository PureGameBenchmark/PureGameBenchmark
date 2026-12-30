"""Strictly single-instance sequential batch orchestrator for official CLI agents."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any
import uuid

from puregamebench.core.config import compute_token_cost_usd
from puregamebench.core.events import EventBus
from puregamebench.core.orchestrator import (
    BatchSummary,
    ModelBatchStats,
    RankedModel,
)
from puregamebench.core.protocol import (
    TIER_MAX_SCORES,
    GamePlugin,
    LevelLimits,
    PuzzleSpec,
    TerminalReason,
    Tier,
    effective_rules_version,
)
from puregamebench.core.runner import LevelAttemptResult
from puregamebench.storage.db import BenchmarkDB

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

_NON_RESUMABLE_TERMINALS: frozenset[TerminalReason] = frozenset(
    {TerminalReason.API_ERROR, TerminalReason.INTERRUPTED}
)


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _target_key(target: CliTarget) -> str:
    return f"{target.backend}:{target.model}@{target.effort}"


def _dedupe_latest_attempts(
    attempts: Sequence[LevelAttemptResult],
) -> dict[tuple[str, str], LevelAttemptResult]:
    latest: dict[tuple[str, str], LevelAttemptResult] = {}
    for att in attempts:
        latest[(att.game_id, att.level_id)] = att
    return latest


def _attempt_from_db_row(row: Mapping[str, Any]) -> LevelAttemptResult:
    extra: dict[str, Any] = {}
    raw_extra = row.get("extra_metrics_json")
    if isinstance(raw_extra, str) and raw_extra:
        try:
            parsed = json.loads(raw_extra)
            if isinstance(parsed, dict):
                extra = parsed
        except json.JSONDecodeError:
            pass
    return LevelAttemptResult(
        attempt_id=str(row["attempt_id"]),
        run_id=str(row["run_id"]),
        game_id=str(row["game_id"]),
        level_id=str(row["level_id"]),
        puzzle_hash=str(row["puzzle_hash"]),
        tier=row["tier"],
        passed=bool(row["passed"]),
        score=float(row["score"]),
        terminal=TerminalReason(row["terminal"]),
        steps=int(row["steps"]),
        tool_calls=int(row["tool_calls"]),
        chances_used=int(row["chances_used"]),
        input_tokens=int(row["input_tokens"]),
        cache_read_tokens=int(row["cache_read_tokens"]),
        cache_creation_tokens=int(row["cache_creation_tokens"]),
        output_tokens=int(row["output_tokens"]),
        duration_ms=int(row["duration_ms"]),
        truncated_turns=int(row["truncated_turns"]),
        replay_relpath=row.get("replay_relpath"),
        raw_log_relpath=row.get("raw_log_relpath"),
        extra_metrics=extra,
        started_at=str(row.get("started_at") or ""),
        finished_at=str(row.get("finished_at") or ""),
    )


def _summarize_attempts(
    attempts: Sequence[LevelAttemptResult],
    max_weighted_score: float,
) -> dict[str, Any]:
    passed_count = sum(1 for a in attempts if a.passed)
    total_count = len(attempts)
    completed_count = sum(
        1 for a in attempts if a.terminal not in _NON_RESUMABLE_TERMINALS
    )
    weighted_score = round(float(sum(a.score for a in attempts)), 4)
    total_input_tokens = sum(a.input_tokens for a in attempts)
    cache_read_tokens = sum(a.cache_read_tokens for a in attempts)
    cache_creation_tokens = sum(a.cache_creation_tokens for a in attempts)
    total_output_tokens = sum(a.output_tokens for a in attempts)
    total_duration_ms = sum(a.duration_ms for a in attempts)
    total_steps = sum(a.steps for a in attempts)
    truncated_levels = sum(1 for a in attempts if a.truncated_turns > 0)
    return {
        "passed_count": passed_count,
        "completed_count": completed_count,
        "total_count": total_count,
        "weighted_score": weighted_score,
        "max_weighted_score": round(float(max_weighted_score), 4),
        "total_input_tokens": total_input_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_creation_tokens": cache_creation_tokens,
        "total_output_tokens": total_output_tokens,
        "total_duration_ms": total_duration_ms,
        "total_steps": total_steps,
        "truncated_levels": truncated_levels,
    }


def _resolve_limits(
    game_id: str,
    puzzle: PuzzleSpec,
    plugin: GamePlugin,
    limits_by_game: Mapping[str, Any] | None,
) -> LevelLimits:
    if limits_by_game and game_id in limits_by_game:
        entry = limits_by_game[game_id]
        if isinstance(entry, LevelLimits):
            return entry
        if isinstance(entry, Mapping):
            if puzzle.id in entry and isinstance(entry[puzzle.id], LevelLimits):
                return entry[puzzle.id]
            if puzzle.tier in entry and isinstance(entry[puzzle.tier], LevelLimits):
                return entry[puzzle.tier]
    return plugin.meta.default_limits[puzzle.tier]


def compute_cli_ranking(
    stats_by_key: Mapping[tuple[str, str, str], ModelBatchStats],
    targets_by_key: Mapping[tuple[str, str, str], CliTarget],
    *,
    common_level_keys: set[tuple[str, str]] | None = None,
    model_price_map: Mapping[str, tuple[float, float]] | None = None,
) -> list[RankedModel]:
    """Compute #1/#2/#3 ranking grouped strictly by ``(model, thinking, agent)``.

    Unlike ``puregamebench.core.orchestrator.compute_ranking``, this preserves distinct
    ``RankedModel`` rows when Claude Code and Codex evaluate the same ``(model, thinking)``.
    """
    grouped: dict[tuple[str, str, str], list[ModelBatchStats]] = {}
    llm_type_by_key: dict[tuple[str, str, str], str] = {}

    for raw_key, stats in stats_by_key.items():
        target = targets_by_key.get(raw_key)
        model = target.model if target is not None else stats.model
        thinking = target.effort if target is not None else stats.thinking
        llm_type = target.llm_type if target is not None else stats.llm_type
        agent = (
            target.agent
            if target is not None
            else (raw_key[2] if len(raw_key) == 3 and raw_key[2] else agent_label_for_llm_type(llm_type))
        )
        key = (model, thinking, agent)
        grouped.setdefault(key, []).append(stats)
        if llm_type and key not in llm_type_by_key:
            llm_type_by_key[key] = llm_type

    ranked_items: list[RankedModel] = []
    for (model, thinking, agent), group in grouped.items():
        llm_type = llm_type_by_key.get(
            (model, thinking, agent),
            next((g.llm_type for g in group if g.llm_type), ""),
        )
        combined_attempts: list[LevelAttemptResult] = []
        for g in group:
            combined_attempts.extend(g.attempts)

        if combined_attempts:
            latest_map = _dedupe_latest_attempts(combined_attempts)
            completed_map = {
                k: a
                for k, a in latest_map.items()
                if a.terminal not in _NON_RESUMABLE_TERMINALS
            }
            raw_completed_count = len(completed_map)
            total_count = len(latest_map)
            if common_level_keys is not None:
                eval_attempts = [
                    a for k, a in completed_map.items() if k in common_level_keys
                ]
                eval_max_score = round(
                    float(sum(TIER_MAX_SCORES[a.tier] for a in eval_attempts)), 4
                )
            else:
                eval_attempts = list(latest_map.values())
                explicit_max = sum(g.max_weighted_score for g in group)
                eval_max_score = (
                    round(float(explicit_max), 4)
                    if explicit_max > 0
                    else round(
                        float(sum(TIER_MAX_SCORES[a.tier] for a in eval_attempts)), 4
                    )
                )
            agg = _summarize_attempts(eval_attempts, eval_max_score)
            evaluated_count = len(eval_attempts)
            passed_count = agg["passed_count"]
            weighted_score = agg["weighted_score"]
            max_weighted_score = agg["max_weighted_score"]
            total_input_tokens = agg["total_input_tokens"]
            cache_read_tokens = agg["cache_read_tokens"]
            cache_creation_tokens = agg["cache_creation_tokens"]
            total_output_tokens = agg["total_output_tokens"]
            total_duration_ms = agg["total_duration_ms"]
            total_steps = agg["total_steps"]
            truncated_levels = agg["truncated_levels"]
        else:
            passed_count = sum(g.passed_count for g in group)
            total_count = sum(g.total_count for g in group)
            raw_completed = sum(g.completed_count for g in group)
            raw_completed_count = raw_completed if raw_completed > 0 else total_count
            evaluated_count = total_count
            weighted_score = round(float(sum(g.weighted_score for g in group)), 4)
            max_weighted_score = round(
                float(sum(g.max_weighted_score for g in group)), 4
            )
            total_input_tokens = sum(g.total_input_tokens for g in group)
            cache_read_tokens = sum(g.cache_read_tokens for g in group)
            cache_creation_tokens = sum(g.cache_creation_tokens for g in group)
            total_output_tokens = sum(g.total_output_tokens for g in group)
            total_duration_ms = sum(g.total_duration_ms for g in group)
            total_steps = sum(g.total_steps for g in group)
            truncated_levels = sum(g.truncated_levels for g in group)

        total_tokens = total_input_tokens + total_output_tokens
        denom = evaluated_count if evaluated_count > 0 else total_count
        pass_rate = (passed_count / denom) if denom > 0 else 0.0

        in_price = next(
            (g.input_price_per_1m for g in group if g.input_price_per_1m is not None),
            None,
        )
        out_price = next(
            (g.output_price_per_1m for g in group if g.output_price_per_1m is not None),
            None,
        )
        if (in_price is None or out_price is None) and model_price_map:
            mapped = model_price_map.get(model)
            if mapped is not None:
                in_price, out_price = mapped
        in_cost, out_cost, tot_cost = compute_token_cost_usd(
            total_input_tokens, total_output_tokens, in_price, out_price
        )

        ranked_items.append(
            RankedModel(
                rank=0,
                model=model,
                thinking=thinking,
                weighted_score=weighted_score,
                max_weighted_score=max_weighted_score,
                passed_count=passed_count,
                evaluated_count=evaluated_count,
                completed_count=raw_completed_count,
                total_count=total_count,
                pass_rate=pass_rate,
                total_input_tokens=total_input_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_creation_tokens=cache_creation_tokens,
                total_output_tokens=total_output_tokens,
                total_tokens=total_tokens,
                total_duration_ms=total_duration_ms,
                total_steps=total_steps,
                truncated_levels=truncated_levels,
                llm_type=llm_type,
                input_price_per_1m=in_price,
                output_price_per_1m=out_price,
                input_cost_usd=in_cost,
                output_cost_usd=out_cost,
                total_cost_usd=tot_cost,
            )
        )

    has_any_evaluated = any(r.evaluated_count > 0 for r in ranked_items)
    required_common = len(common_level_keys) if common_level_keys is not None else 0

    def _participation_penalty(item: RankedModel) -> int:
        if not has_any_evaluated:
            return 0
        if required_common > 0:
            return 0 if item.evaluated_count >= required_common else 1
        return 0 if item.evaluated_count > 0 else 1

    ranked_items.sort(
        key=lambda r: (
            _participation_penalty(r),
            -round(r.weighted_score, 9),
            r.total_tokens,
            r.total_duration_ms,
            r.total_steps,
            r.model,
            r.thinking,
            agent_label_for_llm_type(r.llm_type),
        )
    )

    prev_key: tuple[int, float, int, int, int] | None = None
    prev_rank = 0
    for idx, item in enumerate(ranked_items, start=1):
        tie_key = (
            _participation_penalty(item),
            round(item.weighted_score, 9),
            item.total_tokens,
            item.total_duration_ms,
            item.total_steps,
        )
        if tie_key == prev_key:
            item.rank = prev_rank
        else:
            item.rank = idx
            prev_rank = idx
            prev_key = tie_key

    return ranked_items


class CliOrchestrator:
    """Strictly single-instance sequential CLI batch orchestrator (zero concurrency)."""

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
        """Interruptibly wait out a quota/rate-limit reset without counting benchmark time."""
        reset_at_iso = (
            plan.reset_at.astimezone(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
            if plan.reset_at is not None
            else ""
        )
        reset_at_local = (
            plan.reset_at.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
            if plan.reset_at is not None
            else "unknown"
        )
        wait_label = format_wait_duration(plan.wait_sec)

        def _publish_wait(phase: str, remaining_sec: float) -> None:
            rem_label = format_wait_duration(remaining_sec)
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
            if phase == "waiting":
                self._event_bus.publish(
                    "turn_completed",
                    {
                        "slot": slot,
                        "action_label": f"WAIT ({error_kind})",
                        "result_summary": (
                            f"Waiting {rem_label} until {reset_at_local} "
                            f"(retry {retry_num}/{self._max_limit_retries}, timer paused)"
                        ),
                    },
                )

        _publish_wait("waiting", plan.wait_sec)
        if self._on_wait_status is not None:
            self._on_wait_status(
                f"[slot {slot}] WAIT {target.backend}:{target.model} {game_id}/{level_id} "
                f"({error_kind}): sleeping {wait_label} until {reset_at_local} "
                f"(source={plan.source}, retry {retry_num}/{self._max_limit_retries}; timer paused)"
            )

        if self._wait_fn is not None:
            completed = bool(self._wait_fn(plan.wait_sec, stop_event))
            waited_ms = int(round(plan.wait_sec * 1000.0)) if completed else 0
        else:
            t_start = time.monotonic()
            deadline = t_start + plan.wait_sec
            last_ui_ping = t_start
            last_log_ping = t_start
            completed = True
            while True:
                now_mono = time.monotonic()
                remaining = deadline - now_mono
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
                after_mono = time.monotonic()
                rem_after = max(0.0, deadline - after_mono)
                if rem_after > 0.0 and after_mono - last_ui_ping >= 30.0:
                    _publish_wait("waiting", rem_after)
                    last_ui_ping = after_mono
                if (
                    self._on_wait_status is not None
                    and rem_after > 0.0
                    and after_mono - last_log_ping >= 300.0
                ):
                    self._on_wait_status(
                        f"[slot {slot}] WAIT {target.backend}:{target.model} {game_id}/{level_id}: "
                        f"{format_wait_duration(rem_after)} remaining until {reset_at_local} (timer paused)"
                    )
                    last_log_ping = after_mono
            waited_ms = max(0, int(round((time.monotonic() - t_start) * 1000.0)))

        if completed:
            _publish_wait("resuming", 0.0)
            if self._on_wait_status is not None:
                self._on_wait_status(
                    f"[slot {slot}] RESUME {target.backend}:{target.model} {game_id}/{level_id} "
                    f"after waiting {format_wait_duration(waited_ms / 1000.0)} "
                    f"(retry {retry_num}/{self._max_limit_retries}; fresh timer)"
                )
        else:
            _publish_wait("interrupted", 0.0)
            if self._on_wait_status is not None:
                self._on_wait_status(
                    f"[slot {slot}] WAIT interrupted for {target.backend}:{target.model} "
                    f"{game_id}/{level_id}"
                )
        return completed, waited_ms

    def _load_resumed_target_stats(
        self,
        *,
        batch_id: str,
        target: CliTarget,
        game_ids: Sequence[str],
        puzzles_by_game: Mapping[str, Sequence[PuzzleSpec]],
    ) -> ModelBatchStats:
        """Hydrate persisted prior attempts for an unstarted resumed target."""
        all_attempts: list[LevelAttemptResult] = []
        total_max_score = 0.0
        for game_id in game_ids:
            puzzles = list(puzzles_by_game.get(game_id, ()))
            latest_by_level_id: dict[str, LevelAttemptResult] = {}
            existing_runs = self._db.query_all_runs(
                batch_id=batch_id,
                game_id=game_id,
                model=target.model,
                thinking=target.effort,
                llm_type=target.llm_type,
            )
            if existing_runs:
                prior_run_id = str(existing_runs[0]["run_id"])
                for row in self._db.query_attempts(run_id=prior_run_id):
                    att = _attempt_from_db_row(row)
                    latest_by_level_id[att.level_id] = att
            tier_weight_by_level: dict[str, float] = {
                p.id: float(TIER_MAX_SCORES[p.tier]) for p in puzzles
            }
            for lid, att in latest_by_level_id.items():
                tier_weight_by_level.setdefault(
                    lid, max(float(TIER_MAX_SCORES.get(att.tier, 0.0)), float(att.score))
                )
            game_max = round(float(sum(tier_weight_by_level.values())), 4)
            if existing_runs:
                game_max = max(
                    game_max, float(existing_runs[0].get("max_weighted_score") or 0.0)
                )
            total_max_score += game_max
            all_attempts.extend(latest_by_level_id.values())

        model_agg = _summarize_attempts(all_attempts, total_max_score)
        price_pair = self._model_price_map.get(target.model)
        in_price = price_pair[0] if price_pair is not None else None
        out_price = price_pair[1] if price_pair is not None else None
        in_cost, out_cost, tot_cost = compute_token_cost_usd(
            model_agg["total_input_tokens"],
            model_agg["total_output_tokens"],
            in_price,
            out_price,
        )
        return ModelBatchStats(
            model=target.model,
            thinking=target.effort,
            llm_type=target.llm_type,
            attempts=all_attempts,
            passed_count=model_agg["passed_count"],
            completed_count=model_agg["completed_count"],
            total_count=model_agg["total_count"],
            weighted_score=model_agg["weighted_score"],
            max_weighted_score=model_agg["max_weighted_score"],
            total_input_tokens=model_agg["total_input_tokens"],
            cache_read_tokens=model_agg["cache_read_tokens"],
            cache_creation_tokens=model_agg["cache_creation_tokens"],
            total_output_tokens=model_agg["total_output_tokens"],
            total_duration_ms=model_agg["total_duration_ms"],
            total_steps=model_agg["total_steps"],
            truncated_levels=model_agg["truncated_levels"],
            input_price_per_1m=in_price,
            output_price_per_1m=out_price,
            input_cost_usd=in_cost,
            output_cost_usd=out_cost,
            total_cost_usd=tot_cost,
        )

    def _run_target_serial(
        self,
        *,
        slot: int,
        target: CliTarget,
        batch_id: str,
        game_ids: list[str],
        plugins_by_game: Mapping[str, GamePlugin],
        puzzles_by_game: Mapping[str, Sequence[PuzzleSpec]],
        expected_counts_by_game: Mapping[str, int],
        limits_by_game: Mapping[str, Any] | None,
        suite_type: str,
        suite_id: str,
        suite_version: str,
        suite_manifest_hash: str,
        game_file_hashes: Mapping[str, str],
        completed_levels: set[tuple[str, str, str, str, str]],
        is_resume: bool,
        stop_event: threading.Event | None,
    ) -> ModelBatchStats:
        backend = self._resolve_backend(target.backend)
        total_levels = sum(len(puzzles_by_game[gid]) for gid in game_ids)

        preloaded_games: list[
            tuple[str | None, list[dict[str, Any]], dict[str, LevelAttemptResult], float]
        ] = []
        seed_attempts: list[LevelAttemptResult] = []
        seed_max_score = 0.0

        for game_id in game_ids:
            puzzles = list(puzzles_by_game[game_id])
            pre_run_id: str | None = None
            pre_existing_runs: list[dict[str, Any]] = []
            pre_latest_by_level_id: dict[str, LevelAttemptResult] = {}

            if is_resume:
                pre_existing_runs = self._db.query_all_runs(
                    batch_id=batch_id,
                    game_id=game_id,
                    model=target.model,
                    thinking=target.effort,
                    llm_type=target.llm_type,
                )
                if pre_existing_runs:
                    pre_run_id = str(pre_existing_runs[0]["run_id"])
                    prior_rows = self._db.query_attempts(run_id=pre_run_id)
                    for row in prior_rows:
                        att = _attempt_from_db_row(row)
                        pre_latest_by_level_id[att.level_id] = att

            tier_weight_by_level: dict[str, float] = {
                p.id: float(TIER_MAX_SCORES[p.tier]) for p in puzzles
            }
            for lid, att in pre_latest_by_level_id.items():
                tier_weight_by_level.setdefault(
                    lid, max(float(TIER_MAX_SCORES.get(att.tier, 0.0)), float(att.score))
                )
            pre_game_max_score = round(float(sum(tier_weight_by_level.values())), 4)
            if pre_existing_runs:
                pre_game_max_score = max(
                    pre_game_max_score,
                    float(pre_existing_runs[0].get("max_weighted_score") or 0.0),
                )
            seed_max_score += pre_game_max_score
            preloaded_games.append(
                (pre_run_id, pre_existing_runs, pre_latest_by_level_id, pre_game_max_score)
            )

            if is_resume and pre_latest_by_level_id:
                planned_ids = {p.id for p in puzzles}
                for att in pre_latest_by_level_id.values():
                    resume_key = (
                        game_id,
                        target.model,
                        target.effort,
                        target.agent,
                        att.level_id,
                    )
                    if att.level_id not in planned_ids or resume_key in completed_levels:
                        seed_attempts.append(att)

        seed_agg = _summarize_attempts(seed_attempts, seed_max_score)

        self._event_bus.publish(
            "slot_assigned",
            {
                "batch_id": batch_id,
                "slot": slot,
                "model": target.model,
                "thinking": target.effort,
                "llm_type": target.llm_type,
                "agent": target.agent,
            },
        )
        model_started_payload: dict[str, Any] = {
            "batch_id": batch_id,
            "slot": slot,
            "model": target.model,
            "thinking": target.effort,
            "llm_type": target.llm_type,
            "agent": target.agent,
            "games": list(game_ids),
            "total_levels": total_levels,
            "max_weighted_score": seed_agg["max_weighted_score"],
        }
        if is_resume and seed_attempts:
            model_started_payload.update(
                {
                    "passed_count": seed_agg["passed_count"],
                    "completed_count": seed_agg["completed_count"],
                    "weighted_score": seed_agg["weighted_score"],
                    "total_input_tokens": seed_agg["total_input_tokens"],
                    "cache_read_tokens": seed_agg["cache_read_tokens"],
                    "cache_creation_tokens": seed_agg["cache_creation_tokens"],
                    "total_output_tokens": seed_agg["total_output_tokens"],
                    "total_duration_ms": seed_agg["total_duration_ms"],
                    "total_steps": seed_agg["total_steps"],
                }
            )
        self._event_bus.publish("model_started", model_started_payload)

        all_attempts: list[LevelAttemptResult] = []
        total_max_score = 0.0
        target_interrupted = False
        target_halted = False
        consecutive_api_errors = 0
        t_key = _target_key(target)

        for game_id, (run_id, existing_runs, latest_by_level_id, game_max_score) in zip(
            game_ids, preloaded_games
        ):
            plugin = plugins_by_game[game_id]
            puzzles = list(puzzles_by_game[game_id])
            planned_count = len(puzzles)
            expected_count = max(
                int(expected_counts_by_game.get(game_id, 0)), planned_count
            )
            run_rules_version = effective_rules_version(plugin.meta.rules_version)
            game_file_hash = str(game_file_hashes.get(game_id, ""))
            total_max_score += game_max_score

            if target_interrupted or target_halted:
                if is_resume and existing_runs:
                    all_attempts.extend(latest_by_level_id.values())
                    continue
                break

            if (
                not (is_resume and existing_runs)
                and stop_event is not None
                and stop_event.is_set()
                and planned_count > 0
            ):
                target_interrupted = True
                break

            if run_id is None:
                run_id = str(uuid.uuid4())

            init_agg = _summarize_attempts(
                list(latest_by_level_id.values()), game_max_score
            )
            self._db.upsert_run(
                run_id,
                batch_id=batch_id,
                game_id=game_id,
                model=target.model,
                llm_type=target.llm_type,
                thinking=target.effort,
                suite_type=suite_type,
                suite_id=suite_id,
                suite_version=suite_version,
                rules_version=run_rules_version,
                game_file_hash=game_file_hash,
                suite_manifest_hash=suite_manifest_hash,
                expected_count=expected_count,
                status="running",
                passed_count=init_agg["passed_count"],
                total_count=init_agg["total_count"],
                weighted_score=init_agg["weighted_score"],
                max_weighted_score=init_agg["max_weighted_score"],
                total_input_tokens=init_agg["total_input_tokens"],
                cache_read_tokens=init_agg["cache_read_tokens"],
                cache_creation_tokens=init_agg["cache_creation_tokens"],
                total_output_tokens=init_agg["total_output_tokens"],
                total_duration_ms=init_agg["total_duration_ms"],
                total_steps=init_agg["total_steps"],
                truncated_levels=init_agg["truncated_levels"],
            )

            game_interrupted = False
            try:
                for idx, puzzle in enumerate(puzzles, start=1):
                    resume_key = (
                        game_id,
                        target.model,
                        target.effort,
                        target.agent,
                        puzzle.id,
                    )
                    if is_resume and resume_key in completed_levels:
                        continue

                    if stop_event is not None and stop_event.is_set():
                        game_interrupted = True
                        target_interrupted = True
                        break

                    limits = _resolve_limits(game_id, puzzle, plugin, limits_by_game)
                    limit_retries_done = 0
                    fallback_backoff_count = 0
                    limit_wait_ms_total = 0
                    wait_skip_reason = ""
                    interrupted_during_wait = False
                    allow_wait = self._wait_on_limit and self._max_limit_retries > 0

                    while True:
                        if stop_event is not None and stop_event.is_set():
                            interrupted_during_wait = True
                            break

                        outcome = run_cli_level(
                            target=target,
                            backend=backend,
                            plugin=plugin,
                            puzzle=puzzle,
                            limits=limits,
                            run_id=run_id,
                            batch_id=batch_id,
                            slot=slot,
                            db=self._db,
                            event_bus=self._event_bus,
                            replays_dir=self._replays_dir,
                            logs_dir=self._logs_dir,
                            data_root=self._data_root,
                            repo_root=self._repo_root,
                            stop_event=stop_event,
                            level_index=idx,
                            levels_total=planned_count,
                            keep_sandbox=self._keep_sandbox,
                            cold_start_timeout_sec=self._cold_start_timeout_sec,
                            post_terminal_grace_sec=self._post_terminal_grace_sec,
                            defer_persist_on_limit=allow_wait,
                            prior_limit_retries=limit_retries_done,
                            prior_limit_wait_ms=limit_wait_ms_total,
                        )
                        res = outcome.result

                        if (
                            allow_wait
                            and res.terminal == TerminalReason.API_ERROR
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

                    if interrupted_during_wait:
                        game_interrupted = True
                        target_interrupted = True
                        break

                    latest_by_level_id[puzzle.id] = res

                    cur_agg = _summarize_attempts(
                        list(latest_by_level_id.values()), game_max_score
                    )
                    self._db.upsert_run(
                        run_id,
                        batch_id=batch_id,
                        game_id=game_id,
                        model=target.model,
                        llm_type=target.llm_type,
                        thinking=target.effort,
                        suite_type=suite_type,
                        suite_id=suite_id,
                        suite_version=suite_version,
                        rules_version=run_rules_version,
                        game_file_hash=game_file_hash,
                        suite_manifest_hash=suite_manifest_hash,
                        expected_count=expected_count,
                        status="running",
                        passed_count=cur_agg["passed_count"],
                        total_count=cur_agg["total_count"],
                        weighted_score=cur_agg["weighted_score"],
                        max_weighted_score=cur_agg["max_weighted_score"],
                        total_input_tokens=cur_agg["total_input_tokens"],
                        cache_read_tokens=cur_agg["cache_read_tokens"],
                        cache_creation_tokens=cur_agg["cache_creation_tokens"],
                        total_output_tokens=cur_agg["total_output_tokens"],
                        total_duration_ms=cur_agg["total_duration_ms"],
                        total_steps=cur_agg["total_steps"],
                        truncated_levels=cur_agg["truncated_levels"],
                    )

                    if res.terminal == TerminalReason.INTERRUPTED:
                        game_interrupted = True
                        target_interrupted = True
                        break

                    # Circuit breaker: immediate halt on quota_exhausted / auth_failed
                    # (or rate_limited whose reset wait exceeded --max-limit-wait-sec).
                    if res.terminal == TerminalReason.API_ERROR and (
                        outcome.error_kind in ("quota_exhausted", "auth_failed")
                        or (
                            outcome.error_kind == "rate_limited"
                            and "exceeds" in wait_skip_reason
                        )
                    ):
                        detail_parts: list[str] = []
                        if wait_skip_reason:
                            detail_parts.append(wait_skip_reason)
                        if outcome.error_message:
                            detail_parts.append(outcome.error_message[:160])
                        detail = f": {' | '.join(detail_parts)}" if detail_parts else ""
                        self._halted_targets[t_key] = f"{outcome.error_kind}{detail}"
                        target_halted = True
                        break

                    # Consecutive API_ERROR counter (0 disables count-based halt).
                    if res.terminal == TerminalReason.API_ERROR:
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
            except BaseException:
                err_agg = _summarize_attempts(
                    list(latest_by_level_id.values()), game_max_score
                )
                self._db.upsert_run(
                    run_id,
                    batch_id=batch_id,
                    game_id=game_id,
                    model=target.model,
                    llm_type=target.llm_type,
                    thinking=target.effort,
                    suite_type=suite_type,
                    suite_id=suite_id,
                    suite_version=suite_version,
                    rules_version=run_rules_version,
                    game_file_hash=game_file_hash,
                    suite_manifest_hash=suite_manifest_hash,
                    expected_count=expected_count,
                    finished_at=_utc_now_iso(),
                    status="failed",
                    passed_count=err_agg["passed_count"],
                    total_count=err_agg["total_count"],
                    weighted_score=err_agg["weighted_score"],
                    max_weighted_score=err_agg["max_weighted_score"],
                    total_input_tokens=err_agg["total_input_tokens"],
                    cache_read_tokens=err_agg["cache_read_tokens"],
                    cache_creation_tokens=err_agg["cache_creation_tokens"],
                    total_output_tokens=err_agg["total_output_tokens"],
                    total_duration_ms=err_agg["total_duration_ms"],
                    total_steps=err_agg["total_steps"],
                    truncated_levels=err_agg["truncated_levels"],
                )
                raise

            final_agg = _summarize_attempts(
                list(latest_by_level_id.values()), game_max_score
            )
            has_interrupted_attempt = any(
                att.terminal == TerminalReason.INTERRUPTED
                for att in latest_by_level_id.values()
            )
            if (
                game_interrupted
                or target_halted
                or len(latest_by_level_id) < planned_count
                or has_interrupted_attempt
            ):
                run_status = "interrupted"
            else:
                run_status = "complete"

            self._db.upsert_run(
                run_id,
                batch_id=batch_id,
                game_id=game_id,
                model=target.model,
                llm_type=target.llm_type,
                thinking=target.effort,
                suite_type=suite_type,
                suite_id=suite_id,
                suite_version=suite_version,
                rules_version=run_rules_version,
                game_file_hash=game_file_hash,
                suite_manifest_hash=suite_manifest_hash,
                expected_count=expected_count,
                finished_at=_utc_now_iso(),
                status=run_status,
                passed_count=final_agg["passed_count"],
                total_count=final_agg["total_count"],
                weighted_score=final_agg["weighted_score"],
                max_weighted_score=final_agg["max_weighted_score"],
                total_input_tokens=final_agg["total_input_tokens"],
                cache_read_tokens=final_agg["cache_read_tokens"],
                cache_creation_tokens=final_agg["cache_creation_tokens"],
                total_output_tokens=final_agg["total_output_tokens"],
                total_duration_ms=final_agg["total_duration_ms"],
                total_steps=final_agg["total_steps"],
                truncated_levels=final_agg["truncated_levels"],
            )

            all_attempts.extend(latest_by_level_id.values())

        model_agg = _summarize_attempts(all_attempts, total_max_score)
        price_pair = self._model_price_map.get(target.model)
        in_price = price_pair[0] if price_pair is not None else None
        out_price = price_pair[1] if price_pair is not None else None
        in_cost, out_cost, tot_cost = compute_token_cost_usd(
            model_agg["total_input_tokens"],
            model_agg["total_output_tokens"],
            in_price,
            out_price,
        )

        stats = ModelBatchStats(
            model=target.model,
            thinking=target.effort,
            llm_type=target.llm_type,
            attempts=all_attempts,
            passed_count=model_agg["passed_count"],
            completed_count=model_agg["completed_count"],
            total_count=model_agg["total_count"],
            weighted_score=model_agg["weighted_score"],
            max_weighted_score=model_agg["max_weighted_score"],
            total_input_tokens=model_agg["total_input_tokens"],
            cache_read_tokens=model_agg["cache_read_tokens"],
            cache_creation_tokens=model_agg["cache_creation_tokens"],
            total_output_tokens=model_agg["total_output_tokens"],
            total_duration_ms=model_agg["total_duration_ms"],
            total_steps=model_agg["total_steps"],
            truncated_levels=model_agg["truncated_levels"],
            input_price_per_1m=in_price,
            output_price_per_1m=out_price,
            input_cost_usd=in_cost,
            output_cost_usd=out_cost,
            total_cost_usd=tot_cost,
        )

        model_status = (
            "interrupted"
            if target_interrupted
            else ("halted" if target_halted else "complete")
        )
        self._event_bus.publish(
            "model_finished",
            {
                "batch_id": batch_id,
                "slot": slot,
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
        return stats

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
        limits_by_game: Mapping[str, Mapping[Tier, LevelLimits]] | None = None,
        stop_event: threading.Event | None = None,
        resume_batch_id: str | None = None,
        cli_args_meta: dict[str, Any] | None = None,
    ) -> BatchSummary:
        """Execute a strictly single-instance sequential CLI evaluation batch."""
        self._halted_targets = {}
        target_list = list(targets)
        game_ids = [gid for gid, ps in puzzles_by_game.items() if ps]
        total_levels_per_target = sum(len(puzzles_by_game[gid]) for gid in game_ids)

        is_resume = resume_batch_id is not None
        batch_id = resume_batch_id or uuid.uuid4().hex[:16]
        self._last_batch_id = batch_id

        existing_batch = self._db.get_batch(batch_id) if is_resume else None
        started_at = (
            str(existing_batch["started_at"])
            if (existing_batch and existing_batch.get("started_at"))
            else _utc_now_iso()
        )

        completed_levels: set[tuple[str, str, str, str, str]] = (
            self._db.get_completed_levels(batch_id, include_agent=True)
            if is_resume
            else set()
        )

        saved_cli_args: dict[str, Any] | None = None
        if not (is_resume and existing_batch is not None):
            saved_cli_args = dict(cli_args_meta or {})
            saved_cli_args.setdefault(
                "targets", [_target_key(t) for t in target_list]
            )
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
            },
        )

        stats_list: list[ModelBatchStats] = []
        stats_by_key: dict[tuple[str, str, str], ModelBatchStats] = {}
        targets_by_key: dict[tuple[str, str, str], CliTarget] = {}
        started_flags: list[bool] = [False] * len(target_list)
        worker_error: BaseException | None = None

        # Strictly single-instance serial execution: outer loop over targets, slot=0 always.
        for idx, target in enumerate(target_list):
            key = (target.model, target.effort, target.agent)
            targets_by_key[key] = target
            if stop_event is not None and stop_event.is_set():
                skipped_stats = (
                    self._load_resumed_target_stats(
                        batch_id=batch_id,
                        target=target,
                        game_ids=game_ids,
                        puzzles_by_game=puzzles_by_game,
                    )
                    if is_resume
                    else ModelBatchStats(
                        model=target.model,
                        thinking=target.effort,
                        llm_type=target.llm_type,
                    )
                )
                stats_list.append(skipped_stats)
                stats_by_key[key] = skipped_stats
                continue

            started_flags[idx] = True
            try:
                stats = self._run_target_serial(
                    slot=0,
                    target=target,
                    batch_id=batch_id,
                    game_ids=game_ids,
                    plugins_by_game=plugins_by_game,
                    puzzles_by_game=puzzles_by_game,
                    expected_counts_by_game=expected_counts_by_game,
                    limits_by_game=limits_by_game,
                    suite_type=suite_type,
                    suite_id=suite_id,
                    suite_version=suite_version,
                    suite_manifest_hash=suite_manifest_hash,
                    game_file_hashes=game_file_hashes,
                    completed_levels=completed_levels,
                    is_resume=is_resume,
                    stop_event=stop_event,
                )
                stats_list.append(stats)
                stats_by_key[key] = stats
            except BaseException as exc:  # noqa: BLE001
                worker_error = exc
                err_stats = (
                    self._load_resumed_target_stats(
                        batch_id=batch_id,
                        target=target,
                        game_ids=game_ids,
                        puzzles_by_game=puzzles_by_game,
                    )
                    if is_resume
                    else ModelBatchStats(
                        model=target.model,
                        thinking=target.effort,
                        llm_type=target.llm_type,
                    )
                )
                stats_list.append(err_stats)
                stats_by_key[key] = err_stats
                break

        # Pad any remaining unstarted targets if an error aborted the loop.
        for idx in range(len(stats_list), len(target_list)):
            target = target_list[idx]
            key = (target.model, target.effort, target.agent)
            targets_by_key[key] = target
            padded_stats = (
                self._load_resumed_target_stats(
                    batch_id=batch_id,
                    target=target,
                    game_ids=game_ids,
                    puzzles_by_game=puzzles_by_game,
                )
                if is_resume
                else ModelBatchStats(
                    model=target.model,
                    thinking=target.effort,
                    llm_type=target.llm_type,
                )
            )
            stats_list.append(padded_stats)
            stats_by_key[key] = padded_stats

        interrupted = (
            bool(stop_event is not None and stop_event.is_set())
            or any(
                att.terminal == TerminalReason.INTERRUPTED
                for s in stats_list
                for att in s.attempts
            )
            or (worker_error is None and any(not flag for flag in started_flags))
        )

        common_level_keys: set[tuple[str, str]] | None = None
        if interrupted:
            started_stats = [
                s
                for s, flag in zip(stats_list, started_flags)
                if flag or (is_resume and s.attempts)
            ]
            if started_stats:
                done_sets: list[set[tuple[str, str]]] = []
                for s in started_stats:
                    latest = _dedupe_latest_attempts(s.attempts)
                    done_sets.append(
                        {
                            k
                            for k, a in latest.items()
                            if a.terminal not in _NON_RESUMABLE_TERMINALS
                        }
                    )
                common_level_keys = set.intersection(*done_sets)
            else:
                common_level_keys = set()

        ranking = compute_cli_ranking(
            stats_by_key,
            targets_by_key,
            common_level_keys=common_level_keys,
            model_price_map=self._model_price_map,
        )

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
            "common_level_keys": (
                [list(k) for k in sorted(common_level_keys)]
                if common_level_keys is not None
                else None
            ),
            "ranking": [asdict(r) for r in ranking],
        }
        if worker_error is not None:
            finished_payload["error"] = str(worker_error)

        self._event_bus.publish("batch_finished", finished_payload)

        if worker_error is not None:
            raise worker_error

        return BatchSummary(
            batch_id=batch_id,
            status=batch_status,
            interrupted=interrupted,
            suite_type=suite_type,
            suite_id=suite_id,
            games=game_ids,
            models=stats_list,
            ranking=ranking,
            common_level_keys=common_level_keys,
            started_at=started_at,
            finished_at=finished_at,
        )
