"""3-LLM concurrent batch orchestrator, tie-breaking ranking, and --resume support."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import threading
from typing import Any
import uuid

from puregamebench.core.config import ModelConfig, compute_token_cost_usd
from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import LLMClient
from puregamebench.core.protocol import (
    TIER_MAX_SCORES,
    GamePlugin,
    PuzzleSpec,
    TerminalReason,
    effective_rules_version,
)
from puregamebench.core.runner import LevelAttemptResult, run_level
from puregamebench.storage.db import BenchmarkDB

_NON_RESUMABLE_TERMINALS = frozenset(
    {TerminalReason.API_ERROR, TerminalReason.INTERRUPTED}
)


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


@dataclass
class SuiteMeta:
    """Suite identification and provenance metadata recorded per batch/run."""

    suite_type: str = "official"
    suite_id: str = ""
    suite_version: str = ""
    manifest_hash: str = ""
    game_file_hashes: dict[str, str] = field(default_factory=dict)
    # Full (unfiltered) puzzle count per game in the loaded suite; drives run completeness.
    expected_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class ModelBatchStats:
    """Aggregated batch execution metrics and per-level attempts for one (model, thinking)."""

    model: str
    thinking: str = "none"
    llm_type: str = ""
    attempts: list[LevelAttemptResult] = field(default_factory=list)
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
class RankedModel:
    """Final ranked leaderboard entry for one (model, thinking) identity."""

    rank: int
    model: str
    thinking: str
    weighted_score: float
    max_weighted_score: float
    passed_count: int
    evaluated_count: int
    completed_count: int
    total_count: int
    pass_rate: float
    total_input_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    total_output_tokens: int
    total_tokens: int
    total_duration_ms: int
    total_steps: int
    truncated_levels: int
    llm_type: str = ""
    input_price_per_1m: float | None = None
    output_price_per_1m: float | None = None
    input_cost_usd: float | None = None
    output_cost_usd: float | None = None
    total_cost_usd: float | None = None


@dataclass
class BatchSummary:
    """Summary returned by Orchestrator.run_batch."""

    batch_id: str
    status: str
    interrupted: bool
    suite_type: str
    suite_id: str
    games: list[str]
    models: list[ModelBatchStats]
    ranking: list[RankedModel]
    common_level_keys: set[tuple[str, str]] | None = None
    started_at: str = ""
    finished_at: str = ""


def _full_suite_counts(explicit: Any, puzzles_by_game: Any) -> dict[str, int]:
    if explicit:
        return {str(k): int(v) for k, v in dict(explicit).items()}
    if puzzles_by_game:
        return {str(gid): len(ps) for gid, ps in dict(puzzles_by_game).items()}
    return {}


def _extract_suite_meta(raw: SuiteMeta | Mapping[str, Any] | object | None) -> SuiteMeta:
    if raw is None:
        return SuiteMeta()
    if isinstance(raw, SuiteMeta):
        return raw
    if isinstance(raw, Mapping):
        return SuiteMeta(
            suite_type=str(raw.get("suite_type") or "official"),
            suite_id=str(raw.get("suite_id") or ""),
            suite_version=str(raw.get("suite_version") or ""),
            manifest_hash=str(raw.get("manifest_hash") or ""),
            game_file_hashes=dict(raw.get("game_file_hashes") or {}),
            expected_counts=_full_suite_counts(
                raw.get("expected_counts"), raw.get("puzzles_by_game")
            ),
        )
    return SuiteMeta(
        suite_type=str(getattr(raw, "suite_type", "") or "official"),
        suite_id=str(getattr(raw, "suite_id", "") or ""),
        suite_version=str(getattr(raw, "suite_version", "") or ""),
        manifest_hash=str(getattr(raw, "manifest_hash", "") or ""),
        game_file_hashes=dict(getattr(raw, "game_file_hashes", None) or {}),
        expected_counts=_full_suite_counts(
            getattr(raw, "expected_counts", None), getattr(raw, "puzzles_by_game", None)
        ),
    )


def _dedupe_latest_attempts(
    attempts: Sequence[LevelAttemptResult],
) -> dict[tuple[str, str], LevelAttemptResult]:
    latest: dict[tuple[str, str], LevelAttemptResult] = {}
    for att in attempts:
        latest[(att.game_id, att.level_id)] = att
    return latest


def _attempt_from_db_row(row: dict[str, Any]) -> LevelAttemptResult:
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


def compute_ranking(
    entries: list[ModelBatchStats],
    common_level_keys: set[tuple[str, str]] | None = None,
) -> list[RankedModel]:
    """Compute #1/#2/#3 ranking grouped by (model, thinking) with efficiency tie-breakers."""
    grouped: dict[tuple[str, str], list[ModelBatchStats]] = {}
    for entry in entries:
        grouped.setdefault((entry.model, entry.thinking), []).append(entry)

    ranked_items: list[RankedModel] = []
    for (model, thinking), group in grouped.items():
        llm_type = next((g.llm_type for g in group if g.llm_type), "")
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
            max_weighted_score = round(float(sum(g.max_weighted_score for g in group)), 4)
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
        in_price = next((g.input_price_per_1m for g in group if g.input_price_per_1m is not None), None)
        out_price = next((g.output_price_per_1m for g in group if g.output_price_per_1m is not None), None)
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


class Orchestrator:
    """Concurrent 1..N model batch coordinator with slot assignment and SQLite persistence."""

    def __init__(
        self,
        db: BenchmarkDB,
        event_bus: EventBus,
        logs_dir: Path | str,
        replays_dir: Path | str,
        *,
        client_factory: Callable[[ModelConfig], Any] = LLMClient,
        data_dir: Path | str | None = None,
    ) -> None:
        self._db = db
        self._event_bus = event_bus
        self._logs_dir = Path(logs_dir)
        self._replays_dir = Path(replays_dir)
        self._client_factory = client_factory
        self._data_dir = Path(data_dir) if data_dir is not None else None
        self.last_batch_id: str | None = None

    def _run_model_worker(
        self,
        *,
        slot: int,
        model_cfg: ModelConfig,
        batch_id: str,
        game_items: list[tuple[GamePlugin, list[PuzzleSpec]]],
        meta: SuiteMeta,
        completed_levels: set[tuple[str, str, str, str]],
        is_resume: bool,
        stop_event: threading.Event | None,
    ) -> ModelBatchStats:
        total_levels = sum(len(puzzles) for _, puzzles in game_items)
        game_ids = [plugin.meta.id for plugin, _ in game_items]

        preloaded_games: list[
            tuple[str | None, list[dict[str, Any]], dict[str, LevelAttemptResult], float]
        ] = []
        seed_attempts: list[LevelAttemptResult] = []
        seed_max_score = 0.0
        for plugin, puzzles in game_items:
            game_id = plugin.meta.id
            pre_run_id: str | None = None
            pre_existing_runs: list[dict[str, Any]] = []
            pre_latest_by_level_id: dict[str, LevelAttemptResult] = {}
            if is_resume:
                pre_existing_runs = self._db.query_all_runs(
                    batch_id=batch_id,
                    game_id=game_id,
                    model=model_cfg.llm_model,
                    thinking=model_cfg.thinking,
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
                        model_cfg.llm_model,
                        model_cfg.thinking,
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
                "model": model_cfg.llm_model,
                "thinking": model_cfg.thinking,
                "llm_type": model_cfg.llm_type,
            },
        )
        model_started_payload: dict[str, Any] = {
            "batch_id": batch_id,
            "slot": slot,
            "model": model_cfg.llm_model,
            "thinking": model_cfg.thinking,
            "llm_type": model_cfg.llm_type,
            "games": game_ids,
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

        client = self._client_factory(model_cfg)
        all_attempts: list[LevelAttemptResult] = []
        total_max_score = 0.0
        model_interrupted = False

        for (plugin, puzzles), (
            run_id,
            existing_runs,
            latest_by_level_id,
            game_max_score,
        ) in zip(game_items, preloaded_games):
            game_id = plugin.meta.id
            # planned_count: levels selected for this invocation (may be a --tier/--levels subset).
            # expected_count: the game's FULL suite size; a run is only is_complete when it covers all.
            planned_count = len(puzzles)
            expected_count = max(meta.expected_counts.get(game_id, 0), planned_count)

            run_rules_version = effective_rules_version(plugin.meta.rules_version)
            total_max_score += game_max_score

            if model_interrupted:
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
                model_interrupted = True
                break

            if run_id is None:
                run_id = str(uuid.uuid4())

            game_file_hash = meta.game_file_hashes.get(game_id, "")
            init_agg = _summarize_attempts(
                list(latest_by_level_id.values()), game_max_score
            )
            self._db.upsert_run(
                run_id,
                batch_id=batch_id,
                game_id=game_id,
                model=model_cfg.llm_model,
                llm_type=model_cfg.llm_type,
                thinking=model_cfg.thinking,
                suite_type=meta.suite_type,
                suite_id=meta.suite_id,
                suite_version=meta.suite_version,
                rules_version=run_rules_version,
                game_file_hash=game_file_hash,
                suite_manifest_hash=meta.manifest_hash,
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
                        model_cfg.llm_model,
                        model_cfg.thinking,
                        puzzle.id,
                    )
                    if is_resume and resume_key in completed_levels:
                        continue

                    if stop_event is not None and stop_event.is_set():
                        game_interrupted = True
                        model_interrupted = True
                        break

                    limits = plugin.meta.default_limits[puzzle.tier]
                    res = run_level(
                        plugin=plugin,
                        puzzle=puzzle,
                        client=client,
                        limits=limits,
                        event_bus=self._event_bus,
                        slot=slot,
                        run_id=run_id,
                        logs_dir=self._logs_dir,
                        replays_dir=self._replays_dir,
                        db=self._db,
                        stop_event=stop_event,
                        batch_id=batch_id,
                        level_index=idx,
                        levels_total=planned_count,
                        data_dir=self._data_dir,
                    )
                    latest_by_level_id[puzzle.id] = res

                    cur_agg = _summarize_attempts(
                        list(latest_by_level_id.values()), game_max_score
                    )
                    self._db.upsert_run(
                        run_id,
                        batch_id=batch_id,
                        game_id=game_id,
                        model=model_cfg.llm_model,
                        llm_type=model_cfg.llm_type,
                        thinking=model_cfg.thinking,
                        suite_type=meta.suite_type,
                        suite_id=meta.suite_id,
                        suite_version=meta.suite_version,
                        rules_version=run_rules_version,
                        game_file_hash=game_file_hash,
                        suite_manifest_hash=meta.manifest_hash,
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
                        model_interrupted = True
                        break
            except BaseException:
                err_agg = _summarize_attempts(
                    list(latest_by_level_id.values()), game_max_score
                )
                self._db.upsert_run(
                    run_id,
                    batch_id=batch_id,
                    game_id=game_id,
                    model=model_cfg.llm_model,
                    llm_type=model_cfg.llm_type,
                    thinking=model_cfg.thinking,
                    suite_type=meta.suite_type,
                    suite_id=meta.suite_id,
                    suite_version=meta.suite_version,
                    rules_version=run_rules_version,
                    game_file_hash=game_file_hash,
                    suite_manifest_hash=meta.manifest_hash,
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
                model=model_cfg.llm_model,
                llm_type=model_cfg.llm_type,
                thinking=model_cfg.thinking,
                suite_type=meta.suite_type,
                suite_id=meta.suite_id,
                suite_version=meta.suite_version,
                rules_version=run_rules_version,
                game_file_hash=game_file_hash,
                suite_manifest_hash=meta.manifest_hash,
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
        m_in_cost, m_out_cost, m_tot_cost = compute_token_cost_usd(
            model_agg["total_input_tokens"],
            model_agg["total_output_tokens"],
            model_cfg.input_price_per_1m,
            model_cfg.output_price_per_1m,
        )
        stats = ModelBatchStats(
            model=model_cfg.llm_model,
            thinking=model_cfg.thinking,
            llm_type=model_cfg.llm_type,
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
            input_price_per_1m=model_cfg.input_price_per_1m,
            output_price_per_1m=model_cfg.output_price_per_1m,
            input_cost_usd=m_in_cost,
            output_cost_usd=m_out_cost,
            total_cost_usd=m_tot_cost,
        )

        self._event_bus.publish(
            "model_finished",
            {
                "batch_id": batch_id,
                "slot": slot,
                "model": model_cfg.llm_model,
                "thinking": model_cfg.thinking,
                "llm_type": model_cfg.llm_type,
                "status": "interrupted" if model_interrupted else "complete",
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
        models: Sequence[ModelConfig],
        games_and_puzzles: Sequence[tuple[GamePlugin, Sequence[PuzzleSpec]]],
        suite_meta: SuiteMeta | Mapping[str, Any] | object | None = None,
        display_concurrency: int = 3,
        resume_batch_id: str | None = None,
        stop_event: threading.Event | None = None,
        cli_args_extra: Mapping[str, Any] | None = None,
    ) -> BatchSummary:
        """Execute a batch across 1..N models with bounded display slots and ranking."""
        meta = _extract_suite_meta(suite_meta)
        game_items: list[tuple[GamePlugin, list[PuzzleSpec]]] = [
            (plugin, list(puzzles)) for plugin, puzzles in games_and_puzzles
        ]
        model_list = list(models)
        game_ids = [plugin.meta.id for plugin, _ in game_items]
        total_levels_per_model = sum(len(puzzles) for _, puzzles in game_items)

        is_resume = resume_batch_id is not None
        batch_id = resume_batch_id or uuid.uuid4().hex[:16]
        self.last_batch_id = batch_id
        existing_batch = self._db.get_batch(batch_id) if is_resume else None
        started_at = (
            str(existing_batch["started_at"])
            if (existing_batch and existing_batch.get("started_at"))
            else _utc_now_iso()
        )

        completed_levels: set[tuple[str, str, str, str]] = (
            self._db.get_completed_levels(batch_id) if is_resume else set()
        )

        saved_cli_args: dict[str, Any] | None = None
        if not is_resume:
            saved_cli_args = {
                "level_ids_by_game": {
                    plugin.meta.id: [p.id for p in puzzles]
                    for plugin, puzzles in game_items
                }
            }
            if cli_args_extra:
                saved_cli_args.update(cli_args_extra)
        self._db.upsert_batch(
            batch_id,
            suite_type=meta.suite_type,
            suite_id=meta.suite_id,
            games=None if (is_resume and existing_batch is not None) else game_ids,
            models=(
                None
                if (is_resume and existing_batch is not None)
                else [
                    {
                        "model": m.llm_model,
                        "thinking": m.thinking,
                        "llm_type": m.llm_type,
                    }
                    for m in model_list
                ]
            ),
            status="running",
            started_at=None if (is_resume and existing_batch is not None) else started_at,
            cli_args=saved_cli_args,
        )

        self._event_bus.publish(
            "batch_started",
            {
                "batch_id": batch_id,
                "suite_type": meta.suite_type,
                "suite_id": meta.suite_id,
                "suite_version": meta.suite_version,
                "games": game_ids,
                "models": [
                    {
                        "model": m.llm_model,
                        "thinking": m.thinking,
                        "llm_type": m.llm_type,
                    }
                    for m in model_list
                ],
                "display_concurrency": display_concurrency,
                "resumed": is_resume,
                "total_levels": total_levels_per_model,
            },
        )

        results_by_idx: list[ModelBatchStats | None] = [None] * len(model_list)
        started_flags: list[bool] = [False] * len(model_list)
        worker_errors: list[BaseException] = []
        err_lock = threading.Lock()

        if model_list:
            worker_count = max(1, min(display_concurrency, len(model_list)))
            work_queue: queue.Queue[tuple[int, ModelConfig]] = queue.Queue()
            for idx, cfg in enumerate(model_list):
                work_queue.put((idx, cfg))

            def _worker(slot_id: int) -> None:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        break
                    try:
                        idx, cfg = work_queue.get_nowait()
                    except queue.Empty:
                        break
                    if stop_event is not None and stop_event.is_set():
                        break
                    started_flags[idx] = True
                    try:
                        stats = self._run_model_worker(
                            slot=slot_id,
                            model_cfg=cfg,
                            batch_id=batch_id,
                            game_items=game_items,
                            meta=meta,
                            completed_levels=completed_levels,
                            is_resume=is_resume,
                            stop_event=stop_event,
                        )
                        results_by_idx[idx] = stats
                    except BaseException as exc:  # noqa: BLE001
                        with err_lock:
                            worker_errors.append(exc)
                        break

            threads = [
                threading.Thread(
                    target=_worker,
                    args=(slot_id,),
                    name=f"pgb-slot-{slot_id}",
                    daemon=True,
                )
                for slot_id in range(worker_count)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        stats_list: list[ModelBatchStats] = []
        for idx, cfg in enumerate(model_list):
            res = results_by_idx[idx]
            if res is None:
                res = ModelBatchStats(
                    model=cfg.llm_model,
                    thinking=cfg.thinking,
                    llm_type=cfg.llm_type,
                )
            stats_list.append(res)

        has_worker_errors = bool(worker_errors)
        interrupted = (
            bool(stop_event is not None and stop_event.is_set())
            or any(
                att.terminal == TerminalReason.INTERRUPTED
                for s in stats_list
                for att in s.attempts
            )
            or (not has_worker_errors and any(not flag for flag in started_flags))
        )

        common_level_keys: set[tuple[str, str]] | None = None
        if interrupted:
            started_stats = [
                s for s, flag in zip(stats_list, started_flags) if flag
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

        ranking = compute_ranking(stats_list, common_level_keys=common_level_keys)
        if has_worker_errors:
            batch_status = "failed"
        elif interrupted:
            batch_status = "interrupted"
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
            "common_level_keys": (
                [list(k) for k in sorted(common_level_keys)]
                if common_level_keys is not None
                else None
            ),
            "ranking": [asdict(r) for r in ranking],
        }
        if has_worker_errors:
            finished_payload["error"] = str(worker_errors[0])

        self._event_bus.publish("batch_finished", finished_payload)

        if worker_errors:
            raise worker_errors[0]

        return BatchSummary(
            batch_id=batch_id,
            status=batch_status,
            interrupted=interrupted,
            suite_type=meta.suite_type,
            suite_id=meta.suite_id,
            games=game_ids,
            models=stats_list,
            ranking=ranking,
            common_level_keys=common_level_keys,
            started_at=started_at,
            finished_at=finished_at,
        )
