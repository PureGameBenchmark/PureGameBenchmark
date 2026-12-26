"""Eco mode backfill: write assumed full-score runs for untested core games."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import uuid

from puregamebench.core.paths import RuntimePaths
from puregamebench.core.protocol import (
    OPT_IN_ONLY_GAMES,
    TIER_MAX_SCORES,
    effective_rules_version,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.storage.db import BenchmarkDB, agent_label_for_llm_type
from puregamebench.suites.loader import LoadedSuite, load_suite

ECO_ASSUMED_STATUS: str = "eco_assumed"


@dataclass(frozen=True)
class EcoTarget:
    """Model/thinking/llm_type identity eligible for eco full-score backfill."""

    model: str
    thinking: str
    llm_type: str


@dataclass(frozen=True)
class EcoBackfillReport:
    """Summary of eco full-score backfill outcomes."""

    written_games: dict[tuple[str, str, str], list[str]]
    preserved_real_games: dict[tuple[str, str, str], list[str]]

    @property
    def total_written(self) -> int:
        return sum(len(games) for games in self.written_games.values())

    @property
    def total_preserved(self) -> int:
        return sum(len(games) for games in self.preserved_real_games.values())


def load_eco_untested_suite(
    loaded_suite: LoadedSuite,
    paths: RuntimePaths,
    tested_game_ids: Iterable[str],
) -> LoadedSuite | None:
    """Load suite metadata and puzzles for default core games not in ``tested_game_ids``."""
    tested = {str(gid) for gid in tested_game_ids}
    manifest_games = loaded_suite.manifest.get("games")
    if not isinstance(manifest_games, dict):
        return None
    untested_core_ids = sorted(
        str(gid)
        for gid in manifest_games
        if str(gid) not in OPT_IN_ONLY_GAMES and str(gid) not in tested
    )
    if not untested_core_ids:
        return None
    return load_suite(
        loaded_suite.suite_type,  # type: ignore[arg-type]
        paths,
        games=untested_core_ids,
        verify_hash=True,
    )


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def backfill_eco_runs(
    *,
    db: BenchmarkDB,
    batch_id: str,
    eco_suite: LoadedSuite | None,
    registry: GameRegistry,
    targets: Sequence[EcoTarget],
) -> EcoBackfillReport:
    """Insert assumed full-score complete runs for untested core games without overwriting real runs."""
    written_games: dict[tuple[str, str, str], list[str]] = {}
    preserved_real_games: dict[tuple[str, str, str], list[str]] = {}

    if eco_suite is None or not targets:
        return EcoBackfillReport(
            written_games=written_games,
            preserved_real_games=preserved_real_games,
        )

    game_specs: list[tuple[str, int, float, str, str]] = []
    for gid in sorted(eco_suite.puzzles_by_game.keys()):
        puzzles = eco_suite.puzzles_by_game[gid]
        if not puzzles:
            continue
        plugin = registry.get(gid)
        rules_ver = effective_rules_version(plugin.meta.rules_version)
        game_hash = str(eco_suite.game_file_hashes.get(gid, ""))
        total_count = len(puzzles)
        max_score = round(
            float(sum(TIER_MAX_SCORES[p.tier] for p in puzzles)),
            4,
        )
        game_specs.append((gid, total_count, max_score, rules_ver, game_hash))

    if not game_specs:
        return EcoBackfillReport(
            written_games=written_games,
            preserved_real_games=preserved_real_games,
        )

    seen_targets: set[tuple[str, str, str]] = set()
    now_iso = _utc_now_iso()

    for target in targets:
        target_agent = agent_label_for_llm_type(target.llm_type)
        dedupe_key = (target.model, target.thinking, target.llm_type)
        if dedupe_key in seen_targets:
            continue
        seen_targets.add(dedupe_key)
        report_key = (target.model, target.thinking, target_agent)

        for gid, total_count, max_score, rules_ver, game_hash in game_specs:
            existing = db.query_all_runs(
                suite_type=eco_suite.suite_type,
                game_id=gid,
                model=target.model,
                thinking=target.thinking,
                is_complete=True,
            )
            matching_cohort = [
                row
                for row in existing
                if str(row.get("suite_version") or "") == eco_suite.suite_version
                and str(row.get("rules_version") or "") == rules_ver
                and str(row.get("game_file_hash") or "") == game_hash
                and agent_label_for_llm_type(row.get("llm_type")) == target_agent
            ]
            if any(
                str(row.get("status") or "") != ECO_ASSUMED_STATUS
                for row in matching_cohort
            ):
                preserved_real_games.setdefault(report_key, []).append(gid)
                continue

            same_batch_eco = next(
                (
                    row
                    for row in matching_cohort
                    if str(row.get("batch_id") or "") == batch_id
                    and str(row.get("llm_type") or "") == target.llm_type
                    and str(row.get("status") or "") == ECO_ASSUMED_STATUS
                ),
                None,
            )
            run_id = (
                str(same_batch_eco["run_id"])
                if same_batch_eco is not None
                else str(uuid.uuid4())
            )
            db.upsert_run(
                run_id,
                batch_id=batch_id,
                game_id=gid,
                model=target.model,
                llm_type=target.llm_type,
                thinking=target.thinking,
                suite_type=eco_suite.suite_type,
                suite_id=eco_suite.suite_id,
                suite_version=eco_suite.suite_version,
                rules_version=rules_ver,
                game_file_hash=game_hash,
                suite_manifest_hash=eco_suite.manifest_hash,
                expected_count=total_count,
                is_complete=True,
                started_at=now_iso,
                finished_at=now_iso,
                status=ECO_ASSUMED_STATUS,
                passed_count=total_count,
                total_count=total_count,
                weighted_score=max_score,
                max_weighted_score=max_score,
                total_input_tokens=0,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                total_output_tokens=0,
                total_duration_ms=0,
                total_steps=0,
                truncated_levels=0,
            )
            written_games.setdefault(report_key, []).append(gid)

    db.flush()
    return EcoBackfillReport(
        written_games=written_games,
        preserved_real_games=preserved_real_games,
    )
