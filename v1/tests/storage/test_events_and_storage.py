"""Unit tests for EventBus, BenchmarkDB (WAL), RawTrajectoryWriter, and atomic replay."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from types import SimpleNamespace
import pytest

from puregamebench.core.events import DEFAULT_COALESCE_TYPES, Event, EventBus
from puregamebench.core.protocol import TerminalReason
from puregamebench.storage import (
    DEFAULT_EXCERPT_LIMIT,
    BenchmarkDB,
    RawTrajectoryWriter,
    read_replay,
    truncate_excerpt,
    write_replay_atomic,
)


# ---------------------------------------------------------------------------
# EventBus tests (Review Focus #3: backpressure isolation & coalescing)
# ---------------------------------------------------------------------------


def test_event_bus_stalled_subscriber_does_not_block_and_preserves_critical_events() -> None:
    """500 token_delta + 1 level_finished into stalled maxsize=4 sub: non-blocking & critical kept."""
    bus = EventBus()
    slow_sub = bus.subscribe(maxsize=4)
    fast_sub = bus.subscribe(maxsize=1024)

    start = time.monotonic()
    for i in range(500):
        bus.publish("token_delta", {"slot": 0, "delta": f"tok-{i}"})
    bus.publish("level_finished", {"slot": 0, "level_id": "sokoban-easy-01", "passed": True})
    elapsed = time.monotonic() - start

    assert elapsed < 0.1
    assert slow_sub.qsize() <= 4
    assert slow_sub.dropped_count >= 497

    slow_events = slow_sub.drain()
    assert len(slow_events) <= 4
    assert any(
        ev.type == "level_finished" and ev.payload["level_id"] == "sokoban-easy-01"
        for ev in slow_events
    )
    # Sequence numbers remain strictly increasing even after coalescing
    assert [ev.seq for ev in slow_events] == sorted(ev.seq for ev in slow_events)
    assert all(isinstance(ev, Event) and ev.ts_ms > 0 for ev in slow_events)

    # Fast subscriber isolated from slow subscriber: receives all 501 events
    fast_events = fast_sub.drain()
    assert len(fast_events) == 501
    assert fast_events[0].seq == 1
    assert fast_events[-1].seq == 501
    assert fast_events[-1].type == "level_finished"

    bus.close()


def test_event_bus_coalesces_matching_slot_and_overflows_multiple_criticals() -> None:
    """Coalesce targets matching (type, slot) first; critical overflow preserves all criticals."""
    bus = EventBus()
    sub = bus.subscribe(maxsize=4, coalesce_types=DEFAULT_COALESCE_TYPES)

    # Fill queue with mixed slots and critical events
    bus.publish("level_started", {"slot": 0})
    bus.publish("token_delta", {"slot": 0, "delta": "old-0"})
    bus.publish("token_counts", {"slot": 1, "in": 10})
    bus.publish("turn_completed", {"slot": 0, "turn": 1})

    # Another token_delta for slot=0 should evict the stale (token_delta, slot=0), keeping slot=1
    bus.publish("token_delta", {"slot": 0, "delta": "new-0"})
    assert sub.dropped_count == 1
    assert sub.qsize() == 4

    # Multiple additional critical events should evict coalescable entries first, then overflow safely
    bus.publish("turn_completed", {"slot": 0, "turn": 2})
    bus.publish("level_finished", {"slot": 0, "passed": True})
    bus.publish("batch_finished", {"ranking": []})
    bus.publish("model_finished", {"slot": 0})

    drained = sub.drain()
    types_and_slots = [(e.type, e.payload.get("slot"), e.payload.get("turn")) for e in drained]
    assert ("level_started", 0, None) in types_and_slots
    assert ("turn_completed", 0, 1) in types_and_slots
    assert ("turn_completed", 0, 2) in types_and_slots
    assert ("level_finished", 0, None) in types_and_slots
    assert ("batch_finished", None, None) in types_and_slots
    assert ("model_finished", 0, None) in types_and_slots
    assert [e.seq for e in drained] == sorted(e.seq for e in drained)

    bus.close()


def test_event_bus_close_unblocks_waiting_subscriber_after_drain() -> None:
    """Closing the bus wakes waiting subscribers after they consume remaining events."""
    bus = EventBus()
    sub = bus.subscribe(maxsize=16)
    seen: list[str] = []

    def consumer() -> None:
        for ev in sub:
            seen.append(ev.type)

    t = threading.Thread(target=consumer)
    t.start()

    bus.publish("batch_started", {"batch_id": "b1"})
    bus.publish("batch_finished", {"batch_id": "b1"})
    bus.close()
    t.join(timeout=2.0)

    assert not t.is_alive()
    assert seen == ["batch_started", "batch_finished"]
    assert sub.get(timeout=0.05) is None
    assert sub.closed is True


def test_event_bus_multithread_publish_monotonic_seq() -> None:
    """Concurrent publishers produce strictly unique, monotonic sequence numbers."""
    bus = EventBus()
    sub = bus.subscribe(maxsize=500)

    def worker(slot: int) -> None:
        for idx in range(50):
            bus.publish("turn_completed", {"slot": slot, "idx": idx})

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, s) for s in range(4)]
        for f in futures:
            f.result()

    events = sub.drain()
    assert len(events) == 200
    assert [e.seq for e in events] == list(range(1, 201))
    bus.close()


# ---------------------------------------------------------------------------
# Atomic replay & RawTrajectoryWriter tests
# ---------------------------------------------------------------------------


def test_truncate_excerpt_and_write_replay_atomic_success(tmp_path: Path) -> None:
    """write_replay_atomic truncates 2000-char excerpts and writes valid JSON without .tmp residue."""
    replays_dir = tmp_path / "replays"
    long_text = "x" * 2500
    long_reason = "r" * 2400
    original = {
        "attempt_id": "att-123",
        "puzzle_hash": "hash-abc",
        "secret_truth": {"mines": [[0, 1]]},
        "snapshot": {"schema_version": 1, "game_id": "minesweeper", "state": {}},
        "turns": [
            {
                "turn_idx": 1,
                "t_start_ms": 0,
                "t_end_ms": 120,
                "action_label": "reveal(0,0)",
                "tool_calls": [{"name": "reveal", "input": {"cells": [[0, 0]]}}],
                "result_summary": "revealed 1 cell",
                "assistant_text_excerpt": long_text,
                "reasoning_excerpt": long_reason,
                "input_tokens": 100,
                "output_tokens": 20,
                "truncated_before_turn": 0,
                "frames": [],
            }
        ],
    }

    out_path = write_replay_atomic(replays_dir, "att-123", original)
    assert out_path == replays_dir / "att-123.json"
    assert out_path.is_file()
    assert [p.name for p in replays_dir.iterdir()] == ["att-123.json"]

    # Must not mutate caller dict
    assert len(original["turns"][0]["assistant_text_excerpt"]) == 2500
    assert len(original["turns"][0]["reasoning_excerpt"]) == 2400

    loaded = read_replay(replays_dir, "att-123")
    assert loaded["puzzle_hash"] == "hash-abc"
    assert len(loaded["turns"][0]["assistant_text_excerpt"]) == DEFAULT_EXCERPT_LIMIT == 2000
    assert len(loaded["turns"][0]["reasoning_excerpt"]) == 2000
    assert truncate_excerpt(None) == ""
    assert truncate_excerpt("abc", 2000) == "abc"


def test_write_replay_atomic_failure_leaves_no_partial_or_tmp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure during os.replace or JSON serialization leaves zero .json or .tmp files."""
    replays_dir = tmp_path / "replays"

    def fail_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("simulated disk error")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated disk error"):
        write_replay_atomic(replays_dir, "att-fail", {"puzzle_hash": "h1", "turns": []})

    assert list(replays_dir.iterdir()) == []

    monkeypatch.undo()
    with pytest.raises(TypeError):
        write_replay_atomic(replays_dir, "att-bad-json", {"bad": object()})

    assert list(replays_dir.iterdir()) == []


def test_raw_trajectory_writer_jsonl(tmp_path: Path) -> None:
    """RawTrajectoryWriter writes full messages, native reasoning, tools, and truncation records."""
    log_path = tmp_path / "logs" / "att-xyz.jsonl"
    fake_resp = SimpleNamespace(
        tool_calls=[SimpleNamespace(id="tc-1", name="move", input={"moves": "RR"})],
        text="moving right",
        reasoning_excerpt="thinking...",
        stop_reason="tool_use",
        input_tokens=150,
        output_tokens=25,
        cache_read_tokens=100,
        cache_creation_tokens=10,
        raw_assistant_message={
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "deep", "signature": "sig1"}],
        },
    )

    with RawTrajectoryWriter(log_path) as writer:
        writer.log_truncation(
            truncated_turns=2,
            total_truncated_turns=2,
            est_tokens_before=520_000,
            est_tokens_after=460_000,
        )
        writer.log_turn(
            messages=[{"role": "user", "content": "start"}],
            tools=[{"name": "move"}],
            response=fake_resp,
            turn_idx=1,
            truncated_turns=2,
        )

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["record_type"] == "truncation"
    assert lines[0]["truncated_turns"] == 2
    assert lines[1]["record_type"] == "turn"
    assert lines[1]["turn"] == 1
    assert lines[1]["truncated_turns"] == 2
    assert lines[1]["request"]["messages"] == [{"role": "user", "content": "start"}]
    assert lines[1]["response"]["cache_read_tokens"] == 100
    assert lines[1]["response"]["raw_assistant_message"]["content"][0]["signature"] == "sig1"


# ---------------------------------------------------------------------------
# BenchmarkDB tests (WAL, schema, concurrency, completeness, leaderboard, resume)
# ---------------------------------------------------------------------------


def test_benchmark_db_schema_wal_and_concurrent_writes(tmp_path: Path) -> None:
    """WAL mode, schema_meta v2, exact 4 tables, and 3-thread concurrent writes of 60 attempts."""
    db_path = tmp_path / "data" / "benchmark.db"
    with BenchmarkDB(db_path) as db:
        assert db.get_schema_version() == 2

        db.upsert_batch(
            "batch-1",
            suite_type="official",
            suite_id="v0.1",
            games=["sokoban"],
            models=[{"model": "m1", "thinking": "none"}],
            status="running",
            started_at="2026-12-05T00:00:00Z",
        )
        for slot in range(3):
            db.upsert_run(
                f"run-{slot}",
                batch_id="batch-1",
                game_id="sokoban",
                model=f"model-{slot}",
                llm_type="openai_completion",
                thinking="none",
                suite_type="official",
                suite_id="v0.1",
                suite_version="v0.1",
                rules_version="1.0",
                game_file_hash="gfh-1",
                suite_manifest_hash="smh-1",
                expected_count=20,
                started_at="2026-12-05T00:00:01Z",
                status="running",
            )
        db.flush()

        def write_worker(slot: int) -> None:
            for idx in range(20):
                db.record_attempt(
                    f"att-{slot}-{idx}",
                    run_id=f"run-{slot}",
                    game_id="sokoban",
                    level_id=f"sokoban-easy-{idx:02d}",
                    puzzle_hash=f"ph-{slot}-{idx}",
                    tier="easy",
                    passed=True,
                    score=1.0,
                    terminal=TerminalReason.SOLVED,
                    steps=10 + idx,
                    tool_calls=3,
                    chances_used=1,
                    input_tokens=500,
                    cache_read_tokens=120,
                    cache_creation_tokens=30,
                    output_tokens=80,
                    duration_ms=250,
                    truncated_turns=0,
                    replay_relpath=f"replays/att-{slot}-{idx}.json",
                    raw_log_relpath=f"logs/att-{slot}-{idx}.jsonl",
                    extra_metrics={"pushes": 5},
                )

        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(write_worker, s) for s in range(3)]
            for f in futs:
                f.result()

        db.flush()
        attempts = db.query_attempts(batch_id="batch-1")
        assert len(attempts) == 60
        assert attempts[0]["cache_read_tokens"] == 120
        assert attempts[0]["cache_creation_tokens"] == 30

    # Verify WAL journal mode & exact Spec §10.1 tables/columns directly with sqlite3
    conn = sqlite3.connect(db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert {"batches", "runs", "level_attempts", "schema_meta"} <= tables

        batch_cols = [r[1] for r in conn.execute("PRAGMA table_info(batches);")]
        assert batch_cols == [
            "batch_id",
            "started_at",
            "finished_at",
            "status",
            "suite_type",
            "suite_id",
            "games_json",
            "models_json",
            "ranking_json",
            "cli_args_json",
        ]
        run_cols = [r[1] for r in conn.execute("PRAGMA table_info(runs);")]
        assert run_cols == [
            "run_id",
            "batch_id",
            "game_id",
            "model",
            "llm_type",
            "thinking",
            "suite_type",
            "suite_id",
            "suite_version",
            "rules_version",
            "game_file_hash",
            "suite_manifest_hash",
            "is_complete",
            "started_at",
            "finished_at",
            "status",
            "passed_count",
            "total_count",
            "weighted_score",
            "max_weighted_score",
            "total_input_tokens",
            "cache_read_tokens",
            "cache_creation_tokens",
            "total_output_tokens",
            "total_duration_ms",
            "total_steps",
            "truncated_levels",
        ]
        attempt_cols = [r[1] for r in conn.execute("PRAGMA table_info(level_attempts);")]
        assert attempt_cols == [
            "attempt_id",
            "run_id",
            "game_id",
            "level_id",
            "puzzle_hash",
            "tier",
            "passed",
            "score",
            "terminal",
            "steps",
            "tool_calls",
            "chances_used",
            "input_tokens",
            "cache_read_tokens",
            "cache_creation_tokens",
            "output_tokens",
            "duration_ms",
            "truncated_turns",
            "replay_relpath",
            "raw_log_relpath",
            "extra_metrics_json",
            "started_at",
            "finished_at",
            "has_replay",
        ]
        meta_cols = [r[1] for r in conn.execute("PRAGMA table_info(schema_meta);")]
        assert meta_cols == ["version", "created_at"]
    finally:
        conn.close()


def test_benchmark_db_is_complete_and_writer_error_propagation(tmp_path: Path) -> None:
    """runs.is_complete requires total==expected>0 and zero api_error/interrupted; FK error propagates."""
    db_path = tmp_path / "benchmark.db"
    with BenchmarkDB(db_path) as db:
        db.upsert_batch("b1", suite_type="official", suite_id="v0.1")

        # Case 1: complete run (total == expected == 2, solved + out_of_steps)
        db.upsert_run(
            "r-ok",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=2,
            total_count=2,
            passed_count=1,
            weighted_score=1.0,
            max_weighted_score=3.0,
            status="complete",
        )
        db.record_attempt(
            "a1",
            run_id="r-ok",
            game_id="sokoban",
            level_id="l1",
            puzzle_hash="h1",
            tier="easy",
            passed=True,
            score=1.0,
            terminal=TerminalReason.SOLVED,
        )
        db.record_attempt(
            "a2",
            run_id="r-ok",
            game_id="sokoban",
            level_id="l2",
            puzzle_hash="h2",
            tier="medium",
            passed=False,
            score=0.0,
            terminal=TerminalReason.OUT_OF_STEPS,
        )

        # Case 2: total != expected -> incomplete
        db.upsert_run(
            "r-short",
            batch_id="b1",
            game_id="cube",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=27,
            total_count=26,
            status="interrupted",
        )

        # Case 3: total == expected, but has api_error recorded AFTER upsert_run -> incomplete
        db.upsert_run(
            "r-err",
            batch_id="b1",
            game_id="bridge_lab",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=1,
            total_count=1,
            status="complete",
        )
        db.record_attempt(
            "a3",
            run_id="r-err",
            game_id="bridge_lab",
            level_id="l1",
            puzzle_hash="h3",
            tier="easy",
            passed=False,
            score=0.0,
            terminal=TerminalReason.API_ERROR,
        )

        # Case 4: interrupted attempt recorded BEFORE upsert_run -> incomplete
        db.upsert_run(
            "r-int",
            batch_id="b1",
            game_id="sudoku",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=1,
            total_count=0,
            status="running",
        )
        db.record_attempt(
            "a4",
            run_id="r-int",
            game_id="sudoku",
            level_id="l1",
            puzzle_hash="h4",
            tier="easy",
            passed=False,
            score=0.0,
            terminal=TerminalReason.INTERRUPTED,
        )
        db.upsert_run(
            "r-int",
            batch_id="b1",
            game_id="sudoku",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=1,
            total_count=1,
            status="interrupted",
        )

        runs = {r["run_id"]: r for r in db.query_all_runs()}
        assert runs["r-ok"]["is_complete"] is True
        assert runs["r-short"]["is_complete"] is False
        assert runs["r-err"]["is_complete"] is False
        assert runs["r-int"]["is_complete"] is False

        # FK violation surfaces cleanly on flush without breaking subsequent close()
        db.record_attempt(
            "bad-fk",
            run_id="missing-run",
            game_id="sokoban",
            level_id="l1",
            puzzle_hash="hx",
            tier="easy",
            passed=False,
            score=0.0,
            terminal=TerminalReason.SOLVED,
        )
        with pytest.raises(sqlite3.IntegrityError):
            db.flush()


def test_get_completed_levels_for_resume(tmp_path: Path) -> None:
    """get_completed_levels includes terminal failures like out_of_steps, excludes api_error & interrupted."""
    db_path = tmp_path / "benchmark.db"
    with BenchmarkDB(db_path) as db:
        db.upsert_batch("b-res", suite_type="official", suite_id="v0.1")
        db.upsert_run(
            "r-none",
            batch_id="b-res",
            game_id="sokoban",
            model="deepseek",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
        )
        db.upsert_run(
            "r-max",
            batch_id="b-res",
            game_id="sokoban",
            model="deepseek",
            thinking="max",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
        )

        db.record_attempt(
            "a1",
            run_id="r-none",
            game_id="sokoban",
            level_id="sokoban-easy-01",
            puzzle_hash="p1",
            tier="easy",
            passed=True,
            score=1.0,
            terminal=TerminalReason.SOLVED,
            finished_at="2026-12-05T01:00:00Z",
        )
        db.record_attempt(
            "a2",
            run_id="r-none",
            game_id="sokoban",
            level_id="sokoban-easy-02",
            puzzle_hash="p2",
            tier="easy",
            passed=False,
            score=0.0,
            terminal=TerminalReason.OUT_OF_STEPS,
            finished_at="2026-12-05T01:01:00Z",
        )
        db.record_attempt(
            "a3",
            run_id="r-none",
            game_id="sokoban",
            level_id="sokoban-easy-03",
            puzzle_hash="p3",
            tier="easy",
            passed=False,
            score=0.0,
            terminal=TerminalReason.API_ERROR,
            finished_at="2026-12-05T01:02:00Z",
        )
        db.record_attempt(
            "a4",
            run_id="r-none",
            game_id="sokoban",
            level_id="sokoban-easy-04",
            puzzle_hash="p4",
            tier="easy",
            passed=False,
            score=0.0,
            terminal=TerminalReason.INTERRUPTED,
            finished_at="2026-12-05T01:03:00Z",
        )
        # Same level retried later and solved -> now completed!
        db.record_attempt(
            "a5",
            run_id="r-max",
            game_id="sokoban",
            level_id="sokoban-easy-03",
            puzzle_hash="p3",
            tier="easy",
            passed=False,
            score=0.0,
            terminal=TerminalReason.API_ERROR,
            finished_at="2026-12-05T01:00:00Z",
        )
        db.record_attempt(
            "a6",
            run_id="r-max",
            game_id="sokoban",
            level_id="sokoban-easy-03",
            puzzle_hash="p3",
            tier="easy",
            passed=True,
            score=1.0,
            terminal=TerminalReason.SOLVED,
            finished_at="2026-12-05T01:05:00Z",
        )

        completed = db.get_completed_levels("b-res")
        assert completed == {
            ("sokoban", "deepseek", "none", "sokoban-easy-01"),
            ("sokoban", "deepseek", "none", "sokoban-easy-02"),
            ("sokoban", "deepseek", "max", "sokoban-easy-03"),
        }


def test_query_official_leaderboard_latest_cross_batch_and_tiebreakers(tmp_path: Path) -> None:
    """Leaderboard takes latest complete official run per (model, thinking, game_id) across batches."""
    db_path = tmp_path / "benchmark.db"
    with BenchmarkDB(db_path) as db:
        for bid, stype, sid in [
            ("b1", "official", "v0.1"),
            ("b2", "official", "v0.1"),
            ("b-custom", "custom", "custom-20261205"),
        ]:
            db.upsert_batch(bid, suite_type=stype, suite_id=sid)

        # Older high-score run for m1 (should be superseded by newer lower-score run: latest, not best!)
        db.upsert_run(
            "r-m1-sok-old",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=27,
            total_count=27,
            passed_count=27,
            weighted_score=54.0,
            max_weighted_score=54.0,
            total_input_tokens=1000,
            total_output_tokens=200,
            total_duration_ms=5000,
            total_steps=100,
            started_at="2026-12-05T01:00:00Z",
            finished_at="2026-12-05T01:10:00Z",
            status="complete",
        )
        # Newer run for m1 on sokoban in batch b2
        db.upsert_run(
            "r-m1-sok-new",
            batch_id="b2",
            game_id="sokoban",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=27,
            total_count=27,
            passed_count=20,
            weighted_score=30.0,
            max_weighted_score=54.0,
            total_input_tokens=900,
            cache_read_tokens=300,
            cache_creation_tokens=50,
            total_output_tokens=100,
            total_duration_ms=4000,
            total_steps=90,
            started_at="2026-12-05T02:00:00Z",
            finished_at="2026-12-05T02:10:00Z",
            status="complete",
        )
        # Cross-batch aggregation: m1 on cube from batch b1
        db.upsert_run(
            "r-m1-cube",
            batch_id="b1",
            game_id="cube",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=27,
            total_count=27,
            passed_count=10,
            weighted_score=10.0,
            max_weighted_score=54.0,
            total_input_tokens=500,
            total_output_tokens=100,
            total_duration_ms=2000,
            total_steps=40,
            started_at="2026-12-05T01:20:00Z",
            finished_at="2026-12-05T01:30:00Z",
            status="complete",
        )
        # Same model name, different thinking -> distinct leaderboard identity!
        db.upsert_run(
            "r-m1-max-sok",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            thinking="max",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=27,
            total_count=27,
            passed_count=27,
            weighted_score=50.0,
            max_weighted_score=54.0,
            total_input_tokens=2000,
            total_output_tokens=500,
            total_duration_ms=7000,
            total_steps=110,
            started_at="2026-12-05T01:00:00Z",
            finished_at="2026-12-05T01:40:00Z",
            status="complete",
        )
        # Tie-breaker test: m2 has same score (40.0) as m1(none) total, but fewer total tokens
        db.upsert_run(
            "r-m2-sok",
            batch_id="b1",
            game_id="sokoban",
            model="m2",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=27,
            total_count=27,
            passed_count=20,
            weighted_score=40.0,
            max_weighted_score=54.0,
            total_input_tokens=700,
            total_output_tokens=100,
            total_duration_ms=9000,
            total_steps=200,
            started_at="2026-12-05T01:00:00Z",
            finished_at="2026-12-05T01:15:00Z",
            status="complete",
        )
        # Excluded: custom run, incomplete run, and mismatched rules_version
        db.upsert_run(
            "r-custom",
            batch_id="b-custom",
            game_id="sokoban",
            model="m3",
            thinking="none",
            suite_type="custom",
            suite_id="custom-20261205",
            suite_version="custom",
            rules_version="1.0",
            expected_count=27,
            total_count=27,
            weighted_score=54.0,
            status="complete",
        )
        db.upsert_run(
            "r-incomplete",
            batch_id="b1",
            game_id="sokoban",
            model="m3",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            expected_count=27,
            total_count=10,
            weighted_score=20.0,
            status="interrupted",
        )
        db.upsert_run(
            "r-other-rules",
            batch_id="b1",
            game_id="sokoban",
            model="m3",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="2.0",
            expected_count=27,
            total_count=27,
            weighted_score=54.0,
            status="complete",
        )

        board = db.query_official_leaderboard(suite_version="v0.1", rules_version="1.0")
        per_game = board["per_game_runs"]
        assert {r["run_id"] for r in per_game} == {
            "r-m1-sok-new",
            "r-m1-cube",
            "r-m1-max-sok",
            "r-m2-sok",
        }

        # Cohort games = {sokoban, cube}: only m1/none covers both; others are partial coverage
        rows = board["leaderboard"]
        assert [(r["rank"], r["model"], r["thinking"]) for r in rows] == [
            (1, "m1", "none"),  # score 40.0, 1600 total tokens (900+100+500+100)
        ]
        partial = board["partial_leaderboard"]
        assert [(r["rank"], r["model"], r["thinking"]) for r in partial] == [
            (1, "m1", "max"),   # 1 game, score 50.0
            (2, "m2", "none"),  # 1 game, score 40.0
        ]
        assert board["groups"][0]["partial_leaderboard"] == partial
        m1_none = rows[0]
        assert m1_none["games_completed"] == 2
        assert set(m1_none["batch_ids"]) == {"b1", "b2"}
        assert m1_none["weighted_score"] == 40.0
        assert m1_none["total_tokens"] == 1600
        assert m1_none["cache_read_tokens"] == 300
        assert m1_none["cache_creation_tokens"] == 50
        assert m1_none["total_duration_ms"] == 6000
        assert m1_none["total_steps"] == 130



def test_benchmark_db_resume_recovery_and_partial_run_update(tmp_path: Path) -> None:
    """Partial upsert_run preserves initial metadata and resume retry restores is_complete."""
    db_path = tmp_path / "benchmark.db"
    with BenchmarkDB(db_path) as db:
        db.upsert_batch("b-rec", suite_type="custom", suite_id="custom-1")
        db.upsert_run(
            "r-rec",
            batch_id="b-rec",
            game_id="sokoban",
            model="m1",
            llm_type="anthropic_message",
            thinking="max",
            suite_type="custom",
            suite_id="custom-1",
            suite_version="custom",
            rules_version="1.2",
            game_file_hash="hash-custom-1",
            suite_manifest_hash="man-1",
            expected_count=1,
            status="running",
        )
        db.record_attempt(
            "att-fail",
            run_id="r-rec",
            game_id="sokoban",
            level_id="l1",
            puzzle_hash="ph1",
            tier="easy",
            passed=False,
            score=0.0,
            terminal=TerminalReason.API_ERROR,
            finished_at="2026-12-05T01:00:00Z",
        )
        db.upsert_run(
            "r-rec",
            batch_id="b-rec",
            game_id="sokoban",
            model="m1",
            total_count=1,
            status="interrupted",
        )
        run_mid = db.query_all_runs(batch_id="b-rec")[0]
        assert run_mid["is_complete"] is False
        assert run_mid["suite_type"] == "custom"
        assert run_mid["rules_version"] == "1.2"
        assert run_mid["thinking"] == "max"
        assert run_mid["game_file_hash"] == "hash-custom-1"

        # Retry succeeds on --resume and run updates without repeating metadata
        db.record_attempt(
            "att-pass",
            run_id="r-rec",
            game_id="sokoban",
            level_id="l1",
            puzzle_hash="ph1",
            tier="easy",
            passed=True,
            score=1.0,
            terminal=TerminalReason.SOLVED,
            finished_at="2026-12-05T02:00:00Z",
        )
        db.upsert_run(
            "r-rec",
            batch_id="b-rec",
            game_id="sokoban",
            model="m1",
            passed_count=1,
            total_count=1,
            weighted_score=1.0,
            max_weighted_score=1.0,
            status="complete",
        )
        run_done = db.query_all_runs(batch_id="b-rec")[0]
        assert run_done["is_complete"] is True
        assert run_done["suite_type"] == "custom"
        assert run_done["game_file_hash"] == "hash-custom-1"


def test_replay_fsync_failure_preserves_existing_and_rejects_bad_attempt_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """fsync failure preserves prior replay and leaves no .tmp; bad attempt_id raises ValueError."""
    replays_dir = tmp_path / "replays"
    write_replay_atomic(replays_dir, "att-keep", {"puzzle_hash": "orig", "turns": []})

    def fail_fsync(fd: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="fsync failed"):
        write_replay_atomic(replays_dir, "att-keep", {"puzzle_hash": "new", "turns": []})

    assert [p.name for p in replays_dir.iterdir()] == ["att-keep.json"]
    assert read_replay(replays_dir, "att-keep")["puzzle_hash"] == "orig"

    with pytest.raises(ValueError, match="Invalid attempt_id"):
        write_replay_atomic(replays_dir, "../escape", {"turns": []})



def test_query_official_leaderboard_filters_by_game_file_hashes(tmp_path: Path) -> None:
    """Explicit game_file_hashes strictly filters runs per game_id and excludes hash mismatches."""
    db_path = tmp_path / "benchmark.db"
    with BenchmarkDB(db_path) as db:
        db.upsert_batch("b1", suite_type="official", suite_id="v0.1")
        db.upsert_run(
            "r-m1-sok-v1",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash-sok-expected",
            expected_count=27,
            total_count=27,
            passed_count=25,
            weighted_score=48.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T01:00:00Z",
            status="complete",
        )
        db.upsert_run(
            "r-m1-sok-stale",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash-sok-stale",
            expected_count=27,
            total_count=27,
            passed_count=10,
            weighted_score=15.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T02:00:00Z",
            status="complete",
        )
        db.upsert_run(
            "r-m2-cube",
            batch_id="b1",
            game_id="cube",
            model="m2",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash-cube-expected",
            expected_count=27,
            total_count=27,
            passed_count=20,
            weighted_score=36.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T01:30:00Z",
            status="complete",
        )
        db.upsert_run(
            "r-m2-extra-game",
            batch_id="b1",
            game_id="bridge_lab",
            model="m2",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash-bridge",
            expected_count=27,
            total_count=27,
            passed_count=27,
            weighted_score=54.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T01:40:00Z",
            status="complete",
        )

        board = db.query_official_leaderboard(
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hashes={
                "sokoban": "hash-sok-expected",
                "cube": "hash-cube-expected",
            },
        )
        assert {r["run_id"] for r in board["per_game_runs"]} == {
            "r-m1-sok-v1",
            "r-m2-cube",
        }
        # Neither model covers both required games -> nobody on the full board, both partial.
        assert board["leaderboard"] == []
        assert [(r["model"], r["weighted_score"]) for r in board["partial_leaderboard"]] == [
            ("m1", 48.0),
            ("m2", 36.0),
        ]
        assert board["game_file_hashes"] == {
            "cube": "hash-cube-expected",
            "sokoban": "hash-sok-expected",
        }


def test_query_official_leaderboard_isolates_conflicting_game_file_hashes(
    tmp_path: Path,
) -> None:
    """Without game_file_hashes, runs with different hashes for a game are never mixed."""
    db_path = tmp_path / "benchmark.db"
    with BenchmarkDB(db_path) as db:
        db.upsert_batch("b1", suite_type="official", suite_id="v0.1")
        # m1 ran sokoban under hash-A (higher score, earlier) and hash-B (newer)
        db.upsert_run(
            "r-m1-hashA",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash-A",
            expected_count=27,
            total_count=27,
            passed_count=27,
            weighted_score=54.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T01:00:00Z",
            status="complete",
        )
        db.upsert_run(
            "r-m2-hashA",
            batch_id="b1",
            game_id="sokoban",
            model="m2",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash-A",
            expected_count=27,
            total_count=27,
            passed_count=20,
            weighted_score=40.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T01:10:00Z",
            status="complete",
        )
        # Newer puzzle hash-B: only m3 ran it
        db.upsert_run(
            "r-m3-hashB",
            batch_id="b1",
            game_id="sokoban",
            model="m3",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash-B",
            expected_count=27,
            total_count=27,
            passed_count=15,
            weighted_score=25.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T03:00:00Z",
            status="complete",
        )
        # m1 also ran hash-B later -> m1's hash-A & hash-B must never sum to 2 games!
        db.upsert_run(
            "r-m1-hashB",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash-B",
            expected_count=27,
            total_count=27,
            passed_count=10,
            weighted_score=18.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T03:10:00Z",
            status="complete",
        )

        board = db.query_official_leaderboard(suite_version="v0.1", rules_version="1.0")
        assert len(board["groups"]) == 2
        # Primary group is newest cohort (hash-B), containing only hash-B runs
        assert board["game_file_hashes"] == {"sokoban": "hash-B"}
        assert [(r["model"], r["weighted_score"], r["games_completed"]) for r in board["leaderboard"]] == [
            ("m3", 25.0, 1),
            ("m1", 18.0, 1),
        ]
        assert {r["run_id"] for r in board["per_game_runs"]} == {"r-m3-hashB", "r-m1-hashB"}

        # Older cohort (hash-A) is preserved separately in groups
        group_a = board["groups"][1]
        assert group_a["game_file_hashes"] == {"sokoban": "hash-A"}
        assert [(r["model"], r["weighted_score"], r["games_completed"]) for r in group_a["leaderboard"]] == [
            ("m1", 54.0, 1),
            ("m2", 40.0, 1),
        ]


def test_query_official_leaderboard_none_versions_do_not_mix(tmp_path: Path) -> None:
    """Calling query_official_leaderboard with None version filters isolates per (suite_version, rules_version)."""
    db_path = tmp_path / "benchmark.db"
    with BenchmarkDB(db_path) as db:
        db.upsert_batch("b1", suite_type="official", suite_id="v0.1")
        db.upsert_batch("b2", suite_type="official", suite_id="v0.2")

        # v0.1 / 1.0: m1 solves sokoban (score 30) and cube (score 20)
        db.upsert_run(
            "r-v01-sok",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="h-v01-sok",
            expected_count=27,
            total_count=27,
            passed_count=15,
            weighted_score=30.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T01:00:00Z",
            status="complete",
        )
        db.upsert_run(
            "r-v01-cube",
            batch_id="b1",
            game_id="cube",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="h-v01-cube",
            expected_count=27,
            total_count=27,
            passed_count=10,
            weighted_score=20.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T01:10:00Z",
            status="complete",
        )

        # v0.2 / 1.0: m1 solves sudoku (score 54) -> must NOT sum with v0.1!
        db.upsert_run(
            "r-v02-sudoku",
            batch_id="b2",
            game_id="sudoku",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.2",
            suite_version="v0.2",
            rules_version="1.0",
            game_file_hash="h-v02-sudoku",
            expected_count=27,
            total_count=27,
            passed_count=27,
            weighted_score=54.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T02:00:00Z",
            status="complete",
        )

        # v0.1 / 2.0 (rules bump): m1 solves sokoban (score 45) -> isolated from v0.1/1.0!
        db.upsert_run(
            "r-v01-r2-sok",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="2.0",
            game_file_hash="h-v01-sok",
            expected_count=27,
            total_count=27,
            passed_count=22,
            weighted_score=45.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T03:00:00Z",
            status="complete",
        )

        # Default call with (None, None)
        all_board = db.query_official_leaderboard()
        assert len(all_board["groups"]) == 3
        by_ver = {
            (g["suite_version"], g["rules_version"]): g for g in all_board["groups"]
        }
        assert set(by_ver.keys()) == {
            ("v0.1", "1.0"),
            ("v0.2", "1.0"),
            ("v0.1", "2.0"),
        }
        assert by_ver[("v0.1", "1.0")]["leaderboard"][0]["weighted_score"] == 50.0
        assert by_ver[("v0.1", "1.0")]["leaderboard"][0]["games_completed"] == 2
        assert by_ver[("v0.2", "1.0")]["leaderboard"][0]["weighted_score"] == 54.0
        assert by_ver[("v0.2", "1.0")]["leaderboard"][0]["games_completed"] == 1
        assert by_ver[("v0.1", "2.0")]["leaderboard"][0]["weighted_score"] == 45.0
        # Top-level leaderboard reflects ONLY the latest single version group (v0.1, 2.0), never cross-version sum
        assert all_board["leaderboard"][0]["weighted_score"] == 45.0

        # Partial filter: suite_version="v0.1", rules_version=None still isolates 1.0 vs 2.0
        v01_board = db.query_official_leaderboard(suite_version="v0.1")
        assert len(v01_board["groups"]) == 2
        assert {g["rules_version"] for g in v01_board["groups"]} == {"1.0", "2.0"}


def test_query_official_leaderboard_with_manifest_games_by_version(tmp_path: Path) -> None:
    """When manifest_games_by_version matches suite_version, all manifest games are required."""
    with BenchmarkDB(tmp_path / "benchmark.db") as db:
        db.upsert_batch(
            "b1",
            suite_type="official",
            suite_id="v1.0",
            games=["cube"],
            models=[{"model": "m1", "thinking": "none"}],
            status="complete",
        )
        db.upsert_run(
            "r-v1-cube",
            batch_id="b1",
            game_id="cube",
            model="m1",
            thinking="none",
            suite_type="official",
            suite_id="v1.0",
            suite_version="v1.0",
            rules_version="1.0",
            game_file_hash="h-cube",
            expected_count=27,
            total_count=27,
            passed_count=27,
            weighted_score=54.0,
            max_weighted_score=54.0,
            finished_at="2026-12-05T01:00:00Z",
            status="complete",
        )
        db.flush()

        # Without manifest map, single run enters leaderboard (backward compatible)
        default_board = db.query_official_leaderboard(suite_version="v1.0")
        assert len(default_board["leaderboard"]) == 1

        # With manifest map for v1.0, model only covered 1 of 3 required games -> partial only
        strict_board = db.query_official_leaderboard(
            suite_version="v1.0",
            manifest_games_by_version={"v1.0": {"cube", "sokoban", "blackbox"}},
        )
        assert strict_board["leaderboard"] == []
        assert len(strict_board["partial_leaderboard"]) == 1
        assert strict_board["required_game_ids"] == ["blackbox", "cube", "sokoban"]


def test_query_official_leaderboard_v2_excludes_opt_in_games_while_v1_keeps_all(
    tmp_path: Path,
) -> None:
    """v2.0 full board requires only core games and ignores standalone opt-in runs in totals."""
    from puregamebench.core.protocol import OPT_IN_ONLY_GAMES

    manifest_games = {"v1.0": {"sokoban", "cube", *OPT_IN_ONLY_GAMES}}
    with BenchmarkDB(tmp_path / "benchmark.db") as db:
        db.upsert_batch(
            "b-v2",
            suite_type="official",
            suite_id="v1.0",
            games=["sokoban", "cube"],
            models=[
                {"model": "m-core", "thinking": "max"},
                {"model": "m-plus", "thinking": "max"},
            ],
            status="complete",
        )
        # Both models finish the core games under v2.0; m-plus also runs standalone sudoku + bridges.
        for model, sok_score, cube_score in (("m-core", 60.0, 50.0), ("m-plus", 55.0, 50.0)):
            for gid, sc in (("sokoban", sok_score), ("cube", cube_score)):
                db.upsert_run(
                    f"r-v2-{model}-{gid}",
                    batch_id="b-v2",
                    game_id=gid,
                    model=model,
                    thinking="max",
                    suite_type="official",
                    suite_id="v1.0",
                    suite_version="v1.0",
                    rules_version="2.0",
                    game_file_hash=f"h-{gid}",
                    expected_count=27,
                    total_count=27,
                    passed_count=20,
                    weighted_score=sc,
                    max_weighted_score=67.5,
                    finished_at="2026-12-06T04:00:00Z",
                    status="complete",
                )
        for gid in ("sudoku", "bridges"):
            db.upsert_run(
                f"r-v2-m-plus-{gid}",
                batch_id="b-v2",
                game_id=gid,
                model="m-plus",
                thinking="max",
                suite_type="official",
                suite_id="v1.0",
                suite_version="v1.0",
                rules_version="2.0",
                game_file_hash=f"h-{gid}",
                expected_count=27,
                total_count=27,
                passed_count=27,
                weighted_score=67.5,
                max_weighted_score=67.5,
                finished_at="2026-12-06T04:05:00Z",
                status="complete",
            )
        # Model with ONLY standalone opt-in run must not create a bogus 0-game partial entry.
        db.upsert_run(
            "r-v2-m-only-flip",
            batch_id="b-v2",
            game_id="flip",
            model="m-only-optin",
            thinking="max",
            suite_type="official",
            suite_id="v1.0",
            suite_version="v1.0",
            rules_version="2.0",
            game_file_hash="h-flip",
            expected_count=27,
            total_count=27,
            passed_count=27,
            weighted_score=67.5,
            max_weighted_score=67.5,
            finished_at="2026-12-06T04:06:00Z",
            status="complete",
        )
        # Historical v1.0 run missing opt-in games remains partial (all manifest games required).
        for gid in ("sokoban", "cube"):
            db.upsert_run(
                f"r-v1-legacy-{gid}",
                batch_id="b-v2",
                game_id=gid,
                model="m-v1",
                thinking="max",
                suite_type="official",
                suite_id="v1.0",
                suite_version="v1.0",
                rules_version="1.0",
                game_file_hash=f"h-{gid}",
                expected_count=27,
                total_count=27,
                passed_count=20,
                weighted_score=40.0,
                max_weighted_score=54.0,
                finished_at="2026-12-05T04:00:00Z",
                status="complete",
            )
        db.flush()

        v2_board = db.query_official_leaderboard(
            suite_version="v1.0",
            rules_version="2.0",
            manifest_games_by_version=manifest_games,
        )
        assert v2_board["required_game_ids"] == ["cube", "sokoban"]
        assert v2_board["partial_leaderboard"] == []
        assert [e["model"] for e in v2_board["leaderboard"]] == ["m-core", "m-plus"]
        assert v2_board["leaderboard"][0]["weighted_score"] == 110.0
        assert v2_board["leaderboard"][1]["weighted_score"] == 105.0
        assert v2_board["leaderboard"][1]["max_weighted_score"] == 135.0
        assert v2_board["leaderboard"][1]["game_ids"] == ["cube", "sokoban"]
        # Standalone opt-in runs remain preserved in per_game_runs and game_file_hashes.
        assert {"sudoku", "bridges", "flip"}.issubset(v2_board["game_file_hashes"].keys())
        assert any(r["game_id"] == "sudoku" for r in v2_board["per_game_runs"])

        v1_board = db.query_official_leaderboard(
            suite_version="v1.0",
            rules_version="1.0",
            manifest_games_by_version=manifest_games,
        )
        assert set(v1_board["required_game_ids"]) == manifest_games["v1.0"]
        assert v1_board["leaderboard"] == []
        assert len(v1_board["partial_leaderboard"]) == 1

        # Empty-groups fallback for v2.0 also strips opt-in games from required_game_ids.
        empty_v2 = db.query_official_leaderboard(
            suite_version="v9.9",
            rules_version="2.0",
            manifest_games_by_version={"v9.9": {"cube", "bridges", "sudoku"}},
        )
        assert empty_v2["required_game_ids"] == ["cube"]


def test_query_official_leaderboard_merges_compatible_v2_opt_in_suite_bumps(
    tmp_path: Path,
) -> None:
    """v2.0 cohorts sharing core games & hashes (e.g. v1.2 -> v1.3 opt-in bump) rank together,
    while conflicting hashes (e.g. v1.1) and explicit suite_version filters stay isolated."""
    manifest_games = {
        "v1.1": {"sokoban", "cube", "sudoku"},
        "v1.2": {"sokoban", "cube", "sudoku"},
        "v1.3": {"sokoban", "cube", "sudoku", "atomix"},
    }
    with BenchmarkDB(tmp_path / "benchmark.db") as db:
        db.upsert_batch("b-v11", suite_type="official", suite_id="v1.1")
        db.upsert_batch("b-v12", suite_type="official", suite_id="v1.2")
        db.upsert_batch("b-v13", suite_type="official", suite_id="v1.3")

        # Historical v1.1/2.0 with different hashes (9/9/9 vs 5/5/5) -> must stay isolated.
        for gid in ("sokoban", "cube"):
            db.upsert_run(
                f"r-v11-{gid}",
                batch_id="b-v11",
                game_id=gid,
                model="m-v11",
                thinking="max",
                suite_type="official",
                suite_id="v1.1",
                suite_version="v1.1",
                rules_version="2.0",
                game_file_hash=f"h999-{gid}",
                expected_count=27,
                total_count=27,
                passed_count=27,
                weighted_score=67.5,
                max_weighted_score=67.5,
                finished_at="2026-12-10T01:00:00Z",
                status="complete",
            )

        # v1.2/2.0 full core models (m-old and m-rerun).
        for model, sc in (("m-old", 35.0), ("m-rerun", 25.0)):
            for gid in ("sokoban", "cube"):
                db.upsert_run(
                    f"r-v12-{model}-{gid}",
                    batch_id="b-v12",
                    game_id=gid,
                    model=model,
                    thinking="max",
                    suite_type="official",
                    suite_id="v1.2",
                    suite_version="v1.2",
                    rules_version="2.0",
                    game_file_hash=f"h555-{gid}",
                    expected_count=15,
                    total_count=15,
                    passed_count=12,
                    weighted_score=sc,
                    max_weighted_score=37.5,
                    finished_at="2026-12-20T01:00:00Z",
                    status="complete",
                )

        # v1.3/2.0: partial new model (sokoban only) + newer rerun of m-rerun on cube + opt-in atomix.
        db.upsert_run(
            "r-v13-new-sok",
            batch_id="b-v13",
            game_id="sokoban",
            model="m-new",
            thinking="max",
            suite_type="official",
            suite_id="v1.3",
            suite_version="v1.3",
            rules_version="2.0",
            game_file_hash="h555-sokoban",
            expected_count=15,
            total_count=15,
            passed_count=10,
            weighted_score=20.0,
            max_weighted_score=37.5,
            finished_at="2026-12-25T10:00:00Z",
            status="complete",
        )
        db.upsert_run(
            "r-v13-rerun-cube",
            batch_id="b-v13",
            game_id="cube",
            model="m-rerun",
            thinking="max",
            suite_type="official",
            suite_id="v1.3",
            suite_version="v1.3",
            rules_version="2.0",
            game_file_hash="h555-cube",
            expected_count=15,
            total_count=15,
            passed_count=15,
            weighted_score=37.5,
            max_weighted_score=37.5,
            finished_at="2026-12-25T11:00:00Z",
            status="complete",
        )
        db.upsert_run(
            "r-v13-atomix",
            batch_id="b-v13",
            game_id="atomix",
            model="m-optin",
            thinking="max",
            suite_type="official",
            suite_id="v1.3",
            suite_version="v1.3",
            rules_version="2.0",
            game_file_hash="h555-atomix",
            expected_count=15,
            total_count=15,
            passed_count=15,
            weighted_score=37.5,
            max_weighted_score=37.5,
            finished_at="2026-12-25T12:00:00Z",
            status="complete",
        )
        db.flush()

        merged = db.query_official_leaderboard(manifest_games_by_version=manifest_games)
        assert len(merged["groups"]) == 2
        primary = merged["groups"][0]
        assert primary["suite_version"] == "v1.3"
        assert primary["suite_versions"] == ["v1.2", "v1.3"]
        assert primary["required_game_ids"] == ["cube", "sokoban"]
        # m-old (35+35=70) ranks #1; m-rerun (25 from v1.2 + 37.5 from v1.3 = 62.5) ranks #2.
        assert [(e["model"], e["weighted_score"]) for e in merged["leaderboard"]] == [
            ("m-old", 70.0),
            ("m-rerun", 62.5),
        ]
        # m-new (1/2) appears in partial_leaderboard; m-optin (atomix only) does not pollute board.
        assert [e["model"] for e in merged["partial_leaderboard"]] == ["m-new"]
        # v1.1 with conflicting hashes stays strictly isolated in groups[1].
        assert merged["groups"][1]["suite_version"] == "v1.1"
        assert [e["model"] for e in merged["groups"][1]["leaderboard"]] == ["m-v11"]

        # Explicit suite_version filter still isolates v1.2 strictly.
        v12_only = db.query_official_leaderboard(
            suite_version="v1.2", manifest_games_by_version=manifest_games
        )
        assert [(e["model"], e["weighted_score"]) for e in v12_only["leaderboard"]] == [
            ("m-old", 70.0),
            ("m-rerun", 50.0),
        ]
        assert v12_only["partial_leaderboard"] == []


def test_query_official_leaderboard_opt_in_only_v13_attaches_and_disjoint_v2_stays_isolated(
    tmp_path: Path,
) -> None:
    """Opt-in-only v1.3 run attaches to compatible v1.2 cohort; unrelated disjoint v2 suites stay separate."""
    manifest_games = {
        "v1.2": {"sokoban", "cube"},
        "v1.3": {"sokoban", "cube", "atomix"},
    }
    with BenchmarkDB(tmp_path / "benchmark.db") as db:
        db.upsert_batch("b1", suite_type="official", suite_id="v1.2")
        db.upsert_batch("b2", suite_type="official", suite_id="v1.3")
        for gid in ("sokoban", "cube"):
            db.upsert_run(
                f"r-v12-{gid}",
                batch_id="b1",
                game_id=gid,
                model="m-core",
                thinking="max",
                suite_type="official",
                suite_id="v1.2",
                suite_version="v1.2",
                rules_version="2.0",
                game_file_hash=f"h-{gid}",
                expected_count=15,
                total_count=15,
                passed_count=15,
                weighted_score=37.5,
                max_weighted_score=37.5,
                finished_at="2026-12-20T01:00:00Z",
                status="complete",
            )
        # Only an opt-in game ran on v1.3 -> must not displace v1.2 with an empty cohort.
        db.upsert_run(
            "r-v13-atomix-only",
            batch_id="b2",
            game_id="atomix",
            model="m-optin",
            thinking="max",
            suite_type="official",
            suite_id="v1.3",
            suite_version="v1.3",
            rules_version="2.0",
            game_file_hash="h-atomix",
            expected_count=15,
            total_count=15,
            passed_count=15,
            weighted_score=37.5,
            max_weighted_score=37.5,
            finished_at="2026-12-25T15:00:00Z",
            status="complete",
        )
        db.flush()

        board = db.query_official_leaderboard(manifest_games_by_version=manifest_games)
        assert len(board["groups"]) == 1
        assert board["groups"][0]["suite_versions"] == ["v1.2", "v1.3"]
        assert [e["model"] for e in board["leaderboard"]] == ["m-core"]

    # Without manifest_games_by_version and with disjoint core games, different suite_versions stay isolated.
    with BenchmarkDB(tmp_path / "disjoint.db") as db2:
        db2.upsert_batch("b1", suite_type="official", suite_id="v0.1")
        db2.upsert_batch("b2", suite_type="official", suite_id="v0.2")
        db2.upsert_run(
            "r-a",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            thinking="max",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="2.0",
            game_file_hash="h-sok",
            expected_count=15,
            total_count=15,
            passed_count=15,
            weighted_score=37.5,
            max_weighted_score=37.5,
            finished_at="2026-12-20T01:00:00Z",
            status="complete",
        )
        db2.upsert_run(
            "r-b",
            batch_id="b2",
            game_id="cube",
            model="m1",
            thinking="max",
            suite_type="official",
            suite_id="v0.2",
            suite_version="v0.2",
            rules_version="2.0",
            game_file_hash="h-cube",
            expected_count=15,
            total_count=15,
            passed_count=15,
            weighted_score=37.5,
            max_weighted_score=37.5,
            finished_at="2026-12-21T01:00:00Z",
            status="complete",
        )
        db2.flush()
        disjoint_board = db2.query_official_leaderboard()
        assert len(disjoint_board["groups"]) == 2
