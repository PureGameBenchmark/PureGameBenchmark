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
    """WAL mode, schema_meta v2, exact v2 tables, and 3-thread concurrent writes of 60 attempts."""
    db_path = tmp_path / "data" / "benchmark_v2.db"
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
            "benchmark_version",
            "seed",
            "oae_score",
            "reflection_calls",
            "stop_reason",
            "episode_state_json",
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
            "level_index",
            "ref_steps",
            "oae_efficiency",
            "reflection_calls",
            "reset_count",
        ]
        meta_cols = [r[1] for r in conn.execute("PRAGMA table_info(schema_meta);")]
        assert meta_cols == ["version", "created_at"]
    finally:
        conn.close()


def test_benchmark_db_is_complete_and_writer_error_propagation(tmp_path: Path) -> None:
    """runs.is_complete requires total==expected>0 and zero api_error/interrupted; FK error propagates."""
    db_path = tmp_path / "benchmark_v2.db"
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
    db_path = tmp_path / "benchmark_v2.db"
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



def test_benchmark_db_resume_recovery_and_partial_run_update(tmp_path: Path) -> None:
    """Partial upsert_run preserves initial metadata and resume retry restores is_complete."""
    db_path = tmp_path / "benchmark_v2.db"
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





def test_query_v2_leaderboard_latest_seed_oae_aggregation_and_tiebreakers(tmp_path: Path) -> None:
    """query_v2_leaderboard takes latest complete run per (model, thinking, agent, game, seed)."""
    from puregamebench.storage.db import empty_v2_leaderboard
    from puregamebench.v2.protocol import V2_RULES_VERSION, V2_SUITE_VERSION

    db_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        empty = empty_v2_leaderboard(suite_version=V2_SUITE_VERSION)
        assert empty["leaderboard"] == []
        assert empty["benchmark_version"] == 2
        assert empty["rules_version"] == V2_RULES_VERSION

        db.upsert_batch("b1", suite_type="official", suite_id=V2_SUITE_VERSION)
        db.upsert_batch("b2", suite_type="official", suite_id=V2_SUITE_VERSION)

        # Older higher score for m1 seed 0 should be superseded by newer run (latest wins)
        db.upsert_run(
            "r-m1-old",
            batch_id="b1",
            game_id="sokoban",
            model="m1",
            llm_type="openai_completion",
            thinking="max",
            suite_type="official",
            suite_id=V2_SUITE_VERSION,
            suite_version=V2_SUITE_VERSION,
            rules_version=V2_RULES_VERSION,
            game_file_hash="gfh-soko",
            suite_manifest_hash="smh-1",
            benchmark_version=2,
            seed=0,
            oae_score=90.0,
            passed_count=3,
            total_count=3,
            weighted_score=90.0,
            max_weighted_score=100.0,
            expected_count=3,
            total_duration_ms=2000,
            total_steps=30,
            status="complete",
            stop_reason="game_won",
            finished_at="2026-12-01T00:00:00Z",
        )
        db.upsert_run(
            "r-m1-new",
            batch_id="b2",
            game_id="sokoban",
            model="m1",
            llm_type="openai_completion",
            thinking="max",
            suite_type="official",
            suite_id=V2_SUITE_VERSION,
            suite_version=V2_SUITE_VERSION,
            rules_version=V2_RULES_VERSION,
            game_file_hash="gfh-soko",
            suite_manifest_hash="smh-1",
            benchmark_version=2,
            seed=0,
            oae_score=60.0,
            passed_count=2,
            total_count=3,
            weighted_score=60.0,
            max_weighted_score=100.0,
            expected_count=3,
            total_duration_ms=4000,
            total_steps=40,
            status="complete",
            stop_reason="level_budget",
            finished_at="2026-12-02T00:00:00Z",
        )
        db.upsert_run(
            "r-m2",
            batch_id="b2",
            game_id="sokoban",
            model="m2",
            llm_type="openai_completion",
            thinking="max",
            suite_type="official",
            suite_id=V2_SUITE_VERSION,
            suite_version=V2_SUITE_VERSION,
            rules_version=V2_RULES_VERSION,
            game_file_hash="gfh-soko",
            suite_manifest_hash="smh-1",
            benchmark_version=2,
            seed=0,
            oae_score=80.0,
            passed_count=3,
            total_count=3,
            weighted_score=80.0,
            max_weighted_score=100.0,
            expected_count=3,
            total_duration_ms=3000,
            total_steps=25,
            status="complete",
            stop_reason="game_won",
            finished_at="2026-12-02T00:00:00Z",
        )
        db.flush()

        board = db.query_v2_leaderboard(
            suite_version=V2_SUITE_VERSION,
            rules_version=V2_RULES_VERSION,
            core_game_ids=["sokoban"],
            opt_in_game_ids=[],
            game_file_hashes={"sokoban": "gfh-soko"},
        )
        lb = board["leaderboard"]
        assert [row["model"] for row in lb] == ["m2", "m1"]
        assert lb[0]["oae_score"] == pytest.approx(80.0)
        assert lb[1]["oae_score"] == pytest.approx(60.0)


def test_v2_sink_commits_attempt_and_checkpoint_atomically_and_guards_harness(
    tmp_path: Path,
) -> None:
    from puregamebench.v2.protocol import EpisodeCheckpoint, EpisodeResult, V2LevelAttemptRecord

    db_path = tmp_path / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        sink = db.as_v2_sink(
            suite_type="official",
            suite_id="v2.0",
            suite_version="v2.0",
            game_file_hashes={"sokoban": "gh_soko"},
        )
        ep = EpisodeResult(
            run_id="r-tx",
            batch_id="b-tx",
            game_id="sokoban",
            seed=0,
            model="m1",
            thinking="max",
            llm_type="openai_completion",
        )
        sink.on_episode_start(ep)
        att = V2LevelAttemptRecord(
            attempt_id="a-tx-1",
            run_id="r-tx",
            game_id="sokoban",
            level_id="sokoban-hard-01",
            level_index=1,
            puzzle_hash="ph-1",
            tier="hard",
            passed=True,
            score_delta=1.0,
            oae_efficiency=1.0,
            ref_steps=10,
            steps=10,
            reflection_calls=2,
            reset_count=0,
            terminal=TerminalReason.SOLVED,
        )
        ckpt = EpisodeCheckpoint(
            next_level_index=2,
            rule_store={"next_id": 1, "rules": []},
            used_reflections=2,
            completed_levels=[{"level_index": 1, "level_id": "sokoban-hard-01", "solved": True, "oae_efficiency": 1.0}],
            planned_level_indices=[1, 2, 3],
        )
        sink.on_level_attempt_finished("r-tx", att, checkpoint=ckpt)
        db.flush()

        attempts = db.query_attempts(run_id="r-tx")
        assert len(attempts) == 1
        assert attempts[0]["tool_calls"] == 2
        assert attempts[0]["reflection_calls"] == 2
        resumed = db.get_v2_resume_state(
            "b-tx",
            model="m1",
            thinking="max",
            llm_type="openai_completion",
            game_id="sokoban",
            seed=0,
        )
        assert resumed is not None
        assert resumed["checkpoint"] is not None
        assert resumed["checkpoint"].next_level_index == 2
        assert db.check_batch_harness("b-tx", expected_cli=False) is None
        assert db.check_batch_harness("b-tx", expected_cli=True) is not None


def test_export_static_site_with_no_db_produces_empty_22_game_index(
    tmp_path: Path,
) -> None:
    import json
    from puregamebench.storage.exporter import export_static_site

    web_dist = tmp_path / "web_dist"
    web_dist.mkdir()
    (web_dist / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    out_dir = tmp_path / "site"
    export_static_site(None, tmp_path / "replays", web_dist, out_dir)

    idx = json.loads((out_dir / "data" / "index.json").read_text(encoding="utf-8"))
    assert idx["benchmark_version"] == 2
    assert idx["official"]["leaderboard"] == []
    assert idx["runs"] == []
    assert len(idx["games"]) == 22
    assert not list(tmp_path.glob("*.db"))
