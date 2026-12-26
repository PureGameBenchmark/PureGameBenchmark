"""Tests for display backends (headless, TUI, WebLiveServer), static exporter, CLI, and run.py."""
from __future__ import annotations

from contextlib import closing
import gzip
import importlib.util
from io import StringIO
import json
from pathlib import Path
import random
import signal
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request
import zipfile

import pytest
from rich.console import Console

from puregamebench.core.config import ModelConfig
from puregamebench.core.events import EventBus
from puregamebench.core.orchestrator import BatchSummary, ModelBatchStats, RankedModel
from puregamebench.core.paths import RuntimePaths, resolve_paths
from puregamebench.core.protocol import (
    GameMeta,
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    StepOutcome,
    TerminalReason,
    Tier,
    VerifyResult,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import write_replay_atomic
from puregamebench.suites.generator import generate_suite


# ---------------------------------------------------------------------------
# Offline fake plugin helpers (zero real LLM calls)
# ---------------------------------------------------------------------------


class _FakeInstance:
    def __init__(self, puzzle: PuzzleSpec) -> None:
        self._puzzle = puzzle
        self._done = False

    def system_prompt(self) -> str:
        return "Solve fake puzzle."

    def initial_message(self) -> str:
        return f"Start {self._puzzle.id}"

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "solve",
                "description": "Solve puzzle",
                "parameters": {"type": "object", "properties": {}},
            }
        ]

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if name == "solve" and budget.remaining_steps >= 1:
            self._done = True
            return StepOutcome(
                feedback="Solved!",
                steps_delta=1,
                valid=True,
                terminal=TerminalReason.SOLVED,
                action_label="solve()",
                frames=[{"step": 1}],
            )
        return StepOutcome(feedback="Noop", steps_delta=0, valid=False)

    def render_ascii(self) -> str:
        return f"[{self._puzzle.id}:{'OK' if self._done else '...'}]"

    def render_rich(self) -> str:
        return f"[bold green]{self.render_ascii()}[/bold green]"

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "game_id": self._puzzle.game_id,
            "state": {"done": self._done},
        }

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class _FakePlugin:
    meta = GameMeta(
        id="fake",
        name="Fake Game",
        phase=1,
        category="logic",
        version="1.0",
        rules_version="1.0",
        has_hidden_state=False,
        default_limits={
            "easy": LevelLimits(max_duration_sec=60, max_tool_calls=10, max_steps=10),
            "medium": LevelLimits(max_duration_sec=120, max_tool_calls=20, max_steps=20),
            "hard": LevelLimits(max_duration_sec=180, max_tool_calls=30, max_steps=30),
        },
    )

    def create_instance(self, puzzle: PuzzleSpec) -> _FakeInstance:
        return _FakeInstance(puzzle)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        primary_base = {"easy": 1, "medium": 20, "hard": 50}[tier]
        payload = {"n": rng.randint(1, 10000), "tier": tier, "index": index}
        return PuzzleSpec(
            id=f"fake-{tier}-{index:02d}",
            game_id="fake",
            tier=tier,
            seed=rng.randint(1, 10**6),
            payload=payload,
            witness={"tool_calls": [{"name": "solve", "arguments": {}}]},
            puzzle_hash=compute_puzzle_hash("fake", payload, "1.0"),
            difficulty_metrics={"primary": primary_base + index},
        )

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        return VerifyResult(ok=True, errors=[])


def _make_fake_registry() -> GameRegistry:
    reg = GameRegistry()
    reg.register(_FakePlugin())
    return reg


def _seed_sample_db(
    db: BenchmarkDB, replays_dir: Path, logs_dir: Path
) -> dict[str, str]:
    """Populate DB with official (two cohorts + complete/incomplete) and custom runs."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    raw_log = logs_dir / "att_off_1.jsonl"
    raw_log.write_text(
        json.dumps(
            {
                "record_type": "turn",
                "request": {"messages": [{"role": "user", "content": "SECRET_RAW_MSG"}], "tools": []},
                "response": {"text": "hi"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Batch 1: official v0.1 complete
    db.upsert_batch(
        "batch_off_1",
        suite_type="official",
        suite_id="v0.1",
        games=["sokoban"],
        models=[
            {"model": "claude-opus", "thinking": "max", "llm_type": "anthropic_message"},
            {"model": "claude-opus", "thinking": "none", "llm_type": "anthropic_message"},
        ],
        status="complete",
        started_at="2026-12-05T01:00:00Z",
        finished_at="2026-12-05T01:10:00Z",
    )
    db.upsert_run(
        "run_off_max",
        batch_id="batch_off_1",
        game_id="sokoban",
        model="claude-opus",
        llm_type="anthropic_message",
        thinking="max",
        suite_type="official",
        suite_id="v0.1",
        suite_version="v0.1",
        rules_version="1.0",
        game_file_hash="hash_soko_v1",
        suite_manifest_hash="mhash_v1",
        expected_count=1,
        started_at="2026-12-05T01:00:00Z",
        finished_at="2026-12-05T01:05:00Z",
        status="complete",
        passed_count=1,
        total_count=1,
        weighted_score=1.0,
        max_weighted_score=1.0,
        total_input_tokens=500,
        cache_read_tokens=200,
        cache_creation_tokens=50,
        total_output_tokens=100,
        total_duration_ms=2500,
        total_steps=4,
    )
    replay_off_1 = {
        "schema_version": 1,
        "attempt_id": "att_off_1",
        "run_id": "run_off_max",
        "game_id": "sokoban",
        "level_id": "sokoban-easy-01",
        "tier": "easy",
        "puzzle_hash": "phash_easy_01",
        "model": "claude-opus",
        "thinking": "max",
        "passed": True,
        "score": 1.0,
        "terminal": "solved",
        "steps": 4,
        "tool_calls": 1,
        "chances_used": 1,
        "input_tokens": 500,
        "cache_read_tokens": 200,
        "cache_creation_tokens": 50,
        "output_tokens": 100,
        "duration_ms": 2500,
        "truncated_turns": 0,
        "initial_snapshot": {"schema_version": 1, "game_id": "sokoban", "state": {}},
        "final_snapshot": {"schema_version": 1, "game_id": "sokoban", "state": {"done": True}},
        "secret_truth": None,
        "turns": [
            {
                "turn_idx": 1,
                "t_start_ms": 0,
                "t_llm_end_ms": 100,
                "t_end_ms": 120,
                "action_label": "move('RR')",
                "result_summary": "Solved",
                "assistant_text_excerpt": "moving right",
                "reasoning_excerpt": "plan",
                "messages": [{"role": "user", "content": "LEAK_ME_IF_NOT_STRIPPED"}],
                "frames": [],
            }
        ],
    }
    write_replay_atomic(replays_dir, "att_off_1", replay_off_1)
    db.record_attempt(
        "att_off_1",
        run_id="run_off_max",
        game_id="sokoban",
        level_id="sokoban-easy-01",
        puzzle_hash="phash_easy_01",
        tier="easy",
        passed=True,
        score=1.0,
        terminal="solved",
        steps=4,
        tool_calls=1,
        chances_used=1,
        input_tokens=500,
        cache_read_tokens=200,
        cache_creation_tokens=50,
        output_tokens=100,
        duration_ms=2500,
        truncated_turns=0,
        replay_relpath="replays/att_off_1.json",
        raw_log_relpath="logs/att_off_1.jsonl",
        started_at="2026-12-05T01:00:00Z",
        finished_at="2026-12-05T01:00:03Z",
    )

    # Incomplete official run (thinking=none, missing level -> is_complete=False)
    db.upsert_run(
        "run_off_none_inc",
        batch_id="batch_off_1",
        game_id="sokoban",
        model="claude-opus",
        llm_type="anthropic_message",
        thinking="none",
        suite_type="official",
        suite_id="v0.1",
        suite_version="v0.1",
        rules_version="1.0",
        game_file_hash="hash_soko_v1",
        suite_manifest_hash="mhash_v1",
        expected_count=2,
        started_at="2026-12-05T01:06:00Z",
        finished_at="2026-12-05T01:08:00Z",
        status="interrupted",
        passed_count=0,
        total_count=1,
        weighted_score=0.0,
        max_weighted_score=3.0,
        total_input_tokens=200,
        total_output_tokens=50,
        total_duration_ms=1000,
        total_steps=2,
    )

    # Custom batch
    db.upsert_batch(
        "batch_custom_1",
        suite_type="custom",
        suite_id="custom-20261205-aaaa1111",
        games=["sokoban"],
        models=[{"model": "gpt-4o", "thinking": "none", "llm_type": "openai_completion"}],
        status="complete",
        started_at="2026-12-05T02:00:00Z",
        finished_at="2026-12-05T02:02:00Z",
    )
    db.upsert_run(
        "run_custom_1",
        batch_id="batch_custom_1",
        game_id="sokoban",
        model="gpt-4o",
        llm_type="openai_completion",
        thinking="none",
        suite_type="custom",
        suite_id="custom-20261205-aaaa1111",
        suite_version="custom",
        rules_version="1.0",
        game_file_hash="hash_custom_1",
        suite_manifest_hash="mhash_custom_1",
        expected_count=1,
        started_at="2026-12-05T02:00:00Z",
        finished_at="2026-12-05T02:02:00Z",
        status="complete",
        passed_count=1,
        total_count=1,
        weighted_score=1.0,
        max_weighted_score=1.0,
        total_input_tokens=300,
        total_output_tokens=80,
        total_duration_ms=1200,
        total_steps=3,
    )
    write_replay_atomic(
        replays_dir,
        "att_cust_1",
        {
            "schema_version": 1,
            "attempt_id": "att_cust_1",
            "run_id": "run_custom_1",
            "game_id": "sokoban",
            "level_id": "sokoban-easy-01",
            "puzzle_hash": "phash_custom_01",
            "model": "gpt-4o",
            "thinking": "none",
            "passed": True,
            "turns": [],
        },
    )
    db.record_attempt(
        "att_cust_1",
        run_id="run_custom_1",
        game_id="sokoban",
        level_id="sokoban-easy-01",
        puzzle_hash="phash_custom_01",
        tier="easy",
        passed=True,
        score=1.0,
        terminal="solved",
        steps=3,
        tool_calls=1,
        chances_used=1,
        input_tokens=300,
        output_tokens=80,
        duration_ms=1200,
        replay_relpath="replays/att_cust_1.json",
        raw_log_relpath="logs/att_cust_1.jsonl",
        started_at="2026-12-05T02:00:00Z",
        finished_at="2026-12-05T02:00:02Z",
    )
    db.flush()
    return {"official_attempt": "att_off_1", "custom_attempt": "att_cust_1"}


# ---------------------------------------------------------------------------
# 1. Static Exporter & Static Server Tests
# ---------------------------------------------------------------------------


def test_export_static_site_schema_replays_and_no_raw_messages(tmp_path: Path) -> None:
    from puregamebench.storage.exporter import export_static_site

    data_dir = tmp_path / "data"
    web_dist = tmp_path / "web_dist"
    (web_dist / "assets").mkdir(parents=True)
    (web_dist / "index.html").write_text("<html><body>PGB</body></html>", encoding="utf-8")
    (web_dist / "assets" / "app.js").write_text("console.log('pgb');", encoding="utf-8")
    out_dir = tmp_path / "site"

    with BenchmarkDB(data_dir / "benchmark.db") as db:
        ids = _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        exported = export_static_site(db, data_dir / "replays", web_dist, out_dir)

    assert exported == out_dir
    assert (out_dir / "index.html").read_text(encoding="utf-8") == "<html><body>PGB</body></html>"
    assert (out_dir / "assets" / "app.js").read_text(encoding="utf-8") == "console.log('pgb');"
    assert not (out_dir / "data" / "logs").exists()
    assert not (out_dir / "logs").exists()

    index_path = out_dir / "data" / "index.json"
    assert index_path.is_file()
    index = json.loads(index_path.read_text(encoding="utf-8"))

    assert index["schema_version"] == 1
    assert "generated_at" in index
    assert isinstance(index["games"], list) and any(g["id"] == "sokoban" for g in index["games"])
    assert len(index["official_groups"]) == 1
    assert index["official_groups"][0]["suite_version"] == "v0.1"
    assert index["official"]["leaderboard"][0]["model"] == "claude-opus"
    assert index["official"]["leaderboard"][0]["thinking"] == "max"
    assert len(index["custom"]["runs"]) == 1
    assert index["custom"]["runs"][0]["suite_id"] == "custom-20261205-aaaa1111"

    runs_by_id = {r["run_id"]: r for r in index["runs"]}
    assert runs_by_id["run_off_max"]["is_complete"] is True
    assert runs_by_id["run_off_none_inc"]["is_complete"] is False
    assert runs_by_id["run_off_none_inc"]["thinking"] == "none"

    attempts_by_id = {a["attempt_id"]: a for a in index["attempts_index"]}
    att = attempts_by_id[ids["official_attempt"]]
    assert att["puzzle_hash"] == "phash_easy_01"
    assert att["model"] == "claude-opus"
    assert att["thinking"] == "max"
    assert att["suite_type"] == "official"
    assert att["replay_url"] == f"data/replays/{ids['official_attempt']}.json"
    assert "raw_log_relpath" not in att
    assert "messages" not in att

    # Verify replays copied and stripped of raw messages/logs
    for aid in ids.values():
        rpath = out_dir / "data" / "replays" / f"{aid}.json"
        assert rpath.is_file()
        rdata = json.loads(rpath.read_text(encoding="utf-8"))
        assert "messages" not in rdata
        for t in rdata.get("turns", []):
            assert "messages" not in t

    # Whole exported site tree must not contain raw log secret or raw "messages" JSON field
    for p in out_dir.rglob("*"):
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert "SECRET_RAW_MSG" not in txt
            assert "LEAK_ME_IF_NOT_STRIPPED" not in txt
            if p.suffix == ".json":
                assert '"messages"' not in txt


def test_export_static_site_and_replay_file_permissions_0644(tmp_path: Path) -> None:
    from puregamebench.storage.exporter import export_static_site

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "site"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        ids = _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        export_static_site(db, data_dir / "replays", tmp_path / "no_dist", out_dir)

    assert stat.S_IMODE((out_dir / "data" / "index.json").stat().st_mode) == 0o644
    for aid in ids.values():
        src_replay = data_dir / "replays" / f"{aid}.json"
        exported_replay = out_dir / "data" / "replays" / f"{aid}.json"
        assert stat.S_IMODE(src_replay.stat().st_mode) == 0o644
        assert stat.S_IMODE(exported_replay.stat().st_mode) == 0o644


def test_export_static_site_handles_zip_traversable_and_missing_web_dist(tmp_path: Path) -> None:
    from puregamebench.storage.exporter import export_static_site

    data_dir = tmp_path / "data"
    zip_path = tmp_path / "pkg.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("web_dist/index.html", "<html>zip</html>")
        zf.writestr("web_dist/assets/style.css", "body{}")

    traversable = zipfile.Path(zip_path, at="web_dist/")
    out1 = tmp_path / "site_zip"
    out2 = tmp_path / "site_fallback"

    with BenchmarkDB(data_dir / "benchmark.db") as db:
        _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        export_static_site(db, data_dir / "replays", traversable, out1)
        export_static_site(db, data_dir / "replays", tmp_path / "nonexistent_dist", out2)

    assert (out1 / "index.html").read_text(encoding="utf-8") == "<html>zip</html>"
    assert (out1 / "assets" / "style.css").read_text(encoding="utf-8") == "body{}"
    assert (out2 / "index.html").is_file()
    assert (out2 / "data" / "index.json").is_file()


def test_start_and_serve_static_site(tmp_path: Path) -> None:
    from puregamebench.storage.exporter import serve_static_site, start_static_server

    with pytest.raises(FileNotFoundError):
        serve_static_site(tmp_path / "missing_site")

    site = tmp_path / "site"
    (site / "data").mkdir(parents=True)
    (site / "index.html").write_text("<h1>Leaderboard</h1>", encoding="utf-8")
    (site / "data" / "index.json").write_text('{"ok":true}', encoding="utf-8")

    server, thread, url = start_static_server(site, host="127.0.0.1", port=0)
    try:
        with urllib.request.urlopen(f"{url}index.html", timeout=3) as resp:
            assert resp.status == 200
            assert b"Leaderboard" in resp.read()
        with urllib.request.urlopen(f"{url}data/index.json", timeout=3) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode("utf-8")) == {"ok": True}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# ---------------------------------------------------------------------------
# 2. Headless Display, TUI (wide & narrow), and ASCII Podium Tests
# ---------------------------------------------------------------------------


def _publish_sample_three_slots(bus: EventBus) -> None:
    bus.publish(
        "batch_started",
        {
            "batch_id": "b1",
            "suite_type": "official",
            "suite_id": "v0.1",
            "suite_version": "v0.1",
            "games": ["sokoban"],
            "models": [
                {"model": "model-a", "thinking": "none", "llm_type": "openai_completion"},
                {"model": "model-b", "thinking": "max", "llm_type": "anthropic_message"},
                {"model": "model-c", "thinking": "none", "llm_type": "openai_response"},
            ],
            "display_concurrency": 3,
            "resumed": False,
            "total_levels": 2,
        },
    )
    for slot, model, thinking in [
        (0, "model-a", "none"),
        (1, "model-b", "max"),
        (2, "model-c", "none"),
    ]:
        bus.publish(
            "slot_assigned",
            {"batch_id": "b1", "slot": slot, "model": model, "thinking": thinking, "llm_type": "openai_completion"},
        )
        bus.publish(
            "model_started",
            {
                "batch_id": "b1",
                "slot": slot,
                "model": model,
                "thinking": thinking,
                "llm_type": "openai_completion",
                "games": ["sokoban"],
                "total_levels": 2,
            },
        )
        bus.publish(
            "level_started",
            {
                "batch_id": "b1",
                "slot": slot,
                "run_id": f"r{slot}",
                "attempt_id": f"a{slot}",
                "game_id": "sokoban",
                "level_id": "sokoban-easy-01",
                "tier": "easy",
                "puzzle_hash": "ph1",
                "model": model,
                "thinking": thinking,
                "max_steps": 50,
                "max_tool_calls": 20,
                "max_chances": 3,
                "max_duration_sec": 600,
                "level_index": 1,
                "levels_total": 2,
                "snapshot": {"schema_version": 1, "game_id": "sokoban", "state": {"slot": slot}},
                "ascii": "###\n#@#\n###",
                "rich_markup": "[bold cyan]###\n#@#\n###[/bold cyan]",
            },
        )
        bus.publish(
            "turn_started",
            {
                "slot": slot,
                "run_id": f"r{slot}",
                "attempt_id": f"a{slot}",
                "game_id": "sokoban",
                "level_id": "sokoban-easy-01",
                "turn_idx": 1,
                "chances_used": 1,
                "steps_in_chance": 0,
                "total_steps": 0,
                "tool_calls_used": 0,
                "remaining_calls": 20,
                "remaining_steps": 50,
                "query_preview": "Move box to goal",
            },
        )
        bus.publish(
            "token_delta",
            {"slot": slot, "run_id": f"r{slot}", "attempt_id": f"a{slot}", "turn_idx": 1, "delta": "Moving right..."},
        )
        bus.publish(
            "token_counts",
            {
                "slot": slot,
                "run_id": f"r{slot}",
                "attempt_id": f"a{slot}",
                "turn_idx": 1,
                "input_tokens": 120 + slot * 10,
                "output_tokens": 30 + slot * 5,
                "turn_input_tokens": 120,
                "turn_output_tokens": 30,
            },
        )
        bus.publish(
            "frame_emitted",
            {
                "slot": slot,
                "run_id": f"r{slot}",
                "attempt_id": f"a{slot}",
                "game_id": "sokoban",
                "level_id": "sokoban-easy-01",
                "turn_idx": 1,
                "tool_name": "move",
                "action_label": "move(R)",
                "valid": True,
                "steps_delta": 1,
                "steps_in_chance": 1,
                "total_steps": 1,
                "tool_calls_used": 1,
                "chances_used": 1,
                "chance_reset": False,
                "frames": [{"dx": 1}],
                "snapshot": {"schema_version": 1, "game_id": "sokoban", "state": {"slot": slot, "moved": True}},
                "ascii": "###\n# @#\n###",
                "rich_markup": "[green]###\n# @#\n###[/green]",
                "feedback_preview": "Moved right",
            },
        )


def test_headless_display_quiet_and_verbose() -> None:
    from puregamebench.display.headless import HeadlessDisplay

    bus_quiet = EventBus()
    out_quiet = StringIO()
    with HeadlessDisplay(bus_quiet, quiet=True, stream=out_quiet):
        _publish_sample_three_slots(bus_quiet)
        bus_quiet.publish(
            "batch_finished",
            {
                "batch_id": "b1",
                "status": "complete",
                "interrupted": False,
                "common_level_keys": None,
                "ranking": [
                    {
                        "rank": 1,
                        "model": "model-a",
                        "thinking": "none",
                        "weighted_score": 2.0,
                        "max_weighted_score": 2.0,
                        "passed_count": 2,
                        "evaluated_count": 2,
                        "completed_count": 2,
                        "total_count": 2,
                        "pass_rate": 1.0,
                        "total_input_tokens": 200,
                        "cache_read_tokens": 50,
                        "cache_creation_tokens": 0,
                        "total_output_tokens": 40,
                        "total_tokens": 240,
                        "total_duration_ms": 1500,
                        "total_steps": 5,
                        "truncated_levels": 0,
                    }
                ],
            },
        )
    assert out_quiet.getvalue() == ""

    bus_verbose = EventBus()
    out_verbose = StringIO()
    with HeadlessDisplay(bus_verbose, quiet=False, stream=out_verbose):
        _publish_sample_three_slots(bus_verbose)
        bus_verbose.publish(
            "level_finished",
            {
                "batch_id": "b1",
                "slot": 0,
                "run_id": "r0",
                "attempt_id": "a0",
                "game_id": "sokoban",
                "level_id": "sokoban-easy-01",
                "tier": "easy",
                "puzzle_hash": "ph1",
                "model": "model-a",
                "thinking": "none",
                "passed": True,
                "score": 1.0,
                "terminal": "solved",
                "steps": 1,
                "tool_calls": 1,
                "chances_used": 1,
                "input_tokens": 120,
                "cache_read_tokens": 20,
                "cache_creation_tokens": 0,
                "output_tokens": 30,
                "duration_ms": 500,
                "truncated_turns": 0,
            },
        )
        bus_verbose.publish(
            "batch_finished",
            {
                "batch_id": "b1",
                "status": "complete",
                "interrupted": False,
                "common_level_keys": None,
                "ranking": [
                    {
                        "rank": 1,
                        "model": "model-a",
                        "thinking": "none",
                        "weighted_score": 1.0,
                        "max_weighted_score": 1.0,
                        "passed_count": 1,
                        "evaluated_count": 1,
                        "completed_count": 1,
                        "total_count": 1,
                        "pass_rate": 1.0,
                        "total_input_tokens": 120,
                        "cache_read_tokens": 20,
                        "cache_creation_tokens": 0,
                        "total_output_tokens": 30,
                        "total_tokens": 150,
                        "total_duration_ms": 500,
                        "total_steps": 1,
                        "truncated_levels": 0,
                    }
                ],
            },
        )
    text = out_verbose.getvalue()
    assert "sokoban-easy-01" in text
    assert "#1" in text
    assert "model-a" in text


def test_tui_renders_wide_and_narrow_terminals_without_error() -> None:
    from puregamebench.display.tui import TUI

    bus = EventBus()
    sub = bus.subscribe(maxsize=256)
    _publish_sample_three_slots(bus)
    events = sub.drain()
    sub.close()

    for width, height in [(160, 45), (100, 40), (75, 35)]:
        console = Console(width=width, height=height, force_terminal=True, record=True)
        tui = TUI(console=console, screen=False)
        for ev in events:
            tui.handle_event(ev)
        renderable = tui.render()
        with console.capture() as cap:
            console.print(renderable)
        rendered = cap.get()
        assert "model-a" in rendered
        assert "model-b" in rendered
        assert "model-c" in rendered


def test_tui_live_context_consumes_event_bus() -> None:
    from puregamebench.display.tui import TUI

    bus = EventBus()
    console = Console(file=StringIO(), width=140, height=40, force_terminal=False)
    with TUI(bus, console=console, screen=False, refresh_per_second=4.0) as tui:
        _publish_sample_three_slots(bus)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not tui.slot_snapshot(2):
            time.sleep(0.02)
    assert tui.slot_snapshot(0)["model"] == "model-a"
    assert tui.slot_snapshot(2)["model"] == "model-c"


def test_render_podium_ascii_shows_ranks_and_interrupted_common_levels() -> None:
    from puregamebench.display.tui import render_podium_ascii

    ranking = [
        RankedModel(
            rank=1,
            model="claude-opus",
            thinking="max",
            weighted_score=10.0,
            max_weighted_score=12.0,
            passed_count=4,
            evaluated_count=5,
            completed_count=7,
            total_count=9,
            pass_rate=0.8,
            total_input_tokens=10000,
            cache_read_tokens=4000,
            cache_creation_tokens=500,
            total_output_tokens=2000,
            total_tokens=12000,
            total_duration_ms=15400,
            total_steps=32,
            truncated_levels=0,
        ),
        RankedModel(
            rank=2,
            model="gpt-6",
            thinking="none",
            weighted_score=8.0,
            max_weighted_score=12.0,
            passed_count=3,
            evaluated_count=5,
            completed_count=6,
            total_count=9,
            pass_rate=0.6,
            total_input_tokens=14000,
            cache_read_tokens=0,
            cache_creation_tokens=0,
            total_output_tokens=3000,
            total_tokens=17000,
            total_duration_ms=22100,
            total_steps=40,
            truncated_levels=1,
        ),
        RankedModel(
            rank=3,
            model="deepseek-r",
            thinking="max",
            weighted_score=6.0,
            max_weighted_score=12.0,
            passed_count=2,
            evaluated_count=5,
            completed_count=5,
            total_count=9,
            pass_rate=0.4,
            total_input_tokens=8000,
            cache_read_tokens=2000,
            cache_creation_tokens=0,
            total_output_tokens=1500,
            total_tokens=9500,
            total_duration_ms=9800,
            total_steps=20,
            truncated_levels=0,
        ),
    ]

    podium_normal = render_podium_ascii(ranking, interrupted=False)
    assert "#1" in podium_normal
    assert "#2" in podium_normal
    assert "#3" in podium_normal
    assert "claude-opus" in podium_normal
    assert "gpt-6" in podium_normal
    assert "deepseek-r" in podium_normal
    assert "12.0k" in podium_normal or "12000" in podium_normal
    assert "Cache" in podium_normal

    podium_no_cache = render_podium_ascii(ranking, interrupted=False, show_cache=False)
    assert "Cache" not in podium_no_cache
    assert "4.5k" not in podium_no_cache
    no_cache_lines = podium_no_cache.splitlines()
    assert len(no_cache_lines[0]) == len(no_cache_lines[3]) == len(no_cache_lines[4]) == 101

    podium_compact = render_podium_ascii(
        ranking,
        interrupted=False,
        show_cache=False,
        show_pass_pct=False,
        time_minutes_only=True,
    )
    assert "Cache" not in podium_compact
    assert "%" not in podium_compact
    assert "15.4s" not in podium_compact
    assert "0m" in podium_compact
    assert "4/5" in podium_compact
    compact_lines = podium_compact.splitlines()
    assert len(compact_lines[0]) == len(compact_lines[3]) == len(compact_lines[4]) == 94

    podium_int = render_podium_ascii(
        ranking, interrupted=True, common_level_count=5
    )
    assert "5" in podium_int
    assert "interrupted" in podium_int.lower() or "intersection" in podium_int.lower()


# ---------------------------------------------------------------------------
# 3. WebLiveServer Tests
# ---------------------------------------------------------------------------


def test_web_live_server_http_and_late_join_state_sync(tmp_path: Path) -> None:
    from websockets.sync.client import connect
    from puregamebench.display.web_server import WebLiveServer

    web_dist = tmp_path / "web_dist"
    (web_dist / "assets").mkdir(parents=True)
    (web_dist / "index.html").write_text("<html>Live UI</html>", encoding="utf-8")
    (web_dist / "assets" / "main.js").write_text("export default 1;", encoding="utf-8")

    bus = EventBus()
    with WebLiveServer(bus, web_dist_dir=web_dist, host="127.0.0.1", port=0) as server:
        assert server.port > 0
        assert server.url == f"http://127.0.0.1:{server.port}/#/live"
        assert server.ws_url == f"ws://127.0.0.1:{server.port}/ws"

        # Publish events BEFORE client connects
        _publish_sample_three_slots(bus)

        # Wait until server consumer thread ingests the events
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            snap = server.get_state_sync()
            s0 = snap["slots"].get("0", {})
            if s0.get("current_level", {}).get("snapshot", {}).get("state", {}).get("moved"):
                break
            time.sleep(0.02)

        # Verify static HTTP serving on same port
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/", timeout=3) as resp:
            assert resp.status == 200
            assert b"Live UI" in resp.read()
        with urllib.request.urlopen(
            f"http://127.0.0.1:{server.port}/assets/main.js", timeout=3
        ) as resp:
            assert resp.status == 200
            assert b"export default 1;" in resp.read()
        with pytest.raises(urllib.error.HTTPError) as err_info:
            urllib.request.urlopen(
                f"http://127.0.0.1:{server.port}/../secret.txt", timeout=3
            )
        assert err_info.value.code in (400, 403, 404)

        # Late-joining WebSocket client immediately gets state_sync
        with connect(server.ws_url, open_timeout=3) as ws:
            first = json.loads(ws.recv(timeout=3))
            assert first["type"] == "state_sync"
            payload = first["payload"]
            assert payload["schema_version"] == 1
            assert payload["batch"]["batch_id"] == "b1"
            assert payload["slots"]["0"]["model"] == "model-a"
            assert payload["slots"]["0"]["current_level"]["snapshot"]["state"]["moved"] is True
            assert payload["slots"]["1"]["thinking"] == "max"

            # Subsequent live events stream directly to connected client
            bus.publish(
                "batch_finished",
                {
                    "batch_id": "b1",
                    "status": "complete",
                    "interrupted": False,
                    "common_level_keys": None,
                    "ranking": [{"rank": 1, "model": "model-a", "thinking": "none"}],
                },
            )
            msg = json.loads(ws.recv(timeout=3))
            assert msg["type"] == "batch_finished"
            assert msg["payload"]["status"] == "complete"


def test_web_live_server_missing_websockets_raises_install_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from puregamebench.display.web_server import ensure_websockets_available

    monkeypatch.setitem(sys.modules, "websockets", None)
    with pytest.raises(ImportError, match=r'pip install "puregamebench\[web\]"'):
        ensure_websockets_available()


# ---------------------------------------------------------------------------
# 4. CLI & run.py Tests
# ---------------------------------------------------------------------------


def test_cli_list_games_and_generate_and_verify_suite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)

    rc = cli.main(["list-games", "--ver", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "fake" in out
    assert "Fake Game" in out

    # --freeze-official without --force must fail cleanly (exit 1)
    custom_dir = tmp_path / "custom"
    rc_deny = cli.main(
        [
            "generate",
            "--games",
            "fake",
            "--per-tier",
            "2",
            "--seed",
            "42",
            "--freeze-official",
            "--custom-dir",
            str(custom_dir),
        ]
    )
    assert rc_deny == 1
    assert "force" in capsys.readouterr().err.lower()

    # Generate custom suite
    rc_gen = cli.main(
        [
            "generate",
            "--games",
            "fake",
            "--per-tier",
            "2",
            "--seed",
            "42",
            "--workers",
            "1",
            "--custom-dir",
            str(custom_dir),
        ]
    )
    assert rc_gen == 0
    assert (custom_dir / "manifest.json").is_file()
    assert (custom_dir / "fake.json").is_file()

    # Verify custom suite allows arbitrary puzzle counts per tier (--per-tier 2)
    rc_custom_verify = cli.main(
        ["verify-suite", "--ver", "1", "--suite", "custom", "--custom-dir", str(custom_dir)]
    )
    assert rc_custom_verify == 0

    # Official suite verification strictly requires 15 puzzles per game (5 per tier)
    partial_official = tmp_path / "partial_official"
    generate_suite(
        reg,
        partial_official,
        suite_type="official",
        games=["fake"],
        per_tier=2,
        seed=42,
        max_workers=1,
        allow_official_overwrite=True,
    )
    orig_resolve = cli.resolve_paths
    monkeypatch.setattr(
        cli,
        "resolve_paths",
        lambda **kw: RuntimePaths(
            **{**orig_resolve(**kw).__dict__, "official_dir": partial_official}
        ),
    )
    rc_bad_official = cli.main(["verify-suite", "--ver", "1", "--suite", "official"])
    assert rc_bad_official == 1
    monkeypatch.setattr(cli, "resolve_paths", orig_resolve)

    # Generate full 5 per tier (official default) and verify cleanly
    rc_gen5 = cli.main(
        [
            "generate",
            "--games",
            "fake",
            "--per-tier",
            "5",
            "--seed",
            "42",
            "--workers",
            "1",
            "--custom-dir",
            str(custom_dir),
        ]
    )
    assert rc_gen5 == 0
    rc_ok_verify = cli.main(
        ["verify-suite", "--ver", "1", "--suite", "custom", "--custom-dir", str(custom_dir)]
    )
    assert rc_ok_verify == 0


def test_cli_generate_freeze_official_force_blocks_unpacked_wheel_posix_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)

    bundled_official = tmp_path / "site_packages" / "puregamebench" / "_bundled" / "official"
    bundled_official.mkdir(parents=True)
    sentinel = bundled_official / "sentinel.txt"
    sentinel.write_text("immutable", encoding="utf-8")

    wheel_paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=bundled_official,
        custom_dir=tmp_path / "custom",
        web_dist_dir=tmp_path / "site_packages" / "puregamebench" / "_bundled" / "web_dist",
        repo_root=None,
    )
    monkeypatch.setattr(cli, "resolve_paths", lambda **kwargs: wheel_paths)

    rc = cli.main(
        [
            "generate",
            "--games",
            "fake",
            "--per-tier",
            "1",
            "--freeze-official",
            "--force",
        ]
    )
    assert rc == 1
    assert "read-only bundled" in capsys.readouterr().err.lower()
    assert sentinel.read_text(encoding="utf-8") == "immutable"
    assert not (bundled_official / "manifest.json").exists()
    assert not (bundled_official / "fake.json").exists()


def test_cli_run_parses_options_resume_custom_and_export_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from puregamebench import cli

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)

    custom_dir = tmp_path / "custom"
    generate_suite(reg, custom_dir, "custom", ["fake"], per_tier=1, seed=7, max_workers=1)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "- llm_model: mock-m1\n"
        "  llm_base_url: https://example.invalid/v1\n"
        "  llm_auth_token: tok\n"
        "  llm_type: openai_completion\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "data"
    export_json = tmp_path / "batch_out.json"

    captured_calls: list[dict[str, Any]] = []

    class _StubOrchestrator:
        def __init__(self, db, event_bus, logs_dir, replays_dir, **kwargs):
            self.db = db
            self.bus = event_bus

        def run_batch(
            self,
            models,
            games_and_puzzles,
            suite_meta=None,
            display_concurrency=3,
            resume_batch_id=None,
            stop_event=None,
        ):
            captured_calls.append(
                {
                    "models": models,
                    "games": [g.meta.id for g, _ in games_and_puzzles],
                    "puzzles": {g.meta.id: [p.id for p in ps] for g, ps in games_and_puzzles},
                    "suite_type": suite_meta.suite_type,
                    "display_concurrency": display_concurrency,
                    "resume_batch_id": resume_batch_id,
                }
            )
            self.db.upsert_batch(
                "batch_xyz",
                suite_type="custom",
                suite_id=suite_meta.suite_id,
                games=["fake"],
                models=[{"model": models[0].llm_model, "thinking": models[0].thinking}],
                status="complete",
            )
            self.db.flush()
            self.bus.publish(
                "batch_finished",
                {"batch_id": "batch_xyz", "status": "complete", "interrupted": False, "ranking": []},
            )
            return BatchSummary(
                batch_id="batch_xyz",
                status="complete",
                interrupted=False,
                suite_type="custom",
                suite_id=suite_meta.suite_id,
                games=["fake"],
                models=[ModelBatchStats(model=models[0].llm_model, thinking=models[0].thinking)],
                ranking=[
                    RankedModel(
                        rank=1,
                        model=models[0].llm_model,
                        thinking=models[0].thinking,
                        weighted_score=1.0,
                        max_weighted_score=1.0,
                        passed_count=1,
                        evaluated_count=1,
                        completed_count=1,
                        total_count=1,
                        pass_rate=1.0,
                        total_input_tokens=10,
                        cache_read_tokens=0,
                        cache_creation_tokens=0,
                        total_output_tokens=5,
                        total_tokens=15,
                        total_duration_ms=100,
                        total_steps=1,
                        truncated_levels=0,
                    )
                ],
            )

    monkeypatch.setattr(cli, "Orchestrator", _StubOrchestrator)

    # First run with --display tui,web, --suite custom, --tier easy, --thinking max, --export-json
    rc = cli.main(
        [
            "run",
            "--ver",
            "1",
            "--games",
            "fake",
            "--models",
            "mock-m1",
            "--suite",
            "custom",
            "--tier",
            "easy",
            "--levels",
            "fake-easy-01",
            "--game-opt",
            "size=2",
            "--display",
            "tui,web",
            "--port",
            "0",
            "--thinking",
            "max",
            "--export-json",
            str(export_json),
            "--config",
            str(cfg_path),
            "--data-dir",
            str(data_dir),
            "--custom-dir",
            str(custom_dir),
        ]
    )
    assert rc == 0
    assert len(captured_calls) == 1
    c0 = captured_calls[0]
    assert c0["suite_type"] == "custom"
    assert c0["display_concurrency"] == 3
    assert c0["models"][0].thinking == "max"
    assert c0["puzzles"]["fake"] == ["fake-easy-01"]
    assert export_json.is_file()
    exported = json.loads(export_json.read_text(encoding="utf-8"))
    assert exported["batch_id"] == "batch_xyz"
    assert exported["ranking"][0]["thinking"] == "max"

    # Resume with --resume batch_xyz and --display none --quiet
    rc_res = cli.main(
        [
            "run",
            "--ver",
            "1",
            "--resume",
            "batch_xyz",
            "--display",
            "none",
            "--quiet",
            "--config",
            str(cfg_path),
            "--data-dir",
            str(data_dir),
            "--custom-dir",
            str(custom_dir),
        ]
    )
    assert rc_res == 0
    assert captured_calls[1]["resume_batch_id"] == "batch_xyz"
    assert captured_calls[1]["suite_type"] == "custom"
    assert captured_calls[1]["games"] == ["fake"]


def test_cli_run_missing_websockets_exits_with_install_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    monkeypatch.setitem(sys.modules, "websockets", None)
    rc = cli.main(["run", "--ver", "1", "--display", "web", "--data-dir", str(tmp_path / "data")])
    assert rc != 0
    err = capsys.readouterr().err
    assert 'pip install "puregamebench[web]"' in err


def test_cli_run_sigint_sets_stop_event_and_returns_130(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)
    custom_dir = tmp_path / "custom"
    generate_suite(reg, custom_dir, "custom", ["fake"], per_tier=1, seed=9, max_workers=1)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "- llm_model: mock-m1\n"
        "  llm_base_url: https://example.invalid/v1\n"
        "  llm_auth_token: tok\n"
        "  llm_type: openai_completion\n",
        encoding="utf-8",
    )

    observed_stop = {"set": False}

    class _SigintOrchestrator:
        def __init__(self, *args, **kwargs):
            pass

        def run_batch(self, models, games_and_puzzles, suite_meta=None, display_concurrency=3, resume_batch_id=None, stop_event=None):
            signal.raise_signal(signal.SIGINT)
            observed_stop["set"] = bool(stop_event is not None and stop_event.is_set())
            return BatchSummary(
                batch_id="b_int",
                status="interrupted",
                interrupted=True,
                suite_type="custom",
                suite_id=suite_meta.suite_id,
                games=["fake"],
                models=[],
                ranking=[],
                common_level_keys=set(),
            )

    monkeypatch.setattr(cli, "Orchestrator", _SigintOrchestrator)
    rc = cli.main(
        [
            "run",
            "--ver",
            "1",
            "--games",
            "fake",
            "--models",
            "mock-m1",
            "--suite",
            "custom",
            "--display",
            "none",
            "--quiet",
            "--config",
            str(cfg_path),
            "--data-dir",
            str(tmp_path / "data"),
            "--custom-dir",
            str(custom_dir),
        ]
    )
    assert observed_stop["set"] is True
    assert rc == 130
    err = capsys.readouterr().err
    assert "b_int" in err
    assert "pgb run --ver 1 --resume b_int" in err


def test_cli_leaderboard_show_build_serve(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        _seed_sample_db(db, data_dir / "replays", data_dir / "logs")

    rc_show = cli.main(["leaderboard", "show", "--ver", "1", "--suite", "official", "--data-dir", str(data_dir)])
    assert rc_show == 0
    out_show = capsys.readouterr().out
    assert "claude-opus" in out_show

    web_dist = tmp_path / "web_dist"
    web_dist.mkdir()
    (web_dist / "index.html").write_text("<html>LB</html>", encoding="utf-8")
    out_site = tmp_path / "built_site"

    rc_build = cli.main(
        [
            "leaderboard",
            "build",
            "--ver",
            "1",
            "--data-dir",
            str(data_dir),
            "--out",
            str(out_site),
            "--web-dist",
            str(web_dist),
        ]
    )
    assert rc_build == 0
    assert (out_site / "index.html").is_file()
    assert (out_site / "data" / "index.json").is_file()

    served_calls: list[tuple[Path, str, int]] = []
    monkeypatch.setattr(
        cli,
        "serve_static_site",
        lambda d, host="127.0.0.1", port=8080: served_calls.append((Path(d), host, port)),
    )
    rc_serve = cli.main(
        ["leaderboard", "serve", "--dir", str(out_site), "--port", "9123"]
    )
    assert rc_serve == 0
    assert served_calls == [(out_site, "127.0.0.1", 9123)]


def test_cli_leaderboard_rename_updates_runs_and_batch_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    data_dir = tmp_path / "data"
    data_args = ["--data-dir", str(data_dir)]
    config = tmp_path / "config.yaml"
    config.write_text(
        "- llm_model: claude-opus\n"
        "  llm_base_url: https://example.invalid/v1\n"
        "  llm_type: anthropic_message\n"
        "  llm_price: 2/10\n",
        encoding="utf-8",
    )
    rename = ["leaderboard", "rename", "--ver", "1", "--config", str(config), "claude-opus"]
    new_model = "provider/新模型's"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        db.upsert_batch(
            "batch_off_1", status="complete",
            ranking=[{"model": "claude-opus", "note": "claude-opus", "weighted_score": 1.0}],
        )
        db.upsert_batch("batch_pending", models=[{"model": "pending-model"}])
        before_runs = db.query_all_runs()
        before_attempts = db.query_attempts()

        assert cli.main([*rename, "gpt-4o", *data_args]) == 1
        assert cli.main([*rename, "pending-model", *data_args]) == 1
        assert db.query_all_runs() == before_runs

        assert cli.main([*rename, new_model, *data_args]) == 0
        assert db.query_all_runs() == [
            {**run, "model": new_model} if run["model"] == "claude-opus" else run
            for run in before_runs
        ]
        assert db.query_attempts() == before_attempts
        batch = db.get_batch("batch_off_1")
        assert batch is not None
        assert {entry["model"] for entry in json.loads(batch["models_json"])} == {new_model}
        assert json.loads(batch["ranking_json"]) == [
            {"model": new_model, "note": "claude-opus", "weighted_score": 1.0}
        ]
        assert cli.main([*rename, "another-model", *data_args]) == 1
        assert db.query_official_leaderboard()["leaderboard"][0]["model"] == new_model

        assert cli.main([
            "leaderboard", "rename", "--ver", "1", new_model, "final-name", *data_args,
            "--config", str(tmp_path / "missing.yaml"),
        ]) == 0

    capsys.readouterr()
    assert cli.main([
        "leaderboard", "show", "--ver", "1", "--json", *data_args, "--config", str(tmp_path / "missing.yaml"),
    ]) == 0
    board = json.loads(capsys.readouterr().out)["leaderboard"]
    assert board[0]["model"] == "final-name"
    assert board[0]["input_price_per_1m"] == 2
    assert board[0]["output_price_per_1m"] == 10
    assert board[0]["total_cost_usd"] == pytest.approx(0.002)


def test_cli_leaderboard_rename_supports_unique_wildcard_and_rejects_ambiguous(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    data_dir = tmp_path / "data"
    data_args = ["--data-dir", str(data_dir)]
    config = tmp_path / "config.yaml"
    config.write_text(
        "- llm_model: sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4\n"
        "  llm_base_url: https://example.invalid/v1\n"
        "  llm_type: openai_completion\n"
        "  llm_price: 1/4\n",
        encoding="utf-8",
    )
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        db.upsert_batch(
            "b-wild",
            suite_type="official",
            suite_id="v1.2",
            games=["sokoban"],
            models=[
                {"model": "sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4", "thinking": "max"},
                {"model": "deepseek-flash-v4.1-1027", "thinking": "max"},
                {"model": "deepseek-flash-v4.1-1214", "thinking": "max"},
            ],
            status="complete",
        )
        for idx, model in enumerate(
            (
                "sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4",
                "deepseek-flash-v4.1-1027",
                "deepseek-flash-v4.1-1214",
            )
        ):
            db.upsert_run(
                f"r-wild-{idx}",
                batch_id="b-wild",
                game_id="sokoban",
                model=model,
                thinking="max",
                suite_type="official",
                suite_id="v1.2",
                suite_version="v1.2",
                rules_version="2.0",
                game_file_hash="h-sok",
                expected_count=15,
                total_count=15,
                passed_count=10,
                weighted_score=20.0,
                max_weighted_score=37.5,
                total_input_tokens=1_000_000,
                total_output_tokens=0,
                finished_at=f"2026-12-20T0{idx}:00:00Z",
                status="complete",
            )
        db.flush()
        before_runs = db.query_all_runs()

        # Multiple wildcard matches must fail and leave DB untouched.
        assert (
            cli.main([
                "leaderboard", "rename", "--ver", "1", "deepseek-flash-*", "deepseek-renamed",
                "--config", str(config), *data_args,
            ])
            == 1
        )
        err = capsys.readouterr().err
        assert "Multiple models match" in err
        assert "deepseek-flash-v4.1-1027" in err
        assert "deepseek-flash-v4.1-1214" in err
        assert db.query_all_runs() == before_runs

        # No wildcard matches must fail cleanly.
        assert (
            cli.main([
                "leaderboard", "rename", "--ver", "1", "no-such-model-*", "renamed",
                "--config", str(config), *data_args,
            ])
            == 1
        )
        assert "Model not found" in capsys.readouterr().err

        # Wildcard resolving to the exact same new name must fail cleanly.
        assert (
            cli.main([
                "leaderboard", "rename", "--ver", "1", "sojufx/NemoChonk-Nano-95B-A7B*",
                "sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4",
                "--config", str(config), *data_args,
            ])
            == 1
        )
        capsys.readouterr()

        # Unique wildcard match succeeds, prints resolved name, and preserves config price.
        assert (
            cli.main([
                "leaderboard", "rename", "--ver", "1", "sojufx/NemoChonk-Nano-95B-A7B*",
                "Mistral-5-Nano", "--config", str(config), *data_args,
            ])
            == 0
        )
        out = capsys.readouterr().out
        assert "sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4" in out
        assert "Mistral-5-Nano" in out

    assert cli.main([
        "leaderboard", "show", "--ver", "1", "--json", *data_args, "--config", str(tmp_path / "missing.yaml"),
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    entries = {e["model"]: e for e in payload["partial_leaderboard"]}
    assert "Mistral-5-Nano" in entries
    assert entries["Mistral-5-Nano"]["input_price_per_1m"] == 1
    assert entries["Mistral-5-Nano"]["output_price_per_1m"] == 4
    assert entries["Mistral-5-Nano"]["total_cost_usd"] == pytest.approx(1.0)


def test_cli_leaderboard_show_uses_saved_price_after_earlier_rename(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        db.upsert_batch(
            "batch_custom_1", status="complete",
            ranking=[{"model": "gpt-4o", "input_price_per_1m": 0.15, "output_price_per_1m": 0.60}],
        )

    assert cli.main([
        "leaderboard", "show", "--ver", "1", "--suite", "custom", "--json",
        "--data-dir", str(data_dir), "--config", str(tmp_path / "missing.yaml"),
    ]) == 0
    entry = json.loads(capsys.readouterr().out)["leaderboard"][0]
    assert entry["input_price_per_1m"] == 0.15
    assert entry["output_price_per_1m"] == 0.60
    assert entry["total_cost_usd"] == pytest.approx(0.000093)


def test_cli_leaderboard_backup_restores_full_database(tmp_path: Path) -> None:
    from puregamebench import cli

    data_dir = tmp_path / "data"
    output = tmp_path / "backups" / "b1.sql.gz"
    backup = ["leaderboard", "backup", "--ver", "1", str(output), "--data-dir", str(data_dir)]
    assert cli.main(backup) == 1
    assert not data_dir.exists()
    assert not output.exists()

    db_path = data_dir / "benchmark.db"
    with BenchmarkDB(db_path) as db:
        _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        assert db_path.with_name("benchmark.db-wal").stat().st_size > 0
        assert cli.main(backup) == 0

    dump = gzip.open(output, "rt", encoding="utf-8")
    with dump, closing(sqlite3.connect(":memory:")) as restored:
        restored.executescript(dump.read())
        with closing(sqlite3.connect(db_path)) as source:
            assert list(restored.iterdump()) == list(source.iterdump())
        assert restored.execute("PRAGMA foreign_key_check").fetchall() == []

    original_backup = output.read_bytes()
    assert cli.main(backup) == 1
    assert output.read_bytes() == original_backup
    assert list(output.parent.iterdir()) == [output]


def test_python_m_puregamebench_runs_help() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-m", "puregamebench", "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "list-games" in proc.stdout
    assert "leaderboard" in proc.stdout


def test_legacy_run_py_maps_args_and_warns_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("legacy_run_wrapper", repo_root / "run.py")
    assert spec is not None and spec.loader is not None
    run_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_mod)

    forwarded: list[list[str]] = []
    monkeypatch.setattr(run_mod, "_forward_to_pgb", lambda argv: forwarded.append(list(argv)) or 0)

    rc1 = run_mod.main(
        [
            "--module",
            "sokoban",
            "--models",
            "gpt-4o",
            "deepseek-reasoner",
            "--module_mode",
            "level:v2-s1-01,v2-s2-01",
            "--no-tui",
            "--thinking",
            "--output",
            "/tmp/pgb_legacy_out",
        ]
    )
    assert rc1 == 0
    assert forwarded[0] == [
        "run",
            "--ver",
            "1",
        "--games",
        "sokoban",
        "--models",
        "gpt-4o",
        "deepseek-reasoner",
        "--levels",
        "v2-s1-01,v2-s2-01",
        "--thinking",
        "max",
        "--display",
        "none",
        "--data-dir",
        "/tmp/pgb_legacy_out",
    ]
    err1 = capsys.readouterr().err
    assert "pgb run" in err1

    rc2 = run_mod.main(
        ["--module", "cube", "--module_mode", "mode:3:level:3x01,3x02"]
    )
    assert rc2 == 0
    assert forwarded[1] == [
        "run",
            "--ver",
            "1",
        "--games",
        "cube",
        "--models",
        "all",
        "--levels",
        "3x01,3x02",
        "--game-opt",
        "mode=3",
        "--display",
        "tui",
    ]

    rc_help = run_mod.main(["--module", "cube", "--module_help"])
    assert rc_help == 0
    assert "mode" in capsys.readouterr().out



def test_cli_run_tui_web_shows_url_in_header_and_exits_tui_before_keep_web(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli
    from puregamebench.display.tui import TUI

    # 1. TUI header includes web_url when provided (even before batch_started)
    console = Console(width=120, height=35, force_terminal=True, record=True)
    tui_obj = TUI(console=console, screen=False, web_url="http://127.0.0.1:8765/#/live")
    with console.capture() as cap:
        console.print(tui_obj.render())
    assert "http://127.0.0.1:8765/#/live" in cap.get()

    # 2. End-to-end cli.main(["run", "--display", "tui,web", "--keep-web"])
    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)
    custom_dir = tmp_path / "custom"
    generate_suite(reg, custom_dir, "custom", ["fake"], per_tier=1, seed=11, max_workers=1)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "- llm_model: mock-m1\n"
        "  llm_base_url: https://example.invalid/v1\n"
        "  llm_auth_token: tok\n"
        "  llm_type: openai_completion\n",
        encoding="utf-8",
    )

    lifecycle: list[str] = []
    captured_urls: list[str | None] = []
    stop_ref: list[threading.Event | None] = []

    class _SpyTUI:
        def __init__(self, event_bus, *, web_url=None, **kwargs):
            captured_urls.append(web_url)

        def __enter__(self):
            lifecycle.append("tui_enter")
            return self

        def __exit__(self, *args):
            lifecycle.append("tui_exit")
            # Simulate Ctrl+C arriving right after TUI exited into --keep-web wait
            if stop_ref and stop_ref[0] is not None:
                threading.Timer(0.05, stop_ref[0].set).start()

    class _StubOrch:
        def __init__(self, db, event_bus, logs_dir, replays_dir, **kwargs):
            self.bus = event_bus

        def run_batch(self, models, games_and_puzzles, suite_meta=None, display_concurrency=3, resume_batch_id=None, stop_event=None):
            lifecycle.append("run_batch")
            stop_ref.append(stop_event)
            self.bus.publish(
                "batch_finished",
                {"batch_id": "b_keep", "status": "complete", "interrupted": False, "ranking": []},
            )
            return BatchSummary(
                batch_id="b_keep",
                status="complete",
                interrupted=False,
                suite_type="custom",
                suite_id=suite_meta.suite_id,
                games=["fake"],
                models=[],
                ranking=[],
            )

    monkeypatch.setattr(cli, "TUI", _SpyTUI)
    monkeypatch.setattr(cli, "Orchestrator", _StubOrch)

    rc = cli.main(
        [
            "run",
            "--ver",
            "1",
            "--games",
            "fake",
            "--models",
            "mock-m1",
            "--suite",
            "custom",
            "--display",
            "tui,web",
            "--port",
            "0",
            "--keep-web",
            "--config",
            str(cfg_path),
            "--data-dir",
            str(tmp_path / "data"),
            "--custom-dir",
            str(custom_dir),
        ]
    )
    assert rc == 130
    assert captured_urls and captured_urls[0] is not None
    assert captured_urls[0].startswith("http://127.0.0.1:") and captured_urls[0].endswith("/#/live")
    assert lifecycle == ["tui_enter", "run_batch", "tui_exit"]
    out = capsys.readouterr().out
    assert captured_urls[0] in out
    assert "Keeping live web server open" in out


def test_web_live_server_and_tui_cleanup_on_start_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import socket
    from puregamebench.display import tui as tui_mod
    from puregamebench.display.web_server import WebLiveServer

    # 1. WebLiveServer.start() failing on occupied port must not leak EventBus subscriptions or threads
    bus = EventBus()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    occupied_port = sock.getsockname()[1]
    try:
        srv = WebLiveServer(bus, web_dist_dir=tmp_path, host="127.0.0.1", port=occupied_port)
        with pytest.raises(OSError):
            srv.start()
        assert len(bus._subscribers) == 0
        assert not any(t.name == "pgb-web-events" and t.is_alive() for t in threading.enumerate())
    finally:
        sock.close()
        bus.close()

    # 2. TUI.__enter__() failing on Live.__enter__() must unsubscribe & join consumer thread
    bus2 = EventBus()

    class _FailingLive:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            raise RuntimeError("live terminal init failed")

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(tui_mod, "Live", _FailingLive)
    try:
        with pytest.raises(RuntimeError, match="live terminal init failed"):
            with tui_mod.TUI(bus2, console=Console(file=StringIO())):
                pass
        assert len(bus2._subscribers) == 0
        assert not any(t.name == "pgb-tui-events" and t.is_alive() for t in threading.enumerate())
    finally:
        bus2.close()


def test_cli_leaderboard_show_custom_and_include_incomplete_dedupes_and_filters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        # Custom suite 1 (older)
        db.upsert_batch(
            "b_cust_old",
            suite_type="custom",
            suite_id="custom-20261205-old00001",
            games=["sokoban"],
            models=[{"model": "gpt-4o", "thinking": "none", "llm_type": "openai_completion"}],
            status="complete",
            started_at="2026-12-05T01:00:00Z",
        )
        db.upsert_run(
            "run_cust_old",
            batch_id="b_cust_old",
            game_id="sokoban",
            model="gpt-4o",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="custom-20261205-old00001",
            suite_version="custom",
            rules_version="1.0",
            game_file_hash="hc_old",
            suite_manifest_hash="mc_old",
            expected_count=1,
            started_at="2026-12-05T01:00:00Z",
            finished_at="2026-12-05T01:05:00Z",
            status="complete",
            passed_count=1,
            total_count=1,
            weighted_score=5.0,
            max_weighted_score=5.0,
            total_input_tokens=500,
            total_output_tokens=50,
            total_duration_ms=1000,
            total_steps=10,
        )

        # Custom suite 2 (newer) with TWO runs for same (gpt-4o, none, sokoban)
        db.upsert_batch(
            "b_cust_new_1",
            suite_type="custom",
            suite_id="custom-20261205-new00002",
            games=["sokoban"],
            models=[{"model": "gpt-4o", "thinking": "none", "llm_type": "openai_completion"}],
            status="complete",
            started_at="2026-12-05T02:00:00Z",
        )
        db.upsert_run(
            "run_cust_new_older",
            batch_id="b_cust_new_1",
            game_id="sokoban",
            model="gpt-4o",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="custom-20261205-new00002",
            suite_version="custom",
            rules_version="1.0",
            game_file_hash="hc_new",
            suite_manifest_hash="mc_new",
            expected_count=2,
            started_at="2026-12-05T02:00:00Z",
            finished_at="2026-12-05T02:02:00Z",
            status="complete",
            passed_count=1,
            total_count=2,
            weighted_score=1.0,
            max_weighted_score=3.0,
            total_input_tokens=100,
            total_output_tokens=10,
            total_duration_ms=500,
            total_steps=3,
        )
        db.upsert_batch(
            "b_cust_new_2",
            suite_type="custom",
            suite_id="custom-20261205-new00002",
            games=["sokoban"],
            models=[{"model": "gpt-4o", "thinking": "none", "llm_type": "openai_completion"}],
            status="complete",
            started_at="2026-12-05T03:00:00Z",
        )
        db.upsert_run(
            "run_cust_new_latest",
            batch_id="b_cust_new_2",
            game_id="sokoban",
            model="gpt-4o",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="custom-20261205-new00002",
            suite_version="custom",
            rules_version="1.0",
            game_file_hash="hc_new",
            suite_manifest_hash="mc_new",
            expected_count=2,
            started_at="2026-12-05T03:00:00Z",
            finished_at="2026-12-05T03:02:00Z",
            status="complete",
            passed_count=2,
            total_count=2,
            weighted_score=2.0,
            max_weighted_score=3.0,
            total_input_tokens=200,
            total_output_tokens=20,
            total_duration_ms=800,
            total_steps=4,
        )

        # Official incomplete runs across two versions & repeated run in v0.1
        db.upsert_batch(
            "b_off_inc",
            suite_type="official",
            suite_id="v0.1",
            games=["sokoban"],
            models=[{"model": "claude-opus", "thinking": "none", "llm_type": "anthropic_message"}],
            status="interrupted",
            started_at="2026-12-05T04:00:00Z",
        )
        db.upsert_run(
            "run_off_v1_old",
            batch_id="b_off_inc",
            game_id="sokoban",
            model="claude-opus",
            llm_type="anthropic_message",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="ho_v1",
            suite_manifest_hash="mo_v1",
            expected_count=27,
            started_at="2026-12-05T04:00:00Z",
            finished_at="2026-12-05T04:01:00Z",
            status="interrupted",
            passed_count=0,
            total_count=1,
            weighted_score=0.0,
            max_weighted_score=1.0,
            total_input_tokens=50,
            total_output_tokens=10,
            total_duration_ms=200,
            total_steps=1,
        )
        db.upsert_run(
            "run_off_v1_new",
            batch_id="b_off_inc",
            game_id="sokoban",
            model="claude-opus",
            llm_type="anthropic_message",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="ho_v1",
            suite_manifest_hash="mo_v1",
            expected_count=27,
            started_at="2026-12-05T04:02:00Z",
            finished_at="2026-12-05T04:03:00Z",
            status="interrupted",
            passed_count=1,
            total_count=1,
            weighted_score=1.0,
            max_weighted_score=1.0,
            total_input_tokens=80,
            total_output_tokens=20,
            total_duration_ms=300,
            total_steps=2,
        )
        db.upsert_batch(
            "b_off_v2",
            suite_type="official",
            suite_id="v0.2",
            games=["sokoban"],
            models=[{"model": "claude-opus", "thinking": "none", "llm_type": "anthropic_message"}],
            status="interrupted",
            started_at="2026-12-05T05:00:00Z",
        )
        db.upsert_run(
            "run_off_v2",
            batch_id="b_off_v2",
            game_id="sokoban",
            model="claude-opus",
            llm_type="anthropic_message",
            thinking="none",
            suite_type="official",
            suite_id="v0.2",
            suite_version="v0.2",
            rules_version="2.0",
            game_file_hash="ho_v2",
            suite_manifest_hash="mo_v2",
            expected_count=27,
            started_at="2026-12-05T05:00:00Z",
            finished_at="2026-12-05T05:01:00Z",
            status="interrupted",
            passed_count=3,
            total_count=3,
            weighted_score=9.0,
            max_weighted_score=9.0,
            total_input_tokens=900,
            total_output_tokens=90,
            total_duration_ms=900,
            total_steps=9,
        )
        db.flush()

    # 1. Custom leaderboard: isolated to latest suite_id and deduped latest per (model, thinking, game_id)
    rc_custom = cli.main(
        ["leaderboard", "show", "--ver", "1", "--suite", "custom", "--json", "--data-dir", str(data_dir)]
    )
    assert rc_custom == 0
    custom_data = json.loads(capsys.readouterr().out)
    assert custom_data["suite_id"] == "custom-20261205-new00002"
    assert len(custom_data["leaderboard"]) == 1
    c_entry = custom_data["leaderboard"][0]
    assert c_entry["weighted_score"] == 2.0
    assert c_entry["passed_count"] == 2
    assert c_entry["total_tokens"] == 220

    # 2. Official --include-incomplete with --suite-version and --rules-version filters & dedupes
    rc_inc = cli.main(
        [
            "leaderboard",
            "show",
            "--ver",
            "1",
            "--suite",
            "official",
            "--include-incomplete",
            "--suite-version",
            "v0.1",
            "--rules-version",
            "1.0",
            "--json",
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc_inc == 0
    inc_data = json.loads(capsys.readouterr().out)
    assert len(inc_data["leaderboard"]) == 1
    o_entry = inc_data["leaderboard"][0]
    assert o_entry["weighted_score"] == 1.0
    assert o_entry["passed_count"] == 1
    assert o_entry["total_tokens"] == 100

    # 3. Official --include-incomplete WITHOUT version flags still isolates cohorts (newest v0.2 only)
    rc_inc_all = cli.main(
        [
            "leaderboard",
            "show",
            "--ver",
            "1",
            "--suite",
            "official",
            "--include-incomplete",
            "--json",
            "--data-dir",
            str(data_dir),
        ]
    )
    assert rc_inc_all == 0
    inc_all_data = json.loads(capsys.readouterr().out)
    assert len(inc_all_data["groups"]) == 2
    assert len(inc_all_data["leaderboard"]) == 1
    assert inc_all_data["leaderboard"][0]["weighted_score"] == 9.0



# ---------------------------------------------------------------------------
# Code-review regressions: full-suite completeness, resume suite identity,
# partial-coverage leaderboard isolation
# ---------------------------------------------------------------------------


_CR_CFG = (
    "- llm_model: mock-m1\n"
    "  llm_base_url: https://example.invalid/v1\n"
    "  llm_auth_token: tok\n"
    "  llm_type: openai_completion\n"
)


def _install_offline_solver_orchestrator(monkeypatch: pytest.MonkeyPatch, cli_mod: Any) -> None:
    """Use the real Orchestrator with an offline client that always calls `solve`."""
    from puregamebench.core.llm_client import ChatResponse, ToolCall
    from puregamebench.core.orchestrator import Orchestrator as RealOrchestrator

    class _SolveClient:
        def __init__(self, cfg: ModelConfig) -> None:
            self.config = cfg

        def chat(self, messages: Any, tools: Any, **_kwargs: Any) -> ChatResponse:
            return ChatResponse(
                tool_calls=[ToolCall(id="c1", name="solve", input={})],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            )

    def _factory(*args: Any, **kwargs: Any) -> RealOrchestrator:
        kwargs.setdefault("client_factory", _SolveClient)
        return RealOrchestrator(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "Orchestrator", _factory)


def _patch_official_dir(monkeypatch: pytest.MonkeyPatch, cli_mod: Any, official_dir: Path) -> None:
    import dataclasses

    real_resolve = cli_mod.resolve_paths

    def _resolve(*args: Any, **kwargs: Any) -> RuntimePaths:
        return dataclasses.replace(real_resolve(*args, **kwargs), official_dir=official_dir)

    monkeypatch.setattr(cli_mod, "resolve_paths", _resolve)


def test_subset_level_run_is_incomplete_and_does_not_replace_full_official_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from puregamebench import cli

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)
    official_dir = tmp_path / "official"
    generate_suite(
        reg,
        official_dir,
        "official",
        ["fake"],
        per_tier=5,
        seed=11,
        suite_version="v-test",
        max_workers=1,
        allow_official_overwrite=True,
    )
    _patch_official_dir(monkeypatch, cli, official_dir)
    _install_offline_solver_orchestrator(monkeypatch, cli)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(_CR_CFG, encoding="utf-8")
    data_dir = tmp_path / "data"
    base = [
        "run",
            "--ver",
            "1",
        "--games",
        "fake",
        "--models",
        "mock-m1",
        "--suite",
        "official",
        "--display",
        "none",
        "--quiet",
        "--config",
        str(cfg_path),
        "--data-dir",
        str(data_dir),
    ]

    assert cli.main(base) == 0
    assert cli.main(base + ["--levels", "fake-easy-01"]) == 0

    with BenchmarkDB(data_dir / "benchmark.db") as db:
        runs = db.query_all_runs(suite_type="official", game_id="fake")
        assert len(runs) == 2
        full_run = next(r for r in runs if r["total_count"] == 15)
        subset_run = next(r for r in runs if r["total_count"] == 1)
        assert full_run["is_complete"] is True
        assert subset_run["is_complete"] is False

        board = db.query_official_leaderboard()
        assert len(board["leaderboard"]) == 1
        entry = board["leaderboard"][0]
        assert entry["total_count"] == 15
        assert entry["games"]["fake"]["run_id"] == full_run["run_id"]


def test_resume_rejects_changed_suite_identity_and_accepts_matching_suite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)
    _install_offline_solver_orchestrator(monkeypatch, cli)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(_CR_CFG, encoding="utf-8")

    # --- custom suite: regenerated suite gets a new suite_id ---
    custom_dir = tmp_path / "custom"
    data_dir = tmp_path / "data_custom"
    generate_suite(reg, custom_dir, "custom", ["fake"], per_tier=1, seed=7, max_workers=1)
    common = ["--config", str(cfg_path), "--data-dir", str(data_dir), "--custom-dir", str(custom_dir)]
    assert (
        cli.main(
            ["run", "--ver", "1", "--games", "fake", "--models", "mock-m1", "--suite", "custom",
             "--display", "none", "--quiet", *common]
        )
        == 0
    )
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        batch_id = str(db.query_batches()[0]["batch_id"])
        old_suite_id = str(db.get_batch(batch_id)["suite_id"])
    resume = ["run", "--ver", "1", "--resume", batch_id, "--display", "none", "--quiet", *common]

    # Matching suite -> resumes normally
    assert cli.main(resume) == 0

    generate_suite(reg, custom_dir, "custom", ["fake"], per_tier=1, seed=8, max_workers=1)
    capsys.readouterr()
    assert cli.main(resume) == 1
    err = capsys.readouterr().err
    assert batch_id in err
    assert "suite" in err.lower()
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        assert db.get_batch(batch_id)["suite_id"] == old_suite_id
        assert all(r["suite_id"] == old_suite_id for r in db.query_all_runs(batch_id=batch_id))

    # --- official suite: same suite_id (version) but different content -> manifest hash mismatch ---
    official_dir = tmp_path / "official"
    off_data = tmp_path / "data_official"
    generate_suite(
        reg, official_dir, "official", ["fake"], per_tier=1, seed=11,
        suite_version="v-test", max_workers=1, allow_official_overwrite=True,
    )
    _patch_official_dir(monkeypatch, cli, official_dir)
    off_common = ["--config", str(cfg_path), "--data-dir", str(off_data)]
    assert (
        cli.main(
            ["run", "--ver", "1", "--games", "fake", "--models", "mock-m1", "--suite", "official",
             "--display", "none", "--quiet", *off_common]
        )
        == 0
    )
    with BenchmarkDB(off_data / "benchmark.db") as db:
        off_batch = str(db.query_batches()[0]["batch_id"])
    off_resume = ["run", "--ver", "1", "--resume", off_batch, "--display", "none", "--quiet", *off_common]
    assert cli.main(off_resume) == 0

    generate_suite(
        reg, official_dir, "official", ["fake"], per_tier=1, seed=12,
        suite_version="v-test", max_workers=1, allow_official_overwrite=True,
    )
    capsys.readouterr()
    assert cli.main(off_resume) == 1
    err_off = capsys.readouterr().err
    assert off_batch in err_off
    assert "manifest" in err_off.lower()


def _seed_partial_coverage_db(db: BenchmarkDB) -> None:
    """Official cohort with games {sokoban, cube}: full-a covers both, part-b only sokoban."""
    db.upsert_batch("b_cov", suite_type="official", suite_id="v0.1", status="complete")
    for run_id, model, game, score in [
        ("r_a_sok", "full-a", "sokoban", 10.0),
        ("r_a_cube", "full-a", "cube", 5.0),
        ("r_b_sok", "part-b", "sokoban", 50.0),
    ]:
        db.upsert_run(
            run_id,
            batch_id="b_cov",
            game_id=game,
            model=model,
            llm_type="openai_completion",
            thinking="none",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash=f"hash_{game}",
            suite_manifest_hash="mhash",
            expected_count=27,
            total_count=27,
            passed_count=10,
            weighted_score=score,
            max_weighted_score=54.0,
            started_at="2026-12-05T01:00:00Z",
            finished_at="2026-12-05T01:10:00Z",
            status="complete",
        )
    db.flush()


def test_partial_coverage_models_are_isolated_in_cli_show_and_static_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli
    from puregamebench.storage.exporter import export_static_site

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        _seed_partial_coverage_db(db)

    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "official", "--json", "--data-dir", str(data_dir)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [e["model"] for e in data["leaderboard"]] == ["full-a"]
    assert [e["model"] for e in data["partial_leaderboard"]] == ["part-b"]
    assert data["partial_leaderboard"][0]["resume_batch_id"] == "b_cov"
    assert data["groups"][0]["partial_leaderboard"][0]["model"] == "part-b"
    assert data["groups"][0]["partial_leaderboard"][0]["resume_batch_id"] == "b_cov"

    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "official", "--data-dir", str(data_dir)]) == 0
    out = capsys.readouterr().out
    assert "full-a" in out
    assert "Partial coverage" in out
    partial_section = out.split("Partial coverage", 1)[1]
    assert "part-b" in partial_section
    assert "--resume b_cov" in partial_section
    assert "part-b" not in out.split("Partial coverage", 1)[0]

    web_dist = tmp_path / "web_dist"
    web_dist.mkdir()
    (web_dist / "index.html").write_text("<html>LB</html>", encoding="utf-8")
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        site = export_static_site(db, data_dir / "replays", web_dist, tmp_path / "site")
    index = json.loads((site / "data" / "index.json").read_text(encoding="utf-8"))
    assert [e["model"] for e in index["official"]["leaderboard"]] == ["full-a"]
    assert [e["model"] for e in index["official"]["partial_leaderboard"]] == ["part-b"]
    assert [e["model"] for e in index["official_groups"][0]["leaderboard"]] == ["full-a"]
    assert [e["model"] for e in index["official_groups"][0]["partial_leaderboard"]] == ["part-b"]


def test_partial_coverage_selects_best_resume_batch_id_across_multiple_batches(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        # Cohort has 3 required games: sokoban, cube, bridge_lab.
        db.upsert_batch(
            "b_full_ref",
            suite_type="official",
            suite_id="v0.1",
            games=["sokoban", "cube", "bridge_lab"],
            status="complete",
            started_at="2026-12-05T00:00:00Z",
        )
        for gid in ("sokoban", "cube", "bridge_lab"):
            db.upsert_run(
                f"r_ref_{gid}",
                batch_id="b_full_ref",
                game_id=gid,
                model="ref-full",
                llm_type="openai_completion",
                thinking="max",
                suite_type="official",
                suite_id="v0.1",
                suite_version="v0.1",
                rules_version="1.0",
                game_file_hash=f"hash_{gid}",
                suite_manifest_hash="mhash",
                expected_count=15,
                total_count=15,
                passed_count=10,
                weighted_score=10.0,
                max_weighted_score=37.5,
                started_at="2026-12-05T00:00:00Z",
                finished_at="2026-12-05T00:05:00Z",
                status="complete",
            )

        # Case 1: part-m1 has an older full-roster batch (missing bridge_lab) and a newer
        # single-game batch for sokoban only. Should prefer the full-roster batch b_m1_full.
        db.upsert_batch(
            "b_m1_full",
            suite_type="official",
            suite_id="v0.1",
            games=["sokoban", "cube", "bridge_lab"],
            status="interrupted",
            started_at="2026-12-05T01:00:00Z",
        )
        db.upsert_batch(
            "b_m1_single",
            suite_type="official",
            suite_id="v0.1",
            games=["sokoban"],
            status="complete",
            started_at="2026-12-05T02:00:00Z",
        )
        db.upsert_run(
            "r_m1_cube",
            batch_id="b_m1_full",
            game_id="cube",
            model="part-m1",
            llm_type="openai_completion",
            thinking="max",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash_cube",
            suite_manifest_hash="mhash",
            expected_count=15,
            total_count=15,
            passed_count=10,
            weighted_score=20.0,
            max_weighted_score=37.5,
            started_at="2026-12-05T01:00:00Z",
            finished_at="2026-12-05T01:10:00Z",
            status="complete",
        )
        db.upsert_run(
            "r_m1_sok_new",
            batch_id="b_m1_single",
            game_id="sokoban",
            model="part-m1",
            llm_type="openai_completion",
            thinking="max",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash_sokoban",
            suite_manifest_hash="mhash",
            expected_count=15,
            total_count=15,
            passed_count=12,
            weighted_score=25.0,
            max_weighted_score=37.5,
            started_at="2026-12-05T02:00:00Z",
            finished_at="2026-12-05T02:10:00Z",
            status="complete",
        )

        # Case 2: part-m2 has an older full-roster batch (sokoban done) and a newer
        # remaining-subset batch [cube, bridge_lab] (cube done, bridge_lab missing).
        # Both cover the single missing game bridge_lab, but b_m2_tail has less remaining work.
        db.upsert_batch(
            "b_m2_all",
            suite_type="official",
            suite_id="v0.1",
            games=["sokoban", "cube", "bridge_lab"],
            status="interrupted",
            started_at="2026-12-05T03:00:00Z",
        )
        db.upsert_batch(
            "b_m2_tail",
            suite_type="official",
            suite_id="v0.1",
            games=["cube", "bridge_lab"],
            status="interrupted",
            started_at="2026-12-05T04:00:00Z",
        )
        db.upsert_run(
            "r_m2_sok",
            batch_id="b_m2_all",
            game_id="sokoban",
            model="part-m2",
            llm_type="claude_code_cli",
            thinking="max",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash_sokoban",
            suite_manifest_hash="mhash",
            expected_count=15,
            total_count=15,
            passed_count=8,
            weighted_score=15.0,
            max_weighted_score=37.5,
            started_at="2026-12-05T03:00:00Z",
            finished_at="2026-12-05T03:10:00Z",
            status="complete",
        )
        db.upsert_run(
            "r_m2_cube",
            batch_id="b_m2_tail",
            game_id="cube",
            model="part-m2",
            llm_type="claude_code_cli",
            thinking="max",
            suite_type="official",
            suite_id="v0.1",
            suite_version="v0.1",
            rules_version="1.0",
            game_file_hash="hash_cube",
            suite_manifest_hash="mhash",
            expected_count=15,
            total_count=15,
            passed_count=9,
            weighted_score=18.0,
            max_weighted_score=37.5,
            started_at="2026-12-05T04:00:00Z",
            finished_at="2026-12-05T04:10:00Z",
            status="complete",
        )
        db.flush()

    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "official", "--json", "--data-dir", str(data_dir)]) == 0
    payload = json.loads(capsys.readouterr().out)
    by_model = {e["model"]: e for e in payload["partial_leaderboard"]}
    assert by_model["part-m1"]["resume_batch_id"] == "b_m1_full"
    assert by_model["part-m2"]["resume_batch_id"] == "b_m2_tail"

    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "official", "--data-dir", str(data_dir)]) == 0
    out = capsys.readouterr().out
    partial_lines = out.split("Partial coverage", 1)[1].splitlines()
    m1_line = next(line for line in partial_lines if "part-m1" in line)
    m2_line = next(line for line in partial_lines if "part-m2" in line)
    assert "--resume b_m1_full" in m1_line
    assert "[Claude]" in m2_line and "--resume b_m2_tail" in m2_line


def test_export_static_site_rejects_overlapping_replays_or_web_dist_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli
    from puregamebench.storage.exporter import export_static_site

    data_dir = tmp_path / "data"
    web_dist = tmp_path / "web_dist"
    (web_dist / "assets").mkdir(parents=True)
    (web_dist / "index.html").write_text("<html>PGB</html>", encoding="utf-8")
    (web_dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    with BenchmarkDB(data_dir / "benchmark.db") as db:
        ids = _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        replay_path = data_dir / "replays" / f"{ids['official_attempt']}.json"
        original_bytes = replay_path.read_bytes()

        # Exporting into parent of data/ overlaps out/data/replays with data/replays
        with pytest.raises(ValueError, match="replays"):
            export_static_site(db, data_dir / "replays", web_dist, tmp_path)
        assert replay_path.read_bytes() == original_bytes

        # Exporting directly into web_dist overlaps assets/
        with pytest.raises(ValueError, match="web_dist"):
            export_static_site(db, data_dir / "replays", web_dist, web_dist)
        assert (web_dist / "assets" / "app.js").read_text(encoding="utf-8") == "console.log('ok');"

    rc = cli.main(
        [
            "leaderboard",
            "build",
            "--ver",
            "1",
            "--data-dir",
            str(data_dir),
            "--out",
            str(tmp_path),
            "--web-dist",
            str(web_dist),
        ]
    )
    assert rc == 1
    assert "error:" in capsys.readouterr().err.lower()
    assert replay_path.read_bytes() == original_bytes


def test_sanitize_replay_payload_strips_nested_forbidden_keys() -> None:
    from puregamebench.storage.exporter import _sanitize_replay_payload

    payload = {
        "attempt_id": "att-1",
        "messages": ["top-secret"],
        "turns": [
            {
                "step": 1,
                "messages": ["turn-secret"],
                "tool_calls": [
                    {
                        "name": "move",
                        "input": {
                            "move": "R",
                            "messages": [{"role": "user", "content": "LEAK"}],
                            "raw_log_relpath": "logs/secret.jsonl",
                        },
                    }
                ],
                "extra": [
                    {"raw_assistant_message": {"content": "secret"}, "request": {"k": 1}, "ok": True}
                ],
            }
        ],
    }
    cleaned = _sanitize_replay_payload(payload)
    assert "messages" not in cleaned
    turn0 = cleaned["turns"][0]
    assert turn0["step"] == 1
    assert "messages" not in turn0
    tc_input = turn0["tool_calls"][0]["input"]
    assert tc_input == {"move": "R"}
    assert turn0["extra"] == [{"ok": True}]
    # Original dict untouched
    assert "messages" in payload["turns"][0]["tool_calls"][0]["input"]


def test_official_leaderboard_requires_all_manifest_games_via_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    manifest_path = Path(resolve_paths().official_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["games"]) == 22
    cube_hash = manifest["games"]["cube"]["file_hash"]

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        db.upsert_batch(
            "b-cube",
            suite_type="official",
            suite_id="v1.0",
            games=["cube"],
            models=[{"model": "single-game-model", "thinking": "none"}],
            status="complete",
        )
        db.upsert_run(
            "run-cube-only",
            batch_id="b-cube",
            game_id="cube",
            model="single-game-model",
            llm_type="openai_completion",
            thinking="none",
            suite_type="official",
            suite_id="v1.0",
            suite_version="v1.0",
            rules_version="1.0",
            game_file_hash=cube_hash,
            suite_manifest_hash="mhash",
            expected_count=27,
            total_count=27,
            passed_count=27,
            weighted_score=54.0,
            max_weighted_score=54.0,
            started_at="2026-12-05T01:00:00Z",
            finished_at="2026-12-05T01:10:00Z",
            status="complete",
        )
        db.flush()

    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "official", "--json", "--data-dir", str(data_dir)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["leaderboard"] == []
    assert len(shown["partial_leaderboard"]) == 1
    assert shown["partial_leaderboard"][0]["games_completed"] == 1
    assert len(shown["required_game_ids"]) == 16
    assert len(shown["groups"][0]["required_game_ids"]) == 16

    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "official", "--data-dir", str(data_dir)]) == 0
    ascii_out = capsys.readouterr().out
    assert "1/16" in ascii_out
    assert "all 16 game(s)" in ascii_out

    site_dir = tmp_path / "site"
    assert cli.main([
        "leaderboard",
        "build",
            "--ver",
            "1",
        "--data-dir",
        str(data_dir),
        "--out",
        str(site_dir),
        "--web-dist",
        str(tmp_path / "no_dist"),
    ]) == 0
    index = json.loads((site_dir / "data" / "index.json").read_text(encoding="utf-8"))
    assert index["official"]["leaderboard"] == []
    assert len(index["official"]["partial_leaderboard"]) == 1
    assert len(index["official"]["required_game_ids"]) == 16


def test_official_v1_0_complete_16_and_v1_2_19_and_v1_3_v2_core_12_leaderboard_compat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli
    from puregamebench.core.protocol import (
        HISTORICAL_OFFICIAL_MANIFEST_GAMES,
        OPT_IN_ONLY_GAMES,
        ORIGINAL_V1_0_GAMES,
        ORIGINAL_V1_2_GAMES,
    )

    manifest_path = Path(resolve_paths().official_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["suite_version"] == "v1.3"
    assert len(manifest["games"]) == 22
    assert len(HISTORICAL_OFFICIAL_MANIFEST_GAMES["v1.2"]) == 19

    core_12 = sorted(set(manifest["games"].keys()) - set(OPT_IN_ONLY_GAMES))
    assert len(core_12) == 12

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        # 1. Historical official v1.0 (rules_version="1.0") full 16-game run stays complete (16/16).
        db.upsert_batch(
            "b-v10",
            suite_type="official",
            suite_id="v1.0",
            games=sorted(ORIGINAL_V1_0_GAMES),
            models=[{"model": "legacy-model", "thinking": "none"}],
            status="complete",
        )
        for gid in sorted(ORIGINAL_V1_0_GAMES):
            db.upsert_run(
                f"run-v10-{gid}",
                batch_id="b-v10",
                game_id=gid,
                model="legacy-model",
                llm_type="openai_completion",
                thinking="none",
                suite_type="official",
                suite_id="v1.0",
                suite_version="v1.0",
                rules_version="1.0",
                game_file_hash=manifest["games"][gid]["file_hash"],
                suite_manifest_hash="mhash-v10",
                expected_count=27,
                total_count=27,
                passed_count=27,
                weighted_score=54.0,
                max_weighted_score=54.0,
                started_at="2026-12-05T01:00:00Z",
                finished_at="2026-12-05T01:10:00Z",
                status="complete",
            )

        # 2. Historical official v1.2 (rules_version="1.0") full 19-game run stays complete (19/19).
        db.upsert_batch(
            "b-v12-hist",
            suite_type="official",
            suite_id="v1.2",
            games=sorted(ORIGINAL_V1_2_GAMES),
            models=[{"model": "v12-model", "thinking": "none"}],
            status="complete",
        )
        for gid in sorted(ORIGINAL_V1_2_GAMES):
            db.upsert_run(
                f"run-v12-hist-{gid}",
                batch_id="b-v12-hist",
                game_id=gid,
                model="v12-model",
                llm_type="openai_completion",
                thinking="none",
                suite_type="official",
                suite_id="v1.2",
                suite_version="v1.2",
                rules_version="1.0",
                game_file_hash=manifest["games"][gid]["file_hash"],
                suite_manifest_hash="mhash-v12-hist",
                expected_count=15,
                total_count=15,
                passed_count=15,
                weighted_score=30.0,
                max_weighted_score=30.0,
                started_at="2026-12-13T01:00:00Z",
                finished_at="2026-12-13T01:10:00Z",
                status="complete",
            )

        # 3. Active official v1.3 (rules_version="2.0", 5/5/5 = 15 puzzles/game) 12 core games run completes cohort (12/12).
        db.upsert_batch(
            "b-v13",
            suite_type="official",
            suite_id="v1.3",
            games=core_12,
            models=[{"model": "core-model", "thinking": "max"}],
            status="complete",
        )
        for gid in core_12:
            db.upsert_run(
                f"run-v13-{gid}",
                batch_id="b-v13",
                game_id=gid,
                model="core-model",
                llm_type="openai_completion",
                thinking="max",
                suite_type="official",
                suite_id="v1.3",
                suite_version="v1.3",
                rules_version="2.0",
                game_file_hash=manifest["games"][gid]["file_hash"],
                suite_manifest_hash="mhash-v13",
                expected_count=15,
                total_count=15,
                passed_count=15,
                weighted_score=37.5,
                max_weighted_score=37.5,
                started_at="2026-12-25T01:00:00Z",
                finished_at="2026-12-25T01:10:00Z",
                status="complete",
            )
        db.flush()

    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "official", "--json", "--data-dir", str(data_dir)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["active_suite_version"] == "v1.3"
    groups = {(g["suite_version"], g["rules_version"]): g for g in shown["groups"]}
    g_v10 = groups[("v1.0", "1.0")]
    assert len(g_v10["required_game_ids"]) == 16
    assert len(g_v10["leaderboard"]) == 1
    assert g_v10["leaderboard"][0]["model"] == "legacy-model"
    assert g_v10["leaderboard"][0]["games_completed"] == 16
    assert g_v10["partial_leaderboard"] == []

    g_v12 = groups[("v1.2", "1.0")]
    assert len(g_v12["required_game_ids"]) == 19
    assert len(g_v12["leaderboard"]) == 1
    assert g_v12["leaderboard"][0]["model"] == "v12-model"
    assert g_v12["leaderboard"][0]["games_completed"] == 19
    assert g_v12["partial_leaderboard"] == []

    g_v13 = groups[("v1.3", "2.0")]
    assert set(g_v13["required_game_ids"]) == set(core_12)
    assert len(g_v13["required_game_ids"]) == 12
    assert len(g_v13["leaderboard"]) == 1
    assert g_v13["leaderboard"][0]["model"] == "core-model"
    assert g_v13["leaderboard"][0]["games_completed"] == 12
    assert g_v13["leaderboard"][0]["weighted_score"] == 450.0
    assert g_v13["leaderboard"][0]["max_weighted_score"] == 450.0
    assert g_v13["partial_leaderboard"] == []


def test_resolve_resume_models_preserves_distinct_base_urls_for_same_model() -> None:
    from puregamebench import cli

    all_models = [
        ModelConfig("M", "A", "tokA", "openai_completion", "none"),
        ModelConfig("M", "B", "tokB", "openai_completion", "max"),
    ]
    saved_json = json.dumps(
        [
            {"model": "M", "thinking": "none", "llm_type": "openai_completion"},
            {"model": "M", "thinking": "max", "llm_type": "openai_completion"},
        ]
    )
    resolved = cli._resolve_resume_models(all_models, saved_json, [], None)
    assert [(m.llm_base_url, m.thinking) for m in resolved] == [("A", "none"), ("B", "max")]

    # Override does not mutate all_models
    resolved_override = cli._resolve_resume_models(all_models, saved_json, [], "none")
    assert [(m.llm_base_url, m.thinking) for m in resolved_override] == [("A", "none"), ("B", "none")]
    assert all_models[1].thinking == "max"


def test_custom_leaderboard_is_complete_filtering_and_tie_ranks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli
    from puregamebench.storage.exporter import export_static_site

    data_dir = tmp_path / "data"
    suite_id = "custom-20261205-tiecheck"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        db.upsert_batch(
            "b_cust_mix",
            suite_type="custom",
            suite_id=suite_id,
            games=["sokoban"],
            models=[
                {"model": "tie-a", "thinking": "none"},
                {"model": "tie-b", "thinking": "none"},
                {"model": "third-c", "thinking": "none"},
                {"model": "subset-inc", "thinking": "none"},
            ],
            status="complete",
            started_at="2026-12-05T06:00:00Z",
        )
        for rid, model, score, passed in [
            ("r_tie_a", "tie-a", 10.0, 5),
            ("r_tie_b", "tie-b", 10.0, 5),
            ("r_third_c", "third-c", 6.0, 3),
        ]:
            db.upsert_run(
                rid,
                batch_id="b_cust_mix",
                game_id="sokoban",
                model=model,
                llm_type="openai_completion",
                thinking="none",
                suite_type="custom",
                suite_id=suite_id,
                suite_version="custom",
                rules_version="1.0",
                game_file_hash="hc_tie",
                suite_manifest_hash="mc_tie",
                expected_count=9,
                total_count=9,
                passed_count=passed,
                weighted_score=score,
                max_weighted_score=18.0,
                total_input_tokens=400,
                total_output_tokens=100,
                total_duration_ms=2000,
                total_steps=15,
                started_at="2026-12-05T06:00:00Z",
                finished_at="2026-12-05T06:05:00Z",
                status="complete",
            )
        # Incomplete subset run (6/9 puzzles -> is_complete=0) with higher raw score
        db.upsert_run(
            "r_subset_inc",
            batch_id="b_cust_mix",
            game_id="sokoban",
            model="subset-inc",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id=suite_id,
            suite_version="custom",
            rules_version="1.0",
            game_file_hash="hc_tie",
            suite_manifest_hash="mc_tie",
            expected_count=9,
            total_count=6,
            passed_count=6,
            weighted_score=15.0,
            max_weighted_score=18.0,
            total_input_tokens=100,
            total_output_tokens=20,
            total_duration_ms=500,
            total_steps=6,
            started_at="2026-12-05T06:00:00Z",
            finished_at="2026-12-05T06:02:00Z",
            status="complete",
        )
        db.flush()

        web_dist = tmp_path / "web_dist"
        web_dist.mkdir()
        (web_dist / "index.html").write_text("<html>LB</html>", encoding="utf-8")
        site_dir = export_static_site(db, data_dir / "replays", web_dist, tmp_path / "site")

    # 1. CLI `leaderboard show --suite custom` omits Cache column, pass %, and seconds in text output
    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "custom", "--data-dir", str(data_dir)]) == 0
    custom_txt = capsys.readouterr().out
    assert "Cache" not in custom_txt
    assert "%" not in custom_txt
    assert "tie-a" in custom_txt
    assert cli.main(["leaderboard", "show", "--ver", "1", "--suite", "custom", "--json", "--data-dir", str(data_dir)]) == 0
    default_out = json.loads(capsys.readouterr().out)
    assert [(e["rank"], e["model"]) for e in default_out["leaderboard"]] == [
        (1, "tie-a"),
        (1, "tie-b"),
        (3, "third-c"),
    ]

    # 2. CLI `--include-incomplete` includes subset-inc
    assert (
        cli.main(
            [
                "leaderboard",
            "show",
            "--ver",
            "1",
                "--suite",
                "custom",
                "--include-incomplete",
                "--json",
                "--data-dir",
                str(data_dir),
            ]
        )
        == 0
    )
    inc_out = json.loads(capsys.readouterr().out)
    assert [e["model"] for e in inc_out["leaderboard"]] == [
        "subset-inc",
        "tie-a",
        "tie-b",
        "third-c",
    ]

    # 3. Exported `custom.suites[0]` keeps all runs in `runs`, excludes incomplete from `leaderboard`, and shares tie rank
    index = json.loads((site_dir / "data" / "index.json").read_text(encoding="utf-8"))
    csuite = index["custom"]["suites"][0]
    assert len(csuite["runs"]) == 4
    assert [(e["rank"], e["model"]) for e in csuite["leaderboard"]] == [
        (1, "tie-a"),
        (1, "tie-b"),
        (3, "third-c"),
    ]


def test_cli_leaderboard_show_legacy_and_resume_suite_type_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace
    from puregamebench import cli

    results_dir = tmp_path / "legacy_results"
    (results_dir / "sokoban").mkdir(parents=True)
    (results_dir / "sokoban" / "20261123_213551_legacy-gpt.json").write_text(
        json.dumps(
            {
                "module": "sokoban",
                "model": "legacy-gpt",
                "timestamp": "2026-11-23T21:35:51",
                "levels": [
                    {
                        "level_id": "v2-s1-01",
                        "tier": "easy",
                        "passed": True,
                        "chance": 1,
                        "steps": 10,
                        "tool_calls": 2,
                        "duration_ms": 5000,
                        "terminal": "solved",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    assert cli.main(["db", "import-legacy", "--dir", str(results_dir), "--data-dir", str(data_dir)]) == 0
    capsys.readouterr()

    # Text output
    assert cli.main(["leaderboard", "show", "--suite", "legacy", "--data-dir", str(data_dir)]) == 0
    txt_out = capsys.readouterr().out
    assert "legacy-gpt" in txt_out
    assert "sokoban" in txt_out
    assert "Cache" not in txt_out
    assert "%" not in txt_out
    assert "5.0s" not in txt_out
    assert "0m" in txt_out

    # JSON output
    assert cli.main(["leaderboard", "show", "--suite", "legacy", "--json", "--data-dir", str(data_dir)]) == 0
    json_out = json.loads(capsys.readouterr().out)
    assert json_out["suite"] == "legacy"
    assert len(json_out["leaderboard"]) == 1
    assert json_out["leaderboard"][0]["model"] == "legacy-gpt"
    assert len(json_out["runs"]) == 1
    assert json_out["runs"][0]["suite_type"] == "legacy"

    # _resume_suite_mismatch detects suite_type change even when suite_id matches
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        mismatch = cli._resume_suite_mismatch(
            db,
            "b1",
            {"suite_type": "official", "suite_id": "same-id"},
            SimpleNamespace(
                suite_type="custom",
                suite_id="same-id",
                manifest_hash="",
                game_file_hashes={},
            ),
        )
    assert mismatch is not None
    assert "suite_type" in mismatch


def test_resume_suite_mismatch_allows_compatible_official_opt_in_bump_and_rejects_hash_change(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace
    from puregamebench import cli

    with BenchmarkDB(tmp_path / "benchmark.db") as db:
        db.upsert_batch(
            "b-v12",
            suite_type="official",
            suite_id="v1.2",
            games=["blackbox", "pattern"],
            models=[{"model": "m", "thinking": "max"}],
            status="halted",
        )
        db.upsert_run(
            "r-bb",
            batch_id="b-v12",
            game_id="blackbox",
            model="m",
            thinking="max",
            suite_type="official",
            suite_id="v1.2",
            suite_version="v1.2",
            rules_version="2.0",
            game_file_hash="hash-bb-555",
            suite_manifest_hash="manifest-v12",
            expected_count=15,
            total_count=15,
            passed_count=15,
            weighted_score=37.5,
            max_weighted_score=37.5,
            status="complete",
        )
        db.flush()
        batch_row = db.get_batch("b-v12") or {}

        # Compatible official v1.2 -> v1.3 bump (same game_file_hash, new manifest_hash): allowed.
        ok = cli._resume_suite_mismatch(
            db,
            "b-v12",
            batch_row,
            SimpleNamespace(
                suite_type="official",
                suite_id="v1.3",
                manifest_hash="manifest-v13",
                game_file_hashes={"blackbox": "hash-bb-555", "pattern": "hash-pat-555", "atomix": "hash-at"},
            ),
        )
        assert ok is None

        # Official bump where puzzle file hash actually changed (e.g. v1.1 -> v1.3): rejected.
        bad_hash = cli._resume_suite_mismatch(
            db,
            "b-v12",
            batch_row,
            SimpleNamespace(
                suite_type="official",
                suite_id="v1.3",
                manifest_hash="manifest-v13",
                game_file_hashes={"blackbox": "hash-bb-DIFFERENT"},
            ),
        )
        assert bad_hash is not None
        assert "file hash changed" in bad_hash

        # Custom suite_id change is still strictly rejected.
        bad_custom = cli._resume_suite_mismatch(
            db,
            "b-v12",
            {"suite_type": "custom", "suite_id": "custom-old"},
            SimpleNamespace(
                suite_type="custom",
                suite_id="custom-new",
                manifest_hash="m2",
                game_file_hashes={"blackbox": "hash-bb-555"},
            ),
        )
        assert bad_custom is not None
        assert "suite_id changed" in bad_custom


def test_resume_restores_saved_level_subset_and_preserves_batch_timestamps(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from puregamebench import cli

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        db.upsert_batch(
            "b-sub",
            suite_type="official",
            suite_id="v1.0",
            games=["fake"],
            models=[{"model": "m", "thinking": "max", "llm_type": "openai_completion"}],
            status="complete",
            started_at="2026-12-05T10:00:00Z",
            finished_at="2026-12-05T10:05:00Z",
            cli_args={"level_ids_by_game": {"fake": ["fake-easy-01", "fake-hard-01"]}},
        )
        puzzles = [
            SimpleNamespace(id="fake-easy-01"),
            SimpleNamespace(id="fake-easy-02"),
            SimpleNamespace(id="fake-hard-01"),
        ]
        restored = cli._resolve_resume_level_ids(
            db, "b-sub", db.get_batch("b-sub") or {}, {"fake": puzzles}
        )
        assert restored == {"fake": {"fake-easy-01", "fake-hard-01"}}

        # Resuming preserves original started_at and clears stale finished_at while running
        db.upsert_batch("b-sub", status="running", started_at=None)
        row = db.get_batch("b-sub")
        assert row is not None
        assert row["started_at"] == "2026-12-05T10:00:00Z"
        assert row["finished_at"] is None
        assert json.loads(row["cli_args_json"]) == {
            "level_ids_by_game": {"fake": ["fake-easy-01", "fake-hard-01"]}
        }

        # Fallback for legacy batches with cli_args_json=None when all subset levels have attempts
        db.upsert_batch(
            "b-legacy",
            suite_type="official",
            suite_id="v1.0",
            games=["fake"],
            models=[{"model": "m", "thinking": "max", "llm_type": "openai_completion"}],
            status="complete",
        )
        db.upsert_run(
            "r-legacy",
            batch_id="b-legacy",
            game_id="fake",
            model="m",
            llm_type="openai_completion",
            thinking="max",
            suite_type="official",
            suite_id="v1.0",
            suite_version="v1.0",
            rules_version="1.0",
            game_file_hash="h",
            suite_manifest_hash="mh",
            is_complete=False,
            total_count=2,
        )
        db.record_attempt(
            "a1",
            run_id="r-legacy",
            game_id="fake",
            level_id="fake-easy-01",
            puzzle_hash="p1",
            tier="easy",
            passed=True,
            score=1.0,
            terminal="solved",
            steps=1,
            tool_calls=1,
            chances_used=1,
            input_tokens=1,
            output_tokens=1,
            duration_ms=1,
        )
        db.record_attempt(
            "a2",
            run_id="r-legacy",
            game_id="fake",
            level_id="fake-hard-01",
            puzzle_hash="p2",
            tier="hard",
            passed=False,
            score=0.0,
            terminal="api_error",
            steps=0,
            tool_calls=0,
            chances_used=1,
            input_tokens=0,
            output_tokens=0,
            duration_ms=1,
        )
        # Interrupted/running legacy batch MUST NOT drop unattempted levels
        assert (
            cli._resolve_resume_level_ids(
                db, "b-legacy", db.get_batch("b-legacy") or {}, {"fake": puzzles}
            )
            == {}
        )
        # Completed legacy batch with exact matching attempt count restores its subset
        db.upsert_run(
            "r-legacy",
            batch_id="b-legacy",
            game_id="fake",
            model="m",
            status="complete",
            total_count=2,
        )
        inferred = cli._resolve_resume_level_ids(
            db, "b-legacy", db.get_batch("b-legacy") or {}, {"fake": puzzles}
        )
        assert inferred == {"fake": {"fake-easy-01", "fake-hard-01"}}

        # Partial resume preserves saved thinking when --models is explicitly passed without --thinking
        all_cfgs = [
            cli.ModelConfig("m", "https://example.com", "k", "openai_completion", thinking="max"),
        ]
        resumed_cfgs = cli._resolve_resume_models(
            all_cfgs,
            json.dumps([{"model": "m", "thinking": "none", "llm_type": "openai_completion"}]),
            ["m"],
            None,
        )
        assert resumed_cfgs[0].thinking == "none"


def test_cli_run_default_and_all_exclude_opt_in_games_and_allow_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default / ``--games all`` omit OPT_IN_ONLY_GAMES; explicit ``--games`` & ``--resume`` run them."""
    from puregamebench import cli
    from puregamebench.core.protocol import OPT_IN_ONLY_GAMES
    from puregamebench.suites.loader import load_suite

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "- llm_model: mock-m\n"
        "  llm_base_url: https://example.invalid/v1\n"
        "  llm_auth_token: dummy\n"
        "  llm_type: openai_completion\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "data"
    captured_game_ids: list[list[str]] = []

    def _fake_run_batch(self: Any, **kwargs: Any) -> BatchSummary:
        gids = [plugin.meta.id for plugin, _ in kwargs["games_and_puzzles"]]
        captured_game_ids.append(gids)
        return BatchSummary(
            batch_id=kwargs.get("resume_batch_id") or "fake-batch",
            status="complete",
            interrupted=False,
            suite_type="official",
            suite_id="v1.0",
            games=gids,
            models=[],
            ranking=[],
        )

    monkeypatch.setattr(cli.Orchestrator, "run_batch", _fake_run_batch)

    base_args = [
        "run",
            "--ver",
            "1",
        "--models",
        "mock-m",
        "--display",
        "none",
        "--quiet",
        "--config",
        str(cfg_path),
        "--data-dir",
        str(data_dir),
    ]

    # 1. Omitted --games -> 12 core games (excludes the 10 opt-in games)
    assert cli.main(base_args) == 0
    assert len(captured_game_ids[-1]) == 12
    assert set(captured_game_ids[-1]).isdisjoint(OPT_IN_ONLY_GAMES)

    # 2. Explicit --games all -> same 12 core games
    assert cli.main([*base_args, "--games", "all"]) == 0
    assert captured_game_ids[-1] == captured_game_ids[-2]

    # 3. Explicit --games bridges,sudoku,kakuro,yinyang,marble_run -> runs requested opt-in games
    assert cli.main([*base_args, "--games", "bridges,sudoku,kakuro,yinyang,marble_run"]) == 0
    assert captured_game_ids[-1] == ["bridges", "sudoku", "kakuro", "yinyang", "marble_run"]

    # 4. --resume on an existing opt-in game batch must not strip its saved game
    loaded_bridges = load_suite("official", resolve_paths(), games=["bridges"], verify_hash=True)
    with BenchmarkDB(data_dir / "benchmark.db") as db:
        db.upsert_batch(
            "b-optin",
            suite_type="official",
            suite_id=loaded_bridges.suite_id,
            games=["bridges"],
            models=[{"model": "mock-m", "thinking": "max", "llm_type": "openai_completion"}],
            status="interrupted",
        )
        db.upsert_run(
            "r-optin",
            batch_id="b-optin",
            game_id="bridges",
            model="mock-m",
            thinking="max",
            suite_type="official",
            suite_id=loaded_bridges.suite_id,
            suite_version=loaded_bridges.suite_version,
            rules_version="2.0",
            game_file_hash=loaded_bridges.game_file_hashes["bridges"],
            suite_manifest_hash=loaded_bridges.manifest_hash,
            is_complete=False,
            total_count=0,
        )
        db.flush()
    assert cli.main([*base_args, "--resume", "b-optin"]) == 0
    assert captured_game_ids[-1] == ["bridges"]

    # 5. Custom suite containing ONLY an opt-in game fails with explicit --games guidance
    custom_dir = tmp_path / "custom-optin"
    assert (
        cli.main(
            [
                "generate",
                "--games",
                "flip",
                "--per-tier",
                "1",
                "--seed",
                "7",
                "--workers",
                "1",
                "--custom-dir",
                str(custom_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    rc_empty = cli.main(
        [*base_args, "--suite", "custom", "--custom-dir", str(custom_dir)]
    )
    assert rc_empty == 1
    err = capsys.readouterr().err
    assert "flip" in err and "--games" in err
    # Passing --games flip explicitly succeeds
    assert (
        cli.main(
            [*base_args, "--suite", "custom", "--custom-dir", str(custom_dir), "--games", "flip"]
        )
        == 0
    )
    assert captured_game_ids[-1] == ["flip"]

    # 6. list-games marks default_run=False / opt-in for the 10 excluded games
    capsys.readouterr()
    assert cli.main(["list-games", "--ver", "1", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 22
    assert {g["id"] for g in listed if not g["default_run"]} == set(OPT_IN_ONLY_GAMES)
    assert cli.main(["list-games", "--ver", "1"]) == 0
    table_out = capsys.readouterr().out
    assert "opt-in" in table_out


def test_cli_run_prints_session_id_on_error_keyboard_interrupt_and_api_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli
    from puregamebench.core.orchestrator import ModelBatchStats
    from puregamebench.core.runner import LevelAttemptResult

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)
    custom_dir = tmp_path / "custom"
    generate_suite(reg, custom_dir, "custom", ["fake"], per_tier=1, seed=11, max_workers=1)

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "- llm_model: mock-m1\n"
        "  llm_base_url: https://example.invalid/v1\n"
        "  llm_auth_token: tok\n"
        "  llm_type: openai_completion\n",
        encoding="utf-8",
    )
    base_args = [
        "run",
            "--ver",
            "1",
        "--games",
        "fake",
        "--models",
        "mock-m1",
        "--suite",
        "custom",
        "--display",
        "none",
        "--quiet",
        "--config",
        str(cfg_path),
        "--data-dir",
        str(tmp_path / "data"),
        "--custom-dir",
        str(custom_dir),
    ]

    # 1. Uncaught worker exception (summary is None; session ID read from orchestrator.last_batch_id)
    class _CrashOrchestrator:
        def __init__(self, *args, **kwargs):
            self.last_batch_id = None

        def run_batch(self, models, games_and_puzzles, suite_meta=None, display_concurrency=3, resume_batch_id=None, stop_event=None):
            self.last_batch_id = "b_crash_01"
            raise RuntimeError("boom disk full")

    monkeypatch.setattr(cli, "Orchestrator", _CrashOrchestrator)
    capsys.readouterr()
    rc_err = cli.main(base_args)
    assert rc_err == 1
    err_crash = capsys.readouterr().err
    assert "boom disk full" in err_crash
    assert "Session ID: b_crash_01" in err_crash
    assert "pgb run --ver 1 --resume b_crash_01" in err_crash

    # 2. Direct KeyboardInterrupt escaping run_batch (summary is None)
    class _KbdIntOrchestrator:
        def __init__(self, *args, **kwargs):
            self.last_batch_id = None

        def run_batch(self, models, games_and_puzzles, suite_meta=None, display_concurrency=3, resume_batch_id=None, stop_event=None):
            self.last_batch_id = "b_kbd_02"
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "Orchestrator", _KbdIntOrchestrator)
    capsys.readouterr()
    rc_kbd = cli.main(base_args)
    assert rc_kbd == 130
    err_kbd = capsys.readouterr().err
    assert "Session ID: b_kbd_02" in err_kbd
    assert "pgb run --ver 1 --resume b_kbd_02" in err_kbd

    # 3. Completed batch with failed status
    class _FailedStatusOrchestrator:
        def __init__(self, *args, **kwargs):
            self.last_batch_id = None

        def run_batch(self, models, games_and_puzzles, suite_meta=None, display_concurrency=3, resume_batch_id=None, stop_event=None):
            self.last_batch_id = "b_fail_03"
            return BatchSummary(
                batch_id="b_fail_03",
                status="failed",
                interrupted=False,
                suite_type="custom",
                suite_id=suite_meta.suite_id,
                games=["fake"],
                models=[],
                ranking=[],
            )

    monkeypatch.setattr(cli, "Orchestrator", _FailedStatusOrchestrator)
    capsys.readouterr()
    rc_fail = cli.main(base_args)
    assert rc_fail == 1
    err_fail = capsys.readouterr().err
    assert "Session ID: b_fail_03" in err_fail
    assert "pgb run --ver 1 --resume b_fail_03" in err_fail

    # 4. Completed batch with api_error level attempt prints warning + session ID
    class _ApiErrOrchestrator:
        def __init__(self, *args, **kwargs):
            self.last_batch_id = None

        def run_batch(self, models, games_and_puzzles, suite_meta=None, display_concurrency=3, resume_batch_id=None, stop_event=None):
            self.last_batch_id = "b_apierr_04"
            return BatchSummary(
                batch_id="b_apierr_04",
                status="complete",
                interrupted=False,
                suite_type="custom",
                suite_id=suite_meta.suite_id,
                games=["fake"],
                models=[
                    ModelBatchStats(
                        model="mock-m1",
                        thinking="max",
                        attempts=[
                            LevelAttemptResult(
                                attempt_id="a1",
                                run_id="r1",
                                game_id="fake",
                                level_id="fake-easy-01",
                                puzzle_hash="ph",
                                tier="easy",
                                passed=False,
                                score=0.0,
                                terminal=TerminalReason.API_ERROR,
                                steps=0,
                                tool_calls=0,
                                chances_used=1,
                                input_tokens=0,
                                cache_read_tokens=0,
                                cache_creation_tokens=0,
                                output_tokens=0,
                                duration_ms=0,
                                truncated_turns=0,
                                replay_relpath=None,
                                raw_log_relpath=None,
                            )
                        ],
                    )
                ],
                ranking=[],
            )

    monkeypatch.setattr(cli, "Orchestrator", _ApiErrOrchestrator)
    capsys.readouterr()
    rc_api = cli.main(base_args)
    assert rc_api == 0
    err_api = capsys.readouterr().err
    assert "1 level(s) ended with api_error" in err_api
    assert "Session ID: b_apierr_04" in err_api
    assert "pgb run --ver 1 --resume b_apierr_04" in err_api
