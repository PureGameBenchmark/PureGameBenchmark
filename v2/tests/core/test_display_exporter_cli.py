"""Tests for display backends (headless, TUI, WebLiveServer), static exporter, v2 CLI, and run.py."""
from __future__ import annotations

from contextlib import closing
import gzip
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import random
import signal
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
import urllib.error
import urllib.request
import zipfile

import pytest
from rich.console import Console

from puregamebench.core.config import ModelConfig
from puregamebench.core.events import EventBus
from puregamebench.core.paths import RuntimePaths, resolve_paths
from puregamebench.core.protocol import (
    OPT_IN_ONLY_GAMES,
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
from puregamebench.v2.protocol import EpisodeResult, V2_RULES_VERSION, V2_SUITE_VERSION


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
    """Populate v2 DB with official (complete + incomplete) and custom runs."""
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

    db.upsert_batch(
        "batch_off_1",
        suite_type="official",
        suite_id=V2_SUITE_VERSION,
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
        suite_id=V2_SUITE_VERSION,
        suite_version=V2_SUITE_VERSION,
        rules_version=V2_RULES_VERSION,
        game_file_hash="hash_soko_v2",
        suite_manifest_hash="mhash_v2",
        benchmark_version=2,
        seed=0,
        oae_score=100.0,
        stop_reason="game_won",
        expected_count=1,
        started_at="2026-12-05T01:00:00Z",
        finished_at="2026-12-05T01:05:00Z",
        status="complete",
        passed_count=1,
        total_count=1,
        weighted_score=100.0,
        max_weighted_score=100.0,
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
        "level_id": "sokoban-hard-01",
        "tier": "hard",
        "puzzle_hash": "phash_hard_01",
        "model": "claude-opus",
        "thinking": "max",
        "passed": True,
        "score": 100.0,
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
        "cli_session_id": "secret-session-id",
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
        "reflections": [],
    }
    write_replay_atomic(replays_dir, "att_off_1", replay_off_1)
    db.record_attempt(
        "att_off_1",
        run_id="run_off_max",
        game_id="sokoban",
        level_id="sokoban-hard-01",
        puzzle_hash="phash_hard_01",
        tier="hard",
        passed=True,
        score=100.0,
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

    db.upsert_run(
        "run_off_none_inc",
        batch_id="batch_off_1",
        game_id="sokoban",
        model="claude-opus",
        llm_type="anthropic_message",
        thinking="none",
        suite_type="official",
        suite_id=V2_SUITE_VERSION,
        suite_version=V2_SUITE_VERSION,
        rules_version=V2_RULES_VERSION,
        game_file_hash="hash_soko_v2",
        suite_manifest_hash="mhash_v2",
        benchmark_version=2,
        seed=0,
        expected_count=3,
        started_at="2026-12-05T01:06:00Z",
        finished_at="2026-12-05T01:08:00Z",
        status="interrupted",
        passed_count=0,
        total_count=1,
        weighted_score=0.0,
        max_weighted_score=100.0,
        total_input_tokens=200,
        total_output_tokens=50,
        total_duration_ms=1000,
        total_steps=2,
    )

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
        rules_version=V2_RULES_VERSION,
        game_file_hash="hash_custom_1",
        suite_manifest_hash="mhash_custom_1",
        benchmark_version=2,
        seed=0,
        oae_score=100.0,
        stop_reason="game_won",
        expected_count=1,
        started_at="2026-12-05T02:00:00Z",
        finished_at="2026-12-05T02:02:00Z",
        status="complete",
        passed_count=1,
        total_count=1,
        weighted_score=100.0,
        max_weighted_score=100.0,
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
            "level_id": "sokoban-hard-01",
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
        level_id="sokoban-hard-01",
        puzzle_hash="phash_custom_01",
        tier="hard",
        passed=True,
        score=100.0,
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


def _make_web_dist(tmp_path: Path, name: str = "web_dist") -> Path:
    web_dist = tmp_path / name
    (web_dist / "assets").mkdir(parents=True, exist_ok=True)
    (web_dist / "index.html").write_text("<html><body>PGB</body></html>", encoding="utf-8")
    (web_dist / "assets" / "app.js").write_text("console.log('pgb');", encoding="utf-8")
    return web_dist


def _write_ref_steps(official_dir: Path, games: list[str]) -> None:
    ref_games: dict[str, Any] = {}
    for gid in games:
        data = json.loads((official_dir / f"{gid}.json").read_text(encoding="utf-8"))
        ref_games[gid] = {
            "pool": "core",
            "levels": [
                {
                    "index": idx,
                    "level_id": p["id"],
                    "puzzle_hash": p["puzzle_hash"],
                    "primary": p["difficulty_metrics"]["primary"],
                    "ref_steps": 1,
                    "ref_method": "witness_steps",
                }
                for idx, p in enumerate(data["puzzles"], start=1)
            ],
        }
    (official_dir / "v2_ref_steps.json").write_text(
        json.dumps({"schema_version": 1, "v2_suite_version": V2_SUITE_VERSION, "games": ref_games}),
        encoding="utf-8",
    )


def test_export_static_site_schema_replays_and_no_raw_messages(tmp_path: Path) -> None:
    from puregamebench.storage.exporter import export_static_site

    data_dir = tmp_path / "data"
    web_dist = _make_web_dist(tmp_path)
    out_dir = tmp_path / "site"

    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        ids = _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        exported = export_static_site(db, data_dir / "replays", web_dist, out_dir)

    assert exported == out_dir
    assert (out_dir / "index.html").read_text(encoding="utf-8") == "<html><body>PGB</body></html>"
    assert not (out_dir / "data" / "logs").exists()
    assert not (out_dir / "logs").exists()

    index = json.loads((out_dir / "data" / "index.json").read_text(encoding="utf-8"))
    assert index["schema_version"] == 1
    assert index["benchmark_version"] == 2
    assert index["active_suite_version"] == V2_SUITE_VERSION
    assert index["active_rules_version"] == V2_RULES_VERSION
    assert isinstance(index["games"], list) and len(index["games"]) == 22
    assert len(index["custom"]["runs"]) == 1
    assert index["custom"]["runs"][0]["suite_id"] == "custom-20261205-aaaa1111"

    runs_by_id = {r["run_id"]: r for r in index["runs"]}
    assert runs_by_id["run_off_max"]["is_complete"] is True
    assert runs_by_id["run_off_none_inc"]["is_complete"] is False

    attempts_by_id = {a["attempt_id"]: a for a in index["attempts_index"]}
    att = attempts_by_id[ids["official_attempt"]]
    assert att["puzzle_hash"] == "phash_hard_01"
    assert att["model"] == "claude-opus"
    assert att["thinking"] == "max"
    assert att["replay_url"] == f"data/replays/{ids['official_attempt']}.json"
    assert "raw_log_relpath" not in att
    assert "messages" not in att

    for aid in ids.values():
        rpath = out_dir / "data" / "replays" / f"{aid}.json"
        assert rpath.is_file()
        rdata = json.loads(rpath.read_text(encoding="utf-8"))
        assert "messages" not in rdata
        assert "cli_session_id" not in rdata
        for t in rdata.get("turns", []):
            assert "messages" not in t

    for fp in out_dir.rglob("*"):
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            assert "SECRET_RAW_MSG" not in txt
            assert "LEAK_ME_IF_NOT_STRIPPED" not in txt
            assert "secret-session-id" not in txt
            if fp.suffix == ".json":
                assert '"messages"' not in txt


def test_export_static_site_and_replay_file_permissions_0644(tmp_path: Path) -> None:
    from puregamebench.storage.exporter import export_static_site

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "site"
    web_dist = _make_web_dist(tmp_path)
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        ids = _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        export_static_site(db, data_dir / "replays", web_dist, out_dir)

    assert stat.S_IMODE((out_dir / "data" / "index.json").stat().st_mode) == 0o644
    for aid in ids.values():
        assert stat.S_IMODE((data_dir / "replays" / f"{aid}.json").stat().st_mode) == 0o644
        assert stat.S_IMODE((out_dir / "data" / "replays" / f"{aid}.json").stat().st_mode) == 0o644


def test_export_static_site_handles_zip_traversable_and_rejects_missing_web_dist(tmp_path: Path) -> None:
    from puregamebench.storage.exporter import export_static_site

    data_dir = tmp_path / "data"
    zip_path = tmp_path / "pkg.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("web_dist/index.html", "<html>zip</html>")
        zf.writestr("web_dist/assets/style.css", "body{}")

    traversable = zipfile.Path(zip_path, at="web_dist/")
    out1 = tmp_path / "site_zip"
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        export_static_site(db, data_dir / "replays", traversable, out1)
        with pytest.raises(FileNotFoundError, match="index.html"):
            export_static_site(db, data_dir / "replays", tmp_path / "nonexistent_dist", tmp_path / "site_missing")

    assert (out1 / "index.html").read_text(encoding="utf-8") == "<html>zip</html>"
    assert (out1 / "assets" / "style.css").read_text(encoding="utf-8") == "body{}"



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
        SimpleNamespace(
            rank=1, model="claude-opus", thinking="max",
            weighted_score=100.0, max_weighted_score=100.0,
            passed_count=3, evaluated_count=3, completed_count=3, total_count=3,
            total_input_tokens=10000, cache_read_tokens=4000, cache_creation_tokens=500,
            total_output_tokens=2000, total_tokens=12000,
            total_duration_ms=15400, total_steps=32,
        ),
        SimpleNamespace(
            rank=2, model="gpt-6", thinking="none",
            weighted_score=80.0, max_weighted_score=100.0,
            passed_count=2, evaluated_count=3, completed_count=2, total_count=3,
            total_input_tokens=14000, cache_read_tokens=0, cache_creation_tokens=0,
            total_output_tokens=3000, total_tokens=17000,
            total_duration_ms=22100, total_steps=40,
        ),
        SimpleNamespace(
            rank=3, model="deepseek-r", thinking="max",
            weighted_score=60.0, max_weighted_score=100.0,
            passed_count=1, evaluated_count=3, completed_count=2, total_count=3,
            total_input_tokens=8000, cache_read_tokens=2000, cache_creation_tokens=0,
            total_output_tokens=1500, total_tokens=9500,
            total_duration_ms=9800, total_steps=20,
        ),
    ]

    podium_normal = render_podium_ascii(ranking, interrupted=False)
    assert "#1" in podium_normal and "#2" in podium_normal and "#3" in podium_normal
    assert "claude-opus" in podium_normal and "Cache" in podium_normal

    podium_no_cache = render_podium_ascii(ranking, interrupted=False, show_cache=False)
    assert "Cache" not in podium_no_cache

    podium_compact = render_podium_ascii(
        ranking, interrupted=False, show_cache=False, show_pass_pct=False, time_minutes_only=True
    )
    assert "Cache" not in podium_compact and "%" not in podium_compact and "0m" in podium_compact

    podium_int = render_podium_ascii(ranking, interrupted=True, common_level_count=2)
    assert "2" in podium_int and "interrupted" in podium_int.lower()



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





def test_cli_list_games_generate_verify_and_removed_v1_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)

    assert cli.main(["list-games"]) == 0
    out = capsys.readouterr().out
    assert "fake" in out and "core" in out

    # Removed v1 flags / subcommands must be rejected by v2 parser.
    for removed_argv in (
        ["list-games", "--ver", "1"],
        ["run", "--eco"],
        ["generate", "--games", "fake", "--per-tier", "2"],
        ["db", "import-legacy", "--dir", str(tmp_path)],
    ):
        with pytest.raises(SystemExit):
            cli.main(removed_argv)

    custom_dir = tmp_path / "custom"
    rc_deny = cli.main(
        ["generate", "--games", "fake", "--seed", "42", "--freeze-official", "--custom-dir", str(custom_dir)]
    )
    assert rc_deny == 1
    assert "force" in capsys.readouterr().err.lower()

    # Default v2 generate produces 3 ladder puzzles (easy/medium/hard) per game.
    assert cli.main(["generate", "--games", "fake", "--seed", "42", "--workers", "1", "--custom-dir", str(custom_dir)]) == 0
    manifest = json.loads((custom_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["games"]["fake"]["puzzle_count"] == 3
    assert manifest["games"]["fake"]["counts_by_tier"] == {"easy": 1, "medium": 1, "hard": 1}

    assert cli.main(["verify-suite", "--suite", "custom", "--custom-dir", str(custom_dir)]) == 0

    partial_official = tmp_path / "partial_official"
    generate_suite(
        reg, partial_official, suite_type="official", games=["fake"],
        per_game=2, seed=42, suite_version=V2_SUITE_VERSION, max_workers=1, allow_official_overwrite=True,
    )
    _write_ref_steps(partial_official, ["fake"])
    orig_resolve = cli.resolve_paths
    monkeypatch.setattr(
        cli, "resolve_paths",
        lambda **kw: RuntimePaths(**{**orig_resolve(**kw).__dict__, "official_dir": partial_official}),
    )
    assert cli.main(["verify-suite", "--suite", "official"]) == 1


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
    rc = cli.main(["generate", "--games", "fake", "--freeze-official", "--force"])
    assert rc == 1
    assert "read-only bundled" in capsys.readouterr().err.lower()
    assert sentinel.read_text(encoding="utf-8") == "immutable"


def test_cli_run_missing_websockets_exits_with_install_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)
    custom_dir = tmp_path / "custom"
    generate_suite(reg, custom_dir, "custom", ["fake"], per_game=1, seed=9, max_workers=1)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "- llm_model: mock-m1\n  llm_base_url: https://example.invalid/v1\n"
        "  llm_auth_token: tok\n  llm_type: openai_completion\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "websockets", None)
    rc = cli.main([
        "run", "--games", "fake", "--models", "mock-m1", "--suite", "custom",
        "--display", "web", "--config", str(cfg_path),
        "--data-dir", str(tmp_path / "data"), "--custom-dir", str(custom_dir),
    ])
    assert rc != 0
    assert 'pip install "puregamebench[web]"' in capsys.readouterr().err


def test_cli_run_sigint_sets_stop_event_and_returns_130(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)
    custom_dir = tmp_path / "custom"
    generate_suite(reg, custom_dir, "custom", ["fake"], per_game=1, seed=9, max_workers=1)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "- llm_model: mock-m1\n  llm_base_url: https://example.invalid/v1\n"
        "  llm_auth_token: tok\n  llm_type: openai_completion\n",
        encoding="utf-8",
    )
    observed = {"set": False, "batch_id": ""}

    def _fake_run_v2_batch(tasks, *, batch_id, stop_event=None, **kwargs):
        signal.raise_signal(signal.SIGINT)
        observed["set"] = bool(stop_event is not None and stop_event.is_set())
        observed["batch_id"] = batch_id
        return [
            EpisodeResult(
                run_id="r1", batch_id=batch_id, game_id="fake", seed=0,
                model="mock-m1", thinking="max", llm_type="openai_completion",
                stop_reason="interrupted",
            )
        ]

    monkeypatch.setattr(cli, "run_v2_batch", _fake_run_v2_batch)
    rc = cli.main([
        "run", "--games", "fake", "--models", "mock-m1", "--suite", "custom",
        "--display", "none", "--quiet", "--config", str(cfg_path),
        "--data-dir", str(tmp_path / "data"), "--custom-dir", str(custom_dir),
    ])
    assert observed["set"] is True
    assert rc == 130
    err = capsys.readouterr().err
    assert observed["batch_id"] in err
    assert f"python run.py run --resume {observed['batch_id']}" in err


def test_cli_run_tui_web_shows_url_in_header_and_exits_tui_before_keep_web(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli
    from puregamebench.display.tui import TUI

    console = Console(width=120, height=35, force_terminal=True, record=True)
    tui_obj = TUI(console=console, screen=False, web_url="http://127.0.0.1:8765/#/live")
    with console.capture() as cap:
        console.print(tui_obj.render())
    assert "http://127.0.0.1:8765/#/live" in cap.get()

    reg = _make_fake_registry()
    monkeypatch.setattr(cli, "_build_registry", lambda: reg)
    custom_dir = tmp_path / "custom"
    generate_suite(reg, custom_dir, "custom", ["fake"], per_game=1, seed=11, max_workers=1)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "- llm_model: mock-m1\n  llm_base_url: https://example.invalid/v1\n"
        "  llm_auth_token: tok\n  llm_type: openai_completion\n",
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
            if stop_ref and stop_ref[0] is not None:
                threading.Timer(0.05, stop_ref[0].set).start()

    def _stub_run_v2_batch(tasks, *, batch_id, event_bus=None, stop_event=None, **kwargs):
        lifecycle.append("run_v2_batch")
        stop_ref.append(stop_event)
        if event_bus is not None:
            event_bus.publish(
                "batch_finished",
                {"batch_id": batch_id, "status": "complete", "interrupted": False, "ranking": []},
            )
        return []

    monkeypatch.setattr(cli, "TUI", _SpyTUI)
    monkeypatch.setattr(cli, "run_v2_batch", _stub_run_v2_batch)

    rc = cli.main([
        "run", "--games", "fake", "--models", "mock-m1", "--suite", "custom",
        "--display", "tui,web", "--port", "0", "--keep-web",
        "--config", str(cfg_path), "--data-dir", str(tmp_path / "data"),
        "--custom-dir", str(custom_dir),
    ])
    assert rc == 130
    assert captured_urls and captured_urls[0] is not None
    assert captured_urls[0].endswith("/#/live")
    assert lifecycle == ["tui_enter", "run_v2_batch", "tui_exit"]
    assert "Keeping live web server open" in capsys.readouterr().out


def test_cli_run_default_and_all_exclude_opt_in_games_and_allow_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "- llm_model: mock-m\n  llm_base_url: https://example.invalid/v1\n"
        "  llm_auth_token: dummy\n  llm_type: openai_completion\n",
        encoding="utf-8",
    )
    data_dir = tmp_path / "data"
    captured_game_ids: list[list[str]] = []

    def _fake_run_v2_batch(tasks, *, batch_id, **kwargs):
        captured_game_ids.append([t.game_id for t in tasks])
        return []

    monkeypatch.setattr(cli, "run_v2_batch", _fake_run_v2_batch)
    base_args = [
        "run", "--models", "mock-m", "--display", "none", "--quiet",
        "--config", str(cfg_path), "--data-dir", str(data_dir),
    ]
    assert cli.main(base_args) == 0
    assert len(captured_game_ids[-1]) == 12
    assert set(captured_game_ids[-1]).isdisjoint(OPT_IN_ONLY_GAMES)

    assert cli.main([*base_args, "--games", "all"]) == 0
    assert captured_game_ids[-1] == captured_game_ids[-2]

    assert cli.main([*base_args, "--games", "bridges,sudoku"]) == 0
    assert captured_game_ids[-1] == ["bridges", "sudoku"]

    capsys.readouterr()
    assert cli.main(["list-games", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 22
    assert {g["id"] for g in listed if g["pool"] == "opt-in"} == set(OPT_IN_ONLY_GAMES)


def test_cli_leaderboard_show_build_serve_and_empty_db(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    # Non-existent DB must not create any .db file on show or build.
    empty_data = tmp_path / "nodata"
    web_dist = _make_web_dist(tmp_path)
    empty_site = tmp_path / "empty_site"
    assert cli.main(["leaderboard", "show", "--suite", "official", "--data-dir", str(empty_data), "--json"]) == 0
    empty_payload = json.loads(capsys.readouterr().out)
    assert empty_payload["leaderboard"] == []
    assert cli.main([
        "leaderboard", "build", "--data-dir", str(empty_data),
        "--out", str(empty_site), "--web-dist", str(web_dist),
    ]) == 0
    assert not empty_data.exists()
    assert (empty_site / "data" / "index.json").is_file()

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        _seed_sample_db(db, data_dir / "replays", data_dir / "logs")

    capsys.readouterr()
    assert cli.main(["leaderboard", "show", "--suite", "official", "--data-dir", str(data_dir), "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["benchmark_version"] == 2
    assert shown["active_suite_version"] == V2_SUITE_VERSION

    out_site = tmp_path / "built_site"
    assert cli.main([
        "leaderboard", "build", "--data-dir", str(data_dir),
        "--out", str(out_site), "--web-dist", str(web_dist),
    ]) == 0
    assert (out_site / "index.html").is_file()
    assert (out_site / "data" / "index.json").is_file()

    served_calls: list[tuple[Path, str, int]] = []
    monkeypatch.setattr(
        cli, "serve_static_site",
        lambda d, host="127.0.0.1", port=8080: served_calls.append((Path(d), host, port)),
    )
    assert cli.main(["leaderboard", "serve", "--dir", str(out_site), "--port", "9123"]) == 0
    assert served_calls == [(out_site, "127.0.0.1", 9123)]


def test_cli_leaderboard_rename_updates_runs_and_batch_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli

    data_dir = tmp_path / "data"
    data_args = ["--data-dir", str(data_dir)]
    config = tmp_path / "config.yaml"
    config.write_text(
        "- llm_model: claude-opus\n  llm_base_url: https://example.invalid/v1\n"
        "  llm_type: anthropic_message\n  llm_price: 2/10\n",
        encoding="utf-8",
    )
    rename = ["leaderboard", "rename", "--config", str(config), "claude-opus"]
    new_model = "provider/新模型's"
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        db.upsert_batch(
            "batch_off_1", status="complete",
            ranking=[{"model": "claude-opus", "note": "claude-opus", "weighted_score": 100.0}],
        )
        before_runs = db.query_all_runs()
        before_attempts = db.query_attempts()

        assert cli.main([*rename, "gpt-4o", *data_args]) == 1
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

        assert cli.main([
            "leaderboard", "rename", new_model, "final-name", *data_args,
            "--config", str(tmp_path / "missing.yaml"),
        ]) == 0
        assert db.query_renamed_model_prices()["final-name"] == (2.0, 10.0)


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
        "  llm_type: openai_completion\n  llm_price: 1/4\n",
        encoding="utf-8",
    )
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        db.upsert_batch(
            "b-wild", suite_type="official", suite_id=V2_SUITE_VERSION, games=["sokoban"],
            models=[
                {"model": "sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4", "thinking": "max"},
                {"model": "deepseek-flash-v4.1-1027", "thinking": "max"},
                {"model": "deepseek-flash-v4.1-1214", "thinking": "max"},
            ],
            status="complete",
        )
        for idx, model in enumerate(
            ("sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4", "deepseek-flash-v4.1-1027", "deepseek-flash-v4.1-1214")
        ):
            db.upsert_run(
                f"r-wild-{idx}", batch_id="b-wild", game_id="sokoban", model=model, thinking="max",
                suite_type="official", suite_id=V2_SUITE_VERSION, suite_version=V2_SUITE_VERSION,
                rules_version=V2_RULES_VERSION, game_file_hash="h-sok", benchmark_version=2, seed=0,
                oae_score=60.0, stop_reason="level_budget", expected_count=3, total_count=3,
                passed_count=2, weighted_score=60.0, max_weighted_score=100.0,
                total_input_tokens=1_000_000, total_output_tokens=0,
                finished_at=f"2026-12-20T0{idx}:00:00Z", status="complete",
            )
        db.flush()
        before_runs = db.query_all_runs()
        assert cli.main(["leaderboard", "rename", "deepseek-flash-*", "x", "--config", str(config), *data_args]) == 1
        assert "Multiple models match" in capsys.readouterr().err
        assert db.query_all_runs() == before_runs
        assert cli.main(["leaderboard", "rename", "no-such-*", "x", "--config", str(config), *data_args]) == 1
        assert "Model not found" in capsys.readouterr().err
        assert cli.main([
            "leaderboard", "rename", "sojufx/NemoChonk-Nano-95B-A7B*", "Mistral-5-Nano",
            "--config", str(config), *data_args,
        ]) == 0
        assert db.query_renamed_model_prices()["Mistral-5-Nano"] == (1.0, 4.0)


def test_cli_leaderboard_backup_restores_full_database(tmp_path: Path) -> None:
    from puregamebench import cli

    data_dir = tmp_path / "data"
    output = tmp_path / "backups" / "b1.sql.gz"
    backup = ["leaderboard", "backup", str(output), "--data-dir", str(data_dir)]
    assert cli.main(backup) == 1
    assert not data_dir.exists()
    db_path = data_dir / "benchmark_v2.db"
    with BenchmarkDB(db_path) as db:
        _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        assert cli.main(backup) == 0

    with gzip.open(output, "rt", encoding="utf-8") as dump, closing(sqlite3.connect(":memory:")) as restored:
        restored.executescript(dump.read())
        with closing(sqlite3.connect(db_path)) as source:
            assert list(restored.iterdump()) == list(source.iterdump())
        assert restored.execute("PRAGMA foreign_key_check").fetchall() == []
    assert cli.main(backup) == 1


def test_python_m_puregamebench_runs_help() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(repo_root / "src"))
    proc = subprocess.run(
        [sys.executable, "-m", "puregamebench", "--help"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "list-games" in proc.stdout
    assert "leaderboard" in proc.stdout


def test_v2_run_py_forwards_directly_and_rejects_v1_flags(capsys: pytest.CaptureFixture[str]) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(repo_root / "src"))
    help_proc = subprocess.run(
        [sys.executable, str(repo_root / "run.py")],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "list-games" in help_proc.stdout
    ver_proc = subprocess.run(
        [sys.executable, str(repo_root / "run.py"), "list-games", "--ver", "1"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_proc.returncode != 0


def test_export_static_site_rejects_overlapping_replays_or_web_dist_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from puregamebench import cli
    from puregamebench.storage.exporter import export_static_site

    data_dir = tmp_path / "data"
    web_dist = _make_web_dist(tmp_path)
    with BenchmarkDB(data_dir / "benchmark_v2.db") as db:
        ids = _seed_sample_db(db, data_dir / "replays", data_dir / "logs")
        replay_path = data_dir / "replays" / f"{ids['official_attempt']}.json"
        original_bytes = replay_path.read_bytes()
        with pytest.raises(ValueError, match="replays"):
            export_static_site(db, data_dir / "replays", web_dist, tmp_path)
        with pytest.raises(ValueError, match="web_dist"):
            export_static_site(db, data_dir / "replays", web_dist, web_dist)

    rc = cli.main([
        "leaderboard", "build", "--data-dir", str(data_dir),
        "--out", str(tmp_path), "--web-dist", str(web_dist),
    ])
    assert rc == 1
    assert "error:" in capsys.readouterr().err.lower()
    assert replay_path.read_bytes() == original_bytes


def test_resume_suite_mismatch_allows_compatible_official_bump_and_rejects_hash_change(
    tmp_path: Path,
) -> None:
    from puregamebench import cli

    with BenchmarkDB(tmp_path / "benchmark_v2.db") as db:
        db.upsert_batch(
            "b-v2", suite_type="official", suite_id=V2_SUITE_VERSION,
            games=["blackbox"], models=[{"model": "m", "thinking": "max"}], status="halted",
        )
        db.upsert_run(
            "r-bb", batch_id="b-v2", game_id="blackbox", model="m", thinking="max",
            suite_type="official", suite_id=V2_SUITE_VERSION, suite_version=V2_SUITE_VERSION,
            rules_version=V2_RULES_VERSION, game_file_hash="hash-bb-555",
            suite_manifest_hash="manifest-v2", benchmark_version=2, seed=0,
            expected_count=3, total_count=3, passed_count=3, status="complete",
        )
        db.flush()
        batch_row = db.get_batch("b-v2") or {}
        assert cli._resume_suite_mismatch(
            db, "b-v2", batch_row,
            SimpleNamespace(
                suite_type="official", suite_id="v2.1",
                manifest_hash="manifest-v21", game_file_hashes={"blackbox": "hash-bb-555"},
            ),
        ) is None
        bad = cli._resume_suite_mismatch(
            db, "b-v2", batch_row,
            SimpleNamespace(
                suite_type="official", suite_id="v2.1",
                manifest_hash="manifest-v21", game_file_hashes={"blackbox": "DIFFERENT"},
            ),
        )
        assert bad is not None and "file hash changed" in bad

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


