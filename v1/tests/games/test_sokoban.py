"""Unit, contract, generator, and runner tests for puregamebench.games.sokoban."""
from __future__ import annotations

import copy
from pathlib import Path
import random
import time

from rich.console import Console

from puregamebench.core.config import ModelConfig
from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import ChatResponse, ToolCall
from puregamebench.core.protocol import LevelLimits, PuzzleSpec, StepBudget, TerminalReason, compute_puzzle_hash
from puregamebench.core.registry import GameRegistry
from puregamebench.core.runner import run_level
from puregamebench.games.sokoban import SokobanGame, SokobanPlugin
from puregamebench.games.sokoban.generator import build_verified_legacy_puzzles
from puregamebench.games.sokoban.render import format_sokoban_moves, sokoban_to_rich
from puregamebench.storage.db import BenchmarkDB
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _make_custom_puzzle(grid: list[str], *, tier: str = "easy", primary: int = 8) -> PuzzleSpec:
    plugin = SokobanPlugin()
    payload = {"grid": list(grid)}
    return PuzzleSpec(
        id=f"sokoban-{tier}-99",
        game_id="sokoban",
        tier=tier,  # type: ignore[arg-type]
        seed=1,
        payload=payload,
        witness={"tool_calls": [{"name": "move", "arguments": {"moves": "R"}}]},
        puzzle_hash=compute_puzzle_hash("sokoban", payload, plugin.meta.rules_version),
        difficulty_metrics={"primary": primary, "boxes": 1, "rows": len(grid), "cols": len(grid[0]), "moves": 1},
    )


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-sokoban",
            llm_base_url="http://localhost:9999",
            llm_auth_token="tok",
            llm_type="openai_completion",
            thinking="none",
        )
        self._responses = list(responses)
        self._idx = 0

    def chat(self, messages, tools, **kwargs) -> ChatResponse:
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


# ---------------------------------------------------------------------------
# 1. Shared Game Contract & Registry Discovery
# ---------------------------------------------------------------------------


def test_sokoban_contract_passes() -> None:
    assert_plugin_contract(SokobanPlugin(), timeout_per_puzzle=15.0)


# ---------------------------------------------------------------------------
# 2. Legacy SokobanGame Engine Rules Preserved
# ---------------------------------------------------------------------------


def test_legacy_sokoban_engine_rules_preserved() -> None:
    g = SokobanGame([
        "#######",
        "#_____#",
        "#_$$..#",
        "#___@_#",
        "#######",
    ])
    assert not g.is_deadlock()

    g2 = SokobanGame([
        "########",
        "#@__$_.#",
        "#___$_.#",
        "#______#",
        "########",
    ])
    assert not g2.is_deadlock()
    res = g2.move("RRRR")
    assert not res.deadlock
    assert res.boxes_pushed == 2
    res2 = g2.move("LLLDRRRR")
    assert not res2.deadlock
    assert g2.is_solved()

    # Corner deadlock
    g_corner = SokobanGame([
        "#####",
        "#$_.#",
        "#_@_#",
        "#####",
    ])
    assert g_corner.is_deadlock()

    # 2x2 freeze deadlock
    g_2x2 = SokobanGame([
        "######",
        "#_$$_#",
        "#____#",
        "#@.._#",
        "######",
    ])
    assert g_2x2.is_deadlock()

    # Blocked step counts as 1 step and halts remainder
    g_blk = SokobanGame(["#####", "#@$.#", "#####"])
    res_blk = g_blk.move("URR")
    assert res_blk.blocked_at == 1
    assert res_blk.steps_executed == 1

    # max_steps enforced strictly
    g_cap = SokobanGame(["#########", "#@____$.#", "#########"])
    res_cap = g_cap.move("RRRRRR", max_steps=3)
    assert res_cap.steps_executed == 3

    # Unwalled board safety
    g_unwalled = SokobanGame(["____", "_@$_", "___."])
    res_unw = g_unwalled.move("UUU")
    assert res_unw.blocked_at is not None
    assert isinstance(g_unwalled.is_deadlock(), bool)

    # Case-insensitive directions
    g_case = SokobanGame(["#####", "#@$.#", "#####"])
    res_case = g_case.move("r")
    assert res_case.steps_executed == 1
    assert g_case.is_solved()


# ---------------------------------------------------------------------------
# 3. StepBudget, Last-Step Solve Priority, Deadlock, and Restart
# ---------------------------------------------------------------------------


def test_step_budget_last_step_solve_wins_and_caps_batch() -> None:
    plugin = SokobanPlugin()
    puzzle = _make_custom_puzzle(["######", "#@_$.#", "######"])
    inst = plugin.create_instance(puzzle)

    outcome = inst.apply_tool_call(
        "move",
        {"moves": "RRRRR"},
        StepBudget(remaining_steps=2, remaining_calls=0, max_batch_size=20),
    )
    assert outcome.valid is True
    assert outcome.steps_delta == 2
    assert outcome.chance_reset is False
    assert outcome.terminal == TerminalReason.SOLVED
    assert len(outcome.frames) == 2

    snap = inst.snapshot()
    assert snap["meta"]["solved"] is True
    assert snap["meta"]["steps_in_chance"] == 2
    assert snap["meta"]["total_steps"] == 2
    assert snap["meta"]["pushes"] == 1


def test_step_budget_exhaustion_without_solve_triggers_chance_reset() -> None:
    plugin = SokobanPlugin()
    puzzle = _make_custom_puzzle(["########", "#@___$.#", "########"])
    inst = plugin.create_instance(puzzle)
    initial_ascii = inst.render_ascii()

    outcome = inst.apply_tool_call(
        "move",
        {"moves": "RRRRR"},
        StepBudget(remaining_steps=2, remaining_calls=5, max_batch_size=20),
    )
    assert outcome.valid is True
    assert outcome.steps_delta == 2
    assert outcome.chance_reset is True
    assert outcome.terminal is None
    assert inst.render_ascii() == initial_ascii
    assert inst.snapshot()["meta"]["chances_used"] == 2
    assert inst.snapshot()["meta"]["steps_in_chance"] == 0
    assert inst.snapshot()["meta"]["total_steps"] == 2


def test_deadlock_and_restart_trigger_chance_reset() -> None:
    plugin = SokobanPlugin()
    puzzle = _make_custom_puzzle([
        "######",
        "#____#",
        "#_$__#",
        "#_@_.#",
        "######",
    ])
    inst = plugin.create_instance(puzzle)
    initial_ascii = inst.render_ascii()
    budget = StepBudget(remaining_steps=160, remaining_calls=90, max_batch_size=20)

    # Pushing box up onto top wall (row 1 has no goal) creates provable deadlock
    dl_out = inst.apply_tool_call("move", {"moves": "U"}, budget)
    assert dl_out.valid is True
    assert dl_out.steps_delta == 1
    assert dl_out.chance_reset is True
    assert dl_out.terminal is None
    assert "deadlock" in dl_out.feedback.lower()
    assert inst.render_ascii() == initial_ascii
    assert len(dl_out.frames) == 2
    assert dl_out.frames[0]["meta"]["deadlock"] is True
    assert dl_out.frames[1]["anim_hint"] == {"type": "reset", "reason": "deadlock"}

    # Walk right then restart -> chance_reset=True and board restored
    mv_out = inst.apply_tool_call("move", {"moves": "R"}, budget)
    assert mv_out.valid is True
    assert mv_out.steps_delta == 1
    assert mv_out.chance_reset is False
    assert inst.render_ascii() != initial_ascii

    rst_out = inst.apply_tool_call("restart", {}, budget)
    assert rst_out.valid is True
    assert rst_out.steps_delta == 0
    assert rst_out.chance_reset is True
    assert rst_out.terminal is None
    assert inst.render_ascii() == initial_ascii
    assert inst.snapshot()["meta"]["chances_used"] == 3
    assert inst.snapshot()["meta"]["steps_in_chance"] == 0
    assert inst.snapshot()["meta"]["total_steps"] == 2


def test_invalid_moves_and_batch_size_preserve_state() -> None:
    plugin = SokobanPlugin()
    puzzle = _make_custom_puzzle(["######", "#@_$.#", "######"])
    inst = plugin.create_instance(puzzle)
    before = copy.deepcopy(inst.snapshot())
    budget = StepBudget(remaining_steps=160, remaining_calls=90, max_batch_size=20)

    bad_calls = [
        ("fly", {"moves": "R"}),
        ("move", {}),
        ("move", {"moves": 123}),
        ("move", {"moves": ""}),
        ("move", {"moves": "RRX"}),
        ("move", {"moves": "R" * 21}),
    ]
    for name, args in bad_calls:
        out = inst.apply_tool_call(name, args, budget)
        assert out.valid is False, f"Expected invalid for {name}({args})"
        assert out.steps_delta == 0
        assert out.terminal is None
        assert inst.snapshot() == before


def test_runner_3_chances_exhaustion_and_recovery(tmp_path: Path) -> None:
    plugin = SokobanPlugin()
    puzzle = _make_custom_puzzle(["######", "#@_$.#", "######"])
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=20,
        max_steps=10,
        max_batch_size=20,
        max_chances=3,
    )
    data_dir = tmp_path / "data"
    db = BenchmarkDB(data_dir / "benchmark.db")
    bus = EventBus()

    with db, bus:
        db.upsert_batch("b1", suite_type="custom", suite_id="c1", games=["sokoban"], models=["m"])
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="sokoban",
            model="mock-sokoban",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="c1",
            expected_count=2,
        )

        # Case 1: 3 restarts -> out_of_chances
        c_fail = _ScriptedClient([
            ChatResponse([ToolCall("t1", "restart", {})], "tool_use", 10, 5),
            ChatResponse([ToolCall("t2", "restart", {})], "tool_use", 10, 5),
            ChatResponse([ToolCall("t3", "restart", {})], "tool_use", 10, 5),
        ])
        res_fail = run_level(
            plugin,
            puzzle,
            c_fail,  # type: ignore[arg-type]
            limits,
            bus,
            0,
            "r1",
            data_dir / "logs",
            data_dir / "replays",
            db,
        )
        assert res_fail.terminal == TerminalReason.OUT_OF_CHANCES
        assert res_fail.passed is False
        assert res_fail.chances_used == 3

        # Case 2: waste 1 step + restart on chance 1, then solve in 2 steps on chance 2
        c_win = _ScriptedClient([
            ChatResponse([ToolCall("w1", "move", {"moves": "R"})], "tool_use", 10, 5),
            ChatResponse([ToolCall("w2", "restart", {})], "tool_use", 10, 5),
            ChatResponse([ToolCall("w3", "move", {"moves": "RR"})], "tool_use", 10, 5),
        ])
        res_win = run_level(
            plugin,
            puzzle,
            c_win,  # type: ignore[arg-type]
            limits,
            bus,
            0,
            "r1",
            data_dir / "logs",
            data_dir / "replays",
            db,
        )
        assert res_win.terminal == TerminalReason.SOLVED
        assert res_win.passed is True
        assert res_win.chances_used == 2
        assert res_win.steps == 3


# ---------------------------------------------------------------------------
# 4. Non-Overlapping Push Bands, Verifier, Render, Legacy Anchors & ProcessPool
# ---------------------------------------------------------------------------


def test_non_overlapping_push_bands_and_witness_within_step_limits() -> None:
    plugin = SokobanPlugin()
    bands = {"easy": (8, 19), "medium": (20, 34), "hard": (35, 60)}

    for tier, (lo, hi) in bands.items():
        for idx in range(1, 4):
            p = plugin.generate_puzzle(tier, random.Random(500 + idx), idx)  # type: ignore[arg-type]
            primary = p.difficulty_metrics["primary"]
            assert isinstance(primary, int) and lo <= primary <= hi, (
                f"{tier} puzzle {p.id} had primary={primary}, expected {lo}..{hi}"
            )
            assert p.difficulty_metrics["moves"] <= plugin.meta.default_limits[tier].max_steps  # type: ignore[index]
            vr = plugin.verify_puzzle(p)
            assert vr.ok, vr.errors
            assert verify_witness_budget(plugin, p) == []


def test_verify_puzzle_rejects_bad_hash_wrong_tier_band_or_broken_witness() -> None:
    plugin = SokobanPlugin()
    valid = plugin.generate_puzzle("easy", random.Random(7), 1)
    assert plugin.verify_puzzle(valid).ok is True

    bad_hash = PuzzleSpec(**{**valid.__dict__, "puzzle_hash": "0" * 64})
    assert plugin.verify_puzzle(bad_hash).ok is False

    bad_band = PuzzleSpec(
        **{
            **valid.__dict__,
            "difficulty_metrics": {**valid.difficulty_metrics, "primary": 25},
        }
    )
    assert plugin.verify_puzzle(bad_band).ok is False

    bad_witness = PuzzleSpec(
        **{
            **valid.__dict__,
            "witness": {"tool_calls": [{"name": "move", "arguments": {"moves": "U"}}]},
        }
    )
    assert plugin.verify_puzzle(bad_witness).ok is False


def test_snapshot_schema_and_rich_render() -> None:
    plugin = SokobanPlugin()
    puzzle = _make_custom_puzzle(["######", "#@_$.#", "######"])
    inst = plugin.create_instance(puzzle)

    snap = inst.snapshot()
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "sokoban"
    assert set(snap["state"].keys()) == {"rows", "cols", "walls", "targets", "boxes", "player", "grid"}
    assert set(snap["meta"].keys()) == {
        "steps_in_chance",
        "total_steps",
        "chances_used",
        "max_chances",
        "pushes",
        "solved",
        "deadlock",
    }
    assert snap["anim_hint"] == {"type": "idle"}

    out = inst.apply_tool_call(
        "move",
        {"moves": "RR"},
        StepBudget(remaining_steps=10, remaining_calls=10, max_batch_size=20),
    )
    assert len(out.frames) == 2
    assert out.frames[0]["anim_hint"]["type"] == "step"
    assert out.frames[0]["anim_hint"]["pushed"] is False
    assert out.frames[1]["anim_hint"]["pushed"] is True
    assert out.frames[1]["anim_hint"]["box_from"] == [1, 3]
    assert out.frames[1]["anim_hint"]["box_to"] == [1, 4]

    rich_txt = sokoban_to_rich(inst.render_ascii())
    console = Console(force_terminal=True, width=80, record=True)
    with console.capture() as cap:
        console.print(rich_txt, end="")
    assert cap.get().strip()
    assert format_sokoban_moves("RRUL") == "R×2 U L"


def test_legacy_puzzles_verified_helper() -> None:
    plugin = SokobanPlugin()
    legacy = build_verified_legacy_puzzles(rules_version=plugin.meta.rules_version)
    assert len(legacy) == 12
    med = [p for p in legacy if p.tier == "medium"]
    hard = [p for p in legacy if p.tier == "hard"]
    assert len(med) == 9
    assert len(hard) == 3
    for p in legacy:
        assert p.legacy_id is not None and p.legacy_id.startswith("v2-")
        vr = plugin.verify_puzzle(p)
        assert vr.ok, vr.errors
        assert verify_witness_budget(plugin, p) == []


def test_generate_suite_process_pool_builtin_sokoban(tmp_path: Path) -> None:
    registry = GameRegistry().discover_builtins()
    assert "sokoban" in registry
    custom_dir = tmp_path / "custom"
    generate_suite(
        registry,
        custom_dir,
        suite_type="custom",
        games=["sokoban"],
        per_tier=1,
        seed=42,
        max_workers=2,
    )
    from puregamebench.core.paths import RuntimePaths

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["sokoban"], verify_hash=True)
    assert len(loaded.puzzles_by_game["sokoban"]) == 3
    assert verify_suite(registry, loaded, require_official_counts=False) == []


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = SokobanPlugin()
    try:
        plugin.generate_puzzle(
            "hard",
            random.Random(1),
            1,
            deadline_mono=time.monotonic() - 0.01,
        )
    except TimeoutError:
        return
    raise AssertionError("Expected TimeoutError when deadline_mono is already expired.")
