"""Unit, contract, generator, render, and runner tests for puregamebench.games.cube."""
from __future__ import annotations

import copy
from pathlib import Path
import random
import subprocess
import sys
import time

from rich.console import Console

from puregamebench import cli
from puregamebench.core.config import ModelConfig
from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import ChatResponse, ToolCall
from puregamebench.core.paths import RuntimePaths
from puregamebench.core.protocol import (
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.core.runner import run_level
from puregamebench.games.cube import CubeGame, CubePlugin
from puregamebench.games.cube.engine import FACES, has_redundant_moves, invert_moves
from puregamebench.games.cube.generator import (
    exact_distance_2x2,
    is_canonical_scramble,
    min_distance_gt_3_3x3,
)
from puregamebench.games.cube.render import cube_to_rich, format_cube_moves
from puregamebench.storage.db import BenchmarkDB
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _make_custom_cube_puzzle(
    size: int,
    scramble: str,
    *,
    tier: str = "easy",
) -> PuzzleSpec:
    plugin = CubePlugin()
    game = CubeGame(size=size)
    game.apply_scramble(scramble)
    tokens = scramble.split()
    inv = invert_moves(tokens)
    depth = len(tokens)
    payload = {"size": size, "state": game.state_string()}
    metrics = {
        "primary": 100 * (size - 2) + depth,
        "size": size,
        "depth": depth,
    }
    if size == 2:
        metrics["exact_distance"] = exact_distance_2x2(game.state_string())
    return PuzzleSpec(
        id=f"cube-{tier}-99",
        game_id="cube",
        tier=tier,  # type: ignore[arg-type]
        seed=1,
        payload=payload,
        witness={
            "tool_calls": [{"name": "apply_moves", "arguments": {"moves": " ".join(inv)}}],
            "moves": " ".join(inv),
            "scramble": scramble,
        },
        puzzle_hash=compute_puzzle_hash("cube", payload, plugin.meta.rules_version),
        difficulty_metrics=metrics,
    )


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-cube",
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
# 1. Shared Game Contract & Stdlib-Only Engine Boundary
# ---------------------------------------------------------------------------


def test_cube_contract_passes() -> None:
    assert_plugin_contract(CubePlugin(), timeout_per_puzzle=15.0)


def test_cube_engine_uses_stdlib_only() -> None:
    import ast

    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "cube"
        / "engine.py"
    )
    tree = ast.parse(engine_path.read_text(encoding="utf-8"), filename=str(engine_path))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    non_stdlib = imported_roots - set(sys.stdlib_module_names) - {"__future__"}
    assert not non_stdlib, f"Non-stdlib imports in engine.py: {sorted(non_stdlib)}"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, sys; "
                f"spec = importlib.util.spec_from_file_location('cube_engine_iso', {str(engine_path)!r}); "
                "mod = importlib.util.module_from_spec(spec); "
                "sys.modules['cube_engine_iso'] = mod; "
                "spec.loader.exec_module(mod); "
                "bad = [m for m in sys.modules if m.startswith(('rich','sqlite3','openai','anthropic','yaml','numpy','puregamebench'))]; "
                "assert not bad, bad"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. Legacy CubeGame Regression Tests (from tests/test_games.py)
# ---------------------------------------------------------------------------


def test_mid_batch_solve_stops_immediately() -> None:
    game = CubeGame(2)
    game.apply_scramble("R")
    res = game.apply_moves("R' R U")
    assert res.error is None
    assert res.moves_executed == 1
    assert game.is_solved()


def test_invalid_move_applies_zero_moves() -> None:
    game = CubeGame(2)
    game.apply_scramble("R U")
    before = game.render()
    res = game.apply_moves("U' INVALID R")
    assert res.error is not None
    assert res.moves_executed == 0
    assert game.render() == before


def test_3x3_disallows_middle_and_whole_cube_by_default() -> None:
    game = CubeGame(3)
    for bad in ("M", "E", "S", "x", "y", "z"):
        res = game.apply_moves(bad)
        assert res.error is not None, f"{bad} should be rejected by default"
        assert res.moves_executed == 0


def test_apply_scramble_rejects_invalid_token() -> None:
    game = CubeGame(2)
    try:
        game.apply_scramble("R BAD")
    except ValueError:
        return
    raise AssertionError("Expected ValueError for invalid scramble token")


def test_cube_total_move_cap_enforced_within_batch(tmp_path: Path) -> None:
    # Port of the 32-line snapshot test in tests/test_games.py:
    # Start from a non-solved 2x2 state (R F) and oscillate U U' so it never solves.
    # 2x2 easy has max_steps=100. Send 5 batches of 18 moves (90), then 20 moves.
    # Only 10 moves of the final batch execute, ending at exactly 100 moves.
    plugin = CubePlugin()
    puzzle = _make_custom_cube_puzzle(2, "R F", tier="easy")
    limits = plugin.meta.default_limits["easy"]
    assert limits.max_steps == 100

    seq_18 = " ".join(["U", "U'"] * 9)
    seq_20 = " ".join(["U", "U'"] * 10)
    client = _ScriptedClient(
        [
            ChatResponse(
                tool_calls=[ToolCall(id=f"c{i}", name="apply_moves", input={"moves": seq_18})],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            )
            for i in range(5)
        ]
        + [
            ChatResponse(
                tool_calls=[ToolCall(id="c5", name="apply_moves", input={"moves": seq_20})],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            )
        ]
    )

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch("b1", suite_type="custom", suite_id="c1", games=["cube"], models=["mock-cube"])
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="cube",
            model="mock-cube",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="c1",
            expected_count=1,
        )
        res = run_level(
            plugin,
            puzzle,
            client,  # type: ignore[arg-type]
            limits,
            bus,
            0,
            "r1",
            data_dir / "logs",
            data_dir / "replays",
            db,
        )
    assert res.steps == 100
    assert res.terminal == TerminalReason.OUT_OF_STEPS
    assert res.passed is False


def test_cube_runner_enforces_10_minute_timeout(tmp_path: Path, monkeypatch) -> None:
    plugin = CubePlugin()
    puzzle = _make_custom_cube_puzzle(2, "R U F", tier="easy")
    limits = plugin.meta.default_limits["easy"]
    assert limits.max_duration_sec == 600

    client = _ScriptedClient(
        [
            ChatResponse(
                tool_calls=[ToolCall(id="1", name="apply_moves", input={"moves": "R"})],
                stop_reason="tool_use",
                input_tokens=10,
                output_tokens=5,
            )
        ]
    )
    ticks = iter([1000.0, 1000.5, 1001.0, 1002.0, 1605.0, 1606.0])
    monkeypatch.setattr("puregamebench.core.runner.time.monotonic", lambda: next(ticks, 1606.0))

    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch("b1", suite_type="custom", suite_id="c1", games=["cube"], models=["mock-cube"])
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="cube",
            model="mock-cube",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="c1",
            expected_count=1,
        )
        res = run_level(
            plugin,
            puzzle,
            client,  # type: ignore[arg-type]
            limits,
            bus,
            0,
            "r1",
            data_dir / "logs",
            data_dir / "replays",
            db,
        )
    assert res.terminal == TerminalReason.OUT_OF_TIME
    assert res.passed is False


# ---------------------------------------------------------------------------
# 3. StepBudget, Last-Step Solve Priority, Tools Deep-Copy & Validation
# ---------------------------------------------------------------------------


def test_step_budget_last_step_solve_wins_and_skips_suffix() -> None:
    plugin = CubePlugin()
    puzzle = _make_custom_cube_puzzle(2, "R", tier="easy")
    inst = plugin.create_instance(puzzle)

    # Mutating returned tools schema must not affect subsequent calls
    t1 = inst.tools()
    t1[0]["name"] = "mutated"
    t1[0]["parameters"]["properties"]["moves"]["type"] = "integer"
    assert inst.tools()[0]["name"] == "apply_moves"
    assert inst.tools()[0]["parameters"]["properties"]["moves"]["type"] == "string"

    outcome = inst.apply_tool_call(
        "apply_moves",
        {"moves": "R' R U"},
        StepBudget(remaining_steps=1, remaining_calls=5, max_batch_size=20),
    )
    assert outcome.valid is True
    assert outcome.steps_delta == 1
    assert outcome.chance_reset is False
    assert outcome.terminal == TerminalReason.SOLVED
    assert len(outcome.frames) == 1
    assert outcome.frames[0]["anim_hint"]["type"] == "rotate_face"
    assert outcome.frames[0]["anim_hint"]["move"] == "R'"
    assert outcome.frames[0]["meta"]["solved"] is True
    assert inst.snapshot()["meta"]["solved"] is True


def test_invalid_tool_calls_preserve_state() -> None:
    plugin = CubePlugin()
    puzzle = _make_custom_cube_puzzle(3, "R U F'", tier="medium")
    inst = plugin.create_instance(puzzle)
    before = copy.deepcopy(inst.snapshot())
    before_ascii = inst.render_ascii()
    budget = StepBudget(remaining_steps=200, remaining_calls=60, max_batch_size=20)

    bad_calls = [
        ("unknown", {"moves": "R"}),
        ("apply_moves", {}),
        ("apply_moves", {"moves": 123}),
        ("apply_moves", {"moves": ""}),
        ("apply_moves", {"moves": "   "}),
        ("apply_moves", {"moves": "U' INVALID R"}),
        ("apply_moves", {"moves": "M"}),
        ("apply_moves", {"moves": "x"}),
        ("apply_moves", {"moves": " ".join(["R"] * 21)}),
    ]
    for name, args in bad_calls:
        out = inst.apply_tool_call(name, args, budget)
        assert out.valid is False, f"Expected invalid for {name}({args})"
        assert out.steps_delta == 0
        assert out.terminal is None
        assert out.frames == []
        assert inst.snapshot() == before
        assert inst.render_ascii() == before_ascii

    zero_budget = StepBudget(remaining_steps=0, remaining_calls=5, max_batch_size=20)
    out_zero = inst.apply_tool_call("apply_moves", {"moves": "R"}, zero_budget)
    assert out_zero.valid is False
    assert out_zero.steps_delta == 0
    assert inst.snapshot() == before


# ---------------------------------------------------------------------------
# 4. Scramble Generator, Exact 2x2 BFS, Non-Collapse & filter_puzzles
# ---------------------------------------------------------------------------


def test_generator_tiers_exact_2x2_bfs_and_non_collapse() -> None:
    plugin = CubePlugin()
    primaries: dict[str, list[int]] = {"easy": [], "medium": [], "hard": []}
    expected_sizes = {"easy": 2, "medium": 3, "hard": 3}
    expected_depths = {"easy": (3, 6), "medium": (4, 7), "hard": (8, 14)}

    for tier in ("easy", "medium", "hard"):
        lo, hi = expected_depths[tier]
        size = expected_sizes[tier]
        for idx in range(1, 10):
            p = plugin.generate_puzzle(tier, random.Random(2000 + idx), idx)  # type: ignore[arg-type]
            assert p.payload["size"] == size
            depth = p.difficulty_metrics["depth"]
            primary = p.difficulty_metrics["primary"]
            assert lo <= depth <= hi
            assert primary == 100 * (size - 2) + depth
            primaries[tier].append(primary)

            g = CubeGame(size=size)
            g.load_state(p.payload["state"])
            assert not g.is_solved(), f"{p.id} collapsed to solved state"

            scramble_tokens = p.witness["scramble"].split()
            witness_tokens = p.witness["moves"].split()
            assert len(scramble_tokens) == depth
            assert len(witness_tokens) == depth
            assert is_canonical_scramble(scramble_tokens, size)
            assert not has_redundant_moves(witness_tokens)

            if size == 2:
                exact_d = exact_distance_2x2(p.payload["state"])
                assert exact_d == depth and 3 <= exact_d <= 6
                assert p.difficulty_metrics["exact_distance"] == exact_d
            else:
                assert min_distance_gt_3_3x3(p.payload["state"])

            assert plugin.verify_puzzle(p).ok
            assert verify_witness_budget(plugin, p) == []

    assert max(primaries["easy"]) < min(primaries["medium"]) < min(primaries["hard"])


def test_filter_puzzles_size_2_and_3_subset_only() -> None:
    plugin = CubePlugin()
    puzzles: list[PuzzleSpec] = []
    for tier in ("easy", "medium", "hard"):
        for idx in range(1, 6):
            puzzles.append(plugin.generate_puzzle(tier, random.Random(900 + idx), idx))  # type: ignore[arg-type]

    assert len(puzzles) == 15
    only_2 = plugin.filter_puzzles(puzzles, {"size": "2"})
    assert len(only_2) == 5
    assert all(p.tier == "easy" and p.payload["size"] == 2 for p in only_2)

    only_3 = plugin.filter_puzzles(puzzles, {"size": "3"})
    assert len(only_3) == 10
    assert all(p.tier in ("medium", "hard") and p.payload["size"] == 3 for p in only_3)

    # Also verify legacy mode=2/3 compatibility and CLI integration
    mode_3 = cli._filter_game_puzzles(plugin, puzzles, None, None, {"mode": "3"})
    assert [p.id for p in mode_3] == [p.id for p in only_3]
    assert plugin.filter_puzzles(puzzles, {"size": "4"}) == []


def test_verify_puzzle_rejects_bad_inputs() -> None:
    plugin = CubePlugin()
    valid_easy = plugin.generate_puzzle("easy", random.Random(42), 1)
    assert plugin.verify_puzzle(valid_easy).ok is True

    bad_hash = PuzzleSpec(**{**valid_easy.__dict__, "puzzle_hash": "0" * 64})
    assert plugin.verify_puzzle(bad_hash).ok is False

    bad_metric = PuzzleSpec(
        **{
            **valid_easy.__dict__,
            "difficulty_metrics": {**valid_easy.difficulty_metrics, "primary": 105},
        }
    )
    assert plugin.verify_puzzle(bad_metric).ok is False

    bad_witness = PuzzleSpec(
        **{
            **valid_easy.__dict__,
            "witness": {"tool_calls": [{"name": "apply_moves", "arguments": {"moves": "U"}}]},
        }
    )
    assert plugin.verify_puzzle(bad_witness).ok is False

    # Redundant same-axis scramble rejected for 3x3
    g3 = CubeGame(3)
    g3.apply_scramble("U D U' R")
    payload3 = {"size": 3, "state": g3.state_string()}
    redundant_p = PuzzleSpec(
        id="cube-medium-99",
        game_id="cube",
        tier="medium",
        seed=1,
        payload=payload3,
        witness={"tool_calls": [{"name": "apply_moves", "arguments": {"moves": "R' U D' U'"}}]},
        puzzle_hash=compute_puzzle_hash("cube", payload3, plugin.meta.rules_version),
        difficulty_metrics={"primary": 104, "size": 3, "depth": 4},
    )
    assert plugin.verify_puzzle(redundant_p).ok is False


# ---------------------------------------------------------------------------
# 5. Render, Snapshot Sub-Frames, ProcessPool & Deadline
# ---------------------------------------------------------------------------


def test_snapshot_subframes_and_rich_render() -> None:
    plugin = CubePlugin()
    puzzle = _make_custom_cube_puzzle(2, "R U", tier="easy")
    inst = plugin.create_instance(puzzle)

    idle = inst.snapshot()
    assert idle["schema_version"] == 1
    assert idle["game_id"] == "cube"
    assert idle["state"]["size"] == 2
    assert set(idle["state"]["faces"].keys()) == set(FACES)
    assert len(idle["state"]["state_str"]) == 24
    assert idle["meta"] == {"moves_used": 0, "max_moves": 100, "solved": False}
    assert idle["anim_hint"] == {"type": "idle"}

    out = inst.apply_tool_call(
        "apply_moves",
        {"moves": "U' R'"},
        StepBudget(remaining_steps=100, remaining_calls=40, max_batch_size=20),
    )
    assert out.terminal == TerminalReason.SOLVED
    assert len(out.frames) == 2
    assert out.frames[0]["anim_hint"]["type"] == "rotate_face"
    assert out.frames[0]["anim_hint"]["move"] == "U'"
    assert out.frames[0]["anim_hint"]["face"] == "U"
    assert out.frames[0]["anim_hint"]["axis"] == "y"
    assert out.frames[0]["anim_hint"]["quarters"] == 1
    assert out.frames[0]["meta"]["solved"] is False

    assert out.frames[1]["anim_hint"]["type"] == "rotate_face"
    assert out.frames[1]["anim_hint"]["move"] == "R'"
    assert out.frames[1]["anim_hint"]["face"] == "R"
    assert out.frames[1]["anim_hint"]["axis"] == "x"
    assert out.frames[1]["anim_hint"]["quarters"] == 1
    assert out.frames[1]["meta"]["solved"] is True

    txt_malformed = cube_to_rich(
        "MALFORMED\nU UU / UU\nR RR / RR\nF FF / FF\nD DD / DD\nL LL / LL\nB BB / BB"
    )
    assert len(txt_malformed.plain) > 0

    console = Console(force_terminal=True, width=80, record=True)
    with console.capture() as cap:
        console.print(inst.render_rich(), end="")
    assert cap.get().strip()
    assert format_cube_moves("  R   U   R'  U2 ") == "R U R' U2"


def test_generate_suite_process_pool_builtin_cube(tmp_path: Path) -> None:
    registry = GameRegistry().discover_builtins()
    assert "cube" in registry
    custom_dir = tmp_path / "custom"
    generate_suite(
        registry,
        custom_dir,
        suite_type="custom",
        games=["cube"],
        per_tier=1,
        seed=42,
        max_workers=2,
    )
    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["cube"], verify_hash=True)
    assert len(loaded.puzzles_by_game["cube"]) == 3
    assert verify_suite(registry, loaded, require_official_counts=False) == []


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = CubePlugin()
    try:
        plugin.generate_puzzle(
            "easy",
            random.Random(1),
            1,
            deadline_mono=time.monotonic() - 0.01,
        )
    except TimeoutError:
        return
    raise AssertionError("Expected TimeoutError when deadline_mono is already expired.")
