"""Unit, contract, generator, translation, snapshot, and runner tests for bridge_lab."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import pytest
from rich.console import Console

from puregamebench.core.config import ModelConfig
from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import ChatResponse, ToolCall
from puregamebench.core.paths import RuntimePaths
from puregamebench.core.protocol import (
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.core.runner import run_level
from puregamebench.games.bridge_lab import BridgeLabPlugin
from puregamebench.games.bridge_lab.engine import AnalysisResult, analyze_bridge
from puregamebench.storage.db import BenchmarkDB
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-bridge",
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


def test_bridge_lab_contract_passes() -> None:
    assert_plugin_contract(BridgeLabPlugin(), timeout_per_puzzle=15.0)


def test_bridge_lab_engine_uses_stdlib_and_numpy_only() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "bridge_lab"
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
    non_allowed = imported_roots - set(sys.stdlib_module_names) - {"__future__", "numpy"}
    assert not non_allowed, f"Disallowed imports in engine.py: {sorted(non_allowed)}"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, sys; "
                f"spec = importlib.util.spec_from_file_location('bl_engine_iso', {str(engine_path)!r}); "
                "mod = importlib.util.module_from_spec(spec); "
                "sys.modules['bl_engine_iso'] = mod; "
                "spec.loader.exec_module(mod); "
                "bad = [m for m in sys.modules if m.startswith(('rich','sqlite3','openai','anthropic','yaml','puregamebench'))]; "
                "assert not bad, bad"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_format_feedback_en_translates_chinese_diagnostics() -> None:
    plugin = BridgeLabPlugin()

    invalid_res = AnalysisResult(
        passed=False,
        valid=False,
        first_failure=None,
        cost=0.0,
        issues=[
            "两个节点不能重合。",
            "节点进入禁建区：低顶棚。",
            "杆件在没有公共节点的位置相交。",
            "left: 液压杆须连接一个存在的桥体节点，不能连接铰点或地基。",
            "缺杆 m1: 约束后刚度矩阵奇异或接近机构，无法可靠验算。",
        ],
    )
    en_invalid = plugin.format_feedback_en(invalid_res)
    assert not _CJK_RE.search(en_invalid), f"Chinese remained in feedback: {en_invalid!r}"
    assert "coincide" in en_invalid.lower()
    assert "no-build zone" in en_invalid.lower()
    assert "cross" in en_invalid.lower()
    assert "hydraulic" in en_invalid.lower()
    assert "singular" in en_invalid.lower()

    fail_res = AnalysisResult(
        passed=False,
        valid=True,
        first_failure={
            "frame": 42,
            "front_m": 6.4,
            "stage": "载车抬升",
            "case_id": "short",
            "case_label": "短轴重车",
            "limit": {
                "kind": "buckling",
                "id": "m2",
                "value": 65000.0,
                "capacity": 60314.0,
                "ratio": 1.0777,
            },
        },
        cost=1234.5,
        issues=[],
    )
    en_fail = plugin.format_feedback_en(fail_res)
    assert not _CJK_RE.search(en_fail), f"Chinese remained in failure feedback: {en_fail!r}"
    assert "buckling" in en_fail.lower()
    assert "m2" in en_fail

    ok_res = AnalysisResult(passed=True, valid=True, first_failure=None, cost=987.65, issues=[])
    en_ok = plugin.format_feedback_en(ok_res)
    assert not _CJK_RE.search(en_ok)
    assert "987.65" in en_ok


def test_two_submit_chances_failed_final_attempt_and_revision_solve(tmp_path: Path) -> None:
    plugin = BridgeLabPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(2026), 1)
    limits = plugin.meta.default_limits["easy"]
    assert limits.max_steps == 2
    assert limits.max_tool_calls == 2
    assert limits.max_duration_sec == 600

    # 1. Direct instance check: 2 failed attempts -> FAILED_FINAL_ATTEMPT
    inst = plugin.create_instance(puzzle)
    # Mutating tools() must not affect instance
    t = inst.tools()
    t[0]["name"] = "tampered"
    assert inst.tools()[0]["name"] == "submit"

    bad_design = {"nodes": [], "members": []}
    out1 = inst.apply_tool_call(
        "submit",
        {"design": bad_design, "explanation": "bad first try"},
        StepBudget(remaining_steps=2, remaining_calls=1, max_batch_size=1),
    )
    assert out1.steps_delta == 1
    assert out1.terminal is None
    assert not _CJK_RE.search(out1.feedback)

    out2 = inst.apply_tool_call(
        "submit",
        {"design": bad_design, "explanation": "bad second try"},
        StepBudget(remaining_steps=1, remaining_calls=0, max_batch_size=1),
    )
    assert out2.steps_delta == 1
    assert out2.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
    assert not _CJK_RE.search(out2.feedback)

    # 2. Runner check: attempt 1 fails, attempt 2 submits witness -> SOLVED + extra_metrics["cost"]
    witness_args = puzzle.witness["tool_calls"][0]["arguments"]
    client = _ScriptedClient(
        [
            ChatResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="submit",
                        input={"design": bad_design, "explanation": "first draft"},
                    )
                ],
                stop_reason="tool_use",
                input_tokens=20,
                output_tokens=10,
            ),
            ChatResponse(
                tool_calls=[ToolCall(id="c2", name="submit", input=witness_args)],
                stop_reason="tool_use",
                input_tokens=30,
                output_tokens=15,
            ),
        ]
    )
    data_dir = tmp_path / "data"
    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch("b1", suite_type="custom", suite_id="c1", games=["bridge_lab"], models=["mock-bridge"])
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="bridge_lab",
            model="mock-bridge",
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
    assert res.terminal == TerminalReason.SOLVED
    assert res.passed is True
    assert res.steps == 2
    assert res.tool_calls == 2
    assert res.extra_metrics["cost"] == pytest.approx(puzzle.difficulty_metrics["reference_cost"])


def test_generated_puzzles_all_tiers_pass_unmodified_analyze_and_monotonicity() -> None:
    plugin = BridgeLabPlugin()
    primaries: dict[str, list[float]] = {"easy": [], "medium": [], "hard": []}
    kinds_seen: dict[str, set[str]] = {"easy": set(), "medium": set(), "hard": set()}
    seen_hashes: set[str] = set()

    for tier in ("easy", "medium", "hard"):
        for idx in range(1, 10):
            p = plugin.generate_puzzle(tier, random.Random(7000 + idx), idx)  # type: ignore[arg-type]
            seen_hashes.add(p.puzzle_hash)
            problem = p.payload["problem"]
            assert not _CJK_RE.search(problem.get("title", "")), p.id
            witness_design = p.witness["tool_calls"][0]["arguments"]["design"]
            res = analyze_bridge(problem, witness_design)
            assert res.valid and res.passed, f"{p.id} witness failed analyze_bridge: {res.issues} {res.first_failure}"
            assert p.difficulty_metrics["reference_cost"] == pytest.approx(res.cost)
            primaries[tier].append(float(p.difficulty_metrics["primary"]))
            kinds_seen[tier].add(str(p.difficulty_metrics.get("kind")))
            assert plugin.verify_puzzle(p).ok
            assert verify_witness_budget(plugin, p) == []

    assert len(seen_hashes) == 27
    assert max(primaries["easy"]) < min(primaries["medium"]) < min(primaries["hard"])
    assert len(kinds_seen["easy"]) >= 2
    assert len(kinds_seen["medium"]) >= 2
    assert len(kinds_seen["hard"]) >= 2


def test_snapshot_schema_and_subframes() -> None:
    plugin = BridgeLabPlugin()
    puzzle = plugin.generate_puzzle("medium", random.Random(302), 2)
    inst = plugin.create_instance(puzzle)

    idle = inst.snapshot()
    assert idle["schema_version"] == 1
    assert idle["game_id"] == "bridge_lab"
    st = idle["state"]
    expected_keys = {
        "nodes",
        "fixed_members",
        "submitted_members",
        "supports",
        "anchors",
        "keepout_rects",
        "water_y",
        "deck_y",
        "span_m",
        "vehicle_positions",
        "leaf_angles",
        "passed",
        "cost",
        "first_failure",
    }
    assert expected_keys <= set(st.keys())
    assert st["passed"] is False
    assert st["submitted_members"] == []

    witness_args = puzzle.witness["tool_calls"][0]["arguments"]
    out = inst.apply_tool_call(
        "submit",
        witness_args,
        StepBudget(remaining_steps=2, remaining_calls=1, max_batch_size=1),
    )
    assert out.terminal == TerminalReason.SOLVED
    assert len(out.frames) >= 2
    last_frame = out.frames[-1]
    assert expected_keys <= set(last_frame["state"].keys())
    assert last_frame["state"]["passed"] is True
    assert last_frame["state"]["cost"] > 0
    assert any(m["stress_ratio"] > 0 for m in last_frame["state"]["submitted_members"])

    console = Console(force_terminal=True, width=90, record=True)
    with console.capture() as cap:
        console.print(inst.render_rich(), end="")
    assert cap.get().strip()

    # Also test twin-leaf assembly snapshot, rotated leaf_angles, hydraulic flag, and malformed assembly safety
    hard_asm = plugin.generate_puzzle("hard", random.Random(502), 2)
    asm_inst = plugin.create_instance(hard_asm)
    bad_asm = asm_inst.apply_tool_call(
        "submit",
        {"design": {"nodes": [], "members": [], "assembly": {"left": "bad", "right": {}, "stages": []}}},
        StepBudget(remaining_steps=2, remaining_calls=1, max_batch_size=1),
    )
    assert bad_asm.valid is False
    assert asm_inst.render_ascii()
    asm_out = asm_inst.apply_tool_call(
        "submit",
        hard_asm.witness["tool_calls"][0]["arguments"],
        StepBudget(remaining_steps=1, remaining_calls=0, max_batch_size=1),
    )
    assert asm_out.terminal == TerminalReason.SOLVED
    assert any(
        fr["state"]["leaf_angles"].get("left", 0.0) > 10.0
        for fr in asm_out.frames
    )
    assert any(m.get("is_hydraulic") for m in asm_out.frames[-1]["state"]["submitted_members"])


def test_verify_puzzle_rejects_bad_inputs() -> None:
    plugin = BridgeLabPlugin()
    valid = plugin.generate_puzzle("easy", random.Random(11), 1)
    assert plugin.verify_puzzle(valid).ok is True

    bad_hash = PuzzleSpec(**{**valid.__dict__, "puzzle_hash": "0" * 64})
    assert plugin.verify_puzzle(bad_hash).ok is False

    bad_band = PuzzleSpec(
        **{
            **valid.__dict__,
            "difficulty_metrics": {**valid.difficulty_metrics, "primary": 1500.0},
        }
    )
    assert plugin.verify_puzzle(bad_band).ok is False

    bad_witness = PuzzleSpec(
        **{
            **valid.__dict__,
            "witness": {
                "tool_calls": [
                    {"name": "submit", "arguments": {"design": {"nodes": [], "members": []}}}
                ]
            },
        }
    )
    assert plugin.verify_puzzle(bad_witness).ok is False


def test_generate_suite_process_pool_builtin_bridge_lab(tmp_path: Path) -> None:
    registry = GameRegistry().discover_builtins()
    assert "bridge_lab" in registry
    custom_dir = tmp_path / "custom"
    generate_suite(
        registry,
        custom_dir,
        suite_type="custom",
        games=["bridge_lab"],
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
    loaded = load_suite("custom", paths, games=["bridge_lab"], verify_hash=True)
    assert len(loaded.puzzles_by_game["bridge_lab"]) == 3
    assert verify_suite(registry, loaded, require_official_counts=False) == []


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = BridgeLabPlugin()
    with pytest.raises(TimeoutError):
        plugin.generate_puzzle(
            "hard",
            random.Random(1),
            1,
            deadline_mono=time.monotonic() - 0.01,
        )


def test_bridge_lab_submit_malformed_non_list_nodes_or_members_no_typeerror() -> None:
    plugin = BridgeLabPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(17), 1)
    inst = plugin.create_instance(puzzle)
    out = inst.apply_tool_call(
        "submit",
        {"design": {"nodes": 1, "members": "bad"}},
        StepBudget(remaining_steps=2, remaining_calls=2, max_batch_size=1),
    )
    assert out.valid is False
    assert out.steps_delta == 1

    hard_asm = plugin.generate_puzzle("hard", random.Random(502), 2)
    asm_inst = plugin.create_instance(hard_asm)
    asm_out = asm_inst.apply_tool_call(
        "submit",
        {
            "design": {
                "nodes": [],
                "members": [],
                "assembly": {
                    "left": {"nodes": 5, "members": "bad"},
                    "right": {"nodes": None, "members": 9},
                    "stages": [],
                },
            }
        },
        StepBudget(remaining_steps=2, remaining_calls=2, max_batch_size=1),
    )
    assert asm_out.valid is False
    assert asm_out.steps_delta == 1
