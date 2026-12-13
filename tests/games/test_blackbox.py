"""Unit, contract, laser physics, observational equivalence, hidden-state privacy, and suite tests for blackbox."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

from rich.console import Console

from puregamebench.core.config import ModelConfig
from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import ChatResponse, ToolCall
from puregamebench.core.paths import RuntimePaths
from puregamebench.core.protocol import (
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    Tier,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.core.runner import run_level
from puregamebench.games.blackbox import (
    BlackBoxGame,
    BlackBoxPlugin,
    all_port_signature,
    all_ports,
    compute_board_fingerprint,
    trace_ray,
)
from puregamebench.games.blackbox.generator import (
    BLACKBOX_TIER_SPECS,
    compute_blackbox_primary,
)
from puregamebench.games.blackbox.render import (
    blackbox_to_rich,
    build_blackbox_snapshot,
    render_blackbox_ascii,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import read_replay
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _make_custom_puzzle(
    rows: int,
    cols: int,
    atoms: list[list[int]],
    *,
    max_rays: int | None = None,
    tier: Tier = "easy",
    primary: int = 1010,
    puzzle_id: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> PuzzleSpec:
    plugin = BlackBoxPlugin()
    sorted_atoms = sorted([int(r), int(c)] for r, c in atoms)
    eff_max_rays = max_rays if max_rays is not None else 2 * (rows + cols)
    payload = {
        "rows": rows,
        "cols": cols,
        "atom_count": len(sorted_atoms),
        "max_rays": eff_max_rays,
        "board_fingerprint": compute_board_fingerprint(sorted_atoms),
    }
    witness_calls = (
        tool_calls
        if tool_calls is not None
        else [{"name": "submit", "arguments": {"atoms": sorted_atoms}}]
    )
    return PuzzleSpec(
        id=puzzle_id or f"blackbox-{tier}-99",
        game_id="blackbox",
        tier=tier,
        seed=1,
        payload=payload,
        witness={"atoms": sorted_atoms, "tool_calls": witness_calls},
        puzzle_hash=compute_puzzle_hash(
            "blackbox", payload, plugin.meta.rules_version
        ),
        difficulty_metrics={"primary": primary},
    )


def _render_rich_str(renderable: Any) -> str:
    console = Console(force_terminal=True, width=100, record=True)
    with console.capture() as cap:
        console.print(renderable, end="")
    return cap.get()


def _assert_no_secret_keys_anywhere(obj: Any) -> None:
    if isinstance(obj, dict):
        for forbidden in ("atoms", "ray_paths", "path", "secret", "secret_truth"):
            assert forbidden not in obj, (
                f"Leaked hidden key {forbidden!r} in public snapshot/frame: {list(obj.keys())}"
            )
        for val in obj.values():
            _assert_no_secret_keys_anywhere(val)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_secret_keys_anywhere(item)


class _ScriptedClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self.config = ModelConfig(
            llm_model="mock-blackbox",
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
# 1. Shared Game Contract & Pure-Python Engine Import Boundary
# ---------------------------------------------------------------------------


def test_blackbox_contract_passes() -> None:
    assert_plugin_contract(BlackBoxPlugin(), timeout_per_puzzle=15.0)


def test_blackbox_engine_uses_stdlib_only() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "blackbox"
        / "engine.py"
    )
    tree = ast.parse(engine_path.read_text(encoding="utf-8"), filename=str(engine_path))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)

    for mod in imported_modules:
        root = mod.split(".")[0]
        assert root in sys.stdlib_module_names or root == "__future__", (
            f"Disallowed non-stdlib import in blackbox/engine.py: {mod!r}"
        )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import importlib.util, sys, types",
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games.blackbox'):",
                    "    m = types.ModuleType(pkg); m.__path__ = []; sys.modules[pkg] = m",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.blackbox.engine', {str(engine_path)!r})",
                    "mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)",
                    "bad = [m for m in sys.modules if m.startswith(('rich','sqlite3','openai','anthropic','yaml','numpy','puregamebench.core'))]",
                    "assert not bad, bad",
                ]
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. Exact Classic Black Box Laser Physics
# ---------------------------------------------------------------------------


def test_laser_physics_hit_edge_reflect_detour_and_double_bounce() -> None:
    # 5x5 grid:
    # - Border direct hit priority: atoms at (0, 0) and (0, 1) -> T1 hits (0, 1) directly (NOT edge reflect!)
    # - Edge diagonal reflection: atom at (0, 0) alone -> T1 reflects at border without entering!
    # - 90 deg detour: atom at (2, 2) -> T1 goes South along col 1 until (1, 1), front-left (2, 2) deflects right (West) -> L1!
    # - Double-atom 180 deg bounce: atoms at (3, 1) and (3, 3) -> T2 goes South to (2, 2), bounces 180 deg -> REFLECT!
    res_hit_border = trace_ray(5, 5, {(0, 0), (0, 1)}, "T1")
    assert res_hit_border.result == "HIT"
    assert res_hit_border.exit_port is None
    assert res_hit_border.path == [[-1, 1], [0, 1]]

    res_edge_reflect = trace_ray(5, 5, {(0, 0)}, "T1")
    assert res_edge_reflect.result == "REFLECT"
    assert res_edge_reflect.exit_port is None
    assert res_edge_reflect.path == [[-1, 1]]

    # Also test edge reflections from all 4 borders: B, L, R
    assert trace_ray(5, 5, {(4, 4)}, "B3").result == "REFLECT"
    assert trace_ray(5, 5, {(0, 0)}, "L1").result == "REFLECT"
    assert trace_ray(5, 5, {(4, 4)}, "R3").result == "REFLECT"
    # Direct hit wins on B/L/R borders too
    assert trace_ray(5, 5, {(4, 4), (4, 3)}, "B3").result == "HIT"
    assert trace_ray(5, 5, {(0, 0), (1, 0)}, "L1").result == "HIT"
    assert trace_ray(5, 5, {(4, 4), (3, 4)}, "R3").result == "HIT"

    # 90-degree detour & exact symmetry
    res_detour = trace_ray(5, 5, {(2, 2)}, "T1")
    assert res_detour.result == "EXIT:L1"
    assert res_detour.exit_port == "L1"
    assert res_detour.path == [[-1, 1], [0, 1], [1, 1], [1, 0], [1, -1]]
    res_detour_rev = trace_ray(5, 5, {(2, 2)}, "L1")
    assert res_detour_rev.result == "EXIT:T1"
    assert res_detour_rev.exit_port == "T1"
    assert res_detour_rev.path == [[1, -1], [1, 0], [1, 1], [0, 1], [-1, 1]]

    # Check all 4 cardinal directions around (2, 2):
    assert trace_ray(5, 5, {(2, 2)}, "T3").result == "EXIT:R1"
    assert trace_ray(5, 5, {(2, 2)}, "B1").result == "EXIT:L3"
    assert trace_ray(5, 5, {(2, 2)}, "B3").result == "EXIT:R3"

    # Straight double-atom 180-degree bounce: atoms at (3, 1) and (3, 3) -> T2 bounces at (2, 2)
    res_double = trace_ray(5, 5, {(3, 1), (3, 3)}, "T2")
    assert res_double.result == "REFLECT"
    assert res_double.exit_port is None
    assert res_double.path == [[-1, 2], [0, 2], [1, 2], [2, 2], [1, 2], [0, 2], [-1, 2]]

    # Bent double-atom 180-degree bounce:
    # Atom at (2, 1) turns T2 East at (1, 2), then atoms at (0, 4) and (2, 4) bounce it 180 deg at (1, 3) back to T2!
    res_bent_double = trace_ray(5, 5, {(2, 1), (0, 4), (2, 4)}, "T2")
    assert res_bent_double.result == "REFLECT"
    assert res_bent_double.path == [
        [-1, 2],
        [0, 2],
        [1, 2],
        [1, 3],
        [1, 2],
        [0, 2],
        [-1, 2],
    ]


def test_all_port_reversibility_across_random_boards() -> None:
    rng = random.Random(2026)
    for _ in range(100):
        rows = rng.choice((5, 7, 8))
        cols = rows
        k = rng.randint(3, 8)
        atoms = {(rng.randrange(rows), rng.randrange(cols)) for _ in range(k)}
        sig = all_port_signature(rows, cols, atoms)
        assert len(sig) == 2 * (rows + cols)
        for port, outcome in sig.items():
            if outcome.startswith("EXIT:"):
                other = outcome.split(":", 1)[1]
                assert sig[other] == f"EXIT:{port}"


# ---------------------------------------------------------------------------
# 3. Review Focus #1: Observational Equivalence & Single-Shot submit()
# ---------------------------------------------------------------------------


def test_submit_accepts_observationally_equivalent_atom_sets_and_rejects_wrong() -> None:
    plugin = BlackBoxPlugin()
    # Two distinct 3-atom 5x5 sets with identical all-port signatures:
    # [[0, 0], [2, 0], [4, 4]] vs [[0, 0], [2, 4], [4, 4]]
    atoms_true = [[0, 0], [2, 0], [4, 4]]
    atoms_equiv = [[0, 0], [2, 4], [4, 4]]
    assert all_port_signature(5, 5, atoms_true) == all_port_signature(5, 5, atoms_equiv)

    puzzle = _make_custom_puzzle(5, 5, atoms_true, max_rays=20, tier="easy")
    budget = StepBudget(remaining_steps=40, remaining_calls=40, max_batch_size=20)

    # Submitting the alternative observationally equivalent set MUST solve!
    inst_equiv = plugin.create_instance(puzzle)
    fire_out = inst_equiv.apply_tool_call("fire", {"ports": ["L2", "R2"]}, budget)
    assert fire_out.valid is True
    assert fire_out.terminal is None

    out_equiv = inst_equiv.apply_tool_call("submit", {"atoms": atoms_equiv}, budget)
    assert out_equiv.valid is True
    assert out_equiv.steps_delta == 1
    assert out_equiv.terminal == TerminalReason.SOLVED
    assert out_equiv.extra_metrics["exact_match"] is False
    assert out_equiv.extra_metrics["rays_fired"] == 2
    assert inst_equiv.snapshot(reveal_secret=False)["meta"]["solved"] is True

    # Also test exact coordinate match -> exact_match=True
    inst_exact = plugin.create_instance(puzzle)
    out_exact = inst_exact.apply_tool_call("submit", {"atoms": atoms_true}, budget)
    assert out_exact.valid is True
    assert out_exact.terminal == TerminalReason.SOLVED
    assert out_exact.extra_metrics["exact_match"] is True
    assert out_exact.extra_metrics["rays_fired"] == 0

    # Also test 4-atom observationally equivalent pair
    atoms_4_a = [[0, 0], [0, 2], [0, 4], [4, 0]]
    atoms_4_b = [[0, 0], [0, 2], [0, 4], [4, 4]]
    assert all_port_signature(5, 5, atoms_4_a) == all_port_signature(5, 5, atoms_4_b)
    puzzle4 = _make_custom_puzzle(5, 5, atoms_4_a, max_rays=20, tier="medium")
    inst4 = plugin.create_instance(puzzle4)
    out4 = inst4.apply_tool_call("submit", {"atoms": atoms_4_b}, budget)
    assert out4.terminal == TerminalReason.SOLVED
    assert out4.extra_metrics["exact_match"] is False

    # Wrong submit MUST immediately end with FAILED_FINAL_ATTEMPT (single-shot!)
    inst_wrong = plugin.create_instance(puzzle)
    wrong_atoms = [[0, 0], [2, 2], [4, 4]]
    assert all_port_signature(5, 5, wrong_atoms) != all_port_signature(5, 5, atoms_true)
    out_wrong = inst_wrong.apply_tool_call("submit", {"atoms": wrong_atoms}, budget)
    assert out_wrong.valid is True
    assert out_wrong.steps_delta == 1
    assert out_wrong.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
    assert out_wrong.extra_metrics["exact_match"] is False
    assert inst_wrong.snapshot(reveal_secret=False)["meta"]["failed"] is True

    # No retries allowed after terminal submit!
    retry_out = inst_wrong.apply_tool_call("submit", {"atoms": atoms_true}, budget)
    assert retry_out.valid is False
    assert retry_out.steps_delta == 0


def test_submit_validation_rejects_malformed_inputs_without_ending_game() -> None:
    plugin = BlackBoxPlugin()
    puzzle = _make_custom_puzzle(5, 5, [[0, 0], [2, 2], [4, 4]], max_rays=20, tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=40, remaining_calls=40, max_batch_size=20)
    before = copy.deepcopy(inst.snapshot(reveal_secret=False))

    bad_payloads = [
        {"atoms": [[0, 0], [2, 2]]},  # wrong count (2 != 3)
        {"atoms": [[0, 0], [0, 0], [4, 4]]},  # duplicate coord
        {"atoms": [[0, 0], [2, 2], [5, 0]]},  # out of bounds
        {"atoms": [[True, 0], [2, 2], [4, 4]]},  # bool rejected
        {"atoms": [[0, 0], [2], [4, 4]]},  # bad shape
    ]
    for bad in bad_payloads:
        out = inst.apply_tool_call("submit", bad, budget)
        assert out.valid is False
        assert out.steps_delta == 0
        assert out.terminal is None
        assert inst.snapshot(reveal_secret=False) == before

    # Still solvable after rejected malformed submit calls
    ok_out = inst.apply_tool_call("submit", {"atoms": [[0, 0], [2, 2], [4, 4]]}, budget)
    assert ok_out.terminal == TerminalReason.SOLVED


# ---------------------------------------------------------------------------
# 4. Ray Budget (Hard 8x8 max_rays=24), Duplicate Ports, Toggle Guess & Tools
# ---------------------------------------------------------------------------


def test_hard_tier_enforces_max_rays_and_caches_duplicate_ports() -> None:
    plugin = BlackBoxPlugin()
    hard_atoms = [[1, 1], [2, 5], [4, 2], [5, 6], [6, 3]]
    puzzle = _make_custom_puzzle(
        8, 8, hard_atoms, max_rays=24, tier="hard", primary=3060
    )
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=80, remaining_calls=56, max_batch_size=20)

    # Batch with duplicate port within same call -> atomic reject
    dup_batch = inst.apply_tool_call("fire", {"ports": ["T0", "T0"]}, budget)
    assert dup_batch.valid is False
    assert dup_batch.steps_delta == 0
    assert inst.snapshot(reveal_secret=False)["state"]["rays_used"] == 0

    # Invalid port names rejected cleanly
    for bad_port in ("X0", "T8", "T-1", "T00", "L9", ""):
        bad_out = inst.apply_tool_call("fire", {"ports": [bad_port]}, budget)
        assert bad_out.valid is False
        assert bad_out.steps_delta == 0

    # Fire 20 distinct ports first (max_batch_size=20)
    ports_32 = all_ports(8, 8)
    assert len(ports_32) == 32
    out1 = inst.apply_tool_call("fire", {"ports": ports_32[:20]}, budget)
    assert out1.valid is True
    assert out1.steps_delta == 20
    assert len(out1.frames) == 20
    assert inst.snapshot(reveal_secret=False)["state"]["rays_used"] == 20

    # Re-firing an already-fired port reuses cached result & spends 0 new rays!
    out_cached = inst.apply_tool_call("fire", {"ports": [ports_32[0]]}, budget)
    assert out_cached.valid is True
    assert out_cached.steps_delta == 0
    assert inst.snapshot(reveal_secret=False)["state"]["rays_used"] == 20

    # Firing 5 new ports when only 4 rays remain in max_rays=24 -> rejected atomically (zero partial spend!)
    out_exceed = inst.apply_tool_call("fire", {"ports": ports_32[20:25]}, budget)
    assert out_exceed.valid is False
    assert out_exceed.steps_delta == 0
    assert inst.snapshot(reveal_secret=False)["state"]["rays_used"] == 20

    # Firing exact remaining 4 new ports succeeds -> 24/24 used
    out_exact_4 = inst.apply_tool_call("fire", {"ports": ports_32[20:24]}, budget)
    assert out_exact_4.valid is True
    assert out_exact_4.steps_delta == 4
    assert inst.snapshot(reveal_secret=False)["state"]["rays_used"] == 24

    # Firing a 25th new port is blocked cleanly
    out_25 = inst.apply_tool_call("fire", {"ports": [ports_32[24]]}, budget)
    assert out_25.valid is False
    assert out_25.steps_delta == 0
    assert inst.snapshot(reveal_secret=False)["state"]["rays_used"] == 24

    # Re-firing cached port at 24/24 still works at 0 cost!
    out_cached_at_cap = inst.apply_tool_call("fire", {"ports": [ports_32[1]]}, budget)
    assert out_cached_at_cap.valid is True
    assert out_cached_at_cap.steps_delta == 0


def test_toggle_guess_and_tools_schema_deepcopy() -> None:
    plugin = BlackBoxPlugin()
    puzzle = _make_custom_puzzle(5, 5, [[0, 0], [2, 2], [4, 4]], max_rays=20, tier="easy")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=40, remaining_calls=40, max_batch_size=20)

    tools1 = inst.tools()
    assert [t["name"] for t in tools1] == ["fire", "toggle_guess", "submit"]
    tools1[0]["name"] = "MUTATED"
    tools2 = inst.tools()
    assert tools2[0]["name"] == "fire"

    # Toggle guess on then off
    on_out = inst.apply_tool_call("toggle_guess", {"r": 2, "c": 2}, budget)
    assert on_out.valid is True
    assert on_out.steps_delta == 1
    assert inst.snapshot(reveal_secret=False)["state"]["guesses"] == [[2, 2]]
    assert "?" in inst.render_ascii()

    off_out = inst.apply_tool_call("toggle_guess", {"r": 2, "c": 2}, budget)
    assert off_out.valid is True
    assert off_out.steps_delta == 1
    assert inst.snapshot(reveal_secret=False)["state"]["guesses"] == []
    assert "?" not in inst.render_ascii()


# ---------------------------------------------------------------------------
# 5. Hidden-State Non-Leakage & Render / Snapshot Schema
# ---------------------------------------------------------------------------


def test_hidden_atoms_and_ray_paths_never_leaked_before_reveal() -> None:
    plugin = BlackBoxPlugin()
    assert plugin.meta.has_hidden_state is True

    atoms_a = [[1, 1], [2, 3], [4, 4]]
    atoms_b = [[1, 1], [3, 2], [4, 4]]
    puzzle_a = _make_custom_puzzle(5, 5, atoms_a, max_rays=20, tier="easy", puzzle_id="bb-a")
    puzzle_b = _make_custom_puzzle(5, 5, atoms_b, max_rays=20, tier="easy", puzzle_id="bb-b")
    assert puzzle_a.puzzle_hash != puzzle_b.puzzle_hash
    assert "atoms" not in puzzle_a.payload

    inst_a = plugin.create_instance(puzzle_a)
    inst_b = plugin.create_instance(puzzle_b)

    assert inst_a.public_secret_truth() == {"atoms": sorted(atoms_a)}
    assert inst_b.public_secret_truth() == {"atoms": sorted(atoms_b)}

    # Identical public initial state despite different hidden atoms
    assert inst_a.system_prompt() == inst_b.system_prompt()
    assert inst_a.initial_message() == inst_b.initial_message()
    assert inst_a.render_ascii() == inst_b.render_ascii()
    assert _render_rich_str(inst_a.render_rich()) == _render_rich_str(inst_b.render_rich())
    assert inst_a.snapshot(reveal_secret=False) == inst_b.snapshot(reveal_secret=False)

    snap_false = inst_a.snapshot(reveal_secret=False)
    _assert_no_secret_keys_anywhere(snap_false)
    assert puzzle_a.payload["board_fingerprint"] not in inst_a.initial_message()
    assert "@" not in inst_a.render_ascii()

    # Fire a ray that deflects inside the box: T0 -> hits (1,1) diagonal?
    # At T0 (-1,0) South: front=(0,0), fl=(0,1), fr=(0,-1) -> enters (0,0) South -> fl=(1,1) atom -> turns West -> L0!
    budget = StepBudget(remaining_steps=40, remaining_calls=40, max_batch_size=20)
    fire_a = inst_a.apply_tool_call("fire", {"ports": ["T0"]}, budget)
    fire_b = inst_b.apply_tool_call("fire", {"ports": ["T0"]}, budget)
    assert fire_a.valid and fire_b.valid
    assert fire_a.feedback == fire_b.feedback
    assert fire_a.frames == fire_b.frames
    _assert_no_secret_keys_anywhere(fire_a.frames[0])
    _assert_no_secret_keys_anywhere(inst_a.snapshot(reveal_secret=False))

    # snapshot(reveal_secret=True) MUST expose atoms and ray_paths with ordered path coordinates!
    snap_true = inst_a.snapshot(reveal_secret=True)
    assert snap_true["state"]["atoms"] == sorted(atoms_a)
    assert len(snap_true["state"]["ray_paths"]) == 1
    rp = snap_true["state"]["ray_paths"][0]
    assert rp["port"] == "T0"
    assert rp["result"] == "EXIT:L0"
    assert rp["exit_port"] == "L0"
    assert rp["path"] == [[-1, 0], [0, 0], [0, -1]]

    # ASCII & Rich reveal_secret=True show '@'
    game_a = BlackBoxGame(5, 5, atoms_a, max_rays=20)
    ascii_secret = render_blackbox_ascii(game_a, reveal_secret=True)
    assert ascii_secret.count("@") == 3
    assert "@" not in render_blackbox_ascii(game_a, reveal_secret=False)
    assert "@" in _render_rich_str(blackbox_to_rich(game_a, reveal_secret=True))


def test_blackbox_runner_persistence_and_replay_truth(tmp_path: Path) -> None:
    plugin = BlackBoxPlugin()
    atoms = [[1, 1], [2, 3], [4, 4]]
    puzzle = _make_custom_puzzle(5, 5, atoms, max_rays=20, tier="easy")
    limits = LevelLimits(
        max_duration_sec=60,
        max_tool_calls=10,
        max_steps=30,
        max_batch_size=20,
        max_chances=1,
    )
    data_dir = tmp_path / "data"

    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch(
            "b1", suite_type="custom", suite_id="s1", games=["blackbox"], models=["mock-blackbox"]
        )
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="blackbox",
            model="mock-blackbox",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="s1",
            expected_count=2,
        )

        # Attempt 1: fire 2 rays then solve
        c_win = _ScriptedClient(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="fire", input={"ports": ["T0", "B4"]}),
                    ],
                    stop_reason="tool_use",
                    text="Firing T0 and B4.",
                    input_tokens=100,
                    output_tokens=20,
                ),
                ChatResponse(
                    tool_calls=[
                        ToolCall(id="c2", name="submit", input={"atoms": atoms}),
                    ],
                    stop_reason="tool_use",
                    text="Submitting deduced atoms.",
                    input_tokens=120,
                    output_tokens=25,
                ),
            ]
        )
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
            batch_id="b1",
            data_dir=data_dir,
        )
        assert res_win.passed is True
        assert res_win.terminal == TerminalReason.SOLVED
        assert res_win.secret_truth == {"atoms": sorted(atoms)}
        assert res_win.extra_metrics["exact_match"] is True
        assert res_win.extra_metrics["rays_fired"] == 2
        assert res_win.extra_metrics["base_score"] == 1.0
        assert res_win.extra_metrics["speed_bonus"] == 0.25

        replay_win = read_replay(data_dir / "replays", res_win.attempt_id)
        assert replay_win["secret_truth"] == {"atoms": sorted(atoms)}
        assert replay_win["final_snapshot"]["state"]["atoms"] == sorted(atoms)
        assert len(replay_win["final_snapshot"]["state"]["ray_paths"]) == 2
        for turn in replay_win["turns"]:
            for frame in turn["frames"]:
                _assert_no_secret_keys_anywhere(frame)

        # Attempt 2: wrong single-shot submit -> FAILED_FINAL_ATTEMPT immediately
        c_fail = _ScriptedClient(
            [
                ChatResponse(
                    tool_calls=[
                        ToolCall(
                            id="f1",
                            name="submit",
                            input={"atoms": [[0, 0], [0, 1], [0, 2]]},
                        ),
                    ],
                    stop_reason="tool_use",
                    text="Guessing wrong.",
                    input_tokens=80,
                    output_tokens=15,
                )
            ]
        )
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
            batch_id="b1",
            data_dir=data_dir,
        )
        assert res_fail.passed is False
        assert res_fail.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
        assert res_fail.secret_truth == {"atoms": sorted(atoms)}
        replay_fail = read_replay(data_dir / "replays", res_fail.attempt_id)
        assert replay_fail["final_snapshot"]["state"]["atoms"] == sorted(atoms)
        assert replay_fail["turns"][0]["frames"][0]["state"].get("atoms") is None


def test_verify_puzzle_rejects_tampering_and_step_budget_capping() -> None:
    plugin = BlackBoxPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(77), 1)
    assert plugin.verify_puzzle(puzzle).ok is True

    # Tampered hash
    bad_hash = copy.deepcopy(puzzle)
    bad_hash.puzzle_hash = "0" * 64
    assert not plugin.verify_puzzle(bad_hash).ok

    # Secret atoms leaked into payload
    leaked = copy.deepcopy(puzzle)
    leaked.payload["atoms"] = puzzle.witness["atoms"]
    leaked.puzzle_hash = compute_puzzle_hash("blackbox", leaked.payload, plugin.meta.rules_version)
    assert not plugin.verify_puzzle(leaked).ok

    # Tampered board_fingerprint
    bad_fp = copy.deepcopy(puzzle)
    bad_fp.payload["board_fingerprint"] = "f" * 64
    bad_fp.puzzle_hash = compute_puzzle_hash("blackbox", bad_fp.payload, plugin.meta.rules_version)
    assert not plugin.verify_puzzle(bad_fp).ok

    # Tampered primary
    bad_primary = copy.deepcopy(puzzle)
    bad_primary.difficulty_metrics["primary"] = 9999
    assert not plugin.verify_puzzle(bad_primary).ok

    # Step budget capping during fire()
    inst = plugin.create_instance(puzzle)
    out = inst.apply_tool_call(
        "fire",
        {"ports": ["T0", "T1", "T2"]},
        StepBudget(remaining_steps=2, remaining_calls=5, max_batch_size=20),
    )
    assert out.valid is True
    assert out.steps_delta == 2
    assert inst.snapshot(reveal_secret=False)["state"]["rays_used"] == 2


# ---------------------------------------------------------------------------
# 6. Tiers, Generator Timing & Suite Verification
# ---------------------------------------------------------------------------


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = BlackBoxPlugin()
    expired = time.monotonic() - 1.0
    try:
        plugin.generate_puzzle("easy", random.Random(1), 1, deadline_mono=expired)
        raise AssertionError("Expected TimeoutError on expired deadline_mono")
    except TimeoutError:
        pass


def test_generate_15_blackbox_suite_under_budget(tmp_path: Path) -> None:
    reg = GameRegistry().discover_builtins()
    assert "blackbox" in reg

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        reg,
        custom_dir,
        suite_type="custom",
        games=["blackbox"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"15 blackbox puzzles took {elapsed:.2f}s (expected < 3.0s)"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["blackbox"], verify_hash=True)
    puzzles = loaded.puzzles_by_game["blackbox"]
    assert len(puzzles) == 15

    errors = verify_suite(reg, loaded, require_official_counts=True)
    assert not errors, f"verify_suite failed: {errors}"

    seen_hashes: set[str] = set()
    by_tier: dict[Tier, list[PuzzleSpec]] = {"easy": [], "medium": [], "hard": []}
    plugin = BlackBoxPlugin()
    for p in puzzles:
        assert p.puzzle_hash not in seen_hashes
        seen_hashes.add(p.puzzle_hash)
        by_tier[p.tier].append(p)
        exp_rows, exp_cols, exp_atoms_range, exp_max_rays = BLACKBOX_TIER_SPECS[p.tier]
        assert p.payload["rows"] == exp_rows
        assert p.payload["cols"] == exp_cols
        assert p.payload["atom_count"] in exp_atoms_range
        assert p.payload["max_rays"] == exp_max_rays
        assert "atoms" not in p.payload
        assert verify_witness_budget(plugin, p) == []
        sig = all_port_signature(exp_rows, exp_cols, p.witness["atoms"])
        assert len(sig) == 2 * (exp_rows + exp_cols)
        assert p.difficulty_metrics["primary"] == compute_blackbox_primary(
            p.tier, p.payload["atom_count"], p.difficulty_metrics["non_trivial_outcomes"]
        )

    assert 1000 <= min(p.difficulty_metrics["primary"] for p in by_tier["easy"]) <= max(
        p.difficulty_metrics["primary"] for p in by_tier["easy"]
    ) <= 1999
    assert 2000 <= min(p.difficulty_metrics["primary"] for p in by_tier["medium"]) <= max(
        p.difficulty_metrics["primary"] for p in by_tier["medium"]
    ) <= 2999
    assert 3000 <= min(p.difficulty_metrics["primary"] for p in by_tier["hard"]) <= max(
        p.difficulty_metrics["primary"] for p in by_tier["hard"]
    ) <= 3999
    assert max(p.difficulty_metrics["primary"] for p in by_tier["easy"]) < min(
        p.difficulty_metrics["primary"] for p in by_tier["medium"]
    )
    assert max(p.difficulty_metrics["primary"] for p in by_tier["medium"]) < min(
        p.difficulty_metrics["primary"] for p in by_tier["hard"]
    )
    # Hard max_rays strictly less than 32 border ports
    assert all(p.payload["max_rays"] == 24 for p in by_tier["hard"])
