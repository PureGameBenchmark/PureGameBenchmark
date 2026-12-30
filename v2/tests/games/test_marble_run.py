"""Comprehensive unit and contract tests for marble_run (game19)."""
from __future__ import annotations

import copy
import json
import random
import re
import time
from typing import Any

import pytest

from puregamebench.core.protocol import (
    DEFAULT_TIER_TIMEOUTS,
    GAME_PROMPT_CODES,
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    compute_puzzle_hash,
    game_prompt_code,
)
from puregamebench.games.marble_run import (
    BLOCK_KINDS,
    FAILURE_REASONS,
    MAX_SIM_FRAMES,
    MarbleRunGame,
    MarbleRunPlugin,
    PLUGIN,
    VALID_ROTATIONS,
    block_channels,
    block_token,
    get_plugin,
    normalize_rot,
    render_marble_run_ascii,
    validate_payload,
)
from tests.games.contract import assert_plugin_contract

_FORBIDDEN_RE = re.compile(
    r"(?:"
    r"\bmarble\b|marble[\s_-]*run|cuboro|gravity[\s_-]*maze|thinkfun|弹珠|"
    r"bridge[\s_-]*lab|poly[\s_-]*bridge|puregamebench|"
    r"rubik|singmaster|\bcube\b|"
    r"sokoban|free[\s_-]*cell|klotski|hua[\s_-]*rong|cao[\s_-]*cao|"
    r"minesweeper|sudoku|tangram|black[\s_-]*box|"
    r"hashiwokakero|\bhashi\b|dominosa|mastermind|"
    r"slitherlink|\bloopy\b|lights[\s_-]*out|nonogram|picross|"
    r"peg[\s_-]*solitaire|simon[\s_-]*tatham|"
    r"kakuro|cross[\s_-]*sums?|yin[\s_-]*yang|yinyang|shiromaru|kuromaru"
    r")",
    re.IGNORECASE,
)


def _make_puzzle(payload: dict[str, Any], tier: str = "easy") -> PuzzleSpec:
    h = compute_puzzle_hash("marble_run", payload, "1.0")
    return PuzzleSpec(
        id=f"marble_run-{tier}-99",
        game_id="marble_run",
        tier=tier,  # type: ignore[arg-type]
        seed=42,
        payload=payload,
        witness={"tool_calls": [{"name": "simulate", "arguments": {}}]},
        puzzle_hash=h,
        difficulty_metrics={"primary": 1100},
    )


def _inv(**overrides: int) -> dict[str, int]:
    base = {k: 0 for k in BLOCK_KINDS}
    base.update(overrides)
    return base


def _budget(steps: int = 200, calls: int = 80, batch: int = 48) -> StepBudget:
    return StepBudget(remaining_steps=steps, remaining_calls=calls, max_batch_size=batch)


def test_plugin_contract_and_metadata() -> None:
    plugin = MarbleRunPlugin()
    assert isinstance(PLUGIN, MarbleRunPlugin)
    assert get_plugin() is PLUGIN

    assert plugin.meta.id == "marble_run"
    assert plugin.meta.name == "Marble Run"
    assert plugin.meta.phase == 5
    assert plugin.meta.category == "spatial"
    assert plugin.meta.version == "1.0.0"
    assert plugin.meta.rules_version == "1.0"
    assert plugin.meta.has_hidden_state is False

    expected_limits = {
        "easy": (30, 120, 24),
        "medium": (50, 220, 36),
        "hard": (80, 340, 48),
    }
    for tier, (calls, steps, batch) in expected_limits.items():
        lim = plugin.meta.default_limits[tier]  # type: ignore[index]
        assert lim.max_duration_sec == DEFAULT_TIER_TIMEOUTS[tier] == 600  # type: ignore[index]
        assert lim.max_tool_calls == calls
        assert lim.max_steps == steps
        assert lim.max_batch_size == batch
        assert lim.max_chances == 1
        assert lim.max_empty_retries == 3

    assert_plugin_contract(plugin)

    sample = plugin.generate_puzzle("easy", random.Random(7), 1)
    inst = plugin.create_instance(sample)
    assert inst.fixed_initial_context() is True
    assert inst.public_secret_truth() is None


def test_all_6_block_kinds_x_4_rotations_and_tokens() -> None:
    expected: dict[tuple[str, int], dict[str, str]] = {
        ("straight", 0): {"W": "E", "E": "W"},
        ("straight", 90): {"N": "S", "S": "N"},
        ("straight", 180): {"E": "W", "W": "E"},
        ("straight", 270): {"S": "N", "N": "S"},
        ("turn", 0): {"N": "E", "E": "N"},
        ("turn", 90): {"E": "S", "S": "E"},
        ("turn", 180): {"S": "W", "W": "S"},
        ("turn", 270): {"W": "N", "N": "W"},
        ("drop", 0): {"W": "B", "T": "B"},
        ("drop", 90): {"N": "B", "T": "B"},
        ("drop", 180): {"E": "B", "T": "B"},
        ("drop", 270): {"S": "B", "T": "B"},
        ("ramp", 0): {"T": "E"},
        ("ramp", 90): {"T": "S"},
        ("ramp", 180): {"T": "W"},
        ("ramp", 270): {"T": "N"},
        ("cross", 0): {"W": "E", "E": "W", "N": "S", "S": "N"},
        ("cross", 90): {"W": "E", "E": "W", "N": "S", "S": "N"},
        ("cross", 180): {"W": "E", "E": "W", "N": "S", "S": "N"},
        ("cross", 270): {"W": "E", "E": "W", "N": "S", "S": "N"},
        ("spacer", 0): {},
        ("spacer", 90): {},
        ("spacer", 180): {},
        ("spacer", 270): {},
    }
    assert len(expected) == 24
    for kind in BLOCK_KINDS:
        for rot in VALID_ROTATIONS:
            assert block_channels(kind, rot) == expected[(kind, rot)]

    # Normalization rules
    assert normalize_rot("straight", 180) == 0
    assert normalize_rot("straight", 270) == 90
    for rot in VALID_ROTATIONS:
        assert normalize_rot("cross", rot) == 0
        assert normalize_rot("spacer", rot) == 0
        assert normalize_rot("turn", rot) == rot
        assert normalize_rot("drop", rot) == rot
        assert normalize_rot("ramp", rot) == rot

    # 3-char ASCII token verification
    assert block_token("straight", 0) == "ST-"
    assert block_token("straight", 180) == "ST-"
    assert block_token("straight", 90) == "ST|"
    assert block_token("straight", 270) == "ST|"
    assert [block_token("turn", r) for r in VALID_ROTATIONS] == ["TNE", "TES", "TSW", "TWN"]
    assert [block_token("drop", r) for r in VALID_ROTATIONS] == ["DWv", "DNv", "DEv", "DSv"]
    assert [block_token("ramp", r) for r in VALID_ROTATIONS] == ["RvE", "RvS", "RvW", "RvN"]
    assert block_token("cross", 90) == "CRS"
    assert block_token("spacer", 270) == "SPC"


def test_start_first_step_consumes_one_momentum() -> None:
    # max_momentum=1: leaving start enters adjacent cell with momentum 0.
    payload_adj = {
        "rows": 2,
        "cols": 3,
        "layers": 1,
        "max_momentum": 1,
        "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
        "goal": {"r": 0, "c": 1, "z": 0, "entry_face": "W"},
        "obstacles": [],
        "checkpoints": [],
        "inventory": _inv(),
    }
    res_adj = MarbleRunGame(payload_adj).simulate()
    assert res_adj.ok is True
    assert res_adj.path[0].momentum == 1
    assert res_adj.path[1].momentum == 0

    # With 1 straight between start and goal and max_momentum=1, ball runs out at (0,1,0).
    payload_two = {
        "rows": 2,
        "cols": 3,
        "layers": 1,
        "max_momentum": 1,
        "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
        "goal": {"r": 0, "c": 2, "z": 0, "entry_face": "W"},
        "obstacles": [],
        "checkpoints": [],
        "inventory": _inv(straight=1),
    }
    g = MarbleRunGame(payload_two)
    _, err = g.place_blocks([(0, 1, 0, "straight", 0)])
    assert err is None
    res = g.simulate()
    assert res.ok is False
    assert res.reason == "out_of_momentum"
    assert res.stop_voxel == (0, 1, 0)
    assert res.final_momentum == 0
    assert res.path[0].momentum == 1
    assert res.path[1].momentum == 0


def test_vertical_drop_at_zero_momentum_refills_and_stacks() -> None:
    # Start (0,0,2) exit=E, max_momentum=2:
    #   (0,0,2) m=2 -> (0,1,2) straight m=1 -> (0,2,2) drop W->B m=0 (LEGAL!)
    #   -> (0,2,1) drop rot=180 (T->B still open!) m=2
    #   -> (0,2,0) ramp rot=90 (T->S) m=2 -> (1,2,0) straight N-S m=1 -> (2,2,0) goal entry=N m=0
    payload = {
        "rows": 3,
        "cols": 3,
        "layers": 3,
        "max_momentum": 2,
        "start": {"r": 0, "c": 0, "z": 2, "exit_face": "E"},
        "goal": {"r": 2, "c": 2, "z": 0, "entry_face": "N"},
        "obstacles": [{"r": 0, "c": 0, "z": 0}, {"r": 0, "c": 0, "z": 1}],
        "checkpoints": [],
        "inventory": _inv(straight=2, drop=2, ramp=1, spacer=2),
    }
    g = MarbleRunGame(payload)
    _, err = g.place_blocks(
        [
            (0, 1, 0, "spacer", 0),
            (0, 1, 1, "spacer", 0),
            (0, 1, 2, "straight", 0),
            (0, 2, 0, "ramp", 90),
            (0, 2, 1, "drop", 180),  # side entry is E, but T->B is always open
            (0, 2, 2, "drop", 0),
            (1, 2, 0, "straight", 90),
        ]
    )
    assert err is None
    res = g.simulate()
    assert res.ok is True
    assert res.drops_count == 2
    moms = [(s.r, s.c, s.z, s.momentum) for s in res.path]
    assert moms == [
        (0, 0, 2, 2),
        (0, 1, 2, 1),
        (0, 2, 2, 0),  # entered drop with momentum 0
        (0, 2, 1, 2),  # refilled to max_momentum=2
        (0, 2, 0, 2),  # refilled again at ramp
        (1, 2, 0, 1),  # leaving ramp consumes 1 (same rule as start)
        (2, 2, 0, 0),  # reached goal
    ]

    # Top-entry goal (G<T) directly below drop
    payload_top_goal = {
        "rows": 2,
        "cols": 2,
        "layers": 2,
        "max_momentum": 1,
        "start": {"r": 0, "c": 0, "z": 1, "exit_face": "E"},
        "goal": {"r": 0, "c": 1, "z": 0, "entry_face": "T"},
        "obstacles": [{"r": 0, "c": 0, "z": 0}],
        "checkpoints": [],
        "inventory": _inv(drop=1),
    }
    gt = MarbleRunGame(payload_top_goal)
    _, err = gt.place_blocks([(0, 1, 1, "drop", 0)])  # supported by goal at (0,1,0)
    assert err is None
    rt = gt.simulate()
    assert rt.ok is True
    assert rt.final_momentum == 1


def test_all_7_failure_reasons() -> None:
    seen: set[str] = set()

    # 1a. out_of_bounds (horizontal)
    g1 = MarbleRunGame(
        {
            "rows": 2,
            "cols": 2,
            "layers": 1,
            "max_momentum": 3,
            "start": {"r": 0, "c": 0, "z": 0, "exit_face": "N"},
            "goal": {"r": 1, "c": 1, "z": 0, "entry_face": "W"},
            "obstacles": [],
            "checkpoints": [],
            "inventory": _inv(),
        }
    )
    r1 = g1.simulate()
    assert not r1.ok and r1.reason == "out_of_bounds"
    seen.add(r1.reason)

    # 1b. out_of_bounds (vertical through z=0 floor)
    g1b = MarbleRunGame(
        {
            "rows": 2,
            "cols": 2,
            "layers": 1,
            "max_momentum": 2,
            "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
            "goal": {"r": 1, "c": 1, "z": 0, "entry_face": "W"},
            "obstacles": [],
            "checkpoints": [],
            "inventory": _inv(drop=1),
        }
    )
    g1b.place_blocks([(0, 1, 0, "drop", 0)])
    r1b = g1b.simulate()
    assert not r1b.ok and r1b.reason == "out_of_bounds"
    assert r1b.target_voxel == (0, 1, -1)

    # 2. empty_cell
    g2 = MarbleRunGame(
        {
            "rows": 2,
            "cols": 3,
            "layers": 1,
            "max_momentum": 3,
            "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
            "goal": {"r": 0, "c": 2, "z": 0, "entry_face": "W"},
            "obstacles": [],
            "checkpoints": [],
            "inventory": _inv(),
        }
    )
    r2 = g2.simulate()
    assert not r2.ok and r2.reason == "empty_cell"
    assert r2.stop_voxel == (0, 1, 0)
    seen.add(r2.reason)

    # 3a. hit_obstacle (solid obstacle)
    g3 = MarbleRunGame(
        {
            "rows": 2,
            "cols": 3,
            "layers": 1,
            "max_momentum": 3,
            "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
            "goal": {"r": 1, "c": 2, "z": 0, "entry_face": "W"},
            "obstacles": [{"r": 0, "c": 1, "z": 0}],
            "checkpoints": [],
            "inventory": _inv(),
        }
    )
    r3 = g3.simulate()
    assert not r3.ok and r3.reason == "hit_obstacle"
    seen.add(r3.reason)

    # 3b. hit_obstacle (looping back into start exterior wall)
    g3b = MarbleRunGame(
        {
            "rows": 3,
            "cols": 3,
            "layers": 1,
            "max_momentum": 5,
            "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
            "goal": {"r": 2, "c": 2, "z": 0, "entry_face": "W"},
            "obstacles": [],
            "checkpoints": [],
            "inventory": _inv(turn=3),
        }
    )
    g3b.place_blocks(
        [
            (0, 1, 0, "turn", 180),  # W->S
            (1, 1, 0, "turn", 270),  # N->W
            (1, 0, 0, "turn", 0),  # E->N -> hits start (0,0,0) from S
        ]
    )
    r3b = g3b.simulate()
    assert not r3b.ok and r3b.reason == "hit_obstacle"
    assert r3b.stop_voxel == (0, 0, 0)

    # 4. blocked_face (wrong rotation / spacer)
    g4 = MarbleRunGame(
        {
            "rows": 2,
            "cols": 3,
            "layers": 1,
            "max_momentum": 3,
            "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
            "goal": {"r": 0, "c": 2, "z": 0, "entry_face": "W"},
            "obstacles": [],
            "checkpoints": [],
            "inventory": _inv(straight=1, spacer=1, ramp=1),
        }
    )
    g4.place_blocks([(0, 1, 0, "straight", 90)])  # N-S blocks W entry
    r4 = g4.simulate()
    assert not r4.ok and r4.reason == "blocked_face"
    g4.place_blocks([(0, 1, 0, "spacer", 0)])
    assert g4.simulate().reason == "blocked_face"
    g4.place_blocks([(0, 1, 0, "ramp", 0)])  # side entry blocked
    assert g4.simulate().reason == "blocked_face"
    seen.add(r4.reason)

    # 5. out_of_momentum
    g5 = MarbleRunGame(
        {
            "rows": 2,
            "cols": 4,
            "layers": 1,
            "max_momentum": 2,
            "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
            "goal": {"r": 0, "c": 3, "z": 0, "entry_face": "W"},
            "obstacles": [],
            "checkpoints": [],
            "inventory": _inv(straight=2),
        }
    )
    g5.place_blocks([(0, 1, 0, "straight", 0), (0, 2, 0, "straight", 0)])
    r5 = g5.simulate()
    assert not r5.ok and r5.reason == "out_of_momentum"
    seen.add(r5.reason)

    # 6. wrong_goal_face
    g6 = MarbleRunGame(
        {
            "rows": 2,
            "cols": 2,
            "layers": 1,
            "max_momentum": 3,
            "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
            "goal": {"r": 0, "c": 1, "z": 0, "entry_face": "S"},
            "obstacles": [],
            "checkpoints": [],
            "inventory": _inv(),
        }
    )
    r6 = g6.simulate()
    assert not r6.ok and r6.reason == "wrong_goal_face"
    seen.add(r6.reason)

    # 7. missing_checkpoints
    g7 = MarbleRunGame(
        {
            "rows": 2,
            "cols": 3,
            "layers": 1,
            "max_momentum": 3,
            "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
            "goal": {"r": 0, "c": 2, "z": 0, "entry_face": "W"},
            "obstacles": [],
            "checkpoints": [{"r": 1, "c": 1, "z": 0}],
            "inventory": _inv(straight=1),
        }
    )
    g7.place_blocks([(0, 1, 0, "straight", 0)])
    r7 = g7.simulate()
    assert not r7.ok and r7.reason == "missing_checkpoints"
    assert r7.missing_checkpoints == ((1, 1, 0),)
    seen.add(r7.reason)

    assert seen == set(FAILURE_REASONS)


def test_cross_double_traversal_requires_6_horizontal_steps() -> None:
    def _run(max_mom: int) -> Any:
        payload = {
            "rows": 3,
            "cols": 3,
            "layers": 1,
            "max_momentum": max_mom,
            "start": {"r": 1, "c": 0, "z": 0, "exit_face": "E"},
            "goal": {"r": 0, "c": 1, "z": 0, "entry_face": "S"},
            "obstacles": [],
            "checkpoints": [{"r": 2, "c": 2, "z": 0}],
            "inventory": _inv(cross=1, turn=3),
        }
        g = MarbleRunGame(payload)
        _, err = g.place_blocks(
            [
                (1, 1, 0, "cross", 0),
                (1, 2, 0, "turn", 180),  # W->S
                (2, 2, 0, "turn", 270),  # N->W
                (2, 1, 0, "turn", 0),  # E->N
            ]
        )
        assert err is None
        return g.simulate()

    r5 = _run(5)
    assert not r5.ok and r5.reason == "out_of_momentum"
    r6 = _run(6)
    assert r6.ok and r6.double_crossed == ((1, 1, 0),) and r6.final_momentum == 0
    r7 = _run(7)
    assert r7.ok and r7.double_crossed == ((1, 1, 0),) and r7.final_momentum == 1


def test_27_generated_puzzles_unique_verified_and_hard_double_cross() -> None:
    plugin = MarbleRunPlugin()
    rng = random.Random(20261206)
    seen_hashes: set[str] = set()
    bands = {"easy": (1000, 1999), "medium": (2000, 2999), "hard": (3000, 3999)}

    for tier in ("easy", "medium", "hard"):
        lo, hi = bands[tier]
        for idx in range(1, 10):
            puzzle = plugin.generate_puzzle(
                tier, rng, idx, deadline_mono=time.monotonic() + 15.0  # type: ignore[arg-type]
            )
            assert puzzle.puzzle_hash not in seen_hashes
            seen_hashes.add(puzzle.puzzle_hash)

            vr = plugin.verify_puzzle(puzzle)
            assert vr.ok, f"{puzzle.id} failed verify_puzzle: {vr.errors}"
            assert vr.errors == []
            assert vr.unique is None

            primary = puzzle.difficulty_metrics["primary"]
            assert lo <= primary <= hi, f"{puzzle.id} primary={primary} not in {lo}..{hi}"

            # Empty board must fail
            assert not MarbleRunGame(puzzle.payload).simulate().ok

            if tier == "easy":
                assert puzzle.payload["inventory"]["cross"] == 0
                assert len(puzzle.payload["checkpoints"]) == 0
                # Zero decoys: witness places exact inventory total
                placed = sum(
                    len(tc["arguments"]["blocks"])
                    for tc in puzzle.witness["tool_calls"]
                    if tc["name"] == "place_blocks"
                )
                assert placed == sum(puzzle.payload["inventory"].values())

            if tier == "hard":
                assert puzzle.payload["max_momentum"] == 7
                assert 2 <= len(puzzle.payload["checkpoints"]) <= 3
                # Independent replay checking real W-E + N-S double traversal of a cross block
                g = MarbleRunGame(puzzle.payload)
                for tc in puzzle.witness["tool_calls"]:
                    if tc["name"] == "place_blocks":
                        items = [
                            (b["r"], b["c"], b["z"], b["kind"], b.get("rot", 0))
                            for b in tc["arguments"]["blocks"]
                        ]
                        _, err = g.place_blocks(items)
                        assert err is None
                sim = g.simulate()
                assert sim.ok
                assert len(sim.double_crossed) >= 1, f"{puzzle.id} missing double-cross!"
                assert sim.drops_count >= 4

                # Confirm directly from raw sim.path that both axes traversed on same cross
                axes_by_coord: dict[tuple[int, int, int], set[str]] = {}
                for step in sim.path:
                    blk = g.get_block(step.coord)
                    if blk is not None and blk.kind == "cross" and step.entry_face:
                        ax = "WE" if step.entry_face in ("W", "E") else "NS"
                        axes_by_coord.setdefault(step.coord, set()).add(ax)
                assert any(len(ax) == 2 for ax in axes_by_coord.values())

    assert len(seen_hashes) == 27


def test_atomic_place_blocks_stacking_replacement_and_rejection() -> None:
    plugin = MarbleRunPlugin()
    payload = {
        "rows": 3,
        "cols": 3,
        "layers": 3,
        "max_momentum": 3,
        "start": {"r": 0, "c": 0, "z": 2, "exit_face": "E"},
        "goal": {"r": 2, "c": 2, "z": 0, "entry_face": "W"},
        "obstacles": [{"r": 0, "c": 0, "z": 0}, {"r": 0, "c": 0, "z": 1}],
        "checkpoints": [],
        "inventory": _inv(straight=1, turn=1, cross=1, spacer=2),
    }
    inst = plugin.create_instance(_make_puzzle(payload))
    snap0 = copy.deepcopy(inst.snapshot())

    # 1. Floating single block rejected atomically
    out_float = inst.apply_tool_call(
        "place_blocks",
        {"blocks": [{"r": 1, "c": 1, "z": 1, "kind": "straight"}]},
        _budget(),
    )
    assert out_float.valid is False and out_float.steps_delta == 0
    assert inst.snapshot() == snap0

    # 2. Unordered vertical stacking inside one batch SUCCEEDS (z=2, z=0, z=1)
    out_stack = inst.apply_tool_call(
        "place_blocks",
        {
            "blocks": [
                {"r": 0, "c": 1, "z": 2, "kind": "straight", "rot": 180},
                {"r": 0, "c": 1, "z": 0, "kind": "spacer"},
                {"r": 0, "c": 1, "z": 1, "kind": "spacer"},
            ]
        },
        _budget(),
    )
    assert out_stack.valid is True and out_stack.steps_delta == 3
    snap_after_stack = copy.deepcopy(inst.snapshot())
    assert snap_after_stack["state"]["inventory_remaining"]["spacer"] == 0
    assert snap_after_stack["state"]["inventory_remaining"]["straight"] == 0

    # 3. No-op placement (straight rot=0 equals canonical rot=180)
    out_noop = inst.apply_tool_call(
        "place_blocks",
        {"blocks": [{"r": 0, "c": 1, "z": 2, "kind": "straight", "rot": 0}]},
        _budget(steps=0),
    )
    assert out_noop.valid is True and out_noop.steps_delta == 0

    # 4. In-place replacement refunds old block & deducts new block
    out_rep = inst.apply_tool_call(
        "place_blocks",
        {"blocks": [{"r": 0, "c": 1, "z": 2, "kind": "turn", "rot": 90}]},
        _budget(),
    )
    assert out_rep.valid is True and out_rep.steps_delta == 1
    inv_now = inst.snapshot()["state"]["inventory_remaining"]
    assert inv_now["straight"] == 1 and inv_now["turn"] == 0

    # 5. Simultaneous swap across two cells when both spare counts are 0
    out_add = inst.apply_tool_call(
        "place_blocks",
        {"blocks": [{"r": 1, "c": 0, "z": 0, "kind": "straight", "rot": 0}]},
        _budget(),
    )
    assert out_add.valid is True
    assert inst.snapshot()["state"]["inventory_remaining"]["straight"] == 0
    assert inst.snapshot()["state"]["inventory_remaining"]["turn"] == 0
    out_swap = inst.apply_tool_call(
        "place_blocks",
        {
            "blocks": [
                {"r": 0, "c": 1, "z": 2, "kind": "straight", "rot": 0},
                {"r": 1, "c": 0, "z": 0, "kind": "turn", "rot": 180},
            ]
        },
        _budget(),
    )
    assert out_swap.valid is True and out_swap.steps_delta == 2

    # 6. Exhaustive atomic rejections
    before = copy.deepcopy(inst.snapshot())
    bad_calls: list[tuple[dict[str, Any], StepBudget]] = [
        ({"blocks": []}, _budget()),
        ({"blocks": [{"r": True, "c": 0, "z": 0, "kind": "cross"}]}, _budget()),
        ({"blocks": [{"r": 2, "c": False, "z": 0, "kind": "cross"}]}, _budget()),
        ({"blocks": [{"r": 2, "c": 0, "z": False, "kind": "cross"}]}, _budget()),
        ({"blocks": [{"r": 2, "c": 0, "z": 0, "kind": "cross", "rot": False}]}, _budget()),
        ({"blocks": [{"r": 2, "c": 0, "z": 0, "kind": "invalid_kind"}]}, _budget()),
        ({"blocks": [{"r": 2, "c": 0, "z": 0, "kind": "cross", "rot": 45}]}, _budget()),
        ({"blocks": [{"r": 3, "c": 0, "z": 0, "kind": "cross"}]}, _budget()),
        ({"blocks": [{"r": 0, "c": 0, "z": 2, "kind": "cross"}]}, _budget()),  # start
        ({"blocks": [{"r": 2, "c": 2, "z": 0, "kind": "cross"}]}, _budget()),  # goal
        ({"blocks": [{"r": 0, "c": 0, "z": 0, "kind": "cross"}]}, _budget()),  # obstacle
        (
            {
                "blocks": [
                    {"r": 2, "c": 0, "z": 0, "kind": "cross"},
                    {"r": 2, "c": 0, "z": 0, "kind": "cross"},
                ]
            },
            _budget(),
        ),  # duplicate
        ({"blocks": [{"r": 2, "c": 0, "z": 0, "kind": "spacer"}]}, _budget()),  # out of stock
        (
            {"blocks": [{"r": 2, "c": 0, "z": 0, "kind": "cross", "extra": 1}]},
            _budget(),
        ),
        ({"blocks": [{"r": 2, "c": 0, "z": 0, "kind": "cross"}], "extra": 1}, _budget()),
        ({"blocks": [{"r": 2, "c": 0, "z": 0, "kind": "cross"}]}, _budget(steps=0)),
        (
            {
                "blocks": [
                    {"r": 2, "c": 0, "z": 0, "kind": "cross"},
                    {"r": 1, "c": 0, "z": 0, "kind": "turn", "rot": 0},
                ]
            },
            _budget(batch=1),
        ),
    ]
    for args, bud in bad_calls:
        out = inst.apply_tool_call("place_blocks", args, bud)
        assert out.valid is False, f"Expected rejection for {args}"
        assert out.steps_delta == 0
        assert inst.snapshot() == before


def test_atomic_remove_blocks_support_and_validation() -> None:
    plugin = MarbleRunPlugin()
    payload = {
        "rows": 3,
        "cols": 3,
        "layers": 3,
        "max_momentum": 3,
        "start": {"r": 0, "c": 0, "z": 2, "exit_face": "E"},
        "goal": {"r": 2, "c": 2, "z": 0, "entry_face": "W"},
        "obstacles": [{"r": 0, "c": 0, "z": 0}, {"r": 0, "c": 0, "z": 1}],
        "checkpoints": [],
        "inventory": _inv(straight=1, spacer=2),
    }
    inst = plugin.create_instance(_make_puzzle(payload))
    inst.apply_tool_call(
        "place_blocks",
        {
            "blocks": [
                {"r": 1, "c": 1, "z": 0, "kind": "spacer"},
                {"r": 1, "c": 1, "z": 1, "kind": "spacer"},
                {"r": 1, "c": 1, "z": 2, "kind": "straight"},
            ]
        },
        _budget(),
    )
    snap_full = copy.deepcopy(inst.snapshot())

    # Removing z=0 or z=1 alone leaves upper floating -> reject atomically
    for z in (0, 1):
        out = inst.apply_tool_call(
            "remove_blocks", {"cells": [{"r": 1, "c": 1, "z": z}]}, _budget()
        )
        assert out.valid is False and out.steps_delta == 0
        assert inst.snapshot() == snap_full

    # Invalid remove_blocks cases
    for args, bud in (
        ({"cells": []}, _budget()),
        ({"cells": [{"r": True, "c": 1, "z": 2}]}, _budget()),
        ({"cells": [{"r": 5, "c": 1, "z": 2}]}, _budget()),
        ({"cells": [{"r": 0, "c": 0, "z": 2}]}, _budget()),  # start
        ({"cells": [{"r": 0, "c": 0, "z": 0}]}, _budget()),  # obstacle
        ({"cells": [{"r": 2, "c": 2, "z": 0}]}, _budget()),  # goal
        ({"cells": [{"r": 2, "c": 0, "z": 0}]}, _budget()),  # empty
        (
            {"cells": [{"r": 1, "c": 1, "z": 2}, {"r": 1, "c": 1, "z": 2}]},
            _budget(),
        ),
        (
            {"cells": [{"r": 1, "c": 1, "z": 1}, {"r": 1, "c": 1, "z": 2}]},
            _budget(steps=1),
        ),
    ):
        out = inst.apply_tool_call("remove_blocks", args, bud)
        assert out.valid is False and out.steps_delta == 0
        assert inst.snapshot() == snap_full

    # Removing lower + upper together (unordered: z=1 before z=2) succeeds
    out_ok = inst.apply_tool_call(
        "remove_blocks",
        {"cells": [{"r": 1, "c": 1, "z": 1}, {"r": 1, "c": 1, "z": 2}]},
        _budget(),
    )
    assert out_ok.valid is True and out_ok.steps_delta == 2
    assert inst.snapshot()["state"]["inventory_remaining"] == _inv(straight=1, spacer=1)


def test_simulate_frames_cap_and_synthetic_over_32_nodes() -> None:
    plugin = MarbleRunPlugin()
    # Build a synthetic 2-layer 2x22 track with > 40 nodes:
    # z=1: start (0,0,1) exit=E -> 19 straights -> (0,20,1) turn W->S -> (1,20,1) drop N->B
    # z=0: (1,20,0) ramp T->W -> 19 straights (with 1 cross & 1 checkpoint) -> (1,0,0) goal entry=E
    cols = 22
    payload = {
        "rows": 2,
        "cols": cols,
        "layers": 2,
        "max_momentum": 30,
        "start": {"r": 0, "c": 0, "z": 1, "exit_face": "E"},
        "goal": {"r": 1, "c": 0, "z": 0, "entry_face": "E"},
        "obstacles": [{"r": 0, "c": 0, "z": 0}],
        "checkpoints": [{"r": 1, "c": 10, "z": 0}],
        "inventory": _inv(straight=37, turn=1, drop=1, ramp=1, cross=1, spacer=20),
    }
    inst = plugin.create_instance(_make_puzzle(payload, tier="hard"))
    blocks: list[dict[str, Any]] = []
    # Ground supports under z=1 row 0
    for c in range(1, 21):
        blocks.append({"r": 0, "c": c, "z": 0, "kind": "spacer"})
    # z=0 return track row 1
    blocks.append({"r": 1, "c": 20, "z": 0, "kind": "ramp", "rot": 180})
    for c in range(1, 20):
        kind = "cross" if c == 12 else "straight"
        blocks.append({"r": 1, "c": c, "z": 0, "kind": kind, "rot": 0})
    # z=1 top track
    for c in range(1, 20):
        blocks.append({"r": 0, "c": c, "z": 1, "kind": "straight", "rot": 0})
    blocks.append({"r": 0, "c": 20, "z": 1, "kind": "turn", "rot": 180})
    blocks.append({"r": 1, "c": 20, "z": 1, "kind": "drop", "rot": 90})

    for offset in range(0, len(blocks), 40):
        out_p = inst.apply_tool_call(
            "place_blocks",
            {"blocks": blocks[offset : offset + 40]},
            _budget(steps=200, batch=48),
        )
        assert out_p.valid is True

    # Reject simulate when remaining_steps == 0
    out_nobud = inst.apply_tool_call("simulate", {}, _budget(steps=0))
    assert out_nobud.valid is False and out_nobud.steps_delta == 0

    # Reject simulate with unexpected arg
    out_extra = inst.apply_tool_call("simulate", {"fast": True}, _budget())
    assert out_extra.valid is False and out_extra.steps_delta == 0

    out_sim = inst.apply_tool_call("simulate", {}, _budget())
    assert out_sim.valid is True
    assert out_sim.steps_delta == 1
    assert out_sim.terminal == TerminalReason.SOLVED
    raw_path = out_sim.frames[-1]["state"]["last_sim"]["path"]
    assert len(raw_path) == 43  # > 32 nodes!
    assert 1 <= len(out_sim.frames) <= MAX_SIM_FRAMES
    assert len(out_sim.frames) == MAX_SIM_FRAMES

    sampled_coords = {
        (
            int(f["state"]["ball_pos"]["y"]),
            int(f["state"]["ball_pos"]["x"]),
            int(f["state"]["ball_pos"]["z"]),
        )
        for f in out_sim.frames
    }
    # Start, turn, drop, ramp, cross, checkpoint, and goal MUST all be preserved!
    for must_coord in (
        (0, 0, 1),  # start
        (0, 20, 1),  # turn
        (1, 20, 1),  # drop
        (1, 20, 0),  # ramp
        (1, 12, 0),  # cross
        (1, 10, 0),  # checkpoint
        (1, 0, 0),  # goal
    ):
        assert must_coord in sampled_coords, f"Missing key frame coordinate {must_coord}"

    assert out_sim.frames[0]["state"]["ball_pos"]["progress"] == 0.0
    assert out_sim.frames[-1]["state"]["ball_pos"]["progress"] == 1.0
    assert out_sim.frames[-1]["anim_hint"]["type"] == "solved"
    assert out_sim.frames[-1]["meta"]["solved"] is True
    assert out_sim.frames[0]["meta"]["solved"] is False

    # Synthetic >32 KEY-node path (all turns in a zigzag): still strictly <= 32 frames!
    zig_payload = {
        "rows": 2,
        "cols": 20,
        "layers": 1,
        "max_momentum": 50,
        "start": {"r": 0, "c": 0, "z": 0, "exit_face": "E"},
        "goal": {"r": 0, "c": 19, "z": 0, "entry_face": "W"},
        "obstacles": [],
        "checkpoints": [],
        "inventory": _inv(turn=36),
    }
    zig_inst = plugin.create_instance(_make_puzzle(zig_payload, tier="hard"))
    zig_blocks: list[dict[str, Any]] = []
    # 18 columns of 2x1 vertical zigzag: c=1 (W->S, N->E), c=2 (W->N, S->E), ...
    for c in range(1, 19):
        if c % 2 == 1:
            zig_blocks.append({"r": 0, "c": c, "z": 0, "kind": "turn", "rot": 180})  # W->S
            zig_blocks.append({"r": 1, "c": c, "z": 0, "kind": "turn", "rot": 0})  # N->E
        else:
            zig_blocks.append({"r": 1, "c": c, "z": 0, "kind": "turn", "rot": 270})  # W->N
            zig_blocks.append({"r": 0, "c": c, "z": 0, "kind": "turn", "rot": 90})  # S->E
    assert zig_inst.apply_tool_call("place_blocks", {"blocks": zig_blocks}, _budget()).valid
    zig_out = zig_inst.apply_tool_call("simulate", {}, _budget())
    assert zig_out.terminal == TerminalReason.SOLVED
    assert len(zig_out.frames[-1]["state"]["last_sim"]["path"]) == 38
    assert len(zig_out.frames) == MAX_SIM_FRAMES
    assert zig_out.frames[0]["state"]["ball_pos"]["progress"] == 0.0
    assert zig_out.frames[-1]["state"]["ball_pos"]["progress"] == 1.0


def test_clear_board_and_tool_names() -> None:
    plugin = MarbleRunPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(19), 1)
    inst = plugin.create_instance(puzzle)

    tool_names = {t["name"] for t in inst.tools()}
    assert tool_names == {"place_blocks", "remove_blocks", "simulate", "clear_board"}
    assert "reset" not in tool_names
    assert "restart" not in tool_names

    # Empty board clear_board -> valid=True, steps_delta=0, chance_reset=False
    out_empty = inst.apply_tool_call("clear_board", {}, _budget(steps=0))
    assert out_empty.valid is True
    assert out_empty.steps_delta == 0
    assert out_empty.chance_reset is False

    # Place witness blocks then clear_board
    first_place = puzzle.witness["tool_calls"][0]
    out_p = inst.apply_tool_call(first_place["name"], first_place["arguments"], _budget())
    assert out_p.valid is True and out_p.steps_delta > 0

    # Reject with remaining_steps=0 when non-empty
    out_no_step = inst.apply_tool_call("clear_board", {}, _budget(steps=0))
    assert out_no_step.valid is False and out_no_step.steps_delta == 0

    # Clear succeeds with steps_delta=1 and chance_reset=False
    out_clr = inst.apply_tool_call("clear_board", {}, _budget())
    assert out_clr.valid is True
    assert out_clr.steps_delta == 1
    assert out_clr.chance_reset is False
    snap = inst.snapshot()
    assert snap["state"]["blocks"] == []
    assert snap["state"]["inventory_remaining"] == puzzle.payload["inventory"]
    assert snap["meta"]["placed_count"] == 0


def test_prompt_anonymization_across_all_llm_surfaces() -> None:
    plugin = MarbleRunPlugin()
    code = game_prompt_code("marble_run")
    assert code == "game19"
    other_codes_re = re.compile(
        r"\b(?:"
        + "|".join(re.escape(v) for k, v in GAME_PROMPT_CODES.items() if k != "marble_run")
        + r")\b"
    )

    def _check(blob: str, puzzle_id: str, surface: str) -> None:
        assert puzzle_id.lower() not in blob.lower(), f"{surface} leaked puzzle.id"
        m = _FORBIDDEN_RE.search(blob)
        assert m is None, f"{surface} leaked forbidden term {m.group(0)!r}"
        assert not other_codes_re.search(blob), f"{surface} mentioned another game code"

    rng = random.Random(555)
    for tier in ("easy", "medium", "hard"):
        puzzle = plugin.generate_puzzle(tier, rng, 1)  # type: ignore[arg-type]
        inst = plugin.create_instance(puzzle)
        sp = inst.system_prompt()
        im = inst.initial_message()
        asc = inst.render_ascii()
        tools_json = json.dumps(inst.tools(), ensure_ascii=False)

        assert re.search(r"\bgame19\b", sp)
        assert re.search(r"\bgame19\b", im)
        for surface, blob in (
            ("system_prompt", sp),
            ("initial_message", im),
            ("render_ascii", asc),
            ("tools", tools_json),
        ):
            _check(blob, puzzle.id, f"{tier}:{surface}")

        # Runtime invalid, empty-sim fail, clear_board, and witness SOLVED feedback
        err_unknown = inst.apply_tool_call("__bad__", {}, _budget())
        _check(err_unknown.feedback, puzzle.id, f"{tier}:unknown_tool")

        err_bad = inst.apply_tool_call(
            "place_blocks", {"blocks": [{"r": 0, "c": 0, "z": 0, "kind": "nope"}]}, _budget()
        )
        _check(err_bad.feedback, puzzle.id, f"{tier}:invalid_place")

        fail_sim = inst.apply_tool_call("simulate", {}, _budget())
        _check(fail_sim.feedback, puzzle.id, f"{tier}:fail_sim")

        clr = inst.apply_tool_call("clear_board", {}, _budget())
        _check(clr.feedback, puzzle.id, f"{tier}:clear_board")

        for tc in puzzle.witness["tool_calls"]:
            out = inst.apply_tool_call(tc["name"], tc["arguments"], _budget())
            _check(out.feedback, puzzle.id, f"{tier}:witness:{tc['name']}")
        assert out.terminal == TerminalReason.SOLVED


def test_ascii_snapshot_payload_validation_and_deadline() -> None:
    payload = {
        "rows": 3,
        "cols": 5,
        "layers": 2,
        "max_momentum": 3,
        "start": {"r": 0, "c": 0, "z": 1, "exit_face": "E"},
        "goal": {"r": 2, "c": 4, "z": 0, "entry_face": "W"},
        "obstacles": [{"r": 0, "c": 0, "z": 0}],
        "checkpoints": [{"r": 2, "c": 0, "z": 0}],
        "inventory": _inv(straight=2, turn=4, drop=4, ramp=4, cross=1, spacer=1),
    }
    g = MarbleRunGame(payload)
    g.place_blocks(
        [
            (0, 1, 0, "straight", 0),
            (0, 2, 0, "straight", 90),
            (0, 3, 0, "turn", 0),
            (0, 4, 0, "turn", 90),
            (1, 0, 0, "turn", 180),
            (1, 1, 0, "turn", 270),
            (1, 2, 0, "drop", 0),
            (1, 3, 0, "drop", 90),
            (1, 4, 0, "drop", 180),
            (2, 1, 0, "drop", 270),
            (2, 2, 0, "ramp", 0),
            (2, 3, 0, "ramp", 90),
            (0, 1, 1, "ramp", 180),
            (0, 2, 1, "ramp", 270),
            (0, 3, 1, "cross", 0),
            (0, 4, 1, "spacer", 0),
        ]
    )
    asc = render_marble_run_ascii(g)
    for tok in (
        "S>E",
        "G<W",
        "OBS",
        "(*)",
        "ST-",
        "ST|",
        "TNE",
        "TES",
        "TSW",
        "TWN",
        "DWv",
        "DNv",
        "DEv",
        "DSv",
        "RvE",
        "RvS",
        "RvW",
        "RvN",
        "CRS",
        "SPC",
        " . ",
    ):
        assert tok in asc, f"Missing token {tok!r} in ASCII:\n{asc}"

    # Floating fixed start rejected by validate_payload
    bad_float_start = copy.deepcopy(payload)
    bad_float_start["obstacles"] = []
    with pytest.raises(ValueError, match="ground support"):
        validate_payload(bad_float_start)

    # Checkpoint overlapping fixed obstacle rejected
    bad_cp = copy.deepcopy(payload)
    bad_cp["checkpoints"] = [{"r": 0, "c": 0, "z": 0}]
    with pytest.raises(ValueError, match="overlaps fixed"):
        validate_payload(bad_cp)

    # Bool dimension rejected
    bad_bool = copy.deepcopy(payload)
    bad_bool["rows"] = True
    with pytest.raises(ValueError):
        validate_payload(bad_bool)

    # Expired deadline raises TimeoutError immediately
    plugin = MarbleRunPlugin()
    with pytest.raises(TimeoutError):
        plugin.generate_puzzle("easy", random.Random(1), 1, deadline_mono=time.monotonic() - 1.0)
