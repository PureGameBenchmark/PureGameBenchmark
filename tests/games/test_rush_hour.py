"""TDD tests for rush_hour (game21) fixed 8x8 whole-slide puzzle plugin."""
from __future__ import annotations

import copy
import json
import pytest

from puregamebench.core.protocol import (
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    compute_puzzle_hash,
)
from puregamebench.games.rush_hour import RushHourGame, RushHourPlugin


def _make_base_vehicles() -> list[dict[str, object]]:
    """Valid 10-vehicle 8x8 board with X at (3, 1), exit_row=3, no H blocker right of X."""
    return [
        {"id": "X", "r": 3, "c": 1, "length": 2, "orient": "H"},
        {"id": "A", "r": 0, "c": 3, "length": 3, "orient": "V"},
        {"id": "B", "r": 2, "c": 4, "length": 2, "orient": "V"},
        {"id": "C", "r": 0, "c": 7, "length": 3, "orient": "V"},
        {"id": "D", "r": 0, "c": 0, "length": 2, "orient": "H"},
        {"id": "E", "r": 1, "c": 0, "length": 2, "orient": "V"},
        {"id": "F", "r": 5, "c": 0, "length": 3, "orient": "H"},
        {"id": "G", "r": 6, "c": 2, "length": 2, "orient": "V"},
        {"id": "H", "r": 6, "c": 5, "length": 3, "orient": "H"},
        {"id": "I", "r": 4, "c": 6, "length": 2, "orient": "V"},
    ]


def _make_puzzle(vehicles: list[dict[str, object]] | None = None, tier: str = "easy") -> PuzzleSpec:
    vs = _make_base_vehicles() if vehicles is None else vehicles
    payload = {"rows": 8, "cols": 8, "exit_row": 3, "vehicles": vs}
    return PuzzleSpec(
        id=f"rush_hour-{tier}-01",
        game_id="rush_hour",
        tier=tier,  # type: ignore[arg-type]
        seed=42,
        payload=payload,
        witness={"tool_calls": []},
        puzzle_hash=compute_puzzle_hash("rush_hour", payload, "1.0"),
        difficulty_metrics={"primary": 2},
    )


def test_valid_8x8_board_loads_and_renders_ascii_with_exit_marker() -> None:
    game = RushHourGame(_make_base_vehicles())
    assert game.rows == 8
    assert game.cols == 8
    assert game.exit_row == 3
    assert game.is_solved() is False

    ascii_board = game.render_ascii()
    for i in range(8):
        assert f"r{i}" in ascii_board
        assert f"c{i}" in ascii_board
    assert "=> EXIT" in ascii_board
    row3_line = next(line for line in ascii_board.splitlines() if line.startswith("r3"))
    assert "=> EXIT" in row3_line
    assert "X(H,2)@(3,1)" in ascii_board
    assert "A(V,3)@(0,3)" in ascii_board


@pytest.mark.parametrize(
    "mutator",
    [
        lambda vs: vs[:-1],  # 9 vehicles (< 10)
        lambda vs: vs + [
            {"id": letter, "r": 7, "c": idx, "length": 1, "orient": "H"}
            for idx, letter in enumerate("JKLMNOPQRS")
        ],  # > 19 vehicles
        lambda vs: [{"id": "A", "r": 0, "c": 0, "length": 2, "orient": "H"}] + vs[1:],  # missing X
        lambda vs: [{**vs[0], "r": 2}] + vs[1:],  # X off exit row
        lambda vs: [{**vs[0], "length": 3}] + vs[1:],  # X length != 2
        lambda vs: [{**vs[0], "orient": "V"}] + vs[1:],  # X not horizontal
        lambda vs: [{**vs[0], "c": 6}] + vs[1:],  # already solved rejected on initial payload
        lambda vs: vs + [{"id": "J", "r": 3, "c": 5, "length": 2, "orient": "H"}],  # H blocker right of X on exit row
        lambda vs: vs + [{"id": "Z", "r": 7, "c": 0, "length": 2, "orient": "H"}],  # invalid ID outside A..R
        lambda vs: vs + [{"id": "J", "r": 3, "c": 2, "length": 2, "orient": "H"}],  # overlap with X
        lambda vs: [{**vs[1], "length": True}] + vs[1:],  # bool length rejected
        lambda vs: [{**vs[1], "r": 6}] + vs[1:],  # out of bounds vertical
    ],
)
def test_payload_validation_rejects_invalid_layouts(mutator) -> None:
    from puregamebench.games.rush_hour.engine import validate_payload

    vehicles = mutator(copy.deepcopy(_make_base_vehicles()))
    payload = {"rows": 8, "cols": 8, "exit_row": 3, "vehicles": vehicles}
    with pytest.raises(ValueError):
        validate_payload(payload)


def test_payload_validation_rejects_bad_dimensions_and_static_walls() -> None:
    from puregamebench.games.rush_hour.engine import validate_payload

    base = _make_base_vehicles()
    for bad in [
        {"rows": 6, "cols": 8, "exit_row": 3, "vehicles": base},
        {"rows": 8, "cols": 6, "exit_row": 3, "vehicles": base},
        {"rows": 8, "cols": 8, "exit_row": 2, "vehicles": base},
        {"rows": 8, "cols": 8, "exit_row": 3, "vehicles": base, "walls": [[0, 0]]},
    ]:
        with pytest.raises(ValueError):
            validate_payload(bad)


def test_plugin_metadata_and_default_limits() -> None:
    plugin = RushHourPlugin()
    meta = plugin.meta
    assert meta.id == "rush_hour"
    assert meta.phase == 6
    assert meta.version == "1.0.0"
    assert meta.rules_version == "1.0"
    assert meta.has_hidden_state is False

    expected = {
        "easy": (600, 60, 90, 20, 1, 3),
        "medium": (600, 100, 160, 20, 1, 3),
        "hard": (600, 160, 280, 20, 1, 3),
    }
    for tier, (dur, calls, steps, batch, chances, retries) in expected.items():
        lim = meta.default_limits[tier]  # type: ignore[index]
        assert (
            lim.max_duration_sec,
            lim.max_tool_calls,
            lim.max_steps,
            lim.max_batch_size,
            lim.max_chances,
            lim.max_empty_retries,
        ) == (dur, calls, steps, batch, chances, retries)

    inst = plugin.create_instance(_make_puzzle())
    assert inst.fixed_initial_context() is True
    assert inst.public_secret_truth() is None
    assert inst.snapshot(reveal_secret=False) == inst.snapshot(reveal_secret=True)
    tool_names = [t["name"] for t in inst.tools()]
    assert tool_names == ["move"]
    assert "restart" not in tool_names


def test_whole_slide_step_counting_and_solve_stops_batch() -> None:
    plugin = RushHourPlugin()
    inst = plugin.create_instance(_make_puzzle())
    budget = StepBudget(remaining_steps=90, remaining_calls=60, max_batch_size=20)

    out = inst.apply_tool_call(
        "move",
        {
            "moves": [
                {"piece": "B", "dir": "D", "steps": 2},
                {"piece": "X", "dir": "R", "steps": 5},
                {"piece": "D", "dir": "R", "steps": 1},  # must not run after SOLVED
            ]
        },
        budget,
    )
    assert out.valid is True
    assert out.steps_delta == 2  # 1 slide for B (2 cells) + 1 slide for X (5 cells)
    assert out.chance_reset is False
    assert out.terminal == TerminalReason.SOLVED
    assert len(out.frames) == 2
    assert out.frames[0]["anim_hint"]["type"] == "move"
    assert out.frames[1]["anim_hint"]["type"] == "solved"

    snap = inst.snapshot(reveal_secret=False)
    json.dumps(snap, allow_nan=False)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "rush_hour"
    assert snap["meta"] == {"total_steps": 2, "solved": True}
    d_vehicle = next(v for v in snap["state"]["vehicles"] if v["id"] == "D")
    assert (d_vehicle["r"], d_vehicle["c"]) == (0, 0)

    # Post-solve calls reject upfront with zero state/meta/anim_hint change
    before_snap = copy.deepcopy(snap)
    before_ascii = inst.render_ascii()
    post = inst.apply_tool_call("move", {"moves": [{"piece": "D", "dir": "R"}]}, budget)
    assert post.valid is False
    assert post.steps_delta == 0
    assert post.chance_reset is False
    assert post.terminal is None
    assert inst.snapshot(reveal_secret=False) == before_snap
    assert inst.render_ascii() == before_ascii


def test_off_axis_move_rejects_entire_batch_upfront() -> None:
    plugin = RushHourPlugin()
    inst = plugin.create_instance(_make_puzzle())
    budget = StepBudget(remaining_steps=90, remaining_calls=60, max_batch_size=20)
    before_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    before_ascii = inst.render_ascii()

    # First move is valid, second move is off-axis (X is H, dir U)
    out = inst.apply_tool_call(
        "move",
        {
            "moves": [
                {"piece": "B", "dir": "D", "steps": 2},
                {"piece": "X", "dir": "U", "steps": 1},
            ]
        },
        budget,
    )
    assert out.valid is False
    assert out.steps_delta == 0
    assert out.chance_reset is False
    assert out.terminal is None
    assert inst.snapshot(reveal_secret=False) == before_snap
    assert inst.render_ascii() == before_ascii


def test_dynamic_collision_halts_batch_and_preserves_prior_slides() -> None:
    plugin = RushHourPlugin()
    inst = plugin.create_instance(_make_puzzle())
    budget = StepBudget(remaining_steps=90, remaining_calls=60, max_batch_size=20)

    # Slide 1 (D R 1) succeeds; slide 2 (X R 4) collides with B at (3,4) -> no jump / no partial move
    out = inst.apply_tool_call(
        "move",
        {
            "moves": [
                {"piece": "D", "dir": "R", "steps": 1},
                {"piece": "X", "dir": "R", "steps": 4},
                {"piece": "B", "dir": "D", "steps": 2},
            ]
        },
        budget,
    )
    assert out.valid is False
    assert out.steps_delta == 1
    assert out.chance_reset is False
    assert out.terminal is None
    assert len(out.frames) == 1
    vehicles = {v["id"]: v for v in inst.snapshot()["state"]["vehicles"]}
    assert (vehicles["D"]["r"], vehicles["D"]["c"]) == (0, 1)
    assert (vehicles["X"]["r"], vehicles["X"]["c"]) == (3, 1)
    assert (vehicles["B"]["r"], vehicles["B"]["c"]) == (2, 4)

    # When executed_slides == 0 on collision or OOB, snapshot stays byte-for-byte unchanged
    before_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    before_ascii = inst.render_ascii()
    out0 = inst.apply_tool_call("move", {"moves": [{"piece": "X", "dir": "L", "steps": 2}]}, budget)
    assert out0.valid is False
    assert out0.steps_delta == 0
    assert inst.snapshot(reveal_secret=False) == before_snap
    assert inst.render_ascii() == before_ascii


def test_step_budget_cap_and_zero_remaining_rejection() -> None:
    plugin = RushHourPlugin()
    inst = plugin.create_instance(_make_puzzle())
    before_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    before_ascii = inst.render_ascii()

    zero_budget = StepBudget(remaining_steps=0, remaining_calls=10, max_batch_size=20)
    rejected = inst.apply_tool_call("move", {"moves": [{"piece": "B", "dir": "D", "steps": 2}]}, zero_budget)
    assert rejected.valid is False
    assert rejected.steps_delta == 0
    assert rejected.chance_reset is False
    assert rejected.terminal is None
    assert inst.snapshot(reveal_secret=False) == before_snap
    assert inst.render_ascii() == before_ascii

    one_step_budget = StepBudget(remaining_steps=1, remaining_calls=10, max_batch_size=20)
    capped = inst.apply_tool_call(
        "move",
        {
            "moves": [
                {"piece": "B", "dir": "D", "steps": 2},
                {"piece": "X", "dir": "R", "steps": 5},
            ]
        },
        one_step_budget,
    )
    assert capped.valid is True
    assert capped.steps_delta == 1
    assert capped.chance_reset is False
    assert capped.terminal is None
    vehicles = {v["id"]: v for v in inst.snapshot()["state"]["vehicles"]}
    assert (vehicles["B"]["r"], vehicles["B"]["c"]) == (4, 4)
    assert (vehicles["X"]["r"], vehicles["X"]["c"]) == (3, 1)


@pytest.mark.parametrize(
    "tool_name,args",
    [
        ("restart", {}),
        ("move", "not-a-dict"),
        ("move", {"moves": [], "extra": 1}),
        ("move", {"moves": []}),
        ("move", {"moves": [{"piece": "B", "dir": "D"}] * 21}),
        ("move", {"moves": [{"piece": "B", "dir": "D", "steps": True}]}),
        ("move", {"moves": [{"piece": "B", "dir": "D", "steps": 0}]}),
        ("move", {"moves": [{"piece": "B", "dir": "D", "steps": 1.5}]}),
        ("move", {"moves": [{"piece": "Q", "dir": "D"}]}),
        ("move", {"moves": [{"piece": "B", "dir": "NE"}]}),
        ("move", {"moves": [{"piece": "B", "dir": "D", "extra": 1}]}),
    ],
)
def test_upfront_schema_errors_leave_snapshot_unchanged(tool_name, args) -> None:
    plugin = RushHourPlugin()
    inst = plugin.create_instance(_make_puzzle())
    budget = StepBudget(remaining_steps=90, remaining_calls=60, max_batch_size=20)
    before_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    before_ascii = inst.render_ascii()

    out = inst.apply_tool_call(tool_name, args, budget)  # type: ignore[arg-type]
    assert out.valid is False
    assert out.steps_delta == 0
    assert out.chance_reset is False
    assert out.terminal is None
    assert inst.snapshot(reveal_secret=False) == before_snap
    assert inst.render_ascii() == before_ascii


def test_verify_puzzle_accepts_optimal_and_rejects_wrong_primary() -> None:
    plugin = RushHourPlugin()
    base = _make_base_vehicles()
    # Optimal solution for _make_base_vehicles is 2 slides (B D 2, X R 5).
    # Create a puzzle in easy with tampered primary=15 to confirm verify_puzzle catches mismatch.
    payload = {"rows": 8, "cols": 8, "exit_row": 3, "vehicles": base}
    bad_puzzle = PuzzleSpec(
        id="rush_hour-easy-01",
        game_id="rush_hour",
        tier="easy",
        seed=1,
        payload=payload,
        witness={
            "tool_calls": [
                {
                    "name": "move",
                    "arguments": {
                        "moves": [
                            {"piece": "B", "dir": "D", "steps": 2},
                            {"piece": "X", "dir": "R", "steps": 5},
                        ]
                    },
                }
            ]
        },
        puzzle_hash=compute_puzzle_hash("rush_hour", payload, "1.0"),
        difficulty_metrics={"primary": 15},
    )
    vr = plugin.verify_puzzle(bad_puzzle)
    assert vr.ok is False
    assert vr.errors


def test_generate_puzzle_respects_expired_deadline_mono() -> None:
    import random
    import time

    plugin = RushHourPlugin()
    with pytest.raises(TimeoutError):
        plugin.generate_puzzle(
            "easy", random.Random(7), 1, deadline_mono=time.monotonic() - 1.0
        )


def test_plugin_contract_and_5x5x5_monotonic_generation() -> None:
    import random
    import time
    from tests.games.contract import assert_plugin_contract
    from puregamebench.suites.loader import check_monotonic_tiers

    plugin = RushHourPlugin()
    assert_plugin_contract(plugin, seed=101, timeout_per_puzzle=15.0)

    primaries: dict[str, list[float]] = {"easy": [], "medium": [], "hard": []}
    bands = {"easy": (14, 22), "medium": (25, 38), "hard": (42, 70)}
    counts = {"easy": (10, 13), "medium": (13, 16), "hard": (15, 19)}

    for tier_idx, tier in enumerate(("easy", "medium", "hard")):
        lo, hi = bands[tier]
        v_lo, v_hi = counts[tier]
        for idx in range(1, 6):
            t0 = time.monotonic()
            puzzle = plugin.generate_puzzle(
                tier,  # type: ignore[arg-type]
                random.Random(20261225 + tier_idx * 100 + idx),
                idx,
                deadline_mono=t0 + 15.0,
            )
            elapsed = time.monotonic() - t0
            assert elapsed <= 15.0, f"{tier}-{idx:02d} took {elapsed:.2f}s > 15s"

            vr = plugin.verify_puzzle(puzzle)
            assert vr.ok, f"{puzzle.id} verify failed: {vr.errors}"

            primary = puzzle.difficulty_metrics["primary"]
            assert lo <= primary <= hi, f"{puzzle.id} primary={primary} not in {lo}..{hi}"
            v_count = len(puzzle.payload["vehicles"])
            assert v_lo <= v_count <= v_hi, f"{puzzle.id} vehicles={v_count} not in {v_lo}..{v_hi}"
            primaries[tier].append(float(primary))

            # Witness chunk size <= 20
            for tc in puzzle.witness["tool_calls"]:
                assert 1 <= len(tc["arguments"]["moves"]) <= 20

    assert not check_monotonic_tiers("rush_hour", primaries)  # type: ignore[arg-type]


def test_rush_hour_model_surfaces_anonymized_for_game21() -> None:
    import random
    import re
    import time

    forbidden = re.compile(
        r"(?:"
        r"rush[\s_-]*hour|thinkfun|\btraffic\b|\bparking\b|red\s*car|\bcars?\b|\btrucks?\b|"
        r"klotski|atomix|baba|hempuli|molecules?|puregamebench|"
        r"\bgame(?:[1-9]|1[0-9]|20|22)\b"
        r")",
        re.IGNORECASE,
    )
    plugin = RushHourPlugin()
    puzzle = plugin.generate_puzzle(
        "easy", random.Random(303), 1, deadline_mono=time.monotonic() + 15.0
    )
    inst = plugin.create_instance(puzzle)
    surfaces = [
        ("system_prompt", inst.system_prompt()),
        ("initial_message", inst.initial_message()),
        ("render_ascii", inst.render_ascii()),
        ("tools", json.dumps(inst.tools())),
    ]
    budget = StepBudget(remaining_steps=90, remaining_calls=60, max_batch_size=20)
    surfaces.append(("invalid_tool", inst.apply_tool_call("__bad__", {}, budget).feedback))
    surfaces.append(
        ("off_axis", inst.apply_tool_call("move", {"moves": [{"piece": "X", "dir": "U"}]}, budget).feedback)
    )
    for tc in puzzle.witness["tool_calls"]:
        out = inst.apply_tool_call(tc["name"], tc["arguments"], budget)
        surfaces.append(("witness_feedback", out.feedback))

    for name, text in surfaces:
        assert puzzle.id.lower() not in text.lower(), f"{name} leaked puzzle.id"
        match = forbidden.search(text)
        assert match is None, f"{name} leaked forbidden term {match.group(0)!r}"


def test_batch_size_cap_respects_zero_budget_max_batch_size() -> None:
    plugin = RushHourPlugin()
    inst = plugin.create_instance(_make_puzzle())
    before_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    before_ascii = inst.render_ascii()

    out = inst.apply_tool_call(
        "move",
        {"moves": [{"piece": "B", "dir": "D", "steps": 2}]},
        StepBudget(remaining_steps=90, remaining_calls=60, max_batch_size=0),
    )
    assert out.valid is False
    assert out.steps_delta == 0
    assert out.chance_reset is False
    assert out.terminal is None
    assert inst.snapshot(reveal_secret=False) == before_snap
    assert inst.render_ascii() == before_ascii
