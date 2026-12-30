"""Behavioral and contract tests for the atomix (game20) plugin."""
from __future__ import annotations

import pytest

from puregamebench.games.atomix.engine import (
    AtomixGame,
    compute_matched_count,
    solve_optimal,
    validate_payload,
)


def _linear_payload() -> dict:
    """7x7 room with a 3-piece linear target: B[E] - A[E,W] - B[W]."""
    return {
        "rows": 7,
        "cols": 7,
        "walls": [
            "#######",
            "#.....#",
            "#.....#",
            "#..#..#",
            "#.....#",
            "#.....#",
            "#######",
        ],
        "pieces": [
            {"id": "P1", "kind": "B", "bonds": "E", "r": 1, "c": 1},
            {"id": "P2", "kind": "A", "bonds": "EW", "r": 2, "c": 3},
            {"id": "P3", "kind": "B", "bonds": "W", "r": 5, "c": 5},
        ],
        "target": [
            {"kind": "B", "bonds": "E", "dr": 0, "dc": 0},
            {"kind": "A", "bonds": "EW", "dr": 0, "dc": 1},
            {"kind": "B", "bonds": "W", "dr": 0, "dc": 2},
        ],
    }


def test_validate_payload_accepts_valid_linear_board() -> None:
    assert validate_payload(_linear_payload()) == []


@pytest.mark.parametrize(
    "mutator, expected_substr",
    [
        (lambda p: p["walls"].__setitem__(0, "######."), "perimeter"),
        (lambda p: p["pieces"][0].__setitem__("kind", "Z"), "kind"),
        (lambda p: p["pieces"][0].__setitem__("bonds", "WE"), "bonds"),
        (lambda p: p["pieces"][1].__setitem__("bonds", "WE"), "bonds"),
        (lambda p: p["pieces"][0].__setitem__("id", "P9"), "id"),
        (lambda p: p["pieces"][0].update({"r": 3, "c": 3}), "floor"),
        (lambda p: p["pieces"][1].update({"r": 1, "c": 1}), "duplicate"),
        (lambda p: p["target"][0].__setitem__("dc", 1), "normalized"),
        (lambda p: p["target"][1].__setitem__("bonds", "E"), "reciprocal"),
        (lambda p: p["target"][2].__setitem__("dc", 5), "connected"),
        (lambda p: p["pieces"][0].__setitem__("kind", "C"), "multiset"),
    ],
)
def test_validate_payload_rejects_invalid_invariants(mutator, expected_substr: str) -> None:
    payload = _linear_payload()
    mutator(payload)
    errors = validate_payload(payload)
    assert errors, f"Expected validation error containing {expected_substr!r}"
    assert any(expected_substr in e.lower() for e in errors), errors


def test_slide_stops_at_wall_and_other_piece_and_detects_blocked() -> None:
    game = AtomixGame(_linear_payload())
    # P1 at (1, 1) slides right across open floor until outer wall at c=6 -> lands (1, 5)
    res = game.slide("P1", "R")
    assert res.moved is True
    assert res.from_pos == (1, 1)
    assert res.to_pos == (1, 5)
    assert res.obstacle is None

    # Sliding right again is immediately blocked by wall
    blocked_wall = game.slide("P1", "R")
    assert blocked_wall.moved is False
    assert blocked_wall.obstacle == "wall"

    # P2 at (2, 3) sliding down is immediately blocked by interior wall at (3, 3)
    blocked_pillar = game.slide("P2", "D")
    assert blocked_pillar.moved is False
    assert blocked_pillar.obstacle == "wall"

    # Slide P1 left to (1, 1), then slide P2 up to (1, 3), then P1 right stops at P2 -> (1, 2)
    assert game.slide("P1", "L").to_pos == (1, 1)
    assert game.slide("P2", "U").to_pos == (1, 3)
    stopped_by_piece = game.slide("P1", "R")
    assert stopped_by_piece.moved is True
    assert stopped_by_piece.to_pos == (1, 2)
    blocked_piece = game.slide("P1", "R")
    assert blocked_piece.moved is False
    assert blocked_piece.obstacle == "P2"


def test_win_check_is_translation_invariant_orientation_fixed_and_interchangeable() -> None:
    # Identical leaf pair: B[E] - B[W] (2 pieces, interchangeable if another B[E] exists).
    # Use 4-piece symmetric chain: B[E] - A[EW] - A[EW] - B[W]
    payload = {
        "rows": 7,
        "cols": 7,
        "walls": [
            "#######",
            "#.....#",
            "#.....#",
            "#.....#",
            "#.....#",
            "#.....#",
            "#######",
        ],
        # Place swapped A[EW] pieces P2/P3 at row 4, col 1..4 (translated from origin)
        "pieces": [
            {"id": "P1", "kind": "B", "bonds": "E", "r": 4, "c": 1},
            {"id": "P2", "kind": "A", "bonds": "EW", "r": 4, "c": 3},
            {"id": "P3", "kind": "A", "bonds": "EW", "r": 4, "c": 2},
            {"id": "P4", "kind": "B", "bonds": "W", "r": 4, "c": 4},
        ],
        "target": [
            {"kind": "B", "bonds": "E", "dr": 0, "dc": 0},
            {"kind": "A", "bonds": "EW", "dr": 0, "dc": 1},
            {"kind": "A", "bonds": "EW", "dr": 0, "dc": 2},
            {"kind": "B", "bonds": "W", "dr": 0, "dc": 3},
        ],
    }
    game = AtomixGame(payload)
    assert game.is_solved() is True
    assert game.matched_count() == 4

    # 90-degree rotated layout with identical (kind, bonds) must NOT solve
    rotated = {
        "rows": 7,
        "cols": 7,
        "walls": payload["walls"],
        "pieces": [
            {"id": "P1", "kind": "B", "bonds": "E", "r": 1, "c": 2},
            {"id": "P2", "kind": "A", "bonds": "EW", "r": 2, "c": 2},
            {"id": "P3", "kind": "A", "bonds": "EW", "r": 3, "c": 2},
            {"id": "P4", "kind": "B", "bonds": "W", "r": 4, "c": 2},
        ],
        "target": payload["target"],
    }
    rot_game = AtomixGame(rotated)
    assert rot_game.is_solved() is False
    # At best 1 piece aligns on any valid horizontal floor translation
    assert rot_game.matched_count() == 1


def test_matched_count_ignores_translations_overlapping_walls() -> None:
    payload = _linear_payload()
    # Target is width 3 horizontal. If P1 (B,E) sits at (3, 1), anchor (3, 1) hits wall at (3, 3)
    # so anchor (3, 1) is NOT a valid floor translation and cannot contribute.
    payload["pieces"] = [
        {"id": "P1", "kind": "B", "bonds": "E", "r": 3, "c": 1},
        {"id": "P2", "kind": "A", "bonds": "EW", "r": 3, "c": 2},
        {"id": "P3", "kind": "B", "bonds": "W", "r": 5, "c": 5},
    ]
    # Anchor (5, 3) covers (5,3),(5,4),(5,5) all floor -> matches P3 (1).
    # Anchor (3, 1) hits pillar at (3,3) -> invalid! So max valid matched_count == 1.
    assert compute_matched_count(payload["walls"], payload["pieces"], payload["target"]) == 1


def test_solve_optimal_finds_exact_shortest_slide_sequence() -> None:
    # 2-piece horizontal assembly B[E] - B[W] in a 5x6 corridor with stopper pillars
    payload = {
        "rows": 5,
        "cols": 6,
        "walls": [
            "######",
            "#....#",
            "#.#..#",
            "#....#",
            "######",
        ],
        "pieces": [
            {"id": "P1", "kind": "B", "bonds": "E", "r": 1, "c": 1},
            {"id": "P2", "kind": "B", "bonds": "W", "r": 3, "c": 4},
        ],
        "target": [
            {"kind": "B", "bonds": "E", "dr": 0, "dc": 0},
            {"kind": "B", "bonds": "W", "dr": 0, "dc": 1},
        ],
    }
    # P1: R -> (1, 4), P2: U -> (2, 4)? Wait: P1 R -> (1,4), P2 U -> (2,4) not horizontal.
    # Actually: P1: D -> (1,1) no D hits (2,1) floor -> (3,1), P1: R -> (3,3) next to P2(3,4)! = 2 moves!
    sol = solve_optimal(payload)
    assert sol is not None
    assert len(sol) == 2
    game = AtomixGame(payload)
    for pid, direction in sol:
        assert game.slide(pid, direction).moved is True
    assert game.is_solved() is True


def test_render_ascii_and_snapshot_shape_and_anonymization() -> None:
    import json
    import re
    from rich.console import Console
    from puregamebench.games.atomix.render import (
        atomix_to_rich,
        build_atomix_snapshot,
        render_atomix_ascii,
    )

    game = AtomixGame(_linear_payload())
    text = render_atomix_ascii(game)
    assert "##" in text
    assert ".." in text
    assert "P1" in text and "P2" in text and "P3" in text
    assert "P1: B[E] at (1, 1)" in text
    assert "P2: A[E,W] at (2, 3)" in text
    assert "P3: B[W] at (5, 5)" in text
    assert "Target Pattern" in text
    assert "Chance" not in text  # pure board state, no mutable counters
    assert not re.search(r"\b(atomix|atoms?|molecules?|chemical|water|ethanol)\b", text, re.I)

    console = Console(width=100, record=True)
    with console.capture() as cap:
        console.print(atomix_to_rich(text), end="")
    assert cap.get().strip()

    snap = build_atomix_snapshot(
        game,
        chances_used=1,
        max_chances=3,
        steps_in_chance=0,
        total_steps=0,
        solved=False,
        anim_hint={"type": "idle"},
    )
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "atomix"
    assert set(snap["state"].keys()) == {
        "rows",
        "cols",
        "walls",
        "pieces",
        "target",
        "matched_count",
        "total_pieces",
    }
    assert snap["meta"] == {
        "chances_used": 1,
        "max_chances": 3,
        "steps_in_chance": 0,
        "total_steps": 0,
        "solved": False,
    }
    assert snap["anim_hint"] == {"type": "idle"}
    json.dumps(snap, allow_nan=False)


def test_generator_tiers_determinism_and_timeout() -> None:
    import random
    import time
    from puregamebench.games.atomix.generator import ATOMIX_TIER_SPECS, generate_atomix_puzzle

    assert ATOMIX_TIER_SPECS["easy"].optimal_band == (6, 12)
    assert ATOMIX_TIER_SPECS["medium"].optimal_band == (14, 24)
    assert ATOMIX_TIER_SPECS["hard"].optimal_band == (26, 45)

    p1 = generate_atomix_puzzle(
        "easy", random.Random(42), 1, rules_version="1.0", max_batch_size=20
    )
    p2 = generate_atomix_puzzle(
        "easy", random.Random(42), 1, rules_version="1.0", max_batch_size=20
    )
    assert p1.payload == p2.payload
    assert p1.puzzle_hash == p2.puzzle_hash
    assert p1.witness == p2.witness
    assert 6 <= p1.difficulty_metrics["primary"] <= 12
    assert validate_payload(p1.payload) == []

    # Expired deadline must raise TimeoutError strictly rather than skipping candidates.
    with pytest.raises(TimeoutError):
        generate_atomix_puzzle(
            "easy",
            random.Random(42),
            1,
            rules_version="1.0",
            max_batch_size=20,
            deadline_mono=time.monotonic() - 1.0,
        )


def test_plugin_contract_and_gameplay_semantics() -> None:
    import copy
    import json
    import re
    from puregamebench.core.protocol import StepBudget, TerminalReason
    from puregamebench.games.atomix.plugin import AtomixPlugin
    from tests.games.contract import assert_plugin_contract

    plugin = AtomixPlugin()
    assert plugin.meta.id == "atomix"
    assert plugin.meta.phase == 6
    assert plugin.meta.version == "1.0.0"
    assert plugin.meta.rules_version == "1.0"
    assert plugin.meta.has_hidden_state is False

    # Verify default limits match spec
    assert (plugin.meta.default_limits["easy"].max_tool_calls, plugin.meta.default_limits["easy"].max_steps, plugin.meta.default_limits["easy"].max_chances) == (60, 80, 3)
    assert (plugin.meta.default_limits["medium"].max_tool_calls, plugin.meta.default_limits["medium"].max_steps, plugin.meta.default_limits["medium"].max_chances) == (90, 140, 3)
    assert (plugin.meta.default_limits["hard"].max_tool_calls, plugin.meta.default_limits["hard"].max_steps, plugin.meta.default_limits["hard"].max_chances) == (140, 220, 3)

    assert_plugin_contract(plugin, tiers=("easy", "medium", "hard"), seed=101, timeout_per_puzzle=15.0)


def test_instance_invalid_calls_mid_batch_block_restart_and_chance_exhaustion() -> None:
    import copy
    from puregamebench.core.protocol import PuzzleSpec, StepBudget, TerminalReason, compute_puzzle_hash
    from puregamebench.games.atomix.plugin import AtomixPlugin

    plugin = AtomixPlugin()
    payload = _linear_payload()
    puzzle = PuzzleSpec(
        id="atomix-easy-99",
        game_id="atomix",
        tier="easy",
        seed=1,
        payload=payload,
        witness={"tool_calls": []},
        puzzle_hash=compute_puzzle_hash("atomix", payload, "1.0"),
        difficulty_metrics={"primary": 6},
    )
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=80, remaining_calls=60, max_batch_size=20)
    assert inst.fixed_initial_context() is True
    assert inst.public_secret_truth() is None
    assert inst.snapshot(reveal_secret=False) == inst.snapshot(reveal_secret=True)

    before_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    before_ascii = inst.render_ascii()

    # Upfront schema/argument rejections must leave entire snapshot and ascii unchanged.
    bad_calls = [
        ("unknown", {}),
        ("slide", "not-a-dict"),
        ("slide", {"moves": [], "extra": 1}),
        ("slide", {"moves": []}),
        ("slide", {"moves": [{"piece": "P1", "dir": "R"}] * 21}),
        ("slide", {"moves": [{"piece": "P1", "dir": "R", "extra": 1}]}),
        ("slide", {"moves": [{"piece": "P9", "dir": "R"}]}),
        ("slide", {"moves": [{"piece": "P1", "dir": "X"}]}),
        ("slide", {"moves": [{"piece": "P1", "dir": "r"}]}),
        ("restart", {"unexpected": True}),
    ]
    for tool_name, args in bad_calls:
        out = inst.apply_tool_call(tool_name, args, budget)
        assert out.valid is False
        assert out.steps_delta == 0
        assert out.chance_reset is False
        assert out.terminal is None
        assert inst.snapshot(reveal_secret=False) == before_snap
        assert inst.render_ascii() == before_ascii

    # Zero-distance blocked call at index 1 leaves entire snapshot unchanged.
    blocked0 = inst.apply_tool_call("slide", {"moves": [{"piece": "P1", "dir": "U"}]}, budget)
    assert blocked0.valid is False
    assert blocked0.steps_delta == 0
    assert inst.snapshot(reveal_secret=False) == before_snap
    assert inst.render_ascii() == before_ascii
    assert "P1" in blocked0.feedback and "wall" in blocked0.feedback.lower()

    # Mid-batch block: first slide P1 R executes (1,1)->(1,5), second P1 R is blocked at index 2.
    mid = inst.apply_tool_call(
        "slide",
        {"moves": [{"piece": "P1", "dir": "R"}, {"piece": "P1", "dir": "R"}, {"piece": "P2", "dir": "L"}]},
        budget,
    )
    assert mid.valid is False
    assert mid.steps_delta == 1
    assert mid.chance_reset is False
    assert mid.terminal is None
    assert len(mid.frames) == 1
    assert mid.frames[0]["anim_hint"]["type"] == "slide"
    assert mid.frames[0]["anim_hint"]["path"] == [{"id": "P1", "from": [1, 1], "to": [1, 5]}]
    assert "2" in mid.feedback and "P1" in mid.feedback

    # Restart is idempotent on pure board state & render_ascii, increments chances_used.
    r1 = inst.apply_tool_call("restart", {}, budget)
    assert r1.valid is True
    assert r1.steps_delta == 0
    assert r1.chance_reset is True
    assert r1.frames[0]["anim_hint"]["type"] == "restart"
    assert inst.render_ascii() == before_ascii
    assert inst.snapshot(reveal_secret=False)["state"] == before_snap["state"]
    assert inst.snapshot(reveal_secret=False)["meta"]["chances_used"] == 2
    assert inst.snapshot(reveal_secret=False)["meta"]["steps_in_chance"] == 0

    # Zero remaining_steps rejects slide with snapshot unchanged.
    snap_after_restart = copy.deepcopy(inst.snapshot(reveal_secret=False))
    zero_out = inst.apply_tool_call(
        "slide",
        {"moves": [{"piece": "P1", "dir": "R"}]},
        StepBudget(remaining_steps=0, remaining_calls=50, max_batch_size=20),
    )
    assert zero_out.valid is False
    assert zero_out.steps_delta == 0
    assert inst.snapshot(reveal_secret=False) == snap_after_restart

    # Consuming remaining_steps in a batch without solving triggers automatic step-budget reset.
    exhaust = inst.apply_tool_call(
        "slide",
        {"moves": [{"piece": "P1", "dir": "R"}, {"piece": "P1", "dir": "L"}]},
        StepBudget(remaining_steps=1, remaining_calls=50, max_batch_size=20),
    )
    assert exhaust.valid is True
    assert exhaust.steps_delta == 1
    assert exhaust.chance_reset is True
    assert exhaust.terminal is None
    assert inst.snapshot(reveal_secret=False)["meta"]["chances_used"] == 3
    assert inst.snapshot(reveal_secret=False)["state"] == before_snap["state"]

    # Third restart pushes chances_used > max_chances (external runner enforces OUT_OF_CHANCES).
    r3 = inst.apply_tool_call("restart", {}, budget)
    assert r3.chance_reset is True
    assert inst.snapshot(reveal_secret=False)["meta"]["chances_used"] == 4
    assert inst.snapshot(reveal_secret=False)["meta"]["chances_used"] > inst.snapshot(reveal_secret=False)["meta"]["max_chances"]


def test_post_solve_rejection_and_anonymization_across_all_surfaces() -> None:
    import copy
    import json
    import re
    from puregamebench.core.protocol import GAME_PROMPT_CODES, PuzzleSpec, StepBudget, TerminalReason, compute_puzzle_hash
    from puregamebench.games.atomix.plugin import AtomixPlugin

    plugin = AtomixPlugin()
    # 2-move solvable puzzle
    payload = {
        "rows": 5,
        "cols": 6,
        "walls": ["######", "#....#", "#.#..#", "#....#", "######"],
        "pieces": [
            {"id": "P1", "kind": "B", "bonds": "E", "r": 1, "c": 1},
            {"id": "P2", "kind": "B", "bonds": "W", "r": 3, "c": 4},
        ],
        "target": [
            {"kind": "B", "bonds": "E", "dr": 0, "dc": 0},
            {"kind": "B", "bonds": "W", "dr": 0, "dc": 1},
        ],
    }
    puzzle = PuzzleSpec(
        id="atomix-easy-77",
        game_id="atomix",
        tier="easy",
        seed=7,
        payload=payload,
        witness={"tool_calls": []},
        puzzle_hash=compute_puzzle_hash("atomix", payload, "1.0"),
        difficulty_metrics={"primary": 2},
    )
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=80, remaining_calls=60, max_batch_size=20)
    win = inst.apply_tool_call(
        "slide",
        {"moves": [{"piece": "P1", "dir": "D"}, {"piece": "P1", "dir": "R"}, {"piece": "P2", "dir": "U"}]},
        budget,
    )
    assert win.valid is True
    assert win.steps_delta == 2  # halted immediately on win
    assert win.terminal == TerminalReason.SOLVED
    assert win.frames[-1]["anim_hint"]["type"] == "solved"

    solved_snap = copy.deepcopy(inst.snapshot(reveal_secret=False))
    solved_ascii = inst.render_ascii()
    for tool_name, args in [("slide", {"moves": [{"piece": "P2", "dir": "U"}]}), ("restart", {})]:
        after = inst.apply_tool_call(tool_name, args, budget)
        assert after.valid is False
        assert after.steps_delta == 0
        assert after.chance_reset is False
        assert after.terminal is None
        assert inst.snapshot(reveal_secret=False) == solved_snap
        assert inst.render_ascii() == solved_ascii

    # Check strict game20 anonymization across all model-facing surfaces.
    surfaces = [
        inst.system_prompt(),
        inst.initial_message(),
        inst.render_ascii(),
        json.dumps(inst.tools()),
        win.feedback,
    ]
    assert "game20" in inst.system_prompt()
    assert "game20" in inst.initial_message()
    forbidden_re = re.compile(
        r"\b(atomix|atoms?|molecules?|chemical|water|ethanol|thinkfun|baba|hempuli)\b|rush[\s_-]*hour",
        re.I,
    )
    other_codes = [code for gid, code in GAME_PROMPT_CODES.items() if gid != "atomix"]
    other_code_re = re.compile(r"\b(" + "|".join(re.escape(c) for c in other_codes) + r")\b", re.I)
    for text in surfaces:
        assert not forbidden_re.search(text), f"Anonymization leak in: {text}"
        assert puzzle.id not in text, f"puzzle.id leaked in: {text}"
        assert not other_code_re.search(text), f"Other prompt code leaked in: {text}"


def test_verify_puzzle_rejects_non_optimal_primary_and_bad_hash() -> None:
    import random
    from puregamebench.games.atomix.plugin import AtomixPlugin

    plugin = AtomixPlugin()
    p = plugin.generate_puzzle("easy", random.Random(123), 1)
    assert plugin.verify_puzzle(p).ok is True

    bad_hash = type(p)(
        id=p.id,
        game_id=p.game_id,
        tier=p.tier,
        seed=p.seed,
        payload=p.payload,
        witness=p.witness,
        puzzle_hash="0" * 64,
        difficulty_metrics=p.difficulty_metrics,
    )
    assert plugin.verify_puzzle(bad_hash).ok is False

    bad_primary = type(p)(
        id=p.id,
        game_id=p.game_id,
        tier=p.tier,
        seed=p.seed,
        payload=p.payload,
        witness=p.witness,
        puzzle_hash=p.puzzle_hash,
        difficulty_metrics={**p.difficulty_metrics, "primary": p.difficulty_metrics["primary"] + 1},
    )
    vr = plugin.verify_puzzle(bad_primary)
    assert vr.ok is False
    assert any("optimal" in e.lower() or "shortest" in e.lower() or "primary" in e.lower() for e in vr.errors)


def test_five_per_tier_generation_monotonicity_and_pythonhashseed_determinism() -> None:
    import json
    import os
    import random
    import re
    import subprocess
    import sys
    import time
    from puregamebench.core.protocol import GAME_PROMPT_CODES
    from puregamebench.games.atomix.plugin import AtomixPlugin
    from puregamebench.suites.loader import check_monotonic_tiers

    plugin = AtomixPlugin()
    primaries: dict[str, list[float]] = {"easy": [], "medium": [], "hard": []}
    forbidden_re = re.compile(
        r"\b(atomix|atoms?|molecules?|chemical|water|ethanol|thinkfun|baba|hempuli)\b|rush[\s_-]*hour",
        re.I,
    )
    other_codes = [code for gid, code in GAME_PROMPT_CODES.items() if gid != "atomix"]
    other_code_re = re.compile(r"\b(" + "|".join(re.escape(c) for c in other_codes) + r")\b", re.I)

    for tier in ("easy", "medium", "hard"):
        rng = random.Random(20261225)
        for idx in range(1, 6):
            t0 = time.monotonic()
            puzzle = plugin.generate_puzzle(tier, rng, idx, deadline_mono=t0 + 15.0)
            assert time.monotonic() - t0 <= 15.0
            vr = plugin.verify_puzzle(puzzle)
            assert vr.ok, f"{puzzle.id} failed verify_puzzle: {vr.errors}"
            primaries[tier].append(float(puzzle.difficulty_metrics["primary"]))
            inst = plugin.create_instance(puzzle)
            for surf in (inst.system_prompt(), inst.initial_message(), inst.render_ascii(), json.dumps(inst.tools())):
                assert not forbidden_re.search(surf)
                assert puzzle.id not in surf
                assert not other_code_re.search(surf)

    assert check_monotonic_tiers("atomix", primaries) == []

    # Verify PYTHONHASHSEED-proof determinism across two fresh processes.
    code = (
        "import random; from puregamebench.games.atomix.plugin import AtomixPlugin; "
        "p = AtomixPlugin().generate_puzzle('medium', random.Random(99), 1); "
        "print(p.puzzle_hash)"
    )
    hashes = set()
    from pathlib import Path

    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    for seed_val in ("1", "4242"):
        env = dict(os.environ, PYTHONPATH=src_dir, PYTHONHASHSEED=seed_val)
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        hashes.add(res.stdout.strip())
    assert len(hashes) == 1


def test_verify_puzzle_rejects_out_of_tier_board_size_and_piece_count() -> None:
    from puregamebench.core.protocol import PuzzleSpec, compute_puzzle_hash
    from puregamebench.games.atomix.plugin import AtomixPlugin

    plugin = AtomixPlugin()
    # 5x6 board with 2 pieces: valid payload, but outside easy (7..8 x 7..8, 3..4 pieces)
    tiny_payload = {
        "rows": 5,
        "cols": 6,
        "walls": ["######", "#....#", "#.#..#", "#....#", "######"],
        "pieces": [
            {"id": "P1", "kind": "B", "bonds": "E", "r": 1, "c": 1},
            {"id": "P2", "kind": "B", "bonds": "W", "r": 3, "c": 4},
        ],
        "target": [
            {"kind": "B", "bonds": "E", "dr": 0, "dc": 0},
            {"kind": "B", "bonds": "W", "dr": 0, "dc": 1},
        ],
    }
    tiny_puzzle = PuzzleSpec(
        id="atomix-easy-88",
        game_id="atomix",
        tier="easy",
        seed=88,
        payload=tiny_payload,
        witness={"tool_calls": [{"name": "slide", "arguments": {"moves": [{"piece": "P1", "dir": "D"}, {"piece": "P1", "dir": "R"}]}}]},
        puzzle_hash=compute_puzzle_hash("atomix", tiny_payload, "1.0"),
        difficulty_metrics={"primary": 6},
    )
    vr = plugin.verify_puzzle(tiny_puzzle)
    assert vr.ok is False
    assert any("board size" in e.lower() for e in vr.errors), vr.errors
    assert any("piece count" in e.lower() for e in vr.errors), vr.errors
