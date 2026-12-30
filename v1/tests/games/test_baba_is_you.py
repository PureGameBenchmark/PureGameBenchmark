"""Behavioral, contract, solver, generator, and anonymization tests for baba_is_you (game22)."""
from __future__ import annotations

from puregamebench.core.protocol import PuzzleSpec, StepBudget, TerminalReason, compute_puzzle_hash
from puregamebench.games.baba_is_you import BabaIsYouGame, BabaIsYouPlugin
from puregamebench.suites.loader import check_monotonic_tiers, verify_witness_budget
from tests.games.contract import assert_plugin_contract
import copy
import json
import random
import re
import time


def test_parse_active_rules_horizontal_vertical_and_chained() -> None:
    game = BabaIsYouGame(
        rows=5,
        cols=7,
        objects=[
            {"kind": "entity", "name": "AGENT", "r": 4, "c": 0},
            # Horizontal: AGENT IS YOU
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            # Chained horizontal: ROCK IS FLAG IS WIN -> (ROCK, IS, FLAG) and (FLAG, IS, WIN)
            {"kind": "word", "role": "noun", "name": "ROCK", "r": 1, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
            {"kind": "word", "role": "noun", "name": "FLAG", "r": 1, "c": 2},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 3},
            {"kind": "word", "role": "prop", "name": "WIN", "r": 1, "c": 4},
            # Vertical sharing ROCK at (1, 0): ROCK IS PUSH
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 0},
            {"kind": "word", "role": "prop", "name": "PUSH", "r": 3, "c": 0},
            # Reverse order must NOT parse: WIN IS AGENT (invalid)
            {"kind": "word", "role": "prop", "name": "STOP", "r": 4, "c": 3},
            {"kind": "word", "role": "is", "name": "IS", "r": 4, "c": 4},
            {"kind": "word", "role": "noun", "name": "WALL", "r": 4, "c": 5},
        ],
    )
    assert game.active_rules == (
        ("AGENT", "IS", "YOU"),
        ("FLAG", "IS", "WIN"),
        ("ROCK", "IS", "FLAG"),
        ("ROCK", "IS", "PUSH"),
    )
    assert game.you_count == 1


def test_multi_you_movement_push_chains_and_push_overrides_stop() -> None:
    # Two AGENT entities in same row (3, 1) and (3, 2); moving R moves front (3,2) first,
    # pushing ROCK (PUSH+STOP -> PUSH overrides STOP) and Word Block [WIN] into empty cells.
    game = BabaIsYouGame(
        rows=5,
        cols=7,
        objects=[
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            {"kind": "word", "role": "noun", "name": "ROCK", "r": 1, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
            {"kind": "word", "role": "prop", "name": "STOP", "r": 1, "c": 2},
            {"kind": "word", "role": "noun", "name": "ROCK", "r": 2, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 1},
            {"kind": "word", "role": "prop", "name": "PUSH", "r": 2, "c": 2},
            {"kind": "word", "role": "noun", "name": "WALL", "r": 0, "c": 4},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 5},
            {"kind": "word", "role": "prop", "name": "STOP", "r": 0, "c": 6},
            {"kind": "entity", "name": "AGENT", "r": 3, "c": 1},
            {"kind": "entity", "name": "AGENT", "r": 3, "c": 2},
            {"kind": "entity", "name": "ROCK", "r": 3, "c": 3},
            {"kind": "word", "role": "prop", "name": "WIN", "r": 3, "c": 4},
            {"kind": "entity", "name": "WALL", "r": 3, "c": 6},
        ],
    )
    res1 = game.step("R")
    assert res1.moved is True
    assert res1.blocked is False
    positions = {(o["kind"], o["name"], o["r"], o["c"]) for o in game.objects()}
    assert ("entity", "AGENT", 3, 2) in positions
    assert ("entity", "AGENT", 3, 3) in positions
    assert ("entity", "ROCK", 3, 4) in positions
    assert ("word", "WIN", 3, 5) in positions

    # Next step R: front AGENT (3,3) is blocked by rigid WALL (3,6), while rear AGENT (3,2)
    # stacks onto (3,3) because AGENT is neither STOP nor PUSH.
    res2 = game.step("R")
    assert res2.moved is True
    assert res2.blocked is False
    assert sum(1 for o in game.objects() if o["name"] == "AGENT" and (o["r"], o["c"]) == (3, 3)) == 2

    # Now both AGENTs at (3,3) are blocked by the ROCK + [WIN] + WALL chain -> step is blocked.
    res3 = game.step("R")
    assert res3.moved is False
    assert res3.blocked is True

    # Out-of-bounds aborts move cleanly.
    res4 = game.step("D")
    assert res4.moved is True
    res5 = game.step("D")
    assert res5.blocked is True
    assert res5.moved is False


def test_consumable_pair_halts_push_chain_and_aborts_without_partial_consumption() -> None:
    # Pushing KEY (PUSH+OPEN) into cell with DOOR (SHUT+STOP) + ROCK (PUSH):
    # KEY and DOOR consume each other; chain halts at (3,3) so ROCK stays at (3,3)!
    game = BabaIsYouGame(
        rows=5,
        cols=7,
        objects=[
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            {"kind": "word", "role": "noun", "name": "KEY", "r": 1, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
            {"kind": "word", "role": "prop", "name": "PUSH", "r": 1, "c": 2},
            {"kind": "word", "role": "noun", "name": "KEY", "r": 2, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 1},
            {"kind": "word", "role": "prop", "name": "OPEN", "r": 2, "c": 2},
            {"kind": "word", "role": "noun", "name": "DOOR", "r": 0, "c": 4},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 5},
            {"kind": "word", "role": "prop", "name": "SHUT", "r": 0, "c": 6},
            {"kind": "word", "role": "noun", "name": "DOOR", "r": 1, "c": 4},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 5},
            {"kind": "word", "role": "prop", "name": "STOP", "r": 1, "c": 6},
            {"kind": "word", "role": "noun", "name": "ROCK", "r": 2, "c": 4},
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 5},
            {"kind": "word", "role": "prop", "name": "PUSH", "r": 2, "c": 6},
            {"kind": "entity", "name": "AGENT", "r": 3, "c": 1},
            {"kind": "entity", "name": "KEY", "r": 3, "c": 2},
            {"kind": "entity", "name": "DOOR", "r": 3, "c": 3},
            {"kind": "entity", "name": "ROCK", "r": 3, "c": 3},
        ],
    )
    res = game.step("R")
    assert res.blocked is False
    assert len(res.consumed) == 1
    entities = {(o["name"], o["r"], o["c"]) for o in game.objects() if o["kind"] == "entity"}
    assert entities == {("AGENT", 3, 2), ("ROCK", 3, 3)}

    # Unconsumed STOP blocks chain -> zero partial consumption.
    game2 = BabaIsYouGame(
        rows=5,
        cols=7,
        objects=[
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            {"kind": "word", "role": "noun", "name": "KEY", "r": 1, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
            {"kind": "word", "role": "prop", "name": "PUSH", "r": 1, "c": 2},
            {"kind": "word", "role": "noun", "name": "KEY", "r": 2, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 1},
            {"kind": "word", "role": "prop", "name": "OPEN", "r": 2, "c": 2},
            {"kind": "word", "role": "noun", "name": "DOOR", "r": 0, "c": 4},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 5},
            {"kind": "word", "role": "prop", "name": "SHUT", "r": 0, "c": 6},
            {"kind": "word", "role": "noun", "name": "WALL", "r": 1, "c": 4},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 5},
            {"kind": "word", "role": "prop", "name": "STOP", "r": 1, "c": 6},
            {"kind": "word", "role": "noun", "name": "ROCK", "r": 2, "c": 4},
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 5},
            {"kind": "word", "role": "prop", "name": "PUSH", "r": 2, "c": 6},
            {"kind": "entity", "name": "AGENT", "r": 3, "c": 1},
            {"kind": "entity", "name": "KEY", "r": 3, "c": 2},
            {"kind": "entity", "name": "ROCK", "r": 3, "c": 2},
            {"kind": "entity", "name": "DOOR", "r": 3, "c": 3},
            {"kind": "entity", "name": "WALL", "r": 3, "c": 3},
        ],
    )
    res2 = game2.step("R")
    assert res2.blocked is True
    assert res2.consumed == ()
    entities2 = {(o["name"], o["r"], o["c"]) for o in game2.objects() if o["kind"] == "entity"}
    assert entities2 == {
        ("AGENT", 3, 1),
        ("KEY", 3, 2),
        ("ROCK", 3, 2),
        ("DOOR", 3, 3),
        ("WALL", 3, 3),
    }


def test_dual_open_shut_canonical_same_cell_pairing_no_self_destruction() -> None:
    # Single entity holding both OPEN and SHUT alone does NOT self-destruct.
    # Pushing [SHUT] into "ROCK IS [ ] SHUT" at (2,3) activates ROCK IS SHUT while ROCK IS OPEN
    # is already active; ROCK alone survives, while a second entity (DOOR, SHUT) on the same cell
    # pairs canonically with ROCK (distinct list positions) and both are removed.
    game = BabaIsYouGame(
        rows=5,
        cols=7,
        objects=[
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            {"kind": "word", "role": "noun", "name": "ROCK", "r": 1, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
            {"kind": "word", "role": "prop", "name": "OPEN", "r": 1, "c": 2},
            {"kind": "word", "role": "noun", "name": "ROCK", "r": 2, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 1},
            # SHUT pushed from (2,3) -> (2,2) forms ROCK IS SHUT!
            {"kind": "word", "role": "prop", "name": "SHUT", "r": 2, "c": 3},
            {"kind": "word", "role": "noun", "name": "DOOR", "r": 0, "c": 4},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 5},
            {"kind": "word", "role": "prop", "name": "SHUT", "r": 0, "c": 6},
            {"kind": "entity", "name": "AGENT", "r": 2, "c": 4},
            {"kind": "entity", "name": "ROCK", "r": 4, "c": 0},
            {"kind": "entity", "name": "ROCK", "r": 4, "c": 5},
            {"kind": "entity", "name": "DOOR", "r": 4, "c": 5},
        ],
    )
    res = game.step("L")
    assert res.blocked is False
    # ROCK at (4,0) alone survives; ROCK+DOOR at (4,5) pair and are both removed.
    assert len(res.consumed) == 1
    entities = [(o["name"], o["r"], o["c"]) for o in game.objects() if o["kind"] == "entity"]
    assert entities == [("AGENT", 2, 3), ("ROCK", 4, 0)]


def test_rule_transformation_single_pass_min_target_and_reflexive_lock() -> None:
    # Single-pass: ROCK IS FLAG and FLAG IS KEY active simultaneously after pushing [FLAG] left.
    # ROCK converts to FLAG (not KEY in same step), FLAG converts to KEY, word blocks stay untouched.
    # Also DOOR IS DOOR (Reflexive Lock) blocks DOOR IS KEY so DOOR stays DOOR.
    # Multiple targets: LAVA IS ROCK and LAVA IS FLAG -> min("FLAG", "ROCK") == "FLAG".
    game = BabaIsYouGame(
        rows=6,
        cols=8,
        objects=[
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            # ROCK IS [ ] -> push FLAG left from (1,3) to (1,2)
            {"kind": "word", "role": "noun", "name": "ROCK", "r": 1, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
            {"kind": "word", "role": "noun", "name": "FLAG", "r": 1, "c": 3},
            # FLAG IS KEY (already active)
            {"kind": "word", "role": "noun", "name": "FLAG", "r": 2, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 1},
            {"kind": "word", "role": "noun", "name": "KEY", "r": 2, "c": 2},
            # DOOR IS DOOR (Reflexive Lock) and DOOR IS KEY
            {"kind": "word", "role": "noun", "name": "DOOR", "r": 3, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 3, "c": 1},
            {"kind": "word", "role": "noun", "name": "DOOR", "r": 3, "c": 2},
            {"kind": "word", "role": "noun", "name": "DOOR", "r": 4, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 4, "c": 1},
            {"kind": "word", "role": "noun", "name": "KEY", "r": 4, "c": 2},
            # LAVA IS ROCK and LAVA IS FLAG -> min == FLAG
            {"kind": "word", "role": "noun", "name": "LAVA", "r": 0, "c": 5},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 6},
            {"kind": "word", "role": "noun", "name": "ROCK", "r": 0, "c": 7},
            {"kind": "word", "role": "noun", "name": "LAVA", "r": 2, "c": 5},
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 6},
            {"kind": "word", "role": "noun", "name": "FLAG", "r": 2, "c": 7},
            # Entities
            {"kind": "entity", "name": "AGENT", "r": 1, "c": 4},
            {"kind": "entity", "name": "ROCK", "r": 5, "c": 0},
            {"kind": "entity", "name": "FLAG", "r": 5, "c": 1},
            {"kind": "entity", "name": "DOOR", "r": 5, "c": 2},
            {"kind": "entity", "name": "LAVA", "r": 5, "c": 3},
        ],
    )
    res = game.step("L")
    assert res.blocked is False
    entities = {(o["name"], o["r"], o["c"]) for o in game.objects() if o["kind"] == "entity"}
    assert entities == {
        ("AGENT", 1, 3),
        ("FLAG", 5, 0),  # ROCK -> FLAG (single pass, NOT KEY)
        ("KEY", 5, 1),   # FLAG -> KEY
        ("DOOR", 5, 2),  # DOOR locked by DOOR IS DOOR
        ("FLAG", 5, 3),  # LAVA -> min(FLAG, ROCK) = FLAG
    }
    # Word blocks immune to transformation
    words = {(o["name"], o["r"], o["c"]) for o in game.objects() if o["kind"] == "word"}
    assert ("ROCK", 1, 0) in words
    assert ("FLAG", 1, 2) in words
    assert len(res.transformed) == 3


def test_defeat_win_and_soft_lock_precedence() -> None:
    # Two YOU AGENTs: one steps onto LAVA (DEFEAT) and dies; the other steps onto FLAG (WIN) and survives -> SOLVED!
    game = BabaIsYouGame(
        rows=5,
        cols=6,
        objects=[
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            {"kind": "word", "role": "noun", "name": "LAVA", "r": 1, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
            {"kind": "word", "role": "prop", "name": "DEFEAT", "r": 1, "c": 2},
            {"kind": "word", "role": "noun", "name": "FLAG", "r": 2, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 1},
            {"kind": "word", "role": "prop", "name": "WIN", "r": 2, "c": 2},
            {"kind": "entity", "name": "AGENT", "r": 3, "c": 1},
            {"kind": "entity", "name": "LAVA", "r": 3, "c": 2},
            {"kind": "entity", "name": "AGENT", "r": 4, "c": 1},
            {"kind": "entity", "name": "FLAG", "r": 4, "c": 2},
            {"kind": "entity", "name": "ROCK", "r": 3, "c": 2},  # non-YOU unaffected by DEFEAT
        ],
    )
    res = game.step("R")
    assert res.solved is True
    assert res.soft_lock is False
    assert len(res.defeated) == 1
    assert any(o["kind"] == "entity" and o["name"] == "ROCK" and (o["r"], o["c"]) == (3, 2) for o in game.objects())

    # Single AGENT stepping onto DEFEAT leaves zero YOU -> soft_lock=True
    game2 = BabaIsYouGame(
        rows=4,
        cols=5,
        objects=[
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            {"kind": "word", "role": "noun", "name": "LAVA", "r": 1, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
            {"kind": "word", "role": "prop", "name": "DEFEAT", "r": 1, "c": 2},
            {"kind": "entity", "name": "AGENT", "r": 2, "c": 1},
            {"kind": "entity", "name": "LAVA", "r": 2, "c": 2},
        ],
    )
    res2 = game2.step("R")
    assert res2.solved is False
    assert res2.soft_lock is True
    assert game2.you_count == 0


def _make_custom_baba_puzzle(
    rows: int, cols: int, objects: list[dict], *, tier: str = "easy", primary: int = 10
) -> PuzzleSpec:
    plugin = BabaIsYouPlugin()
    payload = {"rows": rows, "cols": cols, "objects": objects}
    return PuzzleSpec(
        id=f"baba_is_you-{tier}-99",
        game_id="baba_is_you",
        tier=tier,  # type: ignore[arg-type]
        seed=1,
        payload=payload,
        witness={"tool_calls": [{"name": "move", "arguments": {"moves": "R"}}]},
        puzzle_hash=compute_puzzle_hash("baba_is_you", payload, plugin.meta.rules_version),
        difficulty_metrics={"primary": primary, "rows": rows, "cols": cols},
    )


def test_plugin_ascii_snapshot_invalid_immutability_and_anonymization() -> None:
    plugin = BabaIsYouPlugin()
    assert plugin.meta.id == "baba_is_you"
    assert plugin.meta.phase == 6
    assert plugin.meta.version == "1.0.0"
    assert plugin.meta.rules_version == "1.0"
    assert plugin.meta.has_hidden_state is False

    puzzle = _make_custom_baba_puzzle(
        5,
        7,
        [
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            {"kind": "word", "role": "noun", "name": "FLAG", "r": 1, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
            {"kind": "word", "role": "prop", "name": "WIN", "r": 1, "c": 2},
            {"kind": "word", "role": "noun", "name": "LAVA", "r": 2, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 1},
            {"kind": "word", "role": "prop", "name": "DEFEAT", "r": 2, "c": 2},
            {"kind": "entity", "name": "AGENT", "r": 3, "c": 1},
            {"kind": "entity", "name": "ROCK", "r": 3, "c": 1},  # stacked cell with AGENT
            {"kind": "entity", "name": "FLAG", "r": 3, "c": 3},
            {"kind": "entity", "name": "LAVA", "r": 4, "c": 1},
        ],
    )
    inst = plugin.create_instance(puzzle)
    assert inst.fixed_initial_context() is True
    assert inst.public_secret_truth() is None
    assert inst.snapshot(reveal_secret=False) == inst.snapshot(reveal_secret=True)

    # 5-char fixed-width cells, Active Rules, Stacked Cells, strict JSON
    asc = inst.render_ascii()
    assert "Active Rules:" in asc
    assert "AGENT IS YOU" in asc
    assert "Stacked Cells:" in asc
    assert "(3, 1):" in asc
    assert " agt " in asc
    assert " flg " in asc
    assert "[AGT]" in asc
    assert "[IS ]" in asc
    # Verify every board row has uniform 5-char cells between separators (cols=7 -> 35 chars)
    grid_lines = [line for line in asc.splitlines() if line.startswith("r")]
    assert len(grid_lines) == 5
    for gl in grid_lines:
        row_body = gl.split(" ", 1)[1]
        assert len(row_body) == 7 * 5

    snap = inst.snapshot()
    json.dumps(snap, allow_nan=False)
    assert snap["schema_version"] == 1
    assert snap["game_id"] == "baba_is_you"
    assert snap["meta"]["chances_used"] == 1
    assert snap["meta"]["max_chances"] == 3
    assert snap["state"]["you_count"] == 1
    assert snap["anim_hint"]["type"] == "idle"

    # Anonymization: zero baba/hempuli/puzzle.id leaks across model surfaces
    forbidden = re.compile(r"baba[\s_-]*is[\s_-]*you|\bbaba\b|hempuli", re.IGNORECASE)
    for text in (
        inst.system_prompt(),
        inst.initial_message(),
        asc,
        json.dumps(inst.tools()),
    ):
        assert "game22" in inst.system_prompt()
        assert forbidden.search(text) is None
        assert puzzle.id.lower() not in text.lower()

    # Upfront invalid-call snapshot + ASCII immutability (including len > min(20, max_batch_size))
    before_snap = copy.deepcopy(inst.snapshot())
    before_asc = inst.render_ascii()
    budget = StepBudget(remaining_steps=120, remaining_calls=60, max_batch_size=20)
    small_budget = StepBudget(remaining_steps=120, remaining_calls=60, max_batch_size=5)
    for name, args, b in (
        ("unknown", {}, budget),
        ("move", {"moves": "R", "extra": 1}, budget),
        ("move", {"moves": 123}, budget),
        ("move", {"moves": ""}, budget),
        ("move", {"moves": "RX"}, budget),
        ("move", {"moves": "R" * 21}, budget),
        ("move", {"moves": "R" * 6}, small_budget),
        ("move", {"moves": "R"}, StepBudget(remaining_steps=0, remaining_calls=5, max_batch_size=20)),
        ("restart", {"unexpected": True}, budget),
    ):
        out = inst.apply_tool_call(name, args, b)
        assert out.valid is False
        assert out.steps_delta == 0
        assert out.chance_reset is False
        assert out.terminal is None
        assert inst.snapshot() == before_snap
        assert inst.render_ascii() == before_asc
        assert forbidden.search(out.feedback) is None

    # Soft-lock reset on DEFEAT with zero remaining YOU
    sl_out = inst.apply_tool_call("move", {"moves": "DRR"}, budget)
    assert sl_out.valid is True
    assert sl_out.steps_delta == 1
    assert sl_out.chance_reset is True
    assert sl_out.terminal is None
    assert sl_out.frames[-1]["anim_hint"]["type"] == "soft_lock"
    assert inst.render_ascii() == before_asc
    assert inst.snapshot()["meta"]["chances_used"] == 2
    assert inst.snapshot()["meta"]["steps_in_chance"] == 0

    # Blocked step halts batch and still costs 1 step
    blk_out = inst.apply_tool_call("move", {"moves": "LLRR"}, budget)
    assert blk_out.valid is True
    assert blk_out.steps_delta == 2  # L moves to (3,0), next L hits out-of-bounds and halts
    assert blk_out.chance_reset is False

    # Restart restores board and increments chances_used
    rst_out = inst.apply_tool_call("restart", {}, budget)
    assert rst_out.valid is True
    assert rst_out.steps_delta == 0
    assert rst_out.chance_reset is True
    assert rst_out.frames[-1]["anim_hint"]["type"] == "restart"
    assert inst.render_ascii() == before_asc
    assert inst.snapshot()["meta"]["chances_used"] == 3

    # Step budget exhaustion triggers chance_reset=True without solving
    exh_out = inst.apply_tool_call(
        "move", {"moves": "RRR"}, StepBudget(remaining_steps=1, remaining_calls=10, max_batch_size=20)
    )
    assert exh_out.valid is True
    assert exh_out.steps_delta == 1
    assert exh_out.chance_reset is True
    assert exh_out.terminal is None
    assert inst.render_ascii() == before_asc

    # Reach WIN and verify post-solve immutability
    win_out = inst.apply_tool_call("move", {"moves": "RR"}, budget)
    assert win_out.valid is True
    assert win_out.terminal == TerminalReason.SOLVED
    assert win_out.frames[-1]["anim_hint"]["type"] == "solved"
    post_snap = copy.deepcopy(inst.snapshot())
    post_asc = inst.render_ascii()
    after_win = inst.apply_tool_call("move", {"moves": "L"}, budget)
    assert after_win.valid is False
    assert after_win.steps_delta == 0
    assert after_win.terminal is None
    assert inst.snapshot() == post_snap
    assert inst.render_ascii() == post_asc


def test_baba_is_you_plugin_contract() -> None:
    assert_plugin_contract(BabaIsYouPlugin(), timeout_per_puzzle=15.0)


def test_generate_5_5_5_deterministic_verified_and_monotonic() -> None:
    plugin = BabaIsYouPlugin()
    tiers_cfg = (
        ("easy", (10, 18), (7, 8), (9, 10)),
        ("medium", (20, 36), (9, 10), (11, 12)),
        ("hard", (38, 65), (10, 12), (12, 13)),
    )
    primaries: dict[str, list[float]] = {"easy": [], "medium": [], "hard": []}
    for tier, (lo, hi), (r_lo, r_hi), (c_lo, c_hi) in tiers_cfg:
        for idx in range(1, 6):
            seed = 20261225 + idx * 17
            t0 = time.monotonic()
            p1 = plugin.generate_puzzle(tier, random.Random(seed), idx, deadline_mono=t0 + 15.0)
            elapsed = time.monotonic() - t0
            assert elapsed <= 15.0, f"{tier}-{idx} took {elapsed:.2f}s"

            p2 = plugin.generate_puzzle(tier, random.Random(seed), idx, deadline_mono=time.monotonic() + 15.0)
            assert p1.payload == p2.payload
            assert p1.puzzle_hash == p2.puzzle_hash
            assert p1.witness == p2.witness
            assert p1.difficulty_metrics == p2.difficulty_metrics

            assert r_lo <= p1.payload["rows"] <= r_hi
            assert c_lo <= p1.payload["cols"] <= c_hi
            primary = p1.difficulty_metrics["primary"]
            assert isinstance(primary, int) and lo <= primary <= hi
            primaries[tier].append(float(primary))

            vr = plugin.verify_puzzle(p1)
            assert vr.ok, f"{p1.id} verify_puzzle failed: {vr.errors}"
            assert not verify_witness_budget(plugin, p1)

    assert not check_monotonic_tiers("baba_is_you", primaries)


def test_verify_puzzle_rejects_bad_hash_trivial_and_step0_pending() -> None:
    plugin = BabaIsYouPlugin()
    # 1. Hash mismatch
    good = plugin.generate_puzzle("easy", random.Random(42), 1, deadline_mono=time.monotonic() + 15.0)
    bad_hash = PuzzleSpec(
        id=good.id,
        game_id=good.game_id,
        tier=good.tier,
        seed=good.seed,
        payload=good.payload,
        witness=good.witness,
        puzzle_hash="0" * 64,
        difficulty_metrics=good.difficulty_metrics,
    )
    assert not plugin.verify_puzzle(bad_hash).ok

    # 2. Bad vocabulary
    bad_vocab_payload = {
        "rows": 7,
        "cols": 9,
        "objects": [{"kind": "entity", "name": "BABA", "r": 1, "c": 1}],
    }
    bad_vocab = PuzzleSpec(
        id="baba_is_you-easy-91",
        game_id="baba_is_you",
        tier="easy",
        seed=1,
        payload=bad_vocab_payload,
        witness={"tool_calls": [{"name": "move", "arguments": {"moves": "R"}}]},
        puzzle_hash=compute_puzzle_hash("baba_is_you", bad_vocab_payload, plugin.meta.rules_version),
        difficulty_metrics={"primary": 10},
    )
    assert not plugin.verify_puzzle(bad_vocab).ok

    # 3. Trivial puzzle (solvable in 10 steps without changing rules or consuming OPEN/SHUT)
    trivial_payload = {
        "rows": 7,
        "cols": 9,
        "objects": [
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            {"kind": "word", "role": "noun", "name": "FLAG", "r": 0, "c": 4},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 5},
            {"kind": "word", "role": "prop", "name": "WIN", "r": 0, "c": 6},
            {"kind": "entity", "name": "AGENT", "r": 2, "c": 0},
            {"kind": "entity", "name": "FLAG", "r": 6, "c": 6},
        ],
    }
    trivial = PuzzleSpec(
        id="baba_is_you-easy-92",
        game_id="baba_is_you",
        tier="easy",
        seed=1,
        payload=trivial_payload,
        witness={"tool_calls": [{"name": "move", "arguments": {"moves": "RRRRRRDDDD"}}]},
        puzzle_hash=compute_puzzle_hash("baba_is_you", trivial_payload, plugin.meta.rules_version),
        difficulty_metrics={"primary": 10},
    )
    vr_triv = plugin.verify_puzzle(trivial)
    assert not vr_triv.ok
    assert any("trivial" in e.lower() or "restricted" in e.lower() or "rule" in e.lower() for e in vr_triv.errors)

    # 4. Step-0 pending transformation
    step0_payload = {
        "rows": 7,
        "cols": 9,
        "objects": [
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            {"kind": "word", "role": "noun", "name": "ROCK", "r": 1, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
            {"kind": "word", "role": "noun", "name": "FLAG", "r": 1, "c": 2},
            {"kind": "entity", "name": "AGENT", "r": 3, "c": 2},
            {"kind": "entity", "name": "ROCK", "r": 4, "c": 4},
        ],
    }
    step0 = PuzzleSpec(
        id="baba_is_you-easy-93",
        game_id="baba_is_you",
        tier="easy",
        seed=1,
        payload=step0_payload,
        witness={"tool_calls": [{"name": "move", "arguments": {"moves": "R"}}]},
        puzzle_hash=compute_puzzle_hash("baba_is_you", step0_payload, plugin.meta.rules_version),
        difficulty_metrics={"primary": 10},
    )
    assert not plugin.verify_puzzle(step0).ok


def test_chunk_witness_flushes_immediately_after_blocked_step() -> None:
    from puregamebench.games.baba_is_you.generator import chunk_witness_calls

    calls = chunk_witness_calls(
        rows=5,
        cols=5,
        objects=[
            {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
            {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
            {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
            {"kind": "entity", "name": "AGENT", "r": 2, "c": 0},
        ],
        path="LRR",
        max_batch_size=20,
    )
    # 'L' is blocked at (2, 0), so it MUST flush immediately as its own tool call before 'RR'.
    assert calls == [
        {"name": "move", "arguments": {"moves": "L"}},
        {"name": "move", "arguments": {"moves": "RR"}},
    ]


def test_bfs_and_witness_allow_intentional_blocked_wait_for_chained_transform() -> None:
    from puregamebench.games.baba_is_you.generator import (
        _objects_to_state,
        chunk_witness_calls,
        solve_exact_bfs,
    )

    # AGENT at (3, 4) shares its cell with ROCK.
    # Rules active at start: AGENT IS YOU, WALL IS STOP, LAVA IS DEFEAT, KEY IS WIN,
    # ROCK IS FLAG, FLAG IS DOOR, DOOR IS KEY (3 single-pass transforms: ROCK->FLAG->DOOR->KEY).
    # U/D are blocked by WALL, L is blocked by [ROCK][IS ][FLAG]+WALL, R kills AGENT on LAVA.
    # So ONLY intentional blocked wait steps solve it in 3 steps (step 2 is non-winning!).
    objects = [
        {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
        {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
        {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
        {"kind": "word", "role": "noun", "name": "WALL", "r": 0, "c": 4},
        {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 5},
        {"kind": "word", "role": "prop", "name": "STOP", "r": 0, "c": 6},
        {"kind": "word", "role": "noun", "name": "KEY", "r": 1, "c": 0},
        {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
        {"kind": "word", "role": "prop", "name": "WIN", "r": 1, "c": 2},
        {"kind": "word", "role": "noun", "name": "LAVA", "r": 1, "c": 4},
        {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 5},
        {"kind": "word", "role": "prop", "name": "DEFEAT", "r": 1, "c": 6},
        {"kind": "word", "role": "noun", "name": "FLAG", "r": 2, "c": 0},
        {"kind": "word", "role": "is", "name": "IS", "r": 2, "c": 1},
        {"kind": "word", "role": "noun", "name": "DOOR", "r": 2, "c": 2},
        {"kind": "word", "role": "noun", "name": "DOOR", "r": 4, "c": 0},
        {"kind": "word", "role": "is", "name": "IS", "r": 4, "c": 1},
        {"kind": "word", "role": "noun", "name": "KEY", "r": 4, "c": 2},
        # Row 3: WALL [ROCK][IS ][FLAG] AGENT(+ROCK) LAVA WALL
        {"kind": "entity", "name": "WALL", "r": 3, "c": 0},
        {"kind": "word", "role": "noun", "name": "ROCK", "r": 3, "c": 1},
        {"kind": "word", "role": "is", "name": "IS", "r": 3, "c": 2},
        {"kind": "word", "role": "noun", "name": "FLAG", "r": 3, "c": 3},
        {"kind": "entity", "name": "AGENT", "r": 3, "c": 4},
        {"kind": "entity", "name": "ROCK", "r": 3, "c": 4},
        {"kind": "entity", "name": "LAVA", "r": 3, "c": 5},
        {"kind": "entity", "name": "WALL", "r": 2, "c": 4},
        {"kind": "entity", "name": "WALL", "r": 4, "c": 4},
    ]

    st = _objects_to_state(5, 7, objects)
    path, cap = solve_exact_bfs(5, 7, st, max_depth=6)
    assert cap is False
    assert path is not None
    assert len(path) == 3

    # Each blocked wait step halts its batch, so chunk_witness_calls emits 3 separate move calls.
    calls = chunk_witness_calls(5, 7, objects, path, max_batch_size=20)
    assert len(calls) == 3
    assert all(len(c["arguments"]["moves"]) == 1 for c in calls)


def test_medium_builders_include_distractor_word_blocks() -> None:
    from puregamebench.games.baba_is_you.generator import (
        _build_medium_defeat_break,
        _build_medium_door_rule,
    )

    for seed in range(5):
        _, _, m1_objs = _build_medium_door_rule(random.Random(seed))
        m1_words = {o["name"] for o in m1_objs if o["kind"] == "word"}
        assert m1_words & {"ROCK", "LAVA"}, f"M1 seed={seed} missing distractor Word Block"

        _, _, m2_objs = _build_medium_defeat_break(random.Random(seed))
        m2_words = {o["name"] for o in m2_objs if o["kind"] == "word"}
        assert m2_words & {"DOOR", "KEY"}, f"M2 seed={seed} missing distractor Word Block"


def test_phase1_blocked_step_halts_batch_even_when_phase2_consumes_pair() -> None:
    from puregamebench.games.baba_is_you.generator import chunk_witness_calls

    # AGENT at (2, 1) is boxed in by WALLs on U/D/L/R (so Phase 1 moves 0 objects & consumes 0 pairs).
    # Pending Phase 2 rules: ROCK IS DOOR (converts ROCK at (4,4) -> DOOR), DOOR IS OPEN, FLAG IS SHUT
    # co-located with FLAG at (4,4) -> Phase 2 removes (DOOR, FLAG) Consumable Pair!
    # Because Phase 1 was blocked, step MUST report blocked=True and halt batch / flush witness call.
    objects = [
        {"kind": "word", "role": "noun", "name": "AGENT", "r": 0, "c": 0},
        {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 1},
        {"kind": "word", "role": "prop", "name": "YOU", "r": 0, "c": 2},
        {"kind": "word", "role": "noun", "name": "WALL", "r": 0, "c": 4},
        {"kind": "word", "role": "is", "name": "IS", "r": 0, "c": 5},
        {"kind": "word", "role": "prop", "name": "STOP", "r": 0, "c": 6},
        {"kind": "word", "role": "noun", "name": "ROCK", "r": 1, "c": 0},
        {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 1},
        {"kind": "word", "role": "noun", "name": "DOOR", "r": 1, "c": 2},
        {"kind": "word", "role": "noun", "name": "DOOR", "r": 1, "c": 4},
        {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 5},
        {"kind": "word", "role": "prop", "name": "OPEN", "r": 1, "c": 6},
        {"kind": "word", "role": "noun", "name": "FLAG", "r": 5, "c": 0},
        {"kind": "word", "role": "is", "name": "IS", "r": 5, "c": 1},
        {"kind": "word", "role": "prop", "name": "SHUT", "r": 5, "c": 2},
        {"kind": "entity", "name": "AGENT", "r": 3, "c": 2},
        {"kind": "entity", "name": "WALL", "r": 2, "c": 2},
        {"kind": "entity", "name": "WALL", "r": 4, "c": 2},
        {"kind": "entity", "name": "WALL", "r": 3, "c": 1},
        {"kind": "entity", "name": "WALL", "r": 3, "c": 3},
        {"kind": "entity", "name": "ROCK", "r": 4, "c": 5},
        {"kind": "entity", "name": "FLAG", "r": 4, "c": 5},
    ]
    game = BabaIsYouGame(6, 7, objects)
    res = game.step("U")
    assert res.moved is False
    assert len(res.consumed) == 1
    assert res.blocked is True

    calls = chunk_witness_calls(6, 7, objects, "UU", max_batch_size=20)
    assert calls[0] == {"name": "move", "arguments": {"moves": "U"}}

    # Also verify plugin batch execution stops immediately after step 1 (steps_delta=1, not 2).
    puzzle = _make_custom_baba_puzzle(6, 7, objects)
    inst = BabaIsYouPlugin().create_instance(puzzle)
    out = inst.apply_tool_call(
        "move", {"moves": "UU"}, StepBudget(remaining_steps=20, remaining_calls=10, max_batch_size=20)
    )
    assert out.steps_delta == 1
    assert out.frames[0]["anim_hint"]["blocked"] is True
    assert len(out.frames[0]["anim_hint"]["consumed"]) == 1
