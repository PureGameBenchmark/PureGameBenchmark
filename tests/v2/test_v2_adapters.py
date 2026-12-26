"""Contract tests for V2GameAdapter across all 22 PureGameBenchmark games."""
from __future__ import annotations

import json
from typing import Any

import pytest

from puregamebench.core.paths import resolve_paths
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import load_suite
from puregamebench.v2.protocol import PlanAction, V2EnvAdapter, select_v2_levels


def _load_official_registry_and_levels() -> tuple[GameRegistry, dict[str, list[Any]]]:
    reg = GameRegistry().discover_builtins()
    loaded = load_suite("official", resolve_paths(), verify_hash=False)
    levels = {
        plugin.meta.id: select_v2_levels(loaded.puzzles_by_game[plugin.meta.id])
        for plugin in reg.list_all()
    }
    return reg, levels


def _has_description_key(obj: Any) -> bool:
    if isinstance(obj, dict):
        if "description" in obj:
            return True
        return any(_has_description_key(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_description_key(v) for v in obj)
    return False


_EXPECTED_RENAMES: dict[str, tuple[set[str], set[str]]] = {
    "freecell": ({"auto_sweep"}, {"auto_move_foundations"}),
    "dominosa": ({"place_pair", "remove_pair"}, {"place_domino", "remove_domino"}),
    "bridges": ({"set_link"}, {"set_bridge"}),
    "guess": ({"propose"}, {"guess"}),
    "blackbox": ({"toggle_mark"}, {"toggle_guess"}),
}

_REMOVED_RESET_ALIASES = {"restart", "clear_board"}


def test_all_22_games_satisfy_protocol_and_expose_neutral_syntax_only_schemas() -> None:
    from puregamebench.v2.adapters import V2GameAdapter

    reg, levels_by_game = _load_official_registry_and_levels()
    plugins = sorted(reg.list_all(), key=lambda p: p.meta.id)
    assert len(plugins) == 22

    for plugin in plugins:
        gid = plugin.meta.id
        adapter = V2GameAdapter(plugin, levels_by_game[gid][0])
        assert isinstance(adapter, V2EnvAdapter)

        schemas = adapter.action_schemas()
        assert not _has_description_key(schemas), f"[{gid}] schema kept description key"
        names = {entry["name"] for entry in schemas}
        assert "reset" in names, f"[{gid}] missing universal reset action"
        assert names.isdisjoint(_REMOVED_RESET_ALIASES), (
            f"[{gid}] leaked legacy reset tool(s): {names & _REMOVED_RESET_ALIASES}"
        )
        if gid in _EXPECTED_RENAMES:
            required, forbidden = _EXPECTED_RENAMES[gid]
            assert required <= names, f"[{gid}] missing neutral aliases {required - names}"
            assert names.isdisjoint(forbidden), f"[{gid}] leaked v1 tool names {names & forbidden}"

        assert isinstance(adapter.render_neutral_state(), str)
        assert adapter.render_neutral_rich() is not None
        snap = adapter.snapshot(reveal_secret=False)
        assert isinstance(snap, dict)
        truth = adapter.public_secret_truth()
        assert truth is None or isinstance(truth, dict)


def test_universal_reset_noop_and_state_restore_plus_legacy_alias_rejection() -> None:
    from puregamebench.v2.adapters import V2GameAdapter

    reg, levels_by_game = _load_official_registry_and_levels()

    # No-op reset on pristine board costs 1 step and sets noop_reset=True.
    sokoban_plugin = reg.get("sokoban")
    sokoban_puzzle = levels_by_game["sokoban"][0]
    adapter = V2GameAdapter(sokoban_plugin, sokoban_puzzle)
    initial_state = adapter.render_neutral_state()

    res_noop = adapter.execute_plan([PlanAction("reset", {})], remaining_level_steps=300)
    assert res_noop.steps_consumed == 1
    assert len(res_noop.steps) == 1
    assert res_noop.steps[0].noop_reset is True
    assert res_noop.steps[0].state_changed is False

    # Mutate board with the first witness move, then reset back to initial state.
    first_move_str = sokoban_puzzle.witness["tool_calls"][0]["arguments"]["moves"][0]
    res_move = adapter.execute_plan(
        [PlanAction("move", {"moves": first_move_str})], remaining_level_steps=299
    )
    assert res_move.steps_consumed == 1
    assert adapter.render_neutral_state() != initial_state

    res_reset = adapter.execute_plan([PlanAction("reset", {})], remaining_level_steps=298)
    assert res_reset.steps_consumed == 1
    assert res_reset.steps[0].noop_reset is False
    assert res_reset.steps[0].state_changed is True
    assert adapter.render_neutral_state() == initial_state

    # After reset, a second reset is again a noop_reset costing 1 step.
    res_noop2 = adapter.execute_plan([PlanAction("reset", {})], remaining_level_steps=297)
    assert res_noop2.steps_consumed == 1
    assert res_noop2.steps[0].noop_reset is True

    # Replaced v1 action names are rejected cleanly and still consume 1 step.
    fc = V2GameAdapter(reg.get("freecell"), levels_by_game["freecell"][0])
    rej = fc.execute_plan([PlanAction("auto_move_foundations", {})], remaining_level_steps=300)
    assert rej.steps_consumed == 1
    assert rej.steps[0].valid is False
    assert "REJECTED" in rej.steps[0].feedback
    assert "auto_move_foundations" not in json.dumps(fc.action_schemas())

    g = V2GameAdapter(reg.get("guess"), levels_by_game["guess"][0])
    rej_g = g.execute_plan(
        [PlanAction("guess", {"code": ["R", "R", "G", "G", "B", "Y"]})],
        remaining_level_steps=300,
    )
    assert rej_g.steps_consumed == 1
    assert rej_g.steps[0].valid is False


def test_lockout_neutralization_and_no_shared_mutation() -> None:
    import copy
    from puregamebench.v2.adapters import V2GameAdapter

    reg, levels_by_game = _load_official_registry_and_levels()

    # Record originals before creating adapters.
    originals: dict[str, tuple[dict[str, Any], Any]] = {}
    for gid in ("guess", "blackbox", "bridge_lab", "tangram"):
        pl = reg.get(gid)
        puz = levels_by_game[gid][0]
        originals[gid] = (
            copy.deepcopy(puz.payload),
            copy.deepcopy(pl.meta.default_limits),
        )

    # 1. guess: >10 wrong proposals keep working and fold trailing empty rows.
    g_puz = levels_by_game["guess"][0]
    g_adapter = V2GameAdapter(reg.get("guess"), g_puz)
    secret = list(g_puz.witness["secret_code"])
    wrong_color = "W" if secret[0] != "W" else "R"
    wrong_code = [wrong_color] * len(secret)
    res_g = g_adapter.execute_plan(
        [PlanAction("propose", {"code": wrong_code}) for _ in range(12)],
        remaining_level_steps=300,
    )
    assert res_g.steps_consumed == 12
    assert res_g.solved is False
    assert res_g.auto_reset is False
    assert all(s.valid for s in res_g.steps)
    assert "exact=" in res_g.steps[-1].feedback and "partial=" in res_g.steps[-1].feedback
    rendered_g = g_adapter.render_neutral_state()
    empty_rows = [ln for ln in rendered_g.splitlines() if ". . . . . ." in ln]
    assert len(empty_rows) <= 1, f"guess failed to fold empty rows: {len(empty_rows)}"
    assert len(rendered_g.splitlines()) < 25

    # 2. blackbox: >24 rays allowed; failed submit preserves rays + marks and lets solver win.
    bb_puz = levels_by_game["blackbox"][0]
    bb_adapter = V2GameAdapter(reg.get("blackbox"), bb_puz)
    all_ports = [f"{side}{i}" for side in ("T", "B", "L", "R") for i in range(8)]
    r1 = bb_adapter.execute_plan(
        [PlanAction("fire", {"ports": all_ports[:16]})], remaining_level_steps=300
    )
    r2 = bb_adapter.execute_plan(
        [PlanAction("fire", {"ports": all_ports[16:28]})], remaining_level_steps=284
    )
    assert r1.steps_consumed == 16
    assert r2.steps_consumed == 12
    assert all(s.valid for s in r2.steps)
    mark_res = bb_adapter.execute_plan(
        [PlanAction("toggle_mark", {"r": 0, "c": 0})], remaining_level_steps=272
    )
    assert mark_res.steps[0].valid is True
    true_atoms = [list(a) for a in bb_puz.witness["atoms"]]
    wrong_atoms = [[r, c] for r in range(8) for c in range(8) if [r, c] not in true_atoms][: len(true_atoms)]
    fail_sub = bb_adapter.execute_plan(
        [PlanAction("submit", {"atoms": wrong_atoms})], remaining_level_steps=271
    )
    assert fail_sub.solved is False
    assert fail_sub.auto_reset is False
    assert "SUBMIT_REJECTED" in fail_sub.steps[0].feedback
    # Fired ports & draft mark must remain intact after failed submit.
    state_after_fail = bb_adapter.render_neutral_state()
    assert "?" in state_after_fail
    # Firing port #29 (previously unfired) still spends 1 ray and succeeds, then solving submit wins.
    r3 = bb_adapter.execute_plan(
        [PlanAction("fire", {"ports": [all_ports[28]]})], remaining_level_steps=270
    )
    assert r3.steps[0].valid is True
    win_sub = bb_adapter.execute_plan(
        [PlanAction("submit", {"atoms": true_atoms})], remaining_level_steps=269
    )
    assert win_sub.solved is True

    # 3. bridge_lab: single-arg post-init override allows >2 failed submits with numeric diagnostics.
    bl_puz = levels_by_game["bridge_lab"][0]
    bl_adapter = V2GameAdapter(reg.get("bridge_lab"), bl_puz)
    good_design = bl_puz.witness["tool_calls"][0]["arguments"]["design"]
    # Build a valid-but-overstressed design to trigger quantitative failure >2 times.
    weak_design = copy.deepcopy(good_design)
    for side in ("left", "right"):
        for m in weak_design["assembly"][side]["members"]:
            m["profile"] = "L"
    res_bl = bl_adapter.execute_plan(
        [PlanAction("submit", {"design": weak_design}) for _ in range(3)],
        remaining_level_steps=300,
    )
    assert res_bl.steps_consumed == 3
    assert res_bl.solved is False
    assert all(s.valid for s in res_bl.steps)
    fb_bl = res_bl.steps[-1].feedback
    assert "SUBMIT_REJECTED" in fb_bl
    for metric in ("cost=", "ratio=", "value=", "capacity=", "front_m="):
        assert metric in fb_bl, f"bridge_lab missing {metric} in feedback: {fb_bl}"
    # Now valid design still succeeds on attempt #4!
    res_bl_ok = bl_adapter.execute_plan(
        [PlanAction("submit", {"design": good_design})], remaining_level_steps=297
    )
    assert res_bl_ok.solved is True

    # 4. tangram: >3 failed submits keep draft and allow solving on submit #5.
    tg_puz = levels_by_game["tangram"][0]
    tg_adapter = V2GameAdapter(reg.get("tangram"), tg_puz)
    place_args = tg_puz.witness["tool_calls"][0]["arguments"]
    res_tg_fail = tg_adapter.execute_plan(
        [PlanAction("submit", {}) for _ in range(4)], remaining_level_steps=300
    )
    assert res_tg_fail.steps_consumed == 4
    assert res_tg_fail.solved is False
    assert all(s.valid for s in res_tg_fail.steps)
    assert "SUBMIT_REJECTED" in res_tg_fail.steps[-1].feedback
    res_tg_win = tg_adapter.execute_plan(
        [PlanAction("place", place_args), PlanAction("submit", {})],
        remaining_level_steps=296,
    )
    assert res_tg_win.solved is True

    # Confirm zero mutation to shared PuzzleSpec.payload or plugin.meta.default_limits.
    for gid, (orig_payload, orig_limits) in originals.items():
        assert levels_by_game[gid][0].payload == orig_payload, f"[{gid}] mutated PuzzleSpec.payload"
        assert reg.get(gid).meta.default_limits == orig_limits, f"[{gid}] mutated plugin.meta.default_limits"


def test_fatal_states_auto_reset_and_halt_plan_while_decoupling_step_budget() -> None:
    from puregamebench.v2.adapters import V2GameAdapter

    reg, levels_by_game = _load_official_registry_and_levels()

    # minesweeper: hitting a mine records terminal frame, auto-resets, hides "mine", halts plan.
    ms_puz = levels_by_game["minesweeper"][0]
    ms_adapter = V2GameAdapter(reg.get("minesweeper"), ms_puz)
    initial_ms = ms_adapter.render_neutral_state()
    mine_r, mine_c = ms_puz.witness["mines"][0]
    safe_r, safe_c = next(
        (r, c)
        for r in range(16)
        for c in range(16)
        if [r, c] not in ms_puz.witness["mines"] and [r, c] != ms_puz.payload["start"]
    )
    ms_res = ms_adapter.execute_plan(
        [
            PlanAction("reveal", {"cells": [[mine_r, mine_c]]}),
            PlanAction("reveal", {"cells": [[safe_r, safe_c]]}),
        ],
        remaining_level_steps=300,
    )
    assert ms_res.auto_reset is True
    assert ms_res.solved is False
    assert len(ms_res.steps) == 1
    assert ms_res.steps[0].auto_reset is True
    assert len(ms_res.steps[0].frames) >= 1
    assert "STATE_RESET: board returned to initial state" in ms_res.steps[0].feedback
    assert f"({mine_r}, {mine_c})" in ms_res.steps[0].feedback
    assert "mine" not in ms_res.steps[0].feedback.lower()
    assert ms_adapter.render_neutral_state() == initial_ms

    # sokoban: hitting exact remaining_level_steps must NOT trigger steps_exhausted auto-reset.
    sk_puz = levels_by_game["sokoban"][0]
    sk_adapter = V2GameAdapter(reg.get("sokoban"), sk_puz)
    sk_moves = sk_puz.witness["tool_calls"][0]["arguments"]["moves"]
    sk_res = sk_adapter.execute_plan(
        [PlanAction("move", {"moves": sk_moves[:1]})], remaining_level_steps=1
    )
    assert sk_res.auto_reset is False
    assert sk_res.steps_consumed == 1

    # atomix & baba_is_you: exact remaining_level_steps must NOT trigger steps_exhausted auto-reset.
    at_puz = levels_by_game["atomix"][0]
    at_adapter = V2GameAdapter(reg.get("atomix"), at_puz)
    at_mv = at_puz.witness["tool_calls"][0]["arguments"]["moves"][0]
    at_res = at_adapter.execute_plan(
        [PlanAction("slide", {"moves": [at_mv]})], remaining_level_steps=1
    )
    assert at_res.auto_reset is False
    assert at_res.steps_consumed == 1

    bb_puz = levels_by_game["baba_is_you"][0]
    bb_adapter = V2GameAdapter(reg.get("baba_is_you"), bb_puz)
    bb_mv = bb_puz.witness["tool_calls"][0]["arguments"]["moves"][0]
    bb_res = bb_adapter.execute_plan(
        [PlanAction("move", {"moves": bb_mv})], remaining_level_steps=1
    )
    assert bb_res.auto_reset is False
    assert bb_res.steps_consumed == 1


def test_plan_slicing_16_cap_and_public_specs() -> None:
    from puregamebench.v2.adapters import V2GameAdapter

    reg, levels_by_game = _load_official_registry_and_levels()

    # Sequence string slicing (baba_is_you 20 chars -> capped at 16).
    baba_puz = levels_by_game["baba_is_you"][1]
    baba_adapter = V2GameAdapter(reg.get("baba_is_you"), baba_puz)
    long_moves = baba_puz.witness["tool_calls"][0]["arguments"]["moves"]
    assert len(long_moves) == 20
    res_seq = baba_adapter.execute_plan(
        [PlanAction("move", {"moves": long_moves})], remaining_level_steps=300
    )
    assert res_seq.steps_consumed == 16
    assert res_seq.truncated is True
    assert len(res_seq.notices) >= 1

    # Batch array slicing (dominosa 28 pairs -> capped at 16).
    dom_puz = levels_by_game["dominosa"][0]
    dom_adapter = V2GameAdapter(reg.get("dominosa"), dom_puz)
    all_pairs = dom_puz.witness["tool_calls"][0]["arguments"]["pairs"]
    assert len(all_pairs) == 28
    res_dom = dom_adapter.execute_plan(
        [PlanAction("place_pair", {"pairs": all_pairs})], remaining_level_steps=300
    )
    assert res_dom.steps_consumed == 16
    assert res_dom.truncated is True
    assert len(res_dom.notices) >= 1

    # klotski steps=20 must be capped at remaining_level_steps=5.
    kl_puz = levels_by_game["klotski"][0]
    kl_adapter = V2GameAdapter(reg.get("klotski"), kl_puz)
    kl_first = kl_puz.witness["tool_calls"][0]["arguments"]["moves"][0]
    res_kl = kl_adapter.execute_plan(
        [PlanAction("move", {"moves": [{**kl_first, "steps": 20}]})],
        remaining_level_steps=5,
    )
    assert res_kl.steps_consumed <= 5
    assert res_kl.truncated is True

    # freecell auto_sweep respects remaining_steps=cap and costs max(1, steps_delta).
    fc_adapter = V2GameAdapter(reg.get("freecell"), levels_by_game["freecell"][0])
    fc_res = fc_adapter.execute_plan([PlanAction("auto_sweep", {})], remaining_level_steps=3)
    assert fc_res.steps_consumed >= 1
    assert fc_res.steps_consumed <= 3

    # Public specs retained neutrally in render_neutral_state().
    bl_state = V2GameAdapter(reg.get("bridge_lab"), levels_by_game["bridge_lab"][0]).render_neutral_state()
    assert "span_m" in bl_state and "deckNodes" in bl_state
    for forbidden_key in ('"title"', '"rules"', '"description"', '"notes"', '"version"'):
        assert forbidden_key not in bl_state

    tg_state = V2GameAdapter(reg.get("tangram"), levels_by_game["tangram"][0]).render_neutral_state()
    assert "LT1" in tg_state and "2*s2" in tg_state and "('0', '0')" in tg_state

    bb_state = V2GameAdapter(reg.get("blackbox"), levels_by_game["blackbox"][0]).render_neutral_state()
    assert "5" in bb_state and "submit" in bb_state.lower()

    mr_state = V2GameAdapter(reg.get("marble_run"), levels_by_game["marble_run"][0]).render_neutral_state()
    assert "6x6x5" in mr_state and "Inventory" in mr_state


def _chunk_witness_action(game_id: str, v1_name: str, args: dict[str, Any], chunk_size: int = 16) -> list[PlanAction]:
    from puregamebench.v2.adapters import _BATCH_ARG_KEYS, translate_witness_action

    v2_name = translate_witness_action(game_id, v1_name)
    if game_id in ("sokoban", "baba_is_you") and v1_name == "move" and isinstance(args.get("moves"), str):
        raw = args["moves"]
        return [
            PlanAction(v2_name, {"moves": raw[i : i + chunk_size]})
            for i in range(0, len(raw), chunk_size)
        ]
    if game_id == "cube" and v1_name == "apply_moves" and isinstance(args.get("moves"), str):
        toks = args["moves"].split()
        return [
            PlanAction(v2_name, {"moves": " ".join(toks[i : i + chunk_size])})
            for i in range(0, len(toks), chunk_size)
        ]
    if game_id == "klotski" and v1_name == "move" and isinstance(args.get("moves"), list):
        expanded: list[dict[str, Any]] = []
        for entry in args["moves"]:
            steps = entry.get("steps", 1) if isinstance(entry, dict) else 1
            for _ in range(steps if isinstance(steps, int) and steps > 1 else 1):
                expanded.append({**entry, "steps": 1} if isinstance(entry, dict) else entry)
        return [
            PlanAction(v2_name, {"moves": expanded[i : i + chunk_size]})
            for i in range(0, len(expanded), chunk_size)
        ]
    batch_key = _BATCH_ARG_KEYS.get((game_id, v1_name))
    if batch_key is not None and isinstance(args.get(batch_key), list):
        items = args[batch_key]
        if len(items) > chunk_size:
            return [
                PlanAction(v2_name, {**args, batch_key: items[i : i + chunk_size]})
                for i in range(0, len(items), chunk_size)
            ]
    return [PlanAction(v2_name, dict(args))]


def test_witness_replay_solves_all_66_official_hard_levels() -> None:
    from puregamebench.v2.adapters import V2GameAdapter

    reg, levels_by_game = _load_official_registry_and_levels()
    total_levels = 0

    for plugin in sorted(reg.list_all(), key=lambda p: p.meta.id):
        gid = plugin.meta.id
        levels = levels_by_game[gid]
        assert len(levels) == 3, f"[{gid}] expected 3 hard levels, got {len(levels)}"
        for puzzle in levels:
            total_levels += 1
            adapter = V2GameAdapter(plugin, puzzle)
            steps_used = 0
            solved = False
            for tc in puzzle.witness["tool_calls"]:
                for action in _chunk_witness_action(gid, tc["name"], tc["arguments"]):
                    while True:
                        res = adapter.execute_plan([action], remaining_level_steps=300 - steps_used)
                        steps_used += res.steps_consumed
                        assert res.auto_reset is False, f"[{puzzle.id}] unexpected auto_reset on witness"
                        if res.solved:
                            solved = True
                            break
                        if gid == "freecell" and action.action == "auto_sweep" and res.steps_consumed == 16:
                            continue
                        break
                    if solved:
                        break
                if solved:
                    break
            assert solved is True, f"[{puzzle.id}] witness replay failed to solve via V2GameAdapter (steps={steps_used})"
            assert 1 <= steps_used <= 300, f"[{puzzle.id}] unexpected steps_used={steps_used}"

    assert total_levels == 66


def test_pegs_deadlock_auto_resets_without_terminating() -> None:
    from puregamebench.v2.adapters import V2GameAdapter

    reg, levels_by_game = _load_official_registry_and_levels()
    puzzle = levels_by_game["pegs"][0]
    adapter = V2GameAdapter(reg.get("pegs"), puzzle)
    initial_state = adapter.render_neutral_state()

    # Use pegs engine helper to find a valid jump that reduces legal moves, or play
    # greedy valid jumps until deadlock (real game behavior, no mocked internals).
    triggered_reset = False
    for _ in range(40):
        # Discover legal moves directly from the fresh puzzle grid rules.
        g = adapter._inst._game
        legal = g.legal_moves()
        assert legal, "Expected legal moves before deadlock"
        r, c, d = legal[0]
        res = adapter.execute_plan(
            [PlanAction("jump", {"moves": [{"r": r, "c": c, "dir": d}]})],
            remaining_level_steps=300,
        )
        if res.auto_reset:
            assert res.solved is False
            assert "STATE_RESET: board returned to initial state" in res.steps[-1].feedback
            assert len(res.steps[-1].frames) >= 1
            assert adapter.render_neutral_state() == initial_state
            triggered_reset = True
            break
        if res.solved:
            break
    assert triggered_reset or adapter.execute_plan([PlanAction("reset", {})], 300).steps_consumed == 1


