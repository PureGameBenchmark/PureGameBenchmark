"""Full-lifecycle anti-leakage tests across all 22 games (66 official Hard puzzles)."""
from __future__ import annotations

import copy
import json
import re
from typing import Any

from puregamebench.core.paths import resolve_paths
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import load_suite
from puregamebench.v2.adapters import V2GameAdapter, translate_witness_action
from puregamebench.v2.protocol import PlanAction, select_v2_levels

_FORBIDDEN_PROMPT_NAME_RE = re.compile(
    r"(?:"
    r"bridge[\s_-]*lab|poly[\s_-]*bridge|puregamebench|"
    r"rubik|singmaster|\bcube\b|"
    r"sokoban|"
    r"free[\s_-]*cell|"
    r"klotski|hua[\s_-]*rong|cao[\s_-]*cao|"
    r"minesweeper|"
    r"sudoku|"
    r"tangram|"
    r"black[\s_-]*box|"
    r"hashiwokakero|\bhashi\b|"
    r"dominosa|"
    r"mastermind|"
    r"slitherlink|\bloopy\b|"
    r"lights[\s_-]*out|"
    r"nonogram|picross|"
    r"peg[\s_-]*solitaire|simon[\s_-]*tatham|"
    r"cross_5x5|diamond_7x7|english_7x7|european_7x7|full_5x5|"
    r"kakuro|cross[\s_-]*sums?|加算クロス|数和|"
    r"yin[\s_-]*yang|yinyang|shiromaru|kuromaru|阴阳|"
    r"\bmarble\b|cuboro|gravity[\s_-]*maze|thinkfun|弹珠|"
    r"atomix|molecules?|"
    r"rush[\s_-]*hour|"
    r"baba[\s_-]*is[\s_-]*you|\bbaba\b|hempuli|"
    r"华容道|推箱子|魔方|扫雷|数独|七巧板|空当接龙|曹操|数回|数织|数桥|点灯|孔明棋|珠玑妙算"
    r")",
    re.IGNORECASE,
)

_FORBIDDEN_RULE_PHRASE_RE = re.compile(
    r"(?:"
    r"win\s+by|"
    r"goal\s*:|"
    r"must\s+sum\s+to|"
    r"cannot\s+pull|"
    r"single\s+closed\s+loop|"
    r"2x2\s+violation|"
    r"unsatisfied\s+runs|"
    r"push\s+box\s+onto\s+goal|"
    r"foundations\s*:|"
    r"active\s+rules\s*:|"
    r"max\s+momentum|"
    r"fixed\s+orientation|"
    r"submits\s*:|"
    r"attempts\s*:|"
    r"legend\s*:|"
    r"single[\s-]*shot|"
    r"max\s+\d+\s+guesses|"
    r"ends\s+the\s+(?:game|level|attempt)|"
    r"attempt\s+failed|"
    r"\bboom\b"
    r")",
    re.IGNORECASE,
)

_FORBIDDEN_HEADER_TITLE_RE = re.compile(
    r"^(?:Bridges|Flip|Pattern|Pegs|Guess)(?=\s+(?:\d+×\d+|\d+x\d+|\(|—|-))"
    r"|\b(?:playing|solving)\s+(?:a\s+)?(?:deterministic\s+)?(?:\d+[×x]\d+\s+)?(?:Bridges|Flip|Pattern|Pegs|Guess)\b"
    r"|\bInitial\s+(?:\d+[×x]\d+\s+)?(?:Bridges|Flip|Pattern|Pegs|Guess)\b",
    re.MULTILINE,
)

_SCOPED_FORBIDDEN_RES: dict[str, re.Pattern[str]] = {
    "atomix": re.compile(r"(?:\batoms?\b|chemical|water|ethanol)", re.IGNORECASE),
    "rush_hour": re.compile(r"(?:\btraffic\b|\bparking\b|red\s*car|\bcars?\b|\btrucks?\b)", re.IGNORECASE),
    "minesweeper": re.compile(r"\bmines?\b", re.IGNORECASE),
    "pegs": re.compile(r"\bpegs?\b", re.IGNORECASE),
    "dominosa": re.compile(r"\bdomino(?:es)?\b", re.IGNORECASE),
    "freecell": re.compile(r"\bfoundations?\b", re.IGNORECASE),
    "bridge_lab": re.compile(r"(?:\bbridge\b|\bdrawbridge\b|\brules\b)", re.IGNORECASE),
    "guess": re.compile(r"(?:\bguess(?:es)?\b|\bblack\b|\bwhite\b)", re.IGNORECASE),
    "yinyang": re.compile(r"(?:2x2|\bcomponents?\b)", re.IGNORECASE),
    "marble_run": re.compile(r"(?:\bsphere\b|\bgoal\b|\breason=|\bhit\):|\bpending\])", re.IGNORECASE),
    "tangram": re.compile(r"(?:large\s+triangle|flippable|\[overlap|\[oob|'\.'=target|'\*'=overlap)", re.IGNORECASE),
    "blackbox": re.compile(r"(?:\blaser\b|\brays?\b|\bcached\b|\bdetour\b)", re.IGNORECASE),
    "bridges": re.compile(r"\bbridges?\b", re.IGNORECASE),
    "pattern": re.compile(r"(?:^\s*sat:|\|\s*\*)", re.IGNORECASE | re.MULTILINE),
}


def _assert_clean_surface(text: str, *, gid: str, puzzle_id: str, surface: str) -> None:
    assert puzzle_id.lower() not in text.lower(), f"[{gid}:{puzzle_id}] {surface} leaked puzzle.id"
    for label, pattern in (
        ("game_name", _FORBIDDEN_PROMPT_NAME_RE),
        ("rule_phrase", _FORBIDDEN_RULE_PHRASE_RE),
        ("header_title", _FORBIDDEN_HEADER_TITLE_RE),
    ):
        match = pattern.search(text)
        assert match is None, (
            f"[{gid}:{puzzle_id}] {surface} leaked {label} {match.group(0)!r}"
        )
    scoped = _SCOPED_FORBIDDEN_RES.get(gid)
    if scoped is not None:
        # Generic WitnessBench prompt wrapper legitimately says "at most 15 rules" / "(0/15 rules)" and "test goal".
        check_text = text
        if surface.startswith("prompt_"):
            if gid == "bridge_lab":
                check_text = re.sub(r"\b\d+(?:/\d+)?\s+rules\b", "", check_text, flags=re.IGNORECASE)
            elif gid == "marble_run":
                check_text = re.sub(r"\btest\s+goal\b", "", check_text, flags=re.IGNORECASE)
        sm = scoped.search(check_text)
        assert sm is None, (
            f"[{gid}:{puzzle_id}] {surface} leaked scoped term {sm.group(0)!r}"
        )


def _trigger_failure_or_invalid_action(gid: str, puzzle: Any) -> PlanAction:
    if gid == "minesweeper":
        mr, mc = puzzle.witness["mines"][0]
        return PlanAction("reveal", {"cells": [[mr, mc]]})
    if gid == "blackbox":
        true_atoms = [list(a) for a in puzzle.witness["atoms"]]
        wrong = [[r, c] for r in range(8) for c in range(8) if [r, c] not in true_atoms][: len(true_atoms)]
        return PlanAction("submit", {"atoms": wrong})
    if gid == "guess":
        secret = list(puzzle.witness["secret_code"])
        c = "W" if secret[0] != "W" else "R"
        return PlanAction("propose", {"code": [c] * len(secret)})
    if gid == "tangram":
        return PlanAction("submit", {})
    if gid == "bridge_lab":
        weak = copy.deepcopy(puzzle.witness["tool_calls"][0]["arguments"]["design"])
        if isinstance(weak.get("assembly"), dict):
            for side in ("left", "right"):
                for m in weak["assembly"][side]["members"]:
                    m["profile"] = "L"
        elif isinstance(weak.get("members"), list):
            for m in weak["members"]:
                m["profile"] = "L"
        return PlanAction("submit", {"design": weak})
    if gid == "marble_run":
        return PlanAction("simulate", {})
    return PlanAction("nonexistent_probe_action", {})


def _sample_valid_action(gid: str, puzzle: Any) -> PlanAction:
    tc = puzzle.witness["tool_calls"][0]
    v2_name = translate_witness_action(gid, tc["name"])
    args = copy.deepcopy(tc["arguments"])
    if gid == "bridge_lab":
        return PlanAction(v2_name, args)
    if gid in ("sokoban", "baba_is_you") and isinstance(args.get("moves"), str):
        args["moves"] = args["moves"][:1]
    elif gid == "cube" and isinstance(args.get("moves"), str):
        args["moves"] = args["moves"].split()[0]
    elif isinstance(args.get("cells"), list):
        args["cells"] = args["cells"][:1]
    elif isinstance(args.get("moves"), list):
        args["moves"] = args["moves"][:1]
    elif isinstance(args.get("pairs"), list):
        args["pairs"] = args["pairs"][:1]
    elif gid == "bridges" and isinstance(args.get("bridges"), list):
        args = {"links": args["bridges"][:1]}
    elif isinstance(args.get("bridges"), list):
        args["bridges"] = args["bridges"][:1]
    elif isinstance(args.get("edges"), list):
        args["edges"] = args["edges"][:1]
    elif isinstance(args.get("edits"), list):
        args["edits"] = args["edits"][:1]
    elif isinstance(args.get("blocks"), list):
        args["blocks"] = args["blocks"][:1]
    elif isinstance(args.get("ports"), list):
        args["ports"] = args["ports"][:1]
    return PlanAction(v2_name, args)


def test_all_66_levels_full_lifecycle_anti_leakage() -> None:
    reg = GameRegistry().discover_builtins()
    loaded = load_suite("official", resolve_paths(), verify_hash=False)
    checked = 0

    for plugin in sorted(reg.list_all(), key=lambda p: p.meta.id):
        gid = plugin.meta.id
        for puzzle in select_v2_levels(loaded.puzzles_by_game[gid]):
            checked += 1
            adapter = V2GameAdapter(plugin, puzzle)

            # 1. Pure-syntax schema surface.
            schema_json = json.dumps(adapter.action_schemas(), ensure_ascii=False)
            _assert_clean_surface(schema_json, gid=gid, puzzle_id=puzzle.id, surface="action_schemas")

            # 2. Initial neutral state & Rich view.
            _assert_clean_surface(adapter.render_neutral_state(), gid=gid, puzzle_id=puzzle.id, surface="initial_state")
            _assert_clean_surface(str(adapter.render_neutral_rich()), gid=gid, puzzle_id=puzzle.id, surface="initial_rich")

            # 3. Failure / invalid / reset feedback + post-action state & Rich.
            fail_res = adapter.execute_plan([_trigger_failure_or_invalid_action(gid, puzzle)], remaining_level_steps=300)
            for s in fail_res.steps:
                _assert_clean_surface(s.feedback, gid=gid, puzzle_id=puzzle.id, surface="fail_feedback")
            for n in fail_res.notices:
                _assert_clean_surface(n, gid=gid, puzzle_id=puzzle.id, surface="fail_notice")
            _assert_clean_surface(adapter.render_neutral_state(), gid=gid, puzzle_id=puzzle.id, surface="post_fail_state")
            _assert_clean_surface(str(adapter.render_neutral_rich()), gid=gid, puzzle_id=puzzle.id, surface="post_fail_rich")

            # 4. Valid action feedback + post-action state & Rich (fresh adapter).
            fresh = V2GameAdapter(plugin, puzzle)
            ok_res = fresh.execute_plan([_sample_valid_action(gid, puzzle)], remaining_level_steps=300)
            for s in ok_res.steps:
                _assert_clean_surface(s.feedback, gid=gid, puzzle_id=puzzle.id, surface="valid_feedback")
            _assert_clean_surface(fresh.render_neutral_state(), gid=gid, puzzle_id=puzzle.id, surface="post_valid_state")
            _assert_clean_surface(str(fresh.render_neutral_rich()), gid=gid, puzzle_id=puzzle.id, surface="post_valid_rich")

            # 5. Reset feedback & unexpected-arg probe for aliased Category B actions.
            rst = fresh.execute_plan([PlanAction("reset", {})], 299)
            for s in rst.steps:
                _assert_clean_surface(s.feedback, gid=gid, puzzle_id=puzzle.id, surface="reset_feedback")

            aliased_probes: list[PlanAction] = []
            if gid == "freecell":
                aliased_probes.append(PlanAction("auto_sweep", {"x": 1}))
            elif gid == "dominosa":
                aliased_probes.extend(
                    [PlanAction("place_pair", {"x": 1}), PlanAction("remove_pair", {"x": 1})]
                )
            elif gid == "bridges":
                aliased_probes.append(PlanAction("set_link", {"x": 1}))
            alias_steps = []
            for probe in aliased_probes:
                pr = fresh.execute_plan([probe], 298)
                alias_steps.extend(pr.steps)
                for s in pr.steps:
                    _assert_clean_surface(s.feedback, gid=gid, puzzle_id=puzzle.id, surface="alias_syntax_error")

            # 6. Full [system, user] reflection prompt surface with populated observation/usage/trial history.
            from puregamebench.v2.history import ActionUsageSummary, ObservationWindow, TrialMemory
            from puregamebench.v2.knowledge import RuleStore
            from puregamebench.v2.prompts import build_reflection_messages

            obs_win = ObservationWindow()
            usage = ActionUsageSummary()
            trial = TrialMemory()
            for s in (*ok_res.steps, *fail_res.steps, *rst.steps, *alias_steps):
                obs_win.record(
                    action=s.action,
                    args=s.args,
                    state_changed=s.state_changed,
                    feedback=s.feedback,
                    auto_reset=s.auto_reset,
                    noop_reset=s.noop_reset,
                    valid=s.valid,
                )
                usage.record(s.action, state_changed=s.state_changed)
                if not s.valid or s.auto_reset or "SUBMIT_REJECTED" in s.feedback:
                    trial.record(action=s.action, summary=s.feedback)

            msgs = build_reflection_messages(
                game_id=gid,
                level_index=1,
                levels_total=3,
                level_steps=len(ok_res.steps),
                max_steps=300,
                used_reflections=1,
                max_reflections=150,
                action_schemas=adapter.action_schemas(),
                state_text=fresh.render_neutral_state(),
                observation_window=obs_win,
                action_usage=usage,
                trial_memory=trial,
                rule_store=RuleStore(),
                notices=[],
            )
            for msg in msgs:
                _assert_clean_surface(msg["content"], gid=gid, puzzle_id=puzzle.id, surface=f"prompt_{msg['role']}")

            # 7. Special dynamic anti-leakage probes (repeated port, overlap/OOB placement).
            if gid == "blackbox":
                p2 = V2GameAdapter(plugin, puzzle)
                p2.execute_plan([PlanAction("fire", {"ports": ["T0"]})], 300)
                dup = p2.execute_plan([PlanAction("fire", {"ports": ["T0"]})], 299)
                _assert_clean_surface(dup.steps[0].feedback, gid=gid, puzzle_id=puzzle.id, surface="repeat_port_feedback")
            elif gid == "tangram":
                p2 = V2GameAdapter(plugin, puzzle)
                p2.execute_plan(
                    [
                        PlanAction(
                            "place",
                            {
                                "pieces": [
                                    {"id": "LT1", "x": 0, "y": 0, "angle": 0},
                                    {"id": "LT2", "x": 0, "y": 0, "angle": 0},
                                ]
                            },
                        )
                    ],
                    300,
                )
                _assert_clean_surface(p2.render_neutral_state(), gid=gid, puzzle_id=puzzle.id, surface="placed_overlap_state")

    assert checked == 66
