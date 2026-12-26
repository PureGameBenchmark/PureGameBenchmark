"""Cross-stack registry, manifest, and scoring parity checks across all 22 games."""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from puregamebench.core.paths import resolve_paths
from puregamebench.core.protocol import (
    GAME_PROMPT_CODES,
    HISTORICAL_OFFICIAL_MANIFEST_GAMES,
    OFFICIAL_PUZZLES_PER_GAME,
    OFFICIAL_PUZZLES_PER_TIER,
    OFFICIAL_SUITE_VERSION,
    OPT_IN_ONLY_GAMES,
    StepBudget,
    TIER_MAX_SCORES,
    TIER_WEIGHTS,
    game_prompt_code,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import load_suite

EXPECTED_22_GAMES: frozenset[str] = frozenset(
    {
        "sokoban",
        "cube",
        "bridge_lab",
        "sudoku",
        "minesweeper",
        "freecell",
        "klotski",
        "tangram",
        "blackbox",
        "bridges",
        "loopy",
        "dominosa",
        "guess",
        "pattern",
        "flip",
        "pegs",
        "kakuro",
        "yinyang",
        "marble_run",
        "atomix",
        "rush_hour",
        "baba_is_you",
    }
)

OFFICIAL_V1_3_FILE_HASHES: dict[str, str] = {
    "atomix": "337e45fc288fb245ee0365465e26c47b6a6424554167bd3a53ae6aada8901f6f",
    "baba_is_you": "0d1e07e44117d15e4115e1e43fad95d7546d2f381d24db9df9047a74c2c73121",
    "blackbox": "f6bf6656fb6ab26a8e0774dc64924e7d86fa3c4bdba3821bf09d27f047d5ea32",
    "bridge_lab": "68978eb9896f26ceca11bc961684e34fee060129bd92af346f31fba145b738b0",
    "bridges": "047e8aba7021fb8bf0cbc61abbf55c5b6a5b4a1ef4192c73d229faad13f2de78",
    "cube": "7e2e30389a0f90300b44ede5f5f811d0fcf48a03af089c60d0c45d104c09c038",
    "dominosa": "60036edd898bf4a8f2c289aa1d3c9a8722f3e0e1985f2c204c3694f83f1ea5f9",
    "flip": "d4409f5d6429ba67069d7d211a52e98d8435b8fc1c30f149c6432f6cda9a4fa7",
    "freecell": "6fcf124fb340dff88a0ff80b04cbe1973382f2eebae92f17028e1b6cc7baad83",
    "guess": "f70c9481a401bab55c6b8ae9f37e82346b0ab392cfa85dd081cdf4897e27e340",
    "kakuro": "18f890a089dd417c1e44eb95760da4c2cd69ccfbfbaf4dfca3099c0a13b7967b",
    "klotski": "d9b476bb925c1808a690ac1c083630d72af8142fa51b8ca77b28a5b34bae7fde",
    "loopy": "7bfc73b175a1bbd7ca42e4e8791101a0a11e9220e8f0c8b86fd7fede284ebfc8",
    "marble_run": "8e49a3cc7313bf2e7a5b67eed0d429bffd94e18d39c74f73f0621c54e59a7cc4",
    "minesweeper": "0eb5038e15108b6170f5694260ed6005a74a76cd0acc36333449b40a4a5d8a6a",
    "pattern": "910ecbe1ffdaa8664087675e88f13c1f2a3858a089d6a9bf7341d33db469b133",
    "pegs": "391e38e0bf0c1a832e04bb59c4564402c8ccbfd42edb3c5920c131ada5782bff",
    "rush_hour": "42bb0b4e0500c454c02404ff864584ad63bc0f759d7c53e4b2ae5eaddec81106",
    "sokoban": "c12fd93bb3f13a175415ed1d4620f02bebc270d8a2dd18945b9944d7e7bd2905",
    "sudoku": "472364b0308c04a7c3bf3e3be7e5916717912177c5f5ca683be3aa4930518612",
    "tangram": "2a4833c24892da33a9162c92ccecbab98792e08d7700751318ebf53b0b3ac60e",
    "yinyang": "507d4e73fa88cf7273bf0657c0384bcb46653dcfc564321b7e907b7b99a19449",
}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REGISTRY_TS_IMPORT_RE = re.compile(r'import\s+["\']\./([a-z0-9_]+)\.ts["\'];')
_REGISTER_SCENE_CALL_RE = re.compile(r'registerScene\(\s*["\']([a-z0-9_]+)["\']\s*,')


def test_python_registry_discovers_all_22_games_with_rules_v1() -> None:
    reg = GameRegistry().discover_builtins()
    plugins = reg.list_all()
    discovered_ids = {p.meta.id for p in plugins}

    assert discovered_ids == EXPECTED_22_GAMES
    assert len(plugins) == 22

    for plugin in plugins:
        assert plugin.meta.rules_version == "1.0", (
            f"[{plugin.meta.id}] expected rules_version='1.0', got {plugin.meta.rules_version!r}"
        )
        for tier in ("easy", "medium", "hard"):
            assert tier in plugin.meta.default_limits
            assert plugin.meta.default_limits[tier].max_duration_sec == 600, (
                f"[{plugin.meta.id}:{tier}] expected 600s timeout, "
                f"got {plugin.meta.default_limits[tier].max_duration_sec}"
            )


def test_frontend_registry_matches_python_registry_22_games() -> None:
    py_ids = {p.meta.id for p in GameRegistry().discover_builtins().list_all()}
    scenes_dir = _REPO_ROOT / "web" / "src" / "scenes"
    registry_ts = scenes_dir / "registry.ts"
    assert registry_ts.is_file()

    ts_imports = _REGISTRY_TS_IMPORT_RE.findall(registry_ts.read_text(encoding="utf-8"))
    assert len(ts_imports) == len(set(ts_imports)), "Duplicate scene imports in web/src/scenes/registry.ts"
    frontend_imported_ids = set(ts_imports)
    assert frontend_imported_ids == py_ids, (
        f"Frontend registry mismatch: missing={sorted(py_ids - frontend_imported_ids)}, "
        f"extra={sorted(frontend_imported_ids - py_ids)}"
    )

    registered_scene_ids: set[str] = set()
    for scene_id in sorted(frontend_imported_ids):
        scene_file = scenes_dir / f"{scene_id}.ts"
        assert scene_file.is_file(), f"Missing Three.js scene module: {scene_file}"
        src = scene_file.read_text(encoding="utf-8")
        matches = _REGISTER_SCENE_CALL_RE.findall(src)
        assert scene_id in matches, (
            f"{scene_file} does not call registerScene({scene_id!r}, ...); found {matches!r}"
        )
        registered_scene_ids.update(matches)

    assert registered_scene_ids == EXPECTED_22_GAMES


def test_official_v1_3_manifest_immutability_and_scoring() -> None:
    import hashlib

    paths = resolve_paths()
    assert isinstance(paths.official_dir, Path)
    manifest_path = paths.official_dir / "manifest.json"
    assert manifest_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["suite_type"] == "official"
    assert manifest["suite_version"] == OFFICIAL_SUITE_VERSION == "v1.3"
    assert manifest["suite_id"] == "v1.3"

    manifest_games = manifest["games"]
    assert set(manifest_games.keys()) == EXPECTED_22_GAMES
    assert set(OFFICIAL_V1_3_FILE_HASHES.keys()) == EXPECTED_22_GAMES
    assert len(HISTORICAL_OFFICIAL_MANIFEST_GAMES["v1.0"]) == 16
    assert len(HISTORICAL_OFFICIAL_MANIFEST_GAMES["v1.1"]) == 19
    assert len(HISTORICAL_OFFICIAL_MANIFEST_GAMES["v1.2"]) == 19

    # Immutability lock: all 19 prior v1.2 files + 3 new v1.3 files match frozen SHA-256 hashes.
    for gid, expected_hash in OFFICIAL_V1_3_FILE_HASHES.items():
        assert manifest_games[gid]["file_hash"] == expected_hash, (
            f"[{gid}] manifest file_hash drifted from official v1.3"
        )
        raw = (paths.official_dir / f"{gid}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected_hash, (
            f"[{gid}] on-disk SHA-256 drifted from official v1.3"
        )

    total_puzzles = 0
    tier_totals = {"easy": 0, "medium": 0, "hard": 0}
    max_weighted_score = 0

    for gid, entry in manifest_games.items():
        assert entry["rules_version"] == "1.0", f"[{gid}] manifest rules_version != '1.0'"
        assert entry["puzzle_count"] == OFFICIAL_PUZZLES_PER_GAME == 15, f"[{gid}] expected 15 puzzles"
        counts = entry["counts_by_tier"]
        assert counts == {
            "easy": OFFICIAL_PUZZLES_PER_TIER,
            "medium": OFFICIAL_PUZZLES_PER_TIER,
            "hard": OFFICIAL_PUZZLES_PER_TIER,
        }
        total_puzzles += int(entry["puzzle_count"])
        for tier, count in counts.items():
            tier_totals[tier] += int(count)
            max_weighted_score += int(count) * TIER_WEIGHTS[tier]

    assert total_puzzles == 330
    assert tier_totals == {"easy": 110, "medium": 110, "hard": 110}
    assert max_weighted_score == 22 * 30 == 660

    loaded = load_suite("official", paths, verify_hash=True)
    assert loaded.suite_version == "v1.3"
    assert set(loaded.puzzles_by_game.keys()) == EXPECTED_22_GAMES
    assert sum(len(ps) for ps in loaded.puzzles_by_game.values()) == 330

    actual_weighted_score = sum(
        TIER_WEIGHTS[p.tier]
        for puzzles in loaded.puzzles_by_game.values()
        for p in puzzles
    )
    assert actual_weighted_score == 660

    actual_v2_max_score = round(
        sum(
            TIER_MAX_SCORES[p.tier]
            for puzzles in loaded.puzzles_by_game.values()
            for p in puzzles
        ),
        4,
    )
    assert actual_v2_max_score == 22 * 37.5 == 825.0
    assert (actual_v2_max_score - actual_weighted_score) / actual_v2_max_score == 0.2

    assert OPT_IN_ONLY_GAMES == frozenset(
        {
            "atomix",
            "baba_is_you",
            "bridges",
            "dominosa",
            "flip",
            "kakuro",
            "marble_run",
            "rush_hour",
            "sudoku",
            "yinyang",
        }
    )
    assert OPT_IN_ONLY_GAMES < EXPECTED_22_GAMES
    default_core_games = EXPECTED_22_GAMES - OPT_IN_ONLY_GAMES
    assert len(default_core_games) == 12
    default_puzzles = [
        p
        for gid, puzzles in loaded.puzzles_by_game.items()
        if gid in default_core_games
        for p in puzzles
    ]
    assert len(default_puzzles) == 12 * 15 == 180
    default_v2_base = sum(TIER_WEIGHTS[p.tier] for p in default_puzzles)
    default_v2_max = round(sum(TIER_MAX_SCORES[p.tier] for p in default_puzzles), 4)
    assert default_v2_base == 12 * 30 == 360
    assert default_v2_max == 12 * 37.5 == 450.0
    assert (default_v2_max - default_v2_base) / default_v2_max == 0.2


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

_SCOPED_FORBIDDEN_PROMPT_RES: dict[str, re.Pattern[str]] = {
    "atomix": re.compile(r"(?:\batoms?\b|chemical|water|ethanol)", re.IGNORECASE),
    "rush_hour": re.compile(r"(?:\btraffic\b|\bparking\b|red\s*car|\bcars?\b|\btrucks?\b)", re.IGNORECASE),
}

_FORBIDDEN_HEADER_TITLE_RE = re.compile(
    r"^(?:Bridges|Flip|Pattern|Pegs|Guess)(?=\s+(?:\d+×\d+|\d+x\d+|\(|—|-))"
    r"|\b(?:playing|solving)\s+(?:a\s+)?(?:deterministic\s+)?(?:\d+[×x]\d+\s+)?(?:Bridges|Flip|Pattern|Pegs|Guess)\b"
    r"|\bInitial\s+(?:\d+[×x]\d+\s+)?(?:Bridges|Flip|Pattern|Pegs|Guess)\b",
    re.MULTILINE,
)


def _assert_no_game_name_leak(text: str, *, gid: str, puzzle_id: str, surface: str) -> None:
    assert puzzle_id.lower() not in text.lower(), (
        f"[{gid}:{puzzle_id}] {surface} leaked puzzle.id"
    )
    m = _FORBIDDEN_PROMPT_NAME_RE.search(text)
    assert m is None, (
        f"[{gid}:{puzzle_id}] {surface} leaked forbidden game term {m.group(0)!r}"
    )
    mh = _FORBIDDEN_HEADER_TITLE_RE.search(text)
    assert mh is None, (
        f"[{gid}:{puzzle_id}] {surface} leaked game title header {mh.group(0)!r}"
    )
    scoped_re = _SCOPED_FORBIDDEN_PROMPT_RES.get(gid)
    if scoped_re is not None:
        ms = scoped_re.search(text)
        assert ms is None, (
            f"[{gid}:{puzzle_id}] {surface} leaked scoped forbidden term {ms.group(0)!r}"
        )


def test_all_22_games_anonymize_prompts_with_fixed_game_codes() -> None:
    reg = GameRegistry().discover_builtins()
    plugins = reg.list_all()
    assert set(GAME_PROMPT_CODES.keys()) == EXPECTED_22_GAMES
    assert set(GAME_PROMPT_CODES.values()) == {f"game{i}" for i in range(1, 23)}
    assert GAME_PROMPT_CODES["kakuro"] == "game17"
    assert GAME_PROMPT_CODES["yinyang"] == "game18"
    assert GAME_PROMPT_CODES["marble_run"] == "game19"
    assert GAME_PROMPT_CODES["atomix"] == "game20"
    assert GAME_PROMPT_CODES["rush_hour"] == "game21"
    assert GAME_PROMPT_CODES["baba_is_you"] == "game22"
    for gid, code in GAME_PROMPT_CODES.items():
        assert game_prompt_code(gid) == code
    with pytest.raises(KeyError):
        game_prompt_code("unknown_game")

    loaded = load_suite("official", resolve_paths(), verify_hash=False)
    for plugin in plugins:
        gid = plugin.meta.id
        code = game_prompt_code(gid)
        code_re = re.compile(rf"\b{re.escape(code)}\b")
        other_codes_re = re.compile(
            r"\b(?:"
            + "|".join(re.escape(c) for k, c in GAME_PROMPT_CODES.items() if k != gid)
            + r")\b"
        )
        puzzles = loaded.puzzles_by_game[gid]

        for p in puzzles:
            inst = plugin.create_instance(p)
            sp = inst.system_prompt()
            im = inst.initial_message()
            asc = inst.render_ascii()
            tools_json = json.dumps(inst.tools(), ensure_ascii=False)

            assert code_re.search(sp), f"[{gid}:{p.id}] system_prompt missing {code!r}"
            assert code_re.search(im), f"[{gid}:{p.id}] initial_message missing {code!r}"
            assert not other_codes_re.search(sp), f"[{gid}:{p.id}] system_prompt mentions wrong game code"
            assert not other_codes_re.search(im), f"[{gid}:{p.id}] initial_message mentions wrong game code"

            for surface, blob in (
                ("system_prompt", sp),
                ("initial_message", im),
                ("render_ascii", asc),
                ("tools", tools_json),
            ):
                _assert_no_game_name_leak(blob, gid=gid, puzzle_id=p.id, surface=surface)

            if gid == "bridge_lab":
                assert '"version"' not in im, f"[{gid}:{p.id}] nested 'version' field leaked"
                assert '"generatorVersion"' not in im, f"[{gid}:{p.id}] nested 'generatorVersion' leaked"

            # Check runtime feedback across every puzzle (invalid call + witness replay to SOLVED)
            limits = plugin.meta.default_limits[p.tier]
            budget = StepBudget(
                remaining_steps=limits.max_steps,
                remaining_calls=limits.max_tool_calls,
                max_batch_size=limits.max_batch_size,
            )
            inst_err = plugin.create_instance(p)
            err_out = inst_err.apply_tool_call("__invalid_tool__", {}, budget)
            _assert_no_game_name_leak(
                err_out.feedback, gid=gid, puzzle_id=p.id, surface="invalid_feedback"
            )

            inst_ok = plugin.create_instance(p)
            witness_calls = p.witness["tool_calls"]
            assert witness_calls, f"[{gid}:{p.id}] missing witness tool_calls"
            out = None
            for raw_call in witness_calls:
                tool_name = raw_call["name"]
                args = (
                    raw_call.get("arguments")
                    if "arguments" in raw_call
                    else raw_call.get("input")
                ) or {}
                out = inst_ok.apply_tool_call(tool_name, args, budget)
                _assert_no_game_name_leak(
                    out.feedback, gid=gid, puzzle_id=p.id, surface=f"feedback:{tool_name}"
                )
                if out.terminal is not None:
                    break
            assert out is not None and out.terminal is not None and out.terminal.value == "solved", (
                f"[{gid}:{p.id}] witness replay did not solve (got {out.terminal if out else None!r})"
            )
