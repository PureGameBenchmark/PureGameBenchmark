"""Unit, contract, duplicate-color scoring, privacy, budget, and suite tests for guess (Mastermind)."""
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
from puregamebench.games.guess import (
    ALL_COLORS,
    GuessGame,
    GuessPlugin,
    compute_code_fingerprint,
    score_guess,
)
from puregamebench.games.guess.generator import (
    GUESS_TIER_SPECS,
    compute_guess_primary,
)
from puregamebench.games.guess.render import (
    build_guess_snapshot,
    guess_to_rich,
    render_guess_ascii,
)
from puregamebench.storage.db import BenchmarkDB
from puregamebench.storage.replay import read_replay
from puregamebench.suites import generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import verify_witness_budget
from tests.games.contract import assert_plugin_contract


def _make_custom_puzzle(
    secret_code: list[str],
    *,
    tier: Tier = "easy",
    colors: list[str] | None = None,
    allow_duplicates: bool | None = None,
    max_guesses: int = 10,
    puzzle_id: str | None = None,
) -> PuzzleSpec:
    plugin = GuessPlugin()
    exp_len, exp_colors, exp_dup, _ = GUESS_TIER_SPECS[tier]
    assert len(secret_code) == exp_len or colors is not None
    eff_colors = list(colors) if colors is not None else list(exp_colors)
    eff_dup = exp_dup if allow_duplicates is None else allow_duplicates
    payload = {
        "length": len(secret_code),
        "colors": eff_colors,
        "allow_duplicates": eff_dup,
        "max_guesses": max_guesses,
        "code_fingerprint": compute_code_fingerprint(secret_code),
    }
    primary = compute_guess_primary(tier, secret_code)
    return PuzzleSpec(
        id=puzzle_id or f"guess-{tier}-99",
        game_id="guess",
        tier=tier,
        seed=1,
        payload=payload,
        witness={
            "secret_code": list(secret_code),
            "tool_calls": [{"name": "guess", "arguments": {"code": list(secret_code)}}],
        },
        puzzle_hash=compute_puzzle_hash("guess", payload, plugin.meta.rules_version),
        difficulty_metrics={"primary": primary},
    )


def _render_rich_str(renderable: Any) -> str:
    console = Console(force_terminal=True, width=100, record=True)
    with console.capture() as cap:
        console.print(renderable, end="")
    return cap.get()


def _assert_no_secret_keys_anywhere(obj: Any) -> None:
    if isinstance(obj, dict):
        for forbidden in ("secret_code", "secret", "secret_truth"):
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
            llm_model="mock-guess",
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


def test_guess_contract_passes() -> None:
    assert_plugin_contract(GuessPlugin(), timeout_per_puzzle=15.0)


def test_guess_engine_uses_stdlib_only() -> None:
    engine_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "puregamebench"
        / "games"
        / "guess"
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
            f"Disallowed non-stdlib import in guess/engine.py: {mod!r}"
        )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import importlib.util, sys, types",
                    "for pkg in ('puregamebench', 'puregamebench.games', 'puregamebench.games.guess'):",
                    "    m = types.ModuleType(pkg); m.__path__ = []; sys.modules[pkg] = m",
                    f"spec = importlib.util.spec_from_file_location('puregamebench.games.guess.engine', {str(engine_path)!r})",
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
# 2. Review Focus #5: Exact Duplicate-Color Mastermind Scoring
# ---------------------------------------------------------------------------


def test_score_guess_duplicate_colors_exact_and_edge_cases() -> None:
    # Verbatim Review Focus #5 case:
    # secret=[R,R,G,B] vs guess=[R,G,R,R] -> black=1, white=2 (NOT black=1, white=3!)
    assert score_guess(["R", "R", "G", "B"], ["R", "G", "R", "R"]) == (1, 2)

    # Additional duplicate & boundary cases
    assert score_guess(["R", "R", "G", "B"], ["R", "R", "G", "B"]) == (4, 0)
    assert score_guess(["R", "G", "B", "Y"], ["Y", "B", "G", "R"]) == (0, 4)
    assert score_guess(["R", "G", "B", "Y"], ["O", "P", "O", "P"]) == (0, 0)
    assert score_guess(["R", "G", "B", "Y"], ["R", "R", "R", "R"]) == (1, 0)
    assert score_guess(["R", "R", "R", "G"], ["R", "R", "B", "B"]) == (2, 0)
    assert score_guess(["R", "R", "G", "G"], ["G", "R", "R", "G"]) == (2, 2)
    assert score_guess(["R", "R", "G", "B", "C"], ["R", "G", "R", "R", "C"]) == (2, 2)
    assert score_guess(["R", "R", "G", "B", "C", "W"], ["W", "C", "R", "R", "G", "B"]) == (0, 6)

    # Verify via GuessInstance tool call on medium (duplicates allowed)
    plugin = GuessPlugin()
    puzzle = _make_custom_puzzle(["R", "R", "G", "B", "C"], tier="medium")
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(remaining_steps=10, remaining_calls=20, max_batch_size=1)
    out = inst.apply_tool_call("guess", {"code": ["R", "G", "R", "R", "Y"]}, budget)
    assert out.valid is True
    assert out.steps_delta == 1
    assert out.terminal is None
    assert "B:1 W:2" in out.feedback
    snap = inst.snapshot(reveal_secret=False)
    assert snap["state"]["history"] == [
        {"row": 1, "code": ["R", "G", "R", "R", "Y"], "black": 1, "white": 2}
    ]


# ---------------------------------------------------------------------------
# 3. Tier Rules, Prompt Clarity & Input Validation
# ---------------------------------------------------------------------------


def test_tier_specs_prompts_and_duplicate_enforcement() -> None:
    plugin = GuessPlugin()
    assert len(ALL_COLORS) == 8
    assert list(ALL_COLORS) == ["R", "G", "B", "Y", "O", "P", "C", "W"]

    # Easy: 4 pegs, 6 colors, allow_duplicates=False (explicitly in prompt AND enforced!)
    easy_puzzle = _make_custom_puzzle(["R", "G", "B", "Y"], tier="easy")
    easy_inst = plugin.create_instance(easy_puzzle)
    easy_prompt = easy_inst.system_prompt()
    easy_init = easy_inst.initial_message()
    assert "4" in easy_prompt and "6" in easy_prompt
    assert "NOT allowed" in easy_prompt or "not allowed" in easy_prompt.lower()
    assert "NOT allowed" in easy_init or "not allowed" in easy_init.lower()

    budget = StepBudget(remaining_steps=10, remaining_calls=20, max_batch_size=1)
    before = copy.deepcopy(easy_inst.snapshot(reveal_secret=False))

    # Duplicate rejected in easy
    dup_out = easy_inst.apply_tool_call("guess", {"code": ["R", "R", "G", "B"]}, budget)
    assert dup_out.valid is False
    assert dup_out.steps_delta == 0
    assert dup_out.terminal is None
    assert easy_inst.snapshot(reveal_secret=False) == before

    # Malformed / wrong-length / unknown-color / lowercase / non-str rejected cleanly
    bad_inputs: list[dict[str, Any]] = [
        {"code": ["R", "G", "B"]},  # too short
        {"code": ["R", "G", "B", "Y", "O"]},  # too long
        {"code": ["R", "G", "B", "C"]},  # 'C' not in easy's 6 colors
        {"code": ["R", "G", "B", "r"]},  # lowercase rejected
        {"code": ["R", "G", "B", 1]},  # non-str
        {"code": "RGBY"},  # str instead of list
        {"code": ["R", "G", "B", "Y"], "extra": 1},  # unexpected arg
    ]
    for bad in bad_inputs:
        out = easy_inst.apply_tool_call("guess", bad, budget)
        assert out.valid is False
        assert out.steps_delta == 0
        assert out.terminal is None
        assert easy_inst.snapshot(reveal_secret=False) == before

    # Medium: 5 pegs, 7 colors, allow_duplicates=True
    med_puzzle = _make_custom_puzzle(["R", "R", "G", "B", "C"], tier="medium")
    med_inst = plugin.create_instance(med_puzzle)
    med_prompt = med_inst.system_prompt()
    med_init = med_inst.initial_message()
    assert "5" in med_prompt and "7" in med_prompt
    assert "ARE allowed" in med_prompt or "allowed" in med_prompt.lower()
    assert "ALLOWED" in med_init or "allowed" in med_init.lower()
    med_out = med_inst.apply_tool_call("guess", {"code": ["R", "R", "R", "R", "C"]}, budget)
    assert med_out.valid is True
    assert med_out.steps_delta == 1

    # Hard: 6 pegs, 8 colors, allow_duplicates=True
    hard_puzzle = _make_custom_puzzle(["R", "R", "G", "B", "C", "W"], tier="hard")
    hard_inst = plugin.create_instance(hard_puzzle)
    hard_prompt = hard_inst.system_prompt()
    assert "6" in hard_prompt and "8" in hard_prompt
    assert "ARE allowed" in hard_prompt or "allowed" in hard_prompt.lower()
    hard_out = hard_inst.apply_tool_call("guess", {"code": ["W", "W", "C", "C", "P", "P"]}, budget)
    assert hard_out.valid is True
    assert hard_out.steps_delta == 1


# ---------------------------------------------------------------------------
# 4. 10-Guess Limit: OUT_OF_STEPS on Guess 10 Miss & SOLVED on Guess 10 Hit
# ---------------------------------------------------------------------------


def test_ten_guesses_out_of_steps_and_last_guess_solve() -> None:
    plugin = GuessPlugin()
    puzzle = _make_custom_puzzle(["R", "G", "B", "Y"], tier="easy")

    # Case A: 10 wrong guesses -> OUT_OF_STEPS on guess 10
    inst_lose = plugin.create_instance(puzzle)
    wrong_guess = ["P", "O", "Y", "B"]
    for i in range(1, 11):
        budget = StepBudget(remaining_steps=11 - i, remaining_calls=21 - i, max_batch_size=1)
        out = inst_lose.apply_tool_call("guess", {"code": wrong_guess}, budget)
        assert out.valid is True
        assert out.steps_delta == 1
        assert len(out.frames) == 1
        if i < 10:
            assert out.terminal is None
        else:
            assert out.terminal == TerminalReason.OUT_OF_STEPS

    snap_lose = inst_lose.snapshot(reveal_secret=False)
    assert snap_lose["meta"]["guesses_used"] == 10
    assert snap_lose["meta"]["remaining_guesses"] == 0
    assert snap_lose["meta"]["total_steps"] == 10
    assert snap_lose["meta"]["solved"] is False
    assert snap_lose["meta"]["failed"] is True
    assert len(snap_lose["state"]["history"]) == 10

    # Further calls after terminal are rejected cleanly
    post_out = inst_lose.apply_tool_call(
        "guess",
        {"code": ["R", "G", "B", "Y"]},
        StepBudget(remaining_steps=1, remaining_calls=5, max_batch_size=1),
    )
    assert post_out.valid is False
    assert post_out.steps_delta == 0

    # Case B: 9 wrong guesses + exact secret on guess 10 -> SOLVED!
    inst_win10 = plugin.create_instance(puzzle)
    for i in range(1, 10):
        budget = StepBudget(remaining_steps=11 - i, remaining_calls=21 - i, max_batch_size=1)
        out = inst_win10.apply_tool_call("guess", {"code": wrong_guess}, budget)
        assert out.valid is True
        assert out.terminal is None

    out10 = inst_win10.apply_tool_call(
        "guess",
        {"code": ["R", "G", "B", "Y"]},
        StepBudget(remaining_steps=1, remaining_calls=11, max_batch_size=1),
    )
    assert out10.valid is True
    assert out10.steps_delta == 1
    assert out10.terminal == TerminalReason.SOLVED
    snap_win10 = inst_win10.snapshot(reveal_secret=False)
    assert snap_win10["meta"]["guesses_used"] == 10
    assert snap_win10["meta"]["remaining_guesses"] == 0
    assert snap_win10["meta"]["solved"] is True
    assert snap_win10["meta"]["failed"] is False


def test_tools_deepcopy_and_step_budget_enforcement() -> None:
    plugin = GuessPlugin()
    puzzle = _make_custom_puzzle(["R", "G", "B", "Y"], tier="easy")
    inst = plugin.create_instance(puzzle)

    tools1 = inst.tools()
    assert [t["name"] for t in tools1] == ["guess"]
    tools1[0]["name"] = "MUTATED"
    tools2 = inst.tools()
    assert tools2[0]["name"] == "guess"

    before = copy.deepcopy(inst.snapshot(reveal_secret=False))
    zero_budget = StepBudget(remaining_steps=0, remaining_calls=10, max_batch_size=1)
    out = inst.apply_tool_call("guess", {"code": ["R", "G", "B", "Y"]}, zero_budget)
    assert out.valid is False
    assert out.steps_delta == 0
    assert out.terminal is None
    assert inst.snapshot(reveal_secret=False) == before


# ---------------------------------------------------------------------------
# 5. Hidden-State Non-Leakage, Renderers & Snapshot Schema
# ---------------------------------------------------------------------------


def test_hidden_secret_never_leaked_before_reveal() -> None:
    plugin = GuessPlugin()
    assert plugin.meta.has_hidden_state is True

    secret_a = ["R", "G", "B", "Y"]
    secret_b = ["P", "O", "Y", "B"]
    puzzle_a = _make_custom_puzzle(secret_a, tier="easy", puzzle_id="guess-a")
    puzzle_b = _make_custom_puzzle(secret_b, tier="easy", puzzle_id="guess-b")
    assert puzzle_a.puzzle_hash != puzzle_b.puzzle_hash
    assert "secret_code" not in puzzle_a.payload

    inst_a = plugin.create_instance(puzzle_a)
    inst_b = plugin.create_instance(puzzle_b)

    assert inst_a.public_secret_truth() == {"secret_code": secret_a}
    assert inst_b.public_secret_truth() == {"secret_code": secret_b}

    # Identical public initial state despite different hidden secrets
    assert inst_a.system_prompt() == inst_b.system_prompt()
    assert inst_a.initial_message() == inst_b.initial_message()
    assert inst_a.render_ascii() == inst_b.render_ascii()
    assert _render_rich_str(inst_a.render_rich()) == _render_rich_str(inst_b.render_rich())
    assert inst_a.snapshot(reveal_secret=False) == inst_b.snapshot(reveal_secret=False)

    snap_false = inst_a.snapshot(reveal_secret=False)
    _assert_no_secret_keys_anywhere(snap_false)
    assert puzzle_a.payload["code_fingerprint"] not in inst_a.initial_message()
    assert puzzle_a.payload["code_fingerprint"] not in inst_a.render_ascii()
    assert "? ? ? ?" in inst_a.render_ascii()
    assert "? ? ? ?" in _render_rich_str(inst_a.render_rich())

    # After a guess, frames and snapshot(reveal_secret=False) still never leak secret_code
    budget = StepBudget(remaining_steps=10, remaining_calls=20, max_batch_size=1)
    out = inst_a.apply_tool_call("guess", {"code": ["O", "P", "R", "G"]}, budget)
    assert out.valid is True
    assert len(out.frames) == 1
    _assert_no_secret_keys_anywhere(out.frames[0])
    _assert_no_secret_keys_anywhere(inst_a.snapshot(reveal_secret=False))

    # snapshot(reveal_secret=True) & render(reveal_secret=True) expose secret_code
    snap_true = inst_a.snapshot(reveal_secret=True)
    assert snap_true["state"]["secret_code"] == secret_a

    game_a = GuessGame(secret_a, colors=list(ALL_COLORS[:6]), allow_duplicates=False, max_guesses=10)
    ascii_secret = render_guess_ascii(game_a, reveal_secret=True)
    assert "R G B Y" in ascii_secret
    assert "R G B Y" not in render_guess_ascii(game_a, reveal_secret=False)
    rich_secret = _render_rich_str(guess_to_rich(game_a, reveal_secret=True))
    assert "? ? ? ?" not in rich_secret


def test_guess_runner_persistence_and_replay_truth(tmp_path: Path) -> None:
    plugin = GuessPlugin()
    secret = ["R", "G", "B", "Y"]
    puzzle = _make_custom_puzzle(secret, tier="easy")
    limits = plugin.meta.default_limits["easy"]
    data_dir = tmp_path / "data"

    with BenchmarkDB(data_dir / "benchmark.db") as db, EventBus() as bus:
        db.upsert_batch(
            "b1", suite_type="custom", suite_id="s1", games=["guess"], models=["mock-guess"]
        )
        db.upsert_run(
            "r1",
            batch_id="b1",
            game_id="guess",
            model="mock-guess",
            llm_type="openai_completion",
            thinking="none",
            suite_type="custom",
            suite_id="s1",
            expected_count=2,
        )

        # Attempt 1: 1 invalid duplicate guess (0 steps), 1 valid miss, 1 winning guess -> SOLVED
        c_win = _ScriptedClient(
            [
                ChatResponse(
                    tool_calls=[ToolCall(id="c1", name="guess", input={"code": ["R", "R", "G", "B"]})],
                    stop_reason="tool_use",
                    text="Invalid duplicate test.",
                    input_tokens=80,
                    output_tokens=15,
                ),
                ChatResponse(
                    tool_calls=[ToolCall(id="c2", name="guess", input={"code": ["Y", "B", "G", "R"]})],
                    stop_reason="tool_use",
                    text="First valid guess.",
                    input_tokens=100,
                    output_tokens=18,
                ),
                ChatResponse(
                    tool_calls=[ToolCall(id="c3", name="guess", input={"code": secret})],
                    stop_reason="tool_use",
                    text="Found secret code.",
                    input_tokens=120,
                    output_tokens=20,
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
        assert res_win.steps == 2
        assert res_win.tool_calls == 3
        assert res_win.secret_truth == {"secret_code": secret}

        replay_win = read_replay(data_dir / "replays", res_win.attempt_id)
        assert replay_win["secret_truth"] == {"secret_code": secret}
        assert replay_win["final_snapshot"]["state"]["secret_code"] == secret
        for turn in replay_win["turns"]:
            for frame in turn["frames"]:
                _assert_no_secret_keys_anywhere(frame)

        # Attempt 2: 1 invalid call + 10 wrong guesses -> OUT_OF_STEPS (max_tool_calls=20 protects 10 guesses)
        c_fail = _ScriptedClient(
            [
                ChatResponse(
                    tool_calls=[ToolCall(id="bad", name="guess", input={"code": ["R", "R", "G", "B"]})],
                    stop_reason="tool_use",
                    text="Bad guess.",
                    input_tokens=60,
                    output_tokens=10,
                )
            ]
            + [
                ChatResponse(
                    tool_calls=[ToolCall(id=f"f{i}", name="guess", input={"code": ["P", "O", "Y", "B"]})],
                    stop_reason="tool_use",
                    text=f"Wrong guess {i}.",
                    input_tokens=70,
                    output_tokens=12,
                )
                for i in range(1, 11)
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
        assert res_fail.terminal == TerminalReason.OUT_OF_STEPS
        assert res_fail.steps == 10
        assert res_fail.tool_calls == 11
        assert res_fail.secret_truth == {"secret_code": secret}

        replay_fail = read_replay(data_dir / "replays", res_fail.attempt_id)
        assert replay_fail["final_snapshot"]["state"]["secret_code"] == secret
        for turn in replay_fail["turns"]:
            for frame in turn["frames"]:
                _assert_no_secret_keys_anywhere(frame)


# ---------------------------------------------------------------------------
# 6. verify_puzzle Tampering Rejection, Deadline & 27-Puzzle Suite
# ---------------------------------------------------------------------------


def test_verify_puzzle_rejects_tampering_and_leakage() -> None:
    plugin = GuessPlugin()
    puzzle = plugin.generate_puzzle("easy", random.Random(77), 1)
    assert plugin.verify_puzzle(puzzle).ok is True

    # Tampered hash
    bad_hash = copy.deepcopy(puzzle)
    bad_hash.puzzle_hash = "0" * 64
    assert not plugin.verify_puzzle(bad_hash).ok

    # Secret code leaked into payload
    leaked = copy.deepcopy(puzzle)
    leaked.payload["secret_code"] = puzzle.witness["secret_code"]
    leaked.puzzle_hash = compute_puzzle_hash("guess", leaked.payload, plugin.meta.rules_version)
    assert not plugin.verify_puzzle(leaked).ok

    # Tampered code_fingerprint
    bad_fp = copy.deepcopy(puzzle)
    bad_fp.payload["code_fingerprint"] = "f" * 64
    bad_fp.puzzle_hash = compute_puzzle_hash("guess", bad_fp.payload, plugin.meta.rules_version)
    assert not plugin.verify_puzzle(bad_fp).ok

    # Tampered primary
    bad_primary = copy.deepcopy(puzzle)
    bad_primary.difficulty_metrics["primary"] = 9999
    assert not plugin.verify_puzzle(bad_primary).ok

    # Duplicate secret_code in easy (allow_duplicates=False)
    dup_secret = copy.deepcopy(puzzle)
    dup_secret.witness["secret_code"] = ["R", "R", "G", "B"]
    dup_secret.witness["tool_calls"] = [{"name": "guess", "arguments": {"code": ["R", "R", "G", "B"]}}]
    dup_secret.payload["code_fingerprint"] = compute_code_fingerprint(["R", "R", "G", "B"])
    dup_secret.puzzle_hash = compute_puzzle_hash("guess", dup_secret.payload, plugin.meta.rules_version)
    assert not plugin.verify_puzzle(dup_secret).ok

    # Wrong tier length
    bad_len = copy.deepcopy(puzzle)
    bad_len.payload["length"] = 5
    bad_len.puzzle_hash = compute_puzzle_hash("guess", bad_len.payload, plugin.meta.rules_version)
    assert not plugin.verify_puzzle(bad_len).ok


def test_generate_puzzle_respects_deadline_mono() -> None:
    plugin = GuessPlugin()
    expired = time.monotonic() - 1.0
    try:
        plugin.generate_puzzle("easy", random.Random(1), 1, deadline_mono=expired)
        raise AssertionError("Expected TimeoutError on expired deadline_mono")
    except TimeoutError:
        pass


def test_generate_15_guess_suite_under_budget(tmp_path: Path) -> None:
    reg = GameRegistry().discover_builtins()
    assert "guess" in reg

    custom_dir = tmp_path / "custom"
    t0 = time.monotonic()
    generate_suite(
        reg,
        custom_dir,
        suite_type="custom",
        games=["guess"],
        per_tier=5,
        seed=20261205,
        max_workers=1,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f"15 guess puzzles took {elapsed:.2f}s (expected < 3.0s)"

    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=tmp_path / "official",
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )
    loaded = load_suite("custom", paths, games=["guess"], verify_hash=True)
    puzzles = loaded.puzzles_by_game["guess"]
    assert len(puzzles) == 15

    errors = verify_suite(reg, loaded, require_official_counts=True)
    assert not errors, f"verify_suite failed: {errors}"

    seen_hashes: set[str] = set()
    by_tier: dict[Tier, list[PuzzleSpec]] = {"easy": [], "medium": [], "hard": []}
    plugin = GuessPlugin()
    for p in puzzles:
        assert p.puzzle_hash not in seen_hashes
        seen_hashes.add(p.puzzle_hash)
        by_tier[p.tier].append(p)
        exp_len, exp_colors, exp_dup, exp_max_guesses = GUESS_TIER_SPECS[p.tier]
        assert p.payload["length"] == exp_len
        assert p.payload["colors"] == list(exp_colors)
        assert p.payload["allow_duplicates"] is exp_dup
        assert p.payload["max_guesses"] == exp_max_guesses
        assert "secret_code" not in p.payload
        assert verify_witness_budget(plugin, p) == []
        assert p.difficulty_metrics["primary"] == compute_guess_primary(
            p.tier, p.witness["secret_code"]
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
