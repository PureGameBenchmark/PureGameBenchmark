"""Focused tests for Official Suite v1.3 protocol constants and Phase 6 plugin contract."""
from __future__ import annotations

import random

import pytest

from puregamebench import core
from puregamebench.core.protocol import (
    DEFAULT_TIER_TIMEOUTS,
    GAME_PROMPT_CODES,
    HISTORICAL_OFFICIAL_MANIFEST_GAMES,
    OFFICIAL_PUZZLES_PER_GAME,
    OFFICIAL_PUZZLES_PER_TIER,
    OFFICIAL_SUITE_VERSION,
    OPT_IN_ONLY_GAMES,
    ORIGINAL_V1_0_GAMES,
    ORIGINAL_V1_1_GAMES,
    SCORING_RULES_VERSION,
    GameMeta,
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    StepOutcome,
    TerminalReason,
    Tier,
    VerifyResult,
    compute_puzzle_hash,
    game_prompt_code,
)
from tests.games.contract import assert_plugin_contract

EXPECTED_V1_0_GAMES = frozenset(
    {
        "blackbox",
        "bridge_lab",
        "bridges",
        "cube",
        "dominosa",
        "flip",
        "freecell",
        "guess",
        "klotski",
        "loopy",
        "minesweeper",
        "pattern",
        "pegs",
        "sokoban",
        "sudoku",
        "tangram",
    }
)

EXPECTED_V1_2_GAMES = EXPECTED_V1_0_GAMES | frozenset(
    {"kakuro", "yinyang", "marble_run"}
)

EXPECTED_CORE_GAMES = frozenset(
    {
        "blackbox",
        "bridge_lab",
        "cube",
        "freecell",
        "guess",
        "klotski",
        "loopy",
        "minesweeper",
        "pattern",
        "pegs",
        "sokoban",
        "tangram",
    }
)

EXPECTED_OPT_IN_GAMES = frozenset(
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

EXPECTED_PROMPT_CODES = {
    "bridge_lab": "game1",
    "cube": "game2",
    "sokoban": "game3",
    "freecell": "game4",
    "klotski": "game5",
    "minesweeper": "game6",
    "sudoku": "game7",
    "tangram": "game8",
    "blackbox": "game9",
    "bridges": "game10",
    "dominosa": "game11",
    "guess": "game12",
    "loopy": "game13",
    "flip": "game14",
    "pattern": "game15",
    "pegs": "game16",
    "kakuro": "game17",
    "yinyang": "game18",
    "marble_run": "game19",
    "atomix": "game20",
    "rush_hour": "game21",
    "baba_is_you": "game22",
}


class _PhaseStubInstance:
    def __init__(self, game_id: str) -> None:
        self._game_id = game_id
        self._solved = False

    def system_prompt(self) -> str:
        return "Stub puzzle instructions."

    def initial_message(self) -> str:
        return "Submit value 1 to solve."

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict]:
        return [
            {
                "name": "solve",
                "description": "Submit the integer answer.",
                "parameters": {
                    "type": "object",
                    "required": ["value"],
                    "properties": {"value": {"type": "integer"}},
                },
            }
        ]

    def apply_tool_call(
        self, name: str, arguments: dict, budget: StepBudget
    ) -> StepOutcome:
        val = arguments.get("value") if isinstance(arguments, dict) else None
        if name == "solve" and isinstance(val, int) and not isinstance(val, bool) and val == 1:
            self._solved = True
            return StepOutcome(
                feedback="Solved.",
                steps_delta=1,
                valid=True,
                terminal=TerminalReason.SOLVED,
                frames=[self.snapshot(reveal_secret=False)],
            )
        return StepOutcome(feedback="Invalid tool call.", steps_delta=0, valid=False)

    def render_ascii(self) -> str:
        return "stub-solved" if self._solved else "stub-open"

    def render_rich(self) -> str:
        return self.render_ascii()

    def snapshot(self, reveal_secret: bool = False) -> dict:
        return {
            "schema_version": 1,
            "game_id": self._game_id,
            "state": {"solved": self._solved},
        }

    def public_secret_truth(self) -> dict | None:
        return None


class _PhaseStubPlugin:
    def __init__(self, phase: int) -> None:
        limits = LevelLimits(
            max_duration_sec=600,
            max_tool_calls=10,
            max_steps=10,
            max_batch_size=5,
            max_chances=1,
        )
        self.meta = GameMeta(
            id="phase6_stub",
            name="Phase 6 Stub",
            phase=phase,
            category="logic",
            version="1.0.0",
            rules_version="1.0",
            has_hidden_state=False,
            default_limits={"easy": limits, "medium": limits, "hard": limits},
        )

    def create_instance(self, puzzle: PuzzleSpec) -> _PhaseStubInstance:
        return _PhaseStubInstance(self.meta.id)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        payload = {"target": 1}
        primary_by_tier = {"easy": 1, "medium": 2, "hard": 3}
        return PuzzleSpec(
            id=f"{self.meta.id}-{tier}-{index:02d}",
            game_id=self.meta.id,
            tier=tier,
            seed=0,
            payload=payload,
            witness={"tool_calls": [{"name": "solve", "arguments": {"value": 1}}]},
            puzzle_hash=compute_puzzle_hash(self.meta.id, payload, self.meta.rules_version),
            difficulty_metrics={"primary": primary_by_tier[tier]},
        )

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        return VerifyResult(ok=True)


def test_official_suite_version_and_invariant_scoring_constants() -> None:
    assert OFFICIAL_SUITE_VERSION == "v1.3"
    assert SCORING_RULES_VERSION == "2.0"
    assert OFFICIAL_PUZZLES_PER_TIER == 5
    assert OFFICIAL_PUZZLES_PER_GAME == 15
    assert DEFAULT_TIER_TIMEOUTS == {"easy": 600, "medium": 600, "hard": 600}


def test_opt_in_roster_expands_to_ten_leaving_twelve_core_games_unchanged() -> None:
    assert OPT_IN_ONLY_GAMES == EXPECTED_OPT_IN_GAMES
    assert len(OPT_IN_ONLY_GAMES) == 10
    all_games = frozenset(EXPECTED_PROMPT_CODES)
    assert all_games - OPT_IN_ONLY_GAMES == EXPECTED_CORE_GAMES
    assert len(EXPECTED_CORE_GAMES) == 12


def test_prompt_codes_assign_game20_to_game22_and_preserve_game1_to_game19() -> None:
    assert GAME_PROMPT_CODES == EXPECTED_PROMPT_CODES
    assert len(GAME_PROMPT_CODES) == 22
    for game_id, expected_code in EXPECTED_PROMPT_CODES.items():
        assert game_prompt_code(game_id) == expected_code
    with pytest.raises(KeyError):
        game_prompt_code("unknown_game")


def test_historical_v1_2_manifest_games_preserved_alongside_v1_0_and_v1_1() -> None:
    original_v1_2 = getattr(core, "ORIGINAL_V1_2_GAMES", None)
    assert original_v1_2 == EXPECTED_V1_2_GAMES
    assert len(original_v1_2) == 19
    assert ORIGINAL_V1_0_GAMES == EXPECTED_V1_0_GAMES
    assert ORIGINAL_V1_1_GAMES == EXPECTED_V1_2_GAMES
    assert HISTORICAL_OFFICIAL_MANIFEST_GAMES["v1.0"] == EXPECTED_V1_0_GAMES
    assert HISTORICAL_OFFICIAL_MANIFEST_GAMES["v1.1"] == EXPECTED_V1_2_GAMES
    assert HISTORICAL_OFFICIAL_MANIFEST_GAMES["v1.2"] == EXPECTED_V1_2_GAMES
    assert "v1.2" in HISTORICAL_OFFICIAL_MANIFEST_GAMES
    assert len(HISTORICAL_OFFICIAL_MANIFEST_GAMES["v1.0"]) == 16
    assert len(HISTORICAL_OFFICIAL_MANIFEST_GAMES["v1.1"]) == 19
    assert len(HISTORICAL_OFFICIAL_MANIFEST_GAMES["v1.2"]) == 19


def test_contract_harness_accepts_phase_6_and_rejects_out_of_range_phase() -> None:
    assert_plugin_contract(_PhaseStubPlugin(phase=6))
    with pytest.raises(AssertionError):
        assert_plugin_contract(_PhaseStubPlugin(phase=7), tiers=("easy",))
