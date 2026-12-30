"""Unit tests for puregamebench.core protocol, paths, config, and registry."""
from __future__ import annotations

import hashlib
import importlib.resources
import json
import random
import sys
import types
from pathlib import Path

import pytest

from puregamebench.core.config import (
    ModelConfig,
    filter_models,
    load_models,
    sanitize_filename,
)
from puregamebench.core.paths import RuntimePaths, resolve_paths
from puregamebench.core.protocol import (
    DEFAULT_TIER_TIMEOUTS,
    TIER_WEIGHTS,
    GameInstance,
    GameMeta,
    GamePlugin,
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    StepOutcome,
    TerminalReason,
    VerifyResult,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.v2.protocol import (
    V2_LEVELS_PER_GAME,
    V2_OFFICIAL_WEIGHT_SUM,
    V2_RULES_VERSION,
    V2_SUITE_VERSION,
    compute_oae_game_score,
    compute_oae_level_score,
)


class _FakeInstance:
    def system_prompt(self) -> str:
        return "system"

    def initial_message(self) -> str:
        return "initial"

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict]:
        return []

    def apply_tool_call(
        self, name: str, arguments: dict, budget: StepBudget
    ) -> StepOutcome:
        return StepOutcome(feedback="ok")

    def render_ascii(self) -> str:
        return "board"

    def render_rich(self) -> str:
        return "board"

    def snapshot(self, reveal_secret: bool = False) -> dict:
        return {"schema_version": 1, "game_id": "fake", "state": {}}

    def public_secret_truth(self) -> dict | None:
        return None


class _FakePlugin:
    def __init__(self, game_id: str = "fake", phase: int = 1) -> None:
        limits = LevelLimits(max_duration_sec=600, max_tool_calls=50, max_steps=100)
        self.meta = GameMeta(
            id=game_id,
            name=f"Fake {game_id}",
            phase=phase,
            category="logic",
            version="0.1.0",
            rules_version="1.0",
            has_hidden_state=False,
            default_limits={"easy": limits, "medium": limits, "hard": limits},
        )

    def create_instance(self, puzzle: PuzzleSpec) -> GameInstance:
        return _FakeInstance()

    def generate_puzzle(
        self,
        tier: str,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        payload = {"idx": index, "n": rng.randint(1, 100)}
        return PuzzleSpec(
            id=f"{self.meta.id}-{tier}-{index:02d}",
            game_id=self.meta.id,
            tier=tier,  # type: ignore[arg-type]
            seed=index,
            payload=payload,
            witness={"moves": []},
            puzzle_hash=compute_puzzle_hash(
                self.meta.id, payload, self.meta.rules_version
            ),
            difficulty_metrics={"primary": index},
        )

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        return VerifyResult(ok=True, errors=[])


class TestProtocol:
    def test_terminal_reason_contains_all_11_values(self) -> None:
        expected = {
            "solved",
            "out_of_calls",
            "out_of_steps",
            "out_of_time",
            "out_of_chances",
            "deadlock",
            "failed_final_attempt",
            "context_overflow",
            "empty_response_limit",
            "api_error",
            "interrupted",
        }
        values = {reason.value for reason in TerminalReason}
        assert values == expected
        assert len(list(TerminalReason)) == 11
        assert TerminalReason("solved") == "solved"

    def test_tier_constants_and_dataclass_defaults(self) -> None:
        assert TIER_WEIGHTS == {"easy": 1, "medium": 2, "hard": 3}
        assert DEFAULT_TIER_TIMEOUTS == {"easy": 600, "medium": 600, "hard": 600}
        assert V2_SUITE_VERSION == "v2.0"
        assert V2_RULES_VERSION == "v2-oae-1.0"
        assert V2_LEVELS_PER_GAME == 3
        assert V2_OFFICIAL_WEIGHT_SUM == 6

        limits = LevelLimits(max_duration_sec=600, max_tool_calls=40, max_steps=80)
        assert limits.max_batch_size == 20
        assert limits.max_chances == 1
        assert limits.max_empty_retries == 3

        o1 = StepOutcome(feedback="step 1")
        o2 = StepOutcome(feedback="step 2")
        o1.frames.append({"x": 1})
        o1.extra_metrics["cost"] = 10
        assert o2.frames == []
        assert o2.extra_metrics == {}
        assert o1.valid is True
        assert o1.chance_reset is False
        assert o1.terminal is None

        vr = VerifyResult(ok=True, errors=[])
        assert vr.unique is None

        plugin = _FakePlugin()
        assert isinstance(plugin, GamePlugin)
        assert isinstance(plugin.create_instance(plugin.generate_puzzle("easy", random.Random(1), 1)), GameInstance)

    def test_compute_puzzle_hash_is_order_independent_and_rules_sensitive(self) -> None:
        payload_a = {"b": 2, "a": {"y": [1, 2], "x": "hello"}}
        payload_b = {"a": {"x": "hello", "y": [1, 2]}, "b": 2}

        hash_a = compute_puzzle_hash("sokoban", payload_a, "1.0")
        hash_b = compute_puzzle_hash("sokoban", payload_b, "1.0")
        assert hash_a == hash_b
        assert len(hash_a) == 64

        canonical = json.dumps(
            {"game_id": "sokoban", "payload": payload_a, "rules_version": "1.0"},
            sort_keys=True,
            separators=(",", ":"),
        )
        assert hash_a == hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        assert compute_puzzle_hash("sokoban", payload_a, "1.1") != hash_a
        assert compute_puzzle_hash("cube", payload_a, "1.0") != hash_a
        assert compute_puzzle_hash("sokoban", {"b": 3, "a": {"y": [1, 2], "x": "hello"}}, "1.0") != hash_a


class TestPaths:
    def test_resolve_paths_module_anchored_dual_anchor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("PGB_DATA_DIR", raising=False)

        expected_version_root = Path(__file__).resolve().parents[2]
        expected_project_root = expected_version_root.parent

        paths_default = resolve_paths(None, None, None)
        assert isinstance(paths_default, RuntimePaths)
        assert paths_default.repo_root == expected_version_root
        assert paths_default.data_dir == (expected_project_root / "data" / "v2").resolve()
        assert paths_default.custom_dir == (expected_version_root / "suites" / "custom").resolve()
        assert paths_default.official_dir == (expected_version_root / "suites" / "official").resolve()
        assert paths_default.web_dist_dir == (expected_version_root / "web" / "dist").resolve()
        assert paths_default.db_path == paths_default.data_dir / "benchmark_v2.db"
        assert paths_default.logs_dir == paths_default.data_dir / "logs"
        assert paths_default.replays_dir == paths_default.data_dir / "replays"
        assert paths_default.site_dir == paths_default.data_dir / "site"

        # PGB_DATA_DIR overrides default data/v2
        env_data = tmp_path / "env_data"
        monkeypatch.setenv("PGB_DATA_DIR", str(env_data))
        paths_env = resolve_paths(None, None, None)
        assert paths_env.data_dir == env_data.resolve()
        assert paths_env.db_path == env_data.resolve() / "benchmark_v2.db"

        # Explicit CLI data_dir overrides PGB_DATA_DIR
        cli_data = tmp_path / "cli_data"
        paths_cli = resolve_paths(None, str(cli_data), None)
        assert paths_cli.data_dir == cli_data.resolve()
        assert paths_cli.db_path == cli_data.resolve() / "benchmark_v2.db"

        # Explicit config and custom_dir override defaults
        custom_cfg = tmp_path / "my.yaml"
        explicit_custom = tmp_path / "explicit_custom"
        paths_explicit = resolve_paths(str(custom_cfg), str(cli_data), str(explicit_custom))
        assert paths_explicit.config_path == custom_cfg.resolve()
        assert paths_explicit.custom_dir == explicit_custom.resolve()

    def test_resolve_paths_ignores_unrelated_cwd_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        other = tmp_path / "other_project"
        other.mkdir()
        (other / "pyproject.toml").write_text(
            '[project]\nname = "unrelated"\ndependencies = ["puregamebench"]\n',
            encoding="utf-8",
        )
        (other / "config.yaml").write_text("[]\n", encoding="utf-8")
        monkeypatch.chdir(other)
        monkeypatch.delenv("PGB_DATA_DIR", raising=False)

        expected_version_root = Path(__file__).resolve().parents[2]
        paths = resolve_paths(None, None, None)
        assert paths.repo_root == expected_version_root
        assert paths.config_path != (other / "config.yaml").resolve()
        assert paths.official_dir == (expected_version_root / "suites" / "official").resolve()


class TestConfig:
    def test_model_config_max_context_tokens_and_env_tokens(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_PGB_KEY_1", "sk-secret-1")
        monkeypatch.setenv("TEST_PGB_KEY_2", "sk-secret-2")
        monkeypatch.delenv("TEST_PGB_UNSET_KEY", raising=False)

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            """
- llm_model: deepseek-reasoner
  llm_base_url: https://api.deepseek.com/
  llm_auth_token: ${TEST_PGB_KEY_1}
  llm_type: openai_completion
  thinking: max
  max_output_tokens: 65536
  max_context_tokens: 128000
- llm_model: gpt-4o,o3
  llm_base_url: https://api.openai.com/v1
  llm_auth_token: TEST_PGB_KEY_2
  llm_type: openai_response
- llm_model: claude-missing
  llm_base_url: https://api.anthropic.com
  llm_auth_token: ${TEST_PGB_UNSET_KEY}
  llm_type: anthropic_message
""".strip(),
            encoding="utf-8",
        )

        models = load_models(cfg_path)
        assert len(models) == 3
        assert models[0] == ModelConfig(
            llm_model="deepseek-reasoner",
            llm_base_url="https://api.deepseek.com/",
            llm_auth_token="sk-secret-1",
            llm_type="openai_completion",
            thinking="max",
            max_output_tokens=65536,
            max_context_tokens=128000,
        )
        assert models[1].llm_auth_token == "sk-secret-2"
        assert models[1].max_context_tokens is None
        assert models[2].llm_auth_token == ""

        selected = filter_models(models, ["o3"])
        assert len(selected) == 1
        assert selected[0].llm_model == "o3"
        assert selected[0].max_context_tokens is None

        default_all = filter_models(models, [])
        assert [m.llm_model for m in default_all] == ["deepseek-reasoner", "claude-missing"]

        with pytest.raises(SystemExit):
            filter_models(models, ["missing-model"])

    def test_load_models_validation_and_helpers(self, tmp_path: Path) -> None:
        empty_cfg = tmp_path / "empty.yaml"
        empty_cfg.write_text("", encoding="utf-8")
        assert load_models(empty_cfg) == []

        bad_ctx = tmp_path / "bad_ctx.yaml"
        bad_ctx.write_text(
            """
- llm_model: m1
  llm_base_url: https://example.com
  llm_auth_token: k
  llm_type: openai_completion
  max_context_tokens: true
""".strip(),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="max_context_tokens"):
            load_models(bad_ctx)

        assert sanitize_filename("org/model:latest") == "org_model_latest"


class TestRegistry:
    def test_register_get_list_and_duplicate_error(self) -> None:
        registry = GameRegistry()
        p_phase2 = _FakePlugin("sudoku", phase=2)
        p_phase1 = _FakePlugin("sokoban", phase=1)

        registry.register(p_phase2)
        registry.register(p_phase1)

        assert registry.get("sokoban") is p_phase1
        assert [p.meta.id for p in registry.list_all()] == ["sokoban", "sudoku"]

        with pytest.raises(ValueError, match="sokoban"):
            registry.register(_FakePlugin("sokoban", phase=1))

        with pytest.raises(KeyError):
            registry.get("nonexistent")

    def test_discover_builtins_noop_when_games_package_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "puregamebench.games", None)
        registry = GameRegistry()
        # Should safely no-op if puregamebench.games cannot be imported
        registry.discover_builtins()
        assert registry.list_all() == []

    def test_discover_builtins_loads_dynamic_submodules(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pkg_root = tmp_path / "dyn_games"
        (pkg_root / "alpha").mkdir(parents=True)
        (pkg_root / "beta").mkdir(parents=True)
        (pkg_root / "gamma").mkdir(parents=True)
        (pkg_root / "_solvers").mkdir(parents=True)
        for name in ("alpha", "beta", "gamma"):
            (pkg_root / name / "__init__.py").write_text("", encoding="utf-8")
        (pkg_root / "_solvers" / "__init__.py").write_text(
            "raise RuntimeError('private helper package should be skipped')\n",
            encoding="utf-8",
        )

        games_pkg = types.ModuleType("puregamebench.games")
        games_pkg.__path__ = [str(pkg_root)]  # type: ignore[attr-defined]

        # 1. PLUGIN attribute in .plugin
        alpha_plugin_mod = types.ModuleType("puregamebench.games.alpha.plugin")
        alpha_plugin_mod.PLUGIN = _FakePlugin("alpha", phase=1)  # type: ignore[attr-defined]

        # 2. get_plugin() factory in .plugin
        beta_plugin_mod = types.ModuleType("puregamebench.games.beta.plugin")
        beta_plugin_mod.get_plugin = lambda: _FakePlugin("beta", phase=2)  # type: ignore[attr-defined]

        # 3. Class implementing GamePlugin with self.meta set in __init__, in package fallback
        class GammaPlugin(_FakePlugin):
            def __init__(self) -> None:
                super().__init__("gamma", phase=3)

        GammaPlugin.__module__ = "puregamebench.games.gamma"
        gamma_pkg_mod = types.ModuleType("puregamebench.games.gamma")
        gamma_pkg_mod.GammaPlugin = GammaPlugin  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "puregamebench.games", games_pkg)
        monkeypatch.setitem(sys.modules, "puregamebench.games.alpha.plugin", alpha_plugin_mod)
        monkeypatch.setitem(sys.modules, "puregamebench.games.beta.plugin", beta_plugin_mod)
        monkeypatch.setitem(sys.modules, "puregamebench.games.gamma", gamma_pkg_mod)

        registry = GameRegistry()
        registry.discover_builtins()
        # Idempotent on repeated discovery
        registry.discover_builtins()
        assert [p.meta.id for p in registry.list_all()] == ["alpha", "beta", "gamma"]
        assert registry.get("alpha").meta.name == "Fake alpha"
        assert registry.get("beta").meta.phase == 2
        assert registry.get("gamma").meta.phase == 3


def test_oae_level_and_game_score_contract() -> None:
    assert compute_oae_level_score(10, 10, True) == pytest.approx(1.0)
    assert compute_oae_level_score(10, 20, True) == pytest.approx(0.25)
    assert compute_oae_level_score(10, 5, True) == pytest.approx(1.15)
    assert compute_oae_level_score(10, 10, False) == pytest.approx(0.0)
    assert compute_oae_game_score([(1, 1.0, True), (2, 1.0, True), (3, 1.0, True)]) == pytest.approx(100.0)
    assert compute_oae_game_score([(1, 1.0, True), (2, 0.25, True), (3, 0.0, False)]) == pytest.approx(
        100.0 * (1.0 + 0.5) / 6.0
    )
