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
    parse_module_mode,
    sanitize_filename,
)
from puregamebench.core.paths import RuntimePaths, resolve_paths
from puregamebench.core.protocol import (
    DEFAULT_TIER_TIMEOUTS,
    SCORING_RULES_VERSION,
    SPEED_BONUS_RATIO,
    SPEED_BONUS_STEPS,
    TIER_MAX_SCORES,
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
    compute_level_score,
    compute_puzzle_hash,
    compute_speed_factor,
    effective_rules_version,
)
from puregamebench.core.registry import GameRegistry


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
        assert SCORING_RULES_VERSION == "2.0"
        assert SPEED_BONUS_RATIO == pytest.approx(0.25)
        assert TIER_MAX_SCORES == {"easy": 1.25, "medium": 2.5, "hard": 3.75}
        assert SPEED_BONUS_STEPS == (
            (30, 1.0),
            (60, 0.8),
            (120, 0.6),
            (240, 0.4),
            (420, 0.2),
            (600, 0.0),
        )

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
    def test_resolve_paths_dual_anchor_priority_and_ignores_cwd_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        v1_root = Path(__file__).resolve().parents[2]
        project_root = v1_root.parent
        (tmp_path / "config.yaml").write_text("models: []\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("PGB_DATA_DIR", raising=False)

        # Default resolves against module-anchored version_root/project_root, ignoring cwd/config.yaml
        paths_default = resolve_paths(None, None, None)
        assert isinstance(paths_default, RuntimePaths)
        assert paths_default.repo_root == v1_root
        assert paths_default.data_dir == (project_root / "data" / "v1").resolve()
        assert paths_default.custom_dir == (v1_root / "suites" / "custom").resolve()
        assert paths_default.config_path == (project_root / "config.yaml").resolve()
        assert paths_default.db_path == paths_default.data_dir / "benchmark_v1.db"
        assert paths_default.logs_dir == paths_default.data_dir / "logs"
        assert paths_default.replays_dir == paths_default.data_dir / "replays"
        assert paths_default.site_dir == paths_default.data_dir / "site"
        assert paths_default.official_dir == (v1_root / "suites" / "official").resolve()

        # PGB_DATA_DIR overrides default without appending /v1
        env_data = tmp_path / "env_data"
        monkeypatch.setenv("PGB_DATA_DIR", str(env_data))
        paths_env = resolve_paths(None, None, None)
        assert paths_env.data_dir == env_data.resolve()
        assert paths_env.db_path == env_data.resolve() / "benchmark_v1.db"

        # Explicit CLI data_dir overrides PGB_DATA_DIR without appending /v1
        cli_data = tmp_path / "cli_data"
        paths_cli = resolve_paths(None, str(cli_data), None)
        assert paths_cli.data_dir == cli_data.resolve()
        assert paths_cli.db_path == cli_data.resolve() / "benchmark_v1.db"

        # Explicit config and custom_dir override defaults
        custom_cfg = tmp_path / "my.yaml"
        explicit_custom = tmp_path / "explicit_custom"
        paths_explicit = resolve_paths(str(custom_cfg), str(cli_data), str(explicit_custom))
        assert paths_explicit.config_path == custom_cfg.resolve()
        assert paths_explicit.custom_dir == explicit_custom.resolve()

    def test_unrelated_pyproject_in_cwd_is_ignored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        v1_root = Path(__file__).resolve().parents[2]
        other = tmp_path / "other_project"
        other.mkdir()
        (other / "pyproject.toml").write_text(
            '[project]\nname = "unrelated"\ndependencies = ["puregamebench"]\n',
            encoding="utf-8",
        )
        (other / "config.yaml").write_text("models: []\n", encoding="utf-8")
        monkeypatch.chdir(other)
        monkeypatch.delenv("PGB_DATA_DIR", raising=False)

        paths = resolve_paths(None, None, None)
        assert paths.repo_root == v1_root
        assert paths.config_path != (other / "config.yaml").resolve()
        assert paths.official_dir == (v1_root / "suites" / "official").resolve()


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
        assert parse_module_mode("mode:3:level:all") == {"mode": "3", "level": "all"}
        with pytest.raises(ValueError):
            parse_module_mode("bad")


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


def test_speed_bonus_option_a_step_boundaries_and_tier_weights() -> None:
    expected_factors = [
        (0.0, 1.0),
        (15.0, 1.0),
        (30.0, 1.0),
        (30.001, 0.8),
        (60.0, 0.8),
        (60.001, 0.6),
        (120.0, 0.6),
        (120.001, 0.4),
        (240.0, 0.4),
        (240.001, 0.2),
        (420.0, 0.2),
        (420.001, 0.0),
        (600.0, 0.0),
        (600.001, 0.0),
    ]
    for sec, want in expected_factors:
        assert compute_speed_factor(sec, 600.0) == want, f"sec={sec}"

    # Each tier speed bonus max is 0.25 * w (exact 20% of total tier max score)
    for tier, base, max_bonus in (
        ("easy", 1.0, 0.25),
        ("medium", 2.0, 0.50),
        ("hard", 3.0, 0.75),
    ):
        tot, b, spd, f = compute_level_score(tier, True, 30_000, 600)  # type: ignore[arg-type]
        assert (tot, b, spd, f) == (base + max_bonus, base, max_bonus, 1.0)
        assert spd / tot == pytest.approx(0.20)
        # Unpassed always yields zeros
        assert compute_level_score(tier, False, 5_000, 600) == (0.0, 0.0, 0.0, 0.0)  # type: ignore[arg-type]

    # Exact step values on hard (w=3, step=0.15) without IEEE-754 drift
    assert compute_level_score("hard", True, 60_000, 600) == (3.6, 3.0, 0.6, 0.8)
    assert compute_level_score("hard", True, 120_000, 600) == (3.45, 3.0, 0.45, 0.6)
    assert compute_level_score("hard", True, 240_000, 600) == (3.3, 3.0, 0.3, 0.4)
    assert compute_level_score("hard", True, 420_000, 600) == (3.15, 3.0, 0.15, 0.2)
    assert compute_level_score("hard", True, 599_000, 600) == (3.0, 3.0, 0.0, 0.0)

    # Custom tighter cap clamps factor to 0 above cap
    assert compute_speed_factor(65.0, 60.0) == 0.0

    # Run-level cohort rules_version mapping
    assert effective_rules_version("1.0") == "2.0"
    assert effective_rules_version("1.5") == "1.5/score-2.0"
