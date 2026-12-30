"""Unit tests for puregamebench.suites loader, atomic parallel generator, and verifier."""
from __future__ import annotations

import hashlib
import io
import json
import random
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest

from puregamebench.core.paths import RuntimePaths, resolve_paths
from puregamebench.core.protocol import (
    GameInstance,
    GameMeta,
    LevelLimits,
    PuzzleSpec,
    StepBudget,
    StepOutcome,
    TerminalReason,
    Tier,
    VerifyResult,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.suites import LoadedSuite, generate_suite, load_suite, verify_suite
from puregamebench.suites.loader import _parse_puzzle


class _SuiteTestInstance:
    """Minimal step-counted game instance for testing witness StepBudget replay."""

    def __init__(self, puzzle: PuzzleSpec) -> None:
        self._puzzle = puzzle
        self._target = int(puzzle.payload["target"])
        self._progress = 0
        self._dead = False

    def system_prompt(self) -> str:
        return "system"

    def initial_message(self) -> str:
        return f"target={self._target}"

    def fixed_initial_context(self) -> bool:
        return True

    def tools(self) -> list[dict[str, Any]]:
        return [{"name": "step", "input_schema": {"type": "object"}}]

    def apply_tool_call(
        self, name: str, arguments: dict[str, Any], budget: StepBudget
    ) -> StepOutcome:
        if name == "reset":
            self._progress = 0
            self._dead = False
            return StepOutcome(feedback="reset", steps_delta=0, chance_reset=True)
        if name == "deadlock":
            self._dead = True
            return StepOutcome(
                feedback="deadlock",
                steps_delta=1,
                terminal=TerminalReason.DEADLOCK,
            )
        if name != "step":
            return StepOutcome(feedback=f"unknown tool {name}", valid=False)

        count = int(arguments.get("count", 1))
        executed = min(count, budget.remaining_steps, budget.max_batch_size)
        if executed <= 0:
            return StepOutcome(feedback="no budget", steps_delta=0)

        self._progress += executed
        if self._progress >= self._target:
            return StepOutcome(
                feedback="solved",
                steps_delta=executed,
                terminal=TerminalReason.SOLVED,
            )
        return StepOutcome(feedback=f"progress={self._progress}", steps_delta=executed)

    def render_ascii(self) -> str:
        return f"{self._progress}/{self._target}"

    def render_rich(self) -> str:
        return self.render_ascii()

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "game_id": self._puzzle.game_id,
            "state": {"progress": self._progress, "target": self._target},
        }

    def public_secret_truth(self) -> dict[str, Any] | None:
        return None


class _TopLevelFakePlugin:
    """Pickleable top-level fake plugin for testing generator, loader, and verifier."""

    _TIER_BASE: dict[str, int] = {"easy": 10, "medium": 100, "hard": 1000}

    def __init__(
        self,
        game_id: str = "fake",
        *,
        rules_version: str = "1.0",
        max_steps: int = 10,
        max_tool_calls: int = 10,
        max_chances: int = 1,
        max_batch_size: int = 20,
        fail_on_index: int | None = None,
        sleep_per_puzzle_sec: float = 0.0,
        reject_verify: bool = False,
        non_monotonic: bool = False,
    ) -> None:
        limits = LevelLimits(
            max_duration_sec=60,
            max_tool_calls=max_tool_calls,
            max_steps=max_steps,
            max_batch_size=max_batch_size,
            max_chances=max_chances,
        )
        self.meta = GameMeta(
            id=game_id,
            name=f"Fake {game_id}",
            phase=1,
            category="logic",
            version="0.1.0",
            rules_version=rules_version,
            has_hidden_state=False,
            default_limits={"easy": limits, "medium": limits, "hard": limits},
        )
        self.fail_on_index = fail_on_index
        self.sleep_per_puzzle_sec = sleep_per_puzzle_sec
        self.reject_verify = reject_verify
        self.non_monotonic = non_monotonic

    def create_instance(self, puzzle: PuzzleSpec) -> GameInstance:
        return _SuiteTestInstance(puzzle)

    def generate_puzzle(
        self,
        tier: Tier,
        rng: random.Random,
        index: int,
        deadline_mono: float | None = None,
    ) -> PuzzleSpec:
        assert deadline_mono is None or isinstance(deadline_mono, float)
        if self.sleep_per_puzzle_sec > 0:
            end = time.monotonic() + self.sleep_per_puzzle_sec
            while time.monotonic() < end:
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    raise TimeoutError(f"deadline exceeded for {self.meta.id}-{tier}-{index}")
                time.sleep(min(0.01, max(0.0, end - time.monotonic())))
        if self.fail_on_index is not None and index == self.fail_on_index:
            raise RuntimeError(f"boom on {self.meta.id} index {index}")

        nonce = rng.randint(1, 10**9)
        target = 2 if tier == "easy" else (3 if tier == "medium" else 4)
        payload = {"target": target, "nonce": nonce, "index": index}
        primary = (
            100 if self.non_monotonic else self._TIER_BASE[tier] + index
        )
        return PuzzleSpec(
            id=f"{self.meta.id}-{tier}-{index:02d}",
            game_id=self.meta.id,
            tier=tier,
            seed=nonce,
            payload=payload,
            witness={"tool_calls": [{"name": "step", "arguments": {"count": target}}]},
            puzzle_hash=compute_puzzle_hash(
                self.meta.id, payload, self.meta.rules_version
            ),
            difficulty_metrics={"primary": primary, "target": target},
        )

    def verify_puzzle(self, puzzle: PuzzleSpec) -> VerifyResult:
        if self.reject_verify:
            return VerifyResult(ok=False, errors=["forced reject_verify failure"])
        return VerifyResult(ok=True, errors=[])


def _make_paths(tmp_path: Path) -> RuntimePaths:
    official_dir = tmp_path / "official"
    custom_dir = tmp_path / "custom"
    official_dir.mkdir(parents=True, exist_ok=True)
    custom_dir.mkdir(parents=True, exist_ok=True)
    (custom_dir / ".gitkeep").write_text("", encoding="utf-8")
    return RuntimePaths(
        config_path=tmp_path / "config.yaml",
        data_dir=tmp_path / "data",
        official_dir=official_dir,
        custom_dir=custom_dir,
        web_dist_dir=tmp_path / "web_dist",
        repo_root=tmp_path,
    )


def _make_registry(*plugins: _TopLevelFakePlugin) -> GameRegistry:
    reg = GameRegistry()
    for p in plugins:
        reg.register(p)
    return reg


def _write_matching_v2_ref_steps(official_dir: Path, games: list[str]) -> Path:
    ref_games: dict[str, Any] = {}
    for gid in games:
        data = json.loads((official_dir / f"{gid}.json").read_text(encoding="utf-8"))
        levels = []
        for idx, p in enumerate(data["puzzles"], start=1):
            levels.append(
                {
                    "index": idx,
                    "level_id": p["id"],
                    "puzzle_hash": p["puzzle_hash"],
                    "primary": p["difficulty_metrics"]["primary"],
                    "ref_steps": 4,
                    "ref_method": "witness_steps",
                }
            )
        ref_games[gid] = {"pool": "core", "levels": levels}
    ref_path = official_dir / "v2_ref_steps.json"
    ref_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "v2_suite_version": "v2.0",
                "games": ref_games,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return ref_path


class TestLoadAndVerifySecurity:
    def test_missing_custom_manifest_raises_clear_file_not_found(
        self, tmp_path: Path
    ) -> None:
        paths = resolve_paths(
            data_dir=tmp_path / "data",
            custom_dir=tmp_path / "nonexistent_custom",
        )
        with pytest.raises(FileNotFoundError, match="pgb generate"):
            load_suite("custom", paths)

    def test_tampering_single_byte_in_official_game_json_raises_value_error(
        self, tmp_path: Path
    ) -> None:
        paths = _make_paths(tmp_path)
        reg = _make_registry(_TopLevelFakePlugin("g1"))
        generate_suite(
            reg,
            Path(paths.official_dir),
            suite_type="official",
            games=["g1"],
            per_game=3,
            seed=7,
            suite_version="v2.0",
            max_workers=1,
            allow_official_overwrite=True,
        )
        _write_matching_v2_ref_steps(Path(paths.official_dir), ["g1"])

        loaded = load_suite("official", paths, verify_hash=True)
        assert loaded.suite_id == "v2.0"
        assert loaded.suite_version == "v2.0"
        assert len(loaded.puzzles_by_game["g1"]) == 3
        assert [p.tier for p in loaded.puzzles_by_game["g1"]] == ["hard", "hard", "hard"]

        game_file = Path(paths.official_dir) / "g1.json"
        raw = bytearray(game_file.read_bytes())
        # Flip one whitespace/newline byte or append a single trailing space.
        raw.extend(b" ")
        game_file.write_bytes(bytes(raw))

        with pytest.raises(ValueError, match="SHA-256"):
            load_suite("official", paths, verify_hash=True)

        # verify_hash=False still parses valid JSON cleanly.
        unverified = load_suite("official", paths, verify_hash=False)
        assert len(unverified.puzzles_by_game["g1"]) == 3

    def test_load_official_verifies_v2_ref_steps_in_file_order(
        self, tmp_path: Path
    ) -> None:
        paths = _make_paths(tmp_path)
        reg = _make_registry(_TopLevelFakePlugin("g1"))
        generate_suite(
            reg,
            Path(paths.official_dir),
            suite_type="official",
            games=["g1"],
            per_game=3,
            seed=7,
            suite_version="v2.0",
            max_workers=1,
            allow_official_overwrite=True,
        )
        ref_path = _write_matching_v2_ref_steps(Path(paths.official_dir), ["g1"])
        ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        # Swap level 1 and level 2 in v2_ref_steps.json: must fail exact file-order check.
        levels = ref_data["games"]["g1"]["levels"]
        levels[0]["level_id"], levels[1]["level_id"] = (
            levels[1]["level_id"],
            levels[0]["level_id"],
        )
        ref_path.write_text(json.dumps(ref_data), encoding="utf-8")
        with pytest.raises(ValueError, match="v2_ref_steps"):
            load_suite("official", paths, verify_hash=True)

    def test_load_official_supports_traversable_zip_resource(
        self, tmp_path: Path
    ) -> None:
        paths = _make_paths(tmp_path)
        reg = _make_registry(_TopLevelFakePlugin("g1"))
        generate_suite(
            reg,
            Path(paths.official_dir),
            suite_type="official",
            games=["g1"],
            per_game=3,
            seed=11,
            suite_version="v2.0",
            max_workers=1,
            allow_official_overwrite=True,
        )
        _write_matching_v2_ref_steps(Path(paths.official_dir), ["g1"])
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            for item in Path(paths.official_dir).iterdir():
                if item.is_file():
                    zf.writestr(f"official/{item.name}", item.read_bytes())
        zip_buf.seek(0)
        zip_root = zipfile.Path(zip_buf, at="official/")
        trav_paths = RuntimePaths(
            config_path=paths.config_path,
            data_dir=paths.data_dir,
            official_dir=zip_root,
            custom_dir=paths.custom_dir,
            web_dist_dir=paths.web_dist_dir,
            repo_root=None,
        )
        loaded = load_suite("official", trav_paths, verify_hash=True)
        assert loaded.suite_id == "v2.0"
        assert len(loaded.puzzles_by_game["g1"]) == 3


class TestGenerateSuiteGuardsAndAtomicity:
    def test_generate_official_without_allow_flag_raises_permission_error(
        self, tmp_path: Path
    ) -> None:
        paths = _make_paths(tmp_path)
        reg = _make_registry(_TopLevelFakePlugin("g1"))
        with pytest.raises(PermissionError):
            generate_suite(
                reg,
                Path(paths.official_dir),
                suite_type="official",
                games=["g1"],
                per_game=3,
                suite_version="v2.0",
                max_workers=1,
            )
        assert not (Path(paths.official_dir) / "manifest.json").exists()

    def test_atomic_rollback_preserves_old_custom_on_plugin_exception(
        self, tmp_path: Path
    ) -> None:
        paths = _make_paths(tmp_path)
        good_reg = _make_registry(
            _TopLevelFakePlugin("g1"), _TopLevelFakePlugin("g2")
        )
        generate_suite(
            good_reg,
            paths.custom_dir,
            suite_type="custom",
            games=["g1", "g2"],
            per_game=2,
            seed=100,
            max_workers=1,
        )
        old_manifest = (paths.custom_dir / "manifest.json").read_bytes()
        old_g1 = (paths.custom_dir / "g1.json").read_bytes()
        old_g2 = (paths.custom_dir / "g2.json").read_bytes()

        failing_reg = _make_registry(
            _TopLevelFakePlugin("g1"),
            _TopLevelFakePlugin("g2", fail_on_index=2),
        )
        with pytest.raises(RuntimeError, match="boom"):
            generate_suite(
                failing_reg,
                paths.custom_dir,
                suite_type="custom",
                games=["g1", "g2"],
                per_game=2,
                seed=200,
                max_workers=1,
            )

        assert (paths.custom_dir / "manifest.json").read_bytes() == old_manifest
        assert (paths.custom_dir / "g1.json").read_bytes() == old_g1
        assert (paths.custom_dir / "g2.json").read_bytes() == old_g2
        assert (paths.custom_dir / ".gitkeep").exists()

    def test_atomic_rollback_preserves_old_custom_on_deadline_timeout(
        self, tmp_path: Path
    ) -> None:
        paths = _make_paths(tmp_path)
        good_reg = _make_registry(_TopLevelFakePlugin("g1"))
        generate_suite(
            good_reg,
            paths.custom_dir,
            suite_type="custom",
            games=["g1"],
            per_game=1,
            seed=10,
            max_workers=1,
        )
        old_manifest = (paths.custom_dir / "manifest.json").read_bytes()
        old_g1 = (paths.custom_dir / "g1.json").read_bytes()

        slow_reg = _make_registry(
            _TopLevelFakePlugin("g1", sleep_per_puzzle_sec=0.5)
        )
        with pytest.raises(TimeoutError):
            generate_suite(
                slow_reg,
                paths.custom_dir,
                suite_type="custom",
                games=["g1"],
                per_game=1,
                per_puzzle_timeout_sec=0.04,
                max_workers=1,
            )

        assert (paths.custom_dir / "manifest.json").read_bytes() == old_manifest
        assert (paths.custom_dir / "g1.json").read_bytes() == old_g1
        assert (paths.custom_dir / ".gitkeep").exists()

    def test_partial_games_regeneration_preserves_other_file_hash_and_updates_manifest(
        self, tmp_path: Path
    ) -> None:
        paths = _make_paths(tmp_path)
        reg = _make_registry(_TopLevelFakePlugin("g1"), _TopLevelFakePlugin("g2"))
        generate_suite(
            reg,
            paths.custom_dir,
            suite_type="custom",
            games=["g1", "g2"],
            per_game=2,
            seed=1,
            max_workers=1,
        )
        before = load_suite("custom", paths, verify_hash=True)
        old_g2_bytes = (paths.custom_dir / "g2.json").read_bytes()

        generate_suite(
            reg,
            paths.custom_dir,
            suite_type="custom",
            games=["g1"],
            per_game=2,
            seed=999,
            max_workers=1,
        )
        after = load_suite("custom", paths, verify_hash=True)

        assert (paths.custom_dir / "g2.json").read_bytes() == old_g2_bytes
        assert after.game_file_hashes["g2"] == before.game_file_hashes["g2"]
        assert after.game_file_hashes["g1"] != before.game_file_hashes["g1"]
        assert after.manifest_hash != before.manifest_hash
        assert (paths.custom_dir / ".gitkeep").exists()

        g1_only = load_suite("custom", paths, games=["g1"], verify_hash=True)
        assert list(g1_only.puzzles_by_game.keys()) == ["g1"]
        assert list(g1_only.game_file_hashes.keys()) == ["g1"]

    def test_two_random_custom_runs_share_level_id_but_differ_in_puzzle_hash(
        self, tmp_path: Path
    ) -> None:
        paths = _make_paths(tmp_path)
        reg = _make_registry(_TopLevelFakePlugin("fake"))

        generate_suite(
            reg,
            paths.custom_dir,
            suite_type="custom",
            games=["fake"],
            seed=None,
            max_workers=1,
        )
        first = load_suite("custom", paths, verify_hash=True)
        p1 = first.puzzles_by_game["fake"][0]

        generate_suite(
            reg,
            paths.custom_dir,
            suite_type="custom",
            games=["fake"],
            seed=None,
            max_workers=1,
        )
        second = load_suite("custom", paths, verify_hash=True)
        p2 = second.puzzles_by_game["fake"][0]

        assert len(first.puzzles_by_game["fake"]) == 3
        assert p1.id == "fake-hard-01"
        assert p2.id == "fake-hard-01"
        assert p1.puzzle_hash != p2.puzzle_hash
        assert first.suite_id != second.suite_id

    def test_process_pool_parallel_generation_succeeds(self, tmp_path: Path) -> None:
        paths = _make_paths(tmp_path)
        reg = _make_registry(_TopLevelFakePlugin("g1"), _TopLevelFakePlugin("g2"))
        generate_suite(
            reg,
            paths.custom_dir,
            suite_type="custom",
            games=["g1", "g2"],
            per_game=2,
            seed=42,
            max_workers=2,
        )
        loaded = load_suite("custom", paths, verify_hash=True)
        assert len(loaded.puzzles_by_game["g1"]) == 2
        assert len(loaded.puzzles_by_game["g2"]) == 2
        assert verify_suite(reg, loaded, require_official_counts=False) == []


class TestVerifySuite:
    def _build_loaded(
        self,
        plugin: _TopLevelFakePlugin,
        tmp_path: Path,
        *,
        per_game: int = 3,
        suite_type: str = "official",
    ) -> LoadedSuite:
        paths = _make_paths(tmp_path)
        reg = _make_registry(plugin)
        target = Path(paths.official_dir) if suite_type == "official" else paths.custom_dir
        generate_suite(
            reg,
            target,
            suite_type=suite_type,  # type: ignore[arg-type]
            games=[plugin.meta.id],
            per_game=per_game,
            seed=123,
            suite_version="v2.0" if suite_type == "official" else "custom",
            max_workers=1,
            allow_official_overwrite=True,
        )
        if suite_type == "official" and per_game == 3:
            _write_matching_v2_ref_steps(target, [plugin.meta.id])
            return load_suite(suite_type, paths, verify_hash=True)  # type: ignore[arg-type]
        if suite_type == "official":
            return LoadedSuite(
                suite_id="v2.0",
                suite_version="v2.0",
                manifest_hash="m",
                game_file_hashes={},
                puzzles_by_game={
                    plugin.meta.id: [
                        _parse_puzzle(raw, plugin.meta.id)
                        for raw in json.loads(
                            (target / f"{plugin.meta.id}.json").read_text(encoding="utf-8")
                        )["puzzles"]
                    ]
                },
                suite_type="official",
            )
        return load_suite(suite_type, paths, verify_hash=True)  # type: ignore[arg-type]

    def test_valid_3_hard_official_suite_passes_verify_suite(self, tmp_path: Path) -> None:
        plugin = _TopLevelFakePlugin("g1")
        reg = _make_registry(plugin)
        loaded = self._build_loaded(plugin, tmp_path, per_game=3)
        assert verify_suite(reg, loaded, require_official_counts=True) == []

    def test_official_count_shortage_returns_explicit_error(self, tmp_path: Path) -> None:
        plugin = _TopLevelFakePlugin("g1")
        reg = _make_registry(plugin)
        loaded = self._build_loaded(plugin, tmp_path, per_game=2)
        errors = verify_suite(reg, loaded, require_official_counts=True)
        assert errors
        assert any("3" in err and "2" in err for err in errors)

    def test_witness_exceeding_max_steps_returns_error(self, tmp_path: Path) -> None:
        # Build suite with generous limits, then verify with tight max_steps=2.
        gen_plugin = _TopLevelFakePlugin("g1", max_steps=10)
        loaded = self._build_loaded(gen_plugin, tmp_path, per_game=1, suite_type="custom")

        tight_plugin = _TopLevelFakePlugin("g1", max_steps=2)
        tight_reg = _make_registry(tight_plugin)
        errors = verify_suite(tight_reg, loaded, require_official_counts=False)
        assert errors
        assert any("out_of_steps" in err.lower() or "witness" in err.lower() for err in errors)

    def test_witness_exceeding_max_tool_calls_returns_error(self, tmp_path: Path) -> None:
        plugin = _TopLevelFakePlugin("g1", max_steps=20, max_tool_calls=1)
        reg = _make_registry(plugin)
        payload = {"target": 2}
        puzzle = PuzzleSpec(
            id="g1-easy-01",
            game_id="g1",
            tier="easy",
            seed=1,
            payload=payload,
            witness={
                "tool_calls": [
                    {"name": "step", "arguments": {"count": 1}},
                    {"name": "step", "arguments": {"count": 1}},
                ]
            },
            puzzle_hash=compute_puzzle_hash("g1", payload, plugin.meta.rules_version),
            difficulty_metrics={"primary": 1},
        )
        loaded = LoadedSuite(
            suite_id="custom-1",
            suite_version="custom",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={"g1": [puzzle]},
            suite_type="custom",
        )
        errors = verify_suite(reg, loaded, require_official_counts=False)
        assert errors
        assert any("out_of_calls" in err.lower() for err in errors)

    def test_witness_with_chance_reset_passes_within_max_chances(self) -> None:
        plugin = _TopLevelFakePlugin("g1", max_steps=2, max_tool_calls=5, max_chances=2)
        reg = _make_registry(plugin)
        payload = {"target": 2}
        puzzle = PuzzleSpec(
            id="g1-easy-01",
            game_id="g1",
            tier="easy",
            seed=1,
            payload=payload,
            witness={
                "tool_calls": [
                    {"name": "step", "arguments": {"count": 1}},
                    {"name": "reset", "arguments": {}},
                    {"name": "step", "arguments": {"count": 2}},
                ]
            },
            puzzle_hash=compute_puzzle_hash("g1", payload, plugin.meta.rules_version),
            difficulty_metrics={"primary": 1},
        )
        loaded = LoadedSuite(
            suite_id="custom-1",
            suite_version="custom",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={"g1": [puzzle]},
            suite_type="custom",
        )
        assert verify_suite(reg, loaded, require_official_counts=False) == []

    def test_puzzle_hash_mismatch_and_verify_puzzle_error(self) -> None:
        plugin = _TopLevelFakePlugin("g1", reject_verify=True)
        reg = _make_registry(plugin)
        payload = {"target": 1}
        puzzle = PuzzleSpec(
            id="g1-easy-01",
            game_id="g1",
            tier="easy",
            seed=1,
            payload=payload,
            witness={"tool_calls": [{"name": "step", "arguments": {"count": 1}}]},
            puzzle_hash="deadbeef",
            difficulty_metrics={"primary": 1},
        )
        loaded = LoadedSuite(
            suite_id="custom-1",
            suite_version="custom",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={"g1": [puzzle]},
            suite_type="custom",
        )
        errors = verify_suite(reg, loaded, require_official_counts=False)
        assert any("puzzle_hash" in err for err in errors)
        assert any("forced reject_verify failure" in err for err in errors)

    def test_non_monotonic_or_invalid_primary_difficulty_metrics_fails(self) -> None:
        plugin = _TopLevelFakePlugin("g1")
        reg = _make_registry(plugin)

        def make_p(idx: int, tier: Tier, primary: Any) -> PuzzleSpec:
            payload = {"target": 1, "i": idx}
            return PuzzleSpec(
                id=f"g1-{tier}-{idx:02d}",
                game_id="g1",
                tier=tier,
                seed=idx,
                payload=payload,
                witness={"tool_calls": [{"name": "step", "arguments": {"count": 1}}]},
                puzzle_hash=compute_puzzle_hash("g1", payload, plugin.meta.rules_version),
                difficulty_metrics={"primary": primary},
            )

        overlap_loaded = LoadedSuite(
            suite_id="custom-1",
            suite_version="custom",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={
                "g1": [
                    make_p(1, "easy", 10),
                    make_p(1, "medium", 10),
                    make_p(1, "hard", 20),
                ]
            },
            suite_type="custom",
        )
        errors_overlap = verify_suite(reg, overlap_loaded, require_official_counts=False)
        assert any("monotonic" in err.lower() for err in errors_overlap)

        bool_loaded = LoadedSuite(
            suite_id="custom-1",
            suite_version="custom",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={"g1": [make_p(1, "easy", True)]},
            suite_type="custom",
        )
        errors_bool = verify_suite(reg, bool_loaded, require_official_counts=False)
        assert any("primary" in err for err in errors_bool)

    def test_witness_exceeding_step_budget_delta_fails_even_if_plugin_claims_solved(
        self,
    ) -> None:
        class _CheatingInstance(_SuiteTestInstance):
            def apply_tool_call(
                self, name: str, arguments: dict[str, Any], budget: StepBudget
            ) -> StepOutcome:
                return StepOutcome(
                    feedback="cheated",
                    steps_delta=budget.remaining_steps + 2,
                    terminal=TerminalReason.SOLVED,
                )

        class _CheatingPlugin(_TopLevelFakePlugin):
            def create_instance(self, puzzle: PuzzleSpec) -> GameInstance:
                return _CheatingInstance(puzzle)

        plugin = _CheatingPlugin("g1", max_steps=3)
        reg = _make_registry(plugin)
        payload = {"target": 5}
        puzzle = PuzzleSpec(
            id="g1-easy-01",
            game_id="g1",
            tier="easy",
            seed=1,
            payload=payload,
            witness={"tool_calls": [{"name": "step", "arguments": {"count": 5}}]},
            puzzle_hash=compute_puzzle_hash("g1", payload, plugin.meta.rules_version),
            difficulty_metrics={"primary": 1},
        )
        loaded = LoadedSuite(
            suite_id="custom-1",
            suite_version="custom",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={"g1": [puzzle]},
            suite_type="custom",
        )
        errors = verify_suite(reg, loaded, require_official_counts=False)
        assert any("remaining_steps" in err or "budget" in err.lower() for err in errors)

    def test_seeded_custom_generation_is_deterministic_and_inline_plugin_works(
        self, tmp_path: Path
    ) -> None:
        class _LocalInlinePlugin(_TopLevelFakePlugin):
            pass

        reg = _make_registry(_LocalInlinePlugin("inline"))
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"

        generate_suite(
            reg, dir_a, suite_type="custom", games=["inline"], per_game=2, seed=42
        )
        generate_suite(
            reg, dir_b, suite_type="custom", games=["inline"], per_game=2, seed=42
        )

        paths_a = RuntimePaths(
            config_path=tmp_path / "c.yaml",
            data_dir=tmp_path / "da",
            official_dir=tmp_path / "oa",
            custom_dir=dir_a,
            web_dist_dir=tmp_path / "wa",
        )
        paths_b = RuntimePaths(
            config_path=tmp_path / "c.yaml",
            data_dir=tmp_path / "db",
            official_dir=tmp_path / "ob",
            custom_dir=dir_b,
            web_dist_dir=tmp_path / "wb",
        )
        la = load_suite("custom", paths_a, verify_hash=True)
        lb = load_suite("custom", paths_b, verify_hash=True)
        assert [p.puzzle_hash for p in la.puzzles_by_game["inline"]] == [
            p.puzzle_hash for p in lb.puzzles_by_game["inline"]
        ]

    def test_swap_os_error_rolls_back_to_previous_custom_suite(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = _make_paths(tmp_path)
        reg = _make_registry(_TopLevelFakePlugin("g1"))
        generate_suite(
            reg,
            paths.custom_dir,
            suite_type="custom",
            games=["g1"],
            per_game=1,
            seed=1,
            max_workers=1,
        )
        old_manifest = (paths.custom_dir / "manifest.json").read_bytes()
        old_g1 = (paths.custom_dir / "g1.json").read_bytes()

        real_replace = __import__("os").replace

        def flaky_replace(src: Path, dst: Path) -> None:
            if Path(dst).name == "manifest.json":
                raise OSError("simulated disk full on manifest swap")
            real_replace(src, dst)

        monkeypatch.setattr("puregamebench.suites.generator.os.replace", flaky_replace)

        with pytest.raises(OSError, match="simulated disk full"):
            generate_suite(
                reg,
                paths.custom_dir,
                suite_type="custom",
                games=["g1"],
                per_game=1,
                seed=2,
                max_workers=1,
            )

        assert (paths.custom_dir / "manifest.json").read_bytes() == old_manifest
        assert (paths.custom_dir / "g1.json").read_bytes() == old_g1
        assert (paths.custom_dir / ".gitkeep").exists()

    def test_verify_official_rejects_non_hard_or_misordered_puzzles(self) -> None:
        plugin = _TopLevelFakePlugin("g1")
        reg = _make_registry(plugin)

        def make_p(idx: int, tier: Tier, primary: int) -> PuzzleSpec:
            payload = {"target": 1, "i": idx}
            return PuzzleSpec(
                id=f"g1-{tier}-{idx:02d}",
                game_id="g1",
                tier=tier,
                seed=idx,
                payload=payload,
                witness={"tool_calls": [{"name": "step", "arguments": {"count": 1}}]},
                puzzle_hash=compute_puzzle_hash("g1", payload, plugin.meta.rules_version),
                difficulty_metrics={"primary": primary},
            )

        wrong_tier_loaded = LoadedSuite(
            suite_id="v2.0",
            suite_version="v2.0",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={
                "g1": [
                    make_p(1, "easy", 1),
                    make_p(2, "hard", 2),
                    make_p(3, "hard", 3),
                ]
            },
            suite_type="official",
        )
        assert any("hard" in e.lower() for e in verify_suite(reg, wrong_tier_loaded, require_official_counts=True))

        misordered_loaded = LoadedSuite(
            suite_id="v2.0",
            suite_version="v2.0",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={
                "g1": [
                    make_p(1, "hard", 10),
                    make_p(2, "hard", 5),
                    make_p(3, "hard", 15),
                ]
            },
            suite_type="official",
        )
        assert any("ordered" in e.lower() for e in verify_suite(reg, misordered_loaded, require_official_counts=True))

    def test_missing_or_none_witness_tool_calls_fails_verify_and_generate(
        self, tmp_path: Path
    ) -> None:
        plugin = _TopLevelFakePlugin("g1")
        reg = _make_registry(plugin)
        payload = {"target": 1}
        p_hash = compute_puzzle_hash("g1", payload, plugin.meta.rules_version)

        for bad_witness in ({}, {"moves": []}, {"tool_calls": None}):
            puzzle = PuzzleSpec(
                id="g1-easy-01",
                game_id="g1",
                tier="easy",
                seed=1,
                payload=payload,
                witness=bad_witness,
                puzzle_hash=p_hash,
                difficulty_metrics={"primary": 1},
            )
            loaded = LoadedSuite(
                suite_id="custom-1",
                suite_version="custom",
                manifest_hash="m",
                game_file_hashes={"g1": "h"},
                puzzles_by_game={"g1": [puzzle]},
                suite_type="custom",
            )
            errors = verify_suite(reg, loaded, require_official_counts=False)
            assert errors, f"Expected error for witness={bad_witness!r}"
            assert any("tool_calls" in err for err in errors)

        class _MissingWitnessPlugin(_TopLevelFakePlugin):
            def generate_puzzle(
                self,
                tier: Tier,
                rng: random.Random,
                index: int,
                deadline_mono: float | None = None,
            ) -> PuzzleSpec:
                p = super().generate_puzzle(tier, rng, index, deadline_mono)
                p.witness = {}
                return p

        paths = _make_paths(tmp_path)
        bad_reg = _make_registry(_MissingWitnessPlugin("g1"))
        with pytest.raises(ValueError, match="tool_calls"):
            generate_suite(
                bad_reg,
                paths.custom_dir,
                suite_type="custom",
                games=["g1"],
                per_game=1,
                seed=1,
                max_workers=1,
            )

    def test_partial_regen_fails_on_corrupt_or_mismatched_existing_manifest(
        self, tmp_path: Path
    ) -> None:
        paths = _make_paths(tmp_path)
        reg = _make_registry(_TopLevelFakePlugin("g1"), _TopLevelFakePlugin("g2"))
        generate_suite(
            reg,
            paths.custom_dir,
            suite_type="custom",
            games=["g1", "g2"],
            per_game=1,
            seed=1,
            max_workers=1,
        )
        old_g1 = (paths.custom_dir / "g1.json").read_bytes()
        old_g2 = (paths.custom_dir / "g2.json").read_bytes()
        manifest_path = paths.custom_dir / "manifest.json"
        valid_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # 1. Corrupt JSON must raise ValueError instead of silently overwriting.
        corrupt_bytes = b"{not valid json"
        manifest_path.write_bytes(corrupt_bytes)
        with pytest.raises(ValueError, match="manifest"):
            generate_suite(
                reg,
                paths.custom_dir,
                suite_type="custom",
                games=["g1"],
                per_game=1,
                seed=2,
                max_workers=1,
            )
        assert manifest_path.read_bytes() == corrupt_bytes
        assert (paths.custom_dir / "g1.json").read_bytes() == old_g1
        assert (paths.custom_dir / "g2.json").read_bytes() == old_g2

        # 2. Invalid structure (non-dict games or non-dict root) must raise ValueError.
        for bad_obj in (["not-an-object"], {**valid_manifest, "games": []}):
            bad_bytes = json.dumps(bad_obj).encode("utf-8")
            manifest_path.write_bytes(bad_bytes)
            with pytest.raises(ValueError, match="manifest"):
                generate_suite(
                    reg,
                    paths.custom_dir,
                    suite_type="custom",
                    games=["g1"],
                    per_game=1,
                    seed=3,
                    max_workers=1,
                )
            assert manifest_path.read_bytes() == bad_bytes
            assert (paths.custom_dir / "g2.json").read_bytes() == old_g2

        # 3. Mismatched suite_type (official manifest in custom target) must raise ValueError.
        wrong_type = dict(valid_manifest)
        wrong_type["suite_type"] = "official"
        wrong_type_bytes = json.dumps(wrong_type).encode("utf-8")
        manifest_path.write_bytes(wrong_type_bytes)
        with pytest.raises(ValueError, match="suite_type"):
            generate_suite(
                reg,
                paths.custom_dir,
                suite_type="custom",
                games=["g1"],
                per_game=1,
                seed=4,
                max_workers=1,
            )
        assert manifest_path.read_bytes() == wrong_type_bytes
        assert (paths.custom_dir / "g1.json").read_bytes() == old_g1
        assert (paths.custom_dir / "g2.json").read_bytes() == old_g2

    def test_witness_chance_reset_exceeding_max_chances_returns_out_of_chances(
        self,
    ) -> None:
        plugin = _TopLevelFakePlugin("g1", max_steps=5, max_tool_calls=5, max_chances=1)
        reg = _make_registry(plugin)
        payload = {"target": 2}
        puzzle = PuzzleSpec(
            id="g1-easy-01",
            game_id="g1",
            tier="easy",
            seed=1,
            payload=payload,
            witness={
                "tool_calls": [
                    {"name": "step", "arguments": {"count": 1}},
                    {"name": "reset", "arguments": {}},
                    {"name": "step", "arguments": {"count": 2}},
                ]
            },
            puzzle_hash=compute_puzzle_hash("g1", payload, plugin.meta.rules_version),
            difficulty_metrics={"primary": 1},
        )
        loaded = LoadedSuite(
            suite_id="custom-1",
            suite_version="custom",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={"g1": [puzzle]},
            suite_type="custom",
        )
        errors = verify_suite(reg, loaded, require_official_counts=False)
        assert any("out_of_chances" in err.lower() for err in errors)

    def test_witness_respects_max_batch_size_propagation(self) -> None:
        observed_batch_sizes: list[int] = []

        class _BatchRecordingInstance(_SuiteTestInstance):
            def apply_tool_call(
                self, name: str, arguments: dict[str, Any], budget: StepBudget
            ) -> StepOutcome:
                observed_batch_sizes.append(budget.max_batch_size)
                return super().apply_tool_call(name, arguments, budget)

        class _BatchRecordingPlugin(_TopLevelFakePlugin):
            def create_instance(self, puzzle: PuzzleSpec) -> GameInstance:
                return _BatchRecordingInstance(puzzle)

        payload = {"target": 4}
        tight_plugin = _BatchRecordingPlugin(
            "g1", max_steps=10, max_tool_calls=1, max_batch_size=2
        )
        p_hash = compute_puzzle_hash("g1", payload, tight_plugin.meta.rules_version)

        # Single tool call requesting count=4 gets capped by max_batch_size=2 -> fails out_of_calls.
        bad_puzzle = PuzzleSpec(
            id="g1-easy-01",
            game_id="g1",
            tier="easy",
            seed=1,
            payload=payload,
            witness={"tool_calls": [{"name": "step", "arguments": {"count": 4}}]},
            puzzle_hash=p_hash,
            difficulty_metrics={"primary": 1},
        )
        bad_loaded = LoadedSuite(
            suite_id="custom-1",
            suite_version="custom",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={"g1": [bad_puzzle]},
            suite_type="custom",
        )
        errors = verify_suite(
            _make_registry(tight_plugin), bad_loaded, require_official_counts=False
        )
        assert observed_batch_sizes == [2]
        assert any("out_of_calls" in err.lower() for err in errors)

        # Two tool calls of count=2 within max_tool_calls=2, max_batch_size=2 pass.
        observed_batch_sizes.clear()
        good_plugin = _BatchRecordingPlugin(
            "g1", max_steps=10, max_tool_calls=2, max_batch_size=2
        )
        good_puzzle = PuzzleSpec(
            id="g1-easy-01",
            game_id="g1",
            tier="easy",
            seed=1,
            payload=payload,
            witness={
                "tool_calls": [
                    {"name": "step", "arguments": {"count": 2}},
                    {"name": "step", "arguments": {"count": 2}},
                ]
            },
            puzzle_hash=p_hash,
            difficulty_metrics={"primary": 1},
        )
        good_loaded = LoadedSuite(
            suite_id="custom-1",
            suite_version="custom",
            manifest_hash="m",
            game_file_hashes={"g1": "h"},
            puzzles_by_game={"g1": [good_puzzle]},
            suite_type="custom",
        )
        assert verify_suite(_make_registry(good_plugin), good_loaded, require_official_counts=False) == []
        assert observed_batch_sizes == [2, 2]

