"""Cross-tree read-only integrity tests comparing v1 (330-level) and v2 (66-level) official suites."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent
if REPO_ROOT.name == "tests":
    REPO_ROOT = REPO_ROOT.parent
V1_OFFICIAL = REPO_ROOT / "v1" / "suites" / "official"
V2_OFFICIAL = REPO_ROOT / "v2" / "suites" / "official"

OPT_IN_GAMES = frozenset(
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sort_key(puzzle: dict[str, object]) -> tuple[float, str]:
    metrics = puzzle["difficulty_metrics"]
    assert isinstance(metrics, dict)
    return (float(metrics["primary"]), str(puzzle["id"]))


def _expected_v2_ladder(v1_puzzles: list[dict[str, object]]) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    for tier in ("easy", "medium", "hard"):
        candidates = [p for p in v1_puzzles if p["tier"] == tier]
        if candidates:
            selected.append(max(candidates, key=_sort_key))
    return selected


def test_v1_official_suite_remains_intact_330_puzzles() -> None:
    manifest = json.loads((V1_OFFICIAL / "manifest.json").read_text(encoding="utf-8"))
    games = manifest["games"]
    assert len(games) == 22

    total = 0
    for gid, entry in sorted(games.items()):
        game_path = V1_OFFICIAL / entry.get("file", f"{gid}.json")
        assert game_path.is_file(), f"Missing v1 suite file {game_path}"
        assert _sha256(game_path) == entry["file_hash"], f"v1 file hash drifted for {gid}"
        payload = json.loads(game_path.read_text(encoding="utf-8"))
        puzzles = payload["puzzles"]
        assert len(puzzles) == 15, f"v1 {gid} expected 15 puzzles, got {len(puzzles)}"
        total += len(puzzles)

    assert total == 330


def test_v2_official_suite_is_exact_66_level_ladder_slice_of_v1() -> None:
    v1_manifest = json.loads((V1_OFFICIAL / "manifest.json").read_text(encoding="utf-8"))
    v2_manifest = json.loads((V2_OFFICIAL / "manifest.json").read_text(encoding="utf-8"))
    ref_data = json.loads((V2_OFFICIAL / "v2_ref_steps.json").read_text(encoding="utf-8"))

    assert v2_manifest["suite_id"] == "v2.0"
    assert v2_manifest["suite_version"] == "v2.0"
    assert sorted(v2_manifest["games"]) == sorted(v1_manifest["games"])
    assert len(v2_manifest["games"]) == 22

    core_count = 0
    opt_in_count = 0

    for gid, v2_entry in sorted(v2_manifest["games"].items()):
        v1_path = V1_OFFICIAL / f"{gid}.json"
        v2_path = V2_OFFICIAL / f"{gid}.json"
        v1_data = json.loads(v1_path.read_text(encoding="utf-8"))
        v2_data = json.loads(v2_path.read_text(encoding="utf-8"))

        assert v2_entry["puzzle_count"] == 3
        assert v2_entry["file_hash"] == _sha256(v2_path)
        assert v2_data["suite_id"] == "v2.0"
        assert v2_data["game_id"] == gid

        expected = _expected_v2_ladder(v1_data["puzzles"])
        actual = v2_data["puzzles"]
        assert len(actual) == 3
        assert actual == expected, f"v2 {gid} puzzles do not match v1 E/M/H ladder slice"

        ref_levels = ref_data["games"][gid]["levels"]
        assert len(ref_levels) == 3
        for idx, (puzzle, ref_lvl) in enumerate(zip(actual, ref_levels), start=1):
            assert ref_lvl["index"] == idx
            assert ref_lvl["level_id"] == puzzle["id"]
            assert ref_lvl["puzzle_hash"] == puzzle["puzzle_hash"]
            assert float(ref_lvl["primary"]) == float(puzzle["difficulty_metrics"]["primary"])

        if gid in OPT_IN_GAMES:
            opt_in_count += len(actual)
        else:
            core_count += len(actual)

    assert core_count == 36
    assert opt_in_count == 30
    assert core_count + opt_in_count == 66


_REMOVED_V2_LEGACY_MODULES = (
    Path("v2/src/puregamebench/core/runner.py"),
    Path("v2/src/puregamebench/core/orchestrator.py"),
    Path("v2/src/puregamebench/core/context.py"),
    Path("v2/src/puregamebench/storage/eco.py"),
)


def test_v2_legacy_v1_modules_removed_and_no_stale_bytecode() -> None:
    missing = []
    for rel in _REMOVED_V2_LEGACY_MODULES:
        target = REPO_ROOT / rel
        if target.exists():
            missing.append(str(rel))
        pycache = target.parent / "__pycache__"
        if pycache.is_dir():
            for pyc in pycache.glob(f"{target.stem}.*.pyc"):
                missing.append(str(pyc.relative_to(REPO_ROOT)))
    assert missing == [], f"Legacy v1 modules or bytecode still present in v2: {missing}"


def test_trees_have_no_cross_tree_imports_or_common_package() -> None:
    forbidden_dirs = (
        REPO_ROOT / "common",
        REPO_ROOT / "v1" / "common",
        REPO_ROOT / "v2" / "common",
        REPO_ROOT / "v1" / "src" / "common",
        REPO_ROOT / "v2" / "src" / "common",
        REPO_ROOT / "v1" / "src" / "puregamebench" / "common",
        REPO_ROOT / "v2" / "src" / "puregamebench" / "common",
        REPO_ROOT / "v1" / "src" / "puregamebench" / "v2",
    )
    existing = [str(p.relative_to(REPO_ROOT)) for p in forbidden_dirs if p.exists()]
    assert existing == [], f"Forbidden shared/cross-tree directories exist: {existing}"

    bad_roots = {"v1", "v2", "common"}
    violations: list[str] = []
    scan_dirs = (
        REPO_ROOT / "v1" / "src",
        REPO_ROOT / "v1" / "cli" / "puregamebench_cli",
        REPO_ROOT / "v2" / "src",
        REPO_ROOT / "v2" / "cli" / "puregamebench_cli",
    )
    for root in scan_dirs:
        for py_file in sorted(root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top in bad_roots:
                            violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".", 1)[0]
                    if top in bad_roots:
                        violations.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: from {node.module} import ...")
    assert violations == [], f"Cross-tree or common imports found: {violations}"


@pytest.mark.parametrize(
    ("ver", "script", "args"),
    [
        ("v1", "v1/run.py", ["--ver", "1", "list-games"]),
        ("v2", "v2/run.py", ["--ver", "2", "list-games"]),
        ("v1", "v1/cli/run_cli.py", ["--ver", "1", "--help"]),
        ("v2", "v2/cli/run_cli.py", ["--ver", "2", "--help"]),
    ],
)
def test_inner_clis_reject_ver_flag(ver: str, script: str, args: list[str]) -> None:
    vroot = REPO_ROOT / ver
    env = os.environ.copy()
    env.pop("PGB_DATA_DIR", None)
    env["PYTHONPATH"] = os.pathsep.join([str(vroot / "cli"), str(vroot / "src")])
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / script), *args],
        cwd=str(vroot),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 2, f"{script} {args}: rc={res.returncode} stdout={res.stdout} stderr={res.stderr}"
    assert res.stderr.strip() != ""
