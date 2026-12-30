"""Tests for PureGameBenchmark v2 baselines, hidden-state solvers, and v2_ref_steps.json."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from puregamebench.core.paths import resolve_paths
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import load_suite
from puregamebench.v2.protocol import select_v2_levels


def test_compute_v2_manifest_hash_binds_official_hash_and_ref_bytes() -> None:
    from puregamebench.v2.baselines import compute_v2_manifest_hash

    official_hash = "a" * 64
    ref_bytes = b'{"schema_version":1}\n'
    expected = hashlib.sha256(
        f"{official_hash}:".encode("utf-8") + ref_bytes
    ).hexdigest()

    assert compute_v2_manifest_hash(official_hash, ref_bytes) == expected
    assert compute_v2_manifest_hash(official_hash, ref_bytes + b" ") != expected
    assert compute_v2_manifest_hash("b" * 64, ref_bytes) != expected


def test_load_and_verify_v2_ref_steps_detects_missing_mismatch_and_invalid_steps(
    tmp_path: Path,
) -> None:
    from puregamebench.v2.baselines import (
        V2_REF_STEPS_FILENAME,
        load_v2_ref_steps,
        lookup_ref_steps,
        verify_v2_ref_steps,
    )

    paths = resolve_paths()
    suite = load_suite("official", paths, games=["cube"], verify_hash=True)
    selected = select_v2_levels(suite.puzzles_by_game["cube"])

    valid_payload = {
        "schema_version": 1,
        "v2_suite_version": "v2.0",
        "games": {
            "cube": {
                "pool": "core",
                "levels": [
                    {
                        "index": idx,
                        "level_id": p.id,
                        "puzzle_hash": p.puzzle_hash,
                        "primary": p.difficulty_metrics["primary"],
                        "ref_steps": ref,
                        "ref_method": "witness_steps",
                    }
                    for idx, (p, ref) in enumerate(zip(selected, (12, 14, 14)), start=1)
                ],
            }
        },
    }
    ref_file = tmp_path / V2_REF_STEPS_FILENAME
    raw_bytes = (json.dumps(valid_payload, indent=2) + "\n").encode("utf-8")
    ref_file.write_bytes(raw_bytes)

    loaded, loaded_bytes = load_v2_ref_steps(tmp_path)
    assert loaded_bytes == raw_bytes
    assert verify_v2_ref_steps(suite, loaded) == []
    assert lookup_ref_steps(loaded, "cube", selected[0].id) == 12
    with pytest.raises(KeyError):
        lookup_ref_steps(loaded, "cube", "cube-hard-99")

    # Missing level
    missing = json.loads(raw_bytes)
    missing["games"]["cube"]["levels"].pop()
    assert any("missing" in err.lower() or "count" in err.lower() for err in verify_v2_ref_steps(suite, missing))

    # Mismatched puzzle_hash
    bad_hash = json.loads(raw_bytes)
    bad_hash["games"]["cube"]["levels"][0]["puzzle_hash"] = "0" * 64
    assert any("puzzle_hash" in err for err in verify_v2_ref_steps(suite, bad_hash))

    # Non-positive and bool ref_steps
    zero_steps = json.loads(raw_bytes)
    zero_steps["games"]["cube"]["levels"][1]["ref_steps"] = 0
    assert any("ref_steps" in err for err in verify_v2_ref_steps(suite, zero_steps))

    bool_steps = json.loads(raw_bytes)
    bool_steps["games"]["cube"]["levels"][1]["ref_steps"] = True
    assert any("ref_steps" in err for err in verify_v2_ref_steps(suite, bool_steps))

    # Self-referential checksum forbidden
    with_checksum = json.loads(raw_bytes)
    with_checksum["checksum"] = "deadbeef"
    assert any("checksum" in err.lower() for err in verify_v2_ref_steps(suite, with_checksum))


def test_solve_guess_entropy_canonical_first_guess_zero_peek_and_convergence() -> None:
    from puregamebench.games.guess.engine import score_guess, validate_code
    from puregamebench.v2.baselines import solve_guess_entropy

    colors = ["R", "G", "B", "Y", "O", "P", "C", "W"]

    # Unique-color small board (canonical first guess = colors[:length])
    g_nodup_a = solve_guess_entropy(4, colors[:6], False, ["Y", "O", "P", "R"])
    g_nodup_b = solve_guess_entropy(4, colors[:6], False, ["Y", "O", "P", "G"])
    assert g_nodup_a[0] == ["R", "G", "B", "Y"]
    assert g_nodup_a[-1] == ["Y", "O", "P", "R"]
    assert score_guess(["Y", "O", "P", "R"], g_nodup_a[0]) == score_guess(["Y", "O", "P", "G"], g_nodup_b[0])
    assert g_nodup_a[1] == g_nodup_b[1]

    # Full 6-slot 8-color with duplicates (262,144 space > 2000 cap)
    secret_a = ["C", "O", "O", "R", "C", "P"]
    secret_b = ["C", "O", "O", "R", "P", "C"]
    # Both share exact same feedback against ["R", "R", "G", "G", "B", "Y"] -> (0, 1)
    assert score_guess(secret_a, ["R", "R", "G", "G", "B", "Y"]) == score_guess(
        secret_b, ["R", "R", "G", "G", "B", "Y"]
    )

    guesses_a1 = solve_guess_entropy(6, colors, True, secret_a)
    guesses_a2 = solve_guess_entropy(6, colors, True, secret_a)
    guesses_b = solve_guess_entropy(6, colors, True, secret_b)

    assert guesses_a1 == guesses_a2
    assert guesses_a1[0] == ["R", "R", "G", "G", "B", "Y"]
    assert guesses_a1[1] == guesses_b[1]
    assert guesses_a1[-1] == secret_a
    assert guesses_b[-1] == secret_b
    for g in guesses_a1:
        validate_code(g, length=6, colors=colors, allow_duplicates=True)
    # No duplicate guesses
    assert len({tuple(g) for g in guesses_a1}) == len(guesses_a1)


def test_solve_blackbox_exact_convergence_uniqueness_and_zero_peek() -> None:
    import itertools

    from puregamebench.games.blackbox.engine import (
        BlackBoxGame,
        all_port_signature,
        all_ports,
        trace_ray,
    )
    from puregamebench.v2.baselines import solve_blackbox_exact

    # Small 4x4 board with 2 atoms: C(16, 2) = 120 configs for independent brute-force check
    all_cells = [[r, c] for r in range(4) for c in range(4)]
    all_configs = [list(combo) for combo in itertools.combinations(all_cells, 2)]

    def distinct_consistent_sigs(
        obs: list[tuple[str, str]],
    ) -> set[tuple[tuple[str, str], ...]]:
        sigs: set[tuple[tuple[str, str], ...]] = set()
        for cfg in all_configs:
            if all(trace_ray(4, 4, cfg, p).result == res for p, res in obs):
                sigs.add(tuple(sorted(all_port_signature(4, 4, cfg).items())))
        return sigs

    atoms = [[0, 2], [2, 1]]
    ports_1, submit_1 = solve_blackbox_exact(4, 4, 2, atoms)
    ports_2, submit_2 = solve_blackbox_exact(4, 4, 2, atoms)

    assert ports_1 == ports_2
    assert submit_1 == submit_2
    assert len(set(ports_1)) == len(ports_1)
    assert set(ports_1).issubset(set(all_ports(4, 4)))

    # Submitted atoms must pass BlackBoxGame.submit (observational equivalence)
    game = BlackBoxGame(4, 4, atoms, max_rays=16)
    solved, _ = game.submit(submit_1)
    assert solved is True

    # Independent brute-force uniqueness check: exactly 1 consistent signature at stop
    full_obs = [(p, trace_ray(4, 4, atoms, p).result) for p in ports_1]
    assert len(distinct_consistent_sigs(full_obs)) == 1
    # Dropping the last fired ray must leave >= 2 distinct-signature consistent configs
    assert len(distinct_consistent_sigs(full_obs[:-1])) >= 2

    # Zero-peeking: two configs with identical first-ray outcome pick the exact same 2nd port
    first_res = trace_ray(4, 4, atoms, ports_1[0]).result
    partner = next(
        cfg
        for cfg in all_configs
        if cfg != atoms and trace_ray(4, 4, cfg, ports_1[0]).result == first_res
    )
    ports_partner, _ = solve_blackbox_exact(4, 4, 2, partner)
    assert ports_partner[0] == ports_1[0]
    assert ports_partner[1] == ports_1[1]


def test_compute_ref_steps_matches_official_known_values() -> None:
    from puregamebench.v2.baselines import compute_ref_steps

    paths = resolve_paths()
    registry = GameRegistry().discover_builtins()
    suite = load_suite(
        "official",
        paths,
        games=["bridge_lab", "minesweeper", "freecell", "marble_run", "tangram", "cube", "sokoban"],
        verify_hash=True,
    )

    expected = {
        "bridge_lab": [(1, "witness_steps"), (1, "witness_steps"), (1, "witness_steps")],
        "minesweeper": [
            (25, "logic_reveal_solver"),
            (50, "logic_reveal_solver"),
            (89, "logic_reveal_solver"),
        ],
        "freecell": [(34, "witness_steps"), (57, "witness_steps"), (103, "witness_steps")],
        "marble_run": [(14, "witness_steps"), (29, "witness_steps"), (48, "witness_steps")],
        "tangram": [(6, "witness_steps"), (8, "witness_steps"), (8, "witness_steps")],
        "cube": [(6, "witness_steps"), (7, "witness_steps"), (14, "witness_steps")],
        "sokoban": [(45, "witness_steps"), (101, "witness_steps"), (135, "witness_steps")],
    }
    for gid, exp_list in expected.items():
        plugin = registry.get(gid)
        selected = select_v2_levels(suite.puzzles_by_game[gid])
        got = [compute_ref_steps(plugin, puzzle) for puzzle in selected]
        assert got == exp_list, f"{gid}: expected {exp_list}, got {got}"
        if gid == "minesweeper":
            assert all("mines" not in p.payload for p in selected)


def test_compute_ref_steps_supports_custom_dynamic_suite() -> None:
    from puregamebench.v2.baselines import build_v2_ref_steps_payload, compute_ref_steps

    paths = resolve_paths()
    registry = GameRegistry().discover_builtins()
    suite = load_suite("official", paths, games=["cube", "guess", "blackbox"], verify_hash=True)

    # Confirm compute_ref_steps works for hidden-state solvers too
    g_steps, g_method = compute_ref_steps(
        registry.get("guess"), select_v2_levels(suite.puzzles_by_game["guess"])[0]
    )
    assert g_method == "entropy_solver"
    assert g_steps >= 1

    b_steps, b_method = compute_ref_steps(
        registry.get("blackbox"), select_v2_levels(suite.puzzles_by_game["blackbox"])[0]
    )
    assert b_method == "exact_equiv_ray_solver"
    assert 2 <= b_steps <= 33

    # Build payload dynamically for a subset (same path as custom suites)
    cube_only = load_suite("official", paths, games=["cube"], verify_hash=True)
    payload = build_v2_ref_steps_payload(cube_only, registry)
    assert payload["schema_version"] == 1
    assert "checksum" not in payload
    assert [lvl["ref_steps"] for lvl in payload["games"]["cube"]["levels"]] == [6, 7, 14]


def test_frozen_official_v2_ref_steps_json_covers_all_66_ladder_levels() -> None:
    from puregamebench.v2.baselines import (
        compute_v2_manifest_hash,
        load_v2_ref_steps,
        verify_v2_ref_steps,
    )

    paths = resolve_paths()
    suite = load_suite("official", paths, verify_hash=True)
    ref_data, ref_bytes = load_v2_ref_steps(paths.official_dir)

    assert "checksum" not in ref_data
    assert verify_v2_ref_steps(suite, ref_data) == []
    assert len(ref_data["games"]) == 22

    total_levels = sum(len(g["levels"]) for g in ref_data["games"].values())
    assert total_levels == 66

    # Verify exact frozen L1(easy)..L3(hard) level_ids for all 22 games
    expected_level_ids = {
        "bridge_lab": ["bridge_lab-easy-02", "bridge_lab-medium-02", "bridge_lab-hard-02"],
        "cube": ["cube-easy-03", "cube-medium-05", "cube-hard-05"],
        "sokoban": ["sokoban-easy-05", "sokoban-medium-03", "sokoban-hard-03"],
        "freecell": ["freecell-easy-01", "freecell-medium-03", "freecell-hard-04"],
        "klotski": ["klotski-easy-01", "klotski-medium-03", "klotski-hard-05"],
        "minesweeper": ["minesweeper-easy-04", "minesweeper-medium-01", "minesweeper-hard-02"],
        "tangram": ["tangram-easy-02", "tangram-medium-05", "tangram-hard-03"],
        "blackbox": ["blackbox-easy-04", "blackbox-medium-04", "blackbox-hard-04"],
        "guess": ["guess-easy-05", "guess-medium-02", "guess-hard-01"],
        "loopy": ["loopy-easy-02", "loopy-medium-02", "loopy-hard-02"],
        "pattern": ["pattern-easy-01", "pattern-medium-02", "pattern-hard-01"],
        "pegs": ["pegs-easy-04", "pegs-medium-01", "pegs-hard-04"],
        "sudoku": ["sudoku-easy-05", "sudoku-medium-03", "sudoku-hard-05"],
        "bridges": ["bridges-easy-05", "bridges-medium-05", "bridges-hard-05"],
        "dominosa": ["dominosa-easy-02", "dominosa-medium-01", "dominosa-hard-02"],
        "flip": ["flip-easy-04", "flip-medium-05", "flip-hard-04"],
        "kakuro": ["kakuro-easy-03", "kakuro-medium-03", "kakuro-hard-05"],
        "yinyang": ["yinyang-easy-03", "yinyang-medium-01", "yinyang-hard-04"],
        "marble_run": ["marble_run-easy-03", "marble_run-medium-01", "marble_run-hard-02"],
        "atomix": ["atomix-easy-04", "atomix-medium-01", "atomix-hard-02"],
        "rush_hour": ["rush_hour-easy-03", "rush_hour-medium-03", "rush_hour-hard-05"],
        "baba_is_you": ["baba_is_you-easy-03", "baba_is_you-medium-03", "baba_is_you-hard-02"],
    }
    for gid, ids in expected_level_ids.items():
        levels = ref_data["games"][gid]["levels"]
        assert [lvl["level_id"] for lvl in levels] == ids

    core_games = [g for g, info in ref_data["games"].items() if info["pool"] == "core"]
    opt_in_games = [g for g, info in ref_data["games"].items() if info["pool"] == "opt-in"]
    assert len(core_games) == 12
    assert len(opt_in_games) == 10

    assert [lvl["ref_steps"] for lvl in ref_data["games"]["minesweeper"]["levels"]] == [25, 50, 89]
    assert [lvl["ref_steps"] for lvl in ref_data["games"]["freecell"]["levels"]] == [34, 57, 103]
    assert [lvl["ref_steps"] for lvl in ref_data["games"]["marble_run"]["levels"]] == [14, 29, 48]
    assert [lvl["ref_steps"] for lvl in ref_data["games"]["bridge_lab"]["levels"]] == [1, 1, 1]

    joint_hash = compute_v2_manifest_hash(suite.manifest_hash, ref_bytes)
    assert len(joint_hash) == 64


def test_verify_v2_ref_steps_supports_subset_and_recomputes_with_registry() -> None:
    from puregamebench.v2.baselines import load_v2_ref_steps, verify_v2_ref_steps

    paths = resolve_paths()
    registry = GameRegistry().discover_builtins()
    subset_suite = load_suite("official", paths, games=["cube"], verify_hash=True)
    full_ref, _ = load_v2_ref_steps(paths.official_dir)

    # Default check_extra_games=True flags games outside the filtered subset
    default_errors = verify_v2_ref_steps(subset_suite, full_ref)
    assert any("extra game" in err.lower() for err in default_errors)

    # check_extra_games=False + registry verifies the subset cleanly
    assert (
        verify_v2_ref_steps(
            subset_suite,
            full_ref,
            check_extra_games=False,
            registry=registry,
        )
        == []
    )

    # Tampered ref_steps is caught when registry is provided
    tampered_steps = json.loads(json.dumps(full_ref))
    tampered_steps["games"]["cube"]["levels"][0]["ref_steps"] += 1
    assert (
        verify_v2_ref_steps(subset_suite, tampered_steps, check_extra_games=False) == []
    )
    step_errors = verify_v2_ref_steps(
        subset_suite,
        tampered_steps,
        check_extra_games=False,
        registry=registry,
    )
    assert any("ref_steps" in err and "cube-easy-03" in err for err in step_errors)

    # Tampered ref_method is also caught when registry is provided
    tampered_method = json.loads(json.dumps(full_ref))
    tampered_method["games"]["cube"]["levels"][0]["ref_method"] = "entropy_solver"
    method_errors = verify_v2_ref_steps(
        subset_suite,
        tampered_method,
        check_extra_games=False,
        registry=registry,
    )
    assert any("ref_method" in err and "cube-easy-03" in err for err in method_errors)


def test_load_suite_official_verifies_raw_order_count_ref_steps_and_joint_hash(
    tmp_path: Path,
) -> None:
    import shutil

    from puregamebench.v2.baselines import compute_v2_manifest_hash, load_v2_ref_steps

    base_paths = resolve_paths()
    loaded = load_suite("official", base_paths, verify_hash=True)
    assert loaded.suite_id == "v2.0"
    assert loaded.suite_version == "v2.0"
    raw_manifest_hash = hashlib.sha256(
        (Path(base_paths.official_dir) / "manifest.json").read_bytes()
    ).hexdigest()
    _, ref_bytes = load_v2_ref_steps(base_paths.official_dir)
    assert loaded.manifest_hash == compute_v2_manifest_hash(raw_manifest_hash, ref_bytes)
    assert sum(len(ps) for ps in loaded.puzzles_by_game.values()) == 66
    assert all(len(ps) == 3 for ps in loaded.puzzles_by_game.values())

    # Copy official suite and swap cube L1/L2 while updating file_hash -> must still fail raw order check!
    fake_official = tmp_path / "official"
    shutil.copytree(Path(base_paths.official_dir), fake_official)
    cube_path = fake_official / "cube.json"
    cube_data = json.loads(cube_path.read_text(encoding="utf-8"))
    cube_data["puzzles"][0], cube_data["puzzles"][1] = (
        cube_data["puzzles"][1],
        cube_data["puzzles"][0],
    )
    cube_bytes = (json.dumps(cube_data, indent=2) + "\n").encode("utf-8")
    cube_path.write_bytes(cube_bytes)
    manifest_path = fake_official / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["games"]["cube"]["file_hash"] = hashlib.sha256(cube_bytes).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    from dataclasses import replace

    tampered_paths = replace(base_paths, official_dir=fake_official)
    with pytest.raises(ValueError, match="level_id|order|v2_ref_steps"):
        load_suite("official", tampered_paths, games=["cube"], verify_hash=True)

    # Restore order but drop one puzzle (count=2) while updating file_hash -> must fail!
    cube_data["puzzles"][0], cube_data["puzzles"][1] = (
        cube_data["puzzles"][1],
        cube_data["puzzles"][0],
    )
    cube_data["puzzles"].pop()
    cube_bytes2 = (json.dumps(cube_data, indent=2) + "\n").encode("utf-8")
    cube_path.write_bytes(cube_bytes2)
    manifest["games"]["cube"]["file_hash"] = hashlib.sha256(cube_bytes2).hexdigest()
    manifest["games"]["cube"]["puzzle_count"] = 2
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="count|expected 3|level"):
        load_suite("official", tampered_paths, games=["cube"], verify_hash=True)

    # Restore cube.json and tamper v2_ref_steps.json -> must fail!
    shutil.copy2(Path(base_paths.official_dir) / "cube.json", cube_path)
    shutil.copy2(Path(base_paths.official_dir) / "manifest.json", manifest_path)
    ref_path = fake_official / "v2_ref_steps.json"
    ref_obj = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_obj["games"]["cube"]["levels"][0]["puzzle_hash"] = "0" * 64
    ref_path.write_text(json.dumps(ref_obj, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="puzzle_hash"):
        load_suite("official", tampered_paths, games=["cube"], verify_hash=True)


def test_custom_generate_suite_defaults_to_three_ladder_puzzles(tmp_path: Path) -> None:
    from puregamebench.suites.generator import generate_suite

    reg = GameRegistry().discover_builtins()
    custom_dir = tmp_path / "custom"
    generate_suite(
        registry=reg,
        target_dir=custom_dir,
        suite_type="custom",
        games=["cube"],
        seed=42,
        max_workers=1,
    )
    paths = resolve_paths(custom_dir=custom_dir)
    loaded = load_suite("custom", paths, games=["cube"], verify_hash=True)
    puzzles = loaded.puzzles_by_game["cube"]
    assert len(puzzles) == 3
    assert [p.tier for p in puzzles] == ["easy", "medium", "hard"]
    primaries = [float(p.difficulty_metrics["primary"]) for p in puzzles]
    assert primaries == sorted(primaries)





