"""Suite loader and structural/semantic verifier for official and custom suites."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from importlib.resources.abc import Traversable
import json
import math
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from puregamebench.core.paths import RuntimePaths
from puregamebench.core.protocol import (
    GamePlugin,
    PuzzleSpec,
    StepBudget,
    TerminalReason,
    Tier,
    compute_puzzle_hash,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.v2.protocol import V2_LEVELS_PER_GAME, V2_SUITE_VERSION, V2_TIER_LADDER

SUITE_SCHEMA_VERSION = 1
TIERS: tuple[Tier, ...] = ("easy", "medium", "hard")

_TERMINAL_PRIORITY: dict[TerminalReason, int] = {
    TerminalReason.SOLVED: 0,
    TerminalReason.DEADLOCK: 1,
    TerminalReason.FAILED_FINAL_ATTEMPT: 1,
    TerminalReason.OUT_OF_STEPS: 2,
    TerminalReason.OUT_OF_CHANCES: 3,
    TerminalReason.OUT_OF_CALLS: 4,
}


@dataclass
class LoadedSuite:
    """Loaded suite puzzles plus provenance and file-hash metadata."""

    suite_id: str
    suite_version: str
    manifest_hash: str
    game_file_hashes: dict[str, str]
    puzzles_by_game: dict[str, list[PuzzleSpec]]
    suite_type: Literal["official", "custom"] = "official"
    manifest: dict[str, Any] = field(default_factory=dict)


def _safe_join(base_dir: Path | Traversable, rel_file: str) -> Path | Traversable:
    if not isinstance(rel_file, str) or not rel_file or "\\" in rel_file or "\x00" in rel_file:
        raise ValueError(f"Invalid suite file path: {rel_file!r}")
    posix = PurePosixPath(rel_file)
    if posix.is_absolute() or ".." in posix.parts or not posix.parts:
        raise ValueError(f"Unsafe suite file path: {rel_file!r}")
    return base_dir.joinpath(*posix.parts)


def _parse_puzzle(raw: Any, expected_game_id: str) -> PuzzleSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"[{expected_game_id}] Puzzle entry must be a JSON object.")

    puzzle_id = raw.get("id")
    if not isinstance(puzzle_id, str) or not puzzle_id:
        raise ValueError(f"[{expected_game_id}] Puzzle missing non-empty string 'id'.")

    game_id = raw.get("game_id", expected_game_id)
    if game_id != expected_game_id:
        raise ValueError(
            f"[{expected_game_id}:{puzzle_id}] Mismatched puzzle game_id {game_id!r}."
        )

    tier = raw.get("tier")
    if tier not in TIERS:
        raise ValueError(f"[{expected_game_id}:{puzzle_id}] Invalid tier {tier!r}.")

    seed = raw.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"[{expected_game_id}:{puzzle_id}] Invalid integer seed {seed!r}.")

    payload = raw.get("payload")
    if not isinstance(payload, dict):
        raise ValueError(f"[{expected_game_id}:{puzzle_id}] Puzzle 'payload' must be a dict.")

    witness = raw.get("witness")
    if not isinstance(witness, dict):
        raise ValueError(f"[{expected_game_id}:{puzzle_id}] Puzzle 'witness' must be a dict.")

    puzzle_hash = raw.get("puzzle_hash")
    if not isinstance(puzzle_hash, str) or not puzzle_hash:
        raise ValueError(
            f"[{expected_game_id}:{puzzle_id}] Puzzle missing non-empty 'puzzle_hash'."
        )

    difficulty_metrics = raw.get("difficulty_metrics")
    if not isinstance(difficulty_metrics, dict):
        raise ValueError(
            f"[{expected_game_id}:{puzzle_id}] Puzzle 'difficulty_metrics' must be a dict."
        )

    legacy_id = raw.get("legacy_id")
    if legacy_id is not None and not isinstance(legacy_id, str):
        raise ValueError(
            f"[{expected_game_id}:{puzzle_id}] Optional 'legacy_id' must be a string or null."
        )

    return PuzzleSpec(
        id=puzzle_id,
        game_id=expected_game_id,
        tier=tier,
        seed=seed,
        payload=payload,
        witness=witness,
        puzzle_hash=puzzle_hash,
        difficulty_metrics=difficulty_metrics,
        legacy_id=legacy_id,
    )


def load_suite(
    suite_type: Literal["official", "custom"],
    paths: RuntimePaths,
    games: list[str] | None = None,
    verify_hash: bool = True,
) -> LoadedSuite:
    """Load an official or custom suite, optionally filtering games and verifying SHA-256."""
    if suite_type == "official":
        base_dir: Path | Traversable = paths.official_dir
    elif suite_type == "custom":
        base_dir = paths.custom_dir
    else:
        raise ValueError(f"Unsupported suite_type: {suite_type!r}")

    manifest_node = base_dir.joinpath("manifest.json")
    if not manifest_node.is_file():
        if suite_type == "custom":
            raise FileNotFoundError(
                f"Custom suite not found at {manifest_node}. "
                "Run `pgb generate` first to create a custom suite."
            )
        raise FileNotFoundError(f"Official suite manifest not found at {manifest_node}.")

    manifest_bytes = manifest_node.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid manifest.json in {suite_type} suite: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid manifest.json in {suite_type} suite: root must be object.")

    manifest_suite_type = manifest.get("suite_type")
    if manifest_suite_type is not None and manifest_suite_type != suite_type:
        raise ValueError(
            f"Suite manifest type mismatch: expected {suite_type!r}, got {manifest_suite_type!r}."
        )

    manifest_games = manifest.get("games")
    if not isinstance(manifest_games, dict):
        raise ValueError(f"Invalid manifest.json in {suite_type} suite: missing 'games' mapping.")

    if games is None:
        selected_games = list(manifest_games.keys())
    else:
        selected_games = []
        seen: set[str] = set()
        for gid in games:
            if gid not in manifest_games:
                raise ValueError(f"Game {gid!r} not found in {suite_type} suite manifest.")
            if gid not in seen:
                seen.add(gid)
                selected_games.append(gid)

    game_file_hashes: dict[str, str] = {}
    puzzles_by_game: dict[str, list[PuzzleSpec]] = {}

    for gid in selected_games:
        entry = manifest_games[gid]
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid manifest entry for game {gid!r}.")
        rel_file = entry.get("file") or f"{gid}.json"
        expected_hash = entry.get("file_hash", "")
        game_node = _safe_join(base_dir, rel_file)
        if not game_node.is_file():
            raise FileNotFoundError(
                f"Suite file {rel_file!r} for game {gid!r} does not exist."
            )

        raw_bytes = game_node.read_bytes()
        actual_hash = hashlib.sha256(raw_bytes).hexdigest()
        if verify_hash:
            if not isinstance(expected_hash, str) or not expected_hash:
                raise ValueError(
                    f"Missing SHA-256 file_hash in manifest for {suite_type}/{rel_file}."
                )
            if actual_hash != expected_hash:
                raise ValueError(
                    f"SHA-256 mismatch for {suite_type}/{rel_file}: "
                    f"expected {expected_hash}, got {actual_hash}."
                )

        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON in {suite_type}/{rel_file}: {exc}") from exc

        if not isinstance(payload, dict) or payload.get("game_id") != gid:
            raise ValueError(
                f"Invalid suite envelope in {suite_type}/{rel_file}: mismatched game_id."
            )
        raw_puzzles = payload.get("puzzles")
        if not isinstance(raw_puzzles, list):
            raise ValueError(
                f"Invalid suite envelope in {suite_type}/{rel_file}: 'puzzles' must be a list."
            )

        puzzles_by_game[gid] = [_parse_puzzle(item, gid) for item in raw_puzzles]
        game_file_hashes[gid] = actual_hash

    loaded = LoadedSuite(
        suite_id=str(manifest.get("suite_id") or ""),
        suite_version=str(manifest.get("suite_version") or ""),
        manifest_hash=manifest_hash,
        game_file_hashes=game_file_hashes,
        puzzles_by_game=puzzles_by_game,
        suite_type=suite_type,
        manifest=manifest,
    )

    if suite_type == "official":
        if loaded.suite_id != V2_SUITE_VERSION or loaded.suite_version != V2_SUITE_VERSION:
            raise ValueError(
                f"Official v2 suite manifest must have suite_id={V2_SUITE_VERSION!r} and "
                f"suite_version={V2_SUITE_VERSION!r}; got suite_id={loaded.suite_id!r}, "
                f"suite_version={loaded.suite_version!r}."
            )
        for gid in selected_games:
            entry = manifest_games[gid]
            declared_count = entry.get("puzzle_count")
            if declared_count is not None and declared_count != V2_LEVELS_PER_GAME:
                raise ValueError(
                    f"[{gid}] Official manifest puzzle_count must be {V2_LEVELS_PER_GAME}, "
                    f"got {declared_count!r}."
                )
            puzzles = puzzles_by_game[gid]
            if len(puzzles) != V2_LEVELS_PER_GAME:
                raise ValueError(
                    f"[{gid}] Official suite file expected {V2_LEVELS_PER_GAME} puzzles, "
                    f"got {len(puzzles)}."
                )

        from puregamebench.v2.baselines import (
            compute_v2_manifest_hash,
            load_v2_ref_steps,
            verify_v2_ref_steps,
        )

        ref_data, ref_bytes = load_v2_ref_steps(base_dir)
        ref_errors = verify_v2_ref_steps(
            loaded,
            ref_data,
            check_extra_games=(games is None),
        )
        if ref_errors:
            raise ValueError(
                "Official suite v2_ref_steps.json verification failed: "
                + "; ".join(ref_errors)
            )
        loaded.manifest_hash = compute_v2_manifest_hash(manifest_hash, ref_bytes)

    return loaded


def _terminal_priority(reason: TerminalReason) -> int:
    return _TERMINAL_PRIORITY.get(reason, 2)


def verify_witness_budget(plugin: GamePlugin, puzzle: PuzzleSpec) -> list[str]:
    """Execute ``puzzle.witness['tool_calls']`` under real ``LevelLimits``."""
    if not isinstance(puzzle.witness, dict):
        return [f"[{puzzle.game_id}:{puzzle.id}] witness must be a dict."]
    if "tool_calls" not in puzzle.witness or puzzle.witness["tool_calls"] is None:
        return [
            f"[{puzzle.game_id}:{puzzle.id}] witness missing required 'tool_calls' list."
        ]

    tool_calls = puzzle.witness["tool_calls"]
    if not isinstance(tool_calls, list):
        return [f"[{puzzle.game_id}:{puzzle.id}] witness['tool_calls'] must be a list."]

    limits = plugin.meta.default_limits.get(puzzle.tier)
    if limits is None:
        return [
            f"[{puzzle.game_id}:{puzzle.id}] plugin.meta.default_limits missing tier {puzzle.tier!r}."
        ]

    try:
        instance = plugin.create_instance(puzzle)
    except Exception as exc:
        return [f"[{puzzle.game_id}:{puzzle.id}] create_instance failed during witness check: {exc}"]

    chances_used = 1
    steps_in_chance = 0
    tool_calls_used = 0
    terminal: TerminalReason | None = None

    for idx, raw_call in enumerate(tool_calls):
        if terminal is not None:
            break
        if not isinstance(raw_call, dict):
            return [
                f"[{puzzle.game_id}:{puzzle.id}] witness tool_calls[{idx}] must be a dict."
            ]
        name = raw_call.get("name")
        if not isinstance(name, str) or not name:
            return [
                f"[{puzzle.game_id}:{puzzle.id}] witness tool_calls[{idx}] missing tool 'name'."
            ]
        args = raw_call.get("arguments") if "arguments" in raw_call else raw_call.get("input")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return [
                f"[{puzzle.game_id}:{puzzle.id}] witness tool_calls[{idx}] arguments must be a dict."
            ]

        if tool_calls_used >= limits.max_tool_calls:
            terminal = TerminalReason.OUT_OF_CALLS
            break
        if chances_used > limits.max_chances:
            terminal = TerminalReason.OUT_OF_CHANCES
            break
        if limits.max_steps <= 0:
            terminal = TerminalReason.OUT_OF_STEPS
            break

        tool_calls_used += 1
        budget = StepBudget(
            remaining_steps=max(0, limits.max_steps - steps_in_chance),
            remaining_calls=max(0, limits.max_tool_calls - tool_calls_used),
            max_batch_size=limits.max_batch_size,
        )
        try:
            outcome = instance.apply_tool_call(name, args, budget)
        except Exception as exc:
            return [
                f"[{puzzle.game_id}:{puzzle.id}] witness apply_tool_call[{idx}] raised: {exc}"
            ]

        delta = max(0, int(outcome.steps_delta))
        if delta > budget.remaining_steps:
            return [
                f"[{puzzle.game_id}:{puzzle.id}] witness tool_calls[{idx}] exceeded "
                f"StepBudget.remaining_steps ({delta} > {budget.remaining_steps})."
            ]
        steps_in_chance += delta
        candidates: list[TerminalReason] = []
        if outcome.terminal is not None:
            candidates.append(TerminalReason(outcome.terminal))
        if outcome.chance_reset:
            steps_in_chance = 0
            chances_used += 1
            if chances_used > limits.max_chances:
                candidates.append(TerminalReason.OUT_OF_CHANCES)
        elif steps_in_chance >= limits.max_steps:
            candidates.append(TerminalReason.OUT_OF_STEPS)
        if tool_calls_used >= limits.max_tool_calls:
            candidates.append(TerminalReason.OUT_OF_CALLS)
        if candidates:
            terminal = min(candidates, key=_terminal_priority)

    if terminal != TerminalReason.SOLVED:
        term_str = terminal.value if terminal is not None else "unfinished"
        return [
            f"[{puzzle.game_id}:{puzzle.id}] Witness tool_calls did not solve within LevelLimits "
            f"(terminal={term_str}, steps_in_chance={steps_in_chance}/{limits.max_steps}, "
            f"tool_calls={tool_calls_used}/{limits.max_tool_calls}, "
            f"chances={chances_used}/{limits.max_chances})."
        ]
    return []


def verify_puzzle_entry(
    plugin: GamePlugin, puzzle: PuzzleSpec
) -> tuple[list[str], float | None]:
    """Validate hash, plugin verification, witness budget replay, and primary metric."""
    errors: list[str] = []
    game_id = plugin.meta.id

    if puzzle.game_id != game_id:
        errors.append(
            f"[{game_id}:{puzzle.id}] Puzzle game_id={puzzle.game_id!r} != plugin {game_id!r}."
        )
    if puzzle.tier not in TIERS:
        errors.append(f"[{game_id}:{puzzle.id}] Invalid tier {puzzle.tier!r}.")

    expected_hash = compute_puzzle_hash(game_id, puzzle.payload, plugin.meta.rules_version)
    if puzzle.puzzle_hash != expected_hash:
        errors.append(
            f"[{game_id}:{puzzle.id}] puzzle_hash mismatch "
            f"(expected {expected_hash}, got {puzzle.puzzle_hash})."
        )

    try:
        vres = plugin.verify_puzzle(puzzle)
    except Exception as exc:
        errors.append(f"[{game_id}:{puzzle.id}] verify_puzzle raised: {exc}")
    else:
        if not vres.ok:
            detail = "; ".join(vres.errors) if vres.errors else "unknown verification error"
            errors.append(f"[{game_id}:{puzzle.id}] verify_puzzle failed: {detail}")

    errors.extend(verify_witness_budget(plugin, puzzle))

    primary_val: float | None = None
    metrics = puzzle.difficulty_metrics
    raw_primary = metrics.get("primary") if isinstance(metrics, dict) else None
    if (
        isinstance(raw_primary, (int, float))
        and not isinstance(raw_primary, bool)
        and math.isfinite(float(raw_primary))
    ):
        primary_val = float(raw_primary)
    else:
        errors.append(
            f"[{game_id}:{puzzle.id}] difficulty_metrics['primary'] must be a finite int/float "
            f"(got {raw_primary!r})."
        )

    return errors, primary_val


def check_monotonic_tiers(
    game_id: str, primaries_by_tier: dict[Tier, list[float]]
) -> list[str]:
    """Verify strict ``easy < medium < hard`` ordering on ``difficulty_metrics['primary']``."""
    errors: list[str] = []
    easy = primaries_by_tier["easy"]
    medium = primaries_by_tier["medium"]
    hard = primaries_by_tier["hard"]

    if easy and medium and max(easy) >= min(medium):
        errors.append(
            f"[{game_id}] Non-monotonic tier difficulty: "
            f"max(easy.primary)={max(easy):g} >= min(medium.primary)={min(medium):g}."
        )
    if medium and hard and max(medium) >= min(hard):
        errors.append(
            f"[{game_id}] Non-monotonic tier difficulty: "
            f"max(medium.primary)={max(medium):g} >= min(hard.primary)={min(hard):g}."
        )
    if easy and hard and max(easy) >= min(hard):
        errors.append(
            f"[{game_id}] Non-monotonic tier difficulty: "
            f"max(easy.primary)={max(easy):g} >= min(hard.primary)={min(hard):g}."
        )
    return errors


def verify_suite(
    registry: GameRegistry,
    loaded: LoadedSuite,
    require_official_counts: bool = True,
    *,
    expected_per_game: int = V2_LEVELS_PER_GAME,
) -> list[str]:
    """Validate a loaded suite against registered plugins, returning error messages."""
    errors: list[str] = []
    if not loaded.puzzles_by_game:
        return ["Loaded suite contains no games."]

    for game_id, puzzles in loaded.puzzles_by_game.items():
        try:
            plugin = registry.get(game_id)
        except KeyError:
            errors.append(f"[{game_id}] Game plugin is not registered.")
            continue

        if not puzzles:
            errors.append(f"[{game_id}] Game has 0 puzzles.")
            continue

        counts: dict[Tier, int] = {tier: 0 for tier in TIERS}
        primaries: dict[Tier, list[float]] = {tier: [] for tier in TIERS}
        ordered_keys: list[tuple[float, str]] = []
        seen_ids: set[str] = set()

        for puzzle in puzzles:
            if puzzle.id in seen_ids:
                errors.append(f"[{game_id}:{puzzle.id}] Duplicate puzzle id.")
            seen_ids.add(puzzle.id)

            if puzzle.tier in counts:
                counts[puzzle.tier] += 1

            p_errors, primary_val = verify_puzzle_entry(plugin, puzzle)
            errors.extend(p_errors)
            if primary_val is not None and puzzle.tier in primaries:
                primaries[puzzle.tier].append(primary_val)
                ordered_keys.append((primary_val, puzzle.id))

        if require_official_counts:
            if len(puzzles) != expected_per_game:
                errors.append(
                    f"[{game_id}] Expected {expected_per_game} puzzles, got {len(puzzles)}."
                )
            expected_tiers = tuple(V2_TIER_LADDER[:expected_per_game])
            actual_tiers = tuple(p.tier for p in puzzles)
            if actual_tiers != expected_tiers:
                errors.append(
                    f"[{game_id}] Official v2 suite requires tier ladder {list(expected_tiers)}, "
                    f"got {list(actual_tiers)}."
                )
            errors.extend(check_monotonic_tiers(game_id, primaries))
            if ordered_keys != sorted(ordered_keys):
                errors.append(
                    f"[{game_id}] Official v2 puzzles must be ordered ascending by (primary, id)."
                )
        else:
            errors.extend(check_monotonic_tiers(game_id, primaries))

    return errors
