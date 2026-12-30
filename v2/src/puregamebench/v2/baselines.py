"""V2 66-level Hard baselines, deterministic hidden-state solvers, and ref_steps verification."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
from importlib.resources.abc import Traversable
import itertools
import json
import math
from pathlib import Path
import random
from typing import Any

from puregamebench.core.protocol import (
    OPT_IN_ONLY_GAMES,
    GamePlugin,
    PuzzleSpec,
    StepBudget,
    TerminalReason,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.games.blackbox.engine import (
    all_port_signature,
    all_ports,
    parse_port,
    trace_ray,
    validate_atoms,
)
from puregamebench.games.guess.engine import score_guess, validate_code
from puregamebench.games.minesweeper.engine import validate_mines_and_start
from puregamebench.games.minesweeper.generator import solve_minesweeper_logic
from puregamebench.suites.loader import LoadedSuite
from puregamebench.v2.protocol import (
    V2_LEVELS_PER_GAME,
    V2_SUITE_VERSION,
    V2_TIER_LADDER,
    select_v2_levels,
)

V2_REF_STEPS_FILENAME: str = "v2_ref_steps.json"
V2_REF_STEPS_SCHEMA_VERSION: int = 1
VALID_REF_METHODS: frozenset[str] = frozenset(
    {
        "witness_steps",
        "entropy_solver",
        "exact_equiv_ray_solver",
        "logic_reveal_solver",
    }
)


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def compute_v2_manifest_hash(
    official_manifest_hash: str,
    v2_ref_steps_bytes: bytes,
) -> str:
    """Compute the external joint SHA-256 digest binding v1 manifest and v2_ref_steps.json."""
    digest = hashlib.sha256()
    digest.update(f"{official_manifest_hash}:".encode("utf-8"))
    digest.update(v2_ref_steps_bytes)
    return digest.hexdigest()


def load_v2_ref_steps(
    official_dir: Path | Traversable,
) -> tuple[dict[str, Any], bytes]:
    """Load ``v2_ref_steps.json`` and return ``(parsed_data, raw_bytes)``."""
    node = official_dir.joinpath(V2_REF_STEPS_FILENAME)
    if not node.is_file():
        raise FileNotFoundError(
            f"Missing {V2_REF_STEPS_FILENAME} in {official_dir}."
        )
    raw_bytes = node.read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{V2_REF_STEPS_FILENAME} root must be a JSON object.")
    return data, raw_bytes


def lookup_ref_steps(
    ref_data: dict[str, Any],
    game_id: str,
    level_id: str,
) -> int:
    """Return frozen positive integer ``ref_steps`` for ``(game_id, level_id)``."""
    games = ref_data.get("games")
    if not isinstance(games, dict) or game_id not in games:
        raise KeyError(f"Game {game_id!r} not found in {V2_REF_STEPS_FILENAME}.")
    levels = games[game_id].get("levels")
    if not isinstance(levels, list):
        raise KeyError(f"Invalid levels entry for {game_id!r} in {V2_REF_STEPS_FILENAME}.")
    for entry in levels:
        if isinstance(entry, dict) and entry.get("level_id") == level_id:
            ref_steps = entry.get("ref_steps")
            if not _is_positive_int(ref_steps):
                raise ValueError(
                    f"[{game_id}:{level_id}] ref_steps must be a positive int, got {ref_steps!r}."
                )
            return ref_steps
    raise KeyError(f"Level {level_id!r} for game {game_id!r} not found in {V2_REF_STEPS_FILENAME}.")


def verify_v2_ref_steps(
    loaded_suite: LoadedSuite,
    ref_data: dict[str, Any],
    *,
    check_extra_games: bool = True,
    registry: GameRegistry | None = None,
) -> list[str]:
    """Validate ``v2_ref_steps.json`` against a loaded official suite."""
    errors: list[str] = []
    if not isinstance(ref_data, dict):
        return [f"{V2_REF_STEPS_FILENAME} root must be a JSON object."]
    if "checksum" in ref_data:
        errors.append(
            f"{V2_REF_STEPS_FILENAME} must not contain self-referential 'checksum' field."
        )
    if ref_data.get("schema_version") != V2_REF_STEPS_SCHEMA_VERSION:
        errors.append(
            f"{V2_REF_STEPS_FILENAME} schema_version must be {V2_REF_STEPS_SCHEMA_VERSION}, "
            f"got {ref_data.get('schema_version')!r}."
        )
    if ref_data.get("v2_suite_version") != V2_SUITE_VERSION:
        errors.append(
            f"{V2_REF_STEPS_FILENAME} v2_suite_version must be {V2_SUITE_VERSION!r}, "
            f"got {ref_data.get('v2_suite_version')!r}."
        )

    games = ref_data.get("games")
    if not isinstance(games, dict):
        errors.append(f"{V2_REF_STEPS_FILENAME} missing 'games' mapping.")
        return errors

    for game_id, puzzles in sorted(loaded_suite.puzzles_by_game.items()):
        # Preserve raw file order so misordered puzzle files fail verification.
        expected_pool = "opt-in" if game_id in OPT_IN_ONLY_GAMES else "core"
        game_entry = games.get(game_id)
        if not isinstance(game_entry, dict):
            errors.append(f"[{game_id}] Missing game entry in {V2_REF_STEPS_FILENAME}.")
            continue
        if game_entry.get("pool") != expected_pool:
            errors.append(
                f"[{game_id}] Expected pool {expected_pool!r}, got {game_entry.get('pool')!r}."
            )

        levels = game_entry.get("levels")
        if not isinstance(levels, list):
            errors.append(f"[{game_id}] 'levels' must be a list.")
            continue
        if len(puzzles) != V2_LEVELS_PER_GAME:
            errors.append(
                f"[{game_id}] Expected {V2_LEVELS_PER_GAME} puzzles in official suite file, "
                f"got {len(puzzles)}."
            )
            continue
        if len(levels) != len(puzzles):
            errors.append(
                f"[{game_id}] Expected {len(puzzles)} levels (count mismatch), got {len(levels)}."
            )
            continue

        plugin: GamePlugin | None = None
        if registry is not None:
            try:
                plugin = registry.get(game_id)
            except KeyError:
                errors.append(f"[{game_id}] Game plugin is not registered.")

        for expected_idx, (puzzle, entry) in enumerate(zip(puzzles, levels), start=1):
            expected_tier = V2_TIER_LADDER[expected_idx - 1]
            if puzzle.tier != expected_tier:
                errors.append(
                    f"[{game_id}:{puzzle.id}] Expected tier {expected_tier!r} at L{expected_idx} "
                    f"in official v2 suite, got {puzzle.tier!r}."
                )
            if not isinstance(entry, dict):
                errors.append(f"[{game_id}:L{expected_idx}] Level entry must be an object.")
                continue
            if entry.get("index") != expected_idx:
                errors.append(
                    f"[{game_id}:{puzzle.id}] Expected index={expected_idx}, got {entry.get('index')!r}."
                )
            if entry.get("level_id") != puzzle.id:
                errors.append(
                    f"[{game_id}:L{expected_idx}] Expected level_id={puzzle.id!r}, "
                    f"got {entry.get('level_id')!r}."
                )
            if entry.get("puzzle_hash") != puzzle.puzzle_hash:
                errors.append(
                    f"[{game_id}:{puzzle.id}] puzzle_hash mismatch "
                    f"(expected {puzzle.puzzle_hash}, got {entry.get('puzzle_hash')!r})."
                )
            expected_primary = float(puzzle.difficulty_metrics["primary"])
            raw_primary = entry.get("primary")
            if (
                not isinstance(raw_primary, (int, float))
                or isinstance(raw_primary, bool)
                or not math.isfinite(float(raw_primary))
                or float(raw_primary) != expected_primary
            ):
                errors.append(
                    f"[{game_id}:{puzzle.id}] primary mismatch "
                    f"(expected {expected_primary}, got {raw_primary!r})."
                )
            ref_steps = entry.get("ref_steps")
            if not _is_positive_int(ref_steps):
                errors.append(
                    f"[{game_id}:{puzzle.id}] ref_steps must be a positive int, got {ref_steps!r}."
                )
            method = entry.get("ref_method")
            if method not in VALID_REF_METHODS:
                errors.append(
                    f"[{game_id}:{puzzle.id}] Invalid ref_method {method!r}."
                )
            if (
                plugin is not None
                and _is_positive_int(ref_steps)
                and method in VALID_REF_METHODS
            ):
                expected_steps, expected_method = compute_ref_steps(plugin, puzzle)
                if ref_steps != expected_steps:
                    errors.append(
                        f"[{game_id}:{puzzle.id}] ref_steps mismatch "
                        f"(expected {expected_steps}, got {ref_steps!r})."
                    )
                if method != expected_method:
                    errors.append(
                        f"[{game_id}:{puzzle.id}] ref_method mismatch "
                        f"(expected {expected_method!r}, got {method!r})."
                    )

    if check_extra_games:
        extra_games = sorted(set(games) - set(loaded_suite.puzzles_by_game))
        for game_id in extra_games:
            errors.append(f"[{game_id}] Unexpected extra game in {V2_REF_STEPS_FILENAME}.")

    return errors


def _canonical_guess_first(
    length: int,
    colors: Sequence[str],
    allow_duplicates: bool,
) -> list[str]:
    if not allow_duplicates:
        return list(colors[:length])
    if len(colors) >= 2:
        seed = [colors[0], colors[0], colors[1], colors[1], *colors[2:]]
    else:
        seed = list(colors)
    return [seed[i % len(seed)] for i in range(length)]


def _code_counts(code: tuple[int, ...], num_colors: int) -> tuple[int, ...]:
    counts = [0] * num_colors
    for color_idx in code:
        counts[color_idx] += 1
    return tuple(counts)


def _score_idx_codes(
    guess: tuple[int, ...],
    g_counts: tuple[int, ...],
    target: tuple[int, ...],
    t_counts: tuple[int, ...],
) -> tuple[int, int]:
    black = 0
    for g_val, t_val in zip(guess, target):
        if g_val == t_val:
            black += 1
    common = 0
    for g_cnt, t_cnt in zip(g_counts, t_counts):
        common += g_cnt if g_cnt < t_cnt else t_cnt
    return black, common - black


def solve_guess_entropy(
    length: int,
    colors: Sequence[str],
    allow_duplicates: bool,
    secret_code: Sequence[str],
    *,
    max_eval_candidates: int = 2000,
) -> list[list[str]]:
    """Solve Guess deterministically by maximizing bucket Shannon entropy without peeking."""
    if max_eval_candidates <= 0:
        raise ValueError(f"max_eval_candidates must be positive, got {max_eval_candidates!r}.")
    palette = list(colors)
    validated_secret = validate_code(
        secret_code,
        length=length,
        colors=palette,
        allow_duplicates=allow_duplicates,
    )

    def feedback_oracle(guess_code: Sequence[str]) -> tuple[int, int]:
        return score_guess(validated_secret, guess_code)

    sorted_colors = tuple(sorted(palette))
    color_to_idx = {c: i for i, c in enumerate(sorted_colors)}
    num_colors = len(sorted_colors)
    bucket_stride = length + 1
    num_buckets = (length + 1) * bucket_stride

    if allow_duplicates:
        raw_iter = itertools.product(range(num_colors), repeat=length)
    else:
        raw_iter = itertools.permutations(range(num_colors), length)

    # First guess uses canonical palette pattern before touching candidates.
    first_guess = _canonical_guess_first(length, palette, allow_duplicates)
    first_idx = tuple(color_to_idx[c] for c in first_guess)
    first_counts = _code_counts(first_idx, num_colors)
    first_fb = feedback_oracle(first_guess)
    guesses = [first_guess]
    if first_fb[0] == length:
        return guesses

    # Filter full lexicographically ordered candidate space immediately by round-1 feedback.
    candidates: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for code_idx in raw_iter:
        cnts = _code_counts(code_idx, num_colors)
        if _score_idx_codes(first_idx, first_counts, code_idx, cnts) == first_fb:
            candidates.append((code_idx, cnts))

    while candidates:
        if len(candidates) == 1:
            chosen_idx = candidates[0][0]
        else:
            if len(candidates) > max_eval_candidates:
                step = max(1, len(candidates) // max_eval_candidates)
                eval_pool = candidates[::step][:max_eval_candidates]
            else:
                eval_pool = candidates

            # Maximizing H = log2(N) - (1/N) * sum(c*log2(c)) minimizes sum(c*log2(c)).
            n_targets = len(eval_pool)
            xlog2x = [0.0] + [c * math.log2(c) for c in range(1, n_targets + 1)]
            best_score = float("inf")
            chosen_idx = eval_pool[0][0]

            for g_idx, g_cnts in eval_pool:
                buckets = [0] * num_buckets
                for t_idx, t_cnts in eval_pool:
                    black = 0
                    for gv, tv in zip(g_idx, t_idx):
                        if gv == tv:
                            black += 1
                    common = 0
                    for gc, tc in zip(g_cnts, t_cnts):
                        common += gc if gc < tc else tc
                    buckets[black * bucket_stride + (common - black)] += 1
                penalty = 0.0
                for count in buckets:
                    if count:
                        penalty += xlog2x[count]
                if penalty < best_score - 1e-12:
                    best_score = penalty
                    chosen_idx = g_idx

        chosen_code = [sorted_colors[i] for i in chosen_idx]
        fb = feedback_oracle(chosen_code)
        guesses.append(chosen_code)
        if fb[0] == length:
            return guesses

        chosen_cnts = _code_counts(chosen_idx, num_colors)
        candidates = [
            (code_idx, cnts)
            for code_idx, cnts in candidates
            if _score_idx_codes(chosen_idx, chosen_cnts, code_idx, cnts) == fb
        ]

    raise RuntimeError("No consistent Guess candidate remained.")


_BB_UNKNOWN = -1
_BB_EMPTY = 0
_BB_ATOM = 1
_PortInfo = tuple[str, int, int, int, int]


def _bb_exit_port(r: int, c: int, dr: int, dc: int) -> str:
    if dr == -1:
        return f"T{c}"
    if dr == 1:
        return f"B{c}"
    if dc == -1:
        return f"L{r}"
    return f"R{r}"


@dataclass(frozen=True, slots=True)
class _BBTraceStep:
    decide_idx: int | None = None
    result: str | None = None


def _bb_trace_partial(
    rows: int,
    cols: int,
    state: list[int],
    port_info: _PortInfo,
) -> _BBTraceStep:
    """Trace a Black Box ray on a partial assignment, stopping at the first undecided cell."""
    canon, r, c, dr, dc = port_info
    nr, nc = r + dr, c + dc
    entry_idx = nr * cols + nc
    entry_val = state[entry_idx]
    if entry_val == _BB_UNKNOWN:
        return _BBTraceStep(decide_idx=entry_idx)
    if entry_val == _BB_ATOM:
        return _BBTraceStep(result="HIT")

    lr, lc = -dc, dr
    rr, rc = dc, -dr
    first_unknown = -1
    for diag_r, diag_c in ((nr + lr, nc + lc), (nr + rr, nc + rc)):
        if 0 <= diag_r < rows and 0 <= diag_c < cols:
            diag_idx = diag_r * cols + diag_c
            diag_val = state[diag_idx]
            if diag_val == _BB_ATOM:
                return _BBTraceStep(result="REFLECT")
            if diag_val == _BB_UNKNOWN and first_unknown == -1:
                first_unknown = diag_idx
    if first_unknown != -1:
        return _BBTraceStep(decide_idx=first_unknown)

    r, c = nr, nc
    visited: set[tuple[int, int, int, int]] = set()
    while True:
        step_key = (r, c, dr, dc)
        if step_key in visited:
            return _BBTraceStep(result="REFLECT")
        visited.add(step_key)

        nr, nc = r + dr, c + dc
        if not (0 <= nr < rows and 0 <= nc < cols):
            out_port = _bb_exit_port(r, c, dr, dc)
            return _BBTraceStep(result="REFLECT" if out_port == canon else f"EXIT:{out_port}")

        ahead_idx = nr * cols + nc
        ahead_val = state[ahead_idx]
        if ahead_val == _BB_UNKNOWN:
            return _BBTraceStep(decide_idx=ahead_idx)
        if ahead_val == _BB_ATOM:
            return _BBTraceStep(result="HIT")

        lr, lc = -dc, dr
        rr, rc = dc, -dr
        ldr, ldc = nr + lr, nc + lc
        if 0 <= ldr < rows and 0 <= ldc < cols:
            l_idx = ldr * cols + ldc
            l_val = state[l_idx]
            if l_val == _BB_UNKNOWN:
                return _BBTraceStep(decide_idx=l_idx)
            hit_left = l_val == _BB_ATOM
        else:
            hit_left = False

        rdr, rdc = nr + rr, nc + rc
        if 0 <= rdr < rows and 0 <= rdc < cols:
            r_idx = rdr * cols + rdc
            r_val = state[r_idx]
            if r_val == _BB_UNKNOWN:
                return _BBTraceStep(decide_idx=r_idx)
            hit_right = r_val == _BB_ATOM
        else:
            hit_right = False

        if hit_left and hit_right:
            dr, dc = -dr, -dc
        elif hit_left:
            dr, dc = rr, rc
        elif hit_right:
            dr, dc = lr, lc
        else:
            r, c = nr, nc


def _bb_extract_solution(
    cols: int,
    state: list[int],
    rem_atoms: int,
    rng: random.Random | None,
) -> tuple[tuple[int, int], ...]:
    atoms = [i for i, v in enumerate(state) if v == _BB_ATOM]
    if rem_atoms > 0:
        unknowns = [i for i, v in enumerate(state) if v == _BB_UNKNOWN]
        if rng is not None:
            chosen = rng.sample(unknowns, rem_atoms)
        else:
            chosen = unknowns[:rem_atoms]
        atoms.extend(chosen)
    atoms.sort()
    return tuple(divmod(idx, cols) for idx in atoms)


def _bb_search_consistent(
    rows: int,
    cols: int,
    atom_count: int,
    constraints: list[tuple[_PortInfo, str]],
    unfired_ports: list[_PortInfo],
    *,
    exclude_sig: dict[str, str] | None = None,
    rng: random.Random | None = None,
) -> tuple[tuple[int, int], ...] | None:
    """Exact backtracking search with lazy ray tracing and unit propagation."""
    n_cells = rows * cols
    state = [_BB_UNKNOWN] * n_cells
    undo: list[int] = []

    def restore(mark: int) -> None:
        while len(undo) > mark:
            state[undo.pop()] = _BB_UNKNOWN

    def assign(idx: int, val: int) -> None:
        state[idx] = val
        undo.append(idx)

    def search(rem_atoms: int, rem_unknowns: int) -> tuple[tuple[int, int], ...] | None:
        mark = len(undo)
        changed = True
        first_decide = -1

        while changed:
            changed = False
            if rem_atoms < 0 or rem_atoms > rem_unknowns:
                restore(mark)
                return None
            if rem_atoms == 0 and rem_unknowns > 0:
                for idx in range(n_cells):
                    if state[idx] == _BB_UNKNOWN:
                        assign(idx, _BB_EMPTY)
                rem_unknowns = 0
            elif rem_atoms == rem_unknowns and rem_unknowns > 0:
                for idx in range(n_cells):
                    if state[idx] == _BB_UNKNOWN:
                        assign(idx, _BB_ATOM)
                rem_atoms = 0
                rem_unknowns = 0

            first_decide = -1
            for port_info, expected in constraints:
                step = _bb_trace_partial(rows, cols, state, port_info)
                if step.result is not None:
                    if step.result != expected:
                        restore(mark)
                        return None
                    continue

                assert step.decide_idx is not None
                u = step.decide_idx
                state[u] = _BB_ATOM
                s_a = _bb_trace_partial(rows, cols, state, port_info)
                can_atom = rem_atoms > 0 and not (s_a.result is not None and s_a.result != expected)
                state[u] = _BB_EMPTY
                s_e = _bb_trace_partial(rows, cols, state, port_info)
                can_empty = rem_atoms <= rem_unknowns - 1 and not (
                    s_e.result is not None and s_e.result != expected
                )
                state[u] = _BB_UNKNOWN

                if not can_atom and not can_empty:
                    restore(mark)
                    return None
                if can_atom and not can_empty:
                    assign(u, _BB_ATOM)
                    rem_atoms -= 1
                    rem_unknowns -= 1
                    changed = True
                    break
                if can_empty and not can_atom:
                    assign(u, _BB_EMPTY)
                    rem_unknowns -= 1
                    changed = True
                    break
                if first_decide == -1:
                    first_decide = u

        if first_decide == -1:
            if exclude_sig is None:
                found = _bb_extract_solution(cols, state, rem_atoms, rng)
                restore(mark)
                return found

            unfired_decide = -1
            for port_info in unfired_ports:
                step = _bb_trace_partial(rows, cols, state, port_info)
                if step.result is not None:
                    if step.result != exclude_sig[port_info[0]]:
                        found = _bb_extract_solution(cols, state, rem_atoms, rng)
                        restore(mark)
                        return found
                elif unfired_decide == -1:
                    assert step.decide_idx is not None
                    unfired_decide = step.decide_idx

            if unfired_decide == -1:
                restore(mark)
                return None
            first_decide = unfired_decide

        order = (
            (_BB_ATOM, _BB_EMPTY)
            if (rng is None or rng.random() < 0.5)
            else (_BB_EMPTY, _BB_ATOM)
        )
        for choice in order:
            if choice == _BB_ATOM:
                if rem_atoms <= 0:
                    continue
                assign(first_decide, _BB_ATOM)
                res = search(rem_atoms - 1, rem_unknowns - 1)
                undo.pop()
                state[first_decide] = _BB_UNKNOWN
            else:
                if rem_atoms > rem_unknowns - 1:
                    continue
                assign(first_decide, _BB_EMPTY)
                res = search(rem_atoms, rem_unknowns - 1)
                undo.pop()
                state[first_decide] = _BB_UNKNOWN
            if res is not None:
                restore(mark)
                return res

        restore(mark)
        return None

    return search(atom_count, n_cells)


def solve_blackbox_exact(
    rows: int,
    cols: int,
    atom_count: int,
    true_atoms: Sequence[Sequence[int]],
    *,
    sample_pool_size: int = 128,
    seed: int = 0,
) -> tuple[list[str], list[list[int]]]:
    """Solve Black Box deterministically without peeking until exact 32-port uniqueness."""
    validated_true = validate_atoms(rows, cols, true_atoms, expected_count=atom_count)

    def fire_oracle(port: str) -> str:
        return trace_ray(rows, cols, validated_true, port).result

    rng = random.Random(seed)
    port_order = all_ports(rows, cols)
    port_infos: dict[str, _PortInfo] = {p: parse_port(p, rows, cols) for p in port_order}
    n_cells = rows * cols

    pool: list[tuple[tuple[int, int], ...]] = []
    seen_pool: set[tuple[tuple[int, int], ...]] = set()
    for _ in range(sample_pool_size):
        indices = sorted(rng.sample(range(n_cells), atom_count))
        cfg = tuple(divmod(idx, cols) for idx in indices)
        if cfg not in seen_pool:
            seen_pool.add(cfg)
            pool.append(cfg)

    fired_ports: list[str] = []
    fired_set: set[str] = set()
    constraints: list[tuple[_PortInfo, str]] = []
    witness: tuple[tuple[int, int], ...] | None = pool[0] if pool else None

    def constraint_sort_key(item: tuple[_PortInfo, str]) -> int:
        res = item[1]
        if res == "HIT":
            return 0
        if res == "REFLECT":
            return 1
        return 2

    while True:
        unfired = [p for p in port_order if p not in fired_set]
        unfired_infos = [port_infos[p] for p in unfired]

        if witness is None:
            witness = _bb_search_consistent(
                rows, cols, atom_count, constraints, unfired_infos
            )
            if witness is None:
                raise RuntimeError("No consistent Black Box configuration remained.")

        if len(pool) < 2:
            witness_sig = all_port_signature(rows, cols, witness)
            other = _bb_search_consistent(
                rows,
                cols,
                atom_count,
                constraints,
                unfired_infos,
                exclude_sig=witness_sig,
                rng=rng,
            )
            if other is None:
                return fired_ports, [[r, c] for r, c in witness]
            pool = [witness]
            seen_pool = {witness}
            if other not in seen_pool:
                seen_pool.add(other)
                pool.append(other)
            for _ in range(max(0, min(32, sample_pool_size - len(pool)))):
                extra = _bb_search_consistent(
                    rows, cols, atom_count, constraints, unfired_infos, rng=rng
                )
                if extra is not None and extra not in seen_pool:
                    seen_pool.add(extra)
                    pool.append(extra)

        if not unfired:
            return fired_ports, [[r, c] for r, c in witness]

        # Score unfired ports by Shannon entropy over the consistent sample pool.
        best_port: str | None = None
        best_buckets = 0
        best_penalty = float("inf")
        n_samples = len(pool)
        xlog2x = [0.0] + [c * math.log2(c) for c in range(1, n_samples + 1)]
        for port in unfired:
            counts: dict[str, int] = {}
            for cfg in pool:
                outcome = trace_ray(rows, cols, cfg, port).result
                counts[outcome] = counts.get(outcome, 0) + 1
            if len(counts) <= 1:
                continue
            penalty = sum(xlog2x[c] for c in counts.values())
            if penalty < best_penalty - 1e-12:
                best_penalty = penalty
                best_port = port
                best_buckets = len(counts)

        if best_port is None or best_buckets <= 1:
            # All pooled samples agree on every unfired port; run exact uniqueness check.
            witness_sig = all_port_signature(rows, cols, witness)
            other = _bb_search_consistent(
                rows,
                cols,
                atom_count,
                constraints,
                unfired_infos,
                exclude_sig=witness_sig,
                rng=rng,
            )
            if other is None:
                return fired_ports, [[r, c] for r, c in witness]
            pool.append(other)
            seen_pool.add(other)
            continue

        result = fire_oracle(best_port)
        fired_ports.append(best_port)
        fired_set.add(best_port)
        constraints.append((port_infos[best_port], result))
        constraints.sort(key=constraint_sort_key)

        pool = [cfg for cfg in pool if trace_ray(rows, cols, cfg, best_port).result == result]
        seen_pool = set(pool)
        witness = pool[0] if pool else None


def compute_ref_steps(plugin: GamePlugin, puzzle: PuzzleSpec) -> tuple[int, str]:
    """Compute ``(ref_steps, ref_method)`` for one puzzle (official or custom suite)."""
    game_id = plugin.meta.id

    if game_id == "bridge_lab":
        return 1, "witness_steps"

    if game_id == "minesweeper":
        mines, _ = validate_mines_and_start(
            puzzle.payload["rows"],
            puzzle.payload["cols"],
            puzzle.witness["mines"],
            puzzle.payload["start"],
            require_zero_start=True,
        )
        res = solve_minesweeper_logic(
            puzzle.payload["rows"],
            puzzle.payload["cols"],
            mines,
            puzzle.payload["start"],
        )
        if not res.solved:
            raise RuntimeError(
                f"[{game_id}:{puzzle.id}] solve_minesweeper_logic failed to solve board."
            )
        steps = sum(len(tc["arguments"]["cells"]) for tc in res.tool_calls)
        if steps <= 0:
            raise RuntimeError(
                f"[{game_id}:{puzzle.id}] solve_minesweeper_logic produced 0 reveal steps."
            )
        return steps, "logic_reveal_solver"

    if game_id == "guess":
        guesses = solve_guess_entropy(
            puzzle.payload["length"],
            puzzle.payload["colors"],
            puzzle.payload["allow_duplicates"],
            puzzle.witness["secret_code"],
        )
        return len(guesses), "entropy_solver"

    if game_id == "blackbox":
        ports, _ = solve_blackbox_exact(
            puzzle.payload["rows"],
            puzzle.payload["cols"],
            puzzle.payload["atom_count"],
            puzzle.witness["atoms"],
        )
        return len(ports) + 1, "exact_equiv_ray_solver"

    tool_calls = puzzle.witness.get("tool_calls")
    if not isinstance(tool_calls, list) or not tool_calls:
        raise ValueError(f"[{game_id}:{puzzle.id}] witness missing non-empty 'tool_calls'.")

    limits = plugin.meta.default_limits[puzzle.tier]
    inst = plugin.create_instance(puzzle)
    budget = StepBudget(
        remaining_steps=999_999,
        remaining_calls=999_999,
        max_batch_size=max(limits.max_batch_size, 100),
    )
    total_steps = 0
    solved = False
    for raw_call in tool_calls:
        args = raw_call.get("arguments") if "arguments" in raw_call else raw_call.get("input")
        outcome = inst.apply_tool_call(raw_call["name"], args or {}, budget)
        total_steps += max(1, int(outcome.steps_delta))
        if outcome.terminal == TerminalReason.SOLVED:
            solved = True
            break

    if not solved or total_steps <= 0:
        raise RuntimeError(
            f"[{game_id}:{puzzle.id}] witness replay failed (solved={solved}, steps={total_steps})."
        )
    return total_steps, "witness_steps"


def build_v2_ref_steps_payload(
    suite: LoadedSuite,
    registry: GameRegistry,
) -> dict[str, Any]:
    """Build the clean sidecar ``v2_ref_steps.json`` payload (no self-referential checksum)."""
    games_out: dict[str, Any] = {}
    for game_id in sorted(suite.puzzles_by_game):
        plugin = registry.get(game_id)
        selected = select_v2_levels(suite.puzzles_by_game[game_id])
        pool = "opt-in" if game_id in OPT_IN_ONLY_GAMES else "core"
        levels_out: list[dict[str, Any]] = []
        for idx, puzzle in enumerate(selected, start=1):
            ref_steps, ref_method = compute_ref_steps(plugin, puzzle)
            levels_out.append(
                {
                    "index": idx,
                    "level_id": puzzle.id,
                    "puzzle_hash": puzzle.puzzle_hash,
                    "primary": puzzle.difficulty_metrics["primary"],
                    "ref_steps": ref_steps,
                    "ref_method": ref_method,
                }
            )
        games_out[game_id] = {
            "pool": pool,
            "levels": levels_out,
        }

    return {
        "schema_version": V2_REF_STEPS_SCHEMA_VERSION,
        "v2_suite_version": V2_SUITE_VERSION,
        "games": games_out,
    }



