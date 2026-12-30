"""Unified `pgb` command-line interface for PureGameBenchmark."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import json
from math import inf
from pathlib import Path
import signal
import sqlite3
import sys
import threading
from typing import Any
import uuid
import webbrowser

from yaml import YAMLError

from puregamebench.core.config import (
    EFFORT_LEVELS,
    THINKING_PROFILES,
    ModelConfig,
    build_model_price_map,
    compute_token_cost_usd,
    filter_models,
    load_models,
    parse_model_entries,
    resolve_model_price,
)
from puregamebench.core.events import EventBus
from puregamebench.core.llm_client import LLMClient
from puregamebench.core.orchestrator import BatchSummary, Orchestrator
from puregamebench.core.paths import RuntimePaths, resolve_paths
from puregamebench.core.protocol import (
    HISTORICAL_OFFICIAL_MANIFEST_GAMES,
    OFFICIAL_PUZZLES_PER_TIER,
    OFFICIAL_SUITE_VERSION,
    OPT_IN_ONLY_GAMES,
    SCORING_RULES_VERSION,
    GamePlugin,
    PuzzleSpec,
    TerminalReason,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.display import (
    HeadlessDisplay,
    TUI,
    WebLiveServer,
    ensure_websockets_available,
    parse_display_modes,
    render_podium_ascii,
)
from puregamebench.storage.db import (
    BenchmarkDB,
    _representative_llm_type,
    agent_label_for_llm_type,
    backup_database,
    check_resume_suite_mismatch,
    rename_model,
)
from puregamebench.storage.eco import (
    EcoTarget,
    backfill_eco_runs,
    load_eco_untested_suite,
)
from puregamebench.storage.exporter import export_static_site, serve_static_site
from puregamebench.suites.generator import generate_suite
from puregamebench.suites.loader import load_suite, verify_suite

_VALID_TIERS = frozenset({"all", "easy", "medium", "hard"})


def _build_registry() -> GameRegistry:
    """Create and populate the built-in game plugin registry."""
    return GameRegistry().discover_builtins()


def _split_csv_args(values: Sequence[str] | None) -> list[str]:
    if not values:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        for part in str(item).split(","):
            tok = part.strip()
            if tok and tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out


def _parse_tiers(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    tokens = {part.strip().lower() for part in raw.split(",") if part.strip()}
    unknown = tokens - _VALID_TIERS
    if unknown:
        raise ValueError(
            f"Unknown tier(s): {', '.join(sorted(unknown))}. Expected all, easy, medium, or hard."
        )
    if not tokens or "all" in tokens:
        return None
    return tokens


def _parse_game_opts(raw_opts: Sequence[str] | None) -> dict[str, str]:
    opts: dict[str, str] = {}
    if not raw_opts:
        return opts
    for item in raw_opts:
        for token in str(item).split(","):
            pair = token.strip()
            if not pair:
                continue
            if "=" in pair:
                key, val = pair.split("=", 1)
            elif ":" in pair:
                key, val = pair.split(":", 1)
            else:
                raise ValueError(
                    f"Invalid --game-opt {pair!r}; expected KEY=VALUE or KEY:VALUE."
                )
            key = key.strip()
            val = val.strip()
            if not key:
                raise ValueError(f"Invalid --game-opt {pair!r}; empty key.")
            opts[key] = val
    return opts


def _filter_game_puzzles(
    plugin: GamePlugin,
    puzzles: list[PuzzleSpec],
    tiers: set[str] | None,
    levels: set[str] | None,
    game_opts: dict[str, str],
) -> list[PuzzleSpec]:
    filtered = list(puzzles)
    if game_opts:
        custom_filter = getattr(plugin, "filter_puzzles", None)
        if callable(custom_filter):
            filtered = list(custom_filter(filtered, game_opts))
        elif plugin.meta.id == "cube" and ("size" in game_opts or "mode" in game_opts):
            want_size = str(game_opts.get("size") or game_opts.get("mode"))
            filtered = [
                p for p in filtered if str(p.payload.get("size", "")) == want_size
            ]

    if tiers is not None:
        filtered = [p for p in filtered if p.tier in tiers]
    if levels is not None:
        filtered = [
            p
            for p in filtered
            if p.id in levels or (p.legacy_id is not None and p.legacy_id in levels)
        ]
    return filtered


def _resolve_thinking_override(args: argparse.Namespace) -> str | None:
    """Resolve CLI ``--thinking`` / ``--no-thinking`` / ``--effort`` into a single override."""
    no_thinking = bool(getattr(args, "no_thinking", False))
    thinking = getattr(args, "thinking", None)
    effort = getattr(args, "effort", None)
    if no_thinking:
        if effort is not None:
            raise ValueError("--no-thinking cannot be combined with --effort.")
        if thinking is not None and thinking != "none":
            raise ValueError(f"--no-thinking cannot be combined with --thinking {thinking!r}.")
        return "none"
    if effort is not None:
        if thinking == "none":
            raise ValueError(f"--thinking none cannot be combined with --effort {effort!r}.")
        if thinking is not None and thinking != effort:
            raise ValueError(f"--thinking {thinking!r} conflicts with --effort {effort!r}.")
        return str(effort)
    return str(thinking) if thinking is not None else None


def _resolve_resume_models(
    all_models: list[ModelConfig],
    saved_models_json: str,
    requested_models: list[str],
    thinking_override: str | None,
) -> list[ModelConfig]:
    saved = json.loads(saved_models_json) if saved_models_json else []
    if requested_models:
        models = filter_models(all_models, requested_models)
        saved_by_name: dict[str, str] = {}
        if isinstance(saved, list):
            for entry in saved:
                if isinstance(entry, dict) and entry.get("model") and entry.get("thinking"):
                    saved_by_name.setdefault(str(entry["model"]), str(entry["thinking"]))
        for m in models:
            if thinking_override is not None:
                m.thinking = thinking_override
            elif m.llm_model in saved_by_name:
                m.thinking = saved_by_name[m.llm_model]
        return models

    if not isinstance(saved, list) or not saved:
        models = [copy.copy(c) for c in filter_models(all_models, [])]
        if thinking_override is not None:
            for m in models:
                m.thinking = thinking_override
        return models

    resolved: list[ModelConfig] = []
    for entry in saved:
        name = str(entry.get("model") or "")
        if not name:
            continue
        matched: list[ModelConfig] = []
        for candidate in all_models:
            entries = parse_model_entries(candidate.llm_model)
            for idx, (real_name, aliases) in enumerate(entries):
                if name == real_name or name in aliases:
                    new_cfg = copy.copy(candidate)
                    new_cfg.llm_model = real_name
                    in_p, out_p = resolve_model_price(candidate, idx, len(entries))
                    new_cfg.input_price_per_1m = in_p
                    new_cfg.output_price_per_1m = out_p
                    if in_p is not None and out_p is not None:
                        new_cfg.llm_price = f"{in_p:g}/{out_p:g}"
                    matched.append(new_cfg)
                    break
        if not matched:
            raise SystemExit(
                f"Error: model not found: {name!r}. "
                "Please edit config.yaml to add the new model."
            )
        saved_thinking = str(entry.get("thinking") or "")
        saved_type = str(entry.get("llm_type") or "")
        saved_prov = entry.get("llm_prov")
        cfg = None
        if saved_prov:
            cfg = next(
                (
                    c
                    for c in matched
                    if c.llm_prov == saved_prov
                    and (not saved_thinking or c.thinking == saved_thinking)
                    and (not saved_type or c.llm_type == saved_type)
                ),
                None,
            ) or next((c for c in matched if c.llm_prov == saved_prov), None)
        if cfg is None and saved_thinking and saved_type:
            cfg = next(
                (
                    c
                    for c in matched
                    if c.thinking == saved_thinking and c.llm_type == saved_type
                ),
                None,
            )
        if cfg is None and saved_thinking:
            cfg = next((c for c in matched if c.thinking == saved_thinking), None)
        if cfg is None and saved_type:
            cfg = next((c for c in matched if c.llm_type == saved_type), None)
        if cfg is None:
            cfg = matched[0]
        cfg = copy.copy(cfg)
        if thinking_override is not None:
            cfg.thinking = thinking_override
        elif entry.get("thinking"):
            cfg.thinking = str(entry["thinking"])
        resolved.append(cfg)
    return resolved


def _load_active_official_suite_version(paths: RuntimePaths) -> str:
    """Return the active official manifest's suite_version, falling back to OFFICIAL_SUITE_VERSION."""
    try:
        manifest_node = paths.official_dir.joinpath("manifest.json")
        if manifest_node.is_file():
            manifest = json.loads(manifest_node.read_bytes().decode("utf-8"))
            sv = manifest.get("suite_version") if isinstance(manifest, dict) else None
            if isinstance(sv, str) and sv:
                return sv
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        pass
    return OFFICIAL_SUITE_VERSION


def _load_official_manifest_games(paths: RuntimePaths) -> dict[str, set[str]]:
    """Return {suite_version: set(game_ids)} merging historical rosters with the active manifest."""
    result: dict[str, set[str]] = {
        ver: set(gids) for ver, gids in HISTORICAL_OFFICIAL_MANIFEST_GAMES.items()
    }
    try:
        manifest_node = paths.official_dir.joinpath("manifest.json")
        if not manifest_node.is_file():
            return result
        manifest = json.loads(manifest_node.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return result
    if not isinstance(manifest, dict):
        return result
    sv = manifest.get("suite_version")
    games = manifest.get("games")
    if isinstance(sv, str) and sv and isinstance(games, dict) and games:
        result[sv] = {str(gid) for gid in games}
    return result


def _write_summary_json(path: Path, summary: BatchSummary) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    priced_totals = [m.total_cost_usd for m in summary.models if m.total_cost_usd is not None]
    batch_total_cost = round(sum(priced_totals), 6) if priced_totals else None
    payload = {
        "batch_id": summary.batch_id,
        "status": summary.status,
        "interrupted": summary.interrupted,
        "suite_type": summary.suite_type,
        "suite_id": summary.suite_id,
        "games": list(summary.games),
        "started_at": summary.started_at,
        "finished_at": summary.finished_at,
        "total_cost_usd": batch_total_cost,
        "common_level_keys": (
            [list(k) for k in sorted(summary.common_level_keys)]
            if summary.common_level_keys is not None
            else None
        ),
        "ranking": [asdict(r) for r in summary.ranking],
        "models": [
            {
                "model": m.model,
                "thinking": m.thinking,
                "llm_type": m.llm_type,
                "passed_count": m.passed_count,
                "completed_count": m.completed_count,
                "total_count": m.total_count,
                "weighted_score": m.weighted_score,
                "max_weighted_score": m.max_weighted_score,
                "total_input_tokens": m.total_input_tokens,
                "cache_read_tokens": m.cache_read_tokens,
                "cache_creation_tokens": m.cache_creation_tokens,
                "total_output_tokens": m.total_output_tokens,
                "total_tokens": m.total_tokens,
                "total_duration_ms": m.total_duration_ms,
                "total_steps": m.total_steps,
                "truncated_levels": m.truncated_levels,
                "input_price_per_1m": m.input_price_per_1m,
                "output_price_per_1m": m.output_price_per_1m,
                "input_cost_usd": m.input_cost_usd,
                "output_cost_usd": m.output_cost_usd,
                "total_cost_usd": m.total_cost_usd,
            }
            for m in summary.models
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_list_games(args: argparse.Namespace) -> int:
    registry = _build_registry()
    plugins = registry.list_all()

    if getattr(args, "json", False):
        data = [
            {
                "id": p.meta.id,
                "name": p.meta.name,
                "phase": p.meta.phase,
                "category": p.meta.category,
                "version": p.meta.version,
                "rules_version": p.meta.rules_version,
                "has_hidden_state": p.meta.has_hidden_state,
                "default_run": p.meta.id not in OPT_IN_ONLY_GAMES,
                "default_limits": {
                    t: asdict(lim) for t, lim in p.meta.default_limits.items()
                },
            }
            for p in plugins
        ]
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0

    if not plugins:
        print("No game plugins registered yet.")
        return 0

    print(
        f"{'ID':<14} {'Name':<20} {'Phase':>5} {'Category':<14} {'Hidden':<6} {'Default':<7} {'Default Budgets (E/M/H steps)'}"
    )
    print("-" * 96)
    for p in plugins:
        m = p.meta
        lim = m.default_limits
        default_str = "opt-in" if m.id in OPT_IN_ONLY_GAMES else "yes"
        steps_str = "/".join(
            str(lim[t].max_steps) if t in lim else "-"
            for t in ("easy", "medium", "hard")
        )
        touts_str = "/".join(
            f"{lim[t].max_duration_sec}s" if t in lim else "-"
            for t in ("easy", "medium", "hard")
        )
        print(
            f"{m.id:<14} {m.name:<20} {m.phase:>5} {m.category:<14} "
            f"{'yes' if m.has_hidden_state else 'no':<6} {default_str:<7} steps={steps_str} timeout={touts_str}"
        )
    return 0


_resume_suite_mismatch = check_resume_suite_mismatch


def _resolve_resume_level_ids(
    db: BenchmarkDB,
    batch_id: str,
    batch_row: Mapping[str, Any],
    puzzles_by_game: Mapping[str, Sequence[PuzzleSpec]],
) -> dict[str, set[str]]:
    """Restore per-game target level IDs when resuming without explicit --levels/--tier/--game-opt."""
    raw_cli = batch_row.get("cli_args_json")
    if isinstance(raw_cli, str) and raw_cli.strip():
        try:
            parsed = json.loads(raw_cli)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("level_ids_by_game"), dict):
            restored: dict[str, set[str]] = {}
            for gid, ids in parsed["level_ids_by_game"].items():
                if isinstance(ids, list) and ids:
                    restored[str(gid)] = {str(lid) for lid in ids}
            if restored:
                return restored

    # Fallback for batches created before cli_args_json persisted level_ids_by_game:
    # only infer from completed runs so interrupted/running batches never drop unattempted levels.
    inferred: dict[str, set[str]] = {}
    runs = db.query_all_runs(batch_id=batch_id)
    expected_by_game: dict[str, int] = {}
    complete_games: set[str] = set()
    for run in runs:
        gid = str(run.get("game_id") or "")
        tc = int(run.get("total_count") or 0)
        if gid and tc > 0 and str(run.get("status") or "") == "complete":
            complete_games.add(gid)
            expected_by_game[gid] = max(expected_by_game.get(gid, 0), tc)
    for gid, puzzles in puzzles_by_game.items():
        if gid not in complete_games:
            continue
        exp = expected_by_game.get(gid)
        if exp is None or exp >= len(puzzles):
            continue
        atts = db.query_attempts(batch_id=batch_id, game_id=gid)
        seen_ids = {str(a.get("level_id") or "") for a in atts if a.get("level_id")}
        if len(seen_ids) == exp:
            inferred[gid] = seen_ids
    return inferred


def _resolve_run_concurrency(raw_concurrency: int | None, display_modes: set[str]) -> int:
    has_visual = ("tui" in display_modes) or ("web" in display_modes)
    if has_visual:
        if raw_concurrency is not None and raw_concurrency > 3:
            print(
                "Warning: display concurrency is capped at 3 slots in tui/web mode.",
                file=sys.stderr,
            )
        return max(1, min(3, raw_concurrency or 3))
    return max(1, raw_concurrency or 3)


def _start_web_live_server(
    web_stack: ExitStack,
    event_bus: EventBus,
    *,
    web_dist_dir: Path,
    port: int,
    quiet: bool,
    tui_active: bool,
    open_browser: bool,
) -> WebLiveServer | None:
    try:
        web_server = web_stack.enter_context(
            WebLiveServer(
                event_bus,
                web_dist_dir=web_dist_dir,
                host="127.0.0.1",
                port=port,
            )
        )
    except OSError as exc:
        print(
            f"Error starting web server on port {port}: {exc}",
            file=sys.stderr,
        )
        return None
    if not quiet and not tui_active:
        print(f"Web live server: {web_server.url}", flush=True)
    if open_browser:
        webbrowser.open(web_server.url)
    return web_server


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        display_modes = parse_display_modes(args.display)
        tiers_filter = _parse_tiers(args.tier if args.tier is not None else "all")
        game_opts = _parse_game_opts(args.game_opt)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if "web" in display_modes:
        try:
            ensure_websockets_available()
        except ImportError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    paths: RuntimePaths = resolve_paths(
        config=args.config,
        data_dir=args.data_dir,
        custom_dir=args.custom_dir,
    )

    raw_games = _split_csv_args(args.games)
    explicit_all_games = len(raw_games) == 1 and raw_games[0].lower() == "all"
    requested_games = [] if explicit_all_games else raw_games
    exclude_opt_in = (not args.resume) and (not requested_games)
    requested_models = _split_csv_args(args.models)
    if requested_models == ["all"]:
        requested_models = []
    levels_list = _split_csv_args(args.levels)
    levels_filter = None if (not levels_list or "all" in levels_list) else set(levels_list)

    if bool(getattr(args, "eco", False)) and (
        explicit_all_games or (not args.resume and not requested_games)
    ):
        print(
            "Error: --eco requires explicit --games (e.g. --games freecell,klotski,minesweeper,pegs); "
            "do not omit --games or pass 'all'.",
            file=sys.stderr,
        )
        return 2

    try:
        all_models = load_models(paths.config_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error loading config: {exc}", file=sys.stderr)
        return 1

    try:
        thinking_override = _resolve_thinking_override(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    with BenchmarkDB(paths.db_path) as db:
        suite_type: str = args.suite or "official"
        eco_mode = bool(getattr(args, "eco", False))
        if args.resume:
            batch_row = db.get_batch(args.resume)
            if batch_row is None:
                print(
                    f"Error: resume batch not found in database: {args.resume!r}",
                    file=sys.stderr,
                )
                return 1
            raw_saved_cli = batch_row.get("cli_args_json")
            if isinstance(raw_saved_cli, str) and raw_saved_cli.strip():
                try:
                    parsed_saved_cli = json.loads(raw_saved_cli)
                    if isinstance(parsed_saved_cli, dict) and parsed_saved_cli.get("eco"):
                        eco_mode = True
                except json.JSONDecodeError:
                    pass
            if args.suite is None:
                suite_type = str(batch_row["suite_type"])
            if not requested_games:
                saved_games = json.loads(batch_row.get("games_json") or "[]")
                requested_games = [str(g) for g in saved_games]
            if eco_mode and not requested_games:
                print(
                    "Error: --eco requires explicit --games (cannot backfill without a tested game subset).",
                    file=sys.stderr,
                )
                return 2
            try:
                models = _resolve_resume_models(
                    all_models,
                    str(batch_row.get("models_json") or "[]"),
                    requested_models,
                    thinking_override,
                )
            except SystemExit as exc:
                print(str(exc), file=sys.stderr)
                return 1
        else:
            try:
                models = filter_models(all_models, requested_models)
            except SystemExit as exc:
                print(str(exc), file=sys.stderr)
                return 1
            if thinking_override is not None:
                for m in models:
                    m.thinking = thinking_override

        if not models:
            print(
                f"Error: no models matched in {paths.config_path}.",
                file=sys.stderr,
            )
            return 1

        try:
            loaded_suite = load_suite(
                suite_type,  # type: ignore[arg-type]
                paths,
                games=requested_games or None,
                verify_hash=True,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error loading suite: {exc}", file=sys.stderr)
            return 1

        if args.resume:
            mismatch = _resume_suite_mismatch(db, args.resume, batch_row, loaded_suite)
            if mismatch:
                print(
                    f"Error: cannot resume batch {args.resume!r}: {mismatch}. "
                    "The suite on disk differs from the one this batch was recorded with; "
                    "start a new run instead of mixing puzzles from different suites.",
                    file=sys.stderr,
                )
                return 1

        resume_level_ids: dict[str, set[str]] = {}
        if args.resume and args.levels is None and args.tier is None and not args.game_opt:
            resume_level_ids = _resolve_resume_level_ids(
                db, args.resume, batch_row, loaded_suite.puzzles_by_game
            )

        registry = _build_registry()
        skipped_opt_in: list[str] = []
        games_and_puzzles: list[tuple[GamePlugin, list[PuzzleSpec]]] = []
        for gid, puzzles in loaded_suite.puzzles_by_game.items():
            if exclude_opt_in and gid in OPT_IN_ONLY_GAMES:
                skipped_opt_in.append(gid)
                continue
            try:
                plugin = registry.get(gid)
            except KeyError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            eff_levels = levels_filter if levels_filter is not None else resume_level_ids.get(gid)
            filtered = _filter_game_puzzles(
                plugin, list(puzzles), tiers_filter, eff_levels, game_opts
            )
            if filtered:
                games_and_puzzles.append((plugin, filtered))

        if not games_and_puzzles:
            if skipped_opt_in and len(skipped_opt_in) == len(loaded_suite.puzzles_by_game):
                skipped_str = ", ".join(sorted(skipped_opt_in))
                print(
                    f"Error: no default games matched in {suite_type} suite "
                    f"(opt-in only games skipped: {skipped_str}; "
                    "pass them explicitly via --games).",
                    file=sys.stderr,
                )
            else:
                print("Error: no puzzles matched the requested filters.", file=sys.stderr)
            return 1

        eco_suite = None
        if eco_mode:
            try:
                eco_suite = load_eco_untested_suite(
                    loaded_suite,
                    paths,
                    [plugin.meta.id for plugin, _ in games_and_puzzles],
                )
            except (FileNotFoundError, ValueError) as exc:
                print(f"Error loading suite for --eco: {exc}", file=sys.stderr)
                return 1

        display_concurrency = _resolve_run_concurrency(args.concurrency, display_modes)

        stop_event = threading.Event()
        is_main = threading.current_thread() is threading.main_thread()
        prev_sigint = signal.getsignal(signal.SIGINT) if is_main else None

        def _handle_sigint(_signum: int, _frame: Any) -> None:
            if not stop_event.is_set():
                stop_event.set()

        if is_main:
            signal.signal(signal.SIGINT, _handle_sigint)

        event_bus = EventBus()
        web_server: WebLiveServer | None = None
        tui_active = "tui" in display_modes
        orchestrator: Orchestrator | None = None
        summary: BatchSummary | None = None
        run_error: BaseException | None = None

        try:
            with ExitStack() as web_stack:
                if "web" in display_modes:
                    web_server = _start_web_live_server(
                        web_stack,
                        event_bus,
                        web_dist_dir=paths.web_dist_dir,
                        port=args.port,
                        quiet=args.quiet,
                        tui_active=tui_active,
                        open_browser=args.open,
                    )
                    if web_server is None:
                        return 1

                with ExitStack() as fg_stack:
                    if tui_active:
                        fg_stack.enter_context(
                            TUI(
                                event_bus,
                                web_url=(web_server.url if web_server is not None else None),
                            )
                        )
                    else:
                        fg_stack.enter_context(
                            HeadlessDisplay(
                                event_bus,
                                quiet=args.quiet,
                                print_podium=True,
                            )
                        )

                    orchestrator = Orchestrator(
                        db=db,
                        event_bus=event_bus,
                        logs_dir=paths.logs_dir,
                        replays_dir=paths.replays_dir,
                        data_dir=paths.data_dir,
                    )
                    try:
                        run_kwargs: dict[str, Any] = {
                            "models": models,
                            "games_and_puzzles": games_and_puzzles,
                            "suite_meta": loaded_suite,
                            "display_concurrency": display_concurrency,
                            "resume_batch_id": args.resume,
                            "stop_event": stop_event,
                        }
                        if eco_mode:
                            run_kwargs["cli_args_extra"] = {"eco": True}
                        summary = orchestrator.run_batch(**run_kwargs)
                    except KeyboardInterrupt:
                        stop_event.set()
                    except BaseException as exc:  # noqa: BLE001
                        run_error = exc

                    if web_server is not None:
                        web_server.wait_for_batch_finished(timeout=2.0)

                # fg_stack has exited here so TUI alternate screen is restored before podium / --keep-web.
                if summary is not None and tui_active and not args.quiet:
                    common_n = (
                        len(summary.common_level_keys)
                        if summary.common_level_keys is not None
                        else None
                    )
                    print(
                        render_podium_ascii(
                            summary.ranking,
                            interrupted=summary.interrupted,
                            common_level_count=common_n,
                        )
                    )

                if (
                    web_server is not None
                    and args.keep_web
                    and not stop_event.is_set()
                    and run_error is None
                ):
                    if not args.quiet:
                        print(
                            f"Keeping live web server open at {web_server.url} (Ctrl+C to exit)...",
                            flush=True,
                        )
                    while not stop_event.wait(0.2):
                        pass
        finally:
            event_bus.close()
            if is_main and prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)

        session_id: str | None = (
            summary.batch_id
            if summary is not None and summary.batch_id
            else getattr(orchestrator, "last_batch_id", None) or args.resume
        )

        if summary is not None:
            if web_server is not None and tui_active and not args.quiet:
                print(f"Web live server closed ({web_server.url}).")

            if args.export_json:
                _write_summary_json(Path(args.export_json), summary)

            api_err_count = sum(
                1
                for m in summary.models
                for att in getattr(m, "attempts", ())
                if getattr(att, "terminal", None) == TerminalReason.API_ERROR
            )

            if summary.interrupted or stop_event.is_set():
                if session_id:
                    print(f"Interrupted. Session ID: {session_id}", file=sys.stderr)
                    if summary.interrupted or api_err_count > 0:
                        print(f"Resume with: python run.py --ver 1 run --resume {session_id}", file=sys.stderr)
                return 130
            if summary.status == "failed":
                if session_id:
                    print(
                        f"Benchmark failed. Session ID: {session_id}\n"
                        f"Resume with: python run.py --ver 1 run --resume {session_id}",
                        file=sys.stderr,
                    )
                return 1
            if eco_mode and session_id:
                api_err_models = {
                    (m.model, m.thinking)
                    for m in summary.models
                    for att in getattr(m, "attempts", ())
                    if getattr(att, "terminal", None) == TerminalReason.API_ERROR
                }
                eco_targets = [
                    EcoTarget(
                        model=m.llm_model,
                        thinking=m.thinking,
                        llm_type=m.llm_type,
                    )
                    for m in models
                    if (m.llm_model, m.thinking) not in api_err_models
                ]
                eco_report = backfill_eco_runs(
                    db=db,
                    batch_id=session_id,
                    eco_suite=eco_suite,
                    registry=registry,
                    targets=eco_targets,
                )
                if not args.quiet and (
                    eco_report.total_written or eco_report.total_preserved
                ):
                    print(
                        f"Eco mode: backfilled {eco_report.total_written} untested core "
                        f"game run(s) with full score (preserved {eco_report.total_preserved} "
                        "existing real complete run(s))."
                    )
            if api_err_count > 0 and session_id:
                print(
                    f"Warning: {api_err_count} level(s) ended with api_error. Session ID: {session_id}\n"
                    f"Resume with: python run.py --ver 1 run --resume {session_id}",
                    file=sys.stderr,
                )
            return 0

        if run_error is not None:
            print(f"Error during benchmark run: {run_error}", file=sys.stderr)
            if session_id:
                print(
                    f"Session ID: {session_id}\n"
                    f"Resume with: python run.py --ver 1 run --resume {session_id}",
                    file=sys.stderr,
                )
            return 1
        if session_id:
            print(
                f"Interrupted. Session ID: {session_id}\n"
                f"Resume with: python run.py --ver 1 run --resume {session_id}",
                file=sys.stderr,
            )
        return 130 if stop_event.is_set() else 1


def _cmd_generate(args: argparse.Namespace) -> int:
    paths = resolve_paths(data_dir=args.data_dir, custom_dir=args.custom_dir)
    registry = _build_registry()

    requested = _split_csv_args(args.games)
    if not requested or requested == ["all"]:
        games = [p.meta.id for p in registry.list_all()]
    else:
        games = requested

    if not games:
        print("Error: no game plugins available to generate.", file=sys.stderr)
        return 1

    suite_type = "official" if args.freeze_official else "custom"
    if suite_type == "official":
        if not args.force:
            print(
                "Error: Refusing to generate or overwrite official suite without --force.",
                file=sys.stderr,
            )
            return 1
        if paths.repo_root is None or not isinstance(paths.official_dir, Path):
            print(
                "Error: cannot freeze official suite into read-only bundled package resources.",
                file=sys.stderr,
            )
            return 1
        target_dir = paths.official_dir
    else:
        target_dir = paths.custom_dir

    suite_version = args.suite_version or (
        OFFICIAL_SUITE_VERSION if suite_type == "official" else "custom"
    )

    try:
        out_dir = generate_suite(
            registry=registry,
            target_dir=target_dir,
            suite_type=suite_type,  # type: ignore[arg-type]
            games=games,
            per_tier=args.per_tier,
            seed=args.seed,
            suite_version=suite_version,
            per_puzzle_timeout_sec=args.timeout,
            max_workers=args.workers,
            allow_official_overwrite=args.force,
        )
    except (PermissionError, ValueError, KeyError, TimeoutError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    total = len(games) * args.per_tier * 3
    print(
        f"Generated {suite_type} suite in {out_dir} ({len(games)} game(s), {total} puzzles)."
    )
    return 0


def _cmd_verify_suite(args: argparse.Namespace) -> int:
    paths = resolve_paths(data_dir=args.data_dir, custom_dir=args.custom_dir)
    registry = _build_registry()
    requested = _split_csv_args(args.games)
    if requested == ["all"]:
        requested = []

    try:
        loaded = load_suite(
            args.suite,
            paths,
            games=requested or None,
            verify_hash=True,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    errors = verify_suite(
        registry, loaded, require_official_counts=(args.suite == "official")
    )
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        print(
            f"Suite verification failed with {len(errors)} error(s).",
            file=sys.stderr,
        )
        return 1

    total_puzzles = sum(len(ps) for ps in loaded.puzzles_by_game.values())
    print(
        f"Verified {args.suite} suite ({loaded.suite_id}): "
        f"{len(loaded.puzzles_by_game)} game(s), {total_puzzles} puzzles OK."
    )
    return 0


def _aggregate_runs_leaderboard(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate runs into ranked leaderboard entries, keeping only the latest run per (model, thinking, agent, game_id)."""
    latest_per_game: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in runs:
        agent = agent_label_for_llm_type(r.get("llm_type"))
        key = (str(r["model"]), str(r["thinking"]), agent, str(r["game_id"]))
        if key not in latest_per_game:
            latest_per_game[key] = r

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in latest_per_game.values():
        agent = agent_label_for_llm_type(r.get("llm_type"))
        grouped.setdefault((str(r["model"]), str(r["thinking"]), agent), []).append(r)

    items: list[dict[str, Any]] = []
    for (model, thinking, agent), g_runs in grouped.items():
        representative_llm_type = _representative_llm_type(g_runs)
        passed = sum(int(r["passed_count"]) for r in g_runs)
        total = sum(int(r["total_count"]) for r in g_runs)
        w_score = round(float(sum(float(r["weighted_score"]) for r in g_runs)), 4)
        m_score = round(float(sum(float(r["max_weighted_score"]) for r in g_runs)), 4)
        in_tok = sum(int(r["total_input_tokens"]) for r in g_runs)
        cr_tok = sum(int(r["cache_read_tokens"]) for r in g_runs)
        cc_tok = sum(int(r["cache_creation_tokens"]) for r in g_runs)
        out_tok = sum(int(r["total_output_tokens"]) for r in g_runs)
        dur = sum(int(r["total_duration_ms"]) for r in g_runs)
        steps = sum(int(r["total_steps"]) for r in g_runs)
        items.append(
            {
                "model": model,
                "thinking": thinking,
                "agent": agent,
                "llm_type": representative_llm_type,
                "games_completed": len(g_runs),
                "game_ids": sorted(str(r["game_id"]) for r in g_runs),
                "passed_count": passed,
                "total_count": total,
                "pass_rate": (passed / total) if total > 0 else 0.0,
                "weighted_score": w_score,
                "max_weighted_score": m_score,
                "total_input_tokens": in_tok,
                "cache_read_tokens": cr_tok,
                "cache_creation_tokens": cc_tok,
                "total_output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
                "total_duration_ms": dur,
                "total_steps": steps,
            }
        )
    items.sort(
        key=lambda e: (
            -round(float(e["weighted_score"]), 9),
            e["total_tokens"],
            e["total_duration_ms"],
            e["total_steps"],
            e["model"],
            e["thinking"],
            e.get("agent", "PGB"),
        )
    )
    prev_key: tuple[float, int, int, int] | None = None
    prev_rank = 0
    for idx, entry in enumerate(items, start=1):
        tie_key = (
            round(float(entry["weighted_score"]), 9),
            entry["total_tokens"],
            entry["total_duration_ms"],
            entry["total_steps"],
        )
        if tie_key == prev_key:
            entry["rank"] = prev_rank
        else:
            entry["rank"] = idx
            prev_rank = idx
            prev_key = tie_key
    return items


def _load_optional_price_map(config_path: Path) -> dict[str, tuple[float, float]]:
    if not config_path.is_file():
        return {}
    try:
        return build_model_price_map(load_models(config_path))
    except (OSError, ValueError, KeyError, YAMLError):
        return {}


def _fill_saved_batch_prices(
    db: BenchmarkDB, price_map: dict[str, tuple[float, float]]
) -> None:
    # Batches are newest first, so the first valid historical price wins.
    for batch in db.query_batches():
        try:
            ranking = json.loads(batch["ranking_json"] or "[]")
        except json.JSONDecodeError:
            continue
        if not isinstance(ranking, list):
            continue
        for entry in ranking:
            if not isinstance(entry, dict):
                continue
            model = entry.get("model")
            if not isinstance(model, str) or model in price_map:
                continue
            try:
                in_price = float(entry.get("input_price_per_1m"))
                out_price = float(entry.get("output_price_per_1m"))
            except (TypeError, ValueError, OverflowError):
                continue
            if 0 <= in_price < inf and 0 <= out_price < inf:
                price_map[model] = (in_price, out_price)


def _attach_cost_fields(
    entries: list[dict[str, Any]],
    price_map: dict[str, tuple[float, float]],
) -> None:
    if not price_map:
        return
    for entry in entries:
        pair = price_map.get(str(entry.get("model") or ""))
        if pair is None:
            continue
        in_p, out_p = pair
        in_cost, out_cost, tot_cost = compute_token_cost_usd(
            int(entry.get("total_input_tokens") or 0),
            int(entry.get("total_output_tokens") or 0),
            in_p,
            out_p,
        )
        entry["input_price_per_1m"] = in_p
        entry["output_price_per_1m"] = out_p
        entry["input_cost_usd"] = in_cost
        entry["output_cost_usd"] = out_cost
        entry["total_cost_usd"] = tot_cost


def _render_leaderboard_table(entries: Sequence[Any]) -> str:
    return render_podium_ascii(
        entries,
        show_cache=False,
        show_pass_pct=False,
        time_minutes_only=True,
    )


def _cmd_leaderboard_show(args: argparse.Namespace) -> int:
    paths = resolve_paths(config=getattr(args, "config", None), data_dir=args.data_dir)
    price_map = _load_optional_price_map(paths.config_path)
    with BenchmarkDB(paths.db_path) as db:
        price_map.update(db.query_renamed_model_prices())
        _fill_saved_batch_prices(db, price_map)
        if args.suite == "official" and not args.include_incomplete:
            manifest_games = _load_official_manifest_games(paths)
            active_sv = _load_active_official_suite_version(paths)
            result = db.query_official_leaderboard(
                suite_version=args.suite_version,
                rules_version=args.rules_version,
                manifest_games_by_version=manifest_games or None,
            )
            result["active_suite_version"] = active_sv
            result["active_rules_version"] = SCORING_RULES_VERSION
            _attach_cost_fields(result.get("leaderboard", []), price_map)
            _attach_cost_fields(result.get("partial_leaderboard", []), price_map)
            for grp in result.get("groups", []):
                _attach_cost_fields(grp.get("leaderboard", []), price_map)
                _attach_cost_fields(grp.get("partial_leaderboard", []), price_map)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0
            entries = result.get("leaderboard", [])
            partial = result.get("partial_leaderboard", [])
            if not entries and not partial:
                print(
                    f"Official Leaderboard (active suite {active_sv} · rules {SCORING_RULES_VERSION})"
                )
            print(_render_leaderboard_table(entries))
            if partial:
                required_n = len(
                    result.get("required_game_ids")
                    or result.get("game_file_hashes")
                    or {}
                )
                print(
                    f"Partial coverage (not ranked on the full board; "
                    f"must complete all {required_n} game(s)):"
                )
                for e in partial:
                    agent = e.get("agent") or agent_label_for_llm_type(e.get("llm_type"))
                    resume_id = e.get("resume_batch_id")
                    resume_suffix = f"  (python run.py --ver 1 run --resume {resume_id})" if resume_id else ""
                    print(
                        f"  {e['rank']:>2}. [{agent}] {e['model']} [{e['thinking']}]  "
                        f"games {e['games_completed']}/{required_n}  "
                        f"score {float(e['weighted_score']):.2f}/{float(e['max_weighted_score']):.2f}"
                        f"{resume_suffix}"
                    )
            groups = result.get("groups", [])
            if len(groups) > 1:
                print(
                    f"Note: {len(groups)} isolated (suite_version, rules_version, hash) cohorts present; showing newest cohort."
                )
            return 0

        all_runs = db.query_all_runs(
            suite_type=args.suite,
            is_complete=(None if args.include_incomplete else True)
            if args.suite == "custom"
            else None,
        )
        filtered_runs = [
            r
            for r in all_runs
            if (args.suite_version is None or r.get("suite_version") == args.suite_version)
            and (args.rules_version is None or r.get("rules_version") == args.rules_version)
        ]

        if args.suite == "legacy":
            legacy_lb = _aggregate_runs_leaderboard(filtered_runs)
            _attach_cost_fields(legacy_lb, price_map)
            if args.json:
                print(
                    json.dumps(
                        {
                            "suite": "legacy",
                            "suite_version": args.suite_version,
                            "rules_version": args.rules_version,
                            "leaderboard": legacy_lb,
                            "runs": filtered_runs,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return 0
            print("Legacy Imported Results (historical, no 3D replay)")
            print(_render_leaderboard_table(legacy_lb))
            if filtered_runs:
                print(f"Runs ({len(filtered_runs)}):")
                for r in filtered_runs:
                    agent = r.get("agent") or agent_label_for_llm_type(r.get("llm_type"))
                    print(
                        f"  - [{agent}] {r['model']} [{r.get('thinking') or 'none'}]  "
                        f"{r['game_id']}  passed {r['passed_count']}/{r['total_count']}  "
                        f"score {float(r['weighted_score']):.2f}/{float(r['max_weighted_score']):.2f}  "
                        f"({r.get('started_at') or ''})"
                    )
            return 0

        if args.suite == "custom":
            by_suite_id: dict[str, list[dict[str, Any]]] = {}
            for r in filtered_runs:
                sid = str(r.get("suite_id") or "")
                by_suite_id.setdefault(sid, []).append(r)

            groups_out = [
                {
                    "suite_id": sid,
                    "suite_version": str(g_runs[0].get("suite_version") or "custom"),
                    "rules_version": str(g_runs[0].get("rules_version") or ""),
                    "leaderboard": _aggregate_runs_leaderboard(g_runs),
                }
                for sid, g_runs in by_suite_id.items()
            ]
            for grp in groups_out:
                _attach_cost_fields(grp["leaderboard"], price_map)
            primary = groups_out[0] if groups_out else None
            primary_sid = primary["suite_id"] if primary else None
            primary_lb = primary["leaderboard"] if primary else []

            if args.json:
                print(
                    json.dumps(
                        {
                            "suite": "custom",
                            "suite_id": primary_sid,
                            "suite_version": args.suite_version,
                            "rules_version": args.rules_version,
                            "leaderboard": primary_lb,
                            "groups": groups_out,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return 0
            if primary_sid:
                print(f"Custom Suite: {primary_sid}")
            print(_render_leaderboard_table(primary_lb))
            if len(groups_out) > 1:
                print(
                    f"Note: {len(groups_out)} custom suite(s) found; showing latest suite_id={primary_sid}."
                )
            return 0

        # official --include-incomplete: isolate by (suite_version, rules_version) newest cohort first
        by_ver: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in filtered_runs:
            vkey = (str(r.get("suite_version") or ""), str(r.get("rules_version") or ""))
            by_ver.setdefault(vkey, []).append(r)

        ver_groups = [
            {
                "suite_version": sv,
                "rules_version": rv,
                "leaderboard": _aggregate_runs_leaderboard(g_runs),
            }
            for (sv, rv), g_runs in by_ver.items()
        ]
        for grp in ver_groups:
            _attach_cost_fields(grp["leaderboard"], price_map)
        primary_ver = ver_groups[0] if ver_groups else None
        primary_lb = primary_ver["leaderboard"] if primary_ver else []

        if args.json:
            print(
                json.dumps(
                    {
                        "suite": args.suite,
                        "include_incomplete": True,
                        "suite_version": args.suite_version,
                        "rules_version": args.rules_version,
                        "leaderboard": primary_lb,
                        "groups": ver_groups,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        print(_render_leaderboard_table(primary_lb))
        if len(ver_groups) > 1:
            print(
                f"Note: {len(ver_groups)} (suite_version, rules_version) cohorts present; showing newest cohort."
            )
        return 0


def _cmd_leaderboard_build(args: argparse.Namespace) -> int:
    paths = resolve_paths(data_dir=args.data_dir)
    out_dir = Path(args.out).expanduser().resolve() if args.out else paths.site_dir
    web_dist = (
        Path(args.web_dist).expanduser().resolve()
        if args.web_dist
        else paths.web_dist_dir
    )
    manifest_games = _load_official_manifest_games(paths)
    active_sv = _load_active_official_suite_version(paths)
    with BenchmarkDB(paths.db_path) as db:
        try:
            exported = export_static_site(
                db,
                paths.replays_dir,
                web_dist,
                out_dir,
                official_manifest_games=manifest_games or None,
                active_suite_version=active_sv,
            )
        except (ValueError, FileNotFoundError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    print(f"Exported static leaderboard site to {exported}")
    return 0


def _cmd_leaderboard_serve(args: argparse.Namespace) -> int:
    paths = resolve_paths(data_dir=args.data_dir)
    site_dir = Path(args.dir).expanduser().resolve() if args.dir else paths.site_dir
    try:
        serve_static_site(site_dir, host=args.host, port=args.port)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_leaderboard_rename(args: argparse.Namespace) -> int:
    paths = resolve_paths(config=args.config, data_dir=args.data_dir)
    price_map = _load_optional_price_map(paths.config_path)
    try:
        resolved_old, run_count = rename_model(
            paths.db_path, args.old, args.new, price_map=price_map
        )
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Error renaming model in {paths.db_path}: {exc}", file=sys.stderr)
        return 1
    print(f"Renamed {resolved_old!r} to {args.new!r} ({run_count} runs updated)")
    return 0


def _cmd_leaderboard_backup(args: argparse.Namespace) -> int:
    paths = resolve_paths(data_dir=args.data_dir)
    output = Path(args.output).expanduser()
    try:
        backup_database(paths.db_path, output)
    except (OSError, sqlite3.Error, ValueError) as exc:
        print(f"Error backing up {paths.db_path}: {exc}", file=sys.stderr)
        return 1
    print(f"Backed up {paths.db_path} to {output}")
    return 0


def _cmd_db_import_legacy(args: argparse.Namespace) -> int:
    paths = resolve_paths(data_dir=args.data_dir)
    results_dir = Path(args.dir).expanduser().resolve()
    if not results_dir.is_dir():
        print(
            f"Error: legacy results directory not found: {results_dir}",
            file=sys.stderr,
        )
        return 1
    with BenchmarkDB(paths.db_path) as db:
        stats = db.import_legacy_dir(results_dir)
    print(
        f"Legacy import complete: imported={stats['imported']} "
        f"skipped={stats['skipped']} invalid={stats['invalid']} "
        f"attempts_imported={stats['attempts_imported']} "
        f"attempts_skipped={stats['attempts_skipped']}"
    )
    return 0


# ---------------------------------------------------------------------------
# Argument parser construction
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``pgb`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pgb",
        description="PureGameBenchmark v1 — Explicit-rule multi-turn Tool Use LLM benchmark across 22 games.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list-games
    p_list = sub.add_parser("list-games", help="List registered games and default limits")
    p_list.add_argument("--json", action="store_true", help="Output game metadata as JSON")
    p_list.set_defaults(handler=_cmd_list_games)

    # run
    p_run = sub.add_parser("run", help="Run LLM benchmark evaluation")
    opt_in_list = ", ".join(sorted(OPT_IN_ONLY_GAMES))
    p_run.add_argument(
        "--games",
        nargs="+",
        default=None,
        help=f"Game IDs (comma/space separated) or 'all' (default omits opt-in games: {opt_in_list})",
    )
    p_run.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model names or aliases, optionally scoped as 'model@prov' (comma/space separated), or 'all'",
    )
    p_run.add_argument("--suite", choices=["official", "custom"], default=None, help="Suite type (default: official)")
    p_run.add_argument("--tier", default=None, help="Difficulty tier filter: all|easy|medium|hard (default: all)")
    p_run.add_argument("--levels", nargs="+", default=None, help="Level IDs to run (comma/space separated)")
    p_run.add_argument("--game-opt", action="append", default=[], help="Game option KEY=VALUE or KEY:VALUE")
    p_run.add_argument("--display", default="tui", help="Display mode: none | tui | web | tui,web")
    p_run.add_argument("--concurrency", type=int, default=None, help="Concurrent model workers (capped at 3 in tui/web)")
    p_run.add_argument("--port", type=int, default=0, help="Port for --display web (default: 0 auto)")
    p_run.add_argument("--open", action="store_true", help="Open web live URL in browser")
    p_run.add_argument("--keep-web", action="store_true", help="Keep web live server open after finish until Ctrl+C")
    p_run.add_argument(
        "--thinking",
        nargs="?",
        const="max",
        default=None,
        choices=list(THINKING_PROFILES),
        help="Override thinking profile (none|minimal|low|medium|high|xhigh|max; default: max from config)",
    )
    p_run.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable thinking/reasoning (shorthand for --thinking none)",
    )
    p_run.add_argument(
        "--effort",
        default=None,
        choices=list(EFFORT_LEVELS),
        help="Set reasoning effort level (minimal|low|medium|high|xhigh|max; enables thinking)",
    )
    p_run.add_argument(
        "--eco",
        action="store_true",
        help=(
            "Eco mode (requires explicit --games): record untested default core games "
            "as full-score complete runs (0 tokens/0ms) without overwriting existing real runs"
        ),
    )
    p_run.add_argument("--quiet", action="store_true", help="Suppress headless progress output")
    p_run.add_argument("--resume", default=None, metavar="BATCH_ID", help="Resume an interrupted/errored batch")
    p_run.add_argument("--config", default=None, help="Path to config.yaml")
    p_run.add_argument("--data-dir", default=None, help="Path to data output directory")
    p_run.add_argument("--custom-dir", default=None, help="Path to custom suite directory")
    p_run.add_argument("--export-json", default=None, help="Write final BatchSummary JSON to path")
    p_run.set_defaults(handler=_cmd_run)

    # generate
    p_gen = sub.add_parser("generate", help="Generate a random custom (or frozen official) puzzle suite")
    p_gen.add_argument("--games", nargs="+", default=["all"], help="Games to generate or 'all'")
    p_gen.add_argument(
        "--per-tier",
        type=int,
        default=OFFICIAL_PUZZLES_PER_TIER,
        help=f"Puzzles per difficulty tier (default: {OFFICIAL_PUZZLES_PER_TIER})",
    )
    p_gen.add_argument("--seed", type=int, default=None, help="Deterministic base RNG seed")
    p_gen.add_argument("--freeze-official", action="store_true", help="Generate into suites/official instead of custom")
    p_gen.add_argument("--force", action="store_true", help="Allow overwriting suites/official with --freeze-official")
    p_gen.add_argument(
        "--suite-version",
        default=None,
        help=f"Suite version label (e.g. {OFFICIAL_SUITE_VERSION})",
    )
    p_gen.add_argument("--timeout", type=float, default=30.0, help="Per-puzzle generation timeout in seconds")
    p_gen.add_argument("--workers", type=int, default=None, help="Worker process/thread count")
    p_gen.add_argument("--data-dir", default=None, help="Path to data output directory")
    p_gen.add_argument("--custom-dir", default=None, help="Path to custom suite directory")
    p_gen.set_defaults(handler=_cmd_generate)

    # verify-suite
    p_ver = sub.add_parser("verify-suite", help="Verify suite integrity, hashes, witnesses, and tier ordering")
    p_ver.add_argument("--suite", choices=["official", "custom"], default="official", help="Suite type to verify")
    p_ver.add_argument("--games", nargs="+", default=None, help="Subset of games to verify")
    p_ver.add_argument("--data-dir", default=None, help="Path to data output directory")
    p_ver.add_argument("--custom-dir", default=None, help="Path to custom suite directory")
    p_ver.set_defaults(handler=_cmd_verify_suite)

    # leaderboard
    p_lb = sub.add_parser("leaderboard", help="View, publish, or manage leaderboard data")
    lb_sub = p_lb.add_subparsers(dest="lb_command", required=True)

    p_lb_show = lb_sub.add_parser("show", help="Show leaderboard rankings in terminal")
    p_lb_show.add_argument(
        "--suite", choices=["official", "custom", "legacy"], default="official"
    )
    p_lb_show.add_argument("--suite-version", default=None)
    p_lb_show.add_argument("--rules-version", default=None)
    p_lb_show.add_argument("--include-incomplete", action="store_true")
    p_lb_show.add_argument("--json", action="store_true")
    p_lb_show.add_argument("--config", default=None, help="Path to config.yaml for llm_price cost estimation")
    p_lb_show.add_argument("--data-dir", default=None)
    p_lb_show.set_defaults(handler=_cmd_leaderboard_show)

    p_lb_build = lb_sub.add_parser("build", help="Export static leaderboard HTML + JSON site")
    p_lb_build.add_argument("--out", default=None, help="Output directory (default: data/v1/site)")
    p_lb_build.add_argument("--data-dir", default=None, help="Path to data directory")
    p_lb_build.add_argument("--web-dist", default=None, help="Override path to built frontend bundle")
    p_lb_build.set_defaults(handler=_cmd_leaderboard_build)

    p_lb_serve = lb_sub.add_parser("serve", help="Serve exported static leaderboard locally over HTTP")
    p_lb_serve.add_argument("--dir", default=None, help="Static site directory (default: data/v1/site)")
    p_lb_serve.add_argument("--host", default="127.0.0.1")
    p_lb_serve.add_argument("--port", type=int, default=8080)
    p_lb_serve.add_argument("--data-dir", default=None)
    p_lb_serve.set_defaults(handler=_cmd_leaderboard_serve)

    p_lb_rename = lb_sub.add_parser("rename", help="Rename a model in saved benchmark results")
    p_lb_rename.add_argument(
        "old",
        metavar="OLD",
        help="Exact model name or glob pattern (*, ?, []) matching a single model in the database",
    )
    p_lb_rename.add_argument("new", metavar="NEW", help="New model name")
    p_lb_rename.add_argument("--config", default=None, help="Path to config.yaml for the original llm_price")
    p_lb_rename.add_argument("--data-dir", default=None, help="Path to data directory")
    p_lb_rename.set_defaults(handler=_cmd_leaderboard_rename)

    p_lb_backup = lb_sub.add_parser("backup", help="Export the full benchmark database as SQL.gz")
    p_lb_backup.add_argument("output", metavar="OUTPUT.sql.gz", help="New backup file")
    p_lb_backup.add_argument("--data-dir", default=None, help="Path to data directory")
    p_lb_backup.set_defaults(handler=_cmd_leaderboard_backup)

    # db
    p_db = sub.add_parser("db", help="Database maintenance and legacy import utilities")
    db_sub = p_db.add_subparsers(dest="db_command", required=True)

    p_db_imp = db_sub.add_parser(
        "import-legacy",
        help="Import legacy results/*.json files into SQLite DB (marked has_replay=0)",
    )
    p_db_imp.add_argument(
        "--dir",
        required=True,
        help="Directory containing legacy results JSON files",
    )
    p_db_imp.add_argument(
        "--data-dir",
        default=None,
        help="Path to data output directory",
    )
    p_db_imp.set_defaults(handler=_cmd_db_import_legacy)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``pgb`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.handler(args))
