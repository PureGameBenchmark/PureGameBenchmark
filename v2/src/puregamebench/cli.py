"""Pure WitnessBench (v2) `pgb` command-line interface for PureGameBenchmark."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
import copy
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
from dataclasses import asdict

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
from puregamebench.core.paths import RuntimePaths, resolve_paths
from puregamebench.core.protocol import (
    OPT_IN_ONLY_GAMES,
    GamePlugin,
    PuzzleSpec,
)
from puregamebench.core.registry import GameRegistry
from puregamebench.display import (
    HeadlessDisplay,
    TUI,
    WebLiveServer,
    ensure_websockets_available,
    parse_display_modes,
)
from puregamebench.storage.db import (
    BenchmarkDB,
    agent_label_for_llm_type,
    backup_database,
    check_resume_suite_mismatch,
    empty_v2_leaderboard,
    rename_model,
)
from puregamebench.storage.exporter import export_static_site, serve_static_site
from puregamebench.suites.generator import generate_suite
from puregamebench.suites.loader import load_suite, verify_suite
from puregamebench.v2.adapters import V2GameAdapter, verify_v2_witness_replay
from puregamebench.v2.baselines import (
    compute_ref_steps,
    load_v2_ref_steps,
    lookup_ref_steps,
    verify_v2_ref_steps,
)
from puregamebench.v2.protocol import (
    V2_LEVELS_PER_GAME,
    V2_LEVEL_WALL_CLOCK_CAP,
    V2_MAX_OUTPUT_TOKENS,
    V2_MAX_REFLECTIONS_PER_EPISODE,
    V2_MAX_STEPS_PER_LEVEL,
    V2_PLAN_CAP,
    V2_RULES_VERSION,
    V2_SUITE_VERSION,
    V2_TIER_LADDER,
    oae_weight_sum,
)
from puregamebench.v2.runner import V2EpisodeTask, run_v2_batch

_resume_suite_mismatch = check_resume_suite_mismatch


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


def _render_v2_leaderboard_table(entries: Sequence[dict[str, Any]], *, levels_total: int = 36) -> str:
    if not entries:
        return "No v2 results yet."
    header = (
        f"{'Rank':>4}  {'Agent':<6} {'Model':<28} {'Think':<8} "
        f"{'OAE (0-100)':>16}  {'Levels':>9}  {'Steps':>7}  {'Refl':>6}  {'Tokens':>9}"
    )
    lines = [header, "-" * len(header)]
    for idx, e in enumerate(entries, start=1):
        score = float(e.get("oae_score", e.get("weighted_score", 0.0)))
        std = e.get("oae_std")
        seeds_n = int(e.get("seeds_count", 1) or 1)
        score_str = f"{score:.2f}±{float(std):.2f} (n={seeds_n})" if std is not None and seeds_n > 1 else f"{score:.2f}"
        passed = float(e.get("passed_count", 0))
        passed_str = f"{passed:.0f}" if passed.is_integer() else f"{passed:.1f}"
        row_total = float(e.get("total_count", levels_total) or levels_total)
        total_str = f"{row_total:.0f}" if row_total.is_integer() else f"{row_total:.1f}"
        lines.append(
            f"{int(e.get('rank', idx)):>4}  {str(e.get('agent') or 'PGB'):<6} "
            f"{str(e['model']):<28} {str(e.get('thinking') or 'none'):<8} "
            f"{score_str:>16}  {passed_str + '/' + total_str:>9}  "
            f"{int(e.get('total_steps', 0)):>7}  {int(e.get('reflection_calls', 0)):>6}  "
            f"{int(e.get('total_tokens', 0)):>9}"
        )
    return "\n".join(lines)


def _render_v2_opt_in_breakdown(entries: Sequence[dict[str, Any]]) -> str:
    lines: list[str] = []
    for e in entries:
        games_map = e.get("games") or {}
        if not isinstance(games_map, dict) or not games_map:
            continue
        parts: list[str] = []
        for gid in sorted(games_map):
            g = games_map[gid]
            g_score = float(g.get("oae_score", g.get("weighted_score", 0.0)))
            g_passed = float(g.get("passed_count", 0))
            g_total = float(g.get("total_count", 3) or 3)
            gp = f"{g_passed:.0f}" if g_passed.is_integer() else f"{g_passed:.1f}"
            gt = f"{g_total:.0f}" if g_total.is_integer() else f"{g_total:.1f}"
            parts.append(f"{gid}:{g_score:.1f}({gp}/{gt})")
        lines.append(f"  {e['model']} [{e.get('thinking') or 'none'}]: " + ", ".join(parts))
    return "\n".join(lines)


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


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _cmd_list_games(args: argparse.Namespace) -> int:
    registry = _build_registry()
    plugins = registry.list_all()
    paths = resolve_paths()
    try:
        loaded = load_suite("official", paths, verify_hash=True)
        ref_data, _ = load_v2_ref_steps(paths.official_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error loading official suite: {exc}", file=sys.stderr)
        return 1

    budgets = {
        "max_steps_per_level": V2_MAX_STEPS_PER_LEVEL,
        "max_reflections_per_episode": V2_MAX_REFLECTIONS_PER_EPISODE,
        "plan_cap": V2_PLAN_CAP,
        "level_wall_clock_cap_sec": V2_LEVEL_WALL_CLOCK_CAP,
        "max_output_tokens": V2_MAX_OUTPUT_TOKENS,
    }
    rows: list[dict[str, Any]] = []
    for p in plugins:
        gid = p.meta.id
        pool = "opt-in" if gid in OPT_IN_ONLY_GAMES else "core"
        levels_info: list[dict[str, Any]] = []
        for idx, puz in enumerate(loaded.puzzles_by_game.get(gid, ()), start=1):
            s_opt = lookup_ref_steps(ref_data, gid, puz.id)
            levels_info.append({"index": idx, "level_id": puz.id, "ref_steps": s_opt})
        rows.append(
            {
                "id": gid,
                "name": p.meta.name,
                "pool": pool,
                "has_hidden_state": p.meta.has_hidden_state,
                "rules_version": V2_RULES_VERSION,
                "budgets": budgets,
                "levels": levels_info,
            }
        )
    if getattr(args, "json", False):
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    print(
        f"PureGameBenchmark v2 (WitnessBench OAE · {V2_SUITE_VERSION} · "
        f"{V2_MAX_STEPS_PER_LEVEL} steps/lvl · {V2_MAX_REFLECTIONS_PER_EPISODE} refl/ep · "
        f"{V2_PLAN_CAP} steps/plan · {V2_LEVEL_WALL_CLOCK_CAP}s/lvl · <={V2_MAX_OUTPUT_TOKENS} out/turn)"
    )
    print(f"{'ID':<14} {'Pool':<7} {'Hidden':<6} {'Ladder Levels L1..L3 [E/M/H] (S_opt)'}")
    print("-" * 96)
    for row in rows:
        lvls = ", ".join(
            f"L{lv['index']}:{lv['level_id']}({lv['ref_steps']})"
            for lv in row["levels"]
        )
        print(
            f"{row['id']:<14} {row['pool']:<7} {'yes' if row['has_hidden_state'] else 'no':<6} {lvls}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    tier_filter: str | None = None
    if args.tier is not None:
        tier_filter = args.tier.strip().lower()
        if tier_filter not in V2_TIER_LADDER:
            print(
                f"Error: --tier must be one of {', '.join(V2_TIER_LADDER)}; got {args.tier!r}.",
                file=sys.stderr,
            )
            return 2
    if getattr(args, "game_opt", None):
        print(
            "Error: --game-opt is not supported in v2 (fixed 3-level easy/medium/hard suite).",
            file=sys.stderr,
        )
        return 2
    raw_seeds = getattr(args, "seeds", None)
    seeds = 1 if raw_seeds is None else int(raw_seeds)
    if seeds < 1:
        print(f"Error: --seeds must be >= 1, got {seeds}.", file=sys.stderr)
        return 2

    try:
        display_modes = parse_display_modes(args.display)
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
        saved_level_ids: dict[str, set[str]] = {}
        batch_row: dict[str, Any] | None = None
        orig_saved_games: list[str] = []
        orig_saved_models: list[dict[str, Any]] = []
        orig_saved_seeds = seeds
        if args.resume:
            batch_id = str(args.resume)
            batch_row = db.get_batch(batch_id)
            if batch_row is None:
                print(
                    f"Error: resume batch not found in database: {batch_id!r}",
                    file=sys.stderr,
                )
                return 1
            harness_err = db.check_batch_harness(batch_id, expected_cli=False)
            if harness_err:
                print(
                    f"Error: cannot resume batch {batch_id!r}: {harness_err}",
                    file=sys.stderr,
                )
                return 1
            if args.suite is None:
                suite_type = str(batch_row["suite_type"])
            orig_saved_games = [str(g) for g in json.loads(batch_row.get("games_json") or "[]")]
            orig_saved_models = list(json.loads(batch_row.get("models_json") or "[]"))
            if not requested_games:
                requested_games = list(orig_saved_games)
            raw_cli = batch_row.get("cli_args_json")
            if isinstance(raw_cli, str) and raw_cli.strip():
                try:
                    parsed_cli = json.loads(raw_cli)
                except json.JSONDecodeError:
                    parsed_cli = None
                if isinstance(parsed_cli, dict):
                    if parsed_cli.get("seeds"):
                        orig_saved_seeds = max(1, int(parsed_cli["seeds"]))
                        if raw_seeds is None:
                            seeds = orig_saved_seeds
                    if isinstance(parsed_cli.get("level_ids_by_game"), dict) and args.levels is None:
                        saved_level_ids = {
                            str(gid): {str(lid) for lid in ids}
                            for gid, ids in parsed_cli["level_ids_by_game"].items()
                            if isinstance(ids, list) and ids
                        }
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
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            batch_id = f"v2_{ts}_{uuid.uuid4().hex[:8]}"

        if not models:
            print(f"Error: no models matched in {paths.config_path}.", file=sys.stderr)
            return 1

        seen_identities: set[tuple[str, str, str]] = set()
        for m in models:
            ident = (m.llm_model, m.thinking, agent_label_for_llm_type(m.llm_type))
            if ident in seen_identities:
                print(
                    f"Error: duplicate model/thinking/agent entry in single v2 batch: {ident}. "
                    "Remove duplicate entries or override --thinking so DB rows stay distinct.",
                    file=sys.stderr,
                )
                return 2
            seen_identities.add(ident)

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

        if args.resume and batch_row is not None:
            mismatch = _resume_suite_mismatch(db, batch_id, batch_row, loaded_suite)
            if mismatch:
                print(
                    f"Error: cannot resume batch {batch_id!r}: {mismatch}.",
                    file=sys.stderr,
                )
                return 1

        manifest_hash = loaded_suite.manifest_hash
        ref_data: dict[str, Any] = {}
        if suite_type == "official":
            try:
                ref_data, _ = load_v2_ref_steps(paths.official_dir)
            except (FileNotFoundError, ValueError) as exc:
                print(f"Error loading v2_ref_steps.json: {exc}", file=sys.stderr)
                return 1
            if args.resume:
                for prior_run in db.query_all_runs(batch_id=batch_id):
                    prior_mh = str(prior_run.get("suite_manifest_hash") or "")
                    if prior_mh and prior_mh != manifest_hash:
                        print(
                            f"Error: cannot resume batch {batch_id!r}: v2 manifest hash mismatch "
                            f"({prior_mh[:12]} != {manifest_hash[:12]}).",
                            file=sys.stderr,
                        )
                        return 1

        effective_suite_version = V2_SUITE_VERSION if suite_type == "official" else loaded_suite.suite_version

        registry = _build_registry()
        selected_games: list[tuple[GamePlugin, list[tuple[int, PuzzleSpec]], dict[int, int], int, bool]] = []
        level_ids_by_game: dict[str, list[str]] = {}
        for gid, puzzles in loaded_suite.puzzles_by_game.items():
            if exclude_opt_in and gid in OPT_IN_ONLY_GAMES:
                continue
            try:
                plugin = registry.get(gid)
            except KeyError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            level_list = list(puzzles)
            if not level_list:
                continue
            weight_sum = oae_weight_sum(len(level_list))
            indexed = list(enumerate(level_list, start=1))
            if tier_filter is not None:
                indexed = [(idx, p) for idx, p in indexed if p.tier == tier_filter]
            eff_filter = levels_filter if levels_filter is not None else saved_level_ids.get(gid)
            if eff_filter is not None:
                indexed = [(idx, p) for idx, p in indexed if p.id in eff_filter]
            if not indexed:
                continue
            ref_map: dict[int, int] = {}
            for idx, puz in indexed:
                if suite_type == "official":
                    ref_map[idx] = lookup_ref_steps(ref_data, gid, puz.id)
                else:
                    s_opt, _ = compute_ref_steps(plugin, puz)
                    ref_map[idx] = s_opt
            is_subset = len(indexed) != len(level_list)
            selected_games.append((plugin, indexed, ref_map, weight_sum, is_subset))
            level_ids_by_game[gid] = [p.id for _, p in indexed]

        if not selected_games:
            print("Error: no v2 puzzles matched the requested filters.", file=sys.stderr)
            return 1

        tasks: list[V2EpisodeTask] = []
        for m in models:
            for plugin, indexed, ref_map, weight_sum, is_subset in selected_games:
                gid = plugin.meta.id
                g_hash = loaded_suite.game_file_hashes.get(gid, "")
                for seed in range(seeds):
                    resume_ckpt = None
                    resume_run_id = None
                    if args.resume:
                        prior = db.get_v2_resume_state(
                            batch_id,
                            model=m.llm_model,
                            thinking=m.thinking,
                            llm_type=m.llm_type,
                            game_id=gid,
                            seed=seed,
                        )
                        if prior is not None and int(prior.get("is_complete") or 0) == 1:
                            continue
                        if prior is not None:
                            resume_ckpt = prior.get("checkpoint")
                            resume_run_id = str(prior["run_id"])
                    tasks.append(
                        V2EpisodeTask(
                            game_id=gid,
                            puzzles=[p for _, p in indexed],
                            ref_steps_by_level=ref_map,
                            model_name=m.llm_model,
                            thinking=m.thinking,
                            llm_type=m.llm_type,
                            seed=seed,
                            level_indices=[idx for idx, _ in indexed],
                            weight_sum=weight_sum,
                            is_subset=is_subset,
                            suite_manifest_hash=manifest_hash,
                            game_file_hash=g_hash,
                            resume_checkpoint=resume_ckpt,
                            run_id=resume_run_id,
                            model_cfg=m,
                        )
                    )

        def _compute_batch_status(*, interrupted_now: bool, errored_now: bool) -> str:
            if interrupted_now:
                return "interrupted"
            if errored_now:
                return "failed"
            all_runs = db.query_all_runs(batch_id=batch_id)
            by_key: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
            for r in all_runs:
                k = (
                    str(r["model"]),
                    str(r.get("thinking") or "none"),
                    agent_label_for_llm_type(r.get("llm_type")),
                    str(r["game_id"]),
                    int(r.get("seed", 0)),
                )
                by_key.setdefault(k, r)
            latest_runs = list(by_key.values())
            if any(
                str(r.get("stop_reason") or "") == "api_error"
                or str(r.get("status") or "") == "failed"
                for r in latest_runs
            ):
                return "failed"
            if any(str(r.get("stop_reason") or "") == "interrupted" for r in latest_runs):
                return "interrupted"
            if args.resume and orig_saved_games and orig_saved_models:
                for sm in orig_saved_models:
                    for g in orig_saved_games:
                        for s in range(orig_saved_seeds):
                            k = (
                                str(sm.get("model") or ""),
                                str(sm.get("thinking") or "none"),
                                agent_label_for_llm_type(sm.get("llm_type")),
                                g,
                                s,
                            )
                            rec = by_key.get(k)
                            if rec is None or (
                                int(rec.get("is_complete") or 0) != 1
                                and str(rec.get("status") or "") != "complete"
                            ):
                                return "interrupted"
            return "complete"

        def _mark_batch_running() -> None:
            if not args.resume:
                db.upsert_batch(
                    batch_id,
                    suite_type=suite_type,
                    suite_id=loaded_suite.suite_id,
                    games=[plugin.meta.id for plugin, *_ in selected_games],
                    models=[
                        {
                            "model": m.llm_model,
                            "thinking": m.thinking,
                            "llm_type": m.llm_type,
                            "llm_prov": m.llm_prov,
                        }
                        for m in models
                    ],
                    status="running",
                    cli_args={
                        "seeds": seeds,
                        "level_ids_by_game": level_ids_by_game,
                    },
                )
            else:
                db.upsert_batch(batch_id, status="running")

        if not tasks:
            _mark_batch_running()
            db.upsert_batch(
                batch_id,
                status=_compute_batch_status(interrupted_now=False, errored_now=False),
            )
            return 0

        concurrency = _resolve_run_concurrency(args.concurrency, display_modes)

        stop_event = threading.Event()
        is_main = threading.current_thread() is threading.main_thread()
        prev_sigint = signal.getsignal(signal.SIGINT) if is_main else None

        def _handle_sigint(_signum: int, _frame: Any) -> None:
            if not stop_event.is_set():
                stop_event.set()

        if is_main:
            signal.signal(signal.SIGINT, _handle_sigint)

        sink = db.as_v2_sink(
            suite_type=suite_type,
            suite_id=loaded_suite.suite_id,
            suite_version=effective_suite_version,
            game_file_hashes=loaded_suite.game_file_hashes,
        )
        event_bus = EventBus()
        tui_active = "tui" in display_modes
        results = []
        run_error: BaseException | None = None
        web_server: WebLiveServer | None = None
        batch_marked_running = False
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
                _mark_batch_running()
                batch_marked_running = True
                try:
                    with ExitStack() as fg_stack:
                        if tui_active:
                            fg_stack.enter_context(
                                TUI(event_bus, web_url=(web_server.url if web_server else None))
                            )
                        else:
                            fg_stack.enter_context(
                                HeadlessDisplay(event_bus, quiet=args.quiet, print_podium=False)
                            )
                        results = run_v2_batch(
                            tasks,
                            batch_id=batch_id,
                            data_dir=paths.data_dir,
                            adapter_factory=lambda p: V2GameAdapter(registry.get(p.game_id), p),
                            llm_client_factory=lambda t: LLMClient(t.model_cfg),
                            concurrency=concurrency,
                            sink=sink,
                            event_bus=event_bus,
                            stop_event=stop_event,
                        )
                        if web_server is not None:
                            web_server.wait_for_batch_finished(timeout=2.0)
                except KeyboardInterrupt:
                    stop_event.set()
                except BaseException as exc:  # noqa: BLE001
                    run_error = exc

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
            if batch_marked_running:
                interrupted = any(r.stop_reason == "interrupted" for r in results) or stop_event.is_set()
                errored = (run_error is not None) or any(r.stop_reason == "api_error" for r in results)
                final_status = _compute_batch_status(interrupted_now=interrupted, errored_now=errored)
                db.upsert_batch(batch_id, status=final_status)
                db.flush()

        if run_error is not None:
            print(
                f"Error during benchmark run: {run_error}\n"
                f"Session ID: {batch_id}\n"
                f"Resume with: python run.py run --resume {batch_id}",
                file=sys.stderr,
            )
            return 1

        if args.export_json:
            Path(args.export_json).write_text(
                json.dumps(
                    {
                        "batch_id": batch_id,
                        "benchmark_version": 2,
                        "status": final_status,
                        "episodes": [asdict(r) for r in results],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        if interrupted:
            print(
                f"Interrupted. Session ID: {batch_id}\n"
                f"Resume with: python run.py run --resume {batch_id}",
                file=sys.stderr,
            )
            return 130
        if errored:
            print(
                f"Warning: one or more episodes ended with api_error. Session ID: {batch_id}\n"
                f"Resume with: python run.py run --resume {batch_id}",
                file=sys.stderr,
            )
            return 1
        return 0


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
        V2_SUITE_VERSION if suite_type == "official" else "custom"
    )

    try:
        out_dir = generate_suite(
            registry=registry,
            target_dir=target_dir,
            suite_type=suite_type,  # type: ignore[arg-type]
            games=games,
            per_game=V2_LEVELS_PER_GAME,
            seed=args.seed,
            suite_version=suite_version,
            per_puzzle_timeout_sec=args.timeout,
            max_workers=args.workers,
            allow_official_overwrite=args.force,
        )
    except (PermissionError, ValueError, KeyError, TimeoutError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    total = len(games) * V2_LEVELS_PER_GAME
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
    v2_level_count = 0
    if not errors and args.suite == "official":
        try:
            ref_data, _ = load_v2_ref_steps(paths.official_dir)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        errors.extend(
            verify_v2_ref_steps(
                loaded,
                ref_data,
                check_extra_games=(not requested),
                registry=registry,
            )
        )
        if not errors:
            for gid, puzzles in sorted(loaded.puzzles_by_game.items()):
                plugin = registry.get(gid)
                ref_levels = {
                    str(item["level_id"]): item
                    for item in ref_data.get("games", {}).get(gid, {}).get("levels", [])
                    if isinstance(item, dict)
                }
                for puz in puzzles:
                    v2_level_count += 1
                    err, steps_used = verify_v2_witness_replay(plugin, puz)
                    if err is not None:
                        errors.append(err)
                        continue
                    meta = ref_levels.get(puz.id)
                    if (
                        meta is not None
                        and meta.get("ref_method") == "witness_steps"
                        and steps_used != meta.get("ref_steps")
                    ):
                        errors.append(
                            f"[{gid}:{puz.id}] witness steps_used={steps_used} != ref_steps={meta.get('ref_steps')}"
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
    if args.suite == "official":
        print(
            f"Verified official v2 suite ({loaded.suite_id}): "
            f"{len(loaded.puzzles_by_game)} game(s), {v2_level_count} ladder levels OK."
        )
    else:
        print(
            f"Verified {args.suite} suite ({loaded.suite_id}): "
            f"{len(loaded.puzzles_by_game)} game(s), {total_puzzles} puzzles OK."
        )
    return 0


def _cmd_leaderboard_show(args: argparse.Namespace) -> int:
    paths = resolve_paths(config=getattr(args, "config", None), data_dir=args.data_dir)
    price_map = _load_optional_price_map(paths.config_path)
    if not paths.db_path.is_file():
        result = empty_v2_leaderboard(
            suite_version=args.suite_version,
            rules_version=args.rules_version or V2_RULES_VERSION,
            suite_type=args.suite,
        )
    else:
        with BenchmarkDB(paths.db_path) as db:
            price_map.update(db.query_renamed_model_prices())
            _fill_saved_batch_prices(db, price_map)
            result = db.query_v2_leaderboard(
                suite_version=args.suite_version,
                rules_version=args.rules_version or V2_RULES_VERSION,
                suite_type=args.suite,
                include_incomplete=bool(args.include_incomplete),
            )
    result["suite"] = args.suite
    result["active_suite_version"] = V2_SUITE_VERSION
    result["active_rules_version"] = V2_RULES_VERSION
    _attach_cost_fields(result.get("leaderboard", []), price_map)
    _attach_cost_fields(result.get("partial_leaderboard", []), price_map)
    _attach_cost_fields(result.get("opt_in_leaderboard", []), price_map)
    for grp in result.get("groups", []):
        _attach_cost_fields(grp.get("leaderboard", []), price_map)
        _attach_cost_fields(grp.get("partial_leaderboard", []), price_map)
        _attach_cost_fields(grp.get("opt_in_leaderboard", []), price_map)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    entries = result.get("leaderboard", [])
    partial = result.get("partial_leaderboard", [])
    opt_in = result.get("opt_in_leaderboard", [])
    label = "Custom" if args.suite == "custom" else "Official"
    suffix = " (including incomplete)" if args.include_incomplete else ""
    print(f"{label} v2 OAE Leaderboard{suffix} ({V2_SUITE_VERSION} · rules {V2_RULES_VERSION})")
    print(_render_v2_leaderboard_table(entries, levels_total=36))
    if partial:
        print("\nPartial core coverage (not ranked on full 12-core board):")
        print(_render_v2_leaderboard_table(partial, levels_total=36))
    if opt_in:
        print("\nOpt-In games (10 games, separate from 12-core mean):")
        print(_render_v2_leaderboard_table(opt_in, levels_total=30))
        breakdown = _render_v2_opt_in_breakdown(opt_in)
        if breakdown:
            print("Opt-In per-game OAE (passed/total):")
            print(breakdown)
    return 0


def _cmd_leaderboard_build(args: argparse.Namespace) -> int:
    paths = resolve_paths(data_dir=args.data_dir)
    out_dir = Path(args.out).expanduser().resolve() if args.out else paths.site_dir
    web_dist = (
        Path(args.web_dist).expanduser().resolve()
        if args.web_dist
        else paths.web_dist_dir
    )
    try:
        if paths.db_path.is_file():
            with BenchmarkDB(paths.db_path) as db:
                exported = export_static_site(
                    db,
                    paths.replays_dir,
                    web_dist,
                    out_dir,
                    active_suite_version=V2_SUITE_VERSION,
                )
        else:
            exported = export_static_site(
                None,
                paths.replays_dir,
                web_dist,
                out_dir,
                active_suite_version=V2_SUITE_VERSION,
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


# ---------------------------------------------------------------------------
# Argument parser construction
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``pgb`` CLI argument parser for PureGameBenchmark v2."""
    parser = argparse.ArgumentParser(
        prog="pgb",
        description="PureGameBenchmark v2 (WitnessBench OAE) — implicit-rule LLM benchmark across 22 games.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list-games
    p_list = sub.add_parser("list-games", help="List registered games and v2 budgets")
    p_list.add_argument("--json", action="store_true", help="Output game metadata as JSON")
    p_list.set_defaults(handler=_cmd_list_games)

    # run
    p_run = sub.add_parser("run", help="Run WitnessBench v2 LLM benchmark evaluation")
    p_run.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Independent trial count per (model, game) (default: 1; restored from batch on --resume)",
    )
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
    p_run.add_argument("--tier", default=None, help="Difficulty tier filter (easy | medium | hard)")
    p_run.add_argument("--levels", nargs="+", default=None, help="Level IDs to run (comma/space separated)")
    p_run.add_argument("--game-opt", action="append", default=[], help="Unsupported in v2 (rejected explicitly)")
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
    p_run.add_argument("--quiet", action="store_true", help="Suppress headless progress output")
    p_run.add_argument("--resume", default=None, metavar="BATCH_ID", help="Resume an interrupted/errored API batch")
    p_run.add_argument("--config", default=None, help="Path to config.yaml")
    p_run.add_argument("--data-dir", default=None, help="Path to data output directory")
    p_run.add_argument("--custom-dir", default=None, help="Path to custom suite directory")
    p_run.add_argument("--export-json", default=None, help="Write final episode summary JSON to path")
    p_run.set_defaults(handler=_cmd_run)

    # generate
    p_gen = sub.add_parser("generate", help="Generate a 3-level hard custom (or frozen official) puzzle suite")
    p_gen.add_argument("--games", nargs="+", default=["all"], help="Games to generate or 'all'")
    p_gen.add_argument("--seed", type=int, default=None, help="Deterministic base RNG seed")
    p_gen.add_argument("--freeze-official", action="store_true", help="Generate into suites/official instead of custom")
    p_gen.add_argument("--force", action="store_true", help="Allow overwriting suites/official with --freeze-official")
    p_gen.add_argument(
        "--suite-version",
        default=None,
        help=f"Suite version label (e.g. {V2_SUITE_VERSION})",
    )
    p_gen.add_argument("--timeout", type=float, default=30.0, help="Per-puzzle generation timeout in seconds")
    p_gen.add_argument("--workers", type=int, default=None, help="Worker process/thread count")
    p_gen.add_argument("--data-dir", default=None, help="Path to data output directory")
    p_gen.add_argument("--custom-dir", default=None, help="Path to custom suite directory")
    p_gen.set_defaults(handler=_cmd_generate)

    # verify-suite
    p_ver = sub.add_parser("verify-suite", help="Verify v2 suite integrity, raw order, hashes, witnesses, and ref steps")
    p_ver.add_argument("--suite", choices=["official", "custom"], default="official", help="Suite type to verify")
    p_ver.add_argument("--games", nargs="+", default=None, help="Subset of games to verify")
    p_ver.add_argument("--data-dir", default=None, help="Path to data output directory")
    p_ver.add_argument("--custom-dir", default=None, help="Path to custom suite directory")
    p_ver.set_defaults(handler=_cmd_verify_suite)

    # leaderboard
    p_lb = sub.add_parser("leaderboard", help="View, publish, or manage v2 leaderboard data")
    lb_sub = p_lb.add_subparsers(dest="lb_command", required=True)

    p_lb_show = lb_sub.add_parser("show", help="Show v2 OAE leaderboard rankings in terminal")
    p_lb_show.add_argument("--suite", choices=["official", "custom"], default="official")
    p_lb_show.add_argument("--suite-version", default=None)
    p_lb_show.add_argument("--rules-version", default=None)
    p_lb_show.add_argument("--include-incomplete", action="store_true")
    p_lb_show.add_argument("--json", action="store_true")
    p_lb_show.add_argument("--config", default=None, help="Path to config.yaml for llm_price cost estimation")
    p_lb_show.add_argument("--data-dir", default=None)
    p_lb_show.set_defaults(handler=_cmd_leaderboard_show)

    p_lb_build = lb_sub.add_parser("build", help="Export static v2 leaderboard HTML + JSON site")
    p_lb_build.add_argument("--out", default=None, help="Output directory (default: data/v2/site)")
    p_lb_build.add_argument("--data-dir", default=None, help="Path to data directory")
    p_lb_build.add_argument("--web-dist", default=None, help="Override path to built frontend bundle")
    p_lb_build.set_defaults(handler=_cmd_leaderboard_build)

    p_lb_serve = lb_sub.add_parser("serve", help="Serve exported static v2 leaderboard locally over HTTP")
    p_lb_serve.add_argument("--dir", default=None, help="Static site directory (default: data/v2/site)")
    p_lb_serve.add_argument("--host", default="127.0.0.1")
    p_lb_serve.add_argument("--port", type=int, default=8080)
    p_lb_serve.add_argument("--data-dir", default=None)
    p_lb_serve.set_defaults(handler=_cmd_leaderboard_serve)

    p_lb_rename = lb_sub.add_parser("rename", help="Rename a model in saved v2 benchmark results")
    p_lb_rename.add_argument(
        "old",
        metavar="OLD",
        help="Exact model name or glob pattern (*, ?, []) matching a single model in the database",
    )
    p_lb_rename.add_argument("new", metavar="NEW", help="New model name")
    p_lb_rename.add_argument("--config", default=None, help="Path to config.yaml for the original llm_price")
    p_lb_rename.add_argument("--data-dir", default=None, help="Path to data directory")
    p_lb_rename.set_defaults(handler=_cmd_leaderboard_rename)

    p_lb_backup = lb_sub.add_parser("backup", help="Export the full v2 benchmark database as SQL.gz")
    p_lb_backup.add_argument("output", metavar="OUTPUT.sql.gz", help="New backup file")
    p_lb_backup.add_argument("--data-dir", default=None, help="Path to data directory")
    p_lb_backup.set_defaults(handler=_cmd_leaderboard_backup)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``pgb`` CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.handler(args))
