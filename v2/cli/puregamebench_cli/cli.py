"""Command-line interface for PureGameBenchmarkCli (WitnessBench v2 MCP evaluator)."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import signal
import sys
import threading
from typing import Any
import webbrowser

from yaml import YAMLError

from puregamebench.core.config import build_model_price_map, load_models
from puregamebench.core.events import EventBus
from puregamebench.core.paths import RuntimePaths, resolve_paths
from puregamebench.core.protocol import (
    OPT_IN_ONLY_GAMES,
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
from puregamebench.storage.db import BenchmarkDB, check_resume_suite_mismatch
from puregamebench.suites.loader import LoadedSuite, load_suite
from puregamebench.v2.baselines import (
    compute_ref_steps,
    load_v2_ref_steps,
    lookup_ref_steps,
)
from puregamebench.v2.protocol import V2_MAX_STEPS_PER_LEVEL

from puregamebench_cli.backends.base import CliBackend
from puregamebench_cli.backends.claude_code import ClaudeCodeBackend
from puregamebench_cli.backends.codex import CodexBackend
from puregamebench_cli.models import (
    LLM_TYPE_CLAUDE_CODE,
    LLM_TYPE_CODEX,
    VALID_EFFORTS,
    BackendName,
    CliTarget,
    parse_target_spec,
)
from puregamebench_cli.orchestrator import CliBatchSummary, CliOrchestrator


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


def select_suite_games(
    *,
    suite: LoadedSuite,
    registry: GameRegistry,
    requested_games: Sequence[str],
    is_resume: bool,
    levels_filter: set[str] | None,
    resume_level_ids: Mapping[str, set[str]],
) -> tuple[
    dict[str, tuple[GamePlugin, list[PuzzleSpec], list[int]]],
    list[str],
]:
    """Select games/puzzles from ``suite`` while preserving original 1-based level indices."""
    exclude_opt_in = (not is_resume) and (not requested_games)
    selected: dict[str, tuple[GamePlugin, list[PuzzleSpec], list[int]]] = {}
    skipped_opt_in: list[str] = []

    req_set = set(requested_games) if requested_games else None
    for gid, puzzles in suite.puzzles_by_game.items():
        if req_set is not None and gid not in req_set:
            continue
        if exclude_opt_in and gid in OPT_IN_ONLY_GAMES:
            skipped_opt_in.append(gid)
            continue
        plugin = registry.get(gid)
        eff_levels = (
            levels_filter if levels_filter is not None else resume_level_ids.get(gid)
        )
        matched_puzzles: list[PuzzleSpec] = []
        matched_indices: list[int] = []
        for idx, p in enumerate(puzzles, start=1):
            if eff_levels is None or p.id in eff_levels:
                matched_puzzles.append(p)
                matched_indices.append(idx)
        if matched_puzzles:
            selected[gid] = (plugin, matched_puzzles, matched_indices)

    return selected, skipped_opt_in


_resume_suite_mismatch = check_resume_suite_mismatch


def _parse_json_object(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _parse_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
    return []


def _resolve_thinking_override(args: argparse.Namespace) -> str | None:
    thinking = getattr(args, "thinking", None)
    effort = getattr(args, "effort", None)
    if effort is not None:
        if thinking is not None and thinking != effort:
            raise ValueError(
                f"--thinking {thinking!r} conflicts with --effort {effort!r}."
            )
        return str(effort)
    return str(thinking) if thinking is not None else None


def _resolve_resume_targets(
    batch_row: Mapping[str, Any],
    saved_cli_args: Mapping[str, Any],
    default_effort: str,
    *,
    thinking_override: str | None = None,
) -> list[CliTarget]:
    raw_targets = saved_cli_args.get("targets")
    if isinstance(raw_targets, list) and raw_targets:
        targets: list[CliTarget] = []
        for spec in raw_targets:
            if isinstance(spec, str) and spec.strip():
                parsed = parse_target_spec(spec.strip(), default_effort=default_effort)
                if thinking_override is not None and parsed.effort != thinking_override:
                    parsed = parse_target_spec(
                        f"{parsed.backend}:{parsed.model}@{thinking_override}",
                        default_effort=thinking_override,
                    )
                targets.append(parsed)
        if targets:
            return targets

    saved_models = _parse_json_list(batch_row.get("models_json"))
    reconstructed: list[CliTarget] = []
    for entry in saved_models:
        if not isinstance(entry, dict):
            continue
        model = str(entry.get("model") or "").strip()
        if not model:
            continue
        thinking = (
            thinking_override
            if thinking_override is not None
            else (str(entry.get("thinking") or default_effort).strip() or default_effort)
        )
        backend = str(entry.get("backend") or "").strip().lower()
        if backend not in ("claude", "codex"):
            llm_type = str(entry.get("llm_type") or "").strip().lower()
            if llm_type == LLM_TYPE_CLAUDE_CODE:
                backend = "claude"
            elif llm_type == LLM_TYPE_CODEX:
                backend = "codex"
        if backend in ("claude", "codex"):
            reconstructed.append(
                parse_target_spec(f"{backend}:{model}@{thinking}", default_effort=default_effort)
            )
    return reconstructed


def _resolve_resume_level_ids(
    saved_cli_args: Mapping[str, Any],
) -> dict[str, set[str]]:
    raw_map = saved_cli_args.get("level_ids_by_game")
    if not isinstance(raw_map, dict):
        return {}
    restored: dict[str, set[str]] = {}
    for gid, ids in raw_map.items():
        if isinstance(ids, list) and ids:
            restored[str(gid)] = {str(lid) for lid in ids}
    return restored


def _load_price_map(
    db: BenchmarkDB,
    config_path: Path,
    *,
    explicit_config: bool,
) -> dict[str, tuple[float, float]]:
    price_map: dict[str, tuple[float, float]] = {}
    try:
        price_map.update(db.query_renamed_model_prices())
    except Exception:  # noqa: BLE001
        pass

    if config_path.is_file():
        try:
            price_map.update(build_model_price_map(load_models(config_path)))
        except (OSError, ValueError, KeyError, YAMLError) as exc:
            if explicit_config:
                raise ValueError(f"Error loading config {config_path}: {exc}") from exc
    elif explicit_config:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return price_map


def _write_summary_json(
    path: Path, summary: CliBatchSummary, halted_targets: Mapping[str, str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    priced_totals = [m.total_cost_usd for m in summary.models if m.total_cost_usd is not None]
    batch_total_cost = round(sum(priced_totals), 6) if priced_totals else None
    payload = {
        "batch_id": summary.batch_id,
        "status": summary.status,
        "interrupted": summary.interrupted,
        "halted_targets": dict(halted_targets),
        "suite_type": summary.suite_type,
        "suite_id": summary.suite_id,
        "games": list(summary.games),
        "seeds": summary.seeds,
        "started_at": summary.started_at,
        "finished_at": summary.finished_at,
        "total_cost_usd": batch_total_cost,
        "ranking": [asdict(r) for r in summary.ranking],
        "models": [
            {
                "model": m.model,
                "thinking": m.thinking,
                "llm_type": m.llm_type,
                "agent": m.agent,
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


def _format_resume_cmd(
    batch_id: str,
    data_dir_arg: str | None,
    *,
    custom_dir_arg: str | None = None,
    config_arg: str | None = None,
    claude_bin_arg: str | None = None,
    codex_bin_arg: str | None = None,
) -> str:
    cmd = f"python run_cli.py run --resume {batch_id}"
    if data_dir_arg:
        cmd += f" --data-dir {data_dir_arg}"
    if custom_dir_arg:
        cmd += f" --custom-dir {custom_dir_arg}"
    if config_arg:
        cmd += f" --config {config_arg}"
    if claude_bin_arg:
        cmd += f" --claude-bin {claude_bin_arg}"
    if codex_bin_arg:
        cmd += f" --codex-bin {codex_bin_arg}"
    return cmd


def _cmd_run(args: argparse.Namespace) -> int:
    if args.max_consecutive_errors < 0:
        print(
            "Error: --max-consecutive-errors must be >= 0 (0 disables count-based halt).",
            file=sys.stderr,
        )
        return 2
    if args.max_limit_wait_sec < 0:
        print(
            "Error: --max-limit-wait-sec must be >= 0 (0 disables upper wait cap).",
            file=sys.stderr,
        )
        return 2
    if args.max_limit_retries < 0:
        print(
            "Error: --max-limit-retries must be >= 0 (0 disables limit waiting).",
            file=sys.stderr,
        )
        return 2
    if args.seeds is not None and args.seeds < 1:
        print(f"Error: --seeds must be >= 1, got {args.seeds}.", file=sys.stderr)
        return 2

    try:
        display_modes = parse_display_modes(args.display)
        thinking_override = _resolve_thinking_override(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    default_effort = thinking_override if thinking_override is not None else "max"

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
    repo_root = paths.repo_root or Path(__file__).resolve().parents[2]

    raw_games = _split_csv_args(args.games)
    explicit_all_games = len(raw_games) == 1 and raw_games[0].lower() == "all"
    requested_games = [] if explicit_all_games else raw_games
    levels_list = _split_csv_args(args.levels)
    levels_filter = (
        None if (not levels_list or "all" in levels_list) else set(levels_list)
    )
    requested_target_specs = _split_csv_args(args.targets)

    if not args.resume and not requested_target_specs:
        print(
            "Error: --targets is required unless --resume <batch_id> is specified.",
            file=sys.stderr,
        )
        return 2

    with BenchmarkDB(paths.db_path) as db:
        try:
            price_map = _load_price_map(
                db, paths.config_path, explicit_config=bool(args.config)
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        suite_type: str = args.suite or "official"
        seeds = int(args.seeds) if args.seeds is not None else 1
        batch_row: dict[str, Any] | None = None
        saved_cli_args: dict[str, Any] = {}

        if args.resume:
            batch_row = db.get_batch(args.resume)
            if batch_row is None:
                print(
                    f"Error: resume batch not found in database: {args.resume!r}",
                    file=sys.stderr,
                )
                return 1
            harness_err = db.check_batch_harness(args.resume, expected_cli=True)
            if harness_err:
                print(f"Error: {harness_err}", file=sys.stderr)
                return 1

            saved_cli_args = _parse_json_object(batch_row.get("cli_args_json"))
            if args.seeds is None and saved_cli_args.get("seeds"):
                seeds = max(1, int(saved_cli_args["seeds"]))
            if args.suite is None:
                suite_type = str(batch_row.get("suite_type") or "official")
            if not requested_games:
                saved_games = _parse_json_list(batch_row.get("games_json"))
                requested_games = [str(g) for g in saved_games if str(g).strip()]
            try:
                if requested_target_specs:
                    targets = [
                        parse_target_spec(spec, default_effort=default_effort)
                        for spec in requested_target_specs
                    ]
                else:
                    targets = _resolve_resume_targets(
                        batch_row,
                        saved_cli_args,
                        default_effort,
                        thinking_override=thinking_override,
                    )
            except ValueError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 2
            if not targets:
                print(
                    f"Error: could not restore CLI targets for resume batch {args.resume!r}; "
                    "specify --targets explicitly.",
                    file=sys.stderr,
                )
                return 1
        else:
            try:
                targets = [
                    parse_target_spec(spec, default_effort=default_effort)
                    for spec in requested_target_specs
                ]
            except ValueError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 2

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
            mismatch = _resume_suite_mismatch(db, args.resume, batch_row, loaded_suite)
            if mismatch:
                print(
                    f"Error: cannot resume batch {args.resume!r}: {mismatch}. "
                    "Start a new run instead of mixing puzzles from different suites.",
                    file=sys.stderr,
                )
                return 1

        resume_level_ids: dict[str, set[str]] = {}
        if args.resume and args.levels is None:
            resume_level_ids = _resolve_resume_level_ids(saved_cli_args)

        expected_counts_by_game = {
            gid: len(puzzles) for gid, puzzles in loaded_suite.puzzles_by_game.items()
        }

        registry = GameRegistry().discover_builtins()
        try:
            selected, skipped_opt_in = select_suite_games(
                suite=loaded_suite,
                registry=registry,
                requested_games=requested_games,
                is_resume=bool(args.resume),
                levels_filter=levels_filter,
                resume_level_ids=resume_level_ids,
            )
        except KeyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if not selected:
            if skipped_opt_in and len(skipped_opt_in) == len(loaded_suite.puzzles_by_game):
                skipped_str = ", ".join(sorted(skipped_opt_in))
                print(
                    f"Error: no default games matched in {suite_type} suite "
                    f"(opt-in only games skipped: {skipped_str}; pass them explicitly via --games).",
                    file=sys.stderr,
                )
            else:
                print("Error: no puzzles matched the requested filters.", file=sys.stderr)
            return 1

        ref_data: dict[str, Any] | None = None
        if suite_type == "official":
            try:
                ref_data, _ = load_v2_ref_steps(paths.official_dir)
            except (FileNotFoundError, ValueError) as exc:
                print(f"Error loading v2_ref_steps.json: {exc}", file=sys.stderr)
                return 1

        plugins_by_game: dict[str, GamePlugin] = {}
        puzzles_by_game: dict[str, list[PuzzleSpec]] = {}
        planned_indices_by_game: dict[str, list[int]] = {}
        is_subset_by_game: dict[str, bool] = {}
        ref_steps_by_game: dict[str, dict[int, int]] = {}

        for gid, (plugin, matched_puzzles, matched_indices) in selected.items():
            plugins_by_game[gid] = plugin
            puzzles_by_game[gid] = matched_puzzles
            planned_indices_by_game[gid] = matched_indices
            is_subset_by_game[gid] = len(matched_puzzles) < expected_counts_by_game[gid]
            ref_map: dict[int, int] = {}
            for idx, puz in zip(matched_indices, matched_puzzles):
                if ref_data is not None:
                    ref_map[idx] = lookup_ref_steps(ref_data, gid, puz.id)
                else:
                    s_opt, _ = compute_ref_steps(plugin, puz)
                    ref_map[idx] = s_opt
            ref_steps_by_game[gid] = ref_map

        cli_args_meta: dict[str, Any] = {
            "targets": [f"{t.backend}:{t.model}@{t.effort}" for t in targets],
            "seeds": seeds,
            "level_ids_by_game": {
                gid: [p.id for p in puzzles] for gid, puzzles in puzzles_by_game.items()
            },
        }

        backends: dict[BackendName, CliBackend] = {
            "claude": ClaudeCodeBackend(executable=args.claude_bin),
            "codex": CodexBackend(executable=args.codex_bin),
        }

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
        orchestrator: CliOrchestrator | None = None
        summary: CliBatchSummary | None = None
        run_error: BaseException | None = None

        try:
            with ExitStack() as web_stack:
                if "web" in display_modes:
                    try:
                        web_server = web_stack.enter_context(
                            WebLiveServer(
                                event_bus,
                                web_dist_dir=paths.web_dist_dir,
                                host="127.0.0.1",
                                port=args.port,
                            )
                        )
                    except OSError as exc:
                        print(
                            f"Error starting web server on port {args.port}: {exc}",
                            file=sys.stderr,
                        )
                        return 1
                    if not args.quiet and not tui_active:
                        print(f"Web live server: {web_server.url}", flush=True)
                    if args.open:
                        webbrowser.open(web_server.url)

                with ExitStack() as fg_stack:
                    if tui_active:
                        fg_stack.enter_context(
                            TUI(
                                event_bus,
                                web_url=web_server.url if web_server is not None else None,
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

                    orchestrator = CliOrchestrator(
                        db=db,
                        event_bus=event_bus,
                        replays_dir=paths.replays_dir,
                        logs_dir=paths.logs_dir,
                        data_root=paths.data_dir,
                        repo_root=repo_root,
                        max_consecutive_errors=args.max_consecutive_errors,
                        keep_sandbox=args.keep_sandbox,
                        backends=backends,
                        model_price_map=price_map,
                        wait_on_limit=not args.no_wait_on_limit,
                        max_limit_wait_sec=float(args.max_limit_wait_sec),
                        max_limit_retries=int(args.max_limit_retries),
                        on_wait_status=(
                            None
                            if (tui_active or args.quiet)
                            else (lambda msg: print(msg, flush=True))
                        ),
                    )
                    try:
                        summary = orchestrator.run_batch(
                            targets=targets,
                            suite_type=loaded_suite.suite_type,
                            suite_id=loaded_suite.suite_id,
                            suite_version=loaded_suite.suite_version,
                            suite_manifest_hash=loaded_suite.manifest_hash,
                            game_file_hashes=loaded_suite.game_file_hashes,
                            plugins_by_game=plugins_by_game,
                            puzzles_by_game=puzzles_by_game,
                            expected_counts_by_game=expected_counts_by_game,
                            ref_steps_by_game=ref_steps_by_game,
                            planned_indices_by_game=planned_indices_by_game,
                            is_subset_by_game=is_subset_by_game,
                            seeds=seeds,
                            max_steps=V2_MAX_STEPS_PER_LEVEL,
                            stop_event=stop_event,
                            resume_batch_id=args.resume,
                            cli_args_meta=cli_args_meta,
                        )
                    except KeyboardInterrupt:
                        stop_event.set()
                    except BaseException as exc:  # noqa: BLE001
                        run_error = exc

                    if web_server is not None:
                        web_server.wait_for_batch_finished(timeout=2.0)

                if summary is not None and tui_active and not args.quiet:
                    print(
                        render_podium_ascii(
                            summary.ranking,
                            interrupted=summary.interrupted,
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
            else (orchestrator.last_batch_id if orchestrator is not None else None)
            or args.resume
        )
        halted_targets = orchestrator.halted_targets if orchestrator is not None else {}

        resume_cmd_str = _format_resume_cmd(
            session_id or "",
            args.data_dir,
            custom_dir_arg=args.custom_dir,
            config_arg=args.config,
            claude_bin_arg=args.claude_bin,
            codex_bin_arg=args.codex_bin,
        )

        if summary is not None:
            if web_server is not None and tui_active and not args.quiet:
                print(f"Web live server closed ({web_server.url}).")

            if args.summary_json:
                _write_summary_json(Path(args.summary_json), summary, halted_targets)

            api_err_count = sum(
                1
                for m in summary.models
                for att in m.attempts
                if att.terminal == TerminalReason.API_ERROR
            )

            if summary.interrupted or stop_event.is_set():
                if session_id:
                    print(f"Interrupted. Session ID: {session_id}", file=sys.stderr)
                    print(f"Resume with: {resume_cmd_str}", file=sys.stderr)
                return 130

            if halted_targets:
                print("Circuit breaker halted target(s):", file=sys.stderr)
                for t_key, reason in halted_targets.items():
                    print(f"  - {t_key}: {reason}", file=sys.stderr)
                if session_id:
                    print(f"Session ID: {session_id}", file=sys.stderr)
                    print(f"Resume with: {resume_cmd_str}", file=sys.stderr)
                return 1

            if summary.status == "failed":
                if session_id:
                    print(
                        f"Benchmark failed. Session ID: {session_id}\n"
                        f"Resume with: {resume_cmd_str}",
                        file=sys.stderr,
                    )
                return 1

            if api_err_count > 0 and session_id:
                print(
                    f"Warning: {api_err_count} level(s) ended with api_error. Session ID: {session_id}\n"
                    f"Resume with: {resume_cmd_str}",
                    file=sys.stderr,
                )
            elif session_id and not args.quiet:
                print(f"Session ID: {session_id}")
            return 0

        if run_error is not None:
            print(f"Error during CLI benchmark run: {run_error}", file=sys.stderr)
            if session_id:
                print(
                    f"Session ID: {session_id}\nResume with: {resume_cmd_str}",
                    file=sys.stderr,
                )
            return 1

        if session_id:
            print(
                f"Interrupted. Session ID: {session_id}\nResume with: {resume_cmd_str}",
                file=sys.stderr,
            )
        return 130 if stop_event.is_set() else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    paths = resolve_paths(data_dir=args.data_dir, custom_dir=args.custom_dir)

    claude_report = ClaudeCodeBackend(executable=args.claude_bin).doctor_check()
    codex_report = CodexBackend(executable=args.codex_bin).doctor_check()

    pgb_report: dict[str, Any] = {"ok": False, "games_registered": 0, "errors": []}
    try:
        reg = GameRegistry().discover_builtins()
        plugins = reg.list_all()
        pgb_report["games_registered"] = len(plugins)
        pgb_report["ok"] = len(plugins) > 0
    except Exception as exc:  # noqa: BLE001
        pgb_report["errors"].append(str(exc))

    suite_report: dict[str, Any] = {
        "ok": False,
        "suite_id": None,
        "suite_version": None,
        "games_count": 0,
        "puzzles_count": 0,
        "errors": [],
    }
    try:
        suite = load_suite("official", paths, verify_hash=True)
        suite_report["suite_id"] = suite.suite_id
        suite_report["suite_version"] = suite.suite_version
        suite_report["games_count"] = len(suite.puzzles_by_game)
        suite_report["puzzles_count"] = sum(
            len(ps) for ps in suite.puzzles_by_game.values()
        )
        suite_report["ok"] = suite_report["puzzles_count"] > 0
    except Exception as exc:  # noqa: BLE001
        suite_report["errors"].append(str(exc))

    claude_explicit = bool(getattr(args, "claude_bin", None))
    codex_explicit = bool(getattr(args, "codex_bin", None))
    overall_ok = bool(
        pgb_report["ok"]
        and suite_report["ok"]
        and (claude_report["ok"] or codex_report["ok"])
        and not ((claude_report["installed"] or claude_explicit) and not claude_report["ok"])
        and not ((codex_report["installed"] or codex_explicit) and not codex_report["ok"])
    )

    report = {
        "claude": claude_report,
        "codex": codex_report,
        "puregamebench": pgb_report,
        "official_suite": suite_report,
        "ok": overall_ok,
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("PureGameBenchmarkCli Doctor")
        print("-" * 48)
        for label, info in (("claude", claude_report), ("codex", codex_report)):
            status = "OK" if info["ok"] else ("MISSING" if not info["installed"] else "ERROR")
            ver = info.get("version") or "-"
            path_str = info.get("resolved_path") or "-"
            print(f"[{status:<7}] {label:<14} version={ver} path={path_str}")
            for warn in info.get("warnings") or []:
                print(f"          warn: {warn}")
            for err in info.get("errors") or []:
                print(f"          error: {err}")
        pgb_status = "OK" if pgb_report["ok"] else "ERROR"
        print(
            f"[{pgb_status:<7}] {'puregamebench':<14} games={pgb_report['games_registered']}"
        )
        suite_status = "OK" if suite_report["ok"] else "ERROR"
        print(
            f"[{suite_status:<7}] {'official_suite':<14} "
            f"id={suite_report['suite_id'] or '-'} "
            f"games={suite_report['games_count']} puzzles={suite_report['puzzles_count']}"
        )
        for err in pgb_report["errors"] + suite_report["errors"]:
            print(f"          error: {err}")

    return 0 if overall_ok else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the ``puregamebench_cli`` argument parser (single-instance serial, WitnessBench v2)."""
    parser = argparse.ArgumentParser(
        prog="puregamebench-cli",
        description=(
            "PureGameBenchmarkCli (v2 WitnessBench) — Strictly single-instance "
            "sequential MCP evaluator for official Claude Code and Codex CLIs."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser(
        "run",
        help="Run official CLI WitnessBench v2 evaluation sequentially (single-instance)",
    )
    opt_in_list = ", ".join(sorted(OPT_IN_ONLY_GAMES))
    p_run.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Target specs '<backend>:<model>[@<effort>]' (claude|cc|codex|cx); optional with --resume",
    )
    p_run.add_argument(
        "--thinking",
        nargs="?",
        const="max",
        default=None,
        choices=list(VALID_EFFORTS),
        help=(
            "Default thinking/reasoning effort written to runs.thinking "
            "(none|minimal|low|medium|high|xhigh|max; default: max; "
            "overridden per target by '@<effort>')"
        ),
    )
    p_run.add_argument(
        "--effort",
        default=None,
        choices=list(VALID_EFFORTS),
        help="Alias for --thinking",
    )
    p_run.add_argument(
        "--suite",
        choices=["official", "custom"],
        default=None,
        help="Suite type (default: official, 66 hard levels / 22 games)",
    )
    p_run.add_argument(
        "--games",
        nargs="+",
        default=None,
        help=f"Game IDs (comma/space separated) or 'all' (default omits opt-in games: {opt_in_list})",
    )
    p_run.add_argument(
        "--levels",
        nargs="+",
        default=None,
        help="Level IDs to run (comma/space separated; marks episode subset/incomplete)",
    )
    p_run.add_argument(
        "--seeds",
        type=int,
        default=None,
        help="Number of seeds per (target, game) episode (0..N-1; default: 1)",
    )
    p_run.add_argument(
        "--display",
        default="tui",
        help="Display mode: none | tui | web | tui,web (default: tui)",
    )
    p_run.add_argument("--port", type=int, default=0, help="Port for --display web")
    p_run.add_argument("--open", action="store_true", help="Open web live URL in browser")
    p_run.add_argument(
        "--keep-web",
        action="store_true",
        help="Keep web live server open after finish until Ctrl+C",
    )
    p_run.add_argument("--quiet", action="store_true", help="Suppress headless progress output")
    p_run.add_argument(
        "--data-dir",
        default=None,
        help="Path to data output directory (default: data/v2)",
    )
    p_run.add_argument("--custom-dir", default=None, help="Path to custom suite directory")
    p_run.add_argument(
        "--config",
        default=None,
        help="Optional path to config.yaml for llm_price cost estimation",
    )
    p_run.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=3,
        help="Halt a target after N consecutive api_error episodes (default: 3; 0 disables)",
    )
    p_run.add_argument(
        "--no-wait-on-limit",
        action="store_true",
        help="Disable automatic wait-and-retry on quota_exhausted/rate_limited",
    )
    p_run.add_argument(
        "--max-limit-wait-sec",
        type=int,
        default=21600,
        help="Max seconds to sleep for a parsed quota/rate-limit reset (default: 21600; 0 = unlimited)",
    )
    p_run.add_argument(
        "--max-limit-retries",
        type=int,
        default=5,
        help="Max wait-and-retry cycles per level on quota_exhausted/rate_limited (default: 5; 0 disables)",
    )
    p_run.add_argument(
        "--keep-sandbox",
        action="store_true",
        help="Keep temporary per-level sandbox directories for debugging",
    )
    p_run.add_argument("--claude-bin", default=None, help="Override Claude Code CLI executable")
    p_run.add_argument("--codex-bin", default=None, help="Override Codex CLI executable")
    p_run.add_argument(
        "--resume",
        default=None,
        metavar="BATCH_ID",
        help="Resume an interrupted/halted CLI batch by batch_id (rejects API batches)",
    )
    p_run.add_argument(
        "--summary-json",
        "--export-json",
        dest="summary_json",
        default=None,
        help="Write final CliBatchSummary JSON to path",
    )
    p_run.set_defaults(handler=_cmd_run)

    p_doc = sub.add_parser(
        "doctor",
        help="Zero-token environment probe for Claude Code, Codex, and PureGameBenchmark v2",
    )
    p_doc.add_argument("--claude-bin", default=None, help="Override Claude CLI path")
    p_doc.add_argument("--codex-bin", default=None, help="Override Codex CLI path")
    p_doc.add_argument("--data-dir", default=None, help="Path to data directory")
    p_doc.add_argument("--custom-dir", default=None, help="Path to custom suite directory")
    p_doc.add_argument("--json", action="store_true", help="Output structured JSON report")
    p_doc.set_defaults(handler=_cmd_doctor)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and execute the requested ``puregamebench_cli`` subcommand."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args))
