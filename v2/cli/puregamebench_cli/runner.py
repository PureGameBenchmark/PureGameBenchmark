"""Per-level isolated CLI subprocess runner for WitnessBench v2 (30-min wall-clock cap)."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import uuid

from puregamebench.core.events import EventBus
from puregamebench.core.protocol import GamePlugin, PuzzleSpec, TerminalReason
from puregamebench.storage.replay import write_replay_atomic
from puregamebench.storage.trajectory import RawTrajectoryWriter
from puregamebench.v2.adapters import V2GameAdapter
from puregamebench.v2.protocol import (
    V2_LEVEL_WALL_CLOCK_CAP,
    V2_MAX_STEPS_PER_LEVEL,
    V2_OFFICIAL_WEIGHT_SUM,
    EpisodeCheckpoint,
    V2LevelAttemptRecord,
    V2PersistenceSink,
    V2StopReason,
)

from puregamebench_cli.backends.base import (
    CliBackend,
    ErrorKind,
    SandboxConfig,
    append_unique,
    redact_command,
)
from puregamebench_cli.models import CliTarget
from puregamebench_cli.prompt import build_task_prompt
from puregamebench_cli.reconciler import reconcile_attempt
from puregamebench_cli.sidecar import SidecarTailer, read_sidecar

_ENV_STRIP_KEYS: tuple[str, ...] = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_EFFORT_LEVEL",
)


@dataclass
class CliLevelOutcome:
    """Result returned by ``run_cli_level`` including backend error and audit metadata."""

    attempt: V2LevelAttemptRecord
    stop_reason: V2StopReason | None = None
    error_kind: ErrorKind = "none"
    error_message: str = ""
    reset_at_epoch_sec: float | None = None
    retry_after_sec: float | None = None
    policy_violation: bool = False
    disallowed_tools: list[str] = field(default_factory=list)
    _commit_fn: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    _committed: bool = field(default=True, repr=False, compare=False)

    def commit(self) -> None:
        """Persist deferred attempt artifacts/DB/EventBus output if not yet committed."""
        if not self._committed and self._commit_fn is not None:
            self._commit_fn()
            self._committed = True


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _resolve_relpath(
    target: Path, default_subdir: str, data_root: Path | None
) -> str:
    if data_root is not None:
        try:
            return target.relative_to(data_root).as_posix()
        except ValueError:
            pass
    if target.parent.name == default_subdir:
        return f"{default_subdir}/{target.name}"
    return target.name


def _render_rich_str(renderable: Any) -> str:
    if isinstance(renderable, str):
        return renderable
    markup = getattr(renderable, "markup", None)
    if isinstance(markup, str):
        return markup
    from rich.console import Console

    console = Console(force_terminal=True, width=120, record=True)
    with console.capture() as capture:
        console.print(renderable, end="")
    return capture.get()


def _write_secure_json(path: Path, payload: dict[str, Any]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
            fh.write("\n")
    finally:
        os.chmod(path, 0o600)


def _strip_sibling_v1_pythonpath(env: dict[str, str], repo_root: Path) -> None:
    raw = env.get("PYTHONPATH")
    if not raw:
        return
    sibling_v1 = (repo_root.parent / "v1").resolve()
    kept: list[str] = []
    for entry in raw.split(os.pathsep):
        if not entry:
            continue
        try:
            resolved = Path(entry).resolve()
            if resolved == sibling_v1 or sibling_v1 in resolved.parents:
                continue
        except OSError:
            pass
        kept.append(entry)
    if kept:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        env.pop("PYTHONPATH", None)


def _send_pgid_signal(pgid: int, sig: int) -> bool:
    """Send signal to process group; return True if group existed."""
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _terminate_process_group(
    proc: subprocess.Popen[bytes],
    pgid: int | None,
    *,
    grace_kill_sec: float = 3.0,
) -> None:
    """Gracefully terminate ``proc`` and its entire process group (SIGTERM -> SIGKILL)."""
    if pgid is not None:
        _send_pgid_signal(pgid, signal.SIGTERM)
    else:
        try:
            proc.terminate()
        except OSError:
            pass

    deadline = time.monotonic() + max(0.1, grace_kill_sec)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.05)

    if proc.poll() is None:
        if pgid is not None:
            _send_pgid_signal(pgid, signal.SIGKILL)
        else:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass

    if pgid is not None and _send_pgid_signal(pgid, 0):
        _send_pgid_signal(pgid, signal.SIGTERM)
        time.sleep(0.15)
        if _send_pgid_signal(pgid, 0):
            _send_pgid_signal(pgid, signal.SIGKILL)


def _write_raw_log_records(
    raw_log_path: Path, log_records: list[dict[str, Any]]
) -> None:
    with RawTrajectoryWriter(raw_log_path) as traj:
        for rec in log_records:
            rec_type = str(rec.get("record_type") or "event")
            if rec_type == "turn":
                req = rec.get("request") if isinstance(rec.get("request"), dict) else {}
                traj.log_turn(
                    list(req.get("messages") or []),
                    list(req.get("tools") or []),
                    rec.get("response") or {},
                    turn_idx=rec.get("turn"),
                    truncated_turns=int(rec.get("truncated_turns") or 0),
                    metadata=rec.get("metadata"),
                )
            else:
                data = {k: v for k, v in rec.items() if k != "record_type"}
                traj.log_event(rec_type, data)


def run_cli_level(
    *,
    target: CliTarget,
    backend: CliBackend,
    plugin: GamePlugin,
    puzzle: PuzzleSpec,
    run_id: str,
    batch_id: str,
    slot: int,
    sink: V2PersistenceSink,
    event_bus: EventBus,
    replays_dir: Path | str,
    logs_dir: Path | str,
    data_root: Path | str | None,
    repo_root: Path | str,
    stop_event: threading.Event | None,
    level_index: int = 1,
    levels_total: int = 3,
    ref_steps: int = 1,
    weight_sum: int = V2_OFFICIAL_WEIGHT_SUM,
    prior_outcomes: Sequence[tuple[int, float, bool]] = (),
    max_steps: int = V2_MAX_STEPS_PER_LEVEL,
    checkpoint_builder: Callable[[V2LevelAttemptRecord], EpisodeCheckpoint] | None = None,
    keep_sandbox: bool = False,
    cold_start_timeout_sec: float = 45.0,
    level_wall_clock_cap_sec: float | None = V2_LEVEL_WALL_CLOCK_CAP,
    post_terminal_grace_sec: float = 15.0,
    defer_persist_on_limit: bool = False,
    prior_limit_retries: int = 0,
    prior_limit_wait_ms: int = 0,
) -> CliLevelOutcome:
    """Execute one v2 puzzle level via an isolated official CLI subprocess + stdio MCP server.

    Every invocation allocates a fresh ``attempt_id`` and sandbox so rate-limit retries
    never reuse an MCP session or reset step budgets within an existing ``attempt_id``.
    """
    attempt_id = str(uuid.uuid4())
    session_uuid = str(uuid.uuid4())
    started_at = _utc_now_iso()

    replays_path = Path(replays_dir)
    logs_path = Path(logs_dir)
    replays_path.mkdir(parents=True, exist_ok=True)
    logs_path.mkdir(parents=True, exist_ok=True)
    resolved_data_root = Path(data_root) if data_root is not None else None
    resolved_repo_root = Path(repo_root).resolve()

    replay_path = replays_path / f"{attempt_id}.json"
    raw_log_path = logs_path / f"{attempt_id}.jsonl"

    preview_adapter = V2GameAdapter(plugin, puzzle)
    initial_snapshot = copy.deepcopy(preview_adapter.snapshot(reveal_secret=False))
    initial_ascii = preview_adapter.render_neutral_state()
    initial_rich = _render_rich_str(preview_adapter.render_neutral_rich())
    task_prompt = build_task_prompt(
        preview_adapter,
        max_steps=max_steps,
        level_index=level_index,
        levels_total=levels_total,
    )
    allowed_tools = {
        str(tool["name"])
        for tool in preview_adapter.action_schemas()
        if isinstance(tool, dict) and tool.get("name")
    }

    sandbox_root = Path(tempfile.mkdtemp(prefix=f"pgb-cli-{attempt_id}-"))
    try:
        work_dir = sandbox_root / "work"
        private_dir = sandbox_root / "private"
        work_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
        private_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(private_dir, 0o700)

        puzzle_file = private_dir / "puzzle.json"
        sidecar_file = private_dir / "sidecar.jsonl"
        benchmark_md = private_dir / "benchmark.md"
        stdout_file = private_dir / "cli_stdout.jsonl"
        stderr_file = private_dir / "cli_stderr.log"

        _write_secure_json(puzzle_file, dataclasses.asdict(puzzle))
        meta_json = json.dumps(
            {
                "attempt_id": attempt_id,
                "run_id": run_id,
                "max_steps": max_steps,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

        sandbox = SandboxConfig(
            work_dir=work_dir,
            private_dir=private_dir,
            puzzle_file=puzzle_file,
            sidecar_file=sidecar_file,
            benchmark_md=benchmark_md,
            stdout_file=stdout_file,
            stderr_file=stderr_file,
            attempt_id=attempt_id,
            session_uuid=session_uuid,
            repo_root=resolved_repo_root,
            meta_json=meta_json,
            python_executable=sys.executable,
            allowed_tools=tuple(sorted(allowed_tools)),
        )

        effective_cwd = backend.prepare_sandbox(sandbox, target)
        cmd = backend.build_command(sandbox, target)
        cli_command_redacted = redact_command(cmd)

        effective_wall_cap = (
            float(level_wall_clock_cap_sec)
            if (level_wall_clock_cap_sec is not None and level_wall_clock_cap_sec > 0)
            else None
        )

        event_bus.publish(
            "level_started",
            {
                "batch_id": batch_id,
                "slot": slot,
                "run_id": run_id,
                "attempt_id": attempt_id,
                "game_id": puzzle.game_id,
                "level_id": puzzle.id,
                "tier": puzzle.tier,
                "puzzle_hash": puzzle.puzzle_hash,
                "model": target.model,
                "thinking": target.effort,
                "llm_type": target.llm_type,
                "agent": target.agent,
                "max_steps": max_steps,
                "max_tool_calls": 0,
                "max_chances": 1,
                "max_duration_sec": int(effective_wall_cap) if effective_wall_cap is not None else 0,
                "level_index": level_index,
                "levels_total": levels_total,
                "snapshot": initial_snapshot,
                "ascii": initial_ascii,
                "rich_markup": initial_rich,
            },
        )

        env = os.environ.copy()
        for strip_key in _ENV_STRIP_KEYS:
            env.pop(strip_key, None)
        _strip_sibling_v1_pythonpath(env, resolved_repo_root)

        tailer = SidecarTailer(
            sidecar_file,
            event_bus,
            slot=slot,
            run_id=run_id,
            attempt_id=attempt_id,
            game_id=puzzle.game_id,
            level_id=puzzle.id,
        )
        tailer.start()

        proc: subprocess.Popen[bytes] | None = None
        pgid: int | None = None
        exit_code: int | None = None
        cold_start_timed_out = False
        level_timed_out = False
        interrupted = False
        post_terminal_terminated = False
        stream_disallowed_tools: list[str] = []
        stream_offset = 0
        scan_fn = getattr(backend, "scan_stdout_violations", None)
        rollout_log_path: Path | None = None
        rollout_offset = 0
        rollout_scan_fn = getattr(backend, "scan_session_log_violations", None)

        proc_start_mono = time.monotonic()
        proc_start_epoch_ms = time.time_ns() // 1_000_000
        level_deadline_mono = (
            proc_start_mono + effective_wall_cap
            if effective_wall_cap is not None
            else None
        )

        stdout_fh = None
        stderr_fh = None
        try:
            stdout_fh = open(stdout_file, "wb")
            stderr_fh = open(stderr_file, "wb")
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(effective_cwd),
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=stdout_fh,
                    stderr=stderr_fh,
                    start_new_session=True,
                )
            except OSError as exc:
                stderr_fh.write(f"Failed to spawn CLI process: {exc}\n".encode("utf-8"))
                stderr_fh.flush()
                exit_code = 127
            else:
                pgid = proc.pid
                if proc.stdin is not None:
                    try:
                        proc.stdin.write(task_prompt.encode("utf-8"))
                        proc.stdin.flush()
                    except (BrokenPipeError, OSError):
                        pass
                    finally:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass

                # Enforce cold-start timeout, per-level wall-clock cap (default 30 min),
                # streaming violation kill, post-terminal grace shutdown, and Ctrl+C.
                while True:
                    if proc.poll() is not None:
                        break
                    now = time.monotonic()

                    if stop_event is not None and stop_event.is_set():
                        interrupted = True
                        _terminate_process_group(proc, pgid, grace_kill_sec=3.0)
                        break

                    if callable(scan_fn):
                        found, stream_offset = scan_fn(
                            stdout_file,
                            allowed_tools=allowed_tools,
                            start_offset=stream_offset,
                        )
                        if found:
                            for tool_name in found:
                                append_unique(stream_disallowed_tools, tool_name)
                            _terminate_process_group(proc, pgid, grace_kill_sec=0.5)
                            break

                    if callable(rollout_scan_fn):
                        if rollout_log_path is None:
                            rollout_log_path = backend.locate_session_log(sandbox, stdout_file)
                        if rollout_log_path is not None:
                            r_found, rollout_offset = rollout_scan_fn(
                                rollout_log_path,
                                allowed_tools=allowed_tools,
                                start_offset=rollout_offset,
                            )
                            if r_found:
                                for tool_name in r_found:
                                    append_unique(stream_disallowed_tools, tool_name)
                                _terminate_process_group(proc, pgid, grace_kill_sec=0.5)
                                break

                    tailer_term = tailer.terminal_mono
                    if tailer_term is not None:
                        if now >= tailer_term + max(0.0, post_terminal_grace_sec):
                            post_terminal_terminated = True
                            _terminate_process_group(proc, pgid, grace_kill_sec=3.0)
                            break
                    elif (
                        tailer.init_mono is None
                        and now >= proc_start_mono + max(0.0, cold_start_timeout_sec)
                    ):
                        cold_start_timed_out = True
                        _terminate_process_group(proc, pgid, grace_kill_sec=3.0)
                        break
                    elif level_deadline_mono is not None and now >= level_deadline_mono:
                        level_timed_out = True
                        _terminate_process_group(proc, pgid, grace_kill_sec=3.0)
                        break

                    time.sleep(0.05)

                exit_code = proc.poll()
                if exit_code is None:
                    try:
                        exit_code = proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        _terminate_process_group(proc, pgid, grace_kill_sec=1.0)
                        exit_code = proc.poll()
        finally:
            if proc is not None:
                if proc.poll() is None:
                    _terminate_process_group(proc, pgid, grace_kill_sec=3.0)
                elif pgid is not None and _send_pgid_signal(pgid, 0):
                    deadline_clean = time.monotonic() + 0.3
                    while time.monotonic() < deadline_clean and _send_pgid_signal(pgid, 0):
                        time.sleep(0.03)
                    if _send_pgid_signal(pgid, 0):
                        _send_pgid_signal(pgid, signal.SIGTERM)
                        time.sleep(0.2)
                        if _send_pgid_signal(pgid, 0):
                            _send_pgid_signal(pgid, signal.SIGKILL)
            if stdout_fh is not None:
                try:
                    stdout_fh.close()
                except OSError:
                    pass
            if stderr_fh is not None:
                try:
                    stderr_fh.close()
                except OSError:
                    pass
            tailer.stop()

        proc_end_mono = time.monotonic()
        finished_at = _utc_now_iso()

        if callable(scan_fn):
            tail_found, _ = scan_fn(
                stdout_file,
                allowed_tools=allowed_tools,
                start_offset=stream_offset,
            )
            for tool_name in tail_found:
                append_unique(stream_disallowed_tools, tool_name)

        sidecar_state = read_sidecar(sidecar_file)
        log_path = backend.locate_session_log(sandbox, stdout_file)
        parse_exit_code = (
            0
            if (
                interrupted
                or cold_start_timed_out
                or level_timed_out
                or post_terminal_terminated
                or stream_disallowed_tools
            )
            else (exit_code if exit_code is not None else -1)
        )
        parsed_session = backend.parse_session(
            log_path,
            stdout_file,
            stderr_file,
            allowed_tools=allowed_tools,
            exit_code=parse_exit_code,
        )

        replay_relpath = _resolve_relpath(replay_path, "replays", resolved_data_root)
        raw_log_relpath = _resolve_relpath(raw_log_path, "logs", resolved_data_root)

        reconciled = reconcile_attempt(
            attempt_id=attempt_id,
            run_id=run_id,
            plugin=plugin,
            puzzle=puzzle,
            level_index=level_index,
            ref_steps=ref_steps,
            weight_sum=weight_sum,
            prior_outcomes=prior_outcomes,
            max_steps=max_steps,
            target=target,
            task_prompt=task_prompt,
            sidecar_state=sidecar_state,
            parsed_session=parsed_session,
            stream_disallowed_tools=stream_disallowed_tools,
            proc_start_mono=proc_start_mono,
            proc_end_mono=proc_end_mono,
            proc_start_epoch_ms=proc_start_epoch_ms,
            started_at=started_at,
            finished_at=finished_at,
            exit_code=exit_code,
            cold_start_timed_out=cold_start_timed_out,
            level_timed_out=level_timed_out,
            interrupted=interrupted,
            cli_command_redacted=cli_command_redacted,
            replay_relpath=replay_relpath,
            raw_log_relpath=raw_log_relpath,
        )

        if prior_limit_retries > 0 or prior_limit_wait_ms > 0:
            reconciled.extra_metrics["cli_limit_retries"] = int(prior_limit_retries)
            reconciled.extra_metrics["cli_limit_wait_ms"] = int(prior_limit_wait_ms)
            replay_extra = reconciled.replay_data.get("extra_metrics")
            if isinstance(replay_extra, dict):
                replay_extra["cli_limit_retries"] = int(prior_limit_retries)
                replay_extra["cli_limit_wait_ms"] = int(prior_limit_wait_ms)

        attempt_record = reconciled.to_v2_level_attempt_record()

        def _persist_attempt() -> None:
            write_replay_atomic(replays_path, attempt_id, reconciled.replay_data)
            _write_raw_log_records(raw_log_path, reconciled.log_records)
            checkpoint = (
                checkpoint_builder(attempt_record)
                if (attempt_record.passed and checkpoint_builder is not None)
                else None
            )
            sink.on_level_attempt_finished(
                run_id,
                attempt_record,
                checkpoint=checkpoint,
            )
            event_bus.publish(
                "level_finished",
                {
                    "batch_id": batch_id,
                    "slot": slot,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "game_id": puzzle.game_id,
                    "level_id": puzzle.id,
                    "level_index": level_index,
                    "tier": puzzle.tier,
                    "puzzle_hash": puzzle.puzzle_hash,
                    "model": target.model,
                    "thinking": target.effort,
                    "llm_type": target.llm_type,
                    "agent": target.agent,
                    "passed": reconciled.passed,
                    "score": reconciled.score_delta,
                    "oae_efficiency": reconciled.oae_efficiency,
                    "terminal": reconciled.terminal.value,
                    "steps": reconciled.steps,
                    "tool_calls": reconciled.tool_calls,
                    "reflection_calls": 0,
                    "reset_count": reconciled.reset_count,
                    "chances_used": 1,
                    "input_tokens": reconciled.input_tokens,
                    "cache_read_tokens": reconciled.cache_read_tokens,
                    "cache_creation_tokens": reconciled.cache_creation_tokens,
                    "output_tokens": reconciled.output_tokens,
                    "duration_ms": reconciled.duration_ms,
                    "truncated_turns": reconciled.truncated_turns,
                    "replay_relpath": replay_relpath,
                    "raw_log_relpath": raw_log_relpath,
                    "secret_truth": reconciled.secret_truth,
                    "snapshot": reconciled.final_snapshot,
                    "extra_metrics": reconciled.extra_metrics,
                },
            )

        is_retryable_limit = (
            defer_persist_on_limit
            and reconciled.terminal == TerminalReason.API_ERROR
            and reconciled.error_kind in ("quota_exhausted", "rate_limited")
        )
        if not is_retryable_limit:
            _persist_attempt()

        return CliLevelOutcome(
            attempt=attempt_record,
            stop_reason=reconciled.stop_reason,
            error_kind=reconciled.error_kind,
            error_message=reconciled.error_message,
            reset_at_epoch_sec=parsed_session.reset_at_epoch_sec,
            retry_after_sec=parsed_session.retry_after_sec,
            policy_violation=reconciled.policy_violation,
            disallowed_tools=list(reconciled.disallowed_tools),
            _commit_fn=(_persist_attempt if is_retryable_limit else None),
            _committed=(not is_retryable_limit),
        )
    finally:
        if not keep_sandbox:
            shutil.rmtree(sandbox_root, ignore_errors=True)
