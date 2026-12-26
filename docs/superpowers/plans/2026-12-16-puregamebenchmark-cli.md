# PureGameBenchmarkCli Implementation Plan

> **Implementation history:** Use this plan for design context and consult the current CLI implementation and tests for subsequent changes.

**Goal:** Build `PureGameBenchmarkCli` inside `cli/` to evaluate official **Claude Code** and **Codex** CLIs via a per-level isolated pure-Python Stdio MCP server, fused with native CLI session logs into the existing SQLite DB, 3D replays, and audit logs, plus backward-compatible `Agent` (`PGB` / `Claude` / `Codex`) leaderboard support in `src/` and `web/`.

**Architecture:** Each puzzle runs strictly sequentially (global single-instance, zero concurrency) inside an isolated per-attempt sandbox created under system `tempfile.gettempdir()` (`work/` empty cwd + `0o700` `private/` outside cwd). The CLI connects over stdio JSON-RPC 2.0 to a zero-dependency Python MCP server (`puregamebench_cli.mcp_server`) wrapping `GameInstance` + `LevelLimits` and recording authoritative frames/snapshots/terminal state (with dual monotonic + epoch-ms timestamps) to `private/sidecar.jsonl`, which streams live to `EventBus` (`TUI`/`WebLiveServer`/`HeadlessDisplay`). After exit, `reconciler.py` audits all tool calls against the game whitelist, fuses sidecar frames with deduplicated Claude Code / Codex native session JSONL logs, truncates timing to `[init_mono, terminal_mono]`, writes `data/replays/<attempt_id>.json` and `data/logs/<attempt_id>.jsonl`, and commits to `data/benchmark.db` with `llm_type="claude_code_cli"` or `"codex_cli"`.

**Tech Stack:** Python `>=3.11` stdlib (`json`, `subprocess`, `threading`, `tempfile`, `uuid`, `shutil`, `pathlib`, `argparse`, `signal`, `os`), existing `puregamebench` package (`.venv/bin/python`), TypeScript + Vite (`web/`), `pytest`, Node `tsx --test`.

**Spec:** [docs/superpowers/specs/2026-12-16-puregamebenchmark-cli-design.md](../specs/2026-12-16-puregamebenchmark-cli-design.md)

**Execution DAG (revised after Carbon plan review):**
- Wave 1 (parallel, disjoint files): `{Task 1 + Task 2}`, `{Task 4 (src/ leaderboard)}`, `{Task 6 (web/ leaderboard)}`
- Wave 2 (after Task 1 merges): `{Task 3 (CLI backends & parsers)}`
- Wave 3 (after Tasks 1–4 merge): `{Task 5 (reconciler, runner, orchestrator, cli)}`
- Wave 4: `{Task 7 (minimal live CLI checks & README.md)}`

## Global Constraints

- **Zero edits to core benchmark engine**: Never modify `src/puregamebench/core/*`, `src/puregamebench/games/*`, `src/puregamebench/suites/*`, or `pyproject.toml`. All CLI wrapper, MCP, parser, reconciler, runner, and orchestrator code lives strictly under `cli/`.
- **Minimal non-`cli/` scope**: Edits outside `cli/` are restricted strictly to backward-compatible leaderboard read/aggregation/display (`src/puregamebench/storage/db.py`, `src/puregamebench/storage/exporter.py`, `src/puregamebench/cli.py`, `src/puregamebench/display/tui.py`, `web/src/*` + rebuilt `web/dist/*`) and `README.md`.
- **Zero new dependencies**: Do not add packages to `pyproject.toml`; implement MCP Stdio JSON-RPC 2.0 using Python stdlib only.
- **No concurrency**: Strictly single-instance sequential execution across all targets and levels; never expose `--concurrency` or `--level-workers`, never run more than 1 `claude` or `codex` CLI process concurrently.
- **No game-name leakage**: Never disclose real game names or classic aliases in prompts, tool descriptions, or MCP feedback; preserve existing `game1..game19` neutral codes.
- **Exact system prompts**:
  - Claude Code `benchmark.md` (exact 2 lines):
    `Solve the given puzzle using the provided game tools.\nFollow the game rules and submit a valid solution.\n`
  - Codex `benchmark.md` (exact 3 lines):
    `Solve the given puzzle using the provided game tools.\nFollow the game rules and submit a valid solution.\nDo not use web search, file search, shell commands, solver scripts/loops, or any non-game tools. Use only direct calls to the provided game tools.\n`
- **No credential/client tampering**: Never modify official CLI binaries, never proxy traffic, never read/copy/extract OAuth tokens or `$CODEX_HOME` auth files, never pass `--bare` to Claude Code, never bypass official rate limits.
- **No full live benchmark**: Automated tests stay 100% offline with fakes/mocks; live checks against `claude` (`2.1.348`) and `codex` (`0.178.0`) are strictly limited to `doctor` plus 1 minimal single-level command-correctness verification per CLI using a throwaway temp `--data-dir`.
- **DB & Leaderboard identity**: Keep `runs.model` and `runs.thinking` untouched; distinguish agents solely via `runs.llm_type` (`claude_code_cli` -> `Claude`, `codex_cli` -> `Codex`, all other values -> `PGB`) with grouping/dedup key `(model, thinking, agent, game_id)`.
- **Exact timing, token & anti-cheat contracts**:
  - `t=0` at MCP `init_mono` (45s cold-start watchdog; fallback `proc_start_mono`); sidecar writes BOTH `t_mono_sec` and `t_epoch_ms` so CLI epoch turn timestamps project cleanly onto `[0, duration_ms]`; `duration_ms == effective_duration_ms == replay.duration_ms` truncated at sidecar `terminal_mono`; post-terminal wrap-up turns stripped from `replay.turns[]` while their tokens stay in totals & `data/logs/<attempt_id>.jsonl`.
  - Claude Code: deduplicate `type="assistant"` lines by `message.id`; `input_tokens = raw_in + cache_read + cache_creation`.
  - Codex: deduplicate consecutive `token_count` events via monotonic deltas of `info.total_token_usage`; `input_tokens` already includes `cached_input_tokens`; `cache_read_tokens = cached_input_tokens`; `cache_creation_tokens = cache_write_input_tokens or 0`.
  - Any non-`game` tool call (from native session log OR stdout fallback) hard-fails the attempt (`passed=False`, `score=0.0`, `TerminalReason.FAILED_FINAL_ATTEMPT`, `extra_metrics["policy_violation"]=True`, `extra_metrics["disallowed_tools"]=[...]`).
  - Structured error envelopes (`is_error: true`, `turn.failed`, quota/auth/rate-limit) classify as resumable `TerminalReason.API_ERROR` even on `exit 0`; `classify_error_text` runs ONLY on structured error payloads / non-zero stderr (never on normal model reasoning) and matches `rate_limited` before `quota_exhausted`.
  - Per-target circuit breaker halts on `quota_exhausted` / `auth_failed` or (`max_consecutive_errors > 0 and consecutive_api_errors >= max_consecutive_errors`, default `3`, resetting to `0` on non-`API_ERROR`) and prints exact `--resume <batch_id>`.
  - **Updated by `0ae5058`:** Eligible quota and rate-limit errors are handled by interruptible waiting and in-place retries before circuit-breaker evaluation. Waiting time is excluded from benchmark duration. See the current orchestrator and rate-limit tests for retry limits and halt conditions.

## Review Focus

1. **Corrupted trailing line & cross-process clocks in `sidecar.jsonl`**: MCP killed mid-write leaves a partial JSON line at EOF; `read_sidecar()` must skip malformed trailing lines without failing reconciliation, and every sidecar record carries both `t_mono_sec` and `t_epoch_ms` plus `cleanup` snapshot on EOF/`SIGTERM` (pinned in Task 2).
2. **Claude Code duplicate `message.id` blocks, Codex separated `{server, tool}` `mcp_tool_call` & duplicate `token_count`, and `exit 0` structured errors**: Split `thinking`/`text`/`tool_use` rows sharing `message.id` count `usage` once; Codex `mcp_tool_call` (`server` + `tool`) normalizes via `f"mcp__{server}__{tool}"` while duplicate `token_count` rows use `total_token_usage` deltas; `exit 0` with `is_error: true` yields `API_ERROR` rather than permanent `EMPTY_RESPONSE_LIMIT` (pinned in Task 3).
3. **Policy violation overriding `SOLVED`, multi-tool terminal boundary, and post-terminal wrap-up stripping**: A disallowed tool even after `SOLVED` or in stdout fallback forces `passed=False`/`FAILED_FINAL_ATTEMPT`; trailing calls in the terminal turn become `executed=False, result="Attempt has ended."`; slow post-terminal wrap-up turns are stripped from `replay.turns[]` while preserving tokens in totals and `logs/*.jsonl`; `expected_counts_by_game` keeps `runs.is_complete` accurate (pinned in Task 5).
4. **Same `(model, thinking)` across `PGB`, `Claude`, `Codex` in leaderboard, `LiveArenaPage`, & `--resume`**: Aggregators (`_build_hash_profiles`, `_aggregate_leaderboard_cohort`, `exporter`, `LeaderboardPage` with `useCanonicalPrebuilt && agentFilter === "all"`) preserve all 3 rows distinctly, legacy `index.json` without `agent` renders as `PGB`, `filterLegacyRuns` keeps 4th optional arg compatibility, and `--resume` isolates per `(game_id, model, thinking, agent, level_id)` + `llm_type` (pinned in Tasks 4 & 6).
5. **Target specs with colons/`@` and non-dict MCP `arguments`**: `parse_target_spec` splits backend only on first `:` and effort on last `@`, `normalize_tool_name(..., allow_unprefixed=False)` rejects unprefixed names by default, and `mcp_server.py` tolerates JSON-string or `null` `arguments` without breaking JSON-RPC (pinned in Tasks 1 & 2).

---

### Task 1: Core Models, Effort Mapping, Prompt Assembly & Test Path Bootstrap

**Files:**
- Create: `cli/puregamebench_cli/__init__.py`
- Create: `cli/puregamebench_cli/models.py`
- Create: `cli/puregamebench_cli/prompt.py`
- Create: `cli/tests/conftest.py`
- Test: `cli/tests/test_models_and_prompt.py`

**Interfaces:**
- Consumes: `puregamebench.core.protocol.GameInstance`, `puregamebench.core.registry.GameRegistry`
- Produces:
  - `cli/tests/conftest.py`: injects `<repo_root>/cli` and `<repo_root>/src` into `sys.path` so `.venv/bin/pytest cli/tests/...` imports `puregamebench_cli` and `puregamebench` cleanly without editing `pyproject.toml`.
  - `cli/puregamebench_cli/models.py`:
    - Constants: `LLM_TYPE_CLAUDE_CODE = "claude_code_cli"`, `LLM_TYPE_CODEX = "codex_cli"`, `AGENT_PGB = "PGB"`, `AGENT_CLAUDE = "Claude"`, `AGENT_CODEX = "Codex"`, `VALID_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")`
    - `agent_label_for_llm_type(llm_type: str | None) -> str`
    - `map_effort_for_backend(backend: Literal["claude", "codex"], effort: str) -> str | None`
    - `CliTarget` dataclass: `backend: Literal["claude", "codex"]`, `model: str`, `effort: str`, `llm_type: str`, `agent: str`, `applied_effort: str | None`
    - `parse_target_spec(spec: str, default_effort: str = "max") -> CliTarget`
    - `normalize_tool_name(raw_name: str, server_name: str = "game", allowed_tools: Collection[str] | None = None, *, allow_unprefixed: bool = False) -> tuple[bool, str]`
  - `cli/puregamebench_cli/prompt.py`:
    - `CLAUDE_SYSTEM_PROMPT: str`, `CODEX_SYSTEM_PROMPT: str`
    - `system_prompt_for_backend(backend: Literal["claude", "codex"]) -> str`
    - `build_task_prompt(instance: GameInstance, server_name: str = "game") -> str`

- [ ] **Step 1: Create `cli/tests/conftest.py` and write failing unit tests in `cli/tests/test_models_and_prompt.py`**

```python
# cli/tests/conftest.py
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT / "cli"), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
```

```python
# cli/tests/test_models_and_prompt.py
import pytest

from puregamebench_cli.models import (
    AGENT_CLAUDE, AGENT_CODEX, AGENT_PGB,
    LLM_TYPE_CLAUDE_CODE, LLM_TYPE_CODEX,
    agent_label_for_llm_type, map_effort_for_backend,
    normalize_tool_name, parse_target_spec,
)
from puregamebench_cli.prompt import build_task_prompt, system_prompt_for_backend
from puregamebench.core.paths import resolve_paths
from puregamebench.core.registry import GameRegistry
from puregamebench.suites.loader import load_suite

def test_effort_mapping_and_agent_labels():
    assert agent_label_for_llm_type(LLM_TYPE_CLAUDE_CODE) == AGENT_CLAUDE
    assert agent_label_for_llm_type(LLM_TYPE_CODEX) == AGENT_CODEX
    assert agent_label_for_llm_type("openai_completion") == AGENT_PGB
    assert agent_label_for_llm_type(None) == AGENT_PGB
    assert map_effort_for_backend("codex", "max") == "xhigh"
    assert map_effort_for_backend("codex", "none") == "none"
    assert map_effort_for_backend("claude", "max") == "max"
    assert map_effort_for_backend("claude", "minimal") == "low"
    assert map_effort_for_backend("claude", "none") is None
    with pytest.raises(ValueError):
        map_effort_for_backend("codex", "ultra")

def test_parse_target_spec_edge_cases():
    t1 = parse_target_spec("cc:claude-opus-5-5", default_effort="max")
    assert (t1.backend, t1.model, t1.effort, t1.applied_effort, t1.llm_type, t1.agent) == (
        "claude", "claude-opus-5-5", "max", "max", LLM_TYPE_CLAUDE_CODE, "Claude"
    )
    t2 = parse_target_spec("cx:openai:gpt-6.2-sol@max")
    assert (t2.backend, t2.model, t2.effort, t2.applied_effort, t2.llm_type, t2.agent) == (
        "codex", "openai:gpt-6.2-sol", "max", "xhigh", LLM_TYPE_CODEX, "Codex"
    )
    t3 = parse_target_spec("claude:my@model@high")
    assert (t3.model, t3.effort) == ("my@model", "high")
    with pytest.raises(ValueError):
        parse_target_spec("agy:gemini-4")
    with pytest.raises(ValueError):
        parse_target_spec("claude:")

def test_normalize_tool_name_whitelist():
    allowed = {"move", "submit"}
    assert normalize_tool_name("mcp__game__move", allowed_tools=allowed) == (True, "move")
    assert normalize_tool_name("game.submit", allowed_tools=allowed) == (True, "submit")
    assert normalize_tool_name("game:move", allowed_tools=allowed) == (True, "move")
    assert normalize_tool_name("mcp__other__move", allowed_tools=allowed) == (False, "mcp__other__move")
    assert normalize_tool_name("Bash", allowed_tools=allowed) == (False, "Bash")
    assert normalize_tool_name("web_search", allowed_tools=allowed) == (False, "web_search")
    assert normalize_tool_name("move", allowed_tools=allowed) == (False, "move")
    assert normalize_tool_name("move", allowed_tools=allowed, allow_unprefixed=True) == (True, "move")

def test_system_and_task_prompts_neutral():
    assert system_prompt_for_backend("claude") == (
        "Solve the given puzzle using the provided game tools.\n"
        "Follow the game rules and submit a valid solution.\n"
    )
    assert system_prompt_for_backend("codex") == (
        "Solve the given puzzle using the provided game tools.\n"
        "Follow the game rules and submit a valid solution.\n"
        "Do not use web search, file search, shell commands, or any non-game tools. "
        "Use only the provided game tools.\n"
    )
    reg = GameRegistry().discover_builtins()
    suite = load_suite("official", resolve_paths())
    puzzle = suite.puzzles_by_game["sokoban"][0]
    inst = reg.get("sokoban").create_instance(puzzle)
    prompt = build_task_prompt(inst)
    assert inst.system_prompt() in prompt
    assert inst.initial_message() in prompt
    assert "[GAME_TERMINAL:" in prompt
    assert "sokoban" not in prompt.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest cli/tests/test_models_and_prompt.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'puregamebench_cli'`

- [ ] **Step 3: Implement `cli/puregamebench_cli/__init__.py`, `models.py`, and `prompt.py`**

- In `models.py`: implement exact constants, `agent_label_for_llm_type`, `map_effort_for_backend`, `CliTarget`, `parse_target_spec` (split backend on first `:`; aliases `claude`/`cc`, `codex`/`cx`; if `rest.rsplit("@", 1)` suffix is in `VALID_EFFORTS`, split it; reject empty model or unknown backend), and `normalize_tool_name(..., *, allow_unprefixed: bool = False)` (requires explicit `mcp__<server_name>__<tool>`, `<server_name>.<tool>`, or `<server_name>:<tool>` prefix AND membership in `allowed_tools` when provided; bare unprefixed names return `(False, raw_name)` unless `allow_unprefixed=True`).
- In `prompt.py`: define exact `CLAUDE_SYSTEM_PROMPT` & `CODEX_SYSTEM_PROMPT`, `system_prompt_for_backend`, and `build_task_prompt` (concatenates `instance.system_prompt()`, `instance.initial_message()`, and a 3-line neutral protocol footer listing available `game` MCP tool names from `instance.tools()` and requiring immediate stop upon `[GAME_TERMINAL: ...]`).

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest cli/tests/test_models_and_prompt.py -v`
Expected: PASS (4 passed)

---

### Task 2: Sidecar Event Stream & Pure-Python Stdio MCP Server

**Files:**
- Create: `cli/puregamebench_cli/sidecar.py`
- Create: `cli/puregamebench_cli/mcp_server.py`
- Test: `cli/tests/test_mcp_server.py`

**Interfaces:**
- Consumes: `puregamebench.core.protocol` (`LevelLimits`, `PuzzleSpec`, `StepBudget`, `TerminalReason`), `puregamebench.core.registry.GameRegistry` (`GameRegistry().discover_builtins()`), `puregamebench.core.events.EventBus`
- Serialization contract shared with Task 5 (`runner.py`):
  - `PGB_CLI_PUZZLE_FILE`: JSON file containing `dataclasses.asdict(puzzle)` (deserialized via `PuzzleSpec(**raw)`).
  - `PGB_CLI_META_JSON`: JSON string `{"attempt_id": str, "run_id": str, "limits": dataclasses.asdict(limits)}` (deserialized via `LevelLimits(**meta["limits"])`).
- Produces:
  - `cli/puregamebench_cli/sidecar.py`:
    - `SidecarWriter(path: Path)` with methods `write_init(payload: dict[str, Any]) -> None`, `write_tool_call(payload: dict[str, Any]) -> None`, `write_final(payload: dict[str, Any]) -> None`, `write_cleanup(payload: dict[str, Any]) -> None`. Every record automatically populates BOTH `t_mono_sec: float` (`time.monotonic()`, if not already present) AND `t_epoch_ms: int` (`time.time_ns() // 1_000_000`, if not already present), writes compact single-line JSON + `flush()` + `os.fsync()`.
    - `SidecarState` dataclass (`init_record: dict | None`, `tool_calls: list[dict]`, `final_record: dict | None`, `cleanup_record: dict | None`, `init_mono_sec: float | None`, `init_epoch_ms: int | None`, `terminal_mono_sec: float | None`, `terminal_epoch_ms: int | None`, `malformed_lines: int`).
    - `read_sidecar(path: Path) -> SidecarState` (line-by-line JSON parse; skips blank & corrupt/partial lines gracefully and increments `malformed_lines`).
    - `SidecarTailer(sidecar_path: Path, event_bus: EventBus, *, slot: int, run_id: str, attempt_id: str, game_id: str, level_id: str, poll_interval: float = 0.12)` with `start()`, `stop()`, properties `init_mono: float | None`, `init_epoch_ms: int | None`, `terminal_mono: float | None`, `terminal_epoch_ms: int | None`, `last_terminal: str | None` (publishes `frame_emitted` on each `type="tool_call"` record, capturing parent `time.monotonic()` & `time.time_ns() // 1_000_000` when `init` / `final` arrive as fallback alongside record timestamps).
  - `cli/puregamebench_cli/mcp_server.py`:
    - `TERMINAL_PRIORITY: dict[TerminalReason, int]` matching `core/runner.py` (`SOLVED` = 0 highest priority).
    - `GameMcpServer(puzzle: PuzzleSpec, limits: LevelLimits, sidecar: SidecarWriter, meta: dict[str, Any])` with `handle_message(msg: dict[str, Any]) -> dict[str, Any] | None`, `write_cleanup_if_needed() -> None` (writes `type="cleanup"` with `final_snapshot = instance.snapshot(reveal_secret=True)`, `final_ascii`, `final_rich`, `secret_truth = instance.public_secret_truth()` if `final` has not been written yet — without setting game terminal).
    - `run_stdio_server(stdin, stdout, stderr) -> int` (installs `SIGTERM` handler and wraps stdio loop in `try ... finally: server.write_cleanup_if_needed()`) and `if __name__ == "__main__":` entry reading `PGB_CLI_PUZZLE_FILE`, `PGB_CLI_SIDECAR_FILE`, `PGB_CLI_META_JSON`.

- [ ] **Step 1: Write failing tests in `cli/tests/test_mcp_server.py`**

Tests must assert:
1. `test_mcp_handshake_and_all_19_games_tools_list`: loads official suite (`load_suite("official", resolve_paths())`), verifies `initialize` echoes `protocolVersion` and `capabilities={"tools": {}}`, `notifications/initialized` returns `None`, `ping` returns `{}`, and `tools/list` succeeds with valid JSON Schema for all 19 games including hidden-state games (`blackbox`, `guess`, `minesweeper` preserving `puzzle.witness`).
2. `test_mcp_server_enforces_budget_solved_priority_and_terminal_lock`: simulates calls hitting `max_tool_calls` on the exact solving move (verifies `SOLVED` wins over `OUT_OF_CALLS`), appends `[GAME_TERMINAL: solved]` to tool feedback, writes `init` + `tool_call` + `final` (with `t_mono_sec`, `t_epoch_ms`, `reveal_secret=True`, and `secret_truth`) to `sidecar.jsonl`, and asserts subsequent `tools/call` returns `"Attempt has already ended (solved)..."` without modifying state or incrementing `tool_calls_used`.
3. `test_mcp_server_handles_string_and_null_arguments`: `arguments` passed as JSON string `'{"direction":"R"}'` or `None` is parsed cleanly without crashing JSON-RPC.
4. `test_read_sidecar_tolerates_truncated_tail_line_and_cleanup`: verifies `write_cleanup_if_needed()` writes `type="cleanup"` with `secret_truth` when non-terminal EOF occurs, AND appending `{"type":"tool_call","call_seq":2` (unterminated JSON) to `sidecar.jsonl` lets `read_sidecar()` recover prior valid records with `malformed_lines == 1`.
5. `test_mcp_server_stdio_subprocess_roundtrip`: spawns `sys.executable -m puregamebench_cli.mcp_server` over real pipes with `PGB_CLI_PUZZLE_FILE` (`0o600`, `dataclasses.asdict(puzzle)`) and `PGB_CLI_META_JSON`, sends `initialize` -> `tools/list` -> `tools/call` -> closes stdin, verifies single-line JSON-RPC responses on stdout, `cleanup` or `final` record in sidecar, and `SidecarTailer` publishing `frame_emitted` on `EventBus`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest cli/tests/test_mcp_server.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `cli/puregamebench_cli/sidecar.py` and `cli/puregamebench_cli/mcp_server.py`**

- In `sidecar.py`:
  - `SidecarWriter`: opens file in append UTF-8 mode, ensures `t_mono_sec` & `t_epoch_ms` exist on every record, writes compact `json.dumps(record, ensure_ascii=False) + "\n"`, flushes and calls `os.fsync(f.fileno())`.
  - `read_sidecar`: ignores blank lines; catches `json.JSONDecodeError` and increments `malformed_lines`; populates `init_record`, `tool_calls`, `final_record`, `cleanup_record`, `init_mono_sec`, `init_epoch_ms`, `terminal_mono_sec`, `terminal_epoch_ms`.
  - `SidecarTailer`: polls file offset every `poll_interval`, processes complete newline-terminated lines only (never partial lines), publishes `frame_emitted` with exact payload keys expected by `LiveStateTracker` / `TUI` / `WebLiveServer` (`slot`, `run_id`, `attempt_id`, `game_id`, `level_id`, `turn_idx`, `tool_name`, `action_label`, `valid`, `steps_delta`, `steps_in_chance`, `total_steps`, `tool_calls_used`, `chances_used`, `chance_reset`, `frames`, `snapshot`, `ascii`, `rich_markup`, `feedback_preview`).
- In `mcp_server.py`:
  - Load plugin via `GameRegistry().discover_builtins().get(puzzle.game_id)`.
  - Mirror `_terminal_priority`, `StepBudget`, `steps_in_chance`, `total_steps`, `tool_calls_used`, `chances_used`, `chance_reset`, `extra_metrics`, `_render_rich_str`, and `_format_action_label` from `core/runner.py`.
  - Never write anything except newline-delimited JSON-RPC responses to `stdout`; all error logs go strictly to `stderr`.
  - On startup in `GameMcpServer.__init__`: immediately write `type="init"` to `sidecar` with `initial_snapshot = instance.snapshot(reveal_secret=False)`, `initial_ascii`, `initial_rich`, `tools = instance.tools()`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest cli/tests/test_mcp_server.py -v`
Expected: PASS (5 passed)

---

### Task 3: Official CLI Backends (Claude Code & Codex Command Builders + Native Log Parsers)

**Files:**
- Create: `cli/puregamebench_cli/backends/__init__.py`
- Create: `cli/puregamebench_cli/backends/base.py`
- Create: `cli/puregamebench_cli/backends/claude_code.py`
- Create: `cli/puregamebench_cli/backends/codex.py`
- Test: `cli/tests/test_backends_parsers.py`

**Interfaces:**
- Consumes: Task 1 (`CliTarget`, `LLM_TYPE_CLAUDE_CODE`, `LLM_TYPE_CODEX`, `AGENT_CLAUDE`, `AGENT_CODEX`, `map_effort_for_backend`, `normalize_tool_name`, `system_prompt_for_backend`)
- Produces:
  - `cli/puregamebench_cli/backends/base.py`:
    - `ErrorKind = Literal["none", "quota_exhausted", "auth_failed", "rate_limited", "cli_error"]`
    - `ParsedToolCall` dataclass (`call_id: str`, `raw_name: str`, `tool_name: str`, `is_game_tool: bool`, `input: dict[str, Any]`, `result: str | None = None`)
    - `ParsedCliTurn` dataclass (`turn_index: int`, `t_start_epoch_ms: int | None`, `t_end_epoch_ms: int | None`, `reasoning_excerpt: str`, `assistant_text: str`, `tool_calls: list[ParsedToolCall]`, `input_tokens: int`, `cache_read_tokens: int`, `cache_creation_tokens: int`, `output_tokens: int`, `stop_reason: str`, `raw_assistant_message: dict[str, Any] | None`)
    - `ParsedCliSession` dataclass (`backend: str`, `session_id: str | None`, `log_path: str | None`, `reported_model: str | None`, `turns: list[ParsedCliTurn]`, `disallowed_tools: list[str]`, `error_kind: ErrorKind = "none"`, `error_message: str = ""`, `fallback_input_tokens: int = 0`, `fallback_cache_read_tokens: int = 0`, `fallback_cache_creation_tokens: int = 0`, `fallback_output_tokens: int = 0`, `cli_version: str | None = None`)
    - `SandboxConfig` dataclass (`work_dir: Path`, `private_dir: Path`, `puzzle_file: Path`, `sidecar_file: Path`, `benchmark_md: Path`, `stdout_file: Path`, `stderr_file: Path`, `attempt_id: str`, `session_uuid: str`, `repo_root: Path`, `meta_json: str`, `python_executable: str`)
    - `CliBackend` Protocol (`backend_name`, `llm_type`, `agent`, `prepare_sandbox`, `build_command`, `locate_session_log`, `parse_session`, `doctor_check`)
    - `classify_error_text(text: str) -> ErrorKind` — ONLY called on structured error envelopes or non-zero exit stderr (never on normal model reasoning text!). Priority order:
      1. `"auth_failed"` (`unauthorized`, `authentication`, `auth failed`, `not logged in`, `please login`, `login required`, `invalid api key`, `token expired`, `401`, `403`, `forbidden`)
      2. `"rate_limited"` (`429`, `rate limit`, `rate_limit`, `too many requests`, `overloaded`, `529`, `try again later`)
      3. `"quota_exhausted"` (`usage limit`, `5-hour`, `5 hour`, `weekly limit`, `monthly limit`, `quota`, `insufficient_quota`, `credits`, `billing`, `plan limit`, `spend limit`)
      4. `"cli_error"` fallback.
    - `get_backend(name: Literal["claude", "codex"], *, executable: str | None = None, **opts) -> CliBackend`

- [ ] **Step 1: Write failing tests in `cli/tests/test_backends_parsers.py`**

Tests must assert:
1. `test_claude_build_command_flags_and_mcp_json`: verifies `game-mcp.json` contains `mcpServers.game` with `PYTHONPATH`, `PGB_CLI_PUZZLE_FILE`, `PGB_CLI_SIDECAR_FILE`, `PGB_CLI_META_JSON`; verifies command includes `-p`, `--system-prompt-file`, `--strict-mcp-config`, `--mcp-config`, `--tools`, `""`, `--disable-slash-commands`, `--setting-sources`, `""`, `--allowedTools`, `mcp__game__*`, `--permission-prompts`, `none`, `--no-chrome`, `--output-format`, `stream-json`, `--verbose`, `--session-id`, `--model`, `--effort`, and NEVER contains `--bare` or `--no-session-persistence`; verifies `effort="none"` omits `--effort` and `effort="minimal"` passes `low`.
2. `test_codex_build_command_flags_and_effort_mapping`: verifies command includes `-c project_doc_max_bytes=0`, `-c model_instructions_file=...`, `-c approval_policy="never"`, `-c web_search="disabled"`, `-c mcp_servers.game.*`, `-c model_reasoning_effort="xhigh"` when target effort is `"max"`, `exec`, `--ignore-user-config`, `--ignore-rules`, `--skip-git-repo-check`, `-C`, `--sandbox read-only`, all 27 `--disable` features, `--json`, `-m`, `-`, and NEVER includes `--ephemeral`, `--search`, or `--trust` by default.
3. `test_claude_parser_deduplicates_message_id_usage`: constructs realistic `~/.claude/projects/.../<uuid>.jsonl` where 3 `type="assistant"` rows share `message.id="msg_01"` (`thinking`, `text`, `tool_use` for `mcp__game__move`) each repeating `usage={input_tokens: 100, cache_read_input_tokens: 900, cache_creation_input_tokens: 200, output_tokens: 50}`; verifies parsed `turns` has 1 turn with `input_tokens == 1200`, `cache_read_tokens == 900`, `cache_creation_tokens == 200`, `output_tokens == 50`, merged `reasoning_excerpt`, `assistant_text`, and normalized tool call `("move", is_game_tool=True)`. Also tests stdout fallback scanning non-game tools into `disallowed_tools` when session log is missing.
4. `test_claude_parser_exit_zero_is_error_and_rate_limit_priority`: parses `stream-json` stdout containing `{"type":"result","is_error":true,"result":"You have hit your 5-hour usage limit"}` with exit code `0` -> asserts `error_kind == "quota_exhausted"`; verifies `"429 Rate limit exceeded"` classifies as `"rate_limited"` (NOT `"quota_exhausted"`!).
5. `test_codex_parser_rollout_tokens_mcp_tool_call_and_disallowed_tools`: parses realistic `codex exec --json` stdout (`{"type":"thread.started","thread_id":"019d-..."}`) + rollout JSONL containing:
   - `response_item` `function_call` with `name="mcp__game__move"` and JSON-string `arguments='{"direction":"R"}'` -> normalized as `(True, "move")` with dict `input={"direction": "R"}`;
   - `response_item` `mcp_tool_call` with separated `{"server": "game", "tool": "move", "arguments": {"direction": "L"}}` -> combined as `mcp__game__move` and normalized as `(True, "move")` (NOT flagged as policy violation!);
   - duplicate consecutive `event_msg` `token_count` rows carrying identical `info.total_token_usage` (`input_tokens=1500, cached_input_tokens=1000, output_tokens=80`) -> counted ONCE (`input_tokens == 1500`, NOT 3000 and NOT 2500!);
   - a `web_search_call` or `local_shell_call` -> flagged in `disallowed_tools`.
   Also tests stdout fallback scanning non-game items into `disallowed_tools` when rollout log is missing.
6. `test_codex_parser_turn_failed_maps_to_error_kind`: parses stdout `{"type":"turn.failed","error":{"message":"Authentication expired, please login"}}` -> asserts `error_kind == "auth_failed"`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest cli/tests/test_backends_parsers.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `backends/base.py`, `backends/claude_code.py`, `backends/codex.py`, `backends/__init__.py`**

- `claude_code.py`:
  - `locate_session_log`: check `<claude_projects_dir>/<encoded-cwd>/<session_uuid>.jsonl` first, then glob `<claude_projects_dir>/*/<session_uuid>.jsonl` (allow overriding `claude_home` for tests).
  - `parse_session`: group `type=="assistant"` entries by `message.id` preserving first-seen turn order; merge `content` blocks (`thinking`, `text`, `tool_use`), keep last non-empty `usage` dict; compute Anthropic canonical `input_tokens = raw_in + cache_read + cache_creation`; flag any `tool_use` where `normalize_tool_name(name, allowed_tools=allowed_tools)[0]` is `False` into `disallowed_tools`; ALSO scan `cli_stdout.jsonl` (including when native session log is missing!) for any non-game `tool_use` blocks, `result` / `error` frames (`is_error: true`, `subtype`, fallback token totals, `reported_model`).
  - Support optional `permission_mode: str | None = None` & `use_system_prompt_file: bool = True` capability flags (defaulting to `--system-prompt-file` and `--permission-prompts none` per spec).
- `codex.py`:
  - `CODEX_DISABLED_FEATURES` tuple containing all 27 features (`shell_tool`, `shell_snapshot`, `unified_exec`, `unified_exec_tty`, `apps`, `plugins`, `plugin_sharing`, `remote_plugin`, `hooks`, `memories`, `multi_agent`, `multi_agent_v2`, `browser_use`, `browser_use_external`, `browser_use_full_cdp_access`, `browser_annotation_api`, `in_app_browser`, `in_app_local_automation`, `computer_use`, `image_generation`, `pets`, `sleep_tool`, `goals`, `view_image`, `code_mode_host`, `mcp_connection_sharing`, `skill_mcp_dependency_install`).
  - `build_command`: properly formats TOML literals for `-c` overrides (using `json.dumps` for strings/lists); supports optional `disable_web_search_config: bool = True` and optional `reusable_work_dir: Path | None = None` fallback (strictly under `tempfile.gettempdir()`, emptying contents before run, never touching `$CODEX_HOME`).
  - `locate_session_log`: extract `thread_id` from `cli_stdout.jsonl` (`type == "thread.started"`), then glob `<codex_home>/sessions/**/rollout-*-<thread_id>.jsonl`.
  - `parse_session`: track turns in rollout JSONL; handle `function_call` (decoding JSON-string `arguments` to dict) AND `mcp_tool_call` (combining separated `server` + `tool` fields into `f"mcp__{server}__{tool}"` before calling `normalize_tool_name`); compute per-turn tokens strictly from monotonic deltas of `info.total_token_usage` (skipping consecutive duplicate `token_count` events where `total_token_usage` did not increase; reconciling with `turn.completed` `usage` from stdout if rollout lacks token records); keep OpenAI canonical `input_tokens` un-inflated; flag EVERY non-game tool call (`web_search_call`, `local_shell_call`, `computer_call`, non-`game` MCP/function tools) from BOTH rollout JSONL and `cli_stdout.jsonl` (including fallback when rollout is missing!) into `disallowed_tools`; inspect `turn.failed` / `error` events for `error_kind`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest cli/tests/test_backends_parsers.py -v`
Expected: PASS (6 passed)

---

### Task 4: Backward-Compatible `Agent` Leaderboard Extension in `src/`

**Files:**
- Modify: `src/puregamebench/storage/db.py:336-488,1233-1305`
- Modify: `src/puregamebench/storage/exporter.py:142-212,316-388`
- Modify: `src/puregamebench/cli.py:888-958,1056-1120`
- Modify: `src/puregamebench/display/tui.py:98-194`
- Test: `cli/tests/test_leaderboard_agent.py`

**Interfaces:**
- Produces:
  - `src/puregamebench/storage/db.py`:
    - `LLM_TYPE_CLAUDE_CODE = "claude_code_cli"`, `LLM_TYPE_CODEX = "codex_cli"`
    - `agent_label_for_llm_type(llm_type: str | None) -> str` (`"Claude"`, `"Codex"`, else `"PGB"`)
    - `_build_hash_profiles(...)`: `mkey` includes `agent_label_for_llm_type(run.get("llm_type"))` so cohort matching separates same-model agents.
    - `_aggregate_leaderboard_cohort(...)`: dedup key `(model, thinking, agent, gid)`, group key `(model, thinking, agent)`, output entry includes `"agent": agent` and `"llm_type": representative_llm_type`.
    - `_rank_leaderboard_entries(...)`: tie-break suffix includes `e.get("agent", "PGB")`.
    - `BenchmarkDB.query_all_runs(..., llm_type: str | None = None)`
    - `BenchmarkDB.get_completed_levels(self, batch_id: str, *, include_agent: bool = False) -> set[tuple[...]]`: SQL `SELECT` includes `r.llm_type`; when `include_agent=False` (default) keeps exact 4-tuple `(game_id, model, thinking, level_id)` for 100% backward compatibility; when `include_agent=True` deduplicates `latest_by_key` by 5-tuple `(game_id, model, thinking, agent_label_for_llm_type(llm_type), level_id)` BEFORE filtering `api_error`/`interrupted` so another agent's later `api_error` never masks a completed level.
  - `src/puregamebench/storage/exporter.py`:
    - `_aggregate_custom_suites(...)`: keyed by `(model, thinking, agent)`, entry includes `"agent"` and `"llm_type"`.
    - `runs_out` entries include `"agent": agent_label_for_llm_type(r.get("llm_type"))`.
    - `attempts_index` entries include `"llm_type": parent_run.get("llm_type", "")` and `"agent": agent_label_for_llm_type(parent_run.get("llm_type"))`.
  - `src/puregamebench/cli.py`:
    - `_aggregate_runs_leaderboard(...)`: keyed by `(model, thinking, agent)`, entry includes `"agent"` and `"llm_type"`.
    - `_cmd_leaderboard_show`: displays `[agent]` in partial/legacy text listings.
  - `src/puregamebench/display/tui.py`:
    - `render_podium_ascii(...)`: adds compact `Agent` column (`PGB` / `Claude` / `Codex`, defaulting missing `agent`/`llm_type` to `PGB`).

- [ ] **Step 1: Write failing tests in `cli/tests/test_leaderboard_agent.py`**

Tests must assert:
1. `test_same_model_pgb_claude_codex_coexist`: inserts complete official runs for the same `(model="claude-opus-5-5", thinking="max")` under `llm_type="anthropic_message"` (`PGB`), `"claude_code_cli"` (`Claude`), and `"codex_cli"` (`Codex`), plus a second `PGB` run with `"openai_completion"` (verifies `"openai_completion"` and `"anthropic_message"` collapse as `"PGB"` keeping latest, while `PGB`, `Claude`, `Codex` remain 3 distinct leaderboard entries with `"agent"` field!).
2. `test_resume_completed_levels_isolates_agent`: in one batch, records completed `easy-01` for `(model="gpt-6.2-sol", thinking="max", llm_type="claude_code_cli")` AND a later `api_error` attempt on the same `easy-01` for `(model="gpt-6.2-sol", thinking="max", llm_type="codex_cli")` -> verifies `get_completed_levels(batch_id)` still returns 4-tuples (backward compat), `get_completed_levels(batch_id, include_agent=True)` STILL contains `("sokoban", "gpt-6.2-sol", "max", "Claude", "easy-01")` (not masked by Codex's later `api_error`!) and does NOT contain `"Codex"`, and `query_all_runs(batch_id=batch_id, llm_type="claude_code_cli")` returns only the Claude run.
3. `test_exporter_and_cli_leaderboard_include_agent`: runs `export_static_site`, `_aggregate_runs_leaderboard`, and `render_podium_ascii`, verifying `index.json` `official.leaderboard`, `custom.suites[].leaderboard`, `runs`, `attempts_index` all carry `"agent"` (`PGB`/`Claude`/`Codex`), and `render_podium_ascii` renders `Agent` column cleanly both with and without explicit `agent` field on input entries.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest cli/tests/test_leaderboard_agent.py -v`
Expected: FAIL with `ImportError` / assertion failures

- [ ] **Step 3: Apply minimal backward-compatible edits to `db.py`, `exporter.py`, `cli.py`, and `tui.py`**

- Keep every existing method signature backward-compatible (all new parameters keyword-only with defaults).
- In `tui.py` `render_podium_ascii`: resolve `agent = str(_field(entry, "agent") or agent_label_for_llm_type(_field(entry, "llm_type")))`, add `{'Agent':<6}` column between `Rank` and `Model (Thinking)`, adjust separator `width` accordingly, and verify existing `tests/core/test_display_exporter_cli.py` and `tests/core/test_config_legacy.py` stay 100% green.

- [ ] **Step 4: Run new tests + full existing Python regression suite**

Run: `.venv/bin/pytest cli/tests/test_leaderboard_agent.py tests/ -v`
Expected: ALL PASS (zero regressions in `tests/`)

---

### Task 5: Reconciler, Level Runner, Single-Instance Serial Orchestrator & CLI Entry

**Files:**
- Create: `cli/puregamebench_cli/reconciler.py`
- Create: `cli/puregamebench_cli/runner.py`
- Create: `cli/puregamebench_cli/orchestrator.py`
- Create: `cli/puregamebench_cli/cli.py`
- Create: `cli/run_cli.py`
- Test: `cli/tests/test_reconciler.py`
- Test: `cli/tests/test_runner_and_orchestrator.py`

**Interfaces:**
- Consumes: Tasks 1–4 (`BenchmarkDB.get_completed_levels(..., include_agent=True)`, `BenchmarkDB.query_all_runs(..., llm_type=...)`, `agent_label_for_llm_type`), existing `puregamebench` storage/display (`HeadlessDisplay`, `TUI`, `WebLiveServer`)/suite/config modules.
- Produces:
  - `cli/puregamebench_cli/reconciler.py`:
    - `ReconciledAttempt` dataclass (mirrors `LevelAttemptResult` fields + `replay_data: dict[str, Any]`, `log_records: list[dict[str, Any]]`, `error_kind: ErrorKind`, `policy_violation: bool`, `disallowed_tools: list[str]`)
    - `reconcile_attempt(*, attempt_id, run_id, plugin, puzzle, limits, target, task_prompt, sidecar_state, parsed_session, proc_start_mono, proc_end_mono, proc_start_epoch_ms, started_at, finished_at, exit_code, timed_out, cold_start_timed_out, interrupted, cli_command_redacted, replay_relpath, raw_log_relpath) -> ReconciledAttempt`
  - `cli/puregamebench_cli/runner.py`:
    - `CliLevelOutcome` dataclass (`result: LevelAttemptResult`, `error_kind: ErrorKind`, `error_message: str`, `policy_violation: bool`)
    - `run_cli_level(*, target, backend, plugin, puzzle, limits, run_id, batch_id, slot, db, event_bus, replays_dir, logs_dir, data_root, repo_root, stop_event, level_index=1, levels_total=1, keep_sandbox=False, cold_start_timeout_sec=45.0, post_terminal_grace_sec=15.0) -> CliLevelOutcome`
  - `cli/puregamebench_cli/orchestrator.py`:
    - `compute_cli_ranking(stats_by_key: dict[tuple[str, str, str], ModelBatchStats], targets_by_key: dict[tuple[str, str, str], CliTarget]) -> list[RankedModel]` (groups by `(model, thinking, agent)` and sets `RankedModel.llm_type`, avoiding `core.orchestrator.compute_ranking` which collapses same-model agents).
    - `CliOrchestrator(db, event_bus, replays_dir, logs_dir, data_root, repo_root, *, max_consecutive_errors=3, keep_sandbox=False, backends=None, model_price_map=None)`
    - `run_batch(*, targets, suite_type, suite_id, suite_version, suite_manifest_hash, game_file_hashes, plugins_by_game, puzzles_by_game, expected_counts_by_game, limits_by_game, stop_event, resume_batch_id=None, cli_args_meta=None) -> BatchSummary`
    - Properties `last_batch_id: str | None`, `halted_targets: dict[str, str]` (target key -> halt reason).
  - `cli/puregamebench_cli/cli.py` + `cli/run_cli.py`:
    - `main(argv: Sequence[str] | None = None) -> int` supporting `run` and `doctor`.

- [ ] **Step 1: Write failing tests in `cli/tests/test_reconciler.py` and `cli/tests/test_runner_and_orchestrator.py`**

`test_reconciler.py` asserts:
1. `test_reconciler_truncates_duration_and_strips_post_terminal_turn`: sidecar has `init` at `t_mono_sec=102.0, t_epoch_ms=1700000102000`, `tool_call` solving at `t_mono_sec=110.0, t_epoch_ms=1700000110000` (`terminal_mono=110.0s`), `proc_start_mono=100.0s`, `proc_end_mono=122.0s`, `proc_start_epoch_ms=1700000100000` (2s cold start + 12s wrap-up turn with 500 input / 80 output tokens). Asserts:
   - `duration_ms == 8000`, `extra_metrics["effective_duration_ms"] == 8000`, `extra_metrics["cli_wall_duration_ms"] == 22000`;
   - `replay_data["duration_ms"] == 8000`, `len(replay_data["turns"]) == 1` (wrap-up turn stripped!), and `max(t["t_end_ms"] for t in replay_data["turns"]) <= 8000`;
   - Total `input_tokens` & `output_tokens` INCLUDE the wrap-up turn's 500 / 80 tokens, and `log_records` keeps all turns (including wrap-up turn) + `cli_session` header.
2. `test_reconciler_multi_tool_terminal_boundary_and_replay_fallback`:
   - Same turn emits 2 tool calls where call #1 solves and call #2 was blocked by MCP terminal lock (only 1 sidecar `tool_call`): asserts no IndexError, call #2 in that turn has `executed=False, result="Attempt has ended."`, and any subsequent turn is stripped.
   - When `sidecar_state.final_record` AND `cleanup_record` are `None` (simulating `SIGKILL`), `reconcile_attempt` uses `plugin.create_instance(puzzle)` + recorded `sidecar_state.tool_calls` to populate non-null `initial_snapshot`, `final_snapshot`, and `secret_truth` (tested on a hidden-state game like `guess` or `minesweeper`).
3. `test_reconciler_policy_violation_overrides_solved`: sidecar records `SOLVED`, `parsed_session.disallowed_tools = ["web_search_call"]` -> asserts `passed is False`, `score == 0.0`, `terminal == TerminalReason.FAILED_FINAL_ATTEMPT`, `extra_metrics["policy_violation"] is True`, `extra_metrics["disallowed_tools"] == ["web_search_call"]`.
4. `test_reconciler_exit_zero_structured_error_maps_to_api_error`: no sidecar terminal, `exit_code == 0`, `parsed_session.error_kind == "quota_exhausted"` -> asserts `terminal == TerminalReason.API_ERROR` (resumable, NOT `EMPTY_RESPONSE_LIMIT`).
5. `test_reconciler_missing_cli_log_falls_back_to_sidecar`: `parsed_session.turns == []`, sidecar has 2 tool calls -> asserts valid `replay_data["turns"]` of length 2 generated directly from sidecar frames.

`test_runner_and_orchestrator.py` asserts:
1. `test_fake_claude_and_codex_e2e_single_instance_isolation_and_is_complete`: uses executable fake Python scripts mimicking `claude` and `codex` (driving real `python -m puregamebench_cli.mcp_server` via stdio, checking `os.getcwd()` is empty `work/` under temp dir outside repo without `puzzle.json` or `suites/`, verifying an active-process lockfile never sees `>1` concurrent CLI subprocess even when 2 targets with identical `(model, thinking)` are passed!). Asserts:
   - Both targets finish cleanly and `BatchSummary.ranking` contains 2 distinct `RankedModel` rows (one `claude_code_cli`, one `codex_cli`);
   - `data/replays/<id>.json` and `data/logs/<id>.jsonl` exist and match schema;
   - `data/benchmark.db` stores `llm_type="claude_code_cli"` and `"codex_cli"` with original `model` and `thinking="max"`, `cli_applied_effort` is `"max"` / `"xhigh"`;
   - Passing `expected_counts_by_game={"sokoban": 15}` while running 1 level leaves `runs.is_complete == 0` (does NOT pollute official leaderboard!).
2. `test_circuit_breaker_halts_on_quota_zero_disables_count_and_resumes_cleanly`:
   - Fake CLI fails level 1 with `quota_exhausted` -> halts that target immediately, records `halted_targets`, then `--resume <batch_id>` (including reloading `targets` from `batches.cli_args_json` without repeating `--targets`!) completes remaining levels without duplicating earlier completed levels or colliding across agents' `run_id`s.
   - `max_consecutive_errors=0` does NOT trigger count-based halt on consecutive `API_ERROR`s; non-`API_ERROR` resets the consecutive error counter.
3. `test_cli_rejects_concurrency_flags_opt_in_default_and_doctor`: verifies `--concurrency` and `--level-workers` are rejected by argparse, default `--games all` excludes `OPT_IN_ONLY_GAMES`, and `main(["doctor"])` exits cleanly with structured report.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest cli/tests/test_reconciler.py cli/tests/test_runner_and_orchestrator.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `reconciler.py`, `runner.py`, `orchestrator.py`, `cli.py`, and `cli/run_cli.py`**

- `reconciler.py`:
  - Anchor `t=0` at `sidecar_state.init_mono_sec` (fallback `proc_start_mono`) and epoch anchor at `sidecar_state.init_epoch_ms` (fallback `proc_start_epoch_ms`).
  - Truncate `duration_ms == effective_duration_ms == replay.duration_ms` at `terminal_mono - init_mono`; project `ParsedCliTurn` epoch timestamps via `epoch_ms - init_epoch_ms` clamped to `[0, duration_ms]`; handle multi-tool turns crossing terminal boundary (`executed=False, result="Attempt has ended."`); strip ONLY turns strictly after the terminal turn from `replay.turns[]` while keeping all turns & tokens in totals and `log_records`.
  - If `sidecar_state.final_record` is missing, use `sidecar_state.cleanup_record` if present; otherwise instantiate `plugin.create_instance(puzzle)` and replay `sidecar_state.tool_calls` to obtain `initial_snapshot`, `final_snapshot(reveal_secret=True)`, `secret_truth`, and `tools`.
  - Enforce 2A policy violation override (`passed=False, score=0.0, FAILED_FINAL_ATTEMPT, policy_violation=True, disallowed_tools=[...]`) and 4A structured-error -> `API_ERROR` priority.
- `runner.py`:
  - Create sandbox strictly under `tempfile.mkdtemp(prefix=f"pgb-cli-{attempt_id}-")` (outside `<repo_root>`) with `work/` (empty) and `private/` (`0o700`), `puzzle.json` (`0o600`, `dataclasses.asdict(puzzle)`), `benchmark.md`, optional `game-mcp.json`.
  - Emit `level_started` with `level_index`, `levels_total`, and `"snapshot": initial_snapshot` (exact key expected by `display/_state.py:268`).
  - Strip `CLAUDECODE` and `CLAUDE_CODE_ENTRYPOINT` from subprocess `env`; launch with `start_new_session=True`, redirect `stdout`/`stderr` directly to open file handles `private/cli_stdout.jsonl` and `private/cli_stderr.log`, write `task_prompt` to `proc.stdin` and immediately close `proc.stdin`.
  - Watchdog loop (`stop_event`, 45s cold-start timeout, `init_mono + limits.max_duration_sec` with `proc_start_mono + 45 + limits.max_duration_sec` hard cap, 15s post-terminal grace -> `SIGTERM` -> 3s -> `SIGKILL`) + `finally` `-pgid` cleanup.
  - Persist order: `write_replay_atomic` -> `RawTrajectoryWriter` -> `db.record_attempt` -> `event_bus.publish("level_finished", ...)`.
- `orchestrator.py`:
  - Strict single-instance serial loop (outer loop over `targets`, inner loop over `game_id` and `puzzles`, single `slot=0` — zero `ThreadPoolExecutor` / `ProcessPoolExecutor`).
  - Pass `expected_count=max(expected_counts_by_game.get(game_id, 0), len(puzzles))` to `db.upsert_run(...)`.
  - On `--resume`, preload existing runs via `db.query_all_runs(batch_id=batch_id, game_id=game_id, model=target.model, thinking=target.effort, llm_type=target.llm_type)` and completed levels via `db.get_completed_levels(batch_id, include_agent=True)`; seed `model_started` with prior skipped attempts.
  - Circuit breaker: immediate halt on `quota_exhausted` / `auth_failed`; count halt ONLY when `self.max_consecutive_errors > 0 and consecutive_api_errors >= self.max_consecutive_errors`; reset `consecutive_api_errors = 0` on every non-`API_ERROR`.
  - Compute ranking via `compute_cli_ranking` (grouped by `(model, thinking, agent)` with `total_cost_usd` from `model_price_map` if available) and finalize batch via `db.upsert_batch(batch_id, status=..., finished_at=..., ranking=[asdict(r) for r in ranking])` + `db.flush()`.
- `cli.py` & `run_cli.py`:
  - `run_cli.py` prepends `<repo>/src` and `<repo>/cli` to `sys.path` and invokes `puregamebench_cli.cli.main()`.
  - `cli.py` supports `run` (display modes `none|tui|web|tui,web` using `HeadlessDisplay` / `TUI` / `WebLiveServer`, optional `--config` for `build_model_price_map` + `db.query_renamed_model_prices()`, default `--games all` excluding `OPT_IN_ONLY_GAMES` matching `src/puregamebench/cli.py`, optional `--targets` when `--resume <batch_id>` is passed by loading `targets` + `level_ids_by_game` from `batches.cli_args_json` with suite hash check, `Ctrl+C` `stop_event`, printing `Session ID` & exact `--resume` command) and `doctor` (zero-token probe of `claude`, `codex`, `puregamebench`, and official suite).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest cli/tests/test_reconciler.py cli/tests/test_runner_and_orchestrator.py -v`
Expected: PASS

---

### Task 6: Backward-Compatible `Agent` Leaderboard UI, Live Arena & 3D Replay Labels in `web/`

**Files:**
- Modify: `web/src/types.ts`
- Modify: `web/src/pages/LeaderboardPage.ts`
- Modify: `web/src/pages/LiveArenaPage.ts`
- Modify: `web/src/components/rankingTable.ts`
- Modify: `web/src/components/efficiencyChart.ts`
- Modify: `web/src/pages/ParallelReplayPage.ts`
- Modify: `web/src/pages/RunDetailPage.ts`
- Modify: `web/src/components/paneHud.ts`
- Modify: `web/src/styles.css`
- Test: `web/src/components/__tests__/agentLeaderboard.test.ts`
- Rebuild: `web/dist/` (`npm run build`)

**Interfaces:**
- Consumes: Task 4's `index.json` fields (`agent`, `llm_type`) with full fallback for legacy `index.json` lacking `agent`.
- Produces:
  - `web/src/types.ts`: `AgentType = "PGB" | "Claude" | "Codex"`, `agentLabel(llmType?: string | null, agent?: string | null): AgentType`, optional `agent?: string` on `RunRecord`, `LeaderboardEntry`, `RankedModel`, `AttemptIndexEntry`, optional `llm_type?: string` on `AttemptIndexEntry`.
  - `web/src/components/rankingTable.ts`: `agentBadgeHtml(agent?: string, llmType?: string): string` + `Agent` column/badge in aggregated & historical tables.
  - `web/src/pages/LeaderboardPage.ts`:
    - `aggregateRunsFrontend` keyed on `${r.model}\0${r.thinking}\0${agent}\0${r.game_id}`, `rankInPlace` tie-break includes `agent`.
    - Top toolbar adds `Agent` select filter (`All Agents` / `PGB` / `Claude` / `Codex`).
    - `useCanonicalPrebuilt` MUST include `&& agentFilter === "all"` so selecting an Agent never returns unfiltered prebuilt leaderboard rows.
    - All 3 cohort branches (`official`, `custom`, `legacy`) filter `filteredRuns` by `agentLabel(r.llm_type, r.agent)`.
    - `filterLegacyRuns(runs, thinkingFilter = "all", gameFilter = "all", agentFilter = "all")` adds `agentFilter` as 4th optional parameter so `web/src/scenes/__tests__/fixes.test.ts:505` remains 100% compatible.
    - Top KPI cards (`Top Score Leader`, `Best Score/Token`) include `[Agent]` badge/label.
  - `web/src/pages/LiveArenaPage.ts`: update `slotSignature` to include `${s.slot}:${s.model}:${s.thinking}:${s.llm_type}` (so single-slot serial target switches refresh badges cleanly), and render `agentBadgeHtml` in `createPaneCard` & `renderPodium`.
  - `efficiencyChart.ts`, `ParallelReplayPage.ts`, `RunDetailPage.ts`, `paneHud.ts`: display `Agent` pill/label alongside model & thinking (including heatmap `hm-row-head` and scatter tooltips/labels) so same-model `PGB` vs `Claude` vs `Codex` comparisons are unambiguous.

- [ ] **Step 1: Write failing web unit test in `web/src/components/__tests__/agentLeaderboard.test.ts`**

Tests must assert:
1. `agentLabel` maps `"claude_code_cli"` -> `"Claude"`, `"codex_cli"` -> `"Codex"`, `"openai_completion"` / `"anthropic_message"` / `"openai_response"` / `undefined` -> `"PGB"`, and respects explicit `agent` override.
2. `aggregateRunsFrontend` keeps same `(model, thinking)` with `PGB`, `Claude`, `Codex` as 3 separate entries with distinct `agent`, while deduplicating `openai_completion` + `anthropic_message` under `PGB`.
3. `filterLegacyRuns` works with 3 positional args (legacy compat) AND filters cleanly when 4th `agentFilter` arg (`"Claude"`, `"Codex"`, `"PGB"`) is passed.
4. `agentBadgeHtml` renders distinct CSS classes (`badge-agent-pgb`, `badge-agent-claude`, `badge-agent-codex`).

- [ ] **Step 2: Run web test to verify it fails**

Run: `cd web && npm test`
Expected: FAIL with missing `agentLabel` / `agentBadgeHtml` exports

- [ ] **Step 3: Implement `web/src/` updates and styles, then run `npm test` and `npm run build`**

- Add `.badge-agent-pgb`, `.badge-agent-claude`, `.badge-agent-codex` pill styles in `web/src/styles.css` matching the existing dark theme.
- Run: `cd web && npm test && npm run build`
Expected: ALL web tests pass (including `fixes.test.ts` and `agentLeaderboard.test.ts`) and `web/dist/` builds with exit code 0.

---

### Task 7: Minimal Online CLI Command Verification & `README.md` Documentation Update

**Files:**
- Modify: `README.md`
- Possibly patch minor flag compatibility in `cli/puregamebench_cli/backends/{claude_code,codex}.py` ONLY if live minimal command test exposes a real `claude 2.1.348` / `codex 0.178.0` flag nuance (and add regression unit test for it).

- [ ] **Step 1: Run zero-token environment check**

Run: `.venv/bin/python cli/run_cli.py doctor`
Expected: Exit 0, reports detected `claude` (`2.1.348`) and `codex` (`0.178.0`) versions, flags, and official suite status.

- [ ] **Step 2: Run minimal single-level command-correctness verification (STRICTLY 1 level per CLI, NO full benchmark)**

Run 1 easiest single level (e.g. `guess` `--levels easy-01` or `sokoban` `--levels easy-01`) into a temporary throwaway `--data-dir /tmp/pgb-cli-smoke` separately for `claude` and `codex` to verify:
1. Command flags are accepted by `claude 2.1.348` and `codex 0.178.0` (including `--system-prompt-file`, MCP permission auto-approval, Codex `-c web_search="disabled"`, Codex untrusted-dir MCP startup or reusable empty workdir fallback);
2. MCP stdio server starts, lists game tools, executes tool calls, and writes `sidecar.jsonl`;
3. Zero non-game tools are called;
4. Native session JSONL log is located and parsed with non-zero tokens into valid `replays/<id>.json`, `logs/<id>.jsonl`, and `benchmark.db` row (`llm_type="claude_code_cli"` / `"codex_cli"`).
5. Remove `/tmp/pgb-cli-smoke` after inspection (never pollute repo `data/benchmark.db`).

- [ ] **Step 3: Update `README.md` and run complete offline verification**

- Document `cli/run_cli.py run` and `cli/run_cli.py doctor`, supported backends (`claude` / `codex`), single-instance sequential execution, isolation/anti-cheat guarantees, and leaderboard `Agent` (`PGB` / `Claude` / `Codex`) display/filtering.
- Run full verification suite:
  - `.venv/bin/pytest tests/ cli/tests/ -v`
  - `cd web && npm test && npm run build`
Expected: 100% PASS with zero regressions.
