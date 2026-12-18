# Phase 0 & Phase 1: Core Framework, Dual-Mode 3D Leaderboard & Existing 3-Game Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor the repository into a clean pure-Python `src/puregamebench/` package, build a complete foundation supporting 3-protocol reasoning continuation, 512K turn-atomic truncation, 3-LLM concurrent live testing (`none`/`tui`/`web`/`tui,web` + 1/2/3 ranking + `--resume`), SQLite + static Leaderboard (including 3-way parallel Three.js 3D replay matched by `puzzle_hash`), and migrate `sokoban`, `cube`, and `bridge_lab` to freeze `official v0.1` (81 puzzles).

**Architecture:** `core/` defines `GamePlugin`/`GameInstance`/`StepBudget` and `EventBus`, completely decoupled from specific games, displays, and persistence; concurrency uses per-model dedicated threads (`ThreadPoolExecutor`, synchronous `LLMClient`) + monotonic `deadline` + `stop_event` stream abort; persistence uses a single-writer queue that atomically writes `attempt_id` replay JSONs before committing to SQLite (WAL), while display consumers read from independent bounded queues to prevent backpressure; the Vite+TS+Three.js frontend uses a single `WebGLRenderer` + per-viewport overlay DOM `OrbitControls` to power both live arena and static parallel replay.

**Tech Stack:** Python >= 3.11 (`anthropic`, `openai`, `pyyaml`, `rich`, `numpy`, `sqlite3`; optional `[web]` `websockets`; `[dev]` `pytest`, `build`), Node.js >= 20 (Vite, TypeScript, Three.js).

**Spec:** [docs/superpowers/specs/2026-12-04-puregamebenchmark-upgrade-design.md](../specs/2026-12-04-puregamebenchmark-upgrade-design.md)

## Global Constraints

- **Python Version & Zero C Dependencies**: `>= 3.11` (host `3.14.4`); strictly forbid introducing required dependencies that need `gcc`/`cmake`/`rust` compilation.
- **Workspace Protection**: The repository currently has 6 uncommitted modifications (`README.md`, `bridge_lab/engine.py`, `bridge_lab/test_engine.py`, `cube/game.py`, `cube/test.py`, `tests/test_games.py`) and 232 staged deletions (`logs/`, `results/`); migration must build on the latest workspace contents, and **must not** run `git reset --hard`, `git checkout --`, or indiscriminate `git commit -a`. Every commit must use `git commit --only <files>` to commit only the files for the current task (except when explicitly cleaning up the `logs/`/`results/` index).
- **One-Way Dependencies**: `games/<id>/engine.py` may only depend on stdlib, `numpy`, and `games/_solvers/`; `core/` must not hardcode imports of specific games or display backends; `display/` and `storage/` may only subscribe to `EventBus` and read/write standard models.
- **English Prompts & `bridge_lab` Boundary**: Standardize on English prompts and `tool-use`; preserve `bridge_lab/engine.py` verbatim along with the Chinese assertions in `test_engine.py`, performing English diagnostic mapping only in `games/bridge_lab/plugin.py`.
- **No Unverified Exemptions**: Every `official` puzzle (strictly 9 `easy` + 9 `medium` + 9 `hard` = 27 puzzles per game) must carry an executable `witness`, pass `verify-suite` against the unmodified puzzle under real runner budgets, and satisfy monotonic `easy < medium < hard` tiering.
- **512K Truncation Hard Rule**: Global cap of `512_000` decimal tokens (or `min(512_000, max_context_tokens - output_reserve)` when a model is configured with a smaller `max_context_tokens`), reserving a 5% buffer; trim atomically by complete `(assistant + user tool_result)` turns; keep only a single `[History Truncated: ...]` notice.
- **No Raw Logs in Static Site**: `data/logs/<attempt_id>.jsonl` must never be exported to `data/site/`; wheel packaging must access `suites/official/` and `web/dist/` via `importlib.resources`.

## Review Focus

1. **Anthropic `BadRequestError` false downgrade & cache token undercounting**: Receiving a context-length 400 with `thinking=max` must never strip `thinking`/`betas`, and `input_tokens` must sum `cache_creation_input_tokens + cache_read_input_tokens` (pinned in **Task 3** tests).
2. **Last-step solve & single-batch overflow**: When `apply_tool_call` submits 10 steps while `remaining_steps=3` and the 3rd step solves the puzzle, the 4th step must not execute and the terminal reason must be `solved` rather than `out_of_steps` (pinned in **Task 6** and **Task 9/10** tests).
3. **Slow-drip stream exceeding wall clock & slow browser backpressure**: A stream dripping 1 char every 50ms past `max_duration_sec` must immediately `close()` and record `out_of_time`; a blocked display consumer must never stall workers or the persistence queue (pinned in **Task 5** and **Task 6** tests).
4. **`custom` same-ID puzzle mismatch & interrupted ranking skew**: Two `pgb generate` runs both producing `sokoban-easy-01` have different `puzzle_hash` values and must not be matched side-by-side on the replay page; on `Ctrl+C` interruption where model A finishes 5 puzzles and model B finishes 2, ranking must be computed strictly over the 2-puzzle intersection (pinned in **Task 6**, **Task 7**, and **Task 12** tests).
5. **Out-of-repo wheel execution**: Running `pgb verify-suite --suite official` and `pgb leaderboard build` from `/tmp` with the installed wheel must locate bundled suites and frontend static assets (pinned in **Task 12** verification).

---

## File Structure Overview

- `pyproject.toml` — `hatchling` or `setuptools` build config (force-including `suites/official` and `web/dist` into `puregamebench/_bundled/`), declaring `pgb = "puregamebench.cli:main"`, `[web]`, and `[dev]` extras.
- `src/puregamebench/core/` — `paths.py`, `config.py`, `protocol.py`, `registry.py`, `llm_client.py`, `context.py`, `events.py`, `runner.py`, `orchestrator.py`.
- `src/puregamebench/storage/` — `db.py`, `trajectory.py`, `replay.py`, `exporter.py`.
- `src/puregamebench/suites/` — `loader.py`, `generator.py`.
- `src/puregamebench/display/` — `headless.py`, `tui.py`, `web_server.py`.
- `src/puregamebench/games/{sokoban,cube,bridge_lab}/` — `(__init__, engine, generator, render, plugin).py` for each game.
- `src/puregamebench/cli.py` + `run.py` (thin compatibility shim).
- `suites/official/{manifest,sokoban,cube,bridge_lab}.json` (`v0.1`, 81 puzzles) + `suites/custom/.gitkeep`.
- `web/` — Vite + TS + Three.js (`engine3d/`, `scenes/{registry,sokoban,cube,bridge_lab}.ts`, `pages/{Leaderboard,RunDetail,ParallelReplay,LiveArena}.ts`, `api/`, `components/`).
- `tests/{core,storage,suites,games}/` — full unit tests and parameterized game contract `tests/games/contract.py`.

---

### Task 1: Phase 0 Directory Restructuring & Git Commits (Prior to Any New Feature Work)

**Files:**
- Create: `pyproject.toml`
- Create: `src/puregamebench/__init__.py`
- Create: `suites/custom/.gitkeep`
- Move (preserve uncommitted changes, **do not alter business logic yet**):
  - `bridge_lab/test_engine.py` → `tests/games/test_bridge_lab_engine.py` (add compatibility imports; keep legacy `common/`, `sokoban/`, `cube/`, `bridge_lab/` until Tasks 9–11 migration acceptance passes to avoid pointless double-moves)
- Modify: `.gitignore` (append `data/`, `suites/custom/*`, `!suites/custom/.gitkeep`, `web/node_modules/`, `web/dist/`)
- Test: `tests/core/test_packaging.py`

**Interfaces:**
- Produces: Clean Git baseline (historical `logs/`/`results/` tracking cleaned up, 6 existing uncommitted edits safely committed, directory skeleton in place), installable package `puregamebench` (`__version__ = "0.1.0"`), and `pgb` CLI entry point. **Only after this task is complete and committed to Git may work proceed to Task 2 and subsequent new features.**

- [ ] **Step 1: Separately commit the staged cleanup of historical run artifacts and the 6 existing code-edit baseline files**
  - First inspect `git status --short -- ':!logs' ':!results'` and `git diff --cached --stat | tail -n 5`.
  - Commit only the deletion tracking for `logs/` and `results/`: `git commit --only logs results -m "chore: untrack legacy logs and results"` (ensuring `.gitignore` ignores both).
  - Display `git diff --stat` of the 6 existing uncommitted files and commit them as a clean baseline: `git add README.md bridge_lab/engine.py bridge_lab/test_engine.py cube/game.py cube/test.py tests/test_games.py && git commit --only README.md bridge_lab/engine.py bridge_lab/test_engine.py cube/game.py cube/test.py tests/test_games.py -m "chore: snapshot existing engine and test edits before restructuring"`.
- [ ] **Step 2: Write failing packaging test `tests/core/test_packaging.py`**
  ```python
  def test_package_importable_and_versioned():
      import puregamebench
      assert isinstance(puregamebench.__version__, str) and puregamebench.__version__
  ```
- [ ] **Step 3: Run test to verify it fails**
  Run: `python3 -m unittest tests/core/test_packaging.py`
  Expected: FAIL (`ModuleNotFoundError: No module named 'puregamebench'`).
- [ ] **Step 4: Create `pyproject.toml`, `src/puregamebench/` directory skeleton, `suites/custom/.gitkeep`, update `.gitignore`, and move `bridge_lab/test_engine.py` into `tests/games/`**
  Configure `requires-python = ">=3.11"`; core dependencies `anthropic`, `openai`, `pyyaml`, `rich`, `numpy`; `[project.optional-dependencies]` defines `web = ["websockets>=12"]` and `dev = ["pytest>=8", "build>=1"]`; configure wheel resource mapping for `suites/official` → `puregamebench/_bundled/official` and `web/dist` → `puregamebench/_bundled/web_dist`; `git mv bridge_lab/test_engine.py tests/games/test_bridge_lab_engine.py` (keeping Chinese substring assertions intact); install `pip install -e ".[web,dev]"`.
- [ ] **Step 5: Run tests to verify pass & legacy tests still green**
  Run: `pytest tests/core/test_packaging.py tests/test_common.py tests/test_games.py tests/games/test_bridge_lab_engine.py -v`
  Expected: PASS (all passing), and `git status` shows only this restructuring change.
- [ ] **Step 6: Commit directory restructuring (strictly separate commit from subsequent new features)**
  Run: `git add pyproject.toml src/puregamebench/__init__.py suites/custom/.gitkeep .gitignore tests/core/test_packaging.py tests/games/test_bridge_lab_engine.py && git commit -m "chore: restructure repository layout with pyproject.toml and consolidated tests"`
  Expected: `git status` is completely clean before starting Task 2 feature development.

---

### Task 2: Core Protocols, Path Resolution, Configuration & Plugin Registry

**Files:**
- Create: `src/puregamebench/core/__init__.py`
- Create: `src/puregamebench/core/protocol.py`
- Create: `src/puregamebench/core/paths.py`
- Create: `src/puregamebench/core/config.py` (migrated from `common/config.py`, adding `max_context_tokens: int | None = None`)
- Create: `src/puregamebench/core/registry.py`
- Test: `tests/core/test_protocol_and_registry.py`

**Interfaces:**
- Produces:
  - `Tier = Literal["easy", "medium", "hard"]`; `TIER_WEIGHTS = {"easy": 1, "medium": 2, "hard": 3}`
  - `TerminalReason(StrEnum)`: `solved`, `out_of_calls`, `out_of_steps`, `out_of_time`, `out_of_chances`, `deadlock`, `failed_final_attempt`, `context_overflow`, `empty_response_limit`, `api_error`, `interrupted`
  - `@dataclass LevelLimits(max_duration_sec: int, max_tool_calls: int, max_steps: int, max_batch_size: int = 20, max_chances: int = 1, max_empty_retries: int = 3)`; `DEFAULT_TIER_TIMEOUTS = {"easy": 600, "medium": 900, "hard": 1800}`
  - `@dataclass StepBudget(remaining_steps: int, remaining_calls: int, max_batch_size: int)`
  - `@dataclass StepOutcome(feedback: str, steps_delta: int = 0, valid: bool = True, chance_reset: bool = False, terminal: TerminalReason | None = None, frames: list[dict] = field(default_factory=list), action_label: str = "", extra_metrics: dict = field(default_factory=dict))`
  - `@dataclass PuzzleSpec(id: str, game_id: str, tier: Tier, seed: int, payload: dict, witness: dict, puzzle_hash: str, difficulty_metrics: dict, legacy_id: str | None = None)`
  - `@dataclass VerifyResult(ok: bool, errors: list[str], unique: bool | None = None)`
  - `@dataclass GameMeta(id: str, name: str, phase: int, category: str, version: str, rules_version: str, has_hidden_state: bool, default_limits: dict[Tier, LevelLimits])`
  - `Protocol GameInstance` (`system_prompt`, `initial_message`, `fixed_initial_context`, `tools`, `apply_tool_call(name, arguments, budget)`, `render_ascii`, `render_rich`, `snapshot(reveal_secret=False)`, `public_secret_truth`)
  - `Protocol GamePlugin` (`meta`, `create_instance(puzzle)`, `generate_puzzle(tier, rng, index, deadline_mono)`, `verify_puzzle(puzzle)`)
  - `compute_puzzle_hash(game_id: str, payload: dict, rules_version: str) -> str` (SHA-256 of canonical `json.dumps(sort_keys=True, separators=(",", ":"))`)
  - `resolve_paths(config: str | None, data_dir: str | None, custom_dir: str | None) -> RuntimePaths` (precedence `--data-dir` → `PGB_DATA_DIR` → `./data`; `official` and `web_dist` prefer repo paths, falling back to `importlib.resources.files("puregamebench._bundled")` when absent)
  - `GameRegistry`: `register(plugin)`, `get(game_id)`, `list_all()`, `discover_builtins()`

- [ ] **Step 1: Write failing tests in `tests/core/test_protocol_and_registry.py`**
  Covers: `compute_puzzle_hash` is key-order independent and changes when `rules_version` changes; `TerminalReason` contains all 11 enum values; `ModelConfig` parses `max_context_tokens` and env-var API keys; `resolve_paths` precedence (CLI > `PGB_DATA_DIR` > `./data`) and `custom_dir` resolving to `<data_dir>/custom_suite/` outside the repo; `GameRegistry` raises `ValueError` on duplicate registration.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/core/test_protocol_and_registry.py -v`
  Expected: FAIL (`ImportError`).
- [ ] **Step 3: Implement `protocol.py`, `paths.py`, `config.py`, `registry.py`**
  Strictly enforce that `core/` does not hardcode specific games (`discover_builtins` dynamically imports known module names or subpackages).
- [ ] **Step 4: Run tests**
  Run: `pytest tests/core/test_protocol_and_registry.py -v`
  Expected: PASS.
- [ ] **Step 5: Commit**
  Run: `git add src/puregamebench/core tests/core/test_protocol_and_registry.py && git commit --only src/puregamebench/core/__init__.py src/puregamebench/core/protocol.py src/puregamebench/core/paths.py src/puregamebench/core/config.py src/puregamebench/core/registry.py tests/core/test_protocol_and_registry.py -m "feat(core): add GamePlugin protocol, paths, config, and registry"`

---

### Task 3: Multi-Protocol `LLMClient` Upgrade (Native Reasoning Continuation, Cache Counting, Error Routing, Cancellable Streams)

**Files:**
- Create: `src/puregamebench/core/llm_client.py` (migrated and fixed from `common/llm_client.py`)
- Test: `tests/core/test_llm_client.py`

**Interfaces:**
- Consumes: `ModelConfig` (`core/config.py`)
- Produces:
  - `class ContextLengthError(RuntimeError)`, `class DeadlineExceededError(TimeoutError)`, `class RunCancelledError(RuntimeError)`
  - `@dataclass ChatResponse(tool_calls: list[ToolCall], stop_reason: str, input_tokens: int, output_tokens: int, text: str = "", reasoning_excerpt: str = "", cache_read_tokens: int = 0, cache_creation_tokens: int = 0, raw_assistant_message: dict | None = None)` (where `input_tokens` already includes `cache_read_tokens + cache_creation_tokens`)
  - `LLMClient.chat(messages, tools, max_tokens=None, on_token=None, on_token_counts=None, deadline_mono: float | None = None, stop_event: threading.Event | None = None) -> ChatResponse`

- [ ] **Step 1: Write failing tests in `tests/core/test_llm_client.py` (using stub SDK streams)**
  - **Review Focus #1**: Anthropic `message_start.usage` with `input_tokens=100, cache_read_input_tokens=400, cache_creation_input_tokens=50` → `resp.input_tokens == 550`, `resp.cache_read_tokens == 400`, `resp.cache_creation_tokens == 50`.
  - **Review Focus #1**: `_stream_anthropic` with `thinking=max` receiving context-overflow `BadRequestError("prompt is too long")` → **raises `ContextLengthError`**, never stripping `thinking`/`betas` to retry.
  - **Two-turn streaming tool-call continuation** (1 case per protocol):
    - Anthropic: preserves `thinking` content block with `signature` and replays it verbatim in turn-2 `messages`.
    - OpenAI Chat (DeepSeek): preserves `reasoning_content` and replays it verbatim in turn 2.
    - OpenAI Responses: preserves `reasoning` output item and replays it verbatim in turn-2 `input`.
  - **Monotonic deadline cancellation**: Streaming mock sleeps 20ms per chunk, `deadline_mono = monotonic() + 0.05` → calls `stream.close()` and raises `DeadlineExceededError`; setting `stop_event` → calls `stream.close()` and raises `RunCancelledError`.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/core/test_llm_client.py -v`
  Expected: FAIL.
- [ ] **Step 3: Implement `src/puregamebench/core/llm_client.py`**
  Based on existing `common/llm_client.py`:
  - Store native content blocks from streaming/non-streaming responses across all 3 protocols in `raw_assistant_message`, and prefer replaying them verbatim in each `_convert_messages_*`.
  - `_classify_context_error(exc)` detects context-overflow messages/error codes across all 3 protocols and re-raises `ContextLengthError`; Anthropic only downgrades with a warning when the error explicitly indicates thinking/beta parameters are unsupported.
  - Pass `timeout = max(1.0, deadline_mono - time.monotonic())` to SDK requests; on every stream event check `stop_event.is_set()` and `time.monotonic() >= deadline_mono`, calling `raw.close()` in `finally` on abort.
- [ ] **Step 4: Run tests**
  Run: `pytest tests/core/test_llm_client.py -v`
  Expected: PASS.
- [ ] **Step 5: Commit**
  Run: `git add src/puregamebench/core/llm_client.py tests/core/test_llm_client.py && git commit --only src/puregamebench/core/llm_client.py tests/core/test_llm_client.py -m "feat(llm): preserve reasoning blocks, sum cache tokens, and abort streams on deadline"`

---

### Task 4: 512K Turn-Atomic History Truncator (`ContextManager`)

**Files:**
- Create: `src/puregamebench/core/context.py`
- Test: `tests/core/test_context.py`

**Interfaces:**
- Consumes: `ChatResponse` (`core/llm_client.py`)
- Produces:
  - `GLOBAL_MAX_CONTEXT_TOKENS = 512_000`; `SAFETY_MARGIN = 0.05`
  - `class ContextOverflowError(RuntimeError)`
  - `@dataclass TurnRecord(turn_idx: int, assistant_msg: dict, tool_result_msg: dict, est_tokens: int)`
  - `class ContextManager`:
    - `__init__(system_prompt: str, initial_user_msg: str, tools: list[dict], fixed_initial: bool = True, model_max_context: int | None = None, output_reserve: int = 0)`
    - `effective_limit() -> int` (`min(512_000, model_max_context - output_reserve)` if configured)
    - `append_turn(assistant_msg: dict, tool_result_msg: dict, reported_input_tokens: int | None = None) -> None`
    - `build_messages() -> tuple[list[dict], int]` (returns valid message list and number of newly truncated turns; raises `ContextOverflowError` if `fixed_head + latest_turn` still exceeds the limit)
    - `force_shrink_on_api_error() -> int` (proportionally trims earliest complete turns—at least 1—after an API `ContextLengthError`; raises `ContextOverflowError` if nothing remains to trim)
    - Property `total_truncated_turns: int`

- [ ] **Step 1: Write failing tests in `tests/core/test_context.py`**
  - Effective limit: `model_max_context=None` → `512_000` (trigger threshold `486_400`); `model_max_context=200_000, output_reserve=32_000` → `168_000`.
  - Turn 1 accounts for `system_prompt + tools + initial_user_msg`; overflowing on turn 1 raises `ContextOverflowError`.
  - After appending 10 turns past the limit: trims complete `(assistant_msg, tool_result_msg)` pairs (including native `thinking` blocks) with **no orphaned `tool_result`**; **only 1** `[History Truncated: the earliest {N} turn(s) were omitted because total input exceeded the context token limit.]` notice appears after the fixed head; at least the most recent 1 turn is retained.
  - `force_shrink_on_api_error()` can repeatedly trim a 128K model down to 1 remaining turn (not capped at "at most 3 times"), and raises `ContextOverflowError` if called once more.
  - Passing truncated messages through all three `_convert_messages_*` in `llm_client` yields 100% paired tool call/result IDs.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/core/test_context.py -v`
  Expected: FAIL.
- [ ] **Step 3: Implement `src/puregamebench/core/context.py`**
  Conservative pure-Python estimator: `ceil(len(utf8_bytes) / 3.0)` + per-message fixed overhead; records the previous turn's API anchor `anchor_input_tokens` and subtracts removed `TurnRecord.est_tokens` alongside recomputed estimates after trimming (taking the more conservative value to avoid under-trimming).
- [ ] **Step 4: Run tests**
  Run: `pytest tests/core/test_context.py -v`
  Expected: PASS.
- [ ] **Step 5: Commit**
  Run: `git add src/puregamebench/core/context.py tests/core/test_context.py && git commit --only src/puregamebench/core/context.py tests/core/test_context.py -m "feat(core): add 512K turn-atomic ContextManager"`

---

### Task 5: `EventBus` & Persistence Layer (SQLite WAL + Atomic `attempt_id` Replays + Raw JSONL)

**Files:**
- Create: `src/puregamebench/core/events.py`
- Create: `src/puregamebench/storage/__init__.py`
- Create: `src/puregamebench/storage/db.py`
- Create: `src/puregamebench/storage/trajectory.py`
- Create: `src/puregamebench/storage/replay.py`
- Test: `tests/storage/test_events_and_storage.py`

**Interfaces:**
- Produces:
  - `@dataclass Event(type: str, seq: int, ts_ms: int, payload: dict)`
  - `class EventBus`: `subscribe(maxsize: int = 256, coalesce_types: frozenset[str] = frozenset({"token_delta", "token_counts"})) -> Subscription`, `publish(event_type: str, payload: dict) -> None`, `close()`
  - `class BenchmarkDB(db_path: Path)` (WAL mode + single-writer thread queue): `upsert_batch(...)`, `upsert_run(...)`, `record_attempt(...)`, `flush(timeout: float = 30.0)`, `get_completed_levels(batch_id: str) -> set[tuple[str, str, str, str]]` (for `--resume` to skip non-`api_error`/`interrupted` attempts), `query_official_leaderboard(suite_version, rules_version)`, `query_all_runs()`, `close()`
  - `class RawTrajectoryWriter(path: Path)`: writes `data/logs/<attempt_id>.jsonl`
  - `write_replay_atomic(replays_dir: Path, attempt_id: str, replay_data: dict) -> Path`: writes same-directory `.tmp` + `fsync` + `os.replace` to produce `data/replays/<attempt_id>.json`

- [ ] **Step 1: Write failing tests in `tests/storage/test_events_and_storage.py`**
  - **Review Focus #3**: When an `EventBus` subscriber queue (`maxsize=4`) stops reading, publishing 500 `token_delta` events + 1 `level_finished` event returns from `publish()` in `< 0.1s` without blocking, and the critical `level_finished` event is not dropped (only `coalesce_types` are dropped/coalesced).
  - **Persistence boundary**: 3 threads concurrently writing 60 `level_attempts` (including `puzzle_hash`, `cache_read_tokens`, `cache_creation_tokens`, `rules_version`, `game_file_hash`) without `database is locked`; verifies `write_replay_atomic` leaves no partial `.json` file on failure, and `data/replays/<attempt_id>.json` exists after normal commit.
  - `runs.is_complete` is `True` only when `total_count == expected_count` and zero `api_error`/`interrupted`; `query_official_leaderboard` selects the **latest** `is_complete=1` run per `(model, thinking, game_id)`, supporting cross-`batch` aggregation.
  - `get_completed_levels(batch_id)` returns terminal states like `solved`/`out_of_steps`, but **excludes** `api_error` and `interrupted`.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/storage/test_events_and_storage.py -v`
  Expected: FAIL.
- [ ] **Step 3: Implement `events.py`, `db.py`, `trajectory.py`, `replay.py`**
  Initial `schema_meta` version `1`; 4 SQLite tables strictly matching Spec §10.1 columns; `assistant_text_excerpt` and `reasoning_excerpt` uniformly truncated to `2000` chars.
- [ ] **Step 4: Run tests**
  Run: `pytest tests/storage/test_events_and_storage.py -v`
  Expected: PASS.
- [ ] **Step 5: Commit**
  Run: `git add src/puregamebench/core/events.py src/puregamebench/storage tests/storage/test_events_and_storage.py && git commit --only src/puregamebench/core/events.py src/puregamebench/storage/__init__.py src/puregamebench/storage/db.py src/puregamebench/storage/trajectory.py src/puregamebench/storage/replay.py tests/storage/test_events_and_storage.py -m "feat(storage): add bounded EventBus, SQLite WAL writer, and atomic replay files"`

---

### Task 6: Single-Level `runner.py` & 3-Way Concurrent `orchestrator.py` (with 1/2/3 Ranking & `--resume`)

**Files:**
- Create: `src/puregamebench/core/runner.py`
- Create: `src/puregamebench/core/orchestrator.py`
- Test: `tests/core/test_runner_and_orchestrator.py`

**Interfaces:**
- Consumes: `protocol`, `llm_client`, `context`, `events`, `storage/{db,trajectory,replay}`
- Produces:
  - `run_level(plugin, puzzle, client, limits, event_bus, slot, run_id, logs_dir, replays_dir, db, stop_event) -> LevelAttemptResult`
  - `compute_ranking(entries: list[ModelBatchStats], common_level_keys: set[tuple[str, str]] | None = None) -> list[RankedModel]`
  - `class Orchestrator`: `run_batch(models, games_and_puzzles, suite_meta, display_concurrency=3, resume_batch_id=None, stop_event=None) -> BatchSummary`

- [ ] **Step 1: Write failing tests in `tests/core/test_runner_and_orchestrator.py` (using fake `GamePlugin` + mock `LLMClient`)**
  - **Review Focus #2**: When `max_steps=3` and the model submits 10 steps in one call, `apply_tool_call` receives `budget.remaining_steps == 3`; if the 3rd step solves the puzzle, `terminal == "solved"` (takes precedence over `out_of_steps` / `out_of_calls`).
  - Full terminal-reason priority assertions: `solved` > `deadlock`/`failed_final_attempt` > `out_of_steps` > `out_of_chances` > `out_of_calls`.
  - Restart chances: `chance_reset=True` resets `steps_in_chance` while accumulating `total_steps`.
  - **Commit ordering**: When `write_replay_atomic` is mocked to raise `OSError`, SQLite must not write the completed `level_attempts` row.
  - **Review Focus #3**: Under monotonic `max_duration_sec=0.05`, a slow stream is aborted and recorded as `out_of_time` (preserving counted tokens).
  - **3-way concurrency & queueing**: With 4 models and `display_concurrency=3`, max concurrent active models is `== 3`, each with its own `LLMClient` instance and timer.
  - **Review Focus #4**: Tie-breaking sorts by `weighted_score` desc → `total_tokens` (including cache) asc → `total_duration_ms` asc → `total_steps` asc; on interruption where model A finishes 5 puzzles (1000 tok) and model B finishes 2 puzzles (300 tok), `compute_ranking` ranks #1/#2 **strictly on the 2-puzzle intersection** and reports each model's completed puzzle count.
  - **`--resume`**: Initial run raises `api_error` on puzzle 2 and `interrupted` on puzzle 3; `--resume <batch_id>` re-runs only puzzles 2 and 3, skipping completed puzzle 1.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/core/test_runner_and_orchestrator.py -v`
  Expected: FAIL.
- [ ] **Step 3: Implement `runner.py` and `orchestrator.py`**
  `run_level` generates an immutable UUID `attempt_id` per attempt; on `ContextLengthError`, loops calling `ctx.force_shrink_on_api_error()` and retries, catching `ContextOverflowError` as `context_overflow`; calls `write_replay_atomic` before `db.record_attempt`; `Orchestrator` calls `db.flush()` on completion or interruption before emitting `batch_finished` and rankings.
- [ ] **Step 4: Run tests**
  Run: `pytest tests/core/test_runner_and_orchestrator.py -v`
  Expected: PASS.
- [ ] **Step 5: Commit**
  Run: `git add src/puregamebench/core/runner.py src/puregamebench/core/orchestrator.py tests/core/test_runner_and_orchestrator.py && git commit --only src/puregamebench/core/runner.py src/puregamebench/core/orchestrator.py tests/core/test_runner_and_orchestrator.py -m "feat(core): add unified level runner and 3-LLM concurrent orchestrator"`

---

### Task 7: Suite Loader, Atomic Parallel Generator & Verifier (`suites/`)

**Files:**
- Create: `src/puregamebench/suites/__init__.py`
- Create: `src/puregamebench/suites/loader.py`
- Create: `src/puregamebench/suites/generator.py`
- Test: `tests/suites/test_suites.py`

**Interfaces:**
- Consumes: `protocol`, `registry`, `paths`
- Produces:
  - `load_suite(suite_type: Literal["official", "custom"], paths: RuntimePaths, games: list[str] | None = None, verify_hash: bool = True) -> LoadedSuite` (contains `suite_id`, `suite_version`, `manifest_hash`, `game_file_hashes`, `puzzles_by_game`)
  - `generate_suite(registry, target_dir: Path, suite_type: Literal["custom", "official"], games: list[str], per_tier: int = 9, seed: int | None = None, suite_version: str = "custom", per_puzzle_timeout_sec: float = 30.0, max_workers: int | None = None, allow_official_overwrite: bool = False) -> Path`
  - `verify_suite(registry, loaded: LoadedSuite, require_27: bool = True) -> list[str]` (returns error list; empty list means pass)

- [ ] **Step 1: Write failing tests in `tests/suites/test_suites.py`**
  - Tampering with any byte of `official/<game>.json` → `load_suite(verify_hash=True)` raises `ValueError` (SHA-256 mismatch).
  - Generating `official` without `allow_official_overwrite=True` → raises `PermissionError`.
  - **Atomic preservation of old `custom`**: When `custom` already exists, if a new generation raises an exception or exceeds `deadline` for some game, the existing `suites/custom/` contents and `manifest.json` remain untouched.
  - Partial `--games g1` regeneration of `custom` → publishes an updated `manifest.json` (preserving `g2`'s old `file_hash` and updating `g1`'s `file_hash`).
  - **Review Focus #4**: Two random `custom` generations both produce `fake-easy-01`, but with different `puzzle_hash` values.
  - When `custom` directory does not exist, `load_suite("custom", ...)` raises a clear `FileNotFoundError` instructing the user to run `pgb generate` first.
  - `verify_suite` returns explicit errors if a `witness` fails to solve within real `LevelLimits` or if any tier in `official` has fewer than 9 puzzles.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/suites/test_suites.py -v`
  Expected: FAIL.
- [ ] **Step 3: Implement `loader.py` and `generator.py`**
  Parallelism uses `ProcessPoolExecutor` (supporting `max_workers=1` for unit tests / small batches); each task receives an explicit monotonic `deadline_mono`; writes to a temporary directory under the same parent, and atomically renames files and `manifest.json` only after all `verify_puzzle` checks pass.
- [ ] **Step 4: Run tests**
  Run: `pytest tests/suites/test_suites.py -v`
  Expected: PASS.
- [ ] **Step 5: Commit**
  Run: `git add src/puregamebench/suites tests/suites/test_suites.py && git commit --only src/puregamebench/suites/__init__.py src/puregamebench/suites/loader.py src/puregamebench/suites/generator.py tests/suites/test_suites.py -m "feat(suites): add official/custom loader, atomic generator, and verifier"`

---

### Task 8: Display Backends (`none` / `tui` / `web`), Static Leaderboard Exporter & CLI

**Files:**
- Create: `src/puregamebench/display/__init__.py`
- Create: `src/puregamebench/display/headless.py`
- Create: `src/puregamebench/display/tui.py` (supports 1–3 side-by-side Rich Live columns + `<120`/`<80` column degradation + ASCII `#1/#2/#3` podium)
- Create: `src/puregamebench/display/web_server.py` (local `127.0.0.1` HTTP + WebSocket, caches latest snapshot per slot for late-joining browser sync, `--keep-web`)
- Create: `src/puregamebench/storage/exporter.py` (exports `data/site/` + `serve_static_site()`)
- Create: `src/puregamebench/cli.py` (`list-games` / `run` / `generate` / `verify-suite` / `leaderboard show|build|serve`)
- Modify: `run.py` (convert to thin compatibility shim forwarding `--module` / `--module_mode` / `--no-tui` / `--thinking` / `--output` to `pgb run`)
- Test: `tests/core/test_display_exporter_cli.py`

**Interfaces:**
- Consumes: `events`, `orchestrator`, `storage/db`, `suites/{loader,generator}`, `paths`
- Produces:
  - All `pgb` subcommands (Spec §11), with `--display` accepting `none | tui | web | tui,web`
  - `export_static_site(db: BenchmarkDB, replays_dir: Path, web_dist_dir: Path, out_dir: Path) -> Path`

- [ ] **Step 1: Write failing tests in `tests/core/test_display_exporter_cli.py`**
  - `export_static_site` produces `index.html`, `data/index.json`, and `data/replays/<attempt_id>.json`; asserts `data/site/` **does not contain** raw `messages` fields from `data/logs/`; `index.json` includes `puzzle_hash`, `(model, thinking)`, `is_complete`, and `official`/`custom` grouping.
  - `TUI` renders 3 slots without raising exceptions at simulated `width=160` (3 columns) and `width=75` (narrow-screen fallback); `render_podium_ascii` outputs `#1 / #2 / #3` (annotating common puzzle count on interruption).
  - `WebLiveServer` binds `127.0.0.1:0`; after pushing `slot_assigned` + `level_started`, a newly connected WebSocket client immediately receives a full `state_sync` slot snapshot.
  - `cli.py` parses `--display tui,web`, `--resume <id>`, `--suite custom`, `--export-json`; legacy `run.py --module sokoban --no-tui` maps arguments correctly.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/core/test_display_exporter_cli.py -v`
  Expected: FAIL.
- [ ] **Step 3: Implement `headless.py`, `tui.py`, `web_server.py`, `exporter.py`, `cli.py`, and thin `run.py`**
  If `--display web` is used without `websockets` installed, show an explicit install hint `pip install "puregamebench[web]"`; on `SIGINT`, `run` sets `stop_event` and exits gracefully with code `130`.
- [ ] **Step 4: Run tests**
  Run: `pytest tests/core/test_display_exporter_cli.py -v`
  Expected: PASS.
- [ ] **Step 5: Commit**
  Run: `git add src/puregamebench/display src/puregamebench/storage/exporter.py src/puregamebench/cli.py run.py tests/core/test_display_exporter_cli.py && git commit --only src/puregamebench/display/__init__.py src/puregamebench/display/headless.py src/puregamebench/display/tui.py src/puregamebench/display/web_server.py src/puregamebench/storage/exporter.py src/puregamebench/cli.py run.py tests/core/test_display_exporter_cli.py -m "feat(display,cli): add multi-mode displays, static exporter, and pgb CLI"`

---

### Task 9: Shared Game Contract Test Suite + Migrate `sokoban` with 3-Tier Generator

**Files:**
- Create: `src/puregamebench/games/__init__.py`
- Create: `src/puregamebench/games/sokoban/{__init__,engine,generator,render,plugin}.py` (migrated from `sokoban/game.py` and `sokoban_to_rich` in `common/tui.py`)
- Create: `tests/games/__init__.py`
- Create: `tests/games/contract.py` (parameterized contract assertions reused across all 16 games)
- Create: `tests/games/test_sokoban.py`

**Interfaces:**
- Produces:
  - `assert_plugin_contract(plugin: GamePlugin)` (verifies: `reset` idempotency, invalid actions do not corrupt state, hidden information does not leak, `witness` replay solves the puzzle, `snapshot()` is JSON-serializable with `schema_version`/`game_id`/`state`, 3-tier generation is solvable with strictly monotonic `difficulty_metrics`)
  - `SokobanPlugin` (registered ID `"sokoban"`, English prompts, `move`/`restart` tools, per-chance `steps_in_chance` reset, **default timeouts `600/900/1800s`**)

- [ ] **Step 1: Write `tests/games/contract.py` and failing `tests/games/test_sokoban.py`**
  Asserts: `assert_plugin_contract(SokobanPlugin())`; under `StepBudget(remaining_steps=2, ...)`, submitting `"RRRRR"` executes at most 2 steps and returns `terminal == "solved"` when the 2nd step completes the puzzle; box deadlock detection and `restart()` triggering `chance_reset=True`; `easy`/`medium`/`hard` push-count intervals are strictly non-overlapping (`8..19` / `20..34` / `35..60`).
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/games/test_sokoban.py -v`
  Expected: FAIL.
- [ ] **Step 3: Implement the 4 files in `games/sokoban/`**
  Generator: carve random rooms + place targets + reverse-pull boxes (verifying player reachability) + BFS/A* minimum push-count verification recording the exact `witness` move string; check `deadline_mono` inside the loop. Run a script on the original 12 puzzles in `sokoban/puzzles.json` to find `witness` sequences: keep only legacy puzzles that pass verification and fall into non-overlapping push-count intervals (tagged with `legacy_id`), and fill the rest via the generator.
- [ ] **Step 4: Run tests**
  Run: `pytest tests/games/test_sokoban.py -v`
  Expected: PASS.
- [ ] **Step 5: Commit**
  Run: `git add src/puregamebench/games/__init__.py src/puregamebench/games/sokoban tests/games/__init__.py tests/games/contract.py tests/games/test_sokoban.py && git commit --only src/puregamebench/games/__init__.py src/puregamebench/games/sokoban/__init__.py src/puregamebench/games/sokoban/engine.py src/puregamebench/games/sokoban/generator.py src/puregamebench/games/sokoban/render.py src/puregamebench/games/sokoban/plugin.py tests/games/__init__.py tests/games/contract.py tests/games/test_sokoban.py -m "feat(games): add game contract harness and migrate sokoban with generator"`

---

### Task 10: Migrate `cube` with Scramble-Sequence Generator

**Files:**
- Create: `src/puregamebench/games/cube/{__init__,engine,generator,render,plugin}.py` (based on the **latest** workspace `cube/game.py`, `cube/test.py`, and `cube_to_rich` in `common/tui.py`)
- Create: `tests/games/test_cube.py`

**Interfaces:**
- Produces: `CubePlugin` (registered ID `"cube"`, English prompts, `apply_moves` tool, supports `--game-opt size:2|3` for subset filtering only; `official` 27 puzzles: `easy`=9×2×2 depth 3–6, `medium`=9×3×3 depth 4–7, `hard`=9×3×3 depth 8–14, with the inverse scramble sequence as the exact `witness`).

- [ ] **Step 1: Write failing `tests/games/test_cube.py`**
  Asserts: `assert_plugin_contract(CubePlugin())`; preserves existing cube regression cases from `tests/test_games.py` (including the 32 lines of uncommitted new tests in the workspace); under `StepBudget(remaining_steps=1, ...)`, solving on the last step returns `solved` without executing trailing tokens; `filter_puzzles(size=2)` returns only the 9 `easy` puzzles, and `size=3` returns the 18 `medium+hard` puzzles; 2×2 and shallow 3×3 verify scrambles do not collapse to the solved state.
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/games/test_cube.py -v`
  Expected: FAIL.
- [ ] **Step 3: Implement the 4 files in `games/cube/`**
  Generator creates random scrambles without consecutive same-face or redundant opposite-face moves and computes the inverse sequence as `witness`; 2×2 uses BFS to verify exact distance falls in `3..6`.
- [ ] **Step 4: Run tests**
  Run: `pytest tests/games/test_cube.py -v`
  Expected: PASS.
- [ ] **Step 5: Commit**
  Run: `git add src/puregamebench/games/cube tests/games/test_cube.py && git commit --only src/puregamebench/games/cube/__init__.py src/puregamebench/games/cube/engine.py src/puregamebench/games/cube/generator.py src/puregamebench/games/cube/render.py src/puregamebench/games/cube/plugin.py tests/games/test_cube.py -m "feat(games): migrate cube with scramble-sequence generator"`

---

### Task 11: Migrate `bridge_lab`, English Diagnostic Mapping, Parameterized Generator & Freeze `official v0.1` (81 Puzzles)

**Files:**
- Create: `src/puregamebench/games/bridge_lab/{__init__,engine,anim,generator,render,plugin}.py` (`engine.py` migrated verbatim from the **latest** workspace `bridge_lab/engine.py`, **preserving Chinese diagnostic strings and numerical logic untouched**)
- Modify: `tests/games/test_bridge_lab_engine.py` (moved in Task 1; here only update the import to `puregamebench.games.bridge_lab.engine`, keeping Chinese substring assertions passing)
- Create: `tests/games/test_bridge_lab.py`
- Create: `suites/official/{manifest,sokoban,cube,bridge_lab}.json` (`v0.1`, 81 puzzles total)

**Interfaces:**
- Produces: `BridgeLabPlugin` (registered ID `"bridge_lab"`, English prompts + English diagnostic mapping in `plugin.py`, up to 2 `submit` chances, returning vehicle-crossing physics stress subframes `frames[]`).

- [ ] **Step 1: Write failing `tests/games/test_bridge_lab.py`**
  Asserts: `assert_plugin_contract(BridgeLabPlugin())`; Chinese diagnostic strings (e.g., overlap, forbidden-zone, `buckling`) pass through `plugin.format_feedback_en()` to return clean, readable English diagnostics; 2 failed submissions yield `terminal == "failed_final_attempt"`; generated puzzles across all 3 tiers have their `witness` verified by `analyze_bridge()` on the **unmodified puzzle** (`res.valid and res.passed`).
- [ ] **Step 2: Run test to verify it fails**
  Run: `pytest tests/games/test_bridge_lab.py -v`
  Expected: FAIL.
- [ ] **Step 3: Implement `games/bridge_lab/` and parameterized generator**
  - Migrate `bridge_lab/engine.py` and `anim.py` verbatim; write lightweight error-code/regex-to-English feedback mapping only in `plugin.py`, keeping `engine.py` zero-risk.
  - Parameterized generator: `easy` (single-span / missing-member-tolerant Pratt/Warren truss + baseline truss `witness`), `medium` (single/double-leaf bascule or lift cargo deck + baseline `witness`), `hard` (multi-convoy / 3-berth composite scenarios + baseline `witness`); every puzzle must pass `analyze_bridge()` and record `cost` in `difficulty_metrics`.
  - Original 6 handcrafted levels (`bridge_lab/problems/*.json`): migrate into `official` only after constructing a `witness` that passes `analyze_bridge()` on the **unmodified puzzle**; any without a `witness` yet remain as regression fixtures in `tests/fixtures/bridge_lab/`, with the generator filling the rest to 9+9+9 = 27 puzzles.
- [ ] **Step 4: Generate & freeze `official v0.1` (81 puzzles) and verify**
  Run: `pgb generate --games sokoban,cube,bridge_lab --freeze-official --force --suite-version v0.1 --seed 20261205 && pgb verify-suite --suite official`
  Expected: Exit 0, `sokoban: 27/27`, `cube: 27/27`, `bridge_lab: 27/27`, SHA-256 manifest verified.
- [ ] **Step 5: Run tests & remove obsolete top-level module duplicates (only after all tests use the new package)**
  Run: `pytest tests/games/test_bridge_lab.py tests/games/test_bridge_lab_engine.py -v`
  Expected: PASS (then clean up duplicate legacy `common/`, `sokoban/`, `cube/`, `bridge_lab/` files per Spec §5.3, keeping the thin `run.py` shim).
- [ ] **Step 6: Commit**
  Run: `git add src/puregamebench/games/bridge_lab suites/official tests/games/test_bridge_lab.py tests/games/test_bridge_lab_engine.py && git commit --only src/puregamebench/games/bridge_lab suites/official tests/games/test_bridge_lab.py tests/games/test_bridge_lab_engine.py -m "feat(games): migrate bridge_lab and freeze official suite v0.1 (81 puzzles)"`

---

### Task 12: Vite + Three.js Dual-Mode Frontend, 3 Dedicated 3D Scenes & Out-of-Repo Wheel Verification

**Files:**
- Create: `web/{package.json,tsconfig.json,vite.config.ts,index.html}`
- Create: `web/src/{main.ts,types.ts,styles.css}`
- Create: `web/src/api/{staticClient.ts,liveSocket.ts}`
- Create: `web/src/engine3d/{scissorManager.ts,timeSync.ts,primitives.ts}`
- Create: `web/src/scenes/{registry.ts,sokoban.ts,cube.ts,bridge_lab.ts}`
- Create: `web/src/pages/{LeaderboardPage.ts,RunDetailPage.ts,ParallelReplayPage.ts,LiveArenaPage.ts}`
- Create: `web/src/components/{rankingTable.ts,efficiencyChart.ts,replayControls.ts,paneHud.ts}`
- Create: `web/src/engine3d/__tests__/timeSync.test.ts`

**Interfaces:**
- Produces:
  - `interface GameSceneRenderer { init(scene: THREE.Scene, snapshot: Snapshot): void; applySnapshot(snapshot: Snapshot, animateMs: number): void; update(dt: number): void; dispose(): void; }`
  - `registerScene(gameId: string, factory: () => GameSceneRenderer)`
  - `ScissorManager`: single `THREE.WebGLRenderer` + 1–3 independent overlay DOM `<div>` elements (each `OrbitControls` bound to its own `<div>`, computing `viewport`/`scissor` and `camera.aspect` from `getBoundingClientRect()`), supporting a `syncCamera: boolean` toggle and `ResizeObserver`.
  - `buildSharedCompressedTimeline(runs: ReplayTurn[][], maxIdleMs?: number)`: **3-way shared piecewise compressed time mapping** (compresses only idle intervals where all active lanes are simultaneously waiting for LLM responses), never flipping finish order.

- [ ] **Step 1: Initialize `web/` project & write failing `timeSync.test.ts` (Node built-in `node --test` or `vitest`)**
  - **Review Focus #4**: `filterComparableAttempts(attempts, targetPuzzleHash)` matches strictly by `puzzle_hash`, excluding attempts with a different `puzzle_hash` even when `level_id` is `sokoban-easy-01`.
  - **Shared time-compression invariant**: With raw durations A=12s, B=18s, C=15s, `buildSharedCompressedTimeline` preserves strict order `t'(A) < t'(C) < t'(B)`, and `computeFinishMedals` always reads raw uncompressed `duration_ms` and `passed`.
  - **Step Sync**: Indexes strictly by API `turn_idx`, mapping multi-step subframes within a single turn into `[turn_idx, turn_idx + 1)`.
- [ ] **Step 2: Run frontend unit test to verify it fails**
  Run: `cd web && npm test`
  Expected: FAIL.
- [ ] **Step 3: Implement `engine3d/`, `scenes/{sokoban,cube,bridge_lab}.ts`, `api/`, `pages/`, `components/`**
  - `sokoban.ts`: stone-brick floor, wooden crates, glowing target pads, character sliding & box-push interpolation.
  - `cube.ts`: chamfered 2×2/3×3 3D Rubik's cube with per-layer quaternion rotation animation.
  - `bridge_lab.ts`: canyon water surface, 3D truss members (colored green→yellow→red by stress ratio), dual-leaf hinge rotation, and vehicle-crossing animation.
  - 4 Hash-routed pages: `#/` (Leaderboard: defaults to `(suite_version, rules_version)` `official` `is_complete=true`, latest run per `(model, thinking)`, efficiency scatter/Pareto chart & heatmap matrix, toggleable to `custom`/all historical runs), `#/runs/:id`, `#/replay` (static site only: select 1–3 parallel replays by `puzzle_hash` + dual-axis sync + reasoning summary drawer + hidden-truth toggle), `#/live` (connects to local WS for live 1–3 way 3D arena + terminal #1/#2/#3 podium).
- [ ] **Step 4: Type-check, test, and build `web/dist`**
  Run: `cd web && npx tsc --noEmit && npm test && npm run build`
  Expected: Exit 0, generating `web/dist/index.html` and hashed assets.
- [ ] **Step 5: Review Focus #5 — Out-of-repo wheel & end-to-end smoke verification**
  Run:
  ```bash
  python3 -m build --wheel
  python3 -m venv /tmp/pgb-smoke-venv
  /tmp/pgb-smoke-venv/bin/pip install dist/puregamebench-0.1.0-py3-none-any.whl
  (cd /tmp && /tmp/pgb-smoke-venv/bin/pgb verify-suite --suite official && /tmp/pgb-smoke-venv/bin/pgb leaderboard build --data-dir /tmp/pgb-smoke-data --out /tmp/pgb-smoke-site)
  rm -rf /tmp/pgb-smoke-venv /tmp/pgb-smoke-data /tmp/pgb-smoke-site
  ```
  Expected: All Exit 0 outside the repo directory, generating `/tmp/pgb-smoke-site/index.html` and `data/index.json`; also verify 3-pane independent dragging, camera-sync toggle, and window resizing manually or with Playwright.
- [ ] **Step 6: Run full Phase 1 test suite & commit**
  Run: `pytest tests/ -v`
  Expected: All PASS.
  Run: `git add web && git commit --only web -m "feat(web): add Vite+Three.js dual-mode live arena, leaderboard, and 3-way parallel replay"`
