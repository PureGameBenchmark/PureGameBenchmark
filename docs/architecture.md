# PureGameBenchmark Architecture & Developer Guide

PureGameBenchmark (`pgb`) is a multi-turn LLM reasoning benchmark platform built entirely on pure Python game engines and a standardized Tool Use protocol. The backend requires no C/WASM extensions, while a lightweight Vite + Three.js static frontend provides local 3-way parallel 3D replay and leaderboard views.

---

## 1. Overall System Architecture

```mermaid
flowchart TD
    CLI["CLI Entry (pgb / run.py compat layer)"] --> Reg["GameRegistry (22 built-in plugins)"]
    CLI --> SuiteMgr["Suites Module (official v1.3 / custom)"]
    CLI --> Orch["Orchestrator (1..N concurrent models)"]

    Orch --> Runner["run_level Main Loop (Tool Use / budget & terminal adjudication)"]
    Runner --> Ctx["ContextManager (512K turn-atomic truncation)"]
    Runner --> Client["LLMClient (anthropic_message / openai_completion / openai_response)"]
    Runner --> GameInst["GameInstance (pure Python engine + ASCII/Rich/Snapshot)"]

    Runner --> Bus["EventBus (bounded queue + high-frequency coalescing)"]
    Runner --> RawLog["RawTrajectoryWriter (data/logs/*.jsonl)"]
    Runner --> Replay["write_replay_atomic (data/replays/*.json)"]
    Orch --> DB["BenchmarkDB (SQLite WAL single-writer thread, schema v2)"]

    Bus --> Display["Display (Headless / Rich TUI / WebLiveServer)"]
    DB --> Exporter["export_static_site (sanitizes & strips logs/messages)"]
    Replay --> Exporter
    Exporter --> Site["Static Leaderboard Site (Three.js ScissorManager + Step/Time Sync)"]
```

---

## 2. Directory Structure & Dependency Boundaries

```text
src/puregamebench/
├── cli.py                  # Unified CLI entry point (list-games / run / generate / verify-suite / leaderboard / db)
├── core/                   # Core protocol, LLM client, context manager, event bus, orchestrator, and level runner
│   ├── protocol.py         # GamePlugin / GameInstance / PuzzleSpec / LevelLimits / TerminalReason
│   ├── registry.py         # Auto-discovery of 22 built-in game plugins (12 core + 10 opt-in)
│   ├── config.py           # config.yaml parsing and environment variable token loading
│   ├── paths.py            # Dual-mode path resolution for source repo and wheel _bundled resources
│   ├── llm_client.py       # Unified wrapper for three API protocols, streaming output, and thinking config
│   ├── context.py          # ContextManager (512K limit, turn-atomic truncation)
│   ├── events.py           # EventBus (backpressure isolation and token_delta/token_counts coalescing)
│   ├── runner.py           # run_level single-level state machine, empty-response retries, and metrics
│   └── orchestrator.py     # Multi-model concurrent worker threads, resume, and interrupted intersection ranking
├── suites/                 # Suite generation, SHA-256 verification, and tier monotonicity checks
│   ├── generator.py        # official freeze / custom atomic staging generation, multiprocess seed derivation
│   └── loader.py           # load_suite / verify_suite / verify_witness_budget / check_monotonic_tiers
├── storage/                # Persistence and static site export
│   ├── db.py               # BenchmarkDB (SQLite WAL, schema_meta v2, import_legacy_dir)
│   ├── trajectory.py       # RawTrajectoryWriter (raw full-message JSONL)
│   ├── replay.py           # write_replay_atomic (compact 3D replay JSON, summary truncated to 2000 chars)
│   └── exporter.py         # export_static_site / serve_static_site (strict sanitization)
├── display/                # Headless / Rich TUI / WebLiveServer (HTTP + WebSocket)
├── v2/                     # WitnessBench v2 implicit-rule adapters, stateless runner, OAE baselines
└── games/                  # 22 pure Python game plugins + shared solvers
    ├── _solvers/           # exact_cover.py (DLX), exact_sqrt2.py (Q(sqrt(2))), union_find.py
    └── <game_id>/          # __init__.py / engine.py / generator.py / render.py / plugin.py
```

### 2.1 v2 WitnessBench Layer (`src/puregamebench/v2/`)

Added alongside v1 without modifying any of the 22 v1 game engines (`games/**`), `storage/replay.py`, `display/_state.py`, `suites/loader.py`, or `cli/`:

```text
src/puregamebench/v2/
├── protocol.py   # V2 constants (300/150/16/15/2/5, v2-oae-1.0), select_v2_levels, OAE math, V2EnvAdapter & V2PersistenceSink
├── baselines.py  # suites/official/v2_ref_steps.json loader/verifier, deterministic guess/blackbox/minesweeper solvers
├── adapters.py   # V2GameAdapter wrapping all 22 games (syntax-only schemas, neutral aliases, reset, anti-leakage sanitization)
├── knowledge.py  # RuleStore (15 max, +2/call, verbatim cross-level carry-over [carried])
├── parse.py      # Exception-free XML tag & last-closed <plan> JSON parser
├── history.py    # ObservationWindow (20), ActionUsageSummary, TrialMemory (5)
├── prompts.py    # Stateless 2-message reflection prompt builder (game_prompt_code)
└── runner.py     # run_v2_episode (L1->L3 serial, checkpoint resume) & run_v2_batch (concurrent pool + locked sink)
```

- **Dual-version routing**: `RuntimePaths.benchmark_ver` defaults to `1` in Python (protecting unedited `cli/`), while `pgb` CLI defaults `--ver` to `2` (`data/benchmark_v2.db`, `data/site/v2/`, shared `data/logs/` and `data/replays/` using `v2_<uuid>` IDs). `run.py` forwards `--ver 1`; `--suite legacy` and `db import-legacy` always target `data/benchmark.db`.
- **LLM text-only mode**: `LLMClient.chat(tools=None)` omits `tools` (and `tool_choice` for OpenAI Responses) across all 3 provider protocols while preserving `thinking`/`reasoning` and `stop_reason == "max_tokens"`.
- **Web v2 view**: When `index.json` carries `benchmark_version: 2`, `web/src/` switches to OAE `0–100` standings (`±oae_std`, `opt_in_leaderboard`), sorts run detail levels by `level_index` (`1→2→3`), and renders the **Reflection & Rule Book** evolution panel synced 1:1 by per-level 1-based `call_idx === turn_idx`.

### Mandatory Dependency Boundaries

1. **Strict isolation of `games/<id>/engine.py`**: Depends only on the Python standard library and the pure-stdlib `games/_solvers/` (`bridge_lab` additionally uses `numpy` to accelerate finite-element matrix factorization with a pure-stdlib fallback). It must never reverse-import `core/`, `storage/`, `display/`, or third-party SDKs.
2. **Shared pure Python algorithm library (`games/_solvers/`)**:
   - `exact_cover.py`: Algorithm X / DLX exact cover solver (used by `sudoku`, `dominosa`).
   - `exact_sqrt2.py`: Zero-floating-point-error `Q(sqrt(2))` rational field vectors, polygon rotation, point-in-polygon tests, and union-area verification (used by `tangram`).
   - `union_find.py`: Disjoint-set union with path compression (used by `bridges`, `loopy`).
3. **Cross-stack consistency guardrail**: `tests/games/test_all_games_registry.py` automatically verifies 1:1 alignment across Python `GameRegistry().discover_builtins()`, frontend `web/src/scenes/registry.ts`, and `suites/official/manifest.json`.

---

## 3. Core Mechanism Design

### 3.1 Dual Suite Lifecycle (`official` vs `custom`)

- **`official` public frozen suite**: Located at `suites/official/` (packaged into the wheel as `puregamebench/_bundled/official`). The current version is **`v1.3`**, containing **22 games × 15 puzzles = 330 puzzles** (5 per `easy/medium/hard` tier for each game; 12 core games = 180 puzzles + 10 `OPT_IN_ONLY_GAMES` = 150 puzzles). All 19 pre-existing `v1.2` JSON files remain byte-for-byte identical. `cli.py` continues to support historical `v1.0` / `v1.1` / `v1.2` leaderboard cohort semantics via `HISTORICAL_OFFICIAL_MANIFEST_GAMES`. `manifest.json` records the SHA-256 hash of each game's JSON; every puzzle carries a `puzzle_hash` (computed from canonical JSON of `game_id`, `payload`, and `rules_version`) and a `witness` reference solution. Overwriting the `official` suite is forbidden by default (only allowed when explicitly passing `--freeze-official --force` to re-freeze).
- **`custom` on-demand random suite**: Generated via `pgb generate` into `suites/custom/` (or `<data_dir>/custom_suite/` outside the wheel). The generator uses a multiprocess worker pool to deterministically derive per-puzzle seeds (`_derive_task_seed`), writes to a temporary directory first, runs full validation via `verify_puzzle`, `verify_witness_budget`, and `check_monotonic_tiers`, and then atomically replaces the target directory.
- **Leaderboard cohort isolation**: `BenchmarkDB.query_official_leaderboard()` only queries runs with `suite_type = 'official' AND is_complete = 1`, strictly isolating cohorts by `(rules_version, game_file_hash)` (and `suite_version` for `rules_version < 2.0` or explicit `--suite-version` filters); `v2.0+` opt-in-only suite bumps (such as `v1.2` → `v1.3`) that keep the 12 core game JSONs and hashes identical merge into a single unified core cohort (`suite_versions: ["v1.2", "v1.3"]`). Data from `custom`, `legacy`, conflicting puzzle hashes, or different rule versions is never mixed in rankings.

### 3.2 512K Turn-Atomic Context Management (`ContextManager`)

- **Full multi-turn history first**: By default, the complete conversation history from the start of the level is preserved to leverage provider Prompt Caching and reduce long-horizon reasoning costs.
- **Turn-atomic truncation**: `GLOBAL_MAX_CONTEXT_TOKENS = 512_000` (bounded by the model's own `model_max_context - output_reserve`), with a 5% safety margin (`SAFETY_MARGIN = 0.05`) on the trigger threshold. When estimated input tokens or upstream-reported actual input tokens exceed the threshold, entire `TurnRecord(assistant_msg, tool_result_msg)` pairs are dropped starting from the earliest complete turn, ensuring:
  1. `tool_use` and `tool_result` are always kept in pairs, never breaking Anthropic / OpenAI protocol constraints;
  2. Original `thinking` / `signature` / `reasoning` blocks are preserved verbatim;
  3. Only after the fixed initial level instructions (`fixed_initial_context() == True`) is a single merged summary notice emitted: `[History Truncated: the earliest N turn(s) were omitted because total input exceeded the context token limit.]`.
- **Truncation hysteresis**: Once triggered, the manager continues dropping the earliest complete turns until the estimated input falls below `TRUNCATE_TARGET_RATIO = 0.75` of the trigger threshold, leaving headroom for subsequent turns and avoiding per-turn re-truncation that would mutate the prompt prefix and invalidate ~480K-token Prompt Caches on every turn.
- **Fallback retry**: If the upstream API still unexpectedly returns a context-overflow error, `force_shrink_on_api_error()` drops an additional `1/3` of the currently retained earliest turns and retries automatically (always keeping at least the most recent 1 complete turn).

### 3.3 Concurrent Scheduling, Bounded EventBus & SQLite WAL

- **Concurrent runners & resume**: `Orchestrator` spawns an independent worker thread per model configuration (live `--display tui` / `web` modes cap concurrency at `<= 3`) and supports `--resume <BATCH_ID>` to automatically skip completed terminal levels (re-running only `api_error`, `interrupted`, or missing levels). If a run is interrupted mid-way by `SIGINT`, `compute_ranking()` automatically computes a fair ranking over the intersection of levels completed by all models (`common_level_keys`).
- **Bounded backpressure-isolated `EventBus`**: Each display subscriber (TUI, WebLiveServer) receives an independent queue (default `maxsize=256`). High-frequency `token_delta` and `token_counts` events are coalesced and evicted by `(type, slot)` when the queue is full so slow frontend consumers never block LLM evaluation threads, while critical state events (`level_started`, `turn_completed`, `level_finished`, `batch_finished`) are delivered via a safe queue without loss.
- **Single-writer SQLite WAL (`schema_meta` v2)**: `BenchmarkDB` enables `PRAGMA journal_mode=WAL` and foreign-key constraints. All writes are serialized through a queue to a single background writer thread `pgb-sqlite-writer`, while read queries call `flush()` first and execute over a read-only connection. `schema_meta` v2 adds `level_attempts.has_replay INTEGER NOT NULL DEFAULT 1`, automatically runs idempotent `ALTER TABLE` migration when opening legacy v1 databases, and supports `pgb db import-legacy` to idempotently import historical results without replays (marked `has_replay = 0`, `suite_type = 'legacy'`).

### 3.4 Static Site, 3-Way Parallel 3D Replay & Privacy Boundary

- **Strict privacy boundary**: Raw full multi-turn conversation logs (containing `messages`, `request`, `raw_assistant_message`) are written only to `<data_dir>/logs/*.jsonl`. When exporting the static site, `export_static_site()` never copies the `logs/` directory and strips any field that could leak raw request context via `_FORBIDDEN_REPLAY_KEYS`. `data/site/` contains only the sanitized leaderboard index (`data/index.json`), thinking/text summaries truncated to 2000 characters, and frame-by-frame 3D state snapshots (`data/replays/<attempt_id>.json`).
- **Single-`WebGLRenderer` 3-pane rendering (`ScissorManager`)**: The frontend creates only one Three.js `WebGLRenderer` instance, iterates over up to 3 side-by-side 3D viewports per frame using `setViewport` / `setScissor`, and binds a transparent DOM overlay with independent `OrbitControls` to each pane (supporting independent drag/orbit or synchronized cameras).
- **Dual-mode timeline sync (`Step Sync` / `Time Sync`)**: `ParallelReplayPage` automatically matches multiple model attempts on the same puzzle via `puzzle_hash`. **Step Sync** aligns attempts step-by-step by tool turn; **Time Sync** scans time intervals across all compared models via `buildSharedCompressedTimeline()`, identifies common idle periods where every model is waiting on API responses, compresses them into a fixed short pause, and drives game-specific `anim_hint` easing animations along with 1st/2nd/3rd place medals.

---

## 4. Developer Guide: Adding a Pure Python Game Plugin

Adding a new game requires integrating the backend plugin protocol, contract tests, and a frontend Three.js 3D scene in 5 steps:

1. **Implement the pure Python game package** `src/puregamebench/games/<game_id>/`:
   - `engine.py`: Implement the state machine, action validation, `snapshot()` export, and solver using only the standard library.
   - `generator.py`: Implement `easy`/`medium`/`hard` tier generation, producing `PuzzleSpec` instances with a `witness` and strictly increasing `difficulty_metrics["primary"]`.
   - `render.py`: Provide `render_ascii()` (for LLMs and plain-text replays) and `render_rich()` (for TUI panels).
   - `plugin.py`: Implement the `GamePlugin` and `GameInstance` protocols, properly declare `GameMeta` (`rules_version = "1.0"`, `default_limits`, `has_hidden_state`), ensure `snapshot(reveal_secret=False)` never leaks hidden truth, and support toggling truth overlay during replay via `public_secret_truth()`.
2. **Verify plugin auto-discovery**: `GameRegistry().discover_builtins()` scans `puregamebench.games.<pkg>.plugin` first (falling back to `puregamebench.games.<pkg>` if no `.plugin` module exists), and looks up `get_plugin()`, a `PLUGIN` instance, or a zero-arg `GamePlugin` subclass in order via `_extract_plugin_from_module()` (exposing both `PLUGIN` and `def get_plugin()` in `plugin.py` is recommended).
3. **Write unit and contract tests**: Create `tests/games/test_<game_id>.py` and invoke the shared contract checks in `tests/games/contract.py` (including atomic rollback on invalid tool calls, strict JSON serializability, hidden-info leak prevention, witness budget replay, tier monotonicity, etc.).
4. **Add the frontend 3D scene renderer**:
   - Implement the `SceneRenderer` interface in `web/src/scenes/<game_id>.ts` and call `registerScene("<game_id>", ...)` via `registryBase.ts`; geometries/materials reused across levels must be marked `userData.shared = true` and cleaned up together in `dispose()`.
   - Import the module in `web/src/scenes/registry.ts`.
5. **Run full cross-stack verification**:
   ```bash
   .venv/bin/pytest tests/games/test_<game_id>.py tests/games/test_all_games_registry.py -v
   cd web && npx tsc --noEmit && npm test && npm run build
   ```

---

## 5. Full Suite Generation Benchmark

### `official v1.3` Incremental Freeze (3 new Phase 6 games, total 22 games × 15 puzzles = 330 puzzles, `seed=20261225`)

- **Incremental generation** (`PYTHONPATH=src .venv/bin/python -m puregamebench generate --freeze-official --force --games atomix,rush_hour,baba_is_you --per-tier 5 --suite-version v1.3 --seed 20261225`): **`3.852s`** (3 games, 45 puzzles; 19 prior `v1.2` files unchanged)
- **Full verification** (`PYTHONPATH=src .venv/bin/python -m puregamebench verify-suite --suite official`): **`12.321s`** (22 games, 330 puzzles; hashes, witnesses, budgets, and 3-tier difficulty monotonicity all passed)
- **Total wall-clock time (generate + verify)**: **`16.173s`**

### `official v1.2` (19 games × 15 puzzles = 285 puzzles, `seed=20261213`)

- **Full generation** (`pgb generate --freeze-official --force --games all --per-tier 5 --suite-version v1.2 --seed 20261213`): **`9.026s`** (19 games, 285 puzzles)
- **Full verification** (`pgb verify-suite --suite official`): **`10.893s`** (hashes, witnesses, budgets, and 3-tier difficulty monotonicity all passed)
- **Total wall-clock time (generate + verify)**: **`19.919s`**

### Historical Reference: Earlier 16 games × 27 puzzles (`seed=12345`) Per-Game Breakdown

The following numbers are from an earlier per-game breakdown of full generation and verification for 16 games × 27 puzzles (432 puzzles total) under `seed=12345`:

- **Test environment**: `Linux lima-ai-vm 7.0.0-44-generic aarch64` (Lima VM 4 vCPU, CPU implementer `0x61`, ARMv8), Python `3.12.16`
- **Full generation** (`pgb generate --games all --per-tier 9 --seed 12345`): **`16.636s`** (16 games, 432 puzzles)
- **Full verification** (`pgb verify-suite --suite custom`): **`21.465s`** (hashes, witnesses, budgets, and 3-tier difficulty monotonicity all passed)
- **Total wall-clock time (generate + verify)**: **`38.102s`**

| Game ID | Phase | Generate 27 puzzles (`gen_27`) | Verify 27 puzzles (`verify_27`) |
| :--- | :---: | :---: | :---: |
| `bridge_lab` | 1 | `10.023s` | `17.486s` |
| `cube` | 1 | `0.131s` | `0.107s` |
| `sokoban` | 1 | `6.025s` | `0.083s` |
| `freecell` | 2 | `0.102s` | `0.048s` |
| `klotski` | 2 | `0.798s` | `0.473s` |
| `minesweeper` | 2 | `0.053s` | `0.067s` |
| `sudoku` | 2 | `0.382s` | `0.049s` |
| `tangram` | 2 | `1.347s` | `1.854s` |
| `blackbox` | 3 | `0.014s` | `0.012s` |
| `bridges` | 3 | `0.030s` | `0.026s` |
| `dominosa` | 3 | `0.059s` | `0.019s` |
| `guess` | 3 | `0.011s` | `0.002s` |
| `loopy` | 3 | `0.814s` | `0.188s` |
| `flip` | 4 | `0.015s` | `0.007s` |
| `pattern` | 4 | `0.221s` | `0.036s` |
| `pegs` | 4 | `0.039s` | `0.039s` |

> **Phase 5 3 new opt-in games single-machine benchmark (`seed=12345` derived, single-threaded 27 puzzles)**: `kakuro` generate `1.524s` / verify `0.012s`; `yinyang` generate `0.714s` / verify `0.009s`; `marble_run` generate `0.004s` / verify `0.009s`.
