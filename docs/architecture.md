# PureGameBenchmark Architecture & Developer Guide

PureGameBenchmark is a dual-tree LLM reasoning benchmark built on pure Python game engines with zero C/WASM compilation overhead. Frozen classic Tool Use (`v1/`) and WitnessBench implicit-rule discovery (`v2/`) live in physically isolated directory trees sharing identical package names (`puregamebench` and `puregamebench_cli`), dispatched in isolated subprocesses from the repository root (see [ADR 0004](adr/0004-v1-v2-full-directory-and-data-isolation.md) and [GLOSSARY-MAP.md](../GLOSSARY-MAP.md)).

---

## 1. Overall System Architecture

```mermaid
flowchart TD
    RootCLI["Root Dispatchers (run.py / run_cli.py, default v2, --ver 1)"] --> V1Proc["v1 Subprocess (v1/run.py or v1/cli/run_cli.py)"]
    RootCLI --> V2Proc["v2 Subprocess (v2/run.py or v2/cli/run_cli.py)"]

    V1Proc --> V1DB["data/v1/benchmark_v1.db + logs/ + replays/"]
    V2Proc --> V2DB["data/v2/benchmark_v2.db + logs/ + replays/"]

    V1DB --> V1Site["data/v1/site/ (v1 leaderboard build)"]
    V2DB --> V2Site["data/v2/site/ (v2 leaderboard build)"]

    V1Site --> Pages["scripts/build_pages.py (sanitize + atomic swap)"]
    V2Site --> Pages
    Pages --> Out["data/pages/ (lightweight root index.html -> v1/, .nojekyll, v1/, v2/)"]
```

---

## 2. Repository Topology & Isolation Boundaries

```text
.
├── run.py                          # Root dispatcher -> v2/run.py (default) or v1/run.py (--ver 1)
├── run_cli.py                      # Root dispatcher -> v2/cli/run_cli.py (default) or v1/cli/run_cli.py (--ver 1)
├── _root_dispatch.py               # Stdlib-only --ver parser, legacy --module* detector, PYTHONPATH isolator
├── pytest.ini                      # Root pytest scope (tests/, norecursedirs = v1 v2 data .*)
├── GLOSSARY-MAP.md                 # Multi-context map linking v1/GLOSSARY.md and v2/GLOSSARY.md
├── scripts/
│   ├── prune_and_migrate_v1_data.py  # Read-only scanner + atomic migrator (data/benchmark.db -> data/v1/)
│   └── build_pages.py              # Builds v1/web + v2/web, exports sites, gates leaks, swaps data/pages/
├── tests/                          # Cross-tree tests (root dispatch, v1/v2 suite slice, migration, pages)
├── docs/                           # Architecture, game specs, ADRs (0001-0004)
├── v1/                             # Frozen classic multi-turn Tool Use benchmark (official v1.3, 330 puzzles)
│   ├── GLOSSARY.md
│   ├── run.py                      # Inner v1 entrypoint (no --ver flag; includes db subcommand)
│   ├── pyproject.toml
│   ├── src/puregamebench/          # cli.py, core/, suites/, storage/, display/, games/
│   ├── cli/                        # PureGameBenchmarkCli (v1 stdio MCP evaluator + tests/)
│   ├── suites/official/            # 22 games x 15 puzzles (easy/medium/hard: 5 each) + manifest.json
│   ├── web/                        # Vite + Three.js v1 leaderboard & replay UI (topbar -> ./v2/#/ or ../v2/#/)
│   └── tests/
└── v2/                             # WitnessBench implicit-rule benchmark (official v2.0, 66 levels)
    ├── GLOSSARY.md
    ├── run.py                      # Inner v2 entrypoint (no --ver flag; no db subcommand)
    ├── pyproject.toml
    ├── src/puregamebench/          # cli.py, core/, suites/, storage/, display/, v2/, games/
    ├── cli/                        # PureGameBenchmarkCli (WitnessBench stdio MCP target + tests/)
    ├── suites/official/            # 22 games x 3 hard levels (L1->L3) + manifest.json + v2_ref_steps.json
    ├── web/                        # Vite + Three.js pure WitnessBench UI (topbar -> ../#/)
    └── tests/
```

### 2.1 Root Process-Isolated Dispatch (`_root_dispatch.py`)

- `run.py` and `run_cli.py` accept `--ver {1,2}` (no prefix abbreviation) and default to **`2`** (`v2`).
- Legacy v1 flags (`--module`, `--module_mode`, `--module_help`) before `--` auto-route `run.py` to `v1` when `--ver` is omitted; combining them with `--ver 2` exits with status `2`.
- `build_child_env()` prepends the target tree's `src/` (and `cli/` for `run_cli.py`) to `PYTHONPATH` while stripping any sibling tree entry.
- Inner entrypoints (`v1/run.py`, `v2/run.py`) do **not** accept `--ver`:
  - `v1`: `list-games`, `run`, `generate`, `verify-suite`, `leaderboard`, `db` (`import-legacy`).
  - `v2`: `list-games`, `run`, `generate`, `verify-suite`, `leaderboard` (no `db` subcommand; rejects `--game-opt`; `--tier` allows only `hard`; no `--eco`).
  - Both versions export static sites with **`leaderboard build`**.

### 2.2 Frozen `v1/` Classic Runtime

- **Suite & scoring**: `suites/official/` holds `official v1.3` (**22 games × 15 puzzles = 330 puzzles**, 5 per `easy/medium/hard` tier; 12 core = 180 puzzles, 10 opt-in = 150 puzzles). Default `rules_version = "2.0"` scores 80% accuracy + 20% stepped speed bonus within a unified 600s cap per level.
- **Persistence & defaults**: `v1/src/puregamebench/core/paths.py` resolves default `data_dir` to `<repo_root>/data/v1` (unless `PGB_DATA_DIR` or `--data-dir` overrides it), writing `benchmark_v1.db`, `logs/`, `replays/`, and `site/`.
- **Context & concurrency**: Multi-turn Tool Use retains full history up to `GLOBAL_MAX_CONTEXT_TOKENS = 512_000` with turn-atomic hysteresis truncation (to `75%` of threshold), bounded `EventBus` coalescing, `--resume <BATCH_ID>`, `--eco`, and `db import-legacy`.
- **Static exporter (`v1/src/puregamebench/storage/exporter.py`)**: Deduplicates attempts to keep only the latest per `(run_id, level_id)`, strips forbidden keys (`messages`, `request`, `raw_assistant_message`, `raw_log_relpath`, `replay_relpath`, `cli_session_id`, `cli_error_message`, `episode_state_json`), path-suffix keys, and host absolute paths, and fails explicitly if `v1/web/dist` is missing.
- **Frontend (`v1/web/`)**: Classic leaderboard & 3-way parallel 3D replay UI with zero WitnessBench/OAE branches; supports `window.__PGB_DATA_BASE__` for lightweight root hosting and gates the V2 switch via `SHOW_V2_SWITCH`.

### 2.3 WitnessBench `v2/` Runtime

```text
v2/src/puregamebench/v2/
├── protocol.py   # Constants (300/60/16/15/2/5, 1800s/lvl, <=65536 out/turn, v2-oae-1.0), select_v2_levels, OAE math, seams
├── baselines.py  # suites/official/v2_ref_steps.json loader/verifier & deterministic solvers
├── adapters.py   # V2GameAdapter for all 22 games (syntax-only schemas, neutral feedback, reset)
├── knowledge.py  # RuleStore (15 max, +2/call, verbatim cross-level carry-over)
├── parse.py      # Exception-free XML tag & last-closed <plan> JSON parser
├── history.py    # ObservationWindow, ActionUsageSummary, TrialMemory
├── prompts.py    # Stateless 2-message reflection prompt builder (game_prompt_code)
└── runner.py     # run_v2_episode (L1->L3 serial, checkpoint resume) & run_v2_batch
```

- **Suite & scoring**: `v2/suites/official/` holds `official v2.0` (**22 games × 3 difficulty-ladder levels = 66 levels**, ordered `L1: easy → L2: medium → L3: hard`) plus `v2_ref_steps.json`. `OAE Score` (`0–100`, `v2-oae-1.0`) weights solved levels `L1=1, L2=2, L3=3` (`weight_sum=6`) with efficiency capped at `1.15`; each level has a `1800s` (30 min) hard wall-clock cap, `60` episode reflections, and `<=65,536` output tokens per turn.
- **Persistence & empty export**: `v2/src/puregamebench/core/paths.py` resolves default `data_dir` to `<repo_root>/data/v2`, writing `benchmark_v2.db`. When `benchmark_v2.db` does not exist or is empty, `leaderboard build` emits a valid `benchmark_version: 2` empty `index.json` containing all 22 games' metadata without creating `.db` or WAL files on disk.
- **Privacy & frontend (`v2/web/`)**: Strips the same forbidden CLI/path fields, fails if `v2/web/dist` is missing, renders OAE `0–100` standings and Reflection/Rule Book panels synced by `call_idx === turn_idx`, and displays a fixed topbar link to `../#/`.
- **Legacy modules & CLI migration**: The 4 pre-split legacy modules (`v2/src/puregamebench/core/{context,orchestrator,runner}.py` and `storage/eco.py`) have been physically removed. `v2/cli/` is now migrated to a thin stdio MCP wrapper over `V2GameAdapter` (`plan_cap=None`, empty tool descriptions, stripped schemas, `1800s` per-level wall-clock cap settling as `level_timeout` / `out_of_time`, streaming violation termination, and direct `BenchmarkDB.as_v2_sink()` writes).

### 2.4 Mandatory Dependency Boundaries

1. **Strict isolation of `games/<id>/engine.py`**: Uses only the Python standard library and `games/_solvers/` (`bridge_lab` also uses `numpy` with a pure-stdlib fallback). Never imports `core/`, `storage/`, `display/`, or third-party SDKs.
2. **Shared pure-Python solvers (`games/_solvers/`)**: `exact_cover.py` (DLX for `sudoku`, `dominosa`), `exact_sqrt2.py` (`Q(sqrt(2))` rational geometry for `tangram`), and `union_find.py` (disjoint sets for `bridges`, `loopy`).
3. **Cross-stack & cross-tree guardrails**: Root `tests/test_cross_tree_suites.py` verifies `v1` (330 puzzles) and `v2` (66-level E/M/H ladder slice); each tree's `tests/games/test_all_games_registry.py` checks 1:1 alignment across Python plugins, `web/src/scenes/registry.ts`, and `suites/official/manifest.json`.

---

## 3. Data Migration, Static Sites & Pages Assembly

### 3.1 v1 Historical Data Migration (`scripts/prune_and_migrate_v1_data.py`)

- Defaults to **dry-run** read-only scanning (`file:...?mode=ro`, never instantiating `BenchmarkDB`). `--apply` is the only write switch.
- Defaults: `--source-data-dir data` (reads `data/benchmark.db`) and `--target-data-dir data/v1` (writes `data/v1/benchmark_v1.db` plus referenced `logs/` and `replays/`).
- Keeps only `status IN ('complete', 'eco_assumed') AND is_complete = 1 AND suite_type = 'official'`, deduplicated per `(model, thinking, agent_label_for_llm_type(llm_type), game_id)` by latest `(finished_at or started_at, run_id)`, refuses WitnessBench (`v2-oae-1.0` / `benchmark_version == 2`) rows, preserves retry `level_attempts` for exporter deduplication, rebuilds partial `batches` summaries, and refuses to overwrite an existing target DB.

### 3.2 Dual-Version Static Site (`scripts/build_pages.py`)

1. Verifies `v1/web/node_modules`, `v2/web/node_modules`, and `<v1_data_dir>/benchmark_v1.db` exist (missing `benchmark_v2.db` is valid and produces an empty 22-game site with zero `.db`/WAL creation).
2. Builds `v1/web` and `v2/web` (`vite build` with `base: "./"`).
3. Runs isolated `v1` and `v2` `leaderboard build` subprocesses with explicit `--data-dir` and `--out` (preventing external `PGB_DATA_DIR` pollution).
4. Scans exported HTML/JSON to block `cli_session_id`, `cli_error_message`, and host absolute paths.
5. Stages `index.html` (JS redirect to `./v1/` preserving `window.location.search + window.location.hash`, `<noscript>` meta refresh + fallback link), empty `.nojekyll`, `v1/`, and `v2/` in a sibling temp directory, then atomically swaps into `data/pages/` (preserving prior output on failure).

`scripts/build_pages.py` performs **zero** Git write operations or remote calls. Pass `--serve [--port <port>]` to preview locally on `127.0.0.1`. Manual publishing instructions use a temporary `git worktree` and ordinary fast-forward push (see `README.md` / `README.zh.md`).

### 3.3 Single-`WebGLRenderer` 3-Way Replay

Both `v1/web` and `v2/web` create one Three.js `WebGLRenderer`, rendering up to 3 side-by-side viewports per frame via `ScissorManager` (`setViewport` / `setScissor`) with independent transparent DOM `OrbitControls`. `ParallelReplayPage` matches attempts by `puzzle_hash` and supports **Step Sync** and idle-compressed **Time Sync**. Raw conversation logs stay under `<data_dir>/logs/*.jsonl` and are never copied to static sites.

---

## 4. Developer Guide: Adding a Game Plugin & Running Tests

Because `v1/` and `v2/` are physically split, add or fix shared game engines in both trees as needed:

1. Implement `src/puregamebench/games/<game_id>/` (`engine.py`, `generator.py`, `render.py`, `plugin.py`).
2. Confirm discovery via `GameRegistry().discover_builtins()` (exposing `PLUGIN` and `get_plugin()`).
3. Add `tests/games/test_<game_id>.py` reusing shared checks in `tests/games/contract.py`.
4. Add `web/src/scenes/<game_id>.ts` calling `registerScene(...)` and import it in `web/src/scenes/registry.ts`.
5. Run verification in isolated processes (Python packages share the same name and must not run inside one `pytest` session; frontend tests use Node's test runner via `node --import tsx --test`):

```bash
# Root cross-tree tests
python -m pytest tests

# v1 Python + CLI tests (isolated process)
(cd v1 && python -m pytest tests cli/tests)

# v2 Python + CLI tests (isolated process)
(cd v2 && python -m pytest tests cli/tests)

# Frontend checks & builds (run in both v1/web and v2/web)
(cd v1/web && npx tsc --noEmit && npm test && npm run build)
(cd v2/web && npx tsc --noEmit && npm test && npm run build)
```

---

## 5. Historical Suite Generation Benchmarks (Pre-Split `official v1.3` / `v1.2`)

The measurements below were captured when generating and verifying the `official v1.3` and `v1.2` suites prior to the `v1/`/`v2/` directory split:

### `official v1.3` Incremental Freeze (22 games × 15 puzzles = 330 puzzles, `seed=20261225`)

- **Incremental generation** (3 Phase 6 games, 45 puzzles; 19 prior `v1.2` files unchanged): **`3.852s`**
- **Full verification** (22 games, 330 puzzles): **`12.321s`**
- **Total wall-clock time**: **`16.173s`**

### `official v1.2` (19 games × 15 puzzles = 285 puzzles, `seed=20261213`)

- **Full generation**: **`9.026s`**
- **Full verification**: **`10.893s`**
- **Total wall-clock time**: **`19.919s`**

### Earlier 16 games × 27 puzzles (`seed=12345`) Per-Game Breakdown

- **Environment**: `Linux lima-ai-vm 7.0.0-44-generic aarch64` (4 vCPU, ARMv8), Python `3.12.16`
- **Full generation**: **`16.636s`** (432 puzzles); **Full verification**: **`21.465s`**; **Total**: **`38.102s`**

| Game ID | Phase | Generate 27 puzzles | Verify 27 puzzles |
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

> **Phase 5 opt-in games (`seed=12345` derived, single-threaded 27 puzzles)**: `kakuro` generate `1.524s` / verify `0.012s`; `yinyang` generate `0.714s` / verify `0.009s`; `marble_run` generate `0.004s` / verify `0.009s`.
