# PureGameBenchmark Comprehensive Upgrade and Architecture Refactoring Design Document

- **Date**: 2026-12-04
- **Status**: Approved historical design (2026-12-05). See `docs/architecture.md` for the current implementation.
- **Scope**: Large multi-phase project (4 delivery phases + Phase 0 repository cleanup)
- **Reference**: [Simon Tatham's Portable Puzzle Collection](https://www.chiark.greenend.org.uk/~sgtatham/puzzles/)

> Note: Items marked **`[Default Recommendation]`** are tentatively proposed during the design phase with rationale and can be modified directly during review; unmarked core requirements come from confirmed requirement alignment.

---

## 1. Background & Intent (Intent & Why)

The goal of `PureGameBenchmark` is to build an **open-source pure-reasoning and efficiency LLM Benchmark** for external users, with maintainers producing an official **Leaderboard** based on a local historical test database.

Unlike evaluations that rely on visual screenshots, code sandboxes, or web search tools, this benchmark requires models to solve single-player, zero-dexterity, clearly ruled, difficulty-tiered logic puzzles using **pure text game state descriptions**, measuring both **pure reasoning ability (solve rate and difficulty-weighted score)** and **reasoning efficiency (token consumption, wall-clock duration, steps, and budget utilization)**.

**Success Criteria**: Provide external users and researchers with an open-source evaluation benchmark that is **visually intuitive, engaging to watch, fair and reproducible, and cleanly structured**—capable of running up to 3 LLMs side-by-side locally (terminal ASCII and browser Three.js 3D) as well as browsing all historical results on a static Leaderboard website and selecting any 3 LLMs for parallel 3D replay.

---

## 2. Goals, Non-Goals, and Anti-Goals

### 2.1 Goals

1. **Unified Architecture & Clean Directory Layout**: Eliminate ~600 lines of duplicated runner code in each of `sokoban` / `cube` / `bridge_lab`, adopt a standard `src/puregamebench/` package layout and unified `GamePlugin` interface with zero C compilation dependencies for readability and community contributions.
2. **16 Pure-Python Logic Games**: Retain the existing 3 games, add 5 classic games, and include 8 curated Simon Tatham puzzles (5 P0 + 3 P1), all with pure-Python engines, ASCII rendering, 3D state snapshots, and difficulty-tiered level generators.
3. **Dual Suite System (`official` / `custom`)**:
   - `official`: Pre-generated, immutable standard suite committed to Git, with **9 puzzles** each for `easy / medium / hard` (**27 puzzles/game**, **432 puzzles total** across 16 games).
   - `custom`: Standalone level generator command that randomly generates a fresh `custom` suite on each run; evaluations can freely choose `--suite official` or `--suite custom`.
4. **Pure-Text Multi-Turn Interaction + 512K Auto-Truncation**: Provide only pure-text states and `tool-use` action tools to the LLM; preserve full multi-turn conversation history, automatically truncating the earliest complete turns when total input exceeds **512K tokens**, leaving a single summary record stating "the earliest N turn(s) were omitted".
5. **3-Way Parallel Live Evaluation & Multiple Display Modes**: Support evaluating up to **3 LLMs simultaneously**, with **headless (`none`)**, **terminal ASCII (`tui`)**, **browser URL live Three.js 3D (`web`)**, and **`tui,web` simultaneously**; display **#1 / #2 / #3 rankings** upon completion (or `Ctrl+C` interruption).
6. **Local Historical Database & Static Leaderboard Website**: Maintain a local SQLite historical database and generate a pure static Leaderboard website with one command, **including replays of all historical results** and supporting **up to 3 LLMs in parallel 3D replay** in the browser.

### 2.2 Non-Goals

- **Online Deployment & Hosting**: Domain setup, CI auto-deployment, CDN, or GitHub Pages publishing for the static site are out of scope.
- **External Online Submission Service**: No user accounts, authentication, cloud API evaluation, or PR auto-verification system.
- **All 40 Simon Tatham Puzzles**: Explicitly includes only the 8 curated puzzles (see Section 9); the remaining 32 are excluded for now.
- **Multimodal Input & External Tools**: No images/screenshots, code executors, filesystem access, or web search provided to evaluated LLMs.
- **Historical Parallel Replay in Terminal/Live Mode**: Parallel replay is **only** provided on the static Leaderboard website.
- **Action/Reaction or Multiplayer Games**: Only single-player pure-reasoning puzzles are covered.

### 2.3 Anti-Goals (Failure Conditions Even If "It Runs")

- **Static Site Bloat**: Bundling raw JSONLs containing full 512K multi-turn prompts directly into the website, causing homepage freezes or tens-of-MB per-level replays.
- **Leaderboard Pollution**: `custom` suites, partial runs, or modified-puzzle runs mixing into the `official` main leaderboard without isolation.
- **Protocol-Breaking Truncation**: Splitting `assistant(tool_use)` and `user(tool_result)` during 512K truncation, causing Anthropic / OpenAI API 400 errors that abort evaluation.
- **Unsolvable or Ambiguous Levels**: Generators producing unsolvable levels, multi-solution logic puzzles that should be unique, or floating-point errors misjudging valid geometric moves (e.g., Tangram).
- **Hidden Native Compilation Barriers**: Introducing required dependencies that need `gcc`/`cmake`/`rust` compilation, violating the chosen pure-Python path.

---

## 3. Constraints & Current Repository Baseline

### 3.1 Existing Code Baseline (Verified)

| Path | Current Summary | Key Issues |
|---|---|---|
| `run.py` (187 lines) | Hardcoded dispatch to 3 modules | No plugin registry; cannot scale to 16 games |
| `common/llm_client.py` (741 lines) | Sync client supporting `anthropic_message`, `openai_completion`, `openai_response`, with streaming callbacks and `thinking=max` | Solid base, but none of the 3 protocols preserve/send back native `thinking`/`reasoning` blocks; `_stream_anthropic` silently strips `thinking`/`betas` on any `BadRequestError`; Anthropic only reads `usage.input_tokens` and misses cached tokens |
| `common/tui.py` (588 lines) | Rich Live single-model panel + frame queue playback thread | Hardcoded `sokoban_to_rich` / `cube_to_rich`; cannot show 3 models side-by-side |
| `common/trajectory.py` (50 lines) | Writes full JSONL turn logs per level | Lacks compact 3D replay frame format |
| `common/history.py` (27 lines) | Appends Markdown summary to `historyrecord.md` | Cannot filter, deduplicate, or aggregate leaderboards |
| `sokoban/` (`game.py` 281 lines, `test.py` 584 lines) | 12 puzzles (all 10×10, 4 boxes, 4 each for easy/medium/hard, overlapping `pushes` 20–41, no witness), Chinese prompts | No `MAX_DURATION_SEC` timeout; runner heavily duplicated with the other two |
| `cube/` (`game.py` 306 lines, `test.py` 618 lines) | `puzzles.json` has 6 buckets `2/easy..hard` and `3/easy..hard` (only stores `state` string without solve sequence; `2/easy` has 2-move puzzles; `3/hard` `distance` is `null`), English prompts, 600s limit | Defaults to 2×2 only; prompt language inconsistent with `sokoban`/`bridge_lab` |
| `bridge_lab/` (`engine.py` 1822 lines, `anim.py` 288 lines, `test.py` 645 lines) | 6 hand-written physics truss levels (2 each for simple/medium/complex, no original-spec witness; `test_engine.py:84` modifies `resilience` condition in test), 2 submission chances, Chinese prompts and diagnostics | `test_engine.py` lives inside the source directory and asserts Chinese substrings (e.g., `L123` overlap error string); lacks a level generator |
| `tests/` | `test_common.py`, `test_games.py` | Does not include `bridge_lab/test_engine.py` |
| Root directory | Missing `pyproject.toml`; `.gitignore` ignores `logs/`, `results/` | Historical `logs/`, `results/` were tracked; current workspace has 232 deletion records and **6 uncommitted code/doc modifications** (`README.md`, `bridge_lab/engine.py`, `bridge_lab/test_engine.py`, `cube/game.py`, `cube/test.py`, `tests/test_games.py`) |

**Workspace Protection Constraint**: During refactoring, **never** overwrite or discard the uncommitted changes in the 6 files above—migrate on top of their latest contents. Git index cleanup for `logs/` and `results/` must only use `git rm --cached` / commit existing deletions without deleting untracked local data.

### 3.2 Runtime Environment & Dependency Constraints

- **Python**: `>= 3.11` (verified locally on `Python 3.14.4`). Keep core runtime dependencies lightweight: `anthropic`, `openai`, `pyyaml`, `rich`, `numpy` (existing dependencies, all mature wheels), plus optional pure-Python/lightweight WebSocket dependency (`[web]` extra) for Web live mode.
- **Frontend Build & Packaged Resource Resolution**: Node.js `>= 20` (verified locally `v24.22.3` + `npm`), using Vite + TypeScript + Three.js. When building the wheel, include read-only assets (`suites/official/` and `web/dist/`) as `puregamebench` package data and read them uniformly via `importlib.resources` (also works in editable installs), preventing missing suites or frontend assets when running outside the repo directory.
- **Writable Path Resolution**: Config resolves `--config` → `./config.yaml`; local writable data directory resolves `--data-dir` → env `PGB_DATA_DIR` → `./data`; `custom` suite defaults to `./suites/custom/` inside the repo or `<data_dir>/custom_suite/` outside the repo (overridable via `--custom-dir`).
- **Open-Source Licensing & Clean-Room Implementation**: Follows existing `LICENSE`; the 8 curated puzzles are **clean-room implemented in pure Python** based on public rules of Simon Tatham's Portable Puzzle Collection (MIT) without copying C source code, with attribution in `README.md` and docs.

---

## 4. Approaches & Selection

| Approach | Core Mechanism | Pros | Cons / Risks | Decision |
|---|---|---|---|---|
| **Approach 1: Hybrid Engine (Python + SGT C Bridge)** | Compile 8 curated + `Solo`/`Mines` into lightweight headless `libsgp`, called from Python via `ctypes` (`new_desc`, `execute_move`) | Proven unique-solution and difficulty-tiered generators; fast development | External source installs require a local C compiler (`gcc`/`clang`); mixes C and Python | Rejected |
| **Approach 2: Pure Python for All 16 Games** | Implement all 16 game engines, solvers, and generators in pure Python; frontend uses a shared single WebGL base + 16 dedicated Three.js 3D scenes | Zero C compilation dependencies, `pip install` works out of the box; unified, clean, easy to read and contribute to; manageable scope at 16 games | Need high-quality pure-Python CSP/backtracking solvers for `loopy`, `bridges`, `pattern`, `dominosa`, `sudoku` to guarantee unique solutions and tier separation | **Selected** |
| **Approach 3: Emscripten WASM + 2D Texture 3D Board** | Compile SGT to WASM, render 2D Canvas textures onto a 3D tabletop for other puzzles | Cross-platform without `gcc`; quick initial rendering | No `emcc` locally; introduces WASM toolchain/runtime; 2D textures weaken 3D visual appeal | Rejected |

**Rationale**: Focusing SGT selection from 40 puzzles down to 8 yields **16 games / 432 `official` puzzles**. A 100% pure-Python implementation eliminates compilation barriers for external users and best aligns with the open-source goal of a clean, readable codebase.

---

## 5. Project Directory & Structure Optimization Plan

### 5.1 Target Directory Tree

```text
PureGameBenchmark/
├── pyproject.toml                   # Unified project metadata, dependencies, extras, and `pgb` CLI entry point
├── README.md                        # Project overview, quick start, 16-game summary, CLI usage
├── LICENSE
├── .gitignore                       # Ignores config.yaml, data/, suites/custom/, web/node_modules/
├── config.yaml.example              # Model config template
├── run.py                           # [Default Recommendation] Thin compatibility shim forwarding legacy args to `pgb run`
├── src/
│   └── puregamebench/
│       ├── __init__.py
│       ├── cli.py                   # Unified CLI: run / generate / verify-suite / leaderboard / list-games
│       ├── core/                    # Zero-game-coupling core layer
│       │   ├── __init__.py
│       │   ├── config.py            # config.yaml loading, env var resolution, ModelConfig
│       │   ├── llm_client.py        # Multi-protocol sync client (Anthropic / OpenAI Chat / Responses)
│       │   ├── context.py           # 512K full-turn truncator + token estimation/anchoring
│       │   ├── protocol.py          # GamePlugin / GameInstance / StepOutcome / PuzzleSpec / TerminalReason
│       │   ├── events.py            # EventBus and standard event/frame dataclasses
│       │   ├── runner.py            # Single-level evaluation loop (budget, timeout, retries, truncation, frame emission)
│       │   ├── orchestrator.py      # Up-to-3-model concurrent scheduler + 1/2/3 ranking calculation
│       │   └── registry.py          # Game plugin registry (auto-discovery and metadata lookup)
│       ├── display/                 # Display backends subscribing only to EventBus
│       │   ├── __init__.py
│       │   ├── headless.py          # Silent/background mode (zero spam, errors or final summary only)
│       │   ├── tui.py               # Rich Live 1-3 col parallel ASCII panels + narrow-screen adaptation + 1/2/3 podium
│       │   └── web_server.py        # Local HTTP + WebSocket live spectator server (supports reconnect/late-join snapshot sync)
│       ├── storage/                 # Persistence and static site export
│       │   ├── __init__.py
│       │   ├── db.py                # SQLite (WAL mode) batches / runs / level_attempts read/write
│       │   ├── trajectory.py        # Raw full JSONL log writer (local data/logs/ only)
│       │   ├── replay.py            # Compact 3D replay file writer/reader (data/replays/)
│       │   └── exporter.py          # Static Leaderboard website and data exporter (data/site/)
│       ├── suites/                  # Suite loading, generation scheduling, and verification
│       │   ├── __init__.py
│       │   ├── loader.py            # official / custom loading and SHA-256 verification
│       │   └── generator.py         # Parallel batch generator (defaults to custom, protects official from accidental overwrite)
│       └── games/                   # 16 game plugins (one self-contained subpackage each)
│           ├── __init__.py
│           ├── _solvers/            # Shared pure-Python solvers (e.g., exact cover / union-find / exact sqrt2)
│           ├── sokoban/             # Uniform 4-file structure per game subpackage:
│           │   ├── __init__.py      #   Exports Plugin class and registers metadata
│           │   ├── engine.py        #   Pure rules state machine (no I/O, no LLM deps)
│           │   ├── generator.py     #   3-tier level generator + solvability/uniqueness verifier
│           │   ├── render.py        #   ASCII text render + Rich coloring + 3D snapshot serialization
│           │   └── plugin.py        #   Prompt, tool schema, action parsing, budget & GamePlugin adapter
│           ├── cube/
│           ├── bridge_lab/          #   Includes physics frame generation migrated from anim.py
│           ├── sudoku/
│           ├── minesweeper/
│           ├── freecell/
│           ├── klotski/
│           ├── tangram/
│           ├── blackbox/
│           ├── bridges/
│           ├── loopy/
│           ├── dominosa/
│           ├── guess/
│           ├── pattern/
│           ├── flip/
│           └── pegs/
├── suites/
│   ├── official/                    # Fixed public suite (27 puzzles each, 432 total, committed to Git)
│   │   ├── manifest.json            # Version, generation spec, per-file SHA-256
│   │   ├── sokoban.json
│   │   └── ... (16 files)
│   └── custom/                      # Locally generated random custom suite (.gitignore, .gitkeep only)
├── web/                             # Vite + TypeScript + Three.js frontend (shared by live spectating & static site)
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── index.html
│   └── src/
│       ├── main.ts                  # Routes: Leaderboard / Run Detail / 3-Way Parallel Replay / Live Arena
│       ├── api/                     # Static JSON loader + WebSocket live client
│       ├── engine3d/                # Single WebGLRenderer 3-pane scissor manager, shared lighting/camera/interpolation
│       ├── scenes/                  # Dedicated Three.js scene renderers for 16 games (sharing primitives)
│       ├── pages/                   # LeaderboardPage / ParallelReplayPage / LiveArenaPage
│       └── components/              # Ranking table, efficiency scatter plot, sync playback bar, HUD cards, reasoning drawer
├── tests/                           # All tests consolidated
│   ├── core/                        # config / llm_client / context 512K truncation / runner / orchestrator
│   ├── storage/                     # SQLite / replay / exporter
│   ├── suites/                      # official manifest verification / custom generation
│   └── games/                       # Rules/generator/snapshot contract tests for 16 games (incl. former bridge_lab/test_engine.py)
├── docs/
│   ├── architecture.md              # Architecture and contributor guide for adding new game plugins
│   ├── game-specs.md                # Quick reference for text protocols of 16 games
│   └── superpowers/specs/           # Design spec documents
└── data/                            # All local runtime artifacts (.gitignore; specified via --data-dir for wheel)
    ├── benchmark.db                 # SQLite historical test database
    ├── logs/                        # Raw full multi-turn JSONLs (named by attempt_id, local audit only)
    ├── replays/                     # Compact replay JSONs (named by attempt_id)
    └── site/                        # Pure static website directory output by `pgb leaderboard build`
```

### 5.2 Module Dependency Boundary Rules

To prevent code rot as games grow, strictly enforce unidirectional dependencies:

- `games/<id>/engine.py` may **only** depend on Python stdlib, `numpy`, and `games/_solvers/`; importing `llm_client`, `rich`, `sqlite3`, or any network library is forbidden.
- `core/` must **not** hardcode imports of any concrete game implementation or display backend, depending only on `protocol.py` and `registry.py`.
- `display/` and `storage/` work **only** by subscribing to `EventBus` events and reading/writing standard data models, decoupled from each other.
- All 16 game subpackages follow an **identical 4-file structure** (`engine.py`, `generator.py`, `render.py`, `plugin.py`), so reading any one explains all others.

### 5.3 Legacy Path Migration Mapping

| Legacy Path | New Path | Migration Notes |
|---|---|---|
| `common/config.py` | `src/puregamebench/core/config.py` | Preserve env var resolution and `ModelConfig` |
| `common/llm_client.py` | `src/puregamebench/core/llm_client.py` | Preserve 3 protocols & streaming callbacks; add native `thinking`/`reasoning` block pass-through, Anthropic cached token accounting, context-length error branching (without wrongly downgrading `thinking`) |
| `common/trajectory.py` | `src/puregamebench/storage/trajectory.py` | Write to `data/logs/`, add truncation metadata |
| `common/tui.py` | `src/puregamebench/display/tui.py` | Extract game-specific rendering into each `games/<id>/render.py`; refactor to 1–3 side-by-side panels |
| `common/history.py` | Deprecated (replaced by `storage/db.py`) | Historical queries use `pgb leaderboard show` and static site |
| `sokoban/game.py` | `src/puregamebench/games/sokoban/engine.py` | Split into `render.py`, `plugin.py`, `generator.py` |
| `sokoban/test.py` | Deprecated (logic merged into `core/runner.py`) | Eliminates ~580 lines of duplicated code |
| `cube/game.py` / `cube/test.py` | `src/puregamebench/games/cube/*` | Split and migrate after preserving uncommitted changes |
| `bridge_lab/engine.py` / `anim.py` | `src/puregamebench/games/bridge_lab/*` | Split and migrate after preserving uncommitted changes |
| `bridge_lab/test_engine.py` | `tests/games/test_bridge_lab_engine.py` | Consolidated into `tests/` |
| `sokoban/puzzles.json` etc. | `suites/official/<game>.json` | Retain existing puzzles as baseline and complete to 27 puzzles per game |
| Root `logs/`, `results/` | Moved to `data/` and cleaned from Git index | Commit existing deletion records to keep repo size clean |

---

## 6. Core Architecture & Data Flow

```mermaid
flowchart LR
    CLI["CLI (pgb run)"] --> ORCH["Orchestrator (<=3 Worker Threads)"]
    ORCH --> W1["Worker 1: Model A"]
    ORCH --> W2["Worker 2: Model B"]
    ORCH --> W3["Worker 3: Model C"]
    W1 -->|"GamePlugin + ContextTruncator(512K) + LLMClient"| BUS["Thread-Safe EventBus"]
    W2 --> BUS
    W3 --> BUS
    BUS --> H["Headless Display"]
    BUS --> TUI["Rich ASCII TUI (1-3 cols)"]
    BUS --> WS["Local WebSocket Server (1-3 cols)"]
    BUS --> DB["SQLite Writer (data/benchmark.db)"]
    BUS --> RAW["Raw JSONL Writer (data/logs/)"]
    BUS --> REP["Compact Replay Writer (data/replays/)"]
    DB --> EXP["Static Site Exporter"]
    REP --> EXP
    EXP --> SITE["data/site/ (Leaderboard + 3-Way Replay)"]
    WS --> BROWSER["Browser Live 3D View"]
```

### 6.1 Unified `GamePlugin` / `GameInstance` Protocol

- **`GameMeta`**: `id`, `name`, `phase` (`1..4`), `category` (e.g., spatial planning / topological reasoning / inverse causality), `version`, `has_hidden_state: bool`, `default_limits: LevelLimits`.
- **`GamePlugin`**:
  - `meta: GameMeta`
  - `create_instance(puzzle: PuzzleSpec) -> GameInstance`
  - `generate_puzzle(tier: Tier, rng: random.Random, index: int) -> PuzzleSpec`
  - `verify_puzzle(puzzle: PuzzleSpec) -> VerifyResult` (verifies legality, solvability, and unique solution when required)
- **`GameInstance`**:
  - `system_prompt() -> str`
  - `initial_message() -> str`
  - `tools() -> list[dict]`
  - `apply_tool_call(name: str, arguments: dict, budget: StepBudget) -> StepOutcome`: passes remaining `StepBudget(remaining_steps, remaining_calls, max_batch_size)` before execution to prevent a single batch call from solving after exceeding step limits (aligning with existing `sokoban/test.py:250` and `cube/test.py:322`). `StepOutcome` returns plain-text `feedback`, `steps_delta`, `chance_reset: bool`, `valid: bool`, `terminal: TerminalReason | None`, sub-animation `frames: list[dict]`, `action_label: str`, `extra_metrics: dict`. Clearly distinguishes **steps within a single chance** (e.g., `steps_in_chance` reset on `sokoban` `restart`/deadlock) from **cumulative total steps** (used for efficiency stats and tie-breaking).
  - `render_ascii() -> str` (for LLM plain text and fallback output)
  - `render_rich() -> RenderableType` (for Rich TUI colored display; defaults to falling back to `render_ascii()`)
  - `snapshot(reveal_secret: bool = False) -> dict` (for Three.js live rendering and compact replays; contains `schema_version`, `game_id`, `state`, `meta`, `anim_hint`)
  - `public_secret_truth() -> dict | None` (only provided at terminal/replay for hidden-information games; **never** sent to the LLM)

### 6.2 Standard Event Stream (`EventBus`)

Thread-safe pub/sub bus carrying monotonically increasing `seq` and millisecond timestamp `ts_ms`. **Persistence and display isolation**: database/trajectory writers do not share blocking queues with slow frontends; `TUI` and `WebServer` each consume **independent bounded queues**, coalescing/dropping stale high-frequency `token_delta` previews when busy so a slow browser never slows down evaluation or blocks disk writes.

- Batch-level: `batch_started`, `batch_finished` (with final ranking list)
- Model-slot-level: `slot_assigned` (slot `0 | 1 | 2`), `model_started`, `model_finished`
- Level-level: `level_started` (with initial `snapshot` and ASCII/Rich frame), `level_finished` (with `passed`, `score`, `terminal`, `duration_ms`, tokens, and ground truth)
- Turn-level: `turn_started`, `token_delta` (streaming text), `token_counts` (streaming token increments), `frame_emitted` (including sub-frames for batched multi-step actions such as step-by-step Sokoban pushes, bridge-crossing vehicle samples, laser paths), `turn_truncated` (recording how many early turns were truncated), `turn_completed`

### 6.3 Unified Budgets & Terminal States

Establish unified `LevelLimits` for each game (overridable per `easy / medium / hard` tier):

- `max_duration_sec`: single-level wall-clock timeout (fixing the missing timeout in original `sokoban`). **`[Default Recommendation]`** Since reasoning models often need 600–1500s on hard puzzles (such as `bridge_lab`, `sokoban`), relax defaults by tier to `easy: 600s`, `medium: 900s`, `hard: 1800s`, and authorize the implementer to draft initial `LevelLimits` for all 16 games (including `blackbox` `hard` max ray budget), calibrated from trial runs and locked into `rules_version` before freezing `official v1.0`.
- `max_tool_calls`: maximum number of tool calls
- `max_steps`: maximum effective steps/actions (e.g., `max_attempts = 2` for `bridge_lab`), paired with `max_batch_size` to cap single-batch action size
- `max_chances`: maximum restart chances (e.g., `sokoban = 3`; `1` for games without restarts)
- `max_empty_retries`: limit on consecutive turns without tool calls (default `3`)
- **`[Default Recommendation]`** Prompt language & interaction: uniformly adopt **English prompts** for the international open-source community (resolving the current mix of Chinese in `sokoban`/`bridge_lab` and English in `cube`), and uniformly use **`tool-use` structured JSON action calls**. **`bridge_lab` minimal-change boundary**: keep `bridge_lab/engine.py` numerical logic and original Chinese diagnostic strings unchanged (avoiding breaking existing `test_engine.py` Chinese substring assertions), performing English diagnostic mapping only in `games/bridge_lab/plugin.py` and providing English `title` in `suites/official/bridge_lab.json`.

Standard `TerminalReason` enum:
`solved` | `out_of_calls` | `out_of_steps` | `out_of_time` | `out_of_chances` | `deadlock` | `failed_final_attempt` | `context_overflow` | `empty_response_limit` | `api_error` | `interrupted`.

**Terminal Judgment Priority** (e.g., solving on the exact last step / last call):
`solved` > `deadlock` / `failed_final_attempt` > `out_of_steps` > `out_of_chances` > `out_of_calls`.

**Monotonic Clock Deadline (Replacing Simple Chunk Read Timeout)**: HTTPX streaming read timeouts only measure inter-chunk intervals, allowing slow continuous streams to exceed the per-level time limit. The runner records a single `deadline = time.monotonic() + max_duration_sec` per level, enforced across requests, retries, and streaming loops: every request sets its timeout to remaining time, and **every received stream event checks `deadline` and global `stop_event`**, immediately calling `close()` to abort in-flight streams on timeout and recording `out_of_time` (preserving counted tokens).

### 6.4 512K Token Full Multi-Turn History Truncation & Reasoning Block Pass-Through

Before every `LLMClient.chat()` call, `ContextManager` checks the current conversation history:

1. **Effective Input Limit**: **`[Default Recommendation]`** Global hard cap `MAX_CONTEXT_TOKENS = 512_000` (decimal 512K). If a model configures a smaller native window `max_context_tokens` in `config.yaml`, the effective input limit is `min(512_000, max_context_tokens - output_reserve)`; reserve a **5% safety margin** to trigger truncation early, accounting for `system_prompt`, `tools` schema, and the fixed initial puzzle **from turn 1**.
2. **Token Estimation & Cache Accounting**:
   - Anchor on the previous API response's total input tokens, applying conservative local estimation (pure-Python char/byte heuristic) for newly added turns and decrementing/recomputing after pruning.
   - **Anthropic Counting Fix**: Total input tokens are uniformly counted as `input_tokens + cache_creation_input_tokens + cache_read_input_tokens` (while separately recording cache breakdown for efficiency analysis), fixing the original code's undercounting from reading only `usage.input_tokens`.
3. **Three-Protocol Native Reasoning Block Pass-Through (Preventing 400s & Amnesia)**:
   - `ChatResponse` preserves protocol-required native output blocks (e.g., Anthropic `thinking` blocks with `signature`, OpenAI Responses `reasoning` items, DeepSeek `reasoning_content`), **passing them back verbatim** on subsequent turns while saving a readable reasoning excerpt in compact replays.
   - **Fix `_stream_anthropic` Mis-Downgrade**: Stop silently stripping `thinking` / `betas` on arbitrary `BadRequestError`s; route context-limit errors back to `ContextManager` for truncation while **preserving the evaluation's `thinking` setting**.
4. **Atomic Truncation by Complete Turn**:
   - Partition messages into: fixed header (`system_prompt` + initial frame marked as fixed static puzzle) and ordered turn list `Turn_1..Turn_k`.
   - Each `Turn_i` must contain **the complete `assistant` message (including native reasoning blocks and all `tool_use`s) and the immediately following `user` message (including all matching `tool_result`s)**, never splitting pairs (ensuring validity across Anthropic Messages, OpenAI Chat, and OpenAI Responses).
   - When over limit, remove whole turns starting from earliest `Turn_1`, incrementing `truncated_turn_count` and recomputing length, **always keeping at least the most recent 1 complete turn** (or initial message on turn 1).
5. **Single Truncation Summary Record**: Insert (or update in-place) **exactly one** notice record after the fixed header and before the earliest retained turn (never stacking multiple notices):
   ```text
   [History Truncated: the earliest {N} turn(s) were omitted because total input exceeded the context token limit.]
   ```
6. **Fallback Retry & Overflow Termination**: If the upstream API still returns a `context_length_exceeded`-class error, keep pruning the earliest retained turns (at least 1 turn per retry, accelerating proportionally for 128K/200K models) and retry; **if only fixed header + most recent 1 turn (or turn 1) remains and still overflows, terminate immediately as `context_overflow`**, never looping endlessly on the same request. True truncated turn count is recorded in `level_attempts.truncated_turns` and `data/logs/`.

---

## 7. 3-Way Parallel Live Testing, Display Modes, and 1/2/3 Ranking

### 7.1 Concurrent Scheduling Model

- `LLMClient` is a synchronous SDK client using `ThreadPoolExecutor(max_workers=slot_count)` concurrency: **each model has its own thread, `LLMClient`, `GameInstance`, and timer**, without blocking each other or sharing mutable state.
- Live display slots are fixed to at most **3 lanes** (`slot 0, 1, 2`).
- **`[Default Recommendation]`** If `--models` receives **1–3 models**, all start simultaneously; if **more than 3 models** are passed, in `tui`/`web` modes they queue at max concurrency 3 (when one model finishes all levels, the next model takes the free slot); in `none` headless mode `--concurrency N` allows raising concurrency explicitly.
- All 3 models execute levels in the same order (e.g., easy to hard) so viewers can compare performance on the same level in real time; however, fast models **do not wait** for slow models before advancing, keeping per-model duration and efficiency metrics accurate.
- **Graceful `Ctrl+C` Interruption & `--resume`**: On interrupt, immediately stop queuing new models, set shared `stop_event`, close all in-flight HTTP streams, mark active levels as `interrupted`, wait for completed level replays and SQLite writes to flush, and then print summary rankings. Provide lightweight `pgb run --resume <batch_id>`: queries SQLite to skip levels in that batch that completed without `api_error` / `interrupted`, re-running only missing or failed items (without introducing heavy workflow frameworks).

### 7.2 Four Composable Display Modes (`--display`)

- **`--display none` (Headless/Background)**: Starts neither Rich Live nor Web server, only persisting SQLite / JSONL / compact replays; supports `--quiet` to suppress progress output, ideal for `nohup` / `tmux` / batch runs.
- **`--display tui` (Terminal ASCII Foreground)**:
  - 1 model uses a full-width single-column layout (preserving existing clean sections).
  - 2–3 models use **2-column / 3-column side-by-side live ASCII panels**, each independently showing: model name, current game/level/tier, live colored ASCII board, latest action & feedback, steps/calls/timer/streaming tokens, and solved count.
  - **Narrow-Terminal Fallback**: When terminal width `< 120` cols (3-way) or `< 80` cols (2-way), automatically switches to compact vertically stacked cards or single primary view + summary bars for the other two lanes to avoid Rich layout tearing.
- **`--display web` (Browser URL Live 3D)**:
  - Starts a local HTTP + WebSocket server (default binds `127.0.0.1:0` for a free port, or `--port 8765`), prints a clickable URL in terminal (e.g., `http://127.0.0.1:8765/#/live`), with optional `--open` to launch the system browser.
  - Reuses `web/`'s **single `WebGLRenderer` 3-pane split component** (each lane's `OrbitControls` bound to its own overlay DOM `<div>` to isolate drag input; see §10.3), displaying up to 3 models' live Three.js 3D states and animations, HUD metrics, and live streaming output preview.
  - Server caches each slot's **latest complete snapshot + progress metadata** in memory so opening or refreshing the browser mid-run syncs immediately without replaying from scratch.
  - Prints results and exits after evaluation by default (or `--keep-web` keeps the page alive to inspect the final 1/2/3 podium until `Ctrl+C`).
- **`--display tui,web` (Simultaneous Display)**: `EventBus` fans out to both `TUI` and `WebServer`, refreshing terminal and browser in sync.

### 7.3 Final 1 / 2 / 3 Ranking & Leaderboard Eligibility Rules

When all evaluations finish (or on graceful `Ctrl+C` interrupt), both CLI/TUI and Web live page display clear **#1 / #2 / #3 rankings** (if >3 models, list all ranks and highlight top 3).

- **`[Default Recommendation]` Primary Sort Metric**: **Difficulty-Weighted Total Score**
  - `easy` pass = **1 pt**, `medium` pass = **2 pts**, `hard` pass = **3 pts**.
  - Max score per game = `9×1 + 9×2 + 9×3 = 54` pts; 16-game full `official` max score = **864 pts**.
- **`[Default Recommendation]` Tie-Breaker Order (Lower is Better, Measuring Efficiency)**:
  1. Fewer total tokens (`total_input_tokens + total_output_tokens`, where `total_input_tokens` includes cached `cache_read` + `cache_creation`) wins
  2. Shorter total wall-clock duration (`total_duration_ms`) wins
  3. Fewer total executed steps (`total_steps`) wins
  4. Exact ties remain tied.
- **Official Leaderboard Eligibility & Deduplication**:
  - **Model Identity Key**: **`[Default Recommendation]`** `(model, thinking)` is treated as an independent entity (`thinking=none` and `thinking=max` of the same model rank separately without overwriting each other).
  - **Strict Grouping & Completeness**: Main leaderboard groups by `(suite_version, rules_version)` and each game's `file_hash`; a single-game `run` must **cover all 27 puzzles of that game with zero `api_error` / `interrupted`** to be marked `is_complete = true` and eligible. The overall leaderboard allows **cross-`batch` aggregation** of a model's complete `run`s across games (since a full 432-puzzle run takes a long time); models missing some games appear only in the "Partial Coverage" view, never mixed into the full leaderboard.
  - **Default Deduplication**: **`[Default Recommendation]`** Take the **latest** `is_complete = true` run per `(model, thinking, game_id)` to avoid `pass@k` cherry-picking bias (the web UI lets users toggle to view all historical runs).
- **Fairness for Interrupted Batches**: When terminated early with `Ctrl+C`, live **#1 / #2 / #3 rankings are computed only over the intersection of levels completed by all models** (while clearly showing each model's total completed count), preventing a slower or early-stopped model from winning tie-breakers with lower cumulative tokens from fewer levels.
- **Co-Displayed Efficiency Auxiliary Metrics**: Total solved & solve rate (%), easy/medium/hard solved counts, avg tokens per solved level (with cache ratio), avg duration per solved level, truncation count, and avg material cost on solved `bridge_lab` levels (bonus metric).

---

## 8. Suite System & Level Generators

### 8.1 `official` and `custom` Suite Conventions

| Dimension | `official` Suite | `custom` Suite |
|---|---|---|
| Path | `suites/official/<game>.json` + `manifest.json` | `suites/custom/<game>.json` + `manifest.json` |
| Git Status | **Committed to Git, public and immutable** | **Ignored in `.gitignore`** (generated locally on demand) |
| Puzzle Count | Strictly **9 easy + 9 medium + 9 hard = 27 puzzles/game** (**432 total** across 16 games) | Default 9+9+9 = 27/game (customizable via `--per-tier K`) |
| Generation | Pre-generated, fully verified, frozen with SHA-256 | Standalone command `pgb generate`, **generates a fresh random suite each run** (reproducible with `--seed`) |
| Overwrite Protection | Forbidden by default; only maintainers passing `--freeze-official --force` can rebuild; uses phase version tags (`v0.1`/`v0.2`/`v0.3`/`v1.0`) | Writes to temp dir, verifies, then atomically replaces; preserves previous `custom` on failure; partial `--games` regeneration publishes updated `manifest.json` with per-game `file_hash` |
| Evaluation Flag | `--suite official` (default) | `--suite custom` (errors and prompts to run `pgb generate` if missing) |
| Leaderboard Scope | Eligible for official main leaderboard | Tagged `suite_type='custom'` + `suite_id`; **excluded from main leaderboard**, but retains full history and 3D replays |

### 8.2 Unified Suite JSON Envelope Format

Each `<game>.json` contains:
- Top-level: `game_id`, `schema_version`, `suite_type`, `suite_id` (`v1.0` for `official`, `custom-YYYYMMDD_HHMMSS-<rand8>` for `custom`), `generated_at`, `puzzles: [...]`.
- Each `puzzle`:
  - `id`: unified naming `<game>-<tier>-<01..09>` (e.g., `sokoban-easy-01`, for display)
  - `puzzle_hash`: SHA-256 of canonicalized `(game_id, payload, rules_version)` (for exact replay matching, preventing different `custom` batches reusing the same `id` from colliding)
  - `tier`: `easy` | `medium` | `hard`
  - `seed`: random seed used to generate the puzzle (reproducible)
  - `legacy_id`: optional, for tracing puzzles migrated from existing suites (e.g., `v2-s1-01`, `resilience`)
  - `difficulty_metrics`: game-specific quantitative difficulty metrics (e.g., optimal pushes, scramble depth, highest solver inference level)
  - `payload`: public initial board data (used by engine initialization)
  - `witness`: reference solution / ground truth / hidden state (used by `verify-suite` and hidden-info scoring/replay reveal; **never leaked to the LLM**)

### 8.3 Generator Performance & Concurrency

- All generators are driven by an independent `random.Random(seed)` and **check monotonic clock `deadline` and `max_attempts` directly inside search loops** (rather than relying solely on `ProcessPoolExecutor` `future.result(timeout)`, avoiding orphaned workers spinning after timeout).
- Generation writes to a temporary directory first and atomically replaces the target directory and `manifest.json` only after all checks pass; any failure or interruption preserves the previous `custom` suite intact.
- `pgb generate` defaults to parallel generation across games/tiers via `ProcessPoolExecutor`; targets **within 1–2 minutes** for all 16 games (432 puzzles), with actual wall-clock time benchmarked and recorded in Phase 4 under a fixed seed and documented hardware.
- Paired with `pgb verify-suite --suite official|custom`: independently verifies puzzle counts (`official` must be strictly 9+9+9), `manifest.json` SHA-256 integrity, schema validity, that `witness` solves within **real runner budgets**, and **unique solvability** for logic puzzles.

### 8.4 Migration Strategy for the 3 Existing Suites to 27 Puzzles

**Iron Rule**: Every puzzle migrated into `official` (including legacy puzzles) **must** pass `witness` replay verification against the unmodified spec and real runner budget, and satisfy `easy < medium < hard` monotonic tiering—**no unverified exemptions**.

- **`sokoban`**: Existing 12 puzzles are all `10×10`, 4 boxes, `pushes` 20–41 with cross-tier overlap and no witness. Use a solver to find witnesses for the old 12 puzzles, retaining only those that verify and fall into non-overlapping `pushes` ranges (re-tiered, tagged with `legacy_id`), and fill the rest up to 9+9+9 = 27 puzzles using the reverse-pull + BFS min-push generator (replacing out-of-range or unverified legacy puzzles).
- **`cube`**: **`[Default Recommendation]`** Old `cube/puzzles.json` only stores `state` strings without solve sequences (`2/easy` includes 2-move puzzles; `3/hard` `distance` is `null`). To avoid writing a general 3×3 Kociemba solver in Phase 1, **all 27 `official` puzzles are generated directly by the scramble generator** (inverse sequence is the exact `witness`): `easy` = 9 × 2×2 (depth 3–6), `medium` = 9 × shallow 3×3 (depth 4–7), `hard` = 9 × medium-deep 3×3 (depth 8–14). Under `official`, passing `--game-opt size:2|3` **filters the subset only** (9 or 18 puzzles, without dynamic regeneration); use `--suite custom` for a full 27-puzzle single-size suite.
- **`bridge_lab`**: Existing 6 hand-written levels (`resilience`, `long-span`, `twin-leaf`, `cargo-lift`, `convoy`, `three-docks`) are migrated into `official` only after **supplying a `witness` that passes unmodified `analyze_bridge()`** (note `test_engine.py:84` altered `resilience` conditions, so it cannot serve directly as `witness`); if any extreme legacy level lacks a passing design within Phase 1, keep it as a test fixture and fill 9+9+9 = 27 puzzles via the parameterized generator (constructing reference trusses verified with `analyze_bridge()`).

---

## 9. Overview of 16 Game Specifications (Pure-Python Engine + Dedicated 3D)

> Shared Convention: All grid games use top-left `(0, 0)` with 0-indexed `(row, col)` coordinates, explicitly stated with row/col bounds and examples in `system_prompt()`. All games supporting independent multi-step entries allow batched `tool-use` submissions (e.g., filling multiple cells or chaining moves in one call) to reduce wasted API round-trips and accurately measure efficiency.

### 9.1 Summary Table (4 Phases, 16 Games Total)

| Phase | ID | Name | Core Dimension | Hidden Info | Unique Solution Required | Dedicated 3D Visual Theme |
|---|---|---|---|---|---|---|
| **P1 Existing** | `sokoban` | Sokoban | Spatial planning, deadlock avoidance | No | No (verify solvable & min pushes) | Warehouse stone-brick floor, wooden crates, glowing target pads, sliding crate-push animation |
| **P1 Existing** | `cube` | Rubik's Cube | 3D group theory, spatial transforms | No | No (group restoration) | Chamfered 2×2 / 3×3 cube, per-layer quaternion rotation animation |
| **P1 Existing** | `bridge_lab` | Bridge Lab | Continuous structural mechanics, constrained optimization | No | No (verify witness passes) | Canyon water, 3D truss members (colored green→yellow→red by stress ratio), bascule leaf hinges & vehicle crossing animation |
| **P2 Classic** | `sudoku` | Sudoku | Constraint propagation, exact cover | No | **Yes** | Embossed marble 9×9 board, 3×3 metallic box frames, height/material distinction for fixed vs. player digits |
| **P2 Classic** | `minesweeper` | Minesweeper | Probability/set logic, safe deduction | **Yes** | **Yes (no-guess opening)** | 3D turf/slate tiles, ripple sink on reveal, red flags, mine reveal & blast glow |
| **P2 Classic** | `freecell` | FreeCell | Deterministic long-horizon planning, resource scheduling | No | No (verify solvable deal) | Green felt table, 4 free cells + 4 foundations + 8 cascades of 3D cards, arc flight animation |
| **P2 Classic** | `klotski` | Klotski | Sliding-block search, bottleneck scheduling | No | No (verify BFS shortest path) | Rosewood frame, carved wooden blocks (highlighted 2×2 Cao Cao main block), bottom exit slot, smooth sliding animation |
| **P2 Classic** | `tangram` | Tangram | 2D discrete geometry, rotational packing | No | No (verify exact full cover) | Colored acrylic/wood 7-piece polygons, translucent target silhouette recess, translate/45° rotate/flip placement animation |
| **P3 SGT-P0** | `blackbox` | Black Box | Active experimentation, inverse causal reasoning | **Yes** | Observation-equivalence check | Dark translucent glass black box, perimeter emitter ports, glowing laser beams (reflect/deflect/absorb), end-game atom reveal |
| **P3 SGT-P0** | `bridges` | Bridges (Hashi) | Graph theory, global connectivity | No | **Yes** | Cylindrical ocean islands (top-face numbers), single/double wood/steel bridge build animation, connected component highlight |
| **P3 SGT-P0** | `loopy` | Loopy (Slitherlink) | Topological reasoning, single closed loop | No | **Yes** | Numbered pillar grid, glowing neon edges (ON/OFF/cross-mark), pulse glow upon loop completion |
| **P3 SGT-P0** | `dominosa` | Dominosa | Discrete geometry, exact cover | No | **Yes** | Numbered base grid, ivory 3D dominoes snapping into place, conflict/duplicate pair warning glow |
| **P3 SGT-P0** | `guess` | Guess (Mastermind) | Information gain strategy, hypothesis elimination | **Yes** | Unique target code | Classic 3D code rack, glossy colored pegs inserted row by row, black/white feedback pin pop-out animation |
| **P4 SGT-P1** | `pattern` | Pattern (Nonogram) | Row/col constraint intersection, pattern reconstruction | No | **Yes** | 3D voxel canvas, row/col clue steles, filled cells rising into colored/monochrome relief model |
| **P4 SGT-P1** | `flip` | Flip (Lights Out) | GF(2) algebraic reasoning, rule generalization | No | No (matrix solvable) | Floating dual-sided beveled tiles, clicking triggers 180° flip of self + neighborhood with ripple glow |
| **P4 SGT-P1** | `pegs` | Pegs (Peg Solitaire) | Irreversible planning, parity invariants | No | No (verify solvable) | Solid wood recessed board, glossy marbles hopping in parabolic arcs and collecting captured marbles in side tray |

### 9.2 Key Game Technical Details & Three-Tier Parameters

- **`sokoban`**: `move(moves: "UUDL...")`, `restart()`. Generator uses random room carving + target placement + reverse box pulling (guaranteeing player reachability) + BFS min-push filtering: `easy` (7×7–8×8, 2–3 boxes, 8–20 pushes), `medium` (8×8–10×10, 3–4 boxes, 20–35 pushes), `hard` (9×9–11×11, 4–5 boxes, 35–60 pushes).
- **`cube`**: `apply_moves(moves: "R U R' U'")`. Generator produces random scramble sequences without redundant inverse/same-face consecutive moves, using BFS (for 2×2 and shallow 3×3) when needed to confirm shortest distance does not collapse.
- **`bridge_lab`**: `submit(design: ...)` (up to 2 chances). Retains the existing 1822-line quasi-static linear-elastic engine and bascule/hydraulic/multi-load-case analysis; three tiers scale by span and mechanism complexity (`easy` single span / missing bars, `medium` movable single/double leaf or lift deck, `hard` convoy / three-berth composite load cases).
- **`sudoku`**: `set_cells(moves: [{r, c, v}, ...])`, `clear_cells(...)`. Shared `games/_solvers/exact_cover.py` (DLX / bitmask MRV) generates solved grids and digs clues while verifying **strictly unique solution**, tiered by techniques required by a human logic solver: `easy` (Naked/Hidden Singles only), `medium` (includes Pointing/Pairs/Triples), `hard` (includes X-Wing/XY-Wing or controlled backtracking depth).
- **`minesweeper`**: `reveal(cells: [[r,c], ...])`, `flag(cells: [[r,c], ...])`, `unflag(...)`. First cell is pre-revealed safely (guaranteeing a 0-mine connected region expansion); generator uses a set-difference logic solver to verify **zero pure guessing required throughout**: `easy` (8×8, 10 mines), `medium` (12×12, 24 mines), `hard` (16×16, 45 mines). Hitting a mine ends the level (`deadlock`/`failed_final_attempt`, uniformly recording `hit_mine` details).
- **`freecell`**: `move(src, dst, count?)` (supports batched `moves: [...]`; columns/free cells/foundations use clear short codes `C0..C7`, `F0..F3`, `H0..H3`; auto-safe foundation moves can be explicitly disabled or documented—**`[Default Recommendation]`** disable implicit auto-move and provide `auto_move_foundations` tool or manual moves to avoid confusing the model with state jumps). Three tiers scale by **deck size or heuristic solve depth**: `easy` (6 cards/suit = 24-card mini deck, 4 free cells), `medium` (9 cards/suit = 36 cards, 4 free cells), `hard` (standard 52 cards, 4 free cells), all verified with a heuristic solver for a reference solution.
- **`klotski`**: `move(moves: [{piece, dir, steps?}, ...])`. Generator starts from classic 4×5 board variants and random valid block layouts, using deduplicated BFS to compute exact shortest steps: `easy` (12–25 steps), `medium` (30–55 steps), `hard` (65–120 steps, including classic Huarong Pass-style structures).
- **`tangram`**: **`[Default Recommendation]` Exact algebraic coordinates eliminate floating-point errors**—all vertex coordinates lie on the `Q(√2)` half-integer lattice (`a/2 + (b/2)*√2`, tool inputs use compact canonical strings such as `"2+s2"`, `"1.5"`; see `games/_solvers/exact_sqrt2.py`), `angle` is a multiple of `45` (`0..315`), and only the parallelogram allows `flipped: bool`. Tools: `place(pieces: [{id, x, y, angle, flipped?}])`, `remove(ids)`, `submit()`. **Draft & submit semantics**: **`[Default Recommendation]`** `place()`/`remove()` allow temporary overlaps or out-of-bounds as a scratchpad; `submit()` runs exact overlap-free full-coverage verification, allowing up to **3 submissions** (wrong submissions return overlap/uncovered diagnostics; 3rd failure records `failed_final_attempt`). Three tiers fixed: `easy` is a **4–5 piece subset**, `medium` is a full 7-piece concave polygon silhouette, `hard` is a full 7-piece compact/near-convex silhouette.
- **`blackbox`**: `fire(port)` (supports batched `ports: [...]`, returning `HIT` / `REFLECT` / `EXIT:<port>`), `toggle_guess(r, c)`, `submit(atoms: [[r,c], ...])`. **`submit()` is single-attempt terminal** (matching Simon Tatham's original: wrong guess immediately ends the level as `failed_final_attempt`, preventing degeneration into Mastermind guessing). Win condition: submitted atom set produces identical laser behavior across all boundary ports as the true hidden atoms → `solved`. Tiers: `easy` (5×5, 3 atoms), `medium` (7×7, 4–5 atoms), `hard` (8×8, 5–6 atoms, capped ray budget).
- **`bridges`**: `set_bridge(r1, c1, r2, c2, count: 0|1|2)` (supports batching). Generator builds a random non-crossing spanning tree + double bridges, then verifies **unique solution and global single connectivity** using logic propagation + backtracking: `easy` (7×7, 8–12 islands), `medium` (9×9, 14–20 islands), `hard` (11×11, 22–30 islands).
- **`loopy`**: Uses a **rectangular square grid** for pure-text clarity; edge IDs `h(r,c)` (horizontal) and `v(r,c)` (vertical), tool `set_edges(edges: [{type: "h"|"v", r, c, state: "on"|"off"|"clear"}])`. Generator creates a random simple closed loop (e.g., boundary of a randomly grown simply-connected region), then prunes numeric clues and verifies a **unique single-loop solution** via constraint propagation + backtracking: `easy` (5×5 cells), `medium` (7×7 cells), `hard` (8×8–9×9 cells).
- **`dominosa`**: `place_domino(r1, c1, r2, c2)`, `remove_domino(...)` (supports batching). Generator randomly tiles an `(N+1)×(N+2)` board with a complete domino set `0..N`, then verifies **strictly unique solution** via MRV + unique-pairing propagation: `easy` (`N=3`, 4×5 grid, 10 dominoes), `medium` (`N=4`, 5×6 grid, 15 dominoes), `hard` (`N=6`, 7×8 grid, 28 dominoes).
- **`guess`**: `guess(code: [c1, c2, ...])`, returning `(exact_black, color_only_white)`. Tiers: `easy` (4 pegs, 6 colors, duplicates allowed/forbidden stated explicitly, max 10 guesses), `medium` (5 pegs, 7 colors, duplicates allowed, max 10 guesses), `hard` (6 pegs, 8 colors, duplicates allowed, max 10 guesses).
- **`pattern`**: `set_cells(cells: [{r, c, state: "fill"|"empty"|"clear"}])`. Generator constructs well-connected / visually recognizable binary target patterns (symmetric/geometric/procedural pixel art for better 3D relief), verifying **strictly unique solution** via row/col DP line solver + backtracking: `easy` (5×5–7×7, pure line solving), `medium` (10×10, pure line solving), `hard` (12×12–15×15, deep line solving / light branching).
- **`flip`**: `press(cells: [[r, c], ...])`. Three tiers test both standard cross neighborhood and **random/non-standard flip templates (rule generalization)**: `easy` (4×4 standard cross), `medium` (5×5 standard cross or 4×4 custom neighborhood matrix), `hard` (5×5–6×6 per-cell/global non-standard flip rules, explicitly shown in prompt). Because GF(2) Gaussian elimination does not directly yield minimum presses on singular matrices, the generator prefers **full-rank (invertible) flip matrices**, or bounds nullspace dimension `<= 12` to enumerate all cosets for exact minimum presses.
- **`pegs`**: `jump(moves: [{r, c, dir: "U"|"D"|"L"|"R"}, ...])`. Generator starts from a target remaining peg (1 center/designated peg) and executes `K` valid reverse jumps to guarantee 100% solvability: `easy` (5×5 cross/small board, 8–10 reverse jumps), `medium` (7×7 board, 14–18 reverse jumps), `hard` (classic 7×7 English 32-peg / European endgames, 22–31 reverse jumps).

---

## 10. Local Database, Replay Storage, and Static Leaderboard Website

### 10.1 SQLite Historical Database (`data/benchmark.db`, WAL Mode)

Uses Python stdlib `sqlite3` with a single-writer thread/queue to prevent write-lock contention across 3 concurrent workers. 4 core tables:

1. **`batches`**: `batch_id (PK)`, `started_at`, `finished_at`, `status` (`running|complete|interrupted`), `suite_type`, `suite_id`, `games_json`, `models_json`, `ranking_json`, `cli_args_json`.
2. **`runs`**: `run_id (PK)`, `batch_id (FK)`, `game_id`, `model`, `llm_type`, `thinking`, `suite_type` (`official|custom`), `suite_id`, `suite_version`, `rules_version`, `game_file_hash`, `suite_manifest_hash`, `is_complete (bool)` (all 27 puzzles covered with zero `api_error`/`interrupted`), `started_at`, `finished_at`, `status`, `passed_count`, `total_count`, `weighted_score`, `max_weighted_score`, `total_input_tokens` (incl. cache), `cache_read_tokens`, `cache_creation_tokens`, `total_output_tokens`, `total_duration_ms`, `total_steps`, `truncated_levels`.
3. **`level_attempts`**: `attempt_id (PK)`, `run_id (FK)`, `game_id`, `level_id`, `puzzle_hash`, `tier`, `passed (bool)`, `score`, `terminal`, `steps`, `tool_calls`, `chances_used`, `input_tokens` (incl. cache), `cache_read_tokens`, `cache_creation_tokens`, `output_tokens`, `duration_ms`, `truncated_turns`, `replay_relpath`, `raw_log_relpath`, `extra_metrics_json`, `started_at`, `finished_at`.
4. **`schema_meta`**: `version`, `created_at`, enabling painless incremental migrations later.

**Level Completion Persistence Boundary**: WAL does not guarantee atomic sync between SQLite rows and external replay files. Therefore, all trajectories are named with immutable `attempt_id` (preventing collisions on retries/resumes); at the end of each level, **first write the compact replay JSON to a temp file and atomically `os.replace` to disk, then commit the terminal `level_attempts` row to SQLite**; before batch teardown or `Ctrl+C` exit, wait for the single-writer queue to flush and confirm all pending writes.

- `pgb db import-legacy` is an optional Phase 4 helper tool and does not block Phase 1 delivery.

### 10.2 Dual-Track Trajectory Storage (Solving the 512K Size Issue)

| File Type | Path | Contents | Exported to Static Site? |
|---|---|---|---|
| Raw Audit Log | `data/logs/<attempt_id>.jsonl` | Full request `messages`, native reasoning blocks, raw `tools`, full responses, and truncation records | **No** (avoids tens of MB/level bloating the website) |
| Compact 3D Replay | `data/replays/<attempt_id>.json` | Initial `snapshot`, `puzzle_hash`, hidden `secret_truth`, per-turn `turns[]` (`turn_idx`, `t_start_ms`, `t_end_ms`, `action_label`, `tool_calls`, `result_summary`, `assistant_text_excerpt`, `reasoning_excerpt` (truncated to 2000 chars each by default), `input_tokens`, `output_tokens`, `truncated_before_turn`, sub-frames `frames[]`) and terminal summary | **Yes** (lazy-loaded per level, typically 5–80 KB/level) |

### 10.3 Static Leaderboard Website (`data/site/`)

Running `pgb leaderboard build --out data/site` outputs a pure static directory (hostable without any backend database):

```text
data/site/
├── index.html
├── assets/                   # Vite-built JS / CSS (incl. Three.js)
└── data/
    ├── index.json            # Summary leaderboard, game metadata, all batches & run index (lightweight instant load)
    └── replays/
        └── <attempt_id>.json # All historical replays fetched on demand
```

> **`[Default Recommendation]` Local Preview Note**: Modern browsers block `file://` from `fetch()`ing local JSON files. Provide zero-dependency `pgb leaderboard serve` (wrapping Python `http.server`) for one-command local preview; for deployment, drop `data/site/` onto any static HTTP server.

**Core Website Pages & Features**:

1. **Leaderboard Page**:
   - Displays the main ranking for **`official` complete tests (`is_complete = true`)** grouped by `(suite_version, rules_version)`, with model identity `(model, thinking)` and default deduplication taking the **latest** complete run per model per game; supports switching to `custom` suites, "Show All Historical Runs", "Include Partial/Incomplete Runs", and `thinking` mode filtering.
   - **Efficiency Visualization**: Score vs. Total Tokens and Score vs. Total Duration 2D scatter / Pareto frontier plots, plus a `Model × 16 Games` solve-rate heatmap matrix.
2. **Game / Run Detail Page**:
   - Displays a per-puzzle result grid across all 27 puzzles (`easy / medium / hard` × 9) of a game, terminal reason breakdown (timeout / out-of-steps / deadlock / out-of-calls / overflow), and truncation badges; **every historical result can be clicked to launch single or parallel 3D replay**.
3. **3-Way Parallel 3D Replay Page (Static Site Only)**:
   - **Exact Matching by `puzzle_hash`**: After selecting `suite` → `game` → puzzle, **list only historical runs sharing the exact `puzzle_hash`** for selecting **1–3 runs** (`level_id` + `suite_id` are shown for human readability, completely preventing mismatched random `custom` puzzles from replaying side-by-side). Supports comparing different LLMs or different versions/`thinking` modes of the same LLM.
   - **Single WebGL Context 3-Pane Split & Input Isolation**: Reuses `engine3d/`'s single `WebGLRenderer` + `setViewport` / `setScissor` to render 3 independent `THREE.Scene`s. Because `setScissor` clips drawing only and not mouse events, **each viewport's `OrbitControls` must bind to its own overlay DOM `<div>`**, whose `getBoundingClientRect()` drives both `viewport`/`scissor` and camera aspect ratio; also provides a "Sync Camera Rotation" toggle.
   - **Dual Synchronized Playback Axes (Unified Time Semantics)**:
     - **Step Sync**: Aligns strictly on **API turn index** (`turn 0, 1, 2...`), smoothly playing multi-step batched sub-actions within that turn's interval.
     - **Time Sync**: Each run's `elapsed_ms` is zeroed at its own `level_started`, offering `1x / 2x / 5x / 10x / 30x` speeds. When **"Compress Long Thinking Waits"** is enabled, a **single shared piecewise-compressed time mapping** is applied across all 3 lanes (compressing only intervals where all active models are **simultaneously** waiting on LLM responses), never altering visual finish order.
   - **Per-Lane HUD**: Model badge, `#1/#2/#3` level finish rank (**always read from raw uncompressed `duration_ms` and win/loss status**), steps/calls, live cumulative duration & tokens, current action & engine feedback, expandable response/reasoning excerpt drawer, and "Reveal Ground Truth" toggle for hidden-info games.

---

## 11. CLI Interface Design

Invoked uniformly via `pgb` (equivalent to `python -m puregamebench`) after installation:

```bash
# List 16 games with phases, status, and default budgets
pgb list-games

# Run evaluation (supports 1-3 models simultaneously; defaults to official suite)
pgb run --games sokoban,cube \
        --models claude-opus-5-5 gpt-6.2-sol deepseek-reasoner \
        --suite official \
        --tier all \
        --display tui,web --port 8765

# Background headless run on full official suite (with optional --data-dir and --export-json)
pgb run --games all --models all --suite official --display none --quiet

# Resume an interrupted batch or one with api_errors
pgb run --resume <batch_id> --display tui

# Standalone level generator: creates a fresh random custom suite each run
pgb generate                          # Defaults to all 16 games, 9 per tier (432 puzzles)
pgb generate --games loopy,bridges --per-tier 9 --seed 42

# Verify suite integrity, solvability, and unique solutions
pgb verify-suite --suite official
pgb verify-suite --suite custom

# Leaderboard query, static site build, and local preview
pgb leaderboard show --suite official
pgb leaderboard build --out data/site
pgb leaderboard serve --dir data/site --port 8080

# (Optional) Import legacy results/ JSON history
pgb db import-legacy --dir results/
```

**`[Default Recommendation]` Backward Compatibility**: Keep a thin `run.py` shim at the repo root that maps legacy flags (`--module`, `--module_mode`, `--no-tui`, `--thinking`, `--output`) to `pgb run` with a gentle migration notice.

---

## 12. Phased Delivery Roadmap & Acceptance Criteria

| Phase | Contents | New `official` Puzzles (Cumulative) | Phase Acceptance Criteria |
|---|---|---|---|
| **Phase 0: Repo Cleanup** | Clean historical `logs/`, `results/` tracking (preserving 6 uncommitted code edits); create `pyproject.toml`, `src/puregamebench/`, and `tests/` skeleton | 0 (0) | `pip install -e .` succeeds; existing unit tests pass; `git status` clean of tracked runtime artifacts |
| **Phase 1: Core Base + Dual-Mode 3D + Existing 3** | `protocol` / `EventBus` / `context(512K truncation)` / `runner` / 3-model concurrent `orchestrator` + 1/2/3 ranking + `--resume`; `none`/`tui`/`web`/`tui,web`; SQLite + atomic compact replay + static site export (incl. 3-way parallel replay); Vite+TS+Three.js single WebGL 3-pane base; migrate `sokoban`, `cube`, `bridge_lab` with 3-tier generators & dedicated 3D scenes (freeze `official v0.1`) | 81 (**81**) | 3 mock/real LLMs run all 4 `--display` modes and output 1/2/3 rankings; 512K truncation and 2+ turn streaming tool continuation pass under all 3 API protocols; static site supports `puzzle_hash`-matched 3-way dual-axis sync replay & independent drag; 81 `official v0.1` puzzles pass `verify-suite`; installed wheel passes `verify-suite` and site export outside repo |
| **Phase 2: 5 Classic Games** | `sudoku`, `minesweeper`, `freecell`, `klotski`, `tangram` (engine + shared solvers `_solvers/` + 3-tier generator + ASCII/Rich + dedicated 3D scene + unit tests; freeze `official v0.2`) | 135 (**216**) | All 5 games pass contract tests 100%; `sudoku` unique solution, `minesweeper` no-guess, `tangram` exact algebra zero float error; 216 puzzles pass `verify-suite` |
| **Phase 3: SGT P0 (5 Games)** | `blackbox`, `bridges`, `loopy`, `dominosa`, `guess` (freeze `official v0.3`) | 135 (**351**) | `bridges`/`loopy`/`dominosa` strictly unique solution; `blackbox` single-submit/observation-equivalence check & laser 3D animation correct; 351 puzzles pass `verify-suite` |
| **Phase 4: SGT P1 (3 Games) + Open-Source Wrap-Up** | `pattern`, `flip`, `pegs`; calibrate `LevelLimits` and freeze `official v1.0` SHA-256 `manifest.json`; complete bilingual README, game protocol docs, and contributing guide | 81 (**432**) | All 432 puzzles pass `verify-suite`; measure and record `pgb generate` full-suite runtime under documented hardware & fixed seed; static site export and all 16 3D scenes pass smoke tests |

---

## 13. Verification & Quality Assurance Strategy

1. **Unified Game Plugin Contract Tests (Parameterized Across All 16 Games)**:
   - `reset` idempotency and determinism; valid actions advance state, invalid actions leave state intact with clear feedback.
   - `witness` replay triggers `terminal == "solved"` 100% of the time; failure/deadlock paths trigger terminal states properly.
   - Hidden-info games (`minesweeper`, `blackbox`, `guess`) **never leak** hidden truth in `initial_message()`, `feedback`, `render_ascii()`, or `snapshot(reveal_secret=False)`.
   - `snapshot()` passes standard JSON schema validation and serializes losslessly with `json.dumps`.
2. **Generator & Suite Verification**:
   - Each game's 3-tier generator produces valid, solvable (and strictly unique where required) puzzles across multiple seeds, with `difficulty_metrics` satisfying `easy < medium < hard` monotonic tiering.
   - `official` suite verifies SHA-256 tamper resistance and exact count `16 × 27 = 432`.
3. **Core System Tests**:
   - **512K Truncation & 3-Protocol Continuation**: verify native `thinking`/`reasoning` blocks pass through verbatim across 2+ streaming tool-call turns, Anthropic `BadRequestError` context overflow does not strip `thinking`, cached tokens are counted, `assistant` + `user(tool_result)` are pruned in pairs, only a single truncation summary is kept, and fixed header + 1 turn overflow exits as `context_overflow`.
   - **3-Way Concurrency, Budgets & Interruption**: use mock LLMs to verify `StepBudget` prevents single-batch overruns, last-step win priority, monotonic clock streaming timeout cancellation, `Ctrl+C` stops queuing and ranks on common completed intersection, atomic replay precedes SQLite commit, and slow display queues never block evaluation.
   - **Packaging & Static Site / 3D Smoke**: frontend TypeScript typecheck + `vite build` succeed; run `pgb verify-suite --suite official` and `pgb leaderboard build` from outside the repo using the installed wheel; verify `index.json` and lazy `replays/<attempt_id>.json` contain no raw `messages`; verify in browser that 3-pane independent drag, camera sync toggle, window resize, and shared compressed timeline never invert finish order.

---

## 14. Matters Explicitly Left to the Builder

The following internal details are left to implementation discretion without backtracking, provided they uphold the contracts above:

- Initial 3-tier `LevelLimits` values for the 16 games (including `blackbox` `hard` max ray budget), calibrated via trial runs before freezing `official v1.0`.
- Internal algorithms and pruning details for pure-Python solvers (e.g., DLX vs. bitmask MRV for `sudoku`, local pattern rules for `loopy`).
- Local WebSocket server library choice (e.g., `websockets`, `aiohttp`, or `fastapi` + `uvicorn`, provided it is lightweight with no hard C compilation dependencies).
- UI component organization inside `web/` (pure TypeScript modules or lightweight Preact/React) and CSS styling system.
- Specific material colors, HDR/3-point lighting parameters, default camera pitch/yaw, and easing curves for each 3D scene.
- SQLite `schema_meta` migration script organization and index naming.
- Exponential backoff retry parameters for transient LLM network errors (429/5xx).
- Whether `frames[]` in compact replays uses full small snapshots or keyframes + incremental diffs (as long as per-level size stays lightweight and supports arbitrary progress-bar seeking).

---

## 15. Summary of Agent Default Recommendations (For Review)

| ID | Topic | Default Recommendation | Rationale |
|---|---|---|---|
| D1 | LLM prompt language | Uniformly **English** | Resolves existing Chinese/English mix and enables fair global comparison |
| D2 | Action interaction protocol | Uniformly `tool-use` structured JSON | Continues existing 3-game pattern and avoids brittle regex parsing |
| D3 | 512K limit definition | `512_000` decimal tokens with 5% trigger margin | Aligns with mainstream LLM context window specs plus estimation buffer |
| D4 | 1/2/3 ranking formula | Difficulty-weighted score (`easy=1, medium=2, hard=3`), tie-break Tokens → Duration → Steps (lower is better) | Balances pure reasoning (higher weight on hard puzzles) with efficiency |
| D5 | >3 models execution | `tui`/`web` cap live display at 3 concurrent lanes and queue the rest; `none` allows `--concurrency` | Matches 3-pane display cap without restricting headless batch runs |
| D6 | `cube` 27-puzzle tiering | `easy`=2×2 (depth 3–6), `medium`=shallow 3×3 (depth 4–7), `hard`=med-deep 3×3 (depth 8–14) | Forms a clear 3-tier ladder within one game while covering 2×2 and 3×3 |
| D7 | `freecell` auto-foundation | Disable implicit auto-move; provide explicit action | Prevents silent state jumps from confusing model planning |
| D8 | `tangram` coordinates | Exact algebraic half-integers `Q(√2)` + `45°` multiple angles | Completely eliminates floating-point errors in text coords and polygon checks |
| D9 | Static site local preview | Provide `pgb leaderboard serve` lightweight HTTP server | Avoids browser CORS restrictions on `file://` `fetch()` |
| D10 | Legacy `run.py` compat | Keep thin shim forwarding to `pgb run` | Preserves existing CLI habits during transition |
| D11 | Leaderboard identity & dedup | `(model, thinking)` ranked separately; default to `latest` complete run, allow cross-batch assembly across 16 games | Avoids overwriting `thinking` modes or `pass@k` bias; fits 432-puzzle runs |
| D12 | Default per-level timeouts | `easy: 600s` / `medium: 900s` / `hard: 1800s` (calibrated before v1.0 freeze) | Prevents 600s from killing long-thinking reasoning models on `bridge_lab` etc. |
| D13 | `bridge_lab` English boundary | Keep `engine.py` unchanged; map diagnostics to English in `plugin.py` | Zero-risk to existing 1822-line physics engine and Chinese regression tests |
| D14 | `cube` legacy migration | Generate all 27 `official` puzzles from scramble sequences (inverse = `witness`) | Avoids building a general 3×3 solver for distance-less legacy state strings |
| D15 | `blackbox` submit semantics | Single-attempt terminal `submit()`, wrong guess fails immediately | Preserves active experimental reasoning instead of Mastermind guessing |
| D16 | `tangram` draft & easy tier | `place()` allows temporary overlap; `submit()` max 3 tries; `easy` fixed 4–5 piece subset | Reduces micro-placement errors and creates clear gradient to 7-piece tiers |
