# PureGameBenchmark (`pgb`)

[中文文档](README.zh.md)

A multi-turn interactive benchmark evaluating pure reasoning ability and token/step efficiency in Large Language Models (LLMs). Built on **plain-text state input + standard Tool Use action feedback**, the system includes **22 pure-Python game engines with zero external compilation dependencies**, an immutable `official v1.3` curated standard suite (22 games × 15 puzzles = 330 puzzles, 5 each for `easy/medium/hard`; `rules_version = 2.0` default/`all` evaluates **12 core games** = 180 puzzles with a max score of **450** = 360 base + 90 speed; 10 opt-in games—`atomix`, `baba_is_you`, `bridges`, `dominosa`, `flip`, `kakuro`, `marble_run`, `rush_hour`, `sudoku`, `yinyang`—can only be run when explicitly specified, bringing the total max score across all 22 games to **825.0**), local SQLite WAL persistence, a static leaderboard requiring no backend hosting, and a **3-way parallel 3D replay site**.

---

## Core Features

- **22 Pure-Python Game Engines**: Covers the original 3 games (structural mechanics / Rubik's Cube / Sokoban), 5 classic games (FreeCell / Klotski / Minesweeper / Sudoku / zero-floating-point `Q(sqrt(2))` Tangram), 8 SGT classic mathematical logic puzzles, 3 opt-in puzzles added in Phase 5 (Kakuro / Yin-Yang / 3D discrete voxel track), and 3 opt-in puzzles added in Phase 6 (Atomix / 8×8 Rush Hour / Baba Is You rule-manipulation). Except for `bridge_lab`, which uses `numpy` to accelerate finite element solving (with a pure standard-library fallback), all engines are implemented solely with the Python standard library, with zero custom C/WASM compilation overhead.
- **Strict Isolation Between Two Puzzle Suites**:
  - **`official v1.3` Public Suite**: Frozen at 22 games × 15 puzzles = **330 puzzles** (5 each for `easy/medium/hard`), protected by a SHA-256 manifest lock and exact `witness` verification (all 19 `v1.2` files remain byte-for-byte identical). Different suite versions, rule versions, and hash cohorts are strictly isolated in scoring. Under `v2.0`, default/`--games all` runs only the **12 core games (180 puzzles)**; the 10 opt-in games (`atomix`, `baba_is_you`, `bridges`, `dominosa`, `flip`, `kakuro`, `marble_run`, `rush_hour`, `sudoku`, `yinyang`) must be explicitly specified via `--games`.
  - **`custom` Randomized Private Suite**: Invokes `pgb generate` on demand to generate a fresh anti-memorization seed set (5 puzzles per tier by default, customizable via `--per-tier K`), with atomic replacement and monotonic difficulty verification.
- **LLM-Side Prompt Deanonymization (`game1`–`game22`)**: To prevent models from matching known solvers by name, all `system_prompt`, `initial_message`, `tools` descriptions, and runtime feedback sent to the LLM hide the real game name, classic aliases, `puzzle.id`, board variant names (`pegs`), and nested internal fields (`bridge_lab` recursively strips `version`/`generatorVersion`), uniformly identifying them with pre-generated **`game1`–`game22`** codes from `GAME_PROMPT_CODES` (`game1`–`game19` numbering remains fixed) while preserving rules, formulas, coordinate systems, and Tool Schemas in full. Internal `game_id`, CLI, DB, leaderboards, and 3D replays remain unchanged.
- **512K Full Multi-Turn Context & Reasoning Control**: Retains full conversation history by default to reuse Prefix Cache; enables **`thinking = max`** by default and **does not send back** historical `thinking` / `reasoning_content` in multi-turn requests (full chains of thought are written only to local `data/logs/` raw JSONL audit logs). When input approaches the 512K limit, earliest `(assistant, tool_result)` turns are atomically trimmed and merged into a single truncation notice with hysteresis down to below 75% of the threshold in one pass, avoiding per-turn repeated truncation that invalidates Prompt Cache.
- **Real-Time Multi-Model Comparison, Stream-Drop Retry & Resume**: Supports concurrent evaluation of multiple models (real-time display capped at 3 concurrent streams) with `none` / `tui` / `web` / `tui,web` display modes; built-in automatic retry for transient SSE stream drops/overload (discarded retry streams and backoff time do not count toward `v2.0` speed score); supports `--resume <BATCH_ID>` to resume from checkpoints and automatically restore the original batch's saved `--games` / `--levels` subset, outputting `#1/#2/#3` live rankings over the intersection of commonly completed levels when interrupted.
- **Pure Static 3-Way Parallel 3D Replay Site**: `pgb leaderboard build` exports local SQLite data into a self-contained static site (`data/site/`), strictly stripping raw full `logs/` conversation messages, and uses a single `WebGLRenderer` with split-screen rendering for up to 3 models replaying the same puzzle in 3D (matched by `puzzle_hash`), supporting **Step Sync** and globally idle-compressed **Time Sync**.

---

## Overview of 22 Built-in Games (12 Core + 10 Opt-In)

| Phase | Game ID | Prompt Code | Name | Core Capability Tested | Hidden State | Uniqueness / Verification Mechanism |
| :---: | :--- | :---: | :--- | :--- | :---: | :--- |
| 1 | `bridge_lab` | `game1` | Bridge Lab | Continuous-parameter structural mechanics design & fault diagnosis/repair | No | Pure-Python finite element analyzer `analyze_bridge()` |
| 1 | `cube` | `game2` | Rubik's Cube | 2×2 / 3×3 spatial group-theory rotation solving | No | 2×2 exact BFS / 3×3 inverse-sequence verification |
| 1 | `sokoban` | `game3` | Sokoban | Spatial state planning & deadlock avoidance | No | Reverse box-pulling + A* minimum-push + sound-level deadlock detection |
| 2 | `freecell` | `game4` | FreeCell | Deterministic long-horizon scheduling & supermoves | No | Heuristic state search verifying solvability |
| 2 | `klotski` | `game5` | Klotski | 5×4 sliding-block shortest-path search | No | Shape-canonicalized multi-source reverse BFS for optimal-step tiering |
| 2 | `minesweeper` | `game6` | Minesweeper | Probabilistic set deduction & no-guess clearing | **Yes** | Subset elimination + coupled-component pure-logic solvability check |
| 2 | `sudoku` (opt-in) | `game7` | Sudoku | Constraint propagation & human-logic difficulty grading | No | DLX exact-cover unique solution + human-technique grading |
| 2 | `tangram` | `game8` | Tangram | Exact `Q(sqrt(2))` discrete 2D geometric packing | No | Zero-float rational polygon overlap & union-area verification |
| 3 | `blackbox` | `game9` | Black Box | Active laser experiment design & causal inversion | **Yes** | Full-port laser physics fingerprinting & observational equivalence check |
| 3 | `bridges` (opt-in) | `game10` | Bridges | Global connected-graph constraint deduction (Hashiwokakero) | No | Bitmask crossing detection + constraint-propagation unique-solution check |
| 3 | `dominosa` (opt-in) | `game11` | Dominosa | Discrete local adjacency & exact cover | No | DLX exact-cover unique-solution check |
| 3 | `guess` | `game12` | Guess | Mastermind information gain & hypothesis elimination | **Yes** | Exact-count scoring + salted fingerprint anti-leakage |
| 3 | `loopy` | `game13` | Loopy | Slitherlink single-loop topological reasoning | No | Diagonal parity bounds + early-loop pruning unique-solution check |
| 4 | `flip` (opt-in) | `game14` | Flip | Lights Out `GF(2)` linear algebra solving | No | `GF(2)` RREF + null-space Gray-code minimum-press solution |
| 4 | `pattern` | `game15` | Pattern | Nonogram row/column tomographic deduction & branching | No | DP line propagation + MRV backtracking unique-solution check |
| 4 | `pegs` | `game16` | Pegs | Peg Solitaire combinatorial search & endgame avoidance | No | Bitmask reverse-jump DFS (guarantees target hole is solvable) |
| 5 | `kakuro` (opt-in) | `game17` | Kakuro | Cross-sum constraint propagation & backtracking | No | Sum-combination bitmask domain propagation + MRV backtracking unique-solution check |
| 5 | `yinyang` (opt-in) | `game18` | Yin-Yang | Dual-color simple connectivity & no-2×2 topological deduction | No | 2×2 / connectivity constraint propagation + backtracking unique-solution check |
| 5 | `marble_run` (opt-in) | `game19` | Marble Run | 3D discrete voxel track assembly & momentum planning | No | Deterministic strictly-decreasing `(z, momentum)` simulation verifying `witness` |
| 6 | `atomix` (opt-in) | `game20` | Atomix | Directional whole-slide piece assembly with fixed connectors | No | Exact canonical forward BFS shortest-slide verification |
| 6 | `rush_hour` (opt-in) | `game21` | Rush Hour | Fixed 8×8 axis-locked whole-slide escape planning | No | Full 8×8 closed-component + exact whole-slide BFS verification |
| 6 | `baba_is_you` (opt-in) | `game22` | Baba Is You | Compositional pushable word-rule manipulation | No | Exact canonical BFS + restricted-BFS non-triviality verification |

---

## Quick Start

### 1. Requirements & Installation

- **Python**: `>= 3.11`
- **Frontend Build (Optional)**: Node.js 18+ (when running directly from the repository and wanting the full Three.js 3D UI, build the frontend first; pre-built `web/dist` is already included in packaged wheels)

```bash
# Clone the repository and install (including optional live Web spectator & dev/test dependencies)
git clone https://github.com/PureGameBenchmark/PureGameBenchmark.git
cd PureGameBenchmark

# Install with uv or pip
uv venv .venv
uv pip install -e ".[web,dev]"

# Optional: build Three.js frontend static assets into web/dist/
cd web && npm install && npm run build && cd ..
```

### 2. Configure Model Keys

Copy the configuration template and fill in your model endpoints and API Keys (`${ENV_VAR}` environment variable references are supported; `config.yaml` is excluded in `.gitignore`):

```bash
cp config.yaml.example config.yaml
```

`llm_type` distinguishes API protocols (supporting official endpoints and compatible relays):

- `anthropic_message`: Anthropic Messages API (automatically normalizes trailing `/v1` on `llm_base_url`; default `thinking: max` injects `thinking: {type: "adaptive", display: "summarized"}` and `output_config: {effort: "max"}`, automatically stepping down and caching when an endpoint does not support `display` or `effort`; `thinking: none` injects `thinking: {type: "disabled"}`; all Claude models automatically inject top-level `cache_control: {type: "ephemeral"}` to enable multi-turn auto-caching, falling back on 400 and remembering legacy proxies that do not support `cache_control`; OpenRouter endpoints also attach per-level `session_id` sticky routing)
- `openai_completion`: OpenAI Chat Completions protocol (OpenAI / DeepSeek / Gemini / Kimi / GLM / MiniMax / compatible relays; `thinking: max` injects `reasoning_effort="max"`; direct Google Gemini endpoint `generativelanguage.googleapis.com` switches to `extra_body.google.thinking_config` + `include_thoughts: true` when thinking is enabled and maps `max` directly to `xhigh`, streaming thought summaries and token progress in real time while stripping `<thought>` tags to avoid multi-turn echo; other endpoints automatically step down and cache along `max → xhigh → high` or `minimal → low` when the target level is unsupported, while also handling streaming `tool_calls` missing `index`, array-typed error payloads, hidden thinking token accounting, multi-turn `extra_content` / `thought_signature` passthrough, and automatic stripping/fallback parsing when local endpoints without a parser embed `</think>` thinking blocks and Qwen XML / JSON `<tool_call>` inside `content`; OpenRouter endpoints automatically attach per-level `session_id` sticky routing, inject top-level `cache_control: {type: "ephemeral"}` for Claude models, attach per-level `prompt_cache_key` for OpenAI models on OpenRouter / direct OpenAI and MiniMax official endpoints (`api.minimax.cn` / `api.minimax.io` / `api.minimaxi.com`) to improve KV-cache routing affinity, and parse `cached_tokens` / `cache_write_tokens`)
- `openai_response`: OpenAI Responses API (`thinking: max` injects `reasoning: {effort: "max"}`; OpenRouter / direct OpenAI / MiniMax official endpoints likewise support per-level `session_id` / `prompt_cache_key`, automatic Claude `cache_control`, and `cached_tokens` / `cache_write_tokens` accounting)

> **Default Output Limits, Provider Routing & Model Aliases**: When `max_output_tokens` is not explicitly set in `config.yaml`, vendor limits are matched automatically by model family (Claude `128000` / Haiku `64000`, DeepSeek `393216`, Kimi / GLM-5 / GPT-6 `131072`, Gemini 2.5/3/4 `65536`, all others `32768`). Entries may configure an optional `llm_prov`, and the CLI supports inline `--models model@prov` to pin the source per model (allowing mixed `prov` within a single batch, e.g., `deepseek-flash@deepseek,claude-sonnet-5-5@sudo,gemini-4-hydrogen@google`; omitting `@prov` picks the first match in config order). `llm_model` supports trailing parenthetical aliases `real-model(alias)` (supported per entry for both single-model and comma-separated multi-model entries, e.g., `org/m1(a1),org/m2(a2),m3`; the CLI accepts either the real name or alias, and always sends the real model name to the API). Optional `llm_price` configures USD price per million tokens `<input>/<output>` (e.g., `0.15/0.60`, or comma-aligned for multi-model entries such as `4/20,8/20,2/10`), and `FINAL RANKING`, `--export-json`, and `pgb leaderboard show` automatically compute and sum total cost from input/output tokens. Comma-separated multi-model shared entries are skipped under `--models all` and must be specified explicitly via `--models <model>`.

### 3. Run Evaluations & View Leaderboards

```bash
# List all 22 built-in games (12 core + 10 opt-in) and default resource budgets
pgb list-games

# Verify official v1.3 suite integrity (22 games, 330 puzzles)
pgb verify-suite --suite official

# Default full evaluation (12 core games × 15 puzzles = 180 puzzles, official v1.3, live TUI, 3-way concurrency)
pgb run --models deepseek-flash

# Explicitly run Phase 5 / Phase 6 opt-in games
pgb run --games kakuro,yinyang,marble_run,atomix,rush_hour,baba_is_you --models deepseek-flash

# Run real-time multi-model comparison on one or more games (TUI + live Web spectator)
pgb run --games sokoban,pattern --models claude-opus-5-5,deepseek-reasoner --display tui,web --keep-web

# View terminal leaderboard
pgb leaderboard show --suite official

# Export static leaderboard & 3-way parallel 3D replay site, and start local preview server
pgb leaderboard build
pgb leaderboard serve --port 8080
```

---

## `pgb` CLI Quick Reference

| Command | Core Purpose & Common Options |
| :--- | :--- |
| `pgb list-games [--json]` | List all 22 registered games, phases, default-run status (`Default: yes/opt-in`, JSON field `default_run`), hidden-state flag, and E/M/H default budgets |
| `pgb run` | Run evaluation: `--games` (omit or `all` runs the 12 core games; `atomix`/`baba_is_you`/`bridges`/`dominosa`/`flip`/`kakuro`/`marble_run`/`rush_hour`/`sudoku`/`yinyang` require explicit specification) / `--models` (supports `real(alias)` aliases and inline `model@prov` per-model `llm_prov` pinning; omitting `@prov` picks the first match; `all` skips comma-separated multi-model entries) / `--suite {official,custom}` / `--tier {all,easy,medium,hard}` / `--levels` / `--game-opt KEY=VALUE` / `--display {none,tui,web,tui,web}` / `--concurrency` / `--thinking [none\|minimal\|low\|medium\|high\|xhigh\|max]` / `--no-thinking` / `--effort {minimal,low,medium,high,xhigh,max}` / `--eco` (requires explicit `--games`; backfills untested default core games with full score `37.5/37.5`, `0` tokens/`0ms`, `is_complete=1`, preserving any existing real complete runs) / `--resume BATCH_ID` (restores the original batch's game and level subset) / `--config` / `--data-dir` / `--custom-dir` / `--quiet` / `--export-json PATH` |
| `pgb generate` | Generate randomized puzzle suite: `--games all` / `--per-tier 5` / `--seed INT` / `--workers N` / `--timeout SEC` (writes to `custom` by default; add `--freeze-official --force` to rebuild `official`) |
| `pgb verify-suite` | Verify suite hashes, reference `witness` solutions, budget sufficiency, and difficulty monotonicity: `--suite {official,custom}` / `--games ...` |
| `pgb leaderboard show` | Display leaderboard in terminal: `--suite {official,custom}` / `--suite-version` / `--rules-version` / `--include-incomplete` / `--json` / `--config` (estimates cost from model unit prices and token usage; partial-coverage rows include resumable `--resume <BATCH_ID>` / JSON `resume_batch_id`) |
| `pgb leaderboard build` | Export static site to `data/site` (supports `--data-dir`, `--out`, `--web-dist`) |
| `pgb leaderboard serve` | Start built-in HTTP static site preview server (`--host 127.0.0.1 --port 8080`) |
| `pgb leaderboard rename OLD NEW` | Update existing run records and batch leaderboards by exact model name or unique glob pattern (`*`, `?`, `[]`) while preserving the original model's unit price (supports `--data-dir`, `--config`; exits if multiple models match or the target name already exists) |
| `pgb leaderboard backup OUTPUT.sql.gz` | Export the entire `benchmark.db` as a gzip-compressed SQL file; target file must not already exist (supports `--data-dir`) |
| `pgb db import-legacy` | Idempotently import legacy `results/*.json` into the SQLite database and mark `has_replay=0` (`--dir <path> [--data-dir <path>]`) |

After an evaluation finishes, you can back up the database before renaming models in historical records. An already-exported static leaderboard requires re-running `pgb leaderboard build` to reflect the new name.
Renaming preserves the unit price from the original model configuration. For records renamed in earlier versions, the leaderboard falls back to the most recently saved unit price in the batch when the price cannot be found in configuration.

```bash
.venv/bin/pgb leaderboard backup ./b1.sql.gz
.venv/bin/pgb leaderboard rename deepseek-ai/DeepSeek-V4.1-Flash deepseek-flash-v4.1-1027
```

The backup includes the database schema and all evaluation records. Replays and raw log files are stored separately in `data/replays/` and `data/logs/`. You can restore a backup into a new database with `gzip -dc ./b1.sql.gz | sqlite3 -bail ./restored.db`.

> **Legacy Script Compatibility**: A thin compatibility wrapper `run.py` is retained in the repository root, automatically mapping and forwarding `--module` / `--module_mode` / `--thinking` / `--no-tui` / `--output` to `pgb run` while printing a migration notice to stderr.

---

## Official CLI Evaluation Mode (`cli/run_cli.py`: Claude Code & Codex)

The `cli/` directory provides `PureGameBenchmarkCli` with zero additional third-party dependencies, wrapping all 19 built-in game engines and verifiers as a per-level isolated pure-Python Stdio MCP Server driven by the official **Claude Code** (`claude`) and **Codex** (`codex`) CLI native Agent Loops. Results, 3D replays, and audit logs are written into the same `data/benchmark.db`, `data/replays/`, and `data/logs/`, coexisting alongside native API evaluations in both terminal and static Web leaderboards via the **`Agent` dimension** (`PGB` / `Claude` / `Codex`).

```bash
# Zero-token environment & official CLI health check
.venv/bin/python cli/run_cli.py doctor

# Run Claude Code / Codex official CLI evaluation (strict global single-instance sequential execution per level, no concurrency)
# Configure thinking/effort level via --thinking / --effort (default: max), or per-target '@<effort>'
# Add --eco (with explicit --games) to backfill untested default core games as full-score runs without overwriting real runs
.venv/bin/python cli/run_cli.py run --targets claude:claude-opus-5-5 --thinking high --games sokoban --display tui
.venv/bin/python cli/run_cli.py run --targets codex:gpt-6.2-sol@max --games guess --levels guess-easy-01 --display none

# Resume from checkpoint after interruption or quota/auth/consecutive-error circuit break using the printed Session ID (--targets optional)
.venv/bin/python cli/run_cli.py run --resume <BATCH_ID>
```

- **Strict Isolation & Anti-Cheat**: Each level creates an isolated empty working directory `work/` and a `0o700` `private/` directory in the system temp directory, uses a minimal `benchmark.md` system prompt (Codex additionally forbids search and non-game tools explicitly), and disables unrelated built-in tools, Skills, Plugins, MCPs, and rules. Both native session logs and stdout undergo tool-whitelist auditing; any non-`game` tool invocation immediately voids the run (`FAILED_FINAL_ATTEMPT`, `score = 0.0`).
- **Single-Instance Sequential Execution, Limit Waiting & Circuit Breaking**: `--concurrency` and `--level-workers` are not provided; at most 1 official CLI subprocess runs at any time. By default, when `quota_exhausted` or `rate_limited` is detected (and the level has not reached a terminal game state), the runner automatically parses the reset time from structured CLI logs or error text (including `resetsAt` / `rate_limits.resets_at`, `resets 4:10am (TZ)`, `try again in ...`, etc.; `rate_limited` without an explicit time uses exponential backoff). During waiting, `Ctrl+C` can interrupt at any time, and **wait time is completely excluded from per-level/overall duration and speed score**; upon waking, the failed attempt is discarded and the current level is re-run in place (configurable via `--max-limit-wait-sec` default `21600`/6h, `--max-limit-retries` default `5`, and `--no-wait-on-limit`). On `auth_failed`, quota exhaustion without a reset time or exceeding the wait cap, or reaching `--max-consecutive-errors` (default `3`, `0` to disable), the runner immediately trips the circuit breaker for the current target and prints the exact `--resume` command.
- **Timing, Effort & Log Fusion**: Uses MCP `init` as `t = 0` and sidecar `terminal` state to cut off elapsed time and `replay.turns[]` (stripping post-terminal summary turns while retaining all tokens in totals and `data/logs/*.jsonl`). Supports `--thinking [none|minimal|low|medium|high|xhigh|max]`, `--effort <level>`, and per-target `<backend>:<model>@<effort>` (default `max`), and automatically maps unsupported levels per backend (e.g., Codex `max -> xhigh`, Claude `minimal -> low` / `none` omitted), while preserving the logical `thinking` tier on the leaderboard and recording the actually dispatched level in `extra_metrics.cli_applied_effort`.
- **Codex `0.178.0` Notes**: All built-in models in `codex 0.178.0` enforce `tool_mode = code_mode_only`; MCP game tools must be forwarded through the built-in `code_mode_host` (`exec` V8 sandbox) together with `-c mcp_servers.game.enabled_tools` / `approval_mode="approve"`. The parser performs Fail-Closed whitelist auditing on `exec` script text (allowing only static literal calls to `mcp__game__*` and `ALL_TOOLS` metadata queries, blocking any dynamic/non-game tool calls and V8 solver-script cheating such as `for`/`while`/`function`/custom arrow functions), while preserving the full raw `exec` payload in `data/logs/*.jsonl` for auditing.
- **Leaderboard Coexistence & Backward Compatibility**: The database does not rewrite `runs.model` or `runs.thinking`, distinguishing agents solely via `runs.llm_type` (`claude_code_cli` -> `Claude`, `codex_cli` -> `Codex`, all other API protocols and legacy records -> `PGB`). Leaderboards deduplicate and aggregate by `(model, thinking, agent, game_id)`, and both the Web leaderboard and 3D replay support `Agent` filtering and labeling.

---

## Scoring & Ranking Rules

- **Unified Time Limit (`rules_version = "2.0"`)**: The default per-level time limit across `easy / medium / hard` for all 22 games is unified at **`600s` (10 minutes)**. Puzzle plugin hashes remain at `puzzle rules_version = "1.0"`, while run records automatically write `rules_version = "2.0"` and `suite_version = "v1.3"`; cohorts remain isolated by `(rules_version, game_file_hash)`, while `v2.0` suite bumps that only add opt-in games (e.g. `v1.2` → `v1.3` with identical 12 core puzzle hashes) rank together on one unified core board.
- **Difficulty Weighting + Speed Bonus (80% Accuracy + 20% Speed)**:
  - Unsolved levels (including timeouts) score **`0`**; solved levels score `w + 0.25 × w × f(t)`, where base weights are `easy = 1`, `medium = 2`, `hard = 3`, and max speed bonus is `0.25 × w` (`easy 0.25`, `medium 0.50`, `hard 0.75`, with speed strictly accounting for **`20%`** at every tier).
  - Effective duration `t` excludes discarded `api_retry` stream-drop retries and backoff wait time; the speed factor `f(t)` uses a 6-step non-uniform schedule: `≤30s: 1.0`, `≤60s: 0.8`, `≤120s: 0.6`, `≤240s: 0.4`, `≤420s: 0.2`, `420–600s: 0.0`.
  - Per-level max score: `easy 1.25`, `medium 2.50`, `hard 3.75`; per-game (`5 + 5 + 5 = 15` puzzles) max score **`37.5`** (`30` base + `7.5` speed); `v1.3 / rules 2.0` default/`all` (12 core games, 180 puzzles) overall leaderboard max score is **`450`** (`360` base + `90` speed); the 10 opt-in games (`atomix`, `baba_is_you`, `bridges`, `dominosa`, `flip`, `kakuro`, `marble_run`, `rush_hour`, `sudoku`, `yinyang`) are excluded from the default overall leaderboard (run individually only via explicit `--games`; across all 22 games, base score totals `660` and `v2.0` max score totals `825.0`).
- **Tie-Breakers**:
  1. Higher **weighted total score** (`weighted_score`) ranks first;
  2. Fewer **total tokens consumed** (`total_input_tokens + total_output_tokens`, including cache reads) ranks first;
  3. Shorter **total duration** (`total_duration_ms`) ranks first;
  4. Fewer **total steps** (`total_steps`) ranks first.
- **Incomplete / Interrupted Runs**: The official overall leaderboard counts only completed runs (`is_complete = 1`) by default. If a batch is interrupted via `Ctrl+C` or exits on error, the CLI prints the current `Session ID` (`batch_id`) and resume command in the terminal, and `Orchestrator` automatically computes current rankings over the intersection of levels completed by all models; run `pgb run --resume <BATCH_ID>` later to resume from the checkpoint.

---

## Further Documentation

- [System Architecture & Developer Guide (`docs/architecture.md`)](docs/architecture.md): Overall architecture diagram, dependency isolation boundaries, 512K context trimming & dual-mode 3D replay internals, guide to adding new game plugins, and measured `v1.3` suite generation timings.
- [22 Game Rules & Tool Schema Reference (`docs/game-specs.md`)](docs/game-specs.md): Per-game coordinate systems, tool parameter schemas, terminal state checks, and locked `LevelLimits`.

---

## Acknowledgments & License

- Rules for the 8 logic puzzles added in Phase 3 and Phase 4 (`blackbox`, `bridges`, `loopy`, `dominosa`, `guess`, `pattern`, `flip`, `pegs`) are credited to **Simon Tatham's Portable Puzzle Collection** (MIT License, [https://www.chiark.greenend.org.uk/~sgtatham/puzzles/](https://www.chiark.greenend.org.uk/~sgtatham/puzzles/)). Rules for the 3 opt-in puzzles added in Phase 5 reference and credit `sen-ltd/kakuro` (MIT), `SKR-35/Kakuro-Generator` (Apache-2.0), `robx/pzprjs` (MIT), and `Nurgak/Endless-Marble-Run` (MIT). All engines, solvers, generators, and 3D scenes in this project are independent clean-room implementations in pure Python / TypeScript, with no upstream source code copied.
- This project is open-sourced under the [MIT License](LICENSE).
