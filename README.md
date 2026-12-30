# PureGameBenchmark

[中文文档](README.zh.md)

A dual-tree LLM reasoning benchmark built on **22 pure-Python game engines with zero external compilation dependencies**. Root dispatchers (`run.py` and `run_cli.py`) isolate both versions in separate subprocesses, defaulting to **v2** and routing `--ver 1` to frozen **v1** (see [ADR 0004](docs/adr/0004-v1-v2-full-directory-and-data-isolation.md) and [GLOSSARY-MAP.md](GLOSSARY-MAP.md)).

- **v2 — WitnessBench (`v2/`, default)**: Implicit-rule discovery across **66 ladder puzzles** (`official v2.0`: 22 games × 3 ordered difficulty tiers `L1(easy) → L2(medium) → L3(hard)`; 12 core = 36 levels, 10 opt-in = 30 levels, sidecar `v2/suites/official/v2_ref_steps.json`), stateless reflection loop (`RuleStore` up to 15 rules / +2 per call, `300` atomic steps/level, `60` reflections/episode, `16` steps/plan, `1800s` (30 min) per-level wall-clock cap, `<=65,536` output tokens/turn, `5` consecutive invalid replies abort), and **OAE `0–100` scoring** (`v2-oae-1.0`, `--seeds N`, no `--eco`).
- **v1 — Classic Multi-Turn Mode (`v1/`, `--ver 1`)**: Frozen explicit-rule Tool Use over `official v1.3` (22 games × 15 puzzles = 330 puzzles; `rules_version = "2.0"` default/`all` evaluates 12 core games = 180 puzzles, max score **450** = 360 base + 90 speed; 10 opt-in games bring all 22 games to **825.0**).

Dual-version storage isolation:

| Artifact | `v1/` (`--ver 1`) | `v2/` (root default) |
| :--- | :--- | :--- |
| SQLite DB | `data/v1/benchmark_v1.db` | `data/v2/benchmark_v2.db` |
| Raw audit logs & 3D replays | `data/v1/logs/`, `data/v1/replays/` | `data/v2/logs/`, `data/v2/replays/` |
| Static site | `data/v1/site/` | `data/v2/site/` |
| Combined GitHub Pages | `data/pages/` (lightweight root `index.html` hosting `v1/` in-place at `/`, `.nojekyll`, `v1/`, `v2/`) | Same combined bundle |

> Legacy flags (`--module`, `--module_mode`, `--module_help`) before `--` auto-route `run.py` to `v1` when `--ver` is omitted, and fail with exit code `2` when combined with `--ver 2`. Inner entrypoints (`v1/run.py`, `v2/run.py`) do not accept `--ver`.

---

## Core Features

- **22 Pure-Python Game Engines**: 3 original games (structural mechanics / Rubik's Cube / Sokoban), 5 classic games (FreeCell / Klotski / Minesweeper / Sudoku / zero-float `Q(sqrt(2))` Tangram), 8 SGT logic puzzles, 3 Phase 5 opt-in puzzles (Kakuro / Yin-Yang / 3D discrete voxel track), and 3 Phase 6 opt-in puzzles (Atomix / 8×8 Rush Hour / Baba Is You). Except for `bridge_lab` (optional `numpy` acceleration with stdlib fallback), all engines rely solely on the Python standard library.
- **Strict Suite & Version Isolation**:
  - `v1/suites/official/` (`v1.3`): 22 × 15 = **330 puzzles** (5 each for `easy/medium/hard`), locked with SHA-256 hashes and `witness` checks.
  - `v2/suites/official/` (`v2.0`): 22 × 3 = **66 ladder levels** (`L1: easy → L2: medium → L3: hard`) plus `v2_ref_steps.json`.
  - Default/`--games all` evaluates the **12 core games**; the 10 opt-in games (`atomix`, `baba_is_you`, `bridges`, `dominosa`, `flip`, `kakuro`, `marble_run`, `rush_hour`, `sudoku`, `yinyang`) require explicit `--games`.
- **LLM-Side Prompt Anonymization (`game1`–`game22`)**: All LLM-visible prompts, feedback, and schemas replace real game names and classic aliases with fixed `GAME_PROMPT_CODES` identifiers (`game1`–`game22`).
- **Context & Evaluation Reliability**: `v1` uses 512K turn-atomic hysteresis context management with multi-turn Tool Use, `thinking = max` default (no historical thinking echo), stream-drop retry exclusion from speed bonus, and `--eco`. `v2` uses stateless 2-message reflection calls with explicit `RuleStore` carry-over and per-level checkpoint resume.
- **Pure Static 3-Way Parallel 3D Replay Sites**: `leaderboard build` exports sanitized static bundles (stripping `logs/`, `cli_session_id`, `cli_error_message`, and host paths; failing if `web/dist` is missing). Empty or missing `benchmark_v2.db` exports a valid 22-game empty `index.json` without creating `.db` or WAL files.

---

## Overview of 22 Built-in Games (12 Core + 10 Opt-In)

| Phase | Game ID | Prompt Code | Name | Core Capability Tested | Hidden State | Verification Mechanism |
| :---: | :--- | :---: | :--- | :--- | :---: | :--- |
| 1 | `bridge_lab` | `game1` | Bridge Lab | Continuous-parameter structural design & repair | No | Pure-Python finite element analyzer `analyze_bridge()` |
| 1 | `cube` | `game2` | Rubik's Cube | 2×2 / 3×3 spatial group-theory rotation solving | No | 2×2 exact BFS / 3×3 inverse-sequence verification |
| 1 | `sokoban` | `game3` | Sokoban | Spatial state planning & deadlock avoidance | No | Reverse box-pulling + A* min-push + deadlock detection |
| 2 | `freecell` | `game4` | FreeCell | Deterministic long-horizon scheduling & supermoves | No | Heuristic state search verifying solvability |
| 2 | `klotski` | `game5` | Klotski | 5×4 sliding-block shortest-path search | No | Shape-canonicalized reverse BFS optimal-step metric |
| 2 | `minesweeper` | `game6` | Minesweeper | Probabilistic set deduction & no-guess clearing | **Yes** | Subset elimination + coupled-component logic check |
| 2 | `sudoku` (opt-in) | `game7` | Sudoku | Constraint propagation & human-logic grading | No | DLX exact-cover unique solution + technique grading |
| 2 | `tangram` | `game8` | Tangram | Exact `Q(sqrt(2))` discrete 2D geometric packing | No | Zero-float rational polygon overlap & union area |
| 3 | `blackbox` | `game9` | Black Box | Active laser experiment design & causal inversion | **Yes** | Full-port laser fingerprinting & equivalence check |
| 3 | `bridges` (opt-in) | `game10` | Bridges | Global connected-graph constraint deduction | No | Bitmask crossing + constraint-propagation uniqueness |
| 3 | `dominosa` (opt-in) | `game11` | Dominosa | Discrete local adjacency & exact cover | No | DLX exact-cover unique-solution check |
| 3 | `guess` | `game12` | Guess | Mastermind information gain & hypothesis elimination | **Yes** | Exact-count scoring + salted fingerprint anti-leakage |
| 3 | `loopy` | `game13` | Loopy | Slitherlink single-loop topological reasoning | No | Diagonal parity bounds + unique-solution check |
| 4 | `flip` (opt-in) | `game14` | Flip | Lights Out `GF(2)` linear algebra solving | No | `GF(2)` RREF + null-space minimum-press solution |
| 4 | `pattern` | `game15` | Pattern | Nonogram row/column tomographic deduction | No | DP line propagation + MRV backtracking uniqueness |
| 4 | `pegs` | `game16` | Pegs | Peg Solitaire combinatorial search | No | Bitmask reverse-jump DFS solvability check |
| 5 | `kakuro` (opt-in) | `game17` | Kakuro | Cross-sum constraint propagation & backtracking | No | Sum-combination bitmask propagation + MRV uniqueness |
| 5 | `yinyang` (opt-in) | `game18` | Yin-Yang | Dual-color connectivity & no-2×2 deduction | No | 2×2 / connectivity propagation + uniqueness check |
| 5 | `marble_run` (opt-in) | `game19` | Marble Run | 3D discrete voxel track assembly & momentum | No | Deterministic `(z, momentum)` simulation |
| 6 | `atomix` (opt-in) | `game20` | Atomix | Directional whole-slide piece assembly | No | Exact canonical forward BFS shortest-slide check |
| 6 | `rush_hour` (opt-in) | `game21` | Rush Hour | Fixed 8×8 axis-locked whole-slide escape | No | Full 8×8 closed-component + exact whole-slide BFS |
| 6 | `baba_is_you` (opt-in) | `game22` | Baba Is You | Compositional pushable word-rule manipulation | No | Exact canonical BFS + restricted-BFS non-triviality |

---

## Quick Start

### 1. Requirements & Setup

- **Python**: `>= 3.11` (install runtime dependencies from one environment; **do not** install both `v1/` and `v2/` editable packages into the same Python environment because both use the package name `puregamebench`). Run directly from the repository root via `python run.py` / `python run_cli.py`, which isolate `PYTHONPATH` automatically.
- **Node.js**: 18+ (required to build/test `v1/web` and `v2/web`; `node_modules` can be installed per directory or symlinked).

```bash
cp config.yaml.example config.yaml

# Build frontends (required before leaderboard build / build_pages.py)
(cd v1/web && npm install && npm run build)
(cd v2/web && npm install && npm run build)
```

Fill in model endpoints and API keys in `config.yaml` (`${ENV_VAR}` supported; ignored by Git). Protocols `anthropic_message`, `openai_completion`, and `openai_response` support `llm_prov` (`--models model@prov`), trailing aliases `real-model(alias)`, and `llm_price` (`<input>/<output>` USD per million tokens).

### 2. Run Evaluations & View Leaderboards

```bash
# List all 22 games (default v2; add --ver 1 for v1)
python run.py list-games
python run.py --ver 1 list-games

# Verify suites (v2: 66 levels + v2_ref_steps.json; v1: 330 puzzles)
python run.py verify-suite --suite official
python run.py --ver 1 verify-suite --suite official

# Default v2 evaluation (12 core x 3 hard levels = 36 levels, OAE 0-100)
python run.py run --models deepseek-flash --seeds 1

# Frozen v1 evaluation (12 core x 15 puzzles = 180 puzzles, Tool Use + speed bonus)
python run.py --ver 1 run --models deepseek-flash

# Run opt-in games explicitly
python run.py run --games kakuro,yinyang,marble_run,atomix,rush_hour,baba_is_you --models deepseek-flash

# Terminal leaderboards
python run.py leaderboard show
python run.py --ver 1 leaderboard show --suite official

# Export static sites (data/v2/site/ and data/v1/site/) and preview
python run.py leaderboard build
python run.py --ver 1 leaderboard build
python run.py leaderboard serve --port 8080
```

---

## Root CLI Quick Reference (`python run.py [--ver {1,2}] ...`)

Static site export uses **`leaderboard build`**. `--ver` is accepted only by root `run.py` / `run_cli.py`, never by inner `v1/run.py` or `v2/run.py`.

| Command | Purpose & Key Differences (`v2` default vs `--ver 1`) |
| :--- | :--- |
| `list-games [--json]` | List all 22 games (`v2`: core/opt-in pool & `300/60/16/1800s/65536` budgets; `v1`: E/M/H budgets) |
| `run` | Run evaluation (`v2`: `--seeds N`, `--tier {easy,medium,hard}`, rejects `--game-opt`, no `--eco`; `v1`: `--eco`, `--tier {all,easy,medium,hard}`, Tool Use scoring) |
| `generate` | Generate suite (`v2`: 3-level E/M/H ladder suite, no `--per-tier`; `v1`: supports `--per-tier K`; add `--freeze-official --force` to rebuild `official`) |
| `verify-suite` | Verify `--suite {official,custom}` hashes, witnesses, and ordering (`v2` also verifies `v2_ref_steps.json`) |
| `leaderboard show` | Show rankings (`v2`: `--suite {official,custom}`; `v1`: `--suite {official,custom,legacy}`) |
| `leaderboard build` | Export static site (`--data-dir`, `--out`, `--web-dist`; defaults: `data/v2/site` or `data/v1/site`) |
| `leaderboard serve` | Serve static site over HTTP (`--dir`, `--host`, `--port`, `--data-dir`) |
| `leaderboard rename OLD NEW` | Rename a model in saved records while preserving unit price (re-run `leaderboard build` to refresh static site) |
| `leaderboard backup OUTPUT.sql.gz` | Export SQLite DB (`benchmark_v2.db` or `benchmark_v1.db`) as gzip-compressed SQL |
| `db import-legacy` | **v1 only** (`python run.py --ver 1 db import-legacy`): idempotently import legacy `results/*.json` into `data/v1/benchmark_v1.db` (`has_replay=0`) |

Backup and restore example (v1 shown):

```bash
python run.py --ver 1 leaderboard backup ./b1.sql.gz
gzip -dc ./b1.sql.gz | sqlite3 -bail ./restored.db
```

---

## Official CLI Evaluation Mode (`python run_cli.py`)

`PureGameBenchmarkCli` wraps all 22 built-in game engines as a per-level isolated pure-Python stdio MCP server driven by official **Claude Code** (`claude`) and **Codex** (`codex`) CLIs (strictly single-instance sequential, zero extra Python dependencies).

```bash
# Frozen v1 official CLI mode (--ver 1)
python run_cli.py --ver 1 doctor
python run_cli.py --ver 1 run --targets claude:claude-opus-5-5 --thinking high --games sokoban --display tui
python run_cli.py --ver 1 run --targets codex:gpt-6.2-sol@max --games guess --levels guess-easy-01 --display none
python run_cli.py --ver 1 run --resume <BATCH_ID>
```

- **v1 behavior**: Writes to `data/v1/benchmark_v1.db` with `Agent` dimension (`PGB` / `Claude` / `Codex`), enforces tool whitelisting and Fail-Closed Codex `exec` auditing, supports limit waiting excluded from speed score, and supports `--eco` with explicit `--games`.
- **v2 behavior**: `python run_cli.py` defaults to `v2/cli/run_cli.py` (target contract: anonymous `V2GameAdapter` stdio MCP with empty descriptions, `plan_cap=None`, no wall-clock cap, streaming violation termination, and `BenchmarkDB.as_v2_sink()` writes to `data/v2/benchmark_v2.db`). Note: `v2/cli/` migration is tracked independently of this docs update.

---

## Testing (3 Isolated Python Processes + Frontend)

Because `v1/` and `v2/` expose identical `puregamebench` package names, run `pytest` in three separate processes. Both frontends use Node's built-in test runner (`node --import tsx --test "src/**/*.test.ts"`).

```bash
# 1. Root cross-tree tests
python -m pytest tests

# 2. v1 Python & CLI tests
(cd v1 && python -m pytest tests cli/tests)

# 3. v2 Python & CLI tests
(cd v2 && python -m pytest tests cli/tests)

# Frontend typecheck, unit tests, and build
(cd v1/web && npx tsc --noEmit && npm test && npm run build)
(cd v2/web && npx tsc --noEmit && npm test && npm run build)
```

---

## Migrating Legacy v1 Data (`scripts/prune_and_migrate_v1_data.py`)

Before building dual-version Pages, migrate legacy `data/benchmark.db` into `data/v1/benchmark_v1.db`. The script defaults to **read-only dry-run** (`sqlite3` `mode=ro`, never touches WAL/DDL on the source DB):

```bash
# 1. Preview counts & check missing logs/replays (read-only)
python scripts/prune_and_migrate_v1_data.py

# 2. Atomically migrate to data/v1/ (refuses to overwrite an existing target DB)
python scripts/prune_and_migrate_v1_data.py --apply
```

Optional flags: `--source-data-dir` (default `data`), `--target-data-dir` (default `data/v1`). Retention rule: keeps `status IN ('complete', 'eco_assumed') AND is_complete = 1 AND suite_type = 'official'`, latest per `(model, thinking, agent_label, game_id)`, refuses WitnessBench (`v2-oae-1.0` / `benchmark_version == 2`) rows, preserves retry `level_attempts` for exporter deduplication, and copies referenced `logs/` and `replays/`.

---

## Dual-Version Static Site & Manual `gh-pages` Publishing

`scripts/build_pages.py` checks `v1/web/node_modules`, `v2/web/node_modules`, and `benchmark_v1.db` (missing `benchmark_v2.db` is valid and exports an empty 22-game site with zero `.db`/WAL creation), builds both frontends, exports `data/v1/site/` and `data/v2/site/` in isolated subprocesses with explicit `--data-dir`, rejects forbidden CLI fields or host paths, and atomically swaps `data/pages/` (lightweight root `index.html` loading `./v1/assets/` and `./v1/data/` in-place at `/`, empty `.nojekyll`, `v1/`, `v2/`).

```bash
# Build, validate, and assemble data/pages/ (optional: --v1-data-dir, --v2-data-dir, --out-dir)
python scripts/build_pages.py

# Build and preview locally on 127.0.0.1
python scripts/build_pages.py --serve --port 8080
```

`scripts/build_pages.py` never commits, runs `git worktree`, or pushes to any remote. Publish `data/pages/` manually using a temporary `git worktree`:

```bash
# First-time gh-pages initialization (skip if origin/gh-pages already exists):
git worktree add --detach /tmp/pgb-gh-pages && git -C /tmp/pgb-gh-pages switch --orphan gh-pages
# Subsequent publishes: fetch and fast-forward instead of initializing:
# git fetch origin gh-pages && git worktree add /tmp/pgb-gh-pages gh-pages && git -C /tmp/pgb-gh-pages merge --ff-only origin/gh-pages
find /tmp/pgb-gh-pages -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} + && cp -a data/pages/. /tmp/pgb-gh-pages/
git -C /tmp/pgb-gh-pages status && git -C /tmp/pgb-gh-pages add -A && git -C /tmp/pgb-gh-pages commit -m "chore: update gh-pages" && git -C /tmp/pgb-gh-pages push origin gh-pages && git worktree remove /tmp/pgb-gh-pages
```

---

## Scoring Rules Summary

- **v2 (`v2-oae-1.0`, `OAE Score` 0–100)**: Each game runs 3 ordered `hard` levels (`L1=1`, `L2=2`, `L3=3`, `weight_sum=6`). Unsolved levels score `0`; solved levels earn `min((ref_steps / max(1, agent_steps)) ** 2, 1.15)` weighted by level index, normalized to `0–100`. Overall primary score is the 12 core games' mean (`--seeds N` reports mean ± sample std).
- **v1 (`rules_version = "2.0"`, 80% accuracy + 20% speed)**: Unified `600s` cap per level; unsolved = `0`, solved = `w + 0.25 × w × f(t)` with `easy=1`, `medium=2`, `hard=3` and step schedule `≤30s: 1.0`, `≤60s: 0.8`, `≤120s: 0.6`, `≤240s: 0.4`, `≤420s: 0.2`, `420–600s: 0.0`. Per game (15 puzzles) max `37.5`; 12 core games max **`450`**; all 22 games max **`825.0`**. Tie-breakers: score desc, total tokens asc, duration asc, steps asc.

---

## Further Documentation

- [GLOSSARY-MAP.md](GLOSSARY-MAP.md): Bounded-context map linking [v1/GLOSSARY.md](v1/GLOSSARY.md) and [v2/GLOSSARY.md](v2/GLOSSARY.md).
- [ADR 0004: Dual Directory, Data, and Pages Isolation](docs/adr/0004-v1-v2-full-directory-and-data-isolation.md) (and [ADR 0003: Rush Hour 8×8](docs/adr/0003-rush-hour-8x8-high-baseline.md)).
- [System Architecture & Developer Guide (`docs/architecture.md`)](docs/architecture.md).
- [22 Game Rules & Tool Schema Reference (`docs/game-specs.md`)](docs/game-specs.md).

---

## Acknowledgments & License

- Logic puzzle rules in Phases 3–4 credit **Simon Tatham's Portable Puzzle Collection** (MIT); Phase 5 opt-in rules credit `sen-ltd/kakuro` (MIT), `SKR-35/Kakuro-Generator` (Apache-2.0), `robx/pzprjs` (MIT), and `Nurgak/Endless-Marble-Run` (MIT). All engines, solvers, generators, and 3D scenes are clean-room implementations with no upstream source code copied.
- Licensed under the [MIT License](LICENSE).
