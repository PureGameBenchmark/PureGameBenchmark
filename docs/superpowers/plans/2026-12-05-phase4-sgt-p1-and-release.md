# Phase 4: Simon Tatham P1 Selection (3 Games), `official v1.0` Freeze & Open-Source Release Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Clean-room implement the 3 SGT P1 games (`pattern`, `flip`, `pegs`) and their dedicated Three.js 3D scenes in pure Python, calibrate and lock `LevelLimits` across all 16 games (`rules_version = "1.0"`), freeze `official v1.0` (**432 puzzles**), benchmark full `pgb generate` runtime, add optional legacy results import and open-source documentation, and complete final out-of-repo wheel acceptance testing.

**Architecture:** Continues the `GamePlugin` and `GameSceneRenderer` contracts from Phases 1–3. Focuses on guaranteeing strict unique solutions for `pattern`, exact minimum press counts for `flip` (full-rank or nullity `<= 12` coset enumeration), and 100% solvability via reverse jumps for `pegs`.

**Tech Stack:** Python >= 3.11 (stdlib + `numpy`), TypeScript + Three.js (Vite).

**Spec:** [docs/superpowers/specs/2026-12-04-puregamebenchmark-upgrade-design.md](../specs/2026-12-04-puregamebenchmark-upgrade-design.md) (Previous: [Phase 3 Plan](./2026-12-05-phase3-sgt-p0-5-games.md))

## Global Constraints

- All clean-room pure-Python implementations with zero C/WASM dependencies; generator search loops must directly check `deadline_mono` and `max_attempts`.
- `official v1.0` strictly contains **16 games × 27 puzzles = 432 puzzles** (144 `easy` / 144 `medium` / 144 `hard`, max score **864**), all with executable `witness` and SHA-256 `manifest.json`.
- The full `pgb generate` runtime target (1–2 minutes) must be **measured and recorded** on concrete hardware with a fixed seed; no unverified claims.
- Online deployment and release hosting are out of scope.

## Review Focus

1. **`pattern` empty-line clue `[0]` & multi-solution checkerboards**: Incorrect clue representation for all-blank lines or a DP line solver missing `limit=2` backtracking that lets a 2-solution 2×2 checkerboard slip through (pinned in **Task 1** tests).
2. **`flip` singular matrix miscalculating minimum presses**: The standard 5×5 Lights Out matrix has rank 23 over GF(2) (nullity 2, 4 solutions total); taking an arbitrary Gaussian elimination particular solution may not yield the minimum press count (pinned in **Task 2** exact coset enumeration tests).
3. **`pegs` out-of-bounds / jumping over empty / diagonal jumps**: Jumping over an empty hole, jumping into an occupied hole, or diagonal jumps erroneously accepted (pinned in **Task 3** tests).
4. **Missing 3D scene registration among the 16 games**: Mismatch between Python `GameRegistry` and frontend `web/src/scenes/registry.ts` game ID sets (pinned in **Task 4** cross-consistency test).
5. **Duplicate imports of legacy `results/*.json` & missing replay flag**: Re-running `pgb db import-legacy` creates duplicate runs or marks records without 3D replays as `has_replay=true` (pinned in **Task 5** tests).

---

### Task 1: `pattern` (Nonogram, Unique Solution)

**Files:**
- Create: `src/puregamebench/games/pattern/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_pattern.py`

**Interfaces:**
- Produces: `PatternPlugin` (ID `"pattern"`, tool `set_cells(cells: [{r, c, state:"fill"|"empty"|"clear"}])`; canonical clue for an all-empty row/column is `[0]`; `verify_puzzle` verifies a unique solution).

- [ ] **Step 1: Write failing `tests/games/test_pattern.py`**
  Covers: `assert_plugin_contract`; all-empty row clue is `[0]`; 2×2 checkerboard `[[1,0],[0,1]]` (all clues `[1]`) is rejected by `verify_puzzle` as having multiple solutions (Review Focus #1); three tiers: `easy` (5×5–7×7 pure line-solving), `medium` (10×10 pure line-solving), `hard` (12×12–15×15 deep line-solving / light branching).
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_pattern.py -v`
- [ ] **Step 3: Implement the 4 files in `games/pattern/`** (procedural symmetric/connected pixel pattern generation + DP row/column line solver + MRV backtracking with `limit=2`)
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_pattern.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python pattern (Nonogram) with DP unique solver"`

---

### Task 2: `flip` (Lights Out, Exact GF(2) Minimum Presses)

**Files:**
- Create: `src/puregamebench/games/flip/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_flip.py`

**Interfaces:**
- Produces: `FlipPlugin` (ID `"flip"`, tool `press(cells: list[list[int]])`; puzzle explicitly provides flip neighborhood / per-cell rule matrix; GF(2) solver uses a full-rank matrix or restricts `nullity <= 12` to exactly enumerate all `2**nullity` coset solutions for minimum Hamming weight).

- [ ] **Step 1: Write failing `tests/games/test_flip.py`**
  Covers: `assert_plugin_contract`; known minimum-solution case on standard 5×5 cross Lights Out (`nullity == 2`) verifying the solver returns the minimum Hamming weight rather than an arbitrary particular solution (Review Focus #2); random rule matrices with `nullity > 12` are rejected and resampled by the generator; non-standard neighborhood matrices are clearly displayed in `initial_message()`. Three tiers: `easy` (4×4 standard cross), `medium` (5×5 standard cross or 4×4 custom neighborhood), `hard` (5×5–6×6 per-cell/global non-standard rules).
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_flip.py -v`
- [ ] **Step 3: Implement the 4 files in `games/flip/`** (integer bitmask GF(2) Gaussian elimination)
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_flip.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python flip with exact GF(2) min-press solver"`

---

### Task 3: `pegs` (Peg Solitaire, 100% Solvable via Reverse Jumps)

**Files:**
- Create: `src/puregamebench/games/pegs/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_pegs.py`

**Interfaces:**
- Produces: `PegsPlugin` (ID `"pegs"`, tool `jump(moves: [{r, c, dir:"U"|"D"|"L"|"R"}])`; immediately marks `deadlock` when no legal jumps remain and `> 1` pegs are left; marks `solved` when only 1 peg remains at the exact target position).

- [ ] **Step 1: Write failing `tests/games/test_pegs.py`**
  Covers: `assert_plugin_contract`; jumping over an empty hole / jumping into a non-empty hole / out-of-bounds / diagonal jumps are all rejected (Review Focus #3); 2 isolated remaining pegs trigger `deadlock`; reversing a sequence of `K` legal reverse jumps from the target peg produces a `witness` with 100% solve rate. Three tiers: `easy` (5×5 cross/small board, 8–10 moves), `medium` (7×7 board, 14–18 moves), `hard` (7×7 English/European board, 22–31 moves).
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_pegs.py -v`
- [ ] **Step 3: Implement the 4 files in `games/pegs/`**
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_pegs.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python pegs (Peg Solitaire) with reverse-jump generator"`

---

### Task 4: 3 Dedicated Three.js 3D Scenes + 16-Game Cross-Consistency Test + Freeze `official v1.0` (432 Puzzles)

**Files:**
- Create: `web/src/scenes/{pattern,flip,pegs}.ts`
- Modify: `web/src/scenes/registry.ts`
- Create: `tests/games/test_all_games_registry.py` (verifies all 16 game IDs, frontend-backend registry parity, max score `16*54 = 864`)
- Create: `suites/official/{pattern,flip,pegs}.json`
- Modify: `suites/official/manifest.json` (freeze **`v1.0`**, `rules_version = "1.0"`)

- [ ] **Step 1: Implement 3 `GameSceneRenderer` scenes** (3D voxel relief canvas for `pattern`, floating beveled two-sided tiles with synchronized 180° flip for `flip`, solid wood recessed board + parabolic marble jump & capture for `pegs`).
- [ ] **Step 2: Write `tests/games/test_all_games_registry.py` verifying all 16 game IDs match `web/src/scenes/registry.ts` (Review Focus #4)**
- [ ] **Step 3: Calibrate & lock `LevelLimits` (`rules_version = "1.0"`), build `web/dist`, freeze `official v1.0` (432 puzzles)**
  Run:
  ```bash
  cd web && npx tsc --noEmit && npm test && npm run build && cd ..
  pgb generate --games pattern,flip,pegs --freeze-official --force --suite-version v1.0 --seed 20261205
  pgb verify-suite --suite official
  ```
  Expected: Exit 0, full verification passes for **16 games × 27 = 432 puzzles** (144/144/144).
- [ ] **Step 4: Benchmark full `custom` generation speed on concrete hardware + fixed seed**
  Run: `time pgb generate --games all --per-tier 9 --seed 12345 && pgb verify-suite --suite custom`
  Expected: Record CPU model, core count, Python version, seed `12345`, and measured seconds (written into `docs/architecture.md`).
- [ ] **Step 5: Commit** — `git commit --only web/src/scenes suites/official tests/games/test_all_games_registry.py -m "feat(phase4): add SGT P1 3D scenes and freeze official suite v1.0 (432 puzzles)"`

---

### Task 5: Optional `pgb db import-legacy`, Open-Source Docs & Final Full Wheel Acceptance

**Files:**
- Modify: `src/puregamebench/storage/db.py` & `src/puregamebench/cli.py` (upgrade `schema_meta` to v2 adding `level_attempts.has_replay INTEGER NOT NULL DEFAULT 1`; add `pgb db import-legacy --dir <path>` with idempotent deduplication and `has_replay = 0`)
- Create: `docs/architecture.md` (architecture diagram, dependency boundaries, guide for adding new game plugins, measured `pgb generate` timings)
- Create: `docs/game-specs.md` (quick reference for all 16 game rules, coordinates, tool schemas, and default `LevelLimits`, acknowledging Simon Tatham's Portable Puzzle Collection under MIT)
- Modify: `README.md` (clear overview, 16-game table, quick start, `pgb` CLI, dual suites, and Leaderboard / 3-way parallel replay guide)
- Test: `tests/storage/test_legacy_import.py`

- [ ] **Step 1: Write failing `tests/storage/test_legacy_import.py`** (asserts importing legacy `results/*.json` sets `has_replay=false`, and repeated imports are idempotent without creating duplicate rows; Review Focus #5).
- [ ] **Step 2: Run & verify fail** — `pytest tests/storage/test_legacy_import.py -v`
- [ ] **Step 3: Implement `import-legacy` and write `README.md`, `docs/architecture.md`, `docs/game-specs.md`**
- [ ] **Step 4: Final verification (pytest + frontend build + out-of-repo wheel test)**
  Run:
  ```bash
  pytest tests/ -v
  python3 -m build --wheel
  python3 -m venv /tmp/pgb-v1-venv
  /tmp/pgb-v1-venv/bin/pip install dist/puregamebench-*.whl
  (cd /tmp && /tmp/pgb-v1-venv/bin/pgb list-games && /tmp/pgb-v1-venv/bin/pgb verify-suite --suite official && /tmp/pgb-v1-venv/bin/pgb leaderboard build --data-dir /tmp/pgb-v1-data --out /tmp/pgb-v1-site)
  rm -rf /tmp/pgb-v1-venv /tmp/pgb-v1-data /tmp/pgb-v1-site
  ```
  Expected: All Exit 0, all 16 games and 432 puzzles verified, and static site generated cleanly.
- [ ] **Step 5: Commit** — `git commit --only src/puregamebench/storage/db.py src/puregamebench/cli.py docs/architecture.md docs/game-specs.md README.md tests/storage/test_legacy_import.py -m "docs: add v1.0 open-source docs and optional legacy results importer"`
