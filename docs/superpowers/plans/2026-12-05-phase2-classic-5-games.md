# Phase 2: 5 Classic Pure-Python Games & Dedicated 3D Scenes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build shared pure-Python solver utilities in `games/_solvers/`, add 5 games (`sudoku`, `minesweeper`, `freecell`, `klotski`, `tangram`) with unique-solution / no-guess / solvable 3-tier generators, ASCII/Rich rendering, dedicated Three.js 3D scenes, and contract tests, and freeze `official v0.2` (cumulative **216 puzzles**).

**Architecture:** Reuses the `GamePlugin` / `GameInstance` / `StepBudget` protocols locked in Phase 1, the `tests/games/contract.py` contract suite, and the frontend `GameSceneRenderer` registry. All 5 games have zero C dependencies and standardize on top-left `(0, 0)`, `(row, col)` 0-indexed coordinates, and English `tool-use` prompts.

**Tech Stack:** Python >= 3.11 (stdlib + `numpy`), TypeScript + Three.js (Vite).

**Spec:** [docs/superpowers/specs/2026-12-04-puregamebenchmark-upgrade-design.md](../specs/2026-12-04-puregamebenchmark-upgrade-design.md) (Previous: [Phase 1 Plan](./2026-12-05-phase1-core-and-existing-games.md))

## Global Constraints

- All pure Python (`engine.py` may only depend on stdlib, `numpy`, and `games/_solvers/`), with zero C/WASM dependencies.
- Generator search loops must explicitly check the monotonic clock `deadline_mono` and `max_attempts`.
- `official` strictly contains 9 `easy` + 9 `medium` + 9 `hard` = 27 puzzles per game, all with executable `witness` passing `pgb verify-suite --suite official`.
- For hidden-information games (`minesweeper`), `initial_message()`, `feedback`, `render_ascii()`, and `snapshot(reveal_secret=False)` **must never leak** actual mine positions.
- Default timeouts follow `easy: 600s / medium: 900s / hard: 1800s`, with initial `LevelLimits` set per game (calibrated before freezing `v1.0` in Phase 4).

## Review Focus

1. **`sudoku` multi-solution leaks**: Digging holes while only checking "at least 1 solution" rather than "number of solutions == 1" (pinned in **Task 2** two-solution counterexample test).
2. **`minesweeper` first-click leaks & pure-guess boards**: Leaking mine positions in `snapshot` before cells are revealed, or generating boards that require a 50/50 blind guess (pinned in **Task 3** logic solver + information-leak test).
3. **`freecell` supermoves & implicit auto-move**: Failing to validate `count` against the empty-freecell + empty-column cap, or silently auto-moving cards to foundations and mutating board state (pinned in **Task 4** tests).
4. **`klotski` out-of-bounds / tunneling moves**: Multi-step slides passing through other blocks, or marking `solved` before the 2×2 Cao Cao block reaches the exact bottom exit (pinned in **Task 5** tests).
5. **`tangram` floating-point false positives & illegal flips**: 45° rotations involving `√2` coordinates causing adjacent edges to falsely report overlap/gaps, or allowing `flipped=True` on non-parallelogram pieces (pinned in **Task 1 & Task 6** exact `Q(√2)` arithmetic tests).

---

### Task 1: Shared Pure-Python Solver Utilities `games/_solvers/`

**Files:**
- Create: `src/puregamebench/games/_solvers/__init__.py`
- Create: `src/puregamebench/games/_solvers/exact_cover.py` (DLX / exact cover, supporting `count_solutions(limit=2)`)
- Create: `src/puregamebench/games/_solvers/union_find.py` (Union-Find, reused by Phase 3 `bridges`/`loopy`)
- Create: `src/puregamebench/games/_solvers/exact_sqrt2.py` (exact `Q(√2)` half-integers/rationals `a + b√2`, exact 45° rotation matrix, canonical string `"2+s2"`/`"1.5"` parser, polygon area / overlap / exact-cover checks)
- Test: `tests/games/test_solvers.py`

**Interfaces:**
- Produces: `solve_exact_cover(columns, rows, limit=2, deadline_mono=None) -> list[list[int]]`, `UnionFind`, `QSqrt2` (supporting `+ - * / < == hash`, `parse_qsqrt2(s)`, `format_qsqrt2()`), `rotate45(pt, steps)`, `polygons_overlap_interior(poly_a, poly_b) -> bool`, `union_equals_target(pieces, target) -> tuple[bool, dict]`.

- [ ] **Step 1: Write failing tests in `tests/games/test_solvers.py`**
  Covers: exact cover 0 solutions / unique solution / `>=2` solutions truncation; `QSqrt2` rotated 8 times by 45° equals the origin exactly (zero error); two triangles sharing only an edge or vertex return `polygons_overlap_interior == False`, while true overlap returns `True`; standard 7-piece tangram square returns `union_equals_target == (True, ...)`.
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_solvers.py -v`
- [ ] **Step 3: Implement `exact_cover.py`, `union_find.py`, `exact_sqrt2.py`**
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_solvers.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(solvers): add pure-Python DLX, UnionFind, and exact Q(sqrt2) geometry"`

---

### Task 2: `sudoku` (Sudoku)

**Files:**
- Create: `src/puregamebench/games/sudoku/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_sudoku.py`

**Interfaces:**
- Produces: `SudokuPlugin` (ID `"sudoku"`, tools `set_cells(moves: [{r,c,v}])`, `clear_cells(cells: [[r,c]])`; given clue cells cannot be overwritten; `verify_puzzle` enforces `unique == True`).

- [ ] **Step 1: Write failing `tests/games/test_sudoku.py`**
  Covers: `assert_plugin_contract`; overwriting a given clue cell returns an error without mutating state; a 2-solution board is rejected by `verify_puzzle` (Review Focus #1); human-logic grader confirms monotonic tiering across `easy` (Naked/Hidden Singles only), `medium` (includes Pointing/Pairs/Triples), and `hard` (includes X-Wing/XY-Wing or controlled branching depth).
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_sudoku.py -v`
- [ ] **Step 3: Implement the 4 files in `games/sudoku/`** (reuses `exact_cover.py` with `limit=2` to verify unique solutions)
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_sudoku.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python sudoku with graded unique-solution generator"`

---

### Task 3: `minesweeper` (Minesweeper, Hidden Information + No-Guess)

**Files:**
- Create: `src/puregamebench/games/minesweeper/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_minesweeper.py`

**Interfaces:**
- Produces: `MinesweeperPlugin` (ID `"minesweeper"`, `has_hidden_state=True`, tools `reveal(cells)`, `flag(cells)`, `unflag(cells)`; first cell pre-opens a safe 0-adjacent-mine connected region; hitting a mine immediately triggers `failed_final_attempt` and records `extra_metrics["hit_mine"] = [r, c]`).

- [ ] **Step 1: Write failing `tests/games/test_minesweeper.py`**
  Covers: `assert_plugin_contract`; before terminal state, `snapshot(reveal_secret=False)`, `render_ascii()`, and `feedback` never contain mine positions (Review Focus #2), while `public_secret_truth()` returns the full mine map; hitting a mine terminates immediately and `StepBudget` prevents revealing subsequent cells; set-difference logic solver verifies all three tiers (`easy` 8×8/10 mines, `medium` 12×12/24 mines, `hard` 16×16/45 mines) are **100% no-guess**.
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_minesweeper.py -v`
- [ ] **Step 3: Implement the 4 files in `games/minesweeper/`**
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_minesweeper.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add no-guess pure-Python minesweeper"`

---

### Task 4: `freecell` (FreeCell)

**Files:**
- Create: `src/puregamebench/games/freecell/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_freecell.py`

**Interfaces:**
- Produces: `FreeCellPlugin` (ID `"freecell"`, short codes `C0..C7`, `F0..F3`, `H0..H3`; tools `move(moves: [{src, dst, count?}])`, `auto_move_foundations()`; **implicit auto-move to foundations disabled**).

- [ ] **Step 1: Write failing `tests/games/test_freecell.py`**
  Covers: `assert_plugin_contract`; supermoves exceeding capacity (`count > (1 + empty_freecells) * 2**empty_non_target_cols`) are rejected; normal `move()` **does not** implicitly move safe cards to `H0..H3` (Review Focus #3); explicit `auto_move_foundations()` advances foundations properly; three deck sizes: `easy` 24 cards (6/suit), `medium` 36 cards (9/suit), `hard` 52 cards (standard), each with a heuristic-solver-verified `witness`.
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_freecell.py -v`
- [ ] **Step 3: Implement the 4 files in `games/freecell/`**
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_freecell.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python freecell with solvable deal generator"`

---

### Task 5: `klotski` (Klotski / Huarong Dao)

**Files:**
- Create: `src/puregamebench/games/klotski/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_klotski.py`

**Interfaces:**
- Produces: `KlotskiPlugin` (ID `"klotski"`, 4×5 board, tool `move(moves: [{piece, dir, steps?}])`; deduplicated BFS verifies exact shortest step counts: `easy` 12–25, `medium` 30–55, `hard` 65–120).

- [ ] **Step 1: Write failing `tests/games/test_klotski.py`**
  Covers: `assert_plugin_contract`; block tunneling / out-of-bounds slides rejected (Review Focus #4); only marked `solved` when the 2×2 main block reaches the exact bottom exit `(3, 1)`; generated puzzles across the 3 tiers have BFS shortest step counts falling strictly within non-overlapping intervals.
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_klotski.py -v`
- [ ] **Step 3: Implement the 4 files in `games/klotski/`** (BFS uses shape-canonicalized symmetry hashing to accelerate deduplication)
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_klotski.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python klotski with BFS-graded generator"`

---

### Task 6: `tangram` (Tangram, Exact `Q(√2)` + Draft State)

**Files:**
- Create: `src/puregamebench/games/tangram/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_tangram.py`

**Interfaces:**
- Produces: `TangramPlugin` (ID `"tangram"`, tools `place(pieces: [{id, x, y, angle, flipped?}])`, `remove(ids)`, `submit()`; `place()` allows temporary overlaps/out-of-bounds as a draft; `submit()` allows at most **3 attempts**, with a 3rd failure yielding `failed_final_attempt`; `easy` uses a fixed **4–5 piece subset**, `medium` uses 7 pieces with multi-corner concavities, `hard` uses 7 pieces in compact/near-convex silhouettes).

- [ ] **Step 1: Write failing `tests/games/test_tangram.py`**
  Covers: `assert_plugin_contract`; angles not a multiple of 45° or passing `flipped=True` on non-parallelogram pieces return an error (Review Focus #5); `place()` preserves temporary overlaps as draft state; after 2 failed `submit()` calls the player can still adjust, passing on the 3rd returns `solved`, and failing on the 3rd returns `failed_final_attempt`; `easy` piece count is strictly `4 <= len(pieces) <= 5`, while `medium`/`hard` are strictly `== 7`.
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_tangram.py -v`
- [ ] **Step 3: Implement the 4 files in `games/tangram/`** (reuses `exact_sqrt2.py`)
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_tangram.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add exact Q(sqrt2) pure-Python tangram"`

---

### Task 7: 5 Dedicated Three.js 3D Scenes & Freeze `official v0.2` (216 Puzzles)

**Files:**
- Create: `web/src/scenes/{sudoku,minesweeper,freecell,klotski,tangram}.ts`
- Modify: `web/src/scenes/registry.ts` (register the 5 new scenes)
- Create: `suites/official/{sudoku,minesweeper,freecell,klotski,tangram}.json`
- Modify: `suites/official/manifest.json` (upgrade to `v0.2`, keeping the original 3 `v0.1` games' puzzles and SHA-256 hashes unchanged)

- [ ] **Step 1: Implement 5 `GameSceneRenderer` scenes** (aligned with Spec §9.1: marble relief Sudoku, 3D turf with sunken ripple Minesweeper supporting terminal/truth toggle mine reveal, green-felt card table with parabolic card flight for FreeCell, rosewood carved sliding blocks for Klotski, acrylic polygons + recessed silhouette tray for Tangram).
- [ ] **Step 2: Register scenes & verify frontend build**
  Run: `cd web && npx tsc --noEmit && npm test && npm run build`
  Expected: Exit 0.
- [ ] **Step 3: Generate 5 new official suites & freeze `v0.2` (216 puzzles)**
  Run: `pgb generate --games sudoku,minesweeper,freecell,klotski,tangram --freeze-official --force --suite-version v0.2 --seed 20261205 && pgb verify-suite --suite official`
  Expected: Exit 0, all 8 games × 27 = **216 puzzles** pass verification (with `sokoban`/`cube`/`bridge_lab` hashes matching `v0.1`).
- [ ] **Step 4: Run full pytest suite & commit**
  Run: `pytest tests/ -v`
  Expected: All PASS.
  Run: `git commit --only web/src/scenes suites/official -m "feat(phase2): add 5 classic 3D scenes and freeze official suite v0.2 (216 puzzles)"`
