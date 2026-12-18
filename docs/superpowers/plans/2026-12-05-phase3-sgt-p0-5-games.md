# Phase 3: Simon Tatham P0 Selection (5 Games) & Dedicated 3D Scenes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Clean-room implement the 5 SGT P0 puzzles (`blackbox`, `bridges`, `loopy`, `dominosa`, `guess`) in pure Python (including strict unique-solution / observational-equivalence verification, 3-tier generators, ASCII/Rich rendering, and 5 dedicated Three.js 3D scenes), and freeze `official v0.3` (cumulative **351 puzzles**).

**Architecture:** Reuses the `GamePlugin`/`GameInstance` protocols, `games/_solvers/` (`exact_cover.py`, `union_find.py`), `tests/games/contract.py`, and frontend `GameSceneRenderer`. Rules reference the public documentation of Simon Tatham's Portable Puzzle Collection (MIT) without copying C source code.

**Tech Stack:** Python >= 3.11 (stdlib + `numpy`), TypeScript + Three.js (Vite).

**Spec:** [docs/superpowers/specs/2026-12-04-puregamebenchmark-upgrade-design.md](../specs/2026-12-04-puregamebenchmark-upgrade-design.md) (Previous: [Phase 2 Plan](./2026-12-05-phase2-classic-5-games.md))

## Global Constraints

- Clean-room pure-Python implementations with zero C/WASM dependencies; generator search loops must directly check `deadline_mono` and `max_attempts`.
- Hidden-information games (`blackbox`, `guess`) must never leak hidden atoms or the target secret code before terminal state.
- `verify_puzzle` for `bridges`, `loopy`, and `dominosa` must verify a **strictly unique solution** (`count_solutions(limit=2) == 1`).
- Strictly 9 `easy` + 9 `medium` + 9 `hard` = 27 puzzles per game, all with executable `witness` passing `verify-suite`.

## Review Focus

1. **`blackbox` boundary reflections & observational equivalence false negatives**: Atoms adjacent to the border causing immediate `REFLECT` on entry, 180° reflection between two atoms, `submit()` with an observationally equivalent atom set falsely rejected, or failing to terminate immediately on a wrong `submit()` (pinned in **Task 1** tests).
2. **`bridges` crossing bridges & disconnected components**: All island degrees satisfied yet bridges cross or form two disconnected island clusters falsely marked `solved` (pinned in **Task 2** tests).
3. **`loopy` multiple loops & branching**: All numeric clues satisfied yet forming two disjoint small loops (not a single closed loop) or degree-3/4 vertices falsely marked `solved` (pinned in **Task 3** tests).
4. **`dominosa` duplicate domino pairs**: Adjacent pairings tiling the board but containing two `(1,2)` dominoes (or treating `(1,2)` and `(2,1)` as distinct) (pinned in **Task 4** tests).
5. **`guess` duplicate color feedback miscount**: Secret `[R, R, G, B]` vs guess `[R, G, R, R]` double-counting a `black`-matched slot toward `white` (pinned in **Task 5** tests).

---

### Task 1: `blackbox` (Laser Black Box, Hidden Information + Single-Shot `submit`)

**Files:**
- Create: `src/puregamebench/games/blackbox/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_blackbox.py`

**Interfaces:**
- Produces: `BlackBoxPlugin` (ID `"blackbox"`, `has_hidden_state=True`, tools `fire(ports: list[str])`, `toggle_guess(r, c)`, `submit(atoms: list[list[int]])`; **`submit()` is single-shot terminal**—an incorrect submission immediately yields `failed_final_attempt`; laser ray frames include full path waypoints for 3D glow animation).

- [ ] **Step 1: Write failing `tests/games/test_blackbox.py`**
  Covers: `assert_plugin_contract`; direct `HIT`, immediate `REFLECT` on diagonal border adjacency, 90° `DETOUR -> EXIT:<port>`, two-atom 180° reflection; two different atom sets with identical full-port laser signatures both pass `submit()` as `solved` (Review Focus #1); wrong `submit()` immediately returns `failed_final_attempt`; `hard` (8×8, 5–6 atoms) enforces max ray budget; hidden atoms never leak early. Three tiers: `easy` (5×5, 3 atoms), `medium` (7×7, 4–5 atoms), `hard` (8×8, 5–6 atoms).
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_blackbox.py -v`
- [ ] **Step 3: Implement the 4 files in `games/blackbox/`**
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_blackbox.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python blackbox with observational equivalence"`

---

### Task 2: `bridges` (Hashiwokakero, Unique Solution + Global Single Connectivity)

**Files:**
- Create: `src/puregamebench/games/bridges/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_bridges.py`

**Interfaces:**
- Produces: `BridgesPlugin` (ID `"bridges"`, tool `set_bridge(bridges: [{r1,c1,r2,c2,count:0|1|2}])`; reuses `UnionFind` to verify global single connectivity; `verify_puzzle` verifies unique solution).

- [ ] **Step 1: Write failing `tests/games/test_bridges.py`**
  Covers: `assert_plugin_contract`; diagonal bridges / spanning intermediate islands / crossing existing bridges are rejected; full degrees split into 2 connected components yield `is_solved == False` (Review Focus #2); 2-solution boards are rejected by `verify_puzzle`. Three tiers: `easy` (7×7, 8–12 islands), `medium` (9×9, 14–20 islands), `hard` (11×11, 22–30 islands).
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_bridges.py -v`
- [ ] **Step 3: Implement the 4 files in `games/bridges/`** (random non-crossing connected spanning tree + double-bridge construction + constraint propagation/backtracking solver with `limit=2`)
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_bridges.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python bridges (Hashiwokakero) with unique solver"`

---

### Task 3: `loopy` (Slitherlink, Rectangular Grid + Unique Single Loop)

**Files:**
- Create: `src/puregamebench/games/loopy/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_loopy.py`

**Interfaces:**
- Produces: `LoopyPlugin` (ID `"loopy"`, edge identifiers `h(r,c)` / `v(r,c)`, tool `set_edges(edges: [{type:"h"|"v", r, c, state:"on"|"off"|"clear"}])`; `verify_puzzle` verifies a unique single closed loop).

- [ ] **Step 1: Write failing `tests/games/test_loopy.py`**
  Covers: `assert_plugin_contract`; satisfying all numeric clues with two separate small loops or a degree-3 vertex yields `is_solved == False` (Review Focus #3); multi-solution counterexample from clue removal is rejected by `verify_puzzle`. Three tiers: `easy` (5×5), `medium` (7×7), `hard` (8×8–9×9).
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_loopy.py -v`
- [ ] **Step 3: Implement the 4 files in `games/loopy/`** (random growth of a simply-connected cell region taking its outer boundary as a single loop + greedy clue removal + backtracking with vertex-degree and premature-loop pruning `limit=2`)
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_loopy.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python loopy (Slitherlink) with unique solver"`

---

### Task 4: `dominosa` (Domino Pairing, Unique Solution)

**Files:**
- Create: `src/puregamebench/games/dominosa/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_dominosa.py`

**Interfaces:**
- Produces: `DominosaPlugin` (ID `"dominosa"`, tools `place_domino(pairs: [{r1,c1,r2,c2}])`, `remove_domino(pairs: [...])`; unordered pair normalization `(min(a,b), max(a,b))`).

- [ ] **Step 1: Write failing `tests/games/test_dominosa.py`**
  Covers: `assert_plugin_contract`; non-orthogonally adjacent cells or occupying already-tiled cells are rejected; `(1,2)` and `(2,1)` are treated as duplicate domino pairs (Review Focus #4); reuses `exact_cover.py` / MRV to reject multi-solution boards. Three tiers: `easy` (`N=3`, 4×5), `medium` (`N=4`, 5×6), `hard` (`N=6`, 7×8).
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_dominosa.py -v`
- [ ] **Step 3: Implement the 4 files in `games/dominosa/`**
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_dominosa.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python dominosa with unique-solution generator"`

---

### Task 5: `guess` (Mastermind, Hidden Information)

**Files:**
- Create: `src/puregamebench/games/guess/{__init__,engine,generator,render,plugin}.py`
- Test: `tests/games/test_guess.py`

**Interfaces:**
- Produces: `GuessPlugin` (ID `"guess"`, `has_hidden_state=True`, tool `guess(code: list[str])` returning `(exact_black, color_only_white)`; max 10 attempts).

- [ ] **Step 1: Write failing `tests/games/test_guess.py`**
  Covers: `assert_plugin_contract`; exact duplicate-color scoring (secret `[R,R,G,B]` vs guess `[R,G,R,R]` → `black=1, white=2`, Review Focus #5); failing to guess within 10 attempts yields `out_of_steps`; secret code never leaks early. Three tiers: `easy` (4 pegs, 6 colors, whether duplicates are allowed stated explicitly in prompt), `medium` (5 pegs, 7 colors, duplicates allowed), `hard` (6 pegs, 8 colors, duplicates allowed).
- [ ] **Step 2: Run & verify fail** — `pytest tests/games/test_guess.py -v`
- [ ] **Step 3: Implement the 4 files in `games/guess/`**
- [ ] **Step 4: Run & verify pass** — `pytest tests/games/test_guess.py -v`
- [ ] **Step 5: Commit** — `git commit --only ... -m "feat(games): add pure-Python guess (Mastermind)"`

---

### Task 6: 5 Dedicated Three.js 3D Scenes & Freeze `official v0.3` (351 Puzzles)

**Files:**
- Create: `web/src/scenes/{blackbox,bridges,loopy,dominosa,guess}.ts`
- Modify: `web/src/scenes/registry.ts`
- Create: `suites/official/{blackbox,bridges,loopy,dominosa,guess}.json`
- Modify: `suites/official/manifest.json` (upgrade to `v0.3`, keeping the first 8 games' hashes unchanged)

- [ ] **Step 1: Implement 5 `GameSceneRenderer` scenes** (translucent black box + glowing laser refraction/reflection animation & atom reveal, ocean islands + single/double bridge construction, numbered pillars + glowing neon loop pulses, ivory domino snapping + conflict highlights, 3D code rack + colored pegs & black/white feedback pins).
- [ ] **Step 2: Register scenes & verify frontend build**
  Run: `cd web && npx tsc --noEmit && npm test && npm run build`
  Expected: Exit 0.
- [ ] **Step 3: Generate 5 new official suites & freeze `v0.3` (351 puzzles)**
  Run: `pgb generate --games blackbox,bridges,loopy,dominosa,guess --freeze-official --force --suite-version v0.3 --seed 20261205 && pgb verify-suite --suite official`
  Expected: Exit 0, all 13 games × 27 = **351 puzzles** pass verification.
- [ ] **Step 4: Run full pytest suite & commit**
  Run: `pytest tests/ -v`
  Expected: All PASS.
  Run: `git commit --only web/src/scenes suites/official -m "feat(phase3): add 5 SGT P0 3D scenes and freeze official suite v0.3 (351 puzzles)"`
