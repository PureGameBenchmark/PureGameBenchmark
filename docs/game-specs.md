# PureGameBenchmark 22-Game Specifications Quick Reference (`rules_version = "1.0"`)

This document summarizes the rules, coordinate conventions, Tool Schemas, terminal conditions, uniqueness/verification methods, and default resource budgets (`LevelLimits`) for all **22 games** in the `official v1.3` benchmark (5 puzzles per `easy/medium/hard` tier, 330 puzzles total). Ten games—`atomix`, `baba_is_you`, `bridges`, `dominosa`, `flip`, `kakuro`, `marble_run`, `rush_hour`, `sudoku`, and `yinyang`—are marked **opt-in**: they are excluded from default / `--games all` runs and the `v2.0` official leaderboard (12 core games = 180 puzzles, max score `450`), and run only when explicitly specified via `--games`. All games are configured with `max_empty_retries = 3` and `fixed_initial_context() == True`.

---

## 1. Full Specifications & Default Budgets Overview

The default `LevelLimits` tuple format is `(max_duration_sec, max_tool_calls, max_steps, max_batch_size, max_chances)`:

| Phase | Game ID | Name | Hidden State | `easy` Default Budget | `medium` Default Budget | `hard` Default Budget |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| 1 | `bridge_lab` | Bridge Lab | No | `600s, 2, 2, 1, 1` | `600s, 2, 2, 1, 1` | `600s, 2, 2, 1, 1` |
| 1 | `cube` | Rubik's Cube | No | `600s, 40, 100, 20, 1` | `600s, 60, 200, 20, 1` | `600s, 60, 200, 20, 1` |
| 1 | `sokoban` | Sokoban | No | `600s, 90, 160, 20, 3` | `600s, 90, 160, 20, 3` | `600s, 90, 200, 20, 3` |
| 2 | `freecell` | FreeCell | No | `600s, 80, 150, 20, 1` | `600s, 120, 250, 20, 1` | `600s, 180, 400, 20, 1` |
| 2 | `klotski` | Klotski | No | `600s, 60, 100, 20, 1` | `600s, 100, 180, 20, 1` | `600s, 160, 320, 20, 1` |
| 2 | `minesweeper` | Minesweeper | Yes | `600s, 60, 120, 64, 1` | `600s, 90, 260, 64, 1` | `600s, 120, 450, 64, 1` |
| 2 | `sudoku` (opt-in) | Sudoku | No | `600s, 60, 200, 81, 1` | `600s, 60, 200, 81, 1` | `600s, 60, 200, 81, 1` |
| 2 | `tangram` | Tangram | No | `600s, 60, 120, 7, 1` | `600s, 60, 120, 7, 1` | `600s, 60, 120, 7, 1` |
| 3 | `blackbox` | Black Box | Yes | `600s, 40, 60, 20, 1` | `600s, 56, 80, 20, 1` | `600s, 56, 80, 20, 1` |
| 3 | `bridges` (opt-in) | Bridges | No | `600s, 50, 100, 40, 1` | `600s, 80, 180, 40, 1` | `600s, 120, 300, 40, 1` |
| 3 | `dominosa` (opt-in) | Dominosa | No | `600s, 40, 60, 30, 1` | `600s, 60, 100, 30, 1` | `600s, 100, 180, 30, 1` |
| 3 | `guess` | Guess | Yes | `600s, 20, 10, 1, 1` | `600s, 20, 10, 1, 1` | `600s, 20, 10, 1, 1` |
| 3 | `loopy` | Loopy | No | `600s, 60, 160, 60, 1` | `600s, 100, 280, 60, 1` | `600s, 150, 450, 60, 1` |
| 4 | `flip` (opt-in) | Flip | No | `600s, 30, 40, 40, 1` | `600s, 50, 80, 40, 1` | `600s, 90, 160, 40, 1` |
| 4 | `pattern` | Pattern | No | `600s, 40, 100, 80, 1` | `600s, 80, 200, 80, 1` | `600s, 140, 400, 80, 1` |
| 4 | `pegs` | Pegs | No | `600s, 20, 15, 35, 1` | `600s, 35, 25, 35, 1` | `600s, 50, 40, 35, 1` |
| 5 | `kakuro` (opt-in) | Kakuro | No | `600s, 40, 100, 40, 1` | `600s, 80, 200, 60, 1` | `600s, 140, 320, 80, 1` |
| 5 | `yinyang` (opt-in) | Yin-Yang | No | `600s, 40, 100, 40, 1` | `600s, 80, 200, 60, 1` | `600s, 140, 320, 80, 1` |
| 5 | `marble_run` (opt-in) | Marble Run | No | `600s, 30, 120, 24, 1` | `600s, 50, 220, 36, 1` | `600s, 80, 340, 48, 1` |
| 6 | `atomix` (opt-in) | Atomix | No | `600s, 60, 80, 20, 3` | `600s, 90, 140, 20, 3` | `600s, 140, 220, 20, 3` |
| 6 | `rush_hour` (opt-in) | Rush Hour | No | `600s, 60, 90, 20, 1` | `600s, 100, 160, 20, 1` | `600s, 160, 280, 20, 1` |
| 6 | `baba_is_you` (opt-in) | Baba Is You | No | `600s, 60, 120, 20, 3` | `600s, 90, 200, 20, 3` | `600s, 140, 300, 20, 3` |

> **Common Terminal Reasons**: In addition to the game-specific terminal conditions listed below, when any game exceeds its resource budget or is interrupted, the shared runner adjudicates it as `out_of_calls`, `out_of_steps`, `out_of_time`, `context_overflow`, `empty_response_limit`, `api_error`, or `interrupted`.

---

## 2. Phase 1: Refactored 3 Original Engines

### `bridge_lab` — Bridge Lab (Structural Mechanics Design)
- **Difficulty Tiers**: `easy` (`static` / `damage` static and damaged decks, span 10–12m), `medium` (`static` / `mechanism` movable/opening mechanism and span 14–18m), `hard` (`load-cases` / `assembly` multiple load cases and assembly constraints).
- **Coordinates & Input**: Cartesian physical coordinates `(x_m, y_m)` in meters; node IDs are strings, members connect `(a, b)`, and `profile` is `"L"` (light) or `"H"` (heavy).
- **Tool Schema**:
  - `submit(design, explanation)`: `design` contains `nodes: [{id, x_m, y_m}]` and `members: [{id, a, b, profile}]`; `explanation: string`. Up to 2 submissions (1st failure returns the first failure diagnostic; 2nd submission is final).
- **Win & Terminal**: Passing all load/kinematic/clearance checks within budget yields `solved`; failing the 2nd submission triggers `failed_final_attempt`.
- **Verification**: 1:1 pure Python finite-element structural analyzer `analyze_bridge()` verifies the reference `witness` (multiple valid structural solutions are permitted).

### `cube` — Rubik's Cube (Spatial Group Theory)
- **Difficulty Tiers**: `easy` (2×2×2, scramble depth 3–6 moves), `medium` (3×3×3, scramble depth 4–7 moves), `hard` (3×3×3, scramble depth 8–14 moves).
- **Coordinates & Input**: 6-face net representation (`U, R, F, D, L, B`), space-separated standard Singmaster cube notation (including `'` counter-clockwise and `2` half-turn, e.g., `"R U R' U'"`). Supports CLI filter options `--game-opt mode=2|3` or `size=2|3`.
- **Tool Schema**:
  - `apply_moves(moves)`: `moves: string` (at most 20 moves per call).
- **Win & Terminal**: All 6 faces restored to solid colors yields `solved`; otherwise constrained by step/call budgets (`out_of_steps` / `out_of_calls`).
- **Verification**: 2×2 uses exact BFS to verify optimal distance; 3×3 verifies that the inverse scramble `witness` fully restores the cube.

### `sokoban` — Sokoban (Long-Horizon Box Pushing)
- **Difficulty Tiers**: `easy` (7×7–8×8, 2–3 boxes, 8–13 pushes), `medium` (8×9–9×10, 3–4 boxes, 20–34 pushes), `hard` (9×10–10×11, 4 boxes, 36–45 pushes).
- **Coordinates & Input**: 0-indexed `(r, c)`, direction string composed of `U` (-row), `D` (+row), `L` (-col), `R` (+col) (e.g., `"RRUL"`).
- **Tool Schema**:
  - `move(moves)`: `moves: string` (1..20 moves; stops early on wall collision, deadlock, or completion).
  - `restart()`: No arguments; forfeits the current `chance` and resets the board.
- **Win & Terminal**: Pushing all boxes onto target tiles yields `solved`; built-in sound deadlock detection or calling `restart` consumes 1 chance and resets the board; exhausting all 3 chances triggers `out_of_chances`.
- **Verification**: Reverse-pull generation + A* minimum-push solver verification (retains and re-tiers validated original levels with `legacy_id`).

---

## 3. Phase 2: 5 Classic Rule-Based Games

### `freecell` — FreeCell (Deterministic Long-Horizon Scheduling)
- **Difficulty Tiers**: `easy` (max rank 6, 24 cards), `medium` (max rank 9, 36 cards), `hard` (full 52-card deck, A..K).
- **Coordinates & Input**: 8 tableau columns `C0..C7`, 4 free cells `F0..F3`, 4 foundations `H0..H3`; supports supermove formula to batch-move ordered sequences based on available empty slots.
- **Tool Schema**:
  - `move(moves)`: `moves: [{src, dst, count?}]` (1..20 moves; `count >= 1` may be specified only for `C* -> C*`).
  - `auto_move_foundations()`: No arguments; greedily moves all safely exposed cards to `H0..H3` (each card moved counts as 1 step).
- **Win & Terminal**: All cards placed in ascending suit order on `H0..H3` yields `solved`.
- **Verification**: Deterministic deal + heuristic search solver verifies existence of a solvable `witness`.

### `klotski` — Klotski (Sliding Block Search)
- **Difficulty Tiers**: 5×4 board, `easy` (optimal 12–25 moves), `medium` (optimal 34–55 moves), `hard` (optimal 66–108 moves).
- **Coordinates & Input**: 5 rows by 4 columns (`r` 0..4, `c` 0..3), 2×2 main block fixed as `'C'`, bottom center exit at `(3, 1)` (occupying rows 3..4, cols 1..2); directions `U/D/L/R`.
- **Tool Schema**:
  - `move(moves)`: `moves: [{piece, dir, steps?}]` (1..20 instructions; `steps >= 1` accumulates per single-cell step; stops immediately on obstruction or win).
- **Win & Terminal**: Top-left corner of block `'C'` reaching `(3, 1)` yields `solved`.
- **Verification**: Shape-canonical multi-source reverse BFS strictly tiers by exact shortest move count and generates optimal `witness`.

### `minesweeper` — Minesweeper (No-Guess Minesweeper, Hidden State)
- **Difficulty Tiers**: `easy` (8×8, 10 mines), `medium` (12×12, 24 mines), `hard` (16×16, 45 mines).
- **Coordinates & Input**: 0-indexed `[r, c]` array, `[0, 0]` at top-left; initial connected safe region is pre-revealed at start, strictly guaranteed solvable by pure logic without guessing.
- **Tool Schema**:
  - `reveal(cells)`: `cells: [[r, c], ...]` (1..64 unrevealed, unflagged coordinates).
  - `flag(cells)`: `cells: [[r, c], ...]` (1..64 unrevealed coordinates).
  - `unflag(cells)`: `cells: [[r, c], ...]` (1..64 flagged coordinates).
- **Win & Terminal**: Revealing all non-mine cells yields `solved`; hitting a mine immediately terminates as `failed_final_attempt`.
- **Verification**: Multi-round subset elimination + coupled-component constraint solver verifies pure-logic solvability from the opening state; `snapshot(reveal_secret=False)` strictly hides mine coordinates.

### `sudoku` — Sudoku (Constraint Propagation)
- **Difficulty Tiers**: 9×9 standard Sudoku, `easy` (`grade=1`, singles only, 36–44 clues), `medium` (`grade=2`, requires locked candidates/pairs elimination, 25–30 clues), `hard` (`grade=3`, requires backtracking/bifurcation, 24–26 clues).
- **Coordinates & Input**: 0-indexed `(r, c)` (0..8), digit `v` (1..9); initial given clues cannot be overwritten or cleared.
- **Tool Schema**:
  - `set_cells(moves)`: `moves: [{r, c, v}]` (1..81 cells).
  - `clear_cells(cells)`: `cells: [[r, c], ...]` (1..81 non-clue cells).
- **Win & Terminal**: Every row, column, and 3×3 box containing `1..9` without duplicates yields `solved`.
- **Verification**: DLX exact-cover solver strictly verifies unique solution (`unique=True`), and human-logic grader measures `grade`.

### `tangram` — Tangram (Zero-Float Exact `Q(sqrt(2))` Geometry)
- **Difficulty Tiers**: `easy` (4–5 piece subset puzzles), `medium` (7-piece concave polygon silhouettes), `hard` (7-piece compact/classic convex silhouettes such as square, hexagon, trapezoid, etc.).
- **Coordinates & Input**: Exact `Q(sqrt(2))` algebraic number strings or numbers (e.g., `"2+s2"`, `"1.5"`, `"-s2"`, `0`); counter-clockwise rotation angle enum `[0, 45, 90, 135, 180, 225, 270, 315]`; only parallelogram `'PL'` may set `flipped=true`. Fixed 7 piece IDs: `LT1`, `LT2`, `MT`, `ST1`, `ST2`, `SQ`, `PL`.
- **Tool Schema**:
  - `place(pieces)`: `pieces: [{id, x, y, angle, flipped?}]` (1..7 pieces; temporary overlap or out-of-bounds allowed during drafting).
  - `remove(ids)`: `ids: [piece_id, ...]` (1..7 pieces).
  - `submit()`: No arguments; submits current draft for zero-float exact polygon union check, up to 3 submissions allowed.
- **Win & Terminal**: Submitting with all required pieces non-overlapping, inside bounds, and exactly covering the target silhouette area yields `solved`; a 3rd failed submission triggers `failed_final_attempt`.
- **Verification**: Pure-integer rational `Q(sqrt(2))` exact geometric overlap and polygon union check (`exact_sqrt2.py`).

---

## 4. Phase 3: SGT Selected Reasoning Games P0 (5 Games)

### `blackbox` — Black Box (Active Laser Experiments, Hidden State)
- **Difficulty Tiers**: `easy` (5×5, 3 atoms, max 20 rays), `medium` (7×7, 4–5 atoms, max 28 rays), `hard` (8×8, 5–6 atoms, max 24 rays).
- **Coordinates & Input**: Interior cells `[r, c]` 0-indexed; perimeter ports are `T0..T{c-1}` (top), `B0..B{c-1}` (bottom), `L0..L{r-1}` (left), `R0..R{r-1}` (right).
- **Tool Schema**:
  - `fire(ports)`: `ports: [port_id, ...]` (1..20 perimeter ports; returns `HIT` / `REFLECT` / `EXIT:<port>`).
  - `toggle_guess(r, c)`: Optional scratchpad marker tool toggling `'?'` on an interior cell.
  - `submit(atoms)`: `atoms: [[r, c], ...]` (single final submission; count must match target atom count).
- **Win & Terminal**: If the submitted atom set produces an identical laser observation signature across all perimeter ports as the true layout (observationally indistinguishable layouts also pass), yields `solved`; wrong submission immediately terminates as `failed_final_attempt`.
- **Verification**: Deterministic laser physics state machine verifies observation-signature equivalence; `snapshot(reveal_secret=False)` omits `atoms` and `ray_paths`.

### `bridges` — Bridges / Hashiwokakero (Bridge Connectivity Planning)
- **Difficulty Tiers**: `easy` (7×7, 8–11 islands), `medium` (9×9, 14–20 islands), `hard` (11×11, 22–30 islands).
- **Coordinates & Input**: 0-indexed `(r, c)`, sets bridge `count` (`0` remove, `1` single, `2` double) between two horizontally or vertically aligned islands `(r1, c1)` and `(r2, c2)` with no intervening islands.
- **Tool Schema**:
  - `set_bridge(bridges)`: `bridges: [{r1, c1, r2, c2, count}]` (1..40 entries; atomic batch pre-validation with sequential crossing-conflict detection).
- **Win & Terminal**: Every island's degree matching its clue number, no two bridges crossing, and the entire graph forming a single connected component yields `solved`.
- **Verification**: Non-crossing spanning-tree edge-addition repair + bitmask crossing detection and isolation-pruning solver strictly verifies unique solution (`unique=True`).

### `dominosa` — Dominosa (Domino Exact Cover)
- **Difficulty Tiers**: `easy` (4×5, `max_pip=3`, 10 dominoes), `medium` (5×6, `max_pip=4`, 15 dominoes), `hard` (7×8, `max_pip=6`, 28 dominoes).
- **Coordinates & Input**: 0-indexed orthogonally adjacent cells `{r1, c1, r2, c2}` (Manhattan distance must be 1); unordered pip pairs `(min(a,b), max(a,b))` may temporarily duplicate during drafting (returns duplicate-pair warning).
- **Tool Schema**:
  - `place_domino(pairs)`: `pairs: [{r1, c1, r2, c2}]` (1..30 uncovered adjacent cell pairs).
  - `remove_domino(pairs)`: `pairs: [{r1, c1, r2, c2}]` (1..30 placed dominoes).
- **Win & Terminal**: Entire grid covered with no duplicate pip pairs (each unordered pair appears exactly once) yields `solved`.
- **Verification**: `solve_exact_cover(limit=2)` (DLX) strictly verifies unique solution (`unique=True`).

### `guess` — Guess / Mastermind (Information Gain & Hypothesis Elimination, Hidden State)
- **Difficulty Tiers**: `easy` (length 4, 6 colors `R/G/B/Y/O/P`, no duplicates, max 10 rounds), `medium` (length 5, 7 colors `+C`, duplicates allowed, max 10 rounds), `hard` (length 6, 8 colors `+W`, duplicates allowed, max 10 rounds).
- **Coordinates & Input**: Ordered list of uppercase single-letter color codes `code` (1 guess per call, returns `(exact_black, color_only_white)` exact-position / color-only hit counts).
- **Tool Schema**:
  - `guess(code)`: `code: [color_str, ...]` (length 4/5/6 by tier, color enum expands by tier).
- **Win & Terminal**: Exact match on all positions and colors (`black == length`) yields `solved`; exhausting 10 valid guesses without solving triggers `out_of_steps`.
- **Verification**: Salted SHA-256 `code_fingerprint` anti-leak check; `snapshot(reveal_secret=False)` does not expose `secret_code`.

### `loopy` — Loopy / Slitherlink (Single Closed-Loop Topology)
- **Difficulty Tiers**: `easy` (5×5, 14–16 clues), `medium` (7×7, 24–27 clues), `hard` (8×8–9×9, 28–38 clues).
- **Coordinates & Input**: Specified by edge type and 0-indexed coordinates: horizontal edge `h(r, c)` with `0<=r<=rows, 0<=c<cols`; vertical edge `v(r, c)` with `0<=r<rows, 0<=c<=cols`; `state` is `"on"`, `"off"`, or `"clear"`.
- **Tool Schema**:
  - `set_edges(edges)`: `edges: [{type, r, c, state}]` (1..60 edges).
- **Win & Terminal**: Every numbered cell having `"on"` edges equal to its clue, every vertex touched by `"on"` edges having degree `2`, and all `"on"` edges forming a single non-self-intersecting closed loop yields `solved`.
- **Verification**: Simply-connected pinch-free region generation + vertex diagonal parity bound and premature-loop-pruning constraint solver strictly verifies unique solution (`unique=True`).

---

## 5. Phase 4: SGT Selected Reasoning Games P1 (3 Games)

### `flip` — Flip / Lights Out (`GF(2)` Linear Algebra Toggles)
- **Difficulty Tiers**: `easy` (4×4 `cross` rule), `medium` (4×4 `neighborhood` / 5×5 `cross`), `hard` (5×5–6×6 `neighborhood` or custom `per_cell` flip map).
- **Coordinates & Input**: 0-indexed `[r, c]`; `1` denotes ON, `0` denotes OFF. Duplicate `[r, c]` within a single batch is forbidden; to undo, press again in a subsequent call to cancel via XOR.
- **Tool Schema**:
  - `press(cells)`: `cells: [[r, c], ...]` (1..40 distinct coordinates, executing XOR flips in order).
- **Win & Terminal**: All board cells becoming `0` (`lit_count == 0`) yields `solved`.
- **Verification**: Integer bitmask `GF(2)` Gaussian elimination (RREF) + Gray-code traversal of nullspace (`nullity <= 12`) computes exact `min_presses` and `witness`.

### `pattern` — Pattern / Nonogram (Row/Column Tomography)
- **Difficulty Tiers**: `easy` (5×5–7×7, pure propagation `branches=0`), `medium` (10×10, pure propagation `branches=0`), `hard` (12×12–15×15, requires branching or complex multi-run clues).
- **Coordinates & Input**: 0-indexed `(r, c)`; `state` is `"fill"` (filled `#`), `"empty"` (known blank `×`), or `"clear"` (undecided); completely empty rows/columns are uniformly represented as `[0]`.
- **Tool Schema**:
  - `set_cells(cells)`: `cells: [{r, c, state}]` (1..80 distinct cells).
- **Win & Terminal**: All row and column contiguous `"fill"` run lengths strictly matching the given clue sequences yields `solved` (`"empty"` marks are auxiliary and do not affect win evaluation).
- **Verification**: 4 pixel-pattern classes + local diff repair generation; DP line propagator + MRV backtracking solver strictly verifies unique solution (`unique=True`).

### `pegs` — Pegs / Peg Solitaire (Combinatorial State-Space Search)
- **Difficulty Tiers**: `easy` (`cross_5x5` / `full_5x5`, 9–11 pegs), `medium` (`english_7x7` / `diamond_7x7`, 15–18 pegs), `hard` (`english_7x7` / `european_7x7`, 24–29 pegs).
- **Coordinates & Input**: 0-indexed `(r, c)`; uppercase `dir` in `'U'`, `'D'`, `'L'`, `'R'`, jumping the peg at `(r, c)` over an adjacent peg into a valid empty hole 2 cells away and removing the jumped peg.
- **Tool Schema**:
  - `jump(moves)`: `moves: [{r, c, dir}]` (1..35 sequential jumps; atomic pre-simulation rejects the entire batch if any jump is invalid, and stops immediately on `SOLVED` or `DEADLOCK`).
- **Win & Terminal**: Exactly **1 peg** remaining on the board at the designated `target` hole yields `solved`; if `>1` pegs remain with no legal jumps, or 1 peg remains off `target`, immediately terminates as `deadlock`.
- **Verification**: Bitmask heuristic reverse-jump DFS generation guarantees 100% solvability from `target` and records exact `witness`.

---

## 6. Phase 5: Opt-In Extension Puzzles (3 Games)

### `kakuro` — Kakuro (`game17`, opt-in)
- **Difficulty Tiers**: `easy` (5×5–6×6, `primary 1110..1154`), `medium` (7×7–8×8, `primary 2226..2384`), `hard` (9×9–10×10, `primary 3362..3565`); each horizontal/vertical white run has length `2..9`.
- **Coordinates & Input**: 0-indexed `(r, c)`, row 0 and col 0 contain only dark walls `#####` or clue cells `d\a` (`d` down sum, `a` across sum, `--` if no clue in that direction); white cells accept `1..9` (`0` clears).
- **Tool Schema**:
  - `set_cells(edits)`: `edits: [{r, c, value}]` (1..40/60/80 distinct white cells, `value` in `0..9`; strict atomic validation, only actually changed cells count toward steps).
  - `clear_board()`: Clears all white cells (`steps_delta = 1` if at least 1 cell changed, else `0`; `chance_reset = False`).
- **Win & Terminal**: All white cells filled, with every horizontal and vertical run having distinct digits summing to its clue, yields `solved`.
- **Verification**: Precomputed sum-combination bitmask domain propagation + MRV backtracking solver strictly verifies unique solution (`unique=True`).

### `yinyang` — Yin-Yang (`game18`, opt-in)
- **Difficulty Tiers**: `easy` (6×6, `primary 1118..1150`), `medium` (8×8, `primary 2216..2272`), `hard` (10×10, `primary 3410..3519`).
- **Coordinates & Input**: 0-indexed `(r, c)`; locked clue cells are shown as `[W]` / `[B]` and cannot be modified; blank cells accept `"W"` (white), `"B"` (black), or `"clear"`.
- **Tool Schema**:
  - `set_cells(edits)`: `edits: [{r, c, color}]` (1..40/60/80 distinct non-clue cells, `color` in `"W" | "B" | "clear"`; strict atomic validation).
  - `clear_board()`: Clears all non-clue cells (`steps_delta = 1` if at least 1 cell changed, else `0`; `chance_reset = False`).
- **Win & Terminal**: Board completely filled, all `W` forming a single 4-connected region, all `B` forming a single 4-connected region, and no 2×2 monochromatic blocks yields `solved`.
- **Verification**: 2×2 forbidden-pattern & connectivity constraint propagation + backtracking solver strictly verifies unique solution (`unique=True`).

### `marble_run` — Marble Run / 3D Discrete Voxel Track (`game19`, opt-in)
- **Difficulty Tiers**: `easy` (4×4×3, `max_momentum=3`, `primary 1157..1179`), `medium` (5×5×4, `max_momentum=4`, `primary 2338..2421`), `hard` (6×6×5, `max_momentum=7`, `primary 3605..3706`, 5/5 include true dual-axis `cross` crossings).
- **Coordinates & Input**: 0-indexed `(r, c, z)` (`z=0` is ground, gravity along `z -> z-1`); 6 faces `N/E/S/W/T/B`; clockwise top-down rotation `rot` in `0/90/180/270`; 6 1×1×1 block kinds: `straight`, `turn`, `drop`, `ramp`, `cross`, `spacer`; floating at `z > 0` is forbidden (must be directly supported by `start`/`goal`/`OBS` or a placed block below).
- **Momentum & Termination**: Starts at `start` with `momentum = max_momentum`; every horizontal cell transition (including the first step leaving `start`/`ramp`) requires `momentum >= 1` and decrements by 1; vertical drops `B -> T` cost 0 momentum (`momentum == 0` is valid) and refill to `max_momentum`. Lexicographic `(z, momentum)` strictly decreases, guaranteeing finite termination without infinite loops; `simulate()` frame sequences are downsampled to `<= 32` frames.
- **Tool Schema**:
  - `place_blocks(blocks)`: `blocks: [{r, c, z, kind, rot?}]` (1..24/36/48 distinct voxels; supports unordered in-batch stacking and in-place replacement returning old blocks to inventory; post-batch atomic support validation).
  - `remove_blocks(cells)`: `cells: [{r, c, z}]` (1..24/36/48 placed voxels; entire batch rejected if removal leaves upper blocks unsupported).
  - `simulate()`: Runs deterministic simulation (`steps_delta = 1`), returning one of 7 failure reasons or `solved`.
  - `clear_board()`: Removes all player blocks and restores inventory (`steps_delta = 1` if at least 1 block removed, else `0`; `chance_reset = False`).
- **Win & Terminal**: Marble starts at `start`, passes through all checkpoints, and enters `goal` via the specified `entry_face` yields `solved`.
- **Verification**: Deterministic discrete simulator verifies executable `witness`, inventory conservation, no unsupported floating blocks, and `hard` dual-axis `cross` crossings.

---

## 7. Phase 6: Opt-In Extension Puzzles (3 Games)

### `atomix` — Atomix (`game20`, opt-in)
- **Difficulty Tiers**: `easy` (optimal slides `7..11`), `medium` (optimal slides `15..23`), `hard` (optimal slides `26..35`) in narrow switchyard grids with fixed wall cutouts.
- **Coordinates & Input**: 0-indexed `(row, col)`; tiles are `##` (wall), `..` (open floor), and movable pieces `P1..Pk` with type (`A`, `B`, `C`, or `D`) and fixed directional connectors from `N/E/S/W` (rotations do not match; identical `(type, connectors)` pieces are interchangeable). Directions are `U` (-row), `D` (+row), `L` (-col), `R` (+col).
- **Tool Schema**:
  - `slide(moves)`: 1..20 sequential `{piece, dir}` entries. Each piece slides continuously until hitting a wall or another piece (`1` step if distance >= 1). A 0-distance blocked slide costs `0` steps, stops the remainder of the batch, and preserves earlier valid slides.
  - `restart()`: Abandons the current chance and resets all pieces to their starting coordinates (`1` chance consumed, `0` steps).
- **Win & Terminal**: Matching the target pattern solves immediately (`solved`). Exhausting a chance's step budget resets the board and consumes 1 chance (`max_chances = 3`).
- **Verification**: Exact canonical forward BFS in `verify_puzzle()` verifies optimal slide count, tier monotonicity, and executable `witness`.

### `rush_hour` — Rush Hour (`game21`, opt-in)
- **Difficulty Tiers**: Fixed `8×8` board (`exit_row = 3`, zero interior static walls), `easy` (optimal `14..22` whole slides), `medium` (optimal `26..33`), `hard` (optimal `42..43`).
- **Coordinates & Input**: 0-indexed `(row, col)` (0..7). Rectangular `1×2`/`1×3` axis-locked pieces: `'X'` (horizontal `1×2` target piece) and `'A'..'R'` (blocking pieces). `'H'` pieces slide only `L/R`; `'V'` pieces slide only `U/D`.
- **Tool Schema**:
  - `move(moves)`: 1..20 sequential `{piece, dir, steps?}` entries (`steps` integer >= 1, default `1`). **1 valid unobstructed multi-cell slide = 1 step** regardless of distance `k`. Off-axis directions reject the entire call upfront (`0` steps, no state change); dynamic collisions stop the batch without moving the colliding piece while preserving earlier valid slides. No `restart` tool (`max_chances = 1`).
- **Win & Terminal**: Target piece `'X'` reaching `(3, 6)` (flush with the east-edge exit on row 3) solves immediately (`solved`).
- **Verification**: Full `8×8` closed-component enumeration and exact whole-slide forward BFS in `verify_puzzle()` verify optimal move count and `witness`.

### `baba_is_you` — Baba Is You (`game22`, opt-in)
- **Difficulty Tiers**: `easy` (optimal `10..12` steps), `medium` (optimal `20..25`), `hard` (optimal `38..40`).
- **Coordinates & Input**: 0-indexed `(row, col)` with fixed 5-character cells and `Stacked Cells:` readout. Vocabulary uses 7 nouns (`AGENT`, `WALL`, `ROCK`, `KEY`, `DOOR`, `FLAG`, `LAVA` — `AGENT` replaces `BABA`), connector `IS`, and 7 properties (`YOU`, `WIN`, `STOP`, `PUSH`, `DEFEAT`, `OPEN`, `SHUT`). Contiguous 3-cell horizontal/vertical word triples activate rules (chained triples activate all valid triples).
- **Tool Schema**:
  - `move(moves)`: 1..20 sequential `U/D/L/R` characters (e.g., `"RRUL"`). All `YOU` objects move simultaneously front-to-back (`PUSH` overrides `STOP`; word blocks are always `PUSH` and immutable). `OPEN`/`SHUT` pairs destroy each other atomically; single-pass `NOUN_A IS NOUN_B` transforms respect reflexive `NOUN_A IS NOUN_A` locks; `DEFEAT`, `WIN`, and zero-`YOU` soft-lock reset are evaluated each step. Blocked steps cost `1` step and halt the remainder of the batch.
  - `restart()`: Abandons the current chance and resets to the initial layout (`1` chance consumed; `max_chances = 3`).
- **Win & Terminal**: At least one surviving `YOU` object holding or sharing a cell with `WIN` solves immediately (`solved`); losing all `YOU` objects triggers an automatic chance reset (`soft_lock`).
- **Verification**: Exact canonical BFS plus restricted-BFS non-triviality checking verify optimal step count and chunked `witness`.

---

## 8. Acknowledgments & Rule Attribution

The gameplay rules for the 8 logic puzzles added in Phase 3 and Phase 4 (`blackbox`, `bridges`, `loopy`, `dominosa`, `guess`, `pattern`, `flip`, `pegs`) are adapted from and gratefully acknowledge **Simon Tatham's Portable Puzzle Collection** (MIT License, homepage: [https://www.chiark.greenend.org.uk/~sgtatham/puzzles/](https://www.chiark.greenend.org.uk/~sgtatham/puzzles/)).

The rules for the 3 opt-in puzzles added in Phase 5 gratefully acknowledge `sen-ltd/kakuro` (MIT), `SKR-35/Kakuro-Generator` (Apache-2.0), `robx/pzprjs` (MIT), and `Nurgak/Endless-Marble-Run` (MIT).

All 22 game engines, solvers, puzzle generators, and 3D rendering scenes in PureGameBenchmark are **clean-room pure Python / TypeScript implementations** built for LLM Tool Use evaluation, without containing or copying any upstream source code.
