# Design Document: Adding 3 Opt-In Games (`kakuro`, `yinyang`, `marble_run`)

- **Date:** 2026-12-06
- **Status:** Approved historical v1.1 design (4 independent review corrections incorporated). The execution authorization applied to the original implementation.
- **Baseline:** `main @ eeb02a4` (16 games / 12 default core + 4 opt-in / `official v1.0` 432 puzzles)
- **Target:** `official v1.1` (19 games / 12 default core + 7 opt-in / 513 puzzles)

---

## 1. Intent & Background

Expand PureGameBenchmark with a new batch of pure-reasoning, single-player, text-only, zero-dexterity puzzles placed entirely in the **opt-in pool (`OPT_IN_ONLY_GAMES`)**. Without altering the existing `v2.0` default 12-game core leaderboard (324 puzzles, max score `810.0`), this provides users with additional dimensions of logical and 3D spatial reasoning benchmarks.

The user's original request listed 5 candidate games and 10 GitHub reference repositories. Upon firsthand inspection:

| Candidate Game | Inspection Finding | Decision |
| :--- | :--- | :--- |
| Nonogram | Already built-in as `pattern` (`game15`, default core, 5×5–15×15 DP unique solution) | **Skip duplicate**, keep `pattern` as-is |
| Slitherlink | Already built-in as `loopy` (`game13`, default core, 5×5–9×9 unique solution) | **Skip duplicate**, keep `loopy` as-is |
| Kakuro | New game; references `sen-ltd/kakuro` (MIT) and `SKR-35/Kakuro-Generator` (Apache-2.0) | **Add opt-in `kakuro` (`game17`)** |
| Yin-Yang | New game; references `robx/pzprjs` (MIT); `DingYibin/puzzle-yin-yang` has no License and only scrapes/solves without a generator | **Add opt-in `yinyang` (`game18`)** |
| Marble Run | New game; `Nurgak/Endless-Marble-Run` (MIT) and `jamescarruthers/marble_run` (no License) are procedural ball-rolling simulation toys without puzzle rules | **Add opt-in `marble_run` (`game19`), clean-room 3D block assembly rules** |

> **Open-Source Licensing & Clean-Room Principle:** All new engines, solvers, generators, and Three.js scenes are **independently written in a clean room using pure Python stdlib + existing repository dependencies (`rich` / `three`)**, without copying code from any unlicensed repository or introducing ReportLab / C / WASM / physics engines or other new dependencies.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. Add three complete `GamePlugin` / `GameInstance` implementations—`kakuro` (`game17`), `yinyang` (`game18`), and `marble_run` (`game19`)—all included in `OPT_IN_ONLY_GAMES` (7 total).
2. Each game supports deterministic `--seed` batch generation across `easy` / `medium` / `hard` tiers, with executable `witness.tool_calls`, `deadline_mono` timeout checks, and strictly non-overlapping `difficulty_metrics["primary"]` ranges (`1000–1999` / `2000–2999` / `3000–3999`).
3. Freeze `suites/official/{kakuro,yinyang,marble_run}.json` (27 puzzles each = 9E / 9M / 9H, +81 puzzles total) and bump `suites/official/manifest.json` to `v1.1` (19 games / 513 puzzles), keeping **all 16 existing official JSON files byte-for-byte unchanged**.
4. Preserve historical `official v1.0 / rules_version="1.0"` leaderboard semantics in `data/benchmark.db`: 16-game completed runs remain displayed as complete `16/16` leaderboard entries, and single-game `v1.0` records remain displayed as `1/16` partial entries.
5. Provide a dedicated Three.js 3D scene for each of the 3 games, register them in `web/src/scenes/registry.ts`, and rebuild `web/dist/`; support single-game live spectating and static leaderboard 3-LLM parallel 3D replay (reusing the shared `WebGLRenderer`).
6. Strictly enforce LLM-side anonymized codes (`game17` / `game18` / `game19`), with zero name leaks across `system_prompt`, `initial_message`, `tools`, `render_ascii`, and runtime `feedback`, without compromising rule clarity.
7. Update `README.md`, `docs/game-specs.md`, `docs/architecture.md`, and `pyproject.toml` in sync.

### Non-Goals
- Do not modify engines, prompts, 3D scenes, or official JSON puzzles of the existing 16 games.
- Do not move `pattern` or `loopy` into the opt-in pool, nor change the default `--games all` 12-core game list and `v2.0` max score baseline (`810.0` = `648` base + `162` speed).
- Do not add a continuous rigid-body physics engine (`marble_run` uses a pure integer discrete deterministic state machine).
- Do not introduce any external online puzzle scraping logic (all puzzles are 100% locally and deterministically generated offline).
- Do not automatically run large-scale real LLM API evaluations; real model smoke verification **only** runs `deepseek-flash` on the easiest level (`easy-01`) of each of the 3 new games, writing to an isolated scratch `--data-dir` without polluting production `data/benchmark.db`.

### Anti-Goals
- **No breaking immutable suite contracts:** Never tamper with `manifest.json` while keeping `suite_version="v1.0"`, which would downgrade historical `v1.0` full-suite records or require dual special-case logic in `db.py`.
- **No silent pass-through of multi-solution or unverified puzzles:** `kakuro` and `yinyang` must strictly prove `count_solutions(limit=2) == 1`; if undecided due to node limit, the generator must discard and retry, never outputting a puzzle without a proven unique solution.
- **No leaking true game names or sensitive terms to the LLM:** Including but not limited to `kakuro`, `cross sum`, `yin-yang`, `shiromaru`, `marble run`, `marble`, `cuboro`, `gravity maze`, `thinkfun`, `cube` (continuing the existing `\bcube\b` forbidden-word rule), localized names, and `puzzle.id`.
- **No floating blocks or infinite loops:** Blocks in every `marble_run` snapshot must be physically supported from the ground, and ball rolling simulation must be mathematically guaranteed to terminate in finite steps.

---

## 3. Architectural Approaches

| Approach | Mechanism | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **Approach I: Append Official JSONs + Bump Manifest to `v1.1`** | Add `suites/official/{kakuro,yinyang,marble_run}.json`, bump `manifest.json` to `v1.1` (19 games / 513 puzzles), keep 16 old JSONs untouched; `_load_official_manifest_games()` also retains the historical `v1.0` 16-game set mapping | Follows the `v0.1 → v1.0` immutable freeze convention; preserves 100% of local `v1.0` complete and single-game partial record semantics; zero migration cost as current DB has no `official v2.0` records | **Selected (User Confirmed)** |
| **Approach II: Keep `v1.0` + Special-Case `db.py`** | Keep `suite_version` unchanged, split "old 4 opt-in (counted in v1.0)" vs. "new 3 opt-in (excluded from v1.0)" in `db.py` | Breaks the contract that the same `suite_version` maps to an immutable `manifest_hash`, adding dual opt-in branching complexity | Rejected |
| **Approach III: New `suites/optional/` Third Suite** | Add `suite_type="optional"` with separate loading/leaderboard pipeline | Splits the new 3 games from the existing 4 opt-in games (`bridges`/`dominosa`/`flip`/`sudoku`), preventing unified `--suite official --games <id>` | Rejected |

### `marble_run` Gameplay Form Comparison (Pre-Decided)
- **Option 1 (Selected, User Confirmed):** 3D modular voxel block track assembly (CUBORO-style, discrete deterministic state machine). The user briefly proposed referencing ThinkFun Gravity Maze PDF (whose URL timed out after 20s with 0 bytes), then explicitly switched back to **Option 1**.
- **Option 2 (Rejected):** Continuous physics ramp simulation (similar to `bridge_lab`) — high text coordinate numerical sensitivity, prone to ball clipping/jamming.
- **Option 3 (Rejected):** 3D port rotation unique-solution puzzle — weakens the freedom of building tracks from an inventory and feels redundant with `loopy`.

---

## 4. Platform & Shared Constraints (Continuing Existing 16-Game Technical Decisions)

1. **Pure Python + Existing Dependencies:** `src/puregamebench/games/<gid>/{__init__,engine,generator,render,plugin}.py`, auto-discovered by `GameRegistry().discover_builtins()` (module provides `PLUGIN` or zero-arg `GamePlugin` class / `get_plugin()`).
2. **Unified `GameMeta` Fields:**
   - `phase = 5` (designer proposal; preserves `game1`–`game16` ordering; simultaneously relax `tests/games/contract.py:260` assertion to `meta.phase in (1, 2, 3, 4, 5)`)
   - `version = "1.0.0"`, `rules_version = "1.0"` (mapped via `effective_rules_version("1.0")` to the `runs.rules_version = "2.0"` scoring cohort)
   - `has_hidden_state = False` (all 3 games are complete-information puzzles; `public_secret_truth()` returns `None`)
   - All three tiers use `max_duration_sec = DEFAULT_TIER_TIMEOUTS[tier]` (uniformly `600` seconds)
   - `max_chances = 1`, `max_empty_retries = 3`
3. **Fixed Opt-In Pool & Anonymized Codes (`src/puregamebench/core/protocol.py`):**
   - `OPT_IN_ONLY_GAMES` expanded to 7: `{"bridges", "dominosa", "flip", "sudoku", "kakuro", "yinyang", "marble_run"}`.
   - Append only at the end of `GAME_PROMPT_CODES` (`game1`–`game16` strictly untouched):
     - `"kakuro": "game17"`
     - `"yinyang": "game18"`
     - `"marble_run": "game19"`
   - Add constant `HISTORICAL_OFFICIAL_MANIFEST_GAMES: dict[str, frozenset[str]]` (`protocol.py` or `cli.py`): records the original 16-game `frozenset` for `"v1.0"`.
4. **CLI & Official Manifest (`src/puregamebench/cli.py`):**
   - `generate-suite --suite official` default `suite_version` changed to `"v1.1"`.
   - `_load_official_manifest_games(paths)` first loads `HISTORICAL_OFFICIAL_MANIFEST_GAMES` (`"v1.0"` → 16 games), then overrides with on-disk `manifest.json` for its `suite_version` (`"v1.1"` → 19 games).
   - When generating new official puzzles, call `generate_suite(..., games=["kakuro", "yinyang", "marble_run"], suite_version="v1.1", allow_official_overwrite=True)` to incrementally merge the 16 existing entries in `manifest.json`, and verify in tests that the 16 old JSON SHA-256 hashes match `v1.0` exactly.
5. **Context & Prompt Conventions:**
   - Uniform **English** LLM prompts (`system_prompt()`, `initial_message()`, `tools()` descriptions, runtime `feedback`).
   - `fixed_initial_context()` returns `True` (keeping initial board and puzzle constraints pinned at the head of context during 512K truncation).
   - Coordinates are uniformly **0-indexed integers** (`r` rows from North/top starting at `0`, `c` columns from West/left starting at `0`; `marble_run` adds `z` layer starting at `0` from the ground).
   - All batch tools strictly enforce `StepBudget`: if a batch exceeds `budget.max_batch_size` or required steps exceed `budget.remaining_steps`, **atomically reject** the entire batch (`valid=False, steps_delta=0`, no board mutation, no steps consumed).
   - No-op writes or invalid arguments do not mutate the board (designer proposal: invalid calls return `valid=False, steps_delta=0`; valid calls with no cell changes return `valid=True, steps_delta=0` with explicit "no changes" feedback, consistent with existing grid game contracts).
6. **Snapshot Protocol (`schema_version = 1`):**
   - Fixed top-level keys: `schema_version: 1`, `game_id: str`, `state: dict`, `meta: dict`, `anim_hint: dict`; strictly JSON serializable (`allow_nan=False`).

---

## 5. Detailed Game Designs

> Except for core gameplay already confirmed by the user, the three-tier dimensions, budget limits, tool parameter names, and 3D visual details below are marked **[Designer Proposal]** for user approval before implementation.

### 5.1 `kakuro` (`game17` — Cross Sums, Logic, Opt-in)

- **References:** Rules and bitmask sum-combination propagation reference `sen-ltd/kakuro` (MIT); template connectivity and difficulty tiering ideas reference `SKR-35/Kakuro-Generator` (Apache-2.0). Reuses `src/puregamebench/games/_solvers/union_find.py` to verify 4-connectivity of white cells.
- **Core Rules:**
  - Grid size is `rows × cols`; row `0` and column `0` must be non-fillable dark cells (walls or clue cells).
  - Each cell is one of three types: white cell (fillable with `1..9`, `0` means clear), solid dark wall (no clues), or clue dark cell (containing `across` target sum for contiguous white cells to the right and/or `down` target sum for contiguous white cells below, at least one non-`None`).
  - Every horizontal/vertical contiguous white segment (run) has length strictly satisfying `2 <= len <= 9`; every white cell belongs to **exactly 1 horizontal run** and **exactly 1 vertical run**; all white cells form a single 4-connected component.
  - Win condition: all white cells are filled with `1..9`, digits within each run are distinct, and their sum equals the corresponding clue value.
- **Three-Tier Specs & Default Limits [Designer Proposal]:**

| Tier | Grid Size (incl. border) | Max Run Length | Target White Ratio | Solver Difficulty Constraint | `primary` Range | `max_tool_calls` / `max_steps` / `max_batch_size` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `easy` | `5×5`, `6×6` | `4` | ~45–60% | Unique solution, pure propagation `branches == 0` | `1000–1999` | `40 / 100 / 40` |
| `medium` | `7×7`, `8×8` | `5` | ~50–65% | Unique solution, higher propagation waves or light branching | `2000–2999` | `80 / 200 / 60` |
| `hard` | `9×9`, `10×10` | `6` | ~50–68% | Unique solution, more white cells/clues and deeper propagation or branching | `3000–3999` | `140 / 320 / 80` |

- **`payload` Structure [Designer Proposal]:**
  ```json
  {
    "rows": 6,
    "cols": 6,
    "cells": [
      [{}, {"down": 16}, {"down": 7}, ...],
      [{"across": 11}, null, null, ...]
    ]
  }
  ```
  Where `null` = white cell, `{}` = solid dark wall, `{"across": int, "down": int}` = clue cell (retaining only present keys). `runs` are deterministically derived by the engine from `cells` to prevent redundant drift.
- **Solver & Generator:**
  - Precompute `SUM_MASKS[(length, total)] -> tuple[int, ...]` (9-bit mask, bit `d-1` represents digit `d`).
  - `count_solutions(limit=2, node_limit=...)`: in each iteration, perform exact subset-sum backtracking/filtering per run based on current cell candidate masks and intersect candidates to a fixed point; if still undecided, branch via MRV (fewest candidates, prioritizing tight runs). Record `prop_waves`, `branches`, and `completed` (whether `node_limit` was not hit).
  - Generation flow: construct a 180° rotationally symmetric (or semi-symmetric) dark-cell mask → verify no runs of length `1` or `> max_run_len` and white cells are singly connected via `UnionFind` → fill valid `1..9` digits with randomized MRV → extract `across`/`down` clue sums → call `count_solutions(limit=2)` requiring `completed == True and count == 1` → verify tier difficulty criteria and `deadline_mono`.
  - `verify_puzzle()`: validates border/run legality, connectivity, `puzzle_hash`, unique solution (`unique=True`), and `witness` replay victory.
- **Tool Interface [Designer Proposal]:**
  - `set_cells(edits: list[{r: int, c: int, value: int}])`: `value` is `1..9` (fill) or `0` (clear); all coordinates in the batch must be in-bounds white cells with no duplicate `(r, c)` (duplicates atomically rejected); `steps_delta` is the count of cells whose values actually changed (capped by `budget.remaining_steps`). Automatically checks win condition after each edit, returning `TerminalReason.SOLVED` upon completion.
  - `clear_board()`: resets all white cells to `0` in-game (`chance_reset=False`, avoiding `OUT_OF_CHANCES` loss semantics in `contract.py`/`runner.py` under `max_chances=1`), `steps_delta = 1` (`0` if already empty).
- **ASCII / Text Rendering [Designer Proposal]:**
  - 5-char wide cell rendering (`#####` dark wall, `16\ 7` dual clue, `16\--` down only, `--\ 7` across only, `  .  ` empty, `  5  ` filled), with row/column indices `r0..` / `c0..`.
  - Include a compact **unsatisfied run list** below the board (e.g., `A(1,0)=11 [len 2: (1,1)=., (1,2)=.]`) so text-only LLMs do not misread slash alignment, and annotate conflicts (duplicate digits / sum exceeded / full run wrong sum).
- **Snapshot (`schema_version: 1`, `game_id: "kakuro"`):**
  - `state`: `{rows, cols, cells, grid, conflicts: [[r,c],...], satisfied_runs: [{dir, r, c, length, sum, satisfied, conflict}, ...]}`
  - `meta`: `{filled_count, total_white, satisfied_runs, total_runs, conflict_count, total_steps, solved}`
  - `anim_hint`: `{type: "idle"|"set_cells"|"clear_board"|"solved", cells?: [{r, c, value, prev}]}`
- **Three.js 3D Scene (`web/src/scenes/kakuro.ts`):**
  - Dark slate base; solid dark walls as low beveled dark-grey blocks; clue cells as beveled blocks with diagonal grooves and crisp `CanvasTexture` (reusing `canvasUtils.ts`) labeling `down` (bottom-left) / `across` (top-right) numbers, with a soft green edge glow when the corresponding run is satisfied; white cells as recessed warm-white ceramic blocks with pop-up digit tiles on fill and red glow on conflicts.
- **Anonymization Forbidden Terms:** Prompts call it `game17`; forbid `kakuro`, `cross sum`, and localized Japanese/Chinese names.

---

### 5.2 `yinyang` (`game18` — Yin-Yang, Logic, Opt-in)

- **References:** Rules and validation reference `robx/pzprjs` (MIT, Yin-Yang / Shiromaru-Kuromaru); classic local/topological propagation rules (2×2 three-of-a-kind, 2×2 checkerboard ban, boundary at most 2 transitions, single connectivity & articulation-point forcing) are public mathematical theorems, implemented cleanly from scratch. Reuses `src/puregamebench/games/_solvers/union_find.py`.
- **Core Rules:**
  - Grid size is `rows × cols` (at least `4×4`). Some cells are read-only initial clues (`givens`: `"W"` or `"B"`).
  - The player fills all non-clue cells with `"W"` (white) or `"B"` (black), and may recolor or clear to `"."` at any time.
  - Win condition:
    1. All cells are filled (no `"."`).
    2. All `"W"` cells form a **single** 4-connected component.
    3. All `"B"` cells form a **single** 4-connected component.
    4. No `2×2` sub-block has all 4 cells of the same color (all `"W"` or all `"B"`).
- **Three-Tier Specs & Default Limits [Designer Proposal]:**

| Tier | Grid Size | Solver Difficulty Constraint | Clue Retention Reference | `primary` Range | `max_tool_calls` / `max_steps` / `max_batch_size` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `easy` | `6×6` | Unique solution, pure propagation `branches == 0` | ~42–58% | `1000–1999` | `40 / 100 / 40` |
| `medium` | `8×8` | Unique solution, higher propagation waves or light branching | ~34–50% | `2000–2999` | `80 / 200 / 60` |
| `hard` | `10×10` | Unique solution, sparser clues and deeper propagation/branching | ~28–44% | `3000–3999` | `140 / 320 / 80` |

- **`payload` Structure [Designer Proposal]:**
  ```json
  {
    "rows": 6,
    "cols": 6,
    "givens": [
      ".W..B.",
      "......"
    ]
  }
  ```
  Each row has length `cols` with characters restricted to `.` / `W` / `B`.
- **Solver & 4 Sound Propagation Rules:**
  1. **2×2 Three-of-a-Kind:** If 3 cells in any `2×2` block are `X` and 1 is `.` → the empty cell must be `not X`; if all 4 are `X`, contradiction.
  2. **2×2 Diagonal Checkerboard Ban (Jordan Curve Theorem):** No valid solution on a rectangle contains `[W, B / B, W]`; if two diagonal cells are `X`, the 3rd is `not X`, and the 4th is `.` → the 4th must be `X`; if already a checkerboard, contradiction.
  3. **At Most 2 Transitions on Outer Boundary:** Traversing the outer perimeter clockwise, `W` and `B` each form at most one contiguous arc in any valid solution; if known colors on the outer ring alternate `W...B...W...B` (≥4 transitions), contradiction; if one arc between two known `X` cells contains no `not X` while the opposite arc already contains `not X`, all empty cells on the former arc must be `X`.
  4. **Single Connectivity & Articulation-Point Forcing (BFS / `UnionFind`):** For each color `X`, all known `X` cells must lie in a single connected component within the `{X ∪ .}` induced subgraph (otherwise contradiction); if an empty cell is a cut vertex (articulation point) whose removal disconnects known `X` cells, that empty cell must be `X`.
  - *Unit Test Requirement:* Must cross-validate against a naive brute-force enumerator on random `4×4` and `5×5` puzzles with **0 false negatives / 0 false positives**, ensuring the 4 propagation rules are 100% sound.
- **Generator:**
  - Step 1: Generate diverse complete valid boards using randomized MRV DFS with the 4 propagation rules above (shuffling candidate cells and preferred colors).
  - Step 2: Randomly shuffle all coordinates and dig clues using a "fast batch trial removal, then greedy cell-by-cell removal" strategy; each trial calls `count_solutions(limit=2)` with bounded `del_node_limit`, committing removal only if `completed and count == 1`; once within the target tier difficulty/clue-rate range, run a final high-limit exact `count_solutions(limit=2)` verification (`completed and count == 1`). Check `deadline_mono` throughout.
  - `verify_puzzle()`: validates dimensions, character validity, `puzzle_hash`, unique solution (`unique=True`), and `witness` replay victory.
- **Tool Interface [Designer Proposal]:**
  - `set_cells(edits: list[{r: int, c: int, color: "W"|"B"|"clear"}])`: forbids modifying `givens`, out-of-bounds, or duplicate `(r, c)` (atomic batch rejection); `steps_delta` is the count of cells that actually changed state. Automatically returns `TerminalReason.SOLVED` when filled and all rules are satisfied.
  - `clear_board()`: resets all non-clue cells to `"."` (`chance_reset=False`), `steps_delta = 1` (`0` if no changes).
- **ASCII / Text Rendering [Designer Proposal]:**
  - Distinguish clues and player colors: `[W]` / `[B]` (read-only clues), ` W ` / ` B ` (player-filled), ` . ` (empty), with row/column indices and status summary (filled count, white/black component counts, `2×2` same-color violation list).
- **Snapshot (`schema_version: 1`, `game_id: "yinyang"`):**
  - `state`: `{rows, cols, givens, grid, violations_2x2: [[r,c],...], white_components: int, black_components: int}`
  - `meta`: `{given_count, filled_count, empty_count, total_cells, white_count, black_count, violation_count, total_steps, solved}`
  - `anim_hint`: `{type: "idle"|"set_cells"|"clear_board"|"solved", cells?: [{r, c, color, prev}]}`
- **Three.js 3D Scene (`web/src/scenes/yinyang.ts`):**
  - Warm wood frame + soft matte grey-green board cells; stones styled as smooth oblate Go stones (ivory white `W` and obsidian black `B`); initial clue stones have thin metallic base rings indicating immobility; elastic scale animation on placement; red warning frame beneath `2×2` same-color violation blocks; status indicator lights on the outer frame when component count `> 1`.
- **Anonymization Forbidden Terms:** Prompts call it `game18`; forbid `yin-yang`, `yinyang`, `shiromaru`, `kuromaru`, and localized Chinese names.

---

### 5.3 `marble_run` (`game19` — 3D Modular Track Assembly, Spatial, Opt-in)

- **References:** Borrows only the CUBORO-style single-cell modular 3D block concept from `Nurgak/Endless-Marble-Run` (MIT) and socket-matching ideas from `jamescarruthers/marble_run`; rules, discrete state machine, generator, and Three.js scene are **independently designed in a clean room**.
- **Coordinate System & Rotations:**
  - 3D voxel grid `(r, c, z)`, 0-indexed: `r ∈ [0, rows-1]` (`N: r-1`, `S: r+1`), `c ∈ [0, cols-1]` (`W: c-1`, `E: c+1`), `z ∈ [0, layers-1]` (`z=0` is the floor baseplate, gravity along `-z`).
  - 6 face identifiers: horizontal `"N"`, `"E"`, `"S"`, `"W"`, top `"T"` (from `z+1`), bottom `"B"` (to `z-1`).
  - Horizontal clockwise rotation `rot ∈ {0, 90, 180, 270}` (top-down view: `N → E → S → W → N`).
- **6 Single-Cell (1×1×1) Placeable Block Types (`rot = 0` baseline):**

| `kind` | `rot = 0` Channel Mapping (`entry_face -> exit_face`) | Rotation Semantics | Description |
| :--- | :--- | :--- | :--- |
| `straight` | `W -> E`, `E -> W` | `0/180` E-W, `90/270` N-S | Bidirectional horizontal straight groove |
| `turn` | `N -> E`, `E -> N` | `0:NE`, `90:ES`, `180:SW`, `270:WN` | Bidirectional horizontal 90° curved groove |
| `drop` | `W -> B`, `T -> B` | Side entry rotates with `rot` (`0:W, 90:N, 180:E, 270:S`); `T -> B` always open | Side-entry drop funnel; stacking forms multi-layer vertical shafts |
| `ramp` | `T -> E` | Exit rotates with `rot` (`0:E, 90:S, 180:W, 270:N`) | Catches ball from above and exits horizontally |
| `cross` | `W -> E`, `E -> W`, `N -> S`, `S -> N` | Rotation-invariant (accepts `0/90/180/270`, normalized to `0`) | Dual independent orthogonal channels (overpass/underpass; non-mixing, each traversable) |
| `spacer` | No channels | Rotation-invariant (normalized to `0`) | Solid support block preventing upper blocks from floating |

- **Fixed Non-Removable Elements:**
  - `start`: `{r, c, z, exit_face}` (`exit_face ∈ {N, E, S, W}`), launches the ball with initial `momentum = max_momentum`.
  - `goal`: `{r, c, z, entry_face}` (`entry_face ∈ {N, E, S, W, T}`), ball must enter from the specified `entry_face`.
  - `obstacles`: `list[{r, c, z}]`, solid obstacle blocks (cannot be placed on or entered, but **can serve as support** for blocks directly above at `z+1`).
  - `checkpoints`: `list[{r, c, z}]` (enabled in medium/hard), buildable empty cells marked as mandatory checkpoints; the player must place a valid track block there, and the simulated ball path must pass through every checkpoint before entering `goal`.
  - *Level Invariant:* Given `start`, `goal`, and `obstacles` are themselves all grounded/supported (at `z=0` or supported by fixed `obstacle` / `start` / `goal` below).
- **Physical Support & Discrete Ball-Rolling Rules (100% Deterministic):**
  1. **No Floating (Support Rule):** Any placed block at `z > 0` at `(r, c, z)` must have `(r, c, z - 1)` occupied by `start`, `goal`, `obstacle`, or another placed block. `place_blocks` and `remove_blocks` atomically validate support, bounds, non-overlap, and inventory limits **after applying the entire batch**; any violation rolls back the whole batch (`valid=False, steps_delta=0`).
  2. **Momentum & Gravity Transitions:**
     - The ball starts inside `start` with initial `momentum = max_momentum`.
     - **Initial launch and all horizontal cell transitions** (`exit_face ∈ {N, E, S, W}`) follow a single unified rule: require `momentum >= 1` (otherwise stop at the current cell's exit with `out_of_momentum`), enter the opposite `entry_face` of the adjacent cell, and decrement `momentum -= 1`. Thus, upon entering the first adjacent cell from `start`, remaining momentum is **`max_momentum - 1`** (identical to exiting a `ramp` horizontally).
     - **Vertical drop** (`exit_face == "B"`): costs 0 momentum (can drop from `drop` even at `momentum == 0`), enters `"T"` of `(r, c, z - 1)`, and **restores full momentum `momentum = max_momentum`**.
     - Upon reaching `goal`: check `entry_face == goal.entry_face` (otherwise `wrong_goal_face`) and that all `checkpoints` were visited (otherwise `missing_checkpoints`); if all satisfied, **win (`TerminalReason.SOLVED`)**.
     - Other failure reasons: `out_of_bounds` (exiting grid or hitting floor below `z=0`), `empty_cell` (rolling into empty space), `hit_obstacle` (hitting an obstacle or exterior wall of `start`), `blocked_face` (entering a closed face of a block without a matching channel).
  3. **Mathematical Proof of Finite Termination:** Every horizontal transition keeps `z` unchanged and strictly decreases `momentum`; every vertical drop strictly decreases `z` (`z >= 0`). Thus the lexicographic pair `(z, momentum)` **strictly decreases at every step**, making infinite loops impossible; total transitions are strictly bounded by `layers * (max_momentum + 1) - 1`.
- **Three-Tier Specs & Default Limits [Designer Proposal, revised per review for `cross` momentum reachability]:**

  > *Mathematical Note:* A single ball traversing the same `cross` orthogonally on the same layer requires at least 6 horizontal transitions (1 entry + 4 for shortest `Z²` loop + 1 exit), so `hard` sets `max_momentum = 7` (1-step buffer, guaranteeing `cross` dual-traversal reachability and strict finite termination).

| Tier | Grid `(rows, cols, layers)` | `max_momentum` | Checkpoints | Extra Decoy Inventory | Min Path Drop Layers | `primary` Range | `max_tool_calls` / `max_steps` / `max_batch_size` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `easy` | `4×4×3` | `3` | `0` | `0` (exact inventory, no `cross`) | `2` (`z=2 → 0`) | `1000–1999` | `30 / 120 / 24` |
| `medium` | `5×5×4` | `4` | `1–2` | `0–1` | `3` (`z=3 → 0`) | `2000–2999` | `50 / 220 / 36` |
| `hard` | `6×6×5` | `7` | `2–3` | `1–2` (at least 1 genuine `cross` dual-channel traversal per puzzle) | `4` (`z=4 → 0`) | `3000–3999` | `80 / 340 / 48` |

- **`payload` Structure [Designer Proposal]:**
  ```json
  {
    "rows": 4,
    "cols": 4,
    "layers": 3,
    "max_momentum": 3,
    "start": {"r": 0, "c": 0, "z": 2, "exit_face": "E"},
    "goal": {"r": 3, "c": 3, "z": 0, "entry_face": "W"},
    "obstacles": [{"r": 0, "c": 0, "z": 0}, {"r": 0, "c": 0, "z": 1}, ...],
    "checkpoints": [{"r": 1, "c": 2, "z": 1}],
    "inventory": {"straight": 2, "turn": 2, "drop": 2, "ramp": 2, "cross": 0, "spacer": 3}
  }
  ```
- **Generator (Reverse/Randomized Path Construction):**
  - Place `start` at `z = layers - 1` (with supporting `obstacles` directly below at `z = 0..layers-2`).
  - Use randomized backtracking along strictly decreasing `(z, momentum)` to construct a valid 3D track to `goal` at `z = 0`:
    - Avoid placing `drop` / `ramp` / track cells under each other in ways that break support or occupy `start`'s support pillar; allow `cross` to intersect orthogonally on the same layer (`hard` tier requires at least 1 genuine `cross` dual-channel traversal or significant turns + multi-layer bends).
    - Automatically fill minimal `spacer` support blocks beneath all floating track cells (without overwriting path cells).
    - Randomly add supported `obstacles` in non-path empty cells to block obvious direct shortcuts.
    - Sample `checkpoints` from player track cells (medium/hard tiers).
    - Tally exact inventory (hard tier may add `1–2` redundant decoy blocks).
    - Verify empty board `simulate` fails, `witness` (`place_blocks` + `simulate`) succeeds, and all fixed elements are grounded.
  - `verify_puzzle()`: checks grid bounds, fixed-element support, non-negative inventory, `puzzle_hash`, empty-board failure, and `witness` victory; returns `unique=None` (multi-solution constructive puzzle, consistent with `bridge_lab` / `sokoban`).
- **Tool Interface [Designer Proposal]:**
  - `place_blocks(blocks: list[{r: int, c: int, z: int, kind: str, rot?: int}])`: batch place or replace in-place (in-place replacement refunds old block to inventory before deducting new block, atomically validating support / inventory / no fixed-cell overwrite / no duplicate coordinates); `rot` defaults to `0`, `steps_delta = len(actually changed cells)`.
  - `remove_blocks(cells: list[{r: int, c: int, z: int}])`: batch remove player-placed blocks, atomically validating no remaining blocks float afterward; `steps_delta = len(actually removed cells)`.
  - `simulate()`: runs deterministic ball-rolling simulation (no parameters, `steps_delta = 1`). Returns full step-by-step trace, final outcome (success or specific failure reason + stop coords/face/remaining momentum + checkpoint hit status), and generates multi-frame snapshots with ball position in `StepOutcome.frames` (strictly downsampled to `<= 32` frames to match `_MAX_RECENT_FRAMES = 32` in `display/_state.py`, always preserving start, all turn/drop/ramp/cross/checkpoint key nodes, and terminal state); returns `TerminalReason.SOLVED` on success.
  - `clear_board()`: clears all player-placed blocks in-game and restores inventory (`chance_reset=False`), `steps_delta = 1` (`0` if already empty).
- **ASCII / Text Rendering [Designer Proposal]:**
  - Print aligned 2D grids layer by layer from top to bottom (`z = layers-1` down to `z = 0`), using unambiguous 3-char codes: `S>E` (start & exit), `G<W` (goal & entry), `OBS` (obstacle), `ST-`/`ST|` (straight), `TNE`/`TES`/`TSW`/`TWN` (turn), `DWv`/`DNv`/`DEv`/`DSv` (drop & entry), `RvE`/`RvS`/`RvW`/`RvN` (ramp & exit), `CRS` (cross), `SPC` (spacer), `(*)` (unfilled checkpoint), ` . ` (empty).
  - Include remaining inventory summary, checkpoint status, and latest `simulate` trace summary.
- **Snapshot (`schema_version: 1`, `game_id: "marble_run"`):**
  - `state`: `{rows, cols, layers, max_momentum, start, goal, obstacles, checkpoints, blocks: [{r, c, z, kind, rot}], inventory_remaining, last_sim: {ok, reason, checkpoints_hit, path: [{r, c, z, entry_face, exit_face, momentum}]} | null, ball_pos: {x, y, z, progress} | null}`
  - `meta`: `{placed_count, remaining_total, checkpoints_total, checkpoints_hit, sim_count, total_steps, solved}`
  - `anim_hint`: `{type: "idle"|"place"|"remove"|"simulate"|"clear_board"|"solved", changed?: [{r, c, z}], sim_path?: [...]}`
- **Three.js 3D Scene (`web/src/scenes/marble_run.ts`):**
  - Light oak/slate grid baseplate with row/col coordinate ticks; obstacles as matte dark-grey stone pillars; player blocks as translucent or warm natural-wood rounded blocks (`createRoundedBoxGeometry`) with clearly carved grooves on top and sides (`straight` groove, `turn` 90° arc groove, `drop` recessed funnel hole + entry arrow, `ramp` curved exit chute, `cross` top groove + orthogonal internal tunnel, `spacer` plain wood block); checkpoints as floating glowing gold rings; start as cyan launch gate, goal as emerald catch slot; during `simulate`, a high-gloss chrome sphere rolls and drops smoothly along the `sim_path` 3D spline/polyline, bouncing/highlighting at failure points or flashing upon entering the goal.
- **Anonymization Forbidden Terms:** Prompts call it `game19`, using `sphere` / `ball`, `track block`, `voxel`; **strictly forbid** `marble`, `marble run`, `cuboro`, `gravity maze`, `thinkfun`, `cube` (avoiding hitting the existing `\bcube\b` check), and localized Chinese names.

---

## 6. Change List & File Impact

### New Files
- `src/puregamebench/games/kakuro/{__init__,engine,generator,render,plugin}.py`
- `src/puregamebench/games/yinyang/{__init__,engine,generator,render,plugin}.py`
- `src/puregamebench/games/marble_run/{__init__,engine,generator,render,plugin}.py`
- `suites/official/{kakuro,yinyang,marble_run}.json`
- `web/src/scenes/{kakuro,yinyang,marble_run}.ts`
- `tests/games/test_{kakuro,yinyang,marble_run}.py`
- `web/src/scenes/__tests__/phase5Scenes.test.ts`

### Modified Files
- `src/puregamebench/core/protocol.py`: `OPT_IN_ONLY_GAMES` (4→7), `GAME_PROMPT_CODES` (+`game17..19`), `HISTORICAL_OFFICIAL_MANIFEST_GAMES` (`"v1.0"` 16-game mapping) and `__init__.py` exports (if needed).
- `src/puregamebench/cli.py`: default official `suite_version` changed to `"v1.1"`; `_load_official_manifest_games()` merges historical `"v1.0"` 16-game mapping.
- `suites/official/manifest.json`: bumped to `v1.1` (19 games / 513 puzzles, zero `file_hash` changes on the 16 old entries).
- `web/src/scenes/registry.ts` + rebuild `web/dist/`.
- `pyproject.toml`: `description` updated to `19 games (12 core + 7 opt-in)`.
- `tests/games/contract.py`: line 260 expanded to `assert meta.phase in (1, 2, 3, 4, 5)`.
- `tests/games/test_all_games_registry.py`: upgraded to 19 games / 513 puzzles / `v1.1` / 7 opt-in / 12 default core (324 puzzles, max `810.0`), expanded anonymized forbidden-word regex, added SHA-256 immutability check for the 16 original official JSONs.
- `tests/core/test_display_exporter_cli.py`: updated `19` assertions, added checks verifying historical `v1.0` single-puzzle stays `1/16` partial, historical `v1.0` 16-puzzle stays `16/16` complete, and `v1.1` `v2.0` requires 12 core games.
- `web/src/scenes/__tests__/phase4Scenes.test.ts` (update if an exact-16 scene list assertion exists).
- `README.md`, `docs/game-specs.md`, `docs/architecture.md`.

---

## 7. Verification Strategy

1. **Game Unit Tests & Brute-Force Cross-Validation:** `test_kakuro.py`, `test_yinyang.py`, `test_marble_run.py` all run `assert_plugin_contract()`; `kakuro` and `yinyang` are compared against brute-force enumeration on small boards to ensure 100% solver soundness; `marble_run` covers all 6 block types × 4 rotations, atomic support rollback, momentum depletion/refill, missed checkpoints, `cross` dual-channel traversal, and multi-frame simulation.
2. **Official Suite Verification:** `.venv/bin/pgb verify-suite --suite official` outputs `19 game(s), 513 puzzles OK`; check `git diff suites/official/` to confirm zero changes to the 16 old JSON files.
3. **Cross-Stack & Historical Compatibility Tests:** `.venv/bin/pytest -q` all green (including anonymized prompt leak scan across all 513 puzzles + `v1.0` 16-game historical leaderboard compatibility tests); `npm test` and `npm run build` under `web/` all green.
4. **Non-Destructive Check on Local Historical DB:** Run read-only `pgb leaderboard show --suite official --json` against existing `data/benchmark.db`, confirming existing `v1.0` 16-game complete records remain in `leaderboard` (`16/16`) rather than being downgraded to `partial_leaderboard`.
5. **Real LLM Easiest-Level Smoke Verification (User-Specified):** In an isolated scratch `--data-dir`, run 1 episode each of `kakuro-easy-01`, `yinyang-easy-01`, `marble_run-easy-01` using `deepseek-flash`, verifying tool call parsing, rule feedback, win/loss judgment, replay JSON completeness, and zero name leaks in `messages`/`tools`/`feedback` sent to the model (without polluting `data/benchmark.db`).
6. **Secret Scan & Doc Check:** Run secret scan before committing to ensure no sensitive data; verify `README.md` 19-game table matches `GAME_PROMPT_CODES` / `OPT_IN_ONLY_GAMES` exactly; show `git diff --stat` and commit summary locally for user confirmation before pushing.

---

## 8. Details Left to the Builder

- Specific weighting coefficients for `difficulty_metrics["primary"]` within each thousand-range bucket for the 3 games (as long as they fall strictly within `1000–1999` / `2000–2999` / `3000–3999` and reflect genuine difficulty progression).
- Internal retry counts, heuristic clue-digging step sizes, and deterministic seed derivation details in `kakuro` / `yinyang` generators (as long as single-puzzle generation is well below the timeout limit and strictly passes `count_solutions(limit=2) == 1`).
- In `hard` tier of `marble_run`, a full trace can have up to `5 * 8 - 1 = 39` transitions (40 nodes including start); when `simulate()` frames exceed 32, prioritize preserving start, every `turn`/`drop`/`ramp`/`cross`/checkpoint node, and end, uniformly thinning intermediate `straight` frames to `<= 32`.
- Specific color hex codes, lighting tweaks, camera preset angles, and material roughness for the 3 Three.js scenes (reusing existing `engine3d/primitives.ts` and `canvasUtils.ts`).
- Rich terminal color schemes for `render_rich()` in the 3 games.

---

## 9. References

- `https://github.com/Nurgak/Endless-Marble-Run` (MIT — 3D modular block ball-rolling simulation concept reference)
- `https://github.com/jamescarruthers/marble_run` (no License — referenced only for public socket-matching ideas; no code reused)
- `https://github.com/robx/pzprjs` (MIT — Yin-Yang rules and validation reference)
- `https://github.com/DingYibin/puzzle-yin-yang` (no License — inspected only to confirm it is a scraping solver; no code reused)
- `https://github.com/sen-ltd/kakuro` (MIT — Kakuro constraint propagation and unique-solution ideas reference)
- `https://github.com/SKR-35/Kakuro-Generator` (Apache-2.0 — Kakuro difficulty and deterministic generation ideas reference)
