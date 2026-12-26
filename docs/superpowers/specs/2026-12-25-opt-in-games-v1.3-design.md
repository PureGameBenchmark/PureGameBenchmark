# Design Document: Adding 3 Opt-In Games (`atomix`, `rush_hour`, `baba_is_you`) — Official Suite `v1.3`

- **Date:** 2026-12-25
- **Status:** Approved via `/grill-with-docs` (Rounds 1–2 settled; ready for implementation confirmation)
- **Baseline:** `official v1.2` (19 games `game1`–`game19` / 12 default core + 7 opt-in / 5 puzzles per tier = 285 total)
- **Target:** `official v1.3` (22 games `game1`–`game22` / 12 default core + 10 opt-in / 5 puzzles per tier = 330 total)
- **Related Domain Docs:** [`GLOSSARY.md`](../../../GLOSSARY.md), [`ADR-0001`](../../adr/0001-clean-room-stdlib-game-engines.md), [`ADR-0002`](../../adr/0002-baba-word-block-anonymization.md), [`ADR-0003`](../../adr/0003-rush-hour-8x8-high-baseline.md)

---

## 1. Intent & Reference Audit

Expand PureGameBenchmark with three distinct spatial and meta-rule reasoning benchmarks placed in the **opt-in pool (`OPT_IN_ONLY_GAMES`)**, leaving the existing 12-game default core leaderboard (`180` puzzles, `v2.0` max score `450.0`) and all 19 existing frozen official puzzle JSON files untouched.

| Game | Reference Repository | Audit Finding | Implementation Decision |
| :--- | :--- | :--- | :--- |
| **Atomix** | `mig0/puzzle-dungeon` | **GPLv3+**, Python/Pygame; includes classic Atomix (slide-until-obstacle molecular assembly) + hidden-number bonus levels | Clean-room pure-Python **`atomix`** (`game20`), classic directional-bond sliding assembly (no bonus guessing mode) |
| **Rush Hour** | `EnvCommons/rush_hour` | **No license**, wraps `textarena` `RushHour-v0` with 6×6 grid & single-cell `+/-` moves | Clean-room pure-Python **`rush_hour`** (`game21`), **8×8** board across all tiers, whole-slide step counting |
| **Baba Is You** | `nacloos/baba-is-ai` | **MIT**, Gym/NumPy env with 5 objects, 9 properties, 3 rule templates | Clean-room pure-Python **`baba_is_you`** (`game22`), `NOUN IS PROP` + `NOUN IS NOUN` + 7 core properties, `BABA -> AGENT` anonymization |

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. Implement three complete `GamePlugin` / `GameInstance` packages under `src/puregamebench/games/{atomix,rush_hour,baba_is_you}/{__init__,engine,generator,render,plugin}.py` (`phase = 6`, `rules_version = "1.0"`, `version = "1.0.0"`, `has_hidden_state = False`).
2. Add all three games to `OPT_IN_ONLY_GAMES` (10 total) and append `game20`–`game22` to `GAME_PROMPT_CODES` without modifying `game1`–`game19`.
3. Generate and freeze `suites/official/{atomix,rush_hour,baba_is_you}.json` (5 `easy` + 5 `medium` + 5 `hard` = 15 puzzles/game, +45 puzzles total), bump `OFFICIAL_SUITE_VERSION` and `suites/official/manifest.json` to **`v1.3`** (22 games / 330 puzzles), preserve `v1.2` (19 games) in `HISTORICAL_OFFICIAL_MANIFEST_GAMES`, and keep all 19 existing official JSON files byte-for-byte identical.
4. Provide deterministic `--seed` generators with exact BFS/A* optimal-path verification, executable `witness.tool_calls`, `deadline_mono` timeout checks, and strictly non-overlapping `difficulty_metrics["primary"]` bands across `easy`/`medium`/`hard`.
5. Build dedicated Three.js 3D scenes (`web/src/scenes/{atomix,rush_hour,baba_is_you}.ts`), register them in `web/src/scenes/registry.ts`, add frontend tests, and rebuild `web/dist/`.
6. Enforce zero name leakage in LLM-facing prompts, tools, ASCII boards, and runtime feedback (`test_all_games_registry.py` updated to 22 games + forbidden regex covering `atomix`, `rush hour`, `baba`, etc.).
7. Update `README.md`, `README.zh.md`, `docs/game-specs.md`, and `docs/architecture.md` in sync.

### Non-Goals
- Do not modify `cli/` (relies on dynamic `GameRegistry` & `OPT_IN_ONLY_GAMES` discovery).
- Do not alter any of the existing 19 games' engines, prompts, 3D scenes, or frozen official JSON files.
- Do not add any external Python or npm dependencies (`textarena`, `gym`, `numpy`, etc.).
- Do not implement `baba-is-ai`'s `COLOR` adjective rules or `MOVE`/`PULL` properties in v1, nor `puzzle-dungeon`'s hidden-number Atomix bonus mode.
- Do not run full real-LLM benchmarks automatically; any real-LLM smoke check must strictly follow the single-easiest-level (`easy-01`) + `deepseek` constraint in an isolated scratch `--data-dir`.

### Anti-Goals
- Never copy GPLv3+ or unlicensed code/maps from reference repositories.
- Never publish unverified or trivially solvable puzzles (every puzzle must have a solver-verified shortest optimal path strictly inside its tier band and a replayable `witness`).
- Never leak `atomix`, `molecule`, `water`, `ethanol`, `rush hour`, `traffic`, `baba`, or `puzzle.id` to evaluated LLMs.

---

## 3. Platform & Shared Protocol Changes

1. **`src/puregamebench/core/protocol.py`**:
   - Bump `OFFICIAL_SUITE_VERSION = "v1.3"`.
   - Expand `OPT_IN_ONLY_GAMES` to 10 games: add `"atomix"`, `"rush_hour"`, `"baba_is_you"`.
   - Append to `GAME_PROMPT_CODES`:
     - `"atomix": "game20"`
     - `"rush_hour": "game21"`
     - `"baba_is_you": "game22"`
   - Add `ORIGINAL_V1_2_GAMES = ORIGINAL_V1_1_GAMES` (19 games) and register `"v1.2": ORIGINAL_V1_2_GAMES` in `HISTORICAL_OFFICIAL_MANIFEST_GAMES`.
2. **Contract & Registry Tests**:
   - Relax `tests/games/contract.py` phase check to `meta.phase in (1, 2, 3, 4, 5, 6)`.
   - Update `tests/games/test_all_games_registry.py` for 22 games, `v1.3` manifest immutability lock (preserving all 19 existing SHA-256 hashes + adding the 3 new hashes), extend global `_FORBIDDEN_PROMPT_NAME_RE` with `atomix`, `molecules?`, `rush[\s_-]*hour`, `baba[\s_-]*is[\s_-]*you`, `\bbaba\b`, `hempuli`, and add game-scoped prompt checks on `atomix` (`\batoms?\b`, `chemical`, `water`, `ethanol`) and `rush_hour` (`\btraffic\b`, `\bparking\b`, `red\s*car`, `\bcars?\b`, `\btrucks?\b`).
3. **Shared Conventions**:
   - Uniform English LLM prompts; `fixed_initial_context() == True`; 0-indexed `(r, c)` coordinates with `(0, 0)` at top-left; `max_duration_sec = 600`; `max_empty_retries = 3`.
   - Snapshot protocol `schema_version = 1` with keys `schema_version`, `game_id`, `state`, `meta`, `anim_hint` (strict JSON, `allow_nan=False`).

---

## 4. Detailed Game Specifications

### 4.1 `atomix` (`game20` — Directional Sliding Assembly, Spatial Planning, Opt-In)

- **Core Rules**:
  - Board is `rows × cols` with walls (`#`), empty floor (`.`), and numbered movable **Atom Pieces** (`P1`, `P2`, ...).
  - Each **Atom Piece** has a neutral symbol/type (`A`, `B`, `C`, `D`) and a fixed directional **Bond Connector** bitmask subset of `{N, E, S, W}` (e.g., `A[E,S]`, `B[N,W]`).
  - Pushing a piece in cardinal direction `U/D/L/R` slides it continuously until stopped by a wall or another piece.
  - **Win Condition**: All pieces simultaneously match the **Target Assembly** at some translation `(dr, dc)` anywhere on the board, with fixed orientation (no 90° rotation). Pieces sharing the exact same `(type, bond_mask)` are interchangeable.
- **Tier Specs & Budgets**:

| Tier | Board Size | Pieces | Target Shape | Optimal Slides (`primary`) | Budget (`time / calls / steps / batch / chances`) |
| :--- | :--- | :---: | :--- | :---: | :--- |
| `easy` | `7×7`–`8×8` | 3–4 | Linear / L-branch | `6–12` | `600s / 60 / 80 / 20 / 3` |
| `medium` | `8×8`–`9×9` | 5–6 | Branched / T-cross | `14–24` | `600s / 90 / 140 / 20 / 3` |
| `hard` | `9×9`–`10×10` | 7–8 | Ring / multi-branch | `26–45` | `600s / 140 / 220 / 20 / 3` |

- **Payload Structure**:
  ```json
  {
    "rows": 8,
    "cols": 8,
    "walls": ["########", "#......#", "..."],
    "pieces": [{"id": "P1", "kind": "A", "bonds": "EW", "r": 1, "c": 2}],
    "target": [{"kind": "A", "bonds": "EW", "dr": 0, "dc": 1}]
  }
  ```
- **Tools**:
  - `slide(moves)`: `moves: [{piece: str, dir: "U"|"D"|"L"|"R"}]` (1..20 sequential slides). Each slide moving `>=1` cell counts as `1` step; a blocked (0-distance) slide consumes `0` steps, stops the remaining batch immediately, preserves any prior executed slides in the batch (`steps_delta` = executed slides; entire `snapshot()` unchanged if `0` slides executed), and returns `valid=False` with blocked reason. Stops immediately on `SOLVED`.
  - `restart()`: abandons the current **Chance** (`chance_reset=True`) and resets all pieces to their initial positions. Exhausting 3 chances (including per-**Chance** step-budget exhaustion) terminates with `out_of_chances`.
- **Solver & Generator**:
  - Construct a valid connected target graph of `k` nodes (`(kind, bonds)` reciprocally consistent across every adjacent edge: `d in u.bonds` iff neighbor `v` exists in `d` and `opp(d) in v.bonds`).
  - Build a chambered walled room (`~14–22` open floor cells) with internal stopper pillars, canonicalize states by sorting positions within each `(kind, bonds)` equivalence class, and run **multi-source reverse BFS** from all valid floor translations of the **Target Assembly** (bounded by a deterministic state cap; candidate pools sorted by canonical key before RNG choice; `deadline_mono` aborts only via `TimeoutError` without skipping candidates) so layer depth gives exact shortest slide count strictly inside the tier band and directly yields the chunked (`<=20`/call) optimal `witness`. `verify_puzzle` confirms optimality via exact forward canonical BFS.
- **ASCII Rendering**:
  - Board grid showing `#`, `.`, and 2-char piece IDs (`P1`, `P2`, ...), accompanied by a compact piece legend (`P1: A[E,W] at (1,2)`) and the **Target Assembly** diagram showing relative `(dr, dc)` positions and bond connections (e.g., `B[E]-A[W,E]-B[W]`).
- **Snapshot & 3D Scene (`web/src/scenes/atomix.ts`)**:
  - Snapshot `state`: `{rows, cols, walls, pieces: [{id, kind, bonds, r, c}], target, matched_count, total_pieces}`; `anim_hint`: `{type: "idle"|"slide"|"restart"|"solved", path?: [{id, from, to}]}`.
  - 3D Scene: Dark laboratory tile base with beveled stone walls; pieces rendered as glossy color-coded molecular spheres (`A`=coral, `B`=cyan, `C`=amber, `D`=emerald) with metallic cylindrical bond stubs pointing in `N/E/S/W`, plus a holographic corner preview plaque of the target assembly and smooth sliding interpolation along the moved path.

---

### 4.2 `rush_hour` (`game21` — 8×8 Axis-Locked Sliding Vehicles, Spatial Search, Opt-In)

- **Core Rules**:
  - Fixed **8×8** board (`r` 0..7, `c` 0..7) with no static walls.
  - All pieces are axis-locked **Vehicles** of size `1×2` (length 2) or `1×3` (length 3): horizontal vehicles (`"H"`) slide only `L` / `R`; vertical vehicles (`"V"`) slide only `U` / `D`.
  - Unique **Target Vehicle** `'X'` is a horizontal `1×2` vehicle on the **Exit Lane** (`r = 3`).
  - **Win Condition**: `'X'` reaches `(3, 6)` (occupying `(3, 6)` and `(3, 7)` flush with the right-side exit).
- **Tier Specs & Budgets**:

| Tier | Board Size | Vehicles | Optimal Slide Moves (`primary`) | Budget (`time / calls / steps / batch / chances`) |
| :--- | :--- | :---: | :---: | :--- |
| `easy` | `8×8` | `10–13` | `14–22` | `600s / 60 / 90 / 20 / 1` |
| `medium` | `8×8` | `13–16` | `25–38` | `600s / 100 / 160 / 20 / 1` |
| `hard` | `8×8` | `15–19` | `42–70` | `600s / 160 / 280 / 20 / 1` |

- **Payload Structure**:
  ```json
  {
    "rows": 8,
    "cols": 8,
    "exit_row": 3,
    "vehicles": [
      {"id": "X", "r": 3, "c": 1, "length": 2, "orient": "H"},
      {"id": "A", "r": 0, "c": 3, "length": 3, "orient": "V"}
    ]
  }
  ```
- **Tools**:
  - `move(moves)`: `moves: [{piece: str, dir: "U"|"D"|"L"|"R", steps?: int}]` (1..20 sequential slide items; `steps >= 1`, default `1`).
  - **Step Counting**: **1 valid multi-cell Slide Move = 1 step** (regardless of `steps = k`; batch execution caps to `min(len(moves), budget.remaining_steps)`). Static off-axis directions (`H` not in `L/R`, `V` not in `U/D`) reject the entire call upfront (`valid=False, steps_delta=0`, zero snapshot change). Dynamic out-of-bounds or overlapping/jump-over paths reject that slide mid-batch without mutating the vehicle and stop the remaining batch early (`valid=False`, preserving prior valid moves in `steps_delta`).
  - No `restart` tool (`max_chances = 1`; state space is 100% reversible).
- **Solver & Generator**:
  - Compact tuple-of-offsets state representation (each vehicle stores only its single 1D coordinate along its fixed axis, making 8×8 BFS extremely fast).
  - Generator samples solved 8×8 vehicle layouts (`'X'` at `(3, 6)` with cross-blocking traffic) and enumerates the connected component up to a deterministic state cap (`deadline_mono` aborts only via `TimeoutError`); if the cap is reached before closure, the layout is discarded and resampled. On a fully closed component, a single **multi-source whole-slide BFS** seeded with all component states satisfying `X.c == 6` gives every state's exact shortest slide distance in one pass (sampling from sorted canonical candidates); `verify_puzzle` runs exact forward whole-slide BFS from `payload` to `X.c == 6`.
- **ASCII Rendering**:
  - 8×8 grid with `r0..r7` / `c0..c7` headers, vehicle ID letters (`X`, `A`..`S`), `.` for empty cells, and `=> EXIT` marker to the right of `r3`, plus a compact vehicle orientation/length summary (`X(H,2)`, `A(V,3)`, ...).
- **Snapshot & 3D Scene (`web/src/scenes/rush_hour.ts`)**:
  - Snapshot `state`: `{rows: 8, cols: 8, exit_row: 3, vehicles: [{id, r, c, length, orient}]}`; `anim_hint`: `{type: "idle"|"move"|"solved", moves?: [{id, from, to}]}`.
  - 3D Scene: Asphalt 8×8 grid lot with raised curb border and illuminated exit gate on row 3 east edge; `'X'` rendered as a glossy crimson sports vehicle, blocking `1×2` cars and `1×3` trucks in high-contrast matte/metallic colors with crisp top ID labels (`CanvasTexture`) and smooth axis-locked slide animations.

---

### 4.3 `baba_is_you` (`game22` — Dynamic Rule-Manipulation Puzzle, Meta-Reasoning, Opt-In)

- **Core Rules**:
  - Grid of `rows × cols` cells; each cell holds an ordered stack of **Entities** and/or **Word Blocks**.
  - **Vocabulary (LLM-Facing, Anonymized)**:
    - Nouns (7): `AGENT`, `WALL`, `ROCK`, `KEY`, `DOOR`, `FLAG`, `LAVA`.
    - Connector (1): `IS`.
    - Properties (7): `YOU`, `WIN`, `STOP`, `PUSH`, `DEFEAT`, `OPEN`, `SHUT`.
  - **Rule Parsing**: Before start and after every step, scan every contiguous 3-cell horizontal (left-to-right) and vertical (top-to-bottom) triple of **Word Blocks**:
    - `NOUN IS PROP`: grants `PROP` to all **Entities** of `NOUN`.
    - `NOUN_A IS NOUN_B`: triggers a **Rule Transformation** converting all `NOUN_A` entities into `NOUN_B`, **unless** `NOUN_A IS NOUN_A` (**Reflexive Lock**) is simultaneously active.
    - All **Word Blocks** are implicitly `PUSH` and cannot be transformed or destroyed.
  - **Movement & Interaction Semantics**:
    - One directional step (`U/D/L/R`) moves all active `YOU` entities simultaneously (processed in deterministic directional order so adjacent `YOU` entities move smoothly without self-blocking).
    - Pushing enters a chain of `PUSH` objects/word blocks as long as the destination cell is in-bounds and not blocked by a `STOP` (non-`PUSH`) entity — **exception**: if the moving/pushed object is `OPEN` and the destination holds a `SHUT` entity (or vice versa), one `OPEN` and one `SHUT` entity form a **Consumable Pair** and both are removed (bypassing `STOP`).
    - Multiple non-`STOP` objects may stack on the same cell.
    - After movement and rule re-parsing:
      1. Apply `NOUN IS NOUN` transformations (respecting **Reflexive Locks**), then re-evaluate rules if needed.
      2. Destroy any `YOU` entity sharing a cell with a `DEFEAT` entity (or any entity that is both `YOU` and `DEFEAT`).
      3. **Win check**: If any surviving `YOU` entity shares a cell with a `WIN` entity (or has both `YOU` and `WIN`), return `TerminalReason.SOLVED`.
      4. **Soft-Lock Reset check**: If zero `YOU` entities remain on the board (all destroyed by `DEFEAT` or no `YOU` rule is active), immediately trigger `chance_reset=True` (consuming 1 **Chance** and resetting the board; exhausting 3 chances terminates with `out_of_chances`).
- **Tier Specs & Budgets**:

| Tier | Grid Size | Archetype Families | Optimal Steps (`primary`) | Budget (`time / calls / steps / batch / chances`) |
| :--- | :--- | :--- | :---: | :--- |
| `easy` | `7×9`–`8×10` | Single-room rule build (`FLAG IS WIN`) or single rule break (`WALL IS STOP`) | `10–18` | `600s / 60 / 120 / 20 / 3` |
| `medium` | `9×11`–`10×12` | Two-room barrier + distractors + `OPEN/SHUT` or `DEFEAT` hazard + rule modification | `20–36` | `600s / 90 / 200 / 20 / 3` |
| `hard` | `10×12`–`12×13` | Multi-stage meta-rules (`NOUN IS NOUN` conversion, `YOU` identity swap across `DEFEAT`, chained dual-rule break & rebuild + distractors) | `38–65` | `600s / 140 / 300 / 20 / 3` |

- **Payload Structure**:
  ```json
  {
    "rows": 8,
    "cols": 10,
    "objects": [
      {"kind": "entity", "name": "AGENT", "r": 3, "c": 2},
      {"kind": "word", "role": "noun", "name": "AGENT", "r": 1, "c": 1},
      {"kind": "word", "role": "is", "name": "IS", "r": 1, "c": 2},
      {"kind": "word", "role": "prop", "name": "YOU", "r": 1, "c": 3}
    ]
  }
  ```
- **Tools**:
  - `move(moves)`: `moves: str` (1..20 chars of `U/D/L/R`). Executes step-by-step; stops early on `SOLVED`, `chance_reset` (zero `YOU` remaining), or step budget exhaustion. (A blocked move against a wall/STOP still counts as 1 step and stops the batch, consistent with `sokoban`.)
  - `restart()`: abandons the current **Chance** (`chance_reset=True`) and resets to initial state.
- **Solver & Generator**:
  - Deterministic parametric archetype generators (multiple distinct puzzle families per tier, randomizing room split positions, wall gaps, noun assignments, entity placements, and distractor word blocks/rules per seed).
  - Exact **BFS shortest-path solver** on canonicalized grid states (sorted `(r, c, kind, role, name)`, deterministic node cap, `deadline_mono` timeout-abort only) verifies: (1) initial state has `you_count >= 1`, is unsolved, and has zero pending step-0 transformations, consumable pairs, or defeats, (2) a valid solution exists with exact shortest step count `d*` strictly inside the disjoint tier band (`10–18` / `20–36` / `38–65`), (3) uniform 3-tier non-triviality check (every optimal path of length `<= d*` alters the **Active Rule** set or triggers an `OPEN/SHUT` **Consumable Pair**), and (4) outputs the chunked (`<=20`/call, flushing immediately after any blocked step) verified optimal `witness`.
- **ASCII Rendering**:
  - Uniform 5-char fixed-width cell grid (space-padded entities ` agt `, ` ### `, ` rck `, ` key `, ` dor `, ` flg `, ` lav `, empty `  .  `; bracketed word blocks `[AGT]`, `[WAL]`, `[RCK]`, `[KEY]`, `[DOR]`, `[FLG]`, `[LAV]`, `[IS ]`, `[YOU]`, `[WIN]`, `[STP]`, `[PSH]`, `[DFT]`, `[OPN]`, `[SHT]`) plus explicit sections below the grid:
    - **Active Rules**: sorted list (e.g., `AGENT IS YOU`, `WALL IS STOP`, `FLAG IS WIN`).
    - **Stacked Cells** (only when any cell holds >1 object): exact list of objects at `(r, c)`.
- **Snapshot & 3D Scene (`web/src/scenes/baba_is_you.ts`)**:
  - Snapshot `state`: `{rows, cols, objects: [...], active_rules: [[s, "IS", t], ...], you_count}`; `anim_hint`: `{type: "idle"|"move"|"restart"|"soft_lock"|"solved", transformed?: [...], consumed?: [...]}`.
  - 3D Scene: Deep slate board; physical entities as distinct 3D tokens (`AGENT` white rounded pawn with eyes, `WALL` dark brick block, `ROCK` ochre boulder, `KEY` golden key prism, `DOOR` bronze gate, `FLAG` emerald pennant, `LAVA` glowing crimson tile); **Word Blocks** as raised beveled scrabble-style tiles with crisp color-coded `CanvasTexture` lettering (nouns cyan, `IS` white, properties amber/gold) that emit a warm highlight rim whenever part of an **Active Rule**.

---

## 5. Verification & Acceptance Plan

1. **Per-Game Unit & Contract Tests**: Add `tests/games/test_atomix.py`, `tests/games/test_rush_hour.py`, and `tests/games/test_baba_is_you.py` covering engine edge cases, deterministic `--seed` generation across all 3 tiers, `witness` replay, `verify_puzzle()`, `StepBudget` enforcement, soft-lock/`chance_reset`, snapshot JSON validity, and shared `assert_game_plugin_contract`.
2. **Cross-Stack Registry & Immutability Tests**: Update `tests/games/test_all_games_registry.py` for 22 games, `v1.3` manifest hashes (confirming all 19 prior JSON hashes remain unchanged), `OPT_IN_ONLY_GAMES` (10 games / 12 core unchanged), and prompt-anonymization regex (zero leaks across all 22 games).
3. **Frontend Build & Scene Tests**: Add `web/src/scenes/__tests__/phase6Scenes.test.ts` + update `web/src/scenes/__tests__/registry.test.ts`; run `npm test` and `npm run build` in `web/` so `web/dist/` is freshly built.
4. **Full Offline Regression**: Run `pytest` across the entire repo (including `cli/tests/` to verify zero regressions without editing `cli/`).
5. **Documentation Parity**: Verify `README.md`, `README.zh.md`, `docs/game-specs.md`, `docs/architecture.md`, `GLOSSARY.md`, and `docs/adr/0001..0003` are 100% consistent with code and frozen `v1.3` manifest.
