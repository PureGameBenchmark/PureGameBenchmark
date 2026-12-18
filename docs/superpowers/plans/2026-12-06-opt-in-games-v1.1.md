# Adding 3 Opt-In Games (`kakuro`, `yinyang`, `marble_run`) and `official v1.1` Implementation Plan

> **For agentic workers:** This plan is authorized by the user for **parallel implementation using `agy-ext-swarm` isolated git worktrees** (Tasks 1–3 are three non-overlapping vertical slices for the three games running concurrently; Task 0 and Tasks 4–6 are completed by the Coordinator in the main workspace for merging, freezing the suite, building, full testing, `deepseek-flash` easiest-level smoke testing, and documentation updates). Use `- [ ]` checkboxes to track progress.

**Goal:** Clean-room implement three new opt-in games—`kakuro` (`game17`), `yinyang` (`game18`), and `marble_run` (`game19`) (Python engine/generator/renderer/plugin + Three.js 3D scene + unit tests), freeze `suites/official` to `v1.1` (19 games / 513 puzzles, zero changes to the 16 existing JSON files), preserve full backward compatibility with the `v1.0` historical leaderboard, and pass the full test suite plus `deepseek-flash` `easy-01` smoke verification.

**Architecture:** First commit the shared protocol and CLI foundation on `main` (Task 0) so that the three parallel `agy-ext-swarm` worktrees each directly have `GAME_PROMPT_CODES`, `OPT_IN_ONLY_GAMES`, and `phase=5` contract support with mutually exclusive file allowlists. After merging, in the main workspace register the Three.js scenes, generate 81 new official puzzles and bump `manifest.json` to `v1.1`, add cross-stack and historical compatibility tests, build `web/dist/`, run isolated-directory `deepseek-flash` `easy-01` smoke tests, and update documentation.

**Tech Stack:** Python 3.11+ (pure stdlib + existing `rich` / `pytest`), TypeScript + Three.js + Vite + `node:test`, `agy-ext-swarm` (`codex` / `claude` isolated worktrees).

**Spec:** `docs/superpowers/specs/2026-12-06-opt-in-games-design.md`

## Global Constraints

- Pure Python stdlib clean-room implementation: zero C/WASM/ReportLab/external puzzle scraping/new third-party dependencies; do not copy code from any unlicensed repository.
- Keep the 16 existing official JSON files (`suites/official/*.json`) byte-for-byte unchanged; SHA-256 hashes must match `v1.0` `manifest.json` exactly.
- `OPT_IN_ONLY_GAMES = frozenset({"bridges", "dominosa", "flip", "sudoku", "kakuro", "yinyang", "marble_run"})` (7 total); default `--games all` remains the 12 core games (324 puzzles, base `648`, `v2.0` max `810.0`).
- Keep `game1`–`game16` in `GAME_PROMPT_CODES` strictly untouched, appending `"kakuro": "game17"`, `"yinyang": "game18"`, `"marble_run": "game19"` at the end.
- All LLM-facing text (`system_prompt`, `initial_message`, `tools`, `render_ascii`, runtime `feedback`) must be in **English**, strictly forbidding true game names, aliases, `puzzle.id`, and forbidden words: `kakuro`, `cross sum`, `yin-yang`, `yinyang`, `shiromaru`, `kuromaru`, `marble`, `marble run`, `cuboro`, `gravity maze`, `thinkfun`, `\bcube\b`, and their localized Japanese/Chinese names.
- All three games must have `meta.phase = 5`, `meta.version = "1.0.0"`, `meta.rules_version = "1.0"`, `meta.has_hidden_state = False`, `max_duration_sec = DEFAULT_TIER_TIMEOUTS[tier]` (`600`), `max_chances = 1`, `max_empty_retries = 3`, `fixed_initial_context() -> True`.
- The in-game board-clearing tool must be named **`clear_board`** (returning `chance_reset=False`, `steps_delta=1` when non-empty and `steps_delta=0` when already empty), never `reset` or `restart`.
- Primary difficulty metric `difficulty_metrics["primary"]` must be strictly tiered: `easy: 1000..1999`, `medium: 2000..2999`, `hard: 3000..3999`; generators must check `deadline_mono` throughout.
- `kakuro` and `yinyang` must strictly verify `count_solutions(limit=2)` has `completed == True and count == 1` (`unique=True`); `marble_run` returns `unique=None`.
- Real LLM smoke testing must **only** run `deepseek-flash` on `easy-01` of each of the 3 new games, writing to an isolated scratch `--data-dir` without polluting `data/benchmark.db`.
- Confirm updating `README.md` for every change; run secret scanning before committing; show local diff and commands for explicit user confirmation before pushing.

## Review Focus

1. **Atomic Rejection of Booleans and Duplicate Coordinates:** In Python, `isinstance(True, int)` is `True`; when `set_cells` / `place_blocks` / `remove_blocks` receive `bool` coordinates/values, out-of-bounds indices, edits to non-editable cells (dark/clue/fixed cells), or duplicate coordinates in the same batch, the entire batch must be atomically rejected (`valid=False, steps_delta=0`) without mutating state.
2. **Solver Soundness with Zero False Negatives:** `kakuro` bitmask sum-combination propagation and `yinyang` 4 propagation rules (2×2 three-of-a-kind, 2×2 checkerboard ban, at most 2 color transitions on outer boundary, single connectivity & articulation-point forcing) must be cross-validated against naive brute-force enumeration on random small boards with identical solution counts.
3. **`marble_run` Momentum and Support Boundaries:** The initial step out of `start` must deduct 1 momentum (entering the first cell with `max_momentum - 1`); `hard` tier `max_momentum = 7` must include at least 1 genuine `cross` dual-channel orthogonal traversal; `place_blocks` supports out-of-order stacking within a batch and in-place replacement with inventory refund; `remove_blocks` forbids removing supporting blocks below (unless upper blocks are removed in the same batch); `simulate()` frame list is strictly `<= 32` frames and preserves key nodes.
4. **`clear_board()` and Anonymization Leak Prevention:** `clear_board()` under `max_chances=1` returns `chance_reset=False` without triggering `OUT_OF_CHANCES`; all 513 puzzles' `system_prompt` / `initial_message` / `render_ascii` / `tools` and `easy-01` runtime/invalid/solved feedback have zero name leaks (pay special attention that `marble_run` contains neither `marble` nor `cube`).
5. **Historical `official v1.0` Leaderboard Compatibility:** After bumping to `v1.1`, all 16 original official JSON SHA-256 hashes remain unchanged; `v1.0` single-puzzle records remain `1/16` partial, `v1.0` 16-puzzle completed records remain `16/16` complete (verified read-only against local `data/benchmark.db`); `v1.1` `v2.0` scoring requires the 12 core games (excluding all 7 opt-in games).

---

### Task 0: Shared Protocol, Historical `v1.0` Mapping, and Contract Foundation (Coordinator Main Workspace)

**Files:**
- Modify: `src/puregamebench/core/protocol.py:48-90`
- Modify: `src/puregamebench/core/__init__.py`
- Modify: `src/puregamebench/cli.py:226-242` and `cli.py:731`
- Modify: `tests/games/contract.py:258-262`
- Modify: `pyproject.toml:8`

**Interfaces:**
- Produces:
  - `puregamebench.core.protocol.OPT_IN_ONLY_GAMES: frozenset[str]` (7 items)
  - `puregamebench.core.protocol.GAME_PROMPT_CODES: dict[str, str]` (19 items, `game1`–`game19`)
  - `puregamebench.core.protocol.ORIGINAL_V1_0_GAMES: frozenset[str]` (original 16 games)
  - `puregamebench.core.protocol.HISTORICAL_OFFICIAL_MANIFEST_GAMES: dict[str, frozenset[str]]` (`{"v1.0": ORIGINAL_V1_0_GAMES}`)
  - `puregamebench.core.protocol.game_prompt_code(game_id: str) -> str`
  - `tests/games/contract.py::assert_plugin_contract` allowing `meta.phase in (1, 2, 3, 4, 5)`

- [ ] **Step 1: Update `protocol.py` and `core/__init__.py`**
  - Expand `OPT_IN_ONLY_GAMES` to include `"kakuro"`, `"yinyang"`, `"marble_run"`.
  - Append `"kakuro": "game17"`, `"yinyang": "game18"`, `"marble_run": "game19"` at the end of `GAME_PROMPT_CODES` (`game1`–`game16` unchanged).
  - Define `ORIGINAL_V1_0_GAMES` (original 16 games) and `HISTORICAL_OFFICIAL_MANIFEST_GAMES = {"v1.0": ORIGINAL_V1_0_GAMES}`, and export them in `core/__init__.py`.
- [ ] **Step 2: Update `cli.py`, `contract.py`, `pyproject.toml`**
  - `cli.py:_load_official_manifest_games(paths)` returns `{k: set(v) for k, v in HISTORICAL_OFFICIAL_MANIFEST_GAMES.items()}` merged/overridden by `sv -> set(games)` from on-disk `manifest.json`.
  - `cli.py:731` default official `suite_version` changed to `"v1.1"`.
  - `tests/games/contract.py:260` changed to `assert meta.phase in (1, 2, 3, 4, 5)`.
  - `pyproject.toml:8` changed to `"Pure Python benchmark for multi-turn LLM reasoning across 19 games (12 core + 7 opt-in)"`.
- [ ] **Step 3: Minimal foundation commit (do not run full `test_all_games_registry` yet; update assertions after all 3 games are merged)**
  - Quick sanity check on imports and `game_prompt_code("kakuro") == "game17"`, `"yinyang" -> "game18"`, `"marble_run" -> "game19"`.
  - `git commit -m "feat(core): register game17..game19 opt-in codes and v1.1 manifest compat"`

---

### Task 1: Implement `kakuro` (`game17`) Vertical Slice (Swarm Worker `kakuro`)

**Files (strict `allowed_files`):**
- Create: `src/puregamebench/games/kakuro/__init__.py`
- Create: `src/puregamebench/games/kakuro/engine.py`
- Create: `src/puregamebench/games/kakuro/generator.py`
- Create: `src/puregamebench/games/kakuro/render.py`
- Create: `src/puregamebench/games/kakuro/plugin.py`
- Create: `web/src/scenes/kakuro.ts`
- Create: `tests/games/test_kakuro.py`

**Interfaces:**
- Consumes: `puregamebench.core.protocol.*`, `puregamebench.games._solvers.union_find.UnionFind`, `web/src/engine3d/primitives.ts`, `web/src/scenes/canvasUtils.ts`, `web/src/scenes/registryBase.ts`
- Produces:
  - `KakuroPlugin` + `PLUGIN` / `get_plugin()` (`meta.id = "kakuro"`, `meta.phase = 5`, `meta.category = "logic"`, `meta.rules_version = "1.0"`, `meta.has_hidden_state = False`)
  - Tools: `set_cells(edits: list[{r: int, c: int, value: int}])` (`0..9`), `clear_board()` (`chance_reset=False`)
  - Snapshot: `schema_version=1`, `game_id="kakuro"`, `state={rows, cols, cells, grid, conflicts, satisfied_runs}`, `meta={filled_count, total_white, satisfied_runs, total_runs, conflict_count, total_steps, solved}`, `anim_hint={type, cells?}`
  - Web: `registerScene("kakuro", ...)` + `export function buildKakuroSignature(snapshot: Snapshot): string`

- [ ] **Step 1: Write failing tests in `tests/games/test_kakuro.py`**
  - Cover: `assert_plugin_contract(KakuroPlugin())`; 100% agreement between solver and brute-force enumeration on small boards (`4×4` / `5×5`); atomic batch rejection leaving board unchanged on invalid inputs (`bool` coords/values, out-of-bounds, editing dark/clue cells, duplicate coords in batch, exceeding `max_batch_size` / `remaining_steps`); no-op writes with `steps_delta == 0`; `clear_board()` returning `chance_reset is False` (`steps_delta == 1` when non-empty, `0` when empty); anonymized prompts excluding `kakuro`/`cross sum`/`cube`/`puzzle.id` and containing `game17`.
- [ ] **Step 2: Implement `engine.py`, `generator.py`, `render.py`, `plugin.py`, `__init__.py`**
  - `engine.py`: precompute `SUM_MASKS[(length, total)]`; `KakuroRun` / `SolveResult(count, prop_waves, branches, completed)` / `KakuroGame` / `validate_payload` / `count_solutions(rows, cols, cells, limit=2, node_limit=...)` (bitmask sum-combination fixed-point propagation + MRV backtracking). Strictly check `not isinstance(v, bool) and isinstance(v, int)`.
  - `generator.py`: `KAKURO_TIER_SPECS` (`easy`: `5×5, 6×6` max_len `4` `branches==0`; `medium`: `7×7, 8×8` max_len `5`; `hard`: `9×9, 10×10` max_len `6`); 180° rotationally symmetric/semi-symmetric connected masks (`UnionFind` verifying single connectivity, every white cell belonging to both across & down runs with `2 <= len <= max_run_len`) → randomized MRV filling `1..9` → extract clues → `count_solutions(limit=2)` requiring `completed and count == 1`; strictly tiered `primary` (`1000..1999` / `2000..2999` / `3000..3999`); `_check_deadline(deadline_mono)` throughout; generate batched `set_cells` `witness.tool_calls`.
  - `render.py`: 5-char wide cell ASCII (`#####`, `16\ 7`, `16\--`, `--\ 7`, `  .  `, `  5  `) + compact unsatisfied/conflicting run list below; Rich colored rendering; `build_kakuro_snapshot`.
  - `plugin.py`: English anonymized prompts (`game17`), default limits `easy 40/100/40`, `medium 80/200/60`, `hard 140/320/80`, uniform `600s`.
- [ ] **Step 3: Implement `web/src/scenes/kakuro.ts`**
  - Dark slate base, beveled dark walls, diagonal-split `CanvasTexture` clue blocks (soft green edge glow when satisfied), recessed warm-white ceramic digit cells (pop-up on fill, red glow on conflict), export `buildKakuroSignature`, zero `as any`, complete `dispose()`.
- [ ] **Step 4: Verify and commit branch**
  - `PYTHONPATH="$PWD/src" /Sites/PureGameBenchmark/.venv/bin/pytest tests/games/test_kakuro.py -v` all green.
  - Confirm offline generation time for 9E+9M+9H (27 puzzles) is reasonable (e.g., `< 30s`).
  - `git commit -m "feat(games): add kakuro (game17) opt-in plugin and 3D scene"`

---

### Task 2: Implement `yinyang` (`game18`) Vertical Slice (Swarm Worker `yinyang`)

**Files (strict `allowed_files`):**
- Create: `src/puregamebench/games/yinyang/__init__.py`
- Create: `src/puregamebench/games/yinyang/engine.py`
- Create: `src/puregamebench/games/yinyang/generator.py`
- Create: `src/puregamebench/games/yinyang/render.py`
- Create: `src/puregamebench/games/yinyang/plugin.py`
- Create: `web/src/scenes/yinyang.ts`
- Create: `tests/games/test_yinyang.py`

**Interfaces:**
- Consumes: `puregamebench.core.protocol.*`, `puregamebench.games._solvers.union_find.UnionFind`, `web/src/engine3d/primitives.ts`, `web/src/scenes/registryBase.ts`
- Produces:
  - `YinYangPlugin` + `PLUGIN` / `get_plugin()` (`meta.id = "yinyang"`, `meta.phase = 5`, `meta.category = "logic"`, `meta.rules_version = "1.0"`, `meta.has_hidden_state = False`)
  - Tools: `set_cells(edits: list[{r: int, c: int, color: "W"|"B"|"clear"}])`, `clear_board()` (`chance_reset=False`)
  - Snapshot: `schema_version=1`, `game_id="yinyang"`, `state={rows, cols, givens, grid, violations_2x2, white_components, black_components}`, `meta={given_count, filled_count, empty_count, total_cells, white_count, black_count, violation_count, total_steps, solved}`, `anim_hint={type, cells?}`
  - Web: `registerScene("yinyang", ...)` + `export function buildYinYangSignature(snapshot: Snapshot): string`

- [ ] **Step 1: Write failing tests in `tests/games/test_yinyang.py`**
  - Cover: `assert_plugin_contract(YinYangPlugin())`; cross-validate `count_solutions(limit=2)` against naive brute-force enumeration on `4×4` (≥30 random partial boards) and `5×5` (≥20 random partial boards) with zero false negatives / zero false positives; `2×2` same-color blocks and disconnected boards marked unsolved; atomic batch rejection on invalid inputs (`bool` coords, modifying `givens`, invalid color, duplicate `(r, c)`, exceeding budget); `clear_board()` returning `chance_reset is False`; anonymized prompts excluding `yin-yang`/`yinyang`/`shiromaru`/`kuromaru`/`cube`/`puzzle.id` and containing `game18`.
- [ ] **Step 2: Implement `engine.py`, `generator.py`, `render.py`, `plugin.py`, `__init__.py`**
  - `engine.py`: 4 sound propagation rules to fixed point (2×2 three-of-a-kind, 2×2 diagonal checkerboard ban, at most 2 color transitions clockwise on outer boundary + single-arc forcing, `UnionFind`/BFS single connectivity & articulation-point forcing) + MRV DFS `count_solutions(rows, cols, givens, limit=2, node_limit=...)`; `YinYangGame`, `validate_payload`.
  - `generator.py`: `YINYANG_TIER_SPECS` (`easy`: `6×6` `branches==0` ~42–58% clues; `medium`: `8×8` ~34–50%; `hard`: `10×10` ~28–44%); first construct a full valid board via randomized DFS with propagation, then dig clues in batch + cell-by-cell with bounded `del_node_limit`, finally run high-limit exact `count_solutions(limit=2)` confirming `completed and count == 1`; strictly tiered `primary` (`1000..1999` / `2000..2999` / `3000..3999`); `_check_deadline(deadline_mono)` throughout.
  - `render.py`: `[W]`/`[B]` read-only clues, ` W `/` B ` player stones, ` . ` empty cells, plus white/black component counts and `2×2` violation list; Rich rendering; `build_yinyang_snapshot`.
  - `plugin.py`: English anonymized prompts (`game18`), default limits `easy 40/100/40`, `medium 80/200/60`, `hard 140/320/80`, uniform `600s`.
- [ ] **Step 3: Implement `web/src/scenes/yinyang.ts`**
  - Warm wood frame and matte grey-green board, oblate Go stones (ivory white `W` / obsidian black `B`), thin metal base rings for given clues, bouncy scale animation on placement, red border for `2×2` violations, component indicator lights; export `buildYinYangSignature`, zero `as any`, complete `dispose()`.
- [ ] **Step 4: Verify and commit branch**
  - `PYTHONPATH="$PWD/src" /Sites/PureGameBenchmark/.venv/bin/pytest tests/games/test_yinyang.py -v` all green.
  - Confirm offline generation time for 9E+9M+9H (27 puzzles) is reasonable (e.g., `< 30s`).
  - `git commit -m "feat(games): add yinyang (game18) opt-in plugin and 3D scene"`

---

### Task 3: Implement `marble_run` (`game19`) Vertical Slice (Swarm Worker `marble-run`)

**Files (strict `allowed_files`):**
- Create: `src/puregamebench/games/marble_run/__init__.py`
- Create: `src/puregamebench/games/marble_run/engine.py`
- Create: `src/puregamebench/games/marble_run/generator.py`
- Create: `src/puregamebench/games/marble_run/render.py`
- Create: `src/puregamebench/games/marble_run/plugin.py`
- Create: `web/src/scenes/marble_run.ts`
- Create: `tests/games/test_marble_run.py`

**Interfaces:**
- Consumes: `puregamebench.core.protocol.*`, `web/src/engine3d/primitives.ts`, `web/src/scenes/canvasUtils.ts`, `web/src/scenes/registryBase.ts`
- Produces:
  - `MarbleRunPlugin` + `PLUGIN` / `get_plugin()` (`meta.id = "marble_run"`, `meta.phase = 5`, `meta.category = "spatial"`, `meta.rules_version = "1.0"`, `meta.has_hidden_state = False`)
  - Tools: `place_blocks(blocks: list[{r, c, z, kind, rot?}])`, `remove_blocks(cells: list[{r, c, z}])`, `simulate()`, `clear_board()` (`chance_reset=False`)
  - Snapshot: `schema_version=1`, `game_id="marble_run"`, `state={rows, cols, layers, max_momentum, start, goal, obstacles, checkpoints, blocks, inventory_remaining, last_sim, ball_pos}`, `meta={placed_count, remaining_total, checkpoints_total, checkpoints_hit, sim_count, total_steps, solved}`, `anim_hint={type, changed?, sim_path?}`
  - Web: `registerScene("marble_run", ...)` + `export function buildMarbleRunSignature(snapshot: Snapshot): string`

- [ ] **Step 1: Write failing tests in `tests/games/test_marble_run.py`**
  - Cover: `assert_plugin_contract(MarbleRunPlugin())`; exact channel mappings for 6 block types (`straight`/`turn`/`drop`/`ramp`/`cross`/`spacer`) × 4 rotations (`0/90/180/270`); initial launch from `start` deducts 1 momentum (entering first adjacent cell with `momentum == max_momentum - 1`); vertical drop `B->T` is valid at `momentum == 0` and restores `max_momentum`; all 7 failure reasons (`out_of_bounds`, `empty_cell`, `hit_obstacle`, `blocked_face`, `out_of_momentum`, `wrong_goal_face`, `missing_checkpoints`); `hard` tier generated puzzle witness includes at least **1 genuine `cross` dual-channel orthogonal traversal**; `place_blocks` succeeds on out-of-order batch stacking, atomically rolls back floating blocks, refunds old inventory on in-place replacement, atomically rejects `bool` coords/duplicate coords; `remove_blocks` forbids removing supporting blocks below (unless upper blocks are removed in the same batch); `simulate()` returns `len(frames) <= 32` preserving start/end/key nodes; `clear_board()` returns `chance_reset is False`; anonymized prompts exclude `marble`/`cuboro`/`gravity maze`/`thinkfun`/`cube`/`puzzle.id` and contain `game19`.
- [ ] **Step 2: Implement `engine.py`, `generator.py`, `render.py`, `plugin.py`, `__init__.py`**
  - `engine.py`: exact 6-block state machine, rotation normalization (`cross`/`spacer` normalized to `0`), atomic batch support & inventory validation, `simulate()` deterministic trace `path: list[{r, c, z, entry_face, exit_face, momentum}]` (guaranteeing `(z, momentum)` strictly decreases).
  - `generator.py`: `MARBLE_RUN_TIER_SPECS` (`easy`: `4×4×3, max_momentum=3, checkpoints=0, decoy=0, min_drops=2`; `medium`: `5×5×4, max_momentum=4, checkpoints=1..2, decoy=0..1, min_drops=3`; `hard`: `6×6×5, max_momentum=7, checkpoints=2..3, decoy=1..2, min_drops=4, require_double_cross=True`); backward/randomized path construction + minimal `spacer` support filling + supported `obstacles` blocking shortcuts + verification that empty board fails and `witness` (`place_blocks` + `simulate`) succeeds; `verify_puzzle()` returns `unique=None`.
  - `render.py`: aligned 2D grids per layer `z = layers-1..0` (unambiguous 3-char codes: `S>E`, `G<W`, `OBS`, `ST-`/`ST|`, `TNE`/`TES`/`TSW`/`TWN`, `DWv`/`DNv`/`DEv`/`DSv`, `RvE`/`RvS`/`RvW`/`RvN`, `CRS`, `SPC`, `(*)`, ` . `) + remaining inventory + checkpoint hits + latest `simulate` summary; `build_marble_run_frames()` key-node-preserving downsampling to `<= 32` frames; Rich rendering.
  - `plugin.py`: English anonymized prompts (`game19`, using `sphere` / `ball`, `track block`, `voxel`, strictly forbidding `marble` and `cube`), default limits `easy 30/120/24`, `medium 50/220/36`, `hard 80/340/48`, uniform `600s`.
- [ ] **Step 3: Implement `web/src/scenes/marble_run.ts`**
  - Light oak/slate grid base with coordinate ticks, dark grey stone pillar obstacles, warm wood / translucent rounded modular track blocks (clearly carved grooves, curved channels, recessed funnel + arrows, catch ramp surface, dual-level overpass/underpass tunnel, plain spacer blocks), floating gold checkpoint rings, cyan start gate and emerald goal slot, high-gloss metallic sphere rolling/dropping smoothly along `sim_path`; export `buildMarbleRunSignature`, zero `as any`, complete `dispose()`.
- [ ] **Step 4: Verify and commit branch**
  - `PYTHONPATH="$PWD/src" /Sites/PureGameBenchmark/.venv/bin/pytest tests/games/test_marble_run.py -v` all green.
  - Confirm offline generation time for 9E+9M+9H (27 puzzles) is reasonable (e.g., `< 30s`).
  - `git commit -m "feat(games): add marble_run (game19) opt-in plugin and 3D scene"`

---

### Task 4: Merge Branches, Register 3D Scenes, Freeze `official v1.1`, and Cross-Stack Tests (Coordinator)

**Files:**
- Modify: `web/src/scenes/registry.ts`
- Create: `web/src/scenes/__tests__/phase5Scenes.test.ts`
- Modify: `web/src/scenes/__tests__/phase4Scenes.test.ts`
- Create: `suites/official/kakuro.json`
- Create: `suites/official/yinyang.json`
- Create: `suites/official/marble_run.json`
- Modify: `suites/official/manifest.json`
- Modify: `tests/games/test_all_games_registry.py`
- Modify: `tests/core/test_display_exporter_cli.py`

- [ ] **Step 1: Review and merge the three worktrees**
  - Call `ext_swarm_status(include_diff=true)` to verify no out-of-bounds edits across the three branches.
  - Run `ext_swarm_merge(action="preview")` → `ext_swarm_merge(action="apply", mode="squash")`.
- [ ] **Step 2: Register the 3 Three.js scenes and add frontend unit tests**
  - Append `./kakuro.ts`, `./yinyang.ts`, `./marble_run.ts` to `web/src/scenes/registry.ts`.
  - Create `web/src/scenes/__tests__/phase5Scenes.test.ts` verifying all 19 registered scenes and init / applySnapshot / update / dispose / signature stability for `kakuro` / `yinyang` / `marble_run`.
  - Update `web/src/scenes/__tests__/phase4Scenes.test.ts:370` to a subset-inclusion assertion (matching `phase3Scenes.test.ts`) or update to 19 scenes.
- [ ] **Step 3: Incrementally freeze `official v1.1` (+81 puzzles, zero changes to 16 existing files)**
  - Run `.venv/bin/pgb generate-suite --suite official --games kakuro,yinyang,marble_run --suite-version v1.1 --seed 20261206 --force`.
  - Check `git status --short suites/official/` to confirm only 3 new JSONs were added and `manifest.json` modified, with all 16 old JSON SHA-256 hashes unchanged.
- [ ] **Step 4: Update cross-stack and historical `v1.0` compatibility tests**
  - `tests/games/test_all_games_registry.py`: update `EXPECTED_19_GAMES` (513 puzzles, `v1.1`, base `1026`, `v2.0` max `1282.5`, 7 opt-in, 12 core 324 puzzles base `648` max `810.0`); extend `_FORBIDDEN_PROMPT_NAME_RE` (`kakuro`, `cross sum`, `yin-yang`, `yinyang`, `shiromaru`, `kuromaru`, `\bmarble\b`, `cuboro`, `gravity maze`, `thinkfun`, and localized Japanese/Chinese names); lock exact SHA-256 hashes of the 16 original official JSONs.
  - `tests/core/test_display_exporter_cli.py`: update `len(manifest["games"]) == 19`, `len(listed) == 19`; confirm existing `v1.0` single-puzzle `cube` case stays `1/16` partial; add assertions for `v1.0` 16-puzzle complete staying `16/16` complete and `v1.1` `v2.0` requiring `12` core games.
- [ ] **Step 5: Build frontend and run full gate**
  - `cd web && npm test && npm run build`
  - `.venv/bin/pgb verify-suite --suite official` → expect `19 game(s), 513 puzzles OK`
  - `.venv/bin/pytest -q` → expect all green
  - Run read-only `.venv/bin/pgb leaderboard show --suite official --json` against local `data/benchmark.db`, confirming historical `v1.0` 16-puzzle complete records remain in `leaderboard` (`16/16`).
  - Commit merge and `v1.1` freeze changes.

---

### Task 5: `deepseek-flash` Easiest-Level (`easy-01`) Real LLM Smoke Verification (Coordinator)

- [ ] **Step 1: Run 3 `easy-01` episodes in an isolated scratch directory**
  - Use `bash -ic` to load environment variables and write to `/home/dfbb.guest/.gemini/antigravity-cli/brain/54458223-a0ef-41a1-8ac3-fbb057b6ec0a/scratch/v11_smoke/data` for:
    - `kakuro` (`kakuro-easy-01`)
    - `yinyang` (`yinyang-easy-01`)
    - `marble_run` (`marble_run-easy-01`)
    Each specifying `--models deepseek-flash --suite official --levels ...` (or the CLI's single-level filter option), never touching production `data/benchmark.db`.
- [ ] **Step 2: Offline audit of JSONL / replay / SQLite**
  - Verify per episode: `messages`, `tools`, and every turn's `feedback` use `game17`/`game18`/`game19` with `0` hits on `_FORBIDDEN_PROMPT_NAME_RE`; tool calls parse cleanly without engine exceptions; SQLite `PRAGMA integrity_check == ok`; replay JSON is readable with complete frames; record win/loss, steps, duration, and token stats.
  - If real LLM interaction exposes prompt ambiguity or engine bugs, fix them, add unit tests, and re-run the corresponding single level.

---

### Task 6: Documentation Updates, Cleanup, and Wrap-up (Coordinator)

**Files:**
- Modify: `README.md`
- Modify: `docs/game-specs.md`
- Modify: `docs/architecture.md`

- [ ] **Step 1: Update documentation (following constraint `[690234cb]`)**
  - `README.md`: update 19 games (12 default core + 7 opt-in), `official v1.1` 513 puzzles (16 old puzzles unchanged, `v1.0` leaderboard compatibility notes), complete the game summary table with `kakuro` (`game17`), `yinyang` (`game18`), `marble_run` (`game19`), and programmatically verify 19/19 consistency with `GAME_PROMPT_CODES` & `OPT_IN_ONLY_GAMES`.
  - `docs/game-specs.md`: add `kakuro`, `yinyang`, `marble_run` rules, tools, snapshots, and 3-tier parameters.
  - `docs/architecture.md`: update game count and Phase 5 scene list.
- [ ] **Step 2: Clean up swarm worktrees and run secret scan**
  - `ext_swarm_kill(name="all", remove_worktree=true)`; verify `git worktree list` only shows the main workspace.
  - Run secret scanning to confirm no tokens/secrets in workspace or commits.
  - Commit documentation changes; record final milestone in `agy-memory`; report full verification results, `git diff --stat`, and push confirmation request to the user (**do not execute `git push` before confirmation**).
