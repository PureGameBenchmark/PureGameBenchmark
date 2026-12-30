# Full Directory, Data, and Pages Isolation for v1 and v2

PureGameBenchmark is physically split into two independent subtrees (`v1/` and `v2/`) while retaining the `puregamebench` and `puregamebench_cli` package names in both trees. Root dispatchers (`run.py` and `run_cli.py`, defaulting to `v2` with `--ver 1` for `v1`) isolate execution via subprocess `PYTHONPATH` selection; runtime data is split into `data/v1/` (`benchmark_v1.db`) and `data/v2/` (`benchmark_v2.db`); historical v1 data is cleaned read-only and migrated via `scripts/prune_and_migrate_v1_data.py` (`status IN ('complete', 'eco_assumed') AND is_complete = 1 AND suite_type = 'official'`, deduplicated per `(model, thinking, agent_label, game_id)` while preserving retry `level_attempts` for exporter deduplication); and static GitHub Pages output is assembled independently under `data/pages/` with `/` redirecting to `./v1/` and mutual `./v1/#/` ↔ `./v2/#/` links.

## Considered Options

- **Continue single-package dual-mode (`--ver 1|2`)**: Rejected because sharing one `src/`, `suites/`, `web/`, and `data/` tree tangled frozen v1 reproducibility with active WitnessBench evolution, kept dual-version branching inside core, exporter, frontend, and tests, and risked cross-version writes into a single database directory.
- **Rename packages to `puregamebench_v1` and `puregamebench_v2`**: Rejected because renaming forces wide import churn across 22 engines, tests, `cli/`, and entrypoints without solving suite, frontend, or data isolation; root subprocess dispatch delivers hard process isolation with minimal churn.

## Consequences

- `v1/` and `v2/` evolve independently with separate suites (`v1.3` 330 puzzles vs `v2.0` 66 levels), frontends, SQLite databases, and static sites, preventing cross-version regressions or WitnessBench leakage into frozen v1.
- Shared defects in the 22 game engines must be fixed separately in both `v1/` and `v2/`.
- Identical package names cannot be imported in the same Python process or installed together into one Python environment; tests run in three separate `pytest` processes (root `tests`, `v1/`, and `v2/`).
- **Relation to [ADR 0003](./0003-rush-hour-8x8-high-baseline.md)**: Rush Hour's fixed 8×8 board and whole-slide step counting (`1 slide = 1 step`) remain active in **both** `v1/` and `v2/` engines, but explicit step-counting rule prose in prompts and tool schemas exists **only in v1**; v2 strips rule prose so evaluated models must infer `1 slide = 1 step` from interaction observations.
