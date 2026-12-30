# Glossary Map

PureGameBenchmark is split into two physically isolated bounded contexts that share upstream puzzle primitives while diverging in runtime paradigm, official suites, scoring, and persistence.

## Contexts

- [PureGameBenchmark v1](./v1/GLOSSARY.md): frozen classic explicit-rule multi-turn Tool Use benchmark (`official v1.3`, `rules_version="2.0"`, persisted in `benchmark_v1.db`)
- [PureGameBenchmark v2 (WitnessBench)](./v2/GLOSSARY.md): implicit-rule discovery benchmark using a stateless reflection loop and OAE `0–100` scoring (`official v2.0`, `v2-oae-1.0`, persisted in `benchmark_v2.db`)

## Relationships

- **Shared Upstream Primitives**: Both contexts build on the same 22 clean-room game mechanics (including Atomix, Rush Hour, and Baba Is You), the **Core Game** / **Opt-In Game** split (12 core + 10 opt-in), **Prompt Code** anonymization (`game1`–`game22`), and **Witness** solvability proofs.
- **Physical & Data Divergence**: Runtime code (`v1/` vs `v2/`), official suites (`v1.3` vs `v2.0`), SQLite databases (`data/v1/benchmark_v1.db` vs `data/v2/benchmark_v2.db`), and static sites (`data/v1/site/` vs `data/v2/site/`, assembled together under `data/pages/`) are strictly separated.
- **Upstream Derivation**: `v2/` selects its 66 official puzzles directly from the hardest `hard` puzzles of `v1/`'s frozen `v1.3` suite without modifying `v1/` source or suite hashes.

### Same-Name / Divergent Terms

- **Official Suite**: In v1, 22 games × 15 puzzles (330 puzzles across three **Tiers**, `v1.3`). In v2, 22 games × 3 ordered levels `L1 → L2 → L3` (66 levels, `v2.0`).
- **Rule Representation**: v1 supplies explicit game rules in prompts (and defines **Active Rule** as a Baba Is You board sentence). v2 strips game rules from prompts and introduces **Rule Book** for the model's induced hypotheses while keeping **Active Rule** strictly for Baba Is You mechanics.
- **Evaluation Unit & Scoring**: v1 evaluates standalone puzzles with weighted accuracy plus **Speed Bonus** (**Chance**, **Soft-Lock Reset**, `rules_version="2.0"`). v2 evaluates sequential 3-level **Episodes** via **OAE Score** (`0–100`, `v2-oae-1.0`).
- **Step Counting**: v1 uses each game's native step definition; v2 charges **Atomic Steps** against a uniform 300-step level budget. Rush Hour's **Slide Move** rule (`1 slide = 1 step`) applies in both engines, though explicit rule prose appears only in v1 (see [ADR 0003](./docs/adr/0003-rush-hour-8x8-high-baseline.md) and [ADR 0004](./docs/adr/0004-v1-v2-full-directory-and-data-isolation.md)).
