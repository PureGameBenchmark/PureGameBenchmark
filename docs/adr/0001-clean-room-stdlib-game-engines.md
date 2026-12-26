# Clean-Room Pure Python Standard Library Game Engines

All three `official v1.3` opt-in games (`atomix`, `rush_hour`, `baba_is_you`) are implemented from scratch using only the Python standard library and existing repository dependencies (`rich` and `three`), rather than wrapping or copying code or levels from the three reference repositories.

## Considered Options

- **Wrap or vendor external repos directly**: Rejected because `mig0/puzzle-dungeon` is licensed under **GPLv3+** (copyleft conflict), `EnvCommons/rush_hour` carries **no license** and wraps `textarena` + `openreward`, and `nacloos/baba-is-ai` (MIT) pulls in `gym`/`numpy` and diverges from PureGameBenchmark's deterministic `GamePlugin` / `StepBudget` / `VerifyResult` protocol.
- **Partial vendor (`baba-is-ai` only) + clean-room for the others**: Rejected to avoid introducing `gym`/`numpy` into the lightweight zero-native-dependency core and to guarantee uniform deterministic `--seed` generation with exact solver verification across all 22 games.

## Consequences

- Zero new Python or npm dependencies are added to `pyproject.toml` or `web/package.json`.
- All official puzzles are 100% locally generated, license-clean, and verified by exact in-repo BFS/A* solvers rather than scraped or copied from third-party level packs.
