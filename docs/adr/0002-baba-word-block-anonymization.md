# Neutral Noun Substitution for Baba Is You Anonymization

In `baba_is_you` (`game22`), all LLM-facing prompts, tool descriptions, ASCII boards, and feedback replace the trademarked noun `BABA` with the neutral noun `AGENT` while retaining plain-English rule predicates (`IS`, `YOU`, `WIN`, `STOP`, `PUSH`, `DEFEAT`, `OPEN`, `SHUT`) and generic object nouns (`WALL`, `ROCK`, `KEY`, `DOOR`, `FLAG`, `LAVA`).

## Considered Options

- **Keep `BABA` verbatim**: Rejected because it violates PureGameBenchmark's global prompt-anonymization rule that forbids disclosing real game names or iconic aliases to evaluated models.
- **Replace all word blocks with opaque codes (`P1`, `P2`, `N1`)**: Rejected because the core cognitive challenge of the game is compositional natural-language rule manipulation; abstracting standard English predicates turns rule reasoning into arbitrary symbol lookup without improving benchmark validity.

## Consequences

- `tests/games/test_all_games_registry.py` adds `baba`, `atomix`, and `rush hour` (plus aliases) to the global forbidden prompt regex, ensuring `baba` never appears in any LLM-visible text.
- Internal `game_id` (`baba_is_you`), CLI commands, SQLite records, and Three.js 3D visual styling continue to use the canonical game name.
