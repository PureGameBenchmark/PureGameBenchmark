# PureGameBenchmark v1

The frozen classic deterministic reasoning benchmark (`official v1.3`, `rules_version="2.0"`, persisted in `benchmark_v1.db`) evaluating AI models with explicit rules and multi-turn Tool Use across 22 single-player puzzle games without leaking game identities.

## Benchmark Platform

**Core Game**:
A game included in default benchmark runs (12 games) and the primary official leaderboard score total.
_Avoid_: Default game, main game, standard game

**Opt-In Game**:
A game excluded from default runs and primary leaderboard totals (10 games), executed only when explicitly selected by the user.
_Avoid_: Optional game, expansion game, extra game

**Official Suite**:
The frozen `v1.3` collection of 330 verified puzzles across all 22 registered games (15 puzzles per game: 5 per **Tier**), whose puzzle files remain immutable once published.
_Avoid_: Official pack, benchmark set

**Prompt Code**:
A fixed neutral identifier (`game1` through `game22`) shown to evaluated models in place of a game's real name or classic aliases.
_Avoid_: Alias, codename, game label

**Tier**:
One of three ordered difficulty bands (`easy`, `medium`, `hard`) with non-overlapping difficulty metrics and distinct scoring weights (`1`, `2`, `3`).
_Avoid_: Difficulty level, rank, grade

**Speed Bonus**:
The `rules_version="2.0"` scoring component adding up to `25%` of a puzzle's base weight (making speed `20%` of each **Tier**'s max score) according to a stepped effective-duration schedule within the 600-second limit.
_Avoid_: Time boost, latency reward

**Witness**:
A recorded, replayable sequence of valid actions that proves a puzzle is solvable and achieves the win condition.
_Avoid_: Solution trace, proof script, answer key

**Chance**:
A single continuous attempt from a puzzle's initial state before a reset or unrecoverable failure consumes it.
_Avoid_: Life, retry, run

**Soft-Lock Reset**:
An automatic or player-triggered return to a puzzle's initial state that consumes one **Chance** when an unrecoverable board configuration occurs.
_Avoid_: Game over, hard reset, rollback

## Atomix

**Atom Piece**:
A movable board piece that slides continuously in a chosen cardinal direction until stopped by a wall or another **Atom Piece**.
_Avoid_: Block, token, molecule part

**Bond Connector**:
A fixed directional attachment point (North, East, South, or West) on an **Atom Piece** that must align with a matching adjacent **Atom Piece** in the **Target Assembly**.
_Avoid_: Edge, pin, link, arm

**Target Assembly**:
The fixed-orientation relative arrangement of **Atom Piece** types and **Bond Connectors** that wins the puzzle when formed anywhere on the board.
_Avoid_: Molecule, goal shape, blueprint

## Rush Hour

**Vehicle**:
An axis-locked rectangular piece (`1×2` or `1×3`) that slides only along its orientation axis without jumping over or overlapping other **Vehicles**.
_Avoid_: Car, truck, block

**Target Vehicle**:
The single designated horizontal `1×2` **Vehicle** that must reach the **Exit Lane** boundary to solve the puzzle.
_Avoid_: Red car, main block, goal car

**Exit Lane**:
The single horizontal row containing the **Target Vehicle** and its designated exit edge on the right side of the board.
_Avoid_: Goal row, escape track

**Slide Move**:
A single continuous displacement of one **Vehicle** by one or more unobstructed cells along its locked axis, counted as one step regardless of distance.
_Avoid_: Single-cell step, shift, hop

## Baba Is You

**Entity**:
A physical object placed on a board cell whose behavior is governed dynamically by every **Active Rule** referencing its noun.
_Avoid_: Sprite, item, tile

**Word Block**:
A pushable text token representing a noun, connector (`IS`), or **Property** that forms an **Active Rule** when arranged into a valid contiguous sequence.
_Avoid_: Text tile, rule block, keyword

**Active Rule**:
A currently formed left-to-right or top-to-bottom sentence of **Word Blocks** (`NOUN IS PROPERTY` or `NOUN IS NOUN`) that immediately dictates **Entity** behavior or triggers a **Rule Transformation**.
_Avoid_: Law, constraint, statement

**Property**:
A behavioral attribute assigned to an **Entity** class by an **Active Rule** (`YOU`, `WIN`, `STOP`, `PUSH`, `DEFEAT`, `OPEN`, or `SHUT`).
_Avoid_: Trait, effect, state

**Rule Transformation**:
The immediate conversion of all **Entities** of one noun into another noun triggered by a `NOUN IS NOUN` **Active Rule** (unless blocked by a **Reflexive Lock**).
_Avoid_: Mutation, morph, rewrite

**Reflexive Lock**:
An **Active Rule** of the form `NOUN IS NOUN` with identical subject and target nouns that prevents any **Rule Transformation** from converting that noun into another noun.
_Avoid_: Identity rule, immutable lock

**Consumable Pair**:
A pair consisting of one `OPEN` **Entity** and one `SHUT` **Entity** that mutually destroy each other upon contact, clearing the cell even when the `SHUT` **Entity** is also `STOP`.
_Avoid_: Key-door unlock, mutual destruction
