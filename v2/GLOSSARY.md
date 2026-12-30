# PureGameBenchmark v2 (WitnessBench)

The implicit-rule discovery benchmark (`official v2.0`, `v2-oae-1.0`, persisted in `benchmark_v2.db`) that hides game identities, natural-language rules, and win conditions so AI models must induce mechanics from neutral feedback across sequential 3-level **Episodes**.

## Benchmark Platform

**WitnessBench**:
The v2 evaluation paradigm that strips game identities, rule prose, and win conditions, driving each model through a **Reflection Loop** (or **Anonymous MCP CLI**) with results stored in `benchmark_v2.db`.
_Avoid_: Implicit mode, v2 classic

**Core Game**:
A game included in default benchmark runs (12 games, 36 levels) and the primary official **OAE Score** leaderboard mean.
_Avoid_: Default game, main game, standard game

**Opt-In Game**:
A game excluded from default runs and primary leaderboard totals (10 games, 30 levels), executed only when explicitly selected by the user.
_Avoid_: Optional game, expansion game, extra game

**Official Suite**:
The frozen `v2.0` collection of 66 hardest verified puzzles across all 22 registered games (3 ordered levels `L1 → L2 → L3` per game), paired with immutable reference step counts used to compute **OAE Score**.
_Avoid_: Official pack, benchmark set

**Prompt Code**:
A fixed neutral identifier (`game1` through `game22`) shown to evaluated models in place of a game's real name or classic aliases.
_Avoid_: Alias, codename, game label

**Witness**:
A recorded, replayable sequence of valid actions that proves a puzzle is solvable and achieves the win condition.
_Avoid_: Solution trace, proof script, answer key

**Episode**:
One sequential evaluation of a single game's ordered levels (`L1 → L2 → L3`) for a given model and seed; failing any level ends the **Episode** immediately and unreached levels score zero.
_Avoid_: Run, session, batch

**Atomic Step**:
One unit charged against a level's uniform 300-step budget, where every executed action consumes at least one unit and canonical whole-slide actions remain one step (such as Rush Hour's **Slide Move**).
_Avoid_: Turn, tool call, move credit

**Rule Book**:
The bounded explicit store of model-authored hypotheses (up to 15 entries, at most 2 added per **Reflection Call**) carried verbatim from one level to the next inside an **Episode**.
_Avoid_: Scratchpad, system prompt, memory buffer

**Reflection Loop**:
The stateless API evaluation cycle that gives the model only the current **Rule Book**, a bounded observation window, and neutral board state, executing up to 16 **Atomic Steps** per plan within a 150-call **Episode** budget.
_Avoid_: Multi-turn chat, conversation history, tool loop

**Reflection Call**:
A single stateless model invocation inside the **Reflection Loop** that emits **Rule Book** edits and the next bounded action plan.
_Avoid_: Chat turn, retry

**OAE Score**:
The `0–100` game-level efficiency score (`v2-oae-1.0`) combining weighted level completion (`L1=1`, `L2=2`, `L3=3`) with each solved level's capped squared ratio of reference steps to agent **Atomic Steps**.
_Avoid_: Weighted score, speed bonus, accuracy score

**`V2GameAdapter`**:
The neutral wrapper around each built-in game engine that exposes syntax-only action schemas, strips natural-language rules and game identities, enforces **Atomic Step** accounting, and emits neutral feedback.
_Avoid_: Legacy plugin, game wrapper, tool bridge

**Anonymous MCP CLI**:
The single-instance sequential evaluation path that exposes **`V2GameAdapter`** actions over stdio JSON-RPC MCP with empty descriptions and stripped schemas to official Claude Code and Codex CLIs, auditing every tool call against non-game escapes.
_Avoid_: Classic CLI mode, multi-agent loop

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
