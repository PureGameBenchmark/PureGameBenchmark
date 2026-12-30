import { describe, it } from "node:test";
import assert from "node:assert/strict";
import type {
  AttemptIndexEntry,
  CompactReplay,
  GameMetadata,
  LeaderboardEntry,
  ReflectionReplayEntry,
  RunRecord,
  StaticIndexData,
} from "../../types.ts";
import { renderAggregatedLeaderboardTable } from "../rankingTable.ts";
import {
  aggregateRunsFrontend,
  renderLeaderboardData,
} from "../../pages/LeaderboardPage.ts";
import {
  dedupLatestAttemptsForRun,
  renderRunDetailData,
} from "../../pages/RunDetailPage.ts";
import { buildReflectionTimelineHtml } from "../../pages/ParallelReplayPage.ts";

function makeAttempt(
  overrides: Partial<AttemptIndexEntry> = {},
): AttemptIndexEntry {
  return {
    attempt_id: "v2_a1",
    run_id: "v2_r1",
    batch_id: "b-1",
    game_id: "sokoban",
    level_id: "hard-05",
    puzzle_hash: "deadbeef1234",
    tier: "hard",
    model: "model-a",
    thinking: "high",
    suite_type: "official",
    suite_id: "official-v2",
    suite_version: "v2.0",
    is_complete: true,
    passed: true,
    score: 16.67,
    terminal: "solved",
    steps: 45,
    tool_calls: 12,
    chances_used: 0,
    input_tokens: 1200,
    cache_read_tokens: 0,
    cache_creation_tokens: 0,
    output_tokens: 400,
    duration_ms: 8000,
    truncated_turns: 0,
    started_at: "2026-12-26T01:00:00Z",
    finished_at: "2026-12-26T01:01:00Z",
    extra_metrics: {},
    replay_url: "./data/replays/v2_a1.json",
    ...overrides,
  };
}

function makeRun(overrides: Partial<RunRecord> = {}): RunRecord {
  return {
    run_id: "r-1",
    batch_id: "b-1",
    game_id: "sokoban",
    model: "model-a",
    llm_type: "openai_completion",
    thinking: "high",
    suite_type: "official",
    suite_id: "official-v2",
    suite_version: "v2.0",
    rules_version: "v2-oae-1.0",
    game_file_hash: "h-1",
    suite_manifest_hash: "m-1",
    is_complete: true,
    started_at: "2026-12-26T01:00:00Z",
    finished_at: "2026-12-26T01:05:00Z",
    status: "complete",
    passed_count: 2,
    total_count: 3,
    weighted_score: 50,
    max_weighted_score: 100,
    oae_score: 50,
    seed: 0,
    reflection_calls: 10,
    stop_reason: "game_won",
    total_input_tokens: 1000,
    cache_read_tokens: 200,
    cache_creation_tokens: 0,
    total_output_tokens: 500,
    total_tokens: 1500,
    total_duration_ms: 10000,
    total_steps: 100,
    truncated_levels: 0,
    ...overrides,
  };
}

function makeFakeContainer(): HTMLElement {
  return {
    innerHTML: "",
    querySelector() {
      return null;
    },
    querySelectorAll() {
      return [];
    },
  } as unknown as HTMLElement;
}

const CORE_GAMES: GameMetadata[] = [
  {
    id: "sokoban",
    name: "Sokoban",
    phase: 1,
    category: "spatial",
    version: "1.0",
    rules_version: "v2-oae-1.0",
    has_hidden_state: false,
    default_limits: {},
  },
];

describe("renderAggregatedLeaderboardTable v2 OAE mode", () => {
  it("renders OAE Score (0–100) with ±oae_std, Levels Beaten (x/36), Steps, Reflections and hides Speed Bonus", () => {
    const entries: LeaderboardEntry[] = [
      {
        rank: 1,
        model: "claude-opus-5",
        thinking: "high",
        agent: "PGB",
        llm_type: "anthropic_message",
        games_completed: 12,
        game_ids: ["sokoban"],
        passed_count: 30,
        total_count: 36,
        pass_rate: 30 / 36,
        weighted_score: 82.5,
        max_weighted_score: 100,
        oae_score: 82.5,
        oae_std: 3.54,
        seeds_count: 3,
        reflection_calls: 142,
        total_input_tokens: 12000,
        cache_read_tokens: 4000,
        cache_creation_tokens: 0,
        total_output_tokens: 3000,
        total_tokens: 15000,
        total_duration_ms: 95000,
        total_steps: 410,
        truncated_levels: 0,
      },
      {
        rank: 2,
        model: "gpt-single",
        thinking: "none",
        agent: "PGB",
        llm_type: "openai_completion",
        games_completed: 12,
        game_ids: ["sokoban"],
        passed_count: 18,
        total_count: 36,
        pass_rate: 0.5,
        weighted_score: 48.0,
        max_weighted_score: 100,
        oae_score: 48.0,
        oae_std: null,
        seeds_count: 1,
        reflection_calls: 96,
        total_input_tokens: 8000,
        cache_read_tokens: 0,
        cache_creation_tokens: 0,
        total_output_tokens: 2000,
        total_tokens: 10000,
        total_duration_ms: 60000,
        total_steps: 350,
        truncated_levels: 0,
      },
    ];

    const host = makeFakeContainer();
    renderAggregatedLeaderboardTable(host, entries, CORE_GAMES);

    assert.ok(host.innerHTML.includes("OAE Score (0–100)"));
    assert.ok(host.innerHTML.includes("Levels Beaten (x/36)"));
    assert.ok(host.innerHTML.includes("Steps"));
    assert.ok(host.innerHTML.includes("Reflections"));
    assert.ok(host.innerHTML.includes("82.50"));
    assert.ok(host.innerHTML.includes("±3.54"));
    assert.ok(host.innerHTML.includes("3 seeds"));
    assert.ok(host.innerHTML.includes("142"));
    assert.ok(host.innerHTML.includes("30/36"));
    assert.ok(host.innerHTML.includes("48.00"));
    assert.ok(!host.innerHTML.includes("±null"));
    assert.ok(!host.innerHTML.includes("Speed Bonus"));
    assert.ok(!host.innerHTML.includes(">Pass Rate<"));

    // Empty leaderboard hint omits --ver and points to split-repo commands
    const emptyHost = makeFakeContainer();
    renderAggregatedLeaderboardTable(emptyHost, [], CORE_GAMES);
    assert.ok(emptyHost.innerHTML.includes("python run.py run --suite official"));
    assert.ok(emptyHost.innerHTML.includes("python scripts/build_pages.py"));
    assert.ok(!emptyHost.innerHTML.includes("--ver"));
    assert.ok(!emptyHost.innerHTML.includes("Speed Bonus"));
    assert.ok(!emptyHost.innerHTML.includes("legacy"));
  });
});

describe("aggregateRunsFrontend v2 multi-seed OAE mode", () => {
  it("groups by latest completed batch per game, deduplicates seeds, computes ddof=1 oae_std, and averages across games", () => {
    const runs: RunRecord[] = [
      // Older batch must be ignored even though it exists for the same game
      makeRun({
        run_id: "r-old-batch",
        batch_id: "b-old",
        game_id: "sokoban",
        seed: 0,
        oae_score: 10,
        weighted_score: 10,
        finished_at: "2026-12-26T00:30:00Z",
      }),
      // Latest batch for sokoban: older seed 0 run (should be overridden by newer seed 0)
      makeRun({
        run_id: "r-s0-old",
        batch_id: "b-new",
        game_id: "sokoban",
        seed: 0,
        oae_score: 50,
        weighted_score: 50,
        finished_at: "2026-12-26T01:10:00Z",
      }),
      makeRun({
        run_id: "r-s0-new",
        batch_id: "b-new",
        game_id: "sokoban",
        seed: 0,
        oae_score: 60,
        weighted_score: 60,
        passed_count: 2,
        total_count: 3,
        total_steps: 100,
        reflection_calls: 20,
        total_input_tokens: 1000,
        total_output_tokens: 500,
        total_tokens: 1500,
        total_duration_ms: 10000,
        finished_at: "2026-12-26T01:20:00Z",
      }),
      makeRun({
        run_id: "r-s1",
        batch_id: "b-new",
        game_id: "sokoban",
        seed: 1,
        oae_score: 80,
        weighted_score: 80,
        passed_count: 3,
        total_count: 3,
        total_steps: 80,
        reflection_calls: 16,
        total_input_tokens: 800,
        total_output_tokens: 400,
        total_tokens: 1200,
        total_duration_ms: 8000,
        finished_at: "2026-12-26T01:25:00Z",
      }),
      // Incomplete seed 2 in latest batch must be ignored
      makeRun({
        run_id: "r-s2-inc",
        batch_id: "b-new",
        game_id: "sokoban",
        seed: 2,
        is_complete: false,
        oae_score: 0,
        weighted_score: 0,
        finished_at: "2026-12-26T01:30:00Z",
      }),
      // Second game (cube) with 2 seeds: 40 and 60 -> mean 50, ddof=1 std sqrt(200)
      makeRun({
        run_id: "r-cube-0",
        batch_id: "b-cube",
        game_id: "cube",
        seed: 0,
        oae_score: 40,
        weighted_score: 40,
        passed_count: 1,
        total_count: 3,
        total_steps: 120,
        reflection_calls: 24,
        total_input_tokens: 600,
        total_output_tokens: 200,
        total_tokens: 800,
        total_duration_ms: 6000,
        finished_at: "2026-12-26T02:00:00Z",
      }),
      makeRun({
        run_id: "r-cube-1",
        batch_id: "b-cube",
        game_id: "cube",
        seed: 1,
        oae_score: 60,
        weighted_score: 60,
        passed_count: 2,
        total_count: 3,
        total_steps: 100,
        reflection_calls: 20,
        total_input_tokens: 600,
        total_output_tokens: 200,
        total_tokens: 800,
        total_duration_ms: 4000,
        finished_at: "2026-12-26T02:05:00Z",
      }),
      // Single-seed model B must have oae_std === null and rank #1 (90 > 60)
      makeRun({
        run_id: "r-b-0",
        model: "model-b",
        batch_id: "b-b",
        game_id: "sokoban",
        seed: 0,
        oae_score: 90,
        weighted_score: 90,
        passed_count: 3,
        total_count: 3,
        reflection_calls: 12,
        total_steps: 60,
        finished_at: "2026-12-26T02:10:00Z",
      }),
    ];

    const entries = aggregateRunsFrontend(runs);
    assert.equal(entries.length, 2);

    const modelB = entries[0];
    assert.equal(modelB.model, "model-b");
    assert.equal(modelB.rank, 1);
    assert.equal(modelB.oae_score, 90);
    assert.equal(modelB.weighted_score, 90);
    assert.equal(modelB.max_weighted_score, 100);
    assert.equal(modelB.oae_std, null);
    assert.equal(modelB.seeds_count, 1);
    assert.equal(modelB.reflection_calls, 12);

    const modelA = entries[1];
    assert.equal(modelA.model, "model-a");
    assert.equal(modelA.rank, 2);
    assert.equal(modelA.oae_score, 60);
    assert.equal(modelA.weighted_score, 60);
    assert.equal(modelA.max_weighted_score, 100);
    assert.equal(modelA.oae_std, 14.1421);
    assert.equal(modelA.seeds_count, 2);
    assert.equal(modelA.passed_count, 4);
    assert.equal(modelA.total_count, 6);
    assert.equal(modelA.total_steps, 200);
    assert.equal(modelA.reflection_calls, 40);
    assert.equal(modelA.total_tokens, 2150);
    assert.equal(modelA.total_duration_ms, 14000);
    assert.equal(modelA.games?.sokoban?.oae_std, 14.1421);
    assert.equal(modelA.games?.sokoban?.seeds_count, 2);
    assert.equal(modelA.games?.cube?.oae_std, 14.1421);
    assert.equal(modelA.games?.cube?.seeds_count, 2);
  });

  it("matches backend db.py portfolio ddof=1 oae_std and min seeds_count across games", () => {
    // Anti-correlated seeds: game A [0, 100], game B [100, 0] -> portfolio [50, 50] -> std 0.0
    const antiCorr = aggregateRunsFrontend(
      [
        makeRun({ run_id: "a0", game_id: "sokoban", seed: 0, oae_score: 0, weighted_score: 0 }),
        makeRun({ run_id: "a1", game_id: "sokoban", seed: 1, oae_score: 100, weighted_score: 100 }),
        makeRun({ run_id: "b0", game_id: "cube", seed: 0, oae_score: 100, weighted_score: 100 }),
        makeRun({ run_id: "b1", game_id: "cube", seed: 1, oae_score: 0, weighted_score: 0 }),
      ],
    );
    assert.equal(antiCorr[0].oae_score, 50);
    assert.equal(antiCorr[0].oae_std, 0);
    assert.equal(antiCorr[0].seeds_count, 2);
    assert.equal(antiCorr[0].games?.sokoban?.oae_std, 70.7107);
    assert.equal(antiCorr[0].games?.cube?.oae_std, 70.7107);

    // Mixed seed counts: game A has 2 seeds, game B has 1 seed -> min=1, oae_std=null
    const mixedSeeds = aggregateRunsFrontend(
      [
        makeRun({ run_id: "m-a0", game_id: "sokoban", seed: 0, oae_score: 60, weighted_score: 60 }),
        makeRun({ run_id: "m-a1", game_id: "sokoban", seed: 1, oae_score: 80, weighted_score: 80 }),
        makeRun({ run_id: "m-b0", game_id: "cube", seed: 0, oae_score: 50, weighted_score: 50 }),
      ],
    );
    assert.equal(mixedSeeds[0].seeds_count, 1);
    assert.equal(mixedSeeds[0].oae_std, null);
    assert.equal(mixedSeeds[0].games?.sokoban?.seeds_count, 2);
    assert.equal(mixedSeeds[0].games?.sokoban?.oae_std, 14.1421);
    assert.equal(mixedSeeds[0].games?.cube?.seeds_count, 1);
    assert.equal(mixedSeeds[0].games?.cube?.oae_std, null);

    // Disjoint seed sets: game A {0: 60, 1: 80} (var=200), game B {2: 40, 3: 60} (var=200)
    // Fallback: sqrt((200 + 200)) / 2 = 10
    const disjoint = aggregateRunsFrontend(
      [
        makeRun({ run_id: "d-a0", game_id: "sokoban", seed: 0, oae_score: 60, weighted_score: 60 }),
        makeRun({ run_id: "d-a1", game_id: "sokoban", seed: 1, oae_score: 80, weighted_score: 80 }),
        makeRun({ run_id: "d-b2", game_id: "cube", seed: 2, oae_score: 40, weighted_score: 40 }),
        makeRun({ run_id: "d-b3", game_id: "cube", seed: 3, oae_score: 60, weighted_score: 60 }),
      ],
    );
    assert.equal(disjoint[0].seeds_count, 2);
    assert.equal(disjoint[0].oae_std, 10);
  });

  it("sums per-core-game multi-seed means for total_steps and reflection_calls even with uneven seed counts", () => {
    const entries = aggregateRunsFrontend([
      makeRun({
        run_id: "s-0",
        game_id: "sokoban",
        seed: 0,
        total_steps: 100,
        reflection_calls: 10,
      }),
      makeRun({
        run_id: "s-1",
        game_id: "sokoban",
        seed: 1,
        total_steps: 140,
        reflection_calls: 20,
      }),
      makeRun({
        run_id: "c-0",
        game_id: "cube",
        seed: 0,
        total_steps: 90,
        reflection_calls: 8,
      }),
    ]);

    assert.equal(entries[0].total_steps, 210);
    assert.equal(entries[0].reflection_calls, 23);
  });
});

describe("renderLeaderboardData v2 cohort sections", () => {
  it("renders 12 Core standings, partial_leaderboard, and opt_in_leaderboard with no Speed Bonus copy", () => {
    const coreEntry: LeaderboardEntry = {
      rank: 1,
      model: "core-leader",
      thinking: "high",
      agent: "PGB",
      llm_type: "anthropic_message",
      games_completed: 12,
      game_ids: ["sokoban"],
      passed_count: 32,
      total_count: 36,
      pass_rate: 32 / 36,
      weighted_score: 88.25,
      max_weighted_score: 100,
      oae_score: 88.25,
      oae_std: 2.1,
      seeds_count: 2,
      reflection_calls: 130,
      total_input_tokens: 10000,
      cache_read_tokens: 0,
      cache_creation_tokens: 0,
      total_output_tokens: 2000,
      total_tokens: 12000,
      total_duration_ms: 80000,
      total_steps: 390,
      truncated_levels: 0,
      games: {
        sokoban: makeRun({
          run_id: "v2_core_soko",
          game_id: "sokoban",
          passed_count: 3,
          total_count: 3,
          oae_score: 88.25,
          weighted_score: 88.25,
          oae_std: 2.1,
          seeds_count: 2,
        }),
      },
    };
    const partialEntry: LeaderboardEntry = {
      ...coreEntry,
      model: "partial-runner",
      games_completed: 4,
      passed_count: 10,
      total_count: 12,
      oae_score: 70.0,
      weighted_score: 70.0,
      oae_std: null,
      seeds_count: 1,
    };
    const optInEntry: LeaderboardEntry = {
      ...coreEntry,
      model: "opt-in-runner",
      games_completed: 10,
      game_ids: ["atomix"],
      passed_count: 21,
      total_count: 30,
      oae_score: 64.5,
      weighted_score: 64.5,
      oae_std: 1.5,
      seeds_count: 2,
      games: {
        atomix: makeRun({
          run_id: "v2_opt_atomix",
          game_id: "atomix",
          passed_count: 2,
          total_count: 3,
          oae_score: 64.5,
          weighted_score: 64.5,
          oae_std: 1.5,
          seeds_count: 2,
        }),
      },
    };

    const data: StaticIndexData = {
      schema_version: 1,
      benchmark_version: 2,
      generated_at: "2026-12-26T03:00:00Z",
      active_suite_version: "v2.0",
      active_rules_version: "v2-oae-1.0",
      games: CORE_GAMES,
      official: {
        suite_version: "v2.0",
        rules_version: "v2-oae-1.0",
        game_file_hashes: {},
        per_game_runs: [],
        leaderboard: [coreEntry],
        partial_leaderboard: [partialEntry],
        opt_in_leaderboard: [optInEntry],
        opt_in_game_ids: ["atomix", "baba_is_you"],
        groups: [],
      },
      official_groups: [
        {
          suite_version: "v2.0",
          rules_version: "v2-oae-1.0",
          game_file_hashes: {},
          per_game_runs: [],
          leaderboard: [coreEntry],
          partial_leaderboard: [partialEntry],
          opt_in_leaderboard: [optInEntry],
          opt_in_game_ids: ["atomix", "baba_is_you"],
          required_game_ids: ["sokoban"],
        },
      ],
      custom: { suites: [], runs: [] },
      batches: [],
      runs: [],
      attempts_index: [],
    };

    const hosts = new Map<string, HTMLElement>();
    const fakeRoot = {
      innerHTML: "",
      querySelector(sel: string) {
        if (!hosts.has(sel)) {
          hosts.set(sel, makeFakeContainer());
        }
        return hosts.get(sel)!;
      },
      querySelectorAll() {
        return [];
      },
    } as unknown as HTMLElement;

    renderLeaderboardData(fakeRoot, data);

    assert.ok(fakeRoot.innerHTML.includes("WitnessBench"));
    assert.ok(fakeRoot.innerHTML.includes("lb-partial-table-host"));
    assert.ok(fakeRoot.innerHTML.includes("lb-opt-in-table-host"));
    assert.ok(fakeRoot.innerHTML.includes("Opt-In Games (2)"));
    assert.ok(!fakeRoot.innerHTML.includes("Opt-In Expansion Games"));
    assert.ok(fakeRoot.innerHTML.includes("atomix"));
    assert.ok(fakeRoot.innerHTML.includes("baba_is_you"));
    assert.ok(!fakeRoot.innerHTML.includes("Speed Bonus"));
    assert.ok(!fakeRoot.innerHTML.includes("450.0"));

    assert.ok(hosts.get("#lb-table-host")!.innerHTML.includes("core-leader"));
    assert.ok(hosts.get("#lb-table-host")!.innerHTML.includes("OAE Score (0–100)"));
    assert.ok(hosts.get("#lb-partial-table-host")!.innerHTML.includes("partial-runner"));
    assert.ok(hosts.get("#lb-opt-in-table-host")!.innerHTML.includes("opt-in-runner"));
    assert.ok(hosts.get("#lb-opt-in-table-host")!.innerHTML.includes("64.50"));

    // Opt-In per-game 0–100 OAE & x/3 breakdown with #/runs/<run_id> links
    const optInMatrixHtml = hosts.get("#lb-opt-in-matrix-host")!.innerHTML;
    assert.ok(optInMatrixHtml.includes("#/runs/v2_opt_atomix"));
    assert.ok(optInMatrixHtml.includes("64.50"));
    assert.ok(optInMatrixHtml.includes("2/3"));
    assert.ok(optInMatrixHtml.includes("baba_is_you"));

    // v2 Core heatmap shows OAE score and x/3 levels beaten
    const coreHeatmapHtml = hosts.get("#lb-heatmap-host")!.innerHTML;
    assert.ok(coreHeatmapHtml.includes("#/runs/v2_core_soko"));
    assert.ok(coreHeatmapHtml.includes("88.25"));
    assert.ok(coreHeatmapHtml.includes("3/3"));
  });

  it("prefers pre-aggregated official.leaderboard and ±oae_std without official_groups or recomputing from runs", () => {
    const preAggregated: LeaderboardEntry = {
      rank: 1,
      model: "exporter-model",
      thinking: "high",
      agent: "Claude",
      llm_type: "claude_code_cli",
      games_completed: 12,
      game_ids: ["sokoban"],
      passed_count: 30,
      total_count: 36,
      pass_rate: 30 / 36,
      weighted_score: 77.77,
      max_weighted_score: 100,
      oae_score: 77.77,
      oae_std: 4.32,
      seeds_count: 3,
      reflection_calls: 111,
      total_input_tokens: 1000,
      cache_read_tokens: 0,
      cache_creation_tokens: 0,
      total_output_tokens: 500,
      total_tokens: 1500,
      total_duration_ms: 5000,
      total_steps: 222,
      truncated_levels: 0,
    };
    const hosts = new Map<string, HTMLElement>();
    const fakeRoot = {
      innerHTML: "",
      querySelector(sel: string) {
        if (!hosts.has(sel)) hosts.set(sel, makeFakeContainer());
        return hosts.get(sel)!;
      },
      querySelectorAll() {
        return [];
      },
    } as unknown as HTMLElement;

    renderLeaderboardData(fakeRoot, {
      schema_version: 1,
      generated_at: "2026-12-26T03:00:00Z",
      games: CORE_GAMES,
      official: {
        suite_version: "v2.0",
        rules_version: "v2-oae-1.0",
        game_file_hashes: {},
        per_game_runs: [],
        leaderboard: [preAggregated],
        partial_leaderboard: [],
        groups: [],
      },
      official_groups: [],
      custom: { suites: [], runs: [] },
      batches: [],
      runs: [
        makeRun({
          run_id: "r-conflicting",
          model: "raw-run-model",
          oae_score: 11.11,
          weighted_score: 11.11,
        }),
      ],
      attempts_index: [],
    });

    const tableHtml = hosts.get("#lb-table-host")!.innerHTML;
    assert.ok(tableHtml.includes("exporter-model"));
    assert.ok(tableHtml.includes("77.77"));
    assert.ok(tableHtml.includes("±4.32"));
    assert.ok(tableHtml.includes("222"));
    assert.ok(tableHtml.includes("111"));
    assert.ok(!tableHtml.includes("raw-run-model"));
    assert.ok(!tableHtml.includes("11.11"));
  });

  it("renders empty 22-game StaticIndexData cleanly with no --ver, Speed Bonus, or legacy copy", () => {
    const all22Ids = [
      "blackbox", "bridge_lab", "cube", "freecell", "guess", "klotski",
      "loopy", "minesweeper", "pattern", "pegs", "sokoban", "tangram",
      "atomix", "baba_is_you", "bridges", "dominosa", "flip", "kakuro",
      "marble_run", "rush_hour", "sudoku", "yinyang",
    ];
    const all22Games: GameMetadata[] = all22Ids.map((id) => ({
      id,
      name: id,
      phase: 1,
      category: "puzzle",
      version: "1.0",
      rules_version: "v2-oae-1.0",
      has_hidden_state: false,
      default_limits: {},
    }));
    const hosts = new Map<string, HTMLElement>();
    const fakeRoot = {
      innerHTML: "",
      querySelector(sel: string) {
        if (!hosts.has(sel)) hosts.set(sel, makeFakeContainer());
        return hosts.get(sel)!;
      },
      querySelectorAll() {
        return [];
      },
    } as unknown as HTMLElement;

    renderLeaderboardData(fakeRoot, {
      schema_version: 1,
      benchmark_version: 2,
      generated_at: "2026-12-26T03:00:00Z",
      active_suite_version: "v2.0",
      active_rules_version: "v2-oae-1.0",
      games: all22Games,
      official: {
        suite_version: "v2.0",
        rules_version: "v2-oae-1.0",
        game_file_hashes: {},
        per_game_runs: [],
        leaderboard: [],
        partial_leaderboard: [],
        opt_in_leaderboard: [],
        opt_in_game_ids: all22Ids.slice(12),
        groups: [],
      },
      official_groups: [],
      custom: { suites: [], runs: [] },
      batches: [],
      runs: [],
      attempts_index: [],
    });

    const combined =
      fakeRoot.innerHTML +
      (hosts.get("#lb-table-host")?.innerHTML ?? "") +
      (hosts.get("#lb-opt-in-table-host")?.innerHTML ?? "");
    assert.ok(combined.includes("WitnessBench"));
    assert.ok(hosts.get("#lb-table-host")!.innerHTML.includes("python run.py run --suite official"));
    assert.ok(hosts.get("#lb-table-host")!.innerHTML.includes("python scripts/build_pages.py"));
    assert.ok(!combined.includes("--ver"));
    assert.ok(!combined.includes("Speed Bonus"));
    assert.ok(!combined.toLowerCase().includes("legacy"));
  });
});

describe("RunDetailPage v2 level_index ordering and OAE metrics", () => {
  it("sorts attempts ascending by level_index (1 -> 2 -> 3) instead of level_id and renders attempts_index OAE fields", () => {
    const attempts: AttemptIndexEntry[] = [
      makeAttempt({
        attempt_id: "v2_a3",
        level_id: "hard-03",
        level_index: 3,
        ref_steps: 40,
        steps: 80,
        oae_efficiency: 0.25,
        reflection_calls: 15,
        reset_count: 2,
        passed: true,
      }),
      makeAttempt({
        attempt_id: "v2_a2",
        level_id: "hard-01",
        level_index: 2,
        ref_steps: 30,
        steps: 30,
        oae_efficiency: 1.0,
        reflection_calls: 9,
        reset_count: 1,
        passed: true,
      }),
      makeAttempt({
        attempt_id: "v2_a1",
        level_id: "hard-05",
        level_index: 1,
        ref_steps: 20,
        steps: 19,
        oae_efficiency: 1.11,
        reflection_calls: 6,
        reset_count: 0,
        passed: true,
      }),
    ];

    const sorted = dedupLatestAttemptsForRun(attempts, "v2_r1");
    assert.deepEqual(
      sorted.map((a) => a.level_id),
      ["hard-05", "hard-01", "hard-03"],
    );

    // v1 fallback without level_index stays lexicographic
    const v1Attempts = attempts.map(({ level_index: _li, ...rest }) => rest);
    assert.deepEqual(
      dedupLatestAttemptsForRun(v1Attempts, "v2_r1").map((a) => a.level_id),
      ["hard-01", "hard-03", "hard-05"],
    );

    const run = makeRun({
      run_id: "v2_r1",
      seed: 2,
      oae_score: 62.67,
      weighted_score: 62.67,
      max_weighted_score: 100,
      passed_count: 3,
      total_count: 3,
      reflection_calls: 30,
      stop_reason: "game_won",
    });

    const data: StaticIndexData = {
      schema_version: 1,
      benchmark_version: 2,
      generated_at: "2026-12-26T03:00:00Z",
      games: CORE_GAMES,
      official: {
        suite_version: "v2.0",
        rules_version: "v2-oae-1.0",
        game_file_hashes: {},
        per_game_runs: [],
        leaderboard: [],
        groups: [],
      },
      official_groups: [],
      custom: { suites: [], runs: [] },
      batches: [],
      runs: [run],
      attempts_index: attempts,
    };

    const host = makeFakeContainer();
    renderRunDetailData(host, data, "v2_r1");

    const posL1 = host.innerHTML.indexOf("hard-05");
    const posL2 = host.innerHTML.indexOf("hard-01");
    const posL3 = host.innerHTML.indexOf("hard-03");
    assert.ok(posL1 > 0 && posL1 < posL2 && posL2 < posL3);
    assert.ok(host.innerHTML.includes("L1"));
    assert.ok(host.innerHTML.includes("L2"));
    assert.ok(host.innerHTML.includes("L3"));
    assert.ok(host.innerHTML.includes("eff 1.11"));
    assert.ok(host.innerHTML.includes("S_opt 20"));
    assert.ok(host.innerHTML.includes("6 refl"));
    assert.ok(host.innerHTML.includes("2 reset"));
    assert.ok(host.innerHTML.includes("seed 2"));
    assert.ok(host.innerHTML.includes("game_won"));
    assert.ok(!host.innerHTML.includes("Speed "));
    assert.ok(!host.innerHTML.includes("rd-tier"));
    assert.ok(!host.innerHTML.includes("All Tiers"));
    assert.ok(!host.innerHTML.includes("Tier:"));

    // Pure v2 RunDetailPage ignores missing benchmark_version and never renders v1 Speed/Tier UI
    const hostNoVer = makeFakeContainer();
    renderRunDetailData(
      hostNoVer,
      {
        ...data,
        benchmark_version: undefined,
        attempts_index: [
          makeAttempt({
            attempt_id: "cli_a1",
            level_id: "hard-02",
            level_index: 1,
            oae_efficiency: undefined,
            ref_steps: undefined,
            extra_metrics: { base_score: 3, speed_bonus: 0.75 },
          }),
        ],
      },
      "v2_r1",
    );
    assert.ok(hostNoVer.innerHTML.includes("/ 100.00"));
    assert.ok(!hostNoVer.innerHTML.includes("rd-tier"));
    assert.ok(!hostNoVer.innerHTML.includes("All Tiers"));
    assert.ok(!hostNoVer.innerHTML.includes("Tier:"));
    assert.ok(!hostNoVer.innerHTML.includes("Speed "));
  });
});

describe("ParallelReplayPage Reflection & Rule Book timeline", () => {
  function makeReplay(reflections?: ReflectionReplayEntry[]): CompactReplay {
    return {
      schema_version: 1,
      benchmark_version: 2,
      attempt_id: "v2_a1",
      run_id: "v2_r1",
      game_id: "sokoban",
      level_id: "hard-05",
      level_index: 2,
      tier: "hard",
      puzzle_hash: "deadbeef1234",
      model: "model-a",
      thinking: "high",
      passed: true,
      score: 33.33,
      terminal: "solved",
      steps: 10,
      tool_calls: 2,
      chances_used: 0,
      input_tokens: 500,
      cache_read_tokens: 0,
      cache_creation_tokens: 0,
      output_tokens: 200,
      duration_ms: 4000,
      truncated_turns: 0,
      started_at: "2026-12-26T01:00:00Z",
      finished_at: "2026-12-26T01:00:04Z",
      initial_snapshot: { schema_version: 1, game_id: "sokoban", state: {} },
      final_snapshot: { schema_version: 1, game_id: "sokoban", state: {} },
      secret_truth: null,
      extra_metrics: {},
      turns: [],
      reflections,
    };
  }

  it("returns empty markup when CLI replay has no reflections or empty reflections", () => {
    const cliReplay = makeReplay(undefined);
    cliReplay.turns = [
      {
        turn_idx: 1,
        t_start_ms: 0,
        t_llm_end_ms: 100,
        t_end_ms: 200,
        action_label: "move(right)",
        tool_calls: [
          {
            id: "tc-1",
            name: "move",
            input: { dir: "right" },
            executed: true,
            result: "ok",
          },
        ],
        result_summary: "moved",
        assistant_text_excerpt: "",
        reasoning_excerpt: "",
        input_tokens: 10,
        cache_read_tokens: 0,
        cache_creation_tokens: 0,
        output_tokens: 5,
        truncated_before_turn: 0,
        frames: [],
      },
    ];
    assert.equal(buildReflectionTimelineHtml(cliReplay, 1), "");
    assert.equal(buildReflectionTimelineHtml(makeReplay([]), 1), "");
  });

  it("synchronizes active highlight strictly by 1-based call_idx === turn_idx and renders meta, edits, and [carried] rules", () => {
    const reflections: ReflectionReplayEntry[] = [
      {
        call_idx: 1,
        meta: "Initial probe <script>alert(1)</script>",
        added_rules: ["Pushing blocks never pulls them back"],
        deleted_rules: [],
        rules_after: [
          { id: 1, text: "Moves change position by 1 cell", carried: true },
          { id: 2, text: "Pushing blocks never pulls them back" },
        ],
        plan_actions: [{ action: "move", args: { dir: "right" } }],
        notices: [],
        steps_executed: 1,
        duration_ms: 1500,
        input_tokens: 250,
        output_tokens: 90,
      },
      {
        call_idx: 2,
        meta: "Avoid corners unless marked as target",
        added_rules: ["Corner trap ends attempt"],
        deleted_rules: [2],
        rules_after: [
          { id: 1, text: "Moves change position by 1 cell", carried: true },
          { id: 3, text: "Corner trap ends attempt" },
        ],
        plan_actions: [
          { action: "move", args: { dir: "up" } },
          { action: "move", args: { dir: "left" } },
        ],
        notices: ["STATE_RESET: board returned to initial state"],
        steps_executed: 2,
        duration_ms: 2500,
        input_tokens: 250,
        output_tokens: 110,
      },
    ];

    const htmlTurn2 = buildReflectionTimelineHtml(makeReplay(reflections), 2);
    assert.ok(htmlTurn2.includes("Reflection &amp; Rule Book"));
    assert.match(htmlTurn2, /class="reflection-item"\s+data-call-idx="1"/);
    assert.match(
      htmlTurn2,
      /class="reflection-item is-active"\s+data-call-idx="2"/,
    );
    assert.ok(htmlTurn2.includes("&lt;script&gt;alert(1)&lt;/script&gt;"));
    assert.ok(!htmlTurn2.includes("<script>alert(1)</script>"));
    assert.ok(htmlTurn2.includes("Avoid corners unless marked as target"));
    assert.ok(htmlTurn2.includes("+ Corner trap ends attempt"));
    assert.ok(htmlTurn2.includes("- #2"));
    assert.ok(htmlTurn2.includes("[carried]"));
    assert.ok(htmlTurn2.includes("STATE_RESET: board returned to initial state"));

    const htmlTurn0 = buildReflectionTimelineHtml(makeReplay(reflections), 0);
    assert.ok(!htmlTurn0.includes("reflection-item is-active"));
  });

  it("excludes opt-in games from v2 core aggregateRunsFrontend, isolates manifest hash, and dedups comparable attempts", () => {
    const mixed = aggregateRunsFrontend(
      [
        makeRun({ run_id: "r-core", game_id: "sokoban", oae_score: 80, weighted_score: 80 }),
        makeRun({ run_id: "r-opt", game_id: "atomix", oae_score: 20, weighted_score: 20 }),
      ],
    );
    assert.equal(mixed.length, 1);
    assert.deepEqual(mixed[0].game_ids, ["sokoban"]);
    assert.equal(mixed[0].oae_score, 80);

    const optOnly = aggregateRunsFrontend(
      [makeRun({ run_id: "r-opt", game_id: "atomix", oae_score: 20, weighted_score: 20 })],
      { includeOptIn: true },
    );
    assert.equal(optOnly.length, 1);
    assert.equal(optOnly[0].oae_score, 20);

    // Fallback without official_groups routes partial core model to partial table, not main 12-Core board.
    const hosts = new Map<string, HTMLElement>();
    const fakeRoot = {
      innerHTML: "",
      querySelector(sel: string) {
        if (!hosts.has(sel)) hosts.set(sel, makeFakeContainer());
        return hosts.get(sel)!;
      },
      querySelectorAll() {
        return [];
      },
    } as unknown as HTMLElement;

    renderLeaderboardData(fakeRoot, {
      schema_version: 1,
      benchmark_version: 2,
      generated_at: "2026-12-26T03:00:00Z",
      active_suite_version: "v2.0",
      active_rules_version: "v2-oae-1.0",
      games: CORE_GAMES,
      official: {
        suite_version: "v2.0",
        rules_version: "v2-oae-1.0",
        game_file_hashes: {},
        per_game_runs: [],
        leaderboard: [],
        groups: [],
      },
      official_groups: [],
      custom: { suites: [], runs: [] },
      batches: [],
      runs: [
        makeRun({ run_id: "r-p1", model: "only-one-game", game_id: "sokoban", oae_score: 100, weighted_score: 100 }),
      ],
      attempts_index: [],
    });
    assert.ok(!hosts.get("#lb-table-host")!.innerHTML.includes("only-one-game"));
    assert.ok(hosts.get("#lb-partial-table-host")!.innerHTML.includes("only-one-game"));

    // Active cohort with suite_manifest_hash excludes stale-manifest runs from matched count.
    const hosts2 = new Map<string, HTMLElement>();
    const fakeRoot2 = {
      innerHTML: "",
      querySelector(sel: string) {
        if (!hosts2.has(sel)) hosts2.set(sel, makeFakeContainer());
        return hosts2.get(sel)!;
      },
      querySelectorAll() {
        return [];
      },
    } as unknown as HTMLElement;
    renderLeaderboardData(fakeRoot2, {
      schema_version: 1,
      benchmark_version: 2,
      generated_at: "2026-12-26T03:00:00Z",
      active_suite_version: "v2.0",
      active_rules_version: "v2-oae-1.0",
      games: CORE_GAMES,
      official: {
        suite_version: "v2.0",
        rules_version: "v2-oae-1.0",
        suite_manifest_hash: "mh-new",
        game_file_hashes: { sokoban: "h-1" },
        per_game_runs: [],
        leaderboard: [],
        groups: [],
      },
      official_groups: [
        {
          suite_version: "v2.0",
          rules_version: "v2-oae-1.0",
          suite_manifest_hash: "mh-new",
          game_file_hashes: { sokoban: "h-1" },
          per_game_runs: [],
          leaderboard: [],
          partial_leaderboard: [],
          required_game_ids: ["sokoban"],
        },
      ],
      custom: { suites: [], runs: [] },
      batches: [],
      runs: [
        makeRun({ run_id: "r-new", game_id: "sokoban", suite_manifest_hash: "mh-new" }),
        makeRun({ run_id: "r-old", game_id: "sokoban", suite_manifest_hash: "mh-old" }),
      ],
      attempts_index: [],
    });
    assert.ok(fakeRoot2.innerHTML.includes("1 run record(s) matched"));

    // RunDetailPage dedups superseded interrupted attempts when counting comparable replays.
    const rdRoot = makeFakeContainer();
    renderRunDetailData(
      rdRoot,
      {
        schema_version: 1,
        benchmark_version: 2,
        generated_at: "2026-12-26T03:00:00Z",
        active_suite_version: "v2.0",
        active_rules_version: "v2-oae-1.0",
        games: CORE_GAMES,
        official: {
          suite_version: "v2.0",
          rules_version: "v2-oae-1.0",
          game_file_hashes: {},
          per_game_runs: [],
          leaderboard: [],
          groups: [],
        },
        official_groups: [],
        custom: { suites: [], runs: [] },
        batches: [],
        runs: [makeRun({ run_id: "r-dup", game_id: "sokoban" })],
        attempts_index: [
          {
            attempt_id: "a-old",
            run_id: "r-dup",
            batch_id: "b1",
            game_id: "sokoban",
            level_id: "hard-01",
            level_index: 1,
            puzzle_hash: "ph-same",
            tier: "hard",
            model: "model-a",
            thinking: "none",
            suite_type: "official",
            suite_id: "official",
            suite_version: "v2.0",
            is_complete: true,
            passed: false,
            score: 0,
            terminal: "interrupted",
            steps: 5,
            tool_calls: 1,
            chances_used: 1,
            input_tokens: 10,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
            output_tokens: 5,
            duration_ms: 100,
            truncated_turns: 0,
            started_at: "2026-12-26T00:00:00Z",
            finished_at: "2026-12-26T00:01:00Z",
            extra_metrics: {},
            replay_url: "data/replays/a-old.json",
          },
          {
            attempt_id: "a-new",
            run_id: "r-dup",
            batch_id: "b1",
            game_id: "sokoban",
            level_id: "hard-01",
            level_index: 1,
            puzzle_hash: "ph-same",
            tier: "hard",
            model: "model-a",
            thinking: "none",
            suite_type: "official",
            suite_id: "official",
            suite_version: "v2.0",
            is_complete: true,
            passed: true,
            score: 80,
            terminal: "solved",
            steps: 10,
            tool_calls: 2,
            chances_used: 1,
            input_tokens: 20,
            cache_read_tokens: 0,
            cache_creation_tokens: 0,
            output_tokens: 10,
            duration_ms: 200,
            truncated_turns: 0,
            started_at: "2026-12-26T00:02:00Z",
            finished_at: "2026-12-26T00:03:00Z",
            extra_metrics: {},
            replay_url: "data/replays/a-new.json",
          },
        ],
      },
      "r-dup",
    );
    assert.ok(rdRoot.innerHTML.includes("3D Replay"));
    assert.ok(!rdRoot.innerHTML.includes("Compare (2)"));
  });
});
