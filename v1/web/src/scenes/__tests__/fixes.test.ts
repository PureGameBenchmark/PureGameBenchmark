import { describe, it } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import { LiveSocketClient } from "../../api/liveSocket.ts";
import { createRoundedBoxGeometry } from "../../engine3d/primitives.ts";
import { FreeCellSceneRenderer } from "../freecell.ts";
import {
  aggregateRunsFrontend,
  filterLegacyRuns,
  partitionByCoverage,
} from "../../pages/LeaderboardPage.ts";
import { dedupLatestAttemptsForRun } from "../../pages/RunDetailPage.ts";
import {
  buildBridgeEnvSignature,
  isBridgeMemberFailure,
} from "../bridge_lab.ts";
import { buildSokobanBoardSignature } from "../sokoban.ts";
import type { AttemptIndexEntry, RunRecord, Snapshot } from "../../types.ts";

describe("Sokoban cross-level signature", () => {
  it("distinguishes levels with identical dimensions when walls or targets differ", () => {
    const base = {
      rows: 7,
      cols: 7,
      walls: [
        [0, 0],
        [0, 1],
      ] as [number, number][],
      targets: [[3, 3]] as [number, number][],
      boxes: [[2, 2]] as [number, number][],
      player: [1, 1] as [number, number],
    };
    const diffWalls = {
      ...base,
      walls: [
        [0, 0],
        [1, 2],
      ] as [number, number][],
    };
    const diffTargets = {
      ...base,
      targets: [[4, 4]] as [number, number][],
    };

    assert.notEqual(
      buildSokobanBoardSignature(base),
      buildSokobanBoardSignature(diffWalls),
    );
    assert.notEqual(
      buildSokobanBoardSignature(base),
      buildSokobanBoardSignature(diffTargets),
    );
  });
});

describe("Bridge Lab environment signature & stress color gating", () => {
  const baseState = {
    kind: "static",
    span_m: 12,
    deck_y: 0,
    water_y: -4,
    budget: 2500,
    nodes: [],
    fixed_members: [],
    submitted_members: [],
    supports: [],
    anchors: [],
    keepout_rects: [
      { id: "k1", label: "Zone", kind: "no_build", minX_m: 2, maxX_m: 8, minY_m: 1, maxY_m: 4 },
    ],
    build_bounds: { minX_m: 0, maxX_m: 12, minY_m: -3, maxY_m: 2 },
    vehicle_positions: [],
    leaf_angles: { main: 0 },
    docks: [{ id: "dock", x_m: 8, y_m: 4 }],
    passed: true,
    valid: true,
    cost: 1800,
    first_failure: null,
  };

  it("changes env signature when deck_y, build_bounds, keepout coords, or dock coords change", () => {
    const s0 = buildBridgeEnvSignature(baseState);
    assert.notEqual(s0, buildBridgeEnvSignature({ ...baseState, deck_y: 1.5 }));
    assert.notEqual(
      s0,
      buildBridgeEnvSignature({
        ...baseState,
        build_bounds: { minX_m: 0, maxX_m: 12, minY_m: -4, maxY_m: 2 },
      }),
    );
    assert.notEqual(
      s0,
      buildBridgeEnvSignature({
        ...baseState,
        keepout_rects: [
          { id: "k1", label: "Zone", kind: "no_build", minX_m: 3, maxX_m: 8, minY_m: 1, maxY_m: 4 },
        ],
      }),
    );
    assert.notEqual(
      s0,
      buildBridgeEnvSignature({
        ...baseState,
        docks: [{ id: "dock", x_m: 9, y_m: 5 }],
      }),
    );
  });

  it("never highlights passing bridge peak-stress member as failure red", () => {
    const passingState = {
      passed: true,
      first_failure: null,
    };
    const memberPeak = { id: "m1", stress_ratio: 0.72 };
    assert.equal(
      isBridgeMemberFailure(memberPeak, passingState, { type: "pass" }),
      false,
    );
    assert.equal(
      isBridgeMemberFailure(memberPeak, passingState, { type: "load_sweep" }),
      false,
    );

    const failingState = {
      passed: false,
      first_failure: { limit: { id: "m1", ratio: 0.99 } },
    };
    assert.equal(
      isBridgeMemberFailure(memberPeak, failingState, { type: "fail" }),
      true,
    );
    assert.equal(
      isBridgeMemberFailure({ id: "m2", stress_ratio: 1.08 }, passingState, {
        type: "load_sweep",
      }),
      true,
    );
  });
});

describe("Custom leaderboard frontend aggregation", () => {
  it("populates entry.games for heatmap & respects is_complete filtering", () => {
    const makeRun = (overrides: Partial<RunRecord>): RunRecord => ({
      run_id: "r1",
      batch_id: "b1",
      game_id: "sokoban",
      model: "model-a",
      llm_type: "openai_completion",
      thinking: "none",
      suite_type: "custom",
      suite_id: "custom-1",
      suite_version: "custom",
      rules_version: "1.0",
      game_file_hash: "gh1",
      suite_manifest_hash: "mh1",
      is_complete: true,
      started_at: "2026-12-05T01:00:00Z",
      finished_at: "2026-12-05T01:05:00Z",
      status: "complete",
      passed_count: 5,
      total_count: 9,
      weighted_score: 10,
      max_weighted_score: 18,
      total_input_tokens: 1000,
      cache_read_tokens: 0,
      cache_creation_tokens: 0,
      total_output_tokens: 200,
      total_tokens: 1200,
      total_duration_ms: 4000,
      total_steps: 20,
      truncated_levels: 0,
      ...overrides,
    });

    const runs = [
      makeRun({ run_id: "r_complete", model: "alpha", is_complete: true, weighted_score: 14 }),
      makeRun({ run_id: "r_partial", model: "beta", is_complete: false, weighted_score: 18 }),
    ];

    const completeOnly = aggregateRunsFrontend(runs.filter((r) => r.is_complete));
    assert.equal(completeOnly.length, 1);
    assert.equal(completeOnly[0].model, "alpha");
    assert.equal(completeOnly[0].games?.sokoban?.run_id, "r_complete");

    const withPartial = aggregateRunsFrontend(runs);
    assert.equal(withPartial.length, 2);
    assert.equal(withPartial[0].games?.sokoban?.run_id, "r_partial");
  });
});

describe("Official leaderboard partial-coverage isolation", () => {
  it("keeps models missing a cohort game off the full board and ranks them separately", () => {
    const run = (id: string, model: string, game_id: string, weighted_score: number): RunRecord => ({
      run_id: id,
      batch_id: "b1",
      game_id,
      model,
      llm_type: "openai_completion",
      thinking: "none",
      suite_type: "official",
      suite_id: "v0.1",
      suite_version: "v0.1",
      rules_version: "1.0",
      game_file_hash: `h_${game_id}`,
      suite_manifest_hash: "mh",
      is_complete: true,
      started_at: "2026-12-05T01:00:00Z",
      finished_at: "2026-12-05T01:05:00Z",
      status: "complete",
      passed_count: 5,
      total_count: 27,
      weighted_score,
      max_weighted_score: 54,
      total_input_tokens: 100,
      cache_read_tokens: 0,
      cache_creation_tokens: 0,
      total_output_tokens: 10,
      total_tokens: 110,
      total_duration_ms: 1000,
      total_steps: 5,
      truncated_levels: 0,
    });
    const entries = aggregateRunsFrontend([
      run("a1", "full-a", "sokoban", 10),
      run("a2", "full-a", "cube", 5),
      run("b1", "part-b", "sokoban", 50),
      run("c1", "part-c", "cube", 20),
    ]);
    // Mixed aggregation would rank part-b first by raw score.
    assert.equal(entries[0].model, "part-b");

    const split = partitionByCoverage(entries, ["sokoban", "cube"]);
    assert.deepEqual(
      split.full.map((e) => [e.rank, e.model]),
      [[1, "full-a"]],
    );
    assert.deepEqual(
      split.partial.map((e) => [e.rank, e.model]),
      [
        [1, "part-b"],
        [2, "part-c"],
      ],
    );
    // Single-game filter: every model covering that game is on the full board.
    const sokobanOnly = partitionByCoverage(entries, ["sokoban"]);
    assert.deepEqual(sokobanOnly.full.map((e) => e.model).sort(), ["full-a", "part-b"]);
  });
});

describe("LiveSocketClient level transitions & interrupted batch handling", () => {
  it("replaces pending frames at both level boundaries and preserves interrupted status", () => {
    const queuedCalls: Array<{ slotId: number; frames: Snapshot[]; reset: boolean }> = [];
    const client = new LiveSocketClient({
      onFramesQueued: (slotId, frames, reset = false) => {
        queuedCalls.push({ slotId, frames, reset });
      },
    });

    const snap1: Snapshot = { schema_version: 1, game_id: "sokoban", state: { rows: 7, cols: 7 } };
    const finalSnap: Snapshot = { ...snap1, state: { ...snap1.state, solved: true } };
    const snap2: Snapshot = { schema_version: 1, game_id: "sokoban", state: { rows: 8, cols: 8 } };

    client.ingestEnvelope({
      type: "batch_started",
      seq: 1,
      ts_ms: 100,
      payload: { batch_id: "b1", suite_type: "official", suite_id: "v0.1", games: ["sokoban"], models: [] },
    });
    client.ingestEnvelope({
      type: "level_started",
      seq: 2,
      ts_ms: 110,
      payload: { slot: 0, level_id: "sokoban-easy-01", snapshot: snap1 },
    });
    client.ingestEnvelope({
      type: "frame_emitted",
      seq: 3,
      ts_ms: 120,
      payload: { slot: 0, frames: [snap1, snap1] },
    });
    client.ingestEnvelope({
      type: "level_finished",
      seq: 4,
      ts_ms: 130,
      payload: { slot: 0, level_id: "sokoban-easy-01", passed: true, snapshot: finalSnap },
    });
    assert.equal(client.getState().slots["0"].current_level?.snapshot, finalSnap);
    assert.equal(client.getState().slots["0"].passed_levels, 1);

    client.ingestEnvelope({
      type: "level_started",
      seq: 5,
      ts_ms: 140,
      payload: { slot: 0, level_id: "sokoban-easy-02", snapshot: snap2 },
    });
    client.ingestEnvelope({
      type: "batch_finished",
      seq: 6,
      ts_ms: 150,
      payload: { batch_id: "b1", status: "interrupted", interrupted: true, common_level_keys: null, ranking: [] },
    });

    assert.deepEqual(queuedCalls, [
      { slotId: 0, frames: [snap1], reset: true },
      { slotId: 0, frames: [snap1, snap1], reset: false },
      { slotId: 0, frames: [finalSnap], reset: true },
      { slotId: 0, frames: [snap2], reset: true },
    ]);
    assert.equal(client.getState().slots["0"].current_level?.snapshot, snap2);
    assert.equal(client.getState().batch?.status, "interrupted");
    assert.equal(client.getState().batch?.common_level_keys, null);
  });

  it("seeds resumed slot progress from model_started and accumulates level_finished", () => {
    const client = new LiveSocketClient();
    client.ingestEnvelope({
      type: "slot_assigned",
      seq: 1,
      ts_ms: 100,
      payload: { slot: 0, model: "m-resume", thinking: "max", llm_type: "openai_completion" },
    });
    client.ingestEnvelope({
      type: "model_started",
      seq: 2,
      ts_ms: 110,
      payload: {
        slot: 0,
        model: "m-resume",
        thinking: "max",
        games: ["blackbox", "pegs"],
        total_levels: 180,
        passed_count: 79,
        completed_count: 174,
        weighted_score: 145.35,
        max_weighted_score: 450,
        total_input_tokens: 1200000,
        cache_read_tokens: 300000,
        cache_creation_tokens: 50000,
        total_output_tokens: 400000,
        total_duration_ms: 900000,
        total_steps: 512,
      },
    });
    const seeded = client.getState().slots["0"];
    assert.equal(seeded.passed_levels, 79);
    assert.equal(seeded.completed_levels, 174);
    assert.equal(seeded.weighted_score, 145.35);
    assert.equal(seeded.max_weighted_score, 450);
    assert.equal(seeded.model_input_tokens, 1200000);
    assert.equal(seeded.model_cache_read_tokens, 300000);
    assert.equal(seeded.model_cache_creation_tokens, 50000);
    assert.equal(seeded.model_output_tokens, 400000);
    assert.equal(seeded.model_duration_ms, 900000);
    assert.equal(seeded.model_steps, 512);

    client.ingestEnvelope({
      type: "level_finished",
      seq: 3,
      ts_ms: 120,
      payload: {
        slot: 0,
        game_id: "pegs",
        level_id: "pegs-easy-05",
        passed: true,
        score: 1.15,
        input_tokens: 1000,
        cache_read_tokens: 200,
        cache_creation_tokens: 100,
        output_tokens: 500,
        duration_ms: 15000,
        steps: 8,
      },
    });
    const afterLevel = client.getState().slots["0"];
    assert.equal(afterLevel.passed_levels, 80);
    assert.equal(afterLevel.completed_levels, 175);
    assert.equal(Number(afterLevel.weighted_score.toFixed(2)), 146.5);
    assert.equal(afterLevel.model_input_tokens, 1201000);
    assert.equal(afterLevel.model_cache_read_tokens, 300200);
    assert.equal(afterLevel.model_cache_creation_tokens, 50100);
    assert.equal(afterLevel.model_output_tokens, 400500);
    assert.equal(afterLevel.model_duration_ms, 915000);
    assert.equal(afterLevel.model_steps, 520);
  });
});

describe("RunDetailPage resumed attempt deduplication", () => {
  it("keeps only the latest attempt per level_id when a run was resumed", () => {
    const makeAttempt = (overrides: Partial<AttemptIndexEntry>): AttemptIndexEntry => ({
      attempt_id: "att-1",
      run_id: "run-resumed",
      batch_id: "batch-1",
      game_id: "sokoban",
      level_id: "easy-01",
      puzzle_hash: "ph-1",
      tier: "easy",
      model: "model-x",
      thinking: "none",
      suite_type: "official",
      suite_id: "v1.0",
      suite_version: "v1.0",
      is_complete: true,
      passed: false,
      score: 0,
      terminal: "api_error",
      steps: 1,
      tool_calls: 1,
      chances_used: 1,
      input_tokens: 100,
      cache_read_tokens: 0,
      cache_creation_tokens: 0,
      output_tokens: 20,
      duration_ms: 500,
      truncated_turns: 0,
      started_at: "2026-12-05T01:00:00Z",
      finished_at: "2026-12-05T01:00:01Z",
      extra_metrics: {},
      replay_url: null,
      ...overrides,
    });

    const items: AttemptIndexEntry[] = [
      makeAttempt({
        attempt_id: "att-e01-fail",
        level_id: "easy-01",
        passed: false,
        terminal: "api_error",
        started_at: "2026-12-05T01:00:00Z",
      }),
      makeAttempt({
        attempt_id: "att-e02-pass",
        level_id: "easy-02",
        passed: true,
        score: 1,
        terminal: "solved",
        started_at: "2026-12-05T01:01:00Z",
      }),
      makeAttempt({
        attempt_id: "att-e01-resumed",
        level_id: "easy-01",
        passed: true,
        score: 1,
        terminal: "solved",
        started_at: "2026-12-05T02:00:00Z",
      }),
    ];

    const deduped = dedupLatestAttemptsForRun(items, "run-resumed");
    assert.equal(deduped.length, 2);
    assert.deepEqual(
      deduped.map((a) => [a.level_id, a.attempt_id, a.terminal]),
      [
        ["easy-01", "att-e01-resumed", "solved"],
        ["easy-02", "att-e02-pass", "solved"],
      ],
    );
  });
});

describe("LeaderboardPage legacy suite filtering", () => {
  it("keeps imported legacy runs with is_complete=false and filters by game/thinking", () => {
    const makeRun = (overrides: Partial<RunRecord>): RunRecord => ({
      run_id: "r-leg-1",
      batch_id: "b-leg-1",
      game_id: "sokoban",
      model: "legacy-model",
      llm_type: "",
      thinking: "none",
      suite_type: "legacy",
      suite_id: "legacy",
      suite_version: "legacy",
      rules_version: "legacy",
      game_file_hash: "legacy",
      suite_manifest_hash: "",
      is_complete: false,
      started_at: "2026-11-23T21:35:51Z",
      finished_at: "2026-11-23T21:35:51Z",
      status: "legacy_imported",
      passed_count: 4,
      total_count: 6,
      weighted_score: 7,
      max_weighted_score: 10,
      total_input_tokens: 0,
      cache_read_tokens: 0,
      cache_creation_tokens: 0,
      total_output_tokens: 0,
      total_tokens: 0,
      total_duration_ms: 15000,
      total_steps: 20,
      truncated_levels: 0,
      ...overrides,
    });

    const runs: RunRecord[] = [
      makeRun({ run_id: "r-leg-soko", game_id: "sokoban", model: "legacy-a", weighted_score: 7 }),
      makeRun({ run_id: "r-leg-cube", game_id: "cube", model: "legacy-a", weighted_score: 5 }),
      makeRun({ run_id: "r-off", suite_type: "official", is_complete: true, model: "off-b" }),
    ];

    const allLegacy = filterLegacyRuns(runs, "all", "all");
    assert.equal(allLegacy.length, 2);
    const agg = aggregateRunsFrontend(allLegacy);
    assert.equal(agg.length, 1);
    assert.equal(agg[0].model, "legacy-a");
    assert.equal(agg[0].weighted_score, 12);
    assert.equal(agg[0].games_completed, 2);

    const cubeOnly = filterLegacyRuns(runs, "all", "cube");
    assert.deepEqual(cubeOnly.map((r) => r.run_id), ["r-leg-cube"]);
  });
});

describe("FreeCell 3D card face clearance & thin rounded box sizing", () => {
  it("preserves requested thickness on thin rounded boxes instead of inflating core height", () => {
    for (const [w, h, d, r] of [
      [0.9, 0.028, 1.28, 0.045],
      [0.98, 0.04, 1.36, 0.06],
      [0.92, 0.02, 0.92, 0.03],
    ]) {
      const geom = createRoundedBoxGeometry(w, h, d, r, 2);
      geom.computeBoundingBox();
      const box = geom.boundingBox!;
      const actualH = box.max.y - box.min.y;
      assert.ok(
        Math.abs(actualH - h) < 0.001,
        `expected height ~${h}, got ${actualH}`,
      );
      geom.dispose();
    }
  });

  it("places every FreeCell card face strictly above its card body top surface", () => {
    const scene = new THREE.Scene();
    const renderer = new FreeCellSceneRenderer();
    const snap: Snapshot = {
      schema_version: 1,
      game_id: "freecell",
      state: {
        max_rank: 6,
        freecells: ["AS", null, null, null],
        foundations: [["AH"], [], [], []],
        columns: [["10C", "KD"], ["5H"], [], [], [], [], [], []],
      },
      meta: { foundation_count: 1, total_cards: 5, total_steps: 2, solved: false },
      anim_hint: { type: "idle" },
    };
    renderer.init(scene, snap);

    let cardGroupsChecked = 0;
    scene.traverse((obj) => {
      if (obj instanceof THREE.Group && obj.children.length === 2) {
        const [body, face] = obj.children;
        if (
          body instanceof THREE.Mesh &&
          face instanceof THREE.Mesh &&
          face.geometry instanceof THREE.PlaneGeometry
        ) {
          body.geometry.computeBoundingBox();
          const bodyTopY = body.geometry.boundingBox!.max.y;
          assert.ok(
            face.position.y > bodyTopY + 0.001,
            `card face y=${face.position.y} must sit strictly above body top y=${bodyTopY}`,
          );
          cardGroupsChecked += 1;
        }
      }
    });
    assert.equal(cardGroupsChecked, 5);
    renderer.dispose();
  });
});
