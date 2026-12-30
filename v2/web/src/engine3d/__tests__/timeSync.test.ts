import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  buildSharedCompressedTimeline,
  computeFinishMedals,
  evaluateStepSyncState,
  evaluateTimeSyncState,
  filterComparableAttempts,
  getStepSyncBounds,
} from "../timeSync.ts";
import type { AttemptIndexEntry, ReplayTurn, Snapshot } from "../../types.ts";

function makeSnap(tag: string, step = 0): Snapshot {
  return {
    schema_version: 1,
    game_id: "cube",
    state: { tag, step },
    meta: { solved: tag === "solved" },
    anim_hint: { type: step === 0 ? "idle" : "rotate_face", total_batch_steps: 999 },
  };
}

function makeTurn(
  turnIdx: number,
  tStart: number,
  tLlmEnd: number,
  tEnd: number,
  frameCount = 1,
): ReplayTurn {
  const frames: Snapshot[] = [];
  for (let i = 0; i < frameCount; i++) {
    frames.push(makeSnap(`t${turnIdx}_f${i}`, i + 1));
  }
  return {
    turn_idx: turnIdx,
    t_start_ms: tStart,
    t_llm_end_ms: tLlmEnd,
    t_end_ms: tEnd,
    action_label: `act_${turnIdx}`,
    tool_calls: [],
    result_summary: `res_${turnIdx}`,
    assistant_text_excerpt: "",
    reasoning_excerpt: "",
    input_tokens: 100,
    cache_read_tokens: 0,
    cache_creation_tokens: 0,
    output_tokens: 20,
    truncated_before_turn: 0,
    frames,
  };
}

function makeAttempt(overrides: Partial<AttemptIndexEntry>): AttemptIndexEntry {
  return {
    attempt_id: "att_default",
    run_id: "run_1",
    batch_id: "batch_1",
    game_id: "sokoban",
    level_id: "sokoban-easy-01",
    puzzle_hash: "hash_alpha",
    tier: "easy",
    model: "model-a",
    thinking: "none",
    suite_type: "custom",
    suite_id: "custom-1",
    suite_version: "custom",
    is_complete: true,
    passed: true,
    score: 1.0,
    terminal: "solved",
    steps: 10,
    tool_calls: 2,
    chances_used: 1,
    input_tokens: 500,
    cache_read_tokens: 0,
    cache_creation_tokens: 0,
    output_tokens: 100,
    duration_ms: 12000,
    truncated_turns: 0,
    started_at: "2026-12-05T00:00:00Z",
    finished_at: "2026-12-05T00:00:12Z",
    extra_metrics: {},
    replay_url: "data/replays/att_default.json",
    ...overrides,
  };
}

describe("filterComparableAttempts (Review Focus #4)", () => {
  it("matches strictly by puzzle_hash even when level_id is identical", () => {
    const attempts = [
      makeAttempt({
        attempt_id: "att_official_a",
        model: "claude-opus",
        suite_type: "official",
        suite_id: "v0.1",
        level_id: "sokoban-easy-01",
        puzzle_hash: "hash_same_001",
      }),
      makeAttempt({
        attempt_id: "att_official_b",
        model: "gpt-5",
        suite_type: "official",
        suite_id: "v0.1",
        level_id: "sokoban-easy-01",
        puzzle_hash: "hash_same_001",
      }),
      makeAttempt({
        attempt_id: "att_custom_collision",
        model: "deepseek",
        suite_type: "custom",
        suite_id: "custom-20261205-9999",
        level_id: "sokoban-easy-01",
        puzzle_hash: "hash_different_custom_999",
      }),
    ];

    const filtered = filterComparableAttempts(attempts, "hash_same_001");
    assert.deepEqual(
      filtered.map((a) => a.attempt_id),
      ["att_official_a", "att_official_b"],
    );
    assert.deepEqual(filterComparableAttempts(attempts, ""), []);
    assert.deepEqual(filterComparableAttempts(attempts, "missing_hash"), []);
  });
});

describe("buildSharedCompressedTimeline", () => {
  it("preserves strict finish ordering t'(A) < t'(C) < t'(B) across 12s / 18s / 15s runs", () => {
    // A: 12s, C: 15s, B: 18s
    const runA = [
      makeTurn(0, 0, 5500, 6000, 2),
      makeTurn(1, 6000, 11500, 12000, 2),
    ];
    const runB = [
      makeTurn(0, 0, 8000, 8500, 2),
      makeTurn(1, 8500, 17500, 18000, 2),
    ];
    const runC = [
      makeTurn(0, 0, 7000, 7500, 2),
      makeTurn(1, 7500, 14500, 15000, 2),
    ];

    const timeline = buildSharedCompressedTimeline([runA, runB, runC], 800);

    const tPrimeA = timeline.toCompressedMs(12000);
    const tPrimeC = timeline.toCompressedMs(15000);
    const tPrimeB = timeline.toCompressedMs(18000);

    assert.ok(tPrimeA < tPrimeC, `expected t'(A)=${tPrimeA} < t'(C)=${tPrimeC}`);
    assert.ok(tPrimeC < tPrimeB, `expected t'(C)=${tPrimeC} < t'(B)=${tPrimeB}`);
    assert.ok(timeline.totalCompressedMs < 18000);
    assert.ok(timeline.idleSavedMs > 5000);
  });

  it("never compresses intervals where any active run is executing tool actions", () => {
    // Run A executes during [3000, 4000] while Run B is still thinking [0, 6000].
    // Only [0, 3000] has BOTH runs simultaneously waiting; [3000, 4000] MUST remain 1000ms (1:1).
    const runA = [makeTurn(0, 0, 3000, 4000, 1)];
    const runB = [makeTurn(0, 0, 6000, 6500, 1)];

    const timeline = buildSharedCompressedTimeline([runA, runB], 500);

    const tAt3000 = timeline.toCompressedMs(3000);
    const tAt4000 = timeline.toCompressedMs(4000);
    assert.equal(tAt3000, 500);
    assert.equal(tAt4000 - tAt3000, 1000);

    // [4000, 6000]: Run A has finished, only Run B is active and waiting -> compressed to 500ms.
    const tAt6000 = timeline.toCompressedMs(6000);
    assert.equal(tAt6000 - tAt4000, 500);

    // [6000, 6500]: Run B executes -> 500ms (1:1).
    const tAt6500 = timeline.toCompressedMs(6500);
    assert.equal(tAt6500 - tAt6000, 500);
  });

  it("preserves strict monotonicity even when maxIdleMs=0 and supports accurate round-trips", () => {
    const runA = [makeTurn(0, 0, 12000, 12000, 0)];
    const runC = [makeTurn(0, 0, 15000, 15000, 0)];
    const runB = [makeTurn(0, 0, 18000, 18000, 0)];

    const timeline = buildSharedCompressedTimeline([runA, runB, runC], 0);
    const a = timeline.toCompressedMs(12000);
    const c = timeline.toCompressedMs(15000);
    const b = timeline.toCompressedMs(18000);
    assert.ok(a < c && c < b, `strict monotonicity failed: a=${a}, c=${c}, b=${b}`);

    for (const sample of [0, 3500, 12000, 13500, 15000, 18000]) {
      const comp = timeline.toCompressedMs(sample);
      const back = timeline.toRawMs(comp);
      assert.ok(Math.abs(back - sample) < 1e-6, `round-trip mismatch at ${sample}: got ${back}`);
    }
  });
});

describe("computeFinishMedals", () => {
  it("ranks by raw unmodified duration_ms and passed status regardless of timeline compression", () => {
    const a = makeAttempt({ attempt_id: "att_a", model: "A", duration_ms: 12000, passed: true });
    const b = makeAttempt({ attempt_id: "att_b", model: "B", duration_ms: 18000, passed: true });
    const c = makeAttempt({ attempt_id: "att_c", model: "C", duration_ms: 15000, passed: true });
    const d = makeAttempt({ attempt_id: "att_d", model: "D", duration_ms: 4000, passed: false, terminal: "deadlock" });

    const medals = computeFinishMedals([b, d, c, a]);
    assert.equal(medals.att_a.rank, 1);
    assert.equal(medals.att_a.duration_ms, 12000);
    assert.equal(medals.att_c.rank, 2);
    assert.equal(medals.att_b.rank, 3);
    // Failed attempt cannot beat any passed attempt even with shorter raw duration
    assert.equal(medals.att_d.rank, 4);
    assert.equal(medals.att_d.passed, false);
  });
});

describe("Step Sync (turn_idx indexing & sub-frame mapping)", () => {
  it("maps multi-step batch sub-frames across [turn_idx, turn_idx + 1) using frames.length", () => {
    const init = makeSnap("init", 0);
    const fin = makeSnap("solved", 99);
    const turns = [makeTurn(0, 0, 100, 150, 4), makeTurn(1, 150, 250, 300, 2)];

    const bounds = getStepSyncBounds([turns]);
    assert.equal(bounds.minTurnIdx, 0);
    assert.equal(bounds.maxStepCursor, 2);

    // Turn 0 has 4 frames (even though anim_hint.total_batch_steps is mocked as 999)
    const s0 = evaluateStepSyncState(turns, init, fin, 0.0);
    assert.equal((s0.snapshot.state as { tag: string }).tag, "t0_f0");
    assert.equal(s0.turnIdx, 0);
    assert.equal(s0.subFrameIndex, 0);

    const s1 = evaluateStepSyncState(turns, init, fin, 0.3);
    assert.equal((s1.snapshot.state as { tag: string }).tag, "t0_f1");
    assert.equal((s1.prevSnapshot.state as { tag: string }).tag, "t0_f0");

    const s3 = evaluateStepSyncState(turns, init, fin, 0.9);
    assert.equal((s3.snapshot.state as { tag: string }).tag, "t0_f3");

    // Turn 1 maps across [1, 2)
    const sTurn1A = evaluateStepSyncState(turns, init, fin, 1.1);
    assert.equal((sTurn1A.snapshot.state as { tag: string }).tag, "t1_f0");
    assert.equal(sTurn1A.turnIdx, 1);

    const sTurn1B = evaluateStepSyncState(turns, init, fin, 1.8);
    assert.equal((sTurn1B.snapshot.state as { tag: string }).tag, "t1_f1");

    // Beyond max turn -> final_snapshot
    const sDone = evaluateStepSyncState(turns, init, fin, 2.0);
    assert.equal((sDone.snapshot.state as { tag: string }).tag, "solved");
    assert.equal(sDone.finished, true);
  });

  it("supports 1-based turn_idx produced by Python runner cleanly", () => {
    const init = makeSnap("init", 0);
    const fin = makeSnap("solved", 99);
    const turns = [makeTurn(1, 0, 500, 600, 2)];

    const pre = evaluateStepSyncState(turns, init, fin, 0.5);
    assert.equal((pre.snapshot.state as { tag: string }).tag, "init");
    assert.equal(pre.finished, false);

    const mid = evaluateStepSyncState(turns, init, fin, 1.6);
    assert.equal((mid.snapshot.state as { tag: string }).tag, "t1_f1");
    assert.equal(mid.turnIdx, 1);

    const end = evaluateStepSyncState(turns, init, fin, 2.0);
    assert.equal((end.snapshot.state as { tag: string }).tag, "solved");
    assert.equal(end.finished, true);
  });
});

describe("Time Sync frame evaluation", () => {
  it("reports thinking during [t_start_ms, t_llm_end_ms] and plays sub-frames after t_llm_end_ms", () => {
    const init = makeSnap("init", 0);
    const fin = makeSnap("solved", 99);
    const turns = [makeTurn(1, 0, 5000, 5400, 2)];

    const thinking = evaluateTimeSyncState(turns, init, fin, 2500, 5400);
    assert.equal(thinking.isThinking, true);
    assert.equal((thinking.snapshot.state as { tag: string }).tag, "init");

    const acting = evaluateTimeSyncState(turns, init, fin, 5250, 5400);
    assert.equal(acting.isThinking, false);
    assert.equal((acting.snapshot.state as { tag: string }).tag, "t1_f1");

    const done = evaluateTimeSyncState(turns, init, fin, 5400, 5400);
    assert.equal(done.finished, true);
    assert.equal((done.snapshot.state as { tag: string }).tag, "solved");
  });
});
