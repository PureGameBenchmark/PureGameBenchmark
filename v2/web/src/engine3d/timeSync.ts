import type { AttemptIndexEntry, ReplayTurn, Snapshot } from "../types.ts";

export interface FinishMedal {
  attempt_id: string;
  rank: number;
  label: string;
  passed: boolean;
  duration_ms: number;
}

export interface TimelineSegment {
  rawStartMs: number;
  rawEndMs: number;
  compressedStartMs: number;
  compressedEndMs: number;
  isCompressedIdle: boolean;
}

export interface SharedCompressedTimeline {
  segments: TimelineSegment[];
  totalRawMs: number;
  totalCompressedMs: number;
  idleSavedMs: number;
  toCompressedMs(rawMs: number): number;
  toRawMs(compressedMs: number): number;
}

export interface StepSyncEvaluation {
  snapshot: Snapshot;
  prevSnapshot: Snapshot;
  turn: ReplayTurn | null;
  turnIdx: number;
  subFrameIndex: number;
  subFrameCount: number;
  localProgress: number;
  finished: boolean;
}

export interface TimeSyncEvaluation {
  snapshot: Snapshot;
  prevSnapshot: Snapshot;
  turn: ReplayTurn | null;
  turnIdx: number;
  isThinking: boolean;
  localProgress: number;
  finished: boolean;
}

export interface StepSyncBounds {
  minTurnIdx: number;
  maxStepCursor: number;
}

/**
 * Filter attempts strictly by canonical `puzzle_hash` so different puzzles
 * sharing the same human-readable `level_id` (e.g. custom suites) never mix.
 */
export function filterComparableAttempts<T extends { puzzle_hash: string }>(
  attempts: readonly T[],
  targetPuzzleHash: string,
): T[] {
  if (!targetPuzzleHash) {
    return [];
  }
  return attempts.filter((attempt) => attempt.puzzle_hash === targetPuzzleHash);
}

export type FinishRankInput = Pick<
  AttemptIndexEntry,
  "attempt_id" | "passed" | "duration_ms"
> &
  Partial<Pick<AttemptIndexEntry, "steps" | "input_tokens" | "output_tokens">>;

/**
 * Compute per-pane finish medals strictly from raw unmodified `duration_ms`
 * and `passed` status (passed always outranks failed; lower raw duration wins).
 */
export function computeFinishMedals(
  attempts: readonly FinishRankInput[],
): Record<string, FinishMedal> {
  const sorted = [...attempts].sort((a, b) => {
    if (a.passed !== b.passed) {
      return a.passed ? -1 : 1;
    }
    if (a.duration_ms !== b.duration_ms) {
      return a.duration_ms - b.duration_ms;
    }
    const stepsA = a.steps ?? 0;
    const stepsB = b.steps ?? 0;
    if (stepsA !== stepsB) {
      return stepsA - stepsB;
    }
    const tokA = (a.input_tokens ?? 0) + (a.output_tokens ?? 0);
    const tokB = (b.input_tokens ?? 0) + (b.output_tokens ?? 0);
    if (tokA !== tokB) {
      return tokA - tokB;
    }
    return a.attempt_id.localeCompare(b.attempt_id);
  });

  const out: Record<string, FinishMedal> = {};
  let prevRank = 0;
  let prevPassed: boolean | null = null;
  let prevDuration: number | null = null;

  sorted.forEach((item, index) => {
    const rank =
      prevPassed === item.passed && prevDuration === item.duration_ms
        ? prevRank
        : index + 1;
    prevRank = rank;
    prevPassed = item.passed;
    prevDuration = item.duration_ms;

    out[item.attempt_id] = {
      attempt_id: item.attempt_id,
      rank,
      label: `#${rank}`,
      passed: item.passed,
      duration_ms: item.duration_ms,
    };
  });
  return out;
}

interface Interval {
  start: number;
  end: number;
}

function mergeIntervals(intervals: Interval[]): Interval[] {
  if (intervals.length === 0) {
    return [];
  }
  const sorted = [...intervals].sort((a, b) => a.start - b.start || a.end - b.end);
  const merged: Interval[] = [{ ...sorted[0] }];
  for (let i = 1; i < sorted.length; i++) {
    const cur = sorted[i];
    const last = merged[merged.length - 1];
    if (cur.start <= last.end + 1e-6) {
      last.end = Math.max(last.end, cur.end);
    } else {
      merged.push({ ...cur });
    }
  }
  return merged;
}

function pointInIntervals(t: number, intervals: readonly Interval[]): boolean {
  for (const iv of intervals) {
    if (t >= iv.start && t <= iv.end) {
      return true;
    }
  }
  return false;
}

/**
 * Build a single shared strictly-increasing piecewise-linear time mapping
 * across 1..3 runs, compressing ONLY intervals where all active runs are
 * simultaneously waiting for LLM output. Strict monotonicity preserves exact
 * finish order t'(A) < t'(C) < t'(B).
 */
export function buildSharedCompressedTimeline(
  runs: readonly (readonly ReplayTurn[])[],
  maxIdleMs = 800,
  rawDurationsMs?: readonly number[],
): SharedCompressedTimeline {
  const runEnds: number[] = [];
  const runIdles: Interval[][] = [];
  const boundarySet = new Set<number>([0]);

  runs.forEach((turns, runIndex) => {
    let lastEnd = 0;
    for (const turn of turns) {
      lastEnd = Math.max(lastEnd, turn.t_start_ms, turn.t_llm_end_ms, turn.t_end_ms);
    }
    const explicitDur = rawDurationsMs?.[runIndex] ?? 0;
    const runEnd = Math.max(0, lastEnd, explicitDur);
    runEnds.push(runEnd);
    boundarySet.add(runEnd);

    const idles: Interval[] = [];
    let cursor = 0;
    const ordered = [...turns].sort((a, b) => a.t_start_ms - b.t_start_ms);
    for (const turn of ordered) {
      const tStart = Math.max(0, Math.min(runEnd, turn.t_start_ms));
      const tLlmEnd = Math.max(tStart, Math.min(runEnd, turn.t_llm_end_ms));
      const tEnd = Math.max(tLlmEnd, Math.min(runEnd, turn.t_end_ms));

      if (tStart > cursor + 1e-6) {
        idles.push({ start: cursor, end: tStart });
      }
      if (tLlmEnd > tStart + 1e-6) {
        idles.push({ start: tStart, end: tLlmEnd });
      }
      boundarySet.add(tStart);
      boundarySet.add(tLlmEnd);
      boundarySet.add(tEnd);
      cursor = Math.max(cursor, tEnd);
    }
    if (runEnd > cursor + 1e-6) {
      idles.push({ start: cursor, end: runEnd });
    }
    runIdles.push(mergeIntervals(idles));
  });

  const totalRawMs = runEnds.reduce((mx, v) => Math.max(mx, v), 0);
  if (totalRawMs <= 0) {
    return {
      segments: [],
      totalRawMs: 0,
      totalCompressedMs: 0,
      idleSavedMs: 0,
      toCompressedMs: (ms: number) => Math.max(0, ms),
      toRawMs: (ms: number) => Math.max(0, ms),
    };
  }

  const boundaries = Array.from(boundarySet)
    .filter((b) => Number.isFinite(b) && b >= 0 && b <= totalRawMs)
    .sort((a, b) => a - b);

  // Deduplicate near-identical boundaries
  const uniqueBounds: number[] = [];
  for (const b of boundaries) {
    if (
      uniqueBounds.length === 0 ||
      b - uniqueBounds[uniqueBounds.length - 1] > 1e-6
    ) {
      uniqueBounds.push(b);
    }
  }
  if (uniqueBounds[uniqueBounds.length - 1] < totalRawMs - 1e-6) {
    uniqueBounds.push(totalRawMs);
  }

  interface RawChunk {
    rawStartMs: number;
    rawEndMs: number;
    isCompressedIdle: boolean;
  }

  const chunks: RawChunk[] = [];
  for (let i = 0; i < uniqueBounds.length - 1; i++) {
    const a = uniqueBounds[i];
    const b = uniqueBounds[i + 1];
    if (b - a <= 1e-6) {
      continue;
    }
    const mid = (a + b) / 2;
    let activeCount = 0;
    let allIdle = true;

    for (let r = 0; r < runEnds.length; r++) {
      if (runEnds[r] >= b - 1e-6) {
        activeCount += 1;
        if (!pointInIntervals(mid, runIdles[r])) {
          allIdle = false;
          break;
        }
      }
    }

    const isIdle = activeCount > 0 && allIdle;
    const prev = chunks[chunks.length - 1];
    if (prev && prev.isCompressedIdle === isIdle) {
      prev.rawEndMs = b;
    } else {
      chunks.push({ rawStartMs: a, rawEndMs: b, isCompressedIdle: isIdle });
    }
  }

  const segments: TimelineSegment[] = [];
  let compCursor = 0;

  for (const ch of chunks) {
    const rawLen = ch.rawEndMs - ch.rawStartMs;
    let compLen = rawLen;
    if (ch.isCompressedIdle) {
      const targetCap = maxIdleMs <= 0 ? Math.min(rawLen, 1) : Math.min(rawLen, maxIdleMs);
      // Keep positive slope on every non-empty raw segment so strict ordering holds.
      compLen = Math.max(Math.min(rawLen, 0.5), targetCap);
    }
    segments.push({
      rawStartMs: ch.rawStartMs,
      rawEndMs: ch.rawEndMs,
      compressedStartMs: compCursor,
      compressedEndMs: compCursor + compLen,
      isCompressedIdle: ch.isCompressedIdle,
    });
    compCursor += compLen;
  }

  const totalCompressedMs = compCursor;
  const idleSavedMs = Math.max(0, totalRawMs - totalCompressedMs);

  const toCompressedMs = (rawMs: number): number => {
    if (rawMs <= 0 || segments.length === 0) {
      return 0;
    }
    if (rawMs >= totalRawMs) {
      return totalCompressedMs;
    }
    for (const seg of segments) {
      if (rawMs <= seg.rawEndMs + 1e-9) {
        const span = seg.rawEndMs - seg.rawStartMs;
        const frac = span > 0 ? Math.max(0, Math.min(1, (rawMs - seg.rawStartMs) / span)) : 0;
        return seg.compressedStartMs + frac * (seg.compressedEndMs - seg.compressedStartMs);
      }
    }
    return totalCompressedMs;
  };

  const toRawMs = (compressedMs: number): number => {
    if (compressedMs <= 0 || segments.length === 0) {
      return 0;
    }
    if (compressedMs >= totalCompressedMs) {
      return totalRawMs;
    }
    for (const seg of segments) {
      if (compressedMs <= seg.compressedEndMs + 1e-9) {
        const span = seg.compressedEndMs - seg.compressedStartMs;
        const frac =
          span > 0 ? Math.max(0, Math.min(1, (compressedMs - seg.compressedStartMs) / span)) : 0;
        return seg.rawStartMs + frac * (seg.rawEndMs - seg.rawStartMs);
      }
    }
    return totalRawMs;
  };

  return {
    segments,
    totalRawMs,
    totalCompressedMs,
    idleSavedMs,
    toCompressedMs,
    toRawMs,
  };
}

export function getStepSyncBounds(
  runs: readonly (readonly ReplayTurn[])[],
): StepSyncBounds {
  let minTurnIdx = Infinity;
  let maxTurnIdx = -1;
  let hasTurns = false;

  for (const turns of runs) {
    for (const t of turns) {
      hasTurns = true;
      minTurnIdx = Math.min(minTurnIdx, t.turn_idx);
      maxTurnIdx = Math.max(maxTurnIdx, t.turn_idx);
    }
  }

  if (!hasTurns) {
    return { minTurnIdx: 0, maxStepCursor: 0 };
  }
  return {
    minTurnIdx: Math.min(0, minTurnIdx),
    maxStepCursor: maxTurnIdx + 1,
  };
}

function getLastFrameOfTurn(turn: ReplayTurn, fallback: Snapshot): Snapshot {
  if (turn.frames.length > 0) {
    return turn.frames[turn.frames.length - 1];
  }
  return fallback;
}

/**
 * Evaluate state at fractional API `turn_idx` cursor (`[turn_idx, turn_idx + 1)`).
 * Multi-step sub-frames use `turn.frames.length` directly (never `total_batch_steps`).
 */
export function evaluateStepSyncState(
  turns: readonly ReplayTurn[],
  initialSnapshot: Snapshot,
  finalSnapshot: Snapshot,
  stepCursor: number,
): StepSyncEvaluation {
  if (turns.length === 0) {
    return {
      snapshot: stepCursor > 0 ? finalSnapshot : initialSnapshot,
      prevSnapshot: initialSnapshot,
      turn: null,
      turnIdx: 0,
      subFrameIndex: 0,
      subFrameCount: 0,
      localProgress: 1,
      finished: stepCursor > 0,
    };
  }

  const ordered = [...turns].sort((a, b) => a.turn_idx - b.turn_idx);
  const firstTurnIdx = ordered[0].turn_idx;
  const lastTurnIdx = ordered[ordered.length - 1].turn_idx;

  if (stepCursor < firstTurnIdx) {
    return {
      snapshot: initialSnapshot,
      prevSnapshot: initialSnapshot,
      turn: null,
      turnIdx: Math.floor(stepCursor),
      subFrameIndex: 0,
      subFrameCount: 0,
      localProgress: 1,
      finished: false,
    };
  }

  if (stepCursor >= lastTurnIdx + 1) {
    const lastTurn = ordered[ordered.length - 1];
    let prevSnap = initialSnapshot;
    for (let i = 0; i < ordered.length - 1; i++) {
      prevSnap = getLastFrameOfTurn(ordered[i], prevSnap);
    }
    return {
      snapshot: finalSnapshot,
      prevSnapshot: lastTurn.frames.length > 0 ? getLastFrameOfTurn(lastTurn, prevSnap) : prevSnap,
      turn: lastTurn,
      turnIdx: lastTurnIdx,
      subFrameIndex: Math.max(0, lastTurn.frames.length - 1),
      subFrameCount: lastTurn.frames.length,
      localProgress: 1,
      finished: true,
    };
  }

  const targetTurnIdx = Math.floor(stepCursor);
  const frac = Math.max(0, Math.min(0.999999, stepCursor - targetTurnIdx));

  let prevSnap = initialSnapshot;
  let matchedTurn: ReplayTurn | null = null;
  for (const t of ordered) {
    if (t.turn_idx === targetTurnIdx) {
      matchedTurn = t;
      break;
    }
    if (t.turn_idx < targetTurnIdx) {
      prevSnap = getLastFrameOfTurn(t, prevSnap);
    }
  }

  if (!matchedTurn) {
    const latestBefore =
      ordered.filter((t) => t.turn_idx < targetTurnIdx).pop() ?? null;
    return {
      snapshot: prevSnap,
      prevSnapshot: prevSnap,
      turn: latestBefore,
      turnIdx: targetTurnIdx,
      subFrameIndex: 0,
      subFrameCount: 0,
      localProgress: 1,
      finished: false,
    };
  }

  const frames = matchedTurn.frames;
  if (frames.length === 0) {
    return {
      snapshot: prevSnap,
      prevSnapshot: prevSnap,
      turn: matchedTurn,
      turnIdx: targetTurnIdx,
      subFrameIndex: 0,
      subFrameCount: 0,
      localProgress: 1,
      finished: false,
    };
  }

  const scaled = frac * frames.length;
  const subIdx = Math.min(frames.length - 1, Math.floor(scaled));
  const localProgress = Math.max(0, Math.min(1, scaled - subIdx));
  const framePrev = subIdx === 0 ? prevSnap : frames[subIdx - 1];

  return {
    snapshot: frames[subIdx],
    prevSnapshot: framePrev,
    turn: matchedTurn,
    turnIdx: targetTurnIdx,
    subFrameIndex: subIdx,
    subFrameCount: frames.length,
    localProgress,
    finished: false,
  };
}

/**
 * Evaluate Time Sync state at a raw elapsed timestamp `rawMs` (zeroed at attempt start).
 */
export function evaluateTimeSyncState(
  turns: readonly ReplayTurn[],
  initialSnapshot: Snapshot,
  finalSnapshot: Snapshot,
  rawMs: number,
  attemptDurationMs?: number,
): TimeSyncEvaluation {
  const ordered = [...turns].sort((a, b) => a.turn_idx - b.turn_idx);
  const lastTurnEnd = ordered.reduce(
    (mx, t) => Math.max(mx, t.t_end_ms, t.t_llm_end_ms, t.t_start_ms),
    0,
  );
  const finishMs = Math.max(lastTurnEnd, attemptDurationMs ?? 0);

  if (ordered.length === 0) {
    const done = rawMs >= finishMs && finishMs > 0;
    return {
      snapshot: done ? finalSnapshot : initialSnapshot,
      prevSnapshot: initialSnapshot,
      turn: null,
      turnIdx: 0,
      isThinking: !done,
      localProgress: 1,
      finished: done,
    };
  }

  if (rawMs >= finishMs) {
    const lastTurn = ordered[ordered.length - 1];
    return {
      snapshot: finalSnapshot,
      prevSnapshot: getLastFrameOfTurn(lastTurn, initialSnapshot),
      turn: lastTurn,
      turnIdx: lastTurn.turn_idx,
      isThinking: false,
      localProgress: 1,
      finished: true,
    };
  }

  let prevSnap = initialSnapshot;
  for (let i = 0; i < ordered.length; i++) {
    const turn = ordered[i];
    const nextTurn = ordered[i + 1];

    if (rawMs < turn.t_llm_end_ms) {
      return {
        snapshot: prevSnap,
        prevSnapshot: prevSnap,
        turn,
        turnIdx: turn.turn_idx,
        isThinking: rawMs >= turn.t_start_ms,
        localProgress: 1,
        finished: false,
      };
    }

    const frames = turn.frames;
    const naturalSpan = Math.max(0, turn.t_end_ms - turn.t_llm_end_ms);
    const maxAllowedEnd = nextTurn ? nextTurn.t_llm_end_ms : finishMs;
    const desiredSpan =
      frames.length > 0
        ? Math.max(naturalSpan, Math.min(800, frames.length * 140))
        : naturalSpan;
    const actionEndMs = Math.max(
      turn.t_end_ms,
      Math.min(maxAllowedEnd, turn.t_llm_end_ms + desiredSpan),
    );

    if (rawMs < actionEndMs || !nextTurn) {
      if (frames.length === 0) {
        return {
          snapshot: prevSnap,
          prevSnapshot: prevSnap,
          turn,
          turnIdx: turn.turn_idx,
          isThinking: false,
          localProgress: 1,
          finished: false,
        };
      }
      const span = Math.max(1, actionEndMs - turn.t_llm_end_ms);
      const frac = Math.max(0, Math.min(0.999999, (rawMs - turn.t_llm_end_ms) / span));
      const scaled = frac * frames.length;
      const subIdx = Math.min(frames.length - 1, Math.floor(scaled));
      const localProgress = Math.max(0, Math.min(1, scaled - subIdx));
      const framePrev = subIdx === 0 ? prevSnap : frames[subIdx - 1];
      return {
        snapshot: frames[subIdx],
        prevSnapshot: framePrev,
        turn,
        turnIdx: turn.turn_idx,
        isThinking: false,
        localProgress,
        finished: false,
      };
    }

    prevSnap = getLastFrameOfTurn(turn, prevSnap);
  }

  const lastTurn = ordered[ordered.length - 1];
  return {
    snapshot: finalSnapshot,
    prevSnapshot: getLastFrameOfTurn(lastTurn, initialSnapshot),
    turn: lastTurn,
    turnIdx: lastTurn.turn_idx,
    isThinking: false,
    localProgress: 1,
    finished: true,
  };
}
