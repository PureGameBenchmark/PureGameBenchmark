import {
  fetchAttemptReplay,
  fetchStaticIndex,
  StaticDataMissingError,
} from "../api/staticClient.ts";
import {
  createPaneCard,
  updatePaneStats,
  type PaneHudHandles,
} from "../components/paneHud.ts";
import {
  agentBadgeHtml,
  escHtml,
  formatDurationMs,
  formatTokens,
  rankMedalHtml,
  terminalBadgeHtml,
} from "../components/rankingTable.ts";
import {
  renderReplayControls,
  type ReplayAxisMode,
} from "../components/replayControls.ts";
import { ScissorManager } from "../engine3d/scissorManager.ts";
import {
  buildSharedCompressedTimeline,
  computeFinishMedals,
  evaluateStepSyncState,
  evaluateTimeSyncState,
  filterComparableAttempts,
  getStepSyncBounds,
  type FinishMedal,
  type SharedCompressedTimeline,
} from "../engine3d/timeSync.ts";
import type {
  AttemptIndexEntry,
  CompactReplay,
  ReplayTurn,
  Snapshot,
  StaticIndexData,
} from "../types.ts";
import type { PageHandle } from "./LeaderboardPage.ts";
import { dedupLatestAttemptsAll } from "./RunDetailPage.ts";

interface LoadedPaneReplay {
  attempt: AttemptIndexEntry;
  replay: CompactReplay;
  hud: PaneHudHandles;
  lastRenderKey: string;
  lastAppliedSnap: Snapshot | null;
  lastAppliedRevealTruth: boolean;
  lastTurnIdx: number;
}

export function buildReflectionTimelineHtml(
  replay: CompactReplay,
  activeTurnIdx: number,
  label?: string,
): string {
  const reflections = replay.reflections;
  if (!Array.isArray(reflections) || reflections.length === 0) {
    return "";
  }

  const activeEntry =
    reflections.find((entry) => entry.call_idx === activeTurnIdx) ?? null;

  const headingMeta = label
    ? `${escHtml(label)} · ${reflections.length} call(s)`
    : `${escHtml(replay.model)} · ${escHtml(replay.level_id)} · ${reflections.length} call(s)`;

  const itemsHtml = reflections
    .map((entry) => {
      const isActive = entry.call_idx === activeTurnIdx;
      const cls = isActive ? "reflection-item is-active" : "reflection-item";
      const deltas: string[] = [];
      for (const id of entry.deleted_rules) {
        deltas.push(
          `<span class="rule-delta is-delete">- #${escHtml(id)}</span>`,
        );
      }
      for (const text of entry.added_rules) {
        deltas.push(
          `<span class="rule-delta is-add">+ ${escHtml(text)}</span>`,
        );
      }
      const planSummary =
        entry.plan_actions.length > 0
          ? `<div class="reflection-meta-row"><strong>Plan (${entry.plan_actions.length}):</strong> <code>${escHtml(entry.plan_actions.map((p) => p.action).join(", "))}</code></div>`
          : "";
      const noticesHtml =
        entry.notices.length > 0
          ? `<div class="reflection-notices">${entry.notices.map((n) => `<span class="pill badge-warn">${escHtml(n)}</span>`).join(" ")}</div>`
          : "";

      return `
        <article class="${cls}" data-call-idx="${escHtml(entry.call_idx)}">
          <header class="reflection-item-head">
            <strong>Call #${escHtml(entry.call_idx)}</strong>
            <span class="muted">${entry.steps_executed} step(s) · ${formatDurationMs(entry.duration_ms)} · ${formatTokens(entry.input_tokens + entry.output_tokens)} tok</span>
          </header>
          ${entry.meta ? `<pre class="reflection-meta-text">${escHtml(entry.meta)}</pre>` : ""}
          ${deltas.length > 0 ? `<div class="rule-deltas">${deltas.join("")}</div>` : ""}
          ${planSummary}
          ${noticesHtml}
        </article>
      `;
    })
    .join("");

  const ruleBookHtml = activeEntry
    ? activeEntry.rules_after.length > 0
      ? `<ul class="rule-book-list">${activeEntry.rules_after
          .map(
            (rule) => `
              <li class="rule-book-item">
                <span class="rule-id">#${escHtml(rule.id)}</span>
                <span class="rule-text">${escHtml(rule.text)}</span>
                ${rule.carried ? `<span class="pill badge-neutral">[carried]</span>` : ""}
              </li>
            `,
          )
          .join("")}</ul>`
      : `<p class="muted">Rule book is empty after Call #${escHtml(activeEntry.call_idx)}.</p>`
    : `<p class="muted">Advance to Turn 1 to inspect the active Rule Book snapshot.</p>`;

  return `
    <div class="reflection-pane-card" data-attempt-id="${escHtml(replay.attempt_id)}">
      <div class="panel-head">
        <h3>Reflection &amp; Rule Book</h3>
        <span class="muted">${headingMeta}</span>
      </div>
      <div class="reflection-layout">
        <div class="reflection-timeline">${itemsHtml}</div>
        <aside class="rule-book-panel">
          <h4>${activeEntry ? `Rule Book after Call #${escHtml(activeEntry.call_idx)} (${activeEntry.rules_after.length})` : "Rule Book Snapshot"}</h4>
          ${ruleBookHtml}
        </aside>
      </div>
    </div>
  `;
}

const SECRET_STATE_KEYS = new Set([
  "atoms",
  "ray_paths",
  "secret_code",
  "secret",
  "mines",
  "mine_coords",
  "mine_positions",
]);

export function withTruthOverlay(
  snap: Snapshot,
  secretTruth: Record<string, unknown> | null,
  revealTruth: boolean,
): Snapshot {
  if (!revealTruth) {
    const keysToStrip = new Set(SECRET_STATE_KEYS);
    if (secretTruth) {
      for (const k of Object.keys(secretTruth)) {
        keysToStrip.add(k);
      }
    }
    let changed = false;
    const cleaned: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(snap.state)) {
      if (keysToStrip.has(k)) {
        changed = true;
      } else {
        cleaned[k] = v;
      }
    }
    return changed ? { ...snap, state: cleaned } : snap;
  }
  if (!secretTruth) {
    return snap;
  }
  if (snap.game_id === "blackbox") {
    const nextState: Record<string, unknown> = { ...snap.state };
    if (Array.isArray(secretTruth.atoms)) {
      nextState.atoms = secretTruth.atoms;
    }
    if (Array.isArray(secretTruth.ray_paths)) {
      nextState.ray_paths = secretTruth.ray_paths;
    }
    return {
      ...snap,
      state: nextState,
    };
  }
  if (snap.game_id === "guess") {
    const nextState: Record<string, unknown> = { ...snap.state };
    if (Array.isArray(secretTruth.secret_code)) {
      nextState.secret_code = secretTruth.secret_code;
    }
    return {
      ...snap,
      state: nextState,
    };
  }
  return {
    ...snap,
    state: {
      ...snap.state,
      ...secretTruth,
    },
  };
}

interface PuzzleGroup {
  puzzle_hash: string;
  game_id: string;
  level_id: string;
  tier: string;
  suite_type: string;
  suite_id: string;
  attempts: AttemptIndexEntry[];
}

function parseReplayQuery(): { hash: string; attemptIds: string[] } {
  const hashStr = window.location.hash || "";
  const qIdx = hashStr.indexOf("?");
  if (qIdx < 0) return { hash: "", attemptIds: [] };
  const params = new URLSearchParams(hashStr.slice(qIdx + 1));
  const hash = params.get("hash") ?? "";
  const attemptsRaw = params.get("attempts") ?? "";
  const attemptIds = attemptsRaw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  return { hash, attemptIds };
}

function accumulateTurnTokens(
  turns: readonly ReplayTurn[],
  upToTurnIdx: number,
  finished: boolean,
  replay: CompactReplay,
): { input: number; cacheRead: number; output: number; truncated: number } {
  if (finished) {
    return {
      input: replay.input_tokens,
      cacheRead: replay.cache_read_tokens,
      output: replay.output_tokens,
      truncated: replay.truncated_turns,
    };
  }
  let input = 0;
  let cacheRead = 0;
  let output = 0;
  let truncated = 0;
  for (const t of turns) {
    if (t.turn_idx <= upToTurnIdx) {
      input += t.input_tokens;
      cacheRead += t.cache_read_tokens;
      output += t.output_tokens;
      truncated += t.truncated_before_turn;
    }
  }
  return { input, cacheRead, output, truncated };
}

export function mountParallelReplayPage(root: HTMLElement): PageHandle {
  let disposed = false;
  let scissor: ScissorManager | null = null;
  let indexData: StaticIndexData | null = null;

  let suiteFilter = "all";
  let gameFilter = "all";
  let selectedPuzzleHash = "";
  let selectedAttemptIds: string[] = [];

  let axisMode: ReplayAxisMode = "time";
  let speed = 5;
  let compressIdle = true;
  let syncCamera = false;
  let revealTruth = false;
  let playing = false;

  // In Time Sync: playbackCursor is in compressedMs (when compressIdle) or rawMs.
  // In Step Sync: playbackCursor is fractional API turn_idx.
  let playbackCursor = 0;

  let loadedPanes: LoadedPaneReplay[] = [];
  let timeline: SharedCompressedTimeline | null = null;
  let medals: Record<string, FinishMedal> = {};
  let stepBounds = { minTurnIdx: 0, maxStepCursor: 0 };

  let controlsHost: HTMLElement | null = null;
  let stageEl: HTMLElement | null = null;
  let gridEl: HTMLElement | null = null;
  let reflectionsHost: HTMLElement | null = null;
  let lastReflectionSyncKey = "";

  root.innerHTML = `<div class="loading-box">Loading replay index...</div>`;

  const getMaxCursor = (): number => {
    if (axisMode === "step") {
      return Math.max(0.01, stepBounds.maxStepCursor);
    }
    if (compressIdle && timeline) {
      return Math.max(1, timeline.totalCompressedMs);
    }
    return Math.max(1, timeline?.totalRawMs ?? 1);
  };

  const formatCursorReadout = (): string => {
    if (loadedPanes.length === 0) return "—";
    if (axisMode === "step") {
      const turnDisp = Math.floor(playbackCursor);
      return `Turn ${turnDisp} / ${Math.max(0, Math.ceil(stepBounds.maxStepCursor) - 1)}`;
    }
    const rawMs =
      compressIdle && timeline ? timeline.toRawMs(playbackCursor) : playbackCursor;
    const totalRaw = timeline?.totalRawMs ?? 0;
    return `${formatDurationMs(rawMs)} / ${formatDurationMs(totalRaw)}`;
  };

  const renderControlsBar = (): void => {
    if (!controlsHost || disposed) return;
    const hasHiddenTruth = loadedPanes.some((p) => p.replay.secret_truth !== null);
    const savedLabel =
      axisMode === "time" && compressIdle && timeline && timeline.idleSavedMs > 500
        ? `-${formatDurationMs(timeline.idleSavedMs)} idle`
        : "";

    renderReplayControls(
      controlsHost,
      {
        playing,
        axisMode,
        speed,
        compressIdle,
        syncCamera,
        revealTruth,
        hasHiddenTruth,
        cursor: playbackCursor,
        maxCursor: getMaxCursor(),
        cursorLabel: formatCursorReadout(),
        idleSavedLabel: savedLabel,
      },
      {
        onTogglePlay: () => {
          if (playbackCursor >= getMaxCursor() - 1e-4) {
            playbackCursor = axisMode === "step" ? stepBounds.minTurnIdx : 0;
          }
          playing = !playing;
          renderControlsBar();
        },
        onRestart: () => {
          playing = false;
          playbackCursor = axisMode === "step" ? stepBounds.minTurnIdx : 0;
          evaluateAndRenderPanes(true);
          renderControlsBar();
        },
        onStepDelta: (delta) => {
          playing = false;
          if (axisMode === "step") {
            playbackCursor = Math.max(
              stepBounds.minTurnIdx,
              Math.min(stepBounds.maxStepCursor, Math.floor(playbackCursor) + delta),
            );
          } else {
            const rawCur =
              compressIdle && timeline ? timeline.toRawMs(playbackCursor) : playbackCursor;
            const nextRaw = Math.max(
              0,
              Math.min(timeline?.totalRawMs ?? 0, rawCur + delta * 1000),
            );
            playbackCursor =
              compressIdle && timeline ? timeline.toCompressedMs(nextRaw) : nextRaw;
          }
          evaluateAndRenderPanes(false);
          renderControlsBar();
        },
        onScrub: (val) => {
          playing = false;
          playbackCursor = val;
          evaluateAndRenderPanes(false);
          updateScrubberDomOnly();
        },
        onAxisModeChange: (nextMode) => {
          if (nextMode === axisMode) return;
          playing = false;
          axisMode = nextMode;
          playbackCursor = axisMode === "step" ? stepBounds.minTurnIdx : 0;
          evaluateAndRenderPanes(true);
          renderControlsBar();
        },
        onSpeedChange: (nextSpeed) => {
          speed = nextSpeed;
          renderControlsBar();
        },
        onToggleCompressIdle: (enabled) => {
          const curRaw =
            compressIdle && timeline ? timeline.toRawMs(playbackCursor) : playbackCursor;
          compressIdle = enabled;
          playbackCursor =
            compressIdle && timeline ? timeline.toCompressedMs(curRaw) : curRaw;
          evaluateAndRenderPanes(false);
          renderControlsBar();
        },
        onToggleSyncCamera: (enabled) => {
          syncCamera = enabled;
          scissor?.setSyncCamera(enabled);
          renderControlsBar();
        },
        onToggleRevealTruth: (enabled) => {
          revealTruth = enabled;
          evaluateAndRenderPanes(false);
          renderControlsBar();
        },
        onResetCameras: () => {
          scissor?.resetCameras();
        },
      },
    );
  };

  const updateScrubberDomOnly = (): void => {
    if (!controlsHost) return;
    const slider = controlsHost.querySelector<HTMLInputElement>("#rc-scrubber");
    const readout = controlsHost.querySelector<HTMLElement>("#rc-readout");
    if (slider) {
      slider.value = String(Math.min(getMaxCursor(), Math.max(0, playbackCursor)));
    }
    if (readout) {
      readout.textContent = formatCursorReadout();
    }
  };

  const evaluateAndRenderPanes = (snapImmediate: boolean): void => {
    if (loadedPanes.length === 0) return;

    const rawGlobalMs =
      axisMode === "time"
        ? compressIdle && timeline
          ? timeline.toRawMs(playbackCursor)
          : playbackCursor
        : 0;

    for (const pane of loadedPanes) {
      const { replay, attempt, hud } = pane;
      const medal = medals[attempt.attempt_id];

      let targetSnap: Snapshot;
      let turnIdx = 0;
      let subIdx = 0;
      let finished = false;
      let isThinking = false;
      let activeTurn: ReplayTurn | null = null;

      if (axisMode === "step") {
        const res = evaluateStepSyncState(
          replay.turns,
          replay.initial_snapshot,
          replay.final_snapshot,
          playbackCursor,
        );
        targetSnap = res.snapshot;
        turnIdx = res.turnIdx;
        subIdx = res.subFrameIndex;
        finished = res.finished;
        activeTurn = res.turn;
      } else {
        const res = evaluateTimeSyncState(
          replay.turns,
          replay.initial_snapshot,
          replay.final_snapshot,
          rawGlobalMs,
          replay.duration_ms,
        );
        targetSnap = res.snapshot;
        turnIdx = res.turnIdx;
        finished = res.finished;
        isThinking = res.isThinking;
        activeTurn = res.turn;
      }

      const renderKey = `${turnIdx}|${subIdx}|${finished}|${isThinking}|${revealTruth}|${targetSnap.anim_hint?.type ?? ""}|${JSON.stringify(targetSnap.meta ?? {})}`;
      if (renderKey !== pane.lastRenderKey || targetSnap !== pane.lastAppliedSnap) {
        pane.lastRenderKey = renderKey;
        pane.lastTurnIdx = turnIdx;
        if (
          targetSnap !== pane.lastAppliedSnap ||
          revealTruth !== pane.lastAppliedRevealTruth
        ) {
          const isToggleOnly = targetSnap === pane.lastAppliedSnap;
          pane.lastAppliedSnap = targetSnap;
          pane.lastAppliedRevealTruth = revealTruth;
          const animMs =
            snapImmediate || isToggleOnly
              ? 0
              : Math.max(60, Math.round(280 / Math.max(1, speed * 0.4)));
          const effectiveSnap = withTruthOverlay(
            targetSnap,
            replay.secret_truth,
            revealTruth,
          );
          scissor?.updatePaneSnapshot(attempt.attempt_id, effectiveSnap, animMs);
        }

        // Raw medal ALWAYS reflects raw unmodified duration_ms & passed
        const medalHtml = medal
          ? `${rankMedalHtml(medal.rank)} <span class="muted">(${formatDurationMs(medal.duration_ms)})</span>`
          : "";
        hud.headerBadgeEl.innerHTML = `${medalHtml} ${finished ? terminalBadgeHtml(replay.terminal, replay.passed) : ""}`;

        const elapsedRaw =
          axisMode === "step"
            ? finished
              ? replay.duration_ms
              : activeTurn?.t_end_ms ?? 0
            : Math.min(replay.duration_ms, rawGlobalMs);
        const toks = accumulateTurnTokens(replay.turns, turnIdx, finished, replay);

        const snapMeta = (targetSnap.meta ?? {}) as Record<string, unknown>;
        const stepsNow =
          typeof snapMeta.total_steps === "number"
            ? snapMeta.total_steps
            : typeof snapMeta.moves_used === "number"
              ? snapMeta.moves_used
              : finished
                ? replay.steps
                : 0;

        updatePaneStats(hud, {
          stepsLabel: `${stepsNow}${finished ? ` / ${replay.steps}` : ""}`,
          callsLabel: finished ? `${replay.tool_calls}` : `turn ${turnIdx}`,
          elapsedMs: elapsedRaw,
          inputTokens: toks.input,
          cacheReadTokens: toks.cacheRead,
          outputTokens: toks.output,
          truncatedTurns: toks.truncated,
        });

        // Viewport corner status overlay
        if (finished) {
          hud.statusOverlayEl.textContent = replay.passed
            ? `SOLVED · ${formatDurationMs(replay.duration_ms)}`
            : `${replay.terminal.toUpperCase()} · ${formatDurationMs(replay.duration_ms)}`;
          hud.statusOverlayEl.className = `viewport-status-pill ${replay.passed ? "is-pass" : "is-fail"}`;
        } else if (isThinking) {
          hud.statusOverlayEl.textContent = `Turn ${turnIdx} · Thinking...`;
          hud.statusOverlayEl.className = "viewport-status-pill is-thinking";
        } else {
          hud.statusOverlayEl.className = "viewport-status-pill hidden";
        }

        // Hidden truth drawer overlay
        if (revealTruth && replay.secret_truth !== null) {
          hud.truthBoxEl.innerHTML = `<strong>Secret Truth</strong><pre>${escHtml(JSON.stringify(replay.secret_truth, null, 2))}</pre>`;
          hud.truthBoxEl.classList.remove("hidden");
        } else {
          hud.truthBoxEl.classList.add("hidden");
        }

        // Action + feedback + collapsible thinking/response drawer
        if (activeTurn) {
          hud.footerActionEl.innerHTML = `
            <span class="action-chip">${escHtml(activeTurn.action_label || "turn")}</span>
            <span class="feedback-line">${escHtml(activeTurn.result_summary || "")}</span>
          `;
          const toolJson = activeTurn.tool_calls
            .map((tc) => `${tc.name}(${JSON.stringify(tc.input)}) -> ${tc.result}`)
            .join("\n");
          hud.drawerBodyEl.innerHTML = `
            ${
              activeTurn.reasoning_excerpt
                ? `<div class="excerpt-block"><strong>Reasoning Excerpt</strong><pre>${escHtml(activeTurn.reasoning_excerpt)}</pre></div>`
                : ""
            }
            ${
              activeTurn.assistant_text_excerpt
                ? `<div class="excerpt-block"><strong>Response Excerpt</strong><pre>${escHtml(activeTurn.assistant_text_excerpt)}</pre></div>`
                : ""
            }
            ${
              toolJson
                ? `<div class="excerpt-block"><strong>Tool Calls</strong><pre>${escHtml(toolJson)}</pre></div>`
                : ""
            }
          `;
        } else {
          hud.footerActionEl.innerHTML = `<span class="muted">Initial board state</span>`;
          hud.drawerBodyEl.innerHTML = `<span class="muted">Select or advance to a turn to inspect excerpts.</span>`;
        }
      }
    }

    if (reflectionsHost) {
      const reflPanes = loadedPanes.filter(
        (p) =>
          Array.isArray(p.replay.reflections) && p.replay.reflections.length > 0,
      );
      if (reflPanes.length === 0) {
        if (lastReflectionSyncKey !== "") {
          lastReflectionSyncKey = "";
          reflectionsHost.innerHTML = "";
          reflectionsHost.classList.add("hidden");
        }
      } else {
        const nextKey = reflPanes
          .map((p) => `${p.attempt.attempt_id}:${p.lastTurnIdx}`)
          .join("|");
        if (nextKey !== lastReflectionSyncKey) {
          lastReflectionSyncKey = nextKey;
          reflectionsHost.innerHTML = reflPanes
            .map((p) => {
              const resolved = resolveAttemptAgent(p.attempt);
              const label = `${p.attempt.model} [${resolved.agent ?? "PGB"}] (${p.attempt.thinking}) · ${p.attempt.level_id}`;
              return buildReflectionTimelineHtml(p.replay, p.lastTurnIdx, label);
            })
            .join("");
          reflectionsHost.classList.remove("hidden");
        }
      }
    }
  };

  let loadSeq = 0;

  const resolveAttemptAgent = (
    attempt: AttemptIndexEntry,
  ): { agent?: string; llmType?: string } => {
    if (attempt.agent || attempt.llm_type) {
      return { agent: attempt.agent, llmType: attempt.llm_type };
    }
    const parentRun = indexData?.runs.find((r) => r.run_id === attempt.run_id);
    return { agent: parentRun?.agent, llmType: parentRun?.llm_type };
  };

  const loadSelectedAttempts = async (): Promise<void> => {
    if (!indexData || !gridEl || !stageEl) return;
    const reqSeq = ++loadSeq;
    const comparable = filterComparableAttempts(
      indexData.attempts_index,
      selectedPuzzleHash,
    ).filter((a) => Boolean(a.replay_url));

    const targetAttempts = selectedAttemptIds
      .map((id) => comparable.find((a) => a.attempt_id === id))
      .filter((x): x is AttemptIndexEntry => Boolean(x))
      .slice(0, 3);

    playing = false;
    loadedPanes = [];
    lastReflectionSyncKey = "";
    gridEl.innerHTML = "";
    if (reflectionsHost) {
      reflectionsHost.innerHTML = "";
      reflectionsHost.classList.add("hidden");
    }

    if (targetAttempts.length === 0) {
      scissor?.setPanes([]);
      gridEl.innerHTML = `<div class="empty-state">Select 1 to 3 comparable runs above to launch parallel 3D playback.</div>`;
      timeline = null;
      renderControlsBar();
      return;
    }

    gridEl.innerHTML = `<div class="loading-box">Fetching ${targetAttempts.length} replay payload(s)...</div>`;

    try {
      const replays = await Promise.all(
        targetAttempts.map((a) => fetchAttemptReplay(a.attempt_id, a.replay_url)),
      );
      if (disposed || !gridEl || reqSeq !== loadSeq) return;

      gridEl.innerHTML = "";
      gridEl.className = `arena-grid cols-${targetAttempts.length}`;

      const paneDescriptors = targetAttempts.map((attempt, idx) => {
        const replay = replays[idx];
        const resolved = resolveAttemptAgent(attempt);
        const hud = createPaneCard({
          paneId: attempt.attempt_id,
          model: attempt.model,
          thinking: attempt.thinking,
          agent: resolved.agent,
          llmType: resolved.llmType,
          subtitle: `${attempt.suite_id} · ${attempt.level_id} · #${attempt.puzzle_hash.slice(0, 8)}`,
          showDrawer: true,
        });
        gridEl!.appendChild(hud.rootEl);
        loadedPanes.push({
          attempt,
          replay,
          hud,
          lastRenderKey: "",
          lastAppliedSnap: null,
          lastAppliedRevealTruth: revealTruth,
          lastTurnIdx: 0,
        });
        return {
          id: attempt.attempt_id,
          overlayEl: hud.overlayEl,
          initialSnapshot: replay.initial_snapshot,
        };
      });

      const turnLists = replays.map((r) => r.turns);
      const rawDurs = replays.map((r) => r.duration_ms);
      timeline = buildSharedCompressedTimeline(turnLists, 800, rawDurs);
      medals = computeFinishMedals(targetAttempts);
      stepBounds = getStepSyncBounds(turnLists);

      playbackCursor = axisMode === "step" ? stepBounds.minTurnIdx : 0;

      scissor?.setPanes(paneDescriptors);
      scissor?.setSyncCamera(syncCamera);
      evaluateAndRenderPanes(true);
      renderControlsBar();
    } catch (err) {
      if (!disposed && gridEl && reqSeq === loadSeq) {
        gridEl.innerHTML = `<div class="error-banner">${escHtml(err instanceof Error ? err.message : String(err))}</div>`;
      }
    }
  };

  const renderPage = (): void => {
    if (disposed || !indexData) return;
    const data = indexData;

    const replayableAttempts = dedupLatestAttemptsAll(data.attempts_index).filter(
      (a) => Boolean(a.replay_url) && Boolean(a.puzzle_hash),
    );
    if (replayableAttempts.length === 0) {
      root.innerHTML = `
        <div class="empty-state">
          <div class="empty-title">No Replays Available Yet</div>
          <p class="empty-sub">Run evaluations with <code>pgb run</code> and export via <code>pgb leaderboard build</code> to populate 3D replays.</p>
          <a class="btn-ghost" href="#/">Back to Leaderboard</a>
        </div>
      `;
      return;
    }

    const filteredForPicker = replayableAttempts.filter((a) => {
      if (suiteFilter !== "all" && a.suite_type !== suiteFilter) return false;
      if (gameFilter !== "all" && a.game_id !== gameFilter) return false;
      return true;
    });

    // Group strictly by canonical puzzle_hash
    const puzzleMap = new Map<string, PuzzleGroup>();
    for (const a of filteredForPicker) {
      const existing = puzzleMap.get(a.puzzle_hash);
      if (existing) {
        existing.attempts.push(a);
      } else {
        puzzleMap.set(a.puzzle_hash, {
          puzzle_hash: a.puzzle_hash,
          game_id: a.game_id,
          level_id: a.level_id,
          tier: a.tier,
          suite_type: a.suite_type,
          suite_id: a.suite_id,
          attempts: [a],
        });
      }
    }

    const puzzleGroups = Array.from(puzzleMap.values()).sort(
      (a, b) =>
        b.attempts.length - a.attempts.length ||
        a.game_id.localeCompare(b.game_id) ||
        a.level_id.localeCompare(b.level_id),
    );

    if (!selectedPuzzleHash || !puzzleMap.has(selectedPuzzleHash)) {
      selectedPuzzleHash = puzzleGroups[0]?.puzzle_hash ?? "";
      selectedAttemptIds = [];
    }

    const comparableAttempts = filterComparableAttempts(
      replayableAttempts,
      selectedPuzzleHash,
    );

    if (selectedAttemptIds.length === 0 && comparableAttempts.length > 0) {
      selectedAttemptIds = comparableAttempts.slice(0, 3).map((a) => a.attempt_id);
    } else {
      selectedAttemptIds = selectedAttemptIds.filter((id) =>
        comparableAttempts.some((a) => a.attempt_id === id),
      );
    }

    const games = Array.from(new Set(replayableAttempts.map((a) => a.game_id))).sort();
    const puzzleOptions = puzzleGroups
      .map(
        (pg) =>
          `<option value="${escHtml(pg.puzzle_hash)}" ${pg.puzzle_hash === selectedPuzzleHash ? "selected" : ""}>[${escHtml(pg.game_id)}] ${escHtml(pg.level_id)} · ${escHtml(pg.suite_id)} · #${escHtml(pg.puzzle_hash.slice(0, 8))} (${pg.attempts.length} run${pg.attempts.length > 1 ? "s" : ""})</option>`,
      )
      .join("");

    const candidateCheckboxes = comparableAttempts
      .map((a) => {
        const checked = selectedAttemptIds.includes(a.attempt_id);
        const disabled = !checked && selectedAttemptIds.length >= 3;
        const resolved = resolveAttemptAgent(a);
        return `
          <label class="candidate-chip ${checked ? "is-selected" : ""} ${disabled ? "is-disabled" : ""}">
            <input type="checkbox" class="pr-attempt-cb" value="${escHtml(a.attempt_id)}" ${checked ? "checked" : ""} ${disabled ? "disabled" : ""} />
            <span class="cand-main">
              <strong>${escHtml(a.model)}</strong>
              ${agentBadgeHtml(resolved.agent, resolved.llmType)}
              <span class="pill badge-neutral">${escHtml(a.thinking)}</span>
              ${terminalBadgeHtml(a.terminal, a.passed)}
            </span>
            <span class="cand-sub">${escHtml(a.suite_id)} · ${formatDurationMs(a.duration_ms)} · ${a.steps} steps · ${formatTokens(a.input_tokens + a.output_tokens)} tok</span>
          </label>
        `;
      })
      .join("");

    scissor?.dispose();
    scissor = null;

    root.innerHTML = `
      <div class="page-stack">
        <section class="hero-strip">
          <div>
            <h1>3-Way Parallel 3D Replay</h1>
            <p class="hero-sub">
              Matched strictly by canonical <code>puzzle_hash</code> · Independent per-pane <code>OrbitControls</code> · Dual Time &amp; Step Sync
            </p>
          </div>
          <div class="hero-actions">
            <a class="btn-ghost" href="#/">Back to Leaderboard</a>
          </div>
        </section>

        <section class="panel selector-panel">
          <div class="filter-bar">
            <select id="pr-suite" class="select-input" aria-label="Suite filter">
              <option value="all" ${suiteFilter === "all" ? "selected" : ""}>All Suites</option>
              <option value="official" ${suiteFilter === "official" ? "selected" : ""}>Official</option>
              <option value="custom" ${suiteFilter === "custom" ? "selected" : ""}>Custom</option>
            </select>
            <select id="pr-game" class="select-input" aria-label="Game filter">
              <option value="all" ${gameFilter === "all" ? "selected" : ""}>All Games</option>
              ${games.map((g) => `<option value="${escHtml(g)}" ${gameFilter === g ? "selected" : ""}>${escHtml(g)}</option>`).join("")}
            </select>
            <select id="pr-puzzle" class="select-input select-wide" aria-label="Puzzle selector by puzzle_hash">
              ${puzzleOptions}
            </select>
            <span class="hash-pill" title="Exact puzzle_hash: ${escHtml(selectedPuzzleHash)}">hash: <code>${escHtml(selectedPuzzleHash.slice(0, 12))}</code></span>
          </div>

          <div class="candidate-strip">
            <div class="candidate-label">Comparable Runs (${comparableAttempts.length} matching <code>${escHtml(selectedPuzzleHash.slice(0, 8))}</code> · pick 1–3):</div>
            <div class="candidate-grid">${candidateCheckboxes}</div>
          </div>
        </section>

        <section id="pr-controls-host"></section>

        <section class="arena-stage" id="pr-stage">
          <div class="arena-grid cols-1" id="pr-grid"></div>
        </section>

        <section id="pr-reflections-host" class="reflection-panel-host hidden"></section>
      </div>
    `;

    controlsHost = root.querySelector<HTMLElement>("#pr-controls-host");
    stageEl = root.querySelector<HTMLElement>("#pr-stage");
    gridEl = root.querySelector<HTMLElement>("#pr-grid");
    reflectionsHost = root.querySelector<HTMLElement>("#pr-reflections-host");

    if (stageEl) {
      scissor = new ScissorManager(stageEl, (dtSec) => {
        if (!playing || loadedPanes.length === 0) return;
        const maxC = getMaxCursor();
        if (axisMode === "step") {
          const turnsPerSec = Math.max(0.4, speed * 0.35);
          playbackCursor = Math.min(maxC, playbackCursor + dtSec * turnsPerSec);
        } else {
          playbackCursor = Math.min(maxC, playbackCursor + dtSec * 1000 * speed);
        }
        evaluateAndRenderPanes(false);
        updateScrubberDomOnly();
        if (playbackCursor >= maxC) {
          playing = false;
          renderControlsBar();
        }
      });

      if (!scissor.isWebGLAvailable()) {
        const notice = document.createElement("div");
        notice.className = "error-banner";
        notice.textContent = "WebGL context is unavailable in this browser/environment; HUD metrics remain active.";
        stageEl.prepend(notice);
      }
    }

    root.querySelector<HTMLSelectElement>("#pr-suite")?.addEventListener("change", (ev) => {
      suiteFilter = (ev.target as HTMLSelectElement).value;
      selectedPuzzleHash = "";
      selectedAttemptIds = [];
      renderPage();
    });
    root.querySelector<HTMLSelectElement>("#pr-game")?.addEventListener("change", (ev) => {
      gameFilter = (ev.target as HTMLSelectElement).value;
      selectedPuzzleHash = "";
      selectedAttemptIds = [];
      renderPage();
    });
    root.querySelector<HTMLSelectElement>("#pr-puzzle")?.addEventListener("change", (ev) => {
      selectedPuzzleHash = (ev.target as HTMLSelectElement).value;
      selectedAttemptIds = [];
      renderPage();
    });

    root.querySelectorAll<HTMLInputElement>(".pr-attempt-cb").forEach((cb) => {
      cb.addEventListener("change", () => {
        const id = cb.value;
        if (cb.checked) {
          if (!selectedAttemptIds.includes(id) && selectedAttemptIds.length < 3) {
            selectedAttemptIds = [...selectedAttemptIds, id];
          }
        } else {
          selectedAttemptIds = selectedAttemptIds.filter((x) => x !== id);
        }
        renderPage();
      });
    });

    void loadSelectedAttempts();
  };

  const query = parseReplayQuery();
  fetchStaticIndex()
    .then((data) => {
      if (disposed) return;
      indexData = data;
      if (query.hash) {
        selectedPuzzleHash = query.hash;
      }
      if (query.attemptIds.length > 0) {
        const firstAtt = data.attempts_index.find(
          (a) => a.attempt_id === query.attemptIds[0],
        );
        if (firstAtt && !selectedPuzzleHash) {
          selectedPuzzleHash = firstAtt.puzzle_hash;
        }
        selectedAttemptIds = query.attemptIds.slice(0, 3);
      }
      renderPage();
    })
    .catch((err) => {
      if (disposed) return;
      if (err instanceof StaticDataMissingError) {
        root.innerHTML = `
          <div class="empty-state">
            <div class="empty-title">Parallel Replay Is Static-Site Only</div>
            <p class="empty-sub">3-way parallel replay runs on exported static leaderboard sites (<code>pgb leaderboard build</code>). For real-time evaluation monitoring, use the Live Arena.</p>
            <div style="margin-top:1rem;"><a class="btn-primary" href="#/live">Open Live Arena</a></div>
          </div>
        `;
      } else {
        root.innerHTML = `<div class="error-banner">${escHtml(err instanceof Error ? err.message : String(err))}</div>`;
      }
    });

  return {
    dispose: () => {
      disposed = true;
      playing = false;
      scissor?.dispose();
      scissor = null;
    },
  };
}
