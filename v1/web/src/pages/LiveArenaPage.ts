import { LiveSocketClient, type WsConnectionStatus } from "../api/liveSocket.ts";
import {
  createPaneCard,
  updatePaneStats,
  type PaneHudHandles,
} from "../components/paneHud.ts";
import {
  agentBadgeHtml,
  escHtml,
  formatDurationMs,
  formatPct,
  formatTokens,
  rankMedalHtml,
  thinkingBadgeHtml,
} from "../components/rankingTable.ts";
import { ScissorManager } from "../engine3d/scissorManager.ts";
import type { LiveSlotState, Snapshot, StateSyncPayload } from "../types.ts";
import type { PageHandle } from "./LeaderboardPage.ts";

interface LivePaneSlot {
  slotId: number;
  hud: PaneHudHandles;
  lastAppliedSnap: Snapshot | null;
  lastLevelKey: string;
  frameQueue: Snapshot[];
  drainCooldownMs: number;
}

export function mountLiveArenaPage(root: HTMLElement): PageHandle {
  let disposed = false;
  let syncCamera = false;
  let podiumDismissed = false;
  let lastBatchStatus = "";
  let slotSignature = "";

  const livePanes = new Map<number, LivePaneSlot>();

  root.innerHTML = `
    <div class="page-stack">
      <section class="hero-strip">
        <div>
          <div class="model-cell">
            <h1>Live Benchmark Arena</h1>
            <span class="pill badge-neutral" id="live-ws-badge">Connecting...</span>
          </div>
          <p class="hero-sub" id="live-batch-meta">Waiting for <code>state_sync</code> from local <code>pgb run --display web</code> server on <code>/ws</code>...</p>
        </div>
        <div class="hero-actions">
          <label class="toggle-chip">
            <input type="checkbox" id="live-sync-cam" />
            <span>Sync Camera</span>
          </label>
          <button type="button" class="btn-ghost" id="live-reset-cam">Reset View</button>
          <button type="button" class="btn-ghost" id="live-resync">Request Sync</button>
        </div>
      </section>

      <section id="live-podium-host"></section>

      <section class="arena-stage" id="live-stage">
        <div class="arena-grid cols-1" id="live-grid">
          <div class="empty-state">Waiting for evaluation slots to start...</div>
        </div>
      </section>
    </div>
  `;

  const wsBadgeEl = root.querySelector<HTMLElement>("#live-ws-badge")!;
  const batchMetaEl = root.querySelector<HTMLElement>("#live-batch-meta")!;
  const podiumHostEl = root.querySelector<HTMLElement>("#live-podium-host")!;
  const stageEl = root.querySelector<HTMLElement>("#live-stage")!;
  const gridEl = root.querySelector<HTMLElement>("#live-grid")!;

  const scissor = new ScissorManager(stageEl, (dtSec) => {
    for (const pane of livePanes.values()) {
      if (pane.frameQueue.length === 0) continue;
      pane.drainCooldownMs -= dtSec * 1000;
      if (pane.drainCooldownMs <= 0) {
        const nextSnap = pane.frameQueue.shift()!;
        const interval = Math.max(45, Math.min(180, 320 / Math.max(1, pane.frameQueue.length + 1)));
        pane.drainCooldownMs = interval;
        pane.lastAppliedSnap = nextSnap;
        scissor.updatePaneSnapshot(`slot-${pane.slotId}`, nextSnap, interval * 0.85);
      }
    }
  });

  if (!scissor.isWebGLAvailable()) {
    const notice = document.createElement("div");
    notice.className = "error-banner";
    notice.textContent = "WebGL context is unavailable; live text & token telemetry remain active.";
    stageEl.prepend(notice);
  }

  const updateWsBadge = (status: WsConnectionStatus, detail?: string): void => {
    if (disposed) return;
    if (status === "connected") {
      wsBadgeEl.textContent = "WS Connected";
      wsBadgeEl.className = "pill badge-pass";
    } else if (status === "connecting") {
      wsBadgeEl.textContent = "Connecting...";
      wsBadgeEl.className = "pill badge-warn";
    } else {
      wsBadgeEl.textContent = detail ? `Disconnected (${detail})` : "Disconnected";
      wsBadgeEl.className = "pill badge-fail";
    }
  };

  const renderPodium = (state: StateSyncPayload): void => {
    const batch = state.batch;
    if (!batch || batch.status === "running" || podiumDismissed) {
      podiumHostEl.innerHTML = "";
      return;
    }

    const isInterrupted = batch.status === "interrupted" || batch.interrupted;
    const commonNote = isInterrupted
      ? batch.common_level_keys !== null
        ? `<div class="podium-notice is-warn">Interrupted (Ctrl+C): ranked fairly across <strong>${batch.common_level_keys.length}</strong> common completed level(s).</div>`
        : `<div class="podium-notice is-warn">Interrupted (Ctrl+C): batch stopped before completion (${escHtml(batch.batch_id)}).</div>`
      : batch.status === "failed"
        ? `<div class="podium-notice is-fail">Batch failed: ${escHtml(batch.error || "Unknown error")}</div>`
        : `<div class="podium-notice is-pass">Evaluation batch complete (${escHtml(batch.batch_id)}).</div>`;

    const cards = state.ranking
      .map(
        (r) => `
        <div class="podium-card rank-${r.rank}">
          <div class="podium-top">
            ${rankMedalHtml(r.rank)}
            <div class="model-cell">
              <strong>${escHtml(r.model)}</strong>
              ${agentBadgeHtml(r.agent, r.llm_type)}
              ${thinkingBadgeHtml(r.thinking)}
            </div>
          </div>
          <div class="podium-score">${r.weighted_score.toFixed(2)} <span>/ ${r.max_weighted_score.toFixed(2)} pts</span></div>
          <div class="podium-stats">
            <span>Pass ${r.passed_count}/${r.evaluated_count} (${formatPct(r.pass_rate)})</span>
            <span>Tokens ${formatTokens(r.total_tokens)} (cr ${formatTokens(r.cache_read_tokens)})</span>
            <span>Time ${formatDurationMs(r.total_duration_ms)} · ${r.total_steps} steps</span>
          </div>
        </div>
      `,
      )
      .join("");

    podiumHostEl.innerHTML = `
      <section class="panel podium-panel">
        <div class="panel-head">
          <h3>Final Standings (#1 / #2 / #3)</h3>
          <button type="button" class="btn-ghost" id="live-dismiss-podium">Hide Podium</button>
        </div>
        ${commonNote}
        <div class="podium-grid">${cards || `<div class="muted">No completed results to rank.</div>`}</div>
      </section>
    `;

    podiumHostEl.querySelector("#live-dismiss-podium")?.addEventListener("click", () => {
      podiumDismissed = true;
      podiumHostEl.innerHTML = "";
    });
  };

  const syncSlotPanes = (slotsList: LiveSlotState[]): void => {
    const sig = slotsList
      .map((s) => `${s.slot}:${s.model}:${s.thinking}:${s.llm_type ?? ""}:${s.agent ?? ""}`)
      .join(",");
    if (sig !== slotSignature) {
      slotSignature = sig;
      livePanes.clear();
      gridEl.innerHTML = "";

      if (slotsList.length === 0) {
        scissor.setPanes([]);
        gridEl.className = "arena-grid cols-1";
        gridEl.innerHTML = `<div class="empty-state">Connected to <code>/ws</code>. Waiting for batch slots to be assigned...</div>`;
        return;
      }

      gridEl.className = `arena-grid cols-${Math.min(3, slotsList.length)}`;
      const descriptors = slotsList.map((s) => {
        const hud = createPaneCard({
          paneId: `slot-${s.slot}`,
          model: s.model || `Slot ${s.slot}`,
          thinking: s.thinking || "none",
          agent: s.agent,
          llmType: s.llm_type,
          subtitle: s.current_level
            ? `${s.current_level.game_id} · ${s.current_level.level_id}`
            : "Idle",
          showDrawer: false,
        });
        gridEl.appendChild(hud.rootEl);
        livePanes.set(s.slot, {
          slotId: s.slot,
          hud,
          lastAppliedSnap: s.current_level?.snapshot ?? null,
          lastLevelKey: s.current_level
            ? `${s.current_level.run_id}:${s.current_level.attempt_id}:${s.current_level.level_id}`
            : "",
          frameQueue: [],
          drainCooldownMs: 0,
        });
        return {
          id: `slot-${s.slot}`,
          overlayEl: hud.overlayEl,
          initialSnapshot: s.current_level?.snapshot ?? null,
        };
      });
      scissor.setPanes(descriptors);
    }

    for (const s of slotsList) {
      const pane = livePanes.get(s.slot);
      if (!pane) continue;
      const { hud } = pane;

      const modelEl = hud.rootEl.querySelector<HTMLElement>(".pane-model-name");
      if (modelEl && modelEl.textContent !== (s.model || `Slot ${s.slot}`)) {
        modelEl.textContent = s.model || `Slot ${s.slot}`;
      }
      const subEl = hud.rootEl.querySelector<HTMLElement>(".pane-subtitle");
      const lvl = s.current_level;
      if (subEl) {
        subEl.textContent = lvl
          ? `${lvl.game_id} · ${lvl.level_id} (${lvl.tier}) · Level ${lvl.level_index}/${lvl.levels_total}`
          : s.last_finished_level
            ? `Last: ${s.last_finished_level.level_id} (${s.last_finished_level.terminal})`
            : "Waiting for puzzle...";
      }

      const statusCls =
        s.status === "complete"
          ? "badge-pass"
          : s.status === "interrupted" || s.status === "failed"
            ? "badge-warn"
            : "badge-neutral";
      hud.headerBadgeEl.innerHTML = `
        <span class="pill ${statusCls}">${escHtml(s.status)}</span>
        <span class="muted">${s.passed_levels}/${s.completed_levels} solved · ${s.weighted_score.toFixed(2)} pts</span>
      `;

      const inTok = s.model_input_tokens + (lvl?.input_tokens ?? 0);
      const outTok = s.model_output_tokens + (lvl?.output_tokens ?? 0);
      updatePaneStats(hud, {
        stepsLabel: lvl ? `${lvl.total_steps}/${lvl.max_steps}` : `${s.model_steps}`,
        callsLabel: lvl ? `${lvl.tool_calls_used}/${lvl.max_tool_calls}` : "—",
        elapsedMs: s.model_duration_ms,
        inputTokens: inTok,
        cacheReadTokens: s.model_cache_read_tokens,
        outputTokens: outTok,
        truncatedTurns: lvl?.truncated_turns ?? 0,
      });

      if (lvl) {
        const levelKey = `${lvl.run_id}:${lvl.attempt_id}:${lvl.level_id}`;
        const isNewLevel = pane.lastLevelKey !== levelKey;
        pane.lastLevelKey = levelKey;
        if (lvl.snapshot && pane.frameQueue.length === 0 && pane.lastAppliedSnap !== lvl.snapshot) {
          pane.lastAppliedSnap = lvl.snapshot;
          scissor.updatePaneSnapshot(`slot-${s.slot}`, lvl.snapshot, isNewLevel ? 0 : 140);
        }
      }

      if (lvl) {
        hud.footerActionEl.innerHTML = `
          <span class="action-chip">${escHtml(lvl.last_action || `turn ${lvl.turn_idx}`)}</span>
          <span class="feedback-line">${escHtml(lvl.last_feedback || "")}</span>
        `;
        if (lvl.stream_text) {
          hud.footerStreamEl.classList.remove("hidden");
          hud.footerStreamEl.textContent = lvl.stream_text.slice(-900);
          hud.footerStreamEl.scrollTop = hud.footerStreamEl.scrollHeight;
        } else {
          hud.footerStreamEl.classList.add("hidden");
        }
      } else {
        hud.footerActionEl.innerHTML = `<span class="muted">Idle</span>`;
        hud.footerStreamEl.classList.add("hidden");
      }
    }
  };

  const applyState = (state: StateSyncPayload): void => {
    if (disposed) return;

    const b = state.batch;
    if (b) {
      if (b.status !== lastBatchStatus) {
        if (b.status === "running") podiumDismissed = false;
        lastBatchStatus = b.status;
      }
      batchMetaEl.textContent = `Batch ${b.batch_id} · ${b.suite_type} (${b.suite_version || b.suite_id}) · Games: ${b.games.join(", ")} · Status: ${b.status}`;
    } else {
      batchMetaEl.textContent = "Connected to /ws — awaiting batch_started event...";
    }

    const slotsList = Object.values(state.slots).sort((a, b2) => a.slot - b2.slot);
    syncSlotPanes(slotsList);
    renderPodium(state);
  };

  const client = new LiveSocketClient({
    onStatusChange: updateWsBadge,
    onStateChange: (state, eventType) => {
      if (eventType === "state_sync") {
        // Clear pending sub-frame queues on full resync
        for (const p of livePanes.values()) {
          p.frameQueue = [];
        }
      }
      applyState(state);
    },
    onFramesQueued: (slotId, frames, reset = false) => {
      const pane = livePanes.get(slotId);
      if (!pane) return;
      if (reset) {
        pane.frameQueue = [];
        pane.drainCooldownMs = 0;
        if (frames.length > 0) {
          const initialSnap = frames[0];
          pane.lastAppliedSnap = initialSnap;
          scissor.updatePaneSnapshot(`slot-${slotId}`, initialSnap, 0);
        }
        return;
      }
      if (frames.length === 0) return;
      // Keep bounded live sub-frame buffer
      pane.frameQueue.push(...frames);
      if (pane.frameQueue.length > 48) {
        pane.frameQueue = pane.frameQueue.slice(-48);
      }
    },
  });

  root.querySelector<HTMLInputElement>("#live-sync-cam")?.addEventListener("change", (ev) => {
    syncCamera = (ev.target as HTMLInputElement).checked;
    scissor.setSyncCamera(syncCamera);
  });
  root.querySelector<HTMLButtonElement>("#live-reset-cam")?.addEventListener("click", () => {
    scissor.resetCameras();
  });
  root.querySelector<HTMLButtonElement>("#live-resync")?.addEventListener("click", () => {
    client.requestSync();
  });

  client.connect();

  return {
    dispose: () => {
      disposed = true;
      client.disconnect();
      scissor.dispose();
    },
  };
}
