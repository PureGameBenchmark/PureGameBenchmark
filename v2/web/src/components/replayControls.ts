import { escHtml } from "./rankingTable.ts";

export type ReplayAxisMode = "time" | "step";

export interface ReplayControlsState {
  playing: boolean;
  axisMode: ReplayAxisMode;
  speed: number;
  compressIdle: boolean;
  syncCamera: boolean;
  revealTruth: boolean;
  hasHiddenTruth: boolean;
  cursor: number;
  maxCursor: number;
  cursorLabel: string;
  idleSavedLabel: string;
}

export interface ReplayControlsCallbacks {
  onTogglePlay: () => void;
  onRestart: () => void;
  onStepDelta: (delta: number) => void;
  onScrub: (cursor: number) => void;
  onAxisModeChange: (mode: ReplayAxisMode) => void;
  onSpeedChange: (speed: number) => void;
  onToggleCompressIdle: (enabled: boolean) => void;
  onToggleSyncCamera: (enabled: boolean) => void;
  onToggleRevealTruth: (enabled: boolean) => void;
  onResetCameras: () => void;
}

const SPEEDS = [1, 2, 5, 10, 30];

export function renderReplayControls(
  container: HTMLElement,
  state: ReplayControlsState,
  cb: ReplayControlsCallbacks,
): void {
  const speedBtns = SPEEDS.map(
    (sp) =>
      `<button type="button" class="btn-seg ${state.speed === sp ? "active" : ""}" data-speed="${sp}">${sp}x</button>`,
  ).join("");

  const truthToggle = state.hasHiddenTruth
    ? `<label class="toggle-chip">
        <input type="checkbox" id="rc-reveal-truth" ${state.revealTruth ? "checked" : ""} />
        <span>Reveal Truth</span>
      </label>`
    : `<label class="toggle-chip muted disabled" title="This game has no hidden secret state">
        <input type="checkbox" id="rc-reveal-truth" disabled />
        <span>Reveal Truth</span>
      </label>`;

  const stepMax = state.axisMode === "step" ? Math.max(0.01, state.maxCursor) : Math.max(1, state.maxCursor);
  const stepGran = state.axisMode === "step" ? "0.02" : "10";

  container.innerHTML = `
    <div class="replay-toolbar">
      <div class="toolbar-row">
        <div class="btn-group">
          <button type="button" class="btn-primary" id="rc-play">${state.playing ? "Pause" : "Play"}</button>
          <button type="button" class="btn-ghost" id="rc-restart" title="Restart from 0">Restart</button>
          <button type="button" class="btn-ghost" id="rc-prev" title="Step back">◀ Step</button>
          <button type="button" class="btn-ghost" id="rc-next" title="Step forward">Step ▶</button>
        </div>

        <div class="segmented" role="group" aria-label="Sync Axis">
          <button type="button" class="btn-seg ${state.axisMode === "time" ? "active" : ""}" data-axis="time">Time Sync</button>
          <button type="button" class="btn-seg ${state.axisMode === "step" ? "active" : ""}" data-axis="step">Step Sync</button>
        </div>

        <div class="segmented" role="group" aria-label="Playback Speed">
          ${speedBtns}
        </div>

        <div class="toolbar-toggles">
          <label class="toggle-chip ${state.axisMode === "step" ? "disabled" : ""}">
            <input type="checkbox" id="rc-compress" ${state.compressIdle ? "checked" : ""} ${state.axisMode === "step" ? "disabled" : ""} />
            <span>Compress Idle Think</span>
            ${state.idleSavedLabel ? `<em class="saved-tag">${escHtml(state.idleSavedLabel)}</em>` : ""}
          </label>
          <label class="toggle-chip">
            <input type="checkbox" id="rc-sync-cam" ${state.syncCamera ? "checked" : ""} />
            <span>Sync Camera</span>
          </label>
          ${truthToggle}
          <button type="button" class="btn-ghost" id="rc-reset-cam">Reset View</button>
        </div>
      </div>

      <div class="scrubber-row">
        <input
          type="range"
          id="rc-scrubber"
          min="0"
          max="${stepMax}"
          step="${stepGran}"
          value="${Math.min(stepMax, Math.max(0, state.cursor))}"
          aria-label="Replay timeline scrubber"
        />
        <span class="scrubber-readout" id="rc-readout">${escHtml(state.cursorLabel)}</span>
      </div>
    </div>
  `;

  container.querySelector("#rc-play")?.addEventListener("click", () => cb.onTogglePlay());
  container.querySelector("#rc-restart")?.addEventListener("click", () => cb.onRestart());
  container.querySelector("#rc-prev")?.addEventListener("click", () => cb.onStepDelta(-1));
  container.querySelector("#rc-next")?.addEventListener("click", () => cb.onStepDelta(1));
  container.querySelector("#rc-reset-cam")?.addEventListener("click", () => cb.onResetCameras());

  container.querySelectorAll<HTMLButtonElement>("[data-axis]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.axis as ReplayAxisMode;
      cb.onAxisModeChange(mode);
    });
  });

  container.querySelectorAll<HTMLButtonElement>("[data-speed]").forEach((btn) => {
    btn.addEventListener("click", () => {
      cb.onSpeedChange(Number(btn.dataset.speed ?? 1));
    });
  });

  container.querySelector<HTMLInputElement>("#rc-compress")?.addEventListener("change", (ev) => {
    cb.onToggleCompressIdle((ev.target as HTMLInputElement).checked);
  });
  container.querySelector<HTMLInputElement>("#rc-sync-cam")?.addEventListener("change", (ev) => {
    cb.onToggleSyncCamera((ev.target as HTMLInputElement).checked);
  });
  container.querySelector<HTMLInputElement>("#rc-reveal-truth")?.addEventListener("change", (ev) => {
    const input = ev.target as HTMLInputElement;
    if (!state.hasHiddenTruth) {
      input.checked = false;
      return;
    }
    cb.onToggleRevealTruth(input.checked);
  });
  container.querySelector<HTMLInputElement>("#rc-scrubber")?.addEventListener("input", (ev) => {
    const val = Number((ev.target as HTMLInputElement).value);
    cb.onScrub(val);
  });
}
