import {
  agentBadgeHtml,
  escHtml,
  formatDurationMs,
  formatTokens,
  thinkingBadgeHtml,
} from "./rankingTable.ts";

export interface PaneHudHandles {
  rootEl: HTMLElement;
  overlayEl: HTMLElement;
  headerBadgeEl: HTMLElement;
  statsEl: HTMLElement;
  statusOverlayEl: HTMLElement;
  truthBoxEl: HTMLElement;
  footerActionEl: HTMLElement;
  footerStreamEl: HTMLElement;
  drawerEl: HTMLElement;
  drawerBodyEl: HTMLElement;
}

export interface PaneHudInitOptions {
  paneId: string;
  model: string;
  thinking: string;
  agent?: string | null;
  llmType?: string | null;
  subtitle?: string;
  showDrawer?: boolean;
}

export function createPaneCard(opts: PaneHudInitOptions): PaneHudHandles {
  const rootEl = document.createElement("section");
  rootEl.className = "pane-card";
  rootEl.dataset.paneId = opts.paneId;

  rootEl.innerHTML = `
    <header class="pane-header">
      <div class="pane-title-wrap">
        <div class="pane-model-row">
          <strong class="pane-model-name">${escHtml(opts.model || "Waiting...")}</strong>
          ${agentBadgeHtml(opts.agent, opts.llmType)}
          ${thinkingBadgeHtml(opts.thinking || "none")}
        </div>
        <div class="pane-subtitle">${escHtml(opts.subtitle ?? "")}</div>
      </div>
      <div class="pane-header-badge"></div>
    </header>
    <div class="pane-stats-bar"></div>
    <div class="pane-viewport" data-pane-overlay="${escHtml(opts.paneId)}">
      <div class="viewport-corner-hint">Drag to Orbit · Scroll to Zoom</div>
      <div class="viewport-status-pill hidden"></div>
      <div class="viewport-truth-card hidden"></div>
    </div>
    <footer class="pane-footer">
      <div class="pane-action-line"></div>
      <pre class="pane-stream-box hidden"></pre>
      <details class="pane-drawer ${opts.showDrawer ? "" : "hidden"}">
        <summary>Reasoning &amp; Response Excerpt</summary>
        <div class="pane-drawer-body"></div>
      </details>
    </footer>
  `;

  return {
    rootEl,
    overlayEl: rootEl.querySelector<HTMLElement>(".pane-viewport")!,
    headerBadgeEl: rootEl.querySelector<HTMLElement>(".pane-header-badge")!,
    statsEl: rootEl.querySelector<HTMLElement>(".pane-stats-bar")!,
    statusOverlayEl: rootEl.querySelector<HTMLElement>(".viewport-status-pill")!,
    truthBoxEl: rootEl.querySelector<HTMLElement>(".viewport-truth-card")!,
    footerActionEl: rootEl.querySelector<HTMLElement>(".pane-action-line")!,
    footerStreamEl: rootEl.querySelector<HTMLElement>(".pane-stream-box")!,
    drawerEl: rootEl.querySelector<HTMLElement>(".pane-drawer")!,
    drawerBodyEl: rootEl.querySelector<HTMLElement>(".pane-drawer-body")!,
  };
}

export interface PaneStatsUpdate {
  stepsLabel: string;
  callsLabel: string;
  elapsedMs: number;
  inputTokens: number;
  cacheReadTokens?: number;
  outputTokens: number;
  truncatedTurns?: number;
}

export function updatePaneStats(handles: PaneHudHandles, stats: PaneStatsUpdate): void {
  const totalTok = stats.inputTokens + stats.outputTokens;
  const truncTag =
    stats.truncatedTurns && stats.truncatedTurns > 0
      ? `<span class="stat-pill stat-warn">trunc ${stats.truncatedTurns}</span>`
      : "";
  handles.statsEl.innerHTML = `
    <span class="stat-pill"><strong>Steps</strong> ${escHtml(stats.stepsLabel)}</span>
    <span class="stat-pill"><strong>Calls</strong> ${escHtml(stats.callsLabel)}</span>
    <span class="stat-pill"><strong>Time</strong> ${escHtml(formatDurationMs(stats.elapsedMs))}</span>
    <span class="stat-pill" title="Input ${formatTokens(stats.inputTokens)} (Cache Read ${formatTokens(stats.cacheReadTokens ?? 0)}) + Output ${formatTokens(stats.outputTokens)}">
      <strong>Tok</strong> ${escHtml(formatTokens(totalTok))}
    </span>
    ${truncTag}
  `;
}
