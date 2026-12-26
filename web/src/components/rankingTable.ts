import { agentLabel, type GameMetadata, type LeaderboardEntry, type RunRecord } from "../types.ts";

export function escHtml(raw: unknown): string {
  const s = raw === null || raw === undefined ? "" : String(raw);
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "0.0s";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const sec = ms / 1000;
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  if (mins < 60) return `${mins}m ${rem.toFixed(0)}s`;
  const hrs = Math.floor(mins / 60);
  const remM = mins % 60;
  return `${hrs}h ${remM}m`;
}

export function formatTokens(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return "0";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 10_000) return `${(n / 1_000).toFixed(1)}k`;
  return n.toLocaleString("en-US");
}

export function formatPct(ratio: number): string {
  if (!Number.isFinite(ratio)) return "0.0%";
  return `${(ratio * 100).toFixed(1)}%`;
}

export function thinkingBadgeHtml(thinking: string): string {
  const mode = (thinking || "none").toLowerCase();
  const cls = mode !== "none" ? "badge-thinking-max" : "badge-thinking-none";
  return `<span class="pill ${cls}">${escHtml(mode)}</span>`;
}

export function agentBadgeHtml(
  agent?: string | null,
  llmType?: string | null,
): string {
  const label = agentLabel(llmType, agent);
  const cls =
    label === "Claude"
      ? "badge-agent-claude"
      : label === "Codex"
        ? "badge-agent-codex"
        : "badge-agent-pgb";
  return `<span class="pill ${cls}">${escHtml(label)}</span>`;
}

export function terminalBadgeHtml(terminal: string, passed: boolean): string {
  const cls = passed ? "badge-pass" : "badge-fail";
  return `<span class="pill ${cls}">${escHtml(terminal || (passed ? "solved" : "failed"))}</span>`;
}

export function rankMedalHtml(rank: number): string {
  if (rank === 1) return `<span class="medal medal-1">#1</span>`;
  if (rank === 2) return `<span class="medal medal-2">#2</span>`;
  if (rank === 3) return `<span class="medal medal-3">#3</span>`;
  return `<span class="medal medal-n">#${rank}</span>`;
}

export function formatCount(n: number): string {
  if (!Number.isFinite(n)) return "0";
  return Number.isInteger(n) ? String(n) : n.toFixed(1);
}

export function renderAggregatedLeaderboardTable(
  container: HTMLElement,
  entries: readonly LeaderboardEntry[],
  _games: readonly GameMetadata[],
  options: {
    includeIncomplete?: boolean;
    benchmarkVersion?: 1 | 2;
    levelsHeader?: string;
  } = {},
): void {
  const isV2 = options.benchmarkVersion === 2;
  if (entries.length === 0) {
    const emptyHint = isV2
      ? `Run <code>pgb run --ver 2 --suite official</code> and <code>pgb leaderboard build --ver 2</code>.`
      : `Run <code>pgb run --ver 1 --suite official</code> and <code>pgb leaderboard build --ver 1</code>, or switch suite/filter controls above.`;
    container.innerHTML = `
      <div class="empty-state">
        <div class="empty-title">No matching runs in this cohort</div>
        <p class="empty-sub">${emptyHint}</p>
      </div>
    `;
    return;
  }

  const rowsHtml = entries
    .map((entry) => {
      const hasPartial = Object.values(entry.games ?? {}).some((r) => !r.is_complete);
      const partialPill =
        options.includeIncomplete && hasPartial
          ? `<span class="pill badge-warn">Partial</span>`
          : "";

      const fallbackLlmType =
        entry.llm_type ?? Object.values(entry.games ?? {})[0]?.llm_type;
      const pct = Math.max(0, Math.min(100, entry.pass_rate * 100));

      const scoreCellHtml = isV2
        ? (() => {
            const oae = entry.oae_score ?? entry.weighted_score;
            const stdHtml =
              entry.oae_std !== null &&
              entry.oae_std !== undefined &&
              Number.isFinite(entry.oae_std)
                ? ` <span class="muted">±${entry.oae_std.toFixed(2)}</span>`
                : "";
            const seedsHtml =
              typeof entry.seeds_count === "number" && entry.seeds_count > 1
                ? `<div class="sub-metric">${entry.seeds_count} seeds</div>`
                : "";
            return `<strong>${oae.toFixed(2)}</strong>${stdHtml}${seedsHtml}`;
          })()
        : `<strong>${entry.weighted_score.toFixed(2)}</strong>
            <span class="muted">/ ${entry.max_weighted_score.toFixed(2)}</span>`;

      const levelsCellHtml = isV2
        ? `${formatCount(entry.passed_count)}/${formatCount(entry.total_count)} <strong>(${formatPct(entry.pass_rate)})</strong>`
        : `${entry.passed_count}/${entry.total_count} <strong>(${formatPct(entry.pass_rate)})</strong>`;

      const reflectionsCellHtml = isV2
        ? `<td class="num">${formatCount(entry.reflection_calls ?? 0)}</td>`
        : "";

      return `
        <tr>
          <td class="col-rank">${rankMedalHtml(entry.rank)}</td>
          <td class="col-agent">${agentBadgeHtml(entry.agent, fallbackLlmType)}</td>
          <td class="col-model">
            <div class="model-cell">
              <span class="model-name">${escHtml(entry.model)}</span>
              ${thinkingBadgeHtml(entry.thinking)}
              ${partialPill}
            </div>
          </td>
          <td class="num">
            <div class="rate-wrap">
              <span>${levelsCellHtml}</span>
              <div class="mini-bar"><span style="width:${pct.toFixed(1)}%"></span></div>
            </div>
          </td>
          <td class="num score-cell">
            ${scoreCellHtml}
          </td>
          <td class="num">
            <div><strong>${formatTokens(entry.total_tokens)}</strong></div>
            <div class="sub-metric" title="Input (incl. cache) / Cache Read / Output">
              in ${formatTokens(entry.total_input_tokens)} · cr ${formatTokens(entry.cache_read_tokens)} · out ${formatTokens(entry.total_output_tokens)}
            </div>
          </td>
          <td class="num">${formatDurationMs(entry.total_duration_ms)}</td>
          <td class="num">${entry.total_steps.toLocaleString("en-US")}</td>
          ${reflectionsCellHtml}
        </tr>
      `;
    })
    .join("");

  const levelsHeader = isV2
    ? escHtml(options.levelsHeader ?? "Levels Beaten (x/36)")
    : "Pass Rate";
  const scoreHeader = isV2 ? "OAE Score (0–100)" : "Score";
  const reflectionsHeader = isV2 ? `<th class="num">Reflections</th>` : "";

  container.innerHTML = `
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr>
            <th>Rank</th>
            <th>Agent</th>
            <th>Model</th>
            <th class="num">${levelsHeader}</th>
            <th class="num">${scoreHeader}</th>
            <th class="num">Tokens (incl. cache)</th>
            <th class="num">Duration</th>
            <th class="num">Steps</th>
            ${reflectionsHeader}
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>
  `;
}

export function renderHistoricalRunsTable(
  container: HTMLElement,
  runs: readonly RunRecord[],
): void {
  if (runs.length === 0) {
    container.innerHTML = `
      <div class="empty-state">
        <div class="empty-title">No historical runs match your filters</div>
      </div>
    `;
    return;
  }

  const rowsHtml = runs
    .map((run) => {
      const rate = run.total_count > 0 ? run.passed_count / run.total_count : 0;
      const statusBadge = run.is_complete
        ? `<span class="pill badge-pass">complete</span>`
        : `<span class="pill badge-warn">${escHtml(run.status || "partial")}</span>`;
      return `
        <tr class="clickable-row" data-run-id="${escHtml(run.run_id)}">
          <td>
            <div class="model-cell">
              <a class="row-link" href="#/runs/${encodeURIComponent(run.run_id)}">${escHtml(run.model)}</a>
              ${thinkingBadgeHtml(run.thinking)}
            </div>
            <div class="sub-metric">${escHtml(run.run_id)} · ${escHtml(run.started_at)}</div>
          </td>
          <td class="col-agent">${agentBadgeHtml(run.agent, run.llm_type)}</td>
          <td><span class="pill badge-neutral">${escHtml(run.game_id)}</span></td>
          <td>
            <span>${escHtml(run.suite_type)}</span>
            <span class="muted">${escHtml(run.suite_version || run.suite_id)}</span>
          </td>
          <td>${statusBadge}</td>
          <td class="num">${run.passed_count}/${run.total_count} (${formatPct(rate)})</td>
          <td class="num"><strong>${run.weighted_score.toFixed(2)}</strong> <span class="muted">/ ${run.max_weighted_score.toFixed(2)}</span></td>
          <td class="num">${formatTokens(run.total_tokens)}</td>
          <td class="num">${formatDurationMs(run.total_duration_ms)}</td>
          <td class="num">${run.total_steps}</td>
        </tr>
      `;
    })
    .join("");

  container.innerHTML = `
    <div class="table-scroll">
      <table class="data-table">
        <thead>
          <tr>
            <th>Model &amp; Timestamp</th>
            <th>Agent</th>
            <th>Game</th>
            <th>Suite</th>
            <th>Status</th>
            <th class="num">Passed</th>
            <th class="num">Score</th>
            <th class="num">Tokens</th>
            <th class="num">Duration</th>
            <th class="num">Steps</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    </div>
  `;

  container.querySelectorAll<HTMLTableRowElement>("tr.clickable-row").forEach((tr) => {
    tr.addEventListener("click", (ev) => {
      if ((ev.target as HTMLElement).closest("a")) return;
      const runId = tr.dataset.runId;
      if (runId) {
        window.location.hash = `#/runs/${encodeURIComponent(runId)}`;
      }
    });
  });
}
