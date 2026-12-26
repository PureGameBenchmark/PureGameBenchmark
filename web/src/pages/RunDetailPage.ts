import { fetchStaticIndex } from "../api/staticClient.ts";
import {
  agentBadgeHtml,
  escHtml,
  formatDurationMs,
  formatPct,
  formatTokens,
  terminalBadgeHtml,
  thinkingBadgeHtml,
} from "../components/rankingTable.ts";
import {
  agentLabel,
  type AttemptIndexEntry,
  type RunRecord,
  type StaticIndexData,
} from "../types.ts";
import type { PageHandle } from "./LeaderboardPage.ts";

const TIER_ORDER = ["easy", "medium", "hard"];

const TERMINAL_COLORS: Record<string, string> = {
  solved: "#10b981",
  out_of_steps: "#f59e0b",
  out_of_calls: "#fb923c",
  out_of_chances: "#f97316",
  deadlock: "#f43f5e",
  failed_final_attempt: "#ef4444",
  out_of_time: "#eab308",
  context_overflow: "#a855f7",
  empty_response_limit: "#94a3b8",
  api_error: "#dc2626",
  interrupted: "#64748b",
};

export function dedupLatestAttemptsAll(
  attemptsIndex: readonly AttemptIndexEntry[],
): AttemptIndexEntry[] {
  const latestIdx = new Map<string, number>();
  attemptsIndex.forEach((a, idx) => {
    latestIdx.set(`${a.run_id}\0${a.level_id}`, idx);
  });
  return attemptsIndex.filter(
    (a, idx) => latestIdx.get(`${a.run_id}\0${a.level_id}`) === idx,
  );
}

export function dedupLatestAttemptsForRun(
  attemptsIndex: AttemptIndexEntry[],
  runId: string,
): AttemptIndexEntry[] {
  const byLevel = new Map<string, AttemptIndexEntry>();
  for (const a of attemptsIndex) {
    if (a.run_id === runId) {
      byLevel.set(a.level_id, a);
    }
  }
  return Array.from(byLevel.values()).sort((a, b) => {
    const hasA = typeof a.level_index === "number";
    const hasB = typeof b.level_index === "number";
    if (hasA && hasB && a.level_index !== b.level_index) {
      return a.level_index! - b.level_index!;
    }
    if (hasA !== hasB) return hasA ? -1 : 1;
    return a.level_id.localeCompare(b.level_id);
  });
}

export function renderRunDetailData(
  root: HTMLElement,
  data: StaticIndexData,
  runId: string,
  options: { tierFilter?: string; statusFilter?: string } = {},
): boolean {
  const run: RunRecord | undefined = data.runs.find((r) => r.run_id === runId);
  if (!run) {
    root.innerHTML = `
      <div class="empty-state">
        <div class="empty-title">Run not found: ${escHtml(runId)}</div>
        <a class="btn-ghost" href="#/">Back to Leaderboard</a>
      </div>
    `;
    return false;
  }

  const tierFilter = options.tierFilter ?? "all";
  const statusFilter = options.statusFilter ?? "all";
  const isV2 = data.benchmark_version === 2;
  const attempts: AttemptIndexEntry[] = dedupLatestAttemptsForRun(
    data.attempts_index,
    runId,
  );

  const comparableCountByHash = new Map<string, number>();
  for (const a of dedupLatestAttemptsAll(data.attempts_index)) {
    if (a.replay_url && a.puzzle_hash) {
      comparableCountByHash.set(
        a.puzzle_hash,
        (comparableCountByHash.get(a.puzzle_hash) ?? 0) + 1,
      );
    }
  }

  // Terminal breakdown
  const termCounts = new Map<string, number>();
  for (const a of attempts) {
    termCounts.set(a.terminal, (termCounts.get(a.terminal) ?? 0) + 1);
  }
  const totalAtt = Math.max(1, attempts.length);
  const barSlices = Array.from(termCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .map(([term, cnt]) => {
      const pct = (cnt / totalAtt) * 100;
      const color = TERMINAL_COLORS[term] ?? "#64748b";
      return `<div class="term-slice" style="width:${pct.toFixed(2)}%;background:${color}" title="${escHtml(term)}: ${cnt}"></div>`;
    })
    .join("");
  const legendItems = Array.from(termCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .map(([term, cnt]) => {
      const color = TERMINAL_COLORS[term] ?? "#64748b";
      return `<span class="term-legend-item"><i style="background:${color}"></i>${escHtml(term)} <strong>${cnt}</strong></span>`;
    })
    .join("");

  // Tier breakdown
  const tierCards = TIER_ORDER.map((tier) => {
    const items = attempts.filter((a) => a.tier === tier);
    if (items.length === 0) return "";
    const passed = items.filter((a) => a.passed).length;
    const avgSteps = items.reduce((s, a) => s + a.steps, 0) / items.length;
    const avgTok =
      items.reduce((s, a) => s + a.input_tokens + a.output_tokens, 0) / items.length;
    return `
      <div class="kpi-card">
        <span class="kpi-label">Tier: ${escHtml(tier)}</span>
        <strong class="kpi-value">${passed}/${items.length}</strong>
        <span class="kpi-meta">Avg ${avgSteps.toFixed(1)} steps · ${formatTokens(avgTok)} tok</span>
      </div>
    `;
  }).join("");

  const visible = attempts.filter((a) => {
    if (tierFilter !== "all" && a.tier !== tierFilter) return false;
    if (statusFilter === "passed" && !a.passed) return false;
    if (statusFilter === "failed" && a.passed) return false;
    return true;
  });

  const groupedByTier = TIER_ORDER.map((tier) => {
    const items = visible.filter((a) => a.tier === tier);
    if (items.length === 0) return "";
    const cards = items
      .map((a) => {
        const totalTok = a.input_tokens + a.output_tokens;
        const comparableCnt = comparableCountByHash.get(a.puzzle_hash) ?? 0;
        const hasV2LevelFields =
          isV2 ||
          typeof a.oae_efficiency === "number" ||
          typeof a.ref_steps === "number";
        const scorePill = hasV2LevelFields
          ? `<span class="stat-pill">Δ ${a.score.toFixed(2)} pts</span>`
          : typeof a.extra_metrics?.base_score === "number" &&
              typeof a.extra_metrics?.speed_bonus === "number"
            ? `<span class="stat-pill" title="Base ${Number(a.extra_metrics.base_score).toFixed(2)} + Speed ${Number(a.extra_metrics.speed_bonus).toFixed(2)}">${a.score.toFixed(2)} pts</span>`
            : `<span class="stat-pill">${a.score.toFixed(2)} pts</span>`;
        const effPill =
          typeof a.oae_efficiency === "number"
            ? `<span class="stat-pill">eff ${a.oae_efficiency.toFixed(2)}</span>`
            : "";
        const refStepsPill =
          typeof a.ref_steps === "number"
            ? `<span class="stat-pill">S_opt ${a.ref_steps}</span>`
            : "";
        const reflPill =
          typeof a.reflection_calls === "number"
            ? `<span class="stat-pill">${a.reflection_calls} refl</span>`
            : "";
        const resetPill =
          typeof a.reset_count === "number"
            ? `<span class="stat-pill">${a.reset_count} reset</span>`
            : "";
        const levelIndexBadge =
          typeof a.level_index === "number"
            ? `<span class="pill badge-neutral">L${a.level_index}</span> `
            : "";
        const costMetric =
          typeof a.extra_metrics?.cost === "number"
            ? `<span class="stat-pill">Cost ${Number(a.extra_metrics.cost).toFixed(0)}</span>`
            : "";
        const truncPill =
          a.truncated_turns > 0
            ? `<span class="stat-pill stat-warn">trunc ${a.truncated_turns}</span>`
            : "";
        const replayActions = a.replay_url
          ? `<div class="level-actions">
              <a class="btn-xs btn-primary" href="#/replay?hash=${encodeURIComponent(a.puzzle_hash)}&attempts=${encodeURIComponent(a.attempt_id)}">3D Replay</a>
              ${
                comparableCnt > 1
                  ? `<a class="btn-xs btn-ghost" href="#/replay?hash=${encodeURIComponent(a.puzzle_hash)}">Compare (${comparableCnt})</a>`
                  : ""
              }
            </div>`
          : `<span class="muted">No replay file</span>`;

        return `
          <article class="level-card ${a.passed ? "is-pass" : "is-fail"}">
            <div class="level-card-top">
              <div>
                ${levelIndexBadge}<strong class="level-id">${escHtml(a.level_id)}</strong>
                <div class="hash-chip" title="Puzzle Hash: ${escHtml(a.puzzle_hash)}">#${escHtml(a.puzzle_hash.slice(0, 8))}</div>
              </div>
              ${terminalBadgeHtml(a.terminal, a.passed)}
            </div>
            <div class="level-metrics">
              ${scorePill}
              ${effPill}
              <span class="stat-pill">${a.steps} steps</span>
              ${refStepsPill}
              ${hasV2LevelFields ? "" : `<span class="stat-pill">${a.tool_calls} calls</span>`}
              ${reflPill}
              ${resetPill}
              <span class="stat-pill">${formatDurationMs(a.duration_ms)}</span>
              <span class="stat-pill">${formatTokens(totalTok)} tok</span>
              ${costMetric}
              ${truncPill}
            </div>
            ${replayActions}
          </article>
        `;
      })
      .join("");

    return `
      <div class="tier-section">
        <h4 class="tier-heading">${escHtml(tier.toUpperCase())} (${items.filter((x) => x.passed).length}/${items.length})</h4>
        <div class="level-grid">${cards}</div>
      </div>
    `;
  }).join("");

  const passRate = run.total_count > 0 ? run.passed_count / run.total_count : 0;
  const heroScore = isV2 ? (run.oae_score ?? run.weighted_score) : run.weighted_score;
  const heroMax = isV2 ? 100 : run.max_weighted_score;
  const seedBadge =
    isV2 && typeof run.seed === "number"
      ? `<span class="pill badge-neutral">seed ${run.seed}</span>`
      : "";
  const stopReasonBadge =
    isV2 && run.stop_reason
      ? `<span class="pill badge-neutral">${escHtml(run.stop_reason)}</span>`
      : "";
  const heroReflMeta =
    isV2 && typeof run.reflection_calls === "number"
      ? ` · ${run.reflection_calls} refl`
      : "";

  root.innerHTML = `
    <div class="page-stack">
      <div class="breadcrumb-row">
        <a class="btn-ghost" href="#/">← Back to Leaderboard</a>
        <span class="muted">Batch: ${escHtml(run.batch_id)} · Run: ${escHtml(run.run_id)}</span>
      </div>

      <section class="hero-strip">
        <div>
          <div class="model-cell">
            <h1>${escHtml(run.model)}</h1>
            ${agentBadgeHtml(run.agent, run.llm_type)}
            ${thinkingBadgeHtml(run.thinking)}
            <span class="pill badge-neutral">${escHtml(run.game_id)}</span>
            ${seedBadge}
            ${stopReasonBadge}
            <span class="pill ${run.is_complete ? "badge-pass" : "badge-warn"}">${run.is_complete ? "Complete" : escHtml(run.status)}</span>
          </div>
          <p class="hero-sub">
            Agent: <code>${escHtml(agentLabel(run.llm_type, run.agent))}</code>${run.llm_type ? ` (<code>${escHtml(run.llm_type)}</code>)` : ""} ·
            Suite: <code>${escHtml(run.suite_type)}</code> (${escHtml(run.suite_version || run.suite_id)}) ·
            Rules <code>${escHtml(run.rules_version)}</code> ·
            Game hash <code>${escHtml(run.game_file_hash.slice(0, 12))}</code>
          </p>
        </div>
        <div class="run-score-hero">
          <div class="big-score">${heroScore.toFixed(2)} <span>/ ${heroMax.toFixed(2)}</span></div>
          <div class="muted">${run.passed_count}/${run.total_count} passed (${formatPct(passRate)})${heroReflMeta} · ${formatDurationMs(run.total_duration_ms)} · ${formatTokens(run.total_tokens)} tok</div>
        </div>
      </section>

      <section class="kpi-grid">${tierCards}</section>

      <section class="panel">
        <div class="panel-head">
          <h3>Terminal Reason Distribution</h3>
          <span class="muted">${attempts.length} recorded puzzle attempt(s)</span>
        </div>
        <div class="term-bar">${barSlices}</div>
        <div class="term-legend">${legendItems}</div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <h3>Puzzle Results Grid</h3>
          <div class="filter-bar">
            <select id="rd-tier" class="select-input">
              <option value="all" ${tierFilter === "all" ? "selected" : ""}>All Tiers</option>
              <option value="easy" ${tierFilter === "easy" ? "selected" : ""}>Easy</option>
              <option value="medium" ${tierFilter === "medium" ? "selected" : ""}>Medium</option>
              <option value="hard" ${tierFilter === "hard" ? "selected" : ""}>Hard</option>
            </select>
            <select id="rd-status" class="select-input">
              <option value="all" ${statusFilter === "all" ? "selected" : ""}>All Outcomes</option>
              <option value="passed" ${statusFilter === "passed" ? "selected" : ""}>Passed Only</option>
              <option value="failed" ${statusFilter === "failed" ? "selected" : ""}>Failed Only</option>
            </select>
          </div>
        </div>
        ${groupedByTier || `<div class="empty-state">No puzzle attempts match the active filters.</div>`}
      </section>
    </div>
  `;
  return true;
}

export function mountRunDetailPage(root: HTMLElement, runId: string): PageHandle {
  let disposed = false;
  let tierFilter = "all";
  let statusFilter = "all";

  root.innerHTML = `<div class="loading-box">Loading run ${escHtml(runId)}...</div>`;

  fetchStaticIndex()
    .then((data) => {
      if (disposed) return;

      const render = (): void => {
        if (disposed) return;
        const found = renderRunDetailData(root, data, runId, {
          tierFilter,
          statusFilter,
        });
        if (!found) return;

        root.querySelector<HTMLSelectElement>("#rd-tier")?.addEventListener("change", (ev) => {
          tierFilter = (ev.target as HTMLSelectElement).value;
          render();
        });
        root.querySelector<HTMLSelectElement>("#rd-status")?.addEventListener("change", (ev) => {
          statusFilter = (ev.target as HTMLSelectElement).value;
          render();
        });
      };

      render();
    })
    .catch((err) => {
      if (disposed) return;
      root.innerHTML = `<div class="error-banner">${escHtml(err instanceof Error ? err.message : String(err))}</div>`;
    });

  return {
    dispose: () => {
      disposed = true;
    },
  };
}
