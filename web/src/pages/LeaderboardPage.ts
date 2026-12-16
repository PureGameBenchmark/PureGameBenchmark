import { fetchStaticIndex, StaticDataMissingError } from "../api/staticClient.ts";
import { renderEfficiencyCharts, renderPassRateHeatmap } from "../components/efficiencyChart.ts";
import {
  agentBadgeHtml,
  escHtml,
  formatDurationMs,
  formatTokens,
  renderAggregatedLeaderboardTable,
  renderHistoricalRunsTable,
} from "../components/rankingTable.ts";
import {
  agentLabel,
  type AgentType,
  type GameMetadata,
  type LeaderboardEntry,
  type OfficialCohortGroup,
  type RunRecord,
  type StaticIndexData,
} from "../types.ts";

export interface PageHandle {
  dispose(): void;
}

export function aggregateRunsFrontend(runs: readonly RunRecord[]): LeaderboardEntry[] {
  const latestPerGame = new Map<string, RunRecord>();
  const sortedRuns = [...runs].sort((a, b) => {
    const fa = a.finished_at ?? "";
    const fb = b.finished_at ?? "";
    if (fa !== fb) return fb.localeCompare(fa);
    return b.started_at.localeCompare(a.started_at);
  });

  for (const r of sortedRuns) {
    const agent = agentLabel(r.llm_type, r.agent);
    const k = `${r.model}\0${r.thinking}\0${agent}\0${r.game_id}`;
    if (!latestPerGame.has(k)) {
      latestPerGame.set(k, r);
    }
  }

  const grouped = new Map<string, RunRecord[]>();
  for (const r of latestPerGame.values()) {
    const agent = agentLabel(r.llm_type, r.agent);
    const mk = `${r.model}\0${r.thinking}\0${agent}`;
    const arr = grouped.get(mk) ?? [];
    arr.push(r);
    grouped.set(mk, arr);
  }

  const entries: LeaderboardEntry[] = [];
  for (const groupRuns of grouped.values()) {
    const first = groupRuns[0];
    const agent = agentLabel(first.llm_type, first.agent);
    const passed_count = groupRuns.reduce((s, r) => s + r.passed_count, 0);
    const total_count = groupRuns.reduce((s, r) => s + r.total_count, 0);
    const weighted_score = Math.round(groupRuns.reduce((s, r) => s + r.weighted_score, 0) * 1e4) / 1e4;
    const max_weighted_score = Math.round(groupRuns.reduce((s, r) => s + r.max_weighted_score, 0) * 1e4) / 1e4;
    const total_input_tokens = groupRuns.reduce((s, r) => s + r.total_input_tokens, 0);
    const cache_read_tokens = groupRuns.reduce((s, r) => s + r.cache_read_tokens, 0);
    const cache_creation_tokens = groupRuns.reduce((s, r) => s + r.cache_creation_tokens, 0);
    const total_output_tokens = groupRuns.reduce((s, r) => s + r.total_output_tokens, 0);
    const total_tokens = total_input_tokens + total_output_tokens;
    const total_duration_ms = groupRuns.reduce((s, r) => s + r.total_duration_ms, 0);
    const total_steps = groupRuns.reduce((s, r) => s + r.total_steps, 0);
    const truncated_levels = groupRuns.reduce((s, r) => s + r.truncated_levels, 0);
    const gamesMap: Record<string, RunRecord> = {};
    for (const r of groupRuns) {
      gamesMap[r.game_id] = r;
    }

    entries.push({
      rank: 0,
      model: first.model,
      thinking: first.thinking,
      agent,
      llm_type: first.llm_type,
      games_completed: groupRuns.length,
      game_ids: groupRuns.map((r) => r.game_id).sort(),
      batch_ids: Array.from(new Set(groupRuns.map((r) => r.batch_id))).sort(),
      passed_count,
      total_count,
      pass_rate: total_count > 0 ? passed_count / total_count : 0,
      weighted_score,
      max_weighted_score,
      total_input_tokens,
      cache_read_tokens,
      cache_creation_tokens,
      total_output_tokens,
      total_tokens,
      total_duration_ms,
      total_steps,
      truncated_levels,
      games: gamesMap,
    });
  }

  entries.sort(
    (a, b) =>
      b.weighted_score - a.weighted_score ||
      a.total_tokens - b.total_tokens ||
      a.total_duration_ms - b.total_duration_ms ||
      a.total_steps - b.total_steps ||
      a.model.localeCompare(b.model) ||
      a.thinking.localeCompare(b.thinking) ||
      agentLabel(a.llm_type, a.agent).localeCompare(agentLabel(b.llm_type, b.agent)),
  );

  let prevRank = 0;
  let prevKey = "";
  entries.forEach((e, idx) => {
    const key = `${e.weighted_score}|${e.total_tokens}|${e.total_duration_ms}|${e.total_steps}`;
    e.rank = key === prevKey ? prevRank : idx + 1;
    prevRank = e.rank;
    prevKey = key;
  });

  return entries;
}

export interface CoverageSplit {
  full: LeaderboardEntry[];
  partial: LeaderboardEntry[];
}

function rankInPlace(entries: LeaderboardEntry[], byCoverage: boolean): void {
  const scoreKey = (e: LeaderboardEntry): number[] => {
    const base = [-e.weighted_score, e.total_tokens, e.total_duration_ms, e.total_steps];
    return byCoverage ? [-e.games_completed, ...base] : base;
  };
  const cmpKeys = (a: number[], b: number[]): number => {
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) return a[i] - b[i];
    }
    return 0;
  };
  entries.sort(
    (a, b) =>
      cmpKeys(scoreKey(a), scoreKey(b)) ||
      a.model.localeCompare(b.model) ||
      a.thinking.localeCompare(b.thinking) ||
      agentLabel(a.llm_type, a.agent).localeCompare(agentLabel(b.llm_type, b.agent)),
  );
  let prevRank = 0;
  let prevKey: number[] | null = null;
  entries.forEach((e, idx) => {
    const key = scoreKey(e);
    e.rank = prevKey !== null && cmpKeys(key, prevKey) === 0 ? prevRank : idx + 1;
    prevRank = e.rank;
    prevKey = key;
  });
}

/**
 * Split entries into the full board (covers every required game) and the partial-coverage list.
 * Each list is re-ranked independently; partial entries rank more completed games first.
 */
export function partitionByCoverage(
  entries: readonly LeaderboardEntry[],
  requiredGames: readonly string[],
): CoverageSplit {
  const full: LeaderboardEntry[] = [];
  const partial: LeaderboardEntry[] = [];
  for (const e of entries) {
    const have = new Set(e.game_ids);
    (requiredGames.every((g) => have.has(g)) ? full : partial).push({ ...e });
  }
  rankInPlace(full, false);
  rankInPlace(partial, true);
  return { full, partial };
}

export function filterLegacyRuns(
  runs: readonly RunRecord[],
  thinkingFilter = "all",
  gameFilter = "all",
  agentFilter = "all",
): RunRecord[] {
  return runs.filter(
    (r) =>
      r.suite_type === "legacy" &&
      (thinkingFilter === "all" || r.thinking === thinkingFilter) &&
      (gameFilter === "all" || r.game_id === gameFilter) &&
      (agentFilter === "all" || agentLabel(r.llm_type, r.agent) === agentFilter),
  );
}

export function mountLeaderboardPage(root: HTMLElement): PageHandle {
  let disposed = false;
  let suiteType: "official" | "custom" | "legacy" = "official";
  let cohortIdx = 0;
  let customSuiteId = "";
  let agentFilter = "all";
  let thinkingFilter = "all";
  let gameFilter = "all";
  let includeIncomplete = false;
  let showAllHistorical = false;
  let indexData: StaticIndexData | null = null;

  root.innerHTML = `<div class="loading-box">Loading benchmark leaderboard...</div>`;

  const render = (): void => {
    if (disposed || !indexData) return;
    const data = indexData;
    const groups: OfficialCohortGroup[] =
      data.official_groups && data.official_groups.length > 0
        ? data.official_groups
        : data.official?.groups ?? [];
    if (cohortIdx >= groups.length) cohortIdx = 0;
    const activeCohort = groups[cohortIdx] ?? null;

    if (!customSuiteId && data.custom.suites.length > 0) {
      customSuiteId = data.custom.suites[0].suite_id;
    }

    const hasLegacy = data.runs.some((r) => r.suite_type === "legacy");
    if (!hasLegacy && suiteType === "legacy") {
      suiteType = "official";
    }

    const thinkingModes = Array.from(
      new Set(data.runs.map((r) => r.thinking || "none")),
    ).sort();

    // Determine visible runs and aggregated leaderboard entries
    let filteredRuns: RunRecord[] = [];
    let entries: LeaderboardEntry[] = [];
    let partialEntries: LeaderboardEntry[] = [];
    let requiredGameCount = 0;

    if (suiteType === "official") {
      if (activeCohort) {
        filteredRuns = data.runs.filter((r) => {
          if (r.suite_type !== "official") return false;
          if (!includeIncomplete && !r.is_complete) return false;
          if (r.suite_version !== activeCohort.suite_version) return false;
          if (r.rules_version !== activeCohort.rules_version) return false;
          const cohortHashes = activeCohort.game_file_hashes;
          if (Object.keys(cohortHashes).length > 0) {
            if (!Object.prototype.hasOwnProperty.call(cohortHashes, r.game_id)) {
              return false;
            }
            const expectedHash = cohortHashes[r.game_id];
            if (expectedHash && r.game_file_hash !== expectedHash) return false;
          }
          if (thinkingFilter !== "all" && r.thinking !== thinkingFilter) return false;
          if (gameFilter !== "all" && r.game_id !== gameFilter) return false;
          if (agentFilter !== "all" && agentLabel(r.llm_type, r.agent) !== agentFilter) return false;
          return true;
        });

        const cohortGames =
          activeCohort.required_game_ids ?? Object.keys(activeCohort.game_file_hashes);
        const cohortGameSet = new Set(cohortGames);
        const standingsRuns =
          gameFilter === "all" && !includeIncomplete && cohortGameSet.size > 0
            ? filteredRuns.filter((r) => cohortGameSet.has(r.game_id))
            : filteredRuns;
        const requiredGames = gameFilter === "all" ? cohortGames : [gameFilter];
        requiredGameCount = requiredGames.length;
        const useCanonicalPrebuilt =
          !includeIncomplete &&
          thinkingFilter === "all" &&
          gameFilter === "all" &&
          agentFilter === "all";
        if (useCanonicalPrebuilt && activeCohort.partial_leaderboard) {
          entries = activeCohort.leaderboard;
          partialEntries = activeCohort.partial_leaderboard;
        } else if (includeIncomplete) {
          // Explicit "Include incomplete/partial" view: everything, clearly opted-in.
          entries = aggregateRunsFrontend(filteredRuns);
        } else {
          // Older exports without partial_leaderboard, or filtered views: split by coverage.
          const split = partitionByCoverage(
            useCanonicalPrebuilt ? activeCohort.leaderboard : aggregateRunsFrontend(standingsRuns),
            requiredGames,
          );
          entries = split.full;
          partialEntries = split.partial;
        }
      } else {
        filteredRuns = data.runs.filter(
          (r) =>
            r.suite_type === "official" &&
            (includeIncomplete || r.is_complete) &&
            (thinkingFilter === "all" || r.thinking === thinkingFilter) &&
            (gameFilter === "all" || r.game_id === gameFilter) &&
            (agentFilter === "all" || agentLabel(r.llm_type, r.agent) === agentFilter),
        );
        entries = aggregateRunsFrontend(filteredRuns);
      }
    } else if (suiteType === "legacy") {
      filteredRuns = filterLegacyRuns(data.runs, thinkingFilter, gameFilter, agentFilter);
      entries = aggregateRunsFrontend(filteredRuns);
    } else {
      const activeCustom =
        data.custom.suites.find((s) => s.suite_id === customSuiteId) ??
        data.custom.suites[0] ??
        null;
      filteredRuns = (activeCustom ? activeCustom.runs : data.custom.runs).filter(
        (r) =>
          (includeIncomplete || r.is_complete) &&
          (thinkingFilter === "all" || r.thinking === thinkingFilter) &&
          (gameFilter === "all" || r.game_id === gameFilter) &&
          (agentFilter === "all" || agentLabel(r.llm_type, r.agent) === agentFilter),
      );
      // Always aggregate custom runs on frontend so entry.games populates heatmap & game chips
      // and incomplete runs respect the includeIncomplete filter.
      entries = aggregateRunsFrontend(filteredRuns);
    }

    // KPI summary
    const topEntry = entries[0] ?? null;
    const mostEfficient =
      entries.length > 0
        ? [...entries].sort(
            (a, b) =>
              b.weighted_score / Math.max(1, b.total_tokens) -
              a.weighted_score / Math.max(1, a.total_tokens),
          )[0]
        : null;

    const defaultSuiteVersion =
      data.official?.suite_version || data.active_suite_version || "v1.2";
    const defaultRulesVersion =
      data.official?.rules_version || data.active_rules_version || "2.0";

    const cohortOptions = groups
      .map(
        (g, idx) =>
          `<option value="${idx}" ${idx === cohortIdx ? "selected" : ""}>suite ${escHtml(g.suite_version || defaultSuiteVersion)} · rules ${escHtml(g.rules_version || defaultRulesVersion)} (${g.leaderboard.length} models${g.partial_leaderboard?.length ? ` + ${g.partial_leaderboard.length} partial` : ""})</option>`,
      )
      .join("");

    const customOptions = data.custom.suites
      .map(
        (s) =>
          `<option value="${escHtml(s.suite_id)}" ${s.suite_id === customSuiteId ? "selected" : ""}>${escHtml(s.suite_id)} (${s.runs.length} runs)</option>`,
      )
      .join("");

    const agentModes: AgentType[] = ["PGB", "Claude", "Codex"];
    const agentOptions = [
      `<option value="all" ${agentFilter === "all" ? "selected" : ""}>All Agents</option>`,
      ...agentModes.map(
        (a) => `<option value="${escHtml(a)}" ${agentFilter === a ? "selected" : ""}>${escHtml(a)}</option>`,
      ),
    ].join("");

    const entryLlmType = (e: LeaderboardEntry): string | undefined =>
      e.llm_type ?? Object.values(e.games ?? {})[0]?.llm_type;

    const thinkingOptions = [
      `<option value="all" ${thinkingFilter === "all" ? "selected" : ""}>All Thinking</option>`,
      ...thinkingModes.map(
        (m) => `<option value="${escHtml(m)}" ${thinkingFilter === m ? "selected" : ""}>${escHtml(m)}</option>`,
      ),
    ].join("");

    const gameOptions = [
      `<option value="all" ${gameFilter === "all" ? "selected" : ""}>All Games (${data.games.length})</option>`,
      ...data.games.map(
        (g) => `<option value="${escHtml(g.id)}" ${gameFilter === g.id ? "selected" : ""}>${escHtml(g.name)} (${escHtml(g.id)})</option>`,
      ),
    ].join("");

    const cohortRequiredIds =
      suiteType === "official" &&
      activeCohort &&
      gameFilter === "all" &&
      !includeIncomplete &&
      activeCohort.required_game_ids &&
      activeCohort.required_game_ids.length > 0
        ? new Set(activeCohort.required_game_ids)
        : null;
    const visibleGames: GameMetadata[] =
      gameFilter === "all"
        ? cohortRequiredIds
          ? data.games.filter((g) => cohortRequiredIds.has(g.id))
          : data.games
        : data.games.filter((g) => g.id === gameFilter);

    root.innerHTML = `
      <div class="page-stack">
        <section class="hero-strip">
          <div>
            <h1>Benchmark Leaderboard</h1>
            <p class="hero-sub">
              Pure reasoning &amp; efficiency evaluation across ${data.games.length} registered game(s) · Exported ${escHtml(data.generated_at)}
            </p>
          </div>
          <div class="hero-actions">
            <a class="btn-primary" href="#/replay">Open 3-Way 3D Replay</a>
          </div>
        </section>

        <section class="kpi-grid">
          <div class="kpi-card">
            <span class="kpi-label">Active Cohort</span>
            <strong class="kpi-value">${
              suiteType === "official"
                ? escHtml(activeCohort?.suite_version || defaultSuiteVersion)
                : suiteType === "legacy"
                  ? "legacy"
                  : escHtml(customSuiteId || "custom")
            }</strong>
            <span class="kpi-meta">${
              suiteType === "official"
                ? `rules ${escHtml(activeCohort?.rules_version || defaultRulesVersion)}`
                : suiteType === "legacy"
                  ? "Imported Historical Results (no 3D replay)"
                  : "Procedural Custom Suite"
            }</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Ranked Models</span>
            <strong class="kpi-value">${entries.length}</strong>
            <span class="kpi-meta">${filteredRuns.length} run record(s) matched</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Top Score Leader</span>
            <div class="kpi-value-row">
              <strong class="kpi-value" title="${topEntry ? escHtml(`${topEntry.model} [${agentLabel(entryLlmType(topEntry), topEntry.agent)}] (${topEntry.thinking})`) : ""}">${topEntry ? escHtml(topEntry.model) : "—"}</strong>
              ${topEntry ? agentBadgeHtml(topEntry.agent, entryLlmType(topEntry)) : ""}
            </div>
            <span class="kpi-meta">${topEntry ? `${escHtml(topEntry.thinking)} · ${topEntry.weighted_score.toFixed(2)} pts · ${topEntry.passed_count}/${topEntry.total_count} solved` : "No runs yet"}</span>
          </div>
          <div class="kpi-card">
            <span class="kpi-label">Best Score / Token</span>
            <div class="kpi-value-row">
              <strong class="kpi-value" title="${mostEfficient ? escHtml(`${mostEfficient.model} [${agentLabel(entryLlmType(mostEfficient), mostEfficient.agent)}] (${mostEfficient.thinking})`) : ""}">${mostEfficient ? escHtml(mostEfficient.model) : "—"}</strong>
              ${mostEfficient ? agentBadgeHtml(mostEfficient.agent, entryLlmType(mostEfficient)) : ""}
            </div>
            <span class="kpi-meta">${mostEfficient ? `${escHtml(mostEfficient.thinking)} · ${formatTokens(mostEfficient.total_tokens)} tok · ${formatDurationMs(mostEfficient.total_duration_ms)}` : "No runs yet"}</span>
          </div>
        </section>

        <section class="panel controls-panel">
          <div class="filter-bar">
            <div class="segmented" role="group" aria-label="Suite Selector">
              <button type="button" class="btn-seg ${suiteType === "official" ? "active" : ""}" data-suite="official">Official</button>
              <button type="button" class="btn-seg ${suiteType === "custom" ? "active" : ""}" data-suite="custom">Custom</button>
              ${hasLegacy ? `<button type="button" class="btn-seg ${suiteType === "legacy" ? "active" : ""}" data-suite="legacy">Legacy</button>` : ""}
            </div>

            ${
              suiteType === "official"
                ? `<select id="lb-cohort" class="select-input" aria-label="Official cohort version">${cohortOptions || `<option value="0">suite ${escHtml(defaultSuiteVersion)} · rules ${escHtml(defaultRulesVersion)} (0 models)</option>`}</select>`
                : suiteType === "custom"
                  ? `<select id="lb-custom-suite" class="select-input" aria-label="Custom suite">${customOptions || `<option value="">No custom suites</option>`}</select>`
                  : `<span class="pill badge-neutral" id="lb-legacy-note">Imported historical results · no 3D replay</span>`
            }

            <select id="lb-agent" class="select-input" aria-label="Agent filter">${agentOptions}</select>
            <select id="lb-thinking" class="select-input" aria-label="Thinking filter">${thinkingOptions}</select>
            <select id="lb-game" class="select-input" aria-label="Game filter">${gameOptions}</select>

            <label class="toggle-chip">
              <input type="checkbox" id="lb-incomplete" ${includeIncomplete ? "checked" : ""} />
              <span>Include incomplete/partial</span>
            </label>
            <label class="toggle-chip">
              <input type="checkbox" id="lb-history" ${showAllHistorical ? "checked" : ""} />
              <span>Show all historical runs</span>
            </label>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <h3>${showAllHistorical ? "All Historical Run Records" : "Model Standings"}</h3>
            <span class="muted">${showAllHistorical ? "Every matching historical run (newest first)" : "Latest run per (model, thinking, agent, game) in cohort"}</span>
          </div>
          <div id="lb-table-host"></div>
        </section>

        ${
          !showAllHistorical && partialEntries.length > 0
            ? `<section class="panel" id="lb-partial-panel">
          <div class="panel-head">
            <h3>Partial Coverage</h3>
            <span class="muted">Not ranked on the full board: these models have not completed all ${requiredGameCount} game(s) of this cohort</span>
          </div>
          <div id="lb-partial-host"></div>
        </section>`
            : ""
        }

        <section id="lb-charts-host"></section>
        <section id="lb-heatmap-host"></section>
      </div>
    `;

    const tableHost = root.querySelector<HTMLElement>("#lb-table-host")!;
    const chartsHost = root.querySelector<HTMLElement>("#lb-charts-host")!;
    const heatmapHost = root.querySelector<HTMLElement>("#lb-heatmap-host")!;

    if (showAllHistorical) {
      renderHistoricalRunsTable(tableHost, filteredRuns);
    } else {
      renderAggregatedLeaderboardTable(tableHost, entries, visibleGames, {
        includeIncomplete,
      });
      const partialHost = root.querySelector<HTMLElement>("#lb-partial-host");
      if (partialHost) {
        renderAggregatedLeaderboardTable(partialHost, partialEntries, visibleGames, {
          includeIncomplete,
        });
      }
    }
    renderEfficiencyCharts(chartsHost, entries);
    renderPassRateHeatmap(heatmapHost, entries, visibleGames);

    root.querySelectorAll<HTMLButtonElement>("[data-suite]").forEach((btn) => {
      btn.addEventListener("click", () => {
        suiteType = btn.dataset.suite as "official" | "custom" | "legacy";
        render();
      });
    });

    root.querySelector<HTMLSelectElement>("#lb-cohort")?.addEventListener("change", (ev) => {
      cohortIdx = Number((ev.target as HTMLSelectElement).value);
      render();
    });
    root.querySelector<HTMLSelectElement>("#lb-custom-suite")?.addEventListener("change", (ev) => {
      customSuiteId = (ev.target as HTMLSelectElement).value;
      render();
    });
    root.querySelector<HTMLSelectElement>("#lb-agent")?.addEventListener("change", (ev) => {
      agentFilter = (ev.target as HTMLSelectElement).value;
      render();
    });
    root.querySelector<HTMLSelectElement>("#lb-thinking")?.addEventListener("change", (ev) => {
      thinkingFilter = (ev.target as HTMLSelectElement).value;
      render();
    });
    root.querySelector<HTMLSelectElement>("#lb-game")?.addEventListener("change", (ev) => {
      gameFilter = (ev.target as HTMLSelectElement).value;
      render();
    });
    root.querySelector<HTMLInputElement>("#lb-incomplete")?.addEventListener("change", (ev) => {
      includeIncomplete = (ev.target as HTMLInputElement).checked;
      render();
    });
    root.querySelector<HTMLInputElement>("#lb-history")?.addEventListener("change", (ev) => {
      showAllHistorical = (ev.target as HTMLInputElement).checked;
      render();
    });
  };

  fetchStaticIndex()
    .then((data) => {
      if (disposed) return;
      indexData = data;
      render();
    })
    .catch((err) => {
      if (disposed) return;
      if (err instanceof StaticDataMissingError) {
        root.innerHTML = `
          <div class="empty-state">
            <div class="empty-title">No Static Leaderboard Export Found</div>
            <p class="empty-sub">This server looks like a live arena server or an unbuilt static directory. Export results with <code>pgb leaderboard build</code>, or switch to the Live Arena.</p>
            <div style="margin-top:1rem;"><a class="btn-primary" href="#/live">Go to Live Arena</a></div>
          </div>
        `;
      } else {
        root.innerHTML = `<div class="error-banner">${escHtml(err instanceof Error ? err.message : String(err))}</div>`;
      }
    });

  return {
    dispose: () => {
      disposed = true;
    },
  };
}
