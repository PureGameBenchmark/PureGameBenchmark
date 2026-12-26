import { fetchStaticIndex, StaticDataMissingError } from "../api/staticClient.ts";
import { renderPassRateHeatmap } from "../components/efficiencyChart.ts";
import {
  agentBadgeHtml,
  escHtml,
  formatDurationMs,
  formatTokens,
  renderAggregatedLeaderboardTable,
} from "../components/rankingTable.ts";
import {
  agentLabel,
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
  let indexData: StaticIndexData | null = null;

  root.innerHTML = `<div class="loading-box">Loading benchmark leaderboard...</div>`;

  const render = (): void => {
    if (disposed || !indexData) return;
    const data = indexData;
    const groups: OfficialCohortGroup[] =
      data.official_groups && data.official_groups.length > 0
        ? data.official_groups
        : data.official?.groups ?? [];
    const activeCohort = groups[0] ?? null;

    let filteredRuns: RunRecord[] = [];
    let entries: LeaderboardEntry[] = [];

    if (activeCohort) {
      const cohortVersions = new Set(
        activeCohort.suite_versions && activeCohort.suite_versions.length > 0
          ? activeCohort.suite_versions
          : [activeCohort.suite_version],
      );
      filteredRuns = data.runs.filter((r) => {
        if (r.suite_type !== "official") return false;
        if (!r.is_complete) return false;
        if (!cohortVersions.has(r.suite_version)) return false;
        if (r.rules_version !== activeCohort.rules_version) return false;
        const cohortHashes = activeCohort.game_file_hashes;
        if (Object.keys(cohortHashes).length > 0) {
          if (!Object.prototype.hasOwnProperty.call(cohortHashes, r.game_id)) {
            return false;
          }
          const expectedHash = cohortHashes[r.game_id];
          if (expectedHash && r.game_file_hash !== expectedHash) return false;
        }
        return true;
      });

      const cohortGames =
        activeCohort.required_game_ids ?? Object.keys(activeCohort.game_file_hashes);
      const cohortGameSet = new Set(cohortGames);
      const standingsRuns =
        cohortGameSet.size > 0
          ? filteredRuns.filter((r) => cohortGameSet.has(r.game_id))
          : filteredRuns;
      if (activeCohort.partial_leaderboard) {
        entries = activeCohort.leaderboard;
      } else {
        const split = partitionByCoverage(
          activeCohort.leaderboard ?? aggregateRunsFrontend(standingsRuns),
          cohortGames,
        );
        entries = split.full;
      }
    } else {
      filteredRuns = data.runs.filter(
        (r) => r.suite_type === "official" && r.is_complete,
      );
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
      data.official?.suite_version || data.active_suite_version || "v1.3";
    const defaultRulesVersion =
      data.official?.rules_version || data.active_rules_version || "2.0";

    const entryLlmType = (e: LeaderboardEntry): string | undefined =>
      e.llm_type ?? Object.values(e.games ?? {})[0]?.llm_type;

    const cohortRequiredIds =
      activeCohort &&
      activeCohort.required_game_ids &&
      activeCohort.required_game_ids.length > 0
        ? new Set(activeCohort.required_game_ids)
        : null;
    const visibleGames: GameMetadata[] = cohortRequiredIds
      ? data.games.filter((g) => cohortRequiredIds.has(g.id))
      : data.games;

    root.innerHTML = `
      <div class="page-stack">
        <section class="hero-strip">
          <div>
            <h1>Benchmark Leaderboard</h1>
            <p class="hero-sub">
              Evaluates 12 puzzle games with randomly generated levels, hidden game names, a 10-minute fail limit, and time-weighted scoring.
            </p>
            <p class="hero-note">
              Note: Astra and Fable APIs are not included due to budget constraints; Sol is evaluated only via its coding agent plan (Codex).
            </p>
          </div>
          <div class="hero-actions">
            <a class="btn-ghost" href="https://github.com/PureGameBenchmark/PureGameBenchmark" target="_blank" rel="noopener noreferrer">GitHub Repository ↗</a>
            <a class="btn-primary" href="#/replay">Open 3-Way 3D Replay</a>
          </div>
        </section>

        <section class="kpi-grid">
          <div class="kpi-card">
            <span class="kpi-label">Active Cohort</span>
            <strong class="kpi-value">${escHtml(activeCohort?.suite_version || defaultSuiteVersion)}</strong>
            <span class="kpi-meta">rules ${escHtml(activeCohort?.rules_version || defaultRulesVersion)}</span>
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

        <section class="panel">
          <div class="panel-head">
            <h3>Model Standings</h3>
            <span class="muted">Latest run per (model, thinking, agent, game) in cohort</span>
          </div>
          <div id="lb-table-host"></div>
        </section>

        <section id="lb-heatmap-host"></section>

        <section class="panel" id="lb-scoring-panel">
          <div class="panel-head">
            <h3>Evaluation &amp; Scoring Criteria</h3>
            <span class="muted">
              Rules v2.0 · Suite v1.3 ·
              <a href="https://github.com/PureGameBenchmark/PureGameBenchmark" target="_blank" rel="noopener noreferrer">github.com/PureGameBenchmark/PureGameBenchmark</a>
            </span>
          </div>
          <div class="scoring-grid">
            <div class="scoring-card">
              <h4>Difficulty Weighting &amp; Speed Bonus (80% / 20%)</h4>
              <ul class="scoring-list">
                <li><strong>Solved Level Score:</strong> <code>w + 0.25 × w × f(t)</code>; unsolved or timed-out levels score <code>0</code>.</li>
                <li><strong>Base Weights (w):</strong> <code>easy = 1</code>, <code>medium = 2</code>, <code>hard = 3</code> (max speed bonus: <code>0.25</code>, <code>0.50</code>, <code>0.75</code>).</li>
                <li><strong>Per-Level Max:</strong> <code>easy 1.25</code>, <code>medium 2.50</code>, <code>hard 3.75</code>.</li>
                <li><strong>Per-Game Max (15 levels):</strong> <code>37.5</code> pts (<code>30</code> base + <code>7.5</code> speed).</li>
                <li><strong>Core Overall Max (12 games, 180 puzzles):</strong> <code>450.0</code> pts (<code>360</code> base + <code>90</code> speed).</li>
              </ul>
            </div>
            <div class="scoring-card">
              <h4>Time Limit &amp; Speed Schedule f(t)</h4>
              <ul class="scoring-list">
                <li><strong>Unified Limit:</strong> <code>600s</code> (10 min) per level across all tiers and games.</li>
                <li><strong>Effective Duration t:</strong> Excludes discarded <code>api_retry</code> stream-drop retries and backoff wait time.</li>
                <li><strong>Step Schedule f(t):</strong> <code>≤30s: 1.0</code> · <code>≤60s: 0.8</code> · <code>≤120s: 0.6</code> · <code>≤240s: 0.4</code> · <code>≤420s: 0.2</code> · <code>420–600s: 0.0</code>.</li>
                <li><strong>Cohort Isolation:</strong> Standings are grouped by <code>(rules_version, game_file_hash)</code>; suite bumps that only add opt-in games stay unified.</li>
              </ul>
            </div>
            <div class="scoring-card">
              <h4>Tie-Breakers &amp; Ranking Rules</h4>
              <ol class="scoring-list">
                <li>Higher <strong>weighted total score</strong> (<code>weighted_score</code>) ranks first.</li>
                <li>Fewer <strong>total tokens</strong> (<code>input + output</code>, including cache reads) ranks first.</li>
                <li>Shorter <strong>total duration</strong> (<code>total_duration_ms</code>) ranks first.</li>
                <li>Fewer <strong>total steps</strong> (<code>total_steps</code>) ranks first.</li>
              </ol>
              <p class="scoring-note">Full standings require completing all 12 core games (<code>is_complete = 1</code>). Agents (<code>PGB</code>, <code>Claude</code>, <code>Codex</code>) are ranked independently.</p>
            </div>
          </div>
        </section>
      </div>
    `;

    const tableHost = root.querySelector<HTMLElement>("#lb-table-host")!;
    const heatmapHost = root.querySelector<HTMLElement>("#lb-heatmap-host")!;

    renderAggregatedLeaderboardTable(tableHost, entries, visibleGames, {
      includeIncomplete: false,
    });
    renderPassRateHeatmap(heatmapHost, entries, visibleGames);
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
            <p class="empty-sub">Export leaderboard data with <code>pgb leaderboard build</code> to populate this site.</p>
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
