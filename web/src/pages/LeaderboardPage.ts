import { fetchStaticIndex, StaticDataMissingError } from "../api/staticClient.ts";
import { renderPassRateHeatmap } from "../components/efficiencyChart.ts";
import {
  agentBadgeHtml,
  escHtml,
  formatCount,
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

function round4(n: number): number {
  return Math.round(n * 1e4) / 1e4;
}

function round2(n: number): number {
  return Math.round(n * 1e2) / 1e2;
}

function meanOf(nums: readonly number[]): number {
  return nums.length === 0 ? 0 : nums.reduce((s, x) => s + x, 0) / nums.length;
}

function sampleStdDdof1(nums: readonly number[]): number | null {
  if (nums.length <= 1) return null;
  const mean = meanOf(nums);
  const variance =
    nums.reduce((s, x) => s + (x - mean) * (x - mean), 0) / (nums.length - 1);
  return Math.sqrt(variance);
}

const V2_CORE_GAME_IDS: readonly string[] = [
  "blackbox",
  "bridge_lab",
  "cube",
  "freecell",
  "guess",
  "klotski",
  "loopy",
  "minesweeper",
  "pattern",
  "pegs",
  "sokoban",
  "tangram",
];

const V2_OPT_IN_GAME_IDS: readonly string[] = [
  "atomix",
  "baba_is_you",
  "bridges",
  "dominosa",
  "flip",
  "kakuro",
  "marble_run",
  "rush_hour",
  "sudoku",
  "yinyang",
];

const V2_OPT_IN_GAME_SET = new Set<string>(V2_OPT_IN_GAME_IDS);

function aggregateRunsFrontendV2(
  runs: readonly RunRecord[],
  includeOptIn = false,
): LeaderboardEntry[] {
  const completedRuns = [...runs]
    .filter((r) => r.is_complete && (includeOptIn || !V2_OPT_IN_GAME_SET.has(r.game_id)))
    .sort((a, b) => {
      const fa = a.finished_at ?? "";
      const fb = b.finished_at ?? "";
      if (fa !== fb) return fb.localeCompare(fa);
      if (a.started_at !== b.started_at) return b.started_at.localeCompare(a.started_at);
      return b.run_id.localeCompare(a.run_id);
    });

  // For each (model, thinking, agent, game_id), identify latest completed run's batch_id
  const latestBatchByGame = new Map<string, string>();
  const seedRunsByGame = new Map<string, Map<number, RunRecord>>();

  for (const r of completedRuns) {
    const agent = agentLabel(r.llm_type, r.agent);
    const gk = `${r.model}\0${r.thinking}\0${agent}\0${r.game_id}`;
    let batchId = latestBatchByGame.get(gk);
    if (batchId === undefined) {
      batchId = r.batch_id;
      latestBatchByGame.set(gk, batchId);
    }
    if (r.batch_id !== batchId) continue;

    let bySeed = seedRunsByGame.get(gk);
    if (!bySeed) {
      bySeed = new Map<number, RunRecord>();
      seedRunsByGame.set(gk, bySeed);
    }
    const seed = r.seed ?? 0;
    if (!bySeed.has(seed)) {
      bySeed.set(seed, r);
    }
  }

  interface GameAgg {
    latest: RunRecord;
    scoresBySeed: Map<number, number>;
    scoreMean: number;
    scoreStd: number | null;
    seedsCount: number;
    passedAvg: number;
    totalAvg: number;
    inputTokensAvg: number;
    cacheReadAvg: number;
    cacheCreationAvg: number;
    outputTokensAvg: number;
    durationAvg: number;
    stepsAvg: number;
    reflectionsAvg: number;
    truncatedAvg: number;
    batchId: string;
  }

  const groupedByModel = new Map<string, GameAgg[]>();
  for (const [gk, bySeed] of seedRunsByGame.entries()) {
    const list = Array.from(bySeed.values());
    const latest = list[0];
    const scoresBySeed = new Map<number, number>();
    for (const r of list) {
      scoresBySeed.set(r.seed ?? 0, r.oae_score ?? r.weighted_score);
    }
    const scores = Array.from(scoresBySeed.values());
    const agg: GameAgg = {
      latest,
      scoresBySeed,
      scoreMean: meanOf(scores),
      scoreStd: sampleStdDdof1(scores),
      seedsCount: list.length,
      passedAvg: meanOf(list.map((r) => r.passed_count)),
      totalAvg: meanOf(list.map((r) => r.total_count)),
      inputTokensAvg: meanOf(list.map((r) => r.total_input_tokens)),
      cacheReadAvg: meanOf(list.map((r) => r.cache_read_tokens)),
      cacheCreationAvg: meanOf(list.map((r) => r.cache_creation_tokens)),
      outputTokensAvg: meanOf(list.map((r) => r.total_output_tokens)),
      durationAvg: meanOf(list.map((r) => r.total_duration_ms)),
      stepsAvg: meanOf(list.map((r) => r.total_steps)),
      reflectionsAvg: meanOf(list.map((r) => r.reflection_calls ?? 0)),
      truncatedAvg: meanOf(list.map((r) => r.truncated_levels)),
      batchId: latestBatchByGame.get(gk) ?? latest.batch_id,
    };
    const agent = agentLabel(latest.llm_type, latest.agent);
    const mk = `${latest.model}\0${latest.thinking}\0${agent}`;
    const arr = groupedByModel.get(mk) ?? [];
    arr.push(agg);
    groupedByModel.set(mk, arr);
  }

  const entries: LeaderboardEntry[] = [];
  for (const gameAggs of groupedByModel.values()) {
    const first = gameAggs[0].latest;
    const agent = agentLabel(first.llm_type, first.agent);
    const oae_score = round4(meanOf(gameAggs.map((g) => g.scoreMean)));
    // Match db.py _build_v2_entries: min seeds across games and portfolio ddof=1 std.
    const seeds_count = Math.min(...gameAggs.map((g) => g.seedsCount));
    let oae_std: number | null = null;
    if (seeds_count >= 2) {
      const firstSeedKeys = Array.from(gameAggs[0].scoresBySeed.keys());
      const commonSeeds = firstSeedKeys
        .filter((seed) => gameAggs.every((g) => g.scoresBySeed.has(seed)))
        .sort((a, b) => a - b);
      if (commonSeeds.length >= 2) {
        const portfolio = commonSeeds.map(
          (seed) =>
            gameAggs.reduce(
              (sum, g) => sum + (g.scoresBySeed.get(seed) ?? 0),
              0,
            ) / gameAggs.length,
        );
        const std = sampleStdDdof1(portfolio);
        oae_std = std !== null ? round4(std) : null;
      } else {
        // Fallback when game batches have disjoint seed sets.
        const varSum = gameAggs.reduce((sum, g) => {
          const sd = g.scoreStd ?? 0;
          return sum + sd * sd;
        }, 0);
        oae_std = round4(Math.sqrt(varSum) / gameAggs.length);
      }
    }
    const passed_count = round2(gameAggs.reduce((s, g) => s + g.passedAvg, 0));
    const total_count = round2(gameAggs.reduce((s, g) => s + g.totalAvg, 0));
    const total_input_tokens = Math.round(
      gameAggs.reduce((s, g) => s + g.inputTokensAvg, 0),
    );
    const cache_read_tokens = Math.round(
      gameAggs.reduce((s, g) => s + g.cacheReadAvg, 0),
    );
    const cache_creation_tokens = Math.round(
      gameAggs.reduce((s, g) => s + g.cacheCreationAvg, 0),
    );
    const total_output_tokens = Math.round(
      gameAggs.reduce((s, g) => s + g.outputTokensAvg, 0),
    );
    const total_tokens = total_input_tokens + total_output_tokens;
    const total_duration_ms = Math.round(
      gameAggs.reduce((s, g) => s + g.durationAvg, 0),
    );
    const total_steps = Math.round(gameAggs.reduce((s, g) => s + g.stepsAvg, 0));
    const reflection_calls = Math.round(
      gameAggs.reduce((s, g) => s + g.reflectionsAvg, 0),
    );
    const truncated_levels = Math.round(
      gameAggs.reduce((s, g) => s + g.truncatedAvg, 0),
    );
    const gamesMap: Record<string, RunRecord> = {};
    for (const g of gameAggs) {
      gamesMap[g.latest.game_id] = {
        ...g.latest,
        passed_count: round2(g.passedAvg),
        total_count: round2(g.totalAvg),
        weighted_score: round4(g.scoreMean),
        oae_score: round4(g.scoreMean),
        oae_std: g.scoreStd !== null ? round4(g.scoreStd) : null,
        seeds_count: g.seedsCount,
        max_weighted_score: 100,
        reflection_calls: Math.round(g.reflectionsAvg),
      };
    }

    entries.push({
      rank: 0,
      model: first.model,
      thinking: first.thinking,
      agent,
      llm_type: first.llm_type,
      games_completed: gameAggs.length,
      game_ids: gameAggs.map((g) => g.latest.game_id).sort(),
      batch_ids: Array.from(new Set(gameAggs.map((g) => g.batchId))).sort(),
      passed_count,
      total_count,
      pass_rate: total_count > 0 ? passed_count / total_count : 0,
      weighted_score: oae_score,
      max_weighted_score: 100,
      oae_score,
      oae_std,
      seeds_count,
      reflection_calls,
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

  rankInPlace(entries, false);
  return entries;
}

export function aggregateRunsFrontend(
  runs: readonly RunRecord[],
  options: { benchmarkVersion?: 1 | 2; includeOptIn?: boolean } = {},
): LeaderboardEntry[] {
  if (options.benchmarkVersion === 2) {
    return aggregateRunsFrontendV2(runs, Boolean(options.includeOptIn));
  }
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

function oaeCellColor(oaeScore: number): string {
  const ratio = Math.max(0, Math.min(1, oaeScore / 100));
  if (ratio >= 0.85) return "rgba(16, 185, 129, 0.38)";
  if (ratio >= 0.55) return "rgba(234, 179, 8, 0.30)";
  if (ratio > 0) return "rgba(249, 115, 22, 0.28)";
  return "rgba(239, 68, 68, 0.22)";
}

function renderV2OaeMatrix(
  container: HTMLElement,
  entries: readonly LeaderboardEntry[],
  games: readonly Pick<GameMetadata, "id" | "name">[],
  title: string,
  subtitle: string,
): void {
  if (entries.length === 0 || games.length === 0) {
    container.innerHTML = "";
    return;
  }

  const headers = games
    .map((g) => `<th title="${escHtml(g.name)}">${escHtml(g.id)}</th>`)
    .join("");

  const rows = entries
    .map((entry) => {
      const fallbackLlmType =
        entry.llm_type ?? Object.values(entry.games ?? {})[0]?.llm_type;
      const agent = agentLabel(fallbackLlmType, entry.agent);
      const cells = games
        .map((g) => {
          const run = entry.games?.[g.id];
          if (!run) {
            return `<td class="hm-cell hm-empty">—</td>`;
          }
          const oae = run.oae_score ?? run.weighted_score;
          const stdText =
            typeof run.oae_std === "number" && Number.isFinite(run.oae_std)
              ? ` ±${run.oae_std.toFixed(2)}`
              : "";
          const passedText = `${formatCount(run.passed_count)}/${formatCount(run.total_count)}`;
          const tip = `${entry.model} [${agent}] (${entry.thinking}) · ${g.name}: ${oae.toFixed(2)}${stdText} OAE · ${passedText}`;
          return `<td class="hm-cell" style="background:${oaeCellColor(oae)}">
            <a class="hm-link" href="#/runs/${encodeURIComponent(run.run_id)}" title="${escHtml(tip)}">
              <strong>${oae.toFixed(2)}</strong>
              <span>${passedText}</span>
            </a>
          </td>`;
        })
        .join("");

      return `
        <tr>
          <th class="hm-row-head">
            <span>${escHtml(entry.model)}</span>
            ${agentBadgeHtml(entry.agent, fallbackLlmType)}
            <span class="pill badge-neutral">${escHtml(entry.thinking)}</span>
          </th>
          ${cells}
        </tr>
      `;
    })
    .join("");

  container.innerHTML = `
    <div class="panel">
      <div class="panel-head">
        <h3>${escHtml(title)}</h3>
        <span class="muted">${escHtml(subtitle)}</span>
      </div>
      <div class="table-scroll">
        <table class="heatmap-table">
          <thead>
            <tr>
              <th>Model Identity</th>
              ${headers}
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>
  `;
}

function renderV2ScoringPanelHtml(suiteVersion: string, rulesVersion: string): string {
  return `
    <section class="panel" id="lb-scoring-panel">
      <div class="panel-head">
        <h3>WitnessBench Evaluation &amp; OAE Scoring Criteria</h3>
        <span class="muted">
          Rules ${escHtml(rulesVersion)} · Suite ${escHtml(suiteVersion)} ·
          <a href="https://github.com/PureGameBenchmark/PureGameBenchmark" target="_blank" rel="noopener noreferrer">github.com/PureGameBenchmark/PureGameBenchmark</a>
        </span>
      </div>
      <div class="scoring-grid">
        <div class="scoring-card">
          <h4>OAE Efficiency Formula (0–100)</h4>
          <ul class="scoring-list">
            <li><strong>Level Score:</strong> <code>min((S_opt / S_agent)^2, 1.15)</code> if solved; unsolved or unreached levels score <code>0</code>.</li>
            <li><strong>Level Weights:</strong> <code>L1 = 1</code>, <code>L2 = 2</code>, <code>L3 = 3</code> (denominator <code>W = 6</code>).</li>
            <li><strong>Game Score (0–100):</strong> <code>100 × min(weighted_eff / 6, solved_weights / 6)</code>.</li>
            <li><strong>No Time Bonus:</strong> All wall-clock timing bonuses are removed (<code>0</code>).</li>
          </ul>
        </div>
        <div class="scoring-card">
          <h4>Suite Partition &amp; Multi-Seed Aggregation</h4>
          <ul class="scoring-list">
            <li><strong>12 Core Games (36 Hard Levels):</strong> Arithmetic mean of the 12 game scores (<code>0.00–100.00</code>).</li>
            <li><strong>10 Opt-In Games (30 Hard Levels):</strong> Reported independently in the Opt-In section; excluded from Core mean.</li>
            <li><strong>Multi-Seed (<code>--seeds N</code>):</strong> Latest completed batch per <code>(model, thinking, agent, game)</code>, deduplicated by <code>seed</code>, mean ± <code>ddof=1</code> sample std.</li>
          </ul>
        </div>
        <div class="scoring-card">
          <h4>Budgets &amp; Tie-Breakers</h4>
          <ul class="scoring-list">
            <li><strong>Budgets:</strong> <code>300</code> atomic steps/level · <code>150</code> reflections/game · <code>16</code> actions/plan · <code>5</code> invalid replies.</li>
            <li><strong>Rule Book:</strong> Max <code>15</code> rules, <code>+2</code> added per call, carried verbatim across <code>L1 → L2 → L3</code>.</li>
            <li><strong>Tie-Breakers:</strong> Higher OAE → fewer tokens → shorter duration → fewer steps.</li>
          </ul>
        </div>
      </div>
    </section>
  `;
}

function renderV1ScoringPanelHtml(): string {
  return `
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
  `;
}

export function renderLeaderboardData(root: HTMLElement, data: StaticIndexData): void {
  const isV2 = data.benchmark_version === 2;
  const groups: OfficialCohortGroup[] =
    data.official_groups && data.official_groups.length > 0
      ? data.official_groups
      : data.official?.groups ?? [];
  const activeCohort = groups[0] ?? null;

  let filteredRuns: RunRecord[] = [];
  let entries: LeaderboardEntry[] = [];
  let partialEntries: LeaderboardEntry[] = [];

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
      if (
        activeCohort.suite_manifest_hash &&
        r.suite_manifest_hash !== activeCohort.suite_manifest_hash
      ) {
        return false;
      }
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
      partialEntries = activeCohort.partial_leaderboard;
    } else {
      const split = partitionByCoverage(
        activeCohort.leaderboard ??
          aggregateRunsFrontend(standingsRuns, { benchmarkVersion: isV2 ? 2 : 1 }),
        cohortGames,
      );
      entries = split.full;
      partialEntries = split.partial;
    }
  } else {
    filteredRuns = data.runs.filter(
      (r) => r.suite_type === "official" && r.is_complete,
    );
    if (isV2) {
      const requiredCore =
        data.official?.required_game_ids && data.official.required_game_ids.length > 0
          ? data.official.required_game_ids
          : V2_CORE_GAME_IDS;
      const split = partitionByCoverage(
        aggregateRunsFrontend(filteredRuns, { benchmarkVersion: 2 }),
        requiredCore,
      );
      entries = split.full;
      partialEntries = split.partial;
    } else {
      entries = aggregateRunsFrontend(filteredRuns, { benchmarkVersion: 1 });
    }
  }

  const optInGameIds = isV2
    ? activeCohort?.opt_in_game_ids ?? data.official?.opt_in_game_ids ?? []
    : [];
  const optInRaw = isV2
    ? activeCohort?.opt_in_leaderboard ?? data.official?.opt_in_leaderboard
    : undefined;
  const optInEntries = isV2
    ? optInRaw !== undefined
      ? optInRaw
      : optInGameIds.length > 0
        ? aggregateRunsFrontend(
            filteredRuns.filter((r) => optInGameIds.includes(r.game_id)),
            { benchmarkVersion: 2, includeOptIn: true },
          )
        : []
    : [];

  // KPI summary
  const topEntry = entries[0] ?? null;
  const mostEfficient =
    entries.length > 0
      ? [...entries].sort(
          (a, b) =>
            (b.oae_score ?? b.weighted_score) / Math.max(1, b.total_tokens) -
            (a.oae_score ?? a.weighted_score) / Math.max(1, a.total_tokens),
        )[0]
      : null;

  const defaultSuiteVersion =
    data.official?.suite_version || data.active_suite_version || (isV2 ? "v2.0" : "v1.3");
  const defaultRulesVersion =
    data.official?.rules_version ||
    data.active_rules_version ||
    (isV2 ? "v2-oae-1.0" : "2.0");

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

  const topScoreMeta = topEntry
    ? isV2
      ? (() => {
          const topScore = topEntry.oae_score ?? topEntry.weighted_score;
          const stdText =
            topEntry.oae_std !== null &&
            topEntry.oae_std !== undefined &&
            Number.isFinite(topEntry.oae_std)
              ? ` ±${topEntry.oae_std.toFixed(2)}`
              : "";
          return `${escHtml(topEntry.thinking)} · ${topScore.toFixed(2)}${stdText} OAE · ${topEntry.passed_count}/${topEntry.total_count} beaten`;
        })()
      : `${escHtml(topEntry.thinking)} · ${topEntry.weighted_score.toFixed(2)} pts · ${topEntry.passed_count}/${topEntry.total_count} solved`
    : "No runs yet";

  const partialSectionHtml =
    isV2 && partialEntries.length > 0
      ? `
        <section class="panel" id="lb-partial-panel">
          <div class="panel-head">
            <h3>Partial Core Coverage</h3>
            <span class="muted">Models missing at least one of the 12 Core games (not ranked in main board)</span>
          </div>
          <div id="lb-partial-table-host"></div>
        </section>
      `
      : "";

  const optInChipsHtml = optInGameIds
    .map((id) => `<span class="pill badge-neutral">${escHtml(id)}</span>`)
    .join(" ");

  const optInSectionHtml =
    isV2 && (optInEntries.length > 0 || optInGameIds.length > 0)
      ? `
        <section class="panel" id="lb-opt-in-panel">
          <div class="panel-head">
            <h3>Opt-In Games (${optInGameIds.length || 10})</h3>
            <span class="muted">Reported independently; excluded from the 12 Core OAE mean</span>
          </div>
          ${optInChipsHtml ? `<div class="opt-in-chips">${optInChipsHtml}</div>` : ""}
          <div id="lb-opt-in-table-host"></div>
          <div id="lb-opt-in-matrix-host"></div>
        </section>
      `
      : "";

  root.innerHTML = `
    <div class="page-stack">
      <section class="hero-strip">
        <div>
          <h1>${isV2 ? "WitnessBench v2 Leaderboard" : "Benchmark Leaderboard"}</h1>
          <p class="hero-sub">
            ${
              isV2
                ? "Evaluates 12 Core (+ 10 Opt-In) games with hidden rules, stateless reflection + carried Rule Book, and 0–100 OAE efficiency scoring."
                : "Evaluates 12 puzzle games with randomly generated levels, hidden game names, a 10-minute fail limit, and time-weighted scoring."
            }
          </p>
          ${
            isV2
              ? `<p class="hero-note">3 hard levels per game (36 Core + 30 Opt-In). Multi-seed runs report latest-batch mean ± ddof=1 sample std.</p>`
              : `<p class="hero-note">Note: Astra and Fable APIs are not included due to budget constraints; Sol is evaluated only via its coding agent plan (Codex).</p>`
          }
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
          <span class="kpi-label">${isV2 ? "Top OAE Leader" : "Top Score Leader"}</span>
          <div class="kpi-value-row">
            <strong class="kpi-value" title="${topEntry ? escHtml(`${topEntry.model} [${agentLabel(entryLlmType(topEntry), topEntry.agent)}] (${topEntry.thinking})`) : ""}">${topEntry ? escHtml(topEntry.model) : "—"}</strong>
            ${topEntry ? agentBadgeHtml(topEntry.agent, entryLlmType(topEntry)) : ""}
          </div>
          <span class="kpi-meta">${topScoreMeta}</span>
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
          <h3>${isV2 ? "12 Core Model Standings" : "Model Standings"}</h3>
          <span class="muted">${isV2 ? "Latest batch per (model, thinking, agent, game) · Multi-seed mean ± ddof=1 std" : "Latest run per (model, thinking, agent, game) in cohort"}</span>
        </div>
        <div id="lb-table-host"></div>
      </section>

      ${partialSectionHtml}
      ${optInSectionHtml}

      <section id="lb-heatmap-host"></section>

      ${isV2 ? renderV2ScoringPanelHtml(activeCohort?.suite_version || defaultSuiteVersion, activeCohort?.rules_version || defaultRulesVersion) : renderV1ScoringPanelHtml()}
    </div>
  `;

  const tableHost = root.querySelector<HTMLElement>("#lb-table-host")!;
  const heatmapHost = root.querySelector<HTMLElement>("#lb-heatmap-host")!;

  renderAggregatedLeaderboardTable(tableHost, entries, visibleGames, {
    includeIncomplete: false,
    benchmarkVersion: isV2 ? 2 : 1,
  });

  if (isV2 && partialEntries.length > 0) {
    const partialHost = root.querySelector<HTMLElement>("#lb-partial-table-host");
    if (partialHost) {
      renderAggregatedLeaderboardTable(partialHost, partialEntries, visibleGames, {
        includeIncomplete: true,
        benchmarkVersion: 2,
        levelsHeader: "Levels Beaten",
      });
    }
  }

  if (isV2 && (optInEntries.length > 0 || optInGameIds.length > 0)) {
    const optInHost = root.querySelector<HTMLElement>("#lb-opt-in-table-host");
    const optInMatrixHost = root.querySelector<HTMLElement>("#lb-opt-in-matrix-host");
    const gameMetaById = new Map(data.games.map((g) => [g.id, g]));
    const optInIdsOrdered = Array.from(
      new Set([
        ...optInGameIds,
        ...optInEntries.flatMap((e) => Object.keys(e.games ?? {})),
      ]),
    );
    const optInGames: Array<Pick<GameMetadata, "id" | "name">> =
      optInIdsOrdered.length > 0
        ? optInIdsOrdered.map((id) => gameMetaById.get(id) ?? { id, name: id })
        : data.games;
    if (optInHost) {
      const optInGameMeta = data.games.filter((g) =>
        optInIdsOrdered.includes(g.id),
      );
      renderAggregatedLeaderboardTable(optInHost, optInEntries, optInGameMeta, {
        includeIncomplete: false,
        benchmarkVersion: 2,
        levelsHeader: "Levels Beaten",
      });
    }
    if (optInMatrixHost) {
      renderV2OaeMatrix(
        optInMatrixHost,
        optInEntries,
        optInGames,
        "Opt-In Per-Game OAE Breakdown (0–100)",
        "Click any cell to inspect run details · Shows OAE score and levels beaten (x/3)",
      );
    }
  }

  if (isV2) {
    renderV2OaeMatrix(
      heatmapHost,
      entries,
      visibleGames,
      "Model × Core Game OAE Matrix (0–100)",
      "Click any evaluated cell to inspect puzzle-by-puzzle results & launch 3D replay",
    );
  } else {
    renderPassRateHeatmap(heatmapHost, entries, visibleGames);
  }
}

export function mountLeaderboardPage(root: HTMLElement): PageHandle {
  let disposed = false;
  let indexData: StaticIndexData | null = null;

  root.innerHTML = `<div class="loading-box">Loading benchmark leaderboard...</div>`;

  const render = (): void => {
    if (disposed || !indexData) return;
    renderLeaderboardData(root, indexData);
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
