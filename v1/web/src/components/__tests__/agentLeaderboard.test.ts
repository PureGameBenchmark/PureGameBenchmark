import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  agentLabel,
  type GameMetadata,
  type RunRecord,
} from "../../types.ts";
import {
  agentBadgeHtml,
  renderAggregatedLeaderboardTable,
  renderHistoricalRunsTable,
} from "../rankingTable.ts";
import {
  renderEfficiencyCharts,
  renderPassRateHeatmap,
} from "../efficiencyChart.ts";
import {
  aggregateRunsFrontend,
  filterLegacyRuns,
  partitionByCoverage,
} from "../../pages/LeaderboardPage.ts";

function makeRun(overrides: Partial<RunRecord> = {}): RunRecord {
  return {
    run_id: "r-1",
    batch_id: "b-1",
    game_id: "sokoban",
    model: "gpt-6.2-sol",
    llm_type: "openai_completion",
    thinking: "max",
    suite_type: "official",
    suite_id: "official-v1.2",
    suite_version: "v1.2",
    rules_version: "2.0",
    game_file_hash: "h-soko",
    suite_manifest_hash: "m-1",
    is_complete: true,
    started_at: "2026-12-16T01:00:00Z",
    finished_at: "2026-12-16T01:05:00Z",
    status: "complete",
    passed_count: 10,
    total_count: 15,
    weighted_score: 20,
    max_weighted_score: 30,
    total_input_tokens: 1000,
    cache_read_tokens: 200,
    cache_creation_tokens: 0,
    total_output_tokens: 500,
    total_tokens: 1500,
    total_duration_ms: 12000,
    total_steps: 40,
    truncated_levels: 0,
    ...overrides,
  };
}

function makeFakeContainer(): HTMLElement {
  return {
    innerHTML: "",
    querySelector() {
      return null;
    },
    querySelectorAll() {
      return [];
    },
  } as unknown as HTMLElement;
}

describe("agentLabel", () => {
  it("maps CLI llm_types to Claude/Codex and all legacy/API protocols to PGB", () => {
    assert.equal(agentLabel("claude_code_cli"), "Claude");
    assert.equal(agentLabel("CLAUDE_CODE_CLI"), "Claude");
    assert.equal(agentLabel("codex_cli"), "Codex");
    assert.equal(agentLabel("CODEX_CLI"), "Codex");
    assert.equal(agentLabel("openai_completion"), "PGB");
    assert.equal(agentLabel("anthropic_message"), "PGB");
    assert.equal(agentLabel("openai_response"), "PGB");
    assert.equal(agentLabel(undefined), "PGB");
    assert.equal(agentLabel(null), "PGB");
    assert.equal(agentLabel(""), "PGB");
  });

  it("prefers explicit agent override when valid", () => {
    assert.equal(agentLabel("openai_completion", "Claude"), "Claude");
    assert.equal(agentLabel("claude_code_cli", "Codex"), "Codex");
    assert.equal(agentLabel("codex_cli", "PGB"), "PGB");
    assert.equal(agentLabel(undefined, "Claude"), "Claude");
    assert.equal(agentLabel("claude_code_cli", ""), "Claude");
    assert.equal(agentLabel("codex_cli", null), "Codex");
  });
});

describe("agentBadgeHtml", () => {
  it("renders distinct badge CSS classes for PGB, Claude, and Codex", () => {
    const pgb = agentBadgeHtml("PGB");
    const claude = agentBadgeHtml("Claude");
    const codex = agentBadgeHtml("Codex");

    assert.match(pgb, /class="pill badge-agent-pgb"/);
    assert.ok(pgb.includes(">PGB<"));

    assert.match(claude, /class="pill badge-agent-claude"/);
    assert.ok(claude.includes(">Claude<"));

    assert.match(codex, /class="pill badge-agent-codex"/);
    assert.ok(codex.includes(">Codex<"));
  });

  it("falls back to llmType when agent is omitted", () => {
    assert.match(agentBadgeHtml(undefined, "claude_code_cli"), /badge-agent-claude/);
    assert.match(agentBadgeHtml(undefined, "codex_cli"), /badge-agent-codex/);
    assert.match(agentBadgeHtml(undefined, "anthropic_message"), /badge-agent-pgb/);
    assert.match(agentBadgeHtml(undefined, undefined), /badge-agent-pgb/);
  });
});

describe("aggregateRunsFrontend with Agent dimension", () => {
  it("keeps PGB, Claude, and Codex as 3 separate entries for same (model, thinking) while collapsing PGB API protocols", () => {
    const runs: RunRecord[] = [
      // Older PGB run via openai_completion
      makeRun({
        run_id: "r-pgb-old",
        llm_type: "openai_completion",
        started_at: "2026-12-16T01:00:00Z",
        finished_at: "2026-12-16T01:05:00Z",
        weighted_score: 12,
      }),
      // Newer PGB run via anthropic_message (must deduplicate with openai_completion under PGB)
      makeRun({
        run_id: "r-pgb-new",
        llm_type: "anthropic_message",
        started_at: "2026-12-16T02:00:00Z",
        finished_at: "2026-12-16T02:05:00Z",
        weighted_score: 18,
      }),
      // Same model+thinking on Claude CLI
      makeRun({
        run_id: "r-claude",
        llm_type: "claude_code_cli",
        agent: "Claude",
        started_at: "2026-12-16T03:00:00Z",
        finished_at: "2026-12-16T03:05:00Z",
        weighted_score: 25,
      }),
      // Same model+thinking on Codex CLI
      makeRun({
        run_id: "r-codex",
        llm_type: "codex_cli",
        started_at: "2026-12-16T04:00:00Z",
        finished_at: "2026-12-16T04:05:00Z",
        weighted_score: 22,
      }),
    ];

    const entries = aggregateRunsFrontend(runs);
    assert.equal(entries.length, 3);

    assert.equal(entries[0].agent, "Claude");
    assert.equal(entries[0].llm_type, "claude_code_cli");
    assert.equal(entries[0].weighted_score, 25);

    assert.equal(entries[1].agent, "Codex");
    assert.equal(entries[1].llm_type, "codex_cli");
    assert.equal(entries[1].weighted_score, 22);

    assert.equal(entries[2].agent, "PGB");
    assert.equal(entries[2].llm_type, "anthropic_message");
    assert.equal(entries[2].weighted_score, 18);
    assert.equal(entries[2].games?.sokoban?.run_id, "r-pgb-new");
  });

  it("tie-breaks identical scores deterministically by agent in both aggregateRunsFrontend and partitionByCoverage", () => {
    const runs: RunRecord[] = [
      makeRun({ run_id: "r-pgb", llm_type: "openai_response", weighted_score: 20 }),
      makeRun({ run_id: "r-codex", llm_type: "codex_cli", weighted_score: 20 }),
      makeRun({ run_id: "r-claude", llm_type: "claude_code_cli", weighted_score: 20 }),
    ];

    const entries = aggregateRunsFrontend(runs);
    assert.deepEqual(
      entries.map((e) => e.agent),
      ["Claude", "Codex", "PGB"],
    );
    assert.deepEqual(
      entries.map((e) => e.rank),
      [1, 1, 1],
    );

    const split = partitionByCoverage(entries, ["sokoban"]);
    assert.deepEqual(
      split.full.map((e) => e.agent),
      ["Claude", "Codex", "PGB"],
    );
  });
});

describe("filterLegacyRuns with optional 4th agentFilter argument", () => {
  const runs: RunRecord[] = [
    makeRun({
      run_id: "r-leg-pgb-soko",
      suite_type: "legacy",
      is_complete: false,
      game_id: "sokoban",
      thinking: "none",
      llm_type: "openai_completion",
    }),
    makeRun({
      run_id: "r-leg-claude-cube",
      suite_type: "legacy",
      is_complete: false,
      game_id: "cube",
      thinking: "max",
      llm_type: "claude_code_cli",
    }),
    makeRun({
      run_id: "r-leg-codex-cube",
      suite_type: "legacy",
      is_complete: false,
      game_id: "cube",
      thinking: "max",
      llm_type: "codex_cli",
      agent: "Codex",
    }),
    makeRun({
      run_id: "r-off",
      suite_type: "official",
      is_complete: true,
      game_id: "cube",
      llm_type: "claude_code_cli",
    }),
  ];

  it("remains 100% compatible with legacy 3-argument calls", () => {
    const allLegacy = filterLegacyRuns(runs, "all", "all");
    assert.equal(allLegacy.length, 3);

    const cubeOnly = filterLegacyRuns(runs, "all", "cube");
    assert.deepEqual(
      cubeOnly.map((r) => r.run_id),
      ["r-leg-claude-cube", "r-leg-codex-cube"],
    );
  });

  it("filters by 4th agentFilter argument cleanly", () => {
    assert.deepEqual(
      filterLegacyRuns(runs, "all", "all", "PGB").map((r) => r.run_id),
      ["r-leg-pgb-soko"],
    );
    assert.deepEqual(
      filterLegacyRuns(runs, "all", "all", "Claude").map((r) => r.run_id),
      ["r-leg-claude-cube"],
    );
    assert.deepEqual(
      filterLegacyRuns(runs, "all", "all", "Codex").map((r) => r.run_id),
      ["r-leg-codex-cube"],
    );
    assert.deepEqual(
      filterLegacyRuns(runs, "max", "cube", "Claude").map((r) => r.run_id),
      ["r-leg-claude-cube"],
    );
  });
});

describe("Leaderboard tables, charts, and heatmap render Agent badges", () => {
  const games: GameMetadata[] = [
    {
      id: "sokoban",
      name: "Sokoban",
      phase: 1,
      category: "spatial",
      version: "1.0",
      rules_version: "2.0",
      has_hidden_state: false,
      default_limits: {},
    },
  ];

  it("renders Agent column and badges in aggregated & historical tables, charts, and heatmap", () => {
    const runs: RunRecord[] = [
      makeRun({ run_id: "r-pgb", llm_type: "openai_completion", weighted_score: 18 }),
      makeRun({ run_id: "r-claude", llm_type: "claude_code_cli", weighted_score: 24 }),
      makeRun({ run_id: "r-codex", llm_type: "codex_cli", weighted_score: 21 }),
    ];
    const entries = aggregateRunsFrontend(runs);

    const aggHost = makeFakeContainer();
    renderAggregatedLeaderboardTable(aggHost, entries, games);
    assert.ok(aggHost.innerHTML.includes("<th>Agent</th>"));
    assert.ok(aggHost.innerHTML.includes("badge-agent-pgb"));
    assert.ok(aggHost.innerHTML.includes("badge-agent-claude"));
    assert.ok(aggHost.innerHTML.includes("badge-agent-codex"));

    const histHost = makeFakeContainer();
    renderHistoricalRunsTable(histHost, runs);
    assert.ok(histHost.innerHTML.includes("<th>Agent</th>"));
    assert.ok(histHost.innerHTML.includes("badge-agent-pgb"));
    assert.ok(histHost.innerHTML.includes("badge-agent-claude"));
    assert.ok(histHost.innerHTML.includes("badge-agent-codex"));

    const chartHost = makeFakeContainer();
    renderEfficiencyCharts(chartHost, entries);
    assert.ok(chartHost.innerHTML.includes("[Claude]"));
    assert.ok(chartHost.innerHTML.includes("[Codex]"));
    assert.ok(chartHost.innerHTML.includes("[PGB]"));

    const hmHost = makeFakeContainer();
    renderPassRateHeatmap(hmHost, entries, games);
    assert.ok(hmHost.innerHTML.includes("badge-agent-pgb"));
    assert.ok(hmHost.innerHTML.includes("badge-agent-claude"));
    assert.ok(hmHost.innerHTML.includes("badge-agent-codex"));
  });

  it("handles legacy LeaderboardEntry lacking agent and llm_type by defaulting badge to PGB", () => {
    const legacyEntry = {
      ...aggregateRunsFrontend([makeRun({ run_id: "r-legacy", llm_type: "" })])[0],
      agent: undefined,
      llm_type: undefined,
      games: undefined,
    };
    const aggHost = makeFakeContainer();
    renderAggregatedLeaderboardTable(aggHost, [legacyEntry], games);
    assert.ok(aggHost.innerHTML.includes("badge-agent-pgb"));
    assert.ok(aggHost.innerHTML.includes(">PGB<"));
  });
});
