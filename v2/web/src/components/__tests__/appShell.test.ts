import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { buildAppShellHtml, resolveInitialHash } from "../../appShell.ts";
import { StaticDataMissingError } from "../../api/staticClient.ts";
import type { StaticIndexData } from "../../types.ts";

function makeEmptyIndex(): StaticIndexData {
  return {
    schema_version: 1,
    benchmark_version: 2,
    generated_at: "2026-12-30T00:00:00Z",
    active_suite_version: "v2.0",
    active_rules_version: "v2-oae-1.0",
    games: [],
    official: {
      suite_version: "v2.0",
      rules_version: "v2-oae-1.0",
      game_file_hashes: {},
      per_game_runs: [],
      leaderboard: [],
      groups: [],
    },
    official_groups: [],
    custom: { suites: [], runs: [] },
    batches: [],
    runs: [],
    attempts_index: [],
  };
}

describe("appShell topbar and initial route resolution", () => {
  it("renders PureGameBenchmark V2 brand and prominent V1/V2 switch linking to ../v1/#/ without carrying run IDs", () => {
    const html = buildAppShellHtml();
    assert.match(html, /<header class="topbar">[\s\S]*<span>PureGameBenchmark<\/span>[\s\S]*<span class="brand-version brand-version-v2">V2<\/span>/);
    assert.match(html, /<div class="version-switch"[\s\S]*href="\.\.\/v1\/#\/">V1<\/a>[\s\S]*version-pill-v2 active[\s\S]*>V2<\/a>[\s\S]*<\/div>/);
    assert.ok(!html.includes("#/runs/"));
    assert.ok(!html.includes("--ver"));
  });

  it("stays on leaderboard when index.json returns empty v2 StaticIndexData", async () => {
    const hash = await resolveInitialHash("", async () => makeEmptyIndex());
    assert.equal(hash, "");
  });

  it("redirects to #/live only when StaticDataMissingError is thrown on bare visit", async () => {
    const hash = await resolveInitialHash("", async () => {
      throw new StaticDataMissingError();
    });
    assert.equal(hash, "#/live");
  });

  it("does not redirect to #/live on non-404 errors or when a hash is already present", async () => {
    const serverErrHash = await resolveInitialHash("", async () => {
      throw new Error("HTTP 500");
    });
    assert.equal(serverErrHash, "");

    let called = false;
    const existingHash = await resolveInitialHash("#/runs/r-1", async () => {
      called = true;
      throw new StaticDataMissingError();
    });
    assert.equal(existingHash, "#/runs/r-1");
    assert.equal(called, false);
  });
});
