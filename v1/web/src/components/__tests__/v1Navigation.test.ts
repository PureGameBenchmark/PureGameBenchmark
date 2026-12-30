import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webSrcDir = path.resolve(__dirname, "../..");

describe("v1 web navigation and WitnessBench stripping", () => {
  it("topbar links directly to ../v2/#/ without run hash", () => {
    const mainTs = fs.readFileSync(path.join(webSrcDir, "main.ts"), "utf-8");
    assert.match(mainTs, /<header class="topbar">[\s\S]*href="\.\.\/v2\/#\/"[\s\S]*<\/header>/);
    assert.doesNotMatch(mainTs, /href="\.\.\/v2\/#\/runs\//);
  });

  it("removes WitnessBench OAE, Reflection, and benchmarkVersion branches from v1 web", () => {
    const filesToCheck = [
      "types.ts",
      "components/rankingTable.ts",
      "pages/LeaderboardPage.ts",
      "pages/ParallelReplayPage.ts",
      "pages/RunDetailPage.ts",
      "styles.css",
    ];
    for (const rel of filesToCheck) {
      const content = fs.readFileSync(path.join(webSrcDir, rel), "utf-8");
      assert.doesNotMatch(
        content,
        /benchmark_version|benchmarkVersion|OAE|oae_score|oae_efficiency|ReflectionReplayEntry|reflection-panel-host|buildReflectionTimelineHtml|--ver 2|pgb (?:run|leaderboard build) --ver/,
        `${rel} must not contain WitnessBench or inner pgb --ver branches`,
      );
    }
    assert.equal(
      fs.existsSync(path.join(__dirname, "v2LeaderboardAndReflections.test.ts")),
      false,
      "v2LeaderboardAndReflections.test.ts must be deleted from v1/web",
    );
  });
});
