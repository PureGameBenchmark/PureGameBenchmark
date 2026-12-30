import { StaticDataMissingError } from "./api/staticClient.ts";
import type { StaticIndexData } from "./types.ts";

export function buildAppShellHtml(): string {
  return `
  <div class="app-shell">
    <header class="topbar">
      <a class="brand" href="#/">
        <span class="brand-mark">PG</span>
        <span>PureGameBenchmark</span>
      </a>
      <nav class="nav-links" aria-label="Primary Navigation">
        <a class="nav-link" data-route="leaderboard" href="#/">Leaderboard</a>
        <a class="nav-link" data-route="replay" href="#/replay">3-Way Replay</a>
        <a class="nav-link" data-route="version-v1" href="../v1/#/">v1</a>
        <a class="nav-link" href="https://github.com/PureGameBenchmark/PureGameBenchmark" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
      </nav>
    </header>
    <main class="main-content" id="route-host"></main>
    <footer class="site-footer">
      <span>WitnessBench · PureGameBenchmark v2 OAE Evaluation</span>
      <a href="https://github.com/PureGameBenchmark/PureGameBenchmark" target="_blank" rel="noopener noreferrer">github.com/PureGameBenchmark/PureGameBenchmark</a>
    </footer>
  </div>
`;
}

export async function resolveInitialHash(
  currentHash: string,
  loadIndex: () => Promise<StaticIndexData>,
): Promise<string> {
  if (currentHash) {
    return currentHash;
  }
  try {
    await loadIndex();
    return "";
  } catch (err) {
    if (err instanceof StaticDataMissingError) {
      return "#/live";
    }
    return "";
  }
}
