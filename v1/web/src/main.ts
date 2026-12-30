import "./styles.css";
import "./scenes/registry.ts";
import { fetchStaticIndex, StaticDataMissingError } from "./api/staticClient.ts";
import { mountLeaderboardPage, type PageHandle } from "./pages/LeaderboardPage.ts";
import { mountLiveArenaPage } from "./pages/LiveArenaPage.ts";
import { mountParallelReplayPage } from "./pages/ParallelReplayPage.ts";
import { mountRunDetailPage } from "./pages/RunDetailPage.ts";

const appRoot = document.querySelector<HTMLElement>("#app");
if (!appRoot) {
  throw new Error("Root #app element not found");
}

appRoot.innerHTML = `
  <div class="app-shell">
    <header class="topbar">
      <a class="brand" href="#/">
        <span class="brand-mark">PG</span>
        <span>PureGameBenchmark</span>
        <span class="brand-version brand-version-v1">V1</span>
      </a>
      <nav class="nav-links" aria-label="Primary Navigation">
        <div class="version-switch" role="group" aria-label="Benchmark Version">
          <a class="version-pill version-pill-v1 active" href="#/" aria-current="page">V1</a>
          <a class="version-pill version-pill-v2" href="../v2/#/">V2</a>
        </div>
        <a class="nav-link" data-route="leaderboard" href="#/">Leaderboard</a>
        <a class="nav-link" data-route="replay" href="#/replay">3-Way Replay</a>
        <a class="nav-link" href="https://github.com/PureGameBenchmark/PureGameBenchmark" target="_blank" rel="noopener noreferrer">GitHub ↗</a>
      </nav>
    </header>
    <main class="main-content" id="route-host"></main>
    <footer class="site-footer">
      <span>PureGameBenchmark V1 · Pure Reasoning &amp; Efficiency Evaluation</span>
      <a href="https://github.com/PureGameBenchmark/PureGameBenchmark" target="_blank" rel="noopener noreferrer">github.com/PureGameBenchmark/PureGameBenchmark</a>
    </footer>
  </div>
`;

const routeHost = appRoot.querySelector<HTMLElement>("#route-host")!;
const navLinks = Array.from(appRoot.querySelectorAll<HTMLAnchorElement>(".nav-link"));

let activePage: PageHandle | null = null;

function setActiveNav(routeName: string): void {
  for (const link of navLinks) {
    link.classList.toggle("active", link.dataset.route === routeName);
  }
}

function navigate(): void {
  activePage?.dispose();
  activePage = null;

  const rawHash = window.location.hash || "#/";
  const pathOnly = rawHash.slice(1).split("?")[0] || "/";

  if (pathOnly === "/live") {
    setActiveNav("live");
    activePage = mountLiveArenaPage(routeHost);
    return;
  }

  if (pathOnly === "/replay") {
    setActiveNav("replay");
    activePage = mountParallelReplayPage(routeHost);
    return;
  }

  if (pathOnly.startsWith("/runs/")) {
    const runId = decodeURIComponent(pathOnly.slice("/runs/".length));
    setActiveNav("leaderboard");
    activePage = mountRunDetailPage(routeHost, runId);
    return;
  }

  setActiveNav("leaderboard");
  activePage = mountLeaderboardPage(routeHost);
}

async function bootstrap(): Promise<void> {
  // Dual-mode auto-detect on initial bare visit without hash:
  // If data/index.json is missing (e.g. WebLiveServer during `pgb run --display web`),
  // route directly to #/live; otherwise render the static Leaderboard.
  if (!window.location.hash) {
    try {
      await fetchStaticIndex();
    } catch (err) {
      if (err instanceof StaticDataMissingError) {
        window.location.hash = "#/live";
      }
    }
  }
  window.addEventListener("hashchange", navigate);
  navigate();
}

void bootstrap();
