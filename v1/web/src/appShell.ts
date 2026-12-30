/** Toggle to show or hide the V2 version switcher on the V1 site. */
export const SHOW_V2_SWITCH = false;

export function resolveV2Href(dataBase?: string): string {
  const raw =
    dataBase ??
    (typeof window !== "undefined"
      ? (window as { __PGB_DATA_BASE__?: string }).__PGB_DATA_BASE__
      : undefined);
  const base = (raw ?? ".").replace(/\/+$/, "");
  return base === "./v1" ? "./v2/#/" : "../v2/#/";
}

export function buildAppShellHtml(
  showV2Switch = SHOW_V2_SWITCH,
  dataBase?: string,
): string {
  const v2Href = resolveV2Href(dataBase);
  const versionSwitchHtml = showV2Switch
    ? `
        <div class="version-switch" role="group" aria-label="Benchmark Version">
          <a class="version-pill version-pill-v1 active" href="#/" aria-current="page">V1</a>
          <a class="version-pill version-pill-v2" href="${v2Href}">V2</a>
        </div>`
    : "";

  return `
  <div class="app-shell">
    <header class="topbar">
      <a class="brand" href="#/">
        <span class="brand-mark">PG</span>
        <span>PureGameBenchmark</span>
        <span class="brand-version brand-version-v1">V1</span>
      </a>
      <nav class="nav-links" aria-label="Primary Navigation">${versionSwitchHtml}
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
}
