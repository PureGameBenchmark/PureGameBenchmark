import { agentLabel, type AgentType, type GameMetadata, type LeaderboardEntry } from "../types.ts";
import { agentBadgeHtml, escHtml, formatDurationMs, formatPct, formatTokens } from "./rankingTable.ts";

function resolveEntryLlmType(entry: LeaderboardEntry): string | undefined {
  return entry.llm_type ?? Object.values(entry.games ?? {})[0]?.llm_type;
}

function resolveEntryAgent(entry: LeaderboardEntry): AgentType {
  return agentLabel(resolveEntryLlmType(entry), entry.agent);
}

const PALETTE = [
  "#38bdf8",
  "#34d399",
  "#f59e0b",
  "#a78bfa",
  "#f472b6",
  "#fb7185",
  "#22d3ee",
  "#facc15",
];

interface ScatterPoint {
  entry: LeaderboardEntry;
  x: number;
  y: number;
  color: string;
  isPareto: boolean;
}

function computeParetoFrontier(points: ScatterPoint[]): ScatterPoint[] {
  // Maximize Y (weighted_score), minimize X (tokens or duration)
  const sorted = [...points].sort((a, b) => a.x - b.x || b.y - a.y);
  const frontier: ScatterPoint[] = [];
  let bestY = -Infinity;
  for (const pt of sorted) {
    if (pt.y > bestY + 1e-9) {
      pt.isPareto = true;
      frontier.push(pt);
      bestY = pt.y;
    } else if (Math.abs(pt.y - bestY) <= 1e-9 && frontier.length > 0 && Math.abs(pt.x - frontier[frontier.length - 1].x) <= 1e-9) {
      pt.isPareto = true;
    }
  }
  return frontier;
}

function renderScatterSvg(
  title: string,
  xLabel: string,
  entries: readonly LeaderboardEntry[],
  xAccessor: (e: LeaderboardEntry) => number,
  xFormat: (v: number) => string,
): string {
  const width = 520;
  const height = 270;
  const padL = 56;
  const padR = 24;
  const padT = 24;
  const padB = 42;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const points: ScatterPoint[] = entries.map((entry, idx) => ({
    entry,
    x: Math.max(0, xAccessor(entry)),
    y: entry.weighted_score,
    color: PALETTE[idx % PALETTE.length],
    isPareto: false,
  }));

  const frontier = computeParetoFrontier(points);

  const rawMaxX = Math.max(1, ...points.map((p) => p.x));
  const rawMaxY = Math.max(1, ...points.map((p) => p.y), ...entries.map((e) => e.max_weighted_score));
  const xMin = 0;
  const xMax = rawMaxX * 1.1;
  const yMin = 0;
  const yMax = rawMaxY * 1.08;

  const sx = (val: number): number => padL + ((val - xMin) / Math.max(1e-6, xMax - xMin)) * plotW;
  const sy = (val: number): number => padT + plotH - ((val - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  const gridLines: string[] = [];
  for (let i = 0; i <= 4; i++) {
    const yVal = (yMax * i) / 4;
    const py = sy(yVal);
    gridLines.push(
      `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${width - padR}" y2="${py.toFixed(1)}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="3 3" />`,
      `<text x="${padL - 8}" y="${(py + 4).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="10">${yVal.toFixed(0)}</text>`,
    );
    const xVal = (xMax * i) / 4;
    const px = sx(xVal);
    gridLines.push(
      `<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${height - padB}" stroke="rgba(148,163,184,0.10)" stroke-dasharray="3 3" />`,
      `<text x="${px.toFixed(1)}" y="${height - padB + 16}" text-anchor="middle" fill="#94a3b8" font-size="10">${escHtml(xFormat(xVal))}</text>`,
    );
  }

  let paretoPath = "";
  if (frontier.length >= 2) {
    const coords = frontier.map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    paretoPath = `<polyline points="${coords}" fill="none" stroke="#34d399" stroke-width="2" stroke-dasharray="5 3" opacity="0.85" />`;
  }

  const dots = points
    .map((p) => {
      const cx = sx(p.x);
      const cy = sy(p.y);
      const agent = resolveEntryAgent(p.entry);
      const label = `${p.entry.model} [${agent}] (${p.entry.thinking})`;
      const tip = `${label} · Score ${p.y.toFixed(2)} · ${xFormat(p.x)} · Pass ${formatPct(p.entry.pass_rate)}${p.isPareto ? " · Pareto Frontier" : ""}`;
      const shortLabel = `${p.entry.model.slice(0, 14)} [${agent}]`;
      const ring = p.isPareto
        ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="9" fill="none" stroke="#34d399" stroke-width="1.6" opacity="0.85" />`
        : "";
      return `
        <g class="chart-point" data-tip="${escHtml(tip)}">
          ${ring}
          <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${p.color}" stroke="#0b1220" stroke-width="1.6" />
          <text x="${(cx + 8).toFixed(1)}" y="${(cy - 6).toFixed(1)}" fill="#cbd5e1" font-size="10">${escHtml(shortLabel)}</text>
        </g>
      `;
    })
    .join("");

  return `
    <div class="chart-card">
      <div class="chart-card-head">
        <h3>${escHtml(title)}</h3>
        <span class="pareto-legend"><span class="pareto-swatch"></span>Pareto Frontier</span>
      </div>
      <svg viewBox="0 0 ${width} ${height}" class="efficiency-svg" role="img" aria-label="${escHtml(title)}">
        ${gridLines.join("")}
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${height - padB}" stroke="rgba(148,163,184,0.35)" />
        <line x1="${padL}" y1="${height - padB}" x2="${width - padR}" y2="${height - padB}" stroke="rgba(148,163,184,0.35)" />
        <text x="${width / 2}" y="${height - 6}" text-anchor="middle" fill="#64748b" font-size="11">${escHtml(xLabel)} (lower is better →)</text>
        <text x="14" y="${height / 2}" text-anchor="middle" fill="#64748b" font-size="11" transform="rotate(-90 14 ${height / 2})">Weighted Score</text>
        ${paretoPath}
        ${dots}
      </svg>
    </div>
  `;
}

export function renderEfficiencyCharts(
  container: HTMLElement,
  entries: readonly LeaderboardEntry[],
): void {
  if (entries.length === 0) {
    container.innerHTML = "";
    return;
  }

  const tokensChart = renderScatterSvg(
    "Score vs. Total Tokens",
    "Total Tokens (incl. cache)",
    entries,
    (e) => e.total_tokens,
    (v) => formatTokens(v),
  );

  const timeChart = renderScatterSvg(
    "Score vs. Total Duration",
    "Total Duration",
    entries,
    (e) => e.total_duration_ms,
    (v) => formatDurationMs(v),
  );

  container.innerHTML = `
    <div class="charts-grid">${tokensChart}${timeChart}</div>
    <div class="chart-tooltip hidden" id="chart-tooltip"></div>
  `;

  const tipEl = container.querySelector<HTMLElement>("#chart-tooltip");
  if (!tipEl) return;

  container.querySelectorAll<SVGGElement>(".chart-point").forEach((g) => {
    g.addEventListener("mouseenter", (ev) => {
      const text = g.dataset.tip ?? "";
      tipEl.textContent = text;
      tipEl.classList.remove("hidden");
      const me = ev as MouseEvent;
      tipEl.style.left = `${me.clientX + 12}px`;
      tipEl.style.top = `${me.clientY - 28}px`;
    });
    g.addEventListener("mousemove", (ev) => {
      const me = ev as MouseEvent;
      tipEl.style.left = `${me.clientX + 12}px`;
      tipEl.style.top = `${me.clientY - 28}px`;
    });
    g.addEventListener("mouseleave", () => {
      tipEl.classList.add("hidden");
    });
  });
}

function heatCellColor(rate: number): string {
  // 0.0 -> rose/slate, 0.5 -> amber, 1.0 -> emerald
  const r = Math.max(0, Math.min(1, rate));
  if (r >= 0.85) return "rgba(16, 185, 129, 0.38)";
  if (r >= 0.55) return "rgba(234, 179, 8, 0.30)";
  if (r > 0) return "rgba(249, 115, 22, 0.28)";
  return "rgba(239, 68, 68, 0.22)";
}

export function renderPassRateHeatmap(
  container: HTMLElement,
  entries: readonly LeaderboardEntry[],
  games: readonly GameMetadata[],
): void {
  if (entries.length === 0 || games.length === 0) {
    container.innerHTML = "";
    return;
  }

  const headers = games
    .map(
      (g) =>
        `<th title="${escHtml(g.name)} (${escHtml(g.category)}, phase ${g.phase})">${escHtml(g.id)}</th>`,
    )
    .join("");

  const rows = entries
    .map((entry) => {
      const fallbackLlmType = resolveEntryLlmType(entry);
      const agent = agentLabel(fallbackLlmType, entry.agent);
      const cells = games
        .map((g) => {
          const run = entry.games?.[g.id];
          if (!run) {
            return `<td class="hm-cell hm-empty">—</td>`;
          }
          const rate = run.total_count > 0 ? run.passed_count / run.total_count : 0;
          const bg = heatCellColor(rate);
          return `<td class="hm-cell" style="background:${bg}">
            <a class="hm-link" href="#/runs/${encodeURIComponent(run.run_id)}" title="${escHtml(entry.model)} [${escHtml(agent)}] (${escHtml(entry.thinking)}) · ${escHtml(g.name)}: ${run.passed_count}/${run.total_count}">
              <strong>${Math.round(rate * 100)}%</strong>
              <span>${run.passed_count}/${run.total_count}</span>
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
        <h3>Model × Game Pass-Rate Matrix</h3>
        <span class="muted">Click any evaluated cell to inspect puzzle-by-puzzle results &amp; launch 3D replay</span>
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
