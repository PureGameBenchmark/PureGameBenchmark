import type { CompactReplay, StaticIndexData } from "../types.ts";

let cachedIndex: StaticIndexData | null = null;
let inflightIndex: Promise<StaticIndexData> | null = null;
const replayCache = new Map<string, CompactReplay>();

export class StaticDataMissingError extends Error {
  constructor(message = "Static leaderboard data (data/index.json) was not found.") {
    super(message);
    this.name = "StaticDataMissingError";
  }
}

function getDataBase(): string {
  const raw =
    typeof window !== "undefined"
      ? (window as { __PGB_DATA_BASE__?: string }).__PGB_DATA_BASE__
      : undefined;
  const base = (raw ?? ".").replace(/\/+$/, "");
  return base || ".";
}

export async function fetchStaticIndex(force = false): Promise<StaticIndexData> {
  if (cachedIndex && !force) {
    return cachedIndex;
  }
  if (inflightIndex && !force) {
    return inflightIndex;
  }

  inflightIndex = (async () => {
    const resp = await fetch(`${getDataBase()}/data/index.json`, { cache: "no-cache" });
    if (resp.status === 404) {
      throw new StaticDataMissingError();
    }
    if (!resp.ok) {
      throw new Error(`Failed to fetch data/index.json (${resp.status} ${resp.statusText})`);
    }
    const contentType = resp.headers.get("content-type") ?? "";
    if (!contentType.includes("json") && contentType.includes("text/html")) {
      throw new StaticDataMissingError();
    }
    const data = (await resp.json()) as StaticIndexData;
    cachedIndex = data;
    return data;
  })().finally(() => {
    inflightIndex = null;
  });

  return inflightIndex;
}

export async function fetchAttemptReplay(
  attemptId: string,
  replayUrl?: string | null,
): Promise<CompactReplay> {
  const existing = replayCache.get(attemptId);
  if (existing) {
    return existing;
  }
  const base = getDataBase();
  const url = replayUrl
    ? `${base}/${replayUrl.replace(/^\.?\//, "")}`
    : `${base}/data/replays/${encodeURIComponent(attemptId)}.json`;
  const resp = await fetch(url, { cache: "force-cache" });
  if (!resp.ok) {
    throw new Error(`Failed to load replay for ${attemptId} (${resp.status})`);
  }
  const data = (await resp.json()) as CompactReplay;
  replayCache.set(attemptId, data);
  return data;
}
