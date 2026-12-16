import type {
  LiveBatchState,
  LiveSlotState,
  RankedModel,
  Snapshot,
  StateSyncPayload,
  WsEnvelope,
} from "../types.ts";

export type WsConnectionStatus = "connecting" | "connected" | "disconnected";

export interface LiveSocketCallbacks {
  onStatusChange?: (status: WsConnectionStatus, detail?: string) => void;
  onStateChange?: (state: StateSyncPayload, eventType: string) => void;
  onFramesQueued?: (slotId: number, frames: Snapshot[], reset?: boolean) => void;
}

function makeEmptySlot(slotId: number): LiveSlotState {
  return {
    slot: slotId,
    model: "",
    thinking: "none",
    llm_type: "",
    status: "idle",
    games: [],
    total_levels: 0,
    completed_levels: 0,
    passed_levels: 0,
    weighted_score: 0,
    max_weighted_score: 0,
    model_input_tokens: 0,
    model_cache_read_tokens: 0,
    model_cache_creation_tokens: 0,
    model_output_tokens: 0,
    model_duration_ms: 0,
    model_steps: 0,
    current_level: null,
    last_finished_level: null,
  };
}

/**
 * WebSocket client connecting to `/ws`, matching Python `LiveStateTracker`
 * reducer semantics for `state_sync` and incremental `EventBus` frames.
 */
export class LiveSocketClient {
  private ws: WebSocket | null = null;
  private callbacks: LiveSocketCallbacks;
  private state: StateSyncPayload = {
    schema_version: 1,
    batch: null,
    slots: {},
    ranking: [],
  };
  private lastSeq = 0;
  private status: WsConnectionStatus = "disconnected";
  private closedByUser = false;
  private reconnectTimer: number | null = null;
  private reconnectAttempt = 0;

  constructor(callbacks: LiveSocketCallbacks = {}) {
    this.callbacks = callbacks;
  }

  getState(): StateSyncPayload {
    return this.state;
  }

  getStatus(): WsConnectionStatus {
    return this.status;
  }

  connect(): void {
    this.closedByUser = false;
    this.clearReconnectTimer();
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/ws`;
    this.setStatus("connecting");

    try {
      const ws = new WebSocket(url);
      this.ws = ws;

      ws.addEventListener("open", () => {
        this.reconnectAttempt = 0;
        this.setStatus("connected");
      });

      ws.addEventListener("message", (ev) => {
        if (typeof ev.data !== "string") {
          return;
        }
        try {
          const envelope = JSON.parse(ev.data) as WsEnvelope;
          this.handleEnvelope(envelope);
        } catch {
          // Ignore malformed non-JSON frame
        }
      });

      ws.addEventListener("close", () => {
        this.ws = null;
        this.setStatus("disconnected");
        if (!this.closedByUser) {
          this.scheduleReconnect();
        }
      });

      ws.addEventListener("error", () => {
        this.setStatus("disconnected", "WebSocket connection failed");
      });
    } catch {
      this.setStatus("disconnected", "WebSocket unavailable");
      if (!this.closedByUser) {
        this.scheduleReconnect();
      }
    }
  }

  requestSync(): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "request_sync" }));
    } else {
      this.connect();
    }
  }

  disconnect(): void {
    this.closedByUser = true;
    this.clearReconnectTimer();
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.setStatus("disconnected");
  }

  private setStatus(status: WsConnectionStatus, detail?: string): void {
    this.status = status;
    this.callbacks.onStatusChange?.(status, detail);
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private scheduleReconnect(): void {
    this.clearReconnectTimer();
    const delayMs = Math.min(8000, 1000 * Math.pow(1.5, this.reconnectAttempt));
    this.reconnectAttempt += 1;
    this.reconnectTimer = window.setTimeout(() => {
      if (!this.closedByUser) {
        this.connect();
      }
    }, delayMs);
  }

  /**
   * Process one incoming WebSocket envelope and update live state.
   */
  ingestEnvelope(env: WsEnvelope): void {
    this.handleEnvelope(env);
  }

  private handleEnvelope(env: WsEnvelope): void {
    if (env.type === "state_sync") {
      if (env.seq < this.lastSeq) {
        return;
      }
      const sync = env.payload as unknown as StateSyncPayload;
      this.lastSeq = env.seq;
      this.state = {
        schema_version: sync.schema_version ?? 1,
        batch: sync.batch ?? null,
        slots: sync.slots ?? {},
        ranking: Array.isArray(sync.ranking) ? sync.ranking : [],
      };
      this.callbacks.onStateChange?.(this.state, "state_sync");
      return;
    }

    if (typeof env.seq === "number" && env.seq <= this.lastSeq && this.lastSeq > 0) {
      return;
    }
    if (typeof env.seq === "number") {
      this.lastSeq = env.seq;
    }

    this.applyEvent(env.type, env.payload ?? {});
    this.callbacks.onStateChange?.(this.state, env.type);
  }

  private getOrCreateSlot(slotId: number): LiveSlotState {
    const key = String(slotId);
    if (!this.state.slots[key]) {
      this.state.slots[key] = makeEmptySlot(slotId);
    }
    return this.state.slots[key];
  }

  private applyEvent(eventType: string, payload: Record<string, unknown>): void {
    if (eventType === "batch_started") {
      this.state.batch = {
        batch_id: String(payload.batch_id ?? ""),
        suite_type: String(payload.suite_type ?? "official"),
        suite_id: String(payload.suite_id ?? ""),
        suite_version: String(payload.suite_version ?? ""),
        games: (payload.games as string[]) ?? [],
        models: (payload.models as LiveBatchState["models"]) ?? [],
        display_concurrency: Number(payload.display_concurrency ?? 1),
        resumed: Boolean(payload.resumed),
        total_levels: Number(payload.total_levels ?? 0),
        status: "running",
        interrupted: false,
        common_level_keys: null,
        error: null,
      };
      this.state.ranking = [];
      return;
    }

    if (eventType === "batch_finished") {
      if (!this.state.batch) {
        this.state.batch = {
          batch_id: String(payload.batch_id ?? ""),
          suite_type: "official",
          suite_id: "",
          suite_version: "",
          games: [],
          models: [],
          display_concurrency: 1,
          resumed: false,
          total_levels: 0,
          status: "complete",
          interrupted: false,
          common_level_keys: null,
          error: null,
        };
      }
      this.state.batch.status = String(payload.status ?? "complete");
      this.state.batch.interrupted = Boolean(payload.interrupted);
      this.state.batch.common_level_keys =
        (payload.common_level_keys as [string, string][] | null) ?? null;
      this.state.batch.error =
        payload.error !== undefined && payload.error !== null ? String(payload.error) : null;
      this.state.ranking = Array.isArray(payload.ranking)
        ? (payload.ranking as RankedModel[])
        : [];
      return;
    }

    if (payload.slot === undefined || payload.slot === null) {
      return;
    }
    const slotId = Number(payload.slot);
    const slot = this.getOrCreateSlot(slotId);

    if (eventType === "slot_assigned") {
      const fresh = makeEmptySlot(slotId);
      fresh.model = String(payload.model ?? "");
      fresh.thinking = String(payload.thinking ?? "none");
      fresh.llm_type = String(payload.llm_type ?? "");
      fresh.status = "running";
      this.state.slots[String(slotId)] = fresh;
      return;
    }

    if (eventType === "model_started") {
      slot.model = String(payload.model ?? slot.model);
      slot.thinking = String(payload.thinking ?? slot.thinking);
      slot.llm_type = String(payload.llm_type ?? slot.llm_type);
      slot.games = Array.isArray(payload.games) ? (payload.games as string[]) : slot.games;
      slot.total_levels = Number(payload.total_levels ?? slot.total_levels);
      if (payload.passed_count !== undefined && payload.passed_count !== null) {
        slot.passed_levels = Number(payload.passed_count);
      }
      if (payload.completed_count !== undefined && payload.completed_count !== null) {
        slot.completed_levels = Number(payload.completed_count);
      }
      if (payload.weighted_score !== undefined && payload.weighted_score !== null) {
        slot.weighted_score = Number(payload.weighted_score);
      }
      if (payload.max_weighted_score !== undefined && payload.max_weighted_score !== null) {
        slot.max_weighted_score = Number(payload.max_weighted_score);
      }
      if (payload.total_input_tokens !== undefined && payload.total_input_tokens !== null) {
        slot.model_input_tokens = Number(payload.total_input_tokens);
      }
      if (payload.cache_read_tokens !== undefined && payload.cache_read_tokens !== null) {
        slot.model_cache_read_tokens = Number(payload.cache_read_tokens);
      }
      if (payload.cache_creation_tokens !== undefined && payload.cache_creation_tokens !== null) {
        slot.model_cache_creation_tokens = Number(payload.cache_creation_tokens);
      }
      if (payload.total_output_tokens !== undefined && payload.total_output_tokens !== null) {
        slot.model_output_tokens = Number(payload.total_output_tokens);
      }
      if (payload.total_duration_ms !== undefined && payload.total_duration_ms !== null) {
        slot.model_duration_ms = Number(payload.total_duration_ms);
      }
      if (payload.total_steps !== undefined && payload.total_steps !== null) {
        slot.model_steps = Number(payload.total_steps);
      }
      slot.status = "running";
      return;
    }

    if (eventType === "level_started") {
      const maxSteps = Number(payload.max_steps ?? 0);
      const maxCalls = Number(payload.max_tool_calls ?? 0);
      const snap = (payload.snapshot as Snapshot | undefined) ?? null;
      slot.model = String(payload.model ?? slot.model);
      slot.thinking = String(payload.thinking ?? slot.thinking);
      slot.current_level = {
        run_id: String(payload.run_id ?? ""),
        attempt_id: String(payload.attempt_id ?? ""),
        game_id: String(payload.game_id ?? ""),
        level_id: String(payload.level_id ?? ""),
        tier: String(payload.tier ?? ""),
        puzzle_hash: String(payload.puzzle_hash ?? ""),
        level_index: Number(payload.level_index ?? 0),
        levels_total: Number(payload.levels_total ?? 0),
        max_steps: maxSteps,
        max_tool_calls: maxCalls,
        max_chances: Number(payload.max_chances ?? 1),
        max_duration_sec: Number(payload.max_duration_sec ?? 0),
        turn_idx: 0,
        steps_in_chance: 0,
        total_steps: 0,
        tool_calls_used: 0,
        chances_used: 1,
        remaining_calls: maxCalls,
        remaining_steps: maxSteps,
        truncated_turns: 0,
        input_tokens: 0,
        output_tokens: 0,
        turn_input_tokens: 0,
        turn_output_tokens: 0,
        query_preview: "",
        stream_text: "",
        last_action: "",
        last_feedback: "",
        actions: [],
        ascii: String(payload.ascii ?? ""),
        snapshot: snap,
        recent_frames: snap ? [snap] : [],
      };
      this.callbacks.onFramesQueued?.(slotId, snap ? [snap] : [], true);
      return;
    }

    const lvl = slot.current_level;
    if (eventType === "turn_started" && lvl) {
      lvl.turn_idx = Number(payload.turn_idx ?? lvl.turn_idx);
      lvl.chances_used = Number(payload.chances_used ?? lvl.chances_used);
      lvl.steps_in_chance = Number(payload.steps_in_chance ?? lvl.steps_in_chance);
      lvl.total_steps = Number(payload.total_steps ?? lvl.total_steps);
      lvl.tool_calls_used = Number(payload.tool_calls_used ?? lvl.tool_calls_used);
      lvl.remaining_calls = Number(payload.remaining_calls ?? lvl.remaining_calls);
      lvl.remaining_steps = Number(payload.remaining_steps ?? lvl.remaining_steps);
      lvl.query_preview = String(payload.query_preview ?? "");
      lvl.stream_text = "";
      return;
    }

    if (eventType === "token_delta" && lvl) {
      const delta = String(payload.delta ?? "");
      if (delta) {
        lvl.stream_text = (lvl.stream_text + delta).slice(-4000);
      }
      return;
    }

    if (eventType === "token_counts" && lvl) {
      lvl.input_tokens = Number(payload.input_tokens ?? lvl.input_tokens);
      lvl.output_tokens = Number(payload.output_tokens ?? lvl.output_tokens);
      lvl.turn_input_tokens = Number(payload.turn_input_tokens ?? lvl.turn_input_tokens);
      lvl.turn_output_tokens = Number(payload.turn_output_tokens ?? lvl.turn_output_tokens);
      return;
    }

    if (eventType === "turn_truncated" && lvl) {
      lvl.truncated_turns = Number(payload.total_truncated_turns ?? lvl.truncated_turns);
      return;
    }

    if (eventType === "frame_emitted" && lvl) {
      lvl.steps_in_chance = Number(payload.steps_in_chance ?? lvl.steps_in_chance);
      lvl.total_steps = Number(payload.total_steps ?? lvl.total_steps);
      lvl.tool_calls_used = Number(payload.tool_calls_used ?? lvl.tool_calls_used);
      lvl.chances_used = Number(payload.chances_used ?? lvl.chances_used);
      const label = String(payload.action_label ?? payload.tool_name ?? "");
      if (label) {
        const tag = payload.valid === false ? "invalid" : "ok";
        lvl.last_action = label;
        lvl.actions = [...lvl.actions, `${label} [${tag}]`].slice(-5);
      }
      if (payload.feedback_preview !== undefined) {
        lvl.last_feedback = String(payload.feedback_preview ?? "");
      }
      if (payload.ascii !== undefined) {
        lvl.ascii = String(payload.ascii ?? "");
      }
      if (payload.snapshot && typeof payload.snapshot === "object") {
        lvl.snapshot = payload.snapshot as Snapshot;
      }
      const frames = Array.isArray(payload.frames)
        ? (payload.frames as Snapshot[])
        : lvl.snapshot
          ? [lvl.snapshot]
          : [];
      if (frames.length > 0) {
        lvl.recent_frames = [...lvl.recent_frames, ...frames].slice(-32);
        this.callbacks.onFramesQueued?.(slotId, frames);
      }
      return;
    }

    if (eventType === "turn_completed" && lvl) {
      if (payload.action_label) {
        lvl.last_action = String(payload.action_label);
      }
      if (payload.result_summary !== undefined) {
        lvl.last_feedback = String(payload.result_summary ?? "");
      }
      lvl.input_tokens = Number(payload.total_input_tokens ?? lvl.input_tokens);
      lvl.output_tokens = Number(payload.total_output_tokens ?? lvl.output_tokens);
      lvl.total_steps = Number(payload.steps ?? lvl.total_steps);
      lvl.tool_calls_used = Number(payload.tool_calls ?? lvl.tool_calls_used);
      lvl.chances_used = Number(payload.chances_used ?? lvl.chances_used);
      return;
    }

    if (eventType === "level_finished") {
      const passed = Boolean(payload.passed);
      slot.completed_levels += 1;
      if (passed) slot.passed_levels += 1;
      slot.weighted_score += Number(payload.score ?? 0);
      const inTok = Number(payload.input_tokens ?? 0);
      const crTok = Number(payload.cache_read_tokens ?? 0);
      const ccTok = Number(payload.cache_creation_tokens ?? 0);
      const outTok = Number(payload.output_tokens ?? 0);
      const durMs = Number(payload.duration_ms ?? 0);
      const steps = Number(payload.steps ?? 0);

      slot.model_input_tokens += inTok;
      slot.model_cache_read_tokens += crTok;
      slot.model_cache_creation_tokens += ccTok;
      slot.model_output_tokens += outTok;
      slot.model_duration_ms += durMs;
      slot.model_steps += steps;

      if (lvl) {
        lvl.input_tokens = 0;
        lvl.output_tokens = 0;
        lvl.turn_input_tokens = 0;
        lvl.turn_output_tokens = 0;
        lvl.truncated_turns = Number(payload.truncated_turns ?? lvl.truncated_turns);
        if (payload.snapshot && typeof payload.snapshot === "object") {
          lvl.snapshot = payload.snapshot as Snapshot;
        }
        this.callbacks.onFramesQueued?.(slotId, lvl.snapshot ? [lvl.snapshot] : [], true);
      }
      slot.last_finished_level = {
        game_id: String(payload.game_id ?? lvl?.game_id ?? ""),
        level_id: String(payload.level_id ?? lvl?.level_id ?? ""),
        tier: String(payload.tier ?? lvl?.tier ?? ""),
        puzzle_hash: String(payload.puzzle_hash ?? lvl?.puzzle_hash ?? ""),
        passed,
        score: Number(payload.score ?? 0),
        terminal: String(payload.terminal ?? ""),
        steps,
        duration_ms: durMs,
        input_tokens: inTok,
        output_tokens: outTok,
      };
      return;
    }

    if (eventType === "model_finished") {
      slot.status = String(payload.status ?? "complete");
      if (payload.passed_count !== undefined) slot.passed_levels = Number(payload.passed_count);
      if (payload.completed_count !== undefined) slot.completed_levels = Number(payload.completed_count);
      if (payload.weighted_score !== undefined) slot.weighted_score = Number(payload.weighted_score);
      if (payload.max_weighted_score !== undefined) slot.max_weighted_score = Number(payload.max_weighted_score);
      if (payload.total_input_tokens !== undefined) slot.model_input_tokens = Number(payload.total_input_tokens);
      if (payload.cache_read_tokens !== undefined && payload.cache_read_tokens !== null) {
        slot.model_cache_read_tokens = Number(payload.cache_read_tokens);
      }
      if (payload.cache_creation_tokens !== undefined && payload.cache_creation_tokens !== null) {
        slot.model_cache_creation_tokens = Number(payload.cache_creation_tokens);
      }
      if (payload.total_output_tokens !== undefined) slot.model_output_tokens = Number(payload.total_output_tokens);
      if (payload.total_duration_ms !== undefined) slot.model_duration_ms = Number(payload.total_duration_ms);
      if (payload.total_steps !== undefined) slot.model_steps = Number(payload.total_steps);
      if (slot.current_level) {
        slot.current_level.input_tokens = 0;
        slot.current_level.output_tokens = 0;
      }
    }
  }
}
