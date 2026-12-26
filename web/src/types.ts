export type AgentType = "PGB" | "Claude" | "Codex";

export function agentLabel(
  llmType?: string | null,
  agent?: string | null,
): AgentType {
  const explicit = (agent ?? "").trim();
  if (explicit === "PGB" || explicit === "Claude" || explicit === "Codex") {
    return explicit;
  }
  const lower = (llmType ?? "").trim().toLowerCase();
  if (lower === "claude_code_cli") return "Claude";
  if (lower === "codex_cli") return "Codex";
  return "PGB";
}

export interface TierLimits {
  max_duration_sec: number;
  max_tool_calls: number;
  max_steps: number;
  max_batch_size: number;
  max_chances: number;
  max_empty_retries: number;
}

export interface GameMetadata {
  id: string;
  name: string;
  phase: number;
  category: string;
  version: string;
  rules_version: string;
  has_hidden_state: boolean;
  default_limits: Record<string, TierLimits>;
}

export interface RunRecord {
  run_id: string;
  batch_id: string;
  game_id: string;
  model: string;
  llm_type: string;
  agent?: string;
  thinking: string;
  suite_type: string;
  suite_id: string;
  suite_version: string;
  rules_version: string;
  game_file_hash: string;
  suite_manifest_hash: string;
  is_complete: boolean;
  started_at: string;
  finished_at: string | null;
  status: string;
  passed_count: number;
  total_count: number;
  weighted_score: number;
  max_weighted_score: number;
  total_input_tokens: number;
  cache_read_tokens: number;
  cache_creation_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
  total_duration_ms: number;
  total_steps: number;
  truncated_levels: number;
  seed?: number;
  oae_score?: number;
  oae_std?: number | null;
  seeds_count?: number;
  reflection_calls?: number;
  stop_reason?: string;
}

export interface LeaderboardEntry {
  rank: number;
  model: string;
  thinking: string;
  agent?: string;
  llm_type?: string;
  games_completed: number;
  game_ids: string[];
  batch_ids?: string[];
  passed_count: number;
  total_count: number;
  pass_rate: number;
  weighted_score: number;
  max_weighted_score: number;
  oae_score?: number;
  oae_std?: number | null;
  seeds_count?: number;
  reflection_calls?: number;
  total_input_tokens: number;
  cache_read_tokens: number;
  cache_creation_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
  total_duration_ms: number;
  total_steps: number;
  truncated_levels: number;
  games?: Record<string, RunRecord>;
}

export interface OfficialCohortGroup {
  suite_version: string;
  suite_versions?: string[];
  rules_version: string;
  suite_manifest_hash?: string;
  game_file_hashes: Record<string, string>;
  per_game_runs: RunRecord[];
  /** Full board: only models whose complete runs cover every game of the cohort. */
  leaderboard: LeaderboardEntry[];
  /** Models missing at least one cohort game; never mixed into `leaderboard`. */
  partial_leaderboard?: LeaderboardEntry[];
  required_game_ids?: string[];
  opt_in_leaderboard?: LeaderboardEntry[];
  opt_in_game_ids?: string[];
}

export interface OfficialSection {
  suite_version: string | null;
  rules_version: string | null;
  suite_manifest_hash?: string;
  game_file_hashes: Record<string, string>;
  per_game_runs: RunRecord[];
  leaderboard: LeaderboardEntry[];
  partial_leaderboard?: LeaderboardEntry[];
  required_game_ids?: string[];
  opt_in_leaderboard?: LeaderboardEntry[];
  opt_in_game_ids?: string[];
  groups: OfficialCohortGroup[];
}

export interface CustomSuiteSection {
  suite_id: string;
  suite_version: string;
  runs: RunRecord[];
  leaderboard: LeaderboardEntry[];
}

export interface RankedModel {
  rank: number;
  model: string;
  thinking: string;
  weighted_score: number;
  max_weighted_score: number;
  passed_count: number;
  evaluated_count: number;
  completed_count: number;
  total_count: number;
  pass_rate: number;
  total_input_tokens: number;
  cache_read_tokens: number;
  cache_creation_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
  total_duration_ms: number;
  total_steps: number;
  truncated_levels: number;
  llm_type?: string;
  agent?: string;
}

export interface BatchModelConfig {
  model: string;
  thinking: string;
  llm_type: string;
}

export interface BatchSummary {
  batch_id: string;
  started_at: string;
  finished_at: string | null;
  status: "running" | "complete" | "interrupted" | "failed" | string;
  suite_type: string;
  suite_id: string;
  games: string[];
  models: BatchModelConfig[];
  ranking: RankedModel[];
}

export interface AttemptIndexEntry {
  attempt_id: string;
  run_id: string;
  batch_id: string;
  game_id: string;
  level_id: string;
  puzzle_hash: string;
  tier: "easy" | "medium" | "hard" | string;
  model: string;
  llm_type?: string;
  agent?: string;
  thinking: string;
  suite_type: string;
  suite_id: string;
  suite_version: string;
  is_complete: boolean;
  passed: boolean;
  score: number;
  terminal: string;
  steps: number;
  tool_calls: number;
  chances_used: number;
  input_tokens: number;
  cache_read_tokens: number;
  cache_creation_tokens: number;
  output_tokens: number;
  duration_ms: number;
  truncated_turns: number;
  started_at: string;
  finished_at: string | null;
  extra_metrics: Record<string, unknown>;
  replay_url: string | null;
  level_index?: number;
  ref_steps?: number;
  oae_efficiency?: number;
  reflection_calls?: number;
  reset_count?: number;
  seed?: number;
}

export interface StaticIndexData {
  schema_version: number;
  benchmark_version?: 1 | 2;
  generated_at: string;
  active_suite_version?: string;
  active_rules_version?: string;
  games: GameMetadata[];
  official: OfficialSection;
  official_groups: OfficialCohortGroup[];
  custom: {
    suites: CustomSuiteSection[];
    runs: RunRecord[];
  };
  batches: BatchSummary[];
  runs: RunRecord[];
  attempts_index: AttemptIndexEntry[];
}

export interface Snapshot<
  TState extends Record<string, unknown> = Record<string, unknown>,
  TMeta extends Record<string, unknown> = Record<string, unknown>,
  THint extends Record<string, unknown> = Record<string, unknown>,
> {
  schema_version: number;
  game_id: string;
  state: TState;
  meta?: TMeta;
  anim_hint?: THint & { type?: string };
}

export interface ReplayToolCall {
  id: string;
  name: string;
  input: Record<string, unknown>;
  executed: boolean;
  valid?: boolean;
  steps_delta?: number;
  chance_reset?: boolean;
  terminal?: string | null;
  result: string;
}

export interface ReplayTurn {
  turn_idx: number;
  t_start_ms: number;
  t_llm_end_ms: number;
  t_end_ms: number;
  action_label: string;
  tool_calls: ReplayToolCall[];
  result_summary: string;
  assistant_text_excerpt: string;
  reasoning_excerpt: string;
  input_tokens: number;
  cache_read_tokens: number;
  cache_creation_tokens: number;
  output_tokens: number;
  truncated_before_turn: number;
  frames: Snapshot[];
}

export interface ReflectionReplayEntry {
  call_idx: number;
  meta: string;
  added_rules: string[];
  deleted_rules: number[];
  rules_after: Array<{ id: number; text: string; carried?: boolean }>;
  plan_actions: Array<{ action: string; args: Record<string, unknown> }>;
  notices: string[];
  steps_executed: number;
  duration_ms: number;
  input_tokens: number;
  output_tokens: number;
}

export interface CompactReplay {
  schema_version: number;
  benchmark_version?: 1 | 2;
  attempt_id: string;
  run_id: string;
  game_id: string;
  level_id: string;
  level_index?: number;
  tier: string;
  puzzle_hash: string;
  model: string;
  thinking: string;
  passed: boolean;
  score: number;
  terminal: string;
  steps: number;
  ref_steps?: number;
  oae_efficiency?: number;
  reflection_calls?: number;
  reset_count?: number;
  tool_calls: number;
  chances_used: number;
  input_tokens: number;
  cache_read_tokens: number;
  cache_creation_tokens: number;
  output_tokens: number;
  duration_ms: number;
  truncated_turns: number;
  started_at: string;
  finished_at: string | null;
  initial_snapshot: Snapshot;
  final_snapshot: Snapshot;
  secret_truth: Record<string, unknown> | null;
  extra_metrics: Record<string, unknown>;
  turns: ReplayTurn[];
  reflections?: ReflectionReplayEntry[];
}

// --- Live WebSocket /ws Protocol ---

export interface LiveBatchState {
  batch_id: string;
  suite_type: string;
  suite_id: string;
  suite_version: string;
  games: string[];
  models: BatchModelConfig[];
  display_concurrency: number;
  resumed: boolean;
  total_levels: number;
  status: "running" | "complete" | "interrupted" | "failed" | string;
  interrupted: boolean;
  common_level_keys: [string, string][] | null;
  error: string | null;
}

export interface LiveCurrentLevel {
  run_id: string;
  attempt_id: string;
  game_id: string;
  level_id: string;
  tier: string;
  puzzle_hash: string;
  level_index: number;
  levels_total: number;
  max_steps: number;
  max_tool_calls: number;
  max_chances: number;
  max_duration_sec: number;
  turn_idx: number;
  steps_in_chance: number;
  total_steps: number;
  tool_calls_used: number;
  chances_used: number;
  remaining_calls: number;
  remaining_steps: number;
  truncated_turns: number;
  input_tokens: number;
  output_tokens: number;
  turn_input_tokens: number;
  turn_output_tokens: number;
  query_preview: string;
  stream_text: string;
  last_action: string;
  last_feedback: string;
  actions: string[];
  ascii: string;
  snapshot: Snapshot | null;
  recent_frames: Snapshot[];
}

export interface LiveLastFinishedLevel {
  game_id: string;
  level_id: string;
  tier: string;
  puzzle_hash: string;
  passed: boolean;
  score: number;
  terminal: string;
  steps: number;
  duration_ms: number;
  input_tokens: number;
  output_tokens: number;
}

export interface LiveSlotState {
  slot: number;
  model: string;
  thinking: string;
  llm_type: string;
  agent?: string;
  status: string;
  games: string[];
  total_levels: number;
  completed_levels: number;
  passed_levels: number;
  weighted_score: number;
  max_weighted_score: number;
  model_input_tokens: number;
  model_cache_read_tokens: number;
  model_cache_creation_tokens: number;
  model_output_tokens: number;
  model_duration_ms: number;
  model_steps: number;
  current_level: LiveCurrentLevel | null;
  last_finished_level: LiveLastFinishedLevel | null;
}

export interface StateSyncPayload {
  schema_version: number;
  batch: LiveBatchState | null;
  slots: Record<string, LiveSlotState>;
  ranking: RankedModel[];
}

export interface WsEnvelope {
  type: string;
  seq: number;
  ts_ms: number;
  payload: Record<string, unknown>;
}
