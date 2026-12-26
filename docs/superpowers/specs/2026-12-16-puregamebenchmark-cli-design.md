# PureGameBenchmarkCli Design Document

- **Date**: 2026-12-16
- **Status**: Approved
- **Scope**: Implement `PureGameBenchmarkCli` under `cli/` (supporting **Claude Code** and **Codex** official CLI evaluation modes), and add backward-compatible `Agent` (`PGB` / `Claude` / `Codex`) extensions to the `src/` and `web/` leaderboard read/display layers.

---

## 1. Background & Intent (Intent & Why)

The existing `PureGameBenchmark` uses a custom `LLMClient` to directly call OpenAI / Anthropic protocol endpoints for multi-turn tool-use evaluation. To objectively evaluate the native Agent Loops of official coding CLIs (Claude Code, Codex) on the same pure-logic puzzle benchmark—**without modifying official clients, without reverse proxies, without extracting OAuth tokens, and without bypassing official quotas**—and compare them side-by-side with existing `PGB` API evaluation results in the same database, leaderboard, and 3D replay website, we need an independent wrapper layer `PureGameBenchmarkCli` under `cli/`.

Core Design Principles:

1. **Zero Changes to Original Engine**: Existing `PureGameBenchmark` game engines, suites, verifiers, and core `runner.py` / `orchestrator.py` / `llm_client.py` remain completely untouched; all CLI evaluation wrapper logic is contained within `cli/`.
2. **Uniform Minimal Prompt & Strong Isolation**: Each level runs in an isolated subprocess, isolated session, isolated MCP process, and isolated empty working directory, disabling all unrelated built-in tools, Skills, Plugins, Hooks, memory, global configs, and custom instructions to prevent solver scripts or reading `suites/` answers from the repository.
3. **Same Database & Schema**: Reuses existing `data/benchmark.db`, v2.0 scoring system, `replays/<attempt_id>.json` (3D replay), and `logs/<attempt_id>.jsonl` (raw multi-turn audit logs).
4. **Conflict-Free Coexistence by Agent on Leaderboard**: Leaves `model` and `thinking` fields untouched, mapping an `Agent` dimension solely from `llm_type` (mapping the 3 original API protocols to `PGB`, and the 2 new ones to `Claude` and `Codex`), allowing different Agents for the same model to appear side-by-side on the leaderboard and in 3D comparison replays without overwriting each other.

---

## 2. Goals, Non-Goals, and Anti-Goals

### 2.1 Goals

- Implement `PureGameBenchmarkCli` under `cli/` with zero new third-party dependencies (entry point `cli/run_cli.py`, package `cli/puregamebench_cli/`), reusing the project's existing `.venv` (Python `>= 3.11`) and stdlib.
- Support **Claude Code** (`claude`) and **Codex** (`codex`) official CLI backends.
- Wrap all 19 existing games' `GameInstance` uniformly in a pure-Python Stdio MCP Server, one dedicated process per level, strictly enforcing `LevelLimits` (steps, tool calls, chances, max batch size) and writing authoritative frames and state snapshots to a sidecar file in real time.
- Use a unified minimal system prompt `benchmark.md`, passing game rules (`instance.system_prompt()`) and initial board (`instance.initial_message()`) once via the task prompt to the CLI's native Agent Loop.
- Reuse existing `EventBus`, `TUI`, `WebLiveServer`, `HeadlessDisplay`, `BenchmarkDB`, `write_replay_atomic`, `RawTrajectoryWriter`, `compute_level_score`, and `--resume` capabilities.
- Extract per-turn reasoning excerpts, text, tool calls, and exact token / cache-hit stats from Claude Code and Codex native session JSONL logs, reconciling them with MCP sidecar frames into standard `data/logs/<attempt_id>.jsonl` and `data/replays/<attempt_id>.json`.
- Extend `src/` and `web/` leaderboard read/aggregation/display layers backward-compatibly: add the `Agent` dimension (`PGB` / `Claude` / `Codex`), upgrading the leaderboard deduplication key from `(model, thinking, game_id)` to `(model, thinking, agent, game_id)`.

### 2.2 Non-Goals

- **No AGY Backend** (explicitly excluded: AGY lacks single-process `--mcp-config` isolation flags, and `>= 1.5.17` with custom `--agent` triggers 4x quota deduction).
- Do not modify existing `pgb run` behavior, `runner.py`, `orchestrator.py`, `llm_client.py`, `games/`, `suites/`, or `pyproject.toml`.
- **Do not run full benchmarks** during development and verification (only run offline unit/integration tests and minimal command-correctness checks with `claude` / `codex`; full evaluation is executed manually by the user afterward).

### 2.3 Anti-Goals

- **No Answer Leakage**: CLI working directory must never point to the repo root or any directory containing `suites/` / `puzzle.json`; never leak classic game names in any prompt, tool description, or feedback (preserve `game1..game19` neutral codes).
- **No Tool Cheating**: Failing to disable Claude Code / Codex built-in Shell, file read/write, code execution, or Web search tools allows the Agent to write solver scripts or read local files, invalidating the evaluation.
- **No Corrupting Existing Leaderboard Data**: Writing CLI scores must never overwrite existing `PGB` scores for the same model name, nor break existing `tests/` cases or legacy static export compatibility.
- **No Token Accounting Drift**: Never double-count `usage` across multiple Claude Code JSONL lines sharing the same `message.id`, and never add `cached_input_tokens` twice to Codex `input_tokens` (which already includes cached tokens).
- **No Policy-Violating Workarounds**: Never modify official CLI binaries, run local HTTP intercepting proxies, extract OAuth tokens, or bypass official quotas.

---

## 3. Constraints

- **Directory Boundaries**:
  - All new CLI wrapper, MCP Server, log parser, sidecar recorder, and scheduling code must reside inside `cli/`.
  - Changes outside `cli/` are strictly limited to the **leaderboard read/aggregation/display layers** (`src/puregamebench/storage/db.py`, `src/puregamebench/storage/exporter.py`, `src/puregamebench/cli.py`, `src/puregamebench/display/tui.py`, `web/src/` and built `web/dist/`, plus corresponding unit tests and `README.md` doc updates).
- **Dependency Boundaries**: Do not add any new dependencies to `pyproject.toml` (`.venv` does not have the `mcp` SDK installed; MCP Stdio protocol is implemented in pure Python stdlib JSON-RPC 2.0).
- **Verified Local CLI Versions**: `claude` `2.1.348`, `codex-cli` `0.178.0`.
- **Testing Boundaries**: Offline tests use mock / fake CLI executables to cover the full pipeline; online checks are limited to minimal command verification (such as a single minimal connectivity/single-step check) to confirm `claude` and `codex` flags and log extraction, strictly forbidding full-suite or full-game evaluations.

---

## 4. Approaches & Selection

### 4.1 Evaluation Wrapper Architecture

| Approach | Core Mechanism | Pros | Cons / Rejection Reason |
|---|---|---|---|
| **Architecture 1 (Selected)**: Per-level isolated Stdio MCP + sidecar state recording + reuse existing dashboard & storage | Spawn an isolated empty dir and CLI subprocess per level; CLI launches zero-dep Python `game_mcp_server.py` over stdio; MCP writes authoritative `frames`/`snapshot`/`terminal` to sidecar in real time and bridges to `EventBus`; at level end, reconcile with native CLI JSONL logs. | Zero new deps; true per-level process isolation; preserves true final board & 3D frames even after timeout kill; seamlessly reuses `TUI`/`Web`/`--resume`. | Requires maintaining alignment logic between sidecar event stream and native CLI logs (~8–10 cohesive modules, all inside `cli/`). |
| **Architecture 2 (Rejected)**: Minimal headless wrapper + offline replay from CLI logs at level end | No `EventBus`/TUI/Web integration, no MCP frame recording; at level end, parse tool calls from CLI logs and replay in parent process. | Minimal code. | No live progress during 180-level runs; state drifts from real time if killed on timeout or if logs are truncated. |
| **Architecture 3 (Rejected)**: Parent-resident Streamable HTTP MCP daemon | Parent listens on local HTTP port and routes in-memory `GameInstance` by `attempt_id`. | Avoids cross-process sidecar sync. | Violates per-level isolated game process goal; adds local port lifecycle management and uncertain Streamable HTTP timeout/reconnect behavior across CLIs. |

### 4.2 Database & Leaderboard Coexistence Strategy

| Approach | Mechanism | Decision |
|---|---|---|
| **Option A (Selected)**: Keep `model` & `thinking` as-is, map `Agent` solely from `llm_type`, and extend leaderboard read/display layers | Write `llm_type="claude_code_cli"` (`Agent="Claude"`) / `"codex_cli"` (`Agent="Codex"`), map the 3 original API protocols (`openai_completion` / `anthropic_message` / `openai_response` and legacy values) to `PGB`; upgrade leaderboard dedup key to `(model, thinking, agent, game_id)`, and add `Agent` column & filter in TUI and Web. | **Adopted**: Fair multi-agent comparison for the same model, zero overwrite risk, reuses `config.yaml` pricing table automatically, and 100% preserves legacy `PGB` behavior. |
| **Option B (Rejected)**: Leave `src/` & `web/` untouched and build a separate leaderboard viewer in `cli/` | Writes same `model`/`thinking` to DB while `pgb leaderboard` still deduplicates by `(model, thinking, game_id)`. | **Rejected**: Causes `pgb leaderboard show/build` to silently overwrite scores of the same model and fragments the UX. |

---

## 5. Detailed Architecture Design

### 5.1 Directory Structure (`cli/`)

```text
cli/
├── run_cli.py                         # Top-level executable entry point (auto-injects src/ and cli/ into sys.path)
├── puregamebench_cli/
│   ├── __init__.py
│   ├── cli.py                         # argparse subcommands: run / doctor
│   ├── models.py                      # CliTarget, backend constants (LLM_TYPE_* / AGENT_*), effort validation
│   ├── mcp_server.py                  # Pure Python stdlib Stdio MCP Server (runnable via python -m)
│   ├── sidecar.py                     # Sidecar event JSONL writer (MCP side) & live tail bridge (parent side)
│   ├── prompt.py                      # Minimal benchmark.md system prompt & task prompt assembly
│   ├── reconciler.py                  # Align & merge CLI logs with MCP sidecar -> replay JSON + raw log JSONL
│   ├── runner.py                      # Single-level lifecycle supervisor (sandbox, timeout, grace kill, scoring, DB write)
│   ├── orchestrator.py                # Single-instance serial scheduler (mirrors Orchestrator lifecycle & --resume, no concurrency)
│   └── backends/
│       ├── __init__.py
│       ├── base.py                    # CliBackend protocol, ParsedCliTurn, ParsedCliSession dataclasses
│       ├── claude_code.py             # Claude Code command builder + stream-json / session JSONL parser
│       └── codex.py                   # Codex command builder + exec --json / rollout JSONL parser
└── tests/
    ├── test_mcp_server.py             # Protocol handshake, 19-game tool wrapping, budget & terminal lock
    ├── test_backends_parsers.py       # Claude Code & Codex log parsing, deduplication, token accounting tests
    ├── test_reconciler.py             # Sidecar/CLI log alignment, fallback, Replay/Log format contract tests
    ├── test_runner_and_orchestrator.py# Fake CLI end-to-end isolated run, timeout/interrupt, DB write & --resume tests
    └── test_leaderboard_agent.py      # PGB / Claude / Codex same-model coexistence, dedup, and export tests
```

### 5.2 Data Flow & Process Isolation Topology

```mermaid
flowchart LR
    U["User Command<br/>python cli/run_cli.py run"] --> O["CliOrchestrator<br/>(Reuses EventBus / TUI / Web / BenchmarkDB)"]
    O --> R["run_cli_level<br/>(Per-Level Isolated Temp Sandbox)"]
    R -->|"stdin task prompt<br/>cwd=<sandbox>/work (empty dir)"| CLI["Official CLI Subprocess<br/>claude -p / codex exec"]
    CLI <-->|"MCP Stdio JSON-RPC 2.0"| MCP["Isolated Game MCP Subprocess<br/>puregamebench_cli.mcp_server"]
    MCP -->|"Reads 0o600 private puzzle JSON<br/>(in <sandbox>/private/)"| GI["GameInstance<br/>+ Enforced LevelLimits"]
    MCP -->|"flush+fsync frames & terminal"| SC["<sandbox>/private/sidecar.jsonl"]
    SC -.->|"Live tail pushes frame_emitted"| O
    CLI -->|"Native session log"| LOG["~/.claude/projects/.../*.jsonl<br/>~/.codex/sessions/.../*.jsonl"]
    SC --> REC["Reconciler Merge & Align"]
    LOG --> REC
    REC -->|"write_replay_atomic"| RP["data/replays/<attempt_id>.json"]
    REC -->|"RawTrajectoryWriter"| TL["data/logs/<attempt_id>.jsonl"]
    REC -->|"db.record_attempt"| DB["data/benchmark.db"]
```

**Sandbox Directory Isolation (Created per level, cleaned up upon completion)**:

```text
<tempdir>/pgb-cli-<attempt_id>/
├── work/                    # Only cwd passed to CLI: completely empty, no .git, no CLAUDE.md/AGENTS.md
└── private/                 # Permissions 0o700, accessed only by parent & MCP via absolute path/env vars
    ├── benchmark.md         # Minimal system prompt file
    ├── game-mcp.json        # Claude Code --mcp-config file
    ├── puzzle.json          # 0o600 single-level serialized PuzzleSpec (incl. payload/witness for hidden-state games, never exposed to work/)
    ├── sidecar.jsonl        # Authoritative MCP action log (initial_snapshot + each tool_call frame/state + final_snapshot)
    ├── cli_stdout.jsonl     # Backup of CLI raw stdout stream (stream-json / exec --json)
    └── cli_stderr.log       # Raw CLI stderr output (for debugging)
```

> **Security Note (Verified across all 19 games)**: The 3 hidden-state games (`guess`, `blackbox`, `minesweeper`) read `secret_code` / `atoms` / `mines` from `puzzle.witness` inside `create_instance(puzzle)`, so the MCP Server must receive the complete single-level `PuzzleSpec`. By **disabling all built-in CLI Shell/file tools** + **empty `work/` directory** + **placing `puzzle.json` in `private/` passed only via MCP subprocess env var `PGB_CLI_PUZZLE_FILE`**, we achieve dual process- and directory-level leak prevention.

---

### 5.3 Unified System Prompt & Task Prompt

**Minimal System Prompt (`benchmark.md`)**:

- **Claude Code** (already has hard allowlist via `--tools ""` + `--strict-mcp-config`, keep original two lines):
  ```text
  Solve the given puzzle using the provided game tools.
  Follow the game rules and submit a valid solution.
  ```
- **Codex** (lacks a hard tool allowlist; add explicit ban on search and all non-game tools on top of the same two lines as requested):
  ```text
  Solve the given puzzle using the provided game tools.
  Follow the game rules and submit a valid solution.
  Do not use web search, file search, shell commands, solver scripts/loops, or any non-game tools. Use only direct calls to the provided game tools.
  ```

**Task Prompt (Passed via `stdin` to avoid command-line length limits)**:

Concatenated from three parts:

1. `instance.system_prompt()` (existing game rules, coordinate system, step/tool limits, keeping `game1..game19` neutral codes unchanged)
2. `instance.initial_message()` (current level's initial board and remaining quotas)
3. Brief neutral tool protocol addendum (2–3 lines, leaking no game names):
   - Explicitly lists the tools provided by the `game` MCP server (matching the tool names in the rules, noting clients may prefix them with `mcp__game__`);
   - Explicitly instructs: as soon as any tool returns `[GAME_TERMINAL: ...]` (whether `SOLVED` or exhausted/failed), stop calling tools immediately and give a brief closing message.

---

### 5.4 Pure-Python Stdio MCP Server (`mcp_server.py`)

Implements MCP Stdio JSON-RPC 2.0 using stdlib only (newline-delimited JSON per spec, each response written as a single line to `stdout` and `flush()`ed, all diagnostics written to `stderr` only):

1. **Supported Methods**:
   - `initialize`: returns protocol version (echoing client's supported `protocolVersion`, defaulting to `2024-11-05`), `capabilities: {"tools": {}}`, and `serverInfo: {"name": "puregamebench-game", "version": "1.0.0"}`.
   - `notifications/initialized` / `notifications/cancelled`: silent acknowledgment (no response).
   - `ping`: returns `{}`.
   - `tools/list`: maps `instance.tools()` verbatim into MCP `Tool` list (`name`, `description`, `inputSchema = t["parameters"]`).
   - `tools/call`:
     - Parse `params.name` and `params.arguments` (supporting dict or JSON string).
     - **Terminal Lock**: if the level has already reached `terminal is not None`, immediately return text `"Attempt has already ended (<terminal>). Stop now and do not call further tools."` (`isError: false`), without mutating game state, incrementing `tool_calls_used`, or writing a new step record.
     - **Strictly Mirror `core/runner.py` Budget & Terminal Priority**:
       - `tool_calls_used += 1`
       - Construct `StepBudget(remaining_steps=max(0, limits.max_steps - steps_in_chance), remaining_calls=max(0, limits.max_tool_calls - tool_calls_used), max_batch_size=limits.max_batch_size)`
       - Call `outcome = instance.apply_tool_call(name, args, budget)`
       - Update `steps_in_chance`, `total_steps`, `chances_used`, `extra_metrics` with the exact same rules as `runner.py`, and compute `terminal` using the exact same `_terminal_priority` (`SOLVED` takes precedence over `OUT_OF_STEPS` / `OUT_OF_CALLS`, etc.).
     - **Authoritative Sidecar Persistence**: after each execution, immediately append a `type="tool_call"` JSON line to `sidecar.jsonl` (containing monotonic `call_seq`, timestamp `t_mono_ms`, `tool_name`, `input`, `valid`, `steps_delta`, `steps_in_chance`, `total_steps`, `tool_calls_used`, `chances_used`, `chance_reset`, `terminal`, `action_label`, `feedback`, `frames`, `snapshot`, `ascii`, `rich_markup`, `extra_metrics`) and `flush() + os.fsync()`.
     - If a terminal state is triggered, also write a `type="final"` record (with `final_snapshot = instance.snapshot(reveal_secret=True)`, `secret_truth = instance.public_secret_truth()`, summary stats) and append a line to the MCP text returned to the Agent: `\n[GAME_TERMINAL: <terminal.value>] The attempt has ended. Stop calling tools and finish immediately.`.
2. **Startup Init Record**: Immediately after `mcp_server.py` loads `GameInstance`, write `type="init"` to `sidecar.jsonl` (with `initial_snapshot`, `initial_ascii`, `initial_rich`, `tools`), ensuring a valid replay is produced even if the Agent exits with zero tool calls.

---

### 5.5 Official CLI Backend Adapters & Minimal Isolated Commands

#### 5.5.1 Claude Code Backend (`llm_type="claude_code_cli"`, `Agent="Claude"`)

- **MCP Config File (`private/game-mcp.json`)**:
  ```json
  {
    "mcpServers": {
      "game": {
        "command": "<sys.executable>",
        "args": ["-m", "puregamebench_cli.mcp_server"],
        "env": {
          "PYTHONPATH": "<repo>/src:<repo>/cli",
          "PGB_CLI_PUZZLE_FILE": "<sandbox>/private/puzzle.json",
          "PGB_CLI_SIDECAR_FILE": "<sandbox>/private/sidecar.jsonl",
          "PGB_CLI_META_JSON": "<attempt_id/limits/start_mono metadata>"
        }
      }
    }
  }
  ```
- **Launch Command**:
  ```bash
  claude -p \
    --system-prompt-file <sandbox>/private/benchmark.md \
    --strict-mcp-config \
    --mcp-config <sandbox>/private/game-mcp.json \
    --tools "" \
    --disable-slash-commands \
    --setting-sources "" \
    --allowedTools "mcp__game__*" \
    --permission-prompts none \
    --no-chrome \
    --output-format stream-json \
    --verbose \
    --session-id <attempt_uuid> \
    [--model <model>] \
    [--effort <effort>]
  ```
  Task prompt is piped via `stdin`, with subprocess `cwd = <sandbox>/work`.
- **Key Verified Details & Defenses (Confirmed with Minimal Command Check During Implementation)**:
  1. **Never pass `--bare`**: In `claude 2.1.348`, `--bare` explicitly disables OAuth login (allowing `ANTHROPIC_API_KEY` only); omitting `--bare` preserves official subscription login while `--setting-sources ""` + `--disable-slash-commands` + `--tools ""` + `--strict-mcp-config` + empty `cwd` achieves equivalent clean isolation (and avoids `--safe-mode` interfering with `--mcp-config`).
  2. **Cross-Backend `--effort` Mapping**: `claude 2.1.348` supports `low | medium | high | xhigh | max`; `minimal` maps to `low`, `none` omits `--effort`, and others pass through verbatim; `runs.thinking` keeps the user-requested logical tier (e.g., `"max"`), while the actual applied tier is recorded in `extra_metrics["cli_applied_effort"]`.
  3. **`--system-prompt-file` Verification**: `claude --help` mentions `--system-prompt[-file]` under `--bare`, though the main option table only lists `--system-prompt`. Minimal command verification must confirm `claude 2.1.348` accepts `--system-prompt-file`; if rejected, record and detect it in `doctor` (design prefers `--system-prompt-file` as specified by the user).
  4. **Non-Interactive Permission Approval**: `--allowedTools "mcp__game__*"` and `--permission-prompts none` auto-approve only game MCP tools and deny any unexpected permission prompts without needing `--dangerously-skip-permissions` (verify in minimal check that MCP tools execute without human approval; if `claude` requires `--permission-mode bypassPermissions` for MCP, enable it only under `--tools ""` + `--strict-mcp-config` lock-down).
  5. **Session Log Location**: Omit `--no-session-persistence` and pin session UUID via `--session-id <attempt_uuid>`; afterward locate the level's JSONL at `~/.claude/projects/<encoded-work-dir>/<attempt_uuid>.jsonl` (with exact-UUID fallback `~/.claude/projects/*/<attempt_uuid>.jsonl`), while keeping `stream-json` stdout as secondary fallback.
- **Log Parsing & Token Accounting (Verified Against Real Local Logs)**:
  - Claude Code splits `thinking`, `text`, and `tool_use` from the same API response into multiple `type == "assistant"` JSONL lines sharing the same `message.id` and repeating the same `message.usage`.
  - The parser **must deduplicate/merge by `message.id`** (merging `content` blocks in order and taking only the last non-empty `usage` per `message.id`, never summing across lines).
  - Token conversion matches `core/llm_client.py` exactly:
    - `cache_read_tokens = usage.cache_read_input_tokens or 0`
    - `cache_creation_tokens = usage.cache_creation_input_tokens or 0`
    - `input_tokens = (usage.input_tokens or 0) + cache_read_tokens + cache_creation_tokens`
    - `output_tokens = usage.output_tokens or 0` (already includes `thinking_tokens`)
  - Reasoning excerpt comes from `thinking` blocks' `thinking` text after merging; text response from `text` blocks; tool calls from `tool_use` blocks with `mcp__game__` prefix stripped.

#### 5.5.2 Codex Backend (`llm_type="codex_cli"`, `Agent="Codex"`)

- **Launch Command**:
  ```bash
  codex \
    -c project_doc_max_bytes=0 \
    -c 'model_instructions_file="<sandbox>/private/benchmark.md"' \
    -c 'approval_policy="never"' \
    -c 'web_search="disabled"' \
    -c 'mcp_servers.game.command="<sys.executable>"' \
    -c 'mcp_servers.game.args=["-m","puregamebench_cli.mcp_server"]' \
    -c 'mcp_servers.game.env.PYTHONPATH="<repo>/src:<repo>/cli"' \
    -c 'mcp_servers.game.env.PGB_CLI_PUZZLE_FILE="<sandbox>/private/puzzle.json"' \
    -c 'mcp_servers.game.env.PGB_CLI_SIDECAR_FILE="<sandbox>/private/sidecar.jsonl"' \
    -c 'mcp_servers.game.env.PGB_CLI_META_JSON="<meta>"' \
    -c 'mcp_servers.game.startup_timeout_sec=30' \
    -c 'mcp_servers.game.tool_timeout_sec=60' \
    [-c 'model_reasoning_effort="<mapped_effort>"'] \
    exec \
    --ignore-user-config \
    --ignore-rules \
    --skip-git-repo-check \
    -C <work_dir> \
    --sandbox read-only \
    --disable shell_tool \
    --disable shell_snapshot \
    --disable unified_exec \
    --disable unified_exec_tty \
    --disable apps \
    --disable plugins \
    --disable plugin_sharing \
    --disable remote_plugin \
    --disable hooks \
    --disable memories \
    --disable multi_agent \
    --disable multi_agent_v2 \
    --disable browser_use \
    --disable browser_use_external \
    --disable browser_use_full_cdp_access \
    --disable browser_annotation_api \
    --disable in_app_browser \
    --disable in_app_local_automation \
    --disable computer_use \
    --disable image_generation \
    --disable pets \
    --disable sleep_tool \
    --disable goals \
    --disable view_image \
    --disable code_mode_host \
    --disable mcp_connection_sharing \
    --disable skill_mcp_dependency_install \
    --json \
    [-m <model>] \
    -
  ```
  Task prompt is passed via `stdin` (`-`), with subprocess `cwd = <work_dir>`.
- **Key Verified Details & Defenses (Confirmed with Minimal Command Check During Implementation)**:
  1. **`--ignore-user-config` + `--ignore-rules`**: Skips loading `~/.codex/config.toml` (isolating user's global MCPs, model preferences, custom instructions) while officially preserving `$CODEX_HOME` auth state without extracting or modifying credentials.
  2. **Cross-Backend `--effort` Mapping**: Codex `model_reasoning_effort` supports `none | minimal | low | medium | high | xhigh` (does not support `max`); following `llm_client.py` convention, `--effort max` maps automatically to `xhigh`, while `runs.thinking` retains `"max"` and `"xhigh"` is written to `extra_metrics["cli_applied_effort"]`.
  3. **Disable All Built-in Non-Game Tools & Search**: Omit `--search`, pass `-c 'web_search="disabled"'` (verify in minimal check whether `0.178.0` accepts this key; omit automatically if unsupported), combine with all `stable=true` Shell/browser/plugin/memory/multi-agent `--disable` flags and explicit search prohibition in `benchmark.md`, followed by zero-tolerance hard auditing in `reconciler.py`.
  4. **Untrusted Directory MCP Trust Policy**: Default to running each level in a fresh untrusted empty `<sandbox>/work/` without `--trust`; only if minimal command testing confirms `codex 0.178.0` refuses to launch `-c mcp_servers.game` in an untrusted temp dir, fall back to a **single dedicated reusable empty working directory** (physically separated from `private/`, wiped clean before each level; never touch/copy `$CODEX_HOME` credentials).
  5. **Session Log Location**: Omit `--ephemeral` to retain Codex native rollout JSONL; parse the `thread.started` event from `codex exec --json` stdout to get exact `thread_id`, uniquely locating `~/.codex/sessions/YYYY/MM/DD/rollout-*-<thread_id>.jsonl` (no timestamp guessing, concurrency-safe).
- **Log Parsing & Token Accounting (Verified Against Real Local Logs)**:
  - Extract chronologically from rollout JSONL:
    - `response_item` (`payload.type == "reasoning"`: collect `summary` text as `reasoning_excerpt`; `message` + `role == "assistant"`: collect `output_text`; `function_call` / `mcp_tool_call`: collect tool name and JSON arguments, stripping `mcp__game__` / `game.` prefix).
    - Usage events: prefer per-response `token_usage_record` (or `info.last_token_usage` from `event_msg` where `payload.type == "token_count"`, cross-checked against `info.total_token_usage` at the end to prevent double-counting).
  - Token conversion matches `core/llm_client.py` OpenAI Responses conventions:
    - `input_tokens = usage.input_tokens or 0` (OpenAI Responses already includes cached hits)
    - `cache_read_tokens = usage.cached_input_tokens or 0`
    - `cache_creation_tokens = usage.cache_write_input_tokens or 0`
    - `output_tokens = usage.output_tokens or 0` (already includes `reasoning_output_tokens`)
  - Cache hit rate is uniformly `cache_read_tokens / input_tokens` (consistent with `PureGameBenchmark` and the Web leaderboard).

---

### 5.6 Sidecar & Native Log Reconciliation (`reconciler.py`)

Aligns and merges **CLI native session turns (LLM view)** with **MCP sidecar records (authoritative game view)** into two artifacts fully compatible with `PureGameBenchmark`:

1. **Timing Boundaries & Replay Timeline (Fairly Aligned with `PGB`)**:
   - **Time Zero `t=0`**: Anchored at monotonic `init_mono` when MCP writes `type="init"` (excluding 2–5s CLI/MCP cold-start overhead; if MCP exits before starting, fall back to subprocess start `proc_start_mono`).
   - **Terminal Clamping**: `level_attempts.duration_ms`, `effective_duration_ms`, and `replay.duration_ms` are clamped to `terminal_mono - init_mono` when sidecar records terminal state (or `proc_end_mono - init_mono` if no sidecar terminal); full subprocess wall time is recorded in `extra_metrics["cli_wall_duration_ms"]` for auditing.
   - **Post-Terminal Turn Handling**: Pure-text wrap-up turns after terminal state and extra tool calls rejected by MCP are **stripped from `replay.turns[]`**, with retained turns' `t_start_ms` / `t_llm_end_ms` / `t_end_ms` clamped to `[0, duration_ms]` so `timeSync.ts`'s `max(turn.t_end_ms)` matches `replay.duration_ms` (ensuring fair 3D parallel replay podiums and duration tie-breakers); actual tokens from wrap-up turns still count toward total level token cost and remain in `data/logs/<attempt_id>.jsonl`.
2. **Alignment & Zero-Tolerance Non-Game Tool Audit**:
   - **Tool Allowlist Audit**: Scan all tool calls in CLI native session logs (including `tool_use`, `function_call`, `mcp_tool_call`, `web_search_call`, `local_shell_call`, etc.); allowlist permits only tools belonging to the `game` MCP Server whose normalized name is in `instance.tools()`.
   - **Hard Disqualification on Violation**: If **any non-`game` tool call** is detected, regardless of whether sidecar already recorded `SOLVED`, force-invalidate: `passed = False`, `score = 0.0`, `terminal_reason = TerminalReason.FAILED_FINAL_ATTEMPT` (reusing existing enum, zero changes to `core/protocol.py`), and write `extra_metrics["policy_violation"] = True` and `extra_metrics["disallowed_tools"] = [...]`.
   - **Normal Alignment Path**: Bind each game tool call in each CLI `ParsedCliTurn` (with `tool_calls`, `reasoning_excerpt`, `assistant_text_excerpt`, `input_tokens`, `cache_read_tokens`, `cache_creation_tokens`, `output_tokens`, `t_start_ms`, `t_llm_end_ms`) sequentially (verifying normalized tool name match) to `sidecar.jsonl` `tool_call` records to obtain authoritative `frames`, `valid`, `steps_delta`, `chance_reset`, `terminal`, `action_label`, `result`, and `t_end_ms`.
   - **Fallback Path (Timeout Kill / Crash / Missing Log)**: If CLI logs are incomplete or unlocatable, generate one turn per step directly from `sidecar.jsonl` and salvage any cumulative token usage from `cli_stdout.jsonl`, guaranteeing **every level attempt produces a valid 3D `replay` and DB record** with zero data loss.
3. **Terminal Reason Priority**:
   - If log audit triggers non-game tool violation -> `TerminalReason.FAILED_FINAL_ATTEMPT` (`passed = False`, overriding `SOLVED`).
   - Else if sidecar recorded an authoritative terminal (`SOLVED` / `OUT_OF_STEPS` / `OUT_OF_CALLS` / `OUT_OF_CHANCES` / `DEADLOCK` / `FAILED_FINAL_ATTEMPT`) -> adopt directly (even if CLI is later killed during post-game grace timeout, `SOLVED` still counts as passed).
   - Else if `stop_event` is set -> `TerminalReason.INTERRUPTED`.
   - Else if `limits.max_duration_sec` exceeded (or cold-start timeout) -> `TerminalReason.OUT_OF_TIME`.
   - Else if CLI emitted a structured error envelope (`ParsedCliSession.error_kind != "none"`, e.g., Claude `is_error: true`, Codex `turn.failed` / `error`, auth/rate-limit/quota exhaustion) **or** non-zero exit code -> classify as resumable `TerminalReason.API_ERROR` (even if exit code is `0`).
   - Else (exit code `0`, no structured error envelope, no game terminal reached) -> `TerminalReason.EMPTY_RESPONSE_LIMIT` (with `extra_metrics["cli_premature_exit"] = True`).
4. **Artifact Format Contracts**:
   - **`data/replays/<attempt_id>.json`**: atomically written via existing `write_replay_atomic`, with identical field set to `runner.py` L1085–L1114 (`schema_version: 1`, `initial_snapshot`, `final_snapshot`, `secret_truth`, `turns[]` with `frames[]` and per-turn token/reasoning/timing, `extra_metrics` with `base_score` / `speed_bonus` / `speed_factor` / `effective_duration_ms` / `api_retry_overhead_ms: 0` / `cli_wall_duration_ms` / `cli_backend` / `cli_applied_effort` / `cli_session_id` / `cli_reported_model` / `cache_hit_rate` / optional `policy_violation` & `disallowed_tools`).
   - **`data/logs/<attempt_id>.jsonl`**: written via existing `RawTrajectoryWriter`:
     - First line `record_type="cli_session"`: backend type, CLI version, sanitized CLI args, `session_id` / `thread_id`, native session log path, applied effort, and structured error/violation summary.
     - One `record_type="turn"` per turn: compatible with `RawTrajectoryWriter.log_turn` (`turn`, `truncated_turns: 0`, `request: {messages, tools}` reconstructed from task prompt and cumulative tool interactions, `response: {tool_calls, text, reasoning_excerpt, stop_reason, input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens, raw_assistant_message}`), preserving the full audit trail including post-terminal wrap-up turns.
   - **Persistence Order Unchanged**: `write_replay_atomic` before `db.record_attempt`, maintaining the same crash-safety boundary as `runner.py`.

---

### 5.7 Single-Level Supervisor & Single-Instance Serial Scheduler (`runner.py` & `orchestrator.py`)

- **Single-Level Supervisor (`run_cli_level`)**:
  1. Create isolated sandbox (`work/` + `private/`), write `benchmark.md`, `puzzle.json` (`0o600`), and `game-mcp.json` (Claude).
  2. Publish `level_started` to `EventBus` (with `snapshot`, `ascii`, `rich_markup`).
  3. Start background `SidecarTailer` thread watching `private/sidecar.jsonl`: emit `frame_emitted` to `EventBus` on each `tool_call` (driving live TUI boards and Web Live Arena animations!) and record `terminal_mono` as soon as `type="final"` appears.
  4. Launch CLI subprocess (`start_new_session=True` for its own process group so `os.killpg` cleanly terminates both CLI and MCP subprocesses on timeout or `Ctrl+C`, leaving zero zombie processes).
  5. Supervisor loop checks four stop conditions:
     - `stop_event.is_set()` -> kill process group;
     - Cold-start watchdog exceeded (default 45s) without sidecar `type="init"` -> kill process group;
     - After `init_mono`, `now >= init_mono + limits.max_duration_sec` (and overall hard cap `proc_start_mono + 45 + limits.max_duration_sec`) without terminal state -> kill process group;
     - `terminal_mono` recorded and grace period (default 15s) elapsed without CLI exiting -> send `SIGTERM` (followed by `SIGKILL` after 3s if still alive), preventing endless post-game chatter or hangs.
  6. After process exit, wait for `SidecarTailer` to drain, invoke `reconciler` to merge logs and sidecar, score via `compute_level_score(puzzle.tier, passed, effective_duration_ms, max_duration_sec=limits.max_duration_sec)`, write `replay` and `log` first, then `db.record_attempt`, publish `level_finished`, and clean up the temp sandbox (optional `--keep-sandbox` for debugging).
- **Batch Scheduling, Single-Instance Serial Execution, Circuit Breaker & Resume (`CliOrchestrator`)**:
  - **Strict Single-Instance Serial Execution (No Concurrency)**: Completely remove concurrent scheduling (no `--concurrency` / `--level-workers`, no process/thread worker pools). Regardless of single or multiple `--targets`, **at most 1 CLI subprocess** runs at any instant (`claude` and `codex` both execute level-by-level strictly serially, avoiding official account concurrency rate limits and log/resource contention).
  - Mirrors `Orchestrator` batch/run/slot event lifecycle (`batch_started`, `slot_assigned`, `model_started`, `model_finished`, `batch_finished`), reusing `TUI` / `WebLiveServer` / `HeadlessDisplay` in single-slot mode.
  - **Quota / Auth / Consecutive-Error Circuit Breaker**: Tracks error state per target independently; upon detecting explicit quota exhaustion (`quota_exhausted`) or auth failure (`auth_failed`), or reaching `--max-consecutive-errors` consecutive `API_ERROR`s (default `3`, `0` disables count-based tripping), **immediately trip the breaker and stop remaining levels for that target** (continuing sequentially to the next target if multiple targets exist), printing the reason and exact `--resume <batch_id>` command in the exit summary.
  - **Updated by `0ae5058`:** Eligible quota and rate-limit errors are handled by interruptible waiting and in-place retries before circuit-breaker evaluation. Waiting time is excluded from benchmark duration. See the current orchestrator and rate-limit tests for retry limits and halt conditions.
  - Supports `--resume <batch_id>`: skips completed levels keyed by `(game_id, model, thinking, agent, level_id)` and re-runs only missing or `api_error` / `interrupted` levels.

---

### 5.8 CLI Command Interface (`cli/run_cli.py`)

Provides two subcommands styled closely after existing `pgb`:

1. **Run Evaluation (`run`)**:
   ```bash
   .venv/bin/python cli/run_cli.py run \
     --targets claude:claude-opus-5-5 codex:gpt-6.2-sol \
     --effort max \
     --suite official \
     --games all \
     --tier easy,medium,hard \
     --display tui \
     --data-dir data
   ```
   - `--targets`: accepts 1 or more targets in `<backend>:<model>[@<effort>]` format (e.g., `claude:claude-opus-5-5`, `codex:gpt-6.2-sol@high`; `<backend>` accepts `claude`/`cc`, `codex`/`cx`).
   - **Determinism of `model` Name & `--resume`**: `<model>` specified in `--targets` is written directly to `runs.model` (aligning with `config.yaml` and existing leaderboard model names so `--resume` knows the match key upfront); the actual model ID reported by CLI session logs is recorded in `extra_metrics["cli_reported_model"]` for auditing.
   - Other filtering and runtime flags mirror `pgb run`: `--effort` (default `max`, written to `runs.thinking` and mapped per backend), `--suite official|custom`, `--games`, `--tier`, `--levels`, `--game-opt`, `--data-dir`, `--resume <batch_id>`, `--display none|tui|web|tui,web`, `--port`, `--max-consecutive-errors` (default `3`, `0` disables), `--summary-json`, `--keep-sandbox` (no concurrency flags; global single-instance serial).
2. **Environment Check (`doctor`)**:
   ```bash
   .venv/bin/python cli/run_cli.py doctor
   ```
   - Zero-token check of local `claude` and `codex` executable paths, versions, required isolation flags, `PureGameBenchmark` package, and official suite availability, printing per-item status.

---

### 5.9 Leaderboard Read/Display `Agent` Extension (Minimal Backward-Compatible Changes in `src/` & `web/`)

**Agent Mapping Function (Single Source of Truth)**:

```python
LLM_TYPE_CLAUDE_CODE = "claude_code_cli"
LLM_TYPE_CODEX = "codex_cli"

def agent_label_for_llm_type(llm_type: str | None) -> str:
    val = (llm_type or "").strip().lower()
    if val == LLM_TYPE_CLAUDE_CODE:
        return "Claude"
    if val == LLM_TYPE_CODEX:
        return "Codex"
    return "PGB"
```

Rule verification: the 3 existing protocols (`openai_completion`, `anthropic_message`, `openai_response`) and any historical/empty values all map to **`PGB`**; `claude_code_cli` -> **`Claude`**; `codex_cli` -> **`Codex`**.

**Scope of Changes (Strictly limited to read/aggregation/display; evaluation core and DB schema version untouched)**:

1. **`src/puregamebench/storage/db.py`**:
   - Add `agent_label_for_llm_type` helper.
   - `_aggregate_leaderboard_cohort`:
     - Update dedup key to `(run["model"], run["thinking"], agent, gid)`;
     - Update aggregation key to `(run["model"], run["thinking"], agent)`;
     - Add `"agent": agent` and `"llm_type": representative_llm_type` to output entries;
     - Add `e.get("agent", "PGB")` to `_rank_leaderboard_entries` tie-breaker fallback sort key.
   - `query_all_runs`: add optional filter parameter `llm_type: str | None = None` (default `None`, preserving all existing callers).
   - `get_completed_levels_with_agent(batch_id)` (or add optional `include_agent: bool = False` to `get_completed_levels`, defaulting to `False` to preserve the original 4-tuple return signature without breaking existing tests).
2. **`src/puregamebench/storage/exporter.py`**:
   - `_aggregate_custom_suites`: upgrade aggregation/dedup key to `(model, thinking, agent)` and include `"agent"` in output.
   - `runs_out` and `attempts_index` both attach `"agent": agent_label_for_llm_type(llm_type)` (`attempts_index` also includes `"llm_type"`).
3. **`src/puregamebench/cli.py`**:
   - `_aggregate_runs_leaderboard`: upgrade aggregation/dedup key to `(model, thinking, agent)` and include `"agent"` in output.
   - `_cmd_leaderboard_show`: pass through and display `agent` (e.g., `PGB` / `Claude` / `Codex`) in historical run lists and summary tables.
4. **`src/puregamebench/display/tui.py`**:
   - `render_podium_ascii`: add compact `Agent` column (width 6, e.g., `PGB` / `Claude` / `Codex`; for compatibility with existing tests passing only `model`/`thinking`, entries without explicit `agent`/`llm_type` default to `PGB`, and update display assertions accordingly).
5. **`web/src/`** (and rebuild `web/dist/`):
   - `types.ts`: add optional `agent?: string` to `RunRecord`, `LeaderboardEntry`, `RankedModel`, `AttemptIndexEntry` (plus `llm_type?: string` on `AttemptIndexEntry`); add helper `agentLabel(llmType?: string, agent?: string): "PGB" | "Claude" | "Codex"` so legacy `index.json` falls back to `"PGB"`.
   - `LeaderboardPage.ts`: update frontend `aggregateRunsFrontend` dedup/aggregation key to `${r.model}\0${r.thinking}\0${agent}\0${r.game_id}`; add `Agent` dropdown filter (`All Agents` / `PGB` / `Claude` / `Codex`) to top filter bar.
   - `rankingTable.ts`: add `Agent` column/badge (distinct colored pills for `PGB` / `Claude` / `Codex`) to aggregated leaderboard and historical runs table.
   - `efficiencyChart.ts`, `ParallelReplayPage.ts`, `RunDetailPage.ts`, `paneHud.ts`: show `Agent` badge in model labels, chart tooltips, parallel 3D replay selectors, and HUDs for direct `PGB` vs. `Claude` vs. `Codex` comparison on the same model.

---

## 6. Testing & Verification Plan

1. **Offline Automated Tests (Zero External API / CLI Token Consumption)**:
   - Pass all existing `pytest` tests (confirming zero regressions) and `web` frontend `npm test` / `npm run build`.
   - Add `cli/tests/` unit and integration tests:
     - MCP Stdio protocol and all 19 games' tool schema/call/budget/terminal-lock tests;
     - Claude Code (`message.id` dedup, Anthropic token formula) and Codex (`token_usage_record` / `token_count`, OpenAI token formula) log parsing and edge-case tests;
     - Reconciler alignment, post-terminal call blocking, timeout-kill fallback, `replay` and `raw log` contract checks;
     - Fake CLI executable end-to-end run tests (verifying empty `cwd`, isolation flags, `EventBus` live frames, SQLite writes, `--resume`, multi-Agent same-model coexistence, and static site export).
2. **Minimal Online Command Verification (Strictly Obeying No-Full-Benchmark Constraint)**:
   - Run `python cli/run_cli.py doctor` to check local `claude` and `codex` environments;
   - Run **1 simplest level verification** each for `claude` and `codex` (e.g., single level `guess-easy-01` or `sokoban-easy-01`, verifying valid flags, MCP handshake, normal tool execution, zero non-game tool calls, and successful location/parsing of native session logs into `logs` / `replay` / DB records), then clean up test artifacts or hand over for user inspection. **Strictly forbid running full suites or batch benchmarks**.
3. **Documentation Sync**: After implementation, inspect and update `README.md` with CLI evaluation mode instructions and leaderboard `Agent` column docs.

---

## 7. Engineering Decisions Made on User's Behalf (My Calls) & Details Left to Builder

**Engineering details decided below (flag during approval if changes are desired)**:

1. **Prefer `API_ERROR` for Structured Error Envelopes**: Even if CLI exits with `exit 0`, as long as it emits a structured error envelope (Claude `is_error: true`, Codex `turn.failed` / `error` / rate-limit & quota messages) without reaching a game terminal state, classify it as resumable `API_ERROR` rather than permanent failure `EMPTY_RESPONSE_LIMIT`.
2. **Reuse `TerminalReason.FAILED_FINAL_ATTEMPT` for Violations**: When non-game tool calls are detected, persist `passed=False`, `score=0.0`, and `extra_metrics["policy_violation"]=True` / `disallowed_tools`, with zero changes to `core/protocol.py`.
3. **45s MCP Cold-Start Watchdog**: Effective `max_duration_sec` starts from MCP `init`, with a separate 45s cold-start cap to prevent subprocess handshake hangs.
4. **Full Hardening of Codex Disable Flags**: On top of the original 18 `--disable` flags, add the remaining `stable=true` items from `codex features list` (`shell_snapshot`, `unified_exec_tty`, `in_app_browser`, `in_app_local_automation`, `remote_plugin`, `browser_use_*`, `plugin_sharing`) and `-c 'web_search="disabled"'` (compatibility verified in minimal live check).

**Engineering Details Left to the Builder**:

- Internal helper class decomposition and log/error message details inside `cli/puregamebench_cli/`;
- Exact CSS color styling for Web `Agent` badges (matching existing dark-theme pill style);
- `SidecarTailer` file polling interval (suggested 100–200ms) and subprocess graceful-exit signal timing tweaks;
- Fixture organization in `cli/tests/`.
