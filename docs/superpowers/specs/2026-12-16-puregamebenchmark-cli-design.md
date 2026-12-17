# PureGameBenchmarkCli 设计文档

- **日期**：2026-12-16
- **状态**：已定稿（Approved）
- **范围**：在 `cli/` 下实现 `PureGameBenchmarkCli`（支持 **Claude Code** 与 **Codex** 官方 CLI 评测模式），并在 `src/` 与 `web/` 榜单读/展层做向后兼容的 `Agent`（`PGB` / `Claude` / `Codex`）扩展。

---

## 1. 背景与目标（Intent & Why）

现有 `PureGameBenchmark` 通过自研 `LLMClient` 直接调用 OpenAI / Anthropic 协议接口完成多轮工具调用评测。为了在**不修改官方客户端、不反代、不提取 OAuth Token、不绕过官方限额**的前提下，客观评测官方编码 CLI（Claude Code、Codex）原生 Agent Loop 在同一套纯逻辑解谜基准上的表现，并与原有 `PGB` API 评测结果在同一个数据库、榜单与 3D 回放网站里同台对比，需要在 `cli/` 目录下新增独立封装层 `PureGameBenchmarkCli`。

核心设计原则：

1. **原引擎零改动**：原 `PureGameBenchmark` 的游戏引擎、套题、验证器、核心 `runner.py` / `orchestrator.py` / `llm_client.py` 行为完全不变；所有 CLI 评测封装逻辑收敛在 `cli/` 目录内。
2. **统一最小化提示与强隔离**：每个关卡由独立子进程、独立会话、独立 MCP 进程与独立空工作目录执行，禁用一切无关内置工具、Skills、Plugins、Hooks、记忆、全局配置与自定义指令，杜绝写脚本解题或读取仓库 `suites/` 答案泄漏。
3. **数据同库同构**：复用现有 `data/benchmark.db`、v2.0 计分体系、`replays/<attempt_id>.json`（3D 回放）与 `logs/<attempt_id>.jsonl`（原始多轮审计日志）。
4. **榜单按 Agent 无冲突共存**：不修改 `model` 与 `thinking` 字段，仅通过 `llm_type` 映射出 `Agent` 维度（原 3 种 API 协议统一归为 `PGB`，新 2 种分别归为 `Claude` 与 `Codex`），使同模型不同 Agent 可在主榜与 3D 对比回放中并列展示且互不覆盖。

---

## 2. 目标、非目标与反目标

### 2.1 目标（Goals）

- 在 `cli/` 下实现零新增第三方依赖的 `PureGameBenchmarkCli`（入口 `cli/run_cli.py`，包 `cli/puregamebench_cli/`），复用项目现有 `.venv`（Python `>= 3.11`）及标准库。
- 支持 **Claude Code**（`claude`）与 **Codex**（`codex`）两套官方 CLI 后端。
- 将现有 19 个游戏的 `GameInstance` 统一封装为纯 Python Stdio MCP Server，单关独享进程、严格强制 `LevelLimits`（步数、工具调用数、重试机会、单次批大小）并在侧车文件实时记录权威帧与状态快照。
- 使用统一的极简系统提示词 `benchmark.md`，将游戏规则（`instance.system_prompt()`）与初始局面（`instance.initial_message()`）通过任务提示词一次性提交给 CLI 原生 Agent Loop。
- 复用现有 `EventBus`、`TUI`、`WebLiveServer`、`HeadlessDisplay`、`BenchmarkDB`、`write_replay_atomic`、`RawTrajectoryWriter`、`compute_level_score` 及 `--resume` 断点续跑能力。
- 从 Claude Code 与 Codex 原生会话 JSONL 日志提取每轮推理摘要、文本、工具调用与精确 Token / 缓存命中统计，与 MCP 侧车帧融合生成标准 `data/logs/<attempt_id>.jsonl` 与 `data/replays/<attempt_id>.json`。
- 对 `src/` 与 `web/` 的榜单读/聚合/展示层做向后兼容扩展：新增 `Agent` 维度（`PGB` / `Claude` / `Codex`），将榜单去重键从 `(model, thinking, game_id)` 升级为 `(model, thinking, agent, game_id)`。

### 2.2 非目标（Non-Goals）

- **不包含 AGY 后端**（已明确排除：AGY 缺少单进程 `--mcp-config` 隔离参数，且 `>= 1.5.17` 启用自定义 `--agent` 会触发 4x 额度扣减）。
- 不修改原 `pgb run` 命令行为、`runner.py`、`orchestrator.py`、`llm_client.py`、`games/`、`suites/` 与 `pyproject.toml`。
- 开发与验证阶段**不跑完整 benchmark**（只做离线单测/集成测试，以及用 `claude` / `codex` 做最小命令正确性验证；完整评测由用户后续手工执行）。

### 2.3 反目标（Anti-Goals）

- **禁止答案泄漏**：CLI 工作目录不得指向仓库根目录或任何包含 `suites/` / `puzzle.json` 的目录；不得在任何提示词、工具描述或反馈中泄露经典游戏名（保持 `game1..game19` 中性代号）。
- **禁止工具作弊**：若未关闭 Claude Code / Codex 的内置 Shell、文件读写、代码执行、Web 搜索等工具，Agent 可能写求解脚本或读取本地文件，视为评测失效。
- **禁止破坏原榜单数据**：写入 CLI 成绩后不得覆盖已有 `PGB` 同名模型成绩，也不得破坏现有 `tests/` 测试用例与旧静态数据导出兼容性。
- **禁止 Token 口径偏差**：不得重复累加 Claude Code 同 `message.id` 多行记录的 `usage`，也不得对 Codex 已含缓存的 `input_tokens` 二次相加 `cached_input_tokens`。
- **禁止违规手段**：不修改官方 CLI 二进制、不搭本地 HTTP 代理拦截流量、不读取/提取 OAuth Token、不绕过官方限额。

---

## 3. 约束条件（Constraints）

- **目录边界**：
  - 所有新增 CLI 封装、MCP Server、日志提取、侧车录屏与调度代码必须位于 `cli/` 内。
  - `cli/` 之外的改动严格限定在**榜单读/聚合/展示层**（`src/puregamebench/storage/db.py`、`src/puregamebench/storage/exporter.py`、`src/puregamebench/cli.py`、`src/puregamebench/display/tui.py`、`web/src/` 及构建产物 `web/dist/`、以及对应单元测试与 `README.md` 文档更新）。
- **依赖边界**：不向 `pyproject.toml` 添加任何新依赖（项目 `.venv` 未安装 `mcp` SDK，MCP Stdio 协议采用纯 Python 标准库 JSON-RPC 2.0 实现）。
- **本机已验证 CLI 版本**：`claude` `2.1.348`、`codex-cli` `0.178.0`。
- **测试边界**：离线测试使用 mock / fake CLI 可执行脚本覆盖全流程；在线仅允许最小命令校验（如单次极简连通性/单步验证）确认 `claude` 与 `codex` 命令参数及日志提取无误，严禁执行完整套题或整款游戏全量评测。

---

## 4. 方案对比与选型（Approaches）

### 4.1 评测封装架构

| 方案 | 核心机制 | 优点 | 缺点 / 排除原因 |
| :--- | :--- | :--- | :--- |
| **架构 1（已选）**：单关隔离 Stdio MCP + 侧车状态录屏 + 复用现有看板与存储 | 每关起独立空目录与 CLI 子进程，由 CLI 通过 stdio 拉起纯 Python 零依赖 `game_mcp_server.py`；MCP 实时将权威 `frames`/`snapshot`/`terminal` 写侧车并桥接 `EventBus`；关尾融合原生 CLI JSONL 日志落盘。 | 零新增依赖；真正每关独立进程隔离；超时强杀后仍保真实终盘与 3D 帧；无缝复用 `TUI`/`Web`/`--resume`。 | 需维护侧车事件流与原生 CLI 日志的对齐逻辑（约 8–10 个高内聚模块，全部在 `cli/` 内）。 |
| **架构 2（否决）**：极简无看板封装 + 关尾按 CLI 日志离线重放 | 不接入 `EventBus`/TUI/Web，MCP 不录帧；关尾解析 CLI 日志里的工具调用在父进程重新实例化游戏重放。 | 代码量最少。 | 长跑 180 关无可视化进度；超时被杀或日志截断时重放状态与真实时刻易漂移。 |
| **架构 3（否决）**：父进程常驻 Streamable HTTP MCP 守护进程 | 父进程监听本地 HTTP 端口按 `attempt_id` 路由内存 `GameInstance`。 | 省去跨进程侧车同步。 | 违背每关独立游戏进程强隔离目标；增加本地端口生命周期管理及不同 CLI 对 Streamable HTTP 超时重连的不确定性。 |

### 4.2 数据库与榜单共存策略

| 方案 | 做法 | 决策 |
| :--- | :--- | :--- |
| **选择 A（已选）**：`model` 与 `thinking` 保持原样，仅以 `llm_type` 映射 `Agent`，并扩展榜单读/展层 | 写入 `llm_type="claude_code_cli"`（Agent=`Claude`）/ `"codex_cli"`（Agent=`Codex`），原 3 种 API 协议（`openai_completion` / `anthropic_message` / `openai_response` 及其他历史值）统一映射为 `PGB`；榜单去重键升级为 `(model, thinking, agent, game_id)`，终端与 Web 榜单新增 `Agent` 列与筛选。 | **采用**：同模型多 Agent 同榜公平对比，零覆盖风险，自动复用 `config.yaml` 价格表，且原 `PGB` 历史数据行为 100% 不变。 |
| **选择 B（否决）**：绝对不动 `src/` 与 `web/`，仅在 `cli/` 里另写榜单查看器 | 数据库写入同 `model`/`thinking`，原 `pgb leaderboard` 仍按 `(model, thinking, game_id)` 覆盖。 | **排除**：会导致原版 `pgb leaderboard show/build` 静默覆盖同模型成绩，体验割裂。 |

---

## 5. 详细架构设计

### 5.1 目录结构（`cli/`）

```text
cli/
├── run_cli.py                         # 顶层可执行入口（自动注入 src/ 与 cli/ 到 sys.path）
├── puregamebench_cli/
│   ├── __init__.py
│   ├── cli.py                         # argparse 子命令：run / doctor
│   ├── models.py                      # CliTarget、后端常量（LLM_TYPE_* / AGENT_*）、effort 校验
│   ├── mcp_server.py                  # 纯 Python 标准库 Stdio MCP Server（可 python -m 独立启动）
│   ├── sidecar.py                     # 侧车事件 JSONL 写入器（MCP 侧）与实时轮询桥接器（父进程侧）
│   ├── prompt.py                      # benchmark.md 极简系统提示词 & 任务提示词拼装
│   ├── reconciler.py                  # CLI 日志与 MCP 侧车对齐融合 -> replay JSON + raw log JSONL
│   ├── runner.py                      # 单关生命周期监管（隔离目录、进程超时、终态宽限关闭、计分落盘）
│   ├── orchestrator.py                # 单实例串行调度器（复刻原 Orchestrator 生命周期与 --resume，无并发）
│   └── backends/
│       ├── __init__.py
│       ├── base.py                    # CliBackend 协议、ParsedCliTurn、ParsedCliSession 数据结构
│       ├── claude_code.py             # Claude Code 启动命令构建 + stream-json / session JSONL 解析
│       └── codex.py                   # Codex 启动命令构建 + exec --json / rollout JSONL 解析
└── tests/
    ├── test_mcp_server.py             # 协议握手、19 游戏工具封装、预算与终态拦截
    ├── test_backends_parsers.py       # Claude Code 与 Codex 日志解析、去重、Token 口径测试
    ├── test_reconciler.py             # 侧车与 CLI 日志对齐、降级回退、Replay/Log 格式契约测试
    ├── test_runner_and_orchestrator.py# Fake CLI 端到端隔离运行、超时/中断、落库与 --resume 测试
    └── test_leaderboard_agent.py      # PGB / Claude / Codex 同模型共存、去重、导出测试
```

### 5.2 数据流与进程隔离拓扑

```mermaid
flowchart LR
    U["用户命令<br/>python cli/run_cli.py run"] --> O["CliOrchestrator<br/>(复用 EventBus / TUI / Web / BenchmarkDB)"]
    O --> R["run_cli_level<br/>(每关独立临时沙箱)"]
    R -->|"stdin 任务提示词<br/>cwd=<sandbox>/work (空目录)"| CLI["官方 CLI 子进程<br/>claude -p / codex exec"]
    CLI <-->|"MCP Stdio JSON-RPC 2.0"| MCP["独立游戏 MCP 子进程<br/>puregamebench_cli.mcp_server"]
    MCP -->|"读取 0o600 私有单关 JSON<br/>(位于 <sandbox>/private/)"| GI["GameInstance<br/>+ 强制 LevelLimits"]
    MCP -->|"flush+fsync 写入帧与终态"| SC["<sandbox>/private/sidecar.jsonl"]
    SC -.->|"实时 tail 推送 frame_emitted"| O
    CLI -->|"原生会话日志"| LOG["~/.claude/projects/.../*.jsonl<br/>~/.codex/sessions/.../*.jsonl"]
    SC --> REC["Reconciler 融合对齐"]
    LOG --> REC
    REC -->|"write_replay_atomic"| RP["data/replays/<attempt_id>.json"]
    REC -->|"RawTrajectoryWriter"| TL["data/logs/<attempt_id>.jsonl"]
    REC -->|"db.record_attempt"| DB["data/benchmark.db"]
```

**沙箱目录隔离（每关新建、结束后清理临时沙箱）**：

```text
<tempdir>/pgb-cli-<attempt_id>/
├── work/                    # 传给 CLI 的唯一 cwd：完全为空，无 .git、无 CLAUDE.md/AGENTS.md
└── private/                 # 权限 0o700，仅父进程与 MCP 进程通过绝对路径/环境变量访问
    ├── benchmark.md         # 极简系统提示词文件
    ├── game-mcp.json        # Claude Code 的 --mcp-config 文件
    ├── puzzle.json          # 0o600 单关序列化 PuzzleSpec（含隐藏态游戏所需 payload/witness，绝不暴露给 work/）
    ├── sidecar.jsonl        # MCP 权威操作日志（initial_snapshot + 每次 tool_call 帧/状态 + final_snapshot）
    ├── cli_stdout.jsonl     # CLI stdout 原始流备份（stream-json / exec --json）
    └── cli_stderr.log       # CLI stderr 原始输出（用于排错诊断）
```

> **安全说明（已查证 19 款游戏实现）**：`guess`、`blackbox`、`minesweeper` 三款隐藏态游戏的 `create_instance(puzzle)` 会读取 `puzzle.witness` 中的 `secret_code` / `atoms` / `mines`，因此 MCP Server 必须拿到完整单关 `PuzzleSpec`。通过**禁光 CLI 全部内置 Shell/文件工具** + **空 `work/` 工作目录** + **`puzzle.json` 放 `private/` 目录并仅通过 MCP 子进程环境变量 `PGB_CLI_PUZZLE_FILE` 传递**，实现进程与目录级双重防泄漏。

---

### 5.3 统一系统提示词与任务提示词

**极简系统提示词（`benchmark.md`）**：

- **Claude Code**（已有 `--tools ""` + `--strict-mcp-config` 硬白名单，保持原样两行）：
  ```text
  Solve the given puzzle using the provided game tools.
  Follow the game rules and submit a valid solution.
  ```
- **Codex**（无硬工具白名单，在相同两行基础上按用户要求明确禁止搜索及一切非游戏工具）：
  ```text
  Solve the given puzzle using the provided game tools.
  Follow the game rules and submit a valid solution.
  Do not use web search, file search, shell commands, solver scripts/loops, or any non-game tools. Use only direct calls to the provided game tools.
  ```

**任务提示词（通过 stdin 传入，避免命令行参数长度限制）**：

由三段拼接而成：

1. `instance.system_prompt()`（原有游戏规则、坐标系、步数/工具上限说明，保持 `game1..game19` 中性代号不变）
2. `instance.initial_message()`（当前关卡初始棋盘与剩余配额）
3. 简短中性工具协议补充（2–3 行，不泄露任何游戏名）：
   - 明确指出当前 MCP 服务（server 名 `game`）提供的工具列表（与规则中的工具名一一对应，提示客户端可能带 `mcp__game__` 前缀）；
   - 明确要求：一旦工具返回 `[GAME_TERMINAL: ...]`（无论 `SOLVED` 还是耗尽/失败），立即停止继续调用工具并给出简短结束语。

---

### 5.4 纯 Python Stdio MCP Server（`mcp_server.py`）

采用标准库实现 MCP Stdio JSON-RPC 2.0 协议（按规范使用换行分隔 JSON，每条响应单行输出到 `stdout` 并 `flush()`，所有诊断日志只写 `stderr`）：

1. **支持方法**：
   - `initialize`：返回协议版本（回显客户端支持的 `protocolVersion`，默认 `2024-11-05`）、`capabilities: {"tools": {}}` 与 `serverInfo: {"name": "puregamebench-game", "version": "1.0.0"}`。
   - `notifications/initialized` / `notifications/cancelled`：静默确认（不回响应）。
   - `ping`：返回 `{}`。
   - `tools/list`：将 `instance.tools()` 原样映射为 MCP `Tool` 列表（`name`、`description`、`inputSchema = t["parameters"]`）。
   - `tools/call`：
     - 解析 `params.name` 与 `params.arguments`（兼容 dict 或 JSON 字符串）。
     - **终态锁**：若本关已进入 `terminal is not None`，直接返回文本 `"Attempt has already ended (<terminal>). Stop now and do not call further tools."`（`isError: false`），不修改游戏状态、不增加 `tool_calls_used`、不写新步记录。
     - **严格复刻 `core/runner.py` 预算与终态优先级**：
       - `tool_calls_used += 1`
       - 构造 `StepBudget(remaining_steps=max(0, limits.max_steps - steps_in_chance), remaining_calls=max(0, limits.max_tool_calls - tool_calls_used), max_batch_size=limits.max_batch_size)`
       - 调用 `outcome = instance.apply_tool_call(name, args, budget)`
       - 按 `runner.py` 相同规则更新 `steps_in_chance`、`total_steps`、`chances_used`、`extra_metrics`，按相同 `_terminal_priority` 计算 `terminal`（`SOLVED` 优先于 `OUT_OF_STEPS` / `OUT_OF_CALLS` 等）。
     - **权威侧车落盘**：每次执行后立即向 `sidecar.jsonl` 写入一条 `type="tool_call"` JSON（含单调序号 `call_seq`、时间戳 `t_mono_ms`、`tool_name`、`input`、`valid`、`steps_delta`、`steps_in_chance`、`total_steps`、`tool_calls_used`、`chances_used`、`chance_reset`、`terminal`、`action_label`、`feedback`、`frames`、`snapshot`、`ascii`、`rich_markup`、`extra_metrics`）并 `flush() + os.fsync()`。
     - 若触发终态，同步写入一条 `type="final"` 记录（含 `final_snapshot = instance.snapshot(reveal_secret=True)`、`secret_truth = instance.public_secret_truth()`、汇总统计），并在返回给 Agent 的 MCP 文本末尾附一行：`\n[GAME_TERMINAL: <terminal.value>] The attempt has ended. Stop calling tools and finish immediately.`。
2. **启动初始化记录**：`mcp_server.py` 启动加载 `GameInstance` 后立刻写入 `type="init"` 到 `sidecar.jsonl`（含 `initial_snapshot`、`initial_ascii`、`initial_rich`、`tools`），保证即使 Agent 零次调用工具就退出也能生成完整回放。

---

### 5.5 官方 CLI 后端适配与最小化隔离命令

#### 5.5.1 Claude Code 后端（`llm_type="claude_code_cli"`，`Agent="Claude"`）

- **MCP 配置文件（`private/game-mcp.json`）**：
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
- **启动命令**：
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
  任务提示词通过 `stdin` 管道输入，子进程 `cwd = <sandbox>/work`。
- **关键实测细节与防御点（实施时用最小命令校验确认）**：
  1. **绝不传 `--bare`**：`claude 2.1.348` 的 `--bare` 明确禁用 OAuth 登录（仅允许 `ANTHROPIC_API_KEY`），不传 `--bare` 可保留官方订阅登录，同时用 `--setting-sources ""` + `--disable-slash-commands` + `--tools ""` + `--strict-mcp-config` + 空 `cwd` 达到同等纯净隔离（且避免 `--safe-mode` 误伤 `--mcp-config` 的风险）。
  2. **`--effort` 跨后端自动映射**：`claude 2.1.348` 支持 `low | medium | high | xhigh | max`；遇到 `minimal` 自动映射为 `low`，遇到 `none` 省略 `--effort`，其余原样透传；`runs.thinking` 保留用户请求的逻辑档位（如 `"max"`），实际下发档位记入 `extra_metrics["cli_applied_effort"]`。
  3. **`--system-prompt-file` 实测确认**：在 `claude --help` 中 `--bare` 说明提及 `--system-prompt[-file]`，但主选项表只显式列出 `--system-prompt`。最小命令校验阶段须实测确认 `claude 2.1.348` 是否直接接受 `--system-prompt-file`；若该版本 CLI 报错不识别该参数，则需记录并在 `doctor` 中明确检测（设计上优先按用户指定使用 `--system-prompt-file`）。
  4. **非交互权限放行**：通过 `--allowedTools "mcp__game__*"` 与 `--permission-prompts none` 仅自动放行游戏 MCP 工具，其他任何意外触发的权限请求直接拒绝，无需 `--dangerously-skip-permissions`（最小命令校验确认 MCP 工具无需人工审批即可调用；若 `claude` 要求 `--permission-mode bypassPermissions` 才能放行 MCP，则仅在 `--tools ""` + `--strict-mcp-config` 锁死工具集的条件下启用）。
  5. **会话日志定位**：不传 `--no-session-persistence`，以 `--session-id <attempt_uuid>` 固定会话 UUID；结束后优先按 `~/.claude/projects/<encoded-work-dir>/<attempt_uuid>.jsonl`（并辅以 `~/.claude/projects/*/<attempt_uuid>.jsonl` 精确 UUID 兜底查找）定位本关专属 JSONL，同时保留 `stream-json` stdout 作为次级回退源。
- **日志解析与 Token 口径（已实测本地真实日志验证）**：
  - Claude Code 会把同一次 API 响应的 `thinking`、`text`、`tool_use` 分成多条 `type == "assistant"` JSONL 行，它们共享同一个 `message.id` 且重复携带同一份 `message.usage`。
  - 解析器**必须按 `message.id` 合并去重**（保持出现顺序合并 `content` 块，每条 `message.id` 只取最后一条非空 `usage`，绝不逐行累加）。
  - Token 换算与 `core/llm_client.py` 保持完全一致：
    - `cache_read_tokens = usage.cache_read_input_tokens or 0`
    - `cache_creation_tokens = usage.cache_creation_input_tokens or 0`
    - `input_tokens = (usage.input_tokens or 0) + cache_read_tokens + cache_creation_tokens`
    - `output_tokens = usage.output_tokens or 0`（已包含 `thinking_tokens`）
  - 推理摘要取合并后 `thinking` 块的 `thinking` 文本；文本响应取 `text` 块；工具调用取 `tool_use` 块并剥离 `mcp__game__` 前缀。

#### 5.5.2 Codex 后端（`llm_type="codex_cli"`，`Agent="Codex"`）

- **启动命令**：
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
  任务提示词通过 `stdin`（`-`）输入，子进程 `cwd = <work_dir>`。
- **关键实测细节与防御点（实施时用最小命令校验确认）**：
  1. **`--ignore-user-config` + `--ignore-rules`**：不加载 `~/.codex/config.toml`（隔绝用户原有全局 MCP、模型偏好、自定义指令），同时官方保证继续复用 `$CODEX_HOME` 认证状态，不提取也不修改登录凭据。
  2. **`--effort` 跨后端自动映射**：Codex `model_reasoning_effort` 支持 `none | minimal | low | medium | high | xhigh`（不支持 `max`）；沿用原 `llm_client.py` 惯例，将 `--effort max` 自动映射为 `xhigh` 下发给 Codex，同时 `runs.thinking` 保留逻辑档位 `"max"`，并将 `"xhigh"` 写入 `extra_metrics["cli_applied_effort"]`。
  3. **禁用全部内置非游戏工具与搜索**：不传 `--search`，传 `-c 'web_search="disabled"'`（最小命令校验阶段验证 `0.178.0` 是否接受该配置键，若不支持则自动省略），叠加全部 `stable=true` 的 Shell/浏览器/插件/记忆/多 Agent `--disable` 开关与 `benchmark.md` 显式禁止搜索指令，再由 `reconciler.py` 对原生日志做零容忍硬审计。
  4. **未信任目录 MCP 信任策略**：默认每关在全新零信任空目录 `<sandbox>/work/` 运行、不传 `--trust`；仅当最小命令实测确认 `codex 0.178.0` 拒绝在未信任临时目录拉起 `-c mcp_servers.game` 时，才回退为**单个专用可复用空工作目录**（与 `private/` 物理分离，每关运行前彻底清空内容；严禁触碰/复制 `$CODEX_HOME` 认证凭据）。
  5. **会话日志定位**：不传 `--ephemeral` 以保留 Codex 原生 rollout JSONL；解析 `codex exec --json` stdout 的 `thread.started` 事件拿到精确 `thread_id`，据此在 `~/.codex/sessions/YYYY/MM/DD/rollout-*-<thread_id>.jsonl` 唯一定位对应会话日志（不按时间猜文件，并发安全）。
- **日志解析与 Token 口径（已实测本地真实日志验证）**：
  - 从 rollout JSONL 按时间顺序提取：
    - `response_item`（`payload.type == "reasoning"`：收集 `summary` 文本作为 `reasoning_excerpt`；`message` + `role == "assistant"`：收集 `output_text`；`function_call` / `mcp_tool_call`：收集工具名与 JSON 参数，剥离 `mcp__game__` / `game.` 前缀）。
    - 用量事件：优先读取逐次响应的 `token_usage_record`（或 `event_msg` 中 `payload.type == "token_count"` 的 `info.last_token_usage`；并在结尾与 `info.total_token_usage` 交叉核验一致性，防重复计数）。
  - Token 换算与 `core/llm_client.py` OpenAI Responses 口径保持完全一致：
    - `input_tokens = usage.input_tokens or 0`（OpenAI Responses 已包含缓存命中部分）
    - `cache_read_tokens = usage.cached_input_tokens or 0`
    - `cache_creation_tokens = usage.cache_write_input_tokens or 0`
    - `output_tokens = usage.output_tokens or 0`（已包含 `reasoning_output_tokens`）
  - 缓存命中率统一按 `cache_read_tokens / input_tokens` 计算（与原 `PureGameBenchmark` 及 Web 榜单一致）。

---

### 5.6 侧车与原生日志融合（`reconciler.py`）

将 **CLI 原生会话轮次（LLM 视角）** 与 **MCP 侧车记录（权威游戏视角）** 对齐融合为与原 `PureGameBenchmark` 完全兼容的两份产物：

1. **计时起止边界与回放时间轴（与 `PGB` 公平对齐）**：
   - **计时零点 `t=0`**：锚定在 MCP 写入 `type="init"` 的单调时刻 `init_mono`（排除 2–5s CLI/MCP 冷启动开销；若 MCP 未启动即退出则退回子进程启动时刻 `proc_start_mono`）。
   - **终态截断**：`level_attempts.duration_ms`、`effective_duration_ms` 与 `replay.duration_ms` 同步截断到侧车记录终态的时刻 `terminal_mono - init_mono`（无侧车终态时取子进程结束时刻 `proc_end_mono - init_mono`）；完整子进程墙钟耗时记入 `extra_metrics["cli_wall_duration_ms"]` 供审计。
   - **终态后轮次处理**：终态后的纯文本收尾轮次及被 MCP 拒绝的多余工具调用，一律**从 `replay.turns[]` 剔除**，保留轮次的 `t_start_ms` / `t_llm_end_ms` / `t_end_ms` 均钳位在 `[0, duration_ms]` 内，确保 `timeSync.ts` 的 `max(turn.t_end_ms)` 与 `replay.duration_ms` 一致（3D 并排回放奖牌与榜单时长平局完全公平）；收尾轮次的真实 Token 消耗仍计入关卡总 Token 成本并完整保留在 `data/logs/<attempt_id>.jsonl`。
2. **对齐与非游戏工具零容忍审计**：
   - **工具白名单审计**：扫描 CLI 原生会话日志中的全部工具调用（包括 `tool_use`、`function_call`、`mcp_tool_call`、`web_search_call`、`local_shell_call` 等）；白名单仅允许归属 `game` MCP Server 且归一化名称在当前 `instance.tools()` 内的工具。
   - **违例硬判作废**：一旦检测到**任何非 `game` 工具调用**，无论侧车是否已 `SOLVED`，一律强制判作废：`passed = False`、`score = 0.0`、`terminal_reason = TerminalReason.FAILED_FINAL_ATTEMPT`（复用既有终态枚举，零改动 `core/protocol.py`），并写入 `extra_metrics["policy_violation"] = True` 与 `extra_metrics["disallowed_tools"] = [...]`。
   - **正常对齐路径**：将 CLI 解析出的每轮 `ParsedCliTurn`（含 `tool_calls`、`reasoning_excerpt`、`assistant_text_excerpt`、`input_tokens`、`cache_read_tokens`、`cache_creation_tokens`、`output_tokens`、`t_start_ms`、`t_llm_end_ms`）里的游戏工具调用，按调用顺序（并校验归一化工具名一致）依次绑定到 `sidecar.jsonl` 的 `tool_call` 记录，拿到权威的 `frames`、`valid`、`steps_delta`、`chance_reset`、`terminal`、`action_label`、`result` 与 `t_end_ms`。
   - **降级回退路径（超时强杀 / 进程异常 / 日志缺失）**：若 CLI 日志不完整或未能定位文件，直接以 `sidecar.jsonl` 为准生成每步单轮 `turns[]`，并尽可能从 `cli_stdout.jsonl` 抢救已输出的累计 Token 用量，确保**每一关尝试必定产出合法的 3D `replay` 与数据库记录**，不丢数据。
3. **终态判定优先级**：
   - 若日志审计触发非游戏工具违例 -> `TerminalReason.FAILED_FINAL_ATTEMPT`（`passed = False`，优先覆盖 `SOLVED`）。
   - 否则若侧车已记录权威终态（`SOLVED` / `OUT_OF_STEPS` / `OUT_OF_CALLS` / `OUT_OF_CHANCES` / `DEADLOCK` / `FAILED_FINAL_ATTEMPT`）-> 直接采用（即使 CLI 随后在收尾阶段被宽限超时终止，已 `SOLVED` 仍判通过）。
   - 否则若 `stop_event` 被触发 -> `TerminalReason.INTERRUPTED`。
   - 否则若超过 `limits.max_duration_sec`（或冷启动超时）-> `TerminalReason.OUT_OF_TIME`。
   - 否则若 CLI 输出结构化错误信封（`ParsedCliSession.error_kind != "none"`，如 Claude `is_error: true`、Codex `turn.failed` / `error`、鉴权/限流/配额耗尽）**或**进程非零退出 -> 统一归类为可续跑的 `TerminalReason.API_ERROR`（即使进程退出码为 `0`）。
   - 否则（进程退出码 `0`、无任何结构化错误信封、且未达到任何游戏终态）-> `TerminalReason.EMPTY_RESPONSE_LIMIT`（写入 `extra_metrics["cli_premature_exit"] = True`）。
4. **产物格式契约**：
   - **`data/replays/<attempt_id>.json`**：通过现有 `write_replay_atomic` 原子落盘，字段集合与 `runner.py` L1085–L1114 完全一致（`schema_version: 1`、`initial_snapshot`、`final_snapshot`、`secret_truth`、`turns[]` 含 `frames[]` 与每轮 token/reasoning/timing、`extra_metrics` 含 `base_score` / `speed_bonus` / `speed_factor` / `effective_duration_ms` / `api_retry_overhead_ms: 0` / `cli_wall_duration_ms` / `cli_backend` / `cli_applied_effort` / `cli_session_id` / `cli_reported_model` / `cache_hit_rate` / 可选 `policy_violation` 与 `disallowed_tools`）。
   - **`data/logs/<attempt_id>.jsonl`**：通过现有 `RawTrajectoryWriter` 写入：
     - 首条 `record_type="cli_session"`：记录后端类型、CLI 版本、命令行参数（脱敏）、`session_id` / `thread_id`、原会话日志路径、实际应用 effort 与结构化错误/违例摘要。
     - 每轮一条 `record_type="turn"`：结构与原 `RawTrajectoryWriter.log_turn` 兼容（`turn`、`truncated_turns: 0`、`request: {messages, tools}` 重建自任务提示词与累积工具交互、`response: {tool_calls, text, reasoning_excerpt, stop_reason, input_tokens, output_tokens, cache_read_tokens, cache_creation_tokens, raw_assistant_message}`），完整保留包含终态后收尾轮次在内的全部对话审计轨迹。
   - **持久化顺序不变**：先 `write_replay_atomic` 再 `db.record_attempt`，与 `runner.py` 保持一致的崩溃安全边界。

---

### 5.7 单关监管与单实例串行调度（`runner.py` & `orchestrator.py`）

- **单关监管（`run_cli_level`）**：
  1. 创建独立沙箱目录（`work/` + `private/`），写入 `benchmark.md`、`puzzle.json`（`0o600`）、`game-mcp.json`（Claude）。
  2. 发布 `level_started` 到 `EventBus`（含 `snapshot`、`ascii`、`rich_markup`）。
  3. 启动后台 `SidecarTailer` 线程，监听 `private/sidecar.jsonl`，每出现一条 `tool_call` 即刻向 `EventBus` 发布 `frame_emitted`（驱动实时 TUI 棋盘与 Web Live Arena 动画！），并一旦监测到 `type="final"` 记录就记录 `terminal_mono`。
  4. 启动 CLI 子进程（独立进程组 `start_new_session=True`，便于超时或 `Ctrl+C` 时 `os.killpg` 干净清理 CLI 及其 MCP 子进程，绝不留僵尸进程）。
  5. 监管循环检查四类停止条件：
     - `stop_event.is_set()` -> 终止进程组；
     - 超过冷启动看门狗上限（默认 45s）仍未收到侧车 `type="init"` -> 终止进程组；
     - 收到 `init_mono` 后 `now >= init_mono + limits.max_duration_sec`（且整体不超过 `proc_start_mono + 45 + limits.max_duration_sec` 硬兜底）且尚未出现终态 -> 终止进程组；
     - `terminal_mono` 已出现且超过宽限期（默认 15s）CLI 仍未自行退出 -> 温和 `SIGTERM`（再等 3s 若未退出则 `SIGKILL`），防止 Agent 在游戏结束后无限废话或卡死。
  6. 进程结束后，等待 `SidecarTailer` 刷完，调用 `reconciler` 合并日志与侧车，按 `compute_level_score(puzzle.tier, passed, effective_duration_ms, max_duration_sec=limits.max_duration_sec)` 计分，先写 `replay` 与 `log`，再写 `db.record_attempt`，发布 `level_finished`，最后清理临时沙箱目录（可选 `--keep-sandbox` 调试保留）。
- **批调度、单实例串行、熔断与断点续跑（`CliOrchestrator`）**：
  - **严格单实例串行（无并发）**：完全取消并发调度（不提供 `--concurrency` / `--level-workers`，不启多进程/多线程并发池）。无论单目标还是多目标 `--targets`，整个评测过程任意时刻**至多仅运行 1 个 CLI 子进程**（`claude` 与 `codex` 均严格单实例逐关串行执行，杜绝官方账号并发限流与日志/资源竞争）。
  - 复刻原 `Orchestrator` 的批/运行/槽位事件生命周期（`batch_started`、`slot_assigned`、`model_started`、`model_finished`、`batch_finished`），在单槽模式下完整复用 `TUI` / `WebLiveServer` / `HeadlessDisplay`。
  - **配额 / 鉴权 / 连续异常熔断**：为每个目标独立跟踪错误状态；一旦检测到明确账号配额耗尽（`quota_exhausted`）或鉴权失效（`auth_failed`），或连续 `API_ERROR` 达到 `--max-consecutive-errors`（默认 `3`，传 `0` 禁用计数熔断），**立即熔断并停止该目标的后续关卡**（多目标场景下继续顺序执行下一目标），并在退出摘要打印原因与精确的 `--resume <batch_id>` 恢复命令。
  - 支持 `--resume <batch_id>`：按 `(game_id, model, thinking, agent, level_id)` 跳过已完成关卡，仅重跑缺失或 `api_error` / `interrupted` 的关卡。

---

### 5.8 CLI 命令界面（`cli/run_cli.py`）

提供两个子命令，参数风格尽量贴近现有 `pgb`：

1. **运行评测（`run`）**：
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
   - `--targets`：支持 1 到多个目标，格式 `<backend>:<model>[@<effort>]`（如 `claude:claude-opus-5-5`、`codex:gpt-6.2-sol@high`；`<backend>` 支持 `claude`/`cc`、`codex`/`cx`）。
   - **关于 `model` 名与 `--resume` 的确定性**：`--targets` 中指定的 `<model>` 直接作为写入 `runs.model` 的名称（与 `config.yaml` 及原榜单模型名对齐，保证 `--resume` 在运行前就能确定匹配键）；CLI 会话日志实际回报的模型 ID 同步记录在 `extra_metrics["cli_reported_model"]` 供审计核对。
   - 其余筛选与运行参数复用原 `pgb run` 习惯：`--effort`（默认 `max`，写入 `runs.thinking` 并按后端自动映射下发）、`--suite official|custom`、`--games`、`--tier`、`--levels`、`--game-opt`、`--data-dir`、`--resume <batch_id>`、`--display none|tui|web|tui,web`、`--port`、`--max-consecutive-errors`（默认 `3`，`0` 禁用连续错误熔断）、`--summary-json`、`--keep-sandbox`（无并发参数，全局单实例串行）。
2. **环境体检（`doctor`）**：
   ```bash
   .venv/bin/python cli/run_cli.py doctor
   ```
   - 零 Token 检查本地 `claude` 与 `codex` 可执行文件路径、版本、所需隔离参数存在性、`PureGameBenchmark` 包与官方便套题可用性，输出逐项状态。

---

### 5.9 榜单读/展层 `Agent` 扩展（`src/` 与 `web/` 最小向后兼容改动）

**Agent 映射函数（单一真相源）**：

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

规则核验：原有 3 种协议（`openai_completion`、`anthropic_message`、`openai_response`）及任何历史/空值全部映射为 **`PGB`**；`claude_code_cli` -> **`Claude`**；`codex_cli` -> **`Codex`**。

**改动范围（严格限于读/聚合/展示，不动评测核心与数据库 Schema 版本）**：

1. **`src/puregamebench/storage/db.py`**：
   - 新增 `agent_label_for_llm_type` 辅助函数。
   - `_aggregate_leaderboard_cohort`：
     - 去重键改为 `(run["model"], run["thinking"], agent, gid)`；
     - 聚合键改为 `(run["model"], run["thinking"], agent)`；
     - 输出 entry 新增 `"agent": agent` 与 `"llm_type": representative_llm_type`；
     - `_rank_leaderboard_entries` 平局兜底排序键增加 `e.get("agent", "PGB")`。
   - `query_all_runs`：新增可选过滤参数 `llm_type: str | None = None`（默认 `None`，兼容全部旧调用）。
   - `get_completed_levels_with_agent(batch_id)`（或给 `get_completed_levels` 增加可选 `include_agent: bool = False`，默认 `False` 维持原 4 元组返回签名，不破坏现有任何测试）。
2. **`src/puregamebench/storage/exporter.py`**：
   - `_aggregate_custom_suites`：聚合与去重键升级为 `(model, thinking, agent)`，输出附带 `"agent"`。
   - `runs_out` 与 `attempts_index` 均附加 `"agent": agent_label_for_llm_type(llm_type)`（`attempts_index` 同时补上 `"llm_type"`）。
3. **`src/puregamebench/cli.py`**：
   - `_aggregate_runs_leaderboard`：聚合与去重键升级为 `(model, thinking, agent)`，输出附带 `"agent"`。
   - `_cmd_leaderboard_show`：历史运行列表与汇总表透传并显示 `agent`（如 `PGB` / `Claude` / `Codex`）。
4. **`src/puregamebench/display/tui.py`**：
   - `render_podium_ascii`：新增紧凑 `Agent` 列（宽度 6，如 `PGB` / `Claude` / `Codex`；为兼容既有仅传 `model`/`thinking` 的测试，若传入条目未显式提供 `agent`/`llm_type` 则默认视作 `PGB`，并核对更新对应展示断言）。
5. **`web/src/`**（并重新构建 `web/dist/`）：
   - `types.ts`：`RunRecord`、`LeaderboardEntry`、`RankedModel`、`AttemptIndexEntry` 新增可选 `agent?: string`（`AttemptIndexEntry` 新增 `llm_type?: string`）；新增工具函数 `agentLabel(llmType?: string, agent?: string): "PGB" | "Claude" | "Codex"` 保证旧版 `index.json` 自动回退为 `"PGB"`。
   - `LeaderboardPage.ts`：前端 `aggregateRunsFrontend` 去重/聚合键升级为 `${r.model}\0${r.thinking}\0${agent}\0${r.game_id}`；顶部筛选栏新增 `Agent` 下拉框（`All Agents` / `PGB` / `Claude` / `Codex`）。
   - `rankingTable.ts`：聚合主榜与历史运行表新增 `Agent` 列/徽章（`PGB` / `Claude` / `Codex` 区分色块）。
   - `efficiencyChart.ts`、`ParallelReplayPage.ts`、`RunDetailPage.ts`、`paneHud.ts`：在模型标签、图表提示、并排 3D 回放选择器与 HUD 中显示 `Agent` 徽章，支持直观对比同模型 `PGB` vs `Claude` vs `Codex`。

---

## 6. 测试与验证计划

1. **离线自动化测试（无任何外部 API / CLI Token 消耗）**：
   - 跑通全部原有 `pytest`（确认零回归）与 `web` 前端 `npm test` / `npm run build`。
   - 新增 `cli/tests/` 单元测试与集成测试：
     - MCP Stdio 协议与全部 19 款游戏工具 schema/调用/预算/终态锁测试；
     - Claude Code（`message.id` 去重、Anthropic Token 公式）与 Codex（`token_usage_record` / `token_count`、OpenAI Token 公式）日志解析与边界测试；
     - Reconciler 对齐、终态后多余调用拦截、超时强杀降级回退、`replay` 与 `raw log` 契约校验；
     - Fake CLI 可执行脚本端到端运行测试（验证空 `cwd`、隔离参数、`EventBus` 实时帧、SQLite 落盘、`--resume`、多 Agent 同模型共存与静态站导出）。
2. **最小在线命令验证（严格遵守不跑完整 benchmark 约束）**：
   - 运行 `python cli/run_cli.py doctor` 检查本机 `claude` 与 `codex` 环境；
   - 分别对 `claude` 与 `codex` 各执行 **1 关最简验证**（如 `guess-easy-01` 或 `sokoban-easy-01` 单关，验证参数合法、MCP 握手成功、工具调用正常执行、未调用任何非游戏工具、成功定位并解析原生会话日志写出 `logs` / `replay` / DB 记录），随后清理测试残留或交由用户查验。**严禁运行整套或批量 benchmark**。
3. **文档同步**：实现完成后检查并更新 `README.md` 中的 CLI 评测模式说明与榜单 `Agent` 列说明。

---

## 7. 我代为敲定的默认工程决策（My Calls）与留给实施阶段的细节

**以下工程细节由我代为敲定（如有异议可在审批时指出修改）**：

1. **结构化错误包优先判 `API_ERROR`**：即便 CLI 以 `exit 0` 退出，只要输出结构化错误信封（Claude `is_error: true`、Codex `turn.failed` / `error` / 限流与配额文案）且未达游戏终态，一律判可 `--resume` 的 `API_ERROR` 而非永久失败 `EMPTY_RESPONSE_LIMIT`。
2. **违例硬判复用 `TerminalReason.FAILED_FINAL_ATTEMPT`**：检测到非游戏工具调用时，配合 `passed=False`、`score=0.0` 与 `extra_metrics["policy_violation"]=True` / `disallowed_tools` 落盘，零改动 `core/protocol.py`。
3. **MCP 冷启动看门狗 45s**：关卡有效 `max_duration_sec` 从 MCP `init` 起算，但另设 45s 冷启动上限防止子进程握手卡死。
4. **Codex 禁用开关全量加固**：在原 18 个 `--disable` 基础上补齐 `codex features list` 其余 `stable=true` 相关项（`shell_snapshot`、`unified_exec_tty`、`in_app_browser`、`in_app_local_automation`、`remote_plugin`、`browser_use_*`、`plugin_sharing`）及 `-c 'web_search="disabled"'`（最小实测校验兼容性）。

**留给实施阶段决定的工程细节（Left to Builder）**：

- `cli/puregamebench_cli/` 内部辅助类拆分与日志/错误提示细节；
- Web 端 `Agent` 徽章的具体 CSS 配色样式（延续现有暗色主题 pill 风格）；
- `SidecarTailer` 的文件轮询间隔（建议 100–200ms）与子进程优雅退出信号时序微调；
- `cli/tests/` 的 fixture 组织方式。
