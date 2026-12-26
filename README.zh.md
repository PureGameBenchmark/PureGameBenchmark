# PureGameBenchmark (`pgb`)

面向大语言模型（LLM）推理能力与效率的双版本评测基准，内置 **22 款纯 Python 零外部编译依赖游戏引擎**：
- **v2 — WitnessBench 范式（`--ver 2`，CLI 默认）**：基于 **66 道最难关卡**（每款游戏取最难 Top-3 `hard`；12 核心 = 36 关 + 10 opt-in = 30 关，旁路基准 `suites/official/v2_ref_steps.json`），采用半隐式规则发现适配器、无历史单轮反思循环（`tools=None`、`<meta>` + `RuleStore` + `<plan>`）、统一常数预算（`300` 原子步/关、`150` 反思/局、`16` 步/计划、取消单关墙钟上限、连续 `5` 次无效中止）与严格 **OAE `0–100` 评分**（12 核心算术均值，支持 `--seeds N` 多种子均值±样本标准差，禁用 `--eco`）。
- **v1 — 经典多轮模式（`--ver 1`，兼容与 `cli/` 默认）**：完整规则纯文本 + Tool Use，基于不可篡改的 `official v1.3` 标准题库（22 款 × 15 题 = 330 题；`rules_version = 2.0` 缺省评测 12 核心 = 180 题，满分 **450** = 基础分 360 + 速度分 90；10 opt-in 合计满分 **825.0**）。

双版本存储隔离约定：

| 产物 | `--ver 1` | `--ver 2`（CLI 默认） |
| :--- | :--- | :--- |
| SQLite 数据库 | `data/benchmark.db` | `data/benchmark_v2.db` |
| 静态站点 | `data/site/` | `data/site/v2/` |
| 原始日志与 3D 回放 | `data/logs/`、`data/replays/` | 共享目录（v2 使用 `v2_<uuid>` 前缀） |

> `run.py` 固定转发 `--ver 1`；`pgb db import-legacy` 与 `pgb leaderboard show --suite legacy` 固定路由至 v1 `data/benchmark.db`；`cli/`（`PureGameBenchmarkCli`）保持 v1 默认行为不变。

---

## 核心特性

- **22 款纯 Python 游戏引擎**：涵盖原有 3 款（结构力学/魔方/推箱子）、经典 5 款（空当接龙/华容道/扫雷/数独/零浮点 `Q(sqrt(2))` 七巧板）、8 款 SGT 经典数理逻辑谜题、Phase 5 新增的 3 款可选谜题（数和/阴阳/3D 离散体素轨道）以及 Phase 6 新增的 3 款可选谜题（滑块拼装/8×8 轴锁滑块逃脱/动态词块规则操控），除 `bridge_lab` 使用 `numpy` 加速有限元求解（含纯标准库回退）外全部仅依赖 Python 标准库实现，零自定义 C/WASM 编译负担。
- **双题库严格隔离**：
  - **`official v1.3` 公开题库**：已冻结 22 款 × 15 题 = **330 题**（`easy/medium/hard` 各 5 题），带 SHA-256 清单锁与精确 `witness` 检验（原有 19 个 `v1.2` 题库文件字节级零改动），不同题库版本、规则版本与哈希队列严格隔离计分。`v2.0` 缺省/`--games all` 仅运行 **12 款核心游戏（180 题）**，10 款 opt-in 游戏（`atomix`、`baba_is_you`、`bridges`、`dominosa`、`flip`、`kakuro`、`marble_run`、`rush_hour`、`sudoku`、`yinyang`）需通过 `--games` 显式指定。
  - **`custom` 随机私有题库**：按次调用 `pgb generate` 生成全新防刷题种子集（默认每档 5 题，支持 `--per-tier K` 自定义），支持原子替换与单调难度校验。
- **LLM 侧提示词去名化（`game1`–`game22`）**：为防止模型按名称匹配已知求解器，所有发往 LLM 的 `system_prompt`、`initial_message`、`tools` 描述与运行时反馈均隐藏真实游戏名、经典别名、`puzzle.id`、棋盘变体名（`pegs`）及嵌套内部字段（`bridge_lab` 递归剥离 `version`/`generatorVersion`），统一以 `GAME_PROMPT_CODES` 预生成的 **`game1`–`game22`** 标识（`game1`–`game19` 编号固定不变），同时完整保留规则、公式、坐标系与 Tool Schema。内部 `game_id`、CLI、DB、榜单与 3D 回放均保持不变。
- **512K 完整多轮上下文与推理控制**：默认保留完整历史对话复用 Prefix Cache；默认开启 **`thinking = max`**，多轮请求**不回传**历史 `thinking` / `reasoning_content`（完整思维链仅落盘至本地 `data/logs/` 原始 JSONL 审计日志）。输入逼近 512K 上限时，按完整 `(assistant, tool_result)` 回合原子裁剪最早轮次并合并单条截断声明，带滞回一次降至阈值的 75% 以下，避免逐回合反复截断导致 Prompt Cache 失效。
- **多模型实时对比、断流重试与断点续跑**：支持并发评测多模型（实时展示上限 3 路并发），提供 `none` / `tui` / `web` / `tui,web` 展示模式；内置瞬时 SSE 断流/过载自动重试（重试作废流与退避耗时不计入 `v2.0` 速度分）；支持 `--resume <BATCH_ID>` 断点续跑并自动恢复原批次保存的 `--games` / `--levels` 子集，中断时按共同完成关卡交集输出 `#1/#2/#3` 实时排名。
- **纯静态 3 路并行 3D 回放站点**：`pgb leaderboard build` 将本地 SQLite 数据导出为自包含静态站点（`data/site/`），严格剥离原始完整 `logs/` 对话消息，使用单 `WebGLRenderer` 分屏渲染最多 3 个模型的同题 3D 回放（按 `puzzle_hash` 匹配），支持 **Step Sync** 与全局空闲压缩 **Time Sync**。

---

## 22 款内置游戏一览（12 核心 + 10 Opt-In）

| Phase | Game ID | Prompt 代号 | 名称 | 核心考察能力 | 隐藏状态 | 唯一性 / 验证机制 |
| :---: | :--- | :---: | :--- | :--- | :---: | :--- |
| 1 | `bridge_lab` | `game1` | Bridge Lab | 连续参数结构力学设计与故障诊断修正 | 否 | 纯 Python 有限元分析器 `analyze_bridge()` |
| 1 | `cube` | `game2` | Rubik's Cube | 2×2 / 3×3 空间群论转动还原 | 否 | 2×2 精确 BFS / 3×3 逆序验证 |
| 1 | `sokoban` | `game3` | Sokoban | 空间状态规划与死锁规避 | 否 | 逆向拉箱 + A* 最少推数 + 声音级死锁检测 |
| 2 | `freecell` | `game4` | FreeCell | 确定性长程调度与超移动 | 否 | 启发式状态搜索校验可解性 |
| 2 | `klotski` | `game5` | Klotski | 5×4 华容道滑块最短路搜索 | 否 | 形状规范化多源逆向 BFS 最优步数分档 |
| 2 | `minesweeper` | `game6` | Minesweeper | 概率集合推导与无猜扫雷 | **是** | 子集消元 + 耦合分量纯逻辑可解验证 |
| 2 | `sudoku`（opt-in） | `game7` | Sudoku | 约束传播与人类逻辑分级 | 否 | DLX 精确覆盖唯一解 + 人类技巧分级 |
| 2 | `tangram` | `game8` | Tangram | 精确 `Q(sqrt(2))` 离散二维几何拼接 | 否 | 零浮点有理数多边形交叠与并集面积校验 |
| 3 | `blackbox` | `game9` | Black Box | 主动激光实验设计与因果反演 | **是** | 激光物理全端口指纹与观测等价性判定 |
| 3 | `bridges`（opt-in） | `game10` | Bridges | 全局连通图约束推导（数桥） | 否 | 位掩码交叉检测 + 约束传播唯一解校验 |
| 3 | `dominosa`（opt-in） | `game11` | Dominosa | 离散局部邻接与精确覆盖 | 否 | DLX 精确覆盖唯一解校验 |
| 3 | `guess` | `game12` | Guess | Mastermind 信息增益与假设消元 | **是** | 精确计数评分 + 加盐指纹防泄漏 |
| 3 | `loopy` | `game13` | Loopy | Slitherlink 单闭环拓扑推理 | 否 | 对角偶界 + 早闭环剪枝约束唯一解校验 |
| 4 | `flip`（opt-in） | `game14` | Flip | Lights Out `GF(2)` 线性代数求解 | 否 | `GF(2)` RREF + 零空间格雷码最小按压解 |
| 4 | `pattern` | `game15` | Pattern | Nonogram 行列断层扫描与分支推导 | 否 | DP 行传播 + MRV 回溯唯一解校验 |
| 4 | `pegs` | `game16` | Pegs | 孔明棋组合搜索与终局规避 | 否 | 位掩码逆向跳跃 DFS（保证目标孔可解） |
| 5 | `kakuro`（opt-in） | `game17` | Kakuro | 数和交叉求和约束传播与回溯 | 否 | 和组合位掩码域传播 + MRV 回溯唯一解校验 |
| 5 | `yinyang`（opt-in） | `game18` | Yin-Yang | 阴阳双色单连通与禁 2×2 拓扑推导 | 否 | 2×2/连通性约束传播 + 回溯唯一解校验 |
| 5 | `marble_run`（opt-in） | `game19` | Marble Run | 3D 离散体素轨道装配与动量规划 | 否 | 确定性 `(z, momentum)` 严格递减仿真校验 `witness` |
| 6 | `atomix`（opt-in） | `game20` | Atomix | 固定接口组件滑行拼装 | 否 | 规范化精确前向 BFS 最短滑行步数校验 |
| 6 | `rush_hour`（opt-in） | `game21` | Rush Hour | 固定 8×8 轴锁整段滑行逃脱 | 否 | 全 8×8 闭连通分量 + 精确整段滑行 BFS 校验 |
| 6 | `baba_is_you`（opt-in） | `game22` | Baba Is You | 可推动词块组合规则操控 | 否 | 精确规范化 BFS + 受限 BFS 非平凡性校验 |

---

## 快速开始

### 1. 环境要求与安装

- **Python**：`>= 3.11`
- **前端构建（可选）**：Node.js 18+（若通过仓库直接运行且希望使用真实 Three.js 3D UI，请先构建前端；安装已打包的 wheel 时 `web/dist` 已内置）

```bash
# 克隆仓库并安装（含可选实时 Web 观战与开发测试依赖）
git clone https://github.com/PureGameBenchmark/PureGameBenchmark.git
cd PureGameBenchmark

# 使用 uv 或 pip 安装
uv venv .venv
uv pip install -e ".[web,dev]"

# 可选：构建 Three.js 前端静态资源到 web/dist/
cd web && npm install && npm run build && cd ..
```

### 2. 配置模型密钥

复制配置模板并填写你的模型端点与 API Key（支持 `${ENV_VAR}` 环境变量引用；`config.yaml` 已在 `.gitignore` 中排除）：

```bash
cp config.yaml.example config.yaml
```

`llm_type` 按接口协议区分（支持官方端点及兼容中转地址）：

- `anthropic_message`：Anthropic Messages API（自动规整 `llm_base_url` 末尾多余 `/v1`；默认 `thinking: max` 注入 `thinking: {type: "adaptive", display: "summarized"}` 与 `output_config: {effort: "max"}`，端点不支持 `display` 或 `effort` 时自动逐级降级并缓存；`thinking: none` 注入 `thinking: {type: "disabled"}`；所有 Claude 模型自动注入顶层 `cache_control: {type: "ephemeral"}` 开启多轮自动缓存，遇到不支持 `cache_control` 的老代理自动 400 回退并记忆；OpenRouter 端点同时按关卡附带 `session_id` 粘性路由）
- `openai_completion`：OpenAI Chat Completions 协议（OpenAI / DeepSeek / Gemini / Kimi / GLM / MiniMax / 兼容中转，`thinking: max` 注入 `reasoning_effort="max"`；直连 Google Gemini 端点 `generativelanguage.googleapis.com` 开启思考时改用 `extra_body.google.thinking_config` + `include_thoughts: true` 并直接将 `max` 映射为 `xhigh`，实时流式输出思考摘要与 token 进度并剥离 `<thought>` 标签避免多轮回传；其余端点不支持目标档位时按 `max → xhigh → high` 或 `minimal → low` 自动降级并缓存，同时兼容流式 `tool_calls` 缺失 `index`、数组型错误体、隐藏思考 token 归算、多轮 `extra_content` / `thought_signature` 透传，以及未启用 parser 的本地端点在 `content` 内嵌 `</think>` 思考块与 Qwen XML / JSON `<tool_call>` 时的自动剥离与工具调用兜底解析；OpenRouter 端点自动按关卡附带 `session_id` 粘性路由，对 Claude 模型自动注入顶层 `cache_control: {type: "ephemeral"}`，对 OpenRouter / 直连 OpenAI 的 OpenAI 模型及 MiniMax 官方端点（`api.minimax.cn` / `api.minimax.io` / `api.minimaxi.com`）按关卡附带 `prompt_cache_key` 提升 KV-cache 路由亲和度，并解析 `cached_tokens` / `cache_write_tokens`）
- `openai_response`：OpenAI Responses API（`thinking: max` 注入 `reasoning: {effort: "max"}`；OpenRouter / 直连 OpenAI / MiniMax 官方端点同样支持按关卡 `session_id` / `prompt_cache_key`、Claude 自动 `cache_control` 与 `cached_tokens` / `cache_write_tokens` 统计）

> **默认输出上限、提供商路由与模型别名**：未在 `config.yaml` 显式指定 `max_output_tokens` 时，按模型家族自动匹配厂商上限（Claude `128000` / Haiku `64000`、DeepSeek `393216`、Kimi / GLM-5 / GPT-6 `131072`、Gemini 2.5/3/4 `65536`，其余默认 `32768`）。条目可配置可选 `llm_prov`，命令行通过内联写法 `--models model@prov` 逐模型限定来源（支持同批混跑不同 `prov`，如 `deepseek-flash@deepseek,claude-sonnet-5-5@sudo,gemini-4-hydrogen@google`；不带 `@prov` 时按配置顺序取首个匹配项）；`llm_model` 支持末尾括号简称 `real-model(alias)`（单个条目及逗号分隔多模型均支持逐个标注，如 `org/m1(a1),org/m2(a2),m3`，命令行可传真实名或简称，调用时统一使用真实模型名）；可选 `llm_price` 配置每百万 token 美元单价 `<输入>/<输出>`（如 `0.15/0.60`，多模型按位置逗号对应如 `4/20,8/20,2/10`），`FINAL RANKING`、`--export-json` 与 `pgb leaderboard show` 会自动按输入/输出 token 计算并汇总总价。逗号分隔的多模型共享条目在 `--models all` 时会被跳过，需通过 `--models <model>` 显式指定。

### 3. 运行评测与查看排行榜

```bash
# 查看 22 款内置游戏（12 核心 + 10 opt-in）及默认资源预算
pgb list-games

# 校验 v2 66 关 WitnessBench 基准（默认 --ver 2）或 v1 330 题套件
pgb verify-suite --ver 2
pgb verify-suite --ver 1 --suite official

# 默认 v2 评测（12 核心 × Top-3 Hard = 36 关，OAE 0-100，无历史反思）
pgb run --models deepseek-flash --seeds 1

# 显式运行 v1 评测（12 核心 × 15 题 = 180 题，Tool Use，速度加分）
pgb run --ver 1 --models deepseek-flash

# 显式运行 Phase 5 / Phase 6 opt-in 可选游戏
pgb run --games kakuro,yinyang,marble_run,atomix,rush_hour,baba_is_you --models deepseek-flash

# 查看 v2 / v1 终端排行榜
pgb leaderboard show --ver 2
pgb leaderboard show --ver 1 --suite official

# 导出静态排行榜与 3 路并行 3D 回放网站（data/site/v2/ 与 data/site/ 互不覆盖）
pgb leaderboard build --ver 2
pgb leaderboard serve --ver 2 --port 8080
```

---

## `pgb` CLI 常用命令速查

| 命令 | 核心作用与常用选项 |
| :--- | :--- |
| `pgb list-games [--ver {1,2}] [--json]` | 列出全部 22 款注册游戏；`--ver 2`（默认）展示 core/opt-in 分池、Top-3 Hard 关卡、`S_opt` 与 `300/150/16` 预算；`--ver 1` 展示 E/M/H 默认预算 |
| `pgb run [--ver {1,2}]` | 运行评测（默认 `--ver 2`）：v2 支持 `--seeds N`（默认 `1`），禁用 `--eco`，`--tier` 仅允许 `hard`，每关通关后持久化检查点供 `--resume BATCH_ID` 续跑；v1 保留 `--eco`、`--tier {all,easy,medium,hard}` 与 Tool Use 计分 |
| `pgb generate` | 生成随机题库：`--games all` / `--per-tier 5` / `--seed INT` / `--workers N` / `--timeout SEC`（默认写入 `custom`，加 `--freeze-official --force` 可重建 `official`） |
| `pgb verify-suite [--ver {1,2}]` | 校验题库哈希、参考解 `witness` 与难度单调性；`--ver 2` 额外校验 `suites/official/v2_ref_steps.json` 与经由 `V2GameAdapter` 的 66 关 Witness 回放 |
| `pgb leaderboard show [--ver {1,2}]` | 终端展示榜单（`--ver 2` 输出 0–100 OAE 均值±`oae_std`、partial core 与独立 10 opt-in 分区；`--suite legacy` 固定读 v1 `benchmark.db`） |
| `pgb leaderboard build [--ver {1,2}]` | 导出静态站点（`--ver 2` 输出 `data/site/v2/`，`--ver 1` 输出 `data/site/`；支持 `--data-dir`、`--out`、`--web-dist`） |
| `pgb leaderboard serve [--ver {1,2}]` | 启动内置 HTTP 静态站点预览服务（`--host 127.0.0.1 --port 8080`） |
| `pgb leaderboard rename [--ver {1,2}] OLD NEW` | 按完整模型名或唯一通配符更新已有运行记录和批次榜单并沿用原模型单价 |
| `pgb leaderboard backup [--ver {1,2}] OUTPUT.sql.gz` | 导出 `benchmark_v2.db`（`--ver 2`）或 `benchmark.db`（`--ver 1`）为 gzip 压缩 SQL 文件 |
| `pgb db import-legacy` | 将旧版 `results/*.json` 幂等导入 v1 `data/benchmark.db` 并标记 `has_replay=0` |

评测结束后，可以先备份数据库，再修改历史记录中的模型名。已导出的静态榜单需要重新运行 `pgb leaderboard build` 才会显示新名。
改名时会保存原模型配置的单价。对早期版本已改名的记录，榜单在配置查不到单价时使用批次中最近保存的单价。

```bash
.venv/bin/pgb leaderboard backup ./b1.sql.gz
.venv/bin/pgb leaderboard rename deepseek-ai/DeepSeek-V4.1-Flash deepseek-flash-v4.1-1027
```

备份包含数据库结构和全部评测记录。回放和原始日志文件分别保存在 `data/replays/` 和 `data/logs/`。可用 `gzip -dc ./b1.sql.gz | sqlite3 -bail ./restored.db` 将备份导入一个新数据库。

> **旧脚本兼容**：根目录下保留了 `run.py` 薄兼容层，会自动将 `--module` / `--module_mode` / `--thinking` / `--no-tui` / `--output` 参数映射转发至 `pgb run` 并在 stderr 打印迁移提示。

---

## 官方 CLI 评测模式（`cli/run_cli.py`：Claude Code & Codex）

`cli/` 目录提供零新增第三方依赖的 `PureGameBenchmarkCli`，可将全部 19 款内置游戏引擎与验证器封装为单关独享的纯 Python Stdio MCP Server，交由官方 **Claude Code**（`claude`）与 **Codex**（`codex`）CLI 原生 Agent Loop 自主解题，并将结果、3D 回放与审计日志写入相同的 `data/benchmark.db`、`data/replays/` 与 `data/logs/`，在终端与静态 Web 榜单中通过 **`Agent` 维度**（`PGB` / `Claude` / `Codex`）与原版 API 评测并列共存。

```bash
# 零 Token 环境与官方 CLI 体检
.venv/bin/python cli/run_cli.py doctor

# 运行 Claude Code / Codex 官方 CLI 评测（严格全局单实例逐关串行，无并发）
# 支持通过 --thinking / --effort（默认 max）或逐目标 '@<effort>' 设定思考级别
# 加 --eco（须显式传 --games）可将未测默认核心游戏按满分补齐入榜（保留已有真实完整记录不覆盖）
.venv/bin/python cli/run_cli.py run --targets claude:claude-opus-5-5 --thinking high --games sokoban --display tui
.venv/bin/python cli/run_cli.py run --targets codex:gpt-6.2-sol@max --games guess --levels guess-easy-01 --display none

# 中断或触发配额/鉴权/连续异常熔断后，按终端打印的 Session ID 断点续跑（可省略 --targets）
.venv/bin/python cli/run_cli.py run --resume <BATCH_ID>
```

- **严格隔离与反作弊**：每关在系统临时目录创建独立空工作目录 `work/` 与 `0o700` `private/` 目录，使用极简 `benchmark.md` 系统提示词（Codex 额外显式禁止搜索与非游戏工具），关闭无关内置工具、Skills、Plugins、MCP 与规则；原生会话日志与 stdout 均执行工具白名单审计，任何非 `game` 工具调用直接硬判作废（`FAILED_FINAL_ATTEMPT`、`score = 0.0`）。
- **单实例串行、限额等待与熔断**：不提供 `--concurrency` / `--level-workers`，任意时刻至多运行 1 个官方 CLI 子进程。默认在检测到 `quota_exhausted` 或 `rate_limited`（且本关未进入游戏终态）时自动解析 CLI 结构化日志或错误文本中的重置时间（含 `resetsAt` / `rate_limits.resets_at`、`resets 4:10am (TZ)`、`try again in ...` 等；`rate_limited` 无明确时间时按指数退避），等待期间可随时 `Ctrl+C` 中断且**完全不计入单关/总榜耗时与速度分**，醒来后丢弃失败尝试并原地重跑当前关（可通过 `--max-limit-wait-sec` 默认 `21600`/6h、`--max-limit-retries` 默认 `5`、`--no-wait-on-limit` 调整）。遇到 `auth_failed`、无重置时间/超等待上限的配额耗尽、或达到 `--max-consecutive-errors`（默认 `3`，`0` 禁用）时即刻熔断当前目标并输出精确 `--resume` 命令。
- **计时、Effort 与日志融合**：以 MCP `init` 为 `t = 0`、以侧车终态 `terminal` 截断耗时与 `replay.turns[]`（剥离终态后总结轮次，保留全量 Token 至总计与 `data/logs/*.jsonl`）；支持通过 `--thinking [none|minimal|low|medium|high|xhigh|max]`、`--effort <level>` 或逐目标 `<backend>:<model>@<effort>` 设定思考级别（默认 `max`），按后端自动映射不支持的档位（如 Codex `max -> xhigh`、Claude `minimal -> low` / `none` 省略），榜单中仍保留逻辑 `thinking` 档位并在 `extra_metrics.cli_applied_effort` 记录实际下发档位。
- **Codex `0.178.0` 说明**：`codex 0.178.0` 全部内置模型均固化 `tool_mode = code_mode_only`，MCP 游戏工具需经内置 `code_mode_host`（`exec` V8 沙箱）并配合 `-c mcp_servers.game.enabled_tools` / `approval_mode="approve"` 转发；解析器对 `exec` 脚本文本执行 Fail-Closed 白名单审计（仅允许静态字面量调用 `mcp__game__*` 与 `ALL_TOOLS` 元数据查询，拦截任何动态/非游戏工具调用及 `for`/`while`/`function`/自定义箭头函数等 V8 求解器脚本作弊），同时完整保留原始 `exec` 载荷至 `data/logs/*.jsonl` 供审计。
- **榜单共存与向后兼容**：数据库不改写 `runs.model` 与 `runs.thinking`，仅通过 `runs.llm_type`（`claude_code_cli` -> `Claude`、`codex_cli` -> `Codex`、其余 API 协议及历史记录 -> `PGB`）区分；榜单按 `(model, thinking, agent, game_id)` 聚合去重，Web 榜单与 3D 回放支持 `Agent` 筛选与标识。

---

## 计分与排名规则

- **统一限时（`rules_version = "2.0"`）**：全部 22 款游戏的 `easy / medium / hard` 默认单关限时统一为 **`600s`（10 分钟）**；题目插件哈希保持 `puzzle rules_version = "1.0"`，同时运行记录自动写入 `rules_version = "2.0"` 与 `suite_version = "v1.3"`，按 `(rules_version, game_file_hash)` 严格隔离历史队列，仅新增 opt-in 游戏且 12 款核心题库哈希完全一致的版本（如 `v1.2` 与 `v1.3`）自动同榜合并。
- **难度加权 + 速度加分（80% 正确率 + 20% 速度）**：
  - 未通关（含超时）记 **`0` 分**；通关得 `w + 0.25 × w × f(t)`，其中基础权重 `easy = 1`、`medium = 2`、`hard = 3`，速度满分 `0.25 × w`（`easy 0.25`、`medium 0.50`、`hard 0.75`，每档速度严格占 **`20%`**）。
  - 有效耗时 `t` 扣除 `api_retry` 断流作废流与退避等待时间；速度系数 `f(t)` 采用 6 档非均匀阶梯：`≤30s: 1.0`、`≤60s: 0.8`、`≤120s: 0.6`、`≤240s: 0.4`、`≤420s: 0.2`、`420–600s: 0.0`。
  - 单关满分：`easy 1.25`、`medium 2.50`、`hard 3.75`；单款游戏（`5 + 5 + 5 = 15` 题）满分 **`37.5`** 分（基础分 `30` + 速度分 `7.5`）；`v1.3 / rules 2.0` 缺省/`all`（12 款核心游戏，180 题）总榜满分为 **`450` 分**（基础分 `360` + 速度分 `90`）；10 款 opt-in 游戏（`atomix`、`baba_is_you`、`bridges`、`dominosa`、`flip`、`kakuro`、`marble_run`、`rush_hour`、`sudoku`、`yinyang`）不计入缺省总榜（仅显式 `--games` 单独运行，全部 22 款基础分合计 `660`、`v2.0` 满分 `825.0`）。
- **同分决胜优先级（Tie-breakers）**：
  1. **加权总分**（`weighted_score`）高者居前；
  2. **总消耗 Token 数**（`total_input_tokens + total_output_tokens`，含缓存读取）少者居前；
  3. **总耗时**（`total_duration_ms`）短者居前；
  4. **总步数**（`total_steps`）少者居前。
- **不完整/中断处理**：官方总榜默认仅统计完整跑完的运行记录（`is_complete = 1`）；单批次中若按 `Ctrl+C` 中断或运行出错退出，CLI 会在终端打印当前 `Session ID`（即 `batch_id`）及续跑命令，`Orchestrator` 也会自动提取所有模型共同完成关卡的交集计算当前排名，后续直接执行 `pgb run --resume <BATCH_ID>` 即可断点恢复。

---

## 进阶文档

- [系统架构与开发者指南 (`docs/architecture.md`)](docs/architecture.md)：整体架构图、依赖隔离边界、512K 上下文裁剪与双模式 3D 回放原理、新增游戏插件指南以及 `v1.3` 题库生成实测耗时。
- [22 款游戏规则与 Tool Schema 速查 (`docs/game-specs.md`)](docs/game-specs.md)：逐款列出坐标系、工具参数 Schema、终局判定与锁定 `LevelLimits`。

---

## 致谢与许可

- 本项目 Phase 3 与 Phase 4 新增的 8 款逻辑谜题（`blackbox`、`bridges`、`loopy`、`dominosa`、`guess`、`pattern`、`flip`、`pegs`）规则致谢 **Simon Tatham's Portable Puzzle Collection**（MIT License，[https://www.chiark.greenend.org.uk/~sgtatham/puzzles/](https://www.chiark.greenend.org.uk/~sgtatham/puzzles/)）。Phase 5 新增的 3 款 opt-in 谜题规则参考并致谢 `sen-ltd/kakuro`（MIT）、`SKR-35/Kakuro-Generator`（Apache-2.0）、`robx/pzprjs`（MIT）与 `Nurgak/Endless-Marble-Run`（MIT）。项目内所有引擎、求解器、生成器与 3D 场景均为纯 Python / TypeScript 独立（clean-room）实现，未复制任何上游源码。
- 本项目基于 [MIT License](LICENSE) 开源。
