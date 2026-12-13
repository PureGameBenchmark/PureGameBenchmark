# PureGameBenchmark 架构与开发指南

PureGameBenchmark（`pgb`）是一个完全基于纯 Python 游戏引擎与标准化 Tool Use 协议的多轮 LLM 推理基准测试平台。系统在后端不依赖任何 C/WASM 扩展，同时通过轻量 Vite + Three.js 静态前端提供本地三路并行 3D 回放与排行榜视图。

---

## 1. 系统总体架构

```mermaid
flowchart TD
    CLI["CLI 入口 (pgb / run.py 兼容层)"] --> Reg["GameRegistry (19 款内置插件)"]
    CLI --> SuiteMgr["Suites 模块 (official v1.2 / custom)"]
    CLI --> Orch["Orchestrator (1..N 模型并发调度)"]

    Orch --> Runner["run_level 主循环 (Tool Use / 预算与终局裁决)"]
    Runner --> Ctx["ContextManager (512K 回合原子级裁剪)"]
    Runner --> Client["LLMClient (anthropic_message / openai_completion / openai_response)"]
    Runner --> GameInst["GameInstance (纯 Python 引擎 + ASCII/Rich/Snapshot)"]

    Runner --> Bus["EventBus (有界队列 + 高频折叠)"]
    Runner --> RawLog["RawTrajectoryWriter (data/logs/*.jsonl)"]
    Runner --> Replay["write_replay_atomic (data/replays/*.json)"]
    Orch --> DB["BenchmarkDB (SQLite WAL 单写线程, schema v2)"]

    Bus --> Display["Display (Headless / Rich TUI / WebLiveServer)"]
    DB --> Exporter["export_static_site (脱敏剥离 logs/messages)"]
    Replay --> Exporter
    Exporter --> Site["静态排行榜站点 (Three.js ScissorManager + Step/Time Sync)"]
```

---

## 2. 目录结构与依赖边界

```text
src/puregamebench/
├── cli.py                  # 统一命令行入口 (list-games / run / generate / verify-suite / leaderboard / db)
├── core/                   # 核心协议、LLM 客户端、上下文管理、事件总线、调度与单关运行器
│   ├── protocol.py         # GamePlugin / GameInstance / PuzzleSpec / LevelLimits / TerminalReason
│   ├── registry.py         # 内置 19 款游戏插件自动发现（12 核心 + 7 opt-in）
│   ├── config.py           # config.yaml 解析与环境变量 Token 读取
│   ├── paths.py            # 源码仓库与 wheel _bundled 资源双模式路径解析
│   ├── llm_client.py       # 三种 API 协议统一封装、流式输出与 thinking 配置
│   ├── context.py          # ContextManager（512K 上限、回合原子裁剪）
│   ├── events.py           # EventBus（背压隔离与 token_delta/token_counts 折叠）
│   ├── runner.py           # run_level 单关状态机驱动、空响应重试与指标统计
│   └── orchestrator.py     # 多模型并发工作线程、断点续跑与中断交集排名
├── suites/                 # 题库生成、SHA-256 校验与难度单调性检查
│   ├── generator.py        # official 冻结 / custom 原子暂存生成、多进程 Seed 派生
│   └── loader.py           # load_suite / verify_suite / verify_witness_budget / check_monotonic_tiers
├── storage/                # 持久化与静态站导出
│   ├── db.py               # BenchmarkDB (SQLite WAL, schema_meta v2, import_legacy_dir)
│   ├── trajectory.py       # RawTrajectoryWriter（原始完整消息 JSONL）
│   ├── replay.py           # write_replay_atomic（紧凑 3D 回放 JSON，摘要截断 2000 字符）
│   └── exporter.py         # export_static_site / serve_static_site（严格脱敏）
├── display/                # Headless / Rich TUI / WebLiveServer（HTTP + WebSocket）
└── games/                  # 19 款纯 Python 游戏插件 + 共享求解器
    ├── _solvers/           # exact_cover.py (DLX)、exact_sqrt2.py (Q(sqrt(2)))、union_find.py
    └── <game_id>/          # __init__.py / engine.py / generator.py / render.py / plugin.py
```

### 强制依赖边界

1. **`games/<id>/engine.py` 纯净隔离**：仅依赖 Python 标准库与纯标准库的 `games/_solvers/`（`bridge_lab` 额外使用 `numpy` 加速有限元矩阵分解并带纯标准库回退），绝不反向导入 `core/`、`storage/`、`display/` 或第三方 SDK。
2. **共享纯 Python 算法库（`games/_solvers/`）**：
   - `exact_cover.py`：Algorithm X / DLX 精确覆盖求解器（用于 `sudoku`、`dominosa`）。
   - `exact_sqrt2.py`：零浮点误差的 `Q(sqrt(2))` 有理数域向量、多边形旋转、内点判定与并集面积验证（用于 `tangram`）。
   - `union_find.py`：路径压缩并查集（用于 `bridges`、`loopy`）。
3. **跨栈一致性护栏**：`tests/games/test_all_games_registry.py` 自动校验 Python `GameRegistry().discover_builtins()`、前端 `web/src/scenes/registry.ts` 与 `suites/official/manifest.json` 三方游戏清单 1:1 对齐。

---

## 3. 核心机制设计

### 3.1 双题库生命周期（`official` vs `custom`）

- **`official` 公开冻结题库**：位于 `suites/official/`（打包进 wheel 的 `puregamebench/_bundled/official`），当前版本为 **`v1.2`**，包含 **19 款游戏 × 15 题 = 285 题**（每款 `easy/medium/hard` 各 5 题；12 款核心 = 180 题 + 7 款 `OPT_IN_ONLY_GAMES` = 105 题）。`cli.py` 仍通过 `HISTORICAL_OFFICIAL_MANIFEST_GAMES` 兼容历史上 `v1.0` / `v1.1` 榜单队列语义。`manifest.json` 记录每款游戏 JSON 的 SHA-256 哈希；每道题附带 `puzzle_hash`（基于 `game_id`、`payload`、`rules_version` 的规范 JSON 计算）与 `witness` 参考解。默认禁止覆盖 `official` 题库（仅允许显式携带 `--freeze-official --force` 重新冻结）。
- **`custom` 按次随机题库**：通过 `pgb generate` 生成到 `suites/custom/`（或 wheel 外部目录 `<data_dir>/custom_suite/`）。生成器使用多进程工作池按确定性规则派生每道题种子（`_derive_task_seed`），先在临时目录完成生成并通过 `verify_puzzle`、`verify_witness_budget` 与 `check_monotonic_tiers` 全量校验，再原子替换目标目录。
- **Leaderboard 队列隔离**：`BenchmarkDB.query_official_leaderboard()` 仅读取 `suite_type = 'official' AND is_complete = 1` 的运行记录，并严格按 `(suite_version, rules_version, game_file_hash)` 分桶隔离（cohort），绝不将 `custom`、`legacy` 或不同规则版本的数据混合排名。

### 3.2 512K 回合原子级上下文管理（`ContextManager`）

- **完整多轮历史优先**：默认保留从开局以来的完整对话历史，利用各厂商 Prompt Cache 降低长程推理成本。
- **回合原子截断**：`GLOBAL_MAX_CONTEXT_TOKENS = 512_000`（受限于模型自身 `model_max_context - output_reserve`），触发阈值设有 5% 安全边际（`SAFETY_MARGIN = 0.05`）。当预估输入或上游上报的真实输入 Token 超过阈值时，从最早的完整 `TurnRecord(assistant_msg, tool_result_msg)` 起逐回合整体丢弃，保证：
  1. `tool_use` 与 `tool_result` 永远成对保留，不破坏 Anthropic / OpenAI 协议约束；
  2. 原始 `thinking` / `signature` / `reasoning` 块原样保留；
  3. 仅在固定的初始关卡说明（`fixed_initial_context() == True`）之后合并输出一条摘要提示：`[History Truncated: the earliest N turn(s) were omitted because total input exceeded the context token limit.]`。
- **截断滞回（Hysteresis）**：一旦触发截断，会持续丢弃最早的完整回合，直到预估输入降至触发阈值的 `TRUNCATE_TARGET_RATIO = 0.75` 以下，从而为后续若干回合留出余量，避免每回合都重新截断、改变提示前缀并导致约 480K Token 的 Prompt Cache 每轮失效。
- **兜底重试**：若上游 API 仍意外返回上下文超限错误，`force_shrink_on_api_error()` 会按当前保留回合数的 `1/3` 比例继续丢弃最早回合后自动重试（至少保留最近 1 个完整回合）。

### 3.3 并发调度、有界事件总线与 SQLite WAL

- **并发跑手与断点续跑**：`Orchestrator` 为每个模型配置启动独立工作线程（实时 `--display tui` / `web` 模式将并发上限约束为 `<= 3`），支持 `--resume <BATCH_ID>` 自动跳过已完成终局（仅重跑 `api_error`、`interrupted` 或缺失关卡）。若运行中途被 `SIGINT` 中断，`compute_ranking()` 自动基于所有模型共同完成关卡的交集（`common_level_keys`）给出公平排名。
- **有界背压隔离 `EventBus`**：每个展示订阅者（TUI、WebLiveServer）分配独立队列（默认 `maxsize=256`）。高频 `token_delta` 与 `token_counts` 事件在队列满时按 `(type, slot)` 合并驱逐，确保慢消费前端不会阻塞 LLM 评测线程；而 `level_started`、`turn_completed`、`level_finished`、`batch_finished` 等关键状态事件进入安全队列不丢失。
- **单写线程 SQLite WAL（`schema_meta` v2）**：`BenchmarkDB` 开启 `PRAGMA journal_mode=WAL` 与外键约束，所有写操作通过队列串行交付单个后台写线程 `pgb-sqlite-writer`，读查询先执行 `flush()` 再通过只读连接返回。`schema_meta` v2 新增 `level_attempts.has_replay INTEGER NOT NULL DEFAULT 1`，打开旧版 v1 数据库时自动执行幂等 `ALTER TABLE` 迁移，并支持 `pgb db import-legacy` 幂等导入历史无回放结果（标记 `has_replay = 0`、`suite_type = 'legacy'`）。

### 3.4 静态站点、三路并行 3D 回放与隐私边界

- **严格隐私边界**：原始完整多轮对话日志（包含 `messages`、`request`、`raw_assistant_message`）仅落盘在 `<data_dir>/logs/*.jsonl`；`export_static_site()` 导出静态站点时绝不复制 `logs/` 目录，并通过 `_FORBIDDEN_REPLAY_KEYS` 剥离任何可能泄漏原始请求上下文的字段。`data/site/` 中仅包含脱敏排行榜索引（`data/index.json`）、截断至 2000 字符的思考/文本摘要与逐帧 3D 状态快照（`data/replays/<attempt_id>.json`）。
- **单 `WebGLRenderer` 三窗格渲染（`ScissorManager`）**：前端仅创建一个 Three.js `WebGLRenderer` 实例，每帧循环遍历最多 3 个并列 3D 视口，利用 `setViewport` / `setScissor` 分区绘制，并为每个窗格绑定透明 DOM 覆盖层与独立 `OrbitControls`（支持独立拖拽旋转或开启相机同步）。
- **双模式时间轴同步（`Step Sync` / `Time Sync`）**：`ParallelReplayPage` 通过 `puzzle_hash` 自动匹配同一题目下的多个模型尝试。**Step Sync** 按工具回合逐步对齐；**Time Sync** 通过 `buildSharedCompressedTimeline()` 扫描所有对比模型的时间区间，识别全部模型均在等待 API 响应的共同空闲时段并将其压缩为固定短停顿，同时驱动各游戏专属 `anim_hint` 缓动动画与 1/2/3 名次奖牌展示。

---

## 4. 开发者指南：新增一款纯 Python 游戏插件

新增游戏需同时接入后端插件协议、合约测试与前端 Three.js 3D 场景，共 5 个步骤：

1. **编写纯 Python 游戏包** `src/puregamebench/games/<game_id>/`：
   - `engine.py`：仅用标准库实现状态机、动作校验、`snapshot()` 导出与求解器。
   - `generator.py`：实现 `easy`/`medium`/`hard` 三档生成，输出带 `witness` 与递增 `difficulty_metrics["primary"]` 的 `PuzzleSpec`。
   - `render.py`：提供 `render_ascii()`（给 LLM 与纯文本回放）和 `render_rich()`（给 TUI 面板）。
   - `plugin.py`：实现 `GamePlugin` 与 `GameInstance` 协议，正确声明 `GameMeta`（`rules_version = "1.0"`、`default_limits`、`has_hidden_state`），确保 `snapshot(reveal_secret=False)` 不泄露隐藏真值、且可通过 `public_secret_truth()` 在回放阶段按开关叠加真值。
2. **验证插件自动发现**：`GameRegistry().discover_builtins()` 会优先扫描 `puregamebench.games.<pkg>.plugin`（无 `.plugin` 模块时回退至 `puregamebench.games.<pkg>`），并通过 `_extract_plugin_from_module()` 按序查找 `get_plugin()`、`PLUGIN` 实例或零参 `GamePlugin` 子类（建议在 `plugin.py` 暴露 `PLUGIN` 与 `def get_plugin()`）。
3. **编写单元测试与合约测试**：新建 `tests/games/test_<game_id>.py`，调用 `tests/games/contract.py` 提供的通用合约校验（包括非法工具调用原子回滚、JSON 严格可序列化、隐藏信息防泄漏、witness 预算回放、难度分档单调性等）。
4. **添加前端 3D 场景渲染器**：
   - 在 `web/src/scenes/<game_id>.ts` 实现 `SceneRenderer` 接口，通过 `registryBase.ts` 调用 `registerScene("<game_id>", ...)`；跨关卡复用的几何体/材质需标注 `userData.shared = true` 并在 `dispose()` 时统一清理。
   - 在 `web/src/scenes/registry.ts` 中引入该模块。
5. **跨栈全量验收**：
   ```bash
   .venv/bin/pytest tests/games/test_<game_id>.py tests/games/test_all_games_registry.py -v
   cd web && npx tsc --noEmit && npm test && npm run build
   ```

---

## 5. 全量题库生成实测性能

### `official v1.2`（19 款 × 15 题 = 285 题，`seed=20261213`）

- **全量生成**（`pgb generate --freeze-official --force --games all --per-tier 5 --suite-version v1.2 --seed 20261213`）：**`9.026s`**（19 款游戏，285 题）
- **全量校验**（`pgb verify-suite --suite official`）：**`10.893s`**（哈希、witness、预算、三档难度单调性全部通过）
- **生成 + 校验总墙钟耗时**：**`19.919s`**

### 历史参考：早期 16 款 × 27 题（`seed=12345`）单游戏分解

以下数据来自早期 `seed=12345` 下全量生成与校验 16 款游戏 × 27 题（共 432 题）的单游戏分解参考：

- **测试环境**：`Linux lima-ai-vm 7.0.0-44-generic aarch64`（Lima 虚拟化 4 vCPU，CPU implementer `0x61`，ARMv8），Python `3.12.16`
- **全量生成**（`pgb generate --games all --per-tier 9 --seed 12345`）：**`16.636s`**（16 款游戏，432 题）
- **全量校验**（`pgb verify-suite --suite custom`）：**`21.465s`**（哈希、witness、预算、三档难度单调性全部通过）
- **生成 + 校验总墙钟耗时**：**`38.102s`**

| Game ID | Phase | 生成 27 题耗时 (`gen_27`) | 校验 27 题耗时 (`verify_27`) |
| :--- | :---: | :---: | :---: |
| `bridge_lab` | 1 | `10.023s` | `17.486s` |
| `cube` | 1 | `0.131s` | `0.107s` |
| `sokoban` | 1 | `6.025s` | `0.083s` |
| `freecell` | 2 | `0.102s` | `0.048s` |
| `klotski` | 2 | `0.798s` | `0.473s` |
| `minesweeper` | 2 | `0.053s` | `0.067s` |
| `sudoku` | 2 | `0.382s` | `0.049s` |
| `tangram` | 2 | `1.347s` | `1.854s` |
| `blackbox` | 3 | `0.014s` | `0.012s` |
| `bridges` | 3 | `0.030s` | `0.026s` |
| `dominosa` | 3 | `0.059s` | `0.019s` |
| `guess` | 3 | `0.011s` | `0.002s` |
| `loopy` | 3 | `0.814s` | `0.188s` |
| `flip` | 4 | `0.015s` | `0.007s` |
| `pattern` | 4 | `0.221s` | `0.036s` |
| `pegs` | 4 | `0.039s` | `0.039s` |

> **Phase 5 新增 3 款 opt-in 游戏单机实测（`seed=12345` 派生，单线程 27 题）**：`kakuro` 生成 `1.524s` / 校验 `0.012s`；`yinyang` 生成 `0.714s` / 校验 `0.009s`；`marble_run` 生成 `0.004s` / 校验 `0.009s`。
