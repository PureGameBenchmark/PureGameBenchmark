# PureGameBenchmark v2（WitnessBench 范式）实施总计划与并行切片 DAG

- **日期**：2026-12-26
- **状态**：已定稿可执行（合并内部 Carbon + 外部 Codex Astra 双轨计划审校修订）
- **上游定稿设计**：`docs/superpowers/specs/2026-12-26-v2-witnessbench-design.md`
- **本地工单目录**：`.scratch/v2-witnessbench/issues/01-*.md` .. `07-*.md`（仅本地工作区跟踪，不入 Git）
- **工作区约束**：所有开发与测试**仅限** `/Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2`（分支 `feat/v2-witnessbench`），严禁修改主仓 `/Users/dfbb/Sites/ai-infra/PureGameBenchmark`。

---

## 1. 切片拓扑与并行调度波次（Execution Waves & Blocking DAG）

本计划遵循 `to-tickets` 垂直追踪弹（Tracer-Bullet）与 `codebase-design` 深模块解耦原则，将全部工作拆解为 **7 张内聚工单、3 个执行波次**。同一波次内所有并行工单的**写文件集合两两严格不相交（Zero File Collision）**，且跨工单 Python `Protocol` 与前后端 JSON 字段已在下文与对应工单中全部精确冻结。

```mermaid
flowchart LR
  T01["01: 双版本路径、纯文本 LLM 与 OAE 协议"]
  T06["06: Web 前端 v2 OAE 榜单与反思演化面板"]
  T02["02: 66 关基准筛选与三类隐藏态求解器"]
  T03["03: 22 游戏半隐式 V2GameAdapter 与防泄露"]
  T04["04: WitnessBench 无历史反思内核与 Runner"]
  T05["05: benchmark_v2.db 持久化与站点导出"]
  T07["07: pgb --ver 1|2 CLI 闭环、续跑集成与文档"]

  T01 --> T02
  T01 --> T03
  T01 --> T04
  T01 --> T05
  T02 --> T07
  T03 --> T07
  T04 --> T07
  T05 --> T07
  T06 --> T07
```

| 波次 | 可并行启动的工单 | 并发度 | 波次解锁条件 |
| :--- | :--- | :---: | :--- |
| **Wave 1（地基与前端先行）** | `01` + `06` | **2 并行** | 无前置依赖，立即并行启动（Python 协议层与 TypeScript 前端目录完全正交） |
| **Wave 2（核心模块四路扇出）** | `02` + `03` + `04` + `05`（若 `06` 未完可继续并行） | **4–5 并行** | `01` 完成并合入后立即四路扇出；共享 `v2/protocol.py` 冻结契约，写文件零重叠 |
| **Wave 3（CLI 薄总装与全量验收）** | `07` | **1 收敛** | `02`、`03`、`04`、`05`、`06` 全部绿灯合入后执行 CLI 贯通、v1 测试对齐、前端打包与全仓回归 |

---

## 2. 工单清单、阻塞边与严格独占文件所有权（Disjoint File Ownership）

> **并行 Worker 铁律**：每个 TDD Worker **仅允许新增或修改本工单 `Owned Files` 列出的路径**；表中未列出的仓库现有文件（如 `storage/replay.py`、`display/_state.py`、`suites/loader.py`、`games/**`、`cli/puregamebench_cli/**`）一律只读，无需亦严禁修改。

### Ticket 01 — 双版本路径路由、纯文本 LLM 调用与 OAE 核心协议
- **工单文件**：`.scratch/v2-witnessbench/issues/01-v2-foundation-paths-llm-protocol.md`
- **Blocked by**：`None (can start immediately)`
- **Owned Files（独占写权限）**：
  - `src/puregamebench/core/paths.py`
  - `src/puregamebench/core/llm_client.py`
  - `src/puregamebench/v2/__init__.py`
  - `src/puregamebench/v2/protocol.py`
  - `tests/v2/__init__.py`
  - `tests/v2/test_v2_protocol_and_paths.py`
- **核心交付与冻结接缝**：
  1. `RuntimePaths.benchmark_ver: Literal[1, 2] = 1` 与 `resolve_paths(..., ver: int = 1)` **Python 默认值保持 `1`**（保护未改动的 `cli/puregamebench_cli/` 不串库）；`ver=2` 时 `db_path` 返回 `<data_dir>/benchmark_v2.db`、`site_dir` 返回 `<data_dir>/site/v2/`，`logs_dir` 与 `replays_dir` 保持不变。
  2. `LLMClient.chat(..., tools: Sequence[dict[str, Any]] | None = None)`：`not tools` 时跳过 Schema 转换并在 `anthropic_message`、`openai_completion`、`openai_response` 三种协议请求体中省略 `tools` 字段，保持 `thinking` 与 `stop_reason == "max_tokens"` 行为不变。
  3. `v2/protocol.py` 冻结共享函数与协议：
     - 预算常量（`300/150/16/15/2/5`）与 `V2_RULES_VERSION = "v2-oae-1.0"`。
     - `select_v2_levels(puzzles: Sequence[PuzzleSpec]) -> list[PuzzleSpec]`：过滤 `tier == "hard"` 按 `(float(primary), id)` 降序取前 3，再按同键升序返回 `L1..L3`（供 `02`、`03`、`07` 直接共享）。
     - OAE 评分与边际增量函数（`compute_oae_level_score`、`compute_oae_game_score`、`compute_oae_marginal_deltas`，支持标准 $W=6$ 与 Custom $W=K(K+1)/2$）。
     - `V2EnvAdapter` `Protocol`：含 `action_schemas()`、`render_neutral_state()`、`render_neutral_rich()`、`snapshot(reveal_secret: bool = False)`、`public_secret_truth()`、`execute_plan(actions, remaining_level_steps)`。
     - `V2PersistenceSink` `Protocol`（`on_episode_start`、`on_level_attempt_finished`、`on_episode_checkpoint`、`on_episode_finished`）及 `PlanAction`、`AtomicStepResult`、`ReflectionRecord`（`call_idx` 固定为**单关内 `1`-based**，与 `ReplayTurn.turn_idx` 严格 `1:1`）、`EpisodeCheckpoint`、`EpisodeResult`。
- **验收命令**：
  ```bash
  PYTHONPATH=src /Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/pytest tests/v2/test_v2_protocol_and_paths.py tests/core/
  ```

### Ticket 02 — 66 关 Hard 套件筛选、三类隐藏态确定性求解器与 `v2_ref_steps.json` 固化
- **工单文件**：`.scratch/v2-witnessbench/issues/02-v2-66-suite-baselines-and-solvers.md`
- **Blocked by**：`01`
- **Owned Files（独占写权限）**：
  - `src/puregamebench/v2/baselines.py`
  - `suites/official/v2_ref_steps.json`
  - `tests/v2/test_v2_baselines.py`
- **严禁触碰**：`suites/official/manifest.json` 及全部 22 个 `suites/official/<game_id>.json`。
- **核心交付要点**：
  1. 复用 `v2.protocol.select_v2_levels` 选出全部 22 游戏 66 道 Hard 题。
  2. `compute_ref_steps(plugin, puzzle)`：19 个完全信息游戏重放 `witness` 统计精确原子步数；`minesweeper` 从 `plugin.create_instance(puzzle)._game.mines`（或 `puzzle.witness["mines"]`，注意 `payload` 不含 `"mines"`）读取雷位并**直接调用现有 `puregamebench.games.minesweeper.generator.solve_minesweeper_logic`** 统计 `reveal` 步数（`92/117/89`）；`guess` 实现确定性最大香农熵候选集求解器（固定规范首猜、`>2000` 候选等步长子集评估、字典序决胜）；`blackbox` 实现固定种子一致样本贪心选端口 + 8×8 精确回溯验证不存在异签名一致配置的唯一性停止条件（`发射光线数 + 1`）。
  3. 生成无内部自指 checksum 的简洁 `suites/official/v2_ref_steps.json`，提供 `load_v2_ref_steps()`、`verify_v2_ref_steps()` 与外部联合摘要 `compute_v2_manifest_hash(official_manifest_hash, v2_ref_steps_bytes)`。
- **验收命令**：
  ```bash
  PYTHONPATH=src /Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/pytest tests/v2/test_v2_baselines.py tests/suites/ && git diff --exit-code suites/official/manifest.json
  ```

### Ticket 03 — 22 游戏半隐式 `V2GameAdapter`、去内部锁死与全生命周期防泄露
- **工单文件**：`.scratch/v2-witnessbench/issues/03-v2-22-game-implicit-adapters.md`
- **Blocked by**：`01`
- **Owned Files（独占写权限）**：
  - `src/puregamebench/v2/adapters.py`
  - `tests/v2/test_v2_adapters.py`
  - `tests/v2/test_v2_anti_leakage.py`
- **严禁触碰**：`src/puregamebench/games/**`（22 个 v1 游戏引擎与渲染器零改动）。
- **核心交付要点**：
  1. 表驱动实现 `V2GameAdapter(plugin, puzzle)`（完整实现 `V2EnvAdapter` 含 `snapshot`、`public_secret_truth` 与脱敏 `render_neutral_rich`）：生成零规则描述的 `action_schemas()`，暴露统一 `reset`（状态未变记 `noop_reset` 扣 1 步），统一映射全部暴露身份/真名的中性动作别名（`auto_move_foundations` → `auto_sweep`、`place_domino`/`remove_domino` → `place_pair`/`remove_pair`、`set_bridge` → `set_link`、`guess` → `propose`、`toggle_guess` → `toggle_mark`）。
  2. `render_neutral_state()` 与 `render_neutral_rich()` 全覆盖清洗：剥离 `flip`（规则头与 `Goal:`）、`pegs`（`Goal:` 与含 `peg` 的 `Legend:` 行）、`kakuro`（`Unsatisfied runs`）、`yinyang`（`2x2 violations` 与 `(N components)`）、`minesweeper`（`safe / mines`）、`freecell`（`Foundations:` 替换为 `Targets:`）、`baba_is_you`（底部 `Active Rules:` 块）、`marble_run`（`Goal:` 与 `Max momentum`）、`atomix`（`Target Pattern (...):` 规则解释文字仅留图案与偏移）、`tangram`（`Submits: x/3`）、`bridge_lab`（`Attempts: x/2`）；折叠 `guess` `max_guesses=300` 的尾部空占位行（仅留已提交行 + 最多 1 行待填行）；补齐 `bridge_lab`（递归剔除顶层及 `advanced.leaves[*].problem` 中 `"title"`/`"rules"`/`"description"`/`"notes"` 后的结构数值 JSON）、`tangram`（各块基元与目标多边形 $\mathbb{Q}(\sqrt{2})$ 顶点）、`blackbox`（坐标数 `N`）、`marble_run`（尺寸与库存）公开输入规格。
  3. 解除底层次数锁死：`guess` 拷贝 `payload` 设 `max_guesses=300`；`blackbox` 拷贝 `payload` 设 `max_rays=32` 且错误 `submit` 后重建重放已测端口与标记；`bridge_lab` 单参数 `create_instance(puzzle)` 后覆写 `inst._limits` 设 `max_steps=300, max_tool_calls=300`；`tangram` 设 `_game.max_submits=300`。不可恢复死局/踩雷记录终态帧后自动重置并返回 `"STATE_RESET: board returned to initial state"`。
  4. 按 `cap = min(16, remaining_level_steps)` 展开/切片动作，传入充裕 `StepBudget(999_999, 999_999, 16)`（仅 `freecell` `auto_sweep` 传 `remaining_steps=cap`），每项实际执行动作按 `max(1, outcome.steps_delta)` 计步，并按 A/B/C/D 四类分层脱敏反馈；契约测试调用 `v2.protocol.select_v2_levels` 验证 66 关 Witness 回放通关与全生命周期零泄露。
- **验收命令**：
  ```bash
  PYTHONPATH=src /Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/pytest tests/v2/test_v2_adapters.py tests/v2/test_v2_anti_leakage.py
  ```

### Ticket 04 — WitnessBench 无历史反思内核、规则本继承与 3 关串行 Episode 执行器
- **工单文件**：`.scratch/v2-witnessbench/issues/04-v2-stateless-reflection-harness.md`
- **Blocked by**：`01`
- **Owned Files（独占写权限）**：
  - `src/puregamebench/v2/knowledge.py`
  - `src/puregamebench/v2/parse.py`
  - `src/puregamebench/v2/history.py`
  - `src/puregamebench/v2/prompts.py`
  - `src/puregamebench/v2/runner.py`
  - `tests/v2/test_v2_harness.py`
- **核心交付要点**：
  1. `RuleStore`：上限 15 条、先删后增、单轮最多 `+2`、忽略 `<=3` 字符、不区分大小写去重、跨关 `carry_over()` 原样保留并标 `carried=True`、字典序列化恢复。
  2. `parse_reflection_reply()`：永不抛异常，解析 `<meta>`、`<delete>`、`<add>`、`<keep/>` 与最后一个闭合 `<plan>` JSON 数组（剥离 ```json 围栏）。
  3. `ObservationWindow`（最近 20 原子步）+ `ActionUsageSummary` + `TrialMemory`（最近 5 次失败提交/重置）+ `prompts.py` 无历史 `[system_msg, user_msg]` 构造器。
  4. `v2/runner.py` 单一深模块封装：包含单游戏 3 关串行 `run_v2_episode(...)` 与多模型/多游戏/多 `seed` 并发池 `run_v2_batch(...)`（通过注入 `V2PersistenceSink` 与 `EventBus` 解耦数据库，使 `cli.py` 无需重复实现并发编排）；执行 `300/150/16/5` 终止判定与 `stop_reason == "max_tokens"` 截断保护；以 `attempt_id = f"v2_{uuid_hex}"` 写入 `RawTrajectoryWriter`（`.jsonl`）和带 `reflections[]`（**单关内 `1`-based `call_idx === turn_idx`**）的 `write_replay_atomic`（`.json`），支持关卡级检查点恢复。
- **验收命令**：
  ```bash
  PYTHONPATH=src /Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/pytest tests/v2/test_v2_harness.py
  ```

### Ticket 05 — `benchmark_v2.db` 持久化、多种子聚合与静态站点导出管线
- **工单文件**：`.scratch/v2-witnessbench/issues/05-v2-db-schema-leaderboard-exporter.md`
- **Blocked by**：`01`
- **Owned Files（独占写权限）**：
  - `src/puregamebench/storage/db.py`
  - `src/puregamebench/storage/exporter.py`
  - `tests/v2/test_v2_db_exporter.py`
- **核心交付与冻结 JSON 接缝**：
  1. `BenchmarkDB` 幂等建表/迁移支持 v2 扩展列：`runs`（`benchmark_version`, `seed`, `oae_score`, `reflection_calls`, `stop_reason`, `episode_state_json`）与 `level_attempts`（`level_index`, `ref_steps`, `oae_efficiency`, `reflection_calls`, `reset_count`），保持 v1 `benchmark.db` 全部查询不变。
  2. 提供对接 `V2PersistenceSink` 的写入/检查点更新与 `(model, thinking, llm_type, game_id, seed)` 续跑查询；凡触发 `game_won` / `level_budget` / `call_budget` / `invalid_reply_limit` 的标准 3 关 Episode 均存 `is_complete = 1, total_count = 3`，`level_attempts.terminal` 仅存合法 `TerminalReason` 枚举值。
  3. `db.query_v2_leaderboard()`：过滤 `rules_version == "v2-oae-1.0"`；对每个 `(model, thinking, agent, game_id)` 取最新已完成 `run` 所属 `batch_id` 内的全部已完成 `seed`（按 `seed` 去重），计算均值 `oae_score`、`ddof=1` 样本标准差 `oae_std`（`seeds_count == 1` 时为 `None`）、`seeds_count` 与平均通关数；再对 12 Core 游戏求算术均值（`0.00–100.00`，`max_weighted_score = 100.0`）输出 `leaderboard` 与 `partial_leaderboard`，同时独立输出 10 Opt-In 分区至 `opt_in_leaderboard` 与 `opt_in_game_ids`。
  4. `export_static_site(..., benchmark_ver: int = 1)`：`benchmark_ver == 2` 时在 `index.json` 顶层写入 `benchmark_version: 2`；在 `runs[]` 保留 `seed`/`oae_score`/`reflection_calls`/`stop_reason`；在 `attempts_index[]` 顶层显式写入 `level_index`/`ref_steps`/`oae_efficiency`/`reflection_calls`/`reset_count`/`seed`；在 `official` 与 `official_groups[]` 写入 `opt_in_leaderboard` 与 `opt_in_game_ids`；导出回放 `.json` 时完整保留 `reflections[]`。
- **验收命令**：
  ```bash
  PYTHONPATH=src /Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/pytest tests/v2/test_v2_db_exporter.py tests/storage/
  ```

### Ticket 06 — Web 前端 v2 OAE 榜单视图与 3D 回放反思/规则本演化面板
- **工单文件**：`.scratch/v2-witnessbench/issues/06-v2-web-oae-leaderboard-and-reflections.md`
- **Blocked by**：`None (can start immediately)`
- **Owned Files（独占写权限）**：
  - `web/src/types.ts`
  - `web/src/components/rankingTable.ts`
  - `web/src/pages/LeaderboardPage.ts`
  - `web/src/pages/RunDetailPage.ts`
  - `web/src/pages/ParallelReplayPage.ts`
  - `web/src/styles.css`
  - `web/src/components/__tests__/v2LeaderboardAndReflections.test.ts`
- **核心交付与冻结 JSON 接缝**：
  1. `types.ts` 与 Ticket `05` 严格对齐：`StaticIndexData.benchmark_version?: 1 | 2`；`OfficialSection` / `OfficialCohortGroup` 新增 `opt_in_leaderboard?: LeaderboardEntry[]`、`opt_in_game_ids?: string[]`；`RunRecord` 新增 `seed?: number`, `oae_score?: number`, `reflection_calls?: number`, `stop_reason?: string`；`LeaderboardEntry` 新增 `oae_score?: number`, `oae_std?: number | null`, `seeds_count?: number`, `reflection_calls?: number`；`AttemptIndexEntry` 新增 `level_index?: number`, `ref_steps?: number`, `oae_efficiency?: number`, `reflection_calls?: number`, `reset_count?: number`, `seed?: number`；`CompactReplay` 新增 `reflections?: ReflectionReplayEntry[]`（`call_idx` 单关 `1`-based）。
  2. `LeaderboardPage.ts` 与 `rankingTable.ts`：`benchmark_version === 2` 时表头切换为 `OAE Score (0–100)`（含 `±oae_std`）、`Levels Beaten (x/36)`、`Steps`、`Reflections`（隐藏 Speed Bonus），展示 12 Core 主榜、`partial_leaderboard` 与 `opt_in_leaderboard`；前端 `aggregateRunsFrontend` 同步实现按最新已完成 `batch_id` 内去重 `seed` 求均值/`ddof=1` 标准差再求 12 Core 算术均值。
  3. `RunDetailPage.ts` 与 `ParallelReplayPage.ts`：单局详情页在 `level_index` 存在时按 `level_index` 升序（`1 → 2 → 3`）排列关卡并直接读取 `attempts_index` 展示 `oae_efficiency`/`ref_steps`/`reflection_calls`/`reset_count`；3D 回放页在 `replay.reflections` 非空时渲染 **Reflection & Rule Book** 演化时间轴面板，按 `call_idx === turn_idx`（`1`-based）随 3D 回放进度同步高亮当前轮次 `<meta>`、增删规则与 `rules_after`（标注 `[carried]`）。
- **验收命令**：
  ```bash
  cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2/web && npm test && npm run build
  ```

### Ticket 07 — `pgb --ver 1|2` 全子命令闭环、断点续跑/多种子端到端集成与文档收尾
- **工单文件**：`.scratch/v2-witnessbench/issues/07-v2-cli-e2e-integration-and-docs.md`
- **Blocked by**：`02`, `03`, `04`, `05`, `06`
- **Owned Files（独占写权限）**：
  - `src/puregamebench/cli.py`
  - `run.py`
  - `tests/v2/test_v2_cli_e2e.py`
  - `tests/core/test_display_exporter_cli.py`
  - `tests/core/test_eco_mode.py`
  - `cli/tests/test_leaderboard_agent.py`
  - `README.md`
  - `README.zh.md`
  - `docs/architecture.md`
- **核心交付要点**：
  1. `cli.py` 作为极薄 CLI 解析与连接层，在 `run`、`list-games`、`verify-suite`、`leaderboard {show,build,serve,backup,rename}` 上挂载 `--ver {1,2}`（默认 `2`）并传入 `resolve_paths(..., ver=args.ver)`；`pgb leaderboard show --suite legacy` 固定路由至 v1 `benchmark.db`；`run.py` 旧版兼容脚本转发参数固定补 `"--ver", "1"`；v1 中断续跑提示显式附带 `--ver 1`，并同步为 `test_display_exporter_cli.py`、`test_eco_mode.py`、`cli/tests/test_leaderboard_agent.py` 中的既有 v1 CLI 调用补齐显式 `--ver 1`（绝不改动 `cli/puregamebench_cli/**` 业务代码）。
  2. `pgb run` 新增 `--seeds N`（默认 `1`），拦截 `--ver 2 --eco` 与 `--ver 2 --tier easy|medium`（退出码 `2`），将 `BenchmarkDB` 适配为 `V2PersistenceSink` 注入 `v2.runner.run_v2_batch`；`pgb verify-suite --ver 2` 同时校验 v1 套件哈希、66 关 `v2_ref_steps.json` 及经 `V2GameAdapter` 的 Witness 回放通关性。
  3. 编写端到端离线 Mock 集成测试（多 `seed` → L2 中断 → `--resume` 检查点续跑 → `leaderboard show` → `leaderboard build` 到 `data/site/v2/`），更新 `README.md`、`README.zh.md` 与 `docs/architecture.md`，跑通全仓 Python + Web 构建回归。
- **全量总验收命令**：
  ```bash
  cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2/web && npm test && npm run build
  cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2 && PYTHONPATH=src /Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/pytest tests/ cli/tests/
  cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2 && PYTHONPATH=src /Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/python -m puregamebench.cli verify-suite --ver 2
  ```
