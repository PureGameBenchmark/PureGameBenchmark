# PureGameBenchmark v2（WitnessBench 范式）实施总计划与并行切片 DAG

- **日期**：2026-12-26
- **状态**：就绪可执行（Stage 2 `/to-tickets` 拆解完成，供审校与并行 TDD Worker 领单）
- **上游定稿设计**：`docs/superpowers/specs/2026-12-26-v2-witnessbench-design.md`（commit `f9d56de`）
- **本地工单目录**：`.scratch/v2-witnessbench/issues/01-*.md` .. `07-*.md`（仅本地工作区跟踪，不入 Git）
- **工作区约束**：所有开发与测试**仅限** `/Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2`（分支 `feat/v2-witnessbench`），严禁修改主仓 `/Users/dfbb/Sites/ai-infra/PureGameBenchmark`。

---

## 1. 切片拓扑与并行调度波次（Execution Waves & Blocking DAG）

本计划遵循 `to-tickets` 垂直追踪弹（Tracer-Bullet）与 `codebase-design` 深模块解耦原则，将全部工作拆解为 **7 张内聚工单、3 个执行波次**。同一波次内所有并行工单的**写文件集合两两严格不相交（Zero File Collision）**。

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
| **Wave 1（地基与前端先行）** | `01` + `06` | **2 并行** | 无前置依赖，立即并行启动（Python 协议层与 TypeScript 前端完全无交集） |
| **Wave 2（核心模块四路扇出）** | `02` + `03` + `04` + `05`（若 `06` 未完可继续并行） | **4–5 并行** | `01` 完成并合入后立即四路扇出；各 Worker 仅依赖 `v2/protocol.py` 契约，写文件零重叠 |
| **Wave 3（CLI 总装与全量验收）** | `07` | **1 收敛** | `02`、`03`、`04`、`05`、`06` 全部绿灯合入后执行 CLI 贯通、前端打包与端到端回归 |

---

## 2. 工单清单、阻塞边与严格独占文件所有权（Disjoint File Ownership）

> **并行 Worker 铁律**：每个 TDD Worker **仅允许新增或修改本工单 `Owned Files` 列出的路径**；表中未列出的仓库现有文件一律只读。若发现跨切片契约问题，须升级给 Coordinator，严禁越界改他人文件。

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
- **核心交付要点**：
  1. `RuntimePaths.benchmark_ver: Literal[1, 2] = 1` 与 `resolve_paths(..., ver: int = 1)` **Python 默认值保持 `1`**（保护未改动的 `cli/` 包装器不串库）；`ver=2` 时 `db_path` 返回 `<data_dir>/benchmark_v2.db`、`site_dir` 返回 `<data_dir>/site/v2/`，`logs_dir` 与 `replays_dir` 保持不变。
  2. `LLMClient.chat(..., tools: Sequence[dict[str, Any]] | None = None)`：当 `not tools` 时跳过 Schema 转换并在 `anthropic_message`、`openai_completion`、`openai_response` 三种协议请求体中省略 `tools` 字段，保持 `thinking` 与 `stop_reason == "max_tokens"` 行为不变。
  3. `v2/protocol.py`：定义预算常量（`300/150/16/15/2/5`）、`V2_RULES_VERSION = "v2-oae-1.0"`、OAE 评分与边际增量函数（`compute_oae_level_score`、`compute_oae_game_score`、`compute_oae_marginal_deltas`），以及供 `03` 与 `04` 解耦对接的 `V2EnvAdapter` `Protocol`、`PlanAction`、`AtomicStepResult`、`ReflectionRecord`、`EpisodeCheckpoint`、`EpisodeResult` 数据结构。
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
  1. `select_v2_levels(puzzles)`：取 `tier == "hard"` 按 `(float(primary), id)` 降序前 3 题，再按同键升序排列为 `L1..L3`。
  2. `compute_ref_steps(plugin, puzzle)`：19 个完全信息游戏重放 `witness` 统计精确原子步数；`minesweeper` 取内置无猜逻辑求解器路径 `reveal` 步数（`92/117/89`）；`guess` 实现确定性最大香农熵候选集求解器（固定规范首猜、`>2000` 候选等步长子集评估、字典序决胜）；`blackbox` 实现固定种子一致样本贪心选端口 + 8×8 精确回溯验证不存在异签名一致配置的唯一性停止条件（`发射光线数 + 1`）。
  3. 生成并冻结 `suites/official/v2_ref_steps.json`，提供 `load_v2_ref_steps()`、`verify_v2_ref_steps()` 与联合摘要 `compute_v2_manifest_hash(official_manifest_hash, v2_ref_steps_bytes)`。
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
- **严禁触碰**：`src/puregamebench/games/**`（22 个 v1 游戏引擎与渲染器必须零改动）。
- **核心交付要点**：
  1. 表驱动实现 `V2GameAdapter(plugin, puzzle)`（满足 `v2/protocol.py` 中的 `V2EnvAdapter` 契约）：生成零规则描述的 `action_schemas()`，暴露统一 `reset`（状态未变记 `noop_reset` 扣 1 步），映射中性动作别名（`auto_sweep`、`place_pair`/`remove_pair`、`set_link`）。
  2. `render_neutral_state()`：过滤 `render_ascii()` 内嵌的规则/目标/违规统计行（`flip`、`pegs`、`kakuro`、`yinyang`、`minesweeper` 等），补齐 `bridge_lab`（去文案结构数值 JSON）、`tangram`（各块基元与目标多边形 $\mathbb{Q}(\sqrt{2})$ 顶点）、`blackbox`（坐标数 `N`）、`marble_run`（尺寸与库存）公开输入参数。
  3. 浅拷贝 `PuzzleSpec` / `LevelLimits` 解除内部次数锁死（`guess` `max_guesses=300`；`blackbox` `max_rays=32` 且错误 `submit` 后重建重放已测端口与标记；`bridge_lab` `max_steps=300`；`tangram` `_game.max_submits=300`）；不可恢复死局/踩雷记录终态帧后自动重置并返回 `"STATE_RESET: board returned to initial state"`。
  4. 按 `cap = min(16, remaining_level_steps)` 展开/切片动作，向底层传入充裕 `StepBudget(999_999, 999_999, 16)`（仅 `freecell` `auto_sweep` 传 `remaining_steps=cap`），每项实际执行动作按 `max(1, outcome.steps_delta)` 计步，并按 A/B/C/D 四类分层脱敏反馈。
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
  4. `v2/runner.py`：驱动 3 关串行 Episode（及多模型/多游戏/多种子并发池调度入口），执行 `300/150/16/5` 终止判定与 `stop_reason == "max_tokens"` 截断保护，发射兼容 TUI/Headless/WebLive 的 `EventBus` 事件（单关 `score` 传边际增量 $\Delta \mathrm{Score}_g$），以 `attempt_id = f"v2_{uuid_hex}"` 写入 `RawTrajectoryWriter`（`.jsonl`）和带 `reflections[]` 的 `write_replay_atomic`（`.json`），支持关卡检查点回调与断点恢复。单元测试通过实现 `V2EnvAdapter` 的轻量内存假环境覆盖全部分支。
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
- **核心交付要点**：
  1. `BenchmarkDB` 幂等迁移/建表支持 v2 扩展列：`runs`（`benchmark_version`, `seed`, `oae_score`, `reflection_calls`, `stop_reason`, `episode_state_json`）与 `level_attempts`（`level_index`, `ref_steps`, `oae_efficiency`, `reflection_calls`, `reset_count`），保持 v1 `benchmark.db` 全部查询与事务语义不变。
  2. 提供 v2 Episode 写入/检查点更新与 `(model, thinking, llm_type, game_id, seed)` 续跑状态查询；确保 `game_won` / `level_budget` / `call_budget` / `invalid_reply_limit` 的标准 3 关 Episode 均存 `is_complete = 1, total_count = 3`，`level_attempts.terminal` 仅存合法 `TerminalReason` 枚举值。
  3. 实现 `db.query_v2_leaderboard()`：过滤 `rules_version == "v2-oae-1.0"`，按每个 `(model, thinking, agent, game_id)` 最新完整批次内的全部已完成 `seed` 计算均值 `oae_score`、样本标准差 `oae_std`（单 seed 为 `None`）、`seeds_count` 与平均通关数，再对 12 Core 游戏求算术均值（`0.00–100.00`，`max_weighted_score = 100.0`）划分主榜与 Partial Core 榜，并汇总 10 Opt-In 分区数据。
  4. `export_static_site(..., benchmark_ver: int = 1)`：`benchmark_ver == 2` 时在 `index.json` 顶层写入 `benchmark_version: 2` 及 v2 榜单结构，清洗导出 `<attempt_id>.json` 回放时完整保留 `reflections[]` 与 v2 字段。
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
- **核心交付要点**：
  1. `types.ts` 扩展可选字段：`StaticIndexData.benchmark_version?: 1 | 2`，`RunRecord` / `LeaderboardEntry` 的 `oae_score?`, `oae_std?`, `seeds_count?`, `reflection_calls?`, `stop_reason?`，以及 `CompactReplay.reflections?: ReflectionReplayEntry[]` 与关卡级 OAE 元数据。
  2. `LeaderboardPage.ts` 与 `rankingTable.ts`：当 `benchmark_version === 2` 时，列标题切换为 `OAE Score (0–100)`（含 `±std`）、`Levels Beaten (x/36)`、`Steps`、`Reflections`（隐藏 v1 Speed Bonus），前端 `aggregateRunsFrontend` 同步支持 v2 多 `seed` 先求单游戏均值再求 12 Core 算术均值（`0–100`）。
  3. `RunDetailPage.ts` 与 `ParallelReplayPage.ts`：展示关卡 `oae_efficiency`、`ref_steps`、`reflection_calls`、`reset_count`；当 `replay.reflections` 非空时，在 3D 回放页旁侧/下方渲染 **Reflection & Rule Book** 演化时间轴面板，随当前 `turn_idx` 高亮对应 `call_idx` 的 `<meta>`、新增/删除规则与 `rules_after`（标注 `[carried]`）。v1 数据下行为 100% 不变。
- **验收命令**：
  ```bash
  cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2/web && npm test && npm run build
  ```

### Ticket 07 — `pgb --ver 1|2` 全子命令闭环、断点续跑/多种子端到端集成与文档收尾
- **工单文件**：`.scratch/v2-witnessbench/issues/07-v2-cli-e2e-integration-and-docs.md`
- **Blocked by**：`02`, `03`, `04`, `05`, `06`
- **Owned Files（独占写权限）**：
  - `src/puregamebench/cli.py`
  - `tests/v2/test_v2_cli_e2e.py`
  - `README.md`
  - `README.zh.md`
  - `docs/architecture.md`
- **核心交付要点**：
  1. `cli.py` 在 `run`、`list-games`、`verify-suite`、`leaderboard {show,build,serve,backup,rename}` 上统一挂载 `--ver {1,2}`（默认 `2`），显式传入 `resolve_paths(..., ver=args.ver)`；`run` 新增 `--seeds N`（默认 `1`），拦截 `--ver 2 --eco` 与 `--ver 2 --tier easy|medium`（退出码 `2`）；v1 中断续跑提示补齐 `--ver 1`。
  2. 连通 `pgb verify-suite --ver 2`（同时校验 v1 套件哈希、66 关 `v2_ref_steps.json` 及经 `V2GameAdapter` 的 Witness 回放通关性）与 `pgb run --ver 2`（串联 `baselines` + `V2GameAdapter` + `v2/runner` + `BenchmarkDB` + `--resume` + `--seeds` + 终端/Web 实时显示）。
  3. 编写端到端离线 Mock 集成测试（覆盖多 seed 运行、L2 中途中断、`--resume` 检查点续跑、终端榜单与 `data/site/v2/` 静态导出），更新 `README.md`、`README.zh.md` 与 `docs/architecture.md`，完成前端构建与全仓回归测试。
- **全量总验收命令**：
  ```bash
  cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2/web && npm test && npm run build
  cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2 && PYTHONPATH=src /Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/pytest tests/ cli/tests/
  cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2 && PYTHONPATH=src /Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/python -m puregamebench.cli verify-suite --ver 2
  ```
