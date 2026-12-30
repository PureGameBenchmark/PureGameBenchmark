# PureGameBenchmark v1 / v2 物理拆分、WitnessBench 全量迁移与双版本发布实施总计划

- **日期**：`2026-12-29`
- **状态**：Finalized（已合入 Stage 4 Carbon 计划审校 5 项 Must-Fix 与 2 项 Trim-Bloat）
- **上游定稿规格**：`docs/superpowers/specs/2026-12-29-v1-v2-full-split-design.md`（commit `05e516b`）
- **关联规范与 ADR**：`docs/superpowers/specs/2026-12-26-v2-witnessbench-design.md`、`docs/adr/0001`–`0004`
- **本地垂直切片工单**：`.scratch/v1-v2-full-split/issues/01-*.md` .. `10-*.md`（仅本地文件跟踪，不创建外部 GitHub Issue）
- **工作区与安全边界**：
  - 开发与测试仅限 `/Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2`（分支 `feat/v2-witnessbench`），严禁修改主仓 `/Users/dfbb/Sites/ai-infra/PureGameBenchmark` 或共享虚拟环境 `.venv`。
  - 主仓 `data/` 在实现与测试期间全程只读；迁移与站点测试一律使用 `tmp_path` 临时库与临时目录。
  - Python 解释器统一使用 `/Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/python`。注意该共享 `.venv` 的 `site-packages` 含有指向主仓 `/Users/dfbb/Sites/ai-infra/PureGameBenchmark/src` 的 `_editable_impl_puregamebench.pth` 与 `puregamebench-0.1.0.dist-info`：**所有派生 `sys.executable` 子进程加载 `puregamebench*` 的单测必须显式注入当前子树的 `PYTHONPATH`**，且两侧 `test_packaging.py` 必须改为校验当前子树 `puregamebench.__file__` 归属与本地 `pyproject.toml` `pgb` 入口声明（防止 `.dist-info` 假阳性与 `.pth` 串包）。

---

## 1. 切片架构、Expand–Contract 策略与并行波次 DAG

本计划遵循 `to-tickets` 垂直追踪弹（Tracer-Bullet）与 **Expand–Contract** 宽重构解耦原则，以及 `codebase-design` 深模块接缝（Seam）原则，将定稿规格全部 11 项实施决策（R1–R11）、30 条 User Stories（US1–US30）与 5 大测试接缝拆解为 **10 张聚焦工单、4 个调度波次**。

### 为什么对 v2 旧 v1 四模块删除采用 Expand–Contract？

现状扫描表明，待从 `v2/` 物理删除的 4 个旧 v1 模块（`core/runner.py`、`core/orchestrator.py`、`core/context.py`、`storage/eco.py`）同时被三处独立目录引用：
1. `v2/src/puregamebench/cli.py`（引用 `core.orchestrator` 与 `storage.eco`）；
2. `v2/cli/puregamebench_cli/{cli,orchestrator,reconciler,runner}.py` 及 `v2/cli/tests/test_leaderboard_agent.py`；
3. `v2/tests/{core,games}/**`（含 16 个导入 `puregamebench.core.runner.run_level` 的游戏单测及 `test_llm_client.py`、`test_display_exporter_cli.py`、`test_config_legacy.py` 等）。

为严格满足规格 R5「1. 解除 `core/__init__.py`、`cli.py`、`v2/cli/` 与 `v2/tests/` 对旧模块的导入 → 2. 迁移仍被使用的函数（实测 `v2/` 运行时对四模块零函数依赖）→ 3. 确认 v2 测试全绿后再物理删除四模块并重跑测试」，并允许 `v2/cli/`（Ticket `06`）与 `v2/tests/`（Ticket `07`）在 Wave 3 真正无冲突并行：
- **Wave 1（Foundation）**：Ticket `01` 完成物理双树复制、软链与工程配置、双锚点 `resolve_paths()` 与根分发器 `run.py` / `run_cli.py`，清理根目录遗留源码树。
- **Wave 2（Expand & Orthogonal Slices，4 路并行）**：Ticket `02` 收敛冻结 `v1/`；Ticket `03` 裁剪 `v2/` 66 关套件并纯净化 `v2/src/`（解除 `v2/src/` 对旧四模块的导入，但**暂留该 4 个文件于磁盘不动**）；Ticket `04` 纯净化 `v2/web/`；Ticket `05` 实现只读扫描与原子迁移脚本 `scripts/prune_and_migrate_v1_data.py`。
- **Wave 3（Migrate Callers & Assembly，4 路并行）**：Ticket `06` 将 `v2/cli/` 迁至 stdio MCP + `V2GameAdapter` 并解除旧四模块导入；Ticket `07` 将 `v2/tests/` 全量行为迁至 66 关与 `V2GameAdapter`/`v2.runner` 并解除旧四模块导入；Ticket `08` 基于已就绪的双版导出器与前端实现 `scripts/build_pages.py`；Ticket `09` 完成 `GLOSSARY-MAP.md`、双树 `GLOSSARY.md`、ADR 0004 与中英文文档。
- **Wave 4（Contract & Full-Repo Gate）**：Ticket `10` 在验证 `v2` 全树零残留引用且测试全绿后，物理删除 `v2/src/` 中该 4 个旧 v1 模块，并执行三进程 Python + 双树前端全栈回归门禁与反过度设计核查。

```mermaid
flowchart LR
  T01["01: 双树骨架、工程配置与根进程分发器"]
  T02["02: v1 冻结、剥离 WitnessBench 与导出加固"]
  T03["03: v2 66 关裁剪、V2GameAdapter 与核心运行时 (Expand)"]
  T04["04: v2/web 纯 WitnessBench 前端与互跳"]
  T05["05: v1 历史数据只读清洗与原子迁移脚本"]
  T06["06: v2/cli stdio MCP、违规熔断与同榜入库"]
  T07["07: v2/tests 22 游戏与核心行为全量迁移"]
  T08["08: build_pages 双版站点组装、脱敏门禁与预览"]
  T09["09: GLOSSARY-MAP、双树词汇表、ADR 0004 与文档"]
  T10["10: v2 旧四模块物理删除 (Contract) 与三树全栈门禁"]

  T01 --> T02
  T01 --> T03
  T01 --> T04
  T01 --> T05

  T03 --> T06
  T03 --> T07
  T02 --> T08
  T03 --> T08
  T04 --> T08
  T02 --> T09
  T03 --> T09

  T02 --> T10
  T03 --> T10
  T04 --> T10
  T05 --> T10
  T06 --> T10
  T07 --> T10
  T08 --> T10
  T09 --> T10
```

| 波次 | 并行工单 | 并发度 | 解锁前置条件 | 波次目标 |
| :--- | :--- | :---: | :--- | :--- |
| **Wave 1** | `01` | **1** | 无（立即启动） | 建立 `v1/` 与 `v2/` 自足物理骨架、双锚点路径基座、根 `pytest.ini`/`.gitignore` 与根分发器 `run.py`/`run_cli.py` |
| **Wave 2** | `02` + `03` + `04` + `05` | **4 并行** | `01` 完成 | 四路正交推进 `v1/` 纯净化、`v2/` 套件与核心运行时（Expand）、`v2/web/` 纯净化、`prune_and_migrate_v1_data.py` |
| **Wave 3** | `06` + `07` + `08` + `09` | **4 并行** | `06,07` 待 `03`；`08` 待 `02,03,04`；`09` 待 `02,03` | 四路正交推进 `v2/cli/` MCP 迁移、`v2/tests/` 行为迁移、`build_pages.py` 双站组装、领域词汇表与 ADR/README 文档 |
| **Wave 4** | `10` | **1** | `02..09` 全部完成 | 物理删除 `v2/src/` 4 个旧 v1 模块（Contract），跑通三进程 Python + 双前端单测与构建全量门禁 |

> **全局文件域不相交性质（Global Frontier Disjointness）**：不仅同一 Wave 内的并行工单文件域严格零交叉，**中间全部 8 张工单（`02`–`09`）彼此之间的 `Exact Allowed Files` 在全仓范围内也两两完全不相交**。无论 Stage 5 采用按波次栅栏调度还是纯 DAG Frontier 调度，均不可能发生任何并发写冲突。

---

## 2. 工单清单、阻塞边与独占文件域（Exact Allowed Files）

> **Stage 5 `/tdd` Worker 铁律**：
> 1. 每名 Worker **仅允许新增、修改或删除本工单 `Exact Allowed Files` 明确列出的路径**；其他文件一律只读。
> 2. 严格遵守 **零过度设计 / 零防御式编程**：只实现定稿规格 R1–R11 明确要求的行为，严禁引入跨树 `common/` 包、Vitest、`--publish-gh-pages` Git 自动化、额外抽象工厂或重构 22 个引擎内部的 `Tier` / `LevelLimits` / `Chance`。
> 3. 严禁修改主仓 `/Users/dfbb/Sites/ai-infra/PureGameBenchmark` 或提交 `data/`、`node_modules`、`web/dist` 构建产物。

| 编号 | 波次 | 工单文件与标题 | Blocked by | Exact Allowed Files（独占写权限） |
| :---: | :---: | :--- | :---: | :--- |
| **01** | W1 | `01-dual-tree-scaffold-and-root-dispatch.md`<br>物理双树骨架创建、根工程配置与根进程隔离分发器 | None | 根 `run.py`, `run_cli.py`, `_root_dispatch.py`, `pytest.ini`, `.gitignore`, `tests/test_root_dispatch.py`；迁出并移除根遗留 `src/`, `suites/`, `web/`, `cli/`, `pyproject.toml`, `GLOSSARY.md` 与旧 `tests/__init__.py` 及 `tests/{core,fixtures,games,storage,suites,v2}/`（不在根目录新建 `scripts/__init__.py` 或 `tests/__init__.py`）；初始化 `v1/**` 与 `v2/**` 双树副本、软链（`README.md`, `LICENSE`, `v2/web/node_modules`）及双锚点 `paths.py` 基座 |
| **02** | W2 | `02-v1-freeze-and-witnessbench-strip.md`<br>`v1/` 冻结、WitnessBench 剥离、导出重试去重脱敏与前端互跳 | `01` | `v1/run.py`, `v1/pyproject.toml`, `v1/src/**`（含删 `v1/src/puregamebench/v2/**`）, 仅删 `v1/suites/official/v2_ref_steps.json`（22 个 `<game_id>.json` 与 `manifest.json` 严禁改动）, `v1/tests/**`（含删 `v1/tests/v2/**`）, `v1/cli/**`, `v1/web/src/**`, `v1/web/index.html`, `v1/web/package.json`, `v1/web/tsconfig.json`, `v1/web/vite.config.ts` |
| **03** | W2 | `03-v2-suite-crop-and-core-runtime-purification.md`<br>`v2/` 66 关官方套件裁剪、`V2GameAdapter` 加固与纯 WitnessBench 核心运行时收敛 | `01` | `v2/run.py`, `v2/pyproject.toml`, `v2/suites/**`, `v2/src/**`（**Expand 约束**：暂不修改亦不删除 `v2/src/puregamebench/core/{runner,orchestrator,context}.py` 与 `v2/src/puregamebench/storage/eco.py`，留待 Ticket `10` 物理收缩）, `v2/tests/v2/**`, `tests/test_cross_tree_suites.py` |
| **04** | W2 | `04-v2-web-pure-witnessbench-frontend.md`<br>`v2/web/` 纯 WitnessBench 前端收敛、CLI 无反思回放兼容与跨版互跳 | `01` | `v2/web/src/**`, `v2/web/index.html`, `v2/web/package.json`, `v2/web/tsconfig.json`, `v2/web/vite.config.ts` |
| **05** | W2 | `05-v1-data-prune-and-migrate-script.md`<br>v1 历史数据只读扫描、去重清洗与原子迁移脚本 | `01` | `scripts/prune_and_migrate_v1_data.py`, `tests/test_prune_and_migrate_v1_data.py` |
| **06** | W3 | `06-v2-cli-mcp-witnessbench-migration.md`<br>`v2/cli/` stdio MCP 匿名协议、流式违规熔断、Codex 审计与 OAE 同榜入库 | `03` | `v2/cli/**` |
| **07** | W3 | `07-v2-tests-full-behavioral-migration.md`<br>`v2/tests/` 22 游戏与核心套件可观测行为全量迁移（解耦旧 v1 四模块） | `03` | `v2/tests/core/**`, `v2/tests/games/**`, `v2/tests/storage/**`, `v2/tests/suites/**`, `v2/tests/fixtures/**` |
| **08** | W3 | `08-dual-version-build-pages-and-preview.md`<br>双版本静态站点构建、敏感字段门禁、同级目录原子替换与本地预览脚本 | `02`, `03`, `04` | `scripts/build_pages.py`, `tests/test_build_pages.py` |
| **09** | W3 | `09-domain-glossaries-adr0004-and-docs.md`<br>限界上下文词汇表映射、ADR 0004 与双语项目文档同步 | `02`, `03` | `GLOSSARY-MAP.md`, `v1/GLOSSARY.md`, `v2/GLOSSARY.md`, `docs/adr/0004-v1-v2-full-directory-and-data-isolation.md`, `docs/architecture.md`, `README.md`, `README.zh.md` |
| **10** | W4 | `10-v2-legacy-modules-contract-and-final-gate.md`<br>`v2/src/` 旧 v1 四模块物理收缩（Contract）与三进程全栈验收门禁 | `02`–`09` | 物理删除 `v2/src/puregamebench/core/runner.py`, `v2/src/puregamebench/core/orchestrator.py`, `v2/src/puregamebench/core/context.py`, `v2/src/puregamebench/storage/eco.py`；在 `tests/test_cross_tree_suites.py` 增补模块物理不存在与跨树零互导门禁断言 |

---

## 3. 跨工单冻结接口与关键契约（Frozen Seams）

### 3.1 工程配置与软链拓扑（Ticket `01` 冻结）
- **根 `pytest.ini`**：`testpaths = tests`、`norecursedirs = v1 v2 data .*`。
- **`v1/pyproject.toml`**：`[tool.pytest.ini_options]` 设 `testpaths = ["tests", "cli/tests"]`、`pythonpath = ["src", "cli", "."]`（确保无参 `pytest` 同时覆盖 `cli/tests`，且 `v1/tests` 中 `import run` 直接导入 `v1/run.py`）。
- **`v2/pyproject.toml`**：`[tool.pytest.ini_options]` 设 `testpaths = ["tests", "cli/tests"]`、`pythonpath = ["src", "cli"]`。
- **包元数据有效路径**：Hatchling 要求 `readme` 位于项目目录内；`v1/` 与 `v2/` 下分别建立相对软链 `README.md -> ../README.md` 与 `LICENSE -> ../LICENSE`，使两份 `pyproject.toml` 的 `readme = "README.md"` 与 `license = { file = "LICENSE" }` 在 wheel/sdist 构建时均合法有效。
- **前端依赖软链与 `.gitignore`**：将现有未跟踪 `web/node_modules` 移至 `v1/web/node_modules`，并创建相对软链 `v2/web/node_modules -> ../../v1/web/node_modules`。根 `.gitignore` 同时写入 `**/node_modules/` 与 `**/node_modules`（不带尾斜杠以匹配符号链接）、`v*/web/dist/`、`v*/suites/custom/*`、`!v*/suites/custom/.gitkeep` 及 `data/`。

### 3.2 双锚点 `resolve_paths()`（Ticket `01` 建立基座，Ticket `02`/`03` 移除版本分支）
- 由模块自身 `Path(__file__).resolve()` 推导，不依赖 `Path.cwd()`：
  - `version_root` = `<repo_root>/v1` 或 `<repo_root>/v2`（源码检出态），承载 `suites/official`、`suites/custom`、`web/dist` 及 `RuntimePaths.repo_root`（供 `cli/` MCP 子进程 `sandbox.repo_root` 定位当前版本根）。
  - `project_root` = `<repo_root>`（`version_root.parent`），承载共享 `config.yaml` 与默认数据目录 `data/v1` 或 `data/v2`。
- `config.yaml` 查找优先级：显式 `--config` → 从 `version_root` 向上查找止于 `project_root`；**彻底移除 `(cwd / "config.yaml").is_file()` 隐式优先分支**。
- `data_dir` 查找优先级：显式 `--data-dir` → `PGB_DATA_DIR` → 默认 `<project_root>/data/v1`（v1）或 `<project_root>/data/v2`（v2）。显式传入 `<dir>` 直接作为最终 `data_dir`，**绝不追加 `/v1` 或 `/v2`**。
- 数据库与子目录：v1 为 `<data_dir>/benchmark_v1.db`，v2 为 `<data_dir>/benchmark_v2.db`；两侧同级统一放置 `logs/`、`replays/`、`site/`（v2 不再使用 `site/v2/`）。

### 3.3 `v2/src/` 与 `v2/cli/` 共享运行时接缝（Ticket `03` 冻结供 Ticket `06`/`07` 消费）
1. **官方套件加载自校验**：`v2/src/puregamebench/suites/loader.py` 的 `load_suite("official", paths)` 直接按文件顺序加载每游戏 3 关（`suite_id == "v2.0"`），内聚调用 `load_v2_ref_steps` + 原序 `verify_v2_ref_steps`（校验前严禁重排），并将 `LoadedSuite.manifest_hash` 设为 `compute_v2_manifest_hash(raw_manifest_hash, v2_ref_steps_bytes)`。`list-games`、`verify-suite`、`run` 与 `v2/cli` 自动共享同一校验与同一 `suite_manifest_hash`。
2. **`V2GameAdapter.execute_plan()` 计划上限与计步不变量**：
   - 签名：`execute_plan(self, actions: Sequence[PlanAction], remaining_level_steps: int, *, plan_cap: int | None = V2_PLAN_CAP) -> PlanExecutionResult`。API Harness 默认 `plan_cap=16`，`v2/cli` 传入 `plan_cap=None`（仅受 `remaining_level_steps` 300 步切片约束）。
   - 任意已执行动作请求满足 `1 <= steps_consumed <= remaining_budget`；`marble_run.remove_blocks` 计步下界为 `max(1, len(cells), steps_delta)`；`noop_reset` 至少计 `1` 步；第 300 步恰好通关时 `solved` 优先于 `out_of_steps`；`STATE_RESET` 在 `frames` 末尾追加重置后的初始棋盘快照；22 游戏统一将语法、坐标越界、参数类型错误识别为语法/参数错误而非 `REJECTED`。
3. **完成态与同榜持久化冻结 Python 签名**：
   - `V2_COMPLETE_STOP_REASONS` 纳入 `"policy_violation"` 与 `"cli_exited_early"`（并在 `V2_STOP_TO_TERMINAL` 映射对应终局原因）。
   - `V2LevelAttemptRecord` 新增字段 `tool_calls: int | None = None` 与 `extra_metrics: dict[str, Any] = field(default_factory=dict)`：`_DBV2PersistenceSink` 将 `attempt.tool_calls if attempt.tool_calls is not None else attempt.reflection_calls` 写入 `level_attempts.tool_calls`，将 `attempt.reflection_calls` 写入 `level_attempts.reflection_calls`，并将 `attempt.extra_metrics` 序列化写入 `extra_metrics_json`（API Harness 不传 `tool_calls` 时自动回退为反思次数；CLI Agent 显式传 `tool_calls=<真实 MCP 调用数>`、`reflection_calls=0`）。
   - 单事务提交签名：`V2PersistenceSink.on_level_attempt_finished(self, run_id: str, attempt: V2LevelAttemptRecord, *, checkpoint: EpisodeCheckpoint | None = None) -> None`——当传入 `checkpoint`（已通关关卡）时，`_DBV2PersistenceSink` 在单次 `_enqueue` 的**同一个 SQLite 事务**内原子落盘 `level_attempts` 插入与 `runs.episode_state_json` 更新。
   - 跨 Harness 恢复校验签名：`BenchmarkDB.check_batch_harness(self, batch_id: str, *, expected_cli: bool) -> str | None`——依据 `batches` / `runs.llm_type in {"claude_code_cli", "codex_cli"}` 判定批次所属 Harness，不匹配时返回清晰错误字符串供 `run.py --resume` 与 `run_cli.py --resume` 立即报错拒绝（匹配或新批次返回 `None`）。
   - 回放落盘入口：`v2/cli` 复用 `puregamebench.storage.replay.write_replay_atomic` 输出对齐前端 `CompactReplay` TypeScript 接口形状的 JSON 字典（省略可选的 `reflections` 字段）。

---

## 4. 定稿规格追溯矩阵（30 User Stories & R1–R11 & 5 Testing Seams）

### 4.1 实施章节（R1–R11）与测试接缝（Seam 1–5）映射

| 规格章节 / 测试接缝 | 核心要求摘要 | 归属 Ticket |
| :--- | :--- | :--- |
| **R1** 顶层目录与进程隔离 | `v1/`、`v2/` 物理双树、同名包进程隔离、根 `pytest.ini`、`pyproject.toml`、`.gitignore`、移除根遗留目录 | `01`, `10` |
| **R2** 根目录薄分发器与共享配置 | `run.py`/`run_cli.py` `--ver {1,2}` 剥离转发、`--module*` 隐式路由 v1、兄弟 `PYTHONPATH` 剔除、双锚点 `resolve_paths()`、统一 `--resume` 提示 | `01`, `02`, `03`, `06` |
| **R3** `v1/` 冻结与剥离 | 保留 330 关与 v1 2.0 计分/合榜/`v2-s1-*`，剥离 WitnessBench，`exporter.py` 最新 `level_attempt` 去重与脱敏，`v1/web` 加 `../v2/#/` | `02` |
| **R4** `v2/` 的 66 关官方套件 | 物理裁剪 Top-3 `hard` 按 `L1→L2→L3` 落盘、`manifest.json` `v2.0`、`load_suite("official")` 内聚原序 `verify_v2_ref_steps` 与联合哈希、3 关自定义生成器 | `03`, `07` |
| **R5** 纯 WitnessBench 运行时 | `V2GameAdapter` 5 项加固、API Harness 契约、直接建 v2 Schema、单事务检查点、跨 Harness 恢复拒绝、按序解耦并物理删除 4 个旧 v1 模块 | `03`, `06`, `07`, `10` |
| **R6** 纯 v2 前端 | 直读预聚合 OAE 与 `±oae_std`、多 seed 均值之和总量、可选 `reflections` 兼容 CLI 回放、去 Speed Bonus/`legacy`/Tier/`--ver`、加 `../v1/#/` | `04` |
| **R7** `v2/cli/` 的 MCP 评测契约 | 匿名协议 Prompt、零自然语言 `inputSchema`、`plan_cap=None` 300 步预算、单 `attempt_id` 禁重启刷步、无墙钟上限、流式违规杀进程组、Codex `exec` 统一审计、完成态 0 分同榜入库 | `06` |
| **R8** `v2/tests/` 行为迁移映射 | 22 游戏单测适配 3 关、16 个 `run_level` 游戏单测迁至 `V2GameAdapter`/`v2.runner`、套件/存储/TUI/核心单测纯 v2 化、剔除 4 类废弃 v1 测试、禁 skip | `03`, `06`, `07` |
| **R9** v1 历史数据清洗与迁移 | 默认只读 URI dry-run 禁实例化 `BenchmarkDB`、`--apply`、`Connection.backup()` 含 WAL、单事务外键序清理与 `batches` 摘要修正、`VACUUM`/完整性校验、文件复制与原子落盘 | `05` |
| **R10** 双版本静态站点与发布 | 双版 `exporter.py` 脱敏与 `web/dist` 缺失报错、v2 空库/不存在库零落盘导出、`build_pages.py` 组装/敏感扫描/同级目录原子交换/`index.html` 保留 `search+hash`/`--serve`/打印手动 `git worktree` 命令 | `02`, `03`, `04`, `08`, `09` |
| **R11** 领域词汇表、ADR 与文档 | `GLOSSARY-MAP.md`、`v1/GLOSSARY.md`、`v2/GLOSSARY.md`（去 `Tier`）、ADR 0004（含与 ADR 0003 关系）、`docs/architecture.md`、`README.md`、`README.zh.md` | `09` |
| **Seam 1** 根分发器子进程隔离 | `tests/test_root_dispatch.py` | `01` |
| **Seam 2** v1 冻结与 WitnessBench 剥离 | `v1/tests/**`, `v1/cli/tests/**`, `v1/web` `node --import tsx --test` | `02` |
| **Seam 3** v2 套件、适配器与 Harness | `tests/test_cross_tree_suites.py`, `v2/tests/**`, `v2/web` `node --import tsx --test` | `03`, `04`, `07`, `10` |
| **Seam 4** v2 CLI 的 stdio MCP 与沙箱 | `v2/cli/tests/**` | `06` |
| **Seam 5** 数据迁移与 Pages 组装 | `tests/test_prune_and_migrate_v1_data.py`, `tests/test_build_pages.py` | `05`, `08` |

### 4.2 全部 30 条 User Stories 归属核对表

| User Story | 归属 Ticket | User Story | 归属 Ticket | User Story | 归属 Ticket |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **US1** 默认进 v2 与无参帮助 | `01`, `03` | **US11** CLI 零规则泄露 | `06` | **US21** v1 22 JSON 字节与哈希不变 | `02`, `03` |
| **US2** `--ver 1` 运行冻结 v1 | `01`, `02` | **US12** 踩雷/死锁重置不终止 | `03`, `06` | **US22** 迁移默认只读与 `--apply` | `05` |
| **US3** 共用根 `config.yaml` | `01`, `02`, `03` | **US13** 批量动作原子计步与配额 | `03`, `06` | **US23** 目标临时库单事务与源库零改 | `05` |
| **US4** `--config` 覆盖配置 | `01`, `02`, `03` | **US14** CLI 严格单实例串行 | `06` | **US24** 保留最新有效 run 及全部尝试/文件 | `02`, `05` |
| **US5** TUI、Ctrl+C 与退出码透传 | `01` | **US15** 非游戏工具即时熔断违规 | `06` | **US25** 一条命令构建组装双版站点 | `08` |
| **US6** 遗留 `--module*` 自动进 v1 | `01`, `02` | **US16** CLI 与 API 同榜 OAE 及 0 分入榜 | `03`, `04`, `06` | **US26** `--serve` 本地预览跳转与互跳 | `08` |
| **US7** `L1→L2→L3` Episode 与规则继承 | `03` | **US17** v2 演进零 v1 分支负担 | `03`, `04`, `10` | **US27** 脚本不执行 Git，仅打印 `worktree` 命令 | `08`, `09` |
| **US8** `--seeds N` 均值与波动 | `03`, `04` | **US18** 保持 `puregamebench` 包名 | `01`, `02`, `03` | **US28** 根进 v1 与顶栏跨版互跳 | `02`, `04`, `08` |
| **US9** 同事务检查点 `--resume` | `03` | **US19** 22 游戏行为测试全适配 66 关 | `07` | **US29** v2 空数据正常展示空榜单提示 | `03`, `04`, `08` |
| **US10** `run_cli.py` 默认进 v2 与帮助 | `01`, `06` | **US20** 加载器按文件原序校验哈希与步数 | `03`, `07` | **US30** `GLOSSARY-MAP` 与 ADR 0004 分界 | `09` |

---

## 5. 全栈验收命令（Stage 5 / Ticket `10` 终验门禁）

Python 测试必须按三个独立进程运行，前端按两棵子树分别执行单测与构建：

```bash
PY="/Users/dfbb/Sites/ai-infra/PureGameBenchmark/.venv/bin/python"

# 1. 仓库根目录（分发器、迁移脚本、Pages 构建组装、跨树套件与隔离契约）
cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2 && "$PY" -m pytest tests

# 2. v1 子树（330 关冻结运行时 + v1 CLI）
cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2/v1 && "$PY" -m pytest tests cli/tests

# 3. v2 子树（66 关纯 WitnessBench 运行时 + v2 MCP CLI，物理删除旧四模块前后均须全绿）
cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2/v2 && "$PY" -m pytest tests cli/tests

# 4. v1 与 v2 前端单测及生产构建
cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2/v1/web && npm test && npm run build
cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2/v2/web && npm test && npm run build

# 5. 工作区洁净度核验（无 data/、node_modules、web/dist 混入 Git 跟踪）
cd /Users/dfbb/Sites/ai-infra/PureGameBenchmark-v2 && git status --short
```
