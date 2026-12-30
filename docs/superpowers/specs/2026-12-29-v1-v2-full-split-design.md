# PureGameBenchmark v1 / v2 物理拆分、WitnessBench 全量迁移与双版本发布设计规范

- 日期：`2026-12-29`
- 状态 / Status: Finalized (post Codex Astra + Carbon dual audit)
- 适用分支：`feat/v2-witnessbench`
- 关联规范与 ADR：`2026-12-26-v2-witnessbench-design.md` / `ADR 0001–0004`

## Problem Statement

PureGameBenchmark 目前在同一个 `puregamebench` 包、同一组测试和同一个数据目录中承载两种评测范式：

- **`v1.3`**：显式规则、多轮 Tool Use，22 个游戏共 330 关。
- **v2 WitnessBench**：半隐式规则发现、无历史单轮反思，22 个游戏共 66 关。

两者通过 `--ver 1|2` 在运行时分支。这给评测维护者、评测运行者和榜单读者带来四类问题。

1. **运行时与 Schema 耦合膨胀。** CLI、路径解析、数据库、导出器和前端都含版本分支。维护者每次演进 v2，都要兼顾 v1 的历史兼容、表迁移和计分逻辑，无法独立判断一处改动的影响范围。
2. **测试与 `PureGameBenchmarkCli` 滞留在 v1。** 22 个游戏单测、契约测试以及套件、存储、导出测试都绑定 330 关和 v1 协议。Claude Code 与 Codex CLI 只能在显式规则模式下评测，无法与 API 模型在 WitnessBench 上同台比较。
3. **历史数据不干净。** 主仓 `benchmark.db` 残留未完成、报错、重复的评测，以及孤儿 `batches`。v1 与 v2 混用 `logs/` 和 `replays/`，孤儿文件持续累积，榜单维护者难以确认哪些数据可以发布。
4. **缺少双版本在线发布能力。** 回放 JSON 超过 130 MB，不适合进入 `main`。榜单读者没有稳定的在线入口，无法在 v1 与 v2 间切换。v2 尚无评测数据时，页面还可能出现 404 或白屏。

## Solution

将仓库拆为 `v1/` 与 `v2/` 两棵自足的物理子树。它们不共享任何运行时代码，只共享根目录的薄入口、一份配置文件、发布与迁移脚本，以及领域文档。

- **v1 冻结。** `v1/` 保留 `v1.3` 的 330 关、多轮 Tool Use、**Chance**、**Soft-Lock Reset** 和速度加分，仅移除 WitnessBench 相关实现。v1 自有的 `v2` 字样标识不在移除范围内。
- **v2 收敛。** `v2/` 只保留 WitnessBench。官方套件物理裁剪为 66 关，测试按可观测行为迁移到新模式，数据库直接创建 v2 Schema。引擎内部的 `Tier` 等数据结构保持不动。
- **CLI Agent 进入 WitnessBench。** `v2/cli/` 通过 stdio MCP 与 `V2GameAdapter` 评测 Claude Code 和 Codex，结果与 API 模型写入同一数据库、进入同一张 OAE 排行榜。
- **统一入口。** `python run.py run ...` 与 `python run_cli.py run ...` 默认进入 v2，通过 `--ver 1` 进入 v1。遗留 `--module*` 参数自动路由至 v1，无参执行打印目标版本帮助。
- **数据隔离。** v1 历史数据经一次性清洗后复制到 `data/v1/`，源库全程只读。v2 从空的 `data/v2/` 开始。
- **双版本发布。** `scripts/build_pages.py` 只负责构建、校验、组装 `data/pages/` 与本地预览。发布到 `gh-pages` 由用户按文档化的 Git 命令手动完成。默认落地页为 v1。
- **领域文档分界。** `GLOSSARY-MAP.md` 映射两个限界上下文，ADR 0004 记录拆分决策。

## User Stories

1. 作为基准评测用户，我希望执行 `python run.py run ...` 就进入 v2，无参执行时看到 v2 帮助，以便默认使用当前的 WitnessBench 范式。
2. 作为基准评测用户，我希望用 `python run.py --ver 1 run ...` 运行冻结的 v1，以便复现或补充历史显式规则评测。
3. 作为基准评测用户，我希望 v1 与 v2 共用根目录的 `config.yaml`，以便只维护一份模型与接口配置。
4. 作为基准评测用户，我希望 `--config` 能覆盖默认配置，以便为单次实验使用独立参数。
5. 作为基准评测用户，我希望经根入口启动时，TUI、Ctrl+C 和退出码与直接运行目标版本一致，以便脚本和交互习惯不受影响。
6. 作为 v1 老用户，我希望遗留的 `python run.py --module ...` 无需补写 `--ver 1` 仍可使用，以便现有脚本无需改写。
7. 作为 API 模型评测者，我希望每个游戏按 `L1 → L2 → L3` 运行一个 **Episode**，并跨关继承 **Rule Book**，以便衡量模型发现和迁移规则的能力。
8. 作为 API 模型评测者，我希望使用 `--seeds N` 运行独立试验，以便在榜单上看到 OAE 的均值与波动。
9. 作为 API 模型评测者，我希望 `--resume` 从与关卡结果同事务提交的检查点继续，以便崩溃后不重复消耗已通关关卡的费用。
10. 作为 CLI Agent 评测者，我希望通过 `python run_cli.py run ...` 在 v2 模式下评测 Claude Code 和 Codex，无参执行时看到 v2 帮助，以便测试官方 Agent 的规则发现能力。
11. 作为 CLI Agent 评测者，我希望提示词、工具描述和反馈都不泄露游戏规则，以便结果反映推理而非规则阅读。
12. 作为 CLI Agent 评测者，我希望踩雷或死锁只重置棋盘而不终止关卡，以便 Agent 能在 300 个 **Atomic Step** 内继续验证假设。
13. 作为 CLI Agent 评测者，我希望批量动作按原子步计费，并只受当前关剩余配额约束，以便任何 Agent 都不能用一次调用绕过预算。
14. 作为 CLI Agent 评测者，我希望评测严格单实例串行，以便避免订阅限流和并发干扰。
15. 作为 CLI Agent 评测者，我希望任何非游戏工具调用都被即时熔断并判为 `policy_violation`，以便排除借助脚本、文件或网络求解的结果。
16. 作为榜单读者，我希望 CLI Agent 与 API 模型出现在同一张 OAE 排行榜，且违规与提前退出按 0 分计入，以便直接比较动作效率。
17. 作为 v2 维护开发者，我希望修改 Harness、数据库或前端时无需考虑 v1 分支，以便快速且低风险地演进。
18. 作为 v2 维护开发者，我希望包名仍为 `puregamebench`，以便避免 150+ 个文件的 import 重命名。
19. 作为 v2 维护开发者，我希望 22 个游戏的行为覆盖全部适配 66 关，以便引擎、套件与 **Witness** 的回归都能被发现。
20. 作为 v2 维护开发者，我希望套件加载器按文件原序校验哈希与参考步数的对应关系，以便任何漂移或错序都会明确失败。
21. 作为 v1 维护开发者，我希望 22 个官方谜题 JSON 的字节与 SHA-256 不变，以便历史成绩仍可比较。
22. 作为数据管理员，我希望迁移脚本默认只读并输出详细统计，仅在传入 `--apply` 时写入，以便在改动前核对影响。
23. 作为数据管理员，我希望清洗只在目标临时库的单事务内进行，源库零修改，以便失败时无需恢复。
24. 作为数据管理员，我希望只保留有效且最新的官方 run 及其全部尝试、日志和回放，以便 v1 发布数据干净、可追溯。
25. 作为站点发布者，我希望一条命令构建并组装两个版本的站点，以便获得可直接托管的产物。
26. 作为站点发布者，我希望用 `--serve` 在本地预览，以便发布前验证首页跳转与版本互跳。
27. 作为站点发布者，我希望构建脚本从不提交或推送，只打印标准 `git worktree` 发布命令，以便由我手动控制远端变更。
28. 作为榜单访问者，我希望访问根地址时进入有完整数据的 v1，并能从顶栏切换到 v2，以便浏览两套榜单。
29. 作为榜单访问者，我希望 v2 暂无数据时看到正常的空榜单提示，以便不会误以为站点损坏。
30. 作为文档与架构审阅者，我希望通过 `GLOSSARY-MAP.md` 和 ADR 0004 理解两个上下文的边界，以便判断后续改动应归属哪一侧。

## Implementation Decisions

### 1. 顶层目录与进程隔离

```text
<repo_root>/
├── run.py                     # 评测入口分发器，默认 v2
├── run_cli.py                 # CLI Agent 评测分发器，默认 v2
├── pytest.ini                 # 仅收集根 tests/
├── config.yaml                # 两版本共享，本地文件
├── config.yaml.example
├── GLOSSARY-MAP.md
├── README.md / README.zh.md
├── docs/                      # 架构、规范与 ADR
├── scripts/
│   ├── prune_and_migrate_v1_data.py
│   └── build_pages.py
├── tests/                     # 仅测试根入口、根脚本和跨树套件一致性
├── v1/
│   ├── run.py  pyproject.toml  GLOSSARY.md
│   ├── src/puregamebench/
│   ├── tests/
│   ├── suites/official/       # 330 关
│   ├── web/
│   └── cli/                   # run_cli.py、puregamebench_cli/、tests/
├── v2/
│   ├── run.py  pyproject.toml  GLOSSARY.md
│   ├── src/puregamebench/
│   ├── tests/
│   ├── suites/official/       # 66 关与 v2_ref_steps.json
│   ├── web/
│   └── cli/                   # run_cli.py、puregamebench_cli/、tests/
└── data/                      # 整体由 .gitignore 忽略
    ├── v1/                    # benchmark_v1.db、logs/、replays/、site/
    ├── v2/                    # benchmark_v2.db、logs/、replays/、site/
    └── pages/                 # index.html、.nojekyll、v1/、v2/
```

- 拆分完成后，根目录原有的 `src/`、`suites/`、`web/`、`cli/`、`pyproject.toml` 与 `GLOSSARY.md` 不再保留。根 `tests/` 只承载上图所列内容。
- 两棵子树的游戏引擎允许重复。`v1/` 不得导入 `v2/`，反之亦然，也不设 `common/` 运行时包。
- 两侧的 Python 包名都保持 `puregamebench` 与 `puregamebench_cli`。
- 隔离依靠独立进程实现，任何评测进程只加载一个版本的源码。
- 两个版本不支持安装到同一个 Python 环境。受支持的跨版本入口是根目录分发器。

**工程配置**

| 文件 | 契约 |
|---|---|
| 根 `pytest.ini` | `testpaths = tests`，`norecursedirs = v1 v2 data` |
| `v1/pyproject.toml` | `pythonpath = ["src", "."]`，确保 `import run` 可用 |
| `v2/pyproject.toml` | `pythonpath = ["src"]` |
| 根 `.gitignore` | 覆盖 `**/node_modules/`、`v*/web/dist/`、`v*/suites/custom/*`，并继续忽略 `data/` |

- 两份 `pyproject.toml` 的 `readme` 与 `license` 路径必须在迁移后仍然有效。
- `cli/tests` 必须导入同版本的 `puregamebench_cli`。
- 通过子进程调用 `python -m puregamebench` 的单测须显式注入对应的 `PYTHONPATH`，因为 pytest 的 `pythonpath` 不会传给子进程。
- `v1/web` 与 `v2/web` 的 `node_modules` 可以独立安装，也可以使用链接。带尾斜杠的忽略规则不匹配符号链接，采用链接时须补充不带尾斜杠的规则。

### 2. 根目录薄分发器与共享配置

| 根入口 | 默认或 `--ver 2` | `--ver 1` | 前置的 `PYTHONPATH` |
|---|---|---|---|
| `run.py` | `v2/run.py` | `v1/run.py` | `<version_root>/src` |
| `run_cli.py` | `v2/cli/run_cli.py` | `v1/cli/run_cli.py` | `<version_root>/cli` 与 `<version_root>/src` |

**路由与参数**

- 分发器仅使用标准库，只识别并剥离 `--ver {1,2}`，关闭参数缩写匹配，其余参数按原顺序转发。非法版本值以参数错误退出。
- `--help` 交由目标版本处理。剥离 `--ver` 后没有剩余参数时，展示目标版本 `--help` 并以退出码 `0` 退出。
- 遗留参数只由根 `run.py` 隐式路由：

| 输入 | 行为 |
|---|---|
| 未传 `--ver`，含 `--module`、`--module_mode` 或 `--module_help` | 路由至 `v1/run.py` |
| `--ver 1` 与上述任一参数组合 | 路由至 `v1/run.py` |
| `--ver 2` 与上述任一参数组合 | 报错，退出码 `2` |

- `v1/run.py` 与 `v2/run.py` 都调用 `puregamebench.cli:main`。只有 `v1/run.py` 将 `--module*` 翻译为 `pgb run` 参数，且不再注入 `"--ver", "1"`。
- 内层 `pgb` 的真实子命令为 `list-games`、`run`、`generate`、`verify-suite`、`leaderboard` 与 `db`。静态导出使用 `pgb leaderboard build`，不存在 `pgb export`。
- v1、v2 及各自 `cli/` 在中断或汇总时输出的 `--resume` 提示，统一使用拆分后的入口：v2 为 `python run.py run ...` 或 `python run_cli.py run ...`，v1 在脚本名后加 `--ver 1`。

**进程与环境**

- 目标版本路径以 `os.pathsep` 连接，前置到已有 `PYTHONPATH`。分发器只剔除其中的兄弟版本路径，保留其余外部条目。
- CLI 拉起的 MCP Server 子进程使用相同规则，前置 `<version_root>/cli` 与 `<version_root>/src`。
- 分发器使用当前 `sys.executable`，不改变工作目录，并透传标准流与退出码。
- POSIX 上可用 `os.execve` 直接替换进程；也可用 `Popen`，并在 `KeyboardInterrupt` 后循环等待子进程自然完成清理。不需要自定义 `SIGINT` 处理器。
- 两个分发器可以共享极简的根级纯标准库辅助逻辑，不设行数上限。

**`resolve_paths()` 双锚点**

两个锚点都由模块自身的 `Path(__file__).resolve()` 推导，不依赖当前目录。

| 锚点 | 值 | 用途 |
|---|---|---|
| `version_root` | `<repo_root>/v1` 或 `<repo_root>/v2` | `suites/official`、`suites/custom`、`web/dist`，以及 CLI 启动 MCP 子进程的 `sandbox.repo_root` |
| `project_root` | `<repo_root>` | 默认数据目录 `data/v1` 或 `data/v2`，以及共享 `config.yaml` |

- 配置优先使用显式 `--config`，否则从 `version_root` 向上查找，止于 `project_root`。原有的 `cwd / "config.yaml"` 隐式优先分支移除。
- 数据目录优先级为 `--data-dir`、`PGB_DATA_DIR`、默认值。
- 显式指定的 `<dir>` 就是当前版本的最终 `data_dir`，不再追加 `/v1` 或 `/v2`。数据库为 `<dir>/benchmark_v1.db` 或 `<dir>/benchmark_v2.db`，同级放置 `logs/`、`replays/` 与 `site/`。
- 共享配置不承载版本专属的数据路径。v2 忽略文件中仅供 v1 使用的字段，不因其存在而报错，也不保留对应行为。

### 3. `v1/` 冻结与剥离

**保留的行为与标识**

- 22 个游戏 × 15 关，共 330 关：12 个 **Core Game** 共 180 关，10 个 **Opt-In Game** 共 150 关。每个游戏的 `easy`、`medium`、`hard` 各 5 关。
- 显式规则 Prompt、512K turn-atomic `ContextManager`、**Chance** 与 **Soft-Lock Reset**。
- 难度加权与墙钟速度加分、`--eco`，以及 `legacy` 导入。
- `SCORING_RULES_VERSION = "2.0"` 与 `SCHEMA_VERSION = 2`。
- 跨 `v1.2` / `v1.3` 的核心游戏合榜逻辑，包括 `is_v2_scoring_rules()` 与 `_merge_compatible_v2_candidates()`。
- `sokoban` 历史关卡 ID `v2-s1-*`。
- 通用的 `core/llm_client.py`，其中 `tools=None` 空判保持零改动。

以上名称中的 `v2` 是 v1 自有的历史标识，与 WitnessBench 无关，不得按字符串匹配批量删除。

**仅移除 WitnessBench 相关实现**

- `puregamebench/v2/` 子包、`tests/v2/` 和 `v1/suites/official/v2_ref_steps.json`。
- `v2-oae-1.0`、`benchmark_ver == 2` / `benchmark_version === 2` 分支与内层 CLI `--ver`。
- v2 专属表迁移列与 `query_v2_leaderboard`。
- 前端 OAE 榜单和 Reflection 面板。

**允许的适配改动**

- 数据库为 `data/v1/benchmark_v1.db`，静态站点为 `data/v1/site/`。`v1/cli/` 使用同一数据库以及 `data/v1/logs/`、`data/v1/replays/`。
- `exporter.py` 无条件按 `(run_id, level_id)` 仅导出最新 `level_attempt`，防止保留 run 下的 122 条历史重试泄露到公开站点。
- 导出脱敏和 `web/dist` 缺失处理遵循第 10 节。
- `v1/web/` 保留静态榜单、三路并行 Three.js 回放与 Live Arena，并在 `topbar` 增加固定指向 `../v2/#/` 的 `v2` 链接。
- 路径解析、入口与 `--resume` 提示按第 2 节调整。

冻结的判定标准有三项：22 个游戏 JSON 的字节与 SHA-256 不变；v1 既有行为测试通过；在同一份数据上，剥离前后的官方榜单聚合输出逐项一致。剥离过程不顺带重构 v1，也不要求清除历史库中的多余列。

### 4. `v2/` 的 66 关官方套件

- 每个游戏从原 `hard` 档的 5 关中，按 `(float(difficulty_metrics["primary"]), id)` 降序取前 3 关，再按同一键升序排列为 `L1`、`L2`、`L3`。
- 总量为 66 关：**Core Game** 36 关，**Opt-In Game** 30 关。
- 每个 `<game_id>.json` 只物理保存这 3 关，顶层写入 `"suite_id": "v2.0"`，并按 `L1 → L2 → L3` 排列。谜题内容、`id` 与 `puzzle_hash` 均沿用 `v1.3`，不重新生成。
- 加载器直接按文件顺序读取，运行时不再执行 Top-3 筛选。

以下契约片段源自已验证的 `v1.3` / `v2 WitnessBench` 原型，仅展示本次有约束的字段，其他既有字段沿用原结构。

`manifest.json`：

```json
{
  "suite_id": "v2.0",
  "suite_version": "v2.0",
  "games": {
    "<game_id>": { "puzzle_count": 3, "file_hash": "<裁剪后文件的 SHA-256>" }
  }
}
```

`v2_ref_steps.json` 中的单关记录：

```json
{
  "index": 1,
  "level_id": "<puzzle id>",
  "puzzle_hash": "<puzzle hash>",
  "primary": 0.0,
  "ref_steps": 1,
  "ref_method": "<冻结的标定方法>"
}
```

- `index` 只能为 `1..3`，对应数据库 `level_attempts.level_index`。`ref_steps` 即 $S_{\mathrm{opt}}$，66 个数值全部沿用已标定结果。
- `verify_v2_ref_steps()` 按文件原始顺序逐题比对 `index`、`level_id` 与 `puzzle_hash`。校验前严禁重排，否则会掩盖文件错序。
- 参考步数完整性校验与联合哈希 `compute_v2_manifest_hash` 内聚进 `load_suite("official")`。`list-games`、`verify-suite`、`run` 与 `v2/cli` 共享同一校验和同一 `suite_manifest_hash`。
- 哈希、数量、顺序或参考步数对应关系不一致时，加载必须失败。
- 自定义套件生成器只做最小改动：默认每游戏生成 3 关 `hard` 谜题，并移除 `--per-tier`。不再支持 15 关三档结构或 `v1.0`–`v1.2` 历史清单。
- 22 个引擎与通用 `contract.py` 内部继续使用既有的 `Tier`、`LevelLimits` 与 `Chance`。它们是引擎实现细节，由 `V2GameAdapter` 对外屏蔽。

### 5. 纯 WitnessBench 运行时

**删除范围**

- v1 多轮 `core/runner.py`、`core/orchestrator.py`、`core/context.py` 与 `storage/eco.py`。
- v1 速度加分、`import_legacy_dir`、`db import-legacy`、`HISTORICAL_OFFICIAL_MANIFEST_GAMES`。
- 内层的 `--ver`、`--eco`、`--module_mode` 及对应的配置、显示和存储分支。

删除必须按以下顺序进行：

1. 解除 `core/__init__.py`、`cli.py`、`v2/cli/` 与 `v2/tests/` 对旧模块的导入。
2. 若待删模块中仍有 v2 实际使用的函数，只将该函数迁到现有的 v2 调用方模块。
3. 确认 v2 测试全绿，再物理删除上述四个模块，并重跑测试。

现有 `puregamebench.v2` 子包路径保持不变，不为目录美观而打平。

**保留范围**

- 全部 22 个洁净室引擎与 `_solvers/`，依赖约束遵循 ADR 0001。
- `V2GameAdapter` 是游戏引擎与两类 Harness 之间唯一的 WitnessBench 环境接口，负责中性状态、纯语法动作、反馈脱敏、自动重置和原子计步。
- 所有 LLM 可见文本只使用 **Prompt Code**。`game22` 遵循 ADR 0002，`game21` 的 **Slide Move** 计步遵循 ADR 0003。

**`V2GameAdapter` 加固契约**

| 契约 | 约束 |
|---|---|
| 计步硬不变量 | 任意已执行动作请求满足 `1 <= steps_consumed <= remaining_budget` |
| `marble_run.remove_blocks` | 计步下界为 `max(1, len(cells), steps_delta)`，空 `cells` 不再计 0 步 |
| `execute_plan()` 计划上限 | 参数 `plan_cap: int \| None = V2_PLAN_CAP`。API Harness 使用默认值 `16`，`v2/cli` 传入 `None` |
| 语法错误提取 | 全部 22 个游戏统一识别语法、坐标越界与参数类型错误，不得误报为 `REJECTED` |
| 重置帧 | 踩雷或死锁触发 `STATE_RESET` 时，在 `frames` 末尾追加重置后的初始棋盘快照 |

批量动作先按剩余预算切片再执行，因此计步下界不会突破剩余预算。

**API Harness 固定契约**

| 项目 | 约束 |
|---|---|
| **Episode** | 单游戏 `L1 → L2 → L3` 串行，任一关失败即终止 |
| **Atomic Step** 预算 | 每关 300，每项已执行动作至少计 `max(1, steps_delta)` |
| **Reflection Call** | 每局最多 150 次，单轮调用，无多轮对话历史 |
| 单次计划 | 最多 16 个原子步 |
| **Rule Book** | 最多 15 条，单轮最多新增 2 条，跨关以 `[carried]` 原样继承 |
| 响应结构 | `<meta>` + `<add>` / `<delete>` / `<keep/>` + `<plan>` |
| 无效回复 | 连续 5 次后中止 |
| 墙钟时间 | 无单关上限，不参与计分 |
| 独立试验 | `--seeds N`，序号为 `0..N-1` |
| 恢复 | `--resume` 从关卡检查点继续 |
| 评分 | **OAE Score** `0–100`，版本 `v2-oae-1.0` |

OAE 公式以 `2026-12-26-v2-witnessbench-design.md` 为唯一定义来源，本次不复制也不修改。

**存储与恢复**

- 默认数据库为 `data/v2/benchmark_v2.db`，日志、回放和站点分别位于 `data/v2/logs/`、`data/v2/replays/`、`data/v2/site/`。
- `BenchmarkDB` 直接创建完整的 v2 Schema，不包含针对旧库的 `ALTER TABLE`。
- 建表保留查询、导出与前端仍依赖的列：`tier`、`chances_used`、`weighted_score`、`seed`、`steps`、`total_steps`。
- 已通关关卡的 `level_attempt` 写入与 `runs.episode_state_json` 检查点更新在同一个 SQLite 事务中提交，避免中途崩溃后重跑已通关关卡。
- `--resume` 启动时校验批次所属 Harness。用 `run.py` 恢复 CLI 批次，或用 `run_cli.py` 恢复 API 批次，均立即报错拒绝。

### 6. 纯 v2 前端

- 主榜按 OAE 展示 12 个 **Core Game**，包括多 seed 的 `±oae_std`、`Levels Beaten (x/36)`、总原子步数和反思调用数。
- 前端优先直读导出器预聚合的 OAE 与 `±oae_std`。
- 多 seed 的总原子步数与总反思调用数，定义为各 **Core Game** 多 seed 均值之和。
- 未覆盖全部 **Core Game** 的结果进入 Partial Core 榜。10 个 **Opt-In Game** 使用独立榜单，不计入主榜。
- 单局详情按 `level_index` 从 1 到 3 排列。
- 三路并行回放继续使用现有的 22 套 Three.js 场景。
- API Harness 回放按 `call_idx === turn_idx` 同步展示 Reflection 与 **Rule Book** 演化。
- `CompactReplay.reflections` 为可选字段。CLI Agent 回放缺失该字段时，前端不渲染反思面板，只展示动作与反馈时间轴，不将其视为错误。
- 移除 Speed Bonus、`eco_assumed` 与 `legacy` UI、`RunDetailPage` 中的 v1 Tier 筛选器，以及 `rankingTable` 中的旧 `--ver` 提示。
- `topbar` 增加固定指向 `../v1/#/` 的 `v1` 链接。跨版本链接不携带 `#/runs/<id>`，避免目标版本 404。

### 7. `v2/cli/` 的 MCP 评测契约

**复用现有 v2 接口。** `v2/cli/` 直接使用 `V2GameAdapter`、`EpisodeResult`、`V2LevelAttemptRecord`、`BenchmarkDB.as_v2_sink()`、`compute_oae_*()` 与 `CompactReplay`，不另造回放、计分或入库 Schema。`GameMcpServer` 只是薄 JSON-RPC 协议层。

**提示词只提供协议信息。** 系统提示词与 stdin 任务提示词不得使用 `instance.system_prompt()` 或 `instance.initial_message()`。允许的内容仅有：

- **Prompt Code**、假设检验引导、300 原子步预算和 MCP 调用说明。
- `V2GameAdapter.render_neutral_state()` 产生的中性初始棋盘。
- 必要的脱敏数值规格：`bridge_lab` 的结构数值 JSON、`tangram` 的基元与目标顶点、`blackbox` 的提交坐标数 `N`、`marble_run` 的尺寸与组件库存。

**工具只暴露语法。** `tools/list` 直接来自 `V2GameAdapter.action_schemas()`，其 `parameters` 映射为 MCP `inputSchema`。动作使用 `auto_sweep`、`place_pair`、`remove_pair`、`set_link`、`propose`、`toggle_mark` 等中性名称，并统一提供 `reset`。工具级 `description` 固定为空字符串。`inputSchema` 递归移除自然语言 `description`，只保留类型、枚举、数值边界和结构约束。

以下形状源自已验证的 `v2 WitnessBench` 原型契约：

```json
{
  "name": "reset",
  "description": "",
  "inputSchema": { "type": "object", "properties": {} }
}
```

**反馈保持中性。** `tools/call` 全部委托 `V2GameAdapter` 执行。

| 情形 | 返回 | 对关卡的影响 |
|---|---|---|
| 语法错误、坐标越界或参数类型错误 | 明确的语法、坐标或类型错误 | 继续 |
| 违反未公开规则 | `REJECTED` 或 `REJECTED (no state change)`，附中性棋盘 | 继续，至少计 1 步 |
| 提交未通过 | `SUBMIT_REJECTED`，附中性棋盘 | 继续，至少计 1 步 |
| C/D 类游戏的实验 | 客观实验结果或物理数值 | 继续 |
| 踩雷或死锁 | `STATE_RESET: board returned to initial state` | 记录中间帧与重置后的初始帧，继续 |
| 通关 | 末尾附 `[GAME_TERMINAL: solved]` | 锁定后续调用 |
| 耗尽预算 | 末尾附 `[GAME_TERMINAL: out_of_steps]` | 锁定后续调用 |

- v2 不存在 **Chance** 耗尽。`guess`、`blackbox`、`tangram`、`bridge_lab` 的底层次数锁死均由适配器解除。
- `tools/call` 以 `plan_cap=None` 执行。批量参数先展开为原子动作，再仅按当前关剩余的 300 步配额切片。
- 每个已执行动作至少按 `max(1, steps_delta)` 计入 $S^\ell_{\mathrm{agent}}$，`noop_reset` 也至少计 1 步。
- 第 300 步恰好通关时，`solved` 优先于 `out_of_steps`。

**单关单会话。**

- 每关由一个官方 CLI 子进程完成，按 `L1 → L2 → L3` 运行。单关未通关即结束该游戏的 **Episode**。
- 一个 `attempt_id` 对应唯一 MCP 会话。会话持有整关唯一、长生命周期的 `V2GameAdapter`，累计全部步数。
- 严禁在同一 `attempt_id` 下重启 MCP 来重置步数。限流等待后重开关卡时，必须分配新的 `attempt_id`。

**与 API Harness 同榜入库。** 两类结果写入同一个 `benchmark_v2.db`、`logs/` 与 `replays/`，由同一榜单查询读取。参考步数与 OAE 公式相同。

| 字段 | CLI Agent | API Harness |
|---|---|---|
| `llm_type` | `'claude_code_cli'` 或 `'codex_cli'` | 沿用现有取值 |
| `suite_manifest_hash` | `load_suite("official")` 的联合哈希 | 相同 |
| `level_attempts.tool_calls` | 真实 MCP 调用次数 | 反思调用次数 |
| `reflection_calls` | 固定为 `0` | 反思调用次数 |

`_DBV2PersistenceSink` 须分别接收 `tool_calls` 与 `reflection_calls`，不再用一个值填充两列。

**恢复。** `--seeds N` 与 API Harness 一致。`v2/cli/` 的恢复匹配键为 `(batch_id, model, thinking, llm_type, game_id, seed)`，检查点事务与跨 Harness 拒绝规则遵循第 5 节。

**执行策略严格。**

- 任一时刻最多运行一个官方 CLI 子进程。
- 每关没有墙钟上限，`v2/cli/` 移除旧的双墙钟超时判定。仅保留子进程冷启动超时、终局后的宽限回收和 `rate_limit` 等待。
- 运行期流式轮询 CLI 输出日志。发现 Bash、文件读写或搜索、Web 检索、编写求解脚本，或任何非指定 MCP 游戏工具调用时，立即终止整个 CLI 子进程组，并记为 `policy_violation`。
- Codex `stdout` 与 `rollout` 对 Code Mode `exec` 包装调用采用同一解包审计口径。若 `exec` 事件缺失内联脚本，且没有 rollout 审计日志可供核验，不得记为合规通关入榜。

**完成态统一裁决。** `policy_violation` 与 `cli_exited_early` 均纳入 `V2_COMPLETE_STOP_REASONS`。后者表示 CLI 未达终局便提前退出，不含进入限流等待重开的情形。

| 项目 | 落库结果 |
|---|---|
| `status` / `is_complete` | `"complete"` / `1` |
| `total_count` | `3` |
| 当前关与后续未到达关卡 | 均计 `0` 分，此前已通关关卡的得分保留 |
| 违规标记 | 仅违规时在 `extra_metrics_json` 记录 `policy_violation = true` |
| 主榜 | 正常计入 12 **Core Game** 均分 |
| `--resume` | 视为已完结 **Episode**，拒绝静默重刷 |

### 8. `v2/tests/` 行为迁移映射

迁移以外部可观测行为的覆盖为准，不要求原测试文件与 `v2/` 文件一一对应。

| 原测试范围 | v2 处理方式 |
|---|---|
| 22 个游戏的单测 | 保留引擎规则、求解与 **Witness** 行为覆盖，官方关卡断言改为 3 关 |
| 其中 16 个导入 `core.runner.run_level` 的 `test_<game_id>.py` | 适配到 `V2GameAdapter` / `v2.runner` 接缝 |
| `contract.py`、`test_all_games_registry.py` | 覆盖 22 个游戏、66 关及 `V2GameAdapter` 契约，保留引擎内部 `Tier` 结构 |
| `test_solvers.py` | 算法断言保持不变 |
| `tests/suites/test_suites.py` | 改为校验 `v2.0` 清单、文件哈希、原序参考步数和 3 关自定义套件 |
| 存储、事件、导出测试 | 改为纯 v2 Schema、OAE、检查点事务和空库导出契约 |
| TUI 与 WebLive 测试 | 改为 v2 事件与 **Episode** 状态 |
| `config`、`llm_client`、`paths`、`protocol`、`registry`、`packaging` | 保留有效行为，移除双版本分支断言 |
| 现有 `adapters`、`baselines`、`harness`、`anti_leakage`、`db_exporter`、`cli_e2e` | 全部并入 |
| `cli/tests/` | 行为迁移到 `v2/cli/tests/`，适配新的 MCP 协议 |
| `--eco`、`legacy_import`、`--module_mode` 旧配置、多轮 `ContextManager` 截断 | 从 v2 剔除，由 `v1/tests/` 继续覆盖 |

迁移不得以跳过测试代替适配。除最后一行外，每类行为都应在 `v2/` 中有对应覆盖。

### 9. v1 历史数据清洗与迁移

`scripts/prune_and_migrate_v1_data.py` 默认 dry-run，只读扫描并输出统计。`--apply` 是唯一写入开关。

| 参数 | 默认值 |
|---|---|
| `--source-data-dir` | `<repo_root>/data`，源库为其下的 `benchmark.db` |
| `--target-data-dir` | `<repo_root>/data/v1` |

源库始终通过 `sqlite3.connect("file:...?mode=ro", uri=True)` 只读打开。脚本严禁实例化 `BenchmarkDB`，因为它会触发 WAL 与 DDL 迁移写入。

**保留与去重规则**

1. 候选 `runs` 必须满足以下谓词，字段源自已验证的 `v1.3` Schema：

   ```sql
   status IN ('complete', 'eco_assumed')
   AND is_complete = 1
   AND suite_type = 'official'
   ```

2. 候选集按 `(model, thinking, agent_label_for_llm_type(llm_type), game_id)` 分组，与 `query_official_leaderboard()` 口径一致。每组按 `finished_at` 降序取最新一条，缺失时回退 `started_at`，并列时按 `run_id` 定序。
3. 完整保留 `batches`、`runs`、`level_attempts`、`schema_meta`、`renamed_model_prices` 五张表，只清理前三张表中的无效行。
4. 外键没有 `ON DELETE CASCADE`，因此在单事务内按 `level_attempts → runs → batches` 顺序删除。`batches` 只删除没有剩余 `runs` 引用的行。
5. 保留有效 run 下的全部 `level_attempts`，包括 122 条历史重试，使其与日志、回放一一对应。公开导出时再由 `v1/exporter.py` 去重。
6. 部分 `runs` 被裁剪的剩余 `batches`，须重算或清空 `games_json` 与 `ranking_json`，不得保留失真的批次摘要。
7. 文件保留集由剩余 `level_attempts` 的 `raw_log_relpath` 与 `replay_relpath` 确定，路径缺失时使用 `<attempt_id>.jsonl` 与 `<attempt_id>.json`。`has_replay = 0` 的记录跳过回放存在性校验。

**`--apply` 执行顺序**

1. 目标数据库已存在时拒绝覆盖。
2. 用 `sqlite3.Connection.backup()` 将源库一致性备份到目标目录中的临时库，包含 WAL 中已提交的数据。
3. 在临时库中以单事务完成删除与批次摘要修正。
4. 提交后在事务外执行 `VACUUM`，确认 `PRAGMA foreign_key_check` 无结果，且 `PRAGMA integrity_check` 返回 `ok`。
5. 将被引用的日志和回放复制到 `data/v1/`，核对应有文件全部存在。
6. 关闭连接并确认 WAL 已归并，再将临时库原子落盘为 `data/v1/benchmark_v1.db`。

任一步骤失败都以非零状态退出，且不产生正式目标库。目标库最后落盘，因此修复问题后可以重跑。源库、源日志与源回放全程零修改。旧文件清理不属于本脚本，由用户在核验后单独确认并执行。

数据库中的 `logs/<attempt_id>.jsonl` 与 `replays/<attempt_id>.json` 相对于 `data/v1/` 仍然有效，因此不改写任何 SQL 路径。

**主仓实测验收基线**

| 对象 | 清洗前 | 清洗后 | 剔除 |
|---|---:|---:|---:|
| `runs` | 240 | 187 | 53 |
| `batches` | 50 | 18 | 32 |
| `level_attempts` | 3270 | 2807 | 463 |
| `logs` | 3788 | 2807 | 981 |
| `replays` | 3780 | 2807 | 973 |

「剔除」表示不进入 `data/v1/`，不代表从源目录删除。这些数字对应已核验的主仓数据快照，不写成脚本常量。

### 10. 双版本静态站点与发布

**导出契约**

- 两个版本的 `exporter.py` 在写出公开 `index.json` 前，从运行与尝试记录（含 `extra_metrics`）中剥离 `cli_session_id`、`cli_error_message` 及任何宿主机本地路径字段。
- `web/dist` 缺失时直接报错退出，不再写出占位 HTML。
- v2 空库与数据库文件不存在时，`pgb leaderboard build` / `export_static_site()` 使用同一套导出管线，通过内存空库或空查询分支取数。
- 数据库文件不存在时，导出绝不在磁盘上创建 `.db` 或 WAL 文件，也不维护第二套空索引模板。

**组装流程**

1. 检查 `v1/web` 与 `v2/web` 的 `node_modules` 是否就绪，独立目录或有效链接均可。缺失时报错并提示安装。
2. 构建两侧前端。Vite 均保持 `base: "./"`，数据请求使用相对路径。
3. 分别以独立子进程运行 v1 与 v2 导出，生成 `data/v1/site/` 与 `data/v2/site/`。脚本显式传入各自的 `--data-dir`，避免外部 `PGB_DATA_DIR` 使两版写入同一目录。
4. 校验导出产物不含敏感 CLI 字段或宿主机路径，发现泄露即失败。
5. 在 `data/pages/` 的同级临时目录中组装完整站点，再通过同级目录改名交换替换已有的非空目录。失败时保留或恢复上一次可用产物。

v1 是默认首页，因此 v1 数据库缺失时构建报错，并提示先完成数据迁移。v2 数据库缺失属于正常状态。`logs/` 与数据库不进入站点产物。

**根落地页**

- `index.html` 默认跳转到 `./v1/`，并保留 `window.location.search + window.location.hash`。
- 无 JS 环境使用 `<meta http-equiv="refresh" content="0; url=./v1/">`，页面同时提供普通回退链接。该 `meta` 置于 `<noscript>` 中，避免与脚本跳转竞争。
- `.nojekyll` 为空文件。
- `../v1/#/` 与 `../v2/#/` 互跳只在 `data/pages/` 的双站点拓扑下保证可达，单独运行某一版本的开发服务器或 Live 服务不在此保证内。

**空 v2 数据契约**

以下最小形状源自已验证的 v2 导出契约，仅展示为空的主要集合，其他榜单集合同样输出为空：

```json
{
  "benchmark_version": 2,
  "official": { "leaderboard": [] },
  "runs": [],
  "attempts_index": []
}
```

实际产物必须是完整合法的 `StaticIndexData`，并包含全部 22 个游戏的 metadata。`v2/web` 收到该索引时显示空榜单提示。只有 `index.json` 确实缺失时，才执行开发态的 `#/live` 探测。

**命令契约**

| 命令 | 行为 |
|---|---|
| `python scripts/build_pages.py` | 构建、校验并组装，完成后打印手动发布命令 |
| `... --serve [--port <port>]` | 构建后以标准库 HTTP 服务器在 `127.0.0.1` 预览 |

**手动发布流程**

脚本不执行任何 Git 写操作，也不访问 Git 远端。构建输出与 `README` 提供同一套标准命令：

| 阶段 | 命令或要求 |
|---|---|
| 首次初始化 | `git worktree add --detach <tmp>`，再执行 `git -C <tmp> switch --orphan gh-pages` |
| 后续发布 | `git fetch origin gh-pages`，再执行 `git worktree add <tmp> gh-pages`，并快进到远端 |
| 同步产物 | 用 `data/pages/` 的内容完整替换 `<tmp>` 工作区，保留其 `.git` |
| 提交与推送 | 用户检查差异后提交，并以普通快进方式推送 `gh-pages`，不使用强制推送 |
| 清理 | `git worktree remove <tmp>` |

### 11. 领域词汇表、ADR 与文档

- **`GLOSSARY-MAP.md`** 链接两个上下文：
  - `[PureGameBenchmark v1](./v1/GLOSSARY.md)`
  - `[PureGameBenchmark v2 (WitnessBench)](./v2/GLOSSARY.md)`
- 其 `## Relationships` 说明以下边界：
  - 共享的上游领域原语：22 个洁净室游戏机制、**Core Game** / **Opt-In Game** 划分、**Prompt Code** 匿名化和 **Witness** 可解性证明。
  - 分叉的部分：运行时代码、套件、SQLite 库与静态站点。
- **`v1/GLOSSARY.md`** 固化 **Tier**、**Chance**、**Soft-Lock Reset** 等 v1 术语。
- **`v2/GLOSSARY.md`** 移除上述 v1 术语，加入 **Episode**、**Atomic Step**、**Rule Book**、**Reflection Call** 与 **OAE Score**，并重写 **Official Suite** 定义，彻底消除对 `Tier` 的引用。引擎内部的同名数据结构不属于 v2 领域语言。
- 两份词汇表都保留 Atomix、Rush Hour 与 Baba Is You 的机制术语，并沿用紧致定义、`**Bold**` 交叉引用和 `_Avoid_` 格式。
- **`docs/adr/0004-v1-v2-full-directory-and-data-isolation.md`** 记录以下内容：
  - 决策：物理目录拆分、保留包名、进程隔离、数据隔离和独立 `gh-pages`。
  - 备选方案：继续使用单包双模；将包重命名为 `puregamebench_v1` 与 `puregamebench_v2`。
  - 后果：版本可独立演进，但共有缺陷需要在两棵子树中分别修复，两个同名包也不能在同一进程中加载。
  - 与 ADR 0003 的关系：Rush Hour 8×8 整滑计步（`1 slide = 1 step`）在两版引擎中均生效，但显式计步说明文案仅存在于 v1。
- **`README.md`、`README.zh.md` 与 `docs/architecture.md`** 同步更新目录、运行与测试命令、数据位置和站点流程。`README` 固化上述手动发布命令。

## Testing Decisions

测试只在最高的公共接缝断言外部可观测行为，不绑定私有函数、调用次数或内部模块结构。优先复用现有的 CLI、MCP JSON-RPC、`GamePlugin` / `V2GameAdapter`、SQLite 与 Exporter 接缝。自动化测试使用假 LLM 和假 CLI，不调用付费服务，也不执行 Git 发布。

Python 测试按三个独立进程执行，避免同名包和同名测试模块冲突：

```text
仓库根目录：python -m pytest tests
v1/：       python -m pytest tests cli/tests
v2/：       python -m pytest tests cli/tests
```

`v1/web` 与 `v2/web` 的单元测试分别使用仓库现有的 `node --import tsx --test`，不引入新的测试框架。

### 接缝 1：根分发器子进程隔离

- **被测对象**：根目录 `run.py`、`run_cli.py`、路径解析与共享配置发现。
- **行为断言**：
  - 默认进入 v2，`--ver 1` 进入 v1，非法版本值报错。
  - 无参执行展示目标版本帮助，退出码为 `0`。
  - `--module*` 未带 `--ver` 时进入 v1，与 `--ver 2` 组合时退出码为 `2`。
  - `--ver` 被剥离，其余参数的内容与顺序不变。
  - 外部 `PYTHONPATH` 指向兄弟版本时，子进程内 `puregamebench.__file__` 及 CLI 下 `puregamebench_cli.__file__` 仍位于目标子树，无关的外部条目得到保留。
  - 标准流与退出码透传，Ctrl+C 后子进程能够完成清理。
  - 从任意工作目录启动，两个版本都能找到根配置，`--config` 优先，当前目录中的 `config.yaml` 不会被隐式采用。
  - `--data-dir` 与 `PGB_DATA_DIR` 直接作为最终数据目录，不追加版本子目录。
- **既有先例**：现有 CLI 参数测试、遗留参数转换测试和路径测试。

### 接缝 2：v1 冻结与 WitnessBench 剥离

- **被测对象**：v1 CLI、330 关套件、数据库、导出器、前端与 `v1/cli/`。
- **行为断言**：
  - 22 个游戏各 15 关，JSON 哈希与拆分前一致。
  - 多轮运行、**Chance**、**Soft-Lock Reset**、速度加分、`--eco` 与 legacy 导入仍通过既有测试。
  - 剥离前后的官方榜单聚合输出逐项一致，包括跨 `v1.2` / `v1.3` 合榜。
  - v1 内层 CLI 不接受 `--ver`，导出不含 OAE 数据。
  - 同一 `(run_id, level_id)` 存在多次尝试时，静态站点只包含最新一次。
  - 公开索引不含敏感 CLI 字段或宿主机路径，`web/dist` 缺失时导出失败。
  - 默认输出全部位于 `data/v1/`。
- **既有先例**：现有游戏契约、runner 与 orchestrator、eco、存储和导出测试，以及前端 `node --import tsx --test` 测试。

### 接缝 3：v2 套件、适配器与 Harness

- **被测对象**：66 关套件、22 个引擎、`V2GameAdapter`、API Harness、存储、导出与前端。
- **行为断言**：
  - 清单为 `v2.0`，每游戏 3 关。根测试对照 v1 JSON，确认选题、顺序和谜题内容正确。
  - 文件错序、哈希漂移或参考步数不匹配时，`load_suite("official")` 失败。
  - 每个 **Witness** 均可通关，参考步数与谜题一一对应。
  - 所有 LLM 可见表面不泄露游戏名、规则或胜利条件。
  - 任意已执行动作请求满足计步硬不变量，包括空 `cells` 的 `remove_blocks` 和剩余 1 步时的批量动作。
  - 22 个游戏的语法、越界与类型错误均返回中性错误，而非 `REJECTED`。
  - 自动重置后的最后一帧为初始棋盘。
  - 300 步、150 次反思、16 步计划、15 条规则和连续 5 次无效回复等边界准确生效。
  - 单关失败终止 **Episode**，规则跨关继承，seed 行为正确。
  - 关卡结果与检查点同时提交或同时缺失，恢复不重跑已通关关卡。跨 Harness 恢复被拒绝。
  - 空库和不存在的库都能导出含 22 个游戏 metadata 的合法索引。后者不在磁盘上产生 `.db` 或 WAL 文件。
  - 公开索引完成脱敏，`web/dist` 缺失时导出失败。
  - 前端渲染空状态，直读预聚合 OAE，并按各游戏多 seed 均值之和展示总量。
- **既有先例**：现有 `adapters`、`baselines`、`harness`、`anti_leakage`、`db_exporter`、`cli_e2e` 测试和 22 个游戏单测。

### 接缝 4：v2 CLI 的 stdio MCP 与沙箱

- **被测对象**：`GameMcpServer`、`PureGameBenchmarkCli`、Claude Code 与 Codex 后端。
- **行为断言**：
  - 通过 JSON-RPC 执行 `tools/list` 与 `tools/call`，工具 `description` 为空，Schema 中没有自然语言规则。
  - 违规动作、重置、提交失败和客观观测符合中性反馈契约。
  - 单次批量调用可超过 16 步，但不能越过当前关剩余配额。
  - 第 300 步恰好通关时返回 `solved`，终局后的调用被锁定且不改变状态。
  - 同一 `attempt_id` 不能通过重启 MCP 重置步数，限流重开使用新 `attempt_id`。
  - 任一时刻只有一个假 CLI 子进程，关卡失败后不启动下一关。
  - 未配置墙钟上限时不会立即超时。
  - 非游戏工具事件触发 `policy_violation`，持续运行的假 CLI 及其子进程被立即终止。
  - 无法核验的 Codex `exec` 事件不会记为合规通关。
  - `policy_violation` 与 `cli_exited_early` 以完成态落库，当前关及后续关计 0 分并进入主榜均分，`--resume` 不重跑。
  - 恢复匹配区分 seed，并拒绝 API 批次。
  - CLI 与 API 结果进入同一数据库，并由同一 OAE 榜单返回。`llm_type`、`tool_calls` 与 `reflection_calls` 符合同榜字段契约。
- **既有先例**：现有 `cli/tests/` 的 runner、orchestrator 与 leaderboard Agent 测试，以及 v2 `anti_leakage` 测试。

### 接缝 5：数据迁移与 Pages 组装

- **被测对象**：两个根脚本，使用临时数据目录和临时 SQLite 库。
- **行为断言**：
  - 默认模式不改变源数据，也不产生目标数据。
  - `--apply` 后源库内容与源日志、回放不变，WAL 中已提交的数据进入目标库。
  - 过滤正确，去重能区分 `thinking`，并合并归一化后相同的 agent label。
  - 五张表完整，保留 run 的历史重试仍在，批次摘要不引用已裁剪的 run。
  - 外键与完整性检查通过，迁移后的相对路径有效，`has_replay = 0` 不触发缺失报错。
  - 目标库已存在时拒绝覆盖。引用文件缺失时失败，且不产生正式目标库。
  - Pages 包含落地页、`.nojekyll` 和两个站点，能够替换非空旧目录。
  - 根跳转保留 search 与 hash，双向链接固定进入对方首页。
  - 产物含敏感 CLI 字段或宿主机路径时构建失败，上一次可用产物不变。
  - v2 数据库不存在时，站点请求没有 404。
  - 构建输出包含手动发布命令。
- **既有先例**：现有存储、导出与 CLI 测试中的临时目录和临时数据库模式。

### 发布前人工验收

- 在主仓数据上执行默认 dry-run，与基线表核对。
- 使用 `--serve` 在浏览器中检查根跳转、版本互跳、v1 回放和 v2 空榜单。
- 在真实终端检查 TUI 与 Ctrl+C。
- 按 `README` 手动发布前，检查临时 worktree 中的差异。

## Out of Scope

- 新增第 23 个游戏，或修改 22 个游戏的核心规则。
- 重构引擎内部的 `Tier`、`LevelLimits` 或 `Chance` 数据结构。
- 修改 `v1.3` 的 330 道谜题及其哈希，或修改 v2 已标定的 66 个 $S_{\mathrm{opt}}$。
- 修改 `v1` 评分规则或 `v2-oae-1.0` 公式。
- 重命名或清理 v1 自有的 `v2` 历史标识。
- 创建跨版本的 `common/` 运行时包，或重命名 `puregamebench`、`puregamebench_cli`。
- 支持 v1 与 v2 在同一 Python 进程或同一已安装环境中共存。
- 在 `v2/cli/` 并发运行多个官方 CLI，或增加 Claude Code 与 Codex 之外的后端。
- 为 CLI Agent 补造 `<meta>` 或 **Rule Book** 数据。
- 将 v1 成绩换算为 OAE，或把两版成绩合并到同一榜单。
- 将原型阶段的 v2 评测数据迁入 `data/v2/`。
- 由迁移脚本清理源目录中的旧数据库、日志或回放。
- 将 `data/`、日志或回放 JSON 提交到 `main` 或功能分支。
- 在实现阶段自动发起大规模付费真实 LLM 全量跑分。
- 在脚本中提交或推送 `gh-pages`，新增自动发布流水线或自定义域名。
- 引入 Vitest 或其他新的测试依赖。

## Further Notes

### 建议执行顺序

1. **记录基线。** 保存现有测试结果、22 个官方 JSON 的 SHA-256 和 v1 官方榜单聚合输出。验证：基线可重复。
2. **复制拆分。** 将现有代码完整放入两棵子树，加入各自入口、根分发器与工程配置。验证：两侧在做减法前均可启动，模块落点正确。
3. **收敛 v1。** 仅移除 WitnessBench 实现，切换数据路径并加固导出器。验证：v1 测试通过，JSON 哈希与榜单聚合不变。
4. **收敛 v2 核心。** 裁剪 66 关，加固套件加载器与 `V2GameAdapter`，迁移核心测试，并解除 `core/__init__.py`、`cli.py` 与 `v2/tests/` 对旧模块的导入。验证：行为覆盖无遗漏，v2 核心测试通过。
5. **迁移 `v2/cli/`。** 切换到 `V2GameAdapter` 与同榜入库，解除剩余旧导入。验证：JSON-RPC、预算、匿名化、沙箱、完成态和同榜测试通过。
6. **删除 v2 中的旧 v1 模块。** 验证：删除前后 v2 测试均全绿。
7. **完成迁移与站点脚本。** 验证：临时数据库、空 v2 库和 Pages 组装测试通过。
8. **更新文档。** 验证：README 中的本地命令可以执行，发布命令经过人工核对，词汇表链接有效。
9. **处理主仓数据。** 由用户核对 dry-run 后，再决定是否执行 `--apply`、清理旧文件和手动发布。

### 数据与发布安全边界

- 实现和测试期间，主仓数据只允许只读扫描。写入演练必须使用副本和独立的 `--target-data-dir`。
- `--apply` 不修改源数据，因此无需另建源库备份。清理旧文件前，应先核验 `data/v1/`，并自行归档需要留存的孤儿日志与回放。
- 保留谓词不含版本字段。若 dry-run 显示保留集中存在 WitnessBench run，应停止执行并确认数据来源，不能将其迁入 v1。历史标识 `v2-s1-*` 不能作为判断依据。
- 2807 个日志不等于 187 个 run × 15 关（2805）。保留集含 122 条历史重试，`eco_assumed` run 也未必逐关落盘。验收应以 `level_attempts` 的实际引用为准，不能用 run 数推算。
- 如果主仓在核验后新增了评测，基线数字会变化，此时应核对规则和差异来源，而不是强行匹配旧数字。
- 任何脚本都不得执行 `git push`。发布只能由用户按文档手动完成。
- 每次发布都会在 `gh-pages` 历史中增加快照。当前接受仓库体积增长，体积成为实际问题时再单独决定是否重写该分支历史。

### 结果解释边界

CLI Agent 与 API Harness 使用相同的关卡、每关 300 步预算和 OAE 公式，但 Harness 并不等价：

- API 模型通过 **Rule Book** 跨关继承规则。CLI Agent 每关使用独立子进程，没有对应的规则本。
- API 模型单次计划最多 16 步。CLI Agent 的单次批量调用只受当前关剩余配额约束。
- `tool_calls` 在两类 Harness 中含义不同，不应直接比较。

榜单应保留 `llm_type` 标识，使读者能够识别这些差异。

### 反过度设计核查清单

- [ ] 两棵子树之间没有 import，也没有新增共享运行时包。
- [ ] v1 与 v2 内部均无 `--ver` 分支，只有根分发器识别该参数。
- [ ] 分发器只负责选择版本、设置源码路径和转发，没有自定义信号处理器。
- [ ] 没有为旧 v2 Schema、旧套件或旧命令增加兼容层。v1 既有的 `--module*` 翻译除外。
- [ ] 没有新增抽象工厂、插件层或第三方依赖，前端测试仍使用 `node --import tsx --test`。
- [ ] 引擎内部的 `Tier`、`LevelLimits` 与 `Chance` 没有被重构。
- [ ] `v2/cli/` 没有另造回放、计分或入库 Schema。
- [ ] 官方谜题、哈希和 $S_{\mathrm{opt}}$ 没有重新生成。
- [ ] 每项未迁入 v2 的测试行为都对应明确废弃的 v1 特性。
- [ ] 迁移脚本只有 `--apply` 一个写入开关，没有多余的数据库副本。
- [ ] 站点脚本不包含 Git 发布逻辑，空 v2 导出没有第二套模板。
- [ ] `git status` 中没有 `data/`、回放 JSON、`node_modules` 或站点产物。
