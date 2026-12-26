# PureGameBenchmark v2（WitnessBench 范式）详细设计文档

- **日期**：2026-12-26
- **状态**：已定稿（Claude Opus CLI 第 1 轮审校修订，用户确认定稿）
- **Worktree 与分支**：`../PureGameBenchmark-v2`（分支 `feat/v2-witnessbench`，基线 commit `b5d4563`，含 `official v1.3` 全部 22 游戏完整快照）
- **参考范式**：[`fleet-ai/witnessbench`](https://github.com/fleet-ai/witnessbench)（隐式规则发现 + 无历史反思循环 + 连续递进 Episode + OAE 动作效率评分）

---

## 1. 目标、非目标与底线约束

### 1.1 目标（Goals）
1. **双版本并存（`--ver 2` 默认 / `--ver 1` 兼容）**：核心 `pgb` CLI 所有相关子命令统一支持 `--ver 1|2`（默认 `2`）；`--ver 1` 100% 保留原有 15 关/游戏、多轮 Tool Use、墙钟速度加分、`benchmark.db` 与 `data/site/` 行为。
2. **存储隔离与日志复用**：
   - 数据库隔离：v1 使用 `data/benchmark.db`，v2 使用 `data/benchmark_v2.db`。
   - 目录复用：v1 与 v2 共享 `data/logs/` 和 `data/replays/`（文件名增加 `v2_` 前缀/独立 `run_id` 避免冲突）。
   - 静态站点隔离：v1 输出到 `data/site/`，v2 输出到 `data/site/v2/`。
3. **66 关精简 Hard 套件**：v2 复用现有 `suites/official/*.json`（保持 v1 文件与哈希 100% 不变），每个游戏按 `difficulty_metrics["primary"]` 选取最难的 **Top 3 关卡**（共 22 游戏 × 3 关 = **66 关**），固化到旁路基准文件 `suites/official/v2_ref_steps.json`；默认评测与官方主榜仍沿用 **12 core（36 关）+ 10 opt-in（30 关）** 划分。
4. **半隐式规则发现（覆盖全部 22 游戏）**：保留动作合法输入格式与参数语法，彻底移除所有游戏规则、符号含义、机制解释与胜利条件；统一取消“一错即死”与 `chance` 上限，脱敏运行时规则解释文案，保留物理/实验类客观观测信号。
5. **WitnessBench 无历史反思 Harness**：实现无多轮对话历史的单轮反思循环（`<meta>` + `<add>/<delete>/<keep/>` 显式规则本 + `<plan>` JSON 动作数组），每游戏 3 关（`L1 → L2 → L3`）串行推进、跨关继承规则本，单关失败即中止整局；统一常数预算（**300 原子步/关、150 反思调用/局、16 原子步/计划、取消单关墙钟上限**）。
6. **严格 OAE 评分体系与 Web 展示**：采用 WitnessBench OAE 公式，单游戏 `0–100` 分，总榜按 12 core 算术均值（`0–100`）排序；支持关卡级 `--resume` 断点续跑与 `--seeds N` 多种子扩展；静态站点 `data/site/v2/` 复用现有 22 套 Three.js 3D 场景并新增每轮反思与规则本演化查看面板。

### 1.2 非目标（Non-Goals）
- 本次 **不修改 `cli/`（PureGameBenchmarkCli / Claude Code / Codex 包装器）**。
- 不修改现有 `suites/official/*.json` 与 `suites/official/manifest.json` 的任何字节，确保 v1 历史数据与校验哈希完全稳定。
- 不引入新的重型第三方依赖（保持纯 Python stdlib + 现有 `pyproject.toml` / `web/package.json` 依赖）。
- 不自动执行大规模真实 LLM 评测（实现阶段仅靠离线单元测试/Mock 策略验证；如做真实 LLM 冒烟测试，严格遵循仅跑单关 + `deepseek` 的约束）。

### 1.3 底线约束（Anti-Goals）
- 严禁在 v2 任何 LLM 可见文本（system prompt、user prompt、动作 Schema、运行时反馈、状态行）中泄露游戏名、经典别名或未发现的规则文案。
- 严禁在 v2 启用 `--eco`（隐式规则模式下绝不可假设未测核心游戏满分）。
- 严禁在 v1 运行路径中引入行为回归或破坏 `data/benchmark.db` / `data/site/`。

---

## 2. 版本路由、Worktree 协作与存储隔离

### 2.1 `RuntimePaths` 扩展（`src/puregamebench/core/paths.py`）

为防止未修改的 `cli/`（`cli/puregamebench_cli/cli.py` 无 `ver` 参数调用 `resolve_paths()`）误写 v2 数据库，Python 层 `RuntimePaths.benchmark_ver: Literal[1, 2] = 1` 与 `resolve_paths(..., ver: int = 1)` **默认保持 `1`**；仅 `pgb` CLI 解析器的 `--ver {1,2}` 默认取 `2` 并显式传入 `resolve_paths(..., ver=args.ver)`：

| 产物 | `--ver 1` 路径 | `--ver 2` 路径 | 说明 |
| :--- | :--- | :--- | :--- |
| SQLite 数据库 | `<data_dir>/benchmark.db` | `<data_dir>/benchmark_v2.db` | 彻底隔离 Schema 与榜单数据 |
| 原始审计日志 | `<data_dir>/logs/<attempt_id>.jsonl` | `<data_dir>/logs/<attempt_id>.jsonl` | 复用目录；v2 的 `run_id` 与 `attempt_id` 统一取 `v2_<uuid>`（不重复叠加前缀） |
| 压缩 3D 回放 | `<data_dir>/replays/<attempt_id>.json` | `<data_dir>/replays/<attempt_id>.json` | 复用目录与现有 `write_replay_atomic` 非压缩 `.json` 格式，前端与导出器零分叉 |
| 静态导出站点 | `<data_dir>/site/` | `<data_dir>/site/v2/` | 静态构建产物互不覆盖 |

> **Worktree 与主仓共享 `data/` 说明**：在 `../PureGameBenchmark-v2` 中运行时，若希望直接复用主仓的 `data/logs/`、`data/replays/` 与 `config.yaml`，可通过 `--data-dir /Users/dfbb/Sites/ai-infra/PureGameBenchmark/data`、`--config /Users/dfbb/Sites/ai-infra/PureGameBenchmark/config.yaml` 或环境变量 `PGB_DATA_DIR` 指定，也可按需在 worktree 根建立软链（`data/` 与 `config.yaml` 已在 `.gitignore` 中忽略）。

### 2.2 CLI `--ver` 路由矩阵（`src/puregamebench/cli.py`）

对齐 `cli.py` 真实子命令树，在所有读写运行结果的子命令上统一新增 `--ver {1,2}`（CLI 默认 `2`；`pgb generate` 与版本无关无需 `--ver`，`pgb db import-legacy` 固定仅导入历史 v1 结果至 `benchmark.db`）：

| 真实子命令 | `--ver 1` 行为 | `--ver 2` 行为（CLI 默认） |
| :--- | :--- | :--- |
| `pgb run` | 原有 v1 Runner（15 关、Tool Use、v2.0 时间加分、支持 `--eco`；中断续跑提示显式带 `--ver 1`） | 新 v2 WitnessBench Harness（3 关串行、无历史反思、OAE 评分、支持 `--seeds`、**显式拒绝 `--eco`**） |
| `pgb list-games` | 列出 22 游戏及 v1 `LevelLimits` | 列出 22 游戏、v2 Top-3 Hard 关卡 ID、基准 `S_opt` 与统一常数预算 |
| `pgb leaderboard show` | 读取 `benchmark.db` 输出 v1 榜单 | 读取 `benchmark_v2.db` 输出 v2 0–100 OAE 榜单（含通关数、步骤、反思数、多 seed 均值±标准差） |
| `pgb leaderboard build` | 从 `benchmark.db` 导出到 `data/site/` | 从 `benchmark_v2.db` 导出到 `data/site/v2/`（写入 `benchmark_version: 2` 元信息） |
| `pgb leaderboard serve` | 托管 `data/site/` | 托管 `data/site/v2/` |
| `pgb leaderboard backup / rename` | 操作 `benchmark.db` | 操作 `benchmark_v2.db` |
| `pgb verify-suite` | 校验 v1 `suites/official/*.json` 与 `manifest.json` | 校验 v1 套件完整性的同时，校验 `suites/official/v2_ref_steps.json` 中 66 题 ID、`S_opt` 与正整数约束 |

> 约束：`pgb run --ver 2 --eco` 立即以退出码 2 报错退出，提示 v2 隐式规则模式下禁用 `--eco`。`pgb run --ver 2 --tier ...` 仅允许 `hard` 或省略（若显式传入 `easy`/`medium` 报错提示 v2 仅保留最难 3 关）。`pgb leaderboard show --suite legacy` 固定路由读取 v1 `benchmark.db`（与 `pgb db import-legacy` 保持一致）；仓库根 `run.py` 旧版兼容包装器固定转发 `--ver 1`。

---

## 3. v2 66 关 Hard 套件与 `S_opt` 基准固化

### 3.1 选关规则与冻结清单

- **选关算法**：对每个游戏读取 `suites/official/<game_id>.json` 中 `tier == "hard"` 的 5 道题，按 `(float(difficulty_metrics["primary"]), id)` **降序取前 3 题**作为该游戏最难 3 关；随后将这 3 题按 `(float(difficulty_metrics["primary"]), id)` **升序排列为 `L1 → L2 → L3`**（由浅入深串行闯关，OAE 权重依次为 `1, 2, 3`，权重和为 `6`）。
- **旁路冻结文件**：新建 `suites/official/v2_ref_steps.json`（与 `manifest.json` 同级，绝不修改任何现有 `.json`），记录 `schema_version = 1`、`v2_suite_version = "v2.0"` 及每个游戏的 `levels: [{index, level_id, puzzle_hash, primary, ref_steps, ref_method}]`（完整性由外部联合 SHA-256 与逐题 `puzzle_hash` 校验，不设文件内部自指校验和）。

以下为全部 22 个游戏的精确冻结关卡清单（已基于现有 `suites/official/*.json` 核实；表中 `hard-XX` 为官方完整 `level_id = "<game_id>-hard-XX"` 的简写，`v2_ref_steps.json` 存储完整 `level_id`）：

| Code | Game ID | 榜单池 | Hidden | L1（权重 1） | L2（权重 2） | L3（权重 3） | `S_opt` 标定方式 |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `game1` | `bridge_lab` | **core** | No | `hard-03` (2368.3) | `hard-05` (2388.5) | `hard-02` (2408.2) | 固定 `1`（1 次合格 `submit`） |
| `game2` | `cube` | **core** | No | `hard-01` (112) | `hard-04` (114) | `hard-05` (114) | 实测 `witness` 原子步 (`12/14/14`) |
| `game3` | `sokoban` | **core** | No | `hard-05` (36) | `hard-01` (44) | `hard-03` (46) | 实测 `witness` 原子步 (`82/103/135`) |
| `game4` | `freecell` | **core** | No | `hard-02` (3091) | `hard-01` (3101) | `hard-04` (3103) | 实测 `witness` 累计 `steps_delta` (`91/101/103`) |
| `game5` | `klotski` | **core** | No | `hard-02` (97) | `hard-01` (100) | `hard-05` (114) | 实测 `witness` 累计 `steps_delta` (`97/100/114`) |
| `game6` | `minesweeper` | **core** | Yes | `hard-01` (3328) | `hard-04` (3348) | `hard-02` (3394) | 内置无猜逻辑求解器路径 `reveal` 步数 (`92/117/89`) |
| `game8` | `tangram` | **core** | No | `hard-01` (3960) | `hard-02` (3960) | `hard-03` (3975) | 实测 `witness`（7 次放置 + 1 次 `submit` = `8/8/8`） |
| `game9` | `blackbox` | **core** | Yes | `hard-03` (3078) | `hard-05` (3088) | `hard-04` (3090) | 确定性光线求解器（精确等价类唯一所需光线数 + 1 `submit`） |
| `game12` | `guess` | **core** | Yes | `hard-03` (3172) | `hard-04` (3173) | `hard-01` (3198) | 确定性最大信息熵候选求解器步数 |
| `game13` | `loopy` | **core** | No | `hard-03` (3211) | `hard-05` (3226) | `hard-02` (3268) | 实测 `witness` 边设置数 (`76/92/96`) |
| `game15` | `pattern` | **core** | No | `hard-04` (3441) | `hard-05` (3561) | `hard-01` (3632) | 实测 `witness` 填充格数 (`111/58/77`) |
| `game16` | `pegs` | **core** | No | `hard-03` (3732) | `hard-05` (3732) | `hard-04` (3923) | 实测 `witness` 跳跃数 (`24/24/31`) |
| `game7` | `sudoku` | opt-in | No | `hard-01` (358) | `hard-04` (358) | `hard-05` (358) | 实测 `witness` 填空数 (`58/58/58`) |
| `game10` | `bridges` | opt-in | No | `hard-03` (3250) | `hard-01` (3270) | `hard-05` (3270) | 实测 `witness` 建桥数 (`24/26/27`) |
| `game11` | `dominosa` | opt-in | No | `hard-04` (3487) | `hard-01` (3533) | `hard-02` (3544) | 实测 `witness` 多米诺数 (`28/28/28`) |
| `game14` | `flip` | opt-in | No | `hard-03` (3376) | `hard-02` (3435) | `hard-04` (3484) | 实测 `witness` 最少按压数 (`9/11/11`) |
| `game17` | `kakuro` | opt-in | No | `hard-04` (3450) | `hard-02` (3563) | `hard-05` (3565) | 实测 `witness` 填数格数 (`56/44/56`) |
| `game18` | `yinyang` | opt-in | No | `hard-01` (3442) | `hard-02` (3444) | `hard-04` (3519) | 实测 `witness` 填色格数 (`67/66/68`) |
| `game19` | `marble_run` | opt-in | No | `hard-01` (3666) | `hard-05` (3672) | `hard-02` (3706) | 实测 `witness`（放置方块数 + 1 次 `simulate` = `39/47/48`） |
| `game20` | `atomix` | opt-in | No | `hard-01` (27) | `hard-04` (32) | `hard-02` (35) | 实测 `witness` 滑动步数 (`27/32/35`) |
| `game21` | `rush_hour` | opt-in | No | `hard-01` (43) | `hard-04` (43) | `hard-05` (43) | 实测 `witness` 整滑步数 (`43/43/43`) |
| `game22` | `baba_is_you` | opt-in | No | `hard-05` (38) | `hard-01` (40) | `hard-02` (40) | 实测 `witness` 移动步数 (`38/40/40`) |

### 3.2 三类隐藏态推理游戏的确定性 `S_opt` 求解器设计
为避免“作弊直猜 `S_opt=1`”导致评分失真，由独立模块 `src/puregamebench/v2/baselines.py` 生成并冻结 `v2_ref_steps.json`（冻结前全部 66 关须经 `V2GameAdapter` 实测回放校验）：
1. **`guess`（6 槽 8 色可重复，全空间 $8^6 = 262,144$）**：确定性最大香农熵候选集求解器。首猜固定规范模式 `colors[:2]*2 + colors[2:4]`（6 槽 8 色可重复时为 `[R, R, G, G, B, Y]`；不可重复时为 `colors[:length]`）；每轮精确过滤剩余合法候选集 $C$，从 $C$（当 $|C| > 2000$ 时取确定性等步长子集 `C[::max(1, len(C)//2000)][:2000]` 评估分桶熵，避免首轮 $O(|C|^2)$ 爆炸）中选择反馈分桶香农熵最大的猜测（字典序最小平局决胜），直至精确命中，记录步数写入 `v2_ref_steps.json`。
2. **`blackbox`（8×8 棋盘 5–6 原子）**：贪心选端口与精确终止判定分离。每步利用确定性固定种子一致样本池评估尚未发射端口的分桶熵以贪心选取下一发射端口（样本耗尽时由回溯搜索补充一致样本）；**终止判定不依赖采样**，而是运行 8×8 网格精确回溯约束搜索，验证是否不存在任何“与已发射端口观测一致、但全 32 端口签名 `all_port_signature` 不同”的合法原子配置（与 `BlackBoxGame.submit()` 判定严格等价）。唯一确定后记 `ref_steps = 发射光线数 + 1 (submit)`。
3. **`minesweeper`（16×16 45 雷）**：直接复用 `puregamebench.games.minesweeper.generator.solve_minesweeper_logic`（地雷集从 `plugin.create_instance(puzzle)._game.mines` 或 `puzzle.witness["mines"]` 读取，因 `puzzle.payload` 不含地雷），在禁止标雷作弊前提下计算推演翻开所有安全格路径上的 `reveal` 单元格步数（已被级联洪泛自动翻开的格子不重复计步，实测 `92 / 117 / 89`；若有模型走更短合法路径则由 OAE `1.15` 上限自然封顶）。

> 自定义套件（`--suite custom --ver 2`）运行时，按相同排序规则取最多 3 关（$K \in \{1,2,3\}$），实时调用 `baselines.compute_ref_steps()` 计算 `S_opt`。

---

## 4. WitnessBench 无历史反思 Harness 架构

新建独立包 `src/puregamebench/v2/`，与 v1 的 `src/puregamebench/core/runner.py` 完全解耦：

```text
src/puregamebench/v2/
├── __init__.py
├── protocol.py       # v2 常量（300/150/16）、select_v2_levels、OAE 评分、V2EnvAdapter/V2PersistenceSink 契约
├── baselines.py      # v2_ref_steps.json 加载/校验、3 类隐藏态求解器
├── knowledge.py      # RuleStore（15 条上限、单轮最多 +2、去重、跨关原样继承 [carried]）
├── parse.py          # 纯函数标签解析器（<meta>/<add>/<delete>/<keep/>/<plan> JSON 数组）
├── prompts.py        # 无历史双消息构造器（system_prompt + user_message）
├── history.py        # ObservationWindow（近期步骤与状态变化摘要）+ TrialMemory（失败提交/重置记录）
├── adapters.py       # V2GameAdapter：统一包装 22 个游戏的半隐式化、去致死、通用 reset 与反馈脱敏
└── runner.py         # Episode 执行主循环（3 关串行、断点续跑、事件发射、日志与回放写入）
```

### 4.1 统一预算常数与终止条件（严格对齐 WitnessBench）

| 参数 | 数值 | 说明 |
| :--- | :---: | :--- |
| `V2_LEVELS_PER_GAME` | `3` | 每游戏最难 3 关（`L1 → L2 → L3`） |
| `V2_MAX_STEPS_PER_LEVEL` | `300` | 单关原子动作步数上限（所有已执行的动作项，含被拒/无变化动作、失败提交与 `reset`，每项统一计 `max(1, outcome.steps_delta)` 步） |
| `V2_MAX_REFLECTIONS_PER_EPISODE` | `150` | 每局 3 关总反思调用上限（50 次/关比例，对齐 WitnessBench） |
| `V2_PLAN_CAP` | `16` | 单次 `<plan>` 最多执行的原子步数（超出截断并写 notice） |
| `V2_MAX_RULES` | `15` | 规则本最大条目数 |
| `V2_MAX_NEW_RULES_PER_CALL` | `2` | 单次反思最多生效的 `<add>` 数量 |
| `V2_MAX_CONSECUTIVE_INVALID` | `5` | 连续输出截断或无有效 `<plan>` 达 5 次则中止本关（并结束本局） |
| `V2_LEVEL_WALL_CLOCK_CAP` | `None` | **取消单关墙钟上限**（`deadline_mono=None`，保留 `LLMClient` 单次 HTTP 请求超时与重试保护） |

**Episode 终止判定（按先触发者生效）**：
1. 3 关全部通关 → `game_won`（Episode 成功完成，`is_complete = 1`）。
2. 当前关耗尽 `300` 原子步仍未通关 → `level_budget`（立即中止整个游戏 Episode，`is_complete = 1`，未到达的后续关卡不写 `level_attempts` 行且计 0 分）。
3. 整局耗尽 `150` 次反思调用且最后一次计划执行完仍未通关 → `call_budget`（立即中止整个游戏 Episode，`is_complete = 1`）。
4. 连续 `5` 次回复被截断或无有效 `<plan>` → `invalid_reply_limit`（中止本关及整局，`is_complete = 1`）。
5. 不可恢复 API 错误或用户中断 → `api_error` / `interrupted`（`is_complete = 0`，可通过 `--resume` 续跑）。

### 4.2 无历史双消息构造（`prompts.py`）与纯文本 `LLMClient.chat` 扩展

每次需要新计划时，Harness 不传任何多轮历史，而是通过 `llm_client.chat(messages=[system_msg, user_msg], tools=None)` 发起纯文本单轮反思调用（保留模型的 `thinking/reasoning` 能力与配置）。为此同步扩展 `src/puregamebench/core/llm_client.py`：当 `tools` 为 `None` 或空序列时，跳过工具 Schema 转换并在 `anthropic_message`、`openai_completion`、`openai_response` 三种协议请求体中省略 `tools` 字段（避免 `None` 迭代 `TypeError` 或空数组被上游 API 拒绝）。

- **System Message（固定模板 + 当前游戏动作语法表）**：
  1. 身份与核心先验（借鉴 WitnessBench `P1 Objectness` / `P2 Agentness` / `P3 Numbers` / `P4 Geometry` + 假设检验循环 Observe → Hypothesize → Predict → Act → Verify）。
  2. 硬性约束：`MAX_RULES=15`、单轮最多 2 条 `<add>`、单次 `<plan>` 最多 16 原子步、规则精简为一句话、不盲目重复相同无效动作。
  3. 通用元操作说明：仅说明 `reset`（重置当前关棋盘至初始态，不退还已消耗步数，不丢失已发现的规则本）以及 `<plan>` JSON 数组格式。
  4. **动作语法表（半隐式核心）**：仅列出当前游戏允许的 `action` 名称及参数 JSON 类型/取值范围（例如 `{"action": "move", "args": {"dir": "U"|"D"|"L"|"R"}}` 或 `{"action": "set_cells", "args": {"moves": [{"r": int, "c": int, "v": 1..9}]}}`），**零规则描述、零符号解释、零胜负说明**。

- **User Message（每轮全量重建）**：
  1. `## Episode Progress`: `Game: gameX | Level 1/3 | Level Steps: 42/300 | Episode Reflections: 6/150`
  2. `## Current State`: 当前棋盘 ASCII 视图（仅中性符号与坐标轴，去除 v1 标题中的规则提示语）。
  3. `## Action Usage Summary`: 各动作已调用次数、触发状态变化率、无变化率（对应 WitnessBench `Known Action Semantics`）。
  4. `## Recent Observations (last 20 atomic steps)`: 最近 20 个原子步的动作、是否改变状态、中性反馈摘要（及物理/实验类客观观测）。
  5. `## Current Rule Book (n/15 rules)`: 编号规则列表，跨关继承的规则标注 `[carried]`。
  6. `## Harness Notices`: 截断提醒、超额 `<add>`/`<plan>` 丢弃提醒、语法解析错误、跨关切换提示。
  7. `## Recent Rejected Attempts / Resets`: 最近 5 次失败提交或重置摘要（供对比归纳边界条件）。
  8. `## Output Format`: 严格要求输出 `<meta>...</meta>`、`<delete>n</delete>`/`<add>...</add>`/`<keep/>`、`<plan>[...]</plan>`。

### 4.3 标签解析与 `<plan>` 原子步展开（`parse.py`）

- 严格对齐 WitnessBench 的总函数解析策略（永不抛异常，从最后一个闭合 `<plan>...</plan>` 提取）：
  - 提取所有 `<delete>n</delete>`（先删后增）与 `<add>rule</add>`（忽略 `<= 3` 字符空内容、不区分大小写去重、每轮最多生效 2 条、总数上限 15 条；超额写入 `Harness Notices`）。
  - `<plan>` 内解析 JSON 数组（自动剥离可能误包裹的 ```json 围栏）；每项格式为 `{"action": "<name>", "args": {...}}`。
- **原子步展开、16 步上限与引擎预算解耦**：
  - 单次 `<plan>` 的可用步数配额为 `cap = min(V2_PLAN_CAP, V2_MAX_STEPS_PER_LEVEL - level_steps)`。为防止模型用批量参数（如 `moves: "RRRR..."` 或 50 格 `set_cells`）绕过 `16` 步上限，适配器按剩余配额将序列移动拆分为单步执行、或将批量数组参数（如 `cells`/`blocks`/`edges`）切片至剩余 `cap`；超出第 16 步的动作直接丢弃，并在下一轮 `Harness Notices` 中明确告知。
  - 每个实际执行的原子动作统一按 `cost = max(1, outcome.steps_delta)` 扣减配额并计入 $S^\ell_{\mathrm{agent}}$（确保被拒/撞墙/无变化试探均消耗至少 1 步，同时保留 `freecell` `auto_sweep` 按实际移牌张数计步以与 $S_{\mathrm{opt}}$ 同单位）。
  - **引擎内部 `StepBudget` 保护**：部分 v1 引擎（`sokoban`、`atomix`、`baba_is_you`）在 `steps_executed >= budget.remaining_steps` 时会误触发 `_reset_chance("steps_exhausted")` 重置棋盘；因此 `V2GameAdapter` 向底层 v1 实例统一传入充裕内部预算 `StepBudget(remaining_steps=999_999, remaining_calls=999_999, max_batch_size=16)`（仅 `freecell` 的 `auto_sweep` 传入 `remaining_steps=cap` 以限制单次贪心收牌上限），所有 `16` / `300` 步预算截断完全由 `V2GameAdapter` 统一掌控。
  - 若计划执行中途触发 **关卡通关（`SOLVED`）** 或 **自动重置（如踩雷/死局）**，立即中止本计划剩余动作并触发下一次反思（通关则直接推进到下一关并执行 `RuleStore.carry_over()`）。
- **无有效计划与输出截断兜底**：
  - `response.stop_reason == "max_tokens"`（输出截断，对齐 `ChatResponse.stop_reason` 规范化字段）：计 1 次反思调用，不应用规则编辑与计划，不消耗棋盘原子步，下一轮写入 `TRUNCATED_NOTICE`，连续无效计数 `+1`。
  - 缺失 `<plan>` 或 JSON 无法解析出任何合法动作项：仍应用已闭合的 `<add>/<delete>`（若有），不执行随机动作，计 1 次反思调用并写入具体语法错误 notice，连续无效计数 `+1`。
  - 一旦某轮成功执行至少 1 个原子动作，连续无效计数归零；达到 `5` 次立即终止本关（`invalid_reply_limit`）。

### 4.4 `RuleStore` 跨关继承机制（`knowledge.py`）

- 维护有序规则列表 `rules: list[RuleEntry]`（`id`, `text`, `origin_level`, `carried: bool`）。
- 通关 `L1 → L2` 或 `L2 → L3` 时执行 `carry_over(next_level)`：
  - 原样保留当前全部规则并统一标记 `carried=True`（不做基于正则的坐标删除，避免误删如 `guess` 反馈元组 `(6, 0)`、相对偏移 `[0, -1]` 或原点 `(0, 0)` 等合法通用规则；过时的局部假设由模型在新关通过 `<delete>` 自主淘汰）。
  - 每关通关后立即将 `RuleStore.to_dict()` 序列化写入 `benchmark_v2.db`，支持关卡级 `--resume`。

---

## 5. 全部 22 个子游戏的 v2 适配规范

采用 **Adapter 装饰器模式（`V2GameAdapter`）** 包装各游戏已有 `GamePlugin` / `GameInstance`，保证 **v1 引擎代码零破坏**，同时统一完成 4 项改造：

1. **中性 Prompt、纯语法 Schema 与公开参数补齐**：
   - v2 完全不调用 v1 的 `instance.system_prompt()` 和 `instance.initial_message()`，改由 `V2GameAdapter` 提供精简中性 `action_schemas()`（仅含动作名、参数名、类型与值域，无任何规则解释；将暴露游戏身份或真名的动作名在适配器层统一映射为中性名：`auto_move_foundations` → `auto_sweep`、`place_domino`/`remove_domino` → `place_pair`/`remove_pair`、`set_bridge` → `set_link`、`guess` → `propose`、`toggle_guess` → `toggle_mark`）。
   - `render_neutral_state()`（以及供 TUI 显示的脱敏 `render_neutral_rich()`）在渲染棋盘时，**剥离 `render_ascii()` 正文与页脚中内嵌的规则/目标/违规统计与状态膨胀行**（包括 `flip` 规则头与 `Goal: turn all tiles OFF`、`pegs` `Goal:` 与含 `peg` 的 `Legend:` 行、`kakuro` `Unsatisfied runs`、`yinyang` `2x2 violations` 与 `(N components)`、`minesweeper` `safe / mines`、`freecell` 首行 `Foundations:` 替换为 `Targets:`、`baba_is_you` 底部 `Active Rules:` 块、`marble_run` `Goal:` 与 `Max momentum`、`atomix` `Target Pattern (...):` 规则解释文字仅留图案与偏移、`tangram` `Submits: x/3`、`bridge_lab` `Attempts: x/2`；同时将 `guess` `max_guesses=300` 产生的尾部空占位行折叠为仅保留已提交记录与最多 1 行待填行），并**附上原 `initial_message()` 中必不可少的中性公开规格数据**（`bridge_lab` 递归剔除顶层及 `advanced.leaves[*].problem` 中 `"title"`/`"rules"`/`"description"`/`"notes"` 后的结构数值 JSON、`tangram` 各块基元顶点与目标多边形 $\mathbb{Q}(\sqrt{2})$ 顶点坐标、`blackbox` 提交所需坐标数量 `N`、`marble_run` 三维尺寸与可用组件库存计数）。
2. **统一 `reset` 动作**：所有 22 个游戏均暴露 `{"action": "reset", "args": {}}`（替代 v1 零散的 `restart` / `clear_board`）：
   - 将当前关卡重建回初始 `PuzzleSpec` 状态，保留已消耗的 `level_steps` 与 `RuleStore`。
   - 若自开局或上次 `reset` 后尚未改变状态，不重建引擎，标记 `noop_reset` 并消耗 `1` 原子步（对齐 WitnessBench）。
3. **取消一错即死、`chance` 上限与引擎内部锁死**：拦截所有非通关终局信号，并在构造实例时用浅拷贝配置解除底层次数锁死（**绝不原地修改与 v1 共享的 `plugin.meta` 或官方 `PuzzleSpec` 字典**）：
   - **解除内部锁死**：`guess` 拷贝 `payload` 设 `max_guesses = 300`；`blackbox` 拷贝 `payload` 设 `max_rays = 32`（覆盖全部 32 个边界端口），且在错误 `submit` 置 `_failed = True` 后自动重建实例并静默重放已发射端口与草稿标记；`bridge_lab` 实例化后覆写 `inst._limits = LevelLimits(..., max_steps=300, max_tool_calls=300)`（因 `BridgeLabPlugin.create_instance(puzzle)` 仅收单参数）；`tangram` 实例化后设 `_game.max_submits = 300`。
   - **不可恢复状态**（`minesweeper` 踩雷、`pegs` 死局、`sokoban`/`atomix`/`baba_is_you` 死锁或无 YOU）：记录本次触发事件与终态快照帧，自动重置回当前关初始棋盘（计入已耗原子步），返回中性通知 `"STATE_RESET: board returned to initial state"`。
   - **提交校验失败**（`blackbox`、`bridge_lab`、`tangram`、`guess` 未猜中、`marble_run` 模拟未到达终点）：不重置已搭建的草稿（`guess` 保留历史猜测记录；`bridge_lab`/`tangram`/`marble_run`/`blackbox` 保留当前布局允许增量修改或自行 `reset`），返回脱敏后的否定/观测结果并允许继续试错。
4. **运行时反馈脱敏（分层策略）**：

| 游戏分类 | 包含游戏 | 保留的动作语法（v2 中性名） | 规则拦截/失败时的中性反馈规范 |
| :--- | :--- | :--- | :--- |
| **A. 空间移动与推箱类**（7 个） | `sokoban`, `cube`, `klotski`, `pegs`, `atomix`, `rush_hour`, `baba_is_you` | 方向/方块滑动/旋转/跳跃 + `reset` | 成功返回 `"OK (moved)"` + 中性棋盘；撞墙/非法移动返回 `"REJECTED (no state change)"`（不解释碰撞/推箱/轴向规则）；死锁自动重置返回 `"STATE_RESET"` |
| **B. 网格填涂与拓扑约束类**（9 个） | `sudoku`, `bridges`, `dominosa`, `loopy`, `flip`, `pattern`, `kakuro`, `yinyang`, `freecell` | `set_cells`/`clear_cells`/`set_edges`/`set_link`/`place_pair`/`remove_pair`/`press`/`move`/`auto_sweep` + `reset` | 语法越界返回明确坐标/范围错误；规则冲突（如锁定格、交叉、重复、非法移牌）仅返 `"REJECTED"` + 当前中性棋盘（删除 `"duplicates in row"`, `"crosses bridge"`, `"not alternating colors"` 等规则提示）；填满未通关时不剧透具体违背哪条规则 |
| **C. 隐藏态主动实验类**（3 个） | `minesweeper`, `blackbox`, `guess` | `reveal`/`flag`/`unflag`、`fire`/`toggle_mark`/`submit`、`propose` + `reset` | **保留客观实验观测**：`minesweeper` 保留翻开后的数字格，踩雷显示触发坐标并触发 `"STATE_RESET"`（隐藏 `"mine"` 等词）；`blackbox` 保留端口观测结果（`HIT` / `REFLECT` / `EXIT:<port>`），错误 `submit` 仅返 `"SUBMIT_REJECTED"`；`guess` 保留 `(exact, partial)` 两个计数，取消 10 轮死亡上限（受 300 步约束） |
| **D. 物理与几何构造类**（3 个） | `bridge_lab`, `tangram`, `marble_run` | `submit(design)`、`place`/`remove`/`submit`、`place_blocks`/`remove_blocks`/`simulate` + `reset` | **保留现有客观物理/仿真数值观测并隐藏规则文案**：`bridge_lab` 保留引擎已有的定量校验回传（造价 `cost` 与首个超限项的 `ratio`/`value`/`capacity`/`front_m` 数值，隐藏力学规范教学文本，不额外改写引擎）；`tangram` 保留 `"SUBMIT_REJECTED"` 及客观覆盖比例/重叠布尔值；`marble_run` `simulate()` 保留物体逐步 `(r, c, z)` 客观轨迹与停驻位置，隐藏规则名词解释 |

> **统一去泄露防线**：在 `tests/v2/test_v2_anti_leakage.py` 中，对全部 22 个游戏的 v2 `system_prompt`、`initial_user_message`、`action_schemas` 以及**执行动作后的 `render_neutral_state()` 与错误/重置反馈**执行全生命周期断言——不仅禁止真实游戏名与别名（含 `domino`, `foundation`, `mines`），还禁止出现暴露胜利条件/规则机制的黑名单词汇（如 `"win by"`, `"Goal:"`, `"must sum to"`, `"cannot pull"`, `"single closed loop"`, `"2x2"`, `"Unsatisfied runs"`, `"push box onto goal"` 等）。

---

## 6. v2 评分规则（严格 WitnessBench OAE）与榜单聚合

### 6.1 单关与单游戏公式

- **单关得分**（$\ell \in \{1, 2, 3\}$）：
  $$\mathrm{score}_\ell = \begin{cases} \min\!\left(\left(\dfrac{S^\ell_{\mathrm{opt}}}{S^\ell_{\mathrm{agent}}}\right)^2,\; 1.15\right) & \text{if level }\ell\text{ solved} \\ 0 & \text{otherwise (failed or unreached)} \end{cases}$$
  - $S^\ell_{\mathrm{agent}}$：本关累计消耗的全部原子动作步数（含失败尝试、无效提交与 `reset`），满足 $S^\ell_{\mathrm{agent}} \ge 1$。
  - $S^\ell_{\mathrm{opt}}$：来自 `suites/official/v2_ref_steps.json` 的冻结基准步数。
  - 取消 v1 的所有墙钟时间加分项（`speed_bonus = 0`）。

- **单游戏得分**（官方标准 $L = 3$，权重 $w_\ell = \ell \in \{1, 2, 3\}$，分母 $W = \sum_{\ell=1}^{3} \ell = 6$）：
  $$\mathrm{Score}_g = 100 \cdot \min\!\left(\frac{\sum_{\ell=1}^{L} \ell \cdot \mathrm{score}_\ell}{W},\; \frac{\sum_{\ell=1}^{L} \ell \cdot \mathbf{1}[\ell\ \text{solved}]}{W}\right) \in [0,\ 100]$$
  - 通关 `L1` 上限 `16.67` 分；通关 `L1+L2` 上限 `50.00` 分；3 关全通上限 `100.00` 分（单关超常效率 `<= 1.15` 可弥补另一关效率损耗，但永远不能弥补未通关的损失；注：`bridge_lab` 因 $S_{\mathrm{opt}}=1$，第 2 次提交通关单关效率为 $0.25$，属固定口径设计）。
  - **非完整子集与 Custom 分母约定**：官方套件使用 `--levels` 仅跑部分关卡（如单关冒烟测试）时，保留各关在冻结清单中的原始 `level_index`（$\ell \in \{1,2,3\}$）与固定分母 $W = 6$，且该 `run` 标记 `is_complete = 0`（不进入官方主榜）；`--suite custom` 某游戏含 $K \in \{1,2,3\}$ 关时，按升序赋 $\ell = 1..K$，分母取 $W = \sum_{\ell=1}^{K} \ell = K(K+1)/2$。

### 6.2 多种子与官方总榜聚合

- **多种子重复试验（`--seeds N`，默认 `1`，试验序号 `seed = 0..N-1`）**：
  - 因官方谜题本身固定且上游 LLM API 不保证跨厂商确定性随机种子，`seed` 定义为**独立重复评测序号（trial index）**。
  - 同一批次（`batch_id`）内单模型在同一游戏上跑 $N$ 个 `seed` 时，每个 `(game_id, seed)` 独立执行完整 3 关 Episode 并写入独立 `runs` 行；前后端统一按各 `(model, thinking, agent, game_id)` 最新已完成（`is_complete = 1`）`run` 所属 `batch_id` 内的全部已完成 `seed`（按 `seed` 去重）聚合：游戏得分取 $\mathrm{Score}_g$ 算术均值，样本标准差（`ddof = 1`）记为 `oae_std`（`seeds_count == 1` 时为 `null`），通关数 `Levels Beaten` 取各 `seed` 通关数的均值。
- **总榜评分与版本标识（12 core + 10 opt-in）**：
  - **独立规则版本标识**：v2 固定写入 `rules_version = "v2-oae-1.0"`（避免与 v1 的 `SCORING_RULES_VERSION = "2.0"` 冲突），`runs.suite_manifest_hash` 取 `manifest.json` 与 `v2_ref_steps.json` 的联合 SHA-256，防止基准变更混榜。
  - **主榜（Full Core Leaderboard）**：由专用聚合函数 `db.query_v2_leaderboard()` 计算（不走 v1 的 12 游戏求和逻辑）；仅纳入完整跑完（`is_complete = 1`）全部 12 个 core 游戏的模型，**总分 = 12 个 core 游戏 $\mathrm{Score}_g$ 的算术均值（范围 `0.00 – 100.00`）**，同时展示 `Levels Beaten`（满分 `36`）、`Core Mean OAE`、总原子步数、总反思调用数、总 Token 与耗时。
  - **Partial Core 榜**：未跑满 12 core 的模型单独列示，不混入主榜排名。
  - **Opt-In 扩展游戏（10 个，30 关）**：独立分区展示各游戏 `0–100` 分与 `Levels Beaten`（满分 `3/3`），不计入 12 core 主榜均值。

---

## 7. 数据库（`benchmark_v2.db`）、断点续跑与回放格式

### 7.1 `benchmark_v2.db` Schema 与字段语义

复用 `BenchmarkDB` 的 WAL/事务封装，在独立库 `data/benchmark_v2.db` 中增加 v2 专属列，并与现有枚举和实时显示层保持严格兼容：

- `runs` 表新增列与完成态约定：
  - `benchmark_version INTEGER NOT NULL DEFAULT 2`
  - `seed INTEGER NOT NULL DEFAULT 0`
  - `oae_score REAL NOT NULL DEFAULT 0`（单游戏 0–100 分，同步写入 `weighted_score`，`max_weighted_score = 100.0`）
  - `reflection_calls INTEGER NOT NULL DEFAULT 0`
  - `stop_reason TEXT`（v2 专属终局原因：`game_won` / `level_budget` / `call_budget` / `invalid_reply_limit` / `api_error` / `interrupted`）
  - `episode_state_json TEXT`（持久化最近通关后的断点状态：`next_level_index`, `rule_store`, `used_reflections`, `completed_levels`）
  - **完成态判定**：凡正常触发 `game_won`、`level_budget`、`call_budget`、`invalid_reply_limit` 任一终局的完整 3 关 Episode（不含 `--levels` 子集过滤），均写入 `is_complete = 1`、`total_count = 3`、`passed_count = 已通关数`（确保 L1/L2 失败得 0 分的游戏正常计入 12 core 主榜而非跌入 Partial 榜）；仅 `api_error` / `interrupted` 保持 `is_complete = 0`。
- `level_attempts` 表新增列与枚举兼容约定：
  - `level_index INTEGER NOT NULL DEFAULT 1`（`1 | 2 | 3`）
  - `ref_steps INTEGER NOT NULL DEFAULT 1`（该题 `S_opt`）
  - `oae_efficiency REAL NOT NULL DEFAULT 0`（单关原始效率 $\mathrm{score}_\ell \in [0, 1.15]$）
  - `reflection_calls INTEGER NOT NULL DEFAULT 0`
  - `reset_count INTEGER NOT NULL DEFAULT 0`
  - **`score` 与 `terminal` 兼容映射**：未到达的后续关卡不写 `level_attempts` 行；已执行关卡的 `terminal` 统一映射为现有 `TerminalReason` 枚举值（`solved` / `out_of_steps` / `out_of_calls` / `empty_response_limit` / `api_error` / `interrupted`），防止读取端枚举解析报错；`level_attempts.score` 存储**本关完成前后单游戏 $\mathrm{Score}_g$ 的边际增量 $\Delta \mathrm{Score}_g$**，保证 TUI/WebLive/汇总层对 `attempt.score` 求和始终精确等于非线性封顶后的 $\mathrm{Score}_g$。

### 7.2 关卡级断点续跑（`pgb run --ver 2 --resume <BATCH_ID>`）

- 续跑匹配键包含 `seed`：按 `(model, thinking, llm_type, game_id, seed)` 唯一定位 `batch_id` 下的各试验 Episode。
- 每完成一关（`SOLVED`），立即持久化 `level_attempts` 并更新 `runs.episode_state_json`（包含当前 `RuleStore` 快照与截至该关通关时的累计 `used_reflections`）。
- 若批量任务在某游戏 L2 中途因 `api_error` 或 `Ctrl+C` 中断：
  - 已终局的 Episode（`is_complete = 1`）直接跳过并复用结果。
  - 中断中的 Episode 从最近一次通关检查点 `episode_state_json` 恢复 `RuleStore` 与 `used_reflections`，直接从中断那一关（如 L2）的初始棋盘生成新 `attempt_id` 重新开局（中断关半途未完成尝试已消耗的反思次数与 Token 不计入正式结果，换取零引擎状态序列化的确定性恢复）。

### 7.3 日志与回放复用规范

- **统一 ID 与文件命名**：`run_id = f"v2_{uuid_hex}"`，`attempt_id = f"v2_{uuid_hex}"`（每次关卡尝试唯一，续跑重开中断关时分配新 `attempt_id`，永不覆盖旧日志）。
- **原始日志（`data/logs/<attempt_id>.jsonl`）**：直接复用 `RawTrajectoryWriter`，每条记录对应一次完整无历史反思调用（包含 `system_prompt`、`user_message`、模型原始回复含 reasoning、解析出的规则编辑与计划、执行的原子步明细、Token 用量）。
- **压缩 3D 回放（`data/replays/<attempt_id>.json`）**：直接复用 `write_replay_atomic` 输出标准 `.json`（与 `exporter.py` 及前端 `staticClient.ts` 完全一致）；在保持现有 `CompactReplay` 顶层字段与 `turns[].frames` 兼容（保证现有 22 套 3D 渲染场景零改动即可播放）的基础上，扩展：
  - `benchmark_version: 2`
  - `level_index`, `ref_steps`, `oae_efficiency`, `reflection_calls`, `reset_count`
  - `reflections: list[{call_idx, meta, added_rules, deleted_rules, rules_after, plan_actions, notices, steps_executed, duration_ms, input_tokens, output_tokens}]`（其中 `call_idx` 为**单关内 `1`-based 序号 `1..K`**，与 `turns[].turn_idx` 严格 `1:1` 对齐）

---

## 8. 静态 Web 榜单与回放面板（`data/site/v2/`）

- **导出管线（`src/puregamebench/storage/exporter.py`）**：
  - `export_static_site(..., benchmark_ver=2)` 写入 `index.json` 顶层 `benchmark_version: 2`：在 `runs[]` 中包含 `seed`, `oae_score`, `reflection_calls`, `stop_reason`；在 `official` 与 `official_groups[]` 中除 12 core `leaderboard` / `partial_leaderboard` 外同步输出 `opt_in_leaderboard` 与 `opt_in_game_ids`；在 `attempts_index[]` 顶层包含 `level_index`, `ref_steps`, `oae_efficiency`, `reflection_calls`, `reset_count`, `seed`。
  - v1 导出路径（`data/site/`）保持 `benchmark_version: 1` 且字段 100% 向后兼容。
- **前端改造（`web/src/`）**：
  - `LeaderboardPage.ts` & `rankingTable.ts`：检测到 `benchmark_version === 2` 时，切换列标题与口径为 **OAE Score (0–100)**（多 `seed` 显示 `±oae_std`）、**Levels Beaten (x/36)**、**Steps**、**Reflections**（隐藏 v1 的 Speed Bonus 展示），保留 12 core 主榜 + `opt_in_leaderboard` 10 opt-in 独立展开视图，且本地 `aggregateRunsFrontend` 同步采用多 `seed` 均值 + 12 core 算术均值口径。
  - `RunDetailPage.ts` & `ParallelReplayPage.ts`：单局详情页按 `level_index`（`1 → 2 → 3`）升序排列关卡并展示 `oae_efficiency`/`ref_steps`/`reflection_calls`/`reset_count`；3D 场景渲染器复用全部现有 22 套 `web/src/scenes/*.ts`，当回放含 `reflections[]` 时，右侧/下方新增 **Reflection & Rule Book 演化时间轴面板**，按 `call_idx === turn_idx`（`1`-based）随 3D 回放进度同步高亮当前反思轮次的 `<meta>` 分析、新增/删除规则与完整规则本快照。

---

## 9. 分阶段实施与验证计划

待你确认本设计文档后，将在 `../PureGameBenchmark-v2` 中按以下 6 个阶段推进，每个阶段结束前运行对应自动化检查：

| 阶段 | 核心交付物 | 验收标准 |
| :--- | :--- | :--- |
| **Phase 1：版本路径与基础协议** | `paths.py` 双版本路由、`v2/protocol.py` OAE 评分与常量、CLI `--ver` 参数骨架与 `--eco` 互斥拦截 | 单元测试覆盖 `--ver 1/2` 路径隔离、OAE 公式边界（0/1/1.15/加权封顶）与 v1 回归测试全绿 |
| **Phase 2：66 关基准与求解器** | `v2/baselines.py` + 生成冻结 `suites/official/v2_ref_steps.json` + `verify-suite --ver 2` | 全部 22 游戏 66 题均通过校验，v1 `suites/official/*.json` `git diff` 为空 |
| **Phase 3：WitnessBench Harness 内核** | `core/llm_client.py`（`tools=None` 纯文本支持）、`v2/knowledge.py`, `v2/parse.py`, `v2/history.py`, `v2/prompts.py`, `v2/runner.py` | 离线 Mock Policy 测试覆盖 3 关串行、规则本上限 15/+2/原样继承、16 步截断、300 步中止、150 反思中止、连续 5 次无效中止、`stop_reason == "max_tokens"` 截断恢复 |
| **Phase 4：22 游戏 V2 Adapter 全覆盖** | `v2/adapters.py`（全 22 游戏半隐式语法、公开参数补齐、去内部锁死、通用 `reset`、反馈脱敏） | 22 游戏契约测试（66 关回放 witness 可通关 + 触发原致死/次数上限不锁死 + 全生命周期防泄露断言全绿） |
| **Phase 5：DB、断点续跑与 CLI 闭环** | `storage/db.py`（`benchmark_v2.db`、`query_v2_leaderboard`）、关卡级 `--resume`、`--seeds N`、`leaderboard show`、`leaderboard build` | 端到端 Mock 跑通 `run` → 中断 → `--resume` → `leaderboard show` → `leaderboard build`；v1 全套 pytest 与 `cli/` 测试无回归 |
| **Phase 6：Web 前端与文档收尾** | `web/src/` v2 OAE 榜单 + 反思/规则本演化面板、`npm run build`、`README.md` / `README.zh.md` / `docs/architecture.md` 更新 | `pytest` + `npm test` + `npm run build` 全绿；确认 `data/site/v2/` 可正常打开与回放 |
