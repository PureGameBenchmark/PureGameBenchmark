# PureGameBenchmark

[English](README.md)

基于 **22 款纯 Python 零外部编译依赖游戏引擎**的双版本大语言模型推理评测基准。根目录薄分发器（`run.py` 与 `run_cli.py`）以独立子进程隔离运行两侧代码，默认进入 **v2**，传 `--ver 1` 路由至冻结 **v1**（详见 [ADR 0004](docs/adr/0004-v1-v2-full-directory-and-data-isolation.md) 与 [GLOSSARY-MAP.md](GLOSSARY-MAP.md)）。

- **v2 — WitnessBench（`v2/`，默认）**：基于 **66 道三阶梯关卡**（`official v2.0`：22 款游戏 × 3 关有序难度阶梯 `L1(easy) → L2(medium) → L3(hard)`；12 核心 = 36 关、10 opt-in = 30 关，旁路基准 `v2/suites/official/v2_ref_steps.json`），采用无历史单轮反思循环（`RuleStore` 上限 15 条、每次最多新增 2 条；`300` 原子步/关、`60` 反思/局、`16` 步/计划、`1800s`（30 分钟）单关墙钟硬上限、`<=65,536` 单轮输出 tokens、连续 `5` 次无效回复中止）与 **OAE `0–100` 评分**（`v2-oae-1.0`，支持 `--seeds N`，无 `--eco`）。
- **v1 — 经典多轮模式（`v1/`，`--ver 1`）**：冻结的显式规则 + Tool Use 范式，基于 `official v1.3`（22 款 × 15 题 = 330 题；`rules_version = "2.0"` 缺省/`all` 评测 12 核心 = 180 题，满分 **450** = 基础分 360 + 速度分 90；10 opt-in 合计满分 **825.0**）。

双版本存储隔离布局：

| 产物 | `v1/`（`--ver 1`） | `v2/`（根目录默认） |
| :--- | :--- | :--- |
| SQLite 数据库 | `data/v1/benchmark_v1.db` | `data/v2/benchmark_v2.db` |
| 原始审计日志与 3D 回放 | `data/v1/logs/`、`data/v1/replays/` | `data/v2/logs/`、`data/v2/replays/` |
| 单版静态站点 | `data/v1/site/` | `data/v2/site/` |
| 合并 GitHub Pages 产物 | `data/pages/`（根目录轻量 `index.html` 原位托管 `v1/`、`.nojekyll`、`v1/`、`v2/`） | 同一合并目录 |

> `--` 之前的遗留参数（`--module`、`--module_mode`、`--module_help`）在未传 `--ver` 时自动将 `run.py` 路由至 `v1`，与 `--ver 2` 同传会以退出码 `2` 报错。内层入口（`v1/run.py`、`v2/run.py`）不接受 `--ver`。

---

## 核心特性

- **22 款纯 Python 游戏引擎**：涵盖原有 3 款（结构力学/魔方/推箱子）、经典 5 款（空当接龙/华容道/扫雷/数独/零浮点 `Q(sqrt(2))` 七巧板）、8 款 SGT 逻辑谜题、Phase 5 新增 3 款可选谜题（数和/阴阳/3D 离散体素轨道）及 Phase 6 新增 3 款可选谜题（Atomix/8×8 华容道式滑块逃脱/Baba Is You 词块规则操控）。除 `bridge_lab` 使用 `numpy` 加速有限元求解（含纯标准库回退）外，全部仅依赖 Python 标准库。
- **双题库与版本严格隔离**：
  - `v1/suites/official/`（`v1.3`）：22 × 15 = **330 题**（`easy/medium/hard` 各 5 题），SHA-256 清单与 `witness` 锁定。
  - `v2/suites/official/`（`v2.0`）：22 × 3 = **66 道难度阶梯关卡**（`L1: easy → L2: medium → L3: hard`）及 `v2_ref_steps.json`。
  - 缺省/`--games all` 仅跑 **12 款核心游戏**；10 款 opt-in 游戏（`atomix`、`baba_is_you`、`bridges`、`dominosa`、`flip`、`kakuro`、`marble_run`、`rush_hour`、`sudoku`、`yinyang`）需通过 `--games` 显式指定。
- **LLM 侧提示词匿名化（`game1`–`game22`）**：所有发往模型的提示词、反馈与 Schema 均以固定 `GAME_PROMPT_CODES`（`game1`–`game22`）替换真实游戏名与经典别名。
- **上下文与评测可靠性**：`v1` 保留 512K 回合原子滞回截断、多轮 Tool Use、默认 `thinking = max`（不回传历史思维链）、断流重试剔除耗时及 `--eco`。`v2` 采用无历史 2-message 反思调用、显式 `RuleStore` 跨关继承与逐关检查点续跑。
- **纯静态 3 路并行 3D 回放站点**：`leaderboard build` 导出脱敏静态站点（剥离 `logs/`、`cli_session_id`、`cli_error_message` 与宿主机绝对路径；`web/dist` 缺失即报错）。`benchmark_v2.db` 不存在或为空时，导出含 22 游戏 metadata 的合法空 `index.json`，零 `.db`/WAL 落盘。

---

## 22 款内置游戏一览（12 核心 + 10 Opt-In）

| Phase | Game ID | Prompt 代号 | 名称 | 核心考察能力 | 隐藏状态 | 验证机制 |
| :---: | :--- | :---: | :--- | :--- | :---: | :--- |
| 1 | `bridge_lab` | `game1` | Bridge Lab | 连续参数结构力学设计与修复 | 否 | 纯 Python 有限元分析器 `analyze_bridge()` |
| 1 | `cube` | `game2` | Rubik's Cube | 2×2 / 3×3 空间群论转动还原 | 否 | 2×2 精确 BFS / 3×3 逆序验证 |
| 1 | `sokoban` | `game3` | Sokoban | 空间状态规划与死锁规避 | 否 | 逆向拉箱 + A* 最少推数 + 死锁检测 |
| 2 | `freecell` | `game4` | FreeCell | 确定性长程调度与超移动 | 否 | 启发式状态搜索校验可解性 |
| 2 | `klotski` | `game5` | Klotski | 5×4 滑块最短路搜索 | 否 | 形状规范化逆向 BFS 最优步数 |
| 2 | `minesweeper` | `game6` | Minesweeper | 概率集合推导与无猜扫雷 | **是** | 子集消元 + 耦合分量纯逻辑校验 |
| 2 | `sudoku`（opt-in） | `game7` | Sudoku | 约束传播与人类逻辑分级 | 否 | DLX 精确覆盖唯一解 + 技巧分级 |
| 2 | `tangram` | `game8` | Tangram | 精确 `Q(sqrt(2))` 离散二维几何拼接 | 否 | 零浮点有理数交叠与并集面积校验 |
| 3 | `blackbox` | `game9` | Black Box | 主动激光实验设计与因果反演 | **是** | 全端口激光指纹与观测等价性校验 |
| 3 | `bridges`（opt-in） | `game10` | Bridges | 全局连通图约束推导 | 否 | 位掩码交叉 + 约束传播唯一解 |
| 3 | `dominosa`（opt-in） | `game11` | Dominosa | 离散局部邻接与精确覆盖 | 否 | DLX 精确覆盖唯一解校验 |
| 3 | `guess` | `game12` | Guess | Mastermind 信息增益与假设消元 | **是** | 精确计数评分 + 加盐指纹防泄漏 |
| 3 | `loopy` | `game13` | Loopy | Slitherlink 单闭环拓扑推理 | 否 | 对角偶界 + 早闭环剪枝唯一解 |
| 4 | `flip`（opt-in） | `game14` | Flip | Lights Out `GF(2)` 线性代数求解 | 否 | `GF(2)` RREF + 零空间最小按压解 |
| 4 | `pattern` | `game15` | Pattern | Nonogram 行列断层扫描推导 | 否 | DP 行传播 + MRV 回溯唯一解 |
| 4 | `pegs` | `game16` | Pegs | 孔明棋组合搜索 | 否 | 位掩码逆向跳跃 DFS 可解性校验 |
| 5 | `kakuro`（opt-in） | `game17` | Kakuro | 数和交叉求和约束传播与回溯 | 否 | 和组合位掩码传播 + MRV 唯一解 |
| 5 | `yinyang`（opt-in） | `game18` | Yin-Yang | 阴阳双色连通与禁 2×2 推导 | 否 | 2×2/连通性传播 + 唯一解校验 |
| 5 | `marble_run`（opt-in） | `game19` | Marble Run | 3D 离散体素轨道装配与动量规划 | 否 | 确定性 `(z, momentum)` 仿真校验 |
| 6 | `atomix`（opt-in） | `game20` | Atomix | 固定接口组件滑行拼装 | 否 | 规范化精确前向 BFS 最短滑行校验 |
| 6 | `rush_hour`（opt-in） | `game21` | Rush Hour | 固定 8×8 轴锁整段滑行逃脱 | 否 | 全 8×8 闭连通分量 + 精确整段 BFS |
| 6 | `baba_is_you`（opt-in） | `game22` | Baba Is You | 可推动词块组合规则操控 | 否 | 精确规范化 BFS + 受限 BFS 非平凡性 |

---

## 快速开始

### 1. 环境准备与前端构建

- **Python**：`>= 3.11`。由于 `v1/` 与 `v2/` 同名使用 `puregamebench` 包名，**请勿**在同一 Python 环境同时 editable 安装两棵树；推荐直接从仓库根目录运行 `python run.py` / `python run_cli.py`，由分发器自动隔离 `PYTHONPATH`。
- **Node.js**：18+（构建与测试 `v1/web`、`v2/web` 所需，`node_modules` 可分别安装或使用有效符号链接）。

```bash
cp config.yaml.example config.yaml

# 构建两侧前端静态资源（leaderboard build / build_pages.py 前置条件）
(cd v1/web && npm install && npm run build)
(cd v2/web && npm install && npm run build)
```

在 `config.yaml` 中填写端点与 API Key（支持 `${ENV_VAR}`；已加入 `.gitignore`）。`anthropic_message`、`openai_completion`、`openai_response` 均支持 `llm_prov`（`--models model@prov`）、括号简称 `real-model(alias)` 与 `llm_price`（每百万 token 美元单价 `<输入>/<输出>`）。

### 2. 运行评测与查看榜单

```bash
# 列出 22 款游戏（默认 v2；--ver 1 切到 v1）
python run.py list-games
python run.py --ver 1 list-games

# 校验题库（v2：66 关 + v2_ref_steps.json；v1：330 题）
python run.py verify-suite --suite official
python run.py --ver 1 verify-suite --suite official

# 默认 v2 评测（12 核心 × 3 关 hard = 36 关，OAE 0-100）
python run.py run --models deepseek-flash --seeds 1

# 显式运行冻结 v1 评测（12 核心 × 15 题 = 180 题，Tool Use + 速度加分）
python run.py --ver 1 run --models deepseek-flash

# 显式运行 opt-in 可选游戏
python run.py run --games kakuro,yinyang,marble_run,atomix,rush_hour,baba_is_you --models deepseek-flash

# 查看终端榜单
python run.py leaderboard show
python run.py --ver 1 leaderboard show --suite official

# 导出静态站点（data/v2/site/ 与 data/v1/site/）并本地预览
python run.py leaderboard build
python run.py --ver 1 leaderboard build
python run.py leaderboard serve --port 8080
```

---

## 根目录 CLI 速查（`python run.py [--ver {1,2}] ...`）

静态站点导出命令为 **`leaderboard build`**。`--ver` 仅由根目录 `run.py` / `run_cli.py` 接受，内层 `v1/run.py`、`v2/run.py` 不接受 `--ver`。

| 命令 | 用途与差异（默认 `v2` vs `--ver 1`） |
| :--- | :--- |
| `list-games [--json]` | 列出全部 22 款游戏（`v2` 展示 core/opt-in 分池与 `300/60/16/1800s/65536` 预算；`v1` 展示 E/M/H 预算） |
| `run` | 启动评测（`v2`：`--seeds N`、`--tier {easy,medium,hard}`、拒绝 `--game-opt`、无 `--eco`；`v1`：支持 `--eco`、`--tier {all,easy,medium,hard}` 与 Tool Use 计分） |
| `generate` | 生成题库（`v2`：3 关 E/M/H 阶梯套件，无 `--per-tier`；`v1`：支持 `--per-tier K`；加 `--freeze-official --force` 重建 `official`） |
| `verify-suite` | 校验 `--suite {official,custom}` 哈希、witness 与排序（`v2` 同时校验 `v2_ref_steps.json`） |
| `leaderboard show` | 查看榜单（`v2`：`--suite {official,custom}`；`v1`：`--suite {official,custom,legacy}`） |
| `leaderboard build` | 导出静态站点（支持 `--data-dir`、`--out`、`--web-dist`；默认 `data/v2/site` 或 `data/v1/site`） |
| `leaderboard serve` | 本地 HTTP 预览（`--dir`、`--host`、`--port`、`--data-dir`） |
| `leaderboard rename OLD NEW` | 更新历史记录模型名并保留原单价（静态站需重跑 `leaderboard build`） |
| `leaderboard backup OUTPUT.sql.gz` | 将 `benchmark_v2.db` 或 `benchmark_v1.db` 导出为 gzip 压缩 SQL |
| `db import-legacy` | **仅 v1**（`python run.py --ver 1 db import-legacy`）：幂等导入旧版 `results/*.json` 至 `data/v1/benchmark_v1.db`（`has_replay=0`） |

备份与恢复示例（以 v1 为例）：

```bash
python run.py --ver 1 leaderboard backup ./b1.sql.gz
gzip -dc ./b1.sql.gz | sqlite3 -bail ./restored.db
```

---

## 官方 CLI 评测模式（`python run_cli.py`）

`PureGameBenchmarkCli` 将全部 22 款内置游戏封装为单关隔离的纯 Python stdio MCP Server，交由官方 **Claude Code**（`claude`）与 **Codex**（`codex`）CLI 原生驱动（严格单实例串行，零新增 Python 依赖）。

```bash
# 冻结 v1 官方 CLI 模式（--ver 1）
python run_cli.py --ver 1 doctor
python run_cli.py --ver 1 run --targets claude:claude-opus-5-5 --thinking high --games sokoban --display tui
python run_cli.py --ver 1 run --targets codex:gpt-6.2-sol@max --games guess --levels guess-easy-01 --display none
python run_cli.py --ver 1 run --resume <BATCH_ID>
```

- **v1 行为**：写入 `data/v1/benchmark_v1.db` 并以 `Agent` 维度（`PGB` / `Claude` / `Codex`）同榜展示，执行工具白名单与 Fail-Closed Codex `exec` 审计，限额等待不计入速度分，支持显式 `--games` 配 `--eco`。
- **v2 行为**：`python run_cli.py` 默认转发至 `v2/cli/run_cli.py`（基于 `V2GameAdapter` 的匿名 stdio MCP，空描述、`plan_cap=None`、`1800s`（30 分钟）单关墙钟硬上限超时杀进程组并按 `level_timeout` / `out_of_time` 结算、流式违规杀进程组，并通过 `BenchmarkDB.as_v2_sink()` 写入 `data/v2/benchmark_v2.db`）。

---

## 测试命令（三进程独立 Python + 前端）

由于 `v1/` 与 `v2/` 同名使用 `puregamebench` 包，必须分三个独立进程运行 `pytest`。两侧前端均使用 Node 内置测试运行器（`node --import tsx --test "src/**/*.test.ts"`）。

```bash
# 1. 根目录跨树测试
python -m pytest tests

# 2. v1 Python 与 CLI 测试
(cd v1 && python -m pytest tests cli/tests)

# 3. v2 Python 与 CLI 测试
(cd v2 && python -m pytest tests cli/tests)

# 两侧前端类型检查、单元测试与构建
(cd v1/web && npx tsc --noEmit && npm test && npm run build)
(cd v2/web && npx tsc --noEmit && npm test && npm run build)
```

---

## v1 历史数据清洗与迁移（`scripts/prune_and_migrate_v1_data.py`）

构建双版本 Pages 前，需将旧版 `data/benchmark.db` 迁移至 `data/v1/benchmark_v1.db`。脚本默认执行**只读 dry-run**（`sqlite3` `mode=ro`，绝不触发源库 WAL 或 DDL 写入）：

```bash
# 1. 预览保留/裁剪统计与缺失文件检查（只读）
python scripts/prune_and_migrate_v1_data.py

# 2. 原子写入 data/v1/（目标库已存在时拒绝覆盖）
python scripts/prune_and_migrate_v1_data.py --apply
```

可选参数：`--source-data-dir`（默认 `data`）、`--target-data-dir`（默认 `data/v1`）。保留与去重规则：仅保留 `status IN ('complete', 'eco_assumed') AND is_complete = 1 AND suite_type = 'official'`，按 `(model, thinking, agent_label, game_id)` 取最新一条；拒绝 WitnessBench（`v2-oae-1.0` / `benchmark_version == 2`）记录；保留历史重试 `level_attempts` 供导出器去重，并复制全部引用到的 `logs/` 与 `replays/`。

---

## 双版本静态站点与手动 `gh-pages` 发布

`scripts/build_pages.py` 校验 `v1/web/node_modules`、`v2/web/node_modules` 与 `benchmark_v1.db`（`benchmark_v2.db` 缺失属正常状态，会导出合法空 22 游戏索引且零 `.db`/WAL 落盘），构建两侧前端，以独立子进程和显式 `--data-dir` 导出 `data/v1/site/` 与 `data/v2/site/`，拦截敏感 CLI 字段与宿主机路径，并通过同级临时目录原子交换更新 `data/pages/`（根目录轻量 `index.html` 在 `/` 原位加载 `./v1/assets/` 与 `./v1/data/`，保持 `v1/` 与 `v2/` 目录不变）。

```bash
# 构建、校验并组装 data/pages/（可选参数：--v1-data-dir、--v2-data-dir、--out-dir）
python scripts/build_pages.py

# 构建并在 127.0.0.1 本地预览
python scripts/build_pages.py --serve --port 8080
```

`scripts/build_pages.py` 不执行任何 Git 写操作或远端访问。请按以下临时 `git worktree` 命令手动发布（禁用强推）：

```bash
# 首次初始化 gh-pages（若远端已有 gh-pages 则跳过此行）：
git worktree add --detach /tmp/pgb-gh-pages && git -C /tmp/pgb-gh-pages switch --orphan gh-pages
# 后续发布改为拉取并快进远端分支：
# git fetch origin gh-pages && git worktree add /tmp/pgb-gh-pages gh-pages && git -C /tmp/pgb-gh-pages merge --ff-only origin/gh-pages
find /tmp/pgb-gh-pages -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} + && cp -a data/pages/. /tmp/pgb-gh-pages/
git -C /tmp/pgb-gh-pages status && git -C /tmp/pgb-gh-pages add -A && git -C /tmp/pgb-gh-pages commit -m "chore: update gh-pages" && git -C /tmp/pgb-gh-pages push origin gh-pages && git worktree remove /tmp/pgb-gh-pages
```

---

## 计分规则概览

- **v2（`v2-oae-1.0`，`OAE Score` 0–100）**：每款游戏串行 3 道 `hard` 关（权重 `L1=1`、`L2=2`、`L3=3`，`weight_sum=6`）；未解记 `0`，已解得 `min((ref_steps / max(1, agent_steps)) ** 2, 1.15)` 加权归一化至 `0–100`。主榜为 12 款核心游戏均值（`--seeds N` 输出均值 ± 样本标准差）。
- **v1（`rules_version = "2.0"`，80% 正确率 + 20% 速度）**：单关统一限时 `600s`；未解记 `0`，已解得 `w + 0.25 × w × f(t)`（`easy=1`、`medium=2`、`hard=3`，阶梯系数 `≤30s: 1.0`、`≤60s: 0.8`、`≤120s: 0.6`、`≤240s: 0.4`、`≤420s: 0.2`、`420–600s: 0.0`）。单游戏满分 `37.5`，12 核心满分 **`450`**，全部 22 款满分 **`825.0`**。同分依次比较：加权总分高、总 Token 少、总耗时短、总步数少。

---

## 进阶文档

- [GLOSSARY-MAP.md](GLOSSARY-MAP.md)：双限界上下文映射，链接 [v1/GLOSSARY.md](v1/GLOSSARY.md) 与 [v2/GLOSSARY.md](v2/GLOSSARY.md)。
- [ADR 0004：双树目录、数据与 Pages 隔离](docs/adr/0004-v1-v2-full-directory-and-data-isolation.md)（另见 [ADR 0003：Rush Hour 8×8](docs/adr/0003-rush-hour-8x8-high-baseline.md)）。
- [系统架构与开发者指南（`docs/architecture.md`）](docs/architecture.md)。
- [22 款游戏规则与 Tool Schema 速查（`docs/game-specs.md`）](docs/game-specs.md)。

---

## 致谢与许可

- Phase 3–4 逻辑谜题规则致谢 **Simon Tatham's Portable Puzzle Collection**（MIT）；Phase 5 opt-in 规则参考并致谢 `sen-ltd/kakuro`（MIT）、`SKR-35/Kakuro-Generator`（Apache-2.0）、`robx/pzprjs`（MIT）与 `Nurgak/Endless-Marble-Run`（MIT）。全部引擎、求解器、生成器与 3D 场景均为独立 clean-room 实现，未复制上游源码。
- 本项目基于 [MIT License](LICENSE) 开源。
