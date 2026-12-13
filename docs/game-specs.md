# PureGameBenchmark 19 款游戏规格速查（`rules_version = "1.0"`）

本文档汇总 `official v1.2` 基准中全部 **19 款游戏**（每款 `easy/medium/hard` 各 5 题，共 285 题）的规则摘要、坐标规范、Tool Schema、终局条件、唯一性/验证方式与默认资源预算（`LevelLimits`）。其中 `bridges`、`dominosa`、`flip`、`kakuro`、`marble_run`、`sudoku`、`yinyang` 共 7 款标记为 **opt-in**，不纳入缺省 / `--games all` 测试与 `v2.0` 官方总榜（12 款核心游戏 = 180 题，满分 `450`），仅在 `--games` 显式指定时运行。所有游戏均配置 `max_empty_retries = 3` 且 `fixed_initial_context() == True`。

---

## 1. 全量规格与默认预算总览

默认 `LevelLimits` 格式为 `(max_duration_sec, max_tool_calls, max_steps, max_batch_size, max_chances)`：

| Phase | Game ID | 名称 | 隐藏状态 | `easy` 默认预算 | `medium` 默认预算 | `hard` 默认预算 |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| 1 | `bridge_lab` | Bridge Lab | 否 | `600s, 2, 2, 1, 1` | `600s, 2, 2, 1, 1` | `600s, 2, 2, 1, 1` |
| 1 | `cube` | Rubik's Cube | 否 | `600s, 40, 100, 20, 1` | `600s, 60, 200, 20, 1` | `600s, 60, 200, 20, 1` |
| 1 | `sokoban` | Sokoban | 否 | `600s, 90, 160, 20, 3` | `600s, 90, 160, 20, 3` | `600s, 90, 200, 20, 3` |
| 2 | `freecell` | FreeCell | 否 | `600s, 80, 150, 20, 1` | `600s, 120, 250, 20, 1` | `600s, 180, 400, 20, 1` |
| 2 | `klotski` | Klotski | 否 | `600s, 60, 100, 20, 1` | `600s, 100, 180, 20, 1` | `600s, 160, 320, 20, 1` |
| 2 | `minesweeper` | Minesweeper | 是 | `600s, 60, 120, 64, 1` | `600s, 90, 260, 64, 1` | `600s, 120, 450, 64, 1` |
| 2 | `sudoku`（opt-in） | Sudoku | 否 | `600s, 60, 200, 81, 1` | `600s, 60, 200, 81, 1` | `600s, 60, 200, 81, 1` |
| 2 | `tangram` | Tangram | 否 | `600s, 60, 120, 7, 1` | `600s, 60, 120, 7, 1` | `600s, 60, 120, 7, 1` |
| 3 | `blackbox` | Black Box | 是 | `600s, 40, 60, 20, 1` | `600s, 56, 80, 20, 1` | `600s, 56, 80, 20, 1` |
| 3 | `bridges`（opt-in） | Bridges | 否 | `600s, 50, 100, 40, 1` | `600s, 80, 180, 40, 1` | `600s, 120, 300, 40, 1` |
| 3 | `dominosa`（opt-in） | Dominosa | 否 | `600s, 40, 60, 30, 1` | `600s, 60, 100, 30, 1` | `600s, 100, 180, 30, 1` |
| 3 | `guess` | Guess | 是 | `600s, 20, 10, 1, 1` | `600s, 20, 10, 1, 1` | `600s, 20, 10, 1, 1` |
| 3 | `loopy` | Loopy | 否 | `600s, 60, 160, 60, 1` | `600s, 100, 280, 60, 1` | `600s, 150, 450, 60, 1` |
| 4 | `flip`（opt-in） | Flip | 否 | `600s, 30, 40, 40, 1` | `600s, 50, 80, 40, 1` | `600s, 90, 160, 40, 1` |
| 4 | `pattern` | Pattern | 否 | `600s, 40, 100, 80, 1` | `600s, 80, 200, 80, 1` | `600s, 140, 400, 80, 1` |
| 4 | `pegs` | Pegs | 否 | `600s, 20, 15, 35, 1` | `600s, 35, 25, 35, 1` | `600s, 50, 40, 35, 1` |
| 5 | `kakuro`（opt-in） | Kakuro | 否 | `600s, 40, 100, 40, 1` | `600s, 80, 200, 60, 1` | `600s, 140, 320, 80, 1` |
| 5 | `yinyang`（opt-in） | Yin-Yang | 否 | `600s, 40, 100, 40, 1` | `600s, 80, 200, 60, 1` | `600s, 140, 320, 80, 1` |
| 5 | `marble_run`（opt-in） | Marble Run | 否 | `600s, 30, 120, 24, 1` | `600s, 50, 220, 36, 1` | `600s, 80, 340, 48, 1` |

> **通用终局类型**：除下表列出的游戏专属终局外，所有游戏在超出资源预算或发生中断时均由公共运行器裁决为 `out_of_calls`、`out_of_steps`、`out_of_time`、`context_overflow`、`empty_response_limit`、`api_error` 或 `interrupted`。

---

## 2. Phase 1：原有 3 款引擎重构

### `bridge_lab` — Bridge Lab（结构力学设计）
- **难度分档**：`easy`（`static` / `damage` 静态与受损桥面，跨度 10–12m）、`medium`（`static` / `mechanism` 机构开合与跨度 14–18m）、`hard`（`load-cases` / `assembly` 多荷载工况与装配约束）。
- **坐标与输入规范**：笛卡尔物理坐标 `(x_m, y_m)`（单位米）；节点 ID 为字符串，杆件连接 `(a, b)`，截面 `profile` 取枚举 `"L"`（轻型）或 `"H"`（重型）。
- **Tool Schema**：
  - `submit(design, explanation)`：`design` 含 `nodes: [{id, x_m, y_m}]` 与 `members: [{id, a, b, profile}]`；`explanation: string`。最多提交 2 次（第 1 次失败返回首个失效诊断，第 2 次决定最终成败）。
- **胜利与终局**：通过所有荷载/运动学/净空检查且不超预算即 `solved`；第 2 次提交仍失败触发 `failed_final_attempt`。
- **验证方式**：1:1 纯 Python 有限元结构分析器 `analyze_bridge()` 验证参考解 `witness`（允许存在多组可行结构解）。

### `cube` — Rubik's Cube（空间群论还原）
- **难度分档**：`easy`（2×2×2，打乱深度 3–6 步）、`medium`（3×3×3，打乱深度 4–7 步）、`hard`（3×3×3，打乱深度 8–14 步）。
- **坐标与输入规范**：六面展开表示（`U, R, F, D, L, B`），空格分隔标准魔方转动记号（含 `'` 逆时针与 `2` 半周，如 `"R U R' U'"`）。支持 CLI 过滤参数 `--game-opt mode=2|3` 或 `size=2|3`。
- **Tool Schema**：
  - `apply_moves(moves)`：`moves: string`（每次最多 20 步）。
- **胜利与终局**：六面全部单色复原即 `solved`；未完成则受步数/调用预算限制（`out_of_steps` / `out_of_calls`）。
- **验证方式**：2×2 使用精确 BFS 求解最优距离校验，3×3 验证反向打乱 `witness` 可完整复原。

### `sokoban` — Sokoban（推箱子长程规划）
- **难度分档**：`easy`（7×7–8×8，2–3 箱，8–13 推）、`medium`（8×9–9×10，3–4 箱，20–34 推）、`hard`（9×10–10×11，4 箱，36–45 推）。
- **坐标与输入规范**：0-indexed `(r, c)`，方向序列由 `U`(-row)、`D`(+row)、`L`(-col)、`R`(+col) 组成（如 `"RRUL"`）。
- **Tool Schema**：
  - `move(moves)`：`moves: string`（1..20 步，遇墙阻塞、触发死锁或完成时提前停止）。
  - `restart()`：无参数，放弃当前 `chance` 并重置棋盘。
- **胜利与终局**：所有箱子推至目标点即 `solved`；内置声音级（sound）死锁检测，触发死锁或调用 `restart` 会自动消耗 1 次 chance 并重置棋盘，3 次机会耗尽触发 `out_of_chances`。
- **验证方式**：逆向拉箱生成 + A* 最小推数求解校验（保留并重分档部分验证通过的原版题目并记录 `legacy_id`）。

---

## 3. Phase 2：经典 5 款规则游戏

### `freecell` — FreeCell（确定性长程调度）
- **难度分档**：`easy`（最大点数 6，共 24 张牌）、`medium`（最大点数 9，共 36 张牌）、`hard`（完整 52 张牌，A..K）。
- **坐标与输入规范**：8 个牌列 `C0..C7`、4 个中转空位 `F0..F3`、4 个回收基座 `H0..H3`；支持超移动（supermove）公式按空位数批量移动有序序列。
- **Tool Schema**：
  - `move(moves)`：`moves: [{src, dst, count?}]`（1..20 步，仅在 `C* -> C*` 时可指定 `count >= 1`）。
  - `auto_move_foundations()`：无参数，贪心将所有安全暴露牌移入 `H0..H3`（每移一张计 1 步）。
- **胜利与终局**：全部牌按花色升序归位至 `H0..H3` 即 `solved`。
- **验证方式**：确定性随机发牌 + 启发式搜索求解器验证存在可解 `witness`。

### `klotski` — Klotski（华容道滑块搜索）
- **难度分档**：5×4 棋盘，`easy`（最优 12–25 步）、`medium`（最优 34–55 步）、`hard`（最优 66–108 步）。
- **坐标与输入规范**：5 行 4 列（`r` 0..4，`c` 0..3），2×2 主块固定名为 `'C'`，底部中心出口为 `(3, 1)`（占据行 3..4、列 1..2）；方向 `U/D/L/R`。
- **Tool Schema**：
  - `move(moves)`：`moves: [{piece, dir, steps?}]`（1..20 条指令，`steps >= 1` 按单格步数累计；遇阻或获胜即停）。
- **胜利与终局**：块 `'C'` 左上角到达 `(3, 1)` 即 `solved`。
- **验证方式**：形状规范化（shape-canonical）多源逆向 BFS，按精确最短步数严格分档并生成最优 `witness`。

### `minesweeper` — Minesweeper（无猜扫雷，隐藏状态）
- **难度分档**：`easy`（8×8，10 雷）、`medium`（12×12，24 雷）、`hard`（16×16，45 雷）。
- **坐标与输入规范**：0-indexed `[r, c]` 数组，`[0, 0]` 为左上角；开局已安全展开初始连通区域，严格保证纯逻辑可解无需猜测。
- **Tool Schema**：
  - `reveal(cells)`：`cells: [[r, c], ...]`（1..64 个未翻开且未插旗坐标）。
  - `flag(cells)`：`cells: [[r, c], ...]`（1..64 个未翻开坐标）。
  - `unflag(cells)`：`cells: [[r, c], ...]`（1..64 个已插旗坐标）。
- **胜利与终局**：翻开所有非雷格即 `solved`；踩雷立即终止为 `failed_final_attempt`。
- **验证方式**：多轮子集消元 + 耦合分量约束求解器验证初始开局可纯逻辑通关；`snapshot(reveal_secret=False)` 严密隐藏地雷坐标。

### `sudoku` — Sudoku（数独约束传播）
- **难度分档**：9×9 标准数独，`easy`（`grade=1`，仅需基础唯一法，36–44 提示数）、`medium`（`grade=2`，需候选数区块/数对消元，25–30 提示数）、`hard`（`grade=3`，需回溯分叉，24–26 提示数）。
- **坐标与输入规范**：0-indexed `(r, c)`（0..8），填入数字 `v`（1..9）；初始已知数字不可覆盖或清除。
- **Tool Schema**：
  - `set_cells(moves)`：`moves: [{r, c, v}]`（1..81 个）。
  - `clear_cells(cells)`：`cells: [[r, c], ...]`（1..81 个非提示格）。
- **胜利与终局**：9 行、9 列及 9 个 3×3 宫格均不重复包含 1..9 即 `solved`。
- **验证方式**：DLX 精确覆盖求解器严格验证唯一解（`unique=True`），人类逻辑分级器测定 `grade`。

### `tangram` — Tangram（零浮点精确 `Q(sqrt(2))` 七巧板）
- **难度分档**：`easy`（4–5 块子集拼图）、`medium`（7 块凹多边形轮廓）、`hard`（7 块紧凑/经典凸轮廓如正方形、六边形、梯形等）。
- **坐标与输入规范**：精确 `Q(sqrt(2))` 代数数字符串或整数（如 `"2+s2"`、`"1.5"`、`"-s2"`，`0`）；逆时针旋转角度枚举 `[0, 45, 90, 135, 180, 225, 270, 315]`；仅平行四边形 `'PL'` 允许设置 `flipped=true`。7 块固定 ID：`LT1`, `LT2`, `MT`, `ST1`, `ST2`, `SQ`, `PL`。
- **Tool Schema**：
  - `place(pieces)`：`pieces: [{id, x, y, angle, flipped?}]`（1..7 个，草稿阶段允许临时重叠或越界）。
  - `remove(ids)`：`ids: [piece_id, ...]`（1..7 个）。
  - `submit()`：无参数，提交当前草稿进行零浮点精确多边形并集校验，最多允许 3 次提交。
- **胜利与终局**：提交后所有必需块无重叠、无溢出且面积严格覆满目标轮廓即 `solved`；第 3 次失败提交触发 `failed_final_attempt`。
- **验证方式**：纯整数有理数 `Q(sqrt(2))` 精确几何交叠与多边形并集检验（`exact_sqrt2.py`）。

---

## 4. Phase 3：SGT 精选推理游戏 P0（5 款）

### `blackbox` — Black Box（主动激光实验，隐藏状态）
- **难度分档**：`easy`（5×5，3 原子，最多 20 束射线）、`medium`（7×7，4–5 原子，最多 28 束射线）、`hard`（8×8，5–6 原子，最多 24 束射线）。
- **坐标与输入规范**：内部格 `[r, c]` 0-indexed；边界发射口为 `T0..T{c-1}`（上）、`B0..B{c-1}`（下）、`L0..L{r-1}`（左）、`R0..R{r-1}`（右）。
- **Tool Schema**：
  - `fire(ports)`：`ports: [port_id, ...]`（1..20 个边界端口，返回 `HIT` / `REFLECT` / `EXIT:<port>`）。
  - `toggle_guess(r, c)`：可选草稿标记工具，切换内部格 `'?'` 标记。
  - `submit(atoms)`：`atoms: [[r, c], ...]`（单次最终提交，须与目标原子数完全一致）。
- **胜利与终局**：若提交坐标集合在全部边界端口上的激光观测指纹与真值完全等价（观测不可区分亦判对）即 `solved`；提交错误直接终止为 `failed_final_attempt`。
- **验证方式**：确定性激光物理状态机验证观测指纹一致；`snapshot(reveal_secret=False)` 不含 `atoms` 与 `ray_paths`。

### `bridges` — Bridges / Hashiwokakero（数桥连通规划）
- **难度分档**：`easy`（7×7，8–11 岛）、`medium`（9×9，14–20 岛）、`hard`（11×11，22–30 岛）。
- **坐标与输入规范**：0-indexed `(r, c)`，在水平或垂直对齐且中间无其他岛屿的两岛 `(r1, c1)` 与 `(r2, c2)` 之间设置桥数 `count`（`0` 移除、`1` 单桥、`2` 双桥）。
- **Tool Schema**：
  - `set_bridge(bridges)`：`bridges: [{r1, c1, r2, c2, count}]`（1..40 条；批量前置原子校验并顺序检测交叉冲突）。
- **胜利与终局**：所有岛屿度数恰好匹配提示数字、任意两桥不相交且全图形成单一连通分量即 `solved`。
- **验证方式**：非交叉生成树加边修复 + 位掩码交叉检测与孤立剪枝求解器严格验证唯一解（`unique=True`）。

### `dominosa` — Dominosa（多米诺精确覆盖）
- **难度分档**：`easy`（4×5，`max_pip=3`，10 块骨牌）、`medium`（5×6，`max_pip=4`，15 块骨牌）、`hard`（7×8，`max_pip=6`，28 块骨牌）。
- **坐标与输入规范**：0-indexed 正交相邻格 `{r1, c1, r2, c2}`（曼哈顿距离必须为 1）；无序数字对 `(min(a,b), max(a,b))` 允许在草稿阶段临时重复（会返回重复对警告）。
- **Tool Schema**：
  - `place_domino(pairs)`：`pairs: [{r1, c1, r2, c2}]`（1..30 个未覆盖相邻格对）。
  - `remove_domino(pairs)`：`pairs: [{r1, c1, r2, c2}]`（1..30 个已放置骨牌）。
- **胜利与终局**：网格全部覆盖且无重复数字对（每种无序对恰好出现 1 次）即 `solved`。
- **验证方式**：`solve_exact_cover(limit=2)`（DLX）严格验证唯一解（`unique=True`）。

### `guess` — Guess / Mastermind（信息增益与假设消元，隐藏状态）
- **难度分档**：`easy`（长度 4，6 色 `R/G/B/Y/O/P`，禁止重复，最多 10 轮）、`medium`（长度 5，7 色 `+C`，允许重复，最多 10 轮）、`hard`（长度 6，8 色 `+W`，允许重复，最多 10 轮）。
- **坐标与输入规范**：有序大写单字母颜色列表 `code`（每次提交 1 组猜测，返回 `(exact_black, color_only_white)` 精确位置/仅颜色命中计数）。
- **Tool Schema**：
  - `guess(code)`：`code: [color_str, ...]`（长度随难度为 4/5/6，颜色枚举随难度扩展）。
- **胜利与终局**：全部位置与颜色精确匹配（`black == length`）即 `solved`；10 次有效猜测用尽未猜中触发 `out_of_steps`。
- **验证方式**：带盐 SHA-256 `code_fingerprint` 防泄露校验；`snapshot(reveal_secret=False)` 不暴露 `secret_code`。

### `loopy` — Loopy / Slitherlink（单闭环拓扑推理）
- **难度分档**：`easy`（5×5，14–16 个提示格）、`medium`（7×7，24–27 个提示格）、`hard`（8×8–9×9，28–38 个提示格）。
- **坐标与输入规范**：按边类型与 0-indexed 索引指定：水平边 `h(r, c)` 满足 `0<=r<=rows, 0<=c<cols`；垂直边 `v(r, c)` 满足 `0<=r<rows, 0<=c<=cols`；状态 `state` 取 `"on"`、`"off"`、`"clear"`。
- **Tool Schema**：
  - `set_edges(edges)`：`edges: [{type, r, c, state}]`（1..60 条）。
- **胜利与终局**：所有有数字提示格子 `"on"` 边数等于数字、所有被 `"on"` 边触及的顶点度数为 `2` 且全图构成单一非自交闭环即 `solved`。
- **验证方式**：单连通无捏合区域生成 + 顶点对角偶界与早闭环剪枝约束求解器严格验证唯一解（`unique=True`）。

---

## 5. Phase 4：SGT 精选推理游戏 P1（3 款）

### `flip` — Flip / Lights Out（`GF(2)` 线性代数开关）
- **难度分档**：`easy`（4×4 `cross` 十字规则）、`medium`（4×4 `neighborhood` / 5×5 `cross`）、`hard`（5×5–6×6 `neighborhood` 或每格自定义 `per_cell` 翻转映射）。
- **坐标与输入规范**：0-indexed `[r, c]`；棋盘 `1` 表示亮（ON），`0` 表示灭（OFF）。单次批内禁止重复相同 `[r, c]`，如需撤销可于后续调用再次按下以异或抵消。
- **Tool Schema**：
  - `press(cells)`：`cells: [[r, c], ...]`（1..40 个不重复坐标，按序执行异或翻转）。
- **胜利与终局**：全盘所有格子变为 `0`（`lit_count == 0`）即 `solved`。
- **验证方式**：整数位掩码 `GF(2)` 高斯消元（RREF）+ 格雷码遍历零空间（`nullity <= 12`）求得精确最小按压次数 `min_presses` 与 `witness`。

### `pattern` — Pattern / Nonogram（行列断层扫描推理）
- **难度分档**：`easy`（5×5–7×7，纯传播零分叉 `branches=0`）、`medium`（10×10，纯传播零分叉）、`hard`（12×12–15×15，需分支推理或复杂多段线索）。
- **坐标与输入规范**：0-indexed `(r, c)`；状态 `state` 取 `"fill"`（填实 `#`）、`"empty"`（已知空白 `×`）、`"clear"`（未定）；全空行/列统一表示为规范线索 `[0]`。
- **Tool Schema**：
  - `set_cells(cells)`：`cells: [{r, c, state}]`（1..80 个不重复格）。
- **胜利与终局**：所有行列连续 `"fill"` 段长度严格匹配给定线索序列即 `solved`（标记 `"empty"` 仅作辅助标记不影响过关判定）。
- **验证方式**：4 类像素图案 + 局部差分修复生成，动态规划行传播器 + MRV 回溯求解器严格验证唯一解（`unique=True`）。

### `pegs` — Pegs / Peg Solitaire（孔明棋组合状态空间搜索）
- **难度分档**：`easy`（`cross_5x5` / `full_5x5`，9–11 枚棋子）、`medium`（`english_7x7` / `diamond_7x7`，15–18 枚棋子）、`hard`（`english_7x7` / `european_7x7`，24–29 枚棋子）。
- **坐标与输入规范**：0-indexed `(r, c)`；严格大写方向 `dir` 取 `'U'`, `'D'`, `'L'`, `'R'`，表示位于 `(r, c)` 的棋子跳过相邻棋子落入距离 2 格的合法空洞，并移除被跳过的棋子。
- **Tool Schema**：
  - `jump(moves)`：`moves: [{r, c, dir}]`（1..35 条顺序跳跃；原子预模拟拒绝任何含非法跳跃的整批输入，并在 `SOLVED` 或 `DEADLOCK` 时立即停步）。
- **胜利与终局**：棋盘上仅剩 **1 枚棋子**且恰好位于指定目标孔 `target` 即 `solved`；若仍有 `>1` 枚棋子无合法跳跃，或仅剩 1 枚但不在 `target` 上，立即判负终止为 `deadlock`。
- **验证方式**：位掩码启发式逆向跳跃 DFS 生成，保证从目标孔逆推 100% 可解并记录精确 `witness`。

---

## 6. Phase 5：Opt-In 扩展谜题（3 款）

### `kakuro` — Kakuro / 数和（`game17`，opt-in）
- **难度分档**：`easy`（5×5–6×6，`primary 1110..1154`）、`medium`（7×7–8×8，`primary 2226..2384`）、`hard`（9×9–10×10，`primary 3362..3565`）；每条横/纵连续白格长度 `2..9`。
- **坐标与输入规范**：0-indexed `(r, c)`，第 0 行与第 0 列仅含暗墙 `#####` 或线索格 `d\a`（`d` 为向下总和，`a` 为向右总和，`--` 表示该方向无线索）；白格填入 `1..9`（`0` 清空）。
- **Tool Schema**：
  - `set_cells(edits)`：`edits: [{r, c, value}]`（1..40/60/80 个唯一白格，`value` 取 `0..9`；严格原子校验，仅实际变化的格计入步数）。
  - `clear_board()`：清空全部白格（`steps_delta = 1` 若至少变化 1 格，否则 `0`；`chance_reset = False`）。
- **胜利与终局**：全部白格填满且每条横向与纵向连续段数字互异、总和等于对应线索即 `solved`。
- **验证方式**：预计算和组合位掩码域传播 + MRV 回溯求解器严格验证唯一解（`unique=True`）。

### `yinyang` — Yin-Yang / 阴阳（`game18`，opt-in）
- **难度分档**：`easy`（6×6，`primary 1118..1150`）、`medium`（8×8，`primary 2216..2272`）、`hard`（10×10，`primary 3410..3519`）。
- **坐标与输入规范**：0-indexed `(r, c)`；锁定提示格显示为 `[W]` / `[B]` 不可修改，空白格填 `"W"`（白）、`"B"`（黑）或 `"clear"`（清空）。
- **Tool Schema**：
  - `set_cells(edits)`：`edits: [{r, c, color}]`（1..40/60/80 个唯一非提示格，`color` 取 `"W" | "B" | "clear"`；严格原子校验）。
  - `clear_board()`：清空全部非提示格（`steps_delta = 1` 若至少变化 1 格，否则 `0`；`chance_reset = False`）。
- **胜利与终局**：全盘无空格、所有 `W` 形成单一 4-连通区域、所有 `B` 形成单一 4-连通区域且不存在 2×2 同色子块即 `solved`。
- **验证方式**：2×2 禁用与连通性约束传播 + 回溯求解器严格验证唯一解（`unique=True`）。

### `marble_run` — Marble Run / 3D 离散体素轨道（`game19`，opt-in）
- **难度分档**：`easy`（4×4×3，`max_momentum=3`，`primary 1157..1179`）、`medium`（5×5×4，`max_momentum=4`，`primary 2338..2421`）、`hard`（6×6×5，`max_momentum=7`，`primary 3605..3706`，5/5 含真实 `cross` 双轴穿越）。
- **坐标与输入规范**：0-indexed `(r, c, z)`（`z=0` 地面，重力沿 `z -> z-1`）；6 面 `N/E/S/W/T/B`；顺时针俯视旋转 `rot` 取 `0/90/180/270`；6 种 1×1×1 方块：`straight`、`turn`、`drop`、`ramp`、`cross`、`spacer`；`z > 0` 禁止悬空（须由 `start`/`goal`/`OBS` 或已放方块直接支撑）。
- **动量与终止**：从 `start` 以 `momentum = max_momentum` 出发；所有水平跨格（含离开 `start`/`ramp` 的首步）需 `momentum >= 1` 并扣减 1；竖直下落 `B -> T` 耗 0 动量（`momentum == 0` 合法）并回满 `max_momentum`。字典序 `(z, momentum)` 严格递减，保证有限步终止无死循环；`simulate()` 帧序列降采样至 `<= 32` 帧。
- **Tool Schema**：
  - `place_blocks(blocks)`：`blocks: [{r, c, z, kind, rot?}]`（1..24/36/48 个唯一体素，支持批内无序堆叠与原地替换退回库存，整批后置原子支撑校验）。
  - `remove_blocks(cells)`：`cells: [{r, c, z}]`（1..24/36/48 个已放体素，移除后若上方失稳则整批拒绝）。
  - `simulate()`：运行确定性仿真（`steps_delta = 1`），返回 7 类失败原因之一或 `solved`。
  - `clear_board()`：移除全部玩家方块并恢复库存（`steps_delta = 1` 若至少移除 1 块，否则 `0`；`chance_reset = False`）。
- **胜利与终局**：球从 `start` 出发经过全部检查点并从指定 `entry_face` 进入 `goal` 即 `solved`。
- **验证方式**：确定性离散仿真器校验可执行 `witness`、库存守恒、无悬空支撑及 `hard` 双轴 `cross` 穿越。

---

## 7. 致谢与规则来源声明

本项目中 Phase 3 与 Phase 4 新增的 8 款逻辑谜题（`blackbox`、`bridges`、`loopy`、`dominosa`、`guess`、`pattern`、`flip`、`pegs`）的玩法规则设计参考并致谢 **Simon Tatham's Portable Puzzle Collection**（MIT License，主页：[https://www.chiark.greenend.org.uk/~sgtatham/puzzles/](https://www.chiark.greenend.org.uk/~sgtatham/puzzles/)）。

Phase 5 新增的 3 款 opt-in 谜题规则设计参考并致谢 `sen-ltd/kakuro`（MIT）、`SKR-35/Kakuro-Generator`（Apache-2.0）、`robx/pzprjs`（MIT）与 `Nurgak/Endless-Marble-Run`（MIT）。

PureGameBenchmark 中的全部 19 款游戏引擎、求解器、题库生成器与 3D 渲染场景均为面向 LLM Tool Use 评测的**纯 Python / TypeScript 独立（clean-room）实现**，未包含或复制任何上游源码。
