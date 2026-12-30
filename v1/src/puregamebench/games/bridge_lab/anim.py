"""ASCII animation of a Bridge-Lab submission: build-up, then the load sweep.

Pure rendering — no I/O. `build_frames` returns (renderable, action, hold_seconds)
tuples that the TUI plays back independently of the LLM.
"""
from __future__ import annotations

import math

from rich.console import Group
from rich.text import Text

BUILD_HOLD = 0.15
SWEEP_HOLD = 0.10
FINAL_HOLD = 1.5
MAX_BUILD_FRAMES = 24
MAX_SWEEP_FRAMES = 60

_PROFILE_STYLE = {"L": "cyan", "H": "magenta", "C": "white"}


def _ratio_style(r: float) -> str:
    if r > 1 + 1e-9:
        return "bold red"
    if r > 0.85:
        return "dark_orange"
    if r > 0.5:
        return "yellow"
    return "green"


def _line_char(dx: int, dy: int) -> str:
    if dx == 0:
        return "|"
    slope = abs(dy) / abs(dx)
    if slope < 0.5:
        return "-"
    if slope > 2:
        return "|"
    return "/" if (dx > 0) == (dy < 0) else "\\"


class _Scene:
    """Static geometry (nodes/members) plus a world->cell projection."""

    def __init__(self, problem: dict, design: dict | None, width: int, height: int):
        width = max(12, int(width))
        height = max(8, int(height))
        self.problem = problem
        self.nodes: dict[str, tuple[float, float]] = {}
        for n in list(problem["deckNodes"]) + list(problem.get("anchorNodes") or []):
            self.nodes[n["id"]] = (float(n["x_m"]), float(n["y_m"]))
        self.new_nodes: list[tuple[str, float, float]] = []
        self.members: list[dict] = [dict(m, fixed=True) for m in problem["fixedMembers"]]
        self.new_members: list[dict] = []
        if isinstance(design, dict):
            asm = design.get("assembly")
            adv = problem.get("advanced") or {}
            if isinstance(asm, dict) and adv.get("kind") == "assembly":
                leaves_spec = {lf["id"]: lf for lf in adv.get("leaves") or []}
                for side in ("left", "right"):
                    lf = leaves_spec.get(side)
                    sub = asm.get(side)
                    if not lf or not isinstance(sub, dict):
                        continue
                    ox = float(lf.get("originX_m", 0.0))
                    d = float(lf.get("direction", 1.0))
                    sub_prob = lf.get("problem") or {}
                    for n in list(sub_prob.get("deckNodes") or []) + list(sub_prob.get("anchorNodes") or []):
                        self.nodes[f"{side}:{n['id']}"] = (ox + d * float(n["x_m"]), float(n["y_m"]))
                    for n in sub.get("nodes") or []:
                        try:
                            x, y = ox + d * float(n["x_m"]), float(n["y_m"])
                            if math.isfinite(x) and math.isfinite(y):
                                self.new_nodes.append((f"{side}:{n['id']}", x, y))
                        except (KeyError, TypeError, ValueError):
                            continue
                    for m in sub.get("members") or []:
                        if isinstance(m, dict) and {"id", "a", "b"} <= m.keys():
                            self.new_members.append({
                                "id": f"{side}:{m['id']}",
                                "a": f"{side}:{m['a']}",
                                "b": f"{side}:{m['b']}",
                                "profile": m.get("profile", ""),
                                "fixed": False,
                            })
            else:
                for n in design.get("nodes") or []:
                    try:
                        x, y = float(n["x_m"]), float(n["y_m"])
                        if math.isfinite(x) and math.isfinite(y):
                            self.new_nodes.append((str(n["id"]), x, y))
                    except (KeyError, TypeError, ValueError):
                        continue
                for m in design.get("members") or []:
                    if isinstance(m, dict) and {"id", "a", "b"} <= m.keys():
                        self.new_members.append(dict(m, fixed=False))
        self.supports = problem.get("supports") or []
        self.deck_ids = [n["id"] for n in problem["deckNodes"]]
        self._n_visible = 0

        xs = [x for x, _ in self.nodes.values()] + [x for _, x, _ in self.new_nodes]
        ys = [y for _, y in self.nodes.values()] + [y for _, _, y in self.new_nodes]
        self.xmin, self.xmax = min(xs), max(xs)
        self.ymin, self.ymax = min(ys), max(ys)
        self.sx = (width - 2) / max(self.xmax - self.xmin, 1e-6)
        rows_avail = max(6, height - 3)  # keep room for vehicle rows
        self.sy = min(self.sx / 2, rows_avail / max(self.ymax - self.ymin, 1e-6))
        self.cols = width
        self.rows = max(6, int(round((self.ymax - self.ymin) * self.sy)) + 4)  # +2 top (vehicle), +2 bottom (supports)

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return (int(round((self.ymax - y) * self.sy)) + 2, int(round((x - self.xmin) * self.sx)) + 1)

    def pos(self, nid: str) -> tuple[float, float] | None:
        if nid in self.nodes:
            return self.nodes[nid]
        for i, x, y in self.new_nodes[: self._n_visible]:
            if i == nid:
                return (x, y)
        return None


def _set_cell(grid, r: int, c: int, ch: str, style: str) -> None:
    if 0 <= r < len(grid) and 0 <= c < len(grid[0]):
        grid[r][c] = (ch, style)


def _draw_line(grid, r0, c0, r1, c1, style, ch=None):
    steps = max(abs(r1 - r0), abs(c1 - c0), 1)
    mark = ch or _line_char(c1 - c0, r1 - r0)
    for i in range(steps + 1):
        r = int(round(r0 + (r1 - r0) * i / steps))
        c = int(round(c0 + (c1 - c0) * i / steps))
        _set_cell(grid, r, c, mark, style)


def _render(
    sc: _Scene,
    n_new_nodes: int,
    n_new_members: int,
    ratios: dict[str, float] | None = None,
    axle_xs: list[float] | None = None,
    fresh: set[str] | None = None,
    bad: bool = False,
) -> Text:
    sc._n_visible = n_new_nodes
    grid: list[list[tuple[str, str]]] = [[(" ", "")] * sc.cols for _ in range(sc.rows)]

    # supports
    for sp in sc.supports:
        p = sc.nodes.get(sp["node"])
        if p:
            r, c = sc.cell(*p)
            _set_cell(grid, min(r + 1, sc.rows - 1), c, "^" if sp.get("x") and sp.get("y") else "o", "bold white")

    # members (fixed first so new ones overdraw)
    def paint(m: dict) -> None:
        a, b = sc.pos(m["a"]), sc.pos(m["b"])
        if not a or not b:
            return
        mid = m["id"]
        if fresh and mid in fresh:
            style = "bold bright_white on blue"
        elif ratios is not None and mid in ratios:
            style = _ratio_style(ratios[mid])
        else:
            style = _PROFILE_STYLE.get(m.get("profile", ""), "white")
        is_deck = m.get("fixed") and m["a"] in sc.deck_ids and m["b"] in sc.deck_ids
        ra, ca = sc.cell(*a)
        rb, cb = sc.cell(*b)
        if is_deck and ratios is not None:
            # deck panel ratio is keyed by panel id p{i}, independent of a/b order
            panel_idx = min(sc.deck_ids.index(m["a"]), sc.deck_ids.index(m["b"]))
            style = _ratio_style(ratios.get(f"p{panel_idx}", 0.0))
        _draw_line(grid, ra, ca, rb, cb, style, "=" if is_deck else None)

    for m in sc.members:
        paint(m)
    for m in sc.new_members[:n_new_members]:
        paint(m)

    # nodes
    for nid, (x, y) in sc.nodes.items():
        r, c = sc.cell(x, y)
        _set_cell(grid, r, c, "#" if nid not in sc.deck_ids else "o", "bold white")
    for nid, x, y in sc.new_nodes[:n_new_nodes]:
        r, c = sc.cell(x, y)
        _set_cell(grid, r, c, "o", "bold bright_white on blue" if fresh and nid in fresh else "bold white")

    # vehicle on the deck
    if axle_xs and sc.deck_ids:
        deck_y = sc.nodes[sc.deck_ids[0]][1]
        r_deck = sc.cell(0, deck_y)[0]
        cols = [sc.cell(x, deck_y)[1] for x in axle_xs if sc.xmin <= x <= sc.xmax]
        vstyle = "bold red" if bad else "bold yellow"
        if cols:
            for c in range(min(cols) - 1, max(cols) + 2):
                _set_cell(grid, max(r_deck - 2, 0), c, "▄", vstyle)
            for c in cols:
                _set_cell(grid, max(r_deck - 1, 0), c, "O", vstyle)

    t = Text()
    for row in grid:
        for ch, st in row:
            t.append(ch, style=st or None)
        t.append("\n")
    return t


def _legend() -> Text:
    t = Text("应力比 ")
    for label, st in (("≤0.5", "green"), ("≤0.85", "yellow"), ("≤1.0", "dark_orange"), (">1 超限", "bold red")):
        t.append("■ ", style=st)
        t.append(label + "  ")
    return t


def base_frame(problem: dict, width: int, height: int) -> Group:
    """The frozen structure (deck, supports, anchors) before any submission."""
    sc = _Scene(problem, None, width, height)
    return Group(_render(sc, 0, 0), Text(f"{problem.get('title', '')}  跨度 {problem['span_m']}m  预算 {problem.get('budget', '')}"))


def build_frames(
    problem: dict,
    design: dict,
    trace: list[dict],
    result,
    width: int,
    height: int,
    action: str | None,
) -> list[tuple[Group, str | None, float]]:
    """Frames for one submission: build-up, then (if valid) the vehicle sweep."""
    sc = _Scene(problem, design, width, height)
    frames: list[tuple[Group, str | None, float]] = []
    n_nodes, n_members = len(sc.new_nodes), len(sc.new_members)

    def add(body: Text, header: Text, hold: float) -> None:
        nonlocal action
        frames.append((Group(body, header), action, hold))
        action = None

    # --- build phase -----------------------------------------------------
    if n_nodes:
        ids = {i for i, _, _ in sc.new_nodes}
        add(_render(sc, n_nodes, 0, fresh=ids), Text(f"[搭建] 节点 {n_nodes} 个", style="bold cyan"), 0.4)
    chunk = max(1, math.ceil(n_members / MAX_BUILD_FRAMES))
    for k in range(chunk, n_members + chunk, chunk):
        k = min(k, n_members)
        fresh = {m["id"] for m in sc.new_members[max(0, k - chunk):k]}
        add(_render(sc, n_nodes, k, fresh=fresh), Text(f"[搭建] 杆件 {k}/{n_members}", style="bold cyan"), BUILD_HOLD)
        if k == n_members:
            break

    # --- verify phase ----------------------------------------------------
    if not result.valid or not trace:
        reason = (result.issues[-1] if result.issues else "未知原因")[:90]
        label = "设计无效" if not result.valid else "结构失稳"
        add(_render(sc, n_nodes, n_members), Text(f"✘ {label}: {reason}", style="bold red"), FINAL_HOLD)
        return frames

    ff = result.first_failure
    last = min(ff["frame"], len(trace) - 1) if ff and "frame" in ff else len(trace) - 1
    stride = max(1, math.ceil((last + 1) / MAX_SWEEP_FRAMES))
    idxs = sorted(set(range(0, last + 1, stride)) | {last})
    for i in idxs:
        fr = trace[i]
        w = fr["worst"]
        is_bad = fr["worst"]["ratio"] > 1 + 1e-9
        head = Text(
            f"[验证] 车头 x={fr['front_m']:5.1f}m  最大应力比 {w['ratio']:.2f} ({w['kind']} {w['id']})",
            style=_ratio_style(w["ratio"]),
        )
        add(_render(sc, n_nodes, n_members, fr["ratios"], fr["axle_xs"], bad=is_bad), head, SWEEP_HOLD)

    fr = trace[last]
    if ff:
        lim = ff["limit"]
        verdict = Text(
            f"✘ 失败: 车头 x={ff['front_m']:.1f}m 处 {lim['kind']} {lim['id']} 超限 ({lim['ratio']:.2f}x)",
            style="bold red",
        )
    else:
        verdict = Text(f"✔ 通过: 全程最大应力比 ≤ 1.0   造价 {result.cost:g}", style="bold green")
    frames.append((Group(_render(sc, n_nodes, n_members, fr["ratios"], fr["axle_xs"], bad=bool(ff)), verdict, _legend()), None, FINAL_HOLD))
    return frames
