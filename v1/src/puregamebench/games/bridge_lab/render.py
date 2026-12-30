"""English translation, Rich/ASCII rendering, and 3D snapshot serialization for Bridge Lab."""
from __future__ import annotations

import copy
import math
import re
from typing import Any

from rich.console import Group
from rich.text import Text

from puregamebench.games.bridge_lab.anim import _Scene, _render
from puregamebench.games.bridge_lab.engine import (
    AnalysisResult,
    _all_nodes,
    _critical_angles,
    _leaf_world_members,
    _leaf_world_nodes,
    _mechanism_angles,
    _reverse_axles,
    _rotate_nodes,
    _sample_positions,
    _sweep_1d,
)

MAX_BUILD_FRAMES = 8
MAX_SWEEP_FRAMES = 32

_EXACT_ISSUE_MAP: dict[str, str] = {
    "设计必须仅包含 nodes 与 members 两个数组。": (
        "Design must contain only 'nodes' and 'members' arrays."
    ),
    "节点或杆件数量超过题设上限。": "Node or member count exceeds problem limits.",
    "新增节点须使用 N1 至 N999 编号及有限数值 x_m、y_m。": (
        "Added nodes must use IDs N1..N999 with finite numeric x_m and y_m."
    ),
    "节点编号重复。": "Duplicate node ID.",
    "新增节点越过施工区域。": "Added node is outside buildBounds.",
    "两个节点不能重合。": "Two nodes cannot coincide at the same coordinates.",
    "杆件须仅含 id、a、b、profile，编号最多 32 个字母数字或下划线。": (
        "Member must contain only id, a, b, profile; id must match ^[A-Za-z][A-Za-z0-9_-]{0,31}$."
    ),
    "杆件编号重复或覆盖固定弦杆。": "Duplicate member ID or overwrites a fixed chord member.",
    "杆件引用了不存在的节点。": "Member references a non-existent node.",
    "杆件两端必须不同。": "Member endpoints must be distinct.",
    "同一对节点只能连接一根杆件。": "At most one member may connect the same pair of nodes.",
    "杆件穿过未作为端点连接的节点。": (
        "Member passes through an intermediate node without connecting to it."
    ),
    "杆件在没有公共节点的位置相交。": "Members cross without a shared endpoint.",
    "节点未接入承重结构。": "Node is disconnected from the load-bearing structure.",
    "新增节点至少需要三根杆件，且不能全部共线。": (
        "Added node must have at least 3 incident non-collinear members."
    ),
    "总成本超过公开预算。": "Total cost exceeds the public budget.",
    "约束后刚度矩阵奇异或接近机构，无法可靠验算。": (
        "Constrained stiffness matrix is singular or near-mechanism; cannot analyze reliably."
    ),
    "结构存在没有刚度的自由方向。": (
        "Structure has an unconstrained degree of freedom with zero stiffness."
    ),
    "线性求解残差超过阈值，无法可靠验算。": (
        "Linear solver residual exceeded tolerance; cannot analyze reliably."
    ),
    "整体力与力矩平衡误差超过阈值。": (
        "Global force and moment equilibrium error exceeded tolerance."
    ),
    "本关设计须包含 nodes、members、mechanism。": (
        "Design must contain 'nodes', 'members', and 'mechanism'."
    ),
    "mechanism 仅含 actuator_node 节点编号和 open_deg 角度。": (
        "mechanism must contain only 'actuator_node' (string) and 'open_deg' (number)."
    ),
    "nodes、members 必须为数组。": "'nodes' and 'members' must be arrays.",
    "液压杆须连接一个存在的桥体节点，不能连接铰点或地基。": (
        "Hydraulic actuator must connect to an existing bridge node (not pivot or ground anchor)."
    ),
    "地基锚点只允许由平台液压杆连接，不能用普通杆件锁住桥体。": (
        "Ground anchor may only be connected by the hydraulic actuator, not ordinary members."
    ),
    "含液压缸安装长度和固定费用的总成本超过预算。": (
        "Total cost including hydraulic cylinder installation and base cost exceeds budget."
    ),
    "根节点须含空 nodes、空 members 和 assembly；结构分别放入 assembly.left/right。": (
        "Root design must have empty 'nodes' and 'members' arrays plus 'assembly' (left/right)."
    ),
    "assembly 须含 left、right、stages，阶段数不得超过题设。": (
        "assembly must contain 'left', 'right', and 'stages' within maxStages."
    ),
    "每阶段须含两个有限角度、left/right 各一次的移动顺序，以及 action。": (
        "Each stage must specify 2 finite angles in [0, 80], an order permutation of "
        "['left', 'right'], and an action."
    ),
    "桥叶不可嵌套 assembly。": "Leaves cannot contain nested assembly definitions.",
    "阶段角度超出该桥叶声明的安装工作范围。": (
        "Stage angle exceeds the leaf's declared mechanism.open_deg operating envelope."
    ),
    "初始角度超出安装工作范围。": (
        "Initial leaf angles exceed declared mechanism.open_deg operating envelope."
    ),
    "两片桥叶及液压缸总成本超过预算。": (
        "Combined cost of both leaves and hydraulic cylinders exceeds budget."
    ),
    "下一辆车上桥前，左桥必须空载并回到 0°。": (
        "Before loading the next truck, the left leaf must be empty and at 0 degrees."
    ),
    "复位通车要求两叶回到 0° 并对接。": (
        "Reset crossing requires both leaves at 0 degrees with aligned tips."
    ),
    "转运前两片桥叶的道路端点必须对接。": (
        "Road tips of both leaves must align before transfer."
    ),
    "所有车辆送达后，两叶须复位到初始角度。": (
        "After all deliveries, both leaves must return to initialAngles_deg."
    ),
}

_LABEL_MAP: dict[str, str] = {
    "低顶棚": "low overhead ceiling",
    "左侧通航窗口": "left navigation window",
    "右侧通航窗口": "right navigation window",
    "短轴重车": "short wheelbase heavy truck",
    "长轴偏载": "long asymmetric truck",
    "双车编队": "two-truck convoy",
    "初始状态": "Initial pose",
    "闭合通车": "Closed-deck crossing",
    "船舶通过": "Ship passage",
    "复位通车": "Reset crossing",
    "全部送达并复位": "All deliveries complete and reset",
    "车辆驶入转运桥": "Vehicle drives onto transfer bridge",
    "载车抬升": "Raising bridge with vehicle",
    "高位卸车": "Unloading at high dock",
    "空桥复位": "Lowering empty bridge",
    "复位后再次通车": "Post-reset crossing",
    "完整结构通车": "Intact crossing",
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def _translate_label(text: str) -> str:
    s = text.strip()
    if s in _LABEL_MAP:
        return _LABEL_MAP[s]
    m = re.match(r"^阶段 (\d+) · (left|right) 运动$", s)
    if m:
        return f"Stage {m.group(1)} ({m.group(2)} leaf motion)"
    m = re.match(r"^车辆 (\d+) 驶入$", s)
    if m:
        return f"Truck {m.group(1)} entering left leaf"
    m = re.match(r"^车辆 (\d+) 跨叶转运$", s)
    if m:
        return f"Truck {m.group(1)} transferring across leaves"
    m = re.match(r"^(.+?) 驶离出口$", s)
    if m:
        return f"{m.group(1)} exiting dock"
    m = re.match(r"^(.+?) 已送达$", s)
    if m:
        return f"{m.group(1)} delivered"
    return _CJK_RE.sub("segment", s)


def translate_issue_en(msg: str) -> str:
    """Translate a Chinese diagnostic string emitted by engine.py into readable English."""
    text = str(msg).strip()
    if not text:
        return ""

    # Prefixes added by assembly / damage wrappers
    m = re.match(r"^(left|right): (.+)$", text)
    if m:
        return f"{m.group(1)}: {translate_issue_en(m.group(2))}"

    m = re.match(r"^缺杆 ([^:]+): (.+)$", text)
    if m:
        return f"With member {m.group(1)} removed: {translate_issue_en(m.group(2))}"

    m = re.match(r"^(.*?)，([-+]?\d+(?:\.\d+)?)°：(.+)$", text)
    if m:
        stage_en = _translate_label(m.group(1))
        inner_en = translate_issue_en(m.group(3))
        prefix = f"Stage '{stage_en}' at {m.group(2)} deg" if stage_en else f"At {m.group(2)} deg"
        return f"{prefix}: {inner_en}"

    if text in _EXACT_ISSUE_MAP:
        return _EXACT_ISSUE_MAP[text]

    m = re.match(r"^坐标必须落在 (.+?) m 网格。$", text)
    if m:
        return f"Node coordinates must lie on the {m.group(1)} m grid."

    m = re.match(r"^节点进入禁建区：(.*)。$", text)
    if m:
        zone = _translate_label(m.group(1)) if m.group(1) else "restricted area"
        return f"Node enters no-build zone: {zone}."

    m = re.match(r"^杆件穿入禁建区：(.*)。$", text)
    if m:
        zone = _translate_label(m.group(1)) if m.group(1) else "restricted area"
        return f"Member enters no-build zone: {zone}."

    m = re.match(r"^新增杆件只能选择 (.+)。$", text)
    if m:
        choices = m.group(1).replace(" 或 ", " or ")
        return f"Added member profile must be one of: {choices}."

    m = re.match(r"^杆件长度超过 (.+?) m。$", text)
    if m:
        return f"Member length exceeds maximum {m.group(1)} m."

    m = re.match(r"^(\S+) 新增杆件用长 ([\d.]+) m，超过配额 ([\d.]+) m。$", text)
    if m:
        return (
            f"Profile {m.group(1)} added length {m.group(2)} m exceeds quota {m.group(3)} m."
        )

    m = re.match(r"^存在零长度杆件: (.+)$", text)
    if m:
        return f"Zero-length member encountered: {m.group(1)}."

    m = re.match(r"^开桥角度须为 (.+?) 至 (.+?) 度之间的有限数值。$", text)
    if m:
        return f"open_deg must be a valid angle between {m.group(1)} and {m.group(2)} degrees."

    m = re.match(r"^动作必须依次为 (.+)。$", text)
    if m:
        return f"Stage actions must follow sequence: {m.group(1)}."

    m = re.match(r"^右桥未载车或未对准 (.+?) 的出口。$", text)
    if m:
        return f"Right leaf is not carrying the truck or is misaligned with dock {m.group(1)}."

    if text in _LABEL_MAP:
        return _LABEL_MAP[text]

    # Fallback: strip any residual CJK characters so diagnostic remains ASCII/English-safe.
    if _CJK_RE.search(text):
        cleaned = _CJK_RE.sub(" ", text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ：:，,。")
        return cleaned or "Structural validation or stability check failed."
    return text


def translate_first_failure_en(ff: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a copy of engine.py first_failure dict with English labels and finite floats."""
    if not isinstance(ff, dict):
        return None
    out = copy.deepcopy(ff)
    if isinstance(out.get("stage"), str):
        out["stage"] = _translate_label(out["stage"])
    if isinstance(out.get("case_label"), str):
        out["case_label"] = _translate_label(out["case_label"])
    return out


def format_feedback_en(result: AnalysisResult, problem: dict[str, Any] | None = None) -> str:
    """Format an engine AnalysisResult into concise, strictly English LLM feedback."""
    del problem  # reserved for future context formatting
    cost_val = _finite_float(result.cost)
    if result.passed:
        return (
            f"PASSED: All structural, kinematic, and clearance checks succeeded.\n"
            f"Total material cost: {cost_val:.2f}"
        )

    issues_en = [translate_issue_en(item) for item in (result.issues or []) if str(item).strip()]
    if not result.valid:
        detail = "\n".join(f"- {msg}" for msg in issues_en) or "- Invalid bridge design."
        return f"INVALID DESIGN:\n{detail}"

    ff_en = translate_first_failure_en(result.first_failure)
    lines = ["FAILED CHECK:"]
    if ff_en:
        lim = ff_en.get("limit") or {}
        kind = str(lim.get("kind", "limit"))
        mid = str(lim.get("id", "unknown"))
        ratio = _finite_float(lim.get("ratio", 0.0))
        val = _finite_float(lim.get("value", 0.0))
        cap = _finite_float(lim.get("capacity", 0.0))
        front_m = _finite_float(ff_en.get("front_m", 0.0))
        parts = [f"limit={kind} on {mid} (ratio={ratio:.4f}, value={val:.4g}, capacity={cap:.4g})"]
        parts.append(f"front_m={front_m:.2f}m")
        if ff_en.get("case_id"):
            parts.append(f"case={ff_en['case_id']}")
        if ff_en.get("removed_member"):
            parts.append(f"removed_member={ff_en['removed_member']}")
        if ff_en.get("stage"):
            parts.append(f"stage={ff_en['stage']}")
        if "angle_deg" in ff_en:
            parts.append(f"angle_deg={_finite_float(ff_en['angle_deg']):.2f}")
        elif "angles_deg" in ff_en:
            angs = [_finite_float(a) for a in ff_en["angles_deg"]]
            parts.append(f"angles_deg={angs}")
        lines.append("First failure: " + ", ".join(parts))

    for msg in issues_en:
        lines.append(f"- {msg}")
    lines.append(f"Submitted design cost: {cost_val:.2f}")
    return "\n".join(lines)


def _finite_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _problem_kind(problem: dict[str, Any]) -> str:
    if problem.get("mechanism"):
        return "mechanism"
    adv = problem.get("advanced") or {}
    return str(adv.get("kind") or "static")


def _extract_keepouts(problem: dict[str, Any]) -> list[dict[str, Any]]:
    rects: list[dict[str, Any]] = []
    for zone in problem.get("noBuildZones") or []:
        if not isinstance(zone, dict):
            continue
        rects.append(
            {
                "id": str(zone.get("id", "")),
                "label": _translate_label(str(zone.get("label") or zone.get("id") or "")),
                "kind": "no_build",
                "minX_m": _finite_float(zone.get("minX_m")),
                "maxX_m": _finite_float(zone.get("maxX_m")),
                "minY_m": _finite_float(zone.get("minY_m")),
                "maxY_m": _finite_float(zone.get("maxY_m")),
            }
        )
    adv = problem.get("advanced") or {}
    boat = adv.get("boat")
    if isinstance(boat, dict):
        rects.append(
            {
                "id": "boat",
                "label": "Ship clearance envelope",
                "kind": "boat",
                "minX_m": _finite_float(boat.get("minX_m")),
                "maxX_m": _finite_float(boat.get("maxX_m")),
                "minY_m": _finite_float(boat.get("minY_m")),
                "maxY_m": _finite_float(boat.get("maxY_m")),
            }
        )
    return rects


def _extract_docks(problem: dict[str, Any]) -> list[dict[str, Any]]:
    docks: list[dict[str, Any]] = []
    mech = problem.get("mechanism") or {}
    if isinstance(mech.get("dock"), dict):
        dk = mech["dock"]
        docks.append(
            {
                "id": "dock",
                "x_m": _finite_float(dk.get("x_m")),
                "y_m": _finite_float(dk.get("y_m")),
            }
        )
    adv = problem.get("advanced") or {}
    for deliv in adv.get("deliveries") or []:
        if isinstance(deliv, dict) and isinstance(deliv.get("dock"), dict):
            dk = deliv["dock"]
            docks.append(
                {
                    "id": str(deliv.get("id", "dock")),
                    "x_m": _finite_float(dk.get("x_m")),
                    "y_m": _finite_float(dk.get("y_m")),
                }
            )
    return docks


def _safe_added_nodes(raw_nodes: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_nodes, list):
        return out
    for n in raw_nodes:
        if not isinstance(n, dict):
            continue
        nid = n.get("id")
        x_m = n.get("x_m")
        y_m = n.get("y_m")
        if (
            isinstance(nid, str)
            and nid
            and isinstance(x_m, (int, float))
            and not isinstance(x_m, bool)
            and isinstance(y_m, (int, float))
            and not isinstance(y_m, bool)
        ):
            try:
                xf = float(x_m)
                yf = float(y_m)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(xf) and math.isfinite(yf):
                out.append({"id": nid, "x_m": xf, "y_m": yf})
    return out


def _safe_members(raw_members: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_members, list):
        return out
    for m in raw_members:
        if not isinstance(m, dict):
            continue
        mid, a, b = m.get("id"), m.get("a"), m.get("b")
        if isinstance(mid, str) and isinstance(a, str) and isinstance(b, str):
            out.append(
                {
                    "id": mid,
                    "a": a,
                    "b": b,
                    "profile": str(m.get("profile", "")),
                }
            )
    return out


def _reconstruct_mechanism_angles(
    problem: dict[str, Any], design: dict[str, Any], n_frames: int
) -> list[float]:
    if n_frames <= 0:
        return []
    try:
        nodes = _all_nodes(problem) + _safe_added_nodes(design.get("nodes"))
        mech = problem["mechanism"]
        step = float(problem.get("sampleStep_m", 0.1))
        ang_step = float(mech.get("angleStep_deg", 1.0))
        ang_seq = _mechanism_angles(nodes, problem, design, ang_step)
        positions = _sample_positions(problem, step)
        cargo_front = float(mech["cargoFront_m"])
        open_deg = float(design["mechanism"]["open_deg"])
        seq: list[float] = []
        for x in positions:
            if x <= cargo_front:
                seq.append(0.0)
        for a in ang_seq:
            seq.append(float(a))
        for x in positions:
            if x >= cargo_front:
                seq.append(open_deg)
        for a in reversed(ang_seq):
            seq.append(float(a))
        for _ in positions:
            seq.append(0.0)
        if len(seq) >= n_frames:
            return seq[:n_frames]
        return seq + [0.0] * (n_frames - len(seq))
    except Exception:
        return [0.0] * n_frames


def _reconstruct_assembly_angles(
    problem: dict[str, Any], design: dict[str, Any], n_frames: int
) -> list[tuple[float, float]]:
    if n_frames <= 0:
        return []
    try:
        adv = problem["advanced"]
        asm = design["assembly"]
        leaves = adv["leaves"]
        leaf_designs = [asm["left"], asm["right"]]
        step = float(problem.get("sampleStep_m", 0.1))
        init_angles = [float(a) for a in adv["initialAngles_deg"]]
        cur_angles = list(init_angles)
        cur_axles = problem["axles"]
        parking_front = float(adv["parkingFront_m"])
        all_world_members = _leaf_world_members(leaves[0], leaf_designs[0]) + _leaf_world_members(
            leaves[1], leaf_designs[1]
        )

        def world_nodes_for(angles: list[float]) -> list[dict[str, Any]]:
            return _leaf_world_nodes(leaves[0], leaf_designs[0], angles[0]) + _leaf_world_nodes(
                leaves[1], leaf_designs[1], angles[1]
            )

        out: list[tuple[float, float]] = []

        def push() -> None:
            out.append((float(cur_angles[0]), float(cur_angles[1])))

        def sweep_joined(start_c: float = 0.0, end_c: float | None = None) -> None:
            span_total = float(leaves[0]["problem"]["span_m"]) + float(
                leaves[1]["problem"]["span_m"]
            )
            max_off = max((ax["offset_m"] for ax in cur_axles), default=0.0)
            extras = [
                (span_total - dn["x_m"] if li else dn["x_m"]) + ax["offset_m"]
                for li, lf in enumerate(leaves)
                for dn in lf["problem"]["deckNodes"]
                for ax in cur_axles
            ]
            end_val = end_c if end_c is not None else span_total + max_off
            for _ in _sweep_1d(start_c, end_val, step, extras):
                push()

        def sweep_single_leaf(leaf_idx: int, start_s: float, end_s: float) -> None:
            ax_list = _reverse_axles(cur_axles) if leaf_idx else cur_axles
            extras = [
                dn["x_m"] + ax["offset_m"]
                for dn in leaves[leaf_idx]["problem"]["deckNodes"]
                for ax in ax_list
            ]
            for _ in _sweep_1d(start_s, end_s, step, extras):
                push()

        push()
        delivered_count = 0
        if adv["task"] == "drawbridge":
            sweep_joined()

        for st in asm["stages"]:
            action = st["action"]
            if action == "transfer":
                cur_axles = adv["deliveries"][delivered_count]["axles"]
                sweep_single_leaf(0, 0.0, parking_front)

            for side in st["order"]:
                oi = 0 if side == "left" else 1
                target_a = float(st["angles_deg"][oi])
                ang_step = float(adv["angleStep_deg"]) * step / float(problem["sampleStep_m"])
                crit = _critical_angles(
                    cur_angles[oi],
                    target_a,
                    ang_step,
                    lambda a, _oi=oi: world_nodes_for(
                        [a if k == _oi else cur_angles[k] for k in range(2)]
                    ),
                    all_world_members,
                    f"{side}/",
                )
                leaf_nodes_all = _all_nodes(leaves[oi]["problem"]) + list(
                    leaf_designs[oi]["nodes"]
                )
                lo_a, hi_a = min(cur_angles[oi], target_a), max(cur_angles[oi], target_a)
                extra_a = [
                    a
                    for a in _mechanism_angles(
                        leaf_nodes_all, leaves[oi]["problem"], leaf_designs[oi], 80.0
                    )
                    if lo_a < a < hi_a
                ]
                sign = 1.0 if target_a >= cur_angles[oi] else -1.0
                for a in sorted(set(crit) | set(extra_a), key=lambda v: sign * v):
                    cur_angles[oi] = a
                    push()
                cur_angles[oi] = target_a

            if action == "ship":
                push()
            elif action == "cross":
                sweep_joined()
            elif action == "transfer":
                span_total = float(leaves[0]["problem"]["span_m"]) + float(
                    leaves[1]["problem"]["span_m"]
                )
                max_off = max((ax["offset_m"] for ax in cur_axles), default=0.0)
                sweep_joined(parking_front, span_total - parking_front + max_off)
            elif action == "deliver":
                max_off = max((ax["offset_m"] for ax in cur_axles), default=0.0)
                sweep_single_leaf(1, parking_front, float(leaves[1]["problem"]["span_m"]) + max_off)
                delivered_count += 1
                push()
            elif action == "reset":
                push()

        if len(out) >= n_frames:
            return out[:n_frames]
        last = out[-1] if out else (0.0, 0.0)
        return out + [last] * (n_frames - len(out))
    except Exception:
        return [(0.0, 0.0)] * n_frames


def build_bridge_snapshot(
    problem: dict[str, Any],
    *,
    design: dict[str, Any] | None = None,
    result: AnalysisResult | None = None,
    attempts_used: int = 0,
    max_attempts: int = 2,
    ratios: dict[str, float] | None = None,
    front_m: float | None = None,
    axle_xs: list[float] | None = None,
    leaf_angles: dict[str, float] | None = None,
    visible_nodes: int | None = None,
    visible_members: int | None = None,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize Bridge Lab world geometry, stresses, and verdict into schema_version=1."""
    kind = _problem_kind(problem)
    span_m = _finite_float(problem.get("span_m"))
    deck_nodes = problem.get("deckNodes") or []
    deck_y = _finite_float(deck_nodes[0].get("y_m")) if deck_nodes else 0.0
    bb = problem.get("buildBounds") or {
        "minX_m": 0.0,
        "maxX_m": span_m,
        "minY_m": -_finite_float(problem.get("depth_m", 4.0)),
        "maxY_m": _finite_float(problem.get("depth_m", 4.0)),
    }
    water_y = min(_finite_float(bb.get("minY_m"), -4.0), -4.0)
    ratio_map = ratios or {}

    nodes_out: list[dict[str, Any]] = []
    fixed_out: list[dict[str, Any]] = []
    submitted_out: list[dict[str, Any]] = []
    supports_out: list[dict[str, Any]] = []
    anchors_out: list[dict[str, Any]] = []

    if kind == "assembly":
        adv = problem.get("advanced") or {}
        leaves = adv.get("leaves") or []
        init_angs = adv.get("initialAngles_deg") or [0.0, 0.0]
        angles_map = (
            dict(leaf_angles)
            if leaf_angles is not None
            else {
                "left": _finite_float(init_angs[0] if len(init_angs) > 0 else 0.0),
                "right": _finite_float(init_angs[1] if len(init_angs) > 1 else 0.0),
            }
        )
        asm = design.get("assembly") if isinstance(design, dict) else None
        raw_added_nodes: list[dict[str, Any]] = []
        raw_added_members: list[dict[str, Any]] = []

        for li, lf in enumerate(leaves):
            side = str(lf.get("id") or ("left" if li == 0 else "right"))
            lprob = lf.get("problem") or {}
            ox = _finite_float(lf.get("originX_m"))
            direction = _finite_float(lf.get("direction"), 1.0)
            ang = _finite_float(angles_map.get(side, 0.0))
            ldesign = asm.get(side) if isinstance(asm, dict) and isinstance(asm.get(side), dict) else {}

            deck_id_set = {str(n["id"]) for n in (lprob.get("deckNodes") or [])}
            anchor_id_set = {str(n["id"]) for n in (lprob.get("anchorNodes") or [])}
            base_nodes = _all_nodes(lprob)
            added_nodes = _safe_added_nodes(ldesign.get("nodes"))
            try:
                rot_base = _rotate_nodes(base_nodes + added_nodes, lprob, ang)
            except Exception:
                rot_base = base_nodes + added_nodes

            for nd in rot_base:
                nid = str(nd["id"])
                wx = ox + direction * _finite_float(nd["x_m"])
                wy = _finite_float(nd["y_m"])
                if nid in anchor_id_set:
                    role = "anchor"
                    anchors_out.append({"id": f"{side}/{nid}", "x_m": wx, "y_m": wy, "leaf": side})
                elif nid in deck_id_set:
                    role = "deck"
                else:
                    role = "added"
                entry = {
                    "id": f"{side}/{nid}",
                    "x_m": wx,
                    "y_m": wy,
                    "role": role,
                    "leaf": side,
                }
                if role == "added":
                    raw_added_nodes.append(entry)
                else:
                    nodes_out.append(entry)

            for sp in lprob.get("supports") or []:
                supports_out.append(
                    {
                        "node": f"{side}/{sp['node']}",
                        "x": bool(sp.get("x")),
                        "y": bool(sp.get("y")),
                        "leaf": side,
                    }
                )

            l_deck_ids = [str(n["id"]) for n in (lprob.get("deckNodes") or [])]
            for m in lprob.get("fixedMembers") or []:
                mid = f"{side}/{m['id']}"
                sr = _finite_float(ratio_map.get(mid, 0.0))
                if m["a"] in l_deck_ids and m["b"] in l_deck_ids:
                    p_idx = min(l_deck_ids.index(m["a"]), l_deck_ids.index(m["b"]))
                    sr = max(sr, _finite_float(ratio_map.get(f"{side}/p{p_idx}", 0.0)))
                fixed_out.append(
                    {
                        "id": mid,
                        "a": f"{side}/{m['a']}",
                        "b": f"{side}/{m['b']}",
                        "profile": str(m.get("profile", "")),
                        "stress_ratio": sr,
                        "leaf": side,
                    }
                )

            for m in _safe_members(ldesign.get("members")):
                mid = f"{side}/{m['id']}"
                raw_added_members.append(
                    {
                        "id": mid,
                        "a": f"{side}/{m['a']}",
                        "b": f"{side}/{m['b']}",
                        "profile": m["profile"],
                        "stress_ratio": _finite_float(ratio_map.get(mid, 0.0)),
                        "leaf": side,
                        "is_hydraulic": False,
                    }
                )

            dm = ldesign.get("mechanism") if isinstance(ldesign, dict) else None
            lmech = lprob.get("mechanism")
            if isinstance(dm, dict) and isinstance(lmech, dict) and isinstance(dm.get("actuator_node"), str):
                hyd_id = f"{side}/hydraulic"
                raw_added_members.append(
                    {
                        "id": hyd_id,
                        "a": f"{side}/{lmech['actuatorAnchor']}",
                        "b": f"{side}/{dm['actuator_node']}",
                        "profile": str(lmech.get("actuatorProfile", "P")),
                        "stress_ratio": _finite_float(ratio_map.get(hyd_id, 0.0)),
                        "leaf": side,
                        "is_hydraulic": True,
                    }
                )

        n_vis = len(raw_added_nodes) if visible_nodes is None else max(0, visible_nodes)
        m_vis = len(raw_added_members) if visible_members is None else max(0, visible_members)
        nodes_out.extend(raw_added_nodes[:n_vis])
        submitted_out.extend(raw_added_members[:m_vis])
    else:
        ang = _finite_float((leaf_angles or {}).get("main", 0.0))
        angles_map = {"main": ang}
        base_nodes = _all_nodes(problem)
        added_nodes = _safe_added_nodes(design.get("nodes") if isinstance(design, dict) else None)
        deck_id_set = {str(n["id"]) for n in deck_nodes}
        anchor_id_set = {str(n["id"]) for n in (problem.get("anchorNodes") or [])}

        if kind == "mechanism" and ang != 0.0 and problem.get("mechanism"):
            try:
                all_rot = _rotate_nodes(base_nodes + added_nodes, problem, ang)
            except Exception:
                all_rot = base_nodes + added_nodes
        else:
            all_rot = base_nodes + added_nodes

        n_base = len(base_nodes)
        for idx, nd in enumerate(all_rot):
            if idx >= n_base and visible_nodes is not None and (idx - n_base) >= visible_nodes:
                continue
            nid = str(nd["id"])
            x_m = _finite_float(nd["x_m"])
            y_m = _finite_float(nd["y_m"])
            if nid in anchor_id_set:
                role = "anchor"
                anchors_out.append({"id": nid, "x_m": x_m, "y_m": y_m, "leaf": None})
            elif nid in deck_id_set:
                role = "deck"
            else:
                role = "added"
            nodes_out.append({"id": nid, "x_m": x_m, "y_m": y_m, "role": role, "leaf": None})

        for sp in problem.get("supports") or []:
            supports_out.append(
                {
                    "node": str(sp["node"]),
                    "x": bool(sp.get("x")),
                    "y": bool(sp.get("y")),
                    "leaf": None,
                }
            )

        deck_ids = [str(n["id"]) for n in deck_nodes]
        for m in problem.get("fixedMembers") or []:
            mid = str(m["id"])
            sr = _finite_float(ratio_map.get(mid, 0.0))
            if m["a"] in deck_ids and m["b"] in deck_ids:
                p_idx = min(deck_ids.index(m["a"]), deck_ids.index(m["b"]))
                sr = max(sr, _finite_float(ratio_map.get(f"p{p_idx}", 0.0)))
            fixed_out.append(
                {
                    "id": mid,
                    "a": str(m["a"]),
                    "b": str(m["b"]),
                    "profile": str(m.get("profile", "")),
                    "stress_ratio": sr,
                    "leaf": None,
                }
            )

        raw_sub: list[dict[str, Any]] = []
        if isinstance(design, dict):
            for m in _safe_members(design.get("members")):
                raw_sub.append(
                    {
                        "id": m["id"],
                        "a": m["a"],
                        "b": m["b"],
                        "profile": m["profile"],
                        "stress_ratio": _finite_float(ratio_map.get(m["id"], 0.0)),
                        "leaf": None,
                        "is_hydraulic": False,
                    }
                )
            dm = design.get("mechanism")
            mech = problem.get("mechanism")
            if isinstance(dm, dict) and isinstance(mech, dict) and isinstance(dm.get("actuator_node"), str):
                raw_sub.append(
                    {
                        "id": "hydraulic",
                        "a": str(mech["actuatorAnchor"]),
                        "b": str(dm["actuator_node"]),
                        "profile": str(mech.get("actuatorProfile", "P")),
                        "stress_ratio": _finite_float(ratio_map.get("hydraulic", 0.0)),
                        "leaf": None,
                        "is_hydraulic": True,
                    }
                )
        m_vis = len(raw_sub) if visible_members is None else max(0, visible_members)
        submitted_out.extend(raw_sub[:m_vis])

    vehicle_positions: list[dict[str, Any]] = []
    if front_m is not None or axle_xs:
        vehicle_positions.append(
            {
                "front_m": _finite_float(front_m),
                "axle_xs": [_finite_float(x) for x in (axle_xs or [])],
            }
        )

    passed = bool(result.passed) if result is not None else False
    valid = bool(result.valid) if result is not None else True
    cost = _finite_float(result.cost if result is not None else 0.0)
    ff_en = translate_first_failure_en(result.first_failure if result is not None else None)
    issues_en = (
        [translate_issue_en(item) for item in result.issues if str(item).strip()]
        if result is not None
        else []
    )

    return {
        "schema_version": 1,
        "game_id": "bridge_lab",
        "state": {
            "kind": kind,
            "span_m": span_m,
            "deck_y": deck_y,
            "water_y": water_y,
            "budget": _finite_float(problem.get("budget")),
            "nodes": nodes_out,
            "fixed_members": fixed_out,
            "submitted_members": submitted_out,
            "supports": supports_out,
            "anchors": anchors_out,
            "keepout_rects": _extract_keepouts(problem),
            "build_bounds": {
                "minX_m": _finite_float(bb.get("minX_m")),
                "maxX_m": _finite_float(bb.get("maxX_m")),
                "minY_m": _finite_float(bb.get("minY_m")),
                "maxY_m": _finite_float(bb.get("maxY_m")),
            },
            "vehicle_positions": vehicle_positions,
            "leaf_angles": angles_map,
            "docks": _extract_docks(problem),
            "passed": passed,
            "valid": valid,
            "cost": cost,
            "first_failure": ff_en,
            "issues": issues_en,
        },
        "meta": {
            "attempts_used": int(attempts_used),
            "max_attempts": int(max_attempts),
            "solved": passed,
            "valid": valid,
            "passed": passed,
            "cost": cost,
            "budget": _finite_float(problem.get("budget")),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle", "phase": "idle"},
    }


def build_bridge_frames(
    problem: dict[str, Any],
    design: dict[str, Any],
    trace: list[dict[str, Any]],
    result: AnalysisResult,
    *,
    attempts_used: int,
    max_attempts: int,
) -> list[dict[str, Any]]:
    """Build concise build-up + load-sweep snapshot frames for replay/web playback."""
    frames: list[dict[str, Any]] = []
    kind = _problem_kind(problem)

    if kind == "assembly":
        asm = design.get("assembly") if isinstance(design, dict) else {}
        if isinstance(asm, dict):
            left = asm.get("left") if isinstance(asm.get("left"), dict) else {}
            right = asm.get("right") if isinstance(asm.get("right"), dict) else {}
            n_nodes = len(_safe_added_nodes(left.get("nodes"))) + len(
                _safe_added_nodes(right.get("nodes"))
            )
            n_members = len(_safe_members(left.get("members"))) + len(
                _safe_members(right.get("members"))
            )
        else:
            n_nodes, n_members = 0, 0
    else:
        n_nodes = len(_safe_added_nodes(design.get("nodes") if isinstance(design, dict) else None))
        n_members = len(_safe_members(design.get("members") if isinstance(design, dict) else None))

    if n_nodes > 0:
        frames.append(
            build_bridge_snapshot(
                problem,
                design=design,
                result=result,
                attempts_used=attempts_used,
                max_attempts=max_attempts,
                visible_nodes=n_nodes,
                visible_members=0,
                anim_hint={
                    "type": "build",
                    "phase": "build_nodes",
                    "front_m": None,
                    "max_ratio": 0.0,
                    "worst_kind": None,
                    "worst_id": None,
                },
            )
        )

    if n_members > 0:
        chunk = max(1, math.ceil(n_members / MAX_BUILD_FRAMES))
        for k in range(chunk, n_members + chunk, chunk):
            vis_m = min(k, n_members)
            frames.append(
                build_bridge_snapshot(
                    problem,
                    design=design,
                    result=result,
                    attempts_used=attempts_used,
                    max_attempts=max_attempts,
                    visible_nodes=n_nodes,
                    visible_members=vis_m,
                    anim_hint={
                        "type": "build",
                        "phase": "build_members",
                        "front_m": None,
                        "max_ratio": 0.0,
                        "worst_kind": None,
                        "worst_id": None,
                    },
                )
            )
            if vis_m == n_members:
                break

    if not result.valid or not trace:
        frames.append(
            build_bridge_snapshot(
                problem,
                design=design,
                result=result,
                attempts_used=attempts_used,
                max_attempts=max_attempts,
                anim_hint={
                    "type": "fail",
                    "phase": "verdict",
                    "front_m": None,
                    "max_ratio": 0.0,
                    "worst_kind": None,
                    "worst_id": None,
                },
            )
        )
        return frames

    ff = result.first_failure
    last = min(int(ff["frame"]), len(trace) - 1) if ff and "frame" in ff else len(trace) - 1
    stride = max(1, math.ceil((last + 1) / MAX_SWEEP_FRAMES))
    idxs = sorted(set(range(0, last + 1, stride)) | {last})

    mech_angles = (
        _reconstruct_mechanism_angles(problem, design, last + 1) if kind == "mechanism" else []
    )
    asm_angles = (
        _reconstruct_assembly_angles(problem, design, last + 1) if kind == "assembly" else []
    )

    for i in idxs:
        fr = trace[i]
        worst = fr.get("worst") or {}
        if kind == "mechanism":
            angs: dict[str, float] | None = {"main": mech_angles[i]}
        elif kind == "assembly":
            a_l, a_r = asm_angles[i]
            angs = {"left": a_l, "right": a_r}
        else:
            angs = {"main": 0.0}

        is_final = i == last
        frames.append(
            build_bridge_snapshot(
                problem,
                design=design,
                result=result,
                attempts_used=attempts_used,
                max_attempts=max_attempts,
                ratios=fr.get("ratios") or {},
                front_m=_finite_float(fr.get("front_m")),
                axle_xs=[_finite_float(x) for x in (fr.get("axle_xs") or [])],
                leaf_angles=angs,
                anim_hint={
                    "type": ("pass" if result.passed else "fail") if is_final else "load_sweep",
                    "phase": "verdict" if is_final else "sweep",
                    "front_m": _finite_float(fr.get("front_m")),
                    "max_ratio": _finite_float(worst.get("ratio", 0.0)),
                    "worst_kind": worst.get("kind"),
                    "worst_id": worst.get("id"),
                },
            )
        )

    return frames


def bridge_to_rich(
    problem: dict[str, Any],
    *,
    design: dict[str, Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
    result: AnalysisResult | None = None,
    attempts_used: int = 0,
    max_attempts: int = 2,
    width: int = 68,
    height: int = 16,
) -> Group:
    """Render an English Rich Group showing the bridge geometry and current status."""
    safe_design = design
    if isinstance(design, dict):
        safe_design = copy.deepcopy(design)
        if "nodes" in safe_design:
            safe_design["nodes"] = _safe_added_nodes(safe_design.get("nodes"))
        if "members" in safe_design:
            safe_design["members"] = _safe_members(safe_design.get("members"))
        if isinstance(safe_design.get("assembly"), dict):
            asm = safe_design["assembly"]
            for side in ("left", "right"):
                sub = asm.get(side)
                if isinstance(sub, dict):
                    sub["nodes"] = _safe_added_nodes(sub.get("nodes"))
                    sub["members"] = _safe_members(sub.get("members"))
                else:
                    asm[side] = {"nodes": [], "members": []}

    sc = _Scene(problem, safe_design, width, height)
    n_nodes = len(sc.new_nodes)
    n_members = len(sc.new_members)

    ratios: dict[str, float] | None = None
    axle_xs: list[float] | None = None
    bad = False
    if trace:
        ff = result.first_failure if result else None
        idx = min(int(ff["frame"]), len(trace) - 1) if ff and "frame" in ff else len(trace) - 1
        fr = trace[idx]
        ratios = fr.get("ratios")
        axle_xs = fr.get("axle_xs")
        bad = bool(ff)

    body = _render(sc, n_nodes, n_members, ratios=ratios, axle_xs=axle_xs, bad=bad)
    title = _translate_label(str(problem.get("title", "Bridge Lab")))
    kind = _problem_kind(problem)
    span_m = _finite_float(problem.get("span_m"))
    budget = _finite_float(problem.get("budget"))

    if result is None:
        status = Text(
            f"{title} ({kind}) | Span: {span_m:g}m | Budget: {budget:g} | Attempts: {attempts_used}/{max_attempts}",
            style="bold cyan",
        )
    elif result.passed:
        status = Text(
            f"PASSED: {title} | Cost: {_finite_float(result.cost):.2f} / {budget:g}",
            style="bold green",
        )
    else:
        summary = format_feedback_en(result, problem).splitlines()[0]
        status = Text(
            f"{summary} | Attempts: {attempts_used}/{max_attempts}",
            style="bold red",
        )

    legend = Text("Stress ratio: ")
    for label, st in (
        ("<=0.5", "green"),
        ("<=0.85", "yellow"),
        ("<=1.0", "dark_orange"),
        (">1.0 FAIL", "bold red"),
    ):
        legend.append("■ ", style=st)
        legend.append(label + "  ")
    return Group(body, status, legend)


def bridge_to_ascii(
    problem: dict[str, Any],
    *,
    design: dict[str, Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
    result: AnalysisResult | None = None,
    attempts_used: int = 0,
    max_attempts: int = 2,
) -> str:
    """Render plain ASCII representation of the bridge and status line."""
    grp = bridge_to_rich(
        problem,
        design=design,
        trace=trace,
        result=result,
        attempts_used=attempts_used,
        max_attempts=max_attempts,
    )
    parts: list[str] = []
    for item in grp.renderables:
        if isinstance(item, Text):
            parts.append(item.plain.rstrip("\n"))
        else:
            parts.append(str(item))
    return "\n".join(parts)
