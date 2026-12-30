"""Bridge-Lab FEM engine – 1:1 Python port of the reference JS engine (Uz/Wz/Gz/Kz/qz/rB/dB/fB/pB).

All units SI: m, N, Pa, kg.  +x right, +y up.  All joints are pinned.
Uses scaled Cholesky factorization (matching JS `Kz`) with numpy acceleration
when available and a pure-Python fallback otherwise.
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional runtime fallback
    np = None  # type: ignore[assignment]

# Tolerance matching JS `Iz` / `Jz` / `iB`
_IZ = 1e-8

_NODE_ID_RE = re.compile(r"^N[1-9]\d{0,2}$")
_MEMBER_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
_HYDRAULIC_ID = "hydraulic"


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------

@dataclass
class AnalysisResult:
    passed: bool
    valid: bool
    first_failure: dict | None  # None if passed; dict with frame/front_m/limit if failed
    cost: float
    issues: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Geometry & schema helpers (JS: Lz/Rz/zz/Bz/Vz/Hz/Zz/Qz)
# ---------------------------------------------------------------------------

def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_integer_number(v: Any) -> bool:
    return _is_finite_number(v) and float(v).is_integer()


def _keys_allowed(obj: dict, allowed: tuple[str, ...] | list[str]) -> bool:
    return all(k in allowed for k in obj.keys())


def _coord_key(x: float, y: float) -> tuple[float, float]:
    """Numeric coordinate key matching JS numeric stringification (3 === 3.0)."""
    return (round(float(x), 8), round(float(y), 8))


def _dist(a: dict, b: dict) -> float:
    """Euclidean distance between two node dicts. JS: zz."""
    return math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"])


def _cross2(a: dict, b: dict, c: dict) -> float:
    """2D signed cross product (b-a) × (c-a). JS: Bz / Yz."""
    return (b["x_m"] - a["x_m"]) * (c["y_m"] - a["y_m"]) - \
           (b["y_m"] - a["y_m"]) * (c["x_m"] - a["x_m"])


def _point_on_open_segment(p: dict, a: dict, b: dict) -> bool:
    """True if p lies strictly inside open segment a-b. JS: Vz."""
    return (
        abs(_cross2(a, b, p)) < _IZ
        and (p["x_m"] - a["x_m"]) * (p["x_m"] - b["x_m"])
        + (p["y_m"] - a["y_m"]) * (p["y_m"] - b["y_m"]) < -1e-8
    )


def _point_on_closed_segment(a: dict, b: dict, p: dict) -> bool:
    """True if p lies on closed segment a-b. JS: Xz."""
    return (
        abs(_cross2(a, b, p)) < _IZ
        and (p["x_m"] - a["x_m"]) * (p["x_m"] - b["x_m"])
        + (p["y_m"] - a["y_m"]) * (p["y_m"] - b["y_m"]) <= _IZ
    )


def _segment_intersects_rect(a: dict, b: dict, rect: dict) -> bool:
    """Strict interior Liang-Barsky segment-vs-AABB test. JS: Hz.

    Also handles point-in-rect when a == b (returns True iff strictly inside).
    """
    r, i = 0.0, 1.0
    ax, ay = float(a["x_m"]), float(a["y_m"])
    bx, by = float(b["x_m"]), float(b["y_m"])
    for p0, dp, lo, hi in (
        (ax, bx - ax, float(rect["minX_m"]), float(rect["maxX_m"])),
        (ay, by - ay, float(rect["minY_m"]), float(rect["maxY_m"])),
    ):
        if abs(dp) < _IZ:
            if p0 <= lo + _IZ or p0 >= hi - _IZ:
                return False
        else:
            t1 = (lo - p0) / dp
            t2 = (hi - p0) / dp
            r = max(r, min(t1, t2))
            i = min(i, max(t1, t2))
    return (i - r) > _IZ


def _segments_interfere(
    a1: dict, b1: dict, a2: dict, b2: dict, allowed_touch_ids: list[str] | tuple[str, ...] = ()
) -> bool:
    """True if segments (a1,b1) and (a2,b2) cross or touch outside allowed shared endpoints. JS: Zz."""
    shared = None
    for p in (a1, b1):
        for q in (a2, b2):
            if (
                p.get("id") == q.get("id")
                or (p.get("id") in allowed_touch_ids and q.get("id") in allowed_touch_ids)
            ) and _dist(p, q) < 1e-7:
                shared = p
                break
        if shared is not None:
            break

    if (
        _cross2(a1, b1, a2) * _cross2(a1, b1, b2) < -1e-8
        and _cross2(a2, b2, a1) * _cross2(a2, b2, b1) < -1e-8
    ):
        return True

    for s0, s1, pt in ((a1, b1, a2), (a1, b1, b2), (a2, b2, a1), (a2, b2, b1)):
        if _point_on_closed_segment(s0, s1, pt) and not (shared is not None and _dist(shared, pt) < 1e-7):
            return True
    return False


def _all_nodes(problem: dict) -> list[dict]:
    """Deck nodes + anchorNodes (if any). JS: Sz."""
    return list(problem["deckNodes"]) + list(problem.get("anchorNodes") or [])


def _build_bounds(problem: dict) -> dict:
    """JS: Cz."""
    if problem.get("buildBounds"):
        return problem["buildBounds"]
    return {
        "minX_m": 0.0,
        "maxX_m": float(problem["span_m"]),
        "minY_m": -float(problem.get("depth_m", 4.0)),
        "maxY_m": float(problem.get("depth_m", 4.0)),
    }


def _critical_angles(
    start_deg: float,
    end_deg: float,
    step_deg: float,
    nodes_at_angle,
    members: list[dict],
    prefix: str,
) -> list[float]:
    """Sample step angles + analytic member-collinearity crossing angles + midpoints. JS: Qz."""
    angles: set[float] = {float(start_deg), float(end_deg)}
    lo, hi = min(start_deg, end_deg), max(start_deg, end_deg)
    step = max(abs(float(step_deg)), 1e-6)
    cur = lo + step
    while cur < hi:
        angles.add(round(cur, 9))
        cur += step

    maps = [{nd["id"]: nd for nd in nodes_at_angle(a)} for a in (0.0, 90.0, 180.0)]
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            mi, mj = members[i], members[j]
            if not any(nid.startswith(prefix) for nid in (mi["a"], mi["b"], mj["a"], mj["b"])):
                continue
            for p0, p1, p2 in (
                (mi["a"], mi["b"], mj["a"]),
                (mi["a"], mi["b"], mj["b"]),
                (mj["a"], mj["b"], mi["a"]),
                (mj["a"], mj["b"], mi["b"]),
            ):
                vals = [_cross2(mp[p0], mp[p1], mp[p2]) for mp in maps]
                c0 = 0.5 * (vals[0] + vals[2])
                ca = 0.5 * (vals[0] - vals[2])
                cb = vals[1] - c0
                amp = math.hypot(ca, cb)
                if amp < 1e-9 or abs(c0) > amp + 1e-8:
                    continue
                phi = math.atan2(cb, ca)
                delta = math.acos(max(-1.0, min(1.0, -c0 / amp)))
                for sgn in (-1, 1):
                    for k in (-1, 0, 1):
                        deg = (phi + sgn * delta + 2.0 * k * math.pi) * 180.0 / math.pi
                        if lo + 1e-8 < deg < hi - 1e-8:
                            angles.add(deg)

    ordered = sorted(angles)
    for idx in range(1, len(ordered)):
        if ordered[idx] - ordered[idx - 1] > 1e-7:
            angles.add(0.5 * (ordered[idx] + ordered[idx - 1]))
    return sorted(angles, reverse=(start_deg > end_deg))


# ---------------------------------------------------------------------------
# validate_design  (JS: Uz)
# ---------------------------------------------------------------------------

def _validate_single_uz(design: dict, problem: dict) -> dict:
    """Core single-structure validation matching JS `Uz`."""
    issues: list[dict] = []

    def add_issue(code: str, message: str, ids: list[str] | None = None) -> None:
        item: dict[str, Any] = {"code": code, "message": message}
        if ids:
            item["ids"] = ids
        issues.append(item)

    if (
        not isinstance(design, dict)
        or not _keys_allowed(design, ("nodes", "members"))
        or not isinstance(design.get("nodes"), list)
        or not isinstance(design.get("members"), list)
    ):
        return {
            "issues": [{"code": "schema", "message": "设计必须仅包含 nodes 与 members 两个数组。"}],
            "cost": None,
        }

    if len(design["nodes"]) > problem["maxNodes"] or len(design["members"]) > problem["maxMembers"]:
        return {
            "issues": [{"code": "size", "message": "节点或杆件数量超过题设上限。"}],
            "cost": None,
        }

    base_nodes = _all_nodes(problem)
    bb = _build_bounds(problem)
    node_map: dict[str, dict] = {n["id"]: n for n in base_nodes}
    seen_coords: set[tuple[float, float]] = {_coord_key(n["x_m"], n["y_m"]) for n in base_nodes}
    no_build_zones = problem.get("noBuildZones") or []

    for raw in design["nodes"]:
        if (
            not isinstance(raw, dict)
            or not _keys_allowed(raw, ("id", "x_m", "y_m"))
            or not isinstance(raw.get("id"), str)
            or not _NODE_ID_RE.match(raw["id"])
            or not _is_finite_number(raw.get("x_m"))
            or not _is_finite_number(raw.get("y_m"))
        ):
            add_issue("node_schema", "新增节点须使用 N1 至 N999 编号及有限数值 x_m、y_m。")
            continue
        n = raw
        if n["id"] in node_map:
            add_issue("duplicate_node", "节点编号重复。", [n["id"]])
        if (
            n["x_m"] < bb["minX_m"]
            or n["x_m"] > bb["maxX_m"]
            or n["y_m"] < bb["minY_m"]
            or n["y_m"] > bb["maxY_m"]
        ):
            add_issue("bounds", "新增节点越过施工区域。", [n["id"]])
        g = problem["grid_m"]
        if (
            abs(n["x_m"] / g - round(n["x_m"] / g)) > _IZ
            or abs(n["y_m"] / g - round(n["y_m"] / g)) > _IZ
        ):
            add_issue("grid", f"坐标必须落在 {g} m 网格。", [n["id"]])
        for zone in no_build_zones:
            if _segment_intersects_rect(n, n, zone):
                add_issue("clearance_node", f"节点进入禁建区：{zone.get('label', zone.get('id', ''))}。", [n["id"], zone.get("id", "")])
        ck = _coord_key(n["x_m"], n["y_m"])
        if ck in seen_coords:
            add_issue("coincident_node", "两个节点不能重合。", [n["id"]])
        seen_coords.add(ck)
        node_map[n["id"]] = n

    if issues:
        return {"issues": issues, "cost": None}

    all_members = list(problem["fixedMembers"])
    seen_member_ids: set[str] = {m["id"] for m in all_members}
    seen_member_pairs: set[str] = {"/".join(sorted([m["a"], m["b"]])) for m in all_members}
    build_profiles: list[str] = list(problem["buildProfiles"])

    for raw in design["members"]:
        if (
            not isinstance(raw, dict)
            or not _keys_allowed(raw, ("id", "a", "b", "profile"))
            or not isinstance(raw.get("id"), str)
            or not _MEMBER_ID_RE.match(raw["id"])
            or not isinstance(raw.get("a"), str)
            or not isinstance(raw.get("b"), str)
            or not isinstance(raw.get("profile"), str)
        ):
            add_issue("member_schema", "杆件须仅含 id、a、b、profile，编号最多 32 个字母数字或下划线。")
            continue
        m = raw
        if m["id"] in seen_member_ids:
            add_issue("duplicate_member_id", "杆件编号重复或覆盖固定弦杆。", [m["id"]])
        seen_member_ids.add(m["id"])
        if m["profile"] not in build_profiles:
            add_issue("profile", f"新增杆件只能选择 {' 或 '.join(build_profiles)}。", [m["id"]])
        na, nb = node_map.get(m["a"]), node_map.get(m["b"])
        if na is None or nb is None:
            add_issue("unknown_node", "杆件引用了不存在的节点。", [m["id"]])
            continue
        length = _dist(na, nb)
        if length < _IZ:
            add_issue("zero_length", "杆件两端必须不同。", [m["id"]])
        if length > problem["maxMemberLength_m"] + _IZ:
            add_issue("length", f"杆件长度超过 {problem['maxMemberLength_m']} m。", [m["id"]])
        for zone in no_build_zones:
            if _segment_intersects_rect(na, nb, zone):
                add_issue("clearance_member", f"杆件穿入禁建区：{zone.get('label', zone.get('id', ''))}。", [m["id"], zone.get("id", "")])
        pair = "/".join(sorted([m["a"], m["b"]]))
        if pair in seen_member_pairs:
            add_issue("duplicate_member", "同一对节点只能连接一根杆件。", [m["id"]])
        seen_member_pairs.add(pair)
        all_members.append(m)

    if issues:
        return {"issues": issues, "cost": None}

    for profile_id, limit_m in (problem.get("profileLimits_m") or {}).items():
        total = sum(
            _dist(node_map[m["a"]], node_map[m["b"]])
            for m in design["members"]
            if m["profile"] == profile_id
        )
        if total > limit_m + _IZ:
            add_issue("material_limit", f"{profile_id} 新增杆件用长 {total:.3f} m，超过配额 {limit_m} m。", [profile_id])

    for m in all_members:
        for n in node_map.values():
            if n["id"] in (m["a"], m["b"]):
                continue
            if _point_on_open_segment(n, node_map[m["a"]], node_map[m["b"]]):
                add_issue("node_on_member", "杆件穿过未作为端点连接的节点。", [m["id"], n["id"]])

    for i, mi in enumerate(all_members):
        for mj in all_members[i + 1:]:
            if mi["a"] in (mj["a"], mj["b"]) or mi["b"] in (mj["a"], mj["b"]):
                continue
            ai, bi = node_map[mi["a"]], node_map[mi["b"]]
            aj, bj = node_map[mj["a"]], node_map[mj["b"]]
            if _cross2(ai, bi, aj) * _cross2(ai, bi, bj) < -1e-8 and \
               _cross2(aj, bj, ai) * _cross2(aj, bj, bi) < -1e-8:
                add_issue("crossing", "杆件在没有公共节点的位置相交。", [mi["id"], mj["id"]])

    adj: dict[str, list[str]] = {nid: [] for nid in node_map}
    for m in all_members:
        adj[m["a"]].append(m["b"])
        adj[m["b"]].append(m["a"])
    start = problem["deckNodes"][0]["id"]
    reachable: set[str] = set()
    queue = [start]
    qi = 0
    while qi < len(queue):
        nid = queue[qi]
        qi += 1
        if nid in reachable:
            continue
        reachable.add(nid)
        queue.extend(adj.get(nid, []))

    anchor_ids = {n["id"] for n in (problem.get("anchorNodes") or [])}
    base_ids = {n["id"] for n in base_nodes}
    for n in node_map.values():
        if n["id"] not in reachable and n["id"] not in anchor_ids:
            add_issue("disconnected", "节点未接入承重结构。", [n["id"]])
        if n["id"] not in base_ids:
            neighbors = adj.get(n["id"], [])
            if len(neighbors) < 3 or not any(
                abs(_cross2(n, node_map[neighbors[0]], node_map[nb])) > _IZ
                for nb in neighbors
            ):
                add_issue("unbraced_node", "新增节点至少需要三根杆件，且不能全部共线。", [n["id"]])

    cost = (
        problem["span_m"] * problem["deck"]["price_per_m"]
        + sum(
            _dist(node_map[m["a"]], node_map[m["b"]]) * problem["profiles"][m["profile"]]["price_per_m"]
            for m in all_members
        )
    )
    if cost > problem["budget"] + _IZ:
        add_issue("budget", "总成本超过公开预算。")

    result: dict[str, Any] = {"issues": issues, "cost": float(cost)}
    if not issues:
        result["design"] = copy.deepcopy(design)
    return result


def validate_design(design: dict, problem: dict) -> dict:
    """Validate a design for any bridge-lab level type (static/damage/load-cases/mechanism/assembly)."""
    if (problem.get("advanced") or {}).get("kind") == "assembly":
        res = _analyze_assembly_internal(design, problem, validate_only=True)
        out: dict[str, Any] = {
            "issues": [x["message"] if isinstance(x, dict) else str(x) for x in res["issues"]],
            "cost": res["cost"],
        }
        if res["valid"]:
            out["design"] = copy.deepcopy(design)
        return out

    if problem.get("mechanism"):
        res = _run_mechanism_stages(design, problem, float(problem["mechanism"].get("angleStep_deg", 1)), [])
        out = {
            "issues": [x["message"] if isinstance(x, dict) else str(x) for x in res["issues"]],
            "cost": res["cost"],
        }
        if res["valid"]:
            out["design"] = copy.deepcopy(design)
        return out

    uz = _validate_single_uz(design, problem)
    out = {
        "issues": [x["message"] if isinstance(x, dict) else str(x) for x in uz["issues"]],
        "cost": uz["cost"],
    }
    if uz.get("design") is not None:
        out["design"] = uz["design"]
    return out


# ---------------------------------------------------------------------------
# build_solver  (JS: Kz – diagonal-scaled Cholesky factorized once per pose)
# ---------------------------------------------------------------------------

def _cholesky_factor(d_mat: list[list[float]], use_numpy: bool = True):
    """Factorize symmetric positive-definite scaled matrix D = L @ L.T.

    Raises RuntimeError if singular or near-mechanism (pivot < 1e-10, matching JS Kz).
    """
    m = len(d_mat)
    if m == 0:
        return []
    if use_numpy and np is not None:
        d_arr = np.asarray(d_mat, dtype=float)
        try:
            L = np.linalg.cholesky(d_arr)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("约束后刚度矩阵奇异或接近机构，无法可靠验算。") from exc
        diag = np.diag(L)
        if not np.all(np.isfinite(L)) or np.any(diag * diag < 1e-10):
            raise RuntimeError("约束后刚度矩阵奇异或接近机构，无法可靠验算。")
        return L

    L_py = [[0.0] * m for _ in range(m)]
    for i in range(m):
        row_i = L_py[i]
        d_row = d_mat[i]
        for j in range(i + 1):
            s = d_row[j]
            row_j = L_py[j]
            for k in range(j):
                s -= row_i[k] * row_j[k]
            if i == j:
                if not math.isfinite(s) or s < 1e-10:
                    raise RuntimeError("约束后刚度矩阵奇异或接近机构，无法可靠验算。")
                row_i[j] = math.sqrt(s)
            else:
                row_i[j] = s / row_j[j]
    return L_py


def _cholesky_solve(L: Any, b_scaled: list[float]) -> list[float]:
    m = len(b_scaled)
    if m == 0:
        return []
    if np is not None and isinstance(L, np.ndarray):
        # Forward/backward triangular solve
        y = np.linalg.solve(L, np.asarray(b_scaled, dtype=float))
        x = np.linalg.solve(L.T, y)
        return [float(v) for v in x]

    y_py = [0.0] * m
    for i in range(m):
        s = b_scaled[i]
        row_i = L[i]
        for k in range(i):
            s -= row_i[k] * y_py[k]
        y_py[i] = s / row_i[i]
    x_py = [0.0] * m
    for i in range(m - 1, -1, -1):
        s = y_py[i]
        for k in range(i + 1, m):
            s -= L[k][i] * x_py[k]
        x_py[i] = s / L[i][i]
    return x_py


def build_solver(
    nodes: list[dict],
    members: list[dict],
    profiles: dict,
    supports: list[dict],
    *,
    use_numpy: bool = True,
):
    """Assemble global stiffness matrix K (2n×2n) and factorize once (JS: Kz)."""
    idx = {n["id"]: i for i, n in enumerate(nodes)}
    n = len(nodes)
    size = 2 * n
    K: list[list[float]] = [[0.0] * size for _ in range(size)]
    member_info = []
    for m in members:
        ia, ib = idx[m["a"]], idx[m["b"]]
        a, b = nodes[ia], nodes[ib]
        l = _dist(a, b)
        if l < _IZ:
            raise RuntimeError(f"存在零长度杆件: {m['id']}")
        ux = (b["x_m"] - a["x_m"]) / l
        uy = (b["y_m"] - a["y_m"]) / l
        vec = (-ux, -uy, ux, uy)
        dofs = (2 * ia, 2 * ia + 1, 2 * ib, 2 * ib + 1)
        prof = profiles[m["profile"]]
        k = prof["E_Pa"] * prof["A_m2"] / l
        for r in range(4):
            dr = dofs[r]
            kr = k * vec[r]
            row_dr = K[dr]
            for c in range(4):
                row_dr[dofs[c]] += kr * vec[c]
        member_info.append({"dofs": dofs, "vec": vec, "k": k})

    constrained: set[int] = set()
    for s in supports:
        if s["node"] not in idx:
            continue
        si = idx[s["node"]]
        if s.get("x"):
            constrained.add(2 * si)
        if s.get("y"):
            constrained.add(2 * si + 1)

    free_dofs = [i for i in range(size) if i not in constrained]
    scales: list[float] = []
    for dof in free_dofs:
        diag_val = K[dof][dof]
        if not math.isfinite(diag_val) or diag_val <= 0.0:
            raise RuntimeError("结构存在没有刚度的自由方向。")
        scales.append(math.sqrt(diag_val))

    m_free = len(free_dofs)
    d_mat = [
        [K[free_dofs[i]][free_dofs[j]] / (scales[i] * scales[j]) for j in range(m_free)]
        for i in range(m_free)
    ]
    L = _cholesky_factor(d_mat, use_numpy=use_numpy)
    K_np = np.asarray(K, dtype=float) if (use_numpy and np is not None) else None
    support_nodes = {s["node"] for s in supports}

    def solve(f_full_in: list[float]) -> dict:
        f_full = [float(v) for v in f_full_in]
        b_scaled = [f_full[free_dofs[i]] / scales[i] for i in range(m_free)]
        x_scaled = _cholesky_solve(L, b_scaled)
        u = [0.0] * size
        for i, dof in enumerate(free_dofs):
            u[dof] = x_scaled[i] / scales[i]

        if K_np is not None:
            residual_vec = (K_np @ np.asarray(u, dtype=float) - np.asarray(f_full, dtype=float)).tolist()
        else:
            residual_vec = [
                sum(K[r][c] * u[c] for c in range(size)) - f_full[r]
                for r in range(size)
            ]

        f_norm = max(1.0, max((abs(v) for v in f_full), default=0.0))
        residual = max((abs(residual_vec[dof]) for dof in free_dofs), default=0.0) / f_norm
        if not math.isfinite(residual) or residual > 1e-7:
            raise RuntimeError("线性求解残差超过阈值，无法可靠验算。")

        axial = [
            mi["k"] * sum(mi["vec"][j] * u[mi["dofs"][j]] for j in range(4))
            for mi in member_info
        ]

        reactions = []
        for i, node in enumerate(nodes):
            fx = float(residual_vec[2 * i]) if (2 * i) in constrained else 0.0
            fy = float(residual_vec[2 * i + 1]) if (2 * i + 1) in constrained else 0.0
            reactions.append({"id": node["id"], "fx_N": fx, "fy_N": fy})

        sum_fx = 0.0
        sum_fy = 0.0
        sum_m = 0.0
        scale_f = 1.0
        scale_m = 1.0
        for i, node in enumerate(nodes):
            fx = f_full[2 * i] + reactions[i]["fx_N"]
            fy = f_full[2 * i + 1] + reactions[i]["fy_N"]
            sum_fx += fx
            sum_fy += fy
            sum_m += node["x_m"] * fy - node["y_m"] * fx
            scale_f += abs(f_full[2 * i]) + abs(f_full[2 * i + 1])
            scale_m += abs(node["x_m"] * f_full[2 * i + 1]) + abs(node["y_m"] * f_full[2 * i])
        eq = max(abs(sum_fx) / scale_f, abs(sum_fy) / scale_f, abs(sum_m) / scale_m)
        if not math.isfinite(eq) or eq > 1e-7:
            raise RuntimeError("整体力与力矩平衡误差超过阈值。")

        return {
            "u": u,
            "axial": axial,
            "reactions": [r for r in reactions if r["id"] in support_nodes],
            "residual": residual,
            "equilibriumError": float(eq),
        }

    return solve


# ---------------------------------------------------------------------------
# compute_euler_lengths  (JS: Wz)
# ---------------------------------------------------------------------------

def compute_euler_lengths(nodes: list[dict], members: list[dict], problem: dict) -> list[dict]:
    """For each member, find its collinear chain and Euler buckling load. JS: Wz."""
    nmap = {n["id"]: n for n in nodes}
    results = []
    for m in members:
        a, b = nmap[m["a"]], nmap[m["b"]]
        coll = [
            mm for mm in members
            if abs(_cross2(a, b, nmap[mm["a"]])) < _IZ
            and abs(_cross2(a, b, nmap[mm["b"]])) < _IZ
        ]
        chain_nodes: set[str] = {m["a"], m["b"]}
        growing = True
        while growing:
            growing = False
            for mm in coll:
                if mm["a"] in chain_nodes or mm["b"] in chain_nodes:
                    for endpoint in (mm["a"], mm["b"]):
                        if endpoint not in chain_nodes:
                            chain_nodes.add(endpoint)
                            growing = True
        chain_members = [
            mm for mm in coll
            if mm["a"] in chain_nodes and mm["b"] in chain_nodes
        ]
        total_length = sum(_dist(nmap[mm["a"]], nmap[mm["b"]]) for mm in chain_members)
        min_ei = min(
            problem["profiles"][mm["profile"]]["E_Pa"]
            * problem["profiles"][mm["profile"]]["I_m4"]
            for mm in chain_members
        )
        euler_n = math.pi ** 2 * min_ei / total_length ** 2
        results.append({"length_m": total_length, "euler_N": euler_n})
    return results


# ---------------------------------------------------------------------------
# beam_analysis  (JS: Gz)
# ---------------------------------------------------------------------------

def beam_analysis(
    span: float,
    EI: float,
    w: float,
    point_loads: list[dict],
    dy0: float = 0.0,
    dy1: float = 0.0,
) -> dict:
    """Simply supported beam with UDL w, point loads, end settlements dy0/dy1. JS: Gz."""
    interior = [p for p in point_loads if p["x_m"] > 1e-9 and p["x_m"] < span - 1e-9]
    R_left = w * span / 2.0 + sum(p["force_N"] * (span - p["x_m"]) / span for p in interior)

    def deflection(x: float) -> float:
        s = -(dy0 + (dy1 - dy0) * x / span)
        s += w * x * (span ** 3 - 2 * span * x ** 2 + x ** 3) / (24 * EI)
        for p in interior:
            px, a = p["x_m"], span - p["x_m"]
            if x <= px:
                s += p["force_N"] * a * x * (span ** 2 - a ** 2 - x ** 2) / (6 * span * EI)
            else:
                s += p["force_N"] * px * (span - x) * (span ** 2 - px ** 2 - (span - x) ** 2) / (6 * span * EI)
        return s

    def slope(x: float) -> float:
        s = -(dy1 - dy0) / span
        s += w * (span ** 3 - 6 * span * x ** 2 + 4 * x ** 3) / (24 * EI)
        for p in interior:
            px, a = p["x_m"], span - p["x_m"]
            if x <= px:
                s += p["force_N"] * a * (span ** 2 - a ** 2 - 3 * x ** 2) / (6 * span * EI)
            else:
                s += -p["force_N"] * px * (span ** 2 - px ** 2 - 3 * (span - x) ** 2) / (6 * span * EI)
        return s

    def moment(x: float) -> float:
        s = R_left * x - w * x ** 2 / 2.0
        for p in interior:
            s -= p["force_N"] * max(0.0, x - p["x_m"])
        return s

    samples = sorted(set([0.0, span] + [p["x_m"] for p in interior]))
    max_moment = 0.0
    max_shear = 0.0
    for x in samples:
        V_left = R_left - w * x - sum(p["force_N"] for p in interior if p["x_m"] < x)
        V_right = R_left - w * x - sum(p["force_N"] for p in interior if p["x_m"] <= x)
        max_shear = max(max_shear, abs(V_left), abs(V_right))
        max_moment = max(max_moment, abs(moment(x)))

    if w > 0:
        for i in range(len(samples) - 1):
            x0, x1 = samples[i], samples[i + 1]
            xm = (R_left - sum(p["force_N"] for p in interior if p["x_m"] <= x0)) / w
            if x0 < xm < x1:
                max_moment = max(max_moment, abs(moment(xm)))

    if slope(0.0) <= 0:
        peak_x = 0.0
    elif slope(span) >= 0:
        peak_x = span
    else:
        lo, hi = 0.0, span
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if slope(mid) > 0:
                lo = mid
            else:
                hi = mid
        peak_x = 0.5 * (lo + hi)

    return {
        "deflection": deflection,
        "maxDeflection": max(deflection(0.0), deflection(span), deflection(peak_x)),
        "peakX": peak_x,
        "maxMoment": max_moment,
        "maxShear": max_shear,
    }


# ---------------------------------------------------------------------------
# _sample_positions  (JS: Fz)
# ---------------------------------------------------------------------------

def _sample_positions(problem: dict, step_override: float | None = None) -> list[float]:
    """Generate sorted vehicle front positions for the load sweep. JS: Fz."""
    step = step_override if step_override is not None else problem.get("sampleStep_m", 0.1)
    if not _is_finite_number(step) or step < 0.01 or step > 1.0:
        raise ValueError("sample step must be 0.01~1.0m")
    max_offset = max((ax["offset_m"] for ax in problem["axles"]), default=0.0)
    end = problem.get("vehicleStop_m") or problem["span_m"] + max_offset

    positions: set[float] = {0.0, float(end)}
    i = 0
    while i * step < end:
        positions.add(round(i * step, 8))
        i += 1

    side = problem.get("nodeSideOffset_m")
    for dn in problem["deckNodes"]:
        for ax in problem["axles"]:
            pos = dn["x_m"] + ax["offset_m"]
            if 0.0 <= pos <= end:
                positions.add(pos)
                if side:
                    for sign in (-1, 1):
                        p2 = round(pos + sign * side, 8)
                        if 0.0 <= p2 <= end:
                            positions.add(p2)

    return sorted(positions)


# ---------------------------------------------------------------------------
# Static / single-case solver  (JS: qz)
# ---------------------------------------------------------------------------

def _run_qz(
    design: dict,
    problem: dict,
    step_override: float | None = None,
    validation: dict | None = None,
    trace: list | None = None,
) -> dict:
    """Port of JS `qz`."""
    val = validation if validation is not None else _validate_single_uz(design, problem)
    out: dict[str, Any] = {
        "valid": bool(val.get("design")),
        "stable": False,
        "passed": False,
        "cost": val["cost"],
        "issues": list(val["issues"]),
        "frames_count": 0,
        "first_failure": None,
    }
    if not val.get("design"):
        return out

    all_nodes = _all_nodes(problem) + list(val["design"]["nodes"])
    all_members = list(problem["fixedMembers"]) + list(val["design"]["members"])
    nidx = {n["id"]: i for i, n in enumerate(all_nodes)}
    euler = compute_euler_lengths(all_nodes, all_members, problem)

    try:
        solver = build_solver(all_nodes, all_members, problem["profiles"], problem["supports"])
        f_sw = [0.0] * (2 * len(all_nodes))
        g = problem["gravity_m_s2"]
        for m in all_members:
            ia, ib = nidx[m["a"]], nidx[m["b"]]
            p = problem["profiles"][m["profile"]]
            sw = _dist(all_nodes[ia], all_nodes[ib]) * p["A_m2"] * p["density_kg_m3"] * g
            f_sw[2 * ia + 1] -= sw / 2.0
            f_sw[2 * ib + 1] -= sw / 2.0

        deck_nodes = problem["deckNodes"]
        n_panels = len(deck_nodes) - 1
        for pi in range(n_panels):
            plen = deck_nodes[pi + 1]["x_m"] - deck_nodes[pi]["x_m"]
            dead = problem["deck"]["deadLoad_N_m"] * plen / 2.0
            f_sw[2 * pi + 1] -= dead
            f_sw[2 * (pi + 1) + 1] -= dead

        deck_EI = problem["deck"]["E_Pa"] * problem["deck"]["I_m4"]
        deck_dload = problem["deck"]["deadLoad_N_m"]
        dk = problem["deck"]

        for front_m in _sample_positions(problem, step_override):
            f = list(f_sw)
            panel_loads: list[list[dict]] = [[] for _ in range(n_panels)]
            axle_xs = [front_m - ax["offset_m"] for ax in problem["axles"]]
            for ax_idx, ax in enumerate(problem["axles"]):
                ax_x = axle_xs[ax_idx]
                if ax_x < 0 or ax_x > problem["span_m"]:
                    continue
                panel = -1
                for pi in range(n_panels):
                    if deck_nodes[pi]["x_m"] <= ax_x < deck_nodes[pi + 1]["x_m"]:
                        panel = pi
                        break
                if panel < 0:
                    panel = n_panels - 1
                dn_a = deck_nodes[panel]
                dn_b = deck_nodes[panel + 1]
                d = (ax_x - dn_a["x_m"]) / (dn_b["x_m"] - dn_a["x_m"])
                f[2 * panel + 1] -= ax["load_N"] * (1.0 - d)
                f[2 * (panel + 1) + 1] -= ax["load_N"] * d
                panel_loads[panel].append({"x_m": ax_x - dn_a["x_m"], "force_N": ax["load_N"]})

            sol = solver(f)
            u = sol["u"]
            limits: list[dict] = []

            for mi, m in enumerate(all_members):
                p = problem["profiles"][m["profile"]]
                force = sol["axial"][mi]
                comp_cap = p["A_m2"] * p["compression_Pa"]
                if force >= 0:
                    cap = p["A_m2"] * p["tension_Pa"]
                    kind = "tension"
                else:
                    cap = min(comp_cap, euler[mi]["euler_N"])
                    kind = "buckling" if euler[mi]["euler_N"] < comp_cap else "compression"
                limits.append({
                    "kind": kind,
                    "id": m["id"],
                    "value": abs(force),
                    "capacity": cap,
                    "ratio": abs(force) / cap,
                })

            for pi in range(n_panels):
                span_p = deck_nodes[pi + 1]["x_m"] - deck_nodes[pi]["x_m"]
                ba = beam_analysis(span_p, deck_EI, deck_dload, panel_loads[pi], u[2 * pi + 1], u[2 * (pi + 1) + 1])
                pid = f"p{pi}"
                limits.append({"kind": "deck_moment", "id": pid, "value": ba["maxMoment"], "capacity": dk["momentCapacity_Nm"], "ratio": ba["maxMoment"] / dk["momentCapacity_Nm"]})
                limits.append({"kind": "deck_shear", "id": pid, "value": ba["maxShear"], "capacity": dk["shearCapacity_N"], "ratio": ba["maxShear"] / dk["shearCapacity_N"]})
                limits.append({"kind": "deflection", "id": pid, "value": ba["maxDeflection"], "capacity": problem["maxDeflection_m"], "ratio": ba["maxDeflection"] / problem["maxDeflection_m"]})

            limits.sort(key=lambda x: -x["ratio"])
            worst = limits[0]
            if trace is not None:
                ratios: dict[str, float] = {}
                for lim in limits:
                    ratios[lim["id"]] = max(ratios.get(lim["id"], 0.0), lim["ratio"])
                trace.append({"front_m": front_m, "axle_xs": axle_xs, "ratios": ratios, "worst": worst})
            if out["first_failure"] is None and worst["ratio"] > 1 + 1e-9:
                out["first_failure"] = {
                    "frame": out["frames_count"],
                    "front_m": front_m,
                    "limit": worst,
                }
            out["frames_count"] += 1

        out["stable"] = True
        out["passed"] = out["first_failure"] is None
    except RuntimeError as exc:
        out["issues"].append({"code": "unstable", "message": str(exc)})
        out["first_failure"] = None
    return out


# ---------------------------------------------------------------------------
# Mechanism helpers & runner (JS: eB/tB/nB/rB/fB)
# ---------------------------------------------------------------------------

def _hydraulic_member(problem: dict, design: dict) -> dict | None:
    """JS: eB."""
    mech = problem.get("mechanism")
    dm = design.get("mechanism") if isinstance(design, dict) else None
    if mech and isinstance(dm, dict):
        return {
            "id": _HYDRAULIC_ID,
            "a": mech["actuatorAnchor"],
            "b": dm["actuator_node"],
            "profile": mech["actuatorProfile"],
        }
    return None


def _rotate_nodes(nodes: list[dict], problem: dict, angle_deg: float) -> list[dict]:
    """Rotate non-anchor nodes around mechanism pivot. JS: tB."""
    pivot_id = problem["mechanism"]["pivot"]
    pivot = next(n for n in nodes if n["id"] == pivot_id)
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    anchors = {n["id"] for n in (problem.get("anchorNodes") or [])}
    out = []
    for nd in nodes:
        if nd["id"] in anchors:
            out.append(dict(nd))
        else:
            dx = nd["x_m"] - pivot["x_m"]
            dy = nd["y_m"] - pivot["y_m"]
            out.append({
                "id": nd["id"],
                "x_m": pivot["x_m"] + ca * dx - sa * dy,
                "y_m": pivot["y_m"] + sa * dx + ca * dy,
            })
    return out


def _mechanism_angles(nodes: list[dict], problem: dict, design: dict, angle_step: float) -> list[float]:
    """Generate angles in [0, open_deg] including stroke extrema and interference angles. JS: nB."""
    mech = problem["mechanism"]
    open_deg = float(design["mechanism"]["open_deg"])
    pivot = next(n for n in nodes if n["id"] == mech["pivot"])
    anchor = next(n for n in nodes if n["id"] == mech["actuatorAnchor"])
    act_node = next(n for n in nodes if n["id"] == design["mechanism"]["actuator_node"])

    angles: set[float] = {0.0, open_deg}
    cur = float(angle_step)
    while cur < open_deg:
        angles.add(round(cur, 8))
        cur += float(angle_step)

    base_ang = math.degrees(
        math.atan2(anchor["y_m"] - pivot["y_m"], anchor["x_m"] - pivot["x_m"])
        - math.atan2(act_node["y_m"] - pivot["y_m"], act_node["x_m"] - pivot["x_m"])
    )
    for k in range(-2, 3):
        cand = base_ang + k * 180.0
        if 0.0 < cand < open_deg:
            angles.add(cand)

    hyd = _hydraulic_member(problem, design)
    members = list(problem["fixedMembers"]) + list(design["members"]) + ([hyd] if hyd else [])
    for ang in _critical_angles(0.0, open_deg, angle_step, lambda a: _rotate_nodes(nodes, problem, a), members, ""):
        angles.add(ang)
    return sorted(angles)


def _run_mechanism_stages(
    design: dict,
    problem: dict,
    angle_step: float,
    stages: list[dict],
    trace: list | None = None,
) -> dict:
    """Port of JS `rB`: validates mechanism design and evaluates all supplied stages."""
    out: dict[str, Any] = {
        "valid": False,
        "stable": False,
        "passed": False,
        "cost": None,
        "issues": [],
        "frames": [],
        "first_failure": None,
        "failure_stage": None,
    }

    def schema_err(msg: str) -> dict:
        out["issues"].append({"code": "mechanism_schema", "message": msg})
        return out

    if not isinstance(design, dict):
        return schema_err("本关设计须包含 nodes、members、mechanism。")
    dm = design.get("mechanism")
    if (
        not _keys_allowed(design, ("nodes", "members", "mechanism"))
        or not isinstance(dm, dict)
        or sorted(dm.keys()) != ["actuator_node", "open_deg"]
        or not isinstance(dm.get("actuator_node"), str)
        or not _is_finite_number(dm.get("open_deg"))
    ):
        return schema_err("mechanism 仅含 actuator_node 节点编号和 open_deg 角度。")

    mech = problem["mechanism"]
    open_deg = dm["open_deg"]
    if (
        (mech.get("kind") == "cargo-lift" and not _is_integer_number(open_deg))
        or open_deg < mech["minAngle_deg"]
        or open_deg > mech["maxAngle_deg"]
    ):
        return schema_err(f"开桥角度须为 {mech['minAngle_deg']} 至 {mech['maxAngle_deg']} 度之间的有限数值。")

    if not isinstance(design.get("nodes"), list) or not isinstance(design.get("members"), list):
        return schema_err("nodes、members 必须为数组。")

    all_raw_nodes = _all_nodes(problem) + [n for n in design["nodes"] if isinstance(n, dict)]
    anchor_ids = {n["id"] for n in (problem.get("anchorNodes") or [])}
    act_id = dm["actuator_node"]
    if act_id == mech["pivot"] or act_id in anchor_ids or not any(n.get("id") == act_id for n in all_raw_nodes):
        return schema_err("液压杆须连接一个存在的桥体节点，不能连接铰点或地基。")

    if any(
        isinstance(m, dict) and (m.get("a") == mech["actuatorAnchor"] or m.get("b") == mech["actuatorAnchor"])
        for m in design["members"]
    ):
        return schema_err("地基锚点只允许由平台液压杆连接，不能用普通杆件锁住桥体。")

    hyd = _hydraulic_member(problem, design)
    uz_prob = {**problem, "fixedMembers": list(problem["fixedMembers"]) + [hyd]}
    uz = _validate_single_uz({"nodes": design["nodes"], "members": design["members"]}, uz_prob)
    out["cost"] = uz["cost"]
    out["issues"] = list(uz["issues"])
    if not uz.get("design"):
        return out

    nodes = _all_nodes(problem) + list(uz["design"]["nodes"])
    members = list(problem["fixedMembers"]) + list(uz["design"]["members"]) + [hyd]
    nidx = {n["id"]: i for i, n in enumerate(nodes)}
    ia_hyd, ib_hyd = nidx[hyd["a"]], nidx[hyd["b"]]

    env_lengths = []
    for ang in _mechanism_angles(nodes, problem, design, angle_step):
        rot = _rotate_nodes(nodes, problem, ang)
        env_lengths.append(_dist(rot[ia_hyd], rot[ib_hyd]))
    len0 = env_lengths[0]
    max_env_len = max(env_lengths)

    act_price = problem["profiles"][hyd["profile"]]["price_per_m"]
    total_cost = float(uz["cost"]) + float(mech["actuatorBaseCost"]) + (max_env_len - len0) * act_price
    out["cost"] = total_cost
    if total_cost > problem["budget"] + _IZ:
        out["issues"].append({"code": "budget", "message": "含液压缸安装长度和固定费用的总成本超过预算。"})
        return out

    out["valid"] = True
    min_seen = len0
    max_seen = len0
    deck_nodes = problem["deckNodes"]
    n_panels = len(deck_nodes) - 1
    tip_id = deck_nodes[-1]["id"]
    dock_spec = mech.get("dock")
    deck_EI = problem["deck"]["E_Pa"] * problem["deck"]["I_m4"]
    dk = problem["deck"]

    # Cache pose solvers keyed by (angle_deg, docked_bool) to avoid redundant Cholesky
    pose_cache: dict[tuple[float, bool], tuple[list[dict], Any, list[float], list[dict]]] = {}

    for st in stages:
        try:
            ang = float(st["angle_deg"])
            rad = math.radians(ang)
            ca, sa = math.cos(rad), math.sin(rad)

            rot_base = _rotate_nodes(nodes, problem, ang)
            cur_hyd_len = _dist(rot_base[ia_hyd], rot_base[ib_hyd])
            min_seen = min(min_seen, cur_hyd_len)
            max_seen = max(max_seen, cur_hyd_len)

            tip_node = rot_base[len(deck_nodes) - 1]
            raw_dock_dist = math.hypot(tip_node["x_m"] - dock_spec["x_m"], tip_node["y_m"] - dock_spec["y_m"]) if dock_spec else 0.0
            bearing_active = bool(st.get("docked")) and (
                st.get("id") != "unload" or not dock_spec or raw_dock_dist <= dock_spec["tolerance_m"] + 1e-9
            )

            cache_key = (ang, bearing_active)
            if cache_key not in pose_cache:
                supports = [s for s in problem["supports"] if bearing_active or s["node"] != tip_id]
                solver = build_solver(rot_base, members, problem["profiles"], supports)
                f_sw = [0.0] * (2 * len(rot_base))
                g = problem["gravity_m_s2"]
                for m in members:
                    ia, ib = nidx[m["a"]], nidx[m["b"]]
                    p = problem["profiles"][m["profile"]]
                    w_len = max_env_len if m["id"] == _HYDRAULIC_ID else _dist(rot_base[ia], rot_base[ib])
                    sw = w_len * p["A_m2"] * p["density_kg_m3"] * g
                    f_sw[2 * ia + 1] -= sw / 2.0
                    f_sw[2 * ib + 1] -= sw / 2.0
                for pi in range(n_panels):
                    dead = (deck_nodes[pi + 1]["x_m"] - deck_nodes[pi]["x_m"]) * dk["deadLoad_N_m"]
                    f_sw[2 * pi + 1] -= dead / 2.0
                    f_sw[2 * (pi + 1) + 1] -= dead / 2.0
                hyd_prof = problem["profiles"][hyd["profile"]]
                euler_list = compute_euler_lengths(rot_base, members[:-1], problem) + [{
                    "length_m": cur_hyd_len,
                    "euler_N": math.pi ** 2 * hyd_prof["E_Pa"] * hyd_prof["I_m4"] / (cur_hyd_len ** 2),
                }]
                pose_cache[cache_key] = (rot_base, solver, f_sw, euler_list)

            rot, solver, f_sw, euler_list = pose_cache[cache_key]
            f = list(f_sw)
            panel_loads: list[list[dict]] = [[] for _ in range(n_panels)]
            st_axles = st.get("axles") if st.get("axles") is not None else problem["axles"]
            has_vehicle = bool(st.get("vehicle"))
            front_m = float(st.get("front", 0.0))
            axle_xs = [front_m - ax["offset_m"] for ax in st_axles] if has_vehicle else []

            if has_vehicle:
                for ax_idx, ax in enumerate(st_axles):
                    ax_x = axle_xs[ax_idx]
                    if ax_x < 0 or ax_x > problem["span_m"]:
                        continue
                    panel = -1
                    for pi in range(n_panels):
                        if deck_nodes[pi]["x_m"] <= ax_x < deck_nodes[pi + 1]["x_m"]:
                            panel = pi
                            break
                    if panel < 0:
                        panel = n_panels - 1
                    dn_a, dn_b = deck_nodes[panel], deck_nodes[panel + 1]
                    d = (ax_x - dn_a["x_m"]) / (dn_b["x_m"] - dn_a["x_m"])
                    f[2 * panel + 1] -= ax["load_N"] * (1.0 - d)
                    f[2 * (panel + 1) + 1] -= ax["load_N"] * d
                    panel_loads[panel].append({"x_m": ax_x - dn_a["x_m"], "force_N": ax["load_N"] * ca})

            sol = solver(f)
            u = sol["u"]
            limits: list[dict] = []

            for mi, m in enumerate(members):
                p = problem["profiles"][m["profile"]]
                force = sol["axial"][mi]
                comp_cap = p["A_m2"] * p["compression_Pa"]
                if force >= 0:
                    cap = p["A_m2"] * p["tension_Pa"]
                    kind = "tension"
                else:
                    cap = min(comp_cap, euler_list[mi]["euler_N"])
                    kind = "buckling" if euler_list[mi]["euler_N"] < comp_cap else "compression"
                limits.append({
                    "kind": kind,
                    "id": m["id"],
                    "value": abs(force),
                    "capacity": cap,
                    "ratio": abs(force) / cap,
                })

            deck_points: list[dict] = []
            for pi in range(n_panels):
                dn_a = deck_nodes[pi]
                span_p = deck_nodes[pi + 1]["x_m"] - dn_a["x_m"]
                c_disp = lambda k: -sa * u[2 * k] + ca * u[2 * k + 1]
                l_disp = lambda k: ca * u[2 * k] + sa * u[2 * k + 1]
                ba = beam_analysis(span_p, deck_EI, dk["deadLoad_N_m"] * ca, panel_loads[pi], c_disp(pi), c_disp(pi + 1))
                pts = sorted(set([span_p * t / 12.0 for t in range(13)] + [ba["peakX"]] + [pl["x_m"] for pl in panel_loads[pi]]))
                for s_loc in pts:
                    frac = s_loc / span_p
                    along_u = l_disp(pi) * (1.0 - frac) + l_disp(pi + 1) * frac
                    defl = ba["deflection"](s_loc)
                    bx = rot[pi]["x_m"] + ca * s_loc
                    by = rot[pi]["y_m"] + sa * s_loc
                    deck_points.append({
                        "x_m": bx + ca * along_u + sa * defl,
                        "y_m": by + sa * along_u - ca * defl,
                    })
                pid = f"p{pi}"
                limits.append({"kind": "deck_moment", "id": pid, "value": ba["maxMoment"], "capacity": dk["momentCapacity_Nm"], "ratio": ba["maxMoment"] / dk["momentCapacity_Nm"]})
                limits.append({"kind": "deck_shear", "id": pid, "value": ba["maxShear"], "capacity": dk["shearCapacity_N"], "ratio": ba["maxShear"] / dk["shearCapacity_N"]})
                limits.append({"kind": "deflection", "id": pid, "value": ba["maxDeflection"], "capacity": problem["maxDeflection_m"], "ratio": ba["maxDeflection"] / problem["maxDeflection_m"]})

            max_node_disp = max(math.hypot(u[2 * i], u[2 * i + 1]) for i in range(len(rot)))
            limits.append({
                "kind": "mechanism_displacement",
                "id": "bridge",
                "value": max_node_disp,
                "capacity": problem["maxDeflection_m"],
                "ratio": max_node_disp / problem["maxDeflection_m"],
            })

            if dock_spec and st.get("id") == "unload":
                ti = len(deck_nodes) - 1
                dock_err = math.hypot(
                    rot[ti]["x_m"] + u[2 * ti] - dock_spec["x_m"],
                    rot[ti]["y_m"] + u[2 * ti + 1] - dock_spec["y_m"],
                )
                limits.append({
                    "kind": "dock_alignment",
                    "id": f"{tip_id}/dock",
                    "value": dock_err,
                    "capacity": dock_spec["tolerance_m"],
                    "ratio": dock_err / dock_spec["tolerance_m"],
                })

            stroke_val = max_seen - min_seen
            for sid, val_s, cap_s, rat_s in (
                ("actuator-max-length", cur_hyd_len, mech["maxLength_m"], cur_hyd_len / mech["maxLength_m"]),
                ("actuator-min-length", cur_hyd_len, mech["minLength_m"], mech["minLength_m"] / cur_hyd_len),
                ("actuator-stroke", stroke_val, mech["maxStroke_m"], stroke_val / mech["maxStroke_m"]),
            ):
                limits.append({"kind": "hydraulic_stroke", "id": sid, "value": val_s, "capacity": cap_s, "ratio": rat_s})

            p_anc, p_act = rot[ia_hyd], rot[ib_hyd]
            clash = next(
                (m for m in members if m["id"] != _HYDRAULIC_ID and _segments_interfere(p_anc, p_act, rot[nidx[m["a"]]], rot[nidx[m["b"]]])),
                None,
            )
            if clash is not None:
                limits.append({"kind": "boat_clearance", "id": f"hydraulic/{clash['id']}", "value": 1.0, "capacity": 0.0, "ratio": 2.0})

            if st.get("boat"):
                boat = st["boat"]
                deformed = [{"id": nd["id"], "x_m": nd["x_m"] + u[2 * i], "y_m": nd["y_m"] + u[2 * i + 1]} for i, nd in enumerate(rot)]
                hit_m = next((m for m in members if _segment_intersects_rect(deformed[nidx[m["a"]]], deformed[nidx[m["b"]]], boat)), None)
                hit_deck = any(_segment_intersects_rect(deck_points[i - 1], deck_points[i], boat) for i in range(1, len(deck_points)))
                if hit_m or hit_deck:
                    limits.append({"kind": "boat_clearance", "id": hit_m["id"] if hit_m else "deck", "value": 1.0, "capacity": 0.0, "ratio": 2.0})

            limits.sort(key=lambda x: -x["ratio"])
            frame_rec = {
                "geometry": rot,
                "displacements": [{"id": nd["id"], "dx_m": u[2 * i], "dy_m": u[2 * i + 1]} for i, nd in enumerate(rot)],
                "deckPoints": deck_points,
                "limits": limits,
                "front_m": front_m,
                "axles_m": axle_xs,
            }
            out["frames"].append(frame_rec)

            if trace is not None:
                ratios: dict[str, float] = {}
                for lim in limits:
                    ratios[lim["id"]] = max(ratios.get(lim["id"], 0.0), lim["ratio"])
                trace.append({"front_m": front_m, "axle_xs": axle_xs, "ratios": ratios, "worst": limits[0]})

            if limits[0]["ratio"] > 1 + 1e-9:
                out["stable"] = True
                out["first_failure"] = {
                    "frame": len(out["frames"]) - 1,
                    "front_m": front_m,
                    "limit": limits[0],
                    "stage": st.get("label"),
                    "angle_deg": ang,
                }
                out["failure_stage"] = {"label": st.get("label"), "angle_deg": ang, "front_m": front_m}
                return out
        except RuntimeError as exc:
            out["issues"].append({"code": "stage_unstable", "message": f"{st.get('label', '')}，{ang:.3f}°：{exc}"})
            out["failure_stage"] = {"label": st.get("label"), "angle_deg": ang, "front_m": float(st.get("front", 0.0))}
            return out

    out["stable"] = True
    out["passed"] = True
    return out


def _run_cargo_lift_fb(design: dict, problem: dict, step_override: float | None = None, trace: list | None = None) -> dict:
    """Port of JS `fB`: builds 5-phase stage list for cargo-lift and calls `_run_mechanism_stages`."""
    mech = problem["mechanism"]
    step = step_override if step_override is not None else float(problem["sampleStep_m"])
    ang_step = float(mech["angleStep_deg"]) * step / float(problem["sampleStep_m"])

    pre = _run_mechanism_stages(design, problem, ang_step, [])
    if not pre["valid"]:
        return pre

    nodes = _all_nodes(problem) + list(design["nodes"])
    ang_seq = _mechanism_angles(nodes, problem, design, ang_step)
    positions = _sample_positions(problem, step)
    cargo_front = float(mech["cargoFront_m"])
    open_deg = float(design["mechanism"]["open_deg"])

    stages: list[dict] = []
    for x in positions:
        if x <= cargo_front:
            stages.append({"id": "cross", "label": "车辆驶入转运桥", "angle_deg": 0.0, "front": x, "vehicle": True, "docked": True})
    for a in ang_seq:
        stages.append({"id": "raise", "label": "载车抬升", "angle_deg": a, "front": cargo_front, "vehicle": True, "docked": False})
    for x in positions:
        if x >= cargo_front:
            stages.append({"id": "unload", "label": "高位卸车", "angle_deg": open_deg, "front": x, "vehicle": True, "docked": True})
    for a in reversed(ang_seq):
        stages.append({"id": "lower", "label": "空桥复位", "angle_deg": a, "front": 0.0, "vehicle": False, "docked": False})
    for x in positions:
        stages.append({"id": "return", "label": "复位后再次通车", "angle_deg": 0.0, "front": x, "vehicle": True, "docked": True})

    return _run_mechanism_stages(design, problem, ang_step, stages, trace=trace)


# ---------------------------------------------------------------------------
# Twin-leaf assembly engine (JS: oB/sB/cB/lB/uB/dB)
# ---------------------------------------------------------------------------

def _to_world_leaf_pt(pt: dict, leaf_spec: dict) -> dict:
    """JS: oB."""
    return {
        "id": f"{leaf_spec['id']}/{pt['id']}",
        "x_m": float(leaf_spec["originX_m"]) + float(leaf_spec["direction"]) * float(pt["x_m"]),
        "y_m": float(pt["y_m"]),
    }


def _leaf_world_nodes(leaf_spec: dict, leaf_design: dict, angle_deg: float) -> list[dict]:
    """JS: sB."""
    nodes = _all_nodes(leaf_spec["problem"]) + list(leaf_design["nodes"])
    return [_to_world_leaf_pt(nd, leaf_spec) for nd in _rotate_nodes(nodes, leaf_spec["problem"], angle_deg)]


def _leaf_world_members(leaf_spec: dict, leaf_design: dict) -> list[dict]:
    """JS: cB."""
    hyd = _hydraulic_member(leaf_spec["problem"], leaf_design)
    raw = list(leaf_spec["problem"]["fixedMembers"]) + list(leaf_design["members"]) + ([hyd] if hyd else [])
    lid = leaf_spec["id"]
    return [
        {**m, "id": f"{lid}/{m['id']}", "a": f"{lid}/{m['a']}", "b": f"{lid}/{m['b']}"}
        for m in raw
    ]


def _sweep_1d(start: float, end: float, step: float, extras: list[float] | None = None) -> list[float]:
    """JS: uB."""
    lo, hi = min(start, end), max(start, end)
    pts: set[float] = {float(start), float(end)}
    for v in (extras or []):
        if lo < v < hi:
            pts.add(float(v))
    sign = 1.0 if end >= start else -1.0
    k = 1
    while k * step < abs(end - start):
        pts.add(start + sign * k * step)
        k += 1
    return sorted(pts, key=lambda v: sign * v)


def _reverse_axles(axles: list[dict]) -> list[dict]:
    """JS: S(axles) – flip axle offsets for right-leaf local coordinate frame."""
    max_off = max((ax["offset_m"] for ax in axles), default=0.0)
    return [{**ax, "offset_m": max_off - ax["offset_m"]} for ax in axles]


def _analyze_assembly_internal(
    design: dict,
    problem: dict,
    step_override: float | None = None,
    trace: list | None = None,
    validate_only: bool = False,
) -> dict:
    """Port of JS `dB`."""
    adv = problem["advanced"]
    step = step_override if step_override is not None else float(problem["sampleStep_m"])

    def fail_out(msg: str, code: str = "assembly_schema", cost_val: float | None = None) -> dict:
        return {
            "valid": False,
            "stable": False,
            "passed": False,
            "cost": cost_val,
            "issues": [{"code": code, "message": msg}],
            "first_failure": None,
        }

    if (
        not isinstance(design, dict)
        or not _keys_allowed(design, ("nodes", "members", "assembly"))
        or not isinstance(design.get("nodes"), list)
        or len(design["nodes"]) != 0
        or not isinstance(design.get("members"), list)
        or len(design["members"]) != 0
        or not isinstance(design.get("assembly"), dict)
    ):
        return fail_out("根节点须含空 nodes、空 members 和 assembly；结构分别放入 assembly.left/right。")

    asm = design["assembly"]
    if (
        not _keys_allowed(asm, ("left", "right", "stages"))
        or not isinstance(asm.get("stages"), list)
        or not (1 <= len(asm["stages"]) <= adv["maxStages"])
    ):
        return fail_out("assembly 须含 left、right、stages，阶段数不得超过题设。")

    for st in asm["stages"]:
        if (
            not isinstance(st, dict)
            or not _keys_allowed(st, ("angles_deg", "order", "action"))
            or not isinstance(st.get("angles_deg"), list)
            or len(st["angles_deg"]) != 2
            or any(not _is_finite_number(a) or a < 0 or a > 80 for a in st["angles_deg"])
            or not isinstance(st.get("order"), list)
            or len(st["order"]) != 2
            or set(st["order"]) != {"left", "right"}
        ):
            return fail_out("每阶段须含两个有限角度、left/right 各一次的移动顺序，以及 action。")

    leaves = adv["leaves"]
    leaf_designs = [asm.get("left"), asm.get("right")]
    leaf_checks = [_run_mechanism_stages(leaf_designs[i], leaves[i]["problem"], 1.0, []) for i in range(2)]
    for i in range(2):
        if not leaf_checks[i]["valid"]:
            return {
                "valid": False,
                "stable": False,
                "passed": False,
                "cost": leaf_checks[i]["cost"],
                "issues": [{"code": x.get("code", "invalid"), "message": f"{leaves[i]['id']}: {x['message']}"} for x in leaf_checks[i]["issues"]],
                "first_failure": None,
            }

    if any(isinstance(ld, dict) and ld.get("assembly") for ld in leaf_designs):
        return fail_out("桥叶不可嵌套 assembly。")

    for st in asm["stages"]:
        if any(st["angles_deg"][i] > leaf_designs[i]["mechanism"]["open_deg"] + _IZ for i in range(2)):
            return fail_out("阶段角度超出该桥叶声明的安装工作范围。")

    expected_actions = (
        ["ship", "cross"]
        if adv["task"] == "drawbridge"
        else ["transfer", "deliver", "transfer", "deliver", "transfer", "deliver", "reset"]
    )
    if len(asm["stages"]) != len(expected_actions) or any(
        st.get("action") != expected_actions[i] for i, st in enumerate(asm["stages"])
    ):
        return fail_out(f"动作必须依次为 {', '.join(expected_actions)}。", "sequence")

    init_angles = [float(a) for a in adv["initialAngles_deg"]]
    if any(init_angles[i] > leaf_designs[i]["mechanism"]["open_deg"] + _IZ for i in range(2)):
        return fail_out("初始角度超出安装工作范围。")

    total_cost = float(sum(lc["cost"] for lc in leaf_checks))
    if total_cost > problem["budget"] + _IZ:
        return fail_out("两片桥叶及液压缸总成本超过预算。", "budget", cost_val=total_cost)

    if validate_only:
        return {"valid": True, "stable": False, "passed": False, "cost": total_cost, "issues": [], "first_failure": None}

    all_world_members = _leaf_world_members(leaves[0], leaf_designs[0]) + _leaf_world_members(leaves[1], leaf_designs[1])
    tip_ids = [f"{lf['id']}/{lf['problem']['deckNodes'][-1]['id']}" for lf in leaves]

    def world_nodes_for(angles: list[float]) -> list[dict]:
        return _leaf_world_nodes(leaves[0], leaf_designs[0], angles[0]) + _leaf_world_nodes(leaves[1], leaf_designs[1], angles[1])

    def find_tip(angles: list[float], tid: str) -> dict:
        return next(nd for nd in world_nodes_for(angles) if nd["id"] == tid)

    def tips_aligned(angles: list[float]) -> bool:
        return _dist(find_tip(angles, tip_ids[0]), find_tip(angles, tip_ids[1])) <= adv["alignmentTolerance_m"] + _IZ

    cur_angles = list(init_angles)
    delivered: list[str] = []
    timeline: list[dict] = []
    cur_axles = problem["axles"]
    car_leaf: int | None = None  # None | 0 (left) | 1 (right)
    parking_front = float(adv["parkingFront_m"])

    def push_step(label: str, fronts=None, loads=None, extra: dict | None = None) -> None:
        if fronts is None:
            fronts = [parking_front, parking_front]
        if loads is None:
            loads = [cur_axles if car_leaf == 0 else [], _reverse_axles(cur_axles) if car_leaf == 1 else []]
        item = {
            "angles": list(cur_angles),
            "label": label,
            "fronts": list(fronts),
            "loads": list(loads),
            "delivered": list(delivered),
        }
        if extra:
            item.update(extra)
        timeline.append(item)

    def sweep_joined(label: str, start_c: float = 0.0, end_c: float | None = None) -> None:
        span_total = float(leaves[0]["problem"]["span_m"]) + float(leaves[1]["problem"]["span_m"])
        max_off = max((ax["offset_m"] for ax in cur_axles), default=0.0)
        extras = []
        for li, lf in enumerate(leaves):
            for dn in lf["problem"]["deckNodes"]:
                for ax in cur_axles:
                    extras.append((span_total - dn["x_m"] if li else dn["x_m"]) + ax["offset_m"])
        end_val = end_c if end_c is not None else span_total + max_off
        rev_ax = _reverse_axles(cur_axles)
        r_span = float(leaves[1]["problem"]["span_m"])
        for c in _sweep_1d(start_c, end_val, step, extras):
            t_right = span_total - c + max_off
            r_loads = [ax for ax in rev_ax if abs(t_right - ax["offset_m"] - r_span) > _IZ]
            push_step(label, [c, t_right], [cur_axles, r_loads], {"joined": True})

    def sweep_single_leaf(leaf_idx: int, start_s: float, end_s: float, label: str, dock_info: dict | None = None) -> None:
        ax_list = _reverse_axles(cur_axles) if leaf_idx else cur_axles
        extras = [dn["x_m"] + ax["offset_m"] for dn in leaves[leaf_idx]["problem"]["deckNodes"] for ax in ax_list]
        for s_val in _sweep_1d(start_s, end_s, step, extras):
            fronts = [0.0, s_val] if leaf_idx else [s_val, 0.0]
            loads = [[], ax_list] if leaf_idx else [ax_list, []]
            push_step(label, fronts, loads, {"dock": dock_info} if dock_info else None)

    push_step("初始状态")
    if adv["task"] == "drawbridge":
        sweep_joined("闭合通车")

    for si, st in enumerate(asm["stages"]):
        action = st["action"]
        if action == "transfer":
            if car_leaf is not None or abs(cur_angles[0]) > _IZ:
                return fail_out("下一辆车上桥前，左桥必须空载并回到 0°。", "vehicle_state", cost_val=total_cost)
            cur_axles = adv["deliveries"][len(delivered)]["axles"]
            sweep_single_leaf(0, 0.0, parking_front, f"车辆 {len(delivered) + 1} 驶入")
            car_leaf = 0

        for side in st["order"]:
            oi = 0 if side == "left" else 1
            target_a = float(st["angles_deg"][oi])
            ang_step = float(adv["angleStep_deg"]) * step / float(problem["sampleStep_m"])
            crit = _critical_angles(
                cur_angles[oi], target_a, ang_step,
                lambda a, _oi=oi: world_nodes_for([a if k == _oi else cur_angles[k] for k in range(2)]),
                all_world_members, f"{side}/",
            )
            leaf_nodes_all = _all_nodes(leaves[oi]["problem"]) + list(leaf_designs[oi]["nodes"])
            lo_a, hi_a = min(cur_angles[oi], target_a), max(cur_angles[oi], target_a)
            extra_a = [
                a for a in _mechanism_angles(leaf_nodes_all, leaves[oi]["problem"], leaf_designs[oi], 80.0)
                if lo_a < a < hi_a
            ]
            sign = 1.0 if target_a >= cur_angles[oi] else -1.0
            for a in sorted(set(crit) | set(extra_a), key=lambda v: sign * v):
                cur_angles[oi] = a
                push_step(f"阶段 {si + 1} · {side} 运动")
            cur_angles[oi] = target_a

        if action == "ship":
            push_step("船舶通过", extra={"boat": True})
        elif action == "cross":
            if any(abs(a) > _IZ for a in cur_angles) or not tips_aligned(cur_angles):
                return fail_out("复位通车要求两叶回到 0° 并对接。", "dock_alignment", cost_val=total_cost)
            sweep_joined("复位通车")
        elif action == "transfer":
            if not tips_aligned(cur_angles):
                return fail_out("转运前两片桥叶的道路端点必须对接。", "dock_alignment", cost_val=total_cost)
            span_total = float(leaves[0]["problem"]["span_m"]) + float(leaves[1]["problem"]["span_m"])
            max_off = max((ax["offset_m"] for ax in cur_axles), default=0.0)
            sweep_joined(f"车辆 {len(delivered) + 1} 跨叶转运", parking_front, span_total - parking_front + max_off)
            car_leaf = 1
        elif action == "deliver":
            deliv = adv["deliveries"][len(delivered)]
            if car_leaf != 1 or _dist(find_tip(cur_angles, tip_ids[1]), deliv["dock"]) > adv["alignmentTolerance_m"] + _IZ:
                return fail_out(f"右桥未载车或未对准 {deliv['id']} 的出口。", "dock_alignment", cost_val=total_cost)
            max_off = max((ax["offset_m"] for ax in cur_axles), default=0.0)
            sweep_single_leaf(
                1, parking_front, float(leaves[1]["problem"]["span_m"]) + max_off,
                f"{deliv['id']} 驶离出口", {"id": deliv["id"], **deliv["dock"]},
            )
            car_leaf = None
            delivered.append(deliv["id"])
            push_step(f"{deliv['id']} 已送达")
        elif action == "reset":
            if (
                car_leaf is not None
                or len(delivered) != len(adv.get("deliveries") or [])
                or any(abs(cur_angles[i] - init_angles[i]) > _IZ for i in range(2))
            ):
                return fail_out("所有车辆送达后，两叶须复位到初始角度。", "vehicle_state", cost_val=total_cost)
            push_step("全部送达并复位")

    leaf_runs = [
        _run_mechanism_stages(
            leaf_designs[li],
            leaves[li]["problem"],
            float(adv["angleStep_deg"]),
            [
                {
                    "id": f"stage-{idx}",
                    "label": item["label"],
                    "angle_deg": item["angles"][li],
                    "front": item["fronts"][li],
                    "vehicle": len(item["loads"][li]) > 0,
                    "axles": item["loads"][li],
                    "docked": False,
                }
                for idx, item in enumerate(timeline)
            ],
        )
        for li in range(2)
    ]

    for idx, item in enumerate(timeline):
        pair_frames = [lr["frames"][idx] if idx < len(lr["frames"]) else None for lr in leaf_runs]
        if any(f is None for f in pair_frames):
            bad_run = next(lr for lr in leaf_runs if idx >= len(lr["frames"]))
            return {
                "valid": True,
                "stable": bad_run["stable"],
                "passed": False,
                "cost": total_cost,
                "issues": bad_run["issues"],
                "first_failure": bad_run["first_failure"],
            }

        world_geom: list[dict] = []
        world_disp: dict[str, tuple[float, float]] = {}
        merged_limits: list[dict] = []
        for li in range(2):
            lf = leaves[li]
            fr = pair_frames[li]
            for nd, dp in zip(fr["geometry"], fr["displacements"]):
                wpt = _to_world_leaf_pt(nd, lf)
                world_geom.append(wpt)
                world_disp[wpt["id"]] = (float(lf["direction"]) * dp["dx_m"], dp["dy_m"])
            for lim in fr["limits"]:
                merged_limits.append({**lim, "id": f"{lf['id']}/{lim['id']}"})

        gmap = {nd["id"]: nd for nd in world_geom}

        # Inter-leaf collision check
        clash_id = None
        for i in range(len(all_world_members)):
            if clash_id:
                break
            mi = all_world_members[i]
            side_i = mi["id"].split("/")[0]
            for j in range(i + 1, len(all_world_members)):
                mj = all_world_members[j]
                if side_i != mj["id"].split("/")[0]:
                    if _segments_interfere(gmap[mi["a"]], gmap[mi["b"]], gmap[mj["a"]], gmap[mj["b"]], tip_ids):
                        clash_id = f"{mi['id']}+{mj['id']}"
                        break
        if clash_id:
            merged_limits.append({"kind": "boat_clearance", "id": f"collision/{clash_id}", "value": 1.0, "capacity": 0.0, "ratio": 2.0})

        # Boat clearance check on deformed geometry + deckPoints
        if item.get("boat") and adv.get("boat"):
            boat = adv["boat"]
            dmap = {
                nid: {"id": nid, "x_m": nd["x_m"] + world_disp[nid][0], "y_m": nd["y_m"] + world_disp[nid][1]}
                for nid, nd in gmap.items()
            }
            hit_m = next((m for m in all_world_members if _segment_intersects_rect(dmap[m["a"]], dmap[m["b"]], boat)), None)
            hit_deck = False
            for li in range(2):
                dps = pair_frames[li]["deckPoints"]
                lf = leaves[li]
                for k in range(1, len(dps)):
                    p0 = _to_world_leaf_pt({"id": "a", **dps[k - 1]}, lf)
                    p1 = _to_world_leaf_pt({"id": "b", **dps[k]}, lf)
                    if _segment_intersects_rect(p0, p1, boat):
                        hit_deck = True
                        break
                if hit_deck:
                    break
            if hit_m or hit_deck:
                merged_limits.append({"kind": "boat_clearance", "id": hit_m["id"] if hit_m else "deck", "value": 1.0, "capacity": 0.0, "ratio": 2.0})

        # Elastic tip alignment for joined crossing / transfer
        if item.get("joined"):
            pts = [
                {"x_m": gmap[tid]["x_m"] + world_disp[tid][0], "y_m": gmap[tid]["y_m"] + world_disp[tid][1]}
                for tid in tip_ids
            ]
            gap = _dist(pts[0], pts[1])
            merged_limits.append({
                "kind": "dock_alignment",
                "id": "leaf-tips",
                "value": gap,
                "capacity": adv["alignmentTolerance_m"],
                "ratio": gap / adv["alignmentTolerance_m"],
            })

        # Elastic dock alignment during three-docks delivery
        if item.get("dock"):
            dk_info = item["dock"]
            rtip = gmap[tip_ids[1]]
            rdx, rdy = world_disp[tip_ids[1]]
            err = _dist({"x_m": rtip["x_m"] + rdx, "y_m": rtip["y_m"] + rdy}, dk_info)
            merged_limits.append({
                "kind": "dock_alignment",
                "id": dk_info["id"],
                "value": err,
                "capacity": adv["alignmentTolerance_m"],
                "ratio": err / adv["alignmentTolerance_m"],
            })

        merged_limits.sort(key=lambda x: -x["ratio"])
        if trace is not None:
            ratios: dict[str, float] = {}
            for lim in merged_limits:
                ratios[lim["id"]] = max(ratios.get(lim["id"], 0.0), lim["ratio"])
            trace.append({
                "front_m": item["fronts"][0],
                "axle_xs": pair_frames[0]["axles_m"],
                "ratios": ratios,
                "worst": merged_limits[0],
            })

        if merged_limits[0]["ratio"] > 1 + 1e-9:
            return {
                "valid": True,
                "stable": True,
                "passed": False,
                "cost": total_cost,
                "issues": [],
                "first_failure": {
                    "frame": idx,
                    "front_m": item["fronts"][0],
                    "limit": merged_limits[0],
                    "stage": item["label"],
                    "angles_deg": list(item["angles"]),
                },
            }

    return {
        "valid": True,
        "stable": True,
        "passed": True,
        "cost": total_cost,
        "issues": [],
        "first_failure": None,
    }


# ---------------------------------------------------------------------------
# Public entry point  (JS: pB)
# ---------------------------------------------------------------------------

def analyze_bridge(problem: dict, design: dict, trace: list | None = None) -> AnalysisResult:
    """Main entry point matching JS `pB`. Returns AnalysisResult."""
    # Validate sampleStep_m upfront (JS pB line 1)
    _sample_positions(problem)

    if problem.get("mechanism"):
        res = _run_cargo_lift_fb(design, problem, trace=trace)
        return AnalysisResult(
            passed=res["passed"],
            valid=res["valid"],
            first_failure=res["first_failure"],
            cost=float(res["cost"] or 0.0),
            issues=[x["message"] if isinstance(x, dict) else str(x) for x in res["issues"]],
        )

    adv = problem.get("advanced") or {}
    if adv.get("kind") == "assembly":
        res = _analyze_assembly_internal(design, problem, trace=trace)
        return AnalysisResult(
            passed=res["passed"],
            valid=res["valid"],
            first_failure=res["first_failure"],
            cost=float(res["cost"] or 0.0),
            issues=[x["message"] if isinstance(x, dict) else str(x) for x in res["issues"]],
        )

    uz = _validate_single_uz(design, problem)
    if not uz.get("design"):
        return AnalysisResult(
            passed=False,
            valid=False,
            first_failure=None,
            cost=float(uz["cost"] or 0.0),
            issues=[x["message"] if isinstance(x, dict) else str(x) for x in uz["issues"]],
        )

    cases = (
        adv["cases"]
        if adv.get("kind") == "load-cases"
        else [{"id": "intact", "label": "完整结构通车", "axles": problem["axles"]}]
    )
    removals: list[str | None] = (
        [None] + [m["id"] for m in uz["design"]["members"]]
        if (adv.get("kind") == "damage" or problem.get("damage"))
        else [None]
    )

    frame_offset = 0
    for removed_id in removals:
        sub_design = {
            **uz["design"],
            "members": [m for m in uz["design"]["members"] if m["id"] != removed_id],
        }
        for ci, case in enumerate(cases):
            sub_prob = {**problem, "axles": case["axles"]}
            sub_val = {"design": sub_design, "issues": [], "cost": uz["cost"]}
            use_trace = trace if (removed_id is None and ci == 0) else None
            res = _run_qz(sub_design, sub_prob, validation=sub_val, trace=use_trace)
            if not res["passed"]:
                ff = res["first_failure"]
                if ff is not None:
                    ff = {**ff, "frame": frame_offset + ff["frame"]}
                    if removed_id is not None:
                        ff["removed_member"] = removed_id
                    if adv.get("kind") == "load-cases":
                        ff["case_id"] = case.get("id")
                        ff["case_label"] = case.get("label")
                issues = [x["message"] if isinstance(x, dict) else str(x) for x in res["issues"]]
                if removed_id is not None and issues:
                    issues = [f"缺杆 {removed_id}: {msg}" for msg in issues]
                return AnalysisResult(
                    passed=False,
                    valid=True,
                    first_failure=ff,
                    cost=float(uz["cost"] or 0.0),
                    issues=issues,
                )
            frame_offset += res["frames_count"]

    return AnalysisResult(
        passed=True,
        valid=True,
        first_failure=None,
        cost=float(uz["cost"] or 0.0),
        issues=[],
    )
