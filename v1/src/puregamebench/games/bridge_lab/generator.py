"""Parametric Bridge Lab puzzle generator with verified analyze_bridge() witnesses."""
from __future__ import annotations

import copy
import math
import random
import time
from typing import Any

from puregamebench.core.protocol import PuzzleSpec, Tier, compute_puzzle_hash
from puregamebench.games.bridge_lab.engine import AnalysisResult, analyze_bridge

TIER_PRIMARY_BANDS: dict[Tier, tuple[float, float]] = {
    "easy": (100.0, 500.0),
    "medium": (1000.0, 1900.0),
    "hard": (2000.0, 5000.0),
}

_BASE_RULES: list[str] = [
    "SI units: m, N, Pa, kg. +x right, +y up. Full axle loads act on this equivalent 2D plane. This is a deterministic small-displacement linear elastic, quasi-static game, without inertia or wheel dynamics.",
    "The frozen supports, deckNodes, fixedMembers, buildBounds, noBuildZones and material quotas are authoritative. Submit only added nodes and members. Nodes use IDs N1..N999 and the stated grid; members use unique IDs. All joints are pinned.",
    "Members connect by matching node IDs. Crossings without a shared endpoint, overlaps, duplicate bars, and passing through a third node are illegal. Every added node initially needs at least three incident, non-collinear members and connection to the structure.",
    "Euler capacity uses the ENTIRE connected collinear chain and its minimum E*I, regardless of bracing: pi^2*min(E*I)/length^2. Compression capacity=min(Euler,A*compression_Pa); tension=A*tension_Pa. Adding intermediate nodes does not shorten that chain.",
    "All member self-weight and panel dead load are included. Panels are independent simply supported beams; vehicle forces go to their end joints. Displacement includes joint movement and local panel bending. All member, beam and displacement limits must pass at every sampled position, including axle-on-node events.",
    "Total price includes deck panels and fixed chords as well as added members, without rounding. Exactly two submit calls: a complete first design and at most one complete revision. Illegal designs spend an attempt. No external tools, hidden geometry or reference solutions are available.",
]

_DAMAGE_RULE = (
    "First test the intact bridge, then remove EACH added ordinary member separately and repeat "
    "the entire crossing. Fixed chords, panels and supports remain. Each residual structure must "
    "be stable and pass all limits. Initial degree>=3 is a construction rule only; it is not "
    "reapplied after removal. Cost remains the full original purchase cost. No fracture impulse is simulated."
)

_MECHANISM_RULE = (
    "One cylinder joins A0 to mechanism.actuator_node. Ordinary members may not connect A0. "
    "The cylinder has its own pin-to-pin Euler length; mass and price use its maximum installed "
    "length over the full motion. Submit integer open_deg. The truck stops at cargoFront_m, "
    "remains fixed to the deck during lifting, drives off at the high dock, then the empty bridge "
    "lowers and another truck crosses. The far bearing is removed during motion; docking permits "
    "vertical support only within tolerance. All intermediate angles, stroke extrema, cylinder "
    "interference and clearances are checked."
)

_ASSEMBLY_BASE_RULES: list[str] = [
    "This assembly uses two independently supported leaves. Each leaf is designed in LOCAL coordinates (x towards its tip, y upwards at angle 0). World point: (originX + direction*(x*cos(a)-y*sin(a)), x*sin(a)+y*cos(a)). No ordinary member may join the leaves or their ground anchors. Root nodes and members must be empty; put each complete nodes/members/mechanism design in assembly.left and assembly.right.",
    "Each mechanism.open_deg specifies its installed operating envelope: every stage angle must lie in [0,open_deg], up to 80 degrees. Each cylinder is charged and weighed at the maximum length within that envelope. At each stage move the two leaves sequentially in order, then execute action. All intermediate poses must be collision-free and within strength, stroke and displacement limits. The initial pose is also tested. Each leaf is held by its own cylinder; tip docking enables road transfer but transfers NO structural force between leaves. No artificial tip support is added.",
    "Closed/joined tips must be within alignmentTolerance_m. Road-to-road and exit-dock alignment also include the elastic tip displacement under each axle position. Contact of the two road tips is allowed; crossing or overlapping members/decks elsewhere is illegal. Vehicle axles are advanced continuously along the connected deck path during a crossing/transfer; during motion the parked vehicle stays attached to its current leaf. After a transfer the truck reverses to drive out through the right tip; axle order is preserved. No vehicle coordinates may be submitted.",
]

_DRAWBRIDGE_RULE = (
    "The complete sequence is an initial closed-deck crossing, then action ship at an opened pose, "
    "then action cross at [0,0]. Submit exactly these two stages. Ship clearance applies to every "
    "member, cylinder and panel of both leaves; the return vehicle follows the same complete "
    "connected road. Cylinders hold each leaf both when closed and when open."
)

_THREE_DOCKS_RULE = (
    "Deliver trucks in deliveries order. Exactly seven stages: transfer,deliver,transfer,deliver,"
    "transfer,deliver,reset. Before each transfer, an empty left leaf must be at angle 0 to receive "
    "the next truck; it drives to parkingFront_m BEFORE either leaf moves. At transfer, tips must "
    "meet and the truck drives across onto the right leaf to the same local parking position. At "
    "deliver, the right tip must match that truck's dock and the vehicle drives out along the right "
    "tip. The left leaf must return to 0 before the next loading. Final reset must restore "
    "initialAngles_deg with all three trucks delivered. Docks do not support structural loads."
)


def _check_deadline(deadline_mono: float | None, label: str) -> None:
    if deadline_mono is not None and time.monotonic() >= deadline_mono:
        raise TimeoutError(f"bridge_lab generation exceeded deadline for {label}.")


def compute_primary_metric(
    tier: Tier,
    *,
    span_m: float,
    load_kn: float,
    kind: str,
) -> float:
    """Compute strictly tier-banded monotonic difficulty_metrics['primary']."""
    if tier == "easy":
        base = 100.0 + (25.0 if kind == "damage" else 0.0)
        return round(base + span_m * 5.0 + load_kn * 0.5, 3)
    if tier == "medium":
        base = 1000.0 + (150.0 if kind == "mechanism" else 0.0)
        return round(base + span_m * 10.0 + load_kn * 1.0, 3)
    base = 2000.0 + (200.0 if kind == "assembly" else 0.0)
    return round(base + span_m * 10.0 + load_kn * 1.0, 3)


def _make_profiles(
    *,
    c_i_m4: float = 1e-5,
    p_area: float = 0.0025,
    p_i_m4: float = 1.25e-5,
    p_price: float = 65.0,
    include_p: bool = False,
) -> dict[str, dict[str, float]]:
    profiles: dict[str, dict[str, float]] = {
        "L": {
            "E_Pa": 200e9,
            "tension_Pa": 150e6,
            "compression_Pa": 150e6,
            "density_kg_m3": 7850,
            "A_m2": 0.0004,
            "I_m4": 1.3e-7,
            "price_per_m": 14,
        },
        "H": {
            "E_Pa": 200e9,
            "tension_Pa": 150e6,
            "compression_Pa": 150e6,
            "density_kg_m3": 7850,
            "A_m2": 0.001,
            "I_m4": 1.1e-6,
            "price_per_m": 26,
        },
        "C": {
            "E_Pa": 200e9,
            "tension_Pa": 150e6,
            "compression_Pa": 150e6,
            "density_kg_m3": 7850,
            "A_m2": 0.0016,
            "I_m4": c_i_m4,
            "price_per_m": 18,
        },
    }
    if include_p:
        profiles["P"] = {
            "E_Pa": 200e9,
            "A_m2": p_area,
            "I_m4": p_i_m4,
            "tension_Pa": 65e6,
            "compression_Pa": 65e6,
            "density_kg_m3": 7850,
            "price_per_m": p_price,
        }
    return profiles


def _deck_nodes_and_members(
    n_panels: int, panel_w: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    deck_nodes = [
        {"id": f"D{i}", "x_m": round(i * panel_w, 6), "y_m": 0.0}
        for i in range(n_panels + 1)
    ]
    fixed_members = [
        {"id": f"c{i}", "a": f"D{i}", "b": f"D{i + 1}", "profile": "C"}
        for i in range(n_panels)
    ]
    return deck_nodes, fixed_members


def _used_h_length(problem: dict[str, Any], design: dict[str, Any]) -> float:
    if "assembly" in design:
        total = 0.0
        for li, lf in enumerate(problem["advanced"]["leaves"]):
            side = lf["id"]
            sub_p = lf["problem"]
            sub_d = design["assembly"][side]
            total = max(total, _used_h_length(sub_p, sub_d))
        return total
    nmap = {
        n["id"]: n
        for n in list(problem["deckNodes"])
        + list(problem.get("anchorNodes") or [])
        + list(design["nodes"])
    }
    total = 0.0
    for m in design["members"]:
        if m["profile"] == "H":
            a, b = nmap[m["a"]], nmap[m["b"]]
            total += math.hypot(b["x_m"] - a["x_m"], b["y_m"] - a["y_m"])
    return total


def _upgrade_to_pass(
    problem: dict[str, Any],
    design: dict[str, Any],
    deadline_mono: float | None,
    label: str,
) -> tuple[AnalysisResult, dict[str, Any]]:
    """Iteratively upgrade bottlenecks from 'L' to 'H' until analyze_bridge passes."""
    cur = copy.deepcopy(design)
    for _ in range(48):
        _check_deadline(deadline_mono, label)
        res = analyze_bridge(problem, cur)
        if res.valid and res.passed:
            return res, cur
        if not res.valid or not res.first_failure:
            return res, cur
        lim = res.first_failure["limit"]
        mid = str(lim.get("id", ""))
        kind = str(lim.get("kind", ""))
        changed = False

        if "assembly" in cur:
            if "/" in mid:
                side, local_id = mid.split("/", 1)
                if side in ("left", "right"):
                    for m in cur["assembly"][side]["members"]:
                        if m["id"] == local_id and m["profile"] == "L":
                            m["profile"] = "H"
                            changed = True
                            break
                    if not changed:
                        for m in cur["assembly"][side]["members"]:
                            if m["profile"] == "L":
                                m["profile"] = "H"
                                changed = True
                                break
            if not changed and kind in ("dock_alignment", "mechanism_displacement", "deflection"):
                for side in ("left", "right"):
                    for m in cur["assembly"][side]["members"]:
                        if m["profile"] == "L":
                            m["profile"] = "H"
                            changed = True
                            break
                    if changed:
                        break
        else:
            for m in cur["members"]:
                if m["id"] == mid and m["profile"] == "L":
                    m["profile"] = "H"
                    changed = True
                    break
            if not changed:
                # Upgrade another 'L' member (e.g., same collinear chain or deflection driver)
                for m in cur["members"]:
                    if m["profile"] == "L":
                        m["profile"] = "H"
                        changed = True
                        break
        if not changed:
            return res, cur
    return analyze_bridge(problem, cur), cur


def _non_collinear_arch_nodes(
    xs: list[float],
    ys: list[float],
    prefix: str = "N",
) -> list[dict[str, Any]]:
    """Create nodes on 0.5m grid ensuring no three consecutive added nodes are collinear."""
    nodes: list[dict[str, Any]] = []
    for idx, (x, y_raw) in enumerate(zip(xs, ys), start=1):
        y = round(y_raw * 2.0) / 2.0
        if len(nodes) >= 2:
            x0, y0 = nodes[-2]["x_m"], nodes[-2]["y_m"]
            x1, y1 = nodes[-1]["x_m"], nodes[-1]["y_m"]
            if abs((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) < 1e-6:
                delta = 0.5 if y < 0 else -0.5
                y = y + delta if abs(y) > 1.0 else y - delta
        nodes.append({"id": f"{prefix}{idx}", "x_m": round(x, 6), "y_m": round(y, 6)})
    return nodes


def _build_pratt_or_warren_members(
    n_panels: int,
    n_nodes: int,
    *,
    default_prof: str = "L",
    chord_prof: str = "L",
) -> list[dict[str, Any]]:
    """Build non-crossing triangulated truss connecting D0..Dn and N1..N{n_nodes}."""
    members: list[dict[str, Any]] = []
    mid = 1
    for i in range(1, n_nodes + 1):
        members.append({"id": f"m{mid}", "a": f"D{i - 1}", "b": f"N{i}", "profile": chord_prof})
        mid += 1
        members.append({"id": f"m{mid}", "a": f"D{i}", "b": f"N{i}", "profile": default_prof})
        mid += 1
        if i > 1:
            members.append({"id": f"m{mid}", "a": f"N{i - 1}", "b": f"N{i}", "profile": chord_prof})
            mid += 1
    members.append(
        {"id": f"m{mid}", "a": f"D{n_panels}", "b": f"N{n_nodes}", "profile": chord_prof}
    )
    return members


def _finalize_problem_and_witness(
    problem: dict[str, Any],
    design: dict[str, Any],
    *,
    tier: Tier,
    index: int,
    seed: int,
    load_kn: float,
    kind: str,
    rng: random.Random,
    deadline_mono: float | None,
) -> PuzzleSpec:
    res, final_design = _upgrade_to_pass(problem, design, deadline_mono, f"{tier}-{index:02d}")
    if not (res.valid and res.passed):
        raise RuntimeError(
            f"Generated {tier}-{index:02d} ({kind}) failed witness verification: "
            f"valid={res.valid}, issues={res.issues}, first_failure={res.first_failure}"
        )

    ref_cost = float(res.cost)
    headroom = rng.uniform(1.45, 1.80) if tier == "easy" else rng.uniform(1.35, 1.65)
    problem["budget"] = float(math.ceil((ref_cost * headroom) / 10.0) * 10.0)

    if "assembly" in final_design:
        for lf in problem["advanced"]["leaves"]:
            side = lf["id"]
            sub_p = lf["problem"]
            used_h = _used_h_length(sub_p, final_design["assembly"][side])
            sub_p["profileLimits_m"] = {"H": round(used_h * 1.6 + 6.0, 1)}
    else:
        used_h = _used_h_length(problem, final_design)
        problem["profileLimits_m"] = {"H": round(used_h * 1.5 + 6.0, 1)}

    # Check the post-budget / post-quota constraints without re-running full FEA sweep;
    # suites.generator / verify_puzzle performs independent full verification.
    if ref_cost > float(problem["budget"]) + 1e-8:
        raise RuntimeError(f"Final budget {problem['budget']} < reference cost {ref_cost}")

    span_m = float(problem["span_m"])
    primary = compute_primary_metric(tier, span_m=span_m, load_kn=load_kn, kind=kind)
    payload = {"problem": problem}
    witness = {
        "tool_calls": [
            {
                "name": "submit",
                "arguments": {
                    "design": final_design,
                    "explanation": f"Verified {kind} truss design with cost {ref_cost:.2f}.",
                },
            }
        ],
        "reference_cost": ref_cost,
    }
    return PuzzleSpec(
        id=f"bridge_lab-{tier}-{index:02d}",
        game_id="bridge_lab",
        tier=tier,
        seed=seed,
        payload=payload,
        witness=witness,
        puzzle_hash=compute_puzzle_hash("bridge_lab", payload, "1.0"),
        difficulty_metrics={
            "primary": primary,
            "span_m": span_m,
            "reference_cost": ref_cost,
            "kind": kind,
            "load_kn": round(load_kn, 2),
        },
    )


def _gen_easy_static(rng: random.Random, index: int, seed: int, deadline_mono: float | None) -> PuzzleSpec:
    panel_w = rng.choice([2.0, 2.5, 3.0])
    n_panels = rng.choice([4, 5]) if panel_w >= 2.5 else rng.choice([5, 6])
    span_m = round(panel_w * n_panels, 6)
    above = rng.choice([True, False])
    axle_n = float(rng.choice([11000, 11500, 12000, 12500, 13000, 13500, 14000]) + (index * 100))
    depth = float(rng.choice([2.5, 3.0]))
    max_len = max(5.0, math.ceil(math.hypot(panel_w, depth) * 2.0) / 2.0 + 0.5)

    deck_nodes, fixed_members = _deck_nodes_and_members(n_panels, panel_w)
    no_build: list[dict[str, Any]] = []
    if not above:
        no_build.append(
            {
                "id": "ceiling",
                "label": "Low overhead clearance",
                "minX_m": 0.0,
                "maxX_m": span_m,
                "minY_m": 0.5,
                "maxY_m": 5.0,
            }
        )

    xs = [i * panel_w for i in range(1, n_panels)]
    sign = 1.0 if above else -1.0
    ys = [
        sign * (depth - (0.5 if (i == 1 or i == n_panels - 1) and n_panels >= 5 else 0.0))
        for i in range(1, n_panels)
    ]
    nodes = _non_collinear_arch_nodes(xs, ys, prefix="N")
    members = _build_pratt_or_warren_members(
        n_panels, len(nodes), default_prof="L", chord_prof="H" if above else "L"
    )
    design = {"nodes": nodes, "members": members}

    problem: dict[str, Any] = {
        "version": "bridge-lab",
        "title": f"{span_m:g}m {'Overhead' if above else 'Underslung'} Span",
        "span_m": span_m,
        "grid_m": 0.5,
        "depth_m": 4,
        "maxMemberLength_m": max_len,
        "maxNodes": 30,
        "maxMembers": 90,
        "budget": 10000.0,
        "gravity_m_s2": 9.81,
        "maxDeflection_m": 0.03,
        "sampleStep_m": 0.1,
        "deckNodes": deck_nodes,
        "fixedMembers": fixed_members,
        "supports": [
            {"node": "D0", "x": True, "y": True},
            {"node": f"D{n_panels}", "x": False, "y": True},
        ],
        "profiles": _make_profiles(c_i_m4=1e-5),
        "buildProfiles": ["L", "H"],
        "deck": {
            "E_Pa": 200e9,
            "I_m4": 8e-6,
            "deadLoad_N_m": 500,
            "price_per_m": 28,
            "momentCapacity_Nm": 12000,
            "shearCapacity_N": 19000,
        },
        "axles": [
            {"offset_m": 0.0, "load_N": axle_n},
            {"offset_m": 2.5, "load_N": axle_n},
        ],
        "rules": list(_BASE_RULES),
        "buildBounds": {"minX_m": 0.0, "maxX_m": span_m, "minY_m": -4.0, "maxY_m": 4.0},
        "nodeSideOffset_m": 1e-5,
        "advanced": {"kind": "static"},
        "profileLimits_m": {"H": 40.0},
    }
    if no_build:
        problem["noBuildZones"] = no_build

    return _finalize_problem_and_witness(
        problem,
        design,
        tier="easy",
        index=index,
        seed=seed,
        load_kn=2.0 * axle_n / 1000.0,
        kind="static",
        rng=rng,
        deadline_mono=deadline_mono,
    )


def _gen_easy_damage(rng: random.Random, index: int, seed: int, deadline_mono: float | None) -> PuzzleSpec:
    panel_w = rng.choice([2.0, 2.5, 3.0])
    n_panels = 4
    span_m = round(panel_w * n_panels, 6)
    axle_n = float(rng.choice([10000, 10500, 11000, 11500, 12000]) + (index * 100))
    h_top = float(rng.choice([2.0, 2.5, 3.0]))
    h_bot = float(rng.choice([1.5, 2.0]))
    max_len = max(5.0, math.ceil(math.hypot(panel_w, max(h_top, h_bot)) * 2.0) / 2.0 + 0.5)

    deck_nodes, fixed_members = _deck_nodes_and_members(n_panels, panel_w)
    nodes = [
        {"id": "N1", "x_m": panel_w, "y_m": h_top},
        {"id": "N2", "x_m": 2 * panel_w, "y_m": h_top},
        {"id": "N3", "x_m": 3 * panel_w, "y_m": h_top},
        {"id": "N4", "x_m": panel_w, "y_m": -h_bot},
        {"id": "N5", "x_m": 2 * panel_w, "y_m": -h_bot},
        {"id": "N6", "x_m": 3 * panel_w, "y_m": -h_bot},
    ]
    members = [
        {"id": "t1", "a": "D0", "b": "N1", "profile": "H"},
        {"id": "t2", "a": "D1", "b": "N1", "profile": "L"},
        {"id": "t3", "a": "N1", "b": "N2", "profile": "H"},
        {"id": "t4", "a": "D1", "b": "N2", "profile": "L"},
        {"id": "t5", "a": "D2", "b": "N2", "profile": "L"},
        {"id": "t6", "a": "D3", "b": "N2", "profile": "L"},
        {"id": "t7", "a": "N2", "b": "N3", "profile": "H"},
        {"id": "t8", "a": "D3", "b": "N3", "profile": "L"},
        {"id": "t9", "a": "N3", "b": "D4", "profile": "H"},
        {"id": "b1", "a": "D0", "b": "N4", "profile": "L"},
        {"id": "b2", "a": "D1", "b": "N4", "profile": "H"},
        {"id": "b3", "a": "N4", "b": "N5", "profile": "L"},
        {"id": "b4", "a": "D1", "b": "N5", "profile": "L"},
        {"id": "b5", "a": "D2", "b": "N5", "profile": "L"},
        {"id": "b6", "a": "D3", "b": "N5", "profile": "L"},
        {"id": "b7", "a": "N5", "b": "N6", "profile": "L"},
        {"id": "b8", "a": "D3", "b": "N6", "profile": "H"},
        {"id": "b9", "a": "N6", "b": "D4", "profile": "L"},
    ]
    design = {"nodes": nodes, "members": members}

    problem: dict[str, Any] = {
        "version": "bridge-lab",
        "title": f"{span_m:g}m Single-Member Damage Resilience",
        "span_m": span_m,
        "grid_m": 0.5,
        "depth_m": 4,
        "maxMemberLength_m": max_len,
        "maxNodes": 30,
        "maxMembers": 90,
        "budget": 10000.0,
        "gravity_m_s2": 9.81,
        "maxDeflection_m": 0.03,
        "sampleStep_m": 0.1,
        "deckNodes": deck_nodes,
        "fixedMembers": fixed_members,
        "supports": [
            {"node": "D0", "x": True, "y": True},
            {"node": "D4", "x": False, "y": True},
        ],
        "profiles": _make_profiles(c_i_m4=1e-5),
        "buildProfiles": ["L", "H"],
        "deck": {
            "E_Pa": 200e9,
            "I_m4": 8e-6,
            "deadLoad_N_m": 500,
            "price_per_m": 28,
            "momentCapacity_Nm": 12000,
            "shearCapacity_N": 19000,
        },
        "axles": [
            {"offset_m": 0.0, "load_N": axle_n},
            {"offset_m": 2.5, "load_N": axle_n},
        ],
        "rules": list(_BASE_RULES) + [_DAMAGE_RULE],
        "buildBounds": {"minX_m": 0.0, "maxX_m": span_m, "minY_m": -4.0, "maxY_m": 4.0},
        "nodeSideOffset_m": 1e-5,
        "advanced": {"kind": "damage"},
        "damage": {"kind": "any-single-added-member"},
        "profileLimits_m": {"H": 50.0},
    }

    return _finalize_problem_and_witness(
        problem,
        design,
        tier="easy",
        index=index,
        seed=seed,
        load_kn=2.0 * axle_n / 1000.0,
        kind="damage",
        rng=rng,
        deadline_mono=deadline_mono,
    )


def _gen_medium_clearance(rng: random.Random, index: int, seed: int, deadline_mono: float | None) -> PuzzleSpec:
    panel_w = 2.0
    n_panels = rng.choice([7, 8, 9, 10])
    span_m = panel_w * n_panels
    axle_n = float(rng.choice([10000, 10500, 11000, 11500, 12000]) + (index * 100))
    two_windows = rng.choice([True, False])

    deck_nodes, fixed_members = _deck_nodes_and_members(n_panels, panel_w)
    no_build: list[dict[str, Any]] = [
        {
            "id": "ceiling",
            "label": "Low overhead ceiling",
            "minX_m": 0.0,
            "maxX_m": span_m,
            "minY_m": 0.5,
            "maxY_m": 5.0,
        },
        {
            "id": "left-window",
            "label": "Left navigation window",
            "minX_m": 3.0,
            "maxX_m": 4.0,
            "minY_m": -5.0,
            "maxY_m": -1.5,
        },
    ]
    if two_windows:
        no_build.append(
            {
                "id": "right-window",
                "label": "Right navigation window",
                "minX_m": span_m - 4.0,
                "maxX_m": span_m - 3.0,
                "minY_m": -5.0,
                "maxY_m": -1.5,
            }
        )

    xs = [i * panel_w for i in range(1, n_panels)]
    ys: list[float] = []
    for i in range(1, n_panels):
        x = i * panel_w
        if x <= 4.0 or (two_windows and x >= span_m - 4.0):
            ys.append(-1.5)
        elif x >= span_m - 2.0:
            ys.append(-2.0)
        else:
            frac = abs(x - span_m / 2.0) / max(1.0, span_m / 2.0)
            depth = -3.0 + 1.0 * frac
            ys.append(round(depth * 2.0) / 2.0)
    nodes = _non_collinear_arch_nodes(xs, ys, prefix="N")
    # Clamp any window-adjacent nodes to stay >= -1.5
    for nd in nodes:
        if nd["x_m"] <= 4.0 or (two_windows and nd["x_m"] >= span_m - 4.0):
            nd["y_m"] = -1.5
    members = _build_pratt_or_warren_members(n_panels, len(nodes), default_prof="L", chord_prof="L")
    design = {"nodes": nodes, "members": members}

    problem: dict[str, Any] = {
        "version": "bridge-lab",
        "title": f"{span_m:g}m Clearance-Constrained Long Span",
        "span_m": span_m,
        "grid_m": 0.5,
        "depth_m": 4,
        "maxMemberLength_m": 5.0,
        "maxNodes": 30,
        "maxMembers": 90,
        "budget": 10000.0,
        "gravity_m_s2": 9.81,
        "maxDeflection_m": 0.03,
        "sampleStep_m": 0.1,
        "deckNodes": deck_nodes,
        "fixedMembers": fixed_members,
        "supports": [
            {"node": "D0", "x": True, "y": True},
            {"node": f"D{n_panels}", "x": False, "y": True},
        ],
        "profiles": _make_profiles(c_i_m4=2e-5),
        "buildProfiles": ["L", "H"],
        "deck": {
            "E_Pa": 200e9,
            "I_m4": 8e-6,
            "deadLoad_N_m": 500,
            "price_per_m": 28,
            "momentCapacity_Nm": 12000,
            "shearCapacity_N": 19000,
        },
        "axles": [
            {"offset_m": 0.0, "load_N": axle_n},
            {"offset_m": 2.5, "load_N": axle_n},
            {"offset_m": 5.0, "load_N": axle_n},
        ],
        "rules": list(_BASE_RULES),
        "buildBounds": {"minX_m": 0.0, "maxX_m": span_m, "minY_m": -4.0, "maxY_m": 4.0},
        "nodeSideOffset_m": 1e-5,
        "advanced": {"kind": "static"},
        "noBuildZones": no_build,
        "profileLimits_m": {"H": 60.0},
    }

    return _finalize_problem_and_witness(
        problem,
        design,
        tier="medium",
        index=index,
        seed=seed,
        load_kn=3.0 * axle_n / 1000.0,
        kind="static",
        rng=rng,
        deadline_mono=deadline_mono,
    )


def _gen_medium_cargo_lift(rng: random.Random, index: int, seed: int, deadline_mono: float | None) -> PuzzleSpec:
    panel_w = 2.0
    n_panels = rng.choice([5, 6, 7])
    span_m = panel_w * n_panels
    target_deg = int(rng.choice([35, 40, 45, 50]))
    axle_n = float(rng.choice([14000, 14500, 15000, 15500, 16000, 16500, 17000]) + (index * 100))
    rad = math.radians(target_deg)

    deck_nodes, fixed_members = _deck_nodes_and_members(n_panels, panel_w)
    xs = [i * panel_w for i in range(1, n_panels)]
    ys = []
    for i in range(1, n_panels):
        frac = (i - 1) / max(1, n_panels - 2)
        ys.append(-(3.0 - 1.5 * frac))
    nodes = _non_collinear_arch_nodes(xs, ys, prefix="N")
    members = _build_pratt_or_warren_members(n_panels, len(nodes), default_prof="L", chord_prof="H")
    design = {
        "nodes": nodes,
        "members": members,
        "mechanism": {"actuator_node": "N1", "open_deg": target_deg},
    }

    problem: dict[str, Any] = {
        "version": "bridge-lab",
        "title": f"{span_m:g}m Hydraulic Cargo-Lift ({target_deg} deg Dock)",
        "span_m": span_m,
        "grid_m": 0.5,
        "depth_m": 4,
        "maxMemberLength_m": 5.0,
        "maxNodes": 30,
        "maxMembers": 90,
        "budget": 10000.0,
        "gravity_m_s2": 9.81,
        "maxDeflection_m": 0.045 if span_m >= 14.0 else 0.04,
        "sampleStep_m": 0.1,
        "deckNodes": deck_nodes,
        "fixedMembers": fixed_members,
        "supports": [
            {"node": "D0", "x": True, "y": True},
            {"node": f"D{n_panels}", "x": False, "y": True},
            {"node": "A0", "x": True, "y": True},
        ],
        "profiles": _make_profiles(c_i_m4=1e-5, p_area=0.003, p_i_m4=1.5e-5, p_price=70.0, include_p=True),
        "buildProfiles": ["L", "H"],
        "deck": {
            "E_Pa": 200e9,
            "I_m4": 8e-6,
            "deadLoad_N_m": 500,
            "price_per_m": 28,
            "momentCapacity_Nm": 13000,
            "shearCapacity_N": 23000,
        },
        "axles": [
            {"offset_m": 0.0, "load_N": axle_n},
            {"offset_m": 2.5, "load_N": axle_n},
        ],
        "rules": list(_BASE_RULES) + [_MECHANISM_RULE],
        "buildBounds": {"minX_m": 0.0, "maxX_m": span_m, "minY_m": -3.0, "maxY_m": -0.5},
        "nodeSideOffset_m": 1e-5,
        "advanced": {"kind": "static"},
        "anchorNodes": [{"id": "A0", "x_m": 0.0, "y_m": -4.0}],
        "profileLimits_m": {"H": 60.0},
        "mechanism": {
            "kind": "cargo-lift",
            "pivot": "D0",
            "actuatorAnchor": "A0",
            "actuatorProfile": "P",
            "minAngle_deg": 25,
            "maxAngle_deg": 65,
            "angleStep_deg": 1,
            "minLength_m": 1.0,
            "maxLength_m": 9.5,
            "maxStroke_m": 5.5,
            "actuatorBaseCost": 120,
            "viewBounds": {"minX_m": -5.0, "maxX_m": span_m + 2.0, "minY_m": -5.0, "maxY_m": span_m + 2.0},
            "cargoFront_m": span_m - 2.0,
            "dock": {
                "x_m": span_m * math.cos(rad),
                "y_m": span_m * math.sin(rad),
                "tolerance_m": 0.06,
            },
        },
    }

    return _finalize_problem_and_witness(
        problem,
        design,
        tier="medium",
        index=index,
        seed=seed,
        load_kn=2.0 * axle_n / 1000.0,
        kind="mechanism",
        rng=rng,
        deadline_mono=deadline_mono,
    )


def _gen_hard_load_cases(rng: random.Random, index: int, seed: int, deadline_mono: float | None) -> PuzzleSpec:
    panel_w = 2.0
    n_panels = rng.choice([8, 9, 10])
    span_m = panel_w * n_panels
    base_load = float(rng.choice([9500, 10000, 10500, 11000, 11500]) + (index * 50))

    deck_nodes, fixed_members = _deck_nodes_and_members(n_panels, panel_w)
    no_build = [
        {
            "id": "ceiling",
            "label": "Low overhead ceiling",
            "minX_m": 0.0,
            "maxX_m": span_m,
            "minY_m": 0.5,
            "maxY_m": 5.0,
        },
        {
            "id": "left-window",
            "label": "Left navigation window",
            "minX_m": 3.0,
            "maxX_m": 4.0,
            "minY_m": -5.0,
            "maxY_m": -1.5,
        },
        {
            "id": "right-window",
            "label": "Right navigation window",
            "minX_m": span_m - 4.0,
            "maxX_m": span_m - 3.0,
            "minY_m": -5.0,
            "maxY_m": -1.5,
        },
    ]

    xs = [i * panel_w for i in range(1, n_panels)]
    ys: list[float] = []
    for i in range(1, n_panels):
        x = i * panel_w
        if x <= 4.0 or x >= span_m - 4.0:
            ys.append(-1.5)
        else:
            frac = abs(x - span_m / 2.0) / max(1.0, span_m / 2.0)
            ys.append(round((-3.0 + 1.0 * frac) * 2.0) / 2.0)
    nodes = _non_collinear_arch_nodes(xs, ys, prefix="N")
    for nd in nodes:
        if nd["x_m"] <= 4.0 or nd["x_m"] >= span_m - 4.0:
            nd["y_m"] = -1.5
    members = _build_pratt_or_warren_members(n_panels, len(nodes), default_prof="L", chord_prof="H")
    design = {"nodes": nodes, "members": members}

    cases = [
        {
            "id": "short",
            "label": "Short heavy axle truck",
            "axles": [
                {"offset_m": 0.0, "load_N": base_load + 2000.0},
                {"offset_m": 1.0, "load_N": base_load + 2000.0},
            ],
        },
        {
            "id": "long",
            "label": "Long asymmetric heavy truck",
            "axles": [
                {"offset_m": 0.0, "load_N": base_load - 2000.0},
                {"offset_m": 5.0, "load_N": base_load + 2000.0},
                {"offset_m": 7.0, "load_N": base_load + 2000.0},
            ],
        },
        {
            "id": "convoy",
            "label": "Two-truck convoy",
            "axles": [
                {"offset_m": 0.0, "load_N": base_load},
                {"offset_m": 2.5, "load_N": base_load},
                {"offset_m": 8.0, "load_N": base_load},
                {"offset_m": 10.5, "load_N": base_load},
            ],
        },
    ]
    total_convoy_kn = 4.0 * base_load / 1000.0

    problem: dict[str, Any] = {
        "version": "bridge-lab",
        "title": f"{span_m:g}m Multi-Case Convoy Span",
        "span_m": span_m,
        "grid_m": 0.5,
        "depth_m": 4,
        "maxMemberLength_m": 5.0,
        "maxNodes": 30,
        "maxMembers": 90,
        "budget": 10000.0,
        "gravity_m_s2": 9.81,
        "maxDeflection_m": 0.03,
        "sampleStep_m": 0.1,
        "deckNodes": deck_nodes,
        "fixedMembers": fixed_members,
        "supports": [
            {"node": "D0", "x": True, "y": True},
            {"node": f"D{n_panels}", "x": False, "y": True},
        ],
        "profiles": _make_profiles(c_i_m4=2e-5),
        "buildProfiles": ["L", "H"],
        "deck": {
            "E_Pa": 200e9,
            "I_m4": 8e-6,
            "deadLoad_N_m": 500,
            "price_per_m": 28,
            "momentCapacity_Nm": 13000,
            "shearCapacity_N": 23000,
        },
        "axles": cases[0]["axles"],
        "rules": list(_BASE_RULES),
        "buildBounds": {"minX_m": 0.0, "maxX_m": span_m, "minY_m": -4.0, "maxY_m": 4.0},
        "nodeSideOffset_m": 1e-5,
        "advanced": {"kind": "load-cases", "cases": cases},
        "noBuildZones": no_build,
        "profileLimits_m": {"H": 80.0},
    }

    return _finalize_problem_and_witness(
        problem,
        design,
        tier="hard",
        index=index,
        seed=seed,
        load_kn=total_convoy_kn,
        kind="load-cases",
        rng=rng,
        deadline_mono=deadline_mono,
    )


def _make_leaf_problem_and_design(
    n_panels: int,
    *,
    up: bool,
    axle_n: float,
    act_node: str,
    open_deg: int,
    p_area: float = 0.003,
) -> tuple[dict[str, Any], dict[str, Any]]:
    panel_w = 2.0
    span_m = n_panels * panel_w
    deck_nodes, fixed_members = _deck_nodes_and_members(n_panels, panel_w)
    sign = 1.0 if up else -1.0
    xs = [i * panel_w for i in range(1, n_panels)]
    ys = []
    for i in range(1, n_panels):
        frac = (i - 1) / max(1, n_panels - 2)
        ys.append(sign * (3.0 - 1.5 * frac))
    nodes = _non_collinear_arch_nodes(xs, ys, prefix="N")
    members = _build_pratt_or_warren_members(n_panels, len(nodes), default_prof="H", chord_prof="H")

    leaf_prob: dict[str, Any] = {
        "version": "bridge-lab",
        "title": f"{span_m:g}m Leaf",
        "span_m": span_m,
        "grid_m": 0.5,
        "depth_m": 4,
        "maxMemberLength_m": 5.0,
        "maxNodes": 30,
        "maxMembers": 90,
        "budget": 10000.0,
        "gravity_m_s2": 9.81,
        "maxDeflection_m": 0.05,
        "sampleStep_m": 0.1,
        "deckNodes": deck_nodes,
        "fixedMembers": fixed_members,
        "supports": [
            {"node": "D0", "x": True, "y": True},
            {"node": "A0", "x": True, "y": True},
        ],
        "profiles": _make_profiles(c_i_m4=1e-5, p_area=p_area, p_i_m4=1.5e-5, p_price=75.0, include_p=True),
        "buildProfiles": ["L", "H"],
        "deck": {
            "E_Pa": 200e9,
            "I_m4": 8e-6,
            "deadLoad_N_m": 500,
            "price_per_m": 28,
            "momentCapacity_Nm": 12000,
            "shearCapacity_N": 19000,
        },
        "axles": [
            {"offset_m": 0.0, "load_N": axle_n},
            {"offset_m": 2.5, "load_N": axle_n},
        ],
        "rules": list(_BASE_RULES),
        "buildBounds": {
            "minX_m": 0.0,
            "maxX_m": span_m,
            "minY_m": 0.5 if up else -3.0,
            "maxY_m": 3.0 if up else -0.5,
        },
        "nodeSideOffset_m": 1e-5,
        "anchorNodes": [{"id": "A0", "x_m": 0.0, "y_m": -4.0}],
        "mechanism": {
            "kind": "drawbridge",
            "pivot": "D0",
            "actuatorAnchor": "A0",
            "actuatorProfile": "P",
            "minAngle_deg": 0,
            "maxAngle_deg": 80,
            "angleStep_deg": 1,
            "minLength_m": 1.0,
            "maxLength_m": 10.5,
            "maxStroke_m": 5.5,
            "actuatorBaseCost": 120,
            "viewBounds": {"minX_m": -5.0, "maxX_m": span_m + 2.0, "minY_m": -5.0, "maxY_m": span_m + 2.0},
        },
        "profileLimits_m": {"H": 80.0},
    }
    leaf_design = {
        "nodes": nodes,
        "members": members,
        "mechanism": {"actuator_node": act_node, "open_deg": open_deg},
    }
    return leaf_prob, leaf_design


def _gen_hard_assembly(
    rng: random.Random,
    index: int,
    seed: int,
    deadline_mono: float | None,
    *,
    task: str,
) -> PuzzleSpec:
    axle_n = float(rng.choice([13500, 14000, 14500, 15000, 15500]) + (index * 50))
    if task == "drawbridge":
        n_l = rng.choice([3, 4])
        n_r = rng.choice([4, 5])
        span_l = 2.0 * n_l
        span_r = 2.0 * n_r
        span_total = span_l + span_r
        open_l = int(rng.choice([60, 65]))
        open_r = int(rng.choice([60, 65]))
        l_prob, l_design = _make_leaf_problem_and_design(
            n_l, up=False, axle_n=axle_n, act_node="N1", open_deg=open_l
        )
        r_prob, r_design = _make_leaf_problem_and_design(
            n_r, up=False, axle_n=axle_n, act_node="N1", open_deg=open_r
        )
        deck_nodes, fixed_members = _deck_nodes_and_members(n_l + n_r, 2.0)
        boat_half = 2.0 if span_total <= 16.0 else 3.0
        boat = {
            "minX_m": span_l - boat_half,
            "maxX_m": span_l + boat_half,
            "minY_m": -5.0,
            "maxY_m": 6.0,
        }
        adv = {
            "kind": "assembly",
            "task": "drawbridge",
            "leaves": [
                {"id": "left", "originX_m": 0.0, "direction": 1, "problem": l_prob},
                {"id": "right", "originX_m": span_total, "direction": -1, "problem": r_prob},
            ],
            "initialAngles_deg": [0, 0],
            "maxStages": 4,
            "alignmentTolerance_m": 0.05,
            "angleStep_deg": 1,
            "parkingFront_m": min(6.0, span_l - 2.0),
            "boat": boat,
        }
        design = {
            "nodes": [],
            "members": [],
            "assembly": {
                "left": l_design,
                "right": r_design,
                "stages": [
                    {"angles_deg": [open_l, open_r], "order": ["left", "right"], "action": "ship"},
                    {"angles_deg": [0, 0], "order": ["right", "left"], "action": "cross"},
                ],
            },
        }
        rules = list(_BASE_RULES) + list(_ASSEMBLY_BASE_RULES) + [_DRAWBRIDGE_RULE]
        title = f"{span_total:g}m Asymmetric Twin-Leaf Drawbridge"
    else:
        n_l, n_r = 4, 5
        l_l, l_r = 8.0, 10.0
        span_total = float(rng.choice([14.0, 15.0]))
        n_span_panels = int(span_total // 2)
        deck_nodes, fixed_members = _deck_nodes_and_members(n_span_panels, 2.0)
        cos_r = (span_total**2 + l_r**2 - l_l**2) / (2.0 * span_total * l_r)
        a_r_join = math.degrees(math.acos(cos_r))
        a_l_join = math.degrees(math.asin(l_r * math.sin(math.radians(a_r_join)) / l_l))
        deliv_degs = rng.choice([[18.0, 36.0, 60.0], [20.0, 40.0, 62.0], [22.0, 42.0, 65.0]])
        init_r = 75
        l_prob, l_design = _make_leaf_problem_and_design(
            n_l, up=True, axle_n=axle_n, act_node="D2", open_deg=60, p_area=0.004
        )
        r_prob, r_design = _make_leaf_problem_and_design(
            n_r, up=True, axle_n=axle_n, act_node="D2", open_deg=init_r, p_area=0.004
        )
        l_prob["maxDeflection_m"] = 0.05
        r_prob["maxDeflection_m"] = 0.05
        deliveries = [
            {
                "id": f"truck-{k + 1}",
                "dock": {
                    "x_m": span_total - l_r * math.cos(math.radians(dg)),
                    "y_m": l_r * math.sin(math.radians(dg)),
                },
                "axles": [
                    {"offset_m": 0.0, "load_N": axle_n},
                    {"offset_m": 2.5, "load_N": axle_n},
                ],
            }
            for k, dg in enumerate(deliv_degs)
        ]
        adv = {
            "kind": "assembly",
            "task": "three-docks",
            "leaves": [
                {"id": "left", "originX_m": 0.0, "direction": 1, "problem": l_prob},
                {"id": "right", "originX_m": span_total, "direction": -1, "problem": r_prob},
            ],
            "initialAngles_deg": [0, init_r],
            "maxStages": 7,
            "alignmentTolerance_m": 0.06,
            "angleStep_deg": 1,
            "parkingFront_m": 6.0,
            "deliveries": deliveries,
        }
        design = {
            "nodes": [],
            "members": [],
            "assembly": {
                "left": l_design,
                "right": r_design,
                "stages": [
                    {"angles_deg": [a_l_join, a_r_join], "order": ["right", "left"], "action": "transfer"},
                    {"angles_deg": [0, deliv_degs[0]], "order": ["left", "right"], "action": "deliver"},
                    {"angles_deg": [a_l_join, a_r_join], "order": ["right", "left"], "action": "transfer"},
                    {"angles_deg": [0, deliv_degs[1]], "order": ["left", "right"], "action": "deliver"},
                    {"angles_deg": [a_l_join, a_r_join], "order": ["right", "left"], "action": "transfer"},
                    {"angles_deg": [0, deliv_degs[2]], "order": ["left", "right"], "action": "deliver"},
                    {"angles_deg": [0, init_r], "order": ["left", "right"], "action": "reset"},
                ],
            },
        }
        rules = list(_BASE_RULES) + list(_ASSEMBLY_BASE_RULES) + [_THREE_DOCKS_RULE]
        title = f"{span_total:g}m Multi-Dock Twin-Leaf Transfer"

    problem: dict[str, Any] = {
        "version": "bridge-lab",
        "title": title,
        "span_m": span_total,
        "grid_m": 0.5,
        "depth_m": 4,
        "maxMemberLength_m": 5.0,
        "maxNodes": 30,
        "maxMembers": 90,
        "budget": 15000.0,
        "gravity_m_s2": 9.81,
        "maxDeflection_m": 0.05,
        "sampleStep_m": 0.1,
        "deckNodes": deck_nodes,
        "fixedMembers": fixed_members,
        "supports": [
            {"node": "D0", "x": True, "y": True},
            {"node": deck_nodes[-1]["id"], "x": False, "y": True},
        ],
        "profiles": _make_profiles(c_i_m4=1e-5),
        "buildProfiles": ["L", "H"],
        "deck": {
            "E_Pa": 200e9,
            "I_m4": 8e-6,
            "deadLoad_N_m": 500,
            "price_per_m": 28,
            "momentCapacity_Nm": 12000,
            "shearCapacity_N": 19000,
        },
        "axles": [
            {"offset_m": 0.0, "load_N": axle_n},
            {"offset_m": 2.5, "load_N": axle_n},
        ],
        "rules": rules,
        "buildBounds": {"minX_m": 0.0, "maxX_m": span_total, "minY_m": -4.0, "maxY_m": 4.0},
        "nodeSideOffset_m": 1e-5,
        "advanced": adv,
    }

    return _finalize_problem_and_witness(
        problem,
        design,
        tier="hard",
        index=index,
        seed=seed,
        load_kn=2.0 * axle_n / 1000.0,
        kind="assembly",
        rng=rng,
        deadline_mono=deadline_mono,
    )


def generate_bridge_puzzle(
    tier: Tier,
    rng: random.Random,
    index: int,
    *,
    deadline_mono: float | None = None,
) -> PuzzleSpec:
    """Generate a single verified Bridge Lab puzzle and witness for the given tier."""
    _check_deadline(deadline_mono, f"{tier}-{index:02d}")
    puzzle_seed = rng.randint(1, 2**31 - 1)
    local_rng = random.Random(puzzle_seed)

    if tier == "easy":
        if index % 2 == 1:
            return _gen_easy_static(local_rng, index, puzzle_seed, deadline_mono)
        return _gen_easy_damage(local_rng, index, puzzle_seed, deadline_mono)
    if tier == "medium":
        if index % 2 == 1:
            return _gen_medium_clearance(local_rng, index, puzzle_seed, deadline_mono)
        return _gen_medium_cargo_lift(local_rng, index, puzzle_seed, deadline_mono)
    if tier == "hard":
        mod = index % 3
        if mod == 1:
            return _gen_hard_load_cases(local_rng, index, puzzle_seed, deadline_mono)
        if mod == 2:
            return _gen_hard_assembly(
                local_rng, index, puzzle_seed, deadline_mono, task="drawbridge"
            )
        return _gen_hard_assembly(
            local_rng, index, puzzle_seed, deadline_mono, task="three-docks"
        )
    raise ValueError(f"Unsupported Bridge Lab tier: {tier!r}")
