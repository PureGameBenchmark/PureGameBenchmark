"""Bridge-Lab FEM engine and animation tests (unittest + pytest compatible)."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from puregamebench.games.bridge_lab.anim import base_frame, build_frames
from puregamebench.games.bridge_lab.engine import (
    analyze_bridge,
    beam_analysis,
    build_solver,
    np as engine_np,
    validate_design,
)
from puregamebench.games.bridge_lab.plugin import _make_tools

_ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PROBLEMS_DIR = _ROOT_DIR / "tests" / "fixtures" / "bridge_lab"

# Statically determinate Pratt truss for 12m span (resilience.json)
_PRATT_DESIGN = {
    "nodes": [
        {"id": "N1", "x_m": 3, "y_m": 3},
        {"id": "N2", "x_m": 6, "y_m": 3},
        {"id": "N3", "x_m": 9, "y_m": 3},
    ],
    "members": [
        {"id": "m1", "a": "D0", "b": "N1", "profile": "L"},
        {"id": "m2", "a": "N1", "b": "N2", "profile": "L"},
        {"id": "m3", "a": "N2", "b": "N3", "profile": "L"},
        {"id": "m4", "a": "N3", "b": "D4", "profile": "L"},
        {"id": "m5", "a": "D1", "b": "N1", "profile": "L"},
        {"id": "m6", "a": "D2", "b": "N2", "profile": "L"},
        {"id": "m7", "a": "D3", "b": "N3", "profile": "L"},
        {"id": "m8", "a": "N1", "b": "D2", "profile": "L"},
        {"id": "m9", "a": "D2", "b": "N3", "profile": "L"},
    ],
}


def _load_problem(name: str) -> dict:
    return json.loads((PROBLEMS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _make_leaf(n_panels: int, open_deg: int = 60, y: float = -1.5, act: str = "N2", prof: str = "L") -> dict:
    nodes = [{"id": f"N{i}", "x_m": 2 * i, "y_m": y} for i in range(1, n_panels)]
    members = []
    mid = 1
    for i in range(1, n_panels):
        members.append({"id": f"m{mid}", "a": f"D{i-1}", "b": f"N{i}", "profile": prof}); mid += 1
        members.append({"id": f"m{mid}", "a": f"D{i}", "b": f"N{i}", "profile": prof}); mid += 1
        if i > 1:
            members.append({"id": f"m{mid}", "a": f"N{i-1}", "b": f"N{i}", "profile": prof}); mid += 1
    members.append({"id": f"m{mid}", "a": f"D{n_panels}", "b": f"N{n_panels-1}", "profile": prof})
    return {
        "nodes": nodes,
        "members": members,
        "mechanism": {"actuator_node": act, "open_deg": open_deg},
    }


class TestBridgeEngine(unittest.TestCase):
    def test_analyze_bridge_returns_expected_types(self):
        problem = _load_problem("resilience")
        result = analyze_bridge(problem, _PRATT_DESIGN)

        self.assertIsInstance(result.passed, bool)
        self.assertIsInstance(result.valid, bool)
        self.assertIsInstance(result.cost, float)
        self.assertIsInstance(result.issues, list)
        self.assertTrue(result.valid)
        self.assertFalse(result.passed)
        self.assertAlmostEqual(result.cost, 999.587878, places=4)
        self.assertIsNotNone(result.first_failure)
        self.assertEqual(result.first_failure["limit"]["kind"], "buckling")
        self.assertAlmostEqual(result.first_failure["limit"]["ratio"], 1.027503, places=4)

    def test_passing_static_bridge(self):
        problem = _load_problem("resilience")
        problem["advanced"] = {"kind": "static"}
        problem.pop("damage", None)
        # Upgrade top chords (m2, m3) and end diagonals (m1, m4) to H (within 26m quota)
        design = {
            "nodes": list(_PRATT_DESIGN["nodes"]),
            "members": [
                {**m, "profile": "H" if m["id"] in ("m1", "m2", "m3", "m4") else "L"}
                for m in _PRATT_DESIGN["members"]
            ],
        }
        res = analyze_bridge(problem, design)
        self.assertTrue(res.valid, f"Unexpected issues: {res.issues}")
        self.assertTrue(res.passed, f"Expected passing bridge, got: {res.first_failure}")
        self.assertIsNone(res.first_failure)

    def test_invalid_design_reports_issues(self):
        problem = _load_problem("resilience")
        bad_design = {
            "nodes": [{"id": "N1", "x_m": 3, "y_m": 3}],
            "members": [{"id": "m1", "a": "D0", "b": "NOEXIST", "profile": "L"}],
        }
        result = analyze_bridge(problem, bad_design)
        self.assertFalse(result.valid)
        self.assertGreater(len(result.issues), 0)

    def test_duplicate_node_float_vs_int_rejected(self):
        problem = _load_problem("resilience")
        dup_design = {
            "nodes": [{"id": "N1", "x_m": 3.0, "y_m": 0.0}],
            "members": [
                {"id": "m1", "a": "D0", "b": "N1", "profile": "L"},
                {"id": "m2", "a": "N1", "b": "D2", "profile": "L"},
                {"id": "m3", "a": "D1", "b": "N1", "profile": "L"},
            ],
        }
        res = validate_design(dup_design, problem)
        self.assertIsNone(res.get("design"))
        self.assertTrue(any("重合" in msg for msg in res["issues"]))

    def test_boolean_coord_rejected(self):
        problem = _load_problem("resilience")
        res = validate_design(
            {"nodes": [{"id": "N1", "x_m": True, "y_m": 1}], "members": []},
            problem,
        )
        self.assertIsNone(res.get("design"))

    def test_numpy_and_python_cholesky_match_and_catch_singular(self):
        problem = _load_problem("resilience")
        nodes = list(problem["deckNodes"]) + list(_PRATT_DESIGN["nodes"])
        members = list(problem["fixedMembers"]) + list(_PRATT_DESIGN["members"])

        # Compare numpy and pure-Python solver on valid truss
        sol_py = build_solver(nodes, members, problem["profiles"], problem["supports"], use_numpy=False)
        f = [0.0] * (2 * len(nodes))
        f[2 * 2 + 1] = -10000.0
        r_py = sol_py(f)
        if engine_np is not None:
            sol_np = build_solver(nodes, members, problem["profiles"], problem["supports"], use_numpy=True)
            r_np = sol_np(f)
            for u_a, u_b in zip(r_py["u"], r_np["u"]):
                self.assertAlmostEqual(u_a, u_b, places=10)

        # Singular unbraced mechanism: both numpy and pure-Python paths must raise RuntimeError
        mech_members = [m for m in members if m["id"] not in ("m8", "m9")]
        with self.assertRaises(RuntimeError):
            build_solver(nodes, mech_members, problem["profiles"], problem["supports"], use_numpy=False)
        if engine_np is not None:
            with self.assertRaises(RuntimeError):
                build_solver(nodes, mech_members, problem["profiles"], problem["supports"], use_numpy=True)

        # End-to-end analyze_bridge handles singular mechanism gracefully without crashing
        prob_static = dict(problem)
        prob_static["advanced"] = {"kind": "static"}
        prob_static.pop("damage", None)
        mech_design = {
            "nodes": list(_PRATT_DESIGN["nodes"]),
            "members": [m for m in _PRATT_DESIGN["members"] if m["id"] not in ("m8", "m9")],
        }
        result = analyze_bridge(prob_static, mech_design)
        self.assertTrue(result.valid)
        self.assertFalse(result.passed)
        self.assertGreater(len(result.issues), 0)

    def test_beam_analysis_interior_moment_peak(self):
        # Simply supported beam span=10, w=1000 N/m, point load 1000 N at x=1.0
        # Exact peak at xm = 4.9 -> M(4.9) = 13005.0
        ba = beam_analysis(span=10.0, EI=1e7, w=1000.0, point_loads=[{"x_m": 1.0, "force_N": 1000.0}])
        self.assertAlmostEqual(ba["maxMoment"], 13005.0, places=5)

    def test_no_build_zones_strict_interior_vs_boundary(self):
        problem = _load_problem("convoy")
        # ceiling zone is minY_m=0.5..5; node strictly inside at y=1.0 must be rejected
        bad_design = {
            "nodes": [{"id": "N1", "x_m": 6, "y_m": 1.0}],
            "members": [
                {"id": "m1", "a": "D2", "b": "N1", "profile": "L"},
                {"id": "m2", "a": "D3", "b": "N1", "profile": "L"},
                {"id": "m3", "a": "D4", "b": "N1", "profile": "L"},
            ],
        }
        res = validate_design(bad_design, problem)
        self.assertIsNone(res.get("design"))
        self.assertTrue(any("禁建区" in msg for msg in res["issues"]))

        # Node exactly on boundary y=0.5 is allowed (matching JS Hz strict interior test)
        boundary_design = {
            "nodes": [{"id": "N1", "x_m": 6, "y_m": 0.5}],
            "members": [
                {"id": "m1", "a": "D2", "b": "N1", "profile": "L"},
                {"id": "m2", "a": "D3", "b": "N1", "profile": "L"},
                {"id": "m3", "a": "D4", "b": "N1", "profile": "L"},
            ],
        }
        res_b = validate_design(boundary_design, problem)
        self.assertIsNotNone(res_b.get("design"), f"Boundary node should be allowed, got: {res_b['issues']}")

    def test_load_cases_evaluated_matches_js(self):
        problem = _load_problem("convoy")
        nodes = [
            {"id": "N1", "x_m": 2, "y_m": -1.0},
            {"id": "N2", "x_m": 5, "y_m": -1.0},
            {"id": "N3", "x_m": 8, "y_m": -2.0},
            {"id": "N4", "x_m": 10, "y_m": -2.0},
            {"id": "N5", "x_m": 13, "y_m": -1.0},
            {"id": "N6", "x_m": 16, "y_m": -1.0},
        ]
        members = [
            {"id": "m1", "a": "D0", "b": "N1", "profile": "L"},
            {"id": "m2", "a": "D1", "b": "N1", "profile": "L"},
            {"id": "m3", "a": "D2", "b": "N1", "profile": "L"},
            {"id": "m4", "a": "N1", "b": "N2", "profile": "L"},
            {"id": "m5", "a": "D2", "b": "N2", "profile": "L"},
            {"id": "m6", "a": "D3", "b": "N2", "profile": "L"},
            {"id": "m7", "a": "N2", "b": "N3", "profile": "L"},
            {"id": "m8", "a": "D3", "b": "N3", "profile": "L"},
            {"id": "m9", "a": "D4", "b": "N3", "profile": "L"},
            {"id": "m10", "a": "N3", "b": "N4", "profile": "L"},
            {"id": "m11", "a": "D4", "b": "N4", "profile": "L"},
            {"id": "m12", "a": "D5", "b": "N4", "profile": "L"},
            {"id": "m13", "a": "D6", "b": "N4", "profile": "L"},
            {"id": "m14", "a": "N4", "b": "N5", "profile": "L"},
            {"id": "m15", "a": "D6", "b": "N5", "profile": "L"},
            {"id": "m16", "a": "D7", "b": "N5", "profile": "L"},
            {"id": "m17", "a": "N5", "b": "N6", "profile": "L"},
            {"id": "m18", "a": "D7", "b": "N6", "profile": "L"},
            {"id": "m19", "a": "D8", "b": "N6", "profile": "L"},
            {"id": "m20", "a": "D9", "b": "N6", "profile": "L"},
        ]
        res = analyze_bridge(problem, {"nodes": nodes, "members": members})
        self.assertTrue(res.valid)
        self.assertFalse(res.passed)
        self.assertIsNotNone(res.first_failure)
        self.assertEqual(res.first_failure["case_id"], "short")
        self.assertEqual(res.first_failure["limit"]["kind"], "deflection")
        self.assertEqual(res.first_failure["limit"]["id"], "p2")
        self.assertAlmostEqual(res.first_failure["limit"]["ratio"], 1.008463, places=4)
        self.assertAlmostEqual(res.cost, 1435.75348, places=4)

    def test_cargo_lift_tool_schema_and_exact_js_match(self):
        problem = _load_problem("cargo-lift")
        tools = _make_tools(problem)
        design_props = tools[0]["parameters"]["properties"]["design"]["properties"]
        self.assertIn("mechanism", design_props)

        res_bad = validate_design({"nodes": [], "members": []}, problem)
        self.assertIsNone(res_bad.get("design"))
        self.assertTrue(any("mechanism" in msg for msg in res_bad["issues"]))

        deep_lift = _make_leaf(6, open_deg=45, y=-2.5, act="N2", prof="L")
        res_lift = analyze_bridge(problem, deep_lift)
        self.assertTrue(res_lift.valid, f"Unexpected issues: {res_lift.issues}")
        self.assertFalse(res_lift.passed)
        self.assertAlmostEqual(res_lift.cost, 1638.110463, places=4)
        self.assertEqual(res_lift.first_failure["frame"], 119)
        self.assertEqual(res_lift.first_failure["limit"]["kind"], "buckling")
        self.assertEqual(res_lift.first_failure["limit"]["id"], "m8")
        self.assertAlmostEqual(res_lift.first_failure["limit"]["ratio"], 19.353835, places=4)

    def test_twin_leaf_and_three_docks_assembly_exact_js_match(self):
        # 1. twin-leaf
        twin_prob = _load_problem("twin-leaf")
        res_bad = validate_design({"nodes": [{"id": "N1", "x_m": 2, "y_m": 2}], "members": []}, twin_prob)
        self.assertIsNone(res_bad.get("design"))
        self.assertTrue(any("assembly" in msg for msg in res_bad["issues"]))

        twin_design = {
            "nodes": [],
            "members": [],
            "assembly": {
                "left": _make_leaf(4, open_deg=60, y=-1.5, act="N2"),
                "right": _make_leaf(5, open_deg=60, y=-1.5, act="N2"),
                "stages": [
                    {"angles_deg": [60, 60], "order": ["left", "right"], "action": "ship"},
                    {"angles_deg": [0, 0], "order": ["right", "left"], "action": "cross"},
                ],
            },
        }
        trace: list = []
        res_twin = analyze_bridge(twin_prob, twin_design, trace=trace)
        self.assertTrue(res_twin.valid)
        self.assertFalse(res_twin.passed)
        self.assertAlmostEqual(res_twin.cost, 2567.699563, places=4)
        self.assertEqual(res_twin.first_failure["limit"]["kind"], "buckling")
        self.assertEqual(res_twin.first_failure["limit"]["id"], "right/m8")
        self.assertAlmostEqual(res_twin.first_failure["limit"]["ratio"], 1.162972, places=4)
        frames = build_frames(twin_prob, twin_design, trace, res_twin, width=60, height=16, action="asm")
        self.assertGreater(len(frames), 0)

        # 2. three-docks (exercises transfer + flipped right-leaf axles)
        td_prob = _load_problem("three-docks")
        aR_join = math.degrees(math.acos(232 / 280))
        aL_join = math.degrees(math.asin(10 * math.sin(math.radians(aR_join)) / 8))
        td_design = {
            "nodes": [],
            "members": [],
            "assembly": {
                "left": _make_leaf(4, open_deg=60, y=1.5, act="D2"),
                "right": _make_leaf(5, open_deg=75, y=1.5, act="D2"),
                "stages": [
                    {"angles_deg": [aL_join, aR_join], "order": ["right", "left"], "action": "transfer"},
                    {"angles_deg": [0, 20], "order": ["left", "right"], "action": "deliver"},
                    {"angles_deg": [aL_join, aR_join], "order": ["right", "left"], "action": "transfer"},
                    {"angles_deg": [0, 35], "order": ["left", "right"], "action": "deliver"},
                    {"angles_deg": [aL_join, aR_join], "order": ["right", "left"], "action": "transfer"},
                    {"angles_deg": [0, 65], "order": ["left", "right"], "action": "deliver"},
                    {"angles_deg": [0, 75], "order": ["left", "right"], "action": "reset"},
                ],
            },
        }
        res_td = analyze_bridge(td_prob, td_design)
        self.assertTrue(res_td.valid, f"Unexpected issues: {res_td.issues}")
        self.assertFalse(res_td.passed)
        self.assertAlmostEqual(res_td.cost, 2728.511313, places=4)
        self.assertEqual(res_td.first_failure["limit"]["kind"], "tension")
        self.assertEqual(res_td.first_failure["limit"]["id"], "right/m8")
        self.assertAlmostEqual(res_td.first_failure["limit"]["ratio"], 1.396391, places=4)
        self.assertAlmostEqual(res_td.first_failure["front_m"], 10.6, places=4)

    def test_anim_handles_tiny_canvas_and_reversed_deck_members(self):
        problem = _load_problem("resilience")
        problem["fixedMembers"][0] = {"id": "c0", "a": "D1", "b": "D0", "profile": "C"}
        trace: list = []
        result = analyze_bridge(problem, _PRATT_DESIGN, trace=trace)
        bf = base_frame(problem, width=8, height=5)
        self.assertIsNotNone(bf)
        frames = build_frames(problem, _PRATT_DESIGN, trace, result, width=8, height=5, action="test")
        self.assertGreater(len(frames), 0)


# Keep pytest function aliases
def test_analyze_bridge_returns_expected_types():
    TestBridgeEngine().test_analyze_bridge_returns_expected_types()


def test_invalid_design_reports_issues():
    TestBridgeEngine().test_invalid_design_reports_issues()


if __name__ == "__main__":
    unittest.main()
