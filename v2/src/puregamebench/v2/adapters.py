"""Semi-implicit WitnessBench adapter wrapping all 22 v1 game plugins without modifying them."""
from __future__ import annotations

from collections.abc import Sequence
import copy
from dataclasses import replace
from itertools import combinations
import json
import math
import re
from typing import Any

from rich.text import Text

from puregamebench.core.protocol import (
    GameInstance,
    GamePlugin,
    PuzzleSpec,
    StepBudget,
    StepOutcome,
    TerminalReason,
)
from puregamebench.v2.protocol import (
    V2_MAX_STEPS_PER_LEVEL,
    V2_PLAN_CAP,
    AtomicStepResult,
    PlanAction,
    PlanExecutionResult,
)

# Maps (game_id, v1_tool_name) -> neutral v2 action name.
_V1_TO_V2_ACTION: dict[tuple[str, str], str] = {
    ("freecell", "auto_move_foundations"): "auto_sweep",
    ("dominosa", "place_domino"): "place_pair",
    ("dominosa", "remove_domino"): "remove_pair",
    ("bridges", "set_bridge"): "set_link",
    ("guess", "guess"): "propose",
    ("blackbox", "toggle_guess"): "toggle_mark",
}

_V2_TO_V1_ACTION: dict[tuple[str, str], str] = {
    (gid, v2_name): v1_name for (gid, v1_name), v2_name in _V1_TO_V2_ACTION.items()
}

# Maps (game_id, v1_tool_name) -> (v1_arg_key, neutral_v2_arg_key).
_ARG_KEY_ALIASES: dict[tuple[str, str], tuple[str, str]] = {
    ("bridges", "set_bridge"): ("bridges", "links"),
}

_LEGACY_RESET_TOOLS: frozenset[str] = frozenset({"restart", "clear_board"})

_RESET_SCHEMA: dict[str, Any] = {
    "name": "reset",
    "parameters": {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    },
}

_INTERNAL_BUDGET_LIMIT = 999_999
_BLACKBOX_MAX_RAYS = 32

_CATEGORY_A: frozenset[str] = frozenset(
    {"sokoban", "cube", "klotski", "pegs", "atomix", "rush_hour", "baba_is_you"}
)
_CATEGORY_B: frozenset[str] = frozenset(
    {"sudoku", "bridges", "dominosa", "loopy", "flip", "pattern", "kakuro", "yinyang", "freecell"}
)
_SUBMISSION_GAMES: frozenset[str] = frozenset({"blackbox", "bridge_lab", "tangram", "guess"})

# Batch array argument keys sliced to the remaining per-plan step cap.
_BATCH_ARG_KEYS: dict[tuple[str, str], str] = {
    ("atomix", "slide"): "moves",
    ("blackbox", "fire"): "ports",
    ("bridges", "set_bridge"): "bridges",
    ("dominosa", "place_domino"): "pairs",
    ("dominosa", "remove_domino"): "pairs",
    ("flip", "press"): "cells",
    ("freecell", "move"): "moves",
    ("kakuro", "set_cells"): "edits",
    ("loopy", "set_edges"): "edges",
    ("marble_run", "place_blocks"): "blocks",
    ("marble_run", "remove_blocks"): "cells",
    ("minesweeper", "reveal"): "cells",
    ("minesweeper", "flag"): "cells",
    ("minesweeper", "unflag"): "cells",
    ("pattern", "set_cells"): "cells",
    ("pegs", "jump"): "moves",
    ("rush_hour", "move"): "moves",
    ("sudoku", "set_cells"): "moves",
    ("sudoku", "clear_cells"): "cells",
    ("tangram", "place"): "pieces",
    ("tangram", "remove"): "ids",
    ("yinyang", "set_cells"): "edits",
}

_BRIDGE_LAB_STRIP_KEYS: frozenset[str] = frozenset(
    {"title", "rules", "description", "notes", "version"}
)

_COMPONENT_COUNT_RE = re.compile(r"\s*\(\d+\s+components?\)")
_GOAL_WORD_RE = re.compile(r"\bgoal\b", re.IGNORECASE)
_YINYANG_GIVENS_RE = re.compile(r"givens:\s*\d+,\s*")
_TANG_SUBMITS_RE = re.compile(r"\s*\|\s*Submits:\s*\d+/\d+")
_TANG_FLAGS_RE = re.compile(r"\s*\[(?:OVERLAP|OOB|\s)+\]")
_TANG_LEGEND_NOISE_RE = re.compile(r"'\.'=target,\s*'\*'=overlap,\s*")
_PATTERN_ROW_SAT_RE = re.compile(r"(\|)\s*\*+\s*$")
_MR_CHECKPOINT_RE = re.compile(r"\((\d+,\d+,\d+)\)\[[^\]]+\]")
_MR_REASON_RE = re.compile(r"\s*reason=[^\s,;]+")
_BB_FIRE_LINE_RE = re.compile(r"^-\s+[TBLR]\d+\s+->\s+.*$", re.MULTILINE)
_BB_NOISE_RE = re.compile(r"\s*\(detour\s+#\d+\)|\s*\[cached;[^\]]*\]", re.IGNORECASE)
_SYNTAX_ERROR_RE = re.compile(
    r"(?:must be (?:an? |a non-bool |a 2-element |one of |\{|horizontal|vertical|distinct)|"
    r"must contain\b|must have length\b|has unexpected keys:|missing required keys:|"
    r"missing required argument\b|missing or invalid\b|"
    r"out of bounds|invalid (?:location|move|direction|port|tool arguments|suit|angle|edge|"
    r"rotation|face|digit|cell|steps|piece|argument|')|unexpected arguments|requires\s+(?:both|')|"
    r"expected\s+(?:[A-Z]\d|JSON object|object|a non-empty|a space-separated|int|integer|one of|exact|U/D/L/R|strict)|"
    r"cannot be a boolean|\bvalid:\s*\d+<=|duplicate coordinate)",
    re.IGNORECASE,
)
_TANGRAM_COORD_PATTERN = (
    r"^-?(?:\d+(?:\.\d+|/\d+)?(?:[+-](?:s2(?:/\d+)?|\d+(?:/\d+)?\*?s2))?"
    r"|(?:s2(?:/\d+)?|\d+(?:/\d+)?\*?s2))$"
)
_SQRT2 = math.sqrt(2.0)


def translate_witness_action(game_id: str, v1_tool_name: str) -> str:
    """Translate a v1 tool name into its neutral v2 action alias."""
    if v1_tool_name in _LEGACY_RESET_TOOLS:
        return "reset"
    return _V1_TO_V2_ACTION.get((game_id, v1_tool_name), v1_tool_name)


def chunk_witness_action(
    game_id: str,
    v1_name: str,
    args: dict[str, Any],
    chunk_size: int = V2_PLAN_CAP,
) -> list[PlanAction]:
    """Convert one v1 witness tool call into neutral v2 ``PlanAction`` chunks <= ``chunk_size``."""
    v2_name = translate_witness_action(game_id, v1_name)
    if game_id in ("sokoban", "baba_is_you") and v1_name == "move" and isinstance(args.get("moves"), str):
        raw = args["moves"]
        return [
            PlanAction(v2_name, {"moves": raw[i : i + chunk_size]})
            for i in range(0, len(raw), chunk_size)
        ]
    if game_id == "cube" and v1_name == "apply_moves" and isinstance(args.get("moves"), str):
        toks = args["moves"].split()
        return [
            PlanAction(v2_name, {"moves": " ".join(toks[i : i + chunk_size])})
            for i in range(0, len(toks), chunk_size)
        ]
    if game_id == "klotski" and v1_name == "move" and isinstance(args.get("moves"), list):
        expanded: list[dict[str, Any]] = []
        for entry in args["moves"]:
            steps = entry.get("steps", 1) if isinstance(entry, dict) else 1
            for _ in range(steps if isinstance(steps, int) and steps > 1 else 1):
                expanded.append({**entry, "steps": 1} if isinstance(entry, dict) else entry)
        return [
            PlanAction(v2_name, {"moves": expanded[i : i + chunk_size]})
            for i in range(0, len(expanded), chunk_size)
        ]
    batch_key = _BATCH_ARG_KEYS.get((game_id, v1_name))
    if batch_key is not None and isinstance(args.get(batch_key), list):
        items = args[batch_key]
        alias = _ARG_KEY_ALIASES.get((game_id, v1_name))
        out_key = alias[1] if (alias is not None and alias[0] == batch_key) else batch_key
        rest = {k: v for k, v in args.items() if k != batch_key}
        if len(items) > chunk_size:
            return [
                PlanAction(v2_name, {**rest, out_key: items[i : i + chunk_size]})
                for i in range(0, len(items), chunk_size)
            ]
        if out_key != batch_key:
            return [PlanAction(v2_name, {**rest, out_key: items})]
    return [PlanAction(v2_name, dict(args))]


def _strip_descriptions(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_descriptions(v) for k, v in obj.items() if k != "description"}
    if isinstance(obj, list):
        return [_strip_descriptions(v) for v in obj]
    return obj


def _strip_bridge_lab_problem(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_bridge_lab_problem(v)
            for k, v in obj.items()
            if k not in _BRIDGE_LAB_STRIP_KEYS
            and not (k in {"kind", "task"} and isinstance(v, str) and v in {"drawbridge", "bridge", "bridge-lab"})
        }
    if isinstance(obj, list):
        return [_strip_bridge_lab_problem(v) for v in obj]
    return obj


def _fold_guess_ascii(ascii_text: str) -> str:
    lines = ascii_text.splitlines()
    out: list[str] = []
    emitted_empty = False
    for line in lines:
        if line.startswith("| ") and " | - " in line and ". " in line:
            if not emitted_empty:
                out.append(line)
                emitted_empty = True
            continue
        out.append(line)
    return "\n".join(out)


def _tangram_piece_specs() -> str:
    from puregamebench.games.tangram.engine import BASE_PIECES, format_qsqrt2

    parts: list[str] = []
    for pid, verts in BASE_PIECES.items():
        pts = [(format_qsqrt2(x), format_qsqrt2(y)) for x, y in verts]
        parts.append(f"{pid}={pts}")
    return "Primitives: " + "; ".join(parts)


def _q2_pt(pt: tuple[Any, Any]) -> tuple[float, float]:
    return (float(pt[0].a) + float(pt[0].b) * _SQRT2, float(pt[1].a) + float(pt[1].b) * _SQRT2)


def _poly_area_float(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    acc = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        acc += x1 * y2 - x2 * y1
    return abs(acc) * 0.5


def _clip_convex_poly(
    subject: list[tuple[float, float]],
    clipper: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip of two CCW convex polygons."""
    out = list(subject)
    for i in range(len(clipper)):
        if not out:
            return []
        ax, ay = clipper[i]
        bx, by = clipper[(i + 1) % len(clipper)]
        ex, ey = bx - ax, by - ay
        inp = out
        out = []
        s = inp[-1]
        for e in inp:
            e_in = ex * (e[1] - ay) - ey * (e[0] - ax) >= -1e-12
            s_in = ex * (s[1] - ay) - ey * (s[0] - ax) >= -1e-12
            if e_in:
                if not s_in:
                    out.append(_intersect_seg_line(s, e, (ax, ay), (ex, ey)))
                out.append(e)
            elif s_in:
                out.append(_intersect_seg_line(s, e, (ax, ay), (ex, ey)))
            s = e
    return out


def _intersect_seg_line(
    p1: tuple[float, float],
    p2: tuple[float, float],
    origin: tuple[float, float],
    direction: tuple[float, float],
) -> tuple[float, float]:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    ex, ey = direction
    denom = dx * ey - dy * ex
    if abs(denom) < 1e-15:
        return p2
    t = ((origin[0] - p1[0]) * ey - (origin[1] - p1[1]) * ex) / denom
    return (p1[0] + t * dx, p1[1] + t * dy)


def _ensure_ccw(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(poly) < 3:
        return poly
    signed = sum(
        poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
        for i in range(len(poly))
    )
    return list(reversed(poly)) if signed < 0 else poly


def _cross2(
    o: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _triangulate_ccw(poly: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """Ear-clip a simple CCW polygon (convex or non-convex) into convex triangles."""
    verts = list(poly)
    # Remove duplicate/collinear boundary vertices before ear clipping.
    changed = True
    while changed and len(verts) > 3:
        changed = False
        for i in range(len(verts)):
            prev = verts[i - 1]
            curr = verts[i]
            nxt = verts[(i + 1) % len(verts)]
            if abs(_cross2(prev, curr, nxt)) <= 1e-12:
                verts.pop(i)
                changed = True
                break

    triangles: list[list[tuple[float, float]]] = []
    while len(verts) > 3:
        ear_found = False
        n = len(verts)
        for i in range(n):
            a = verts[i - 1]
            b = verts[i]
            c = verts[(i + 1) % n]
            if _cross2(a, b, c) <= 1e-12:
                continue
            if any(
                j not in ((i - 1) % n, i, (i + 1) % n)
                and _cross2(a, b, verts[j]) >= -1e-12
                and _cross2(b, c, verts[j]) >= -1e-12
                and _cross2(c, a, verts[j]) >= -1e-12
                for j in range(n)
            ):
                continue
            triangles.append([a, b, c])
            verts.pop(i)
            ear_found = True
            break
        if not ear_found:
            break
    if len(verts) == 3:
        triangles.append(verts)
    return triangles


def _tangram_target_coverage(game: Any) -> float:
    """Compute exact union coverage ratio in [0.0, 1.0] over any simple tangram target."""
    target = _ensure_ccw([_q2_pt(pt) for pt in game.target])
    triangles = _triangulate_ccw(target)
    target_area = sum(_poly_area_float(tri) for tri in triangles)
    if target_area <= 0.0:
        return 0.0

    pieces = [_ensure_ccw([_q2_pt(pt) for pt in p.vertices]) for p in game.draft.values()]
    if not pieces:
        return 0.0

    total_union_area = 0.0
    for tri in triangles:
        clipped_pieces: list[list[tuple[float, float]]] = []
        for poly in pieces:
            clipped = _clip_convex_poly(poly, tri)
            if _poly_area_float(clipped) > 1e-12:
                clipped_pieces.append(clipped)
        if not clipped_pieces:
            continue
        # Inclusion-exclusion over up to 7 convex pieces clipped to this target triangle.
        n = len(clipped_pieces)
        for k in range(1, n + 1):
            sign = 1.0 if k % 2 == 1 else -1.0
            for idxs in combinations(range(n), k):
                inter = clipped_pieces[idxs[0]]
                for j in idxs[1:]:
                    inter = _clip_convex_poly(inter, clipped_pieces[j])
                    if len(inter) < 3:
                        break
                total_union_area += sign * _poly_area_float(inter)

    return max(0.0, min(1.0, total_union_area / target_area))


def _extract_neutral_syntax_error(game_id: str, feedback: str) -> str | None:
    first_line = feedback.splitlines()[0].strip() if feedback else ""
    if not first_line or not _SYNTAX_ERROR_RE.search(first_line):
        return None
    for (gid, v1_name), v2_name in _V1_TO_V2_ACTION.items():
        if gid == game_id:
            first_line = first_line.replace(v1_name, v2_name)
    if game_id == "bridges":
        first_line = re.sub(r"\bbridges?\b", "links", first_line, flags=re.IGNORECASE)
    if game_id == "dominosa":
        first_line = re.sub(r"\bdomino(?:es)?\b", "pair", first_line, flags=re.IGNORECASE)
    if game_id == "freecell":
        first_line = re.sub(r"\bfoundations?\b", "target", first_line, flags=re.IGNORECASE)
    if game_id == "bridge_lab":
        first_line = re.sub(r"\b(?:draw)?bridge\b", "frame", first_line, flags=re.IGNORECASE)
    if game_id in ("atomix", "blackbox"):
        first_line = re.sub(r"\batoms?\b", "point", first_line, flags=re.IGNORECASE)
    if game_id == "minesweeper":
        first_line = re.sub(r"\bmines?\b", "hazard", first_line, flags=re.IGNORECASE)
    if game_id == "pegs":
        first_line = re.sub(r"\bpegs?\b", "pin", first_line, flags=re.IGNORECASE)
    if game_id == "rush_hour":
        first_line = re.sub(r"\b(?:vehicles?|cars?|trucks?)\b", "block", first_line, flags=re.IGNORECASE)
    if game_id == "guess":
        first_line = re.sub(r"\bguess(?:es)?\b", "entry", first_line, flags=re.IGNORECASE)
    if game_id == "blackbox":
        first_line = re.sub(r"\b(?:lasers?|rays?)\b", "probe", first_line, flags=re.IGNORECASE)
    if game_id == "marble_run":
        first_line = re.sub(r"\bgoal\b", "end", first_line, flags=re.IGNORECASE)
        first_line = re.sub(r"\bsphere\b", "item", first_line, flags=re.IGNORECASE)
    if game_id == "klotski":
        first_line = re.sub(r"\bcao[\s_-]*cao\b", "main", first_line, flags=re.IGNORECASE)
    return first_line


def _apply_syntax_constraints(
    game_id: str,
    v2_name: str,
    params: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    props = params.get("properties")
    if not isinstance(props, dict):
        return params

    alias = _ARG_KEY_ALIASES.get((game_id, _V2_TO_V1_ACTION.get((game_id, v2_name), v2_name)))
    if alias is not None and alias[0] in props:
        v1_key, v2_key = alias
        props[v2_key] = props.pop(v1_key)
        if params.get("required") == [v1_key]:
            params["required"] = [v2_key]
    elif game_id in ("sokoban", "baba_is_you") and v2_name == "move":
        if isinstance(props.get("moves"), dict):
            props["moves"]["pattern"] = r"^[UDLR\s,]+$"
    elif game_id == "cube" and v2_name == "apply_moves":
        if isinstance(props.get("moves"), dict):
            props["moves"]["pattern"] = r"^[URFDLB]['2]?(?:\s+[URFDLB]['2]?)*$"
    elif game_id == "flip" and v2_name == "press":
        cells = props.get("cells")
        if isinstance(cells, dict):
            rows = int(payload.get("rows", 1))
            cols = int(payload.get("cols", 1))
            cells["items"] = {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "prefixItems": [
                    {"type": "integer", "minimum": 0, "maximum": rows - 1},
                    {"type": "integer", "minimum": 0, "maximum": cols - 1},
                ],
            }
    elif game_id == "freecell" and v2_name == "move":
        mv_props = props.get("moves", {}).get("items", {}).get("properties", {})
        if isinstance(mv_props.get("src"), dict):
            mv_props["src"]["pattern"] = r"^(?:C[0-7]|F[0-3])$"
        if isinstance(mv_props.get("dst"), dict):
            mv_props["dst"]["pattern"] = r"^(?:C[0-7]|F[0-3]|H[0-3])$"
    elif game_id == "tangram" and v2_name == "place":
        p_props = props.get("pieces", {}).get("items", {}).get("properties", {})
        for axis in ("x", "y"):
            axis_schema = p_props.get(axis)
            if isinstance(axis_schema, dict) and isinstance(axis_schema.get("anyOf"), list):
                for branch in axis_schema["anyOf"]:
                    if isinstance(branch, dict) and branch.get("type") == "string":
                        branch["pattern"] = _TANGRAM_COORD_PATTERN
    return params


def _format_marble_run_spec(payload: dict[str, Any]) -> str:
    rows = payload["rows"]
    cols = payload["cols"]
    layers = payload["layers"]
    inv = payload["inventory"]
    inv_str = ", ".join(f"{k}={v}" for k, v in inv.items())
    return f"Grid: {rows}x{cols}x{layers} | Inventory: {inv_str}"


def _sanitize_ascii(game_id: str, ascii_text: str, payload: dict[str, Any]) -> str:
    if game_id == "guess":
        return _fold_guess_ascii(ascii_text)

    if game_id == "freecell":
        return ascii_text.replace("Foundations:", "Targets:")

    if game_id == "atomix":
        return ascii_text.replace(
            "Target Pattern (fixed orientation, any valid floor translation):",
            "Target Pattern:",
        )

    if game_id == "flip":
        return "\n".join(
            ln
            for ln in ascii_text.splitlines()
            if not ln.lstrip().startswith("Legend:") and "Goal:" not in ln
        )

    if game_id == "pegs":
        return "\n".join(
            ln
            for ln in ascii_text.splitlines()
            if not ln.lstrip().startswith(("Legend:", "Goal:"))
        )

    if game_id == "kakuro":
        out: list[str] = []
        for ln in ascii_text.splitlines():
            if ln.startswith("Unsatisfied runs"):
                break
            out.append(ln)
        return "\n".join(out)

    if game_id == "yinyang":
        out = []
        for ln in ascii_text.splitlines():
            if ln.startswith("2x2 violations"):
                continue
            if ln.startswith("Filled:"):
                ln = _COMPONENT_COUNT_RE.sub("", ln)
                ln = _YINYANG_GIVENS_RE.sub("", ln)
            out.append(ln)
        return "\n".join(out)

    if game_id == "minesweeper":
        return "\n".join(
            ln for ln in ascii_text.splitlines() if "mine" not in ln.lower()
        )

    if game_id == "baba_is_you":
        out = []
        for ln in ascii_text.splitlines():
            if ln.startswith("Active Rules:"):
                break
            out.append(ln)
        return "\n".join(out)

    if game_id == "pattern":
        out = []
        for ln in ascii_text.splitlines():
            if ln.lstrip().startswith("sat:"):
                continue
            out.append(_PATTERN_ROW_SAT_RE.sub(r"\1", ln))
        return "\n".join(out)

    if game_id == "marble_run":
        out = [_format_marble_run_spec(payload)]
        for ln in ascii_text.splitlines():
            if ln.startswith("Start:") and "Goal:" in ln:
                ln = ln.replace("Goal:", "End:").replace("Max momentum:", "Limit:")
            elif ln.startswith("Checkpoints"):
                coords = _MR_CHECKPOINT_RE.findall(ln)
                ln = "Checkpoints: " + ", ".join(f"({c})" for c in coords) if coords else "Checkpoints: none"
            elif ln.startswith(("Last simulate:", "Trace:")):
                ln = _MR_REASON_RE.sub("", ln)
                ln = _GOAL_WORD_RE.sub("end", ln)
            out.append(ln)
        return "\n".join(out)

    if game_id == "tangram":
        out = []
        for ln in ascii_text.splitlines():
            ln = _TANG_SUBMITS_RE.sub("", ln)
            if ln.startswith("Legend:"):
                ln = _TANG_LEGEND_NOISE_RE.sub("", ln).replace("Legend:", "Symbols:", 1)
            ln = _TANG_FLAGS_RE.sub("", ln)
            out.append(ln)
        out.append(_tangram_piece_specs())
        return "\n".join(out)

    if game_id == "blackbox":
        n = payload["atom_count"]
        rows = payload["rows"]
        cols = payload["cols"]
        return (
            f"{ascii_text}\n"
            f"Submit count: {n} distinct [r, c] coordinates on {rows}x{cols} grid."
        )

    if game_id == "bridge_lab":
        out = []
        for ln in ascii_text.splitlines():
            if ln.startswith(("Stress ratio:", "FAILED CHECK:", "PASSED:", "INVALID DESIGN:")):
                continue
            if "| Span:" in ln:
                span_part = ln[ln.index("Span:") :]
                span_part = re.sub(r"\s*\|\s*Attempts:\s*\d+/\d+", "", span_part)
                out.append(span_part)
                continue
            ln = re.sub(r"\s*\|\s*Attempts:\s*\d+/\d+", "", ln)
            out.append(ln)
        clean_spec = _strip_bridge_lab_problem(payload["problem"])
        out.append(json.dumps(clean_spec, ensure_ascii=False))
        return "\n".join(out)

    return ascii_text


def _slice_action(
    game_id: str,
    v1_name: str,
    args: dict[str, Any],
    rem: int,
    cap: int,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Expand or slice one tool action into atomic sub-calls capped at ``rem`` steps."""
    # Sequence-string games: strip whitespace/commas and emit one move per call.
    if game_id in ("sokoban", "baba_is_you") and v1_name == "move":
        raw = args.get("moves")
        if isinstance(raw, str):
            cleaned = re.sub(r"[\s,]+", "", raw)
            if cleaned:
                if len(cleaned) > rem:
                    msg = f"Plan truncated at step cap {cap}: dropped {len(cleaned) - rem} move(s)."
                    return ([{"moves": ch} for ch in cleaned[:rem]], True, msg)
                return ([{"moves": ch} for ch in cleaned], False, None)
        return ([dict(args)], False, None)

    if game_id == "cube" and v1_name == "apply_moves":
        raw = args.get("moves")
        if isinstance(raw, str) and raw.strip():
            tokens = raw.split()
            if len(tokens) > rem:
                msg = f"Plan truncated at step cap {cap}: dropped {len(tokens) - rem} move(s)."
                return ([{"moves": tok} for tok in tokens[:rem]], True, msg)
            return ([{"moves": tok} for tok in tokens], False, None)
        return ([dict(args)], False, None)

    # klotski: expand multi-cell `steps` into 1-cell atomic slides capped at `rem`.
    if game_id == "klotski" and v1_name == "move":
        raw_moves = args.get("moves")
        if isinstance(raw_moves, list) and raw_moves:
            expanded: list[dict[str, Any]] = []
            truncated = False
            dropped = 0
            for entry in raw_moves:
                count = (
                    entry["steps"]
                    if (
                        isinstance(entry, dict)
                        and isinstance(entry.get("steps"), int)
                        and not isinstance(entry.get("steps"), bool)
                        and entry["steps"] > 1
                    )
                    else 1
                )
                unit = {**entry, "steps": 1} if count > 1 else entry
                if len(expanded) + count > rem:
                    room = max(0, rem - len(expanded))
                    expanded.extend([unit] * room)
                    dropped += count - room
                    truncated = True
                else:
                    expanded.extend([unit] * count)
            notice = (
                f"Plan truncated at step cap {cap}: dropped {dropped} item(s)."
                if truncated
                else None
            )
            return ([{"moves": [mv]} for mv in expanded], truncated, notice)
        return ([dict(args)], False, None)

    batch_key = _BATCH_ARG_KEYS.get((game_id, v1_name))
    if batch_key is not None:
        items = args.get(batch_key)
        if isinstance(items, list) and items:
            truncated = len(items) > rem
            sliced = items[:rem]
            notice = (
                f"Plan truncated at step cap {cap}: dropped {len(items) - rem} item(s)."
                if truncated
                else None
            )
            # Keep marble_run remove_blocks atomic when multi-cell (billed at len(sliced)).
            if game_id == "marble_run" and v1_name == "remove_blocks" and len(sliced) > 1:
                sliced_args = dict(args)
                sliced_args[batch_key] = sliced
                return ([sliced_args], truncated, notice)
            sub_calls: list[dict[str, Any]] = []
            for elem in sliced:
                one_args = dict(args)
                one_args[batch_key] = [elem]
                sub_calls.append(one_args)
            return (sub_calls, truncated, notice)

    return ([dict(args)], False, None)


class V2GameAdapter:
    """Wraps a single v1 (GamePlugin, PuzzleSpec) session with the v2 V2EnvAdapter contract."""

    def __init__(self, plugin: GamePlugin, puzzle: PuzzleSpec) -> None:
        self._plugin = plugin
        self._puzzle = puzzle
        self.game_id = plugin.meta.id
        self._inst = self._make_instance()
        self._state_dirty = False

    def _make_instance(self) -> GameInstance:
        effective_puzzle = self._puzzle
        if self.game_id == "guess":
            payload = copy.deepcopy(self._puzzle.payload)
            payload["max_guesses"] = V2_MAX_STEPS_PER_LEVEL
            effective_puzzle = replace(self._puzzle, payload=payload)
        elif self.game_id == "blackbox":
            payload = copy.deepcopy(self._puzzle.payload)
            payload["max_rays"] = _BLACKBOX_MAX_RAYS
            effective_puzzle = replace(self._puzzle, payload=payload)

        inst = self._plugin.create_instance(effective_puzzle)
        if self.game_id == "bridge_lab":
            inst._limits = replace(
                inst._limits,
                max_steps=V2_MAX_STEPS_PER_LEVEL,
                max_tool_calls=V2_MAX_STEPS_PER_LEVEL,
            )
        elif self.game_id == "tangram":
            inst._game.max_submits = V2_MAX_STEPS_PER_LEVEL
        return inst

    def _resolve_v1_tool_name(self, v2_action: str) -> str | None:
        if (self.game_id, v2_action) in _V2_TO_V1_ACTION:
            return _V2_TO_V1_ACTION[(self.game_id, v2_action)]
        if (self.game_id, v2_action) in _V1_TO_V2_ACTION or v2_action in _LEGACY_RESET_TOOLS:
            return None
        return v2_action

    def action_schemas(self) -> list[dict[str, Any]]:
        """Return pure-syntax action schemas stripped of descriptions and rule text."""
        schemas: list[dict[str, Any]] = []
        for tool in self._inst.tools():
            v1_name = str(tool["name"])
            if v1_name in _LEGACY_RESET_TOOLS:
                continue
            v2_name = _V1_TO_V2_ACTION.get((self.game_id, v1_name), v1_name)
            params = _strip_descriptions(
                tool.get("parameters", {"type": "object", "properties": {}})
            )
            params = _apply_syntax_constraints(
                self.game_id, v2_name, params, self._puzzle.payload
            )
            schemas.append({"name": v2_name, "parameters": params})
        schemas.append({"name": _RESET_SCHEMA["name"], "parameters": dict(_RESET_SCHEMA["parameters"])})
        return schemas

    def render_neutral_state(self) -> str:
        return _sanitize_ascii(self.game_id, self._inst.render_ascii(), self._puzzle.payload)

    def render_neutral_rich(self) -> Text:
        return Text(self.render_neutral_state())

    def _normalize_snapshot(self, snap: dict[str, Any]) -> dict[str, Any]:
        if self.game_id == "guess" and isinstance(snap.get("state"), dict):
            state = dict(snap["state"])
            history = state.get("history") or ()
            state["max_guesses"] = max(10, len(history))
            return {**snap, "state": state}
        return snap

    def snapshot(self, reveal_secret: bool = False) -> dict[str, Any]:
        return self._normalize_snapshot(self._inst.snapshot(reveal_secret=reveal_secret))

    def public_secret_truth(self) -> dict[str, Any] | None:
        return self._inst.public_secret_truth()

    def _replay_blackbox_state(
        self, fired_ports: list[str], marks: set[tuple[int, int]]
    ) -> None:
        """Rebuild blackbox after a failed submit and silently restore fired ports and marks."""
        self._inst = self._make_instance()
        budget = StepBudget(
            remaining_steps=_INTERNAL_BUDGET_LIMIT,
            remaining_calls=_INTERNAL_BUDGET_LIMIT,
            max_batch_size=V2_PLAN_CAP,
        )
        for i in range(0, len(fired_ports), V2_PLAN_CAP):
            self._inst.apply_tool_call(
                "fire", {"ports": fired_ports[i : i + V2_PLAN_CAP]}, budget
            )
        for r, c in sorted(marks):
            self._inst.apply_tool_call("toggle_guess", {"r": r, "c": c}, budget)

    def _format_feedback(
        self,
        v1_name: str,
        outcome: StepOutcome,
        *,
        changed: bool,
        solved: bool,
    ) -> str:
        if solved:
            if self.game_id == "guess":
                b = int(outcome.extra_metrics.get("black", 0))
                w = int(outcome.extra_metrics.get("white", 0))
                return f"SOLVED (exact={b}, partial={w})\n{self.render_neutral_state()}"
            if self.game_id == "bridge_lab":
                cost = float(outcome.extra_metrics.get("cost", 0.0))
                return f"SOLVED (cost={cost:.2f})\n{self.render_neutral_state()}"
            return f"SOLVED\n{self.render_neutral_state()}"

        if not outcome.valid:
            syntax_err = _extract_neutral_syntax_error(self.game_id, outcome.feedback)
            if syntax_err is not None:
                return f"REJECTED: {syntax_err}\n{self.render_neutral_state()}"

        if self.game_id in _CATEGORY_A:
            if not outcome.valid or not changed:
                return f"REJECTED (no state change)\n{self.render_neutral_state()}"
            return f"OK (moved)\n{self.render_neutral_state()}"

        if self.game_id in _CATEGORY_B:
            if not outcome.valid:
                return f"REJECTED\n{self.render_neutral_state()}"
            if self.game_id == "freecell" and v1_name == "auto_move_foundations":
                return f"OK ({outcome.steps_delta} moved)\n{self.render_neutral_state()}"
            return f"OK\n{self.render_neutral_state()}"

        if self.game_id == "minesweeper":
            prefix = "OK" if outcome.valid else "REJECTED"
            return f"{prefix}\n{self.render_neutral_state()}"

        if self.game_id == "guess":
            if not outcome.valid:
                return f"REJECTED\n{self.render_neutral_state()}"
            b = int(outcome.extra_metrics.get("black", 0))
            w = int(outcome.extra_metrics.get("white", 0))
            return f"RESULT: exact={b}, partial={w}\n{self.render_neutral_state()}"

        if self.game_id == "blackbox":
            if not outcome.valid:
                return f"REJECTED\n{self.render_neutral_state()}"
            if v1_name == "fire":
                lines = [_BB_NOISE_RE.sub("", ln).rstrip() for ln in _BB_FIRE_LINE_RE.findall(outcome.feedback)]
                header = "\n".join(lines) if lines else "OK"
                return f"{header}\n{self.render_neutral_state()}"
            if v1_name == "submit":
                return f"SUBMIT_REJECTED\n{self.render_neutral_state()}"
            return f"OK\n{self.render_neutral_state()}"

        if self.game_id == "bridge_lab":
            if not outcome.valid:
                return f"REJECTED\n{self.render_neutral_state()}"
            return self._format_bridge_lab_failure()

        if self.game_id == "tangram":
            if not outcome.valid:
                return f"REJECTED\n{self.render_neutral_state()}"
            if v1_name == "submit":
                hint = outcome.frames[-1].get("anim_hint", {}) if outcome.frames else {}
                overlaps = bool(hint.get("overlaps"))
                coverage = _tangram_target_coverage(self._inst._game)
                return (
                    f"SUBMIT_REJECTED (coverage={coverage:.4f}, overlap={overlaps})\n"
                    f"{self.render_neutral_state()}"
                )
            return f"OK\n{self.render_neutral_state()}"

        if self.game_id == "marble_run":
            if not outcome.valid:
                return f"REJECTED\n{self.render_neutral_state()}"
            if v1_name == "simulate":
                sim = self._inst._game.last_sim
                if sim is None:
                    return f"SUBMIT_REJECTED\n{self.render_neutral_state()}"
                path = [[s.r, s.c, s.z] for s in sim.path]
                return (
                    f"SIMULATION_STOPPED (stop={list(sim.stop_voxel)}, "
                    f"face={sim.stop_face}, momentum={sim.final_momentum}, "
                    f"path={path})\n{self.render_neutral_state()}"
                )
            return f"OK\n{self.render_neutral_state()}"

        prefix = "OK" if outcome.valid else "REJECTED"
        return f"{prefix}\n{self.render_neutral_state()}"

    def _format_bridge_lab_failure(self) -> str:
        res = self._inst._last_result
        if res is None or not res.valid:
            return f"SUBMIT_REJECTED (invalid design)\n{self.render_neutral_state()}"
        cost = float(res.cost)
        ff = res.first_failure or {}
        lim = ff.get("limit") or {}
        if lim:
            kind = lim.get("kind", "limit")
            mid = lim.get("id", "unknown")
            ratio = float(lim.get("ratio", 0.0))
            val = float(lim.get("value", 0.0))
            cap = float(lim.get("capacity", 0.0))
            front_m = float(ff.get("front_m", 0.0))
            return (
                f"SUBMIT_REJECTED (cost={cost:.2f}, kind={kind}, id={mid}, "
                f"ratio={ratio:.4f}, value={val:.4g}, capacity={cap:.4g}, "
                f"front_m={front_m:.2f})\n{self.render_neutral_state()}"
            )
        return f"SUBMIT_REJECTED (cost={cost:.2f})\n{self.render_neutral_state()}"

    def _is_fatal_reset(self, outcome: StepOutcome) -> bool:
        if outcome.chance_reset:
            return True
        if self.game_id in _SUBMISSION_GAMES:
            return False
        return outcome.terminal in {
            TerminalReason.DEADLOCK,
            TerminalReason.FAILED_FINAL_ATTEMPT,
            TerminalReason.OUT_OF_CHANCES,
        }

    def execute_plan(
        self,
        actions: Sequence[PlanAction],
        remaining_level_steps: int,
        *,
        plan_cap: int | None = V2_PLAN_CAP,
    ) -> PlanExecutionResult:
        budget_limit = max(0, int(remaining_level_steps))
        cap = (
            budget_limit
            if plan_cap is None
            else max(0, min(int(plan_cap), budget_limit))
        )
        result = PlanExecutionResult()
        if cap == 0:
            if actions:
                result.truncated = True
                result.notices.append("Plan truncated: 0 remaining steps in level budget.")
            return result

        allowed_names = {s["name"] for s in self.action_schemas()}
        for item in actions:
            rem = cap - result.steps_consumed
            if rem <= 0:
                result.truncated = True
                result.notices.append(f"Plan truncated at step cap {cap}.")
                break

            if item.action == "reset":
                step = self._apply_reset()
                result.steps.append(step)
                result.steps_consumed += step.steps_delta
                continue

            v1_name = self._resolve_v1_tool_name(item.action)
            if v1_name is None or item.action not in allowed_names:
                step = AtomicStepResult(
                    action=item.action,
                    args=dict(item.args),
                    feedback=f"REJECTED: unknown action {item.action!r}",
                    steps_delta=1,
                    valid=False,
                    state_changed=False,
                    frames=[self.snapshot(False)],
                    action_label=f"unknown({item.action})",
                )
                result.steps.append(step)
                result.steps_consumed += 1
                continue

            call_args = dict(item.args)
            arg_alias = _ARG_KEY_ALIASES.get((self.game_id, v1_name))
            if arg_alias is not None:
                v1_key, v2_key = arg_alias
                if v1_key in call_args:
                    step = AtomicStepResult(
                        action=item.action,
                        args=call_args,
                        feedback=f"REJECTED: unexpected argument {v1_key!r}; use {v2_key!r}",
                        steps_delta=1,
                        valid=False,
                        state_changed=False,
                        frames=[self.snapshot(False)],
                        action_label=f"invalid({item.action})",
                    )
                    result.steps.append(step)
                    result.steps_consumed += 1
                    continue
                if v2_key in call_args:
                    call_args[v1_key] = call_args.pop(v2_key)

            sub_args_list, was_truncated, trunc_notice = _slice_action(
                self.game_id, v1_name, call_args, rem, cap
            )
            if was_truncated:
                result.truncated = True
                if trunc_notice:
                    result.notices.append(trunc_notice)

            stop_plan = False
            for sub_args in sub_args_list:
                rem = cap - result.steps_consumed
                if rem <= 0:
                    result.truncated = True
                    result.notices.append(f"Plan truncated at step cap {cap}.")
                    stop_plan = True
                    break

                budget_steps = (
                    rem
                    if (self.game_id == "freecell" and v1_name == "auto_move_foundations")
                    else _INTERNAL_BUDGET_LIMIT
                )
                budget = StepBudget(
                    remaining_steps=budget_steps,
                    remaining_calls=_INTERNAL_BUDGET_LIMIT,
                    max_batch_size=V2_PLAN_CAP if plan_cap is not None else max(V2_PLAN_CAP, rem),
                )
                before_state = self.render_neutral_state()
                outcome = self._inst.apply_tool_call(v1_name, sub_args, budget)
                public_args = dict(sub_args)
                if arg_alias is not None and arg_alias[0] in public_args:
                    public_args[arg_alias[1]] = public_args.pop(arg_alias[0])
                if self.game_id == "marble_run" and v1_name == "remove_blocks" and isinstance(sub_args.get("cells"), list):
                    cost = max(1, len(sub_args["cells"]), int(outcome.steps_delta))
                else:
                    cost = max(1, int(outcome.steps_delta))
                frames = (
                    [self._normalize_snapshot(f) for f in outcome.frames]
                    if outcome.frames
                    else [self.snapshot(False)]
                )
                solved = outcome.terminal == TerminalReason.SOLVED

                if self._is_fatal_reset(outcome):
                    hit_coord = outcome.extra_metrics.get("hit_mine")
                    self._inst = self._make_instance()
                    self._state_dirty = False
                    frames.append(self.snapshot(False))
                    if self.game_id == "minesweeper" and hit_coord is not None:
                        fb = (
                            f"TRIGGERED at ({hit_coord[0]}, {hit_coord[1]})\n"
                            "STATE_RESET: board returned to initial state"
                        )
                    else:
                        fb = "STATE_RESET: board returned to initial state"
                    step = AtomicStepResult(
                        action=item.action,
                        args=public_args,
                        feedback=fb,
                        steps_delta=cost,
                        valid=outcome.valid,
                        state_changed=True,
                        auto_reset=True,
                        solved=False,
                        frames=frames,
                        action_label=outcome.action_label,
                        extra_metrics=dict(outcome.extra_metrics),
                    )
                    result.steps.append(step)
                    result.steps_consumed += cost
                    result.auto_reset = True
                    stop_plan = True
                    break

                if (
                    self.game_id == "blackbox"
                    and v1_name == "submit"
                    and not solved
                    and outcome.terminal == TerminalReason.FAILED_FINAL_ATTEMPT
                ):
                    fired_ports = [rec["port"] for rec in self._inst._game._fired_rays]
                    marks = set(self._inst._game._guesses)
                    self._replay_blackbox_state(fired_ports, marks)
                    self._state_dirty = bool(fired_ports or marks)

                after_state = self.render_neutral_state()
                changed = (after_state != before_state) or (
                    self.game_id == "bridge_lab" and outcome.valid and outcome.steps_delta > 0
                )
                if changed:
                    self._state_dirty = True

                fb = self._format_feedback(
                    v1_name, outcome, changed=changed, solved=solved
                )
                step = AtomicStepResult(
                    action=item.action,
                    args=public_args,
                    feedback=fb,
                    steps_delta=cost,
                    valid=outcome.valid,
                    state_changed=changed,
                    solved=solved,
                    frames=frames,
                    action_label=outcome.action_label,
                    extra_metrics=dict(outcome.extra_metrics),
                )
                result.steps.append(step)
                result.steps_consumed += cost
                if solved:
                    result.solved = True
                    stop_plan = True
                    break

            if stop_plan:
                break

        return result

    def _apply_reset(self) -> AtomicStepResult:
        if not self._state_dirty:
            return AtomicStepResult(
                action="reset",
                args={},
                feedback="NOOP_RESET: board is already at initial state",
                steps_delta=1,
                valid=True,
                state_changed=False,
                noop_reset=True,
                frames=[self.snapshot(False)],
                action_label="reset(noop)",
            )
        self._inst = self._make_instance()
        self._state_dirty = False
        return AtomicStepResult(
            action="reset",
            args={},
            feedback="STATE_RESET: board returned to initial state",
            steps_delta=1,
            valid=True,
            state_changed=True,
            frames=[self.snapshot(False)],
            action_label="reset",
        )


def verify_v2_witness_replay(plugin: GamePlugin, puzzle: PuzzleSpec) -> tuple[str | None, int]:
    """Replay ``puzzle.witness['tool_calls']`` through ``V2GameAdapter`` and return ``(err, steps)``."""
    gid = plugin.meta.id
    adapter = V2GameAdapter(plugin, puzzle)
    steps_used = 0
    for tc in puzzle.witness.get("tool_calls", ()):
        for action in chunk_witness_action(gid, tc["name"], tc["arguments"]):
            while True:
                res = adapter.execute_plan(
                    [action], remaining_level_steps=V2_MAX_STEPS_PER_LEVEL - steps_used
                )
                steps_used += res.steps_consumed
                if res.auto_reset:
                    return f"[{puzzle.id}] unexpected auto_reset during witness replay", steps_used
                if res.solved:
                    return None, steps_used
                if gid == "freecell" and action.action == "auto_sweep" and res.steps_consumed == V2_PLAN_CAP:
                    continue
                break
    return f"[{puzzle.id}] witness replay did not solve via V2GameAdapter (steps={steps_used})", steps_used


__all__ = [
    "V2GameAdapter",
    "chunk_witness_action",
    "translate_witness_action",
    "verify_v2_witness_replay",
]
