"""Rich terminal rendering, action labels, and 3D snapshot serialization for Cube."""
from __future__ import annotations

from typing import Any

from rich.text import Text

from puregamebench.games.cube.engine import CubeGame

_CUBE_COLORS: dict[str, str] = {
    "U": "bright_white",
    "R": "red",
    "F": "green",
    "D": "yellow",
    "L": "orange1",
    "B": "blue",
}

_CELL = "██"
_AXIS_NAMES = ("x", "y", "z")


def cube_to_rich(render_str: str) -> Text:
    """Convert a CubeGame.render() string to a coloured cross-layout Rich Text."""
    faces: dict[str, list[list[str]]] = {}
    for line in render_str.strip().split("\n"):
        stripped = line.strip()
        if not stripped or " " not in stripped:
            continue
        name, rest = stripped.split(" ", 1)
        rows = rest.split(" / ")
        faces[name] = [list(row) for row in rows]

    u_rows = faces.get("U") or [[]]
    n = len(u_rows[0]) if u_rows[0] else 2
    indent = " " * (n * len(_CELL) + 1)

    t = Text()

    def append_row(row_cells: list[str]) -> None:
        for ch in row_cells:
            color = _CUBE_COLORS.get(ch, "white")
            t.append(_CELL, style=f"bold {color}")

    for row in faces.get("U", []):
        t.append(indent)
        append_row(row)
        t.append("\n")

    t.append("\n")

    n_rows = len(faces.get("F", [[]]))
    for r in range(n_rows):
        for face in ("L", "F", "R", "B"):
            face_rows = faces.get(face, [])
            row = face_rows[r] if r < len(face_rows) else []
            append_row(row)
            t.append(" ")
        t.append("\n")

    t.append("\n")

    for row in faces.get("D", []):
        t.append(indent)
        append_row(row)
        t.append("\n")

    return t


def format_cube_moves(moves_str: str) -> str:
    """Normalize space-separated cube move notation for compact action labels."""
    return " ".join(moves_str.split())


def make_rotate_hint(
    token: str,
    size: int,
    *,
    step_index: int,
    total_batch_steps: int,
) -> dict[str, Any]:
    """Build per-move ``rotate_face`` animation hint for Three.js quaternion turns."""
    axis, _, quarters = CubeGame.parse_move_spec(token, size)
    return {
        "type": "rotate_face",
        "move": token,
        "face": token[0],
        "axis": _AXIS_NAMES[axis],
        "quarters": quarters,
        "step_index": step_index,
        "total_batch_steps": total_batch_steps,
    }


def build_cube_snapshot(
    game: CubeGame,
    *,
    moves_used: int,
    max_moves: int,
    anim_hint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize current Cube state into the standard schema_version=1 snapshot dict."""
    faces = game.state
    return {
        "schema_version": 1,
        "game_id": "cube",
        "state": {
            "size": game.size,
            "faces": faces,
            "state_str": game.state_string(),
        },
        "meta": {
            "moves_used": moves_used,
            "max_moves": max_moves,
            "solved": game.is_solved(),
        },
        "anim_hint": anim_hint if anim_hint is not None else {"type": "idle"},
    }
