"""Pure Python stdlib Rubik's Cube (2x2 and 3x3) state machine."""
from __future__ import annotations

from dataclasses import dataclass

# Face order used for render(), state_string(), and projection.
FACES: tuple[str, ...] = ("U", "R", "F", "D", "L", "B")

# Outward normal vector per face.
NORMALS: dict[str, tuple[int, int, int]] = {
    "U": (0, 1, 0),
    "R": (1, 0, 0),
    "F": (0, 0, 1),
    "D": (0, -1, 0),
    "L": (-1, 0, 0),
    "B": (0, 0, -1),
}

# Row direction per face: primary sort, descending = top row first.
ROW_DIR: dict[str, tuple[int, int, int]] = {
    "U": (0, 0, -1),
    "R": (0, 1, 0),
    "F": (0, 1, 0),
    "D": (0, 0, 1),
    "L": (0, 1, 0),
    "B": (0, 1, 0),
}

# Column direction per face: secondary sort, ascending = left col first.
COL_DIR: dict[str, tuple[int, int, int]] = {
    "U": (1, 0, 0),
    "R": (0, 0, -1),
    "F": (1, 0, 0),
    "D": (1, 0, 0),
    "L": (0, 0, 1),
    "B": (-1, 0, 0),
}

# Axis index per face: 0=X(R/L), 1=Y(U/D), 2=Z(F/B).
FACE_AXIS: dict[str, int] = {
    "R": 0,
    "L": 0,
    "U": 1,
    "D": 1,
    "F": 2,
    "B": 2,
}

# Canonical ordering within each parallel-face axis pair.
AXIS_ORDER: dict[str, int] = {
    "U": 0,
    "D": 1,
    "R": 0,
    "L": 1,
    "F": 0,
    "B": 1,
}

_EPS = 1e-9

# Extended 3x3-only moves: letter -> (axis, normal_sign, layer_type)
_EXTENDED_MOVES: dict[str, tuple[int, int, str]] = {
    "M": (0, -1, "middle"),
    "E": (1, -1, "middle"),
    "S": (2, 1, "middle"),
    "x": (0, 1, "all"),
    "y": (1, 1, "all"),
    "z": (2, 1, "all"),
}


@dataclass
class MoveResult:
    """Result of applying a batch of moves to CubeGame."""

    moves_executed: int
    error: str | None = None


def is_valid_move(token: str, size: int = 3, allow_extended: bool = False) -> bool:
    """Return True if ``token`` is a legal move for the given cube size."""
    if not token:
        return False
    base = token[0]
    suffix = token[1:]
    if suffix not in ("", "'", "2"):
        return False
    if base in "URFDLB":
        return True
    if allow_extended and base in "MESxyz":
        return size == 3
    return False


def invert_move(token: str) -> str:
    """Return the exact algebraic inverse of a single face move token."""
    if not token or token[0] not in "URFDLB" or token[1:] not in ("", "'", "2"):
        raise ValueError(f"Cannot invert invalid move token: {token!r}")
    base = token[0]
    suffix = token[1:]
    if suffix == "'":
        return base
    if suffix == "2":
        return token
    return f"{base}'"


def invert_moves(moves: str | list[str]) -> list[str]:
    """Return the reversed inverted sequence for a move list or whitespace string."""
    tokens = moves.split() if isinstance(moves, str) else list(moves)
    return [invert_move(tok) for tok in reversed(tokens)]


def has_redundant_moves(tokens: list[str]) -> bool:
    """Return True if sequence contains adjacent same-face or canceling same-axis moves."""
    for i in range(1, len(tokens)):
        f_cur = tokens[i][0]
        f_prev = tokens[i - 1][0]
        if f_cur == f_prev:
            return True
        if (
            i >= 2
            and FACE_AXIS.get(f_cur) == FACE_AXIS.get(f_prev) == FACE_AXIS.get(tokens[i - 2][0])
            and f_cur == tokens[i - 2][0]
        ):
            return True
    return False


def _dot(v: tuple[float, ...], w: tuple[int, int, int]) -> float:
    return v[0] * w[0] + v[1] * w[1] + v[2] * w[2]


class CubeGame:
    """Rubik's cube state machine for 2x2 or 3x3 cubes."""

    def __init__(self, size: int = 2) -> None:
        if size not in (2, 3):
            raise ValueError(f"size must be 2 or 3, got {size!r}")
        self._size = size
        self._stickers = self._make_solved(size)

    @property
    def size(self) -> int:
        return self._size

    @staticmethod
    def _make_solved(size: int) -> list[dict]:
        half = (size - 1) / 2
        offsets = [i - half for i in range(size)]
        stickers: list[dict] = []
        for face, normal in NORMALS.items():
            axis = next(i for i, v in enumerate(normal) if v != 0)
            others = [i for i in range(3) if i != axis]
            for a_val in offsets:
                for b_val in offsets:
                    pos = [0.0, 0.0, 0.0]
                    pos[axis] = normal[axis] * half
                    pos[others[0]] = a_val
                    pos[others[1]] = b_val
                    stickers.append(
                        {"position": tuple(pos), "normal": normal, "color": face}
                    )
        return stickers

    @staticmethod
    def _rotate_vec(vec: tuple, axis: int, quarters: int) -> tuple:
        r = list(vec)
        i = (axis + 1) % 3
        a = (axis + 2) % 3
        for _ in range((quarters + 4) % 4):
            new_i = -r[a]
            if new_i == 0:
                new_i = 0
            new_a = r[i]
            r[i] = new_i
            r[a] = new_a
        return tuple(r)

    @staticmethod
    def parse_move_spec(token: str, size: int) -> tuple[int, float, int]:
        """Parse one standard face move token into (axis, layer, quarters)."""
        normal = NORMALS[token[0]]
        axis = next(i for i, v in enumerate(normal) if v != 0)
        if token.endswith("2"):
            mult = 2
        elif token.endswith("'"):
            mult = -1
        else:
            mult = 1
        quarters = -normal[axis] * mult
        layer = normal[axis] * ((size - 1) / 2)
        return axis, layer, quarters

    def _apply_token(self, token: str) -> None:
        axis, layer, quarters = self.parse_move_spec(token, self._size)
        moved: list[dict] = []
        for s in self._stickers:
            pos = s["position"]
            if abs(pos[axis] - layer) < _EPS:
                moved.append(
                    {
                        "position": self._rotate_vec(pos, axis, quarters),
                        "normal": self._rotate_vec(s["normal"], axis, quarters),
                        "color": s["color"],
                    }
                )
            else:
                moved.append(s)
        self._stickers = moved

    def _apply_extended_token(self, token: str) -> None:
        base = token[0]
        if token.endswith("2"):
            mult = 2
        elif token.endswith("'"):
            mult = -1
        else:
            mult = 1
        axis, normal_sign, layer_type = _EXTENDED_MOVES[base]
        quarters = -normal_sign * mult
        moved: list[dict] = []
        for s in self._stickers:
            pos = s["position"]
            if layer_type == "all" or abs(pos[axis]) < _EPS:
                moved.append(
                    {
                        "position": self._rotate_vec(pos, axis, quarters),
                        "normal": self._rotate_vec(s["normal"], axis, quarters),
                        "color": s["color"],
                    }
                )
            else:
                moved.append(s)
        self._stickers = moved

    def _project(self) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        for face in FACES:
            normal = NORMALS[face]
            row_v = ROW_DIR[face]
            col_v = COL_DIR[face]
            face_stickers = [s for s in self._stickers if s["normal"] == normal]
            face_stickers.sort(
                key=lambda s: (-_dot(s["position"], row_v), _dot(s["position"], col_v))
            )
            result[face] = [s["color"] for s in face_stickers]
        return result

    @property
    def state(self) -> dict[str, list[str]]:
        """Current cube state as ``{face: [color chars]}`` in row-major order."""
        return self._project()

    def state_string(self) -> str:
        """Return compact flat color string in ``U R F D L B`` row-major order."""
        faces = self._project()
        return "".join("".join(faces[f]) for f in FACES)

    def load_state(self, state_str: str) -> None:
        """Reset to solved geometry and inject a flat ``U R F D L B`` color string."""
        expected_len = 6 * self._size * self._size
        if not isinstance(state_str, str) or len(state_str) != expected_len:
            raise ValueError(
                f"Expected state string of length {expected_len} for size {self._size}, "
                f"got {len(state_str) if isinstance(state_str, str) else type(state_str).__name__}."
            )
        if any(ch not in FACES for ch in state_str):
            raise ValueError("State string contains invalid face color character.")

        self._stickers = self._make_solved(self._size)
        idx = 0
        for face in FACES:
            normal = NORMALS[face]
            row_v = ROW_DIR[face]
            col_v = COL_DIR[face]
            face_stickers = [s for s in self._stickers if s["normal"] == normal]
            face_stickers.sort(
                key=lambda s: (-_dot(s["position"], row_v), _dot(s["position"], col_v))
            )
            for s in face_stickers:
                s["color"] = state_str[idx]
                idx += 1

    def apply_scramble(self, moves: str) -> None:
        """Reset to solved, then apply a scramble sequence."""
        tokens = moves.split()
        for token in tokens:
            if not is_valid_move(token, self._size, allow_extended=False):
                raise ValueError(f"Invalid scramble move token: {token!r}")
        self._stickers = self._make_solved(self._size)
        for token in tokens:
            self._apply_token(token)

    def step_token(self, token: str, allow_extended: bool = False) -> None:
        """Validate and execute a single move token."""
        if not is_valid_move(token, self._size, allow_extended=allow_extended):
            if token and token[0] in _EXTENDED_MOVES:
                raise ValueError("Middle-layer and whole-puzzle rotations are not allowed.")
            raise ValueError(f"Invalid move token: {token!r}")
        if token[0] in _EXTENDED_MOVES:
            self._apply_extended_token(token)
        else:
            self._apply_token(token)

    def apply_moves(
        self,
        moves: str,
        allow_extended: bool = False,
        max_moves: int | None = None,
    ) -> MoveResult:
        """Validate all tokens then execute up to ``max_moves``, stopping on solve."""
        tokens = moves.split()
        for token in tokens:
            if not is_valid_move(token, self._size, allow_extended=allow_extended):
                if token and token[0] in _EXTENDED_MOVES:
                    err = "Middle-layer and whole-puzzle rotations are not allowed."
                else:
                    err = f"Invalid move token: {token!r}"
                return MoveResult(moves_executed=0, error=err)

        executed = 0
        for token in tokens:
            if max_moves is not None and executed >= max_moves:
                break
            if token[0] in _EXTENDED_MOVES:
                self._apply_extended_token(token)
            else:
                self._apply_token(token)
            executed += 1
            if self.is_solved():
                break
        return MoveResult(moves_executed=executed)

    def render(self) -> str:
        """Render all six faces in ``U R F D L B`` text format."""
        faces = self._project()
        n = self._size
        lines: list[str] = []
        for face in FACES:
            cells = faces[face]
            rows = ["".join(cells[r * n : (r + 1) * n]) for r in range(n)]
            lines.append(f"{face} {' / '.join(rows)}")
        return "\n".join(lines)

    def is_solved(self) -> bool:
        """True if every face is non-empty and uniform in color."""
        faces = self._project()
        return all(bool(cells) and len(set(cells)) == 1 for cells in faces.values())
