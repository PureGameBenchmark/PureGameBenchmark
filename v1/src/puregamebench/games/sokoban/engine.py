"""Pure Python stdlib Sokoban state machine and sound deadlock detector.

Symbol mapping:
    # = wall
    _ = empty floor (underscore, not space)
    . = goal
    $ = box (not on goal)
    @ = player (not on goal)
    * = box on goal
    + = player on goal
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

# Direction vectors: U=up(-row), D=down(+row), L=left(-col), R=right(+col)
DIRECTIONS: dict[str, tuple[int, int]] = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1),
}

WALL = "#"
FLOOR = "_"
GOAL = "."
BOX = "$"
PLAYER = "@"
BOX_ON_GOAL = "*"
PLAYER_ON_GOAL = "+"
VALID_SYMBOLS = frozenset({WALL, FLOOR, GOAL, BOX, PLAYER, BOX_ON_GOAL, PLAYER_ON_GOAL})


@dataclass
class MoveResult:
    """Outcome summary of executing a batch of moves on SokobanGame."""

    steps_executed: int
    boxes_pushed: int
    blocked_at: int | None
    deadlock: bool = False


class SokobanGame:
    """Sokoban state machine over a rectangular grid of symbols."""

    def __init__(self, grid: list[str]) -> None:
        if not grid:
            raise ValueError("grid must be non-empty")
        self._initial_grid: list[str] = list(grid)
        self._walls: set[tuple[int, int]] = set()
        self._goals: set[tuple[int, int]] = set()
        self._boxes: set[tuple[int, int]] = set()
        self._player: tuple[int, int] = (0, 0)
        self._rows: int = len(grid)
        self._cols: int = max(len(row) for row in grid) if grid else 0
        self._parse_initial()

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def walls(self) -> frozenset[tuple[int, int]]:
        return frozenset(self._walls)

    @property
    def goals(self) -> frozenset[tuple[int, int]]:
        return frozenset(self._goals)

    @property
    def boxes(self) -> frozenset[tuple[int, int]]:
        return frozenset(self._boxes)

    @property
    def player(self) -> tuple[int, int]:
        return self._player

    def _parse_initial(self) -> None:
        """Parse self._initial_grid into walls/goals/boxes/player."""
        for r, row in enumerate(self._initial_grid):
            for c, ch in enumerate(row):
                pos = (r, c)
                if ch == WALL:
                    self._walls.add(pos)
                elif ch == GOAL:
                    self._goals.add(pos)
                elif ch == BOX:
                    self._boxes.add(pos)
                elif ch == PLAYER:
                    self._player = pos
                elif ch == BOX_ON_GOAL:
                    self._boxes.add(pos)
                    self._goals.add(pos)
                elif ch == PLAYER_ON_GOAL:
                    self._player = pos
                    self._goals.add(pos)

    def grid_lines(self) -> list[str]:
        """Return current board state as a list of row strings."""
        rows: list[str] = []
        for r in range(self._rows):
            row_chars: list[str] = []
            for c in range(self._cols):
                pos = (r, c)
                if pos in self._walls:
                    row_chars.append(WALL)
                elif pos in self._boxes and pos in self._goals:
                    row_chars.append(BOX_ON_GOAL)
                elif pos in self._boxes:
                    row_chars.append(BOX)
                elif pos == self._player and pos in self._goals:
                    row_chars.append(PLAYER_ON_GOAL)
                elif pos == self._player:
                    row_chars.append(PLAYER)
                elif pos in self._goals:
                    row_chars.append(GOAL)
                else:
                    row_chars.append(FLOOR)
            rows.append("".join(row_chars))
        return rows

    def render(self) -> str:
        """Board as string with \\n between rows, using #_@.$+* symbols."""
        return "\n".join(self.grid_lines())

    def _in_bounds(self, pos: tuple[int, int]) -> bool:
        r, c = pos
        return 0 <= r < self._rows and 0 <= c < self._cols

    @staticmethod
    def parse_directions(directions: str) -> list[str]:
        """Parse a directions string into a list of single UDLR chars."""
        if not isinstance(directions, str):
            raise ValueError("directions must be a string")
        s = directions.strip().upper()
        if not s:
            return []
        if all(ch in DIRECTIONS for ch in s):
            return list(s)
        tokens: list[str] = []
        for chunk in s.replace(",", " ").split():
            if chunk:
                if len(chunk) == 1 and chunk in DIRECTIONS:
                    tokens.append(chunk)
                else:
                    raise ValueError(f"invalid direction token: {chunk!r}")
        return tokens

    @staticmethod
    def _parse_directions(directions: str) -> list[str]:
        return SokobanGame.parse_directions(directions)

    def step(self, direction: str) -> bool | None:
        """Execute one single UDLR step.

        Returns True if a box was pushed, False if plain movement, or None if blocked.
        """
        return self._step(direction)

    def _step(self, direction: str) -> bool | None:
        dr, dc = DIRECTIONS[direction]
        pr, pc = self._player
        target = (pr + dr, pc + dc)
        if not self._in_bounds(target) or target in self._walls:
            return None
        if target in self._boxes:
            box_dest = (target[0] + dr, target[1] + dc)
            if (
                not self._in_bounds(box_dest)
                or box_dest in self._walls
                or box_dest in self._boxes
            ):
                return None
            self._boxes.discard(target)
            self._boxes.add(box_dest)
            self._player = target
            return True
        self._player = target
        return False

    def move(self, directions: str, max_steps: int | None = None) -> MoveResult:
        """Execute a batch of moves up to ``max_steps``.

        A blocked step stays in place, counts as 1 step, and halts the remainder
        of the batch. Stops immediately upon solving, deadlock, or reaching ``max_steps``.
        """
        steps = self.parse_directions(directions)
        steps_executed = 0
        boxes_pushed = 0
        blocked_at: int | None = None
        deadlock = False

        for idx, d in enumerate(steps, start=1):
            if max_steps is not None and steps_executed >= max_steps:
                break
            pushed = self._step(d)
            steps_executed += 1
            if pushed is None:
                blocked_at = idx
                break
            if pushed:
                boxes_pushed += 1
            if self.is_solved():
                break
            if pushed and self.is_deadlock():
                deadlock = True
                break

        return MoveResult(
            steps_executed=steps_executed,
            boxes_pushed=boxes_pushed,
            blocked_at=blocked_at,
            deadlock=deadlock,
        )

    def is_solved(self) -> bool:
        """Return True iff every box sits on a goal square."""
        return bool(self._boxes) and self._boxes == self._goals

    def is_deadlock(self) -> bool:
        """Sound (zero false-positive) deadlock detection."""
        if not self._boxes:
            return False
        for box in self._boxes:
            if box in self._goals:
                continue
            if not self._box_can_reach_goal(box):
                return True
        return self._has_2x2_deadlock()

    def _has_2x2_deadlock(self) -> bool:
        """Return True if any 2x2 cluster of walls/boxes traps a non-goal box."""
        solid = self._walls | self._boxes
        for br, bc in self._boxes:
            if (br, bc) in self._goals:
                continue
            for dr in (-1, 0):
                for dc in (-1, 0):
                    r0, c0 = br + dr, bc + dc
                    cells = (
                        (r0, c0),
                        (r0, c0 + 1),
                        (r0 + 1, c0),
                        (r0 + 1, c0 + 1),
                    )
                    if all((not self._in_bounds(p)) or (p in solid) for p in cells):
                        return True
        return False

    def _box_can_reach_goal(self, box: tuple[int, int]) -> bool:
        """BFS over single-box push reachability ignoring other movable boxes."""
        if box in self._goals:
            return True
        visited: set[tuple[int, int]] = {box}
        queue: deque[tuple[int, int]] = deque([box])
        while queue:
            br, bc = queue.popleft()
            if (br, bc) in self._goals:
                return True
            for dr, dc in DIRECTIONS.values():
                player_cell = (br - dr, bc - dc)
                dest_cell = (br + dr, bc + dc)
                if not self._in_bounds(dest_cell) or dest_cell in self._walls:
                    continue
                if not self._in_bounds(player_cell) or player_cell in self._walls:
                    continue
                if dest_cell in visited:
                    continue
                visited.add(dest_cell)
                queue.append(dest_cell)
        return False

    def restart(self) -> None:
        """Reset to the initial parsed state."""
        self._walls = set()
        self._goals = set()
        self._boxes = set()
        self._player = (0, 0)
        self._parse_initial()
