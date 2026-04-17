from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from .math import Vec2i


class HeuristicType(Enum):
    """Distance heuristic used during A* node scoring."""
    MANHATTAN = auto()
    EUCLIDEAN = auto()
    CHEBYSHEV = auto()


class PathGrid:
    """2D walkability and cost grid for pathfinding.

    Cells are addressed by Vec2i coordinates. All cells are walkable with
    cost=1.0 by default. Mutations take effect on the next find_path call.

    Args:
        width: Number of columns (x-axis).
        height: Number of rows (y-axis).
    """

    def __init__(self, width: int, height: int) -> None:
        """Initialize a fully walkable grid of the given dimensions."""
        self._width = width
        self._height = height
        self._walkable: list[bool] = [True] * (width * height)
        self._cost: list[float] = [1.0] * (width * height)

    @property
    def width(self) -> int:
        """Grid width in cells."""
        return self._width

    @property
    def height(self) -> int:
        """Grid height in cells."""
        return self._height

    def _index(self, cell: Vec2i) -> int:
        return cell.y * self._width + cell.x

    def set_walkable(self, cell: Vec2i, walkable: bool) -> None:
        """Mark a cell as walkable or blocked.

        Args:
            cell: Grid coordinate to modify.
            walkable: True = passable, False = blocked.
        """
        if not self.in_bounds(cell):
            return
        self._walkable[self._index(cell)] = walkable

    def set_cost(self, cell: Vec2i, cost: float) -> None:
        """Set the movement cost multiplier for entering a cell.

        Args:
            cell: Grid coordinate to modify.
            cost: Movement cost (1.0 = normal, >1.0 = expensive, INF = impassable).
        """
        if not self.in_bounds(cell):
            return
        self._cost[self._index(cell)] = cost

    def is_walkable(self, cell: Vec2i) -> bool:
        """Return True if the cell is walkable and within bounds.

        Args:
            cell: Grid coordinate to query.

        Returns:
            True if passable.
        """
        if not self.in_bounds(cell):
            return False
        idx = self._index(cell)
        return self._walkable[idx] and self._cost[idx] < math.inf

    def get_cost(self, cell: Vec2i) -> float:
        """Return the movement cost for entering a cell.

        Args:
            cell: Grid coordinate to query.

        Returns:
            Cost value (default 1.0).
        """
        if not self.in_bounds(cell):
            return math.inf
        return self._cost[self._index(cell)]

    def in_bounds(self, cell: Vec2i) -> bool:
        """Return True if cell is within the grid dimensions.

        Args:
            cell: Grid coordinate to test.

        Returns:
            True if 0 <= x < width and 0 <= y < height.
        """
        return 0 <= cell.x < self._width and 0 <= cell.y < self._height


@dataclass
class PathRequest:
    """Parameters for a single pathfinding query.

    Args:
        start: Starting grid cell.
        goal: Destination grid cell.
        allow_diagonal: If True, 8-directional movement is used; else 4-directional.
        max_iterations: Maximum node expansions before the search is aborted.
    """
    start: Vec2i
    goal: Vec2i
    allow_diagonal: bool = False
    max_iterations: int = 10_000


@dataclass
class PathResult:
    """Result of a completed or aborted pathfinding query.

    Args:
        path: Ordered list of grid cells from start to goal (inclusive). Empty if not found.
        found: True if a complete path was located.
        cost: Total accumulated movement cost along path (0.0 if not found).
        iterations: Number of nodes expanded during the search.
    """
    path: list[Vec2i]
    found: bool
    cost: float
    iterations: int


_CARDINAL_OFFSETS = [
    Vec2i(0, 1),
    Vec2i(1, 0),
    Vec2i(0, -1),
    Vec2i(-1, 0),
]

_DIAGONAL_OFFSETS = [
    Vec2i(0, 1),
    Vec2i(1, 0),
    Vec2i(0, -1),
    Vec2i(-1, 0),
    Vec2i(1, 1),
    Vec2i(1, -1),
    Vec2i(-1, -1),
    Vec2i(-1, 1),
]


def _heuristic(a: Vec2i, b: Vec2i, h_type: HeuristicType) -> float:
    dx = abs(a.x - b.x)
    dy = abs(a.y - b.y)
    if h_type == HeuristicType.MANHATTAN:
        return float(dx + dy)
    elif h_type == HeuristicType.EUCLIDEAN:
        return math.sqrt(dx * dx + dy * dy)
    else:  # CHEBYSHEV
        return float(max(dx, dy))


def _is_diagonal(offset: Vec2i) -> bool:
    return offset.x != 0 and offset.y != 0


def _reconstruct_path(came_from: dict[Vec2i, Vec2i], goal: Vec2i) -> list[Vec2i]:
    """Reconstruct path from came_from map by tracing back from goal."""
    path = [goal]
    current = goal
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


class _AStarState:
    """Mutable A* search state for async operation."""

    def __init__(self, grid: PathGrid, request: PathRequest, heuristic: HeuristicType) -> None:
        self.grid = grid
        self.request = request
        self.heuristic = heuristic
        self.iterations = 0
        self.done = False
        self.result: Optional[PathResult] = None

        # open_set entries: (f, tie_breaker, node)
        self._counter = 0
        self.open_heap: list[tuple[float, int, Vec2i]] = []
        self.g_score: dict[Vec2i, float] = {}
        self.came_from: dict[Vec2i, Vec2i] = {}
        self.closed: set[Vec2i] = set()

        start = request.start
        goal = request.goal

        if start == goal:
            self.done = True
            self.result = PathResult(path=[], found=True, cost=0.0, iterations=0)
            return

        h = _heuristic(start, goal, heuristic)
        self.g_score[start] = 0.0
        heapq.heappush(self.open_heap, (h, self._counter, start))
        self._counter += 1

    def step(self, max_iter: int) -> Optional[PathResult]:
        """Run up to max_iter iterations. Returns PathResult when done, None if still in progress."""
        if self.done:
            return self.result

        request = self.request
        grid = self.grid
        goal = request.goal
        offsets = _DIAGONAL_OFFSETS if request.allow_diagonal else _CARDINAL_OFFSETS

        for _ in range(max_iter):
            if not self.open_heap:
                self.done = True
                self.result = PathResult(path=[], found=False, cost=0.0, iterations=self.iterations)
                return self.result

            if self.iterations >= request.max_iterations:
                self.done = True
                self.result = PathResult(path=[], found=False, cost=0.0, iterations=self.iterations)
                return self.result

            _, _, current = heapq.heappop(self.open_heap)

            if current in self.closed:
                continue

            self.closed.add(current)
            self.iterations += 1

            if current == goal:
                path = _reconstruct_path(self.came_from, goal)
                cost = self.g_score[goal]
                self.done = True
                self.result = PathResult(path=path, found=True, cost=cost, iterations=self.iterations)
                return self.result

            current_g = self.g_score.get(current, math.inf)

            for offset in offsets:
                neighbor = Vec2i(current.x + offset.x, current.y + offset.y)

                if not grid.in_bounds(neighbor):
                    continue
                if not grid.is_walkable(neighbor):
                    continue
                if neighbor in self.closed:
                    continue

                cell_cost = grid.get_cost(neighbor)
                move_cost = math.sqrt(2.0) * cell_cost if _is_diagonal(offset) else cell_cost
                tentative_g = current_g + move_cost

                if tentative_g < self.g_score.get(neighbor, math.inf):
                    self.g_score[neighbor] = tentative_g
                    self.came_from[neighbor] = current
                    h = _heuristic(neighbor, goal, self.heuristic)
                    f = tentative_g + h
                    heapq.heappush(self.open_heap, (f, self._counter, neighbor))
                    self._counter += 1

        return None  # still in progress


class Pathfinder:
    """A* pathfinder operating on a PathGrid.

    Synchronous and async (frame-budgeted) path resolution. Async state is
    held on the Pathfinder instance; only one async search may be in progress
    at a time per instance.

    Args:
        heuristic: Distance heuristic to use for node scoring.
    """

    def __init__(self, heuristic: HeuristicType = HeuristicType.MANHATTAN) -> None:
        """Initialize a Pathfinder with the given heuristic."""
        self._heuristic = heuristic
        self._async_state: Optional[_AStarState] = None
        self._async_request: Optional[PathRequest] = None

    def set_heuristic(self, heuristic: HeuristicType) -> None:
        """Change the active heuristic. Takes effect on the next find_path call.

        Args:
            heuristic: New heuristic type.
        """
        self._heuristic = heuristic

    def find_path(self, grid: PathGrid, request: PathRequest) -> PathResult:
        """Execute A* synchronously and return the complete result.

        Runs until the path is found, max_iterations is reached, or the open
        set is exhausted. Does not modify grid state.

        Args:
            grid: The walkability/cost grid.
            request: Query parameters including start, goal, and limits.

        Returns:
            PathResult with found status, path, cost, and iteration count.
        """
        state = _AStarState(grid, request, self._heuristic)
        if state.done:
            return state.result  # type: ignore[return-value]

        # Run all iterations at once
        result = state.step(request.max_iterations + 1)
        if result is not None:
            return result
        # If step returned None but we should be done (exhausted), check
        return state.step(1) or PathResult(path=[], found=False, cost=0.0, iterations=state.iterations)

    def find_path_async(
        self,
        grid: PathGrid,
        request: PathRequest,
        budget_ms: float,
    ) -> Optional[PathResult]:
        """Execute A* incrementally within a time budget.

        On first call for a new request, initializes search state. On each
        subsequent call (same request), resumes from where the previous call
        left off. Returns None while the search is incomplete. Returns a
        PathResult when found or exhausted.

        Args:
            grid: The walkability/cost grid.
            request: Query parameters. Must be the same object across resume calls.
            budget_ms: Maximum milliseconds to spend on this call.

        Returns:
            PathResult if the search completed this call; None if still in progress.
        """
        # Initialize new async state if this is a new request
        if self._async_state is None or self._async_request is not request:
            self._async_state = _AStarState(grid, request, self._heuristic)
            self._async_request = request
            if self._async_state.done:
                result = self._async_state.result
                self._async_state = None
                self._async_request = None
                return result

        state = self._async_state
        deadline = time.monotonic() + (budget_ms / 1000.0)

        while time.monotonic() < deadline:
            result = state.step(64)  # process in small chunks
            if result is not None:
                self._async_state = None
                self._async_request = None
                return result
            if state.done:
                self._async_state = None
                self._async_request = None
                return state.result

        return None  # still in progress

    def cancel_async(self) -> None:
        """Discard in-progress async search state."""
        self._async_state = None
        self._async_request = None
