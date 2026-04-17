"""Tests for engine2d.pathfinder — UC-MB-025."""
from __future__ import annotations

import math

import pytest

from engine2d.math import Vec2i
from engine2d.pathfinder import (
    HeuristicType,
    PathGrid,
    PathRequest,
    PathResult,
    Pathfinder,
)


# ---------------------------------------------------------------------------
# PathGrid
# ---------------------------------------------------------------------------

def test_pathgrid_dimensions():
    g = PathGrid(10, 8)
    assert g.width == 10
    assert g.height == 8


def test_pathgrid_all_walkable_by_default():
    g = PathGrid(5, 5)
    for x in range(5):
        for y in range(5):
            assert g.is_walkable(Vec2i(x, y))


def test_pathgrid_set_walkable_false():
    g = PathGrid(5, 5)
    g.set_walkable(Vec2i(2, 2), False)
    assert not g.is_walkable(Vec2i(2, 2))


def test_pathgrid_set_walkable_true_restores():
    g = PathGrid(5, 5)
    g.set_walkable(Vec2i(2, 2), False)
    g.set_walkable(Vec2i(2, 2), True)
    assert g.is_walkable(Vec2i(2, 2))


def test_pathgrid_default_cost_is_1():
    g = PathGrid(5, 5)
    assert g.get_cost(Vec2i(0, 0)) == pytest.approx(1.0)


def test_pathgrid_set_cost():
    g = PathGrid(5, 5)
    g.set_cost(Vec2i(2, 2), 3.0)
    assert g.get_cost(Vec2i(2, 2)) == pytest.approx(3.0)


def test_pathgrid_in_bounds():
    g = PathGrid(5, 5)
    assert g.in_bounds(Vec2i(0, 0))
    assert g.in_bounds(Vec2i(4, 4))
    assert not g.in_bounds(Vec2i(-1, 0))
    assert not g.in_bounds(Vec2i(5, 0))
    assert not g.in_bounds(Vec2i(0, 5))


def test_pathgrid_oob_not_walkable():
    g = PathGrid(5, 5)
    assert not g.is_walkable(Vec2i(-1, 0))
    assert not g.is_walkable(Vec2i(5, 5))


# ---------------------------------------------------------------------------
# Pathfinder — basic cases
# ---------------------------------------------------------------------------

def test_start_equals_goal():
    g = PathGrid(5, 5)
    pf = Pathfinder()
    result = pf.find_path(g, PathRequest(start=Vec2i(2, 2), goal=Vec2i(2, 2)))
    assert result.found
    assert result.path == []
    assert result.cost == pytest.approx(0.0)
    assert result.iterations == 0


def test_straight_line_cardinal():
    g = PathGrid(10, 1)
    pf = Pathfinder()
    result = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(5, 0)))
    assert result.found
    assert len(result.path) == 6  # 0,1,2,3,4,5 = Manhattan + 1
    assert result.path[0] == Vec2i(0, 0)
    assert result.path[-1] == Vec2i(5, 0)


def test_no_diagonal_adjacent_path():
    g = PathGrid(3, 3)
    pf = Pathfinder()
    result = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(1, 0)))
    assert result.found
    assert len(result.path) == 2


def test_path_includes_start_and_goal():
    g = PathGrid(10, 10)
    pf = Pathfinder()
    result = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(3, 4)))
    assert result.found
    assert result.path[0] == Vec2i(0, 0)
    assert result.path[-1] == Vec2i(3, 4)


def test_each_step_adjacent():
    """Each step in path is adjacent (no skipped cells)."""
    g = PathGrid(10, 10)
    pf = Pathfinder()
    result = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(5, 5),
                                          allow_diagonal=False))
    assert result.found
    for i in range(len(result.path) - 1):
        a = result.path[i]
        b = result.path[i + 1]
        dx = abs(a.x - b.x)
        dy = abs(a.y - b.y)
        assert dx + dy == 1  # cardinal adjacency only


def test_diagonal_path_shorter_waypoint_count():
    g = PathGrid(10, 10)
    pf = Pathfinder()
    r_cardinal = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(5, 5),
                                              allow_diagonal=False))
    r_diagonal = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(5, 5),
                                              allow_diagonal=True))
    assert r_diagonal.found and r_cardinal.found
    assert len(r_diagonal.path) < len(r_cardinal.path)


# ---------------------------------------------------------------------------
# Obstacle avoidance
# ---------------------------------------------------------------------------

def test_blocked_cell_not_in_path():
    g = PathGrid(5, 5)
    g.set_walkable(Vec2i(2, 0), False)  # block middle of row 0
    pf = Pathfinder()
    result = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(4, 0),
                                          allow_diagonal=False))
    assert result.found
    assert Vec2i(2, 0) not in result.path


def test_no_path_goal_surrounded():
    g = PathGrid(5, 5)
    # Surround (2,2)
    for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        g.set_walkable(Vec2i(2 + dx, 2 + dy), False)
    pf = Pathfinder()
    result = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(2, 2)))
    assert not result.found
    assert result.path == []


# ---------------------------------------------------------------------------
# max_iterations cap
# ---------------------------------------------------------------------------

def test_max_iterations_aborts_search():
    g = PathGrid(100, 100)
    pf = Pathfinder()
    result = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(99, 99),
                                          max_iterations=5))
    assert not result.found
    assert result.iterations <= 5


# ---------------------------------------------------------------------------
# Cost weighting
# ---------------------------------------------------------------------------

def test_high_cost_cell_avoided():
    """A 3-cost cell is avoided in favor of two 1-cost cells when possible."""
    # 3-wide, 3-tall grid
    # Direct path through (1,1) costs 3; going around (1,0)->(2,0)->(2,1) costs 2
    g = PathGrid(3, 3)
    g.set_cost(Vec2i(1, 1), 3.0)
    pf = Pathfinder(HeuristicType.MANHATTAN)
    result = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(2, 2),
                                          allow_diagonal=False))
    assert result.found
    # The path should have total cost less than going through the expensive cell
    # Going through expensive = cost through 3-cost cell
    # Path should avoid it if cheaper route exists
    assert Vec2i(1, 1) not in result.path or result.cost <= 5.0


def test_cost_reflected_in_result():
    g = PathGrid(3, 1)
    # cost of cell (1,0) = 5
    g.set_cost(Vec2i(1, 0), 5.0)
    pf = Pathfinder()
    result = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(2, 0)))
    assert result.found
    assert result.cost == pytest.approx(6.0, abs=1e-6)  # 5 + 1


# ---------------------------------------------------------------------------
# Heuristics
# ---------------------------------------------------------------------------

def test_manhattan_heuristic():
    pf = Pathfinder(HeuristicType.MANHATTAN)
    g = PathGrid(20, 20)
    r1 = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(10, 0)))
    assert r1.found


def test_euclidean_heuristic():
    pf = Pathfinder(HeuristicType.EUCLIDEAN)
    g = PathGrid(20, 20)
    r = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(5, 5),
                                     allow_diagonal=True))
    assert r.found


def test_chebyshev_heuristic():
    pf = Pathfinder(HeuristicType.CHEBYSHEV)
    g = PathGrid(20, 20)
    r = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(5, 5),
                                     allow_diagonal=True))
    assert r.found


def test_set_heuristic():
    pf = Pathfinder()
    pf.set_heuristic(HeuristicType.CHEBYSHEV)
    g = PathGrid(10, 10)
    r = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(5, 5),
                                     allow_diagonal=True))
    assert r.found


# ---------------------------------------------------------------------------
# Async pathfinding
# ---------------------------------------------------------------------------

def test_async_eventually_returns_same_as_sync():
    g = PathGrid(20, 20)
    pf_sync = Pathfinder()
    pf_async = Pathfinder()

    request = PathRequest(start=Vec2i(0, 0), goal=Vec2i(10, 10), allow_diagonal=False)
    sync_result = pf_sync.find_path(g, request)

    # Async: call repeatedly until result
    async_result = None
    for _ in range(1000):
        async_result = pf_async.find_path_async(g, request, budget_ms=1.0)
        if async_result is not None:
            break

    assert async_result is not None
    assert async_result.found == sync_result.found
    assert len(async_result.path) == len(sync_result.path)


def test_async_cancel():
    g = PathGrid(50, 50)
    pf = Pathfinder()
    request = PathRequest(start=Vec2i(0, 0), goal=Vec2i(49, 49))
    # Start async search
    pf.find_path_async(g, request, budget_ms=0.1)
    # Cancel
    pf.cancel_async()
    # New request on same pf instance should start fresh
    request2 = PathRequest(start=Vec2i(0, 0), goal=Vec2i(1, 0))
    result = None
    for _ in range(100):
        result = pf.find_path_async(g, request2, budget_ms=5.0)
        if result is not None:
            break
    assert result is not None
    assert result.found


def test_async_new_request_restarts():
    g = PathGrid(20, 20)
    pf = Pathfinder()
    req1 = PathRequest(start=Vec2i(0, 0), goal=Vec2i(10, 10))
    req2 = PathRequest(start=Vec2i(0, 0), goal=Vec2i(1, 0))

    # Start async on req1 for a bit
    pf.find_path_async(g, req1, budget_ms=0.1)

    # Now pass req2 — should restart
    result = None
    for _ in range(100):
        result = pf.find_path_async(g, req2, budget_ms=5.0)
        if result is not None:
            break
    assert result is not None
    assert result.found
    assert result.path[-1] == Vec2i(1, 0)


# ---------------------------------------------------------------------------
# Grid immutability during search
# ---------------------------------------------------------------------------

def test_grid_not_modified_by_pathfinding():
    g = PathGrid(10, 10)
    pf = Pathfinder()
    pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(9, 9)))
    # All cells should still be walkable
    for x in range(10):
        for y in range(10):
            assert g.is_walkable(Vec2i(x, y))


# ---------------------------------------------------------------------------
# Dynamic grid update
# ---------------------------------------------------------------------------

def test_repath_after_blocking_cell():
    g = PathGrid(5, 5)
    pf = Pathfinder()
    result1 = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(4, 0),
                                           allow_diagonal=False))
    assert Vec2i(2, 0) in result1.path

    g.set_walkable(Vec2i(2, 0), False)
    result2 = pf.find_path(g, PathRequest(start=Vec2i(0, 0), goal=Vec2i(4, 0),
                                           allow_diagonal=False))
    assert result2.found
    assert Vec2i(2, 0) not in result2.path
