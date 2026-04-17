"""Tests for engine2d.collision — UC-MB-024."""
from __future__ import annotations

import math

import pytest

from engine2d.collision import (
    AABBShape,
    CircleShape,
    Collider,
    CollisionWorld,
    ContactManifold,
    PointShape,
    ShapeType,
)
from engine2d.math import Rect, Vec2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_aabb(cx: float, cy: float, hw: float = 10.0, hh: float = 10.0,
              layer: int = 0xFFFF, mask: int = 0xFFFF) -> Collider:
    return Collider(shape=AABBShape(shape_type=ShapeType.AABB, half_width=hw, half_height=hh),
                    position=Vec2(cx, cy), layer=layer, mask=mask)


def make_circle(cx: float, cy: float, r: float = 10.0,
                layer: int = 0xFFFF, mask: int = 0xFFFF) -> Collider:
    return Collider(shape=CircleShape(shape_type=ShapeType.CIRCLE, radius=r),
                    position=Vec2(cx, cy), layer=layer, mask=mask)


def make_point(cx: float, cy: float, layer: int = 0xFFFF, mask: int = 0xFFFF) -> Collider:
    return Collider(shape=PointShape(shape_type=ShapeType.POINT),
                    position=Vec2(cx, cy), layer=layer, mask=mask)


def world_with(*colliders: Collider) -> CollisionWorld:
    w = CollisionWorld(cell_size=64.0)
    for c in colliders:
        w.add_collider(c)
    return w


# ---------------------------------------------------------------------------
# CollisionWorld add/remove
# ---------------------------------------------------------------------------

def test_add_collider_assigns_id():
    world = CollisionWorld()
    c = make_aabb(0, 0)
    cid = world.add_collider(c)
    assert cid >= 0
    assert c.collider_id == cid


def test_remove_collider_noop_for_unknown():
    world = CollisionWorld()
    world.remove_collider(9999)  # should not raise


def test_remove_collider_excluded_from_detect():
    a = make_aabb(0, 0)
    b = make_aabb(5, 0)  # overlapping
    world = world_with(a, b)
    bid = b.collider_id
    world.remove_collider(bid)
    manifolds = world.detect_all()
    assert not any(m.collider_b.collider_id == bid or m.collider_a.collider_id == bid
                   for m in manifolds)


# ---------------------------------------------------------------------------
# AABB vs AABB
# ---------------------------------------------------------------------------

def test_aabb_aabb_overlapping_produces_manifold():
    a = make_aabb(0, 0, hw=10, hh=10)
    b = make_aabb(15, 0, hw=10, hh=10)  # overlap of 5 units on x
    world = world_with(a, b)
    manifolds = world.detect_all()
    assert len(manifolds) == 1
    m = manifolds[0]
    assert m.depth > 0
    assert abs(m.normal.x) == pytest.approx(1.0, abs=1e-6) or abs(m.normal.y) == pytest.approx(1.0, abs=1e-6)


def test_aabb_aabb_no_overlap_no_manifold():
    a = make_aabb(0, 0, hw=10, hh=10)
    b = make_aabb(25, 0, hw=10, hh=10)  # gap of 5 units
    world = world_with(a, b)
    assert len(world.detect_all()) == 0


def test_aabb_aabb_touching_no_manifold():
    """Adjacent with zero penetration returns no contact."""
    a = make_aabb(0, 0, hw=10, hh=10)
    b = make_aabb(20, 0, hw=10, hh=10)  # exactly touching at x=10
    world = world_with(a, b)
    # detect_all uses strict overlap (> 0), touching edge = 0 penetration
    manifolds = world.detect_all()
    assert len(manifolds) == 0


def test_aabb_aabb_normal_axis_aligned():
    """Contact normal for AABB-AABB is axis-aligned."""
    a = make_aabb(0, 0, hw=10, hh=10)
    b = make_aabb(15, 0, hw=10, hh=10)  # overlap on x axis
    world = world_with(a, b)
    m = world.detect_all()[0]
    # Normal should be along x axis
    assert abs(m.normal.y) < 1e-6
    assert abs(abs(m.normal.x) - 1.0) < 1e-6


def test_aabb_aabb_depth():
    a = make_aabb(0, 0, hw=10, hh=10)
    b = make_aabb(15, 0, hw=10, hh=10)  # overlap = 20 - 15 = 5
    world = world_with(a, b)
    m = world.detect_all()[0]
    assert m.depth == pytest.approx(5.0, abs=1e-6)


# ---------------------------------------------------------------------------
# AABB vs Circle
# ---------------------------------------------------------------------------

def test_aabb_circle_intersecting():
    a = make_aabb(0, 0, hw=10, hh=10)
    b = make_circle(15, 0, r=10)  # circle overlaps AABB
    world = world_with(a, b)
    manifolds = world.detect_all()
    assert len(manifolds) == 1
    assert manifolds[0].depth > 0


def test_aabb_circle_separated():
    a = make_aabb(0, 0, hw=10, hh=10)
    b = make_circle(25, 0, r=5)  # gap of 10 units
    world = world_with(a, b)
    assert len(world.detect_all()) == 0


# ---------------------------------------------------------------------------
# Circle vs Circle
# ---------------------------------------------------------------------------

def test_circle_circle_overlapping():
    a = make_circle(0, 0, r=10)
    b = make_circle(15, 0, r=10)  # overlap of 5
    world = world_with(a, b)
    manifolds = world.detect_all()
    assert len(manifolds) == 1
    assert manifolds[0].depth == pytest.approx(5.0, abs=1e-6)


def test_circle_circle_separated():
    a = make_circle(0, 0, r=5)
    b = make_circle(15, 0, r=5)  # gap of 5
    world = world_with(a, b)
    assert len(world.detect_all()) == 0


def test_circle_circle_depth_formula():
    """Penetration depth = radius_a + radius_b - center_distance."""
    a = make_circle(0, 0, r=1.0)
    b = make_circle(0.5, 0, r=1.0)  # center dist = 0.5, radii sum = 2.0
    world = world_with(a, b)
    m = world.detect_all()[0]
    assert m.depth == pytest.approx(1.5, abs=1e-6)


# ---------------------------------------------------------------------------
# Point tests
# ---------------------------------------------------------------------------

def test_point_inside_aabb():
    pt = make_point(5, 5)
    box = make_aabb(0, 0, hw=10, hh=10)
    world = world_with(pt, box)
    assert len(world.detect_all()) == 1


def test_point_outside_aabb():
    pt = make_point(50, 50)
    box = make_aabb(0, 0, hw=10, hh=10)
    world = world_with(pt, box)
    assert len(world.detect_all()) == 0


def test_point_inside_circle():
    pt = make_point(3, 0)
    circ = make_circle(0, 0, r=10)
    world = world_with(pt, circ)
    assert len(world.detect_all()) == 1


def test_point_outside_circle():
    pt = make_point(20, 0)
    circ = make_circle(0, 0, r=10)
    world = world_with(pt, circ)
    assert len(world.detect_all()) == 0


# ---------------------------------------------------------------------------
# Layer / mask filtering
# ---------------------------------------------------------------------------

def test_layer_mask_mismatch_no_manifold():
    a = make_aabb(0, 0, layer=0x0001, mask=0x0002)
    b = make_aabb(5, 0, layer=0x0004, mask=0x0008)
    # Neither direction matches
    world = world_with(a, b)
    assert len(world.detect_all()) == 0


def test_layer_mask_one_direction_fails():
    a = make_aabb(0, 0, layer=0x0001, mask=0x0002)
    b = make_aabb(5, 0, layer=0x0002, mask=0x0004)
    # a.layer & b.mask = 1 & 4 = 0 → fails
    world = world_with(a, b)
    assert len(world.detect_all()) == 0


def test_layer_mask_both_pass():
    a = make_aabb(0, 0, layer=0x0001, mask=0x0002)
    b = make_aabb(5, 0, layer=0x0002, mask=0x0001)
    world = world_with(a, b)
    assert len(world.detect_all()) == 1


# ---------------------------------------------------------------------------
# check_pair (ignores layer filters)
# ---------------------------------------------------------------------------

def test_check_pair_ignores_layer():
    a = make_aabb(0, 0, layer=0x0001, mask=0x0002)
    b = make_aabb(5, 0, layer=0x0004, mask=0x0008)
    world = CollisionWorld()
    world.add_collider(a)
    world.add_collider(b)
    result = world.check_pair(a, b)
    assert result is not None  # shapes overlap, layer ignored


def test_check_pair_no_overlap():
    a = make_aabb(0, 0, hw=5, hh=5)
    b = make_aabb(50, 0, hw=5, hh=5)
    world = CollisionWorld()
    world.add_collider(a)
    world.add_collider(b)
    assert world.check_pair(a, b) is None


# ---------------------------------------------------------------------------
# query_point
# ---------------------------------------------------------------------------

def test_query_point_inside_aabb():
    box = make_aabb(0, 0, hw=10, hh=10)
    world = CollisionWorld()
    world.add_collider(box)
    results = world.query_point(Vec2(5, 5))
    assert box in results


def test_query_point_outside():
    box = make_aabb(0, 0, hw=5, hh=5)
    world = CollisionWorld()
    world.add_collider(box)
    results = world.query_point(Vec2(100, 100))
    assert len(results) == 0


def test_query_point_mask_filter():
    box = make_aabb(0, 0, hw=10, hh=10, layer=0x0001)
    world = CollisionWorld()
    world.add_collider(box)
    # mask=0x0002 won't match layer=0x0001
    results = world.query_point(Vec2(5, 5), mask=0x0002)
    assert len(results) == 0


# ---------------------------------------------------------------------------
# query_rect
# ---------------------------------------------------------------------------

def test_query_rect_overlapping():
    box = make_aabb(0, 0, hw=10, hh=10)
    world = CollisionWorld()
    world.add_collider(box)
    results = world.query_rect(Rect(-5, -5, 10, 10))
    assert box in results


def test_query_rect_non_overlapping():
    box = make_aabb(0, 0, hw=10, hh=10)
    world = CollisionWorld()
    world.add_collider(box)
    results = world.query_rect(Rect(100, 100, 10, 10))
    assert len(results) == 0


# ---------------------------------------------------------------------------
# query_circle
# ---------------------------------------------------------------------------

def test_query_circle_finds_overlapping_aabb():
    box = make_aabb(0, 0, hw=10, hh=10)
    world = CollisionWorld()
    world.add_collider(box)
    results = world.query_circle(Vec2(0, 0), 5.0)
    assert box in results


def test_query_circle_no_overlap():
    box = make_aabb(0, 0, hw=5, hh=5)
    world = CollisionWorld()
    world.add_collider(box)
    results = world.query_circle(Vec2(100, 100), 5.0)
    assert len(results) == 0


# ---------------------------------------------------------------------------
# broadphase_candidates
# ---------------------------------------------------------------------------

def test_broadphase_reduces_pairs():
    """Spatial hash should produce fewer candidate pairs than O(n^2) for clustered colliders."""
    world = CollisionWorld(cell_size=64.0)
    # Place 10 colliders far apart (each in different cells)
    for i in range(10):
        c = make_aabb(i * 200.0, 0, hw=5, hh=5)
        world.add_collider(c)

    candidates = world.broadphase_candidates()
    n = 10
    max_possible = n * (n - 1) // 2  # 45
    # Colliders are in separate cells, so candidates should be << 45
    assert len(candidates) < max_possible


# ---------------------------------------------------------------------------
# Duplicate pair detection
# ---------------------------------------------------------------------------

def test_no_duplicate_manifolds():
    """Each pair tested exactly once regardless of shared cell count."""
    a = make_aabb(0, 0, hw=10, hh=10)
    b = make_aabb(5, 0, hw=10, hh=10)
    world = world_with(a, b)
    manifolds = world.detect_all()
    assert len(manifolds) == 1


# ---------------------------------------------------------------------------
# Normal direction convention
# ---------------------------------------------------------------------------

def test_normal_points_from_b_to_a_for_circles():
    a = make_circle(5, 0, r=10)
    b = make_circle(-5, 0, r=10)
    world = world_with(a, b)
    m = world.detect_all()[0]
    # a is to the right of b; normal should point in +x direction (from b to a)
    assert m.normal.x > 0
