"""Tests for engine2d.math — Vec2, Vec2i, Rect primitives."""

import math
import pytest

from engine2d.math import Vec2, Vec2i, Rect


# ------------------------------------------------------------------ #
# Vec2 arithmetic
# ------------------------------------------------------------------ #

def test_vec2_add():
    assert Vec2(1, 2) + Vec2(3, 4) == Vec2(4, 6)


def test_vec2_sub():
    assert Vec2(5, 6) - Vec2(2, 1) == Vec2(3, 5)


def test_vec2_mul_scalar():
    assert Vec2(2, 3) * 2.0 == Vec2(4, 6)


def test_vec2_rmul_scalar():
    assert 2.0 * Vec2(2, 3) == Vec2(4, 6)


def test_vec2_truediv():
    assert Vec2(4, 6) / 2.0 == Vec2(2, 3)


def test_vec2_neg():
    assert -Vec2(1, -2) == Vec2(-1, 2)


# ------------------------------------------------------------------ #
# Vec2 vector operations
# ------------------------------------------------------------------ #

def test_vec2_length():
    assert abs(Vec2(3, 4).length() - 5.0) < 1e-9


def test_vec2_length_squared():
    assert Vec2(3, 4).length_squared() == pytest.approx(25.0)


def test_vec2_normalize_length():
    n = Vec2(3, 4).normalize()
    assert abs(n.length() - 1.0) < 1e-9


def test_vec2_normalize_zero_raises():
    with pytest.raises(ZeroDivisionError):
        Vec2(0, 0).normalize()


def test_vec2_dot_perpendicular():
    assert Vec2(1, 0).dot(Vec2(0, 1)) == pytest.approx(0.0)


def test_vec2_dot_parallel():
    assert Vec2(1, 0).dot(Vec2(1, 0)) == pytest.approx(1.0)


def test_vec2_cross():
    # Right-hand rule: (1,0) x (0,1) = +1 (Z out of screen)
    assert Vec2(1, 0).cross(Vec2(0, 1)) == pytest.approx(1.0)


def test_vec2_cross_antiparallel():
    assert Vec2(0, 1).cross(Vec2(1, 0)) == pytest.approx(-1.0)


def test_vec2_angle():
    assert Vec2(1, 0).angle() == pytest.approx(0.0)
    assert Vec2(0, 1).angle() == pytest.approx(math.pi / 2)


def test_vec2_rotate_90():
    rotated = Vec2(1, 0).rotate(math.pi / 2)
    assert abs(rotated.x) < 1e-9
    assert abs(rotated.y - 1.0) < 1e-9


def test_vec2_distance():
    assert abs(Vec2.distance(Vec2(0, 0), Vec2(3, 4)) - 5.0) < 1e-9


def test_vec2_angle_between_perpendicular():
    a = Vec2(1, 0)
    b = Vec2(0, 1)
    assert abs(Vec2.angle_between(a, b) - math.pi / 2) < 1e-9


# ------------------------------------------------------------------ #
# Vec2 lerp
# ------------------------------------------------------------------ #

def test_vec2_lerp_t0():
    assert Vec2.lerp(Vec2(0, 0), Vec2(10, 10), 0.0) == Vec2(0, 0)


def test_vec2_lerp_t05():
    result = Vec2(0, 0).lerp(Vec2(10, 10), 0.5)
    assert result == Vec2(5, 5)


def test_vec2_lerp_t1():
    assert Vec2.lerp(Vec2(0, 0), Vec2(10, 10), 1.0) == Vec2(10, 10)


def test_vec2_lerp_clamps_below_zero():
    # t < 0 should clamp to 0
    result = Vec2(0, 0).lerp(Vec2(10, 10), -0.5)
    assert result == Vec2(0, 0)


def test_vec2_lerp_clamps_above_one():
    # t > 1 should clamp to 1
    result = Vec2(0, 0).lerp(Vec2(10, 10), 2.0)
    assert result == Vec2(10, 10)


# ------------------------------------------------------------------ #
# Vec2 static factories
# ------------------------------------------------------------------ #

def test_vec2_zero():
    assert Vec2.zero() == Vec2(0.0, 0.0)


def test_vec2_one():
    assert Vec2.one() == Vec2(1.0, 1.0)


# ------------------------------------------------------------------ #
# Vec2 conversion to Vec2i
# ------------------------------------------------------------------ #

def test_vec2_to_vec2i_positive_truncation():
    assert Vec2(3.9, 2.1).to_vec2i() == Vec2i(3, 2)


def test_vec2_to_vec2i_negative_truncation():
    # int(-2.1) == -2 in Python (truncates toward zero)
    assert Vec2(3.9, -2.1).to_vec2i() == Vec2i(3, -2)


# ------------------------------------------------------------------ #
# Vec2i
# ------------------------------------------------------------------ #

def test_vec2i_add():
    assert Vec2i(1, 2) + Vec2i(3, 4) == Vec2i(4, 6)


def test_vec2i_sub():
    assert Vec2i(5, 6) - Vec2i(2, 1) == Vec2i(3, 5)


def test_vec2i_mul():
    assert Vec2i(2, 3) * 3 == Vec2i(6, 9)


def test_vec2i_rmul():
    assert 3 * Vec2i(2, 3) == Vec2i(6, 9)


def test_vec2i_neg():
    assert -Vec2i(1, -2) == Vec2i(-1, 2)


def test_vec2i_to_vec2():
    assert Vec2i(3, 4).to_vec2() == Vec2(3.0, 4.0)


def test_vec2i_from_vec2_truncates():
    assert Vec2i.from_vec2(Vec2(3.9, -2.1)) == Vec2i(3, -2)


def test_vec2i_hashable_as_dict_key():
    d = {Vec2i(3, 4): "tile"}
    assert d[Vec2i(3, 4)] == "tile"


def test_vec2i_equality():
    assert Vec2i(3, 4) == Vec2i(3, 4)


def test_vec2i_usable_in_set():
    s = {Vec2i(1, 2), Vec2i(1, 2), Vec2i(3, 4)}
    assert len(s) == 2


def test_vec2i_zero():
    assert Vec2i.zero() == Vec2i(0, 0)


# ------------------------------------------------------------------ #
# Rect computed properties
# ------------------------------------------------------------------ #

def test_rect_edges():
    r = Rect(2, 3, 10, 5)
    assert r.left == 2
    assert r.right == 12
    assert r.top == 3
    assert r.bottom == 8


def test_rect_center():
    assert Rect(0, 0, 10, 10).center == Vec2(5, 5)


def test_rect_size():
    assert Rect(0, 0, 10, 5).size == Vec2(10, 5)


def test_rect_position():
    assert Rect(2, 3, 10, 5).position == Vec2(2, 3)


# ------------------------------------------------------------------ #
# Rect contains (half-open interval)
# ------------------------------------------------------------------ #

def test_rect_contains_interior():
    assert Rect(0, 0, 10, 10).contains(Vec2(5, 5)) is True


def test_rect_contains_right_edge_excluded():
    # Half-open: x=10 is outside [0, 10)
    assert Rect(0, 0, 10, 10).contains(Vec2(10, 5)) is False


def test_rect_contains_bottom_edge_excluded():
    assert Rect(0, 0, 10, 10).contains(Vec2(5, 10)) is False


def test_rect_contains_top_left_corner():
    assert Rect(0, 0, 10, 10).contains(Vec2(0, 0)) is True


def test_rect_contains_outside():
    assert Rect(0, 0, 10, 10).contains(Vec2(-1, 5)) is False


# ------------------------------------------------------------------ #
# Rect overlaps
# ------------------------------------------------------------------ #

def test_rect_overlaps_true():
    assert Rect(0, 0, 5, 5).overlaps(Rect(4, 4, 5, 5)) is True


def test_rect_overlaps_edge_only_false():
    # Rects share only an edge at x=5 — strict interior, no overlap
    assert Rect(0, 0, 5, 5).overlaps(Rect(5, 0, 5, 5)) is False


def test_rect_overlaps_no_intersection():
    assert Rect(0, 0, 3, 3).overlaps(Rect(10, 10, 3, 3)) is False


# ------------------------------------------------------------------ #
# Rect intersection
# ------------------------------------------------------------------ #

def test_rect_intersection_overlapping():
    result = Rect(0, 0, 4, 4).intersection(Rect(2, 2, 4, 4))
    assert result == Rect(2, 2, 2, 2)


def test_rect_intersection_no_overlap_returns_zero_size():
    result = Rect(0, 0, 5, 5).intersection(Rect(10, 10, 5, 5))
    assert result.w == pytest.approx(0.0)
    assert result.h == pytest.approx(0.0)


# ------------------------------------------------------------------ #
# Rect union
# ------------------------------------------------------------------ #

def test_rect_union():
    r = Rect(0, 0, 4, 4).union(Rect(2, 2, 4, 4))
    assert r == Rect(0, 0, 6, 6)


def test_rect_union_disjoint():
    r = Rect(0, 0, 2, 2).union(Rect(8, 8, 2, 2))
    assert r == Rect(0, 0, 10, 10)


# ------------------------------------------------------------------ #
# Rect expand
# ------------------------------------------------------------------ #

def test_rect_expand_positive():
    r = Rect(5, 5, 10, 10).expand(2.0)
    assert r == Rect(3, 3, 14, 14)


def test_rect_expand_negative_shrinks():
    r = Rect(0, 0, 10, 10).expand(-2.0)
    assert r == Rect(2, 2, 6, 6)


# ------------------------------------------------------------------ #
# Rect translate
# ------------------------------------------------------------------ #

def test_rect_translate():
    r = Rect(0, 0, 10, 10).translate(Vec2(3, 4))
    assert r == Rect(3, 4, 10, 10)


# ------------------------------------------------------------------ #
# Rect is_empty
# ------------------------------------------------------------------ #

def test_rect_is_empty_zero_width():
    assert Rect(0, 0, 0, 5).is_empty() is True


def test_rect_is_empty_zero_height():
    assert Rect(0, 0, 5, 0).is_empty() is True


def test_rect_is_empty_normal():
    assert Rect(0, 0, 1, 1).is_empty() is False


# ------------------------------------------------------------------ #
# Rect static factories
# ------------------------------------------------------------------ #

def test_rect_from_center():
    r = Rect.from_center(Vec2(5, 5), Vec2(10, 10))
    assert r == Rect(0, 0, 10, 10)


def test_rect_from_points():
    r = Rect.from_points(Vec2(1, 2), Vec2(5, 7))
    assert r == Rect(1, 2, 4, 5)


def test_rect_from_points_reversed_corners():
    r = Rect.from_points(Vec2(5, 7), Vec2(1, 2))
    assert r == Rect(1, 2, 4, 5)
