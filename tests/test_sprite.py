"""Tests for engine2d.sprite — TextureRegion and Sprite."""

import math
import pytest

from engine2d.color import Color
from engine2d.math import Rect, Vec2
from engine2d.sprite import Sprite, TextureRegion


# ------------------------------------------------------------------ #
# TextureRegion
# ------------------------------------------------------------------ #

def test_texture_region_size():
    tr = TextureRegion("atlas", 0, 0, 32, 16)
    assert tr.size == Vec2(32.0, 16.0)


def test_texture_region_attributes():
    tr = TextureRegion("tex", 10, 20, 64, 64)
    assert tr.texture_id == "tex"
    assert tr.x == 10
    assert tr.y == 20
    assert tr.w == 64
    assert tr.h == 64


# ------------------------------------------------------------------ #
# Sprite defaults
# ------------------------------------------------------------------ #

def test_sprite_defaults():
    tr = TextureRegion("t", 0, 0, 32, 32)
    s = Sprite(tr)
    assert s.position == Vec2(0.0, 0.0)
    assert s.origin == Vec2(0.5, 0.5)
    assert s.scale == Vec2(1.0, 1.0)
    assert s.rotation == pytest.approx(0.0)
    assert s.visible is True
    assert s.z_order == 0
    assert s.flip_x is False
    assert s.flip_y is False


def test_sprite_default_tint_is_white():
    tr = TextureRegion("t", 0, 0, 32, 32)
    s = Sprite(tr)
    assert s.tint == Color.WHITE


# ------------------------------------------------------------------ #
# get_bounds — no rotation, centered origin
# ------------------------------------------------------------------ #

def test_get_bounds_centered_origin_no_rotation():
    # Centered origin (0.5, 0.5), position (10, 20), 32x32 region
    # Expected: top-left = (10 - 16, 20 - 16) = (-6, 4), size = 32x32
    tr = TextureRegion("t", 0, 0, 32, 32)
    s = Sprite(tr, position=Vec2(10.0, 20.0))
    b = s.get_bounds()
    assert b.x == pytest.approx(-6.0, abs=1e-9)
    assert b.y == pytest.approx(4.0, abs=1e-9)
    assert b.w == pytest.approx(32.0, abs=1e-9)
    assert b.h == pytest.approx(32.0, abs=1e-9)


# ------------------------------------------------------------------ #
# get_bounds — scale
# ------------------------------------------------------------------ #

def test_get_bounds_scale_doubles_size():
    tr = TextureRegion("t", 0, 0, 32, 32)
    s = Sprite(tr, position=Vec2(0.0, 0.0), scale=Vec2(2.0, 2.0))
    b = s.get_bounds()
    assert b.w == pytest.approx(64.0, abs=1e-9)
    assert b.h == pytest.approx(64.0, abs=1e-9)


# ------------------------------------------------------------------ #
# get_bounds — flip does not change AABB
# ------------------------------------------------------------------ #

def test_get_bounds_flip_x_unchanged():
    tr = TextureRegion("t", 0, 0, 32, 32)
    s1 = Sprite(tr, position=Vec2(0.0, 0.0))
    s2 = Sprite(tr, position=Vec2(0.0, 0.0), flip_x=True)
    b1 = s1.get_bounds()
    b2 = s2.get_bounds()
    assert b1.w == pytest.approx(b2.w, abs=1e-9)
    assert b1.h == pytest.approx(b2.h, abs=1e-9)


def test_get_bounds_flip_y_unchanged():
    tr = TextureRegion("t", 0, 0, 32, 32)
    s = Sprite(tr, position=Vec2(0.0, 0.0), flip_y=True)
    b = s.get_bounds()
    assert b.w == pytest.approx(32.0, abs=1e-9)
    assert b.h == pytest.approx(32.0, abs=1e-9)


# ------------------------------------------------------------------ #
# get_bounds — rotation
# ------------------------------------------------------------------ #

def test_get_bounds_rotation_90_swaps_dimensions():
    # 32x16 sprite rotated 90 degrees → AABB is approximately 16x32
    tr = TextureRegion("t", 0, 0, 32, 16)
    s = Sprite(tr, position=Vec2(0.0, 0.0), rotation=math.pi / 2)
    b = s.get_bounds()
    assert b.w == pytest.approx(16.0, abs=1e-6)
    assert b.h == pytest.approx(32.0, abs=1e-6)


def test_get_bounds_rotation_45_expands_aabb():
    # Square rotated 45 degrees → AABB should be larger than unrotated
    tr = TextureRegion("t", 0, 0, 32, 32)
    s_no_rot = Sprite(tr, position=Vec2(0.0, 0.0))
    s_rot = Sprite(tr, position=Vec2(0.0, 0.0), rotation=math.pi / 4)
    assert s_rot.get_bounds().w > s_no_rot.get_bounds().w


# ------------------------------------------------------------------ #
# get_bounds — top-left origin
# ------------------------------------------------------------------ #

def test_get_bounds_topleft_origin():
    # origin (0,0): top-left of sprite placed at position
    tr = TextureRegion("t", 0, 0, 32, 32)
    pos = Vec2(5.0, 10.0)
    s = Sprite(tr, position=pos, origin=Vec2(0.0, 0.0))
    b = s.get_bounds()
    assert b.x == pytest.approx(pos.x, abs=1e-9)
    assert b.y == pytest.approx(pos.y, abs=1e-9)


# ------------------------------------------------------------------ #
# Tint
# ------------------------------------------------------------------ #

def test_tint_white_identity_multiply():
    # White tint × any color = same color
    for component in [0.0, 0.5, 1.0]:
        c = Color(component, component, component, 1.0)
        result = c.multiply(Color.WHITE)
        assert result == c


# ------------------------------------------------------------------ #
# z_order sorting
# ------------------------------------------------------------------ #

def test_z_order_sorting():
    tr = TextureRegion("t", 0, 0, 32, 32)
    s1 = Sprite(tr, z_order=3)
    s2 = Sprite(tr, z_order=5)
    sprites = sorted([s2, s1], key=lambda s: s.z_order)
    assert sprites[0].z_order == 3
    assert sprites[1].z_order == 5


# ------------------------------------------------------------------ #
# visible flag
# ------------------------------------------------------------------ #

def test_visible_false_bounds_still_computed():
    tr = TextureRegion("t", 0, 0, 32, 32)
    s = Sprite(tr, position=Vec2(10.0, 10.0), visible=False)
    b = s.get_bounds()
    assert b.w == pytest.approx(32.0, abs=1e-9)


# ------------------------------------------------------------------ #
# set_origin
# ------------------------------------------------------------------ #

def test_set_origin():
    tr = TextureRegion("t", 0, 0, 32, 32)
    s = Sprite(tr)
    s.set_origin(Vec2(0.0, 0.0))
    assert s.origin == Vec2(0.0, 0.0)


# ------------------------------------------------------------------ #
# get_origin_offset
# ------------------------------------------------------------------ #

def test_get_origin_offset_center():
    tr = TextureRegion("t", 0, 0, 32, 32)
    s = Sprite(tr)  # default origin (0.5, 0.5), scale (1,1)
    offset = s.get_origin_offset()
    assert offset.x == pytest.approx(16.0, abs=1e-9)
    assert offset.y == pytest.approx(16.0, abs=1e-9)


def test_get_origin_offset_topleft():
    tr = TextureRegion("t", 0, 0, 32, 32)
    s = Sprite(tr, origin=Vec2(0.0, 0.0))
    offset = s.get_origin_offset()
    assert offset.x == pytest.approx(0.0, abs=1e-9)
    assert offset.y == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------ #
# batch_key
# ------------------------------------------------------------------ #

def test_batch_key():
    tr = TextureRegion("atlas", 0, 0, 32, 32)
    s = Sprite(tr, z_order=2)
    assert s.batch_key == (2, "atlas")


def test_batch_key_same_texture_batchable():
    tr = TextureRegion("shared", 0, 0, 32, 32)
    s1 = Sprite(tr, z_order=0)
    s2 = Sprite(tr, z_order=0)
    assert s1.batch_key == s2.batch_key


# ------------------------------------------------------------------ #
# Texture region swap
# ------------------------------------------------------------------ #

def test_texture_region_swap_updates_bounds():
    tr1 = TextureRegion("t", 0, 0, 32, 32)
    tr2 = TextureRegion("t", 0, 0, 64, 64)
    s = Sprite(tr1)
    b1 = s.get_bounds()
    s.texture_region = tr2
    b2 = s.get_bounds()
    assert b2.w > b1.w
