"""Tests for engine2d.color — Color RGBA primitive."""

import math
import pytest

from engine2d.color import Color


# ------------------------------------------------------------------ #
# Construction and raw storage
# ------------------------------------------------------------------ #

def test_color_raw_storage_no_clamp():
    # Raw construction stores values as-is
    c = Color(2.0, -0.5, 0.5, 1.0)
    assert c.r == pytest.approx(2.0)
    assert c.g == pytest.approx(-0.5)
    assert c.b == pytest.approx(0.5)


def test_color_raw_add_clamps():
    c = Color(2.0, -0.5, 0.5, 1.0).add(Color.BLACK)
    assert c.r == pytest.approx(1.0)
    assert c.g == pytest.approx(0.0)
    assert c.b == pytest.approx(0.5)
    assert c.a == pytest.approx(1.0)


def test_color_from_rgba8_red():
    c = Color.from_rgba8(255, 0, 0, 255)
    assert c.r == pytest.approx(1.0, abs=1e-7)
    assert c.g == pytest.approx(0.0, abs=1e-7)
    assert c.b == pytest.approx(0.0, abs=1e-7)
    assert c.a == pytest.approx(1.0, abs=1e-7)


def test_color_from_rgba8_alpha():
    c = Color.from_rgba8(0, 255, 0, 128)
    assert c.a == pytest.approx(128 / 255.0, abs=1e-7)


def test_color_from_rgba8_default_alpha():
    c = Color.from_rgba8(100, 150, 200)
    assert c.a == pytest.approx(1.0, abs=1e-7)


# ------------------------------------------------------------------ #
# from_hex
# ------------------------------------------------------------------ #

def test_color_from_hex_rrggbb():
    c = Color.from_hex("#FF0000")
    assert c.r == pytest.approx(1.0, abs=1e-7)
    assert c.g == pytest.approx(0.0, abs=1e-7)
    assert c.b == pytest.approx(0.0, abs=1e-7)
    assert c.a == pytest.approx(1.0, abs=1e-7)


def test_color_from_hex_rrggbbaa():
    c = Color.from_hex("#FF000080")
    assert c.r == pytest.approx(1.0, abs=1e-7)
    assert c.a == pytest.approx(128 / 255.0, abs=1e-3)


def test_color_from_hex_no_hash():
    c = Color.from_hex("00FF00")
    assert c.g == pytest.approx(1.0, abs=1e-7)


def test_color_from_hex_invalid_raises():
    with pytest.raises(ValueError):
        Color.from_hex("invalid")


def test_color_from_hex_too_short_raises():
    with pytest.raises(ValueError):
        Color.from_hex("#FFF")


# ------------------------------------------------------------------ #
# lerp
# ------------------------------------------------------------------ #

def test_color_lerp_midpoint():
    mid = Color.lerp(Color.BLACK, Color.WHITE, 0.5)
    assert mid.r == pytest.approx(0.5, abs=1e-7)
    assert mid.g == pytest.approx(0.5, abs=1e-7)
    assert mid.b == pytest.approx(0.5, abs=1e-7)
    assert mid.a == pytest.approx(1.0, abs=1e-7)


def test_color_lerp_t0():
    result = Color.lerp(Color.BLACK, Color.WHITE, 0.0)
    assert result == Color.BLACK


def test_color_lerp_t1():
    result = Color.lerp(Color.BLACK, Color.WHITE, 1.0)
    assert result == Color.WHITE


def test_color_lerp_clamp_below():
    result = Color.lerp(Color.BLACK, Color.WHITE, -1.0)
    assert result == Color.BLACK


def test_color_lerp_clamp_above():
    result = Color.lerp(Color.BLACK, Color.WHITE, 2.0)
    assert result == Color.WHITE


# ------------------------------------------------------------------ #
# blend (Porter-Duff src over dst)
# ------------------------------------------------------------------ #

def test_color_blend_opaque_red_over_white():
    result = Color.blend(Color.RED, Color.WHITE)
    assert result.r == pytest.approx(1.0, abs=1e-6)
    assert result.g == pytest.approx(0.0, abs=1e-6)
    assert result.b == pytest.approx(0.0, abs=1e-6)
    assert result.a == pytest.approx(1.0, abs=1e-6)


def test_color_blend_50pct_red_over_white():
    src = Color(1.0, 0.0, 0.0, 0.5)
    dst = Color.WHITE
    result = Color.blend(src, dst)
    assert result.r == pytest.approx(1.0, abs=1e-5)
    assert result.g == pytest.approx(0.5, abs=1e-5)
    assert result.b == pytest.approx(0.5, abs=1e-5)
    assert result.a == pytest.approx(1.0, abs=1e-5)


def test_color_blend_transparent_over_white():
    result = Color.blend(Color.TRANSPARENT, Color.WHITE)
    assert result == Color.WHITE


# ------------------------------------------------------------------ #
# multiply
# ------------------------------------------------------------------ #

def test_color_multiply_by_white_identity():
    c = Color(0.4, 0.6, 0.8, 1.0)
    assert c.multiply(Color.WHITE) == pytest.approx(c)


def test_color_multiply_half():
    result = Color.WHITE.multiply(Color(0.5, 0.5, 0.5, 1.0))
    assert result.r == pytest.approx(0.5, abs=1e-9)
    assert result.g == pytest.approx(0.5, abs=1e-9)
    assert result.b == pytest.approx(0.5, abs=1e-9)


def test_color_multiply_clamps():
    result = Color(2.0, 0.5, 0.5, 1.0).multiply(Color(1.0, 0.5, 0.5, 1.0))
    assert result.r <= 1.0


# ------------------------------------------------------------------ #
# add
# ------------------------------------------------------------------ #

def test_color_add_clamps():
    result = Color(0.8, 0.8, 0.8, 1.0).add(Color(0.5, 0.5, 0.5, 0.0))
    assert result.r == pytest.approx(1.0)
    assert result.g == pytest.approx(1.0)


def test_color_add_below_zero_clamps():
    result = Color(0.0, 0.0, 0.0, 1.0).add(Color(-1.0, -1.0, -1.0, 0.0))
    assert result.r == pytest.approx(0.0)


# ------------------------------------------------------------------ #
# HSV conversion
# ------------------------------------------------------------------ #

def test_color_to_hsv_red():
    h, s, v = Color(1.0, 0.0, 0.0, 1.0).to_hsv()
    assert h == pytest.approx(0.0, abs=1e-6)
    assert s == pytest.approx(1.0, abs=1e-6)
    assert v == pytest.approx(1.0, abs=1e-6)


def test_color_hsv_roundtrip():
    original = Color(0.2, 0.7, 0.4, 0.9)
    h, s, v = original.to_hsv()
    recovered = Color.from_hsv(h, s, v, original.a)
    assert recovered.r == pytest.approx(original.r, abs=1e-6)
    assert recovered.g == pytest.approx(original.g, abs=1e-6)
    assert recovered.b == pytest.approx(original.b, abs=1e-6)


def test_color_from_hsv_green():
    c = Color.from_hsv(120.0, 1.0, 1.0)
    assert c.g == pytest.approx(1.0, abs=1e-6)
    assert c.r == pytest.approx(0.0, abs=1e-6)
    assert c.b == pytest.approx(0.0, abs=1e-6)


# ------------------------------------------------------------------ #
# HSL conversion
# ------------------------------------------------------------------ #

def test_color_hsl_roundtrip():
    original = Color(0.3, 0.5, 0.8, 1.0)
    h, s, l = original.to_hsl()
    recovered = Color.from_hsl(h, s, l, original.a)
    assert recovered.r == pytest.approx(original.r, abs=1e-6)
    assert recovered.g == pytest.approx(original.g, abs=1e-6)
    assert recovered.b == pytest.approx(original.b, abs=1e-6)


# ------------------------------------------------------------------ #
# with_alpha / with_rgb
# ------------------------------------------------------------------ #

def test_color_with_alpha():
    c = Color.RED.with_alpha(0.5)
    assert c.r == pytest.approx(1.0)
    assert c.a == pytest.approx(0.5)


def test_color_with_rgb():
    c = Color(0.0, 0.0, 0.0, 0.5).with_rgb(1.0, 0.0, 0.0)
    assert c.r == pytest.approx(1.0)
    assert c.a == pytest.approx(0.5)


# ------------------------------------------------------------------ #
# to_rgba8_int
# ------------------------------------------------------------------ #

def test_color_to_rgba8_int_white():
    assert Color.WHITE.to_rgba8_int() == 0xFFFFFFFF


def test_color_to_rgba8_int_transparent():
    assert Color.TRANSPARENT.to_rgba8_int() == 0x00000000


# ------------------------------------------------------------------ #
# Predefined constants
# ------------------------------------------------------------------ #

def test_color_white_components():
    assert Color.WHITE.r == pytest.approx(1.0)
    assert Color.WHITE.g == pytest.approx(1.0)
    assert Color.WHITE.b == pytest.approx(1.0)
    assert Color.WHITE.a == pytest.approx(1.0)


def test_color_black_components():
    assert Color.BLACK.r == pytest.approx(0.0)
    assert Color.BLACK.a == pytest.approx(1.0)


def test_color_transparent_alpha():
    assert Color.TRANSPARENT.a == pytest.approx(0.0)


def test_color_red():
    assert Color.RED.r == pytest.approx(1.0)
    assert Color.RED.g == pytest.approx(0.0)
    assert Color.RED.b == pytest.approx(0.0)


def test_color_green():
    assert Color.GREEN.g == pytest.approx(1.0)
    assert Color.GREEN.r == pytest.approx(0.0)


def test_color_blue():
    assert Color.BLUE.b == pytest.approx(1.0)


def test_color_yellow():
    assert Color.YELLOW.r == pytest.approx(1.0)
    assert Color.YELLOW.g == pytest.approx(1.0)
    assert Color.YELLOW.b == pytest.approx(0.0)


def test_color_cyan():
    assert Color.CYAN.g == pytest.approx(1.0)
    assert Color.CYAN.b == pytest.approx(1.0)


def test_color_magenta():
    assert Color.MAGENTA.r == pytest.approx(1.0)
    assert Color.MAGENTA.b == pytest.approx(1.0)
    assert Color.MAGENTA.g == pytest.approx(0.0)


# ------------------------------------------------------------------ #
# Equality and hash
# ------------------------------------------------------------------ #

def test_color_equality():
    assert Color(0.5, 0.5, 0.5, 1.0) == Color(0.5, 0.5, 0.5, 1.0)


def test_color_hash_equality():
    a = Color(0.5, 0.5, 0.5, 1.0)
    b = Color(0.5, 0.5, 0.5, 1.0)
    assert hash(a) == hash(b)


def test_color_usable_as_dict_key():
    d = {Color.RED: "red", Color.BLUE: "blue"}
    assert d[Color.RED] == "red"


def test_color_usable_in_set():
    s = {Color.RED, Color.RED, Color.BLUE}
    assert len(s) == 2


# ------------------------------------------------------------------ #
# Immutability
# ------------------------------------------------------------------ #

def test_color_immutable():
    c = Color(1.0, 0.0, 0.0, 1.0)
    with pytest.raises((AttributeError, TypeError)):
        c.r = 0.5  # type: ignore[misc]
