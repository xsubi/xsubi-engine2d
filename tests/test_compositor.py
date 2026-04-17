"""Tests for engine2d.compositor — UC-MB-031."""
from __future__ import annotations

import pytest

from engine2d.compositor import Layer, LayerCompositor
from engine2d.math import Vec2


# ---------------------------------------------------------------------------
# Helpers — minimal Camera2D stub for tick()
# ---------------------------------------------------------------------------

class StubCamera:
    def __init__(self, x: float = 0.0, y: float = 0.0):
        self.position = Vec2(x, y)


# ---------------------------------------------------------------------------
# add_layer
# ---------------------------------------------------------------------------

def test_add_layer_returns_layer():
    comp = LayerCompositor()
    layer = comp.add_layer("sky", z_order=0, parallax=0.0)
    assert isinstance(layer, Layer)
    assert layer.name == "sky"
    assert layer.z_order == 0
    assert layer.parallax == 0.0


def test_add_layer_defaults_visible_opacity():
    comp = LayerCompositor()
    layer = comp.add_layer("bg", z_order=1, parallax=0.5)
    assert layer.visible is True
    assert layer.opacity == 1.0


def test_add_layer_explicit_visible_opacity():
    comp = LayerCompositor()
    layer = comp.add_layer("overlay", z_order=5, parallax=1.0, visible=False, opacity=0.5)
    assert layer.visible is False
    assert layer.opacity == pytest.approx(0.5)


def test_add_layer_duplicate_raises():
    comp = LayerCompositor()
    comp.add_layer("dup", z_order=0, parallax=1.0)
    with pytest.raises(ValueError):
        comp.add_layer("dup", z_order=1, parallax=0.5)


# ---------------------------------------------------------------------------
# remove_layer
# ---------------------------------------------------------------------------

def test_remove_layer():
    comp = LayerCompositor()
    comp.add_layer("sky", z_order=0, parallax=0.0)
    comp.remove_layer("sky")
    with pytest.raises(KeyError):
        comp.get_layer("sky")


def test_remove_layer_unknown_raises():
    comp = LayerCompositor()
    with pytest.raises(KeyError):
        comp.remove_layer("nonexistent")


# ---------------------------------------------------------------------------
# get_layer
# ---------------------------------------------------------------------------

def test_get_layer_returns_correct():
    comp = LayerCompositor()
    comp.add_layer("gameplay", z_order=1, parallax=1.0)
    layer = comp.get_layer("gameplay")
    assert layer.name == "gameplay"


def test_get_layer_unknown_raises():
    comp = LayerCompositor()
    with pytest.raises(KeyError):
        comp.get_layer("nonexistent")


# ---------------------------------------------------------------------------
# get_sorted_layers
# ---------------------------------------------------------------------------

def test_get_sorted_layers_by_z_order():
    comp = LayerCompositor()
    comp.add_layer("fg", z_order=2, parallax=1.5)
    comp.add_layer("bg", z_order=0, parallax=0.0)
    comp.add_layer("mid", z_order=1, parallax=0.5)
    layers = comp.get_sorted_layers()
    assert [l.z_order for l in layers] == [0, 1, 2]


def test_get_sorted_layers_stable_on_tie():
    comp = LayerCompositor()
    comp.add_layer("first", z_order=5, parallax=1.0)
    comp.add_layer("second", z_order=5, parallax=0.5)
    layers = comp.get_sorted_layers()
    # Both have z_order=5; stable insertion order preserved
    names = [l.name for l in layers]
    assert names == ["first", "second"]


def test_get_sorted_layers_includes_invisible():
    comp = LayerCompositor()
    comp.add_layer("visible", z_order=0, parallax=1.0, visible=True)
    comp.add_layer("hidden", z_order=1, parallax=1.0, visible=False)
    layers = comp.get_sorted_layers()
    names = [l.name for l in layers]
    assert "hidden" in names
    hidden = comp.get_layer("hidden")
    assert hidden.visible is False


def test_get_sorted_layers_mixed_z_orders():
    comp = LayerCompositor()
    comp.add_layer("z10", z_order=10, parallax=1.0)
    comp.add_layer("z0", z_order=0, parallax=1.0)
    comp.add_layer("z5", z_order=5, parallax=1.0)
    layers = comp.get_sorted_layers()
    assert [l.z_order for l in layers] == [0, 5, 10]


# ---------------------------------------------------------------------------
# get_layer_offset — parallax formula
# ---------------------------------------------------------------------------

def test_offset_parallax_1_is_zero():
    """parallax=1.0 → layer scrolls with camera → no relative offset."""
    comp = LayerCompositor()
    comp.add_layer("gameplay", z_order=1, parallax=1.0)
    offset = comp.get_layer_offset("gameplay", Vec2(100, 50))
    assert offset == Vec2(0.0, 0.0)


def test_offset_parallax_0_equals_camera():
    """parallax=0.0 → screen-fixed → offset = camera_position."""
    comp = LayerCompositor()
    comp.add_layer("sky", z_order=0, parallax=0.0)
    offset = comp.get_layer_offset("sky", Vec2(100, 50))
    assert offset.x == pytest.approx(100.0)
    assert offset.y == pytest.approx(50.0)


def test_offset_parallax_half():
    """parallax=0.5 → offset = camera * 0.5."""
    comp = LayerCompositor()
    comp.add_layer("bg", z_order=0, parallax=0.5)
    offset = comp.get_layer_offset("bg", Vec2(100, 50))
    assert offset.x == pytest.approx(50.0)
    assert offset.y == pytest.approx(25.0)


def test_offset_parallax_over_1():
    """parallax=1.5 → faster than camera → offset = camera * -0.5."""
    comp = LayerCompositor()
    comp.add_layer("fg", z_order=2, parallax=1.5)
    offset = comp.get_layer_offset("fg", Vec2(100, 50))
    assert offset.x == pytest.approx(-50.0)
    assert offset.y == pytest.approx(-25.0)


def test_offset_unknown_layer_raises():
    comp = LayerCompositor()
    with pytest.raises(KeyError):
        comp.get_layer_offset("nonexistent", Vec2(0, 0))


def test_offset_zero_camera_is_zero():
    comp = LayerCompositor()
    comp.add_layer("any", z_order=0, parallax=0.5)
    offset = comp.get_layer_offset("any", Vec2(0, 0))
    assert offset == Vec2(0.0, 0.0)


# ---------------------------------------------------------------------------
# set_parallax / set_visible / set_opacity
# ---------------------------------------------------------------------------

def test_set_parallax():
    comp = LayerCompositor()
    comp.add_layer("bg", z_order=0, parallax=0.5)
    comp.set_parallax("bg", 0.25)
    assert comp.get_layer("bg").parallax == pytest.approx(0.25)


def test_set_parallax_unknown_raises():
    comp = LayerCompositor()
    with pytest.raises(KeyError):
        comp.set_parallax("ghost", 0.5)


def test_set_visible_false():
    comp = LayerCompositor()
    comp.add_layer("overlay", z_order=5, parallax=1.0)
    comp.set_visible("overlay", False)
    assert not comp.get_layer("overlay").visible


def test_set_visible_toggle_back():
    comp = LayerCompositor()
    comp.add_layer("overlay", z_order=5, parallax=1.0)
    comp.set_visible("overlay", False)
    comp.set_visible("overlay", True)
    assert comp.get_layer("overlay").visible


def test_set_opacity():
    comp = LayerCompositor()
    comp.add_layer("fx", z_order=3, parallax=1.0)
    comp.set_opacity("fx", 0.5)
    assert comp.get_layer("fx").opacity == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# tick
# ---------------------------------------------------------------------------

def test_tick_does_not_raise():
    comp = LayerCompositor()
    comp.add_layer("gameplay", z_order=1, parallax=1.0)
    camera = StubCamera(50.0, 100.0)
    comp.tick(camera)  # should not raise


def test_tick_does_not_alter_layer_properties():
    comp = LayerCompositor()
    comp.add_layer("sky", z_order=0, parallax=0.0)
    camera = StubCamera(100.0, 50.0)
    comp.tick(camera)
    layer = comp.get_layer("sky")
    assert layer.parallax == pytest.approx(0.0)
    assert layer.visible is True


def test_offset_after_tick_consistent():
    comp = LayerCompositor()
    comp.add_layer("bg", z_order=0, parallax=0.5)
    camera = StubCamera(200.0, 100.0)
    comp.tick(camera)
    offset = comp.get_layer_offset("bg", Vec2(200.0, 100.0))
    assert offset.x == pytest.approx(100.0)
    assert offset.y == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Multiple layers integration
# ---------------------------------------------------------------------------

def test_multiple_layers_correct_offsets():
    comp = LayerCompositor()
    comp.add_layer("sky", z_order=0, parallax=0.0)
    comp.add_layer("bg", z_order=1, parallax=0.3)
    comp.add_layer("gameplay", z_order=2, parallax=1.0)
    comp.add_layer("fg", z_order=3, parallax=1.5)

    cam = Vec2(100, 60)
    sky_off = comp.get_layer_offset("sky", cam)
    bg_off = comp.get_layer_offset("bg", cam)
    game_off = comp.get_layer_offset("gameplay", cam)
    fg_off = comp.get_layer_offset("fg", cam)

    assert sky_off.x == pytest.approx(100.0)   # parallax=0 → full offset
    assert bg_off.x == pytest.approx(70.0)     # 100*(1-0.3)
    assert game_off.x == pytest.approx(0.0)    # parallax=1 → zero offset
    assert fg_off.x == pytest.approx(-50.0)    # 100*(1-1.5)


def test_remove_layer_excluded_from_sorted():
    comp = LayerCompositor()
    comp.add_layer("a", z_order=0, parallax=1.0)
    comp.add_layer("b", z_order=1, parallax=1.0)
    comp.remove_layer("a")
    layers = comp.get_sorted_layers()
    assert all(l.name != "a" for l in layers)
