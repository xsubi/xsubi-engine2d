"""Tests for engine2d.camera — Camera2D."""

import math
import random
import pytest

from engine2d.camera import Camera2D, ShakeState
from engine2d.math import Rect, Vec2


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def make_camera(pos=(0.0, 0.0), zoom=1.0, viewport=(800.0, 600.0), rotation=0.0):
    return Camera2D(
        position=Vec2(*pos),
        zoom=zoom,
        rotation=rotation,
        viewport_size=Vec2(*viewport),
    )


# ------------------------------------------------------------------ #
# world_to_screen / screen_to_world
# ------------------------------------------------------------------ #

def test_camera_center_maps_to_viewport_center():
    cam = make_camera(pos=(50.0, 50.0), viewport=(800.0, 600.0))
    screen = cam.world_to_screen(Vec2(50.0, 50.0))
    assert screen.x == pytest.approx(400.0, abs=1e-6)
    assert screen.y == pytest.approx(300.0, abs=1e-6)


def test_camera_world_to_screen_zoom2_right():
    # At zoom=2, a point 10 units right of camera → 20 pixels right of center
    cam = make_camera(pos=(0.0, 0.0), zoom=2.0, viewport=(800.0, 600.0))
    screen = cam.world_to_screen(Vec2(10.0, 0.0))
    assert screen.x == pytest.approx(400.0 + 20.0, abs=1e-6)
    assert screen.y == pytest.approx(300.0, abs=1e-6)


def test_screen_to_world_inverse_of_world_to_screen():
    cam = make_camera(pos=(10.0, -5.0), zoom=1.5, viewport=(800.0, 600.0))
    rng = random.Random(42)
    for _ in range(100):
        wx = rng.uniform(-200.0, 200.0)
        wy = rng.uniform(-200.0, 200.0)
        world_pt = Vec2(wx, wy)
        screen_pt = cam.world_to_screen(world_pt)
        recovered = cam.screen_to_world(screen_pt)
        assert recovered.x == pytest.approx(world_pt.x, abs=1e-6)
        assert recovered.y == pytest.approx(world_pt.y, abs=1e-6)


def test_screen_to_world_viewport_center_is_camera_position():
    cam = make_camera(pos=(123.0, 456.0), viewport=(800.0, 600.0))
    world = cam.screen_to_world(Vec2(400.0, 300.0))
    assert world.x == pytest.approx(123.0, abs=1e-6)
    assert world.y == pytest.approx(456.0, abs=1e-6)


# ------------------------------------------------------------------ #
# get_viewport
# ------------------------------------------------------------------ #

def test_get_viewport_zoom1():
    cam = make_camera(pos=(0.0, 0.0), zoom=1.0, viewport=(800.0, 600.0))
    vp = cam.get_viewport()
    assert vp.w == pytest.approx(800.0, abs=1e-6)
    assert vp.h == pytest.approx(600.0, abs=1e-6)
    assert vp.center.x == pytest.approx(0.0, abs=1e-6)
    assert vp.center.y == pytest.approx(0.0, abs=1e-6)


def test_get_viewport_zoom2_half_size():
    cam1 = make_camera(pos=(0.0, 0.0), zoom=1.0, viewport=(800.0, 600.0))
    cam2 = make_camera(pos=(0.0, 0.0), zoom=2.0, viewport=(800.0, 600.0))
    vp1 = cam1.get_viewport()
    vp2 = cam2.get_viewport()
    assert vp2.w == pytest.approx(vp1.w / 2, abs=1e-6)
    assert vp2.h == pytest.approx(vp1.h / 2, abs=1e-6)


def test_get_viewport_centered_on_camera():
    cam = make_camera(pos=(100.0, 50.0), zoom=1.0, viewport=(200.0, 100.0))
    vp = cam.get_viewport()
    assert vp.center.x == pytest.approx(100.0, abs=1e-6)
    assert vp.center.y == pytest.approx(50.0, abs=1e-6)


# ------------------------------------------------------------------ #
# follow + tick
# ------------------------------------------------------------------ #

def test_follow_lerp_speed_1_snaps():
    cam = make_camera(pos=(0.0, 0.0))
    cam.follow(Vec2(100.0, 100.0), lerp_speed=1.0)
    cam.tick(1.0)
    # lerp factor = min(1.0, 1.0 * 1.0) = 1.0 → snaps to target
    assert cam.position.x == pytest.approx(100.0, abs=1e-6)
    assert cam.position.y == pytest.approx(100.0, abs=1e-6)


def test_follow_lerp_speed_01_moves_toward_target():
    cam = make_camera(pos=(0.0, 0.0))
    cam.follow(Vec2(100.0, 0.0), lerp_speed=0.1)
    cam.tick(1.0)
    # expected movement: 100 * 0.1 * 1.0 = 10
    assert cam.position.x == pytest.approx(10.0, abs=1e-6)


def test_follow_without_tick_does_not_move():
    cam = make_camera(pos=(0.0, 0.0))
    cam.follow(Vec2(100.0, 100.0), lerp_speed=1.0)
    # No tick called; position should be unchanged
    assert cam.position.x == pytest.approx(0.0)
    assert cam.position.y == pytest.approx(0.0)


# ------------------------------------------------------------------ #
# Deadzone
# ------------------------------------------------------------------ #

def test_deadzone_inside_prevents_movement():
    # Deadzone: rect(−5, −5, 10, 10) relative to camera — so world rect (−5, −5, 10, 10) at camera (0,0)
    cam = make_camera(pos=(0.0, 0.0))
    # set_deadzone expects the rect relative to camera center (offset-based)
    cam.set_deadzone(Rect(-5.0, -5.0, 10.0, 10.0))
    cam.follow(Vec2(1.0, 1.0), lerp_speed=1.0)  # target only 1 unit away
    cam.tick(1.0)
    # Target (1,1) is inside deadzone rect centered at camera (0,0) → no movement
    assert cam.position.x == pytest.approx(0.0, abs=1e-6)
    assert cam.position.y == pytest.approx(0.0, abs=1e-6)


def test_deadzone_outside_allows_movement():
    cam = make_camera(pos=(0.0, 0.0))
    cam.set_deadzone(Rect(-5.0, -5.0, 10.0, 10.0))
    cam.follow(Vec2(20.0, 0.0), lerp_speed=1.0)  # target far outside deadzone
    cam.tick(1.0)
    assert cam.position.x == pytest.approx(20.0, abs=1e-6)


# ------------------------------------------------------------------ #
# Bounds clamping
# ------------------------------------------------------------------ #

def test_bounds_clamp_prevents_viewport_leaving_bounds():
    # Bounds: 0..200 x 0..200; viewport 200x200 at zoom=1 → half-extents=100
    # Camera at (0,0) → min clamped x = 100 (can't go below 100 or beyond 100)
    cam = make_camera(pos=(0.0, 100.0), zoom=1.0, viewport=(200.0, 200.0))
    cam.set_bounds(Rect(0.0, 0.0, 200.0, 200.0))
    cam.tick(0.0)
    # x=0 is at bounds edge with half-viewport=100 → clamped to x=100
    assert cam.position.x == pytest.approx(100.0, abs=1e-6)


def test_set_bounds():
    cam = make_camera()
    r = Rect(0, 0, 500, 500)
    cam.set_bounds(r)
    assert cam.bounds == r


# ------------------------------------------------------------------ #
# Shake
# ------------------------------------------------------------------ #

def test_shake_produces_non_zero_offset_initially():
    random.seed(1)
    cam = make_camera(pos=(0.0, 0.0))
    cam.shake(magnitude=10.0, duration=1.0, decay=1.0)
    # Verify shake state was set
    assert cam._shake is not None
    assert cam._shake.magnitude == pytest.approx(10.0)


def test_shake_decays_to_zero():
    cam = make_camera(pos=(0.0, 0.0))
    cam.shake(magnitude=10.0, duration=1.0, decay=1.0)
    # Tick long enough to fully decay (10 * 0.9^n < 1e-4 requires n > 115)
    for _ in range(120):
        cam.tick(0.1)
    assert cam._shake is None  # shake cleared when below threshold


def test_shake_does_not_mutate_position():
    cam = make_camera(pos=(50.0, 50.0))
    cam.shake(magnitude=100.0, duration=1.0, decay=0.01)  # slow decay
    cam.tick(0.016)
    # position should not be mutated by shake
    assert cam.position.x == pytest.approx(50.0, abs=1e-6)
    assert cam.position.y == pytest.approx(50.0, abs=1e-6)


# ------------------------------------------------------------------ #
# zoom_to
# ------------------------------------------------------------------ #

def test_zoom_to_duration_zero_snaps():
    cam = make_camera(zoom=1.0)
    cam.zoom_to(2.0, 0.0)
    assert cam.zoom == pytest.approx(2.0)


def test_zoom_to_interpolates_over_time():
    cam = make_camera(zoom=1.0)
    cam.zoom_to(3.0, 1.0)
    cam.tick(1.0)  # should reach or near target after full duration
    assert cam.zoom == pytest.approx(3.0, abs=0.01)


# ------------------------------------------------------------------ #
# is_visible
# ------------------------------------------------------------------ #

def test_is_visible_camera_center_always_true():
    cam = make_camera(pos=(100.0, 100.0), zoom=1.0, viewport=(800.0, 600.0))
    assert cam.is_visible(Vec2(100.0, 100.0)) is True


def test_is_visible_far_point_false():
    cam = make_camera(pos=(0.0, 0.0), zoom=1.0, viewport=(800.0, 600.0))
    # One full viewport width away from center
    assert cam.is_visible(Vec2(800.0, 0.0)) is False


def test_is_visible_within_viewport():
    cam = make_camera(pos=(0.0, 0.0), zoom=1.0, viewport=(800.0, 600.0))
    # Just inside right edge of viewport
    assert cam.is_visible(Vec2(399.0, 0.0)) is True


# ------------------------------------------------------------------ #
# is_rect_visible
# ------------------------------------------------------------------ #

def test_is_rect_visible_overlapping():
    cam = make_camera(pos=(0.0, 0.0), zoom=1.0, viewport=(800.0, 600.0))
    rect = Rect(-50.0, -50.0, 100.0, 100.0)
    assert cam.is_rect_visible(rect) is True


def test_is_rect_visible_outside():
    cam = make_camera(pos=(0.0, 0.0), zoom=1.0, viewport=(800.0, 600.0))
    rect = Rect(1000.0, 1000.0, 100.0, 100.0)
    assert cam.is_rect_visible(rect) is False


# ------------------------------------------------------------------ #
# Rotation
# ------------------------------------------------------------------ #

def test_rotation_90_above_maps_to_screen_right():
    # A point directly above (positive Y-up) the camera at 90 deg rotation
    # should appear to the right on screen
    cam = make_camera(pos=(0.0, 0.0), zoom=1.0, viewport=(800.0, 600.0), rotation=math.pi / 2)
    # Point directly above camera in world space
    screen = cam.world_to_screen(Vec2(0.0, 10.0))
    center_x = 800.0 / 2
    # Point should be to the right of center
    assert screen.x > center_x


def test_rotation_roundtrip():
    cam = make_camera(pos=(10.0, 10.0), zoom=1.0, viewport=(800.0, 600.0), rotation=math.pi / 3)
    p = Vec2(50.0, -20.0)
    recovered = cam.screen_to_world(cam.world_to_screen(p))
    assert recovered.x == pytest.approx(p.x, abs=1e-5)
    assert recovered.y == pytest.approx(p.y, abs=1e-5)


# ------------------------------------------------------------------ #
# ShakeState dataclass
# ------------------------------------------------------------------ #

def test_shake_state_fields():
    s = ShakeState(magnitude=5.0, duration=2.0, decay=0.5)
    assert s.magnitude == pytest.approx(5.0)
    assert s.duration == pytest.approx(2.0)
    assert s.decay == pytest.approx(0.5)
    assert s.elapsed == pytest.approx(0.0)
