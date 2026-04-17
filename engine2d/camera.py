from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

from .math import Rect, Vec2


@dataclass
class ShakeState:
    """Transient shake state - decays each tick."""
    magnitude: float
    duration: float
    decay: float
    elapsed: float = 0.0


@dataclass
class Camera2D:
    """
    2D viewport camera.

    Defines the visible region of the world and provides world<->screen
    coordinate transforms. Does not render - supplies transform data to
    the renderer each frame.
    """
    position: Vec2
    zoom: float = 1.0
    rotation: float = 0.0  # radians
    viewport_size: Vec2 = field(default_factory=lambda: Vec2(0.0, 0.0))
    bounds: Optional[Rect] = None
    deadzone: Optional[Rect] = None

    _target: Optional[Vec2] = field(default=None, init=False, repr=False)
    _lerp_speed: float = field(default=0.0, init=False, repr=False)
    _shake: Optional[ShakeState] = field(default=None, init=False, repr=False)
    _zoom_target: Optional[float] = field(default=None, init=False, repr=False)
    _zoom_duration: float = field(default=0.0, init=False, repr=False)
    _zoom_elapsed: float = field(default=0.0, init=False, repr=False)

    def world_to_screen(self, point: Vec2) -> Vec2:
        """
        Transform a world-space point to screen-space pixels.

        Applies translation relative to camera position, zoom, and rotation.
        Screen origin (0,0) is top-left; center is viewport_size / 2.
        """
        # Translate relative to camera position
        dx = point.x - self.position.x
        dy = point.y - self.position.y

        # Apply rotation (rotate the relative offset by -camera_rotation
        # so that the world rotates opposite to camera rotation)
        cos_r = math.cos(-self.rotation)
        sin_r = math.sin(-self.rotation)
        rx = dx * cos_r - dy * sin_r
        ry = dx * sin_r + dy * cos_r

        # Apply zoom
        sx = rx * self.zoom + self.viewport_size.x * 0.5
        sy = ry * self.zoom + self.viewport_size.y * 0.5

        return Vec2(sx, sy)

    def screen_to_world(self, pixel: Vec2) -> Vec2:
        """
        Transform a screen-space pixel coordinate to world space.

        Exact inverse of world_to_screen for the same camera state.
        """
        # Reverse viewport center offset and zoom
        rx = (pixel.x - self.viewport_size.x * 0.5) / self.zoom
        ry = (pixel.y - self.viewport_size.y * 0.5) / self.zoom

        # Reverse rotation (rotate by +camera_rotation)
        cos_r = math.cos(self.rotation)
        sin_r = math.sin(self.rotation)
        dx = rx * cos_r - ry * sin_r
        dy = rx * sin_r + ry * cos_r

        # Reverse translation
        return Vec2(self.position.x + dx, self.position.y + dy)

    def get_viewport(self) -> Rect:
        """
        Return the visible world-space rectangle at current zoom and position.

        Width = viewport_size.x / zoom, Height = viewport_size.y / zoom.
        Does not account for rotation - returns axis-aligned bounding rect.
        """
        w = self.viewport_size.x / self.zoom
        h = self.viewport_size.y / self.zoom
        return Rect(
            self.position.x - w * 0.5,
            self.position.y - h * 0.5,
            w,
            h,
        )

    def follow(self, target: Vec2, lerp_speed: float) -> None:
        """
        Set the follow target and lerp speed.

        Movement is applied on the next tick(dt) call.
        lerp_speed of 1.0 snaps immediately (when dt >= 1.0 normalized).
        """
        self._target = target
        self._lerp_speed = lerp_speed

    def shake(self, magnitude: float, duration: float, decay: float) -> None:
        """
        Trigger a camera shake.

        magnitude: peak displacement in world units
        duration: seconds (informational - decay drives actual fade)
        decay: fraction of magnitude lost per second (1.0 = full decay in 1s)
        """
        self._shake = ShakeState(magnitude=magnitude, duration=duration, decay=decay)

    def tick(self, dt: float) -> None:
        """
        Advance camera state by dt seconds.

        Applies follow lerp, bounds clamping, shake decay, and zoom interpolation.
        """
        # Follow lerp
        if self._target is not None:
            # Check deadzone: if target is inside the deadzone centered on camera, don't move
            should_follow = True
            if self.deadzone is not None:
                # Deadzone rect is in world space centered on camera position
                dz_world = Rect(
                    self.position.x + self.deadzone.x,
                    self.position.y + self.deadzone.y,
                    self.deadzone.w,
                    self.deadzone.h,
                )
                if dz_world.contains(self._target):
                    should_follow = False

            if should_follow:
                factor = min(1.0, self._lerp_speed * dt)
                new_x = self.position.x + (self._target.x - self.position.x) * factor
                new_y = self.position.y + (self._target.y - self.position.y) * factor
                self.position = Vec2(new_x, new_y)

        # Bounds clamping
        if self.bounds is not None:
            half_w = (self.viewport_size.x / self.zoom) * 0.5
            half_h = (self.viewport_size.y / self.zoom) * 0.5
            min_x = self.bounds.x + half_w
            max_x = self.bounds.right - half_w
            min_y = self.bounds.y + half_h
            max_y = self.bounds.bottom - half_h
            clamped_x = max(min_x, min(max_x, self.position.x))
            clamped_y = max(min_y, min(max_y, self.position.y))
            self.position = Vec2(clamped_x, clamped_y)

        # Zoom interpolation
        if self._zoom_target is not None:
            self._zoom_elapsed += dt
            if self._zoom_elapsed >= self._zoom_duration:
                self.zoom = self._zoom_target
                self._zoom_target = None
                self._zoom_elapsed = 0.0
                self._zoom_duration = 0.0
            else:
                t = self._zoom_elapsed / self._zoom_duration
                # Store start zoom for interpolation — we use linear lerp from
                # the current zoom toward target. Since we don't store start zoom
                # separately, and tick is called incrementally, we accumulate the
                # t fraction per tick correctly:
                # Each tick: zoom += (target - zoom) * (dt / remaining_duration)
                # For a simple linear approach: approximate with incremental lerp
                self.zoom += (self._zoom_target - self.zoom) * (dt / (self._zoom_duration - self._zoom_elapsed + dt))

        # Shake decay
        if self._shake is not None:
            self._shake.elapsed += dt
            self._shake.magnitude *= max(0.0, 1.0 - self._shake.decay * dt)
            if self._shake.magnitude < 1e-4:
                self._shake = None

    def _get_shake_offset(self) -> Vec2:
        """Return the current shake offset (random direction at current magnitude)."""
        if self._shake is None or self._shake.magnitude < 1e-4:
            return Vec2(0.0, 0.0)
        angle = random.uniform(0.0, math.pi * 2.0)
        return Vec2(
            math.cos(angle) * self._shake.magnitude,
            math.sin(angle) * self._shake.magnitude,
        )

    def set_bounds(self, bounds: Rect) -> None:
        """Set world-space bounds. Camera will not show beyond these edges."""
        self.bounds = bounds

    def set_deadzone(self, deadzone: Rect) -> None:
        """
        Set deadzone in world space relative to camera center.

        Camera does not move until the follow target exits this rectangle.
        """
        self.deadzone = deadzone

    def zoom_to(self, level: float, duration: float) -> None:
        """
        Interpolate zoom to level over duration seconds.

        duration=0 snaps immediately.
        """
        if duration <= 0.0:
            self.zoom = level
        else:
            self._zoom_target = level
            self._zoom_duration = duration
            self._zoom_elapsed = 0.0

    def is_visible(self, point: Vec2) -> bool:
        """Return True if point lies within the current viewport rect (world space)."""
        return self.get_viewport().contains(point)

    def is_rect_visible(self, rect: Rect) -> bool:
        """Return True if rect overlaps the current viewport rect (AABB test, world space)."""
        return self.get_viewport().overlaps(rect)
