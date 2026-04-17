from __future__ import annotations

import math
from dataclasses import dataclass, field

from .color import Color
from .math import Rect, Vec2


@dataclass
class TextureRegion:
    """Rectangular sub-region of an atlas texture.

    Attributes:
        texture_id: Registered key of the source texture.
        x: Left edge of the region in texture pixels.
        y: Top edge of the region in texture pixels.
        w: Width of the region in texture pixels.
        h: Height of the region in texture pixels.
    """

    texture_id: str
    x: int
    y: int
    w: int
    h: int

    @property
    def size(self) -> Vec2:
        """Return region size as Vec2."""
        return Vec2(float(self.w), float(self.h))


@dataclass
class Sprite:
    """2D image rendered at a world position.

    The sprite does NOT own its texture.  It references a shared texture by
    TextureRegion.  Mutate properties directly; they are read by the renderer
    each frame.

    Attributes:
        texture_region: Source atlas region to display.
        position:       World-space position of the origin anchor point.
        origin:         Normalized anchor point within the sprite (0,0 = top-left,
                        1,1 = bottom-right).  Default (0.5, 0.5) = center.
        scale:          Non-uniform scale applied around the origin.
        rotation:       Rotation in radians (counter-clockwise for Y-up systems).
        tint:           Color multiplied against texture pixels.  WHITE = no change.
        flip_x:         Mirror UV coordinates horizontally.
        flip_y:         Mirror UV coordinates vertically.
        visible:        When False the renderer skips this sprite.
        z_order:        Draw-layer sort key; lower values drawn first (further back).
    """

    texture_region: TextureRegion
    position: Vec2 = field(default_factory=Vec2.zero)
    origin: Vec2 = field(default_factory=lambda: Vec2(0.5, 0.5))
    scale: Vec2 = field(default_factory=Vec2.one)
    rotation: float = 0.0
    tint: Color = field(default_factory=lambda: Color.WHITE)
    flip_x: bool = False
    flip_y: bool = False
    visible: bool = True
    z_order: int = 0

    # ------------------------------------------------------------------ #
    # Transform helpers
    # ------------------------------------------------------------------ #

    def set_origin(self, anchor: Vec2) -> None:
        """Set the rotation and position pivot as a normalized anchor point.

        Args:
            anchor: Vec2 in [0,0]-[1,1] space.  (0.5, 0.5) = center.
        """
        self.origin = anchor

    def get_origin_offset(self) -> Vec2:
        """Return the pixel offset from top-left to the anchor point."""
        return Vec2(
            self.texture_region.w * self.origin.x * self.scale.x,
            self.texture_region.h * self.origin.y * self.scale.y,
        )

    # ------------------------------------------------------------------ #
    # Bounds
    # ------------------------------------------------------------------ #

    def get_bounds(self) -> Rect:
        """Return world-space AABB after applying position, origin, scale, and rotation.

        Computes all four corners of the transformed quad and wraps them in the
        smallest enclosing Rect.  Rotation expands the AABB beyond the unrotated size.

        Returns:
            Axis-aligned bounding box in world space.
        """
        hw = self.texture_region.w * self.scale.x * 0.5
        hh = self.texture_region.h * self.scale.y * 0.5

        # Corners relative to the anchor in local space
        ox = self.texture_region.w * self.scale.x * (self.origin.x - 0.5)
        oy = self.texture_region.h * self.scale.y * (self.origin.y - 0.5)

        local_corners = [
            Vec2(-hw - ox, -hh - oy),
            Vec2( hw - ox, -hh - oy),
            Vec2( hw - ox,  hh - oy),
            Vec2(-hw - ox,  hh - oy),
        ]

        cos_r = math.cos(self.rotation)
        sin_r = math.sin(self.rotation)

        world_corners = [
            Vec2(
                self.position.x + c.x * cos_r - c.y * sin_r,
                self.position.y + c.x * sin_r + c.y * cos_r,
            )
            for c in local_corners
        ]

        min_x = min(c.x for c in world_corners)
        max_x = max(c.x for c in world_corners)
        min_y = min(c.y for c in world_corners)
        max_y = max(c.y for c in world_corners)

        return Rect(min_x, min_y, max_x - min_x, max_y - min_y)

    # ------------------------------------------------------------------ #
    # Batch hint
    # ------------------------------------------------------------------ #

    @property
    def batch_key(self) -> tuple[int, str]:
        """Return (z_order, texture_id) key used by the renderer to sort and batch.

        Sprites with the same batch_key can be drawn in a single draw call.
        """
        return (self.z_order, self.texture_region.texture_id)
