from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Vec2:
    """Immutable 2D floating-point vector."""

    x: float
    y: float

    # ------------------------------------------------------------------ #
    # Arithmetic operators
    # ------------------------------------------------------------------ #

    def __add__(self, other: Vec2) -> Vec2:
        """Return element-wise sum."""
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2) -> Vec2:
        """Return element-wise difference."""
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vec2:
        """Scale vector by a scalar."""
        return Vec2(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: float) -> Vec2:
        """Support scalar * vec2."""
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> Vec2:
        """Divide vector by a scalar."""
        return Vec2(self.x / scalar, self.y / scalar)

    def __neg__(self) -> Vec2:
        """Negate both components."""
        return Vec2(-self.x, -self.y)

    # ------------------------------------------------------------------ #
    # Vector operations
    # ------------------------------------------------------------------ #

    def length(self) -> float:
        """Return Euclidean magnitude."""
        return math.sqrt(self.x * self.x + self.y * self.y)

    def length_squared(self) -> float:
        """Return squared magnitude (avoids sqrt, useful for comparisons)."""
        return self.x * self.x + self.y * self.y

    def normalize(self) -> Vec2:
        """Return unit vector.  Raises ZeroDivisionError for zero-length vector."""
        mag = self.length()
        if mag == 0.0:
            raise ZeroDivisionError("Cannot normalize zero-length vector")
        return Vec2(self.x / mag, self.y / mag)

    def dot(self, other: Vec2) -> float:
        """Return scalar dot product."""
        return self.x * other.x + self.y * other.y

    def cross(self, other: Vec2) -> float:
        """Return Z-component of the 3D cross product (scalar)."""
        return self.x * other.y - self.y * other.x

    def angle(self) -> float:
        """Return angle of this vector in radians relative to the +X axis."""
        return math.atan2(self.y, self.x)

    def rotate(self, radians: float) -> Vec2:
        """Return vector rotated by the given angle in radians."""
        cos_a = math.cos(radians)
        sin_a = math.sin(radians)
        return Vec2(self.x * cos_a - self.y * sin_a, self.x * sin_a + self.y * cos_a)

    def lerp(self, other: Vec2, t: float) -> Vec2:
        """Linearly interpolate toward other.  t clamped to [0, 1]."""
        t = max(0.0, min(1.0, t))
        return Vec2(self.x + (other.x - self.x) * t, self.y + (other.y - self.y) * t)

    def to_vec2i(self) -> Vec2i:
        """Convert to Vec2i by truncating components toward zero."""
        return Vec2i(int(self.x), int(self.y))

    # ------------------------------------------------------------------ #
    # Static / class methods
    # ------------------------------------------------------------------ #

    @staticmethod
    def distance(a: Vec2, b: Vec2) -> float:
        """Return Euclidean distance between two points."""
        return (b - a).length()

    @staticmethod
    def angle_between(a: Vec2, b: Vec2) -> float:
        """Return angle in radians between two vectors."""
        return math.atan2(a.cross(b), a.dot(b))

    @staticmethod
    def zero() -> Vec2:
        """Return the zero vector."""
        return Vec2(0.0, 0.0)

    @staticmethod
    def one() -> Vec2:
        """Return (1, 1)."""
        return Vec2(1.0, 1.0)


@dataclass(frozen=True)
class Vec2i:
    """Immutable 2D integer vector, used for tile/grid coordinates."""

    x: int
    y: int

    # ------------------------------------------------------------------ #
    # Arithmetic operators
    # ------------------------------------------------------------------ #

    def __add__(self, other: Vec2i) -> Vec2i:
        return Vec2i(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2i) -> Vec2i:
        return Vec2i(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: int) -> Vec2i:
        return Vec2i(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: int) -> Vec2i:
        return self.__mul__(scalar)

    def __neg__(self) -> Vec2i:
        return Vec2i(-self.x, -self.y)

    # ------------------------------------------------------------------ #
    # Conversion
    # ------------------------------------------------------------------ #

    def to_vec2(self) -> Vec2:
        """Convert to Vec2 with exact float representation."""
        return Vec2(float(self.x), float(self.y))

    @staticmethod
    def from_vec2(v: Vec2) -> Vec2i:
        """Create Vec2i from Vec2 by truncating components toward zero."""
        return Vec2i(int(v.x), int(v.y))

    @staticmethod
    def zero() -> Vec2i:
        return Vec2i(0, 0)


@dataclass(frozen=True)
class Rect:
    """Immutable axis-aligned bounding box defined by top-left origin and size."""

    x: float
    y: float
    w: float
    h: float

    # ------------------------------------------------------------------ #
    # Computed properties
    # ------------------------------------------------------------------ #

    @property
    def left(self) -> float:
        return self.x

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def top(self) -> float:
        return self.y

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def center(self) -> Vec2:
        return Vec2(self.x + self.w * 0.5, self.y + self.h * 0.5)

    @property
    def size(self) -> Vec2:
        return Vec2(self.w, self.h)

    @property
    def position(self) -> Vec2:
        return Vec2(self.x, self.y)

    # ------------------------------------------------------------------ #
    # Spatial queries
    # ------------------------------------------------------------------ #

    def contains(self, point: Vec2) -> bool:
        """Return True if point lies inside the rect (half-open interval)."""
        return self.x <= point.x < self.right and self.y <= point.y < self.bottom

    def overlaps(self, other: Rect) -> bool:
        """Return True if rects share interior area (edges do not count)."""
        return (
            self.x < other.right
            and self.right > other.x
            and self.y < other.bottom
            and self.bottom > other.y
        )

    def intersection(self, other: Rect) -> Rect:
        """Return overlapping area.  Returns zero-size Rect when no overlap."""
        ix = max(self.x, other.x)
        iy = max(self.y, other.y)
        iw = max(0.0, min(self.right, other.right) - ix)
        ih = max(0.0, min(self.bottom, other.bottom) - iy)
        return Rect(ix, iy, iw, ih)

    def union(self, other: Rect) -> Rect:
        """Return smallest Rect enclosing both rects."""
        ux = min(self.x, other.x)
        uy = min(self.y, other.y)
        uw = max(self.right, other.right) - ux
        uh = max(self.bottom, other.bottom) - uy
        return Rect(ux, uy, uw, uh)

    def expand(self, amount: float) -> Rect:
        """Return Rect grown (positive) or shrunk (negative) on all sides."""
        return Rect(self.x - amount, self.y - amount, self.w + amount * 2, self.h + amount * 2)

    def translate(self, delta: Vec2) -> Rect:
        """Return Rect shifted by delta."""
        return Rect(self.x + delta.x, self.y + delta.y, self.w, self.h)

    def is_empty(self) -> bool:
        """Return True when width or height is zero or negative."""
        return self.w <= 0.0 or self.h <= 0.0

    @staticmethod
    def from_center(center: Vec2, size: Vec2) -> Rect:
        """Construct Rect from center point and size."""
        return Rect(center.x - size.x * 0.5, center.y - size.y * 0.5, size.x, size.y)

    @staticmethod
    def from_points(a: Vec2, b: Vec2) -> Rect:
        """Construct smallest Rect enclosing two corner points."""
        x = min(a.x, b.x)
        y = min(a.y, b.y)
        return Rect(x, y, abs(b.x - a.x), abs(b.y - a.y))
