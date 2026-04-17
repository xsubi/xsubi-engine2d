from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

from .math import Rect, Vec2


class ShapeType(Enum):
    AABB = auto()
    CIRCLE = auto()
    POINT = auto()


@dataclass
class CollisionShape:
    """Base descriptor for a collidable shape. Use AABB, Circle, or Point subclasses."""
    shape_type: ShapeType


@dataclass
class AABBShape(CollisionShape):
    """Axis-aligned bounding box defined by half-extents."""
    half_width: float
    half_height: float

    def __post_init__(self) -> None:
        self.shape_type = ShapeType.AABB


@dataclass
class CircleShape(CollisionShape):
    """Circle defined by radius."""
    radius: float

    def __post_init__(self) -> None:
        self.shape_type = ShapeType.CIRCLE


@dataclass
class PointShape(CollisionShape):
    """Zero-extent point."""

    def __post_init__(self) -> None:
        self.shape_type = ShapeType.POINT


@dataclass
class Collider:
    """A registered collidable entity wrapping a shape and spatial/filtering metadata.

    Args:
        shape: The collision geometry.
        position: World-space center position.
        layer: Bitfield identifying which layers this collider belongs to.
        mask: Bitfield of layers this collider can collide with.
        entity_id: Owner entity identifier (opaque to the collision system).
        collider_id: Unique ID assigned by CollisionWorld on registration.
    """
    shape: CollisionShape
    position: Vec2
    layer: int = 0xFFFF
    mask: int = 0xFFFF
    entity_id: int = 0
    collider_id: int = field(default=-1, init=False)


@dataclass
class ContactManifold:
    """Result of a narrowphase intersection test between two colliders.

    Args:
        collider_a: First collider in the pair.
        collider_b: Second collider in the pair.
        point: World-space contact point (approximate centroid of intersection).
        normal: Unit vector pointing from collider_b toward collider_a.
        depth: Minimum translation distance to separate the pair (>= 0).
    """
    collider_a: Collider
    collider_b: Collider
    point: Vec2
    normal: Vec2
    depth: float


def _safe_normalize(v: Vec2) -> Vec2:
    """Normalize v, returning (1, 0) if zero-length."""
    mag = v.length()
    if mag < 1e-10:
        return Vec2(1.0, 0.0)
    return Vec2(v.x / mag, v.y / mag)


def _test_aabb_aabb(a: Collider, b: Collider) -> Optional[ContactManifold]:
    """AABB vs AABB narrowphase using extent overlap."""
    sa = a.shape
    sb = b.shape
    assert isinstance(sa, AABBShape) and isinstance(sb, AABBShape)

    dx = a.position.x - b.position.x
    dy = a.position.y - b.position.y

    overlap_x = (sa.half_width + sb.half_width) - abs(dx)
    overlap_y = (sa.half_height + sb.half_height) - abs(dy)

    if overlap_x <= 0.0 or overlap_y <= 0.0:
        return None

    # Contact normal points from b toward a along axis of minimum penetration
    if overlap_x < overlap_y:
        depth = overlap_x
        nx = 1.0 if dx >= 0.0 else -1.0
        normal = Vec2(nx, 0.0)
    else:
        depth = overlap_y
        ny = 1.0 if dy >= 0.0 else -1.0
        normal = Vec2(0.0, ny)

    # Contact point: midpoint between centers offset by half the penetration
    point = Vec2(
        (a.position.x + b.position.x) * 0.5,
        (a.position.y + b.position.y) * 0.5,
    )

    return ContactManifold(
        collider_a=a,
        collider_b=b,
        point=point,
        normal=normal,
        depth=depth,
    )


def _test_aabb_circle(a: Collider, b: Collider) -> Optional[ContactManifold]:
    """AABB (a) vs Circle (b) narrowphase using closest-point test.
    Normal points from b toward a.
    """
    sa = a.shape
    sb = b.shape
    assert isinstance(sa, AABBShape) and isinstance(sb, CircleShape)

    # Closest point on AABB to circle center
    cx = b.position.x
    cy = b.position.y

    clamped_x = max(a.position.x - sa.half_width, min(cx, a.position.x + sa.half_width))
    clamped_y = max(a.position.y - sa.half_height, min(cy, a.position.y + sa.half_height))

    diff = Vec2(cx - clamped_x, cy - clamped_y)
    dist_sq = diff.x * diff.x + diff.y * diff.y

    if dist_sq >= sb.radius * sb.radius:
        return None

    dist = math.sqrt(dist_sq)
    depth = sb.radius - dist

    # Normal from b toward a: if circle center is inside AABB, push it out
    if dist < 1e-10:
        # Circle center is exactly on boundary — use direction from b to a center
        raw = Vec2(a.position.x - b.position.x, a.position.y - b.position.y)
        normal = _safe_normalize(raw)
    else:
        # Normal points from b (circle) toward a (AABB): opposite of diff direction
        normal = Vec2(-diff.x / dist, -diff.y / dist)

    point = Vec2(clamped_x, clamped_y)

    return ContactManifold(
        collider_a=a,
        collider_b=b,
        point=point,
        normal=normal,
        depth=depth,
    )


def _test_circle_circle(a: Collider, b: Collider) -> Optional[ContactManifold]:
    """Circle vs Circle narrowphase using center distance vs radius sum."""
    sa = a.shape
    sb = b.shape
    assert isinstance(sa, CircleShape) and isinstance(sb, CircleShape)

    diff = Vec2(a.position.x - b.position.x, a.position.y - b.position.y)
    dist_sq = diff.x * diff.x + diff.y * diff.y
    radius_sum = sa.radius + sb.radius

    if dist_sq >= radius_sum * radius_sum:
        return None

    dist = math.sqrt(dist_sq)
    depth = radius_sum - dist

    normal = _safe_normalize(diff)  # from b toward a

    # Contact point: on the surface of b toward a
    point = Vec2(
        b.position.x + normal.x * sb.radius,
        b.position.y + normal.y * sb.radius,
    )

    return ContactManifold(
        collider_a=a,
        collider_b=b,
        point=point,
        normal=normal,
        depth=depth,
    )


def _test_point_aabb(a: Collider, b: Collider) -> Optional[ContactManifold]:
    """Point (a) vs AABB (b) narrowphase using inclusion test.
    Normal points from b toward a (i.e., outward from AABB toward point).
    """
    sb = b.shape
    assert isinstance(sb, AABBShape)

    px = a.position.x
    py = a.position.y

    # Inclusion test: point strictly inside AABB
    if not (
        b.position.x - sb.half_width <= px <= b.position.x + sb.half_width
        and b.position.y - sb.half_height <= py <= b.position.y + sb.half_height
    ):
        return None

    # Penetration depth: distance from point to nearest AABB face
    dx_left = px - (b.position.x - sb.half_width)
    dx_right = (b.position.x + sb.half_width) - px
    dy_bottom = py - (b.position.y - sb.half_height)
    dy_top = (b.position.y + sb.half_height) - py

    min_dist = min(dx_left, dx_right, dy_bottom, dy_top)
    depth = min_dist

    if min_dist == dx_left:
        normal = Vec2(-1.0, 0.0)
    elif min_dist == dx_right:
        normal = Vec2(1.0, 0.0)
    elif min_dist == dy_bottom:
        normal = Vec2(0.0, -1.0)
    else:
        normal = Vec2(0.0, 1.0)

    return ContactManifold(
        collider_a=a,
        collider_b=b,
        point=Vec2(px, py),
        normal=normal,
        depth=depth,
    )


def _test_point_circle(a: Collider, b: Collider) -> Optional[ContactManifold]:
    """Point (a) vs Circle (b) narrowphase using inclusion test.
    Normal points from b toward a.
    """
    sb = b.shape
    assert isinstance(sb, CircleShape)

    diff = Vec2(a.position.x - b.position.x, a.position.y - b.position.y)
    dist_sq = diff.x * diff.x + diff.y * diff.y

    if dist_sq > sb.radius * sb.radius:
        return None

    dist = math.sqrt(dist_sq)
    depth = sb.radius - dist
    normal = _safe_normalize(diff)  # from b toward a

    return ContactManifold(
        collider_a=a,
        collider_b=b,
        point=Vec2(a.position.x, a.position.y),
        normal=normal,
        depth=depth,
    )


def _narrowphase(a: Collider, b: Collider) -> Optional[ContactManifold]:
    """Dispatch narrowphase test for the given pair by shape types."""
    ta = a.shape.shape_type
    tb = b.shape.shape_type

    if ta == ShapeType.AABB and tb == ShapeType.AABB:
        return _test_aabb_aabb(a, b)

    elif ta == ShapeType.AABB and tb == ShapeType.CIRCLE:
        return _test_aabb_circle(a, b)

    elif ta == ShapeType.CIRCLE and tb == ShapeType.AABB:
        # Swap, then fix normal direction
        result = _test_aabb_circle(b, a)
        if result is not None:
            # The result has collider_a=b and collider_b=a with normal b→a
            # We need collider_a=a, collider_b=b with normal a→b... wait
            # Actually per convention: normal points from collider_b toward collider_a
            # Our _test_aabb_circle returns normal from circle(b-arg) toward aabb(a-arg)
            # We swapped a and b, so normal points from a (circle) toward b (aabb)
            # That's b→a which is correct for the original ordering
            return ContactManifold(
                collider_a=a,
                collider_b=b,
                point=result.point,
                normal=Vec2(-result.normal.x, -result.normal.y),
                depth=result.depth,
            )
        return None

    elif ta == ShapeType.CIRCLE and tb == ShapeType.CIRCLE:
        return _test_circle_circle(a, b)

    elif ta == ShapeType.POINT and tb == ShapeType.AABB:
        return _test_point_aabb(a, b)

    elif ta == ShapeType.AABB and tb == ShapeType.POINT:
        result = _test_point_aabb(b, a)
        if result is not None:
            return ContactManifold(
                collider_a=a,
                collider_b=b,
                point=result.point,
                normal=Vec2(-result.normal.x, -result.normal.y),
                depth=result.depth,
            )
        return None

    elif ta == ShapeType.POINT and tb == ShapeType.CIRCLE:
        return _test_point_circle(a, b)

    elif ta == ShapeType.CIRCLE and tb == ShapeType.POINT:
        result = _test_point_circle(b, a)
        if result is not None:
            return ContactManifold(
                collider_a=a,
                collider_b=b,
                point=result.point,
                normal=Vec2(-result.normal.x, -result.normal.y),
                depth=result.depth,
            )
        return None

    # POINT-POINT: no well-defined intersection for two zero-extent points
    return None


def _collider_extent(c: Collider) -> float:
    """Return a rough bounding radius for spatial hashing."""
    t = c.shape.shape_type
    if t == ShapeType.AABB:
        s = c.shape
        assert isinstance(s, AABBShape)
        return max(s.half_width, s.half_height)
    elif t == ShapeType.CIRCLE:
        s = c.shape
        assert isinstance(s, CircleShape)
        return s.radius
    return 0.0  # POINT


class CollisionWorld:
    """2D detection-only collision world.

    Maintains a registry of Colliders, partitions them via a spatial hash grid
    for broadphase culling, then runs narrowphase shape tests and returns
    ContactManifold results. Does not modify collider positions or apply forces.

    Args:
        cell_size: Spatial hash grid cell size in world units.
    """

    def __init__(self, cell_size: float = 64.0) -> None:
        """Initialize an empty collision world with the given spatial hash cell size."""
        self._cell_size = cell_size
        self._colliders: dict[int, Collider] = {}
        self._next_id: int = 0

    def _cell_key(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / self._cell_size)), int(math.floor(y / self._cell_size)))

    def _collider_cells(self, c: Collider) -> list[tuple[int, int]]:
        """Return all grid cells that the collider's bounding box overlaps."""
        t = c.shape.shape_type
        if t == ShapeType.AABB:
            s = c.shape
            assert isinstance(s, AABBShape)
            min_x = c.position.x - s.half_width
            min_y = c.position.y - s.half_height
            max_x = c.position.x + s.half_width
            max_y = c.position.y + s.half_height
        elif t == ShapeType.CIRCLE:
            s = c.shape
            assert isinstance(s, CircleShape)
            min_x = c.position.x - s.radius
            min_y = c.position.y - s.radius
            max_x = c.position.x + s.radius
            max_y = c.position.y + s.radius
        else:
            # POINT: occupies exactly one cell
            return [self._cell_key(c.position.x, c.position.y)]

        cx0, cy0 = self._cell_key(min_x, min_y)
        cx1, cy1 = self._cell_key(max_x, max_y)
        cells = []
        for cx in range(cx0, cx1 + 1):
            for cy in range(cy0, cy1 + 1):
                cells.append((cx, cy))
        return cells

    def _build_grid(self) -> dict[tuple[int, int], list[Collider]]:
        """Build a spatial hash grid from all registered colliders."""
        grid: dict[tuple[int, int], list[Collider]] = {}
        for c in self._colliders.values():
            for cell in self._collider_cells(c):
                if cell not in grid:
                    grid[cell] = []
                grid[cell].append(c)
        return grid

    def add_collider(self, collider: Collider) -> int:
        """Register a collider and return its assigned collider_id.

        Args:
            collider: The Collider to register. collider_id will be assigned in-place.

        Returns:
            The integer collider_id assigned to this collider.
        """
        cid = self._next_id
        self._next_id += 1
        collider.collider_id = cid
        self._colliders[cid] = collider
        return cid

    def remove_collider(self, collider_id: int) -> None:
        """Unregister a collider by ID. No-op if ID is not found.

        Args:
            collider_id: ID returned by add_collider.
        """
        self._colliders.pop(collider_id, None)

    def detect_all(self) -> list[ContactManifold]:
        """Run broadphase + narrowphase for all registered colliders.

        Rebuilds the spatial hash each call to reflect current positions.
        Each intersecting, layer-compatible pair produces one ContactManifold.

        Returns:
            List of ContactManifold instances for this frame.
        """
        grid = self._build_grid()
        tested: set[tuple[int, int]] = set()
        manifolds: list[ContactManifold] = []

        for cell_colliders in grid.values():
            for i in range(len(cell_colliders)):
                for j in range(i + 1, len(cell_colliders)):
                    a = cell_colliders[i]
                    b = cell_colliders[j]
                    # Canonical ordering to avoid duplicate testing
                    pair = (min(a.collider_id, b.collider_id), max(a.collider_id, b.collider_id))
                    if pair in tested:
                        continue
                    tested.add(pair)

                    # Layer/mask filter — both directions must agree
                    if (a.layer & b.mask) == 0 or (b.layer & a.mask) == 0:
                        continue

                    result = _narrowphase(a, b)
                    if result is not None:
                        manifolds.append(result)

        return manifolds

    def check_pair(self, a: Collider, b: Collider) -> Optional[ContactManifold]:
        """Run narrowphase test between exactly two colliders, ignoring layer filters.

        Args:
            a: First collider.
            b: Second collider.

        Returns:
            ContactManifold if intersecting, None otherwise.
        """
        return _narrowphase(a, b)

    def broadphase_candidates(self) -> list[tuple[Collider, Collider]]:
        """Return all candidate pairs from broadphase without running narrowphase.

        Returns:
            List of (collider_a, collider_b) tuples that share at least one grid cell.
        """
        grid = self._build_grid()
        seen: set[tuple[int, int]] = set()
        candidates: list[tuple[Collider, Collider]] = []

        for cell_colliders in grid.values():
            for i in range(len(cell_colliders)):
                for j in range(i + 1, len(cell_colliders)):
                    a = cell_colliders[i]
                    b = cell_colliders[j]
                    pair = (min(a.collider_id, b.collider_id), max(a.collider_id, b.collider_id))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    candidates.append((a, b))

        return candidates

    def query_point(self, point: Vec2, mask: int = 0xFFFF) -> list[Collider]:
        """Return all colliders whose shape contains the given point.

        Args:
            point: World-space point to test.
            mask: Layer mask to filter results (collider.layer & mask must be non-zero).

        Returns:
            List of matching Collider instances.
        """
        results: list[Collider] = []
        for c in self._colliders.values():
            if (c.layer & mask) == 0:
                continue
            t = c.shape.shape_type
            if t == ShapeType.AABB:
                s = c.shape
                assert isinstance(s, AABBShape)
                if (
                    c.position.x - s.half_width <= point.x <= c.position.x + s.half_width
                    and c.position.y - s.half_height <= point.y <= c.position.y + s.half_height
                ):
                    results.append(c)
            elif t == ShapeType.CIRCLE:
                s = c.shape
                assert isinstance(s, CircleShape)
                dx = point.x - c.position.x
                dy = point.y - c.position.y
                if dx * dx + dy * dy <= s.radius * s.radius:
                    results.append(c)
            elif t == ShapeType.POINT:
                if abs(point.x - c.position.x) < 1e-10 and abs(point.y - c.position.y) < 1e-10:
                    results.append(c)
        return results

    def query_rect(self, rect: Rect, mask: int = 0xFFFF) -> list[Collider]:
        """Return all colliders that overlap the given axis-aligned rectangle.

        Args:
            rect: World-space Rect to test against.
            mask: Layer mask to filter results.

        Returns:
            List of matching Collider instances.
        """
        results: list[Collider] = []
        for c in self._colliders.values():
            if (c.layer & mask) == 0:
                continue
            t = c.shape.shape_type
            if t == ShapeType.AABB:
                s = c.shape
                assert isinstance(s, AABBShape)
                coll_rect = Rect(
                    c.position.x - s.half_width,
                    c.position.y - s.half_height,
                    s.half_width * 2,
                    s.half_height * 2,
                )
                if rect.overlaps(coll_rect):
                    results.append(c)
            elif t == ShapeType.CIRCLE:
                s = c.shape
                assert isinstance(s, CircleShape)
                # AABB-circle overlap: closest point on rect to circle center
                closest_x = max(rect.x, min(c.position.x, rect.right))
                closest_y = max(rect.y, min(c.position.y, rect.bottom))
                dx = c.position.x - closest_x
                dy = c.position.y - closest_y
                if dx * dx + dy * dy <= s.radius * s.radius:
                    results.append(c)
            elif t == ShapeType.POINT:
                if rect.contains(c.position):
                    results.append(c)
        return results

    def query_circle(self, center: Vec2, radius: float, mask: int = 0xFFFF) -> list[Collider]:
        """Return all colliders that overlap the given circle.

        Args:
            center: World-space circle center.
            radius: Circle radius.
            mask: Layer mask to filter results.

        Returns:
            List of matching Collider instances.
        """
        results: list[Collider] = []
        for c in self._colliders.values():
            if (c.layer & mask) == 0:
                continue
            t = c.shape.shape_type
            if t == ShapeType.AABB:
                s = c.shape
                assert isinstance(s, AABBShape)
                # Circle vs AABB: closest point on AABB to circle center
                closest_x = max(c.position.x - s.half_width, min(center.x, c.position.x + s.half_width))
                closest_y = max(c.position.y - s.half_height, min(center.y, c.position.y + s.half_height))
                dx = center.x - closest_x
                dy = center.y - closest_y
                if dx * dx + dy * dy <= radius * radius:
                    results.append(c)
            elif t == ShapeType.CIRCLE:
                s = c.shape
                assert isinstance(s, CircleShape)
                dx = center.x - c.position.x
                dy = center.y - c.position.y
                combined = radius + s.radius
                if dx * dx + dy * dy <= combined * combined:
                    results.append(c)
            elif t == ShapeType.POINT:
                dx = center.x - c.position.x
                dy = center.y - c.position.y
                if dx * dx + dy * dy <= radius * radius:
                    results.append(c)
        return results
