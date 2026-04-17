from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .math import Rect, Vec2, Vec2i


@dataclass
class TileDef:
    """Definition of a single tile type.

    Attributes:
        id:             Integer ID referenced by Tilemap cells.
        texture_region: Source atlas region for rendering.  May be None for
                        invisible/logical tiles.
        solid:          True if dynamic bodies should treat this tile as solid.
        properties:     Open-ended dict for game-layer metadata (durability,
                        material, temperature class, etc.).  Engine is agnostic.
    """

    id: int
    texture_region: Any  # TextureRegion from UC-MB-020; Any avoids circular import
    solid: bool = True
    properties: dict[str, Any] = field(default_factory=dict)


class TileRegistry:
    """Maps integer tile IDs to TileDef instances.

    A single TileRegistry is typically shared across all Tilemap instances in a
    scene.  IDs are registered before the map is populated.

    Args:
        default_id: Optional fallback ID returned by get() for unknown IDs.
                    When None (default), get() raises KeyError for unknown IDs.
    """

    def __init__(self, default_id: Optional[int] = None) -> None:
        self._defs: dict[int, TileDef] = {}
        self._default_id = default_id

    def register(self, tile_def: TileDef) -> None:
        """Register a TileDef.  Replaces any existing entry with the same id."""
        self._defs[tile_def.id] = tile_def

    def get(self, tile_id: int) -> TileDef:
        """Return the TileDef for tile_id.

        Falls back to default_id if set.

        Raises:
            KeyError: When tile_id is not registered and no default is set.
        """
        if tile_id in self._defs:
            return self._defs[tile_id]
        if self._default_id is not None and self._default_id in self._defs:
            return self._defs[self._default_id]
        raise KeyError(f"Tile ID {tile_id} not registered in TileRegistry")

    def has(self, tile_id: int) -> bool:
        """Return True if tile_id is registered."""
        return tile_id in self._defs

    def all_ids(self) -> list[int]:
        """Return all registered tile IDs."""
        return list(self._defs.keys())


class Tilemap:
    """2D grid of integer tile IDs backed by a TileRegistry.

    Pure data structure — no rendering, no physics.  Coordinate conversion and
    neighbor queries are the primary interface for game systems.

    Args:
        width:     Number of tile columns.
        height:    Number of tile rows.
        tile_size: Pixel dimensions of one tile cell (Vec2i).
        registry:  Shared TileRegistry providing TileDef lookups.
    """

    def __init__(
        self,
        width: int,
        height: int,
        tile_size: Vec2i,
        registry: TileRegistry,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Tilemap width and height must be positive")
        self.width = width
        self.height = height
        self.tile_size = tile_size
        self.registry = registry
        self._cells: list[int] = [0] * (width * height)

    # ------------------------------------------------------------------ #
    # Cell access
    # ------------------------------------------------------------------ #

    def is_valid(self, x: int, y: int) -> bool:
        """Return True when (x, y) is within map bounds."""
        return 0 <= x < self.width and 0 <= y < self.height

    def get_tile(self, x: int, y: int) -> Optional[int]:
        """Return tile ID at (x, y), or None if out of bounds."""
        if not self.is_valid(x, y):
            return None
        return self._cells[y * self.width + x]

    def set_tile(self, x: int, y: int, tile_id: int) -> None:
        """Set tile ID at (x, y).  No-op for out-of-bounds coordinates."""
        if not self.is_valid(x, y):
            return
        self._cells[y * self.width + x] = tile_id

    def get_tile_def(self, x: int, y: int) -> Optional[TileDef]:
        """Return TileDef for the cell at (x, y), or None for empty/out-of-bounds.

        Returns None for tile ID 0 (empty) without querying the registry.
        Raises KeyError if the cell's non-zero ID is not registered.
        """
        tile_id = self.get_tile(x, y)
        if tile_id is None or tile_id == 0:
            return None
        return self.registry.get(tile_id)

    # ------------------------------------------------------------------ #
    # Coordinate conversion
    # ------------------------------------------------------------------ #

    def world_to_tile(self, world_pos: Vec2) -> Vec2i:
        """Convert world-space position to tile-space grid coordinate.

        Uses floor division — correct for negative world coordinates.
        """
        tx = int(world_pos.x // self.tile_size.x)
        ty = int(world_pos.y // self.tile_size.y)
        return Vec2i(tx, ty)

    def tile_to_world(self, tile_coord: Vec2i) -> Vec2:
        """Return world-space center of the tile at tile_coord."""
        cx = (tile_coord.x + 0.5) * self.tile_size.x
        cy = (tile_coord.y + 0.5) * self.tile_size.y
        return Vec2(cx, cy)

    # ------------------------------------------------------------------ #
    # Region query
    # ------------------------------------------------------------------ #

    def get_region(self, world_rect: Rect) -> list[tuple[Vec2i, int]]:
        """Return all (tile_coord, tile_id) pairs whose cells overlap world_rect.

        The registry lookup is left to the caller; this method returns raw IDs.

        Args:
            world_rect: World-space query rectangle.

        Returns:
            List of (Vec2i tile coordinate, int tile ID) for all intersecting cells.
        """
        min_tile = self.world_to_tile(Vec2(world_rect.x, world_rect.y))
        max_tile = self.world_to_tile(Vec2(world_rect.right - 1e-4, world_rect.bottom - 1e-4))

        x0 = max(0, min_tile.x)
        y0 = max(0, min_tile.y)
        x1 = min(self.width - 1, max_tile.x)
        y1 = min(self.height - 1, max_tile.y)

        result: list[tuple[Vec2i, int]] = []
        for ty in range(y0, y1 + 1):
            for tx in range(x0, x1 + 1):
                tile_id = self._cells[ty * self.width + tx]
                result.append((Vec2i(tx, ty), tile_id))
        return result

    # ------------------------------------------------------------------ #
    # Neighbor queries
    # ------------------------------------------------------------------ #

    _OFFSETS_4: list[Vec2i] = [
        Vec2i(0, 1),   # up
        Vec2i(1, 0),   # right
        Vec2i(0, -1),  # down
        Vec2i(-1, 0),  # left
    ]

    _OFFSETS_8: list[Vec2i] = [
        Vec2i(0, 1),
        Vec2i(1, 1),
        Vec2i(1, 0),
        Vec2i(1, -1),
        Vec2i(0, -1),
        Vec2i(-1, -1),
        Vec2i(-1, 0),
        Vec2i(-1, 1),
    ]

    def neighbors_4(self, coord: Vec2i) -> list[tuple[Vec2i, int]]:
        """Return the up to 4 cardinal neighbors of coord as (Vec2i, tile_id) pairs.

        Excludes out-of-bounds cells.
        """
        return self._neighbors(coord, self._OFFSETS_4)

    def neighbors_8(self, coord: Vec2i) -> list[tuple[Vec2i, int]]:
        """Return the up to 8 surrounding neighbors of coord as (Vec2i, tile_id) pairs.

        Excludes out-of-bounds cells.
        """
        return self._neighbors(coord, self._OFFSETS_8)

    def _neighbors(
        self, coord: Vec2i, offsets: list[Vec2i]
    ) -> list[tuple[Vec2i, int]]:
        result: list[tuple[Vec2i, int]] = []
        for offset in offsets:
            nx, ny = coord.x + offset.x, coord.y + offset.y
            if self.is_valid(nx, ny):
                result.append((Vec2i(nx, ny), self._cells[ny * self.width + nx]))
        return result

    # ------------------------------------------------------------------ #
    # Bulk operations
    # ------------------------------------------------------------------ #

    def fill(self, tile_id: int) -> None:
        """Fill every cell in the map with the given tile_id."""
        self._cells = [tile_id] * (self.width * self.height)

    def clear(self) -> None:
        """Reset every cell to 0 (empty)."""
        self._cells = [0] * (self.width * self.height)
