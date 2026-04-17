"""Tests for engine2d.tilemap — UC-MB-022."""
from __future__ import annotations

import pytest

from engine2d.math import Rect, Vec2, Vec2i
from engine2d.tilemap import TileDef, TileRegistry, Tilemap


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_registry(*tile_ids: int) -> TileRegistry:
    """Create a TileRegistry pre-populated with the given tile IDs."""
    reg = TileRegistry()
    for tid in tile_ids:
        reg.register(TileDef(id=tid, texture_region=None, solid=True))
    return reg


def make_map(w: int = 10, h: int = 10, ts: int = 16) -> tuple[Tilemap, TileRegistry]:
    reg = make_registry(1, 2, 3, 7, 42)
    tm = Tilemap(w, h, Vec2i(ts, ts), reg)
    return tm, reg


# ---------------------------------------------------------------------------
# TileDef
# ---------------------------------------------------------------------------

def test_tiledef_defaults():
    td = TileDef(id=1, texture_region=None)
    assert td.id == 1
    assert td.solid is True
    assert td.properties == {}


def test_tiledef_custom_properties():
    td = TileDef(id=5, texture_region=None, solid=False, properties={"hp": 100})
    assert td.solid is False
    assert td.properties["hp"] == 100


# ---------------------------------------------------------------------------
# TileRegistry
# ---------------------------------------------------------------------------

def test_registry_register_and_get():
    reg = TileRegistry()
    td = TileDef(id=42, texture_region=None)
    reg.register(td)
    assert reg.get(42) is td


def test_registry_get_unknown_raises():
    reg = TileRegistry()
    with pytest.raises(KeyError):
        reg.get(999)


def test_registry_default_id_fallback():
    reg = TileRegistry(default_id=1)
    td1 = TileDef(id=1, texture_region=None)
    reg.register(td1)
    # Requesting an unregistered id returns the default
    assert reg.get(999) is td1


def test_registry_has():
    reg = make_registry(1, 2)
    assert reg.has(1)
    assert not reg.has(99)


def test_registry_all_ids():
    reg = make_registry(3, 5, 7)
    ids = reg.all_ids()
    assert set(ids) == {3, 5, 7}


def test_registry_replace_existing():
    reg = TileRegistry()
    td_a = TileDef(id=1, texture_region="old")
    td_b = TileDef(id=1, texture_region="new")
    reg.register(td_a)
    reg.register(td_b)
    assert reg.get(1) is td_b


# ---------------------------------------------------------------------------
# Tilemap construction
# ---------------------------------------------------------------------------

def test_invalid_dimensions_raise():
    reg = TileRegistry()
    with pytest.raises(ValueError):
        Tilemap(0, 10, Vec2i(16, 16), reg)
    with pytest.raises(ValueError):
        Tilemap(10, 0, Vec2i(16, 16), reg)
    with pytest.raises(ValueError):
        Tilemap(-1, 10, Vec2i(16, 16), reg)


def test_initial_cells_are_zero():
    tm, _ = make_map()
    for x in range(tm.width):
        for y in range(tm.height):
            assert tm.get_tile(x, y) == 0


# ---------------------------------------------------------------------------
# set_tile / get_tile
# ---------------------------------------------------------------------------

def test_set_and_get_tile():
    tm, _ = make_map()
    tm.set_tile(3, 5, 7)
    assert tm.get_tile(3, 5) == 7


def test_get_tile_negative_oob():
    tm, _ = make_map()
    assert tm.get_tile(-1, 0) is None


def test_get_tile_positive_oob():
    tm, _ = make_map()
    assert tm.get_tile(tm.width, 0) is None
    assert tm.get_tile(0, tm.height) is None


def test_set_tile_oob_noop():
    tm, _ = make_map()
    tm.set_tile(tm.width + 1, 0, 5)  # no-op
    assert tm.get_tile(tm.width + 1, 0) is None


def test_set_tile_overwrite():
    tm, _ = make_map()
    tm.set_tile(1, 1, 1)
    tm.set_tile(1, 1, 2)
    assert tm.get_tile(1, 1) == 2


# ---------------------------------------------------------------------------
# get_tile_def
# ---------------------------------------------------------------------------

def test_get_tile_def_empty_cell_returns_none():
    tm, _ = make_map()
    assert tm.get_tile_def(0, 0) is None


def test_get_tile_def_returns_correct_def():
    tm, reg = make_map()
    tm.set_tile(2, 2, 42)
    td = tm.get_tile_def(2, 2)
    assert td is not None
    assert td.id == 42


def test_get_tile_def_oob_returns_none():
    tm, _ = make_map()
    assert tm.get_tile_def(-1, 0) is None
    assert tm.get_tile_def(0, 100) is None


# ---------------------------------------------------------------------------
# Coordinate conversion
# ---------------------------------------------------------------------------

def test_world_to_tile_origin():
    tm, _ = make_map(ts=16)
    assert tm.world_to_tile(Vec2(0.0, 0.0)) == Vec2i(0, 0)


def test_world_to_tile_within_first_tile():
    tm, _ = make_map(ts=16)
    assert tm.world_to_tile(Vec2(15.9, 15.9)) == Vec2i(0, 0)


def test_world_to_tile_second_column():
    tm, _ = make_map(ts=16)
    assert tm.world_to_tile(Vec2(16.0, 0.0)) == Vec2i(1, 0)


def test_tile_to_world_center_of_first_cell():
    tm, _ = make_map(ts=16)
    result = tm.tile_to_world(Vec2i(0, 0))
    assert result == Vec2(8.0, 8.0)


def test_tile_to_world_center():
    tm, _ = make_map(ts=16)
    result = tm.tile_to_world(Vec2i(2, 3))
    assert result == Vec2(2.5 * 16, 3.5 * 16)


def test_round_trip_within_half_tile():
    tm, _ = make_map(ts=16)
    pos = Vec2(23.5, 47.1)
    world_back = tm.tile_to_world(tm.world_to_tile(pos))
    assert abs(world_back.x - pos.x) <= 8.0
    assert abs(world_back.y - pos.y) <= 8.0


# ---------------------------------------------------------------------------
# Neighbor queries
# ---------------------------------------------------------------------------

def test_neighbors_4_corner():
    tm, _ = make_map(w=10, h=10)
    neighbors = tm.neighbors_4(Vec2i(0, 0))
    assert len(neighbors) == 2
    for coord, _ in neighbors:
        assert tm.is_valid(coord.x, coord.y)


def test_neighbors_4_interior():
    tm, _ = make_map(w=10, h=10)
    # Interior cell should have 4 neighbors
    neighbors = tm.neighbors_4(Vec2i(5, 5))
    assert len(neighbors) == 4


def test_neighbors_8_corner():
    tm, _ = make_map(w=10, h=10)
    neighbors = tm.neighbors_8(Vec2i(0, 0))
    assert len(neighbors) == 3


def test_neighbors_8_interior():
    tm, _ = make_map(w=10, h=10)
    neighbors = tm.neighbors_8(Vec2i(5, 5))
    assert len(neighbors) == 8


def test_neighbors_4_edge():
    tm, _ = make_map(w=10, h=10)
    # Top edge (y=9), interior x
    neighbors = tm.neighbors_4(Vec2i(5, 9))
    assert len(neighbors) == 3


# ---------------------------------------------------------------------------
# get_region
# ---------------------------------------------------------------------------

def test_get_region_3x3():
    tm, _ = make_map(w=10, h=10, ts=16)
    region = tm.get_region(Rect(0.0, 0.0, 16.0 * 3, 16.0 * 3))
    assert len(region) == 9


def test_get_region_returns_correct_ids():
    tm, _ = make_map(w=10, h=10, ts=16)
    tm.set_tile(0, 0, 1)
    tm.set_tile(1, 0, 2)
    region = tm.get_region(Rect(0.0, 0.0, 32.0, 16.0))
    coords = {c: tid for c, tid in region}
    assert coords[Vec2i(0, 0)] == 1
    assert coords[Vec2i(1, 0)] == 2


def test_get_region_clamped_to_bounds():
    tm, _ = make_map(w=3, h=3, ts=16)
    # Ask for a rect that extends beyond map bounds
    region = tm.get_region(Rect(-16.0, -16.0, 16.0 * 10, 16.0 * 10))
    # Should return at most 3x3 = 9 tiles
    assert len(region) == 9


# ---------------------------------------------------------------------------
# Bulk operations
# ---------------------------------------------------------------------------

def test_fill():
    tm, _ = make_map(w=5, h=5)
    tm.fill(3)
    for x in range(5):
        for y in range(5):
            assert tm.get_tile(x, y) == 3


def test_clear():
    tm, _ = make_map(w=5, h=5)
    tm.fill(3)
    tm.clear()
    for x in range(5):
        for y in range(5):
            assert tm.get_tile(x, y) == 0


# ---------------------------------------------------------------------------
# is_valid
# ---------------------------------------------------------------------------

def test_is_valid():
    tm, _ = make_map(w=5, h=5)
    assert tm.is_valid(0, 0)
    assert tm.is_valid(4, 4)
    assert not tm.is_valid(-1, 0)
    assert not tm.is_valid(5, 0)
    assert not tm.is_valid(0, 5)
