"""Tests for engine2d.particles — UC-MB-023."""
from __future__ import annotations

import math

import pytest

from engine2d.color import Color
from engine2d.math import Vec2
from engine2d.particles import EmitterConfig, Particle, ParticleEmitter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_config(**kwargs) -> EmitterConfig:
    defaults = dict(
        rate=10.0,
        burst_count=5,
        spread_angle=0.0,
        emit_direction=Vec2(0.0, 1.0),
        velocity_min=10.0,
        velocity_max=10.0,
        lifetime_min=1.0,
        lifetime_max=1.0,
        gravity=Vec2.zero(),
        color_start=Color.WHITE,
        color_end=Color.WHITE,
        size_start=4.0,
        size_end=1.0,
        max_particles=50,
        rotation_speed=0.0,
    )
    defaults.update(kwargs)
    return EmitterConfig(**defaults)


def make_emitter(**kwargs) -> ParticleEmitter:
    return ParticleEmitter(make_config(**kwargs))


# ---------------------------------------------------------------------------
# Particle reset
# ---------------------------------------------------------------------------

def test_particle_reset():
    p = Particle(position=Vec2(10, 20), velocity=Vec2(1, 2), lifetime=0.5, active=True)
    p.reset()
    assert p.active is False
    assert p.lifetime == 0.0
    assert p.position == Vec2(0.0, 0.0)


# ---------------------------------------------------------------------------
# Continuous emission
# ---------------------------------------------------------------------------

def test_continuous_rate_1_particle_at_dt01():
    """rate=10, dt=0.1 → 1 particle emitted."""
    emitter = make_emitter(rate=10.0, lifetime_min=2.0, lifetime_max=2.0)
    emitter.emit(Vec2.zero())
    emitter.tick(0.1)
    assert emitter.active_count == 1


def test_continuous_rate_accumulates_across_ticks():
    """rate=10, dt=0.05 → 0 particles; then another dt=0.05 → 1 particle."""
    emitter = make_emitter(rate=10.0, lifetime_min=2.0, lifetime_max=2.0)
    emitter.emit(Vec2.zero())
    emitter.tick(0.05)
    assert emitter.active_count == 0
    emitter.tick(0.05)
    assert emitter.active_count == 1


def test_not_running_no_emission():
    emitter = make_emitter(rate=10.0, lifetime_min=2.0, lifetime_max=2.0)
    # No emit() call — emitter not running
    emitter.tick(1.0)
    assert emitter.active_count == 0


# ---------------------------------------------------------------------------
# Burst emission
# ---------------------------------------------------------------------------

def test_burst_produces_correct_count():
    emitter = make_emitter(max_particles=50)
    spawned = emitter.burst(Vec2.zero(), count=5)
    assert spawned == 5
    assert emitter.active_count == 5


def test_burst_with_default_count():
    emitter = make_emitter(burst_count=3, max_particles=50)
    spawned = emitter.burst(Vec2.zero())
    assert spawned == 3


def test_burst_does_not_exceed_pool():
    emitter = make_emitter(max_particles=3)
    spawned = emitter.burst(Vec2.zero(), count=10)
    assert spawned == 3
    assert emitter.active_count == 3


def test_burst_pool_exhausted_no_exception():
    emitter = make_emitter(max_particles=3)
    emitter.burst(Vec2.zero(), count=3)  # fills pool
    spawned = emitter.burst(Vec2.zero(), count=5)  # pool is full
    assert spawned == 0
    assert emitter.active_count == 3


# ---------------------------------------------------------------------------
# Particle lifetime / expiry
# ---------------------------------------------------------------------------

def test_particle_expires_after_lifetime():
    emitter = make_emitter(lifetime_min=0.5, lifetime_max=0.5, max_particles=10)
    emitter.burst(Vec2.zero(), count=1)
    assert emitter.active_count == 1
    emitter.tick(0.5 + 1e-6)
    assert emitter.active_count == 0


def test_get_active_returns_only_live():
    emitter = make_emitter(lifetime_min=0.1, lifetime_max=0.1, max_particles=5)
    emitter.burst(Vec2.zero(), count=3)
    emitter.tick(0.2)  # all expire
    assert emitter.get_active() == []


# ---------------------------------------------------------------------------
# Color interpolation
# ---------------------------------------------------------------------------

def test_color_at_birth_equals_color_start():
    color_start = Color(1.0, 0.0, 0.0, 1.0)
    color_end = Color(0.0, 0.0, 1.0, 1.0)
    emitter = make_emitter(
        color_start=color_start,
        color_end=color_end,
        lifetime_min=1.0,
        lifetime_max=1.0,
        max_particles=5,
    )
    emitter.burst(Vec2.zero(), count=1)
    # Immediately after spawn, before any tick: color should be color_start
    p = emitter.get_active()[0]
    assert p.color.r == pytest.approx(1.0, abs=1e-6)
    assert p.color.g == pytest.approx(0.0, abs=1e-6)
    assert p.color.b == pytest.approx(0.0, abs=1e-6)


def test_color_alpha_fade_at_half_life():
    """Alpha at half lifetime should be ~0.5 * start_alpha."""
    emitter = make_emitter(
        color_start=Color(1.0, 1.0, 1.0, 1.0),
        color_end=Color(1.0, 1.0, 1.0, 1.0),
        lifetime_min=1.0,
        lifetime_max=1.0,
        max_particles=5,
    )
    emitter.burst(Vec2.zero(), count=1)
    emitter.tick(0.5)  # half life remaining
    p = emitter.get_active()[0]
    # Alpha = color_alpha * (lifetime / max_lifetime) = 1.0 * 0.5 = 0.5
    assert p.color.a == pytest.approx(0.5, abs=0.05)


# ---------------------------------------------------------------------------
# Size interpolation
# ---------------------------------------------------------------------------

def test_size_at_birth_equals_size_start():
    emitter = make_emitter(
        size_start=10.0,
        size_end=1.0,
        lifetime_min=1.0,
        lifetime_max=1.0,
        max_particles=5,
    )
    emitter.burst(Vec2.zero(), count=1)
    p = emitter.get_active()[0]
    assert p.size == pytest.approx(10.0, abs=1e-6)


def test_size_interpolates_over_lifetime():
    emitter = make_emitter(
        size_start=10.0,
        size_end=0.0,
        lifetime_min=1.0,
        lifetime_max=1.0,
        max_particles=5,
    )
    emitter.burst(Vec2.zero(), count=1)
    emitter.tick(0.5)
    p = emitter.get_active()[0]
    # age_frac = 0.5, size = 10 + (0-10)*0.5 = 5
    assert p.size == pytest.approx(5.0, abs=0.1)


# ---------------------------------------------------------------------------
# Gravity
# ---------------------------------------------------------------------------

def test_gravity_reduces_velocity_y():
    gravity = Vec2(0.0, -9.8)
    emitter = make_emitter(
        gravity=gravity,
        velocity_min=0.0,
        velocity_max=0.0,
        lifetime_min=10.0,
        lifetime_max=10.0,
        max_particles=5,
    )
    emitter.burst(Vec2.zero(), count=1)
    dt = 0.1
    emitter.tick(dt)
    p = emitter.get_active()[0]
    # velocity.y should decrease by 9.8 * 0.1 = 0.98
    assert p.velocity.y == pytest.approx(-9.8 * dt, abs=1e-4)


# ---------------------------------------------------------------------------
# Spread angle
# ---------------------------------------------------------------------------

def test_zero_spread_all_same_direction():
    emitter = make_emitter(
        spread_angle=0.0,
        emit_direction=Vec2(1.0, 0.0),
        velocity_min=10.0,
        velocity_max=10.0,
        lifetime_min=10.0,
        lifetime_max=10.0,
        max_particles=20,
    )
    emitter.burst(Vec2.zero(), count=10)
    for p in emitter.get_active():
        # All particles should have approximately the same angle
        angle = math.atan2(p.velocity.y, p.velocity.x)
        assert abs(angle) < 1e-6


def test_full_spread_produces_mixed_directions():
    import random
    random.seed(42)
    emitter = make_emitter(
        spread_angle=math.tau,
        emit_direction=Vec2(1.0, 0.0),
        velocity_min=10.0,
        velocity_max=10.0,
        lifetime_min=10.0,
        lifetime_max=10.0,
        max_particles=256,
    )
    emitter.burst(Vec2.zero(), count=100)
    pos_x = sum(1 for p in emitter.get_active() if p.velocity.x > 0)
    neg_x = sum(1 for p in emitter.get_active() if p.velocity.x < 0)
    # With full spread, both directions should appear
    assert pos_x > 0
    assert neg_x > 0


# ---------------------------------------------------------------------------
# stop() / is_alive
# ---------------------------------------------------------------------------

def test_stop_prevents_new_emission():
    emitter = make_emitter(rate=100.0, lifetime_min=5.0, lifetime_max=5.0, max_particles=50)
    emitter.emit(Vec2.zero())
    emitter.stop()
    emitter.tick(1.0)
    assert emitter.active_count == 0


def test_is_alive_true_with_active_particles():
    emitter = make_emitter(lifetime_min=1.0, lifetime_max=1.0, max_particles=5)
    emitter.burst(Vec2.zero(), count=2)
    assert emitter.is_alive


def test_is_alive_false_after_all_expire():
    emitter = make_emitter(lifetime_min=0.1, lifetime_max=0.1, max_particles=5)
    emitter.burst(Vec2.zero(), count=2)
    emitter.stop()
    emitter.tick(1.0)
    assert not emitter.is_alive


def test_is_alive_true_while_running():
    emitter = make_emitter(rate=1.0, lifetime_min=5.0, lifetime_max=5.0)
    emitter.emit(Vec2.zero())
    assert emitter.is_alive


# ---------------------------------------------------------------------------
# set_max_particles
# ---------------------------------------------------------------------------

def test_set_max_particles_changes_capacity():
    emitter = make_emitter(max_particles=5)
    emitter.set_max_particles(20)
    spawned = emitter.burst(Vec2.zero(), count=20)
    assert spawned == 20
    assert emitter.active_count == 20


def test_set_max_particles_zero_raises():
    emitter = make_emitter()
    with pytest.raises(ValueError):
        emitter.set_max_particles(0)


def test_set_max_particles_clears_active():
    emitter = make_emitter(max_particles=5)
    emitter.burst(Vec2.zero(), count=3)
    emitter.set_max_particles(10)
    assert emitter.active_count == 0


# ---------------------------------------------------------------------------
# Pool availability
# ---------------------------------------------------------------------------

def test_pool_available_decreases_on_spawn():
    emitter = make_emitter(max_particles=10)
    initial = emitter.pool_available
    emitter.burst(Vec2.zero(), count=3)
    assert emitter.pool_available == initial - 3


def test_pool_available_restores_on_expiry():
    emitter = make_emitter(max_particles=5, lifetime_min=0.1, lifetime_max=0.1)
    emitter.burst(Vec2.zero(), count=5)
    assert emitter.pool_available == 0
    emitter.tick(0.2)
    assert emitter.pool_available == 5
