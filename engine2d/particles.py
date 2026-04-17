from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Optional

from .color import Color
from .math import Vec2


@dataclass
class Particle:
    """Single particle instance.  Managed by the object pool inside ParticleEmitter.

    All fields are mutable — the pool resets them on recycle.  Callers should
    treat Particle instances as read-only; mutation is the emitter's responsibility.

    Attributes:
        position:     Current world-space position.
        velocity:     Current velocity in world units per second.
        lifetime:     Remaining lifetime in seconds.
        max_lifetime: Lifetime at spawn (used for interpolation ratio).
        color:        Current interpolated color (written by emitter each tick).
        size:         Current interpolated size in world units (written each tick).
        rotation:     Current rotation in radians (written each tick if configured).
        active:       True when this slot is in use by a live particle.
    """

    position: Vec2 = field(default_factory=Vec2.zero)
    velocity: Vec2 = field(default_factory=Vec2.zero)
    lifetime: float = 0.0
    max_lifetime: float = 1.0
    color: Color = field(default_factory=lambda: Color.WHITE)
    size: float = 1.0
    rotation: float = 0.0
    active: bool = False

    def reset(self) -> None:
        """Return this particle to an inactive state for pool reuse."""
        self.position = Vec2.zero()
        self.velocity = Vec2.zero()
        self.lifetime = 0.0
        self.max_lifetime = 1.0
        self.color = Color.WHITE
        self.size = 1.0
        self.rotation = 0.0
        self.active = False


@dataclass
class EmitterConfig:
    """Configuration parameters for a ParticleEmitter.

    Attributes:
        rate:            Particles emitted per second (continuous mode).
        burst_count:     Default particle count for burst() calls with no explicit count.
        spread_angle:    Half-cone angle in radians.  0 = single direction, tau = full circle.
        emit_direction:  Center direction of the emission cone (unit vector).
        velocity_min:    Minimum initial speed in world units per second.
        velocity_max:    Maximum initial speed in world units per second.
        lifetime_min:    Minimum particle lifetime in seconds.
        lifetime_max:    Maximum particle lifetime in seconds.
        gravity:         Constant acceleration applied to velocity each tick.
        color_start:     Particle color at birth.
        color_end:       Particle color at death (before alpha fade).
        size_start:      Particle size (world units) at birth.
        size_end:        Particle size (world units) at death.
        max_particles:   Pool capacity; also the hard cap on simultaneous live particles.
        rotation_speed:  Angular velocity in radians per second (0 = no rotation).
    """

    rate: float = 10.0
    burst_count: int = 20
    spread_angle: float = 0.3
    emit_direction: Vec2 = field(default_factory=lambda: Vec2(0.0, 1.0))
    velocity_min: float = 50.0
    velocity_max: float = 100.0
    lifetime_min: float = 0.5
    lifetime_max: float = 1.5
    gravity: Vec2 = field(default_factory=Vec2.zero)
    color_start: Color = field(default_factory=lambda: Color.WHITE)
    color_end: Color = field(default_factory=lambda: Color.WHITE)
    size_start: float = 4.0
    size_end: float = 1.0
    max_particles: int = 256
    rotation_speed: float = 0.0


class ParticleEmitter:
    """Visual-only particle emitter backed by a fixed-size object pool.

    Particles are never heap-allocated during gameplay.  When the pool is
    exhausted, new spawn requests are silently dropped.

    Args:
        config: EmitterConfig governing particle behavior.
    """

    def __init__(self, config: EmitterConfig) -> None:
        self._config = config
        self._pool: list[Particle] = [Particle() for _ in range(config.max_particles)]
        self._available: list[Particle] = list(self._pool)  # stack of free particles
        self._active: list[Particle] = []
        self._running: bool = False
        self._emit_position: Vec2 = Vec2.zero()
        self._accumulator: float = 0.0

    # ------------------------------------------------------------------ #
    # Emission controls
    # ------------------------------------------------------------------ #

    def emit(self, position: Vec2, config: Optional[EmitterConfig] = None) -> None:
        """Start continuous emission at position.

        Continuous particles are produced by tick() based on config.rate.

        Args:
            position: World position where particles originate.
            config:   Override config for this emitter.  If None, uses instance config.
        """
        self._emit_position = position
        if config is not None:
            self._config = config
        self._running = True

    def burst(
        self,
        position: Vec2,
        count: Optional[int] = None,
        config: Optional[EmitterConfig] = None,
    ) -> int:
        """Immediately spawn count particles at position.

        Args:
            position: World position where particles originate.
            count:    Number of particles to spawn.  Defaults to config.burst_count.
            config:   Optional config override for this burst only.

        Returns:
            Number of particles actually spawned (may be less than count if pool full).
        """
        cfg = config if config is not None else self._config
        n = count if count is not None else cfg.burst_count
        spawned = 0
        for _ in range(n):
            if not self._available:
                break
            self._spawn_particle(position, cfg)
            spawned += 1
        return spawned

    def stop(self) -> None:
        """Stop continuous emission.  Live particles continue aging until expiry."""
        self._running = False
        self._accumulator = 0.0

    def set_max_particles(self, n: int) -> None:
        """Rebuild the pool with a new capacity.  Active particles are lost.

        Args:
            n: New pool size (must be positive).
        """
        if n <= 0:
            raise ValueError("max_particles must be positive")
        for p in self._active:
            p.reset()
        self._pool = [Particle() for _ in range(n)]
        self._available = list(self._pool)
        self._active = []
        self._config.max_particles = n

    # ------------------------------------------------------------------ #
    # Update
    # ------------------------------------------------------------------ #

    def tick(self, dt: float) -> None:
        """Advance simulation by dt seconds.

        Updates all live particles (position, velocity, color, size, alpha),
        expires dead ones, and emits new continuous particles if running.

        Args:
            dt: Elapsed seconds.  Non-positive values are ignored.
        """
        if dt <= 0.0:
            return

        cfg = self._config

        # Advance continuous emission accumulator
        if self._running:
            self._accumulator += cfg.rate * dt
            while self._accumulator >= 1.0 and self._available:
                self._accumulator -= 1.0
                self._spawn_particle(self._emit_position, cfg)

        # Update all active particles
        still_alive: list[Particle] = []
        for p in self._active:
            p.lifetime -= dt
            if p.lifetime <= 0.0:
                p.reset()
                self._available.append(p)
                continue

            # Integrate velocity
            p.velocity = p.velocity + cfg.gravity * dt
            p.position = p.position + p.velocity * dt

            # Rotation
            p.rotation += cfg.rotation_speed * dt

            # Interpolate color and size over age fraction
            age_frac = 1.0 - (p.lifetime / p.max_lifetime)
            interpolated = Color.lerp(cfg.color_start, cfg.color_end, age_frac)
            # Alpha fade: multiply by remaining life ratio
            fade_alpha = interpolated.a * (p.lifetime / p.max_lifetime)
            p.color = interpolated.with_alpha(fade_alpha)
            p.size = cfg.size_start + (cfg.size_end - cfg.size_start) * age_frac

            still_alive.append(p)

        self._active = still_alive

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    def get_active(self) -> list[Particle]:
        """Return list of currently live particles.  Read-only intent."""
        return self._active

    @property
    def is_alive(self) -> bool:
        """True when there are active particles or continuous emission is running."""
        return self._running or len(self._active) > 0

    @property
    def active_count(self) -> int:
        """Number of currently live particles."""
        return len(self._active)

    @property
    def pool_available(self) -> int:
        """Number of pool slots currently free."""
        return len(self._available)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _spawn_particle(self, position: Vec2, cfg: EmitterConfig) -> None:
        """Take a slot from the pool and initialize it with random parameters."""
        if not self._available:
            return

        p = self._available.pop()
        p.active = True

        # Randomize direction within spread cone
        base_angle = cfg.emit_direction.angle()
        angle = base_angle + random.uniform(-cfg.spread_angle * 0.5, cfg.spread_angle * 0.5)
        speed = random.uniform(cfg.velocity_min, cfg.velocity_max)
        p.velocity = Vec2(math.cos(angle) * speed, math.sin(angle) * speed)

        # Randomize lifetime
        p.max_lifetime = random.uniform(cfg.lifetime_min, cfg.lifetime_max)
        p.lifetime = p.max_lifetime

        # Initial state
        p.position = position
        p.color = cfg.color_start
        p.size = cfg.size_start
        p.rotation = 0.0

        self._active.append(p)
