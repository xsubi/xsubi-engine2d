from __future__ import annotations

import math
from enum import Enum, auto
from typing import Callable, Optional


class TimerMode(Enum):
    """Determines timer behavior after expiry."""
    ONCE = auto()    # Stops after the first expiry.
    REPEAT = auto()  # Resets and continues after each expiry.


class Timer:
    """Deterministic countdown timer advanced by explicit tick() calls.

    Args:
        duration: Time in seconds before the timer fires.
        mode: ONCE stops after firing; REPEAT resets and continues.
        callback: Optional callable invoked synchronously on each expiry.
    """

    def __init__(
        self,
        duration: float,
        mode: TimerMode = TimerMode.ONCE,
        callback: Optional[Callable[[], None]] = None,
    ) -> None:
        """Initialize a stopped timer. Call start() to begin accumulation."""
        self._duration = duration
        self._mode = mode
        self._callback = callback
        self._elapsed: float = 0.0
        self._expired: bool = False
        self._paused: bool = False
        self._started: bool = False

    @property
    def elapsed(self) -> float:
        """Accumulated time in seconds since last start or reset."""
        return self._elapsed

    @property
    def duration(self) -> float:
        """Configured countdown duration in seconds."""
        return self._duration

    @property
    def is_expired(self) -> bool:
        """True if this is a ONCE timer that has fired and not been reset."""
        return self._expired

    @property
    def is_paused(self) -> bool:
        """True if tick() calls are currently suppressed by pause()."""
        return self._paused

    @property
    def is_running(self) -> bool:
        """True if the timer is active (started, not paused, not expired)."""
        return self._started and not self._paused and not self._expired

    def start(self) -> None:
        """Arm the timer: set elapsed=0, clear expiry, begin accumulating.

        Idempotent: calling start() on a running timer restarts it.
        """
        self._elapsed = 0.0
        self._expired = False
        self._paused = False
        self._started = True

    def pause(self) -> None:
        """Suspend time accumulation. Elapsed value is preserved.

        No-op if already paused or expired.
        """
        if not self._expired:
            self._paused = True

    def resume(self) -> None:
        """Resume time accumulation from the current elapsed value.

        No-op if not paused.
        """
        if self._paused:
            self._paused = False

    def reset(self) -> None:
        """Clear elapsed and expiry flag without starting the timer.

        Does not modify duration, mode, or callback.
        """
        self._elapsed = 0.0
        self._expired = False
        self._paused = False
        self._started = False

    def tick(self, dt: float) -> bool:
        """Advance the timer by dt seconds.

        Fires callback for each complete period elapsed this tick.
        In ONCE mode, stops after the first firing.
        In REPEAT mode, subtracts duration per firing and continues.

        Args:
            dt: Delta time in seconds (0.0 is valid and a no-op).

        Returns:
            True if the timer fired at least once this tick, False otherwise.
        """
        # No-op conditions
        if dt <= 0.0 or not self._started or self._paused or self._expired:
            return False

        # Handle degenerate duration (<= 0) — fire immediately
        if self._duration <= 0.0:
            if self._callback is not None:
                self._callback()
            if self._mode == TimerMode.ONCE:
                self._expired = True
            return True

        self._elapsed += dt
        fired = False

        if self._mode == TimerMode.ONCE:
            if self._elapsed >= self._duration:
                self._elapsed = self._duration
                self._expired = True
                if self._callback is not None:
                    self._callback()
                fired = True
        else:
            # REPEAT mode: fire once per complete period, preserve overshoot
            while self._elapsed >= self._duration:
                self._elapsed -= self._duration
                if self._callback is not None:
                    self._callback()
                fired = True

        return fired


class TimerManager:
    """Named registry for multiple Timer instances.

    Manages creation, lookup, and batch advancement of timers.
    Timer names are unique strings; duplicate names replace the prior timer.
    """

    def __init__(self) -> None:
        # Use a dict to maintain insertion order (Python 3.7+) and fast lookup.
        self._timers: dict[str, Timer] = {}

    def create(
        self,
        name: str,
        duration: float,
        mode: TimerMode = TimerMode.ONCE,
        callback: Optional[Callable[[], None]] = None,
    ) -> Timer:
        """Create, register, and start a new timer.

        Args:
            name: Unique identifier for this timer.
            duration: Countdown duration in seconds.
            mode: ONCE or REPEAT.
            callback: Optional expiry callback.

        Returns:
            The created and started Timer instance.
        """
        timer = Timer(duration, mode, callback)
        timer.start()
        self._timers[name] = timer
        return timer

    def remove(self, name: str) -> None:
        """Unregister and discard a timer by name.

        No-op if name is not found. Callback will not fire after removal.

        Args:
            name: Timer name to remove.
        """
        self._timers.pop(name, None)

    def get(self, name: str) -> Optional[Timer]:
        """Look up a registered timer by name.

        Args:
            name: Timer name to look up.

        Returns:
            The Timer instance, or None if not found.
        """
        return self._timers.get(name, None)

    def tick(self, dt: float) -> None:
        """Advance all registered timers by dt seconds.

        Timers are ticked in insertion order. Removing a timer inside a
        callback during tick() takes effect immediately (no further ticks
        for that timer in the current frame).

        Args:
            dt: Delta time in seconds.
        """
        # Snapshot keys so that removals during callbacks don't cause
        # RuntimeError on dict size change — but we skip removed timers.
        names = list(self._timers.keys())
        for name in names:
            timer = self._timers.get(name)
            if timer is not None:
                timer.tick(dt)

    def pause_all(self) -> None:
        """Pause all currently registered timers."""
        for timer in self._timers.values():
            timer.pause()

    def resume_all(self) -> None:
        """Resume all currently registered timers."""
        for timer in self._timers.values():
            timer.resume()

    def clear(self) -> None:
        """Remove and discard all registered timers."""
        self._timers.clear()
