"""Tests for engine2d.timer — Timer and TimerManager."""

import pytest

from engine2d.timer import Timer, TimerManager, TimerMode


# ------------------------------------------------------------------ #
# Timer construction and basic state
# ------------------------------------------------------------------ #

def test_timer_initial_state():
    t = Timer(1.0)
    assert t.elapsed == pytest.approx(0.0)
    assert t.duration == pytest.approx(1.0)
    assert t.is_expired is False
    assert t.is_paused is False
    assert t.is_running is False


def test_timer_start_begins_running():
    t = Timer(1.0)
    t.start()
    assert t.is_running is True
    assert t.elapsed == pytest.approx(0.0)
    assert t.is_expired is False


def test_timer_start_idempotent_restart():
    t = Timer(1.0)
    t.start()
    t.tick(0.5)
    assert t.elapsed == pytest.approx(0.5)
    t.start()  # restart
    assert t.elapsed == pytest.approx(0.0)
    assert t.is_expired is False


# ------------------------------------------------------------------ #
# One-shot timer
# ------------------------------------------------------------------ #

def test_timer_once_fires_on_expiry():
    fired = []
    t = Timer(1.0, callback=lambda: fired.append(1))
    t.start()
    result = t.tick(1.0)
    assert result is True
    assert len(fired) == 1
    assert t.is_expired is True


def test_timer_once_fires_callback_synchronously():
    flag = []
    t = Timer(1.0, callback=lambda: flag.append(True))
    t.start()
    t.tick(1.0)
    assert len(flag) == 1  # flag set before tick() returns


def test_timer_once_no_refire_after_expiry():
    fired = []
    t = Timer(1.0, callback=lambda: fired.append(1))
    t.start()
    t.tick(1.0)
    assert len(fired) == 1
    t.tick(1.0)  # second tick after expiry
    assert len(fired) == 1  # still just 1


def test_timer_once_expired_flag_stays():
    t = Timer(1.0)
    t.start()
    t.tick(1.0)
    assert t.is_expired is True
    t.tick(5.0)
    assert t.is_expired is True


def test_timer_once_no_callback_is_valid():
    t = Timer(1.0)
    t.start()
    result = t.tick(1.0)
    assert result is True
    assert t.is_expired is True


# ------------------------------------------------------------------ #
# Repeat timer
# ------------------------------------------------------------------ #

def test_timer_repeat_fires_multiple_times():
    fired = []
    t = Timer(0.5, mode=TimerMode.REPEAT, callback=lambda: fired.append(1))
    t.start()
    result = t.tick(1.5)
    assert result is True
    assert len(fired) == 3


def test_timer_repeat_preserves_overshoot():
    t = Timer(0.5, mode=TimerMode.REPEAT)
    t.start()
    t.tick(1.5)
    # 1.5 = 3 * 0.5, overshoot = 0.0
    assert t.elapsed == pytest.approx(0.0, abs=1e-9)


def test_timer_repeat_overshoot_non_multiple():
    t = Timer(1.0, mode=TimerMode.REPEAT)
    t.start()
    t.tick(3.7)
    # 3.7 / 1.0 = 3 complete periods; overshoot = 0.7
    assert t.elapsed == pytest.approx(0.7, abs=1e-9)


def test_timer_repeat_fires_floor_count():
    # dt = duration * 3.7 => fires 3 times
    fired = []
    t = Timer(1.0, mode=TimerMode.REPEAT, callback=lambda: fired.append(1))
    t.start()
    t.tick(3.7)
    assert len(fired) == 3


def test_timer_repeat_does_not_expire():
    t = Timer(1.0, mode=TimerMode.REPEAT)
    t.start()
    t.tick(5.0)
    assert t.is_expired is False


# ------------------------------------------------------------------ #
# Pause / resume
# ------------------------------------------------------------------ #

def test_timer_pause_halts_accumulation():
    fired = []
    t = Timer(1.0, callback=lambda: fired.append(1))
    t.start()
    t.tick(0.4)
    t.pause()
    t.tick(0.6)  # would complete timer if not paused
    assert len(fired) == 0
    assert t.elapsed == pytest.approx(0.4)


def test_timer_resume_continues_from_paused_elapsed():
    t = Timer(1.0)
    t.start()
    t.tick(0.3)
    t.pause()
    t.resume()
    t.tick(0.3)
    assert t.elapsed == pytest.approx(0.6)


def test_timer_pause_then_resume_fires_correctly():
    fired = []
    t = Timer(1.0, callback=lambda: fired.append(1))
    t.start()
    t.tick(0.5)
    t.pause()
    t.tick(2.0)  # no advancement
    t.resume()
    t.tick(0.5)
    assert len(fired) == 1


def test_timer_is_paused_flag():
    t = Timer(1.0)
    t.start()
    assert t.is_paused is False
    t.pause()
    assert t.is_paused is True
    t.resume()
    assert t.is_paused is False


def test_timer_pause_on_expired_is_noop():
    t = Timer(1.0)
    t.start()
    t.tick(1.0)
    assert t.is_expired is True
    t.pause()
    # pausing expired timer: paused flag is set but expiry unchanged
    assert t.is_expired is True


# ------------------------------------------------------------------ #
# reset
# ------------------------------------------------------------------ #

def test_timer_reset_clears_elapsed_and_expiry():
    t = Timer(1.0)
    t.start()
    t.tick(1.0)
    t.reset()
    assert t.elapsed == pytest.approx(0.0)
    assert t.is_expired is False


def test_timer_reset_does_not_start():
    t = Timer(1.0)
    t.start()
    t.reset()
    assert t.is_running is False


def test_timer_reset_preserves_duration():
    t = Timer(2.5)
    t.start()
    t.reset()
    assert t.duration == pytest.approx(2.5)


def test_timer_reset_then_tick_near_duration_does_not_fire():
    fired = []
    t = Timer(1.0, callback=lambda: fired.append(1))
    t.start()
    t.tick(1.0)
    t.reset()
    t.start()
    t.tick(0.99)
    assert len(fired) == 1  # fired once before reset, not again


# ------------------------------------------------------------------ #
# tick(0.0) is a no-op
# ------------------------------------------------------------------ #

def test_timer_tick_zero_is_noop():
    fired = []
    t = Timer(1.0, callback=lambda: fired.append(1))
    t.start()
    result = t.tick(0.0)
    assert result is False
    assert t.elapsed == pytest.approx(0.0)
    assert len(fired) == 0


# ------------------------------------------------------------------ #
# TimerManager
# ------------------------------------------------------------------ #

def test_timer_manager_create_returns_started_timer():
    m = TimerManager()
    t = m.create("foo", 1.0)
    assert t.is_running is True


def test_timer_manager_tick_advances_all():
    fired = []
    m = TimerManager()
    m.create("a", 0.5, callback=lambda: fired.append("a"))
    m.create("b", 1.0, callback=lambda: fired.append("b"))
    m.tick(0.6)
    assert "a" in fired
    assert "b" not in fired


def test_timer_manager_remove_stops_future_callbacks():
    fired = []
    m = TimerManager()
    m.create("t", 1.0, callback=lambda: fired.append(1))
    m.remove("t")
    m.tick(2.0)
    assert len(fired) == 0


def test_timer_manager_get_returns_timer():
    m = TimerManager()
    t = m.create("x", 1.0)
    assert m.get("x") is t


def test_timer_manager_get_missing_returns_none():
    m = TimerManager()
    assert m.get("missing") is None


def test_timer_manager_duplicate_name_replaces():
    m = TimerManager()
    t1 = m.create("t", 1.0)
    t2 = m.create("t", 2.0)
    assert m.get("t") is t2
    assert t1 is not t2


def test_timer_manager_pause_all():
    m = TimerManager()
    m.create("a", 1.0)
    m.create("b", 1.0)
    m.pause_all()
    assert m.get("a").is_paused is True
    assert m.get("b").is_paused is True


def test_timer_manager_resume_all():
    m = TimerManager()
    m.create("a", 1.0)
    m.create("b", 1.0)
    m.pause_all()
    m.resume_all()
    assert m.get("a").is_paused is False
    assert m.get("b").is_paused is False


def test_timer_manager_pause_all_then_tick_advances_none():
    fired = []
    m = TimerManager()
    m.create("t", 0.5, callback=lambda: fired.append(1))
    m.pause_all()
    m.tick(1.0)
    assert len(fired) == 0


def test_timer_manager_clear():
    m = TimerManager()
    m.create("a", 1.0)
    m.create("b", 1.0)
    m.clear()
    assert m.get("a") is None
    assert m.get("b") is None


def test_timer_manager_remove_mid_frame():
    """Removing a timer inside its own callback should not break tick iteration."""
    m = TimerManager()

    def on_fire():
        m.remove("t")

    m.create("t", 0.5, callback=on_fire)
    # Should not raise
    m.tick(1.0)
    assert m.get("t") is None
