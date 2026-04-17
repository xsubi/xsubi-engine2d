"""Tests for engine2d.audio — UC-MB-029."""
from __future__ import annotations

import math

import pytest

from engine2d.audio import AudioClip, AudioEngine, PlaybackHandle
from engine2d.math import Vec2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_clip(path: str = "test.wav", duration: float = 2.0) -> AudioClip:
    return AudioClip(id=path, duration=duration, channels=2, sample_rate=44100)


def make_engine(**kwargs) -> AudioEngine:
    defaults = dict(max_concurrent_sfx=32, min_distance=0.0, max_distance=500.0)
    defaults.update(kwargs)
    return AudioEngine(**defaults)


# ---------------------------------------------------------------------------
# AudioClip
# ---------------------------------------------------------------------------

def test_audio_clip_immutable():
    clip = make_clip()
    with pytest.raises((AttributeError, TypeError)):
        clip.duration = 5.0  # type: ignore


def test_audio_clip_fields():
    clip = make_clip("sound.ogg", duration=3.5)
    assert clip.id == "sound.ogg"
    assert clip.duration == 3.5
    assert clip.channels == 2
    assert clip.sample_rate == 44100


# ---------------------------------------------------------------------------
# load_clip
# ---------------------------------------------------------------------------

def test_load_clip_returns_descriptor():
    engine = make_engine()
    clip = engine.load_clip("test.wav")
    assert isinstance(clip, AudioClip)
    assert clip.id == "test.wav"


def test_load_clip_caches():
    engine = make_engine()
    c1 = engine.load_clip("test.wav")
    c2 = engine.load_clip("test.wav")
    assert c1 is c2


def test_load_clip_different_paths():
    engine = make_engine()
    c1 = engine.load_clip("a.wav")
    c2 = engine.load_clip("b.wav")
    assert c1 is not c2
    assert c1.id == "a.wav"
    assert c2.id == "b.wav"


# ---------------------------------------------------------------------------
# PlaybackHandle — basic lifecycle
# ---------------------------------------------------------------------------

def test_play_sfx_returns_playing_handle():
    engine = make_engine()
    clip = make_clip()
    handle = engine.play_sfx(clip)
    assert handle.is_playing


def test_stop_sets_not_playing():
    engine = make_engine()
    clip = make_clip()
    handle = engine.play_sfx(clip)
    handle.stop()
    assert not handle.is_playing


def test_pause_and_resume():
    engine = make_engine()
    clip = make_clip()
    handle = engine.play_sfx(clip)
    handle.pause()
    assert not handle.is_playing
    handle.resume()
    assert handle.is_playing


def test_resume_noop_when_not_paused():
    engine = make_engine()
    clip = make_clip()
    handle = engine.play_sfx(clip)
    handle.resume()  # not paused, should be no-op
    assert handle.is_playing


def test_volume_property():
    engine = make_engine()
    clip = make_clip()
    handle = engine.play_sfx(clip, volume=0.5)
    assert handle.volume == pytest.approx(0.5)


def test_volume_setter_clamps():
    engine = make_engine()
    clip = make_clip()
    handle = engine.play_sfx(clip)
    handle.volume = 2.0
    assert handle.volume <= 1.0
    handle.volume = -1.0
    assert handle.volume >= 0.0


def test_channel_sfx():
    engine = make_engine()
    clip = make_clip()
    handle = engine.play_sfx(clip)
    assert handle.channel == "sfx"


def test_channel_music():
    engine = make_engine()
    clip = make_clip()
    handle = engine.play_music(clip)
    assert handle.channel == "music"


def test_loop_property():
    engine = make_engine()
    clip = make_clip()
    h = engine.play_sfx(clip, loop=True)
    assert h.loop is True


def test_position_property():
    engine = make_engine()
    clip = make_clip()
    pos = Vec2(10, 20)
    h = engine.play_sfx(clip, position=pos)
    assert h.position == pos


def test_position_setter():
    engine = make_engine()
    clip = make_clip()
    h = engine.play_sfx(clip)
    h.position = Vec2(5, 5)
    assert h.position == Vec2(5, 5)


# ---------------------------------------------------------------------------
# Tick — handle lifecycle
# ---------------------------------------------------------------------------

def test_tick_removes_stopped_handle():
    engine = make_engine()
    clip = make_clip(duration=0.5)
    handle = engine.play_sfx(clip)
    handle.stop()
    engine.tick(0.1)
    assert engine.active_sfx_count == 0


def test_non_looping_sfx_stops_after_duration():
    engine = make_engine()
    clip = make_clip(duration=0.5)
    handle = engine.play_sfx(clip, loop=False)
    engine.tick(0.6)
    assert not handle.is_playing
    assert engine.active_sfx_count == 0


def test_looping_sfx_still_playing_after_duration():
    engine = make_engine()
    clip = make_clip(duration=0.5)
    handle = engine.play_sfx(clip, loop=True)
    engine.tick(1.0)  # past one full cycle
    assert handle.is_playing


def test_tick_zero_no_effect_on_playing():
    engine = make_engine()
    clip = make_clip(duration=10.0)
    handle = engine.play_sfx(clip)
    engine.tick(0.0)
    assert handle.is_playing


# ---------------------------------------------------------------------------
# Volume hierarchy
# ---------------------------------------------------------------------------

def test_set_master_volume():
    engine = make_engine()
    engine.set_master_volume(0.5)
    assert engine.master_volume == pytest.approx(0.5)


def test_set_sfx_volume():
    engine = make_engine()
    engine.set_sfx_volume(0.7)
    assert engine.sfx_volume == pytest.approx(0.7)


def test_set_music_volume():
    engine = make_engine()
    engine.set_music_volume(0.3)
    assert engine.music_volume == pytest.approx(0.3)


def test_effective_volume_uses_hierarchy():
    engine = make_engine()
    engine.set_master_volume(0.5)
    engine.set_sfx_volume(0.8)
    clip = make_clip()
    handle = engine.play_sfx(clip, volume=1.0)
    ev = engine.effective_volume(handle)
    assert ev == pytest.approx(0.5 * 0.8 * 1.0, abs=1e-6)


def test_master_volume_zero_silences_all():
    engine = make_engine()
    engine.set_master_volume(0.0)
    clip = make_clip()
    handle = engine.play_sfx(clip, volume=1.0)
    assert engine.effective_volume(handle) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Positional attenuation
# ---------------------------------------------------------------------------

def test_at_listener_position_full_volume():
    engine = make_engine(min_distance=0.0, max_distance=500.0)
    engine.set_listener_position(Vec2(0, 0))
    clip = make_clip()
    handle = engine.play_sfx(clip, position=Vec2(0, 0), volume=1.0)
    ev = engine.effective_volume(handle)
    assert ev == pytest.approx(1.0, abs=1e-6)


def test_at_max_distance_zero_volume():
    engine = make_engine(min_distance=0.0, max_distance=500.0)
    engine.set_listener_position(Vec2(0, 0))
    clip = make_clip()
    handle = engine.play_sfx(clip, position=Vec2(500, 0), volume=1.0)
    ev = engine.effective_volume(handle)
    assert ev <= 0.01


def test_nonpositional_sfx_full_attenuation():
    engine = make_engine(min_distance=0.0, max_distance=500.0)
    engine.set_listener_position(Vec2(0, 0))
    clip = make_clip()
    handle = engine.play_sfx(clip, position=None, volume=1.0)  # no position
    ev = engine.effective_volume(handle)
    assert ev == pytest.approx(1.0, abs=1e-6)  # no attenuation


def test_midpoint_attenuation():
    engine = make_engine(min_distance=0.0, max_distance=100.0)
    engine.set_listener_position(Vec2(0, 0))
    clip = make_clip()
    handle = engine.play_sfx(clip, position=Vec2(50, 0), volume=1.0)
    ev = engine.effective_volume(handle)
    assert ev == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# play_music
# ---------------------------------------------------------------------------

def test_play_music_stops_previous():
    engine = make_engine()
    clip1 = make_clip("music1.ogg")
    clip2 = make_clip("music2.ogg")
    h1 = engine.play_music(clip1)
    h2 = engine.play_music(clip2)
    assert not h1.is_playing
    assert h2.is_playing
    assert engine.music_handle is h2


def test_play_music_exactly_one_active():
    engine = make_engine()
    clip1 = make_clip("a.ogg")
    clip2 = make_clip("b.ogg")
    engine.play_music(clip1)
    engine.play_music(clip2)
    # Only one music handle
    assert engine.music_handle is not None
    assert engine.music_handle.clip_id == "b.ogg"


def test_play_music_fade_in():
    engine = make_engine()
    clip = make_clip(duration=10.0)
    handle = engine.play_music(clip, volume=1.0, fade_in=1.0)
    # Initially volume should be near 0
    assert handle.volume < 0.1
    engine.tick(1.0)
    # After fade_in duration, should be at target
    assert handle.volume == pytest.approx(1.0, abs=0.05)


# ---------------------------------------------------------------------------
# crossfade_music
# ---------------------------------------------------------------------------

def test_crossfade_incoming_starts_fading_in():
    engine = make_engine()
    clip1 = make_clip("m1.ogg", duration=10.0)
    clip2 = make_clip("m2.ogg", duration=10.0)
    engine.play_music(clip1)
    incoming = engine.crossfade_music(clip2, duration=2.0)
    # Incoming starts at low volume
    assert incoming.volume < 0.1


def test_crossfade_outgoing_fades_out():
    engine = make_engine()
    clip1 = make_clip("m1.ogg", duration=10.0)
    clip2 = make_clip("m2.ogg", duration=10.0)
    outgoing = engine.play_music(clip1)
    engine.crossfade_music(clip2, duration=1.0)
    # Outgoing should be in a fade-out state
    assert outgoing._fade_stop_on_complete


# ---------------------------------------------------------------------------
# stop_all
# ---------------------------------------------------------------------------

def test_stop_all_halts_everything():
    engine = make_engine()
    clip = make_clip(duration=10.0)
    h1 = engine.play_sfx(clip)
    h2 = engine.play_sfx(clip)
    engine.play_music(clip)
    engine.stop_all()
    assert not h1.is_playing
    assert not h2.is_playing
    assert engine.active_sfx_count == 0
    assert engine.music_handle is None


# ---------------------------------------------------------------------------
# max_concurrent_sfx eviction
# ---------------------------------------------------------------------------

def test_max_concurrent_sfx_evicts_oldest_nonlooping():
    engine = make_engine(max_concurrent_sfx=3)
    clip = make_clip(duration=100.0)

    h1 = engine.play_sfx(clip, loop=False)
    h2 = engine.play_sfx(clip, loop=False)
    h3 = engine.play_sfx(clip, loop=False)
    assert engine.active_sfx_count == 3

    h4 = engine.play_sfx(clip, loop=False)
    # h1 (oldest non-looping) should have been evicted
    assert not h1.is_playing
    assert engine.active_sfx_count == 3


def test_max_concurrent_sfx_protects_looping():
    engine = make_engine(max_concurrent_sfx=2)
    clip = make_clip(duration=100.0)

    h1 = engine.play_sfx(clip, loop=True)   # looping — protected
    h2 = engine.play_sfx(clip, loop=False)  # non-looping — evictable

    h3 = engine.play_sfx(clip, loop=False)  # should evict h2, not h1
    assert h1.is_playing
    assert not h2.is_playing
    assert engine.active_sfx_count == 2


# ---------------------------------------------------------------------------
# fade_out
# ---------------------------------------------------------------------------

def test_fade_out_stops_handle():
    engine = make_engine()
    clip = make_clip(duration=10.0)
    handle = engine.play_sfx(clip, volume=1.0)
    handle.fade_out(1.0)
    engine.tick(1.0)
    # After 1 second fade, handle should be stopped
    assert not handle.is_playing


def test_fade_out_zero_duration_stops_immediately():
    engine = make_engine()
    clip = make_clip(duration=10.0)
    handle = engine.play_sfx(clip)
    handle.fade_out(0.0)
    assert not handle.is_playing


# ---------------------------------------------------------------------------
# Listener position
# ---------------------------------------------------------------------------

def test_set_listener_position():
    engine = make_engine()
    engine.set_listener_position(Vec2(100, 200))
    clip = make_clip()
    handle = engine.play_sfx(clip, position=Vec2(100, 200))
    # At same position as listener, should be full volume
    ev = engine.effective_volume(handle)
    assert ev == pytest.approx(1.0, abs=1e-6)
