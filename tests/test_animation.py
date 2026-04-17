"""Tests for engine2d.animation — UC-MB-021."""
from __future__ import annotations

import pytest

from engine2d.animation import AnimationClip, AnimationController, AnimationPlayer, LoopMode
from engine2d.math import Vec2
from engine2d.sprite import Sprite, TextureRegion


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_region(idx: int) -> TextureRegion:
    return TextureRegion(texture_id=f"atlas_{idx}", x=idx * 16, y=0, w=16, h=16)


def make_frames(n: int) -> list[TextureRegion]:
    return [make_region(i) for i in range(n)]


def make_sprite() -> Sprite:
    return Sprite(texture_region=make_region(0), position=Vec2.zero())


def make_clip(name: str, n_frames: int = 4, fps: float = 4.0, loop_mode: LoopMode = LoopMode.LOOP) -> AnimationClip:
    return AnimationClip(name=name, frames=make_frames(n_frames), fps=fps, loop_mode=loop_mode)


# ---------------------------------------------------------------------------
# AnimationClip properties
# ---------------------------------------------------------------------------

def test_frame_duration():
    clip = make_clip("idle", fps=4.0)
    assert abs(clip.frame_duration - 0.25) < 1e-9


def test_frame_duration_zero_fps_is_inf():
    clip = AnimationClip(name="frozen", frames=make_frames(3), fps=0.0)
    assert clip.frame_duration == float("inf")


def test_frame_count():
    clip = make_clip("run", n_frames=8)
    assert clip.frame_count == 8


# ---------------------------------------------------------------------------
# AnimationPlayer — basic playback
# ---------------------------------------------------------------------------

def test_play_sets_is_playing():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle")
    player.play(clip)
    assert player.is_playing


def test_play_resets_frame_and_time():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle")
    player.play(clip)
    player.tick(0.5)
    player.play(clip, reset=True)
    assert player.current_frame == 0
    assert player.accumulated_time == 0.0


def test_tick_advances_frame_at_fps4():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle", fps=4.0)
    player.play(clip)
    player.tick(0.25)
    assert player.current_frame == 1


def test_tick_does_not_advance_below_frame_duration():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle", fps=4.0)
    player.play(clip)
    player.tick(0.12)
    assert player.current_frame == 0


def test_tick_zero_never_advances():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle", fps=4.0)
    player.play(clip)
    player.tick(0.0)
    assert player.current_frame == 0


def test_tick_catchup_multiple_frames():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle", n_frames=4, fps=4.0)
    player.play(clip)
    player.tick(1.0)  # 1.0s / 0.25s = 4 frames → wraps to 0 in LOOP
    assert player.current_frame == 0


def test_sprite_texture_region_updated():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle", n_frames=4, fps=4.0)
    player.play(clip)
    player.tick(0.25)
    assert sprite.texture_region is clip.frames[1]


def test_sprite_sync_on_play():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle", n_frames=4, fps=4.0)
    player.play(clip)
    assert sprite.texture_region is clip.frames[0]


# ---------------------------------------------------------------------------
# AnimationPlayer — LOOP mode
# ---------------------------------------------------------------------------

def test_loop_wraps_at_last_frame():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle", n_frames=4, fps=4.0, loop_mode=LoopMode.LOOP)
    player.play(clip)
    player.tick(1.0)  # full loop
    assert player.current_frame == 0
    assert player.is_playing


# ---------------------------------------------------------------------------
# AnimationPlayer — ONCE mode
# ---------------------------------------------------------------------------

def test_once_stops_on_last_frame():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = AnimationClip(name="once", frames=make_frames(4), fps=4.0, loop_mode=LoopMode.ONCE)
    player.play(clip)
    player.tick(10.0)  # far past end
    assert not player.is_playing
    assert player.current_frame == clip.frame_count - 1


def test_once_last_frame_texture_preserved():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = AnimationClip(name="once", frames=make_frames(4), fps=4.0, loop_mode=LoopMode.ONCE)
    player.play(clip)
    player.tick(10.0)
    assert sprite.texture_region is clip.frames[-1]


# ---------------------------------------------------------------------------
# AnimationPlayer — PING_PONG mode
# ---------------------------------------------------------------------------

def test_ping_pong_forward_then_reverse():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = AnimationClip(name="pp", frames=make_frames(4), fps=4.0, loop_mode=LoopMode.PING_PONG)
    player.play(clip)

    frames_seen = [player.current_frame]
    for _ in range(8):
        player.tick(0.25)
        frames_seen.append(player.current_frame)

    # Forward: 0,1,2,3 then reverse: 2,1,0 then forward: 1,2
    assert frames_seen[0] == 0
    assert frames_seen[1] == 1
    assert frames_seen[2] == 2
    assert frames_seen[3] == 3
    # After hitting end, reverses: next frame should be 2
    assert frames_seen[4] == 2
    assert frames_seen[5] == 1
    assert frames_seen[6] == 0
    # After hitting start, forward again: should be 1
    assert frames_seen[7] == 1


def test_ping_pong_stays_playing():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = AnimationClip(name="pp", frames=make_frames(4), fps=4.0, loop_mode=LoopMode.PING_PONG)
    player.play(clip)
    player.tick(10.0)
    assert player.is_playing


# ---------------------------------------------------------------------------
# AnimationPlayer — fps=0 frozen
# ---------------------------------------------------------------------------

def test_fps_zero_never_advances():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = AnimationClip(name="frozen", frames=make_frames(4), fps=0.0)
    player.play(clip)
    player.tick(1000.0)
    assert player.current_frame == 0


# ---------------------------------------------------------------------------
# AnimationPlayer — pause / stop
# ---------------------------------------------------------------------------

def test_pause_halts_advancement():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle", fps=4.0)
    player.play(clip)
    player.pause()
    player.tick(0.5)
    assert player.current_frame == 0
    assert not player.is_playing


def test_stop_resets_state():
    sprite = make_sprite()
    player = AnimationPlayer(sprite=sprite)
    clip = make_clip("idle", fps=4.0)
    player.play(clip)
    player.tick(0.5)
    player.stop()
    assert player.current_frame == 0
    assert not player.is_playing
    assert player.accumulated_time == 0.0


# ---------------------------------------------------------------------------
# AnimationController
# ---------------------------------------------------------------------------

def test_controller_add_and_has_clip():
    sprite = make_sprite()
    ctrl = AnimationController(sprite=sprite)
    clip = make_clip("idle")
    ctrl.add_clip(clip)
    assert ctrl.has_clip("idle")


def test_controller_transition_to():
    sprite = make_sprite()
    ctrl = AnimationController(sprite=sprite)
    clip = make_clip("idle")
    ctrl.add_clip(clip)
    ctrl.transition_to("idle")
    assert ctrl.is_playing
    assert ctrl.current_clip_name == "idle"


def test_controller_transition_to_same_noop():
    sprite = make_sprite()
    ctrl = AnimationController(sprite=sprite)
    clip = make_clip("idle", fps=4.0)
    ctrl.add_clip(clip)
    ctrl.transition_to("idle")
    ctrl.tick(0.25)  # advance to frame 1
    frame_before = ctrl.current_frame
    ctrl.transition_to("idle", reset_on_same=False)  # should be no-op
    assert ctrl.current_frame == frame_before


def test_controller_transition_resets_on_new_clip():
    sprite = make_sprite()
    ctrl = AnimationController(sprite=sprite)
    clip_a = make_clip("idle", fps=4.0)
    clip_b = make_clip("run", fps=8.0)
    ctrl.add_clip(clip_a)
    ctrl.add_clip(clip_b)
    ctrl.transition_to("idle")
    ctrl.tick(0.5)
    ctrl.transition_to("run")
    assert ctrl.current_frame == 0


def test_controller_remove_active_clip_stops_playback():
    sprite = make_sprite()
    ctrl = AnimationController(sprite=sprite)
    clip = make_clip("idle")
    ctrl.add_clip(clip)
    ctrl.transition_to("idle")
    ctrl.remove_clip("idle")
    assert not ctrl.is_playing
    assert ctrl.get_current_clip() is None
    assert not ctrl.has_clip("idle")


def test_controller_unknown_transition_raises():
    sprite = make_sprite()
    ctrl = AnimationController(sprite=sprite)
    with pytest.raises(KeyError):
        ctrl.transition_to("nonexistent")


def test_controller_tick_advances():
    sprite = make_sprite()
    ctrl = AnimationController(sprite=sprite)
    clip = make_clip("idle", fps=4.0)
    ctrl.add_clip(clip)
    ctrl.transition_to("idle")
    ctrl.tick(0.25)
    assert ctrl.current_frame == 1


def test_controller_duplicate_clip_replaces():
    sprite = make_sprite()
    ctrl = AnimationController(sprite=sprite)
    clip_a = AnimationClip(name="idle", frames=make_frames(4), fps=4.0)
    clip_b = AnimationClip(name="idle", frames=make_frames(8), fps=8.0)
    ctrl.add_clip(clip_a)
    ctrl.add_clip(clip_b)
    ctrl.transition_to("idle")
    assert ctrl.get_current_clip() is clip_b
