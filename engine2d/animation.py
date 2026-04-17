from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from .sprite import Sprite, TextureRegion


class LoopMode(Enum):
    """Playback behavior when the animation reaches its last frame."""

    ONCE = auto()       # Stop on the last frame.
    LOOP = auto()       # Wrap back to frame 0.
    PING_PONG = auto()  # Reverse direction at each end.


@dataclass
class AnimationClip:
    """Sequence of TextureRegion frames played at a fixed frame rate.

    Attributes:
        name:       Unique identifier for lookup in AnimationController.
        frames:     Ordered list of TextureRegion frames.
        fps:        Frames per second.  0 = frozen (never advances).
        loop_mode:  Playback behavior at clip boundaries.
    """

    name: str
    frames: list[TextureRegion]
    fps: float = 12.0
    loop_mode: LoopMode = LoopMode.LOOP

    @property
    def frame_duration(self) -> float:
        """Seconds per frame.  Returns infinity when fps is zero."""
        return (1.0 / self.fps) if self.fps > 0.0 else float("inf")

    @property
    def frame_count(self) -> int:
        return len(self.frames)


@dataclass
class AnimationPlayer:
    """Drives a single AnimationClip on a target Sprite.

    Call tick(dt) each engine frame.  The player writes sprite.texture_region
    whenever the frame index advances.

    Attributes:
        sprite:           Target Sprite whose texture_region is driven.
        current_clip:     Active AnimationClip, or None if stopped.
        current_frame:    Current frame index within the active clip.
        is_playing:       True when actively advancing frames.
        accumulated_time: Seconds accumulated toward the next frame advance.
    """

    sprite: Sprite
    current_clip: Optional[AnimationClip] = field(default=None, init=True)
    current_frame: int = 0
    is_playing: bool = False
    accumulated_time: float = 0.0
    _direction: int = field(default=1, init=False, repr=False)  # +1 forward, -1 reverse

    def play(self, clip: AnimationClip, reset: bool = True) -> None:
        """Begin playback of the given clip.

        Args:
            clip:  AnimationClip to play.
            reset: If True, restart from frame 0 (default).  If False, resume
                   from the current frame if the same clip is already active.
        """
        if reset or self.current_clip is not clip:
            self.current_clip = clip
            self.current_frame = 0
            self.accumulated_time = 0.0
            self._direction = 1
        self.is_playing = True
        self._sync_sprite()

    def pause(self) -> None:
        """Halt frame advancement without resetting position."""
        self.is_playing = False

    def stop(self) -> None:
        """Stop playback and reset to frame 0."""
        self.is_playing = False
        self.current_frame = 0
        self.accumulated_time = 0.0
        self._direction = 1
        self._sync_sprite()

    def tick(self, dt: float) -> None:
        """Advance the animation by dt seconds.

        Updates current_frame and writes to sprite.texture_region when the
        frame index changes.  Handles LOOP, ONCE, and PING_PONG boundary logic.

        Args:
            dt: Elapsed seconds since last call.  Negative values are ignored.
        """
        if not self.is_playing or self.current_clip is None:
            return
        if dt <= 0.0:
            return
        clip = self.current_clip
        if clip.fps <= 0.0 or clip.frame_count == 0:
            return

        self.accumulated_time += dt
        frame_dur = clip.frame_duration
        max_advances = clip.frame_count * 2  # bound catch-up iterations

        advances = 0
        while self.accumulated_time >= frame_dur and advances < max_advances:
            self.accumulated_time -= frame_dur
            advances += 1
            self._advance_frame(clip)
            if not self.is_playing:
                break

        self._sync_sprite()

    def _advance_frame(self, clip: AnimationClip) -> None:
        """Move to the next frame according to loop mode."""
        next_frame = self.current_frame + self._direction

        if clip.loop_mode == LoopMode.LOOP:
            self.current_frame = next_frame % clip.frame_count

        elif clip.loop_mode == LoopMode.ONCE:
            if next_frame >= clip.frame_count:
                self.current_frame = clip.frame_count - 1
                self.is_playing = False
            else:
                self.current_frame = next_frame

        elif clip.loop_mode == LoopMode.PING_PONG:
            if next_frame >= clip.frame_count:
                self._direction = -1
                self.current_frame = clip.frame_count - 2 if clip.frame_count > 1 else 0
            elif next_frame < 0:
                self._direction = 1
                self.current_frame = 1 if clip.frame_count > 1 else 0
            else:
                self.current_frame = next_frame

    def _sync_sprite(self) -> None:
        """Write current frame's TextureRegion to the target Sprite."""
        clip = self.current_clip
        if clip is not None and clip.frame_count > 0:
            idx = max(0, min(self.current_frame, clip.frame_count - 1))
            self.sprite.texture_region = clip.frames[idx]


class AnimationController:
    """Manages a named library of AnimationClips for a single entity.

    Provides named transitions between clips.  Acts as the primary API for
    game-logic code that drives animation via state names rather than clip
    object references.

    Args:
        sprite: Target Sprite shared by all clips under this controller.
    """

    def __init__(self, sprite: Sprite) -> None:
        self._sprite = sprite
        self._clips: dict[str, AnimationClip] = {}
        self._player = AnimationPlayer(sprite=sprite)

    # ------------------------------------------------------------------ #
    # Clip library management
    # ------------------------------------------------------------------ #

    def add_clip(self, clip: AnimationClip) -> None:
        """Register a clip under its name.  Replaces any existing clip with the same name."""
        self._clips[clip.name] = clip

    def remove_clip(self, name: str) -> None:
        """Remove a clip by name.  Stops playback if the clip is currently active."""
        if self._player.current_clip is not None and self._player.current_clip.name == name:
            self._player.stop()
            self._player.current_clip = None
        self._clips.pop(name, None)

    def has_clip(self, name: str) -> bool:
        """Return True if a clip with the given name is registered."""
        return name in self._clips

    # ------------------------------------------------------------------ #
    # Playback control
    # ------------------------------------------------------------------ #

    def transition_to(self, clip_name: str, reset_on_same: bool = False) -> None:
        """Switch playback to the named clip.

        Args:
            clip_name:     Name of the target clip (must be registered).
            reset_on_same: If False (default) and the clip is already active,
                           this call is a no-op.  Set True to restart.

        Raises:
            KeyError: If clip_name is not registered.
        """
        clip = self._clips[clip_name]
        already_active = (
            self._player.current_clip is not None
            and self._player.current_clip.name == clip_name
        )
        if already_active and not reset_on_same:
            return
        self._player.play(clip, reset=True)

    def play(self, clip_name: str) -> None:
        """Start playback of the named clip, resetting from frame 0."""
        self.transition_to(clip_name, reset_on_same=True)

    def pause(self) -> None:
        """Pause the active clip."""
        self._player.pause()

    def stop(self) -> None:
        """Stop and reset the active clip."""
        self._player.stop()

    def tick(self, dt: float) -> None:
        """Advance the active clip by dt seconds.  Call once per engine frame."""
        self._player.tick(dt)

    # ------------------------------------------------------------------ #
    # State queries
    # ------------------------------------------------------------------ #

    @property
    def is_playing(self) -> bool:
        return self._player.is_playing

    @property
    def current_frame(self) -> int:
        return self._player.current_frame

    def get_current_clip(self) -> Optional[AnimationClip]:
        """Return the currently active clip, or None."""
        return self._player.current_clip

    @property
    def current_clip_name(self) -> Optional[str]:
        """Return the name of the active clip, or None."""
        clip = self._player.current_clip
        return clip.name if clip is not None else None
