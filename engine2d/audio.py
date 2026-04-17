from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .math import Vec2


@dataclass(frozen=True)
class AudioClip:
    """Immutable descriptor for a loaded audio asset.

    Returned by AudioEngine.load_clip(). Multiple PlaybackHandles may
    reference the same AudioClip concurrently.

    Args:
        id: Unique asset identifier (typically the load path).
        duration: Clip length in seconds.
        channels: Number of audio channels (1=mono, 2=stereo).
        sample_rate: Sample rate in Hz.
    """
    id: str
    duration: float
    channels: int
    sample_rate: int


class PlaybackHandle:
    """Per-instance playback controller for an active sound.

    Returned by AudioEngine.play_sfx() and play_music(). Retain this
    reference to control the specific sound instance.

    Args:
        clip: The AudioClip being played.
        channel: Logical channel ("sfx" or "music").
        volume: Instance volume in [0.0, 1.0].
        loop: Whether the clip loops at its natural end.
        position: World-space position for attenuation, or None for non-positional.
    """

    def __init__(
        self,
        clip: AudioClip,
        channel: str,
        volume: float = 1.0,
        loop: bool = False,
        position: Optional[Vec2] = None,
    ) -> None:
        self._clip = clip
        self._channel = channel
        self._volume = max(0.0, min(1.0, volume))
        self._loop = loop
        self._position = position
        self._is_playing = True
        self._paused = False
        self._elapsed = 0.0

        # Fade state: None = no fade, else (start_vol, end_vol, duration, progress)
        self._fade_start: Optional[float] = None
        self._fade_end: Optional[float] = None
        self._fade_duration: float = 0.0
        self._fade_elapsed: float = 0.0
        self._fade_stop_on_complete = False

        # Fade-in state (used by play_music with fade_in)
        self._fade_in_duration: float = 0.0
        self._fade_in_elapsed: float = 0.0
        self._fade_in_target: float = volume

        # Effective volume computed by AudioEngine each tick
        self._effective_volume: float = volume

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def clip_id(self) -> str:
        """ID of the AudioClip associated with this handle."""
        return self._clip.id

    @property
    def clip(self) -> AudioClip:
        """The AudioClip associated with this handle."""
        return self._clip

    @property
    def channel(self) -> str:
        """Channel type: "sfx" or "music"."""
        return self._channel

    @property
    def volume(self) -> float:
        """Instance volume in [0.0, 1.0]."""
        return self._volume

    @volume.setter
    def volume(self, value: float) -> None:
        """Set instance volume. Clamped to [0.0, 1.0]."""
        self._volume = max(0.0, min(1.0, value))

    @property
    def loop(self) -> bool:
        """True if the clip loops at its natural end."""
        return self._loop

    @property
    def position(self) -> Optional[Vec2]:
        """World-space position for distance attenuation, or None."""
        return self._position

    @position.setter
    def position(self, value: Optional[Vec2]) -> None:
        """Update the world position. None disables positional attenuation."""
        self._position = value

    @property
    def is_playing(self) -> bool:
        """True if this handle is actively producing audio."""
        return self._is_playing

    @property
    def elapsed(self) -> float:
        """Elapsed playback time in seconds."""
        return self._elapsed

    # ------------------------------------------------------------------ #
    # Playback control
    # ------------------------------------------------------------------ #

    def pause(self) -> None:
        """Suspend playback. Preserves elapsed position and fade state."""
        if self._is_playing:
            self._is_playing = False
            self._paused = True

    def resume(self) -> None:
        """Resume playback from the paused position. No-op if not paused."""
        if self._paused:
            self._is_playing = True
            self._paused = False

    def stop(self) -> None:
        """Stop playback immediately. Sets is_playing=False."""
        self._is_playing = False
        self._paused = False

    def fade_out(self, duration: float) -> None:
        """Linearly fade volume to 0 over duration seconds, then stop.

        Args:
            duration: Fade duration in seconds. Must be > 0.
        """
        if duration <= 0.0:
            self.stop()
            return
        self._fade_start = self._volume
        self._fade_end = 0.0
        self._fade_duration = duration
        self._fade_elapsed = 0.0
        self._fade_stop_on_complete = True

    def _set_fade_in(self, duration: float, target_volume: float) -> None:
        """Internal: set up a fade-in from 0 to target_volume over duration."""
        self._fade_in_duration = duration
        self._fade_in_elapsed = 0.0
        self._fade_in_target = target_volume
        if duration > 0.0:
            self._volume = 0.0

    # ------------------------------------------------------------------ #
    # Internal tick
    # ------------------------------------------------------------------ #

    def _tick(self, dt: float) -> None:
        """Advance this handle's internal state by dt seconds."""
        if not self._is_playing:
            return

        # Advance elapsed
        self._elapsed += dt

        # Handle fade-in
        if self._fade_in_duration > 0.0:
            self._fade_in_elapsed += dt
            t = min(1.0, self._fade_in_elapsed / self._fade_in_duration)
            self._volume = t * self._fade_in_target
            if self._fade_in_elapsed >= self._fade_in_duration:
                self._volume = self._fade_in_target
                self._fade_in_duration = 0.0

        # Handle fade-out
        if self._fade_start is not None:
            self._fade_elapsed += dt
            if self._fade_duration > 0.0:
                t = min(1.0, self._fade_elapsed / self._fade_duration)
            else:
                t = 1.0
            assert self._fade_end is not None
            self._volume = self._fade_start + (self._fade_end - self._fade_start) * t
            if self._fade_elapsed >= self._fade_duration:
                self._volume = self._fade_end
                self._fade_start = None
                if self._fade_stop_on_complete:
                    self.stop()

        # Check natural clip end (non-looping)
        if not self._loop and self._clip.duration > 0.0:
            if self._elapsed >= self._clip.duration:
                self.stop()


class AudioEngine:
    """2D audio playback engine with SFX and Music channels.

    Manages clip loading, handle lifecycle, volume hierarchy, and
    positional attenuation. Must be ticked each frame via tick(dt).

    Args:
        max_concurrent_sfx: Maximum number of simultaneously active SFX handles.
        min_distance: Distance at which positional SFX plays at full volume.
        max_distance: Distance at which positional SFX volume reaches zero.
    """

    def __init__(
        self,
        max_concurrent_sfx: int = 32,
        min_distance: float = 0.0,
        max_distance: float = 500.0,
    ) -> None:
        """Initialize an idle audio engine."""
        self._max_concurrent_sfx = max_concurrent_sfx
        self._min_distance = min_distance
        self._max_distance = max_distance

        self._master_volume: float = 1.0
        self._sfx_volume: float = 1.0
        self._music_volume: float = 1.0

        self._listener_position: Vec2 = Vec2.zero()

        # Registered clips keyed by path
        self._clips: dict[str, AudioClip] = {}

        # Active SFX handles (in insertion order for eviction)
        self._sfx_handles: list[PlaybackHandle] = []

        # Active music handle (at most one at a time, excluding crossfade transition)
        self._music_handle: Optional[PlaybackHandle] = None

        # Handle insertion counter (for eviction ordering)
        self._sfx_insert_order: list[tuple[int, PlaybackHandle]] = []
        self._insert_counter: int = 0

    # ------------------------------------------------------------------ #
    # Clip management
    # ------------------------------------------------------------------ #

    def load_clip(self, path: str) -> AudioClip:
        """Load an audio file and return its descriptor.

        Subsequent calls with the same path return the cached descriptor.
        No actual file I/O — creates a mock descriptor.

        Args:
            path: File system path to a WAV or OGG audio file.

        Returns:
            Immutable AudioClip descriptor.
        """
        if path in self._clips:
            return self._clips[path]

        # Mock metadata — no actual file I/O
        clip = AudioClip(
            id=path,
            duration=2.0,       # default mock duration
            channels=2,         # default stereo
            sample_rate=44100,  # default CD quality
        )
        self._clips[path] = clip
        return clip

    # ------------------------------------------------------------------ #
    # Playback
    # ------------------------------------------------------------------ #

    def play_sfx(
        self,
        clip: AudioClip,
        position: Optional[Vec2] = None,
        volume: float = 1.0,
        loop: bool = False,
    ) -> PlaybackHandle:
        """Begin playback of a sound effect.

        If max_concurrent_sfx would be exceeded, the oldest non-looping
        handle is evicted before the new one is created.

        Args:
            clip: The AudioClip to play.
            position: World position for distance attenuation, or None.
            volume: Instance volume in [0.0, 1.0].
            loop: If True, the clip loops at its natural end.

        Returns:
            PlaybackHandle for the new SFX instance.
        """
        # Evict oldest non-looping handle if at capacity
        if len(self._sfx_handles) >= self._max_concurrent_sfx:
            # Find oldest non-looping handle
            for i, h in enumerate(self._sfx_handles):
                if not h.loop:
                    h.stop()
                    self._sfx_handles.pop(i)
                    break

        handle = PlaybackHandle(
            clip=clip,
            channel="sfx",
            volume=volume,
            loop=loop,
            position=position,
        )
        self._sfx_handles.append(handle)
        return handle

    def play_music(
        self,
        clip: AudioClip,
        volume: float = 1.0,
        loop: bool = True,
        fade_in: float = 0.0,
    ) -> PlaybackHandle:
        """Begin playback on the music channel, replacing any active music.

        Any currently active music handle is stopped immediately before
        the new track starts. For smooth transitions, use crossfade_music.

        Args:
            clip: The AudioClip to play.
            volume: Instance volume in [0.0, 1.0].
            loop: If True, the track loops at its natural end.
            fade_in: Duration in seconds to fade from 0 to target volume (0=instant).

        Returns:
            PlaybackHandle for the new music stream.
        """
        if self._music_handle is not None:
            self._music_handle.stop()

        handle = PlaybackHandle(
            clip=clip,
            channel="music",
            volume=volume if fade_in <= 0.0 else 0.0,
            loop=loop,
            position=None,
        )

        if fade_in > 0.0:
            handle._set_fade_in(fade_in, volume)

        self._music_handle = handle
        return handle

    def crossfade_music(self, clip: AudioClip, duration: float) -> PlaybackHandle:
        """Transition to a new music track by fading out the current and fading in the next.

        The outgoing track fades to 0 and the incoming track fades from 0
        concurrently over duration seconds.

        Args:
            clip: The AudioClip for the incoming track.
            duration: Crossfade duration in seconds.

        Returns:
            PlaybackHandle for the incoming track.
        """
        if self._music_handle is not None and self._music_handle.is_playing:
            self._music_handle.fade_out(duration)
            # The outgoing handle will be cleaned up by tick when it stops

        incoming_volume = self._music_volume
        handle = PlaybackHandle(
            clip=clip,
            channel="music",
            volume=0.0,
            loop=True,
            position=None,
        )
        handle._set_fade_in(duration, 1.0)  # fade to full instance volume
        self._music_handle = handle
        return handle

    def stop_all(self) -> None:
        """Immediately stop all active SFX and music handles."""
        for h in self._sfx_handles:
            h.stop()
        self._sfx_handles.clear()
        if self._music_handle is not None:
            self._music_handle.stop()
            self._music_handle = None

    # ------------------------------------------------------------------ #
    # Volume controls
    # ------------------------------------------------------------------ #

    def set_master_volume(self, volume: float) -> None:
        """Set the master volume multiplier applied to all channels.

        Args:
            volume: Volume in [0.0, 1.0].
        """
        self._master_volume = max(0.0, min(1.0, volume))

    def set_sfx_volume(self, volume: float) -> None:
        """Set the SFX channel volume multiplier.

        Args:
            volume: Volume in [0.0, 1.0].
        """
        self._sfx_volume = max(0.0, min(1.0, volume))

    def set_music_volume(self, volume: float) -> None:
        """Set the music channel volume multiplier.

        Args:
            volume: Volume in [0.0, 1.0].
        """
        self._music_volume = max(0.0, min(1.0, volume))

    def set_listener_position(self, position: Vec2) -> None:
        """Update the listener position used for positional SFX attenuation.

        Takes effect on the next tick() call.

        Args:
            position: World-space listener position.
        """
        self._listener_position = position

    # ------------------------------------------------------------------ #
    # Attenuation
    # ------------------------------------------------------------------ #

    def _attenuation(self, handle: PlaybackHandle) -> float:
        """Compute linear distance attenuation factor for a positional handle."""
        if handle.position is None:
            return 1.0
        dx = handle.position.x - self._listener_position.x
        dy = handle.position.y - self._listener_position.y
        dist = math.sqrt(dx * dx + dy * dy)
        if dist <= self._min_distance:
            return 1.0
        if dist >= self._max_distance:
            return 0.0
        span = self._max_distance - self._min_distance
        return 1.0 - (dist - self._min_distance) / span

    def effective_volume(self, handle: PlaybackHandle) -> float:
        """Compute the effective volume for a handle including all hierarchy factors."""
        channel_vol = self._sfx_volume if handle.channel == "sfx" else self._music_volume
        attenuation = self._attenuation(handle)
        return self._master_volume * channel_vol * handle.volume * attenuation

    # ------------------------------------------------------------------ #
    # Tick
    # ------------------------------------------------------------------ #

    def tick(self, dt: float) -> None:
        """Advance all active handles by dt seconds.

        Updates fade states, advances playback positions, removes stopped
        handles, and recomputes positional attenuation.

        Args:
            dt: Delta time in seconds.
        """
        # Tick all SFX handles and remove stopped ones
        still_active: list[PlaybackHandle] = []
        for h in self._sfx_handles:
            if h.is_playing:
                h._tick(dt)
            if h.is_playing:
                h._effective_volume = self.effective_volume(h)
                still_active.append(h)
        self._sfx_handles = still_active

        # Tick music handle
        if self._music_handle is not None:
            if self._music_handle.is_playing:
                self._music_handle._tick(dt)
                self._music_handle._effective_volume = self.effective_volume(self._music_handle)
            if not self._music_handle.is_playing:
                self._music_handle = None

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #

    @property
    def active_sfx_count(self) -> int:
        """Number of currently active SFX handles."""
        return len(self._sfx_handles)

    @property
    def music_handle(self) -> Optional[PlaybackHandle]:
        """Currently active music handle, or None."""
        return self._music_handle

    @property
    def master_volume(self) -> float:
        return self._master_volume

    @property
    def sfx_volume(self) -> float:
        return self._sfx_volume

    @property
    def music_volume(self) -> float:
        return self._music_volume
