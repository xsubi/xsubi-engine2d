"""xsubi-engine2d — Game-agnostic 2D engine primitives."""

__version__ = "0.1.0"

from .math import Rect, Vec2, Vec2i
from .color import Color
from .sprite import Sprite, TextureRegion
from .animation import AnimationClip, AnimationController, AnimationPlayer, LoopMode
from .tilemap import TileDef, TileRegistry, Tilemap
from .particles import EmitterConfig, Particle, ParticleEmitter
from .collision import (
    AABBShape,
    CircleShape,
    Collider,
    CollisionWorld,
    ContactManifold,
    PointShape,
    ShapeType,
)
from .pathfinder import HeuristicType, PathGrid, PathRequest, PathResult, Pathfinder
from .input import (
    GamepadAxisCode,
    GamepadAxisEvent,
    GamepadButtonCode,
    GamepadButtonEvent,
    InputAction,
    InputEvent,
    InputMap,
    InputSystem,
    KeyCode,
    KeyEvent,
    MouseButtonCode,
    MouseButtonEvent,
    MouseMoveEvent,
    MouseScrollEvent,
)
from .timer import Timer, TimerManager, TimerMode
from .state_machine import State, StateMachine, Transition, TransitionRecord
from .audio import AudioClip, AudioEngine, PlaybackHandle
from .camera import Camera2D, ShakeState
from .compositor import Layer, LayerCompositor
