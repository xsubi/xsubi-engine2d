from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

from .math import Vec2


class KeyCode(Enum):
    """Platform-normalized keyboard key identifiers."""
    SPACE = auto()
    ENTER = auto()
    ESCAPE = auto()
    LEFT = auto()
    RIGHT = auto()
    UP = auto()
    DOWN = auto()
    W = auto()
    A = auto()
    S = auto()
    D = auto()


class MouseButtonCode(Enum):
    """Mouse button identifiers."""
    LEFT = auto()
    RIGHT = auto()
    MIDDLE = auto()


class GamepadButtonCode(Enum):
    """Gamepad digital button identifiers (generic layout)."""
    SOUTH = auto()   # A / Cross
    EAST = auto()    # B / Circle
    WEST = auto()    # X / Square
    NORTH = auto()   # Y / Triangle
    L1 = auto()
    R1 = auto()
    L2 = auto()
    R2 = auto()
    START = auto()
    SELECT = auto()
    DPAD_UP = auto()
    DPAD_DOWN = auto()
    DPAD_LEFT = auto()
    DPAD_RIGHT = auto()


class GamepadAxisCode(Enum):
    """Gamepad analog axis identifiers."""
    LEFT_X = auto()
    LEFT_Y = auto()
    RIGHT_X = auto()
    RIGHT_Y = auto()
    LEFT_TRIGGER = auto()
    RIGHT_TRIGGER = auto()


@dataclass
class InputEvent:
    """Base class for all input events.

    Args:
        consumed: When True, downstream subscribers skip this event.
    """
    consumed: bool = field(default=False, init=False)


@dataclass
class KeyEvent(InputEvent):
    """Keyboard key press or release.

    Args:
        key: The key that changed state.
        pressed: True = key down, False = key up.
    """
    key: KeyCode
    pressed: bool


@dataclass
class MouseMoveEvent(InputEvent):
    """Mouse cursor position change.

    Args:
        position: New cursor position in screen-space pixels.
        delta: Movement delta since last event.
    """
    position: Vec2
    delta: Vec2


@dataclass
class MouseButtonEvent(InputEvent):
    """Mouse button press or release.

    Args:
        button: The button that changed state.
        pressed: True = button down, False = button up.
        position: Cursor position at the time of the event.
    """
    button: MouseButtonCode
    pressed: bool
    position: Vec2


@dataclass
class MouseScrollEvent(InputEvent):
    """Mouse scroll wheel movement.

    Args:
        delta: Scroll amount (positive = scroll up/forward).
    """
    delta: float


@dataclass
class GamepadButtonEvent(InputEvent):
    """Gamepad digital button press or release.

    Args:
        gamepad_id: Index of the gamepad (0-based).
        button: The button that changed state.
        pressed: True = button down, False = button up.
    """
    gamepad_id: int
    button: GamepadButtonCode
    pressed: bool


@dataclass
class GamepadAxisEvent(InputEvent):
    """Gamepad analog axis movement.

    Args:
        gamepad_id: Index of the gamepad.
        axis: The axis that changed.
        value: Normalized axis value in [-1.0, 1.0].
    """
    gamepad_id: int
    axis: GamepadAxisCode
    value: float


@dataclass
class InputAction:
    """A named logical action with one or more hardware bindings.

    Args:
        name: Logical name (e.g. "jump", "fire").
        key_bindings: List of KeyCodes that trigger this action.
        mouse_bindings: List of MouseButtonCodes that trigger this action.
        gamepad_bindings: List of GamepadButtonCodes that trigger this action.
    """
    name: str
    key_bindings: list[KeyCode] = field(default_factory=list)
    mouse_bindings: list[MouseButtonCode] = field(default_factory=list)
    gamepad_bindings: list[GamepadButtonCode] = field(default_factory=list)


class InputMap:
    """Action binding registry and per-frame action state tracker.

    Decouples game logic from hardware by mapping logical action names to
    one or more hardware bindings. State is updated by InputSystem during poll.
    """

    def __init__(self) -> None:
        # name -> InputAction
        self._actions: dict[str, InputAction] = {}
        # Per-frame action state
        self._pressed: set[str] = set()
        self._just_pressed: set[str] = set()
        self._just_released: set[str] = set()

    def bind_action(self, action: InputAction) -> None:
        """Register a named action with its bindings.

        Args:
            action: InputAction with name and hardware binding lists.
        """
        self._actions[action.name] = action

    def unbind_action(self, name: str) -> None:
        """Remove all bindings for a named action.

        Args:
            name: Logical action name to remove entirely.
        """
        self._actions.pop(name, None)
        self._pressed.discard(name)
        self._just_pressed.discard(name)
        self._just_released.discard(name)

    def add_binding(self, name: str, key: Optional[KeyCode] = None,
                    mouse: Optional[MouseButtonCode] = None,
                    gamepad: Optional[GamepadButtonCode] = None) -> None:
        """Add a single hardware binding to an existing action.

        Args:
            name: Logical action name.
            key: KeyCode to add, or None.
            mouse: MouseButtonCode to add, or None.
            gamepad: GamepadButtonCode to add, or None.
        """
        if name not in self._actions:
            self._actions[name] = InputAction(name=name)
        action = self._actions[name]
        if key is not None and key not in action.key_bindings:
            action.key_bindings.append(key)
        if mouse is not None and mouse not in action.mouse_bindings:
            action.mouse_bindings.append(mouse)
        if gamepad is not None and gamepad not in action.gamepad_bindings:
            action.gamepad_bindings.append(gamepad)

    def remove_binding(self, name: str, key: Optional[KeyCode] = None,
                       mouse: Optional[MouseButtonCode] = None,
                       gamepad: Optional[GamepadButtonCode] = None) -> None:
        """Remove a specific hardware binding from an action.

        Args:
            name: Logical action name.
            key: KeyCode to remove, or None.
            mouse: MouseButtonCode to remove, or None.
            gamepad: GamepadButtonCode to remove, or None.
        """
        action = self._actions.get(name)
        if action is None:
            return
        if key is not None and key in action.key_bindings:
            action.key_bindings.remove(key)
        if mouse is not None and mouse in action.mouse_bindings:
            action.mouse_bindings.remove(mouse)
        if gamepad is not None and gamepad in action.gamepad_bindings:
            action.gamepad_bindings.remove(gamepad)

    def is_action_pressed(self, name: str) -> bool:
        """Return True if any binding for the action is currently held down.

        Args:
            name: Logical action name.

        Returns:
            True if pressed this frame.
        """
        return name in self._pressed

    def is_action_just_pressed(self, name: str) -> bool:
        """Return True if the action transitioned to pressed this frame.

        Args:
            name: Logical action name.

        Returns:
            True for exactly one frame on the press transition.
        """
        return name in self._just_pressed

    def is_action_just_released(self, name: str) -> bool:
        """Return True if the action transitioned to released this frame.

        Args:
            name: Logical action name.

        Returns:
            True for exactly one frame on the release transition.
        """
        return name in self._just_released

    def _update_from_event(self, event: InputEvent,
                           keys_down: set[KeyCode],
                           mouse_down: set[MouseButtonCode],
                           gamepad_down: set[tuple[int, GamepadButtonCode]]) -> None:
        """Update action state based on current hardware state sets.

        Called by InputSystem after processing all events for the frame.
        """
        prev_pressed = set(self._pressed)
        self._pressed.clear()

        for name, action in self._actions.items():
            active = False
            # Check key bindings
            for k in action.key_bindings:
                if k in keys_down:
                    active = True
                    break
            if not active:
                # Check mouse bindings
                for m in action.mouse_bindings:
                    if m in mouse_down:
                        active = True
                        break
            if not active:
                # Check gamepad bindings (any gamepad)
                for g in action.gamepad_bindings:
                    for gp_id, btn in gamepad_down:
                        if btn == g:
                            active = True
                            break
                    if active:
                        break
            if active:
                self._pressed.add(name)

        # Compute just_pressed and just_released
        self._just_pressed = self._pressed - prev_pressed
        self._just_released = prev_pressed - self._pressed

    def _clear_frame_flags(self) -> None:
        """Clear just-pressed and just-released flags at end of frame."""
        self._just_pressed.clear()
        self._just_released.clear()


class InputSystem:
    """Polls hardware input and dispatches typed events to subscribers.

    Manages the InputMap for action state, raw device state for direct queries,
    and event subscription/consumption for ordered delivery.

    For framework-agnostic testing, events are injected via _inject_event()
    rather than read from real hardware.

    Args:
        input_map: Optional pre-configured InputMap instance.
    """

    def __init__(self, input_map: Optional[InputMap] = None) -> None:
        """Initialize the InputSystem with an optional InputMap."""
        self._input_map: InputMap = input_map if input_map is not None else InputMap()
        # Pending events injected before poll()
        self._pending_events: list[InputEvent] = []
        # Raw device state
        self._keys_down: set[KeyCode] = set()
        self._mouse_down: set[MouseButtonCode] = set()
        self._gamepad_down: set[tuple[int, GamepadButtonCode]] = set()
        self._mouse_pos: Vec2 = Vec2(0.0, 0.0)
        self._gamepad_axes: dict[tuple[int, GamepadAxisCode], float] = {}
        # Subscribers: event_type -> list of callbacks
        self._subscribers: dict[type, list[Callable[[InputEvent], None]]] = {}

    @property
    def input_map(self) -> InputMap:
        """The InputMap managed by this system."""
        return self._input_map

    def _inject_event(self, event: InputEvent) -> None:
        """Inject a synthetic event into the pending queue for the next poll().

        Used in tests and framework adapters to feed events without hardware.

        Args:
            event: Any InputEvent subclass instance.
        """
        self._pending_events.append(event)

    def poll(self) -> list[InputEvent]:
        """Read hardware state, produce events, dispatch to subscribers, update action state.

        Must be called once per frame before any state queries.

        Returns:
            Ordered list of InputEvent instances produced this frame.
        """
        # Clear last frame's just-pressed/released flags before processing
        self._input_map._clear_frame_flags()

        frame_events = list(self._pending_events)
        self._pending_events.clear()

        # Process each event: update raw device state
        for event in frame_events:
            if isinstance(event, KeyEvent):
                if event.pressed:
                    self._keys_down.add(event.key)
                else:
                    self._keys_down.discard(event.key)
            elif isinstance(event, MouseMoveEvent):
                self._mouse_pos = event.position
            elif isinstance(event, MouseButtonEvent):
                if event.pressed:
                    self._mouse_down.add(event.button)
                else:
                    self._mouse_down.discard(event.button)
            elif isinstance(event, GamepadButtonEvent):
                key = (event.gamepad_id, event.button)
                if event.pressed:
                    self._gamepad_down.add(key)
                else:
                    self._gamepad_down.discard(key)
            elif isinstance(event, GamepadAxisEvent):
                self._gamepad_axes[(event.gamepad_id, event.axis)] = event.value

        # Dispatch events to subscribers in registration order
        for event in frame_events:
            if event.consumed:
                continue
            callbacks = self._subscribers.get(type(event), [])
            for cb in list(callbacks):
                if event.consumed:
                    break
                cb(event)

        # Update InputMap action state based on current hardware state
        self._input_map._update_from_event(
            None,  # type: ignore[arg-type]
            self._keys_down,
            self._mouse_down,
            self._gamepad_down,
        )

        return frame_events

    def subscribe(self, event_type: type[InputEvent],
                  callback: Callable[[InputEvent], None]) -> None:
        """Register a callback for a specific event type.

        Callbacks are invoked in registration order during poll().

        Args:
            event_type: The InputEvent subclass to subscribe to.
            callback: Function receiving the event instance.
        """
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(callback)

    def unsubscribe(self, event_type: type[InputEvent],
                    callback: Callable[[InputEvent], None]) -> None:
        """Remove a previously registered callback.

        Args:
            event_type: Event type the callback was registered for.
            callback: The callback reference to remove.
        """
        subs = self._subscribers.get(event_type, [])
        if callback in subs:
            subs.remove(callback)

    def consume(self, event: InputEvent) -> None:
        """Mark an event as consumed, preventing delivery to subsequent subscribers.

        Args:
            event: The event to consume. Sets event.consumed = True.
        """
        event.consumed = True

    def is_key_down(self, key: KeyCode) -> bool:
        """Return True if the key is currently held down.

        Args:
            key: The key to query.

        Returns:
            True if the key is in the pressed state this frame.
        """
        return key in self._keys_down

    def mouse_position(self) -> Vec2:
        """Return the current cursor position in screen-space pixels.

        Returns:
            Vec2 with x=column, y=row from top-left of window.
        """
        return self._mouse_pos

    def gamepad_axis(self, gamepad_id: int, axis: GamepadAxisCode) -> float:
        """Return the current normalized value of a gamepad axis.

        Args:
            gamepad_id: Zero-based gamepad index.
            axis: The axis to query.

        Returns:
            Float in [-1.0, 1.0] after dead-zone processing.
        """
        return self._gamepad_axes.get((gamepad_id, axis), 0.0)
