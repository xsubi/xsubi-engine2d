"""Tests for engine2d.input — InputSystem, InputMap, events."""

import pytest

from engine2d.input import (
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
from engine2d.math import Vec2


# ------------------------------------------------------------------ #
# KeyEvent injection and poll
# ------------------------------------------------------------------ #

def test_key_down_produces_key_event():
    sys = InputSystem()
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    events = sys.poll()
    assert len(events) == 1
    assert isinstance(events[0], KeyEvent)
    assert events[0].key == KeyCode.SPACE
    assert events[0].pressed is True


def test_key_up_produces_key_event():
    sys = InputSystem()
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=False))
    events = sys.poll()
    assert isinstance(events[0], KeyEvent)
    assert events[0].pressed is False


def test_is_key_down_after_press():
    sys = InputSystem()
    sys._inject_event(KeyEvent(key=KeyCode.W, pressed=True))
    sys.poll()
    assert sys.is_key_down(KeyCode.W) is True


def test_is_key_down_false_after_release():
    sys = InputSystem()
    sys._inject_event(KeyEvent(key=KeyCode.W, pressed=True))
    sys.poll()
    sys._inject_event(KeyEvent(key=KeyCode.W, pressed=False))
    sys.poll()
    assert sys.is_key_down(KeyCode.W) is False


def test_is_key_down_not_pressed():
    sys = InputSystem()
    sys.poll()
    assert sys.is_key_down(KeyCode.ESCAPE) is False


def test_multiple_keys_independent():
    sys = InputSystem()
    sys._inject_event(KeyEvent(key=KeyCode.A, pressed=True))
    sys._inject_event(KeyEvent(key=KeyCode.D, pressed=True))
    sys.poll()
    assert sys.is_key_down(KeyCode.A) is True
    assert sys.is_key_down(KeyCode.D) is True
    assert sys.is_key_down(KeyCode.W) is False


# ------------------------------------------------------------------ #
# Mouse position
# ------------------------------------------------------------------ #

def test_mouse_position_default():
    sys = InputSystem()
    pos = sys.mouse_position()
    assert pos == Vec2(0.0, 0.0)


def test_mouse_position_after_move():
    sys = InputSystem()
    sys._inject_event(MouseMoveEvent(position=Vec2(100.0, 200.0), delta=Vec2(5.0, 5.0)))
    sys.poll()
    assert sys.mouse_position() == Vec2(100.0, 200.0)


# ------------------------------------------------------------------ #
# Gamepad axis
# ------------------------------------------------------------------ #

def test_gamepad_axis_default_zero():
    sys = InputSystem()
    sys.poll()
    assert sys.gamepad_axis(0, GamepadAxisCode.LEFT_X) == pytest.approx(0.0)


def test_gamepad_axis_after_event():
    sys = InputSystem()
    sys._inject_event(GamepadAxisEvent(gamepad_id=0, axis=GamepadAxisCode.LEFT_X, value=0.75))
    sys.poll()
    assert sys.gamepad_axis(0, GamepadAxisCode.LEFT_X) == pytest.approx(0.75)


# ------------------------------------------------------------------ #
# Subscribers
# ------------------------------------------------------------------ #

def test_subscriber_receives_event():
    received = []
    sys = InputSystem()
    sys.subscribe(KeyEvent, lambda e: received.append(e))
    sys._inject_event(KeyEvent(key=KeyCode.ENTER, pressed=True))
    sys.poll()
    assert len(received) == 1
    assert isinstance(received[0], KeyEvent)


def test_subscriber_not_called_for_different_event_type():
    received = []
    sys = InputSystem()
    sys.subscribe(MouseScrollEvent, lambda e: received.append(e))
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    assert len(received) == 0


def test_subscriber_registration_order():
    order = []
    sys = InputSystem()
    sys.subscribe(KeyEvent, lambda e: order.append("first"))
    sys.subscribe(KeyEvent, lambda e: order.append("second"))
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    assert order == ["first", "second"]


def test_unsubscribe_removes_callback():
    received = []

    def cb(e):
        received.append(e)

    sys = InputSystem()
    sys.subscribe(KeyEvent, cb)
    sys.unsubscribe(KeyEvent, cb)
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    assert len(received) == 0


# ------------------------------------------------------------------ #
# Event consumption
# ------------------------------------------------------------------ #

def test_consume_prevents_later_subscriber():
    second_received = []
    sys = InputSystem()

    def first_sub(e):
        sys.consume(e)

    def second_sub(e):
        second_received.append(e)

    sys.subscribe(KeyEvent, first_sub)
    sys.subscribe(KeyEvent, second_sub)
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    assert len(second_received) == 0


def test_consume_sets_consumed_flag():
    sys = InputSystem()
    event = KeyEvent(key=KeyCode.SPACE, pressed=True)
    sys.consume(event)
    assert event.consumed is True


def test_unconsumed_event_reaches_all_subscribers():
    received = []
    sys = InputSystem()
    sys.subscribe(KeyEvent, lambda e: received.append("first"))
    sys.subscribe(KeyEvent, lambda e: received.append("second"))
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    assert received == ["first", "second"]


# ------------------------------------------------------------------ #
# InputMap — bind_action and action state
# ------------------------------------------------------------------ #

def test_action_just_pressed_one_frame():
    sys = InputSystem()
    im = sys.input_map
    im.bind_action(InputAction("jump", key_bindings=[KeyCode.SPACE]))
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    assert im.is_action_just_pressed("jump") is True
    # Next frame: no new events
    sys.poll()
    assert im.is_action_just_pressed("jump") is False


def test_action_pressed_while_held():
    sys = InputSystem()
    im = sys.input_map
    im.bind_action(InputAction("jump", key_bindings=[KeyCode.SPACE]))
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    # Next frame: key still held (no new event), is_action_pressed should be True
    sys.poll()
    assert im.is_action_pressed("jump") is True


def test_action_just_released_one_frame():
    sys = InputSystem()
    im = sys.input_map
    im.bind_action(InputAction("jump", key_bindings=[KeyCode.SPACE]))
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=False))
    sys.poll()
    assert im.is_action_just_released("jump") is True
    # Next frame
    sys.poll()
    assert im.is_action_just_released("jump") is False


def test_action_unbound_returns_false():
    sys = InputSystem()
    im = sys.input_map
    sys.poll()
    assert im.is_action_pressed("nonexistent") is False
    assert im.is_action_just_pressed("nonexistent") is False
    assert im.is_action_just_released("nonexistent") is False


def test_action_multiple_bindings_either_triggers():
    sys = InputSystem()
    im = sys.input_map
    im.bind_action(InputAction("fire", key_bindings=[KeyCode.SPACE, KeyCode.ENTER]))
    # Press ENTER (not SPACE)
    sys._inject_event(KeyEvent(key=KeyCode.ENTER, pressed=True))
    sys.poll()
    assert im.is_action_pressed("fire") is True


def test_action_released_only_when_all_bindings_released():
    sys = InputSystem()
    im = sys.input_map
    im.bind_action(InputAction("fire", key_bindings=[KeyCode.SPACE, KeyCode.ENTER]))
    # Press both
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys._inject_event(KeyEvent(key=KeyCode.ENTER, pressed=True))
    sys.poll()
    # Release only SPACE
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=False))
    sys.poll()
    # ENTER still held → action still pressed
    assert im.is_action_pressed("fire") is True
    # Release ENTER
    sys._inject_event(KeyEvent(key=KeyCode.ENTER, pressed=False))
    sys.poll()
    assert im.is_action_pressed("fire") is False


def test_add_binding_extends_action():
    sys = InputSystem()
    im = sys.input_map
    im.bind_action(InputAction("jump"))
    im.add_binding("jump", key=KeyCode.SPACE)
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    assert im.is_action_pressed("jump") is True


def test_remove_binding_stops_triggering():
    sys = InputSystem()
    im = sys.input_map
    im.bind_action(InputAction("jump", key_bindings=[KeyCode.SPACE]))
    im.remove_binding("jump", key=KeyCode.SPACE)
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    assert im.is_action_pressed("jump") is False


def test_unbind_action_removes_entirely():
    sys = InputSystem()
    im = sys.input_map
    im.bind_action(InputAction("jump", key_bindings=[KeyCode.SPACE]))
    im.unbind_action("jump")
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    assert im.is_action_pressed("jump") is False


def test_two_actions_same_key_both_fire():
    sys = InputSystem()
    im = sys.input_map
    im.bind_action(InputAction("jump", key_bindings=[KeyCode.SPACE]))
    im.bind_action(InputAction("confirm", key_bindings=[KeyCode.SPACE]))
    sys._inject_event(KeyEvent(key=KeyCode.SPACE, pressed=True))
    sys.poll()
    assert im.is_action_pressed("jump") is True
    assert im.is_action_pressed("confirm") is True


# ------------------------------------------------------------------ #
# poll returns empty on no events
# ------------------------------------------------------------------ #

def test_poll_empty_on_no_events():
    sys = InputSystem()
    events = sys.poll()
    assert events == []


# ------------------------------------------------------------------ #
# Mouse button events
# ------------------------------------------------------------------ #

def test_mouse_button_event_received():
    received = []
    sys = InputSystem()
    sys.subscribe(MouseButtonEvent, lambda e: received.append(e))
    sys._inject_event(MouseButtonEvent(
        button=MouseButtonCode.LEFT,
        pressed=True,
        position=Vec2(50.0, 75.0),
    ))
    sys.poll()
    assert len(received) == 1
    assert received[0].button == MouseButtonCode.LEFT


# ------------------------------------------------------------------ #
# Gamepad button events
# ------------------------------------------------------------------ #

def test_gamepad_button_event_received():
    received = []
    sys = InputSystem()
    sys.subscribe(GamepadButtonEvent, lambda e: received.append(e))
    sys._inject_event(GamepadButtonEvent(gamepad_id=0, button=GamepadButtonCode.SOUTH, pressed=True))
    sys.poll()
    assert len(received) == 1
    assert received[0].button == GamepadButtonCode.SOUTH


def test_gamepad_binding_triggers_action():
    sys = InputSystem()
    im = sys.input_map
    im.bind_action(InputAction("jump", gamepad_bindings=[GamepadButtonCode.SOUTH]))
    sys._inject_event(GamepadButtonEvent(gamepad_id=0, button=GamepadButtonCode.SOUTH, pressed=True))
    sys.poll()
    assert im.is_action_pressed("jump") is True
