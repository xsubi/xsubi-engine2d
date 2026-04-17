"""Tests for engine2d.state_machine — StateMachine FSM."""

import pytest

from engine2d.state_machine import State, StateMachine, Transition, TransitionRecord


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def make_machine():
    """Build a simple two-state FSM: idle <-> running."""
    m = StateMachine()
    m.add_state(State("idle"))
    m.add_state(State("running"))
    m.add_transition(Transition("idle", "running", "start"))
    m.add_transition(Transition("running", "idle", "stop"))
    m.set_initial("idle")
    return m


# ------------------------------------------------------------------ #
# start()
# ------------------------------------------------------------------ #

def test_start_sets_initial_state():
    m = make_machine()
    m.start()
    assert m.current_state == "idle"


def test_start_invokes_on_enter():
    entered = []
    m = StateMachine()
    m.add_state(State("idle", on_enter=lambda: entered.append("idle")))
    m.set_initial("idle")
    m.start()
    assert entered == ["idle"]


def test_start_on_enter_called_exactly_once():
    entered = []
    m = StateMachine()
    m.add_state(State("idle", on_enter=lambda: entered.append(1)))
    m.set_initial("idle")
    m.start()
    assert len(entered) == 1


def test_start_when_already_started_exits_current_enters_initial():
    exit_log = []
    enter_log = []
    m = StateMachine()
    m.add_state(State(
        "idle",
        on_enter=lambda: enter_log.append("idle"),
        on_exit=lambda: exit_log.append("idle"),
    ))
    m.add_state(State("running",
        on_exit=lambda: exit_log.append("running"),
    ))
    m.add_transition(Transition("idle", "running", "go"))
    m.set_initial("idle")
    m.start()
    m.send_event("go")
    assert m.current_state == "running"
    m.start()  # restart
    assert "running" in exit_log
    assert m.current_state == "idle"


# ------------------------------------------------------------------ #
# send_event
# ------------------------------------------------------------------ #

def test_send_event_unguarded_returns_true():
    m = make_machine()
    m.start()
    result = m.send_event("start")
    assert result is True
    assert m.current_state == "running"


def test_send_event_unknown_returns_false():
    m = make_machine()
    m.start()
    result = m.send_event("nonexistent")
    assert result is False
    assert m.current_state == "idle"


def test_send_event_guard_false_no_transition():
    m = StateMachine()
    m.add_state(State("a"))
    m.add_state(State("b"))
    m.add_transition(Transition("a", "b", "go", guard=lambda: False))
    m.set_initial("a")
    m.start()
    result = m.send_event("go")
    assert result is False
    assert m.current_state == "a"


def test_send_event_guard_true_transitions():
    m = StateMachine()
    m.add_state(State("a"))
    m.add_state(State("b"))
    m.add_transition(Transition("a", "b", "go", guard=lambda: True))
    m.set_initial("a")
    m.start()
    result = m.send_event("go")
    assert result is True
    assert m.current_state == "b"


def test_send_event_on_exit_before_on_enter():
    order = []
    m = StateMachine()
    m.add_state(State("a", on_exit=lambda: order.append("exit_a")))
    m.add_state(State("b", on_enter=lambda: order.append("enter_b")))
    m.add_transition(Transition("a", "b", "go"))
    m.set_initial("a")
    m.start()
    m.send_event("go")
    assert order.index("exit_a") < order.index("enter_b")


def test_send_event_records_transition_log():
    m = make_machine()
    m.start()
    m.send_event("start")
    log = m.transition_log
    assert len(log) == 1
    assert log[0].from_state == "idle"
    assert log[0].to_state == "running"
    assert log[0].event == "start"


# ------------------------------------------------------------------ #
# Self-loop transition
# ------------------------------------------------------------------ #

def test_self_loop_calls_exit_and_enter():
    exit_count = []
    enter_count = []
    m = StateMachine()
    m.add_state(State(
        "loop",
        on_enter=lambda: enter_count.append(1),
        on_exit=lambda: exit_count.append(1),
    ))
    m.add_transition(Transition("loop", "loop", "ping"))
    m.set_initial("loop")
    m.start()
    enter_count.clear()  # clear from start()
    exit_count.clear()
    m.send_event("ping")
    assert len(exit_count) == 1
    assert len(enter_count) == 1
    assert m.current_state == "loop"


# ------------------------------------------------------------------ #
# force_transition
# ------------------------------------------------------------------ #

def test_force_transition_updates_state():
    m = make_machine()
    m.start()
    m.force_transition("running")
    assert m.current_state == "running"


def test_force_transition_calls_exit_and_enter():
    order = []
    m = StateMachine()
    m.add_state(State("a", on_exit=lambda: order.append("exit_a")))
    m.add_state(State("b", on_enter=lambda: order.append("enter_b")))
    m.set_initial("a")
    m.start()
    m.force_transition("b")
    assert "exit_a" in order
    assert "enter_b" in order
    assert order.index("exit_a") < order.index("enter_b")


def test_force_transition_records_log_with_no_event():
    m = make_machine()
    m.start()
    m.force_transition("running")
    log = m.transition_log
    assert any(r.event is None and r.to_state == "running" for r in log)


# ------------------------------------------------------------------ #
# tick
# ------------------------------------------------------------------ #

def test_tick_invokes_on_tick():
    ticked = []
    m = StateMachine()
    m.add_state(State("a", on_tick=lambda dt: ticked.append(dt)))
    m.set_initial("a")
    m.start()
    m.tick(0.016)
    assert ticked == [pytest.approx(0.016)]


def test_tick_no_on_tick_does_not_raise():
    m = StateMachine()
    m.add_state(State("a"))  # no on_tick
    m.set_initial("a")
    m.start()
    m.tick(0.016)  # should not raise


# ------------------------------------------------------------------ #
# is_in
# ------------------------------------------------------------------ #

def test_is_in_current_state():
    m = make_machine()
    m.start()
    assert m.is_in("idle") is True
    assert m.is_in("running") is False


# ------------------------------------------------------------------ #
# Transition priority (guard ordering)
# ------------------------------------------------------------------ #

def test_transition_priority_first_passing_guard_wins():
    fired_to = []
    m = StateMachine()
    m.add_state(State("a"))
    m.add_state(State("b"))
    m.add_state(State("c"))
    # First transition: guard False; second: guard True
    m.add_transition(Transition("a", "b", "go", guard=lambda: False))
    m.add_transition(Transition("a", "c", "go", guard=lambda: True))
    m.set_initial("a")
    m.start()
    m.send_event("go")
    assert m.current_state == "c"


# ------------------------------------------------------------------ #
# Transition log
# ------------------------------------------------------------------ #

def test_transition_log_multiple_entries():
    m = make_machine()
    m.start()
    m.send_event("start")
    m.send_event("stop")
    log = m.transition_log
    assert len(log) == 2
    assert log[0].from_state == "idle"
    assert log[0].to_state == "running"
    assert log[1].from_state == "running"
    assert log[1].to_state == "idle"


def test_transition_log_max_size():
    m = StateMachine(log_size=3)
    m.add_state(State("a"))
    m.add_state(State("b"))
    m.add_transition(Transition("a", "b", "go"))
    m.add_transition(Transition("b", "a", "back"))
    m.set_initial("a")
    m.start()
    for _ in range(5):
        m.send_event("go")
        m.send_event("back")
    assert len(m.transition_log) <= 3


def test_transition_log_oldest_discarded():
    m = StateMachine(log_size=2)
    m.add_state(State("a"))
    m.add_state(State("b"))
    m.add_transition(Transition("a", "b", "go"))
    m.add_transition(Transition("b", "a", "back"))
    m.set_initial("a")
    m.start()
    m.send_event("go")   # entry 1
    m.send_event("back") # entry 2
    m.send_event("go")   # entry 3 — pushes out entry 1
    log = m.transition_log
    assert len(log) == 2
    # Oldest entry should be the back transition now
    assert log[0].event == "back"


# ------------------------------------------------------------------ #
# State replacement (same name)
# ------------------------------------------------------------------ #

def test_add_state_replaces_existing():
    entered = []
    m = StateMachine()
    m.add_state(State("a", on_enter=lambda: entered.append("first")))
    m.add_state(State("a", on_enter=lambda: entered.append("second")))
    m.set_initial("a")
    m.start()
    assert entered == ["second"]


# ------------------------------------------------------------------ #
# Multiple transitions same event from same state
# ------------------------------------------------------------------ #

def test_multiple_transitions_same_event_guard_differentiates():
    flag = [False]
    m = StateMachine()
    m.add_state(State("a"))
    m.add_state(State("b"))
    m.add_state(State("c"))
    m.add_transition(Transition("a", "b", "go", guard=lambda: flag[0]))
    m.add_transition(Transition("a", "c", "go"))
    m.set_initial("a")
    m.start()
    # flag is False → first guard fails → second (unconditional) fires
    m.send_event("go")
    assert m.current_state == "c"
