from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class State:
    """A named node in the FSM with optional lifecycle callbacks.

    Args:
        name: Unique string identifier for this state.
        on_enter: Called when the FSM transitions into this state.
        on_exit: Called when the FSM transitions out of this state.
        on_tick: Called each tick while this is the current state. Receives dt.
    """
    name: str
    on_enter: Optional[Callable[[], None]] = None
    on_exit: Optional[Callable[[], None]] = None
    on_tick: Optional[Callable[[float], None]] = None


@dataclass
class Transition:
    """A directed edge between two states, triggered by a named event.

    Args:
        from_state: Name of the source state.
        to_state: Name of the destination state.
        event: Event name that triggers this transition.
        guard: Optional predicate. Transition fires only if guard() returns True.
                If None, transition is unconditional.
    """
    from_state: str
    to_state: str
    event: str
    guard: Optional[Callable[[], bool]] = None


@dataclass
class TransitionRecord:
    """An entry in the transition log recording a completed state change.

    Args:
        from_state: State exited.
        to_state: State entered.
        event: Event that triggered the transition, or None for force_transition.
    """
    from_state: str
    to_state: str
    event: Optional[str]


class StateMachine:
    """Flat deterministic finite state machine.

    States and transitions are registered before start(). The machine is
    event-driven (send_event) with frame-step tick support. No hierarchical
    or parallel states.

    Args:
        log_size: Maximum number of TransitionRecords retained in the log.
    """

    def __init__(self, log_size: int = 64) -> None:
        """Initialize an empty, unstarted FSM."""
        self._log_size = log_size
        self._states: dict[str, State] = {}
        # Map from state_name -> list of Transitions (ordered by registration)
        self._transitions: dict[str, list[Transition]] = {}
        self._initial_state: Optional[str] = None
        self._current_state: Optional[str] = None
        self._started: bool = False
        self._log: deque[TransitionRecord] = deque(maxlen=log_size)

    def add_state(self, state: State) -> None:
        """Register a state. Replaces any existing state with the same name.

        Args:
            state: State instance to register.
        """
        self._states[state.name] = state
        if state.name not in self._transitions:
            self._transitions[state.name] = []

    def add_transition(self, transition: Transition) -> None:
        """Register a transition. Multiple transitions from the same state
        on the same event are allowed; they are evaluated in registration order.

        Args:
            transition: Transition instance to register.
        """
        if transition.from_state not in self._transitions:
            self._transitions[transition.from_state] = []
        self._transitions[transition.from_state].append(transition)

    def set_initial(self, state_name: str) -> None:
        """Designate the starting state. Must be called before start().

        Args:
            state_name: Name of the registered state to start in.
        """
        self._initial_state = state_name

    def start(self) -> None:
        """Activate the FSM: enter the initial state and invoke its on_enter.

        If already started, exits current state and re-enters initial state.
        """
        if self._started and self._current_state is not None:
            # Exit the current state
            current = self._states.get(self._current_state)
            if current is not None and current.on_exit is not None:
                current.on_exit()

        self._current_state = self._initial_state
        self._started = True

        if self._current_state is not None:
            initial = self._states.get(self._current_state)
            if initial is not None and initial.on_enter is not None:
                initial.on_enter()

    def send_event(self, event: str) -> bool:
        """Dispatch a named event to the current state's transition table.

        Evaluates transitions from current state matching the event name
        in registration order. Fires the first transition whose guard
        returns True (or has no guard). Calls on_exit/on_enter as needed.

        Args:
            event: Event name to dispatch.

        Returns:
            True if a transition fired, False if no valid transition was found.
        """
        if self._current_state is None:
            return False

        transitions = self._transitions.get(self._current_state, [])
        for t in transitions:
            if t.event != event:
                continue
            # Evaluate guard
            if t.guard is not None and not t.guard():
                continue
            # Fire transition
            from_name = self._current_state
            self._do_transition(from_name, t.to_state, event)
            return True

        return False

    def force_transition(self, state_name: str) -> None:
        """Directly enter a state, bypassing the transition table and guards.

        Invokes on_exit of the current state and on_enter of the target.
        Records the change in the transition log with event=None.

        Args:
            state_name: Name of the registered state to enter.
        """
        from_name = self._current_state
        self._do_transition(from_name, state_name, event=None)

    def _do_transition(self, from_name: Optional[str], to_name: str, event: Optional[str]) -> None:
        """Internal: perform exit/enter and log the transition."""
        # Call on_exit for the current state
        if from_name is not None:
            current = self._states.get(from_name)
            if current is not None and current.on_exit is not None:
                current.on_exit()

        self._current_state = to_name

        # Call on_enter for the new state
        target = self._states.get(to_name)
        if target is not None and target.on_enter is not None:
            target.on_enter()

        # Log the transition
        if from_name is not None:
            self._log.append(TransitionRecord(from_state=from_name, to_state=to_name, event=event))

    def tick(self, dt: float) -> None:
        """Advance the current state by one time step.

        Invokes current state's on_tick(dt) if defined.

        Args:
            dt: Delta time in seconds.
        """
        if self._current_state is None:
            return
        state = self._states.get(self._current_state)
        if state is not None and state.on_tick is not None:
            state.on_tick(dt)

    @property
    def current_state(self) -> str:
        """Name of the currently active state.

        Returns:
            Current state name string.
        """
        return self._current_state  # type: ignore[return-value]

    def is_in(self, state_name: str) -> bool:
        """Return True if the FSM is currently in the named state.

        Args:
            state_name: State name to test.

        Returns:
            True if current_state == state_name.
        """
        return self._current_state == state_name

    @property
    def transition_log(self) -> list[TransitionRecord]:
        """The N most recent transition records, oldest first.

        Returns:
            List of TransitionRecord instances (up to log_size entries).
        """
        return list(self._log)
