"""Events: the hops a simulation can make.

``HopEvents`` generates them for a lattice (``events=`` of a ``Simulation``),
``NetworkEvents`` hops without local environments (any network of sites);
``HopEvent`` is one hop (``Event`` its experimental base class) and
``EventLibrary`` holds them; ``register_event_generator`` makes a custom
generator usable as ``events: {type: name}`` in input files;
``event_direction`` tells which way an event can go in a state.
"""

from .base import Event, EventLibrary, HopEvent
from .generators import HopEvents, NetworkEvents, register_event_generator
from .hop import event_direction

__all__ = ["Event", "HopEvent", "EventLibrary", "HopEvents", "NetworkEvents", "register_event_generator", "event_direction"]
