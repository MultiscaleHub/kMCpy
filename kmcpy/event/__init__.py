"""Events: the hops a simulation can make.

One module per part:

- ``hop_events``: ``HopEvents`` generates the hops for a lattice
  (``events=`` of a ``Simulation``).
- ``event``: ``HopEvent`` is one hop (``Event`` its experimental base class).
- ``library``: ``EventLibrary`` stores the events of a simulation as arrays.
- ``periodic``: ``PeriodicEventLayout``, events stored as unit-cell templates.
- ``dependencies``: which events to update after an event happens.
- ``direction``: ``event_direction``, which way a hop can go in a state.
- ``registry``: ``register_event_generator`` makes a custom generator usable
  as ``events: {type: name}`` in input files.
"""

from .event import Event, HopEvent
from .library import EventLibrary
from .hop_events import HopEvents
from .registry import register_event_generator
from .direction import event_direction

__all__ = ["Event", "HopEvent", "EventLibrary", "HopEvents", "register_event_generator", "event_direction"]
