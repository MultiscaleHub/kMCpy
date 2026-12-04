"""Names of event generators in input files: ``events: {type: name, ...}``.

``EVENT_GENERATORS`` (a ``kmcpy.registry.Registry``) maps each name to its
class (``HopEvents`` is ``"hop"``); ``register_event_generator`` adds one.
"""

from __future__ import annotations

from kmcpy.registry import Registry

# ``type`` names usable in input files for the events slot.
EVENT_GENERATORS = Registry("events type", {"hop": "kmcpy.event.hop_events.HopEvents"})


def register_event_generator(name: str, *, replace: bool = False):
    """Class decorator making an event generator available as ``events: {type: name}``.

    The class needs ``generate(lattice_structure) -> EventLibrary`` and a
    constructor (or ``from_dict``) that accepts the remaining input-file keys.
    Registering a different class under an existing name raises
    ``ValueError`` unless ``replace=True``.
    """
    return EVENT_GENERATORS.register(name, replace=replace)
