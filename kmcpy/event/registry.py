"""Names of event generators in input files: ``events: {type: name, ...}``.

``register_event_generator`` adds a generator class under a name;
``EVENT_GENERATORS`` maps each name to its class (``HopEvents`` is
``"hop"``).
"""

from __future__ import annotations


# ``type`` names usable in input files for the events slot.
EVENT_GENERATORS: dict[str, type] = {}


def register_event_generator(name: str, *, replace: bool = False):
    """Class decorator making an event generator available as ``events: {type: name}``.

    The class needs ``generate(lattice_structure) -> EventLibrary`` and a
    constructor (or ``from_dict``) that accepts the remaining input-file keys.
    Registering a different class under an existing name raises
    ``ValueError`` unless ``replace=True``.
    """

    def decorator(component: type) -> type:
        existing = EVENT_GENERATORS.get(name)
        if existing is not None and existing is not component and not replace:
            raise ValueError(
                f"Event generator type '{name}' is already registered to {existing!r}; "
                "pass replace=True to override it."
            )
        EVENT_GENERATORS[name] = component
        return component

    return decorator
