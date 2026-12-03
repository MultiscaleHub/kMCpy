"""One event: what can happen in a simulation.

An event says which sites change, and which other sites its rate depends
on. It is pure data and computes nothing: rates come from the model, and the
occupation decides whether and which way an event can happen.

``Event`` is the (experimental) base class; ``HopEvent`` is the two-site
reversible hop that ``HopEvents`` generates. An ``EventLibrary``
(``kmcpy.event.library``) stores the events of a simulation as arrays and
gives them as ``HopEvent`` objects.
"""

import logging
from dataclasses import dataclass

from monty.serialization import dumpfn, loadfn

logger = logging.getLogger(__name__)


class Event:
    """Base class of events (experimental).

    An event changes the sites in ``site_indices`` and its rate may also
    depend on the sites in ``local_site_indices`` (compact active-site
    indices). Events are reversible: the occupation decides the direction.
    """

    @property
    def site_indices(self) -> tuple:
        """The sites the event changes."""
        raise NotImplementedError


@dataclass
class HopEvent(Event):
    """A hop between two sites: one holds the mobile species, the other a vacancy.

    Attributes:
        mobile_site_indices (tuple): the two end sites (compact active-site
            indices). Which one holds the mobile species depends on the
            occupation, so the event can happen either way.
        local_site_indices (tuple): the other sites around the hop whose
            occupation its rate may depend on, in the order models read them.
    """

    mobile_site_indices: tuple
    local_site_indices: tuple

    @property
    def site_indices(self) -> tuple:
        return tuple(self.mobile_site_indices)

    def as_dict(self):
        return {
            "mobile_site_indices": self.mobile_site_indices,
            "local_site_indices": self.local_site_indices,
        }

    def to(self, filename: str):
        logger.info("Saving: %s", filename)
        dumpfn(self.as_dict(), filename, indent=4)

    @classmethod
    def from_file(cls, filename: str):
        logger.info("Loading: %s", filename)
        return cls.from_dict(loadfn(filename, cls=None))

    @classmethod
    def from_dict(cls, event_dict: dict):
        """Create a hop from a dictionary (event files before 0.5 use ``mobile_ion_indices`` / ``local_env_indices``)."""
        mobile = event_dict.get("mobile_site_indices", event_dict.get("mobile_ion_indices", ()))
        local = event_dict.get("local_site_indices", event_dict.get("local_env_indices", ()))
        return cls(tuple(mobile), tuple(local))
