"""The events of a simulation, stored as arrays: ``EventLibrary``.

A library holds every event's two end sites and local sites as arrays (or,
for events made from unit-cell templates, the ``PeriodicEventLayout``), the
endpoint state codes, and the event dependencies. ``events`` gives the events
as ``HopEvent`` objects for Python models; compiled code reads the arrays.
"""

import logging
from collections.abc import Sequence

import numba as nb  # noqa: F401  (numba logging below)
import numpy as np
from monty.serialization import dumpfn, loadfn

from kmcpy.event.dependencies import dependency_csr, dependency_rows, fill_dependents_py
from kmcpy.event.event import HopEvent
from kmcpy.event.periodic import EMPTY_CELLS, EMPTY_INDEX, EMPTY_UNITS, PeriodicEventLayout


def index_dtype(size: int) -> type:
    """``int32`` for indices ``0..size-1`` below 2**31, else ``int64``."""
    return np.int32 if size <= np.iinfo(np.int32).max else np.int64


logger = logging.getLogger(__name__)

logging.getLogger('numba').setLevel(logging.WARNING)


class EventLibrary:
    """The hop events of a simulation, stored as arrays.

    ``mobile_site_indices`` is an ``(n, 2)`` array of the two end sites of
    each event; the local sites of event ``i`` are
    ``local_sites[local_offsets[i]:local_offsets[i + 1]]``. All indices are
    compact active-site indices. ``events`` gives the events as ``HopEvent``
    objects, made when first read (for Python models); compiled code reads
    the arrays. After ``generate_event_dependencies``,
    ``dependency_arrays()`` gives, for each event, the events whose rates
    change when it happens.

    Build a library with ``from_arrays``, ``from_periodic`` (generators) or
    ``add_event`` (a few events by hand); events read from ``events`` are
    views and changing them does not change the library. A library made with
    ``from_periodic`` keeps its ``PeriodicEventLayout`` (``periodic``): the
    simulator then computes local sites and dependencies from the unit-cell
    templates, and ``local_offsets``/``local_sites``/``dependency_arrays``
    are written out only when read.
    """

    def __init__(self):
        self._pending: list[HopEvent] = []
        self._mobile = np.empty((0, 2), dtype=np.int32)
        self._local_offsets = np.zeros(1, dtype=np.int64)
        self._local_sites = np.empty(0, dtype=np.int32)
        self._events: EventList | None = None
        self.hop_codes: np.ndarray | None = None
        self._dependency_offsets: np.ndarray | None = None
        self._dependencies: np.ndarray | None = None
        self._dependency_templates: tuple | None = None
        self._periodic: PeriodicEventLayout | None = None
        self.index_metadata = None

    @classmethod
    def from_arrays(cls, mobile_site_indices, local_offsets, local_sites) -> "EventLibrary":
        """A library from arrays (see the class docstring)."""
        library = cls()
        mobile = np.asarray(mobile_site_indices).reshape(-1, 2)
        offsets = np.ascontiguousarray(local_offsets, dtype=np.int64)
        sites = np.asarray(local_sites).ravel()
        dtype = index_dtype(max(int(mobile.max(initial=0)), int(sites.max(initial=0))) + 1)
        mobile = np.ascontiguousarray(mobile, dtype=dtype)
        sites = np.ascontiguousarray(sites, dtype=dtype)
        if len(offsets) != len(mobile) + 1 or offsets[0] != 0 or offsets[-1] != len(sites) or np.any(np.diff(offsets) < 0):
            raise ValueError("local_offsets must start at 0, rise, and end at len(local_sites), one entry per event plus one")
        library._mobile, library._local_offsets, library._local_sites = mobile, offsets, sites
        return library

    @classmethod
    def from_periodic(cls, layout: PeriodicEventLayout) -> "EventLibrary":
        """A library of the events of ``layout`` (see ``kmcpy.event.periodic``)."""
        library = cls()
        dtype = index_dtype(int(layout.units.max(initial=0) + 1) * layout.n_cells)
        library._mobile = layout.mobile_site_indices(dtype)
        library._local_offsets = library._local_sites = None
        library._periodic = layout
        return library

    @property
    def periodic(self) -> PeriodicEventLayout | None:
        """The unit-cell templates of the events, or ``None`` for events stored as arrays."""
        self._flush()
        return self._periodic

    def _write_local_arrays(self) -> None:
        """Write out the local-site arrays of a periodic library (kept for later reads)."""
        if self._local_sites is None:
            logger.debug("Writing out the local sites of %d periodic events", len(self._mobile))
            _, self._local_offsets, self._local_sites = self._periodic.arrays(self._mobile.dtype)

    def _flush(self) -> None:
        """Move events added with ``add_event`` into the arrays."""
        pending = self._pending
        if not pending:
            return
        self._pending = []
        if self._periodic is not None:
            # Events added by hand do not follow the templates.
            self._write_local_arrays()
            self._periodic = None
            self._dependency_templates = None
        mobile = np.array([event.mobile_site_indices for event in pending], dtype=np.int64).reshape(-1, 2)
        lengths = np.array([len(event.local_site_indices) for event in pending], dtype=np.int64)
        sites = np.fromiter(
            (int(site) for event in pending for site in event.local_site_indices), dtype=np.int64, count=int(lengths.sum())
        )
        mobile = np.concatenate([self._mobile, mobile])
        sites = np.concatenate([self._local_sites, sites])
        dtype = index_dtype(max(int(mobile.max(initial=0)), int(sites.max(initial=0))) + 1)
        self._mobile = mobile.astype(dtype, copy=False)
        self._local_offsets = np.concatenate([self._local_offsets, self._local_offsets[-1] + np.cumsum(lengths)])
        self._local_sites = sites.astype(dtype, copy=False)
        self._events = None
        self.hop_codes = None
        self._dependency_offsets = self._dependencies = None

    def add_event(self, event):
        """Add a hop event (two end sites) at the end of the library."""
        if len(event.mobile_site_indices) != 2:
            raise ValueError(f"A hop event has two end sites, got {tuple(event.mobile_site_indices)}")
        self._pending.append(event)

    @property
    def mobile_site_indices(self) -> np.ndarray:
        """The two end sites of every event, ``(n, 2)`` (``int32`` below 2**31 sites)."""
        self._flush()
        return self._mobile

    @property
    def local_offsets(self) -> np.ndarray:
        self._flush()
        if self._local_offsets is None:
            self._write_local_arrays()
        return self._local_offsets

    @property
    def local_sites(self) -> np.ndarray:
        self._flush()
        if self._local_sites is None:
            self._write_local_arrays()
        return self._local_sites

    def local_site_indices(self, index: int) -> tuple:
        """The local sites of event ``index``."""
        self._flush()
        if self._local_sites is None:
            index = int(index)
            return tuple(self._periodic.site_rows(index, index + 1)[0, 2:].tolist())
        offsets = self._local_offsets
        return tuple(self._local_sites[offsets[index]:offsets[index + 1]].tolist())

    def site_source(self) -> tuple:
        """Where compiled kernels read local sites: ``kmcpy.event.periodic.fill_event_sites`` arguments after ``event``."""
        if self.periodic is not None:
            return (EMPTY_INDEX, EMPTY_INDEX, *self._periodic.site_source())
        return (self.local_offsets, self.local_sites, EMPTY_UNITS, EMPTY_UNITS, EMPTY_CELLS)

    def max_local_sites(self) -> int:
        """The largest number of local sites of an event."""
        if self.periodic is not None:
            return self._periodic.width - 2
        return int(np.diff(self.local_offsets).max(initial=0))

    def representative_events(self) -> np.ndarray:
        """Events whose checks hold for the whole library: one per template of a periodic library, else all."""
        if self.periodic is not None:
            return np.arange(min(self._periodic.n_templates, len(self)), dtype=np.int64)
        return np.arange(len(self), dtype=np.int64)

    def take(self, order) -> "EventLibrary":
        """A new library with events ``order`` (indices into this one), in that order.

        Index metadata is kept; hop codes and dependencies are not (they are
        recomputed by the engine).
        """
        order = np.asarray(order, dtype=np.int64).ravel()
        offsets = self.local_offsets
        lengths = offsets[order + 1] - offsets[order]
        new_offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        gather = np.repeat(offsets[order] - new_offsets[:-1], lengths) + np.arange(int(new_offsets[-1]), dtype=np.int64)
        library = EventLibrary.from_arrays(self._mobile[order], new_offsets, self._local_sites[gather])
        library.index_metadata = self.index_metadata
        return library

    @property
    def events(self) -> "EventList":
        """The events as ``HopEvent`` objects, made when first read."""
        self._flush()
        if self._events is None:
            self._events = EventList(self)
        return self._events

    def set_hop_codes(self, hop_codes: np.ndarray) -> None:
        """Endpoint state codes of every event, ``(n, 4)`` (see ``kmcpy.event.direction.HopStateLookup``)."""
        hop_codes = np.asarray(hop_codes)
        if hop_codes.dtype.kind not in "iu":
            hop_codes = hop_codes.astype(np.int64)
        self.hop_codes = np.ascontiguousarray(hop_codes).reshape(len(self), 4)
        if self._events is not None:
            self._events._annotate_made()

    def set_index_metadata(self, active_site_order):
        """Attach active-site order metadata to this event library."""
        self.index_metadata = active_site_order.as_dict()
        self._validate_event_indices(active_site_order)

    def validate_index_metadata(self, active_site_order):
        """Validate that event indices use the provided active-site index space."""
        if self.index_metadata is None:
            raise ValueError(
                "Event library is missing active-site order metadata. "
                "Regenerate events with site_mapping."
            )
        active_site_order.assert_same_order(self.index_metadata)
        self._validate_event_indices(active_site_order)

    def _validate_event_indices(self, active_site_order):
        count = active_site_order.active_site_count
        if self.periodic is not None:
            # Every site of a translated template is a unit-cell site in some cell.
            layout = self._periodic
            if layout.units.min(initial=0) < 0 or (layout.units.max(initial=-1) + 1) * layout.n_cells > count:
                raise IndexError("Periodic event templates use sites outside the active-site range")
            return
        for field_name, flat, owner in (
            ("mobile_site_indices", self.mobile_site_indices.ravel(), np.repeat(np.arange(len(self)), 2)),
            ("local_site_indices", self.local_sites, np.repeat(np.arange(len(self)), np.diff(self.local_offsets))),
        ):
            bad = np.flatnonzero((flat < 0) | (flat >= count))
            if len(bad):
                event_index = int(owner[bad[0]])
                sites = self.mobile_site_indices[event_index] if field_name == "mobile_site_indices" else self.local_site_indices(event_index)
                invalid = [int(site) for site in sites if not 0 <= int(site) < count]
                raise IndexError(
                    f"events[{event_index}].{field_name} contains indices outside the active-site range: {invalid}"
                )

    def __len__(self):
        self._flush()
        return len(self._mobile)

    def __getitem__(self, index):
        return self.events[index]

    def __str__(self):
        return f"EventLibrary with {len(self)} events"

    def generate_event_dependencies(self, rate_sites=None, *, local_sites: bool = True):
        """Find, for each event, the events whose rates change when it happens.

        An event changes the occupation of its own end sites, so event ``j``
        depends on event ``i`` if ``j``'s rate uses one of ``i``'s end sites.
        By default an event's rate uses its end sites and local sites
        (only its end sites with ``local_sites=False``, for models whose
        rates do not read the local sites); ``rate_sites`` (one site list
        per event) replaces that, e.g. for a site-energy model whose
        interactions reach beyond the local environment. The result (each
        row sorted, including the event itself) is read with
        ``dependency_arrays()`` or ``get_dependent_events``.
        """
        n_events = len(self)
        mobile = self.mobile_site_indices
        self._dependency_templates = None
        if rate_sites is None and self.periodic is not None:
            self._dependency_templates = self._periodic.dependency_source(local_sites)
            self._dependency_offsets = self._dependencies = None
            logger.info("Event dependencies of %d periodic events from %d templates", n_events, self._periodic.n_templates)
            return
        if rate_sites is None and not local_sites:
            lengths = np.full(n_events, 2, dtype=np.int64)
            uses = mobile.ravel()
        elif rate_sites is None:
            lengths = 2 + np.diff(self.local_offsets)
            uses = np.empty(int(lengths.sum()), dtype=mobile.dtype)
            starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
            uses[starts] = mobile[:, 0]
            uses[starts + 1] = mobile[:, 1]
            local_positions = np.ones(len(uses), dtype=bool)
            local_positions[starts] = local_positions[starts + 1] = False
            uses[local_positions] = self.local_sites
        else:
            if len(rate_sites) != n_events:
                raise ValueError("rate_sites needs one site list per event")
            lengths = np.fromiter((len(sites) for sites in rate_sites), dtype=np.int64, count=n_events)
            uses = np.fromiter((int(site) for sites in rate_sites for site in sites), dtype=np.int64, count=int(lengths.sum()))
        n_sites = int(max(uses.max(initial=-1), mobile.max(initial=-1))) + 1
        offsets, dependencies = dependency_rows(
            np.ascontiguousarray(mobile, dtype=np.int64),
            np.asarray(uses, dtype=np.int64),
            np.asarray(lengths, dtype=np.int64),
            n_sites,
            np.empty(0, dtype=index_dtype(n_events)),
        )
        self._dependencies = dependencies
        # int32 offsets when they fit: half the memory, more rows per cache line.
        self._dependency_offsets = offsets.astype(index_dtype(int(offsets[-1]) + 1), copy=False)
        logger.info("Event dependencies generated for %d events", n_events)

    def has_event_dependencies(self):
        """Whether ``generate_event_dependencies`` has run (since the events last changed)."""
        self._flush()
        return self._dependencies is not None or self._dependency_templates is not None

    def dependency_source(self) -> tuple:
        """Where the dependencies are read: ``kmcpy.event.dependencies.fill_dependents`` arguments after ``event``.

        Generated with the default sites on first use if
        ``generate_event_dependencies`` has not run.
        """
        if not self.has_event_dependencies():
            self.generate_event_dependencies()
        if self._dependency_templates is not None:
            return (EMPTY_INDEX, EMPTY_INDEX, *self._dependency_templates)
        return (self._dependency_offsets, self._dependencies, EMPTY_INDEX, EMPTY_INDEX, EMPTY_INDEX, EMPTY_CELLS)

    def max_dependents(self) -> int:
        """The largest number of events in one row of the dependencies."""
        source = self.dependency_source()
        if len(source[2]):
            return int(np.diff(source[2]).max(initial=0))
        return int(np.diff(source[0]).max(initial=0))

    def dependency_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Dependencies as ``(offsets, indices)`` arrays (CSR; ``int32`` when they fit, else ``int64``).

        The events to update after event ``i`` are
        ``indices[offsets[i]:offsets[i + 1]]``. Generated with the default
        sites on first use if ``generate_event_dependencies`` has not run.
        """
        source = self.dependency_source()
        if self._dependencies is None:
            # Written out from the templates (and kept); the simulator does not need them.
            offsets, indices = dependency_csr(
                len(self), max(self.max_dependents(), 1), *source, np.empty(0, dtype=index_dtype(len(self)))
            )
            self._dependency_offsets = offsets.astype(index_dtype(int(offsets[-1]) + 1), copy=False)
            self._dependencies = indices
        return self._dependency_offsets, self._dependencies

    def get_dependent_events(self, event_index):
        """The events whose rates change when event ``event_index`` happens."""
        source = self.dependency_source()
        event_index = int(event_index)
        if not 0 <= event_index < len(self):
            raise IndexError(f"event index {event_index} out of range for {len(self)} events")
        buffer = np.empty(max(self.max_dependents(), 1), dtype=np.int64)
        count = fill_dependents_py(buffer, event_index, *source)
        return buffer[:count].tolist()

    def as_dict(self):
        """The events as arrays (lists) with their active-site order metadata.

        A periodic library stores its unit-cell templates (``periodic``)
        instead of every event's sites. Dependencies are not stored: they
        depend on the model's sites (``generate_event_dependencies``) and are
        quick to recompute.
        """
        if self.periodic is not None:
            return {"periodic": self.periodic.as_dict(), "index_metadata": self.index_metadata}
        return {
            "mobile_site_indices": self.mobile_site_indices.tolist(),
            "local_offsets": self.local_offsets.tolist(),
            "local_sites": self.local_sites.tolist(),
            "index_metadata": self.index_metadata,
        }

    def to(self, filename):
        """Write the library to an event file (JSON)."""
        if self.index_metadata is None:
            raise ValueError("Event library cannot be saved without active-site order metadata")
        logger.info("Saving EventLibrary to: %s", filename)
        dumpfn(self.as_dict(), filename)

    @classmethod
    def from_dict(cls, data):
        """Read ``as_dict`` output; event files before 0.5 (a list of event dictionaries) load too."""
        from kmcpy.structure.active_site_order import ActiveSiteOrder

        if data.get("index_metadata") is None:
            raise ValueError(
                "Event library is missing active-site order metadata. "
                "Regenerate events with site_mapping."
            )
        if "events" in data:
            library = cls()
            for event_dict in data["events"]:
                library.add_event(HopEvent.from_dict(event_dict))
        elif "periodic" in data:
            library = cls.from_periodic(PeriodicEventLayout.from_dict(data["periodic"]))
        else:
            library = cls.from_arrays(data["mobile_site_indices"], data["local_offsets"], data["local_sites"])
        library.index_metadata = data["index_metadata"]
        library._validate_event_indices(ActiveSiteOrder.from_dict(library.index_metadata))
        return library

    @classmethod
    def from_file(cls, filename):
        """Load a library from an event file."""
        logger.info("Loading EventLibrary from: %s", filename)
        data = loadfn(filename, cls=None)
        if isinstance(data, list):
            raise ValueError(
                "Legacy list-format event files are no longer supported. "
                "Regenerate events with active-site order metadata."
            )
        return cls.from_dict(data)


class EventList(Sequence):
    """The events of an ``EventLibrary`` as ``HopEvent`` objects, each made once when first read.

    Events get the library's ``hop_codes`` (as ``hop_state_codes``) when it
    has them.
    """

    def __init__(self, library: EventLibrary) -> None:
        self.library = library
        self._made: dict[int, HopEvent] = {}

    def __len__(self) -> int:
        return len(self.library._mobile)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = int(index)
        if index < 0:
            index += len(self)
        event = self._made.get(index)
        if event is None:
            if not 0 <= index < len(self):
                raise IndexError("event index out of range")
            library = self.library
            first, second = library._mobile[index].tolist()
            event = HopEvent((first, second), library.local_site_indices(index))
            if library.hop_codes is not None:
                event.hop_state_codes = tuple(library.hop_codes[index].tolist())
            self._made[index] = event
        return event

    def _annotate_made(self) -> None:
        codes = self.library.hop_codes
        for index, event in self._made.items():
            event.hop_state_codes = tuple(codes[index].tolist())
