"""
Base model classes used across kMCpy.
"""
from abc import ABC, abstractmethod
import logging
import math
from typing import Callable, NamedTuple

import numba as nb
import numpy as np
from monty.json import MSONable
from monty.serialization import dumpfn

from kmcpy.io.files import load_raw_data, strip_file_header, with_file_header

from kmcpy.event.direction import event_direction
from kmcpy.units import BOLTZMANN_CONSTANT_MEV_PER_K
from kmcpy.models.registry import model_class_for_payload, model_class_for_type

logger = logging.getLogger(__name__) 
logging.getLogger('pymatgen').setLevel(logging.WARNING)


MODEL_FILETYPE = "kmcpy.model_file"
MODEL_FORMAT_VERSION = 1


@nb.njit(cache=True)
def arrhenius_rate(attempt_frequency, e_barrier, k_times_temperature):
    """Rate in Hz for a barrier in meV, ``nu * exp(-E / kT)``; ``inf`` on overflow.

    The batched kernel and ``BarrierModel.compute_rates`` both call this
    compiled function, so a rate rounds the same way on every CPU
    whichever path computes it.
    """
    return attempt_frequency * math.exp(-e_barrier / k_times_temperature)


class CompiledRates(NamedTuple):
    """A model's rates as a numba kernel, for KMC steps run in compiled code.

    ``kernel(rates, event_indices, occupations, *arguments)`` must be an
    ``njit`` function that writes the rate in Hz of each event in
    ``event_indices`` into ``rates``, giving the same values as
    ``compute_rates``. ``occupations`` is the active-site occupation array
    the kernel reads (usually the state's own ``int8`` array): the compiled
    steps swap the hop end sites in it as events happen, copy the result
    into the ``SimulationState`` if it is a separate array, and then call
    ``steps_applied(state)`` so the model knows its array is current.
    """

    kernel: Callable
    arguments: tuple
    occupations: np.ndarray
    steps_applied: Callable
class Model(MSONable, ABC):
    """Base class of every kMCpy model: serialization, files and state hooks.

    Two branches derive from it: ``PropertyModel`` (one number per event,
    e.g. a barrier or an energy change in meV) and ``RateModel`` (event rates
    in Hz, what a simulation needs). ``BarrierModel`` is a ``RateModel`` that
    gives barriers and turns them into Arrhenius rates.

    Constructor convention (pymatgen-style):
    - `as_dict` and `from_dict` handle structured data.
    - `to` and `from_file` handle file I/O.

    A model file (written by ``to``) is the ``as_dict`` payload with a
    header: ``filetype: kmcpy.model_file``, ``format_version`` and, for
    classes that set ``MODEL_TYPE``, ``model_type``. ``load`` takes the class
    from ``model_type`` (registered models), else from ``@module``/``@class``.

    The state hooks (``initialize_state``, ``apply_event``, ``extra_sites``)
    receive no lattice types: a model that needs the lattice reads
    ``state.lattice_structure``.

    Attributes:
        name (str, optional): Name of the model instance.
    """
    MODEL_TYPE: str | None = None

    def __init__(self, *args, **kwargs):
        self.name = kwargs.get("name", None)

    def extra_sites(self, event_library):
        """Sites each event's value depends on beyond its own, or ``None`` for none.

        The simulator updates an event's rate when one of its sites changes:
        its ``mobile_site_indices`` and ``local_site_indices``, plus these.
        Override this in models whose values use sites beyond those (e.g. a
        long-ranged external energy model); return one site list per event.
        """
        return None

    @property
    def uses_local_sites(self) -> bool:
        """Whether an event's value reads the occupations of its local sites.

        ``False`` means it depends only on the event's two end sites (and
        ``extra_sites``, if any), so the simulator leaves the local sites out
        of the event dependencies: fewer rates to update after each step.
        """
        return True

    def initialize_state(self, *, state, event_library=None, settings=None) -> None:
        """Build model-side caches from the starting state, once per run.

        Stateless models ignore this hook. Stateful adapters build their own
        occupation representation here instead of in every rate evaluation.
        """
        return None

    def apply_event(self, *, event, state) -> None:
        """Commit an accepted event (already applied to ``state``) to model-side state.

        Stateless models ignore this hook. Stateful adapters update only the
        changed sites here so their caches stay aligned with ``state``.
        """
        return None

    @staticmethod
    def load(model_file) -> "Model":
        """Load a model file of any model class.

        The class is the file's registered ``model_type``, else its
        ``@module``/``@class`` (models that are not registered).
        """
        payload = read_model_file(model_file)
        model_type = payload.pop("model_type", None)
        if model_type is not None:
            return model_class_for_type(model_type).from_dict(payload)
        if "@module" in payload and "@class" in payload:
            return model_class_for_payload(payload).from_dict(payload)
        raise ValueError(f"{model_file} names no model class (model_type or @module/@class)")

    def __str__(self):
        """Return a compact string representation."""
        return self.__repr__()
    
    def __repr__(self):
        """Return a compact debug representation."""
        name = getattr(self, "name", None)
        if name is None:
            return f"{self.__class__.__name__}()"
        return f"{self.__class__.__name__}(name={name!r})"
    
    @abstractmethod
    def as_dict(self):
        """
        Convert the model object to a dictionary representation.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @classmethod
    @abstractmethod
    def from_dict(cls, d):
        """
        Create a model object from a dictionary representation.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @classmethod
    def from_file(cls, fname):
        """Load a model file written by ``to``.

        Called on ``Model`` (or ``RateModel``, ``PropertyModel``,
        ``BarrierModel``), the model class is taken from the file (see ``load``).
        """
        if cls in (Model, RateModel, PropertyModel, BarrierModel):
            return Model.load(fname)
        logger.info("Loading %s from: %s", cls.__name__, fname)
        payload = read_model_file(fname)
        payload.pop("model_type", None)
        return cls.from_dict(payload)

    def to(self, fname, indent: int = 2):
        """Write the model file: the ``as_dict`` payload with the model-file header."""
        logger.info("Saving %s to: %s", self.__class__.__name__, fname)
        extra = {"model_type": self.MODEL_TYPE} if self.MODEL_TYPE is not None else {}
        dumpfn(with_file_header(self.as_dict(), MODEL_FILETYPE, MODEL_FORMAT_VERSION, **extra), fname, indent=indent)


def read_model_file(fname) -> dict:
    """The payload of a model file (with its ``model_type``, if any), after checking its header."""
    return strip_file_header(
        load_raw_data(fname), MODEL_FILETYPE, MODEL_FORMAT_VERSION, fname,
        hint="Rebuild and fit the model with this kMCpy (see the 0.5.0 changes in CHANGELOG.md).",
    )


class PropertyModel(Model):
    """A model that gives one number per event, e.g. ``E_KRA`` or ``Delta E`` in meV.

    The value is for the event as it would happen from the current
    occupation of ``state``; a model whose value depends on the direction
    reads it from the occupation itself.
    """

    unit: str = "meV"

    @abstractmethod
    def predict(self, *, events, event_indices, state) -> np.ndarray:
        """Values of ``events[i]`` for each ``i`` in ``event_indices``, in ``unit``."""


class RateModel(Model):
    """A model that gives event rates in Hz: what a simulation runs on.

    ``compute_rates`` is batched, the same shape the simulation's hot loop
    uses; ``compute_rate`` derives one event's rate from it.
    """

    @abstractmethod
    def compute_rates(self, *, events, event_indices, settings, state) -> np.ndarray:
        """Rates in Hz of ``events[i]`` for each ``i`` in ``event_indices``.

        The simulation calls this once for all events, then after every step
        for the events that depend on it. ``settings`` is the run's
        ``SimulationSettings`` (temperature, attempt frequency, ...).
        """

    def compute_rate(self, *, event, settings, state) -> float:
        """Rate in Hz of one event (``compute_rates`` for that event)."""
        return float(
            self.compute_rates(
                events=[event], event_indices=np.zeros(1, dtype=np.int64), settings=settings, state=state
            )[0]
        )

    def compiled_rates(self, *, events, settings, state) -> "CompiledRates | None":
        """Return this model's rates as a ``CompiledRates`` kernel, or ``None``.

        With a kernel, KMC runs whole stretches of steps in compiled code
        instead of calling ``compute_rates`` and ``apply_event`` per step;
        ``apply_event`` is then not called for those steps. Models without
        one (the default) run step by step in Python. Experimental.
        """
        return None


class BarrierModel(RateModel):
    """A rate model whose rates come from barriers: ``rate = nu exp(-E / kT)``.

    Subclasses give barriers in meV (``compute_barriers``); the Arrhenius
    step, with the attempt frequency and temperature of the settings, is
    done here. An event that cannot happen from the current occupation (hop
    direction 0) has rate 0 and its barrier is not used.
    """

    @abstractmethod
    def compute_barriers(self, *, events, event_indices, settings, state) -> np.ndarray:
        """Barriers in meV of ``events[i]`` for each ``i`` in ``event_indices``.

        Only called for events that can happen from the current occupation.
        """

    def compute_rates(self, *, events, event_indices, settings, state) -> np.ndarray:
        event_indices = np.asarray(event_indices, dtype=np.int64)
        occupations = state.occupations
        possible = np.array(
            [event_direction(occupations, events[index]) != 0 for index in event_indices], dtype=bool
        )
        rates = np.zeros(len(event_indices), dtype=np.float64)
        if possible.any():
            barriers = np.asarray(
                self.compute_barriers(
                    events=events, event_indices=event_indices[possible], settings=settings, state=state
                ),
                dtype=np.float64,
            )
            attempt_frequency = float(settings.attempt_frequency)
            k_times_temperature = float(BOLTZMANN_CONSTANT_MEV_PER_K * settings.temperature)
            rates[possible] = [
                arrhenius_rate(attempt_frequency, float(barrier), k_times_temperature) for barrier in barriers
            ]
        return rates
