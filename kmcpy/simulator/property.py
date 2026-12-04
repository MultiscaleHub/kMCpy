"""Property sampling during a run: schedules, attached properties and built-in metrics.

``PropertySpec`` is one attached property (a callback with its schedule and
storage limits, validated when made); ``PropertyPlan`` collects the run's
sampling schedule, built-in switches and attached properties, which the
``Tracker`` follows. ``schedule_due`` is the one predicate behind both the
Python steps (``should_trigger``) and the compiled steps.
``compute_transport_properties`` gives the built-in metrics of the series.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

import numba as nb
import numpy as np

from kmcpy.units import (
    ANGSTROM_SQUARED_TO_CM_SQUARED,
    BOLTZMANN_CONSTANT_MEV_PER_K,
    CONDUCTIVITY_MS_PER_CM_FACTOR,
)

if TYPE_CHECKING:
    from kmcpy.simulator.state import SimulationState


BUILTIN_PROPERTY_FIELDS = (
    "msd",
    "jump_diffusivity",
    "tracer_diffusivity",
    "conductivity",
    "havens_ratio",
    "correlation_factor",
)


@dataclass
class PropertySpec:
    """One attached property: ``callback(state, step, time)`` and when to call it.

    Checked when made: ``callback`` is callable, the schedule and
    ``max_records`` are positive, and ``name`` (default: the callback's
    ``__name__``) is not a built-in property. Without ``interval`` and
    ``time_interval`` the run's sampling schedule applies.
    ``last_trigger_time`` is run state, set by the tracker.
    """

    callback: Callable[["SimulationState", int, float], Any]
    name: Optional[str] = None
    interval: Optional[int] = None
    time_interval: Optional[float] = None
    store: bool = True
    max_records: Optional[int] = None
    enabled: bool = True
    on_error: Optional[Callable[[Exception, "SimulationState", int, float], bool]] = None
    last_trigger_time: Optional[float] = None

    def __post_init__(self) -> None:
        if not callable(self.callback):
            raise TypeError("func must be callable")
        validate_schedule(interval=self.interval, time_interval=self.time_interval)
        if self.max_records is not None:
            if not isinstance(self.max_records, int):
                raise TypeError("max_records must be an integer")
            if self.max_records <= 0:
                raise ValueError("max_records must be a positive integer")
        if self.name is None:
            self.name = getattr(self.callback, "__name__", "attached_property")
        if self.name in BUILTIN_PROPERTY_FIELDS:
            raise ValueError(f"'{self.name}' is reserved for built-in properties")
        self.enabled = bool(self.enabled)

    def append_record(self, records: list["PropertyRecord"], step: int, sim_time: float, value: Any) -> None:
        """Append one value to ``records``, keeping at most ``max_records`` (the latest)."""
        records.append(PropertyRecord(name=self.name, step=int(step), time=float(sim_time), value=value))
        if self.max_records is not None and len(records) > self.max_records:
            del records[0 : len(records) - self.max_records]


@dataclass
class PropertyRecord:
    """Stored callback output for one sampling point."""

    name: str
    step: int
    time: float
    value: Any



def validate_schedule(interval: Optional[int], time_interval: Optional[float]) -> None:
    """Validate callback scheduling parameters."""
    if interval is not None:
        if not isinstance(interval, int):
            raise TypeError("interval must be an integer")
        if interval <= 0:
            raise ValueError("interval must be a positive integer")

    if time_interval is not None and time_interval <= 0:
        raise ValueError("time_interval must be positive")


@nb.njit(cache=True)
def schedule_due(
    step: int,
    sim_time: float,
    interval: int,
    time_interval: float,
    last_trigger_time: float,
) -> bool:
    """Return whether a property schedule is due at ``step``/``sim_time``.

    The one predicate behind both ``should_trigger`` (Python steps) and the
    compiled steps, so both stop at the same steps. ``interval`` 0 means no
    step schedule, ``time_interval`` 0.0 no time schedule, and a NaN
    ``last_trigger_time`` that the property has not run yet.
    """
    if interval > 0 and step > 0 and step % interval == 0:
        return True
    if time_interval > 0.0:
        if math.isnan(last_trigger_time):
            return sim_time >= time_interval
        return (sim_time - last_trigger_time) >= time_interval
    return False


def should_trigger(
    step: int,
    sim_time: float,
    interval: Optional[int],
    time_interval: Optional[float],
    last_trigger_time: Optional[float],
) -> bool:
    """Return whether a scheduled property should execute (``None``: not set)."""
    # The pure-Python body of the compiled predicate: same arithmetic, no
    # numba call overhead on every Python step.
    return schedule_due.py_func(
        step,
        sim_time,
        interval or 0,
        time_interval or 0.0,
        math.nan if last_trigger_time is None else last_trigger_time,
    )


class PropertyPlan:
    """
    Property sampling recipe for a KMC run.

    The plan stores user intent: global cadence, enabled built-in fields, and
    custom callback registrations. Runtime sampling state and stored records
    belong to the Tracker.
    """

    def __init__(
        self,
        interval: Optional[int] = None,
        time_interval: Optional[float] = None,
        builtin_enabled: Mapping[str, bool] | None = None,
    ) -> None:
        validate_schedule(interval=interval, time_interval=time_interval)
        self._global_interval = interval
        self._global_time_interval = time_interval
        self._enabled_builtin_properties = {
            name: True for name in BUILTIN_PROPERTY_FIELDS
        }
        self._attached_properties: dict[str, PropertySpec] = {}
        if builtin_enabled:
            for name, enabled in builtin_enabled.items():
                self.set_property_enabled(name, bool(enabled))

    @property
    def global_interval(self) -> Optional[int]:
        """Return the configured global step interval."""
        return self._global_interval

    @property
    def global_time_interval(self) -> Optional[float]:
        """Return the configured global simulation-time interval."""
        return self._global_time_interval

    @property
    def builtin_enabled(self) -> dict[str, bool]:
        """Return a copy of built-in property enablement flags."""
        return self._enabled_builtin_properties.copy()

    def attach(
        self,
        func: Callable[["SimulationState", int, float], Any],
        interval: Optional[int] = None,
        time_interval: Optional[float] = None,
        name: Optional[str] = None,
        store: bool = True,
        max_records: Optional[int] = None,
        on_error: Optional[Callable[[Exception, "SimulationState", int, float], bool]] = None,
        enabled: bool = True,
    ) -> str:
        """Register a custom property callback in the plan."""
        spec = PropertySpec(
            func,
            name=name,
            interval=interval,
            time_interval=time_interval,
            store=store,
            max_records=max_records,
            on_error=on_error,
            enabled=enabled,
        )
        if spec.name in self._attached_properties:
            raise ValueError(f"Property '{spec.name}' is already attached")
        self._attached_properties[spec.name] = spec
        return spec.name

    def set_property_enabled(self, name: str, enabled: bool) -> None:
        """Enable or disable one built-in field or custom callback."""
        if name in self._enabled_builtin_properties:
            self._enabled_builtin_properties[name] = bool(enabled)
        elif name in self._attached_properties:
            self._attached_properties[name].enabled = bool(enabled)
        else:
            raise ValueError(f"Unknown property '{name}'")

    def fresh_attachment_specs(self) -> list[PropertySpec]:
        """
        Return callback specs with runtime sampling counters reset.

        Trackers mutate ``last_trigger_time`` while
        sampling, so each run must receive fresh spec objects.
        """
        return [
            replace(spec, last_trigger_time=None)
            for spec in self._attached_properties.values()
        ]


def _is_enabled(enabled: Mapping[str, bool] | None, name: str) -> bool:
    """Return True when a metric is enabled under the provided toggle map."""
    if enabled is None:
        return True
    return bool(enabled.get(name, True))


def compute_transport_properties(
    displacement: np.ndarray,
    squared_hop_sum: np.ndarray,
    *,
    sim_time: float,
    dimension: int,
    n_mobile_ion_specie: int,
    volume: float,
    mobile_ion_charge: float,
    temperature: float,
    enabled: Mapping[str, bool] | None = None,
) -> dict[str, float]:
    """Compute built-in transport properties from trajectory state.

    ``displacement`` is the total displacement of each mobile ion and
    ``squared_hop_sum`` the sum of its squared hop lengths. The correlation
    factor is a ratio of sums over ions, sum |r_i|^2 / sum_i sum_k |d_ik|^2,
    so every hop counts with its own length and ions that never hopped add
    nothing; it is NaN before the first hop.

    Unit conventions:
        displacement: Angstrom
        squared_hop_sum: Angstrom^2
        sim_time: s
        volume: Angstrom^3
        mobile_ion_charge: units of the absolute elementary charge
        temperature: K

    Returned units are defined by ``TRANSPORT_PROPERTY_UNITS``:
        msd: Angstrom^2
        jump_diffusivity: cm^2/s
        tracer_diffusivity: cm^2/s
        conductivity: mS/cm
        havens_ratio: dimensionless
        correlation_factor: dimensionless
    """
    nan = float("nan")

    displacement_norm_sq = np.linalg.norm(displacement, axis=1) ** 2
    msd_internal = float(np.mean(displacement_norm_sq))

    if sim_time > 0 and n_mobile_ion_specie > 0:
        displacement_vector_tot = np.linalg.norm(np.sum(displacement, axis=0))
        jump_diffusivity_internal = (
            displacement_vector_tot**2
            / (2 * dimension * sim_time * n_mobile_ion_specie)
            * ANGSTROM_SQUARED_TO_CM_SQUARED
        )
        tracer_diffusivity_internal = (
            msd_internal
            / (2 * dimension * sim_time)
            * ANGSTROM_SQUARED_TO_CM_SQUARED
        )
    else:
        jump_diffusivity_internal = nan
        tracer_diffusivity_internal = nan

    conductivity_internal = nan
    if np.isfinite(jump_diffusivity_internal):
        n_carrier = n_mobile_ion_specie / volume
        conductivity_internal = (
            jump_diffusivity_internal
            * n_carrier
            * mobile_ion_charge**2
            / (BOLTZMANN_CONSTANT_MEV_PER_K * temperature)
            * CONDUCTIVITY_MS_PER_CM_FACTOR
        )

    havens_ratio_internal = nan
    if (
        np.isfinite(jump_diffusivity_internal)
        and np.isfinite(tracer_diffusivity_internal)
        and jump_diffusivity_internal != 0
    ):
        havens_ratio_internal = tracer_diffusivity_internal / jump_diffusivity_internal

    total_squared_hops = float(np.sum(squared_hop_sum))
    correlation_factor_internal = (
        float(np.sum(displacement_norm_sq)) / total_squared_hops if total_squared_hops > 0 else nan
    )

    return {
        "msd": msd_internal if _is_enabled(enabled, "msd") else nan,
        "jump_diffusivity": (
            jump_diffusivity_internal if _is_enabled(enabled, "jump_diffusivity") else nan
        ),
        "tracer_diffusivity": (
            tracer_diffusivity_internal if _is_enabled(enabled, "tracer_diffusivity") else nan
        ),
        "conductivity": (
            conductivity_internal if _is_enabled(enabled, "conductivity") else nan
        ),
        "havens_ratio": (
            havens_ratio_internal if _is_enabled(enabled, "havens_ratio") else nan
        ),
        "correlation_factor": (
            correlation_factor_internal if _is_enabled(enabled, "correlation_factor") else nan
        ),
    }
