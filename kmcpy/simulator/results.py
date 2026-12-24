"""Results of a run: ``Results``.

``Simulation.run`` returns a ``Results``; ``Results.from_file`` reads one
back from the HDF5 result file (layout: ``kmcpy.simulator.result_file``).
A recorded trajectory is a ``kmcpy.simulator.trajectory.Trajectory``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import h5py
import numpy as np

from kmcpy.simulator.result_file import (
    EVENT_LIBRARY_ARRAYS,
    RESULT_UNITS,
    RESULTS_FILETYPE,
    RESULTS_FORMAT_VERSION,
    SERIES_FIELDS,
    LatticeResultsWriter,
    library_versions,
    read_blocks,
    read_series_and_properties,
)
from kmcpy.simulator.trajectory import ArraySource, Trajectory
from kmcpy.simulator.transport import (
    BLOCK_FIELDS,
    TRANSPORT_ESTIMATORS,
    TransportEstimate,
    TransportSystem,
)

if TYPE_CHECKING:
    import pandas as pd

    from kmcpy.simulator.settings import SimulationSettings
    from kmcpy.structure.occupation import Occupation


class Results:
    """What a run recorded (data only).

    Attributes:
        series: Every sample of the built-in properties (``pandas.DataFrame``;
            units in ``units``).
        series_data, block_data: The columns of ``series`` and ``blocks`` as
            numpy arrays by name, without loading pandas.
        properties: Attached properties: name -> list of
            ``{"step", "time", "value"}`` records.
        units: Unit of each quantity.
        settings: The run's ``SimulationSettings``.
        simulation: The simulation input (``Simulation.as_dict()``).
        versions: kMCpy, numpy, numba and h5py versions of the run.
        random_seed: Seed of the run.
        complete: ``False`` if the run stopped before the end.
        final_occupation: Occupation at the end (an ``Occupation``), to
            continue with ``Simulation(..., occupation=results.final_occupation)``.
        final_displacement: Displacement of each mobile ion in Angstrom
            ``[ions, 3]``.
        final_hop_counter: Hops of each mobile ion.
        final_step, final_time: Steps (equilibration included) and simulated
            time in s at the end.
        trajectory: A ``Trajectory``, or ``None`` if none was recorded.
        path: The result file, if one was written or read.
    """

    def __init__(
        self,
        *,
        settings: "SimulationSettings",
        simulation: Mapping[str, Any],
        series: Mapping[str, Sequence[float]],
        properties: Mapping[str, list[dict[str, Any]]],
        final_occupation: "Occupation | np.ndarray",
        final_displacement: np.ndarray,
        final_hop_counter: np.ndarray,
        final_step: int,
        final_time: float,
        trajectory: Trajectory | None = None,
        units: Mapping[str, str] | None = None,
        versions: Mapping[str, str] | None = None,
        complete: bool = True,
        path: Path | None = None,
        blocks: Mapping[str, Sequence[float]] | None = None,
        transport_system: TransportSystem | None = None,
        final_squared_hop_sum: np.ndarray | None = None,
    ) -> None:
        self.settings = settings
        self.simulation = dict(simulation)
        self.series_data = {name: np.asarray(series.get(name, ()), dtype=np.float64) for name in SERIES_FIELDS}
        self.properties = {name: list(records) for name, records in properties.items()}
        self.final_occupation = final_occupation
        self.final_displacement = np.asarray(final_displacement, dtype=np.float64)
        self.final_hop_counter = np.asarray(final_hop_counter, dtype=np.int64)
        # Sum of squared hop lengths of each ion (Angstrom^2), for the correlation factor.
        self.final_squared_hop_sum = (
            np.asarray(final_squared_hop_sum, dtype=np.float64) if final_squared_hop_sum is not None else None
        )
        self.final_step = int(final_step)
        self.final_time = float(final_time)
        self.trajectory = trajectory
        self.units = dict(units) if units is not None else dict(RESULT_UNITS)
        self.versions = dict(versions) if versions is not None else library_versions()
        self.complete = bool(complete)
        self.path = path
        blocks = blocks or {}
        self.block_data = {name: np.asarray(blocks.get(name, ()), dtype=np.float64) for name in BLOCK_FIELDS}
        self.transport_system = transport_system
        self._estimates: dict[str, TransportEstimate] = {}

    @property
    def blocks(self) -> pd.DataFrame:
        """Displacements recorded per block of the production run, one row per block.

        Columns: ``start_step``, ``end_step``, ``start_time``, ``end_time``
        (s), ``total_displacement_x/y/z`` (dR of all mobile ions together,
        Angstrom), ``squared_displacement_sum`` (sum_i |dr_i|^2, Angstrom^2)
        and ``squared_hop_sum`` (sum of squared hop lengths, Angstrom^2).
        """
        import pandas as pd  # slow to load; the data itself is in block_data

        return pd.DataFrame(self.block_data)

    def transport(self, estimator: str | None = None) -> TransportEstimate:
        """Transport coefficients with errors from ``estimator``.

        ``"blocks"`` (jackknife over the ``n_blocks`` blocks), ``"start"``
        (from the start of production, no errors) or a registered estimator
        (``kmcpy.simulator.transport.register_transport_estimator``);
        default: the ``transport_estimator`` setting.
        """
        name = estimator or self.settings.transport_estimator
        if name not in self._estimates:
            self._estimates[name] = TRANSPORT_ESTIMATORS.load(name)(self)
        return self._estimates[name]

    @property
    def random_seed(self) -> int | None:
        return self.settings.random_seed

    @property
    def series(self) -> pd.DataFrame:
        """All samples of the built-in properties, one row per sample."""
        import pandas as pd  # slow to load; the data itself is in series_data

        return pd.DataFrame(self.series_data)

    def _last(self, name: str) -> float:
        values = self.series_data[name]
        return float(values[-1]) if len(values) else math.nan

    @property
    def time(self) -> float:
        """Simulated time of the last sample in s."""
        return self._last("time")

    @property
    def msd(self) -> float:
        """Mean squared displacement of the mobile ions at the last sample in Angstrom^2."""
        return self._last("msd")

    @property
    def jump_diffusivity(self) -> float:
        """Jump diffusivity in cm^2/s (``transport()``; error in ``jump_diffusivity_error``)."""
        return self.transport().jump_diffusivity

    @property
    def jump_diffusivity_error(self) -> float:
        return self.transport().jump_diffusivity_error

    @property
    def tracer_diffusivity(self) -> float:
        """Tracer diffusivity in cm^2/s (``transport()``)."""
        return self.transport().tracer_diffusivity

    @property
    def tracer_diffusivity_error(self) -> float:
        return self.transport().tracer_diffusivity_error

    @property
    def conductivity(self) -> float:
        """Conductivity in mS/cm (``transport()``)."""
        return self.transport().conductivity

    @property
    def conductivity_error(self) -> float:
        return self.transport().conductivity_error

    @property
    def havens_ratio(self) -> float:
        """Haven ratio D_tracer / D_jump (``transport()``)."""
        return self.transport().havens_ratio

    @property
    def havens_ratio_error(self) -> float:
        return self.transport().havens_ratio_error

    @property
    def correlation_factor(self) -> float:
        """Correlation factor (``transport()``)."""
        return self.transport().correlation_factor

    @property
    def correlation_factor_error(self) -> float:
        return self.transport().correlation_factor_error

    def __repr__(self) -> str:
        state = "complete" if self.complete else "incomplete"
        return (
            f"Results({self.settings.name!r}, {len(self.series_data['time'])} samples, "
            f"time={self.time:.4g} s, {state})"
        )

    def to(self, path: str | Path) -> None:
        """Write everything to one HDF5 result file."""
        trajectory = self.trajectory
        writer = LatticeResultsWriter(
            path,
            settings=self.settings,
            simulation=self.simulation,
            event_sites=trajectory.event_sites if trajectory is not None else None,
            versions=self.versions,
            units=self.units,
        )
        try:
            writer.append_series({name: values.tolist() for name, values in self.series_data.items()})
            if self.transport_system is not None:
                writer.write_blocks(self.block_data, self.transport_system)
            writer.write_properties(self.properties)
            if trajectory is not None:
                writer.start_trajectory(
                    keyframe_interval=trajectory.keyframe_interval,
                    start_step=trajectory.start_step,
                    n_sites=len(_values(self.final_occupation)),
                    n_events=len(trajectory.event_sites) if trajectory.has_events else None,
                )
                for step, time, occupation in trajectory.frames():
                    writer.append_keyframe(step, time, _values(occupation))
                if trajectory.has_events:
                    writer.append_events(trajectory.events, trajectory.times)
            writer.write_final(
                _values(self.final_occupation),
                self.final_displacement,
                self.final_hop_counter,
                step=self.final_step,
                time=self.final_time,
                squared_hop_sum=self.final_squared_hop_sum,
            )
            writer.finish(complete=self.complete)
        finally:
            writer.close()

    @classmethod
    def from_file(cls, path: str | Path) -> "Results":
        """Read a result file written by a run or by ``Results.to``."""
        from kmcpy.simulator.settings import SimulationSettings

        path = Path(path)
        with h5py.File(path, "r") as handle:
            if handle.attrs.get("filetype") != RESULTS_FILETYPE:
                raise ValueError(f"{path} is not a kMCpy result file")
            version = int(handle.attrs["format_version"])
            if version > RESULTS_FORMAT_VERSION:
                raise ValueError(
                    f"{path} has result format {version}; this kMCpy reads up to "
                    f"{RESULTS_FORMAT_VERSION}. Update kMCpy."
                )
            simulation = json.loads(handle["simulation"][()])
            events = simulation.get("events")
            if isinstance(events, dict) and "arrays_in" in events:
                group = handle[events.pop("arrays_in")]
                events.update({name: group[name][()] for name in EVENT_LIBRARY_ARRAYS})
            occupation = simulation.get("occupation")
            if isinstance(occupation, dict) and "values_in" in occupation:
                occupation["values"] = handle[occupation.pop("values_in")][()].tolist()
            units = {key: str(value) for key, value in handle["units"].attrs.items()}
            versions = {
                name: str(handle.attrs[f"{name}_version"])
                for name in ("kmcpy", "numpy", "numba", "h5py")
                if f"{name}_version" in handle.attrs
            }
            series, properties = read_series_and_properties(handle)
            blocks, transport_system = read_blocks(handle)
            final = handle["final"]
            occupation = final["occupation"][()].astype(np.int64)
            displacement = final["displacement"][()]
            hop_counter = final["hop_counter"][()]
            squared_hop_sum = final["squared_hop_sum"][()] if "squared_hop_sum" in final else None
            final_step = int(final.attrs["step"])
            final_time = float(final.attrs["time"])
            event_sites = handle["events/sites"][()] if "events/sites" in handle else None
            complete = bool(handle.attrs["complete"])
            trajectory_attrs = dict(handle["trajectory"].attrs) if "trajectory" in handle else None

        settings = SimulationSettings.from_dict(_settings_from_simulation(simulation))
        lattice = _lattice_from_simulation(simulation)
        final_occupation = occupation
        if lattice is not None:
            from kmcpy.structure.occupation import Occupation

            final_occupation = Occupation(lattice, occupation)
        trajectory = None
        if trajectory_attrs is not None:
            trajectory = Trajectory(
                ArraySource(path=path),
                keyframe_interval=int(trajectory_attrs["keyframe_interval"]),
                start_step=int(trajectory_attrs["start_step"]),
                event_sites=event_sites,
                lattice_structure=lattice,
            )
        return cls(
            settings=settings,
            simulation=simulation,
            series=series,
            properties=properties,
            final_occupation=final_occupation,
            final_displacement=displacement,
            final_hop_counter=hop_counter,
            final_step=final_step,
            final_time=final_time,
            trajectory=trajectory,
            units=units,
            versions=versions,
            complete=complete,
            path=path,
            blocks=blocks,
            transport_system=transport_system,
            final_squared_hop_sum=squared_hop_sum,
        )


def _values(occupation) -> np.ndarray:
    values = getattr(occupation, "values", occupation)
    return np.asarray(values, dtype=np.int64)


def _settings_from_simulation(simulation: Mapping[str, Any]) -> dict[str, Any]:
    run = dict(simulation.get("run") or {})
    run.pop("output", None)
    return run


def _lattice_from_simulation(simulation: Mapping[str, Any]):
    """The lattice structure recorded in a simulation dict, when it is embedded."""
    lattice = simulation.get("lattice_structure")
    if not isinstance(lattice, Mapping) or not isinstance(lattice.get("structure"), Mapping):
        return None
    from kmcpy.simulator.input_file import lattice_structure_from_spec

    return lattice_structure_from_spec(lattice, Path("."))


def default_output(settings: "SimulationSettings") -> Path:
    """The result file ``kmcpy run`` writes when given no output: ``<name>.h5`` in the working directory."""
    return Path(f"{settings.name}.h5")


