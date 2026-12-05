"""The HDF5 result file: its layout, writers and readers.

``Results.to`` and a running simulation write it with ``ResultsWriter`` /
``LatticeResultsWriter``; ``Results.from_file`` reads it back. A run with ``output=`` writes one HDF5 file while it runs (layout
below; every ``write_interval`` seconds of wall time, after the pass in
which it passes), so a run stopped early keeps what was already written;
the file is marked ``complete`` at the end.

::

    run.h5
    ├── attrs: filetype="kmcpy.results", format_version, kmcpy_version,
    │          numpy_version, numba_version, h5py_version, random_seed, complete
    ├── simulation            JSON text: Simulation.as_dict() (inputs and settings)
    ├── units                 attrs: quantity -> unit
    ├── series/               time, msd, jump_diffusivity, ..., total_displacement_x/y/z
    │                         (1-D float64; values from the start of production)
    ├── blocks/               start_step, end_step, start_time, end_time,
    │                         total_displacement_x/y/z, squared_displacement_sum,
    │                         squared_hop_sum (1-D float64, one entry per block);
    │                         attrs n_ions, volume, charge, temperature, dimension
    ├── properties/<name>/    step (int64), time (float64), value (numeric, or
    │                         JSON text for other values)
    ├── final/                occupation (int8), displacement (float64 [ions, 3]),
    │                         hop_counter (int64), squared_hop_sum (float64 [ions]),
    │                         step, time
    ├── events/sites          int32 [n_events, 2]: the two sites of each event, to
    │                         replay the event log (only with trajectory_events)
    ├── events/library/       the index arrays of an EventLibrary given as events
    │                         (mobile_site_indices, local_offsets, local_sites; the
    │                         simulation JSON refers to them with "arrays_in")
    ├── initial/occupation    the occupation the run started from (the simulation
    │                         JSON refers to it with "values_in")
    └── trajectory/           only with trajectory_keyframe_interval;
        │                     attrs keyframe_interval, start_step, includes_equilibration
        ├── keyframe_step         int64 [k]
        ├── keyframe_time         float64 [k]
        ├── keyframe_occupation   int8 [k, n_active_sites]
        ├── event                 int32 [n_steps]   only with trajectory_events
        └── time                  float64 [n_steps] only with trajectory_events

Index datasets are ``int32``, or ``int64`` beyond 2**31 sites or events.
Occupations are species indices of the active sites. Numeric datasets are
chunked and compressed. A change to the layout increases ``format_version``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import h5py
import numpy as np
from monty.json import jsanitize

from kmcpy.event.library import index_dtype
from kmcpy.simulator.transport import BLOCK_FIELDS, TransportSystem
from kmcpy.structure.occupation import occupation_dtype
from kmcpy.units import TRANSPORT_PROPERTY_UNITS

if TYPE_CHECKING:
    from kmcpy.simulator.settings import SimulationSettings


RESULTS_FILETYPE = "kmcpy.results"


RESULTS_FORMAT_VERSION = 1


SERIES_FIELDS = (
    "time",
    "msd",
    "jump_diffusivity",
    "tracer_diffusivity",
    "conductivity",
    "havens_ratio",
    "correlation_factor",
    # R(t) = sum_i r_i, the displacement of all mobile ions together.
    "total_displacement_x",
    "total_displacement_y",
    "total_displacement_z",
)


RESULT_UNITS = {
    **TRANSPORT_PROPERTY_UNITS,
    "total_displacement_x": "Angstrom",
    "total_displacement_y": "Angstrom",
    "total_displacement_z": "Angstrom",
    **{f"block_{name}": unit for name, unit in BLOCK_FIELDS.items() if unit},
    "displacement": "Angstrom",
    "keyframe_time": "s",
}


_COMPRESSION = {"compression": "gzip", "compression_opts": 4}


# Index arrays of an EventLibrary in the simulation record, stored as datasets.
EVENT_LIBRARY_ARRAYS = ("mobile_site_indices", "local_offsets", "local_sites")
#: Dataset of the initial occupation of the recorded simulation.
INITIAL_OCCUPATION = "initial/occupation"


def library_versions() -> dict[str, str]:
    import numba

    from kmcpy._version import __version__

    return {
        "kmcpy": __version__,
        "numpy": np.__version__,
        "numba": numba.__version__,
        "h5py": h5py.__version__,
    }


def read_series_and_properties(
    source: "str | Path | h5py.File",
) -> tuple[dict[str, np.ndarray], dict[str, list[dict[str, Any]]]]:
    """The sampled series and the attached-property records of a result file (a path or an open file)."""
    if not isinstance(source, h5py.File):
        with h5py.File(source, "r") as handle:
            return read_series_and_properties(handle)
    handle = source
    series = {name: handle[f"series/{name}"][()] for name in SERIES_FIELDS if f"series/{name}" in handle}
    properties = {name: _read_property(group) for name, group in handle.get("properties", {}).items()}
    return series, properties


def _read_property(group: h5py.Group) -> list[dict[str, Any]]:
    steps = group["step"][()]
    times = group["time"][()]
    if group.attrs.get("encoding") == "json":
        values = [json.loads(text) for text in group["value"].asstr()[()]]
    else:
        stored = group["value"][()]
        values = [stored[index] if stored.ndim > 1 else stored[index].item() for index in range(len(steps))]
    return [
        {"step": int(step), "time": float(time), "value": value}
        for step, time, value in zip(steps, times, values)
    ]


def read_blocks(handle: h5py.File) -> tuple[dict[str, np.ndarray], TransportSystem | None]:
    group = handle.get("blocks")
    if group is None:
        return {}, None
    blocks = {name: group[name][()] for name in BLOCK_FIELDS if name in group}
    return blocks, TransportSystem.from_dict(dict(group.attrs))


def _numeric(value: Any) -> np.ndarray | None:
    """``value`` as a numeric array, or ``None`` if it is not numeric."""
    if isinstance(value, (str, bytes)) or value is None:
        return None
    try:
        array = np.asarray(value)
    except (ValueError, TypeError):
        return None
    if array.dtype.kind not in "biuf":
        return None
    return array


def _json_text(value: Any) -> str:
    return json.dumps(jsanitize(value, strict=False, allow_bson=False), default=repr)


class ResultsWriter:
    """Writes the parts of a result file that any KMC run has (internal).

    Settings, input, units, versions, the ``series``, attached properties,
    the transport blocks, the final per-ion displacements and the
    ``complete`` flag, block by block (see the module docstring). Lattice
    runs use ``LatticeResultsWriter``, which adds the event sites,
    occupations and trajectory; an off-lattice code can write the shared
    part with this class.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        settings: "SimulationSettings",
        simulation: Mapping[str, Any],
        versions: Mapping[str, str] | None = None,
        units: Mapping[str, str] | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = h5py.File(self.path, "w")
        handle = self.handle
        handle.attrs["filetype"] = RESULTS_FILETYPE
        handle.attrs["format_version"] = RESULTS_FORMAT_VERSION
        for name, version in (versions or library_versions()).items():
            handle.attrs[f"{name}_version"] = version
        handle.attrs["random_seed"] = -1 if settings.random_seed is None else settings.random_seed
        handle.attrs["complete"] = False
        simulation = dict(simulation)
        events = simulation.get("events")
        if isinstance(events, Mapping) and events.get("@class") == "EventLibrary" and all(
            name in events for name in EVENT_LIBRARY_ARRAYS
        ):
            # Millions of events are far smaller (and faster) as compressed datasets than as JSON.
            for name in EVENT_LIBRARY_ARRAYS:
                handle.create_dataset(f"events/library/{name}", data=np.asarray(events[name]), **_COMPRESSION)
            simulation["events"] = {
                **{key: value for key, value in events.items() if key not in EVENT_LIBRARY_ARRAYS},
                "arrays_in": "events/library",
            }
        occupation = simulation.get("occupation")
        if isinstance(occupation, Mapping) and "values" in occupation:
            # The initial occupation, one value per active site: a compressed dataset, not JSON text.
            values = np.asarray(occupation["values"])
            handle.create_dataset(INITIAL_OCCUPATION, data=values.astype(occupation_dtype(int(values.max(initial=0)) + 1)), **_COMPRESSION)
            simulation["occupation"] = {
                **{key: value for key, value in occupation.items() if key != "values"},
                "values_in": INITIAL_OCCUPATION,
            }
        handle["simulation"] = json.dumps(jsanitize(simulation, strict=False, allow_bson=False))
        unit_group = handle.create_group("units")
        for quantity, unit in (units or RESULT_UNITS).items():
            unit_group.attrs[quantity] = unit
        series = handle.create_group("series")
        for name in SERIES_FIELDS:
            series.create_dataset(name, shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(4096,))
        handle.create_group("properties")
        self._property_modes: dict[str, str] = {}
        handle.flush()

    @staticmethod
    def _append(dataset: h5py.Dataset, values: np.ndarray) -> None:
        if len(values) == 0:
            return
        start = dataset.shape[0]
        dataset.resize(start + len(values), axis=0)
        dataset[start:] = values

    def append_series(self, rows: Mapping[str, Sequence[float]]) -> None:
        for name in SERIES_FIELDS:
            self._append(self.handle[f"series/{name}"], np.asarray(rows.get(name, ()), dtype=np.float64))

    def append_property(self, name: str, records: Sequence[Mapping[str, Any]]) -> None:
        """Append records of one attached property (numeric values, else JSON text)."""
        if not records:
            return
        group = self.handle["properties"].require_group(name)
        mode = self._property_modes.get(name)
        if mode is None:
            first = _numeric(records[0]["value"])
            mode = "numeric" if first is not None else "json"
            group.create_dataset("step", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(1024,))
            group.create_dataset("time", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,))
            if mode == "numeric":
                group.create_dataset(
                    "value",
                    shape=(0, *first.shape),
                    maxshape=(None, *first.shape),
                    dtype=np.float64 if first.dtype.kind == "f" else np.int64,
                    chunks=(max(1, min(1024, 2**20 // max(1, first.size * 8))), *first.shape),
                    **_COMPRESSION,
                )
            else:
                group.create_dataset(
                    "value", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype(), chunks=(256,)
                )
                group.attrs["encoding"] = "json"
            self._property_modes[name] = mode
        if mode == "numeric":
            shape = group["value"].shape[1:]
            arrays = [_numeric(record["value"]) for record in records]
            if any(array is None or array.shape != shape for array in arrays):
                self._convert_property_to_json(name)
                mode = "json"
        self._append(group["step"], np.array([record["step"] for record in records], dtype=np.int64))
        self._append(group["time"], np.array([record["time"] for record in records], dtype=np.float64))
        if mode == "numeric":
            self._append(group["value"], np.array(arrays, dtype=group["value"].dtype))
        else:
            self._append(group["value"], np.array([_json_text(record["value"]) for record in records], dtype=object))

    def _convert_property_to_json(self, name: str) -> None:
        group = self.handle[f"properties/{name}"]
        stored = group["value"][()]
        texts = [_json_text(stored[index].tolist()) for index in range(len(stored))]
        del group["value"]
        group.create_dataset(
            "value", data=np.array(texts, dtype=object), maxshape=(None,), dtype=h5py.string_dtype(), chunks=(256,)
        )
        group.attrs["encoding"] = "json"
        self._property_modes[name] = "json"

    def write_properties(self, properties: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
        """Replace the stored records of each property in ``properties``."""
        for name, records in properties.items():
            if name in self.handle["properties"]:
                del self.handle["properties"][name]
            self._property_modes.pop(name, None)
            self.append_property(name, records)

    def write_blocks(self, blocks: Mapping[str, Sequence[float]], system: TransportSystem) -> None:
        """Write (or overwrite) the block records and the transport constants."""
        if "blocks" in self.handle:
            del self.handle["blocks"]
        group = self.handle.create_group("blocks")
        for name in BLOCK_FIELDS:
            group.create_dataset(name, data=np.asarray(blocks.get(name, ()), dtype=np.float64))
        for key, value in system.as_dict().items():
            group.attrs[key] = value

    def write_final_displacements(
        self,
        displacement: np.ndarray,
        hop_counter: np.ndarray,
        *,
        step: int,
        time: float,
        squared_hop_sum: np.ndarray | None = None,
    ) -> h5py.Group:
        """Write (or overwrite) the ``final`` group: per-ion displacements and hop counts."""
        if "final" in self.handle:
            del self.handle["final"]
        group = self.handle.create_group("final")
        group.create_dataset("displacement", data=np.asarray(displacement, dtype=np.float64).reshape(-1, 3))
        group.create_dataset("hop_counter", data=np.asarray(hop_counter, dtype=np.int64))
        if squared_hop_sum is not None:
            group.create_dataset("squared_hop_sum", data=np.asarray(squared_hop_sum, dtype=np.float64))
        group.attrs["step"] = int(step)
        group.attrs["time"] = float(time)
        return group

    def flush(self) -> None:
        self.handle.flush()

    def finish(self, complete: bool = True) -> None:
        self.handle.attrs["complete"] = bool(complete)
        self.handle.flush()

    def close(self) -> None:
        if self.handle.id.valid:
            self.handle.close()


class LatticeResultsWriter(ResultsWriter):
    """``ResultsWriter`` plus the lattice parts: event sites, occupations, trajectory (internal)."""

    def __init__(self, path: str | Path, *, event_sites: np.ndarray | None, **options: Any) -> None:
        super().__init__(path, **options)
        if event_sites is not None:
            event_sites = np.asarray(event_sites)
            dtype = index_dtype(int(event_sites.max(initial=0)) + 1)
            self.handle.create_dataset("events/sites", data=event_sites.astype(dtype, copy=False), **_COMPRESSION)
        self.handle.flush()

    def start_trajectory(self, *, keyframe_interval: int, start_step: int, n_sites: int, n_events: int | None) -> None:
        """Start the trajectory group; with ``n_events`` (the library's event count) also the event log."""
        group = self.handle.create_group("trajectory")
        group.attrs["keyframe_interval"] = int(keyframe_interval)
        group.attrs["start_step"] = int(start_step)
        group.attrs["includes_equilibration"] = False
        group.create_dataset("keyframe_step", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(1024,))
        group.create_dataset("keyframe_time", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,))
        rows = max(1, min(64, 2**22 // max(1, n_sites)))
        group.create_dataset(
            "keyframe_occupation",
            shape=(0, n_sites),
            maxshape=(None, n_sites),
            dtype=np.int8,
            chunks=(rows, max(1, n_sites)),
            **_COMPRESSION,
        )
        if n_events is not None:
            group.create_dataset("event", shape=(0,), maxshape=(None,), dtype=index_dtype(n_events), chunks=(2**16,), **_COMPRESSION)
            group.create_dataset("time", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(2**16,), **_COMPRESSION)

    def append_keyframe(self, step: int, time: float, occupation: np.ndarray) -> None:
        group = self.handle["trajectory"]
        self._append(group["keyframe_step"], np.array([step], dtype=np.int64))
        self._append(group["keyframe_time"], np.array([time], dtype=np.float64))
        self._append(group["keyframe_occupation"], np.asarray(occupation, dtype=np.int8)[np.newaxis, :])

    def append_events(self, events: np.ndarray, times: np.ndarray) -> None:
        group = self.handle["trajectory"]
        self._append(group["event"], np.asarray(events, dtype=group["event"].dtype))
        self._append(group["time"], np.asarray(times, dtype=np.float64))

    def write_final(
        self,
        occupation: np.ndarray,
        displacement: np.ndarray,
        hop_counter: np.ndarray,
        *,
        step: int,
        time: float,
        squared_hop_sum: np.ndarray | None = None,
    ) -> None:
        """Write (or overwrite) the latest occupation, displacements and hop counts."""
        group = self.write_final_displacements(
            displacement, hop_counter, step=step, time=time, squared_hop_sum=squared_hop_sum
        )
        group.create_dataset("occupation", data=np.asarray(occupation, dtype=np.int8), **_COMPRESSION)
