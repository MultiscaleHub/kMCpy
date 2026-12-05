"""Describe a kMC simulation, then run it.

A simulation runs on one ``kmcpy.structure.LatticeStructure`` (every site
of the simulated supercell and the species it may hold) and has one
component per slot; any component that fits the slot can be used:

==========  =======================================================  ==========================
Slot        Accepts                                                  Built-in options
==========  =======================================================  ==========================
events      ``EventLibrary``, an event-file path, or an object with      ``HopEvents``
            ``generate(lattice_structure) -> EventLibrary``; may be
            omitted for a model that records its hop
            (``LCEBarrierModel.build``)
model       a rate model object or a model-file path (any            ``RuleBarrierModel``,
            registered model type)                                   ``LCEBarrierModel``, ...
occupation  an ``Occupation``, an ASE ``Atoms``, an ordered          ``Occupation.random``
            pymatgen ``Structure``, an initial-state file path, a
            list of species indices, a ``{type: random, ...}`` entry
            (``Occupation.from_dict``), or an object with
            ``build(lattice_structure) -> Occupation``
==========  =======================================================  ==========================

Example::

    from kmcpy.structure import Occupation

    lattice = kmcpy.LatticeStructure.from_cif(
        "nasicon.cif", site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]}
    ).make_supercell((2, 1, 1))
    sim = kmcpy.Simulation(
        lattice,
        events=kmcpy.HopEvents(cutoff=4.0),
        model=kmcpy.RuleBarrierModel.constant_barrier(300.0),
        occupation=Occupation.random(lattice, {"Na": 0.75}, seed=1),
        temperature=298.0,
        kmc_passes=1000,
        random_seed=1,
    )
    results = sim.run(output="nasicon.h5")

The same simulation as a YAML input file (``Simulation.from_file``,
``kmcpy run --input``); relative paths are resolved from the file's folder::

    lattice_structure:
      structure: nasicon.cif
      site_mapping: {Na: [Na, X], Si: [Si, P]}   # not needed if the CIF has partial occupancies
      supercell_shape: [2, 1, 1]
    events: {type: hop, cutoff: 4.0}          # or: events.json
    model: {type: rule_barrier, default_barrier: 300.0}   # or: model.json
    occupation: {type: random, fractions: {Na: 0.75}, seed: 1}  # or: initial_state.json
    run: {temperature: 298.0, kmc_passes: 1000, random_seed: 1, output: nasicon.h5}

Input files of kMCpy 0.3 and 0.4 (flat ``Configuration`` files and
``state:`` sections) do not load; ``kmcpy convert`` converts them.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from ase import Atoms
from pymatgen.core import Structure

from kmcpy.event import EventLibrary
from kmcpy.io.files import load_raw_data
from kmcpy.models.base import Model, RateModel
from kmcpy.simulator.property import PropertySpec
from kmcpy.simulator.input_file import (
    INPUT_FORMAT_VERSION,
    event_library_record,
    events_from_spec,
    events_spec,
    lattice_structure_from_spec,
    lattice_structure_spec,
    model_spec,
    model_from_spec,
    occupation_from_spec,
    occupation_spec,
    resolve_path,
    validate_simulation_input,
)
from kmcpy.simulator.settings import SETTING_NAMES, SimulationSettings
from kmcpy.simulator.state import SimulationState
from kmcpy.structure.lattice_structure import LatticeStructure
from kmcpy.structure.occupation import Occupation

if TYPE_CHECKING:
    from kmcpy.simulator.ensemble import EnsembleResults
    from kmcpy.simulator.results import Results

# Names that are not settings, with where the value goes instead.
_NOT_SETTINGS = {
    "structure_file": "the LatticeStructure",
    "site_mapping": "the LatticeStructure",
    "supercell_shape": "the LatticeStructure",
    "convert_to_primitive_cell": "the LatticeStructure",
    "event_file": "events=",
    "model_file": "model=",
    "model_type": "model=",
    "initial_state_file": "occupation=",
    "initial_occupations": "occupation=",
    "state": "occupation=",
    "output_dir": "output= (one HDF5 file)",
    "mobile_ion_specie": "mobile_species=",
    "mobile_ion_charge": "mobile_charge=",
    "builtin_property_enabled": "builtin_properties= (the properties to compute)",
    "elementary_hop_distance": "nothing: the hop length comes from the events",
}



class Simulation:
    """A kMC simulation: a lattice structure, one component per slot, and settings.

    ``Simulation`` only describes the run; ``run`` runs it (each call starts
    again from the initial occupation) and returns the ``Results``.

    Parameters:
        lattice_structure: The simulated supercell (``LatticeStructure``,
            see ``LatticeStructure.make_supercell``).
        model: Rate-model slot.
        occupation: Initial-occupation slot.
        events: Event slot. ``None`` (the default) uses the events of the
            model's own hop, for a model from ``LCEBarrierModel.build``.
        output: Default HDF5 result file of ``run``; ``None`` keeps the
            results in memory only.
        **settings: The run settings (``SimulationSettings``). Usually
            ``temperature`` (K), ``kmc_passes`` and ``random_seed``.

    ``settings`` is the resulting ``SimulationSettings``. The mobile species
    and its charge, when not given, are worked out from the parts when the
    simulation runs.
    """

    def __init__(
        self,
        lattice_structure: LatticeStructure,
        *,
        model: Any,
        occupation: Any,
        events: Any = None,
        output: str | Path | None = None,
        **settings: Any,
    ) -> None:
        misplaced = sorted(set(settings) & set(_NOT_SETTINGS))
        if misplaced:
            raise ValueError(
                "Not run settings: "
                + "; ".join(f"{name} -> use {_NOT_SETTINGS[name]}" for name in misplaced)
            )
        unknown = sorted(set(settings) - SETTING_NAMES)
        if unknown:
            raise ValueError(f"Unknown settings {unknown}; valid settings: {sorted(SETTING_NAMES)}")
        self.lattice_structure = lattice_structure
        self.events = events
        self.model = model
        self.occupation = occupation
        self.output = Path(output) if output is not None else None
        self.settings = SimulationSettings(**settings)
        self._event_lib: EventLibrary | None = None
        self._model = None
        self.attachments: list[tuple[Callable, dict[str, Any]]] = []

    def attach(
        self,
        func: Callable[[SimulationState, int, float], Any],
        *,
        interval: int | None = None,
        time_interval: float | None = None,
        name: str | None = None,
        store: bool = True,
        max_records: int | None = None,
        on_error: Callable[[Exception, SimulationState, int, float], bool] | None = None,
        enabled: bool = True,
    ) -> "Simulation":
        """Record ``func(state, step, time)`` during the run, as property ``name``.

        Args:
            func: Called with the simulation state, the step and the
                simulated time in s; its return value is stored.
            interval: Steps between calls (default: the run's sampling schedule).
            time_interval: Simulated time between calls in s.
            name: Name of the property in the results (default ``func.__name__``).
            store: Store the return values (``False``: call only).
            max_records: Keep only the latest records.
            on_error: Called with ``(exception, state, step, time)`` when
                ``func`` fails; return ``True`` to continue the run.
            enabled: ``False`` attaches it switched off.

        Returns the simulation, so calls can be chained.
        """
        options = dict(
            interval=interval,
            time_interval=time_interval,
            name=name,
            store=store,
            max_records=max_records,
            on_error=on_error,
            enabled=enabled,
        )
        spec = PropertySpec(func, **options)  # checks the options
        if spec.name in {PropertySpec(f, **o).name for f, o in self.attachments}:
            raise ValueError(f"Property '{spec.name}' is already attached")
        self.attachments.append((func, options))
        return self

    def run(self, output: str | Path | None = None) -> "Results":
        """Run the simulation and return its ``Results``.

        ``output`` (default: the ``output`` given at construction) is the
        HDF5 file written during the run; an existing file is replaced.
        With a file, what is written leaves memory, so a long run does not
        grow in memory; without one, the results stay in memory (fine for
        short runs, e.g. in a notebook).
        """
        from kmcpy.simulator.engine import KMCEngine

        return KMCEngine(self).run(output=output if output is not None else self.output)

    def run_seeds(
        self, seeds: Sequence[int], output: str | Path | None = None, *, n_jobs: int | None = 1
    ) -> "EnsembleResults":
        """Run the simulation once per seed and return an ``EnsembleResults``.

        ``seeds`` are the random seeds, one per run (the ``random_seed``
        setting is ignored), so the same seeds give the same runs whatever
        order or machine they run on. ``output`` is a folder, which gets one
        result file per run, ``<name>_seed<seed>.h5``, or a file name with
        ``{seed}`` in it (e.g. ``"runs/nasicon_{seed}.h5"``); ``None`` keeps the
        results in memory.

        ``n_jobs`` runs that many seeds at a time, each in its own process
        (``-1``: one per CPU core; default ``1``: one after another in this
        process). The runs are the same either way. The events and the model
        are prepared once here and shared with the processes; each process
        holds its own state, rates and tracker, so memory grows with
        ``n_jobs``. Attached properties run in the processes, so a function
        that collects values in this process (not through its return value)
        sees nothing.
        """
        from dataclasses import replace

        from kmcpy.simulator.engine import KMCEngine
        from kmcpy.simulator.ensemble import EnsembleResults

        seeds = [int(seed) for seed in seeds]
        if not seeds:
            raise ValueError("run_seeds needs at least one seed")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Seeds must be different, got {seeds}")
        original = self.settings
        outputs = [_seed_output(output, original.name, seed) for seed in seeds]
        if n_jobs is None or n_jobs == 1 or len(seeds) == 1:
            results = []
            try:
                for seed, path in zip(seeds, outputs):
                    self.settings = replace(original, random_seed=seed)
                    results.append(KMCEngine(self).run(output=path))
            finally:
                self.settings = original
            return EnsembleResults(results)

        from joblib import Parallel, delayed

        # Resolve once, so the processes neither regenerate events nor reload the model.
        self.resolved_events()
        self.resolved_model()
        # Large arrays reach the processes memory-mapped; "c" (copy on write) lets a run change its copy.
        runs = Parallel(n_jobs=n_jobs, backend="loky", mmap_mode="c")(
            delayed(_run_seed)(self, seed, path) for seed, path in zip(seeds, outputs)
        )
        return EnsembleResults(list(runs))

    # ----- the parts, resolved once -----------------------------------------

    def resolved_events(self) -> EventLibrary:
        """The event library, generated or loaded once."""
        if self._event_lib is None:
            events = self.events
            if events is None:
                hop_events = getattr(self.resolved_model(), "hop_events", None)
                events = hop_events() if callable(hop_events) else None
                if events is None:
                    raise ValueError(
                        "events= is needed: this model does not record its hop. Pass "
                        "events=kmcpy.HopEvents(...) or an event file, or build the "
                        "model with LCEBarrierModel.build(...)."
                    )
            self._event_lib = _resolve_events(events, self.lattice_structure)
        return self._event_lib

    def resolved_model(self):
        """The rate model, loaded once if it was given as a file."""
        if self._model is None:
            self._model = _resolve_model(self.model)
        return self._model

    def initial_state(self) -> SimulationState:
        """A fresh state with the initial occupation."""
        return SimulationState(_resolve_occupation(self.occupation, self.lattice_structure))

    # ----- input files --------------------------------------------------------

    def as_dict(self) -> dict[str, Any]:
        """The simulation as input-file sections, with its objects embedded.

        Parts given as files stay file paths; Python objects are written
        out (the lattice structure with its template structure, models with
        their parameters, occupations as species indices).
        """
        return self._sections(events_spec(self.events))

    def input_record(self, initial_occupation: Sequence[int]) -> dict[str, Any]:
        """``as_dict`` with the initial occupation actually used, for result files.

        An ``EventLibrary`` keeps its index arrays as arrays (the result file
        stores them as datasets, not in the JSON text).
        """
        events = (
            event_library_record(self.events) if isinstance(self.events, EventLibrary) else events_spec(self.events)
        )
        data = self._sections(events)
        data["occupation"] = {
            "values": [int(value) for value in initial_occupation],
            "active_site_fingerprint": self.lattice_structure.active_site_order.fingerprint,
        }
        return data

    def _sections(self, events: Any) -> dict[str, Any]:
        run = self.settings.as_dict()
        if self.output is not None:
            run["output"] = str(self.output)
        return {
            "@module": type(self).__module__,
            "@class": type(self).__name__,
            "format_version": INPUT_FORMAT_VERSION,
            "lattice_structure": lattice_structure_spec(self.lattice_structure),
            "events": events,
            "model": model_spec(self.model),
            "occupation": occupation_spec(self.occupation, self.lattice_structure),
            "run": run,
        }

    def to(self, filename: str | Path) -> None:
        """Write the simulation as an input file (YAML or JSON, by suffix)."""
        from monty.serialization import dumpfn

        data = self.as_dict()
        data.pop("@module")
        data.pop("@class")
        dumpfn(data, str(filename))

    @classmethod
    def from_file(cls, filename: str | Path) -> "Simulation":
        """Load an input file (YAML/JSON) with ``lattice_structure``/``events``/... sections.

        Relative paths are resolved from the file's folder. kMCpy 0.3/0.4
        input files do not load; ``kmcpy convert`` converts them.
        """
        path = Path(filename)
        return cls.from_dict(load_raw_data(path), base_dir=path.parent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], base_dir: str | Path = ".") -> "Simulation":
        """Build from input-file sections; relative paths are resolved from ``base_dir``."""
        validate_simulation_input(data)
        base = Path(base_dir)
        lattice_structure = lattice_structure_from_spec(data["lattice_structure"], base)
        run = dict(data.get("run") or {})
        output = run.pop("output", None)
        return cls(
            lattice_structure,
            events=(
                events_from_spec(data["events"], base)
                if data.get("events") is not None
                else None
            ),
            model=model_from_spec(data["model"], base),
            occupation=occupation_from_spec(data["occupation"], base),
            output=resolve_path(output, base) if output is not None else None,
            **run,
        )


def _run_seed(simulation: "Simulation", seed: int, output) -> "Results":
    """One run of ``Simulation.run_seeds`` in a worker process (``simulation`` is the process's copy)."""
    from dataclasses import replace

    from kmcpy.simulator.engine import KMCEngine

    simulation.settings = replace(simulation.settings, random_seed=seed)
    return KMCEngine(simulation).run(output=output)


def _seed_output(output: str | Path | None, name: str, seed: int) -> Path | None:
    """The result file of the run with ``seed`` (see ``Simulation.run_seeds``)."""
    if output is None:
        return None
    text = str(output)
    if "{seed}" in text:
        return Path(text.format(seed=seed))
    return Path(output) / f"{name}_seed{seed}.h5"


def _resolve_events(events: Any, lattice_structure: LatticeStructure) -> EventLibrary:
    if isinstance(events, EventLibrary):
        return events
    if isinstance(events, (str, Path)):
        return EventLibrary.from_file(str(events))
    if callable(getattr(events, "generate", None)):
        return events.generate(lattice_structure)
    raise TypeError(
        "events must be an EventLibrary, an event-file path, or an object with generate(lattice_structure)"
    )


def _resolve_model(model: Any):
    if isinstance(model, (str, Path)):
        return Model.load(str(model))
    if isinstance(model, RateModel):
        return model
    raise TypeError(
        f"model must be a model-file path or a RateModel (rates in Hz), not {type(model).__name__}"
    )


def _resolve_occupation(occupation: Any, lattice_structure: LatticeStructure) -> Occupation:
    """The initial ``Occupation`` from any value the occupation slot accepts."""
    if callable(getattr(occupation, "build", None)):
        occupation = occupation.build(lattice_structure)
    if isinstance(occupation, Occupation):
        if occupation.lattice_structure.active_site_order.fingerprint != lattice_structure.active_site_order.fingerprint:
            raise ValueError(
                "The occupation belongs to a different cell than the simulation; "
                "create it on the simulated lattice (after make_supercell)."
            )
        return occupation.copy()
    if isinstance(occupation, Atoms):
        return Occupation.from_atoms(lattice_structure, occupation)
    if isinstance(occupation, Structure):
        return Occupation.from_structure(lattice_structure, occupation)
    if isinstance(occupation, (str, Path)):
        return Occupation.from_file(occupation, lattice_structure)
    if isinstance(occupation, Mapping):
        return Occupation.from_dict(occupation, lattice_structure)
    if isinstance(occupation, Sequence):
        return Occupation(lattice_structure, occupation)
    raise TypeError(
        "occupation must be an Occupation, an ASE Atoms, an ordered Structure, an initial-state file path, "
        "a list of species indices, an occupation entry such as {'type': 'random', ...}, "
        "or an object with build(lattice_structure) -> Occupation"
    )


__all__ = [
    "Simulation",
]
