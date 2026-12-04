"""Input files of a ``Simulation``: their sections, reading and writing them, and older formats.

An input file has the sections ``lattice_structure``, ``events``, ``model``,
``occupation`` and ``run`` (``SIMULATION_SECTIONS``). ``*_spec`` functions
write one part of a simulation as its section, and ``*_from_spec``
functions read a section back; ``validate_simulation_input`` checks the
sections and names without reading files, and ``upgrade_input`` converts
kMCpy 0.3/0.4 inputs. ``Simulation.to`` / ``Simulation.from_file`` use them.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

from pymatgen.core import Structure

from kmcpy.event import EventLibrary
from kmcpy.event.registry import EVENT_GENERATORS
from kmcpy.models.base import Model
from kmcpy.models.registry import model_class_for_payload, model_class_for_type
from kmcpy.registry import Registry
from kmcpy.simulator.property import BUILTIN_PROPERTY_FIELDS
from kmcpy.simulator.settings import SETTING_NAMES
from kmcpy.structure.lattice_structure import LatticeStructure
from kmcpy.structure.occupation import Occupation


SIMULATION_SECTIONS = ("lattice_structure", "events", "model", "occupation", "run")
_LATTICE_STRUCTURE_KEYS = {"structure", "site_mapping", "supercell_shape", "primitive"}

# Fields of the flat 0.3/0.4 ``Configuration`` input format.
_FLAT_SYSTEM_FIELDS = {
    "structure_file", "supercell_shape", "dimension", "mobile_ion_specie", "mobile_ion_charge",
    "elementary_hop_distance", "model_type", "model_file", "event_file", "site_mapping",
    "convert_to_primitive_cell", "initial_state_file", "initial_occupations",
}
_FLAT_RUNTIME_FIELDS = {
    "temperature", "attempt_frequency", "equilibration_passes", "kmc_passes", "random_seed",
    "rate_sum", "name", "property_sampling_interval", "property_sampling_time_interval",
    "builtin_property_enabled", "property_callbacks",
}


def upgrade_input(data: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a kMCpy 0.3/0.4 input to the current sections; current inputs are returned as they are.

    - flat ``Configuration`` fields (optionally under ``kmc: {type: ..., <type>: {...}}``)
      become ``lattice_structure``/``events``/``model``/``occupation``/``run``
      sections, with the results written to ``<name>.h5``;
    - ``state:`` becomes ``occupation:``;
    - in ``run:``, ``output_dir`` becomes ``output: <output_dir>/<name>.h5``,
      ``mobile_ion_specie``/``mobile_ion_charge`` become
      ``mobile_species``/``mobile_charge``, ``builtin_property_enabled``
      becomes the list ``builtin_properties``, and ``elementary_hop_distance``
      is dropped (the hop length comes from the events).
    """
    if not isinstance(data, Mapping):
        raise ValueError("A simulation input must be a mapping of sections")
    data = {key: value for key, value in data.items() if not str(key).startswith("@")}
    notes: list[str] = []
    if "lattice_structure" not in data:
        data = _sections_from_flat(_flat_fields(data), notes)
    if "state" in data:
        if "occupation" in data:
            raise ValueError("Give one of occupation: and state: (the 0.4 name)")
        data["occupation"] = data.pop("state")
        notes.append("state: -> occupation:")
    if isinstance(data.get("lattice_structure"), Mapping) and "basis_type" in data["lattice_structure"]:
        data["lattice_structure"] = {k: v for k, v in data["lattice_structure"].items() if k != "basis_type"}
        notes.append("lattice_structure.basis_type dropped (the cluster expansion uses the Chebyshev basis)")
    run = dict(data.get("run") or {})
    if "output_dir" in run:
        output_dir = run.pop("output_dir")
        if run.get("output") is None and output_dir is not None:
            run["output"] = str(Path(output_dir) / f"{run.get('name') or 'kmc'}.h5")
        notes.append("run.output_dir -> run.output (one HDF5 file)")
    for old, new in (("mobile_ion_specie", "mobile_species"), ("mobile_ion_charge", "mobile_charge")):
        if old in run:
            run[new] = run.pop(old)
            notes.append(f"run.{old} -> run.{new}")
    if "builtin_property_enabled" in run:
        enabled = run.pop("builtin_property_enabled") or {}
        run["builtin_properties"] = [name for name in BUILTIN_PROPERTY_FIELDS if enabled.get(name, True)]
        notes.append("run.builtin_property_enabled -> run.builtin_properties")
    if "elementary_hop_distance" in run:
        run.pop("elementary_hop_distance")
        notes.append("run.elementary_hop_distance dropped (the hop length comes from the events)")
    if "run" in data or run:
        data["run"] = run
    if notes:
        warnings.warn(
            "Converted a kMCpy 0.3/0.4 input: " + "; ".join(notes)
            + ". `kmcpy convert` writes the converted file.",
            UserWarning,
            stacklevel=3,
        )
    return data


def _flat_fields(data: Mapping[str, Any]) -> dict[str, Any]:
    """Fields of a flat input, also from a ``kmc: {type: ..., <type>: {...}}`` section."""
    if not (_FLAT_SYSTEM_FIELDS | _FLAT_RUNTIME_FIELDS) & set(data) and "kmc" in data:
        section = data["kmc"]
        if isinstance(section, Mapping) and "type" in section:
            section = section[section["type"]]
        data = section
    if not isinstance(data, Mapping):
        raise ValueError("The kmc section of a flat input must be a mapping")
    unknown = sorted(set(data) - _FLAT_SYSTEM_FIELDS - _FLAT_RUNTIME_FIELDS)
    if unknown:
        raise ValueError(
            f"Unknown input fields {unknown}: not a simulation input "
            f"(sections {list(SIMULATION_SECTIONS)}) nor a 0.3/0.4 flat input"
        )
    return dict(data)


def _sections_from_flat(fields: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    if not fields.get("structure_file"):
        raise ValueError("A flat (0.3/0.4) input needs structure_file")
    notes.append("flat Configuration fields -> sections")
    lattice = {"structure": fields.pop("structure_file")}
    for old, new in (("site_mapping", "site_mapping"), ("supercell_shape", "supercell_shape"),
                     ("convert_to_primitive_cell", "primitive")):
        if fields.get(old) is not None:
            lattice[new] = fields.pop(old)
        else:
            fields.pop(old, None)
    data: dict[str, Any] = {"lattice_structure": lattice}
    event_file = fields.pop("event_file", None)
    if event_file:
        data["events"] = event_file
    model_file = fields.pop("model_file", None)
    model_type = fields.pop("model_type", None)
    if not model_file:
        raise ValueError("A flat (0.3/0.4) input needs model_file")
    data["model"] = {"file": model_file, "type": model_type} if model_type else model_file
    occupations = fields.pop("initial_occupations", None)
    state_file = fields.pop("initial_state_file", None)
    if occupations is not None:
        data["occupation"] = {"occupations": list(occupations)}
    elif state_file:
        data["occupation"] = state_file
    else:
        raise ValueError("A flat (0.3/0.4) input needs initial_state_file or initial_occupations")
    # Defaults of the 0.4 Configuration, which the current settings do not have.
    fields.setdefault("temperature", 300.0)
    fields.setdefault("kmc_passes", 10000)
    fields.setdefault("name", "DefaultSimulation")
    fields.setdefault("output", f"{fields['name']}.h5")
    data["run"] = fields
    return data


def validate_simulation_input(data: Mapping[str, Any]) -> None:
    """Check sections, ``type`` names and run-setting names without reading any files."""
    if not isinstance(data, Mapping):
        raise ValueError("Simulation input must be a mapping of sections")
    unknown = sorted(set(data) - set(SIMULATION_SECTIONS))
    if unknown:
        raise ValueError(f"Unknown simulation input sections: {unknown}. Expected {list(SIMULATION_SECTIONS)}")
    missing = [section for section in ("lattice_structure", "model", "occupation") if section not in data]
    if missing:
        raise ValueError(f"Simulation input is missing sections: {missing}")

    lattice = data["lattice_structure"]
    if not isinstance(lattice, Mapping) or "structure" not in lattice:
        raise ValueError("lattice_structure needs 'structure' (a CIF path)")
    unknown = sorted(set(lattice) - _LATTICE_STRUCTURE_KEYS)
    if unknown:
        raise ValueError(f"Unknown lattice_structure keys: {unknown}. Expected {sorted(_LATTICE_STRUCTURE_KEYS)}")

    events = data.get("events")
    if isinstance(events, Mapping) and "type" in events:
        EVENT_GENERATORS.load(events["type"])
    occupation = data["occupation"]
    if isinstance(occupation, Mapping) and occupation.get("type", "random") != "random":
        raise ValueError(f"Unknown occupation type {occupation['type']!r}; the only type is 'random'")
    model = data["model"]
    if isinstance(model, Mapping) and "type" in model and "file" not in model:
        model_class_for_type(model["type"])

    run = data.get("run") or {}
    unknown = sorted(set(run) - SETTING_NAMES - {"output"})
    if unknown:
        raise ValueError(f"Unknown run settings: {unknown}. Valid settings: {sorted(SETTING_NAMES)} and output")


# ----- specs: how each part is written to and read from input files ----------


def lattice_structure_spec(lattice_structure: LatticeStructure) -> dict[str, Any]:
    """The ``lattice_structure`` section of a lattice structure, with its template structure."""
    return {
        "structure": lattice_structure.template_structure.as_dict(),
        "site_mapping": lattice_structure.site_mapping,
        "supercell_shape": list(lattice_structure.supercell_shape),
    }


def lattice_structure_from_spec(spec: Mapping[str, Any], base: Path) -> LatticeStructure:
    """A lattice structure from a ``lattice_structure`` section (CIF path or embedded structure)."""
    structure = spec["structure"]
    supercell_shape = tuple(spec.get("supercell_shape", (1, 1, 1)))
    if isinstance(structure, Mapping):
        return LatticeStructure(
            Structure.from_dict(structure),
            spec.get("site_mapping"),
            supercell_shape=supercell_shape,
        )
    return LatticeStructure.from_cif(
        resolve_path(structure, base),
        site_mapping=spec.get("site_mapping"),
        primitive=bool(spec.get("primitive", False)),
        supercell_shape=supercell_shape,
    )


def _not_reloadable(component: Any) -> dict[str, Any]:
    return {"not_reloadable": repr(component)}


def event_library_record(library: EventLibrary) -> dict[str, Any]:
    """``events_spec`` of an ``EventLibrary`` with its index arrays as NumPy arrays.

    A periodic library keeps its (small) templates instead.
    """
    if library.periodic is not None:
        return events_spec(library)
    return {
        "@module": type(library).__module__,
        "@class": type(library).__name__,
        "mobile_site_indices": library.mobile_site_indices,
        "local_offsets": library.local_offsets,
        "local_sites": library.local_sites,
        "index_metadata": library.index_metadata,
    }


def events_spec(events: Any) -> Any:
    if events is None:
        return None
    if isinstance(events, (str, Path)):
        return {"file": str(events)}
    if isinstance(events, EventLibrary):
        return {"@module": type(events).__module__, "@class": type(events).__name__, **events.as_dict()}
    name = EVENT_GENERATORS.name_of(type(events))
    if name is not None and callable(getattr(events, "as_dict", None)):
        return {"type": name, **events.as_dict()}
    return _not_reloadable(events)


def model_spec(model: Any) -> Any:
    if isinstance(model, (str, Path)):
        return {"file": str(model)}
    try:
        return model.as_dict()
    except Exception:  # models of external callables cannot be written out
        return _not_reloadable(model)


def occupation_spec(occupation: Any) -> Any:
    if isinstance(occupation, (str, Path)):
        return {"file": str(occupation)}
    if isinstance(occupation, Occupation):
        return {"values": occupation.values.tolist()}
    if isinstance(occupation, Structure):
        return {"structure": occupation.as_dict()}
    if isinstance(occupation, Mapping):
        return dict(occupation)
    if isinstance(occupation, Sequence):
        return {"values": [int(value) for value in occupation]}
    return _not_reloadable(occupation)


def resolve_path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def _require_reloadable(spec: Any, section: str) -> None:
    if isinstance(spec, Mapping) and "not_reloadable" in spec:
        raise ValueError(
            f"The {section} of this simulation could not be written out "
            f"({spec['not_reloadable']}); pass it again in Python."
        )


def _component_from_spec(spec: Any, registry: Registry | None, base: Path) -> Any:
    """A path (string or ``{file: ...}``), a ``{type: ..., **options}`` spec, or an embedded object."""
    _require_reloadable(spec, "events")
    if isinstance(spec, (str, Path)):
        return resolve_path(spec, base)
    if isinstance(spec, Mapping) and set(spec) == {"file"}:
        return resolve_path(spec["file"], base)
    if isinstance(spec, Mapping) and "@class" in spec and spec["@class"] == "EventLibrary":
        return EventLibrary.from_dict({key: value for key, value in spec.items() if not key.startswith("@")})
    if registry is not None and isinstance(spec, Mapping) and "type" in spec:
        options = {key: value for key, value in spec.items() if key != "type"}
        component = registry.load(spec["type"])
        from_dict = getattr(component, "from_dict", None)
        return from_dict(options) if callable(from_dict) else component(**options)
    raise ValueError(f"Expected a file path, {{file: ...}}, or {{type: ...}}; got {spec!r}")


def model_from_spec(spec: Any, base: Path) -> Any:
    _require_reloadable(spec, "model")
    if isinstance(spec, Mapping) and "@module" in spec and "@class" in spec:
        return model_class_for_payload(spec).from_dict(spec)
    if isinstance(spec, Mapping) and "type" in spec and "file" not in spec:
        options = {key: value for key, value in spec.items() if key != "type"}
        return model_class_for_type(spec["type"]).from_dict(options)
    if isinstance(spec, Mapping) and "file" in spec:
        return Model.load(resolve_path(spec["file"], base), model_type=spec.get("type"))
    return _component_from_spec(spec, None, base)


def occupation_from_spec(spec: Any, base: Path) -> Any:
    """A file path, or an ``Occupation.from_dict`` entry (resolved when the simulation runs)."""
    _require_reloadable(spec, "occupation")
    if isinstance(spec, (str, Path)):
        return resolve_path(spec, base)
    if isinstance(spec, Mapping) and set(spec) == {"file"}:
        return resolve_path(spec["file"], base)
    if isinstance(spec, Mapping):
        return dict(spec)
    raise ValueError(f"Expected an initial-state file or an occupation entry; got {spec!r}")


def events_from_spec(spec: Any, base: Path) -> Any:
    """The events slot of an ``events`` section: a path, a ``{type: ...}`` generator, or an embedded library."""
    return _component_from_spec(spec, EVENT_GENERATORS, base)
