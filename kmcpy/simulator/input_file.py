"""Input files of a ``Simulation``: their sections, and reading and writing them.

An input file has the sections ``lattice_structure``, ``events``, ``model``,
``occupation`` and ``run`` (``SIMULATION_SECTIONS``). ``*_spec`` functions
write one part of a simulation as its section, and ``*_from_spec``
functions read a section back; ``validate_simulation_input`` checks the
sections and names without reading files. ``Simulation.to`` /
``Simulation.from_file`` use them; ``kmcpy convert`` converts kMCpy 0.3/0.4
input files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from ase import Atoms
from pymatgen.core import Structure

from kmcpy.event import EventLibrary
from kmcpy.event.registry import EVENT_GENERATORS
from kmcpy.models.base import Model
from kmcpy.models.registry import model_class_for_payload, model_class_for_type
from kmcpy.registry import Registry
from kmcpy.simulator.settings import SETTING_NAMES
from kmcpy.structure.lattice_structure import LatticeStructure
from kmcpy.structure.occupation import Occupation


SIMULATION_SECTIONS = ("lattice_structure", "events", "model", "occupation", "run")
_LATTICE_STRUCTURE_KEYS = {"structure", "site_mapping", "supercell_shape", "primitive"}

# Written into every input file; files of a newer format raise, files without one load.
INPUT_FORMAT_VERSION = 1
CONVERT_HINT = "`kmcpy convert old.yaml -o input.yaml` converts kMCpy 0.3/0.4 input files"


def validate_simulation_input(data: Mapping[str, Any]) -> None:
    """Check sections, ``type`` names and run-setting names without reading any files.

    ``format_version`` is optional (hand-written files leave it out); a newer
    one than ``INPUT_FORMAT_VERSION`` raises. Keys starting with ``@`` are ignored.
    """
    if not isinstance(data, Mapping):
        raise ValueError("Simulation input must be a mapping of sections")
    version = data.get("format_version", INPUT_FORMAT_VERSION)
    if version != INPUT_FORMAT_VERSION:
        raise ValueError(
            f"Input file format_version {version!r}; this kMCpy reads format_version "
            f"{INPUT_FORMAT_VERSION}. Update kMCpy."
        )
    keys = {key for key in data if not str(key).startswith("@")} - {"format_version"}
    if "state" in keys or ("lattice_structure" not in keys and ("structure_file" in keys or "kmc" in keys)):
        raise ValueError(f"This is a kMCpy 0.3/0.4 input file: {CONVERT_HINT}.")
    unknown = sorted(keys - set(SIMULATION_SECTIONS))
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


def occupation_spec(occupation: Any, lattice_structure: LatticeStructure) -> Any:
    if isinstance(occupation, Atoms):  # stored as values, not as the whole cell
        occupation = Occupation.from_atoms(lattice_structure, occupation)
    if isinstance(occupation, (str, Path)):
        return {"file": str(occupation)}
    if isinstance(occupation, Occupation):
        return {key: value for key, value in occupation.as_dict().items() if not key.startswith("@")}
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
    if isinstance(spec, Mapping) and set(spec) == {"file"}:
        return Model.load(resolve_path(spec["file"], base))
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
