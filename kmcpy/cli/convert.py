"""``kmcpy convert``: convert kMCpy 0.3/0.4 input files to the current format.

Old formats are read only here: ``Simulation.from_file`` reads the current
format and points to this command for older files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

from monty.serialization import dumpfn

from kmcpy.io.files import load_raw_data
from kmcpy.simulator.input_file import INPUT_FORMAT_VERSION, SIMULATION_SECTIONS
from kmcpy.simulator.property import BUILTIN_PROPERTY_FIELDS

CONVERT_DESCRIPTION = (
    "Convert a kMCpy 0.3/0.4 input file (flat Configuration fields, or "
    "sections with state:/output_dir) to the current sections. Paths are kept "
    "as they are."
)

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


def upgrade_input(data: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """A kMCpy 0.3/0.4 input in the current sections, and notes on what changed.

    - flat ``Configuration`` fields (optionally under ``kmc: {type: ..., <type>: {...}}``)
      become ``lattice_structure``/``events``/``model``/``occupation``/``run``
      sections, with the results written to ``<name>.h5``;
    - ``state:`` becomes ``occupation:``;
    - in ``run:``, ``output_dir`` becomes ``output: <output_dir>/<name>.h5``,
      ``mobile_ion_specie``/``mobile_ion_charge`` become
      ``mobile_species``/``mobile_charge``, ``builtin_property_enabled``
      becomes the list ``builtin_properties``, and ``elementary_hop_distance``
      is dropped (the hop length comes from the events).

    Current inputs come back unchanged, with ``format_version``.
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
    data.pop("format_version", None)
    return {"format_version": INPUT_FORMAT_VERSION, **data}, notes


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
    data["model"] = model_file
    if model_type:
        notes.append(f"model_type {model_type!r} dropped (model files name their class)")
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


def convert_input_file(source: str | Path, output: str | Path, force: bool = False) -> tuple[Path, list[str]]:
    """Write ``source`` converted to the current input format to ``output``; return it and the changes."""
    output_path = Path(output).expanduser()
    if output_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}. Use --force to overwrite.")
    data, notes = upgrade_input(load_raw_data(source))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dumpfn(data, str(output_path))
    return output_path, notes


def configure_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add ``convert`` arguments to ``parser`` and return it."""
    parser.add_argument("input", help="kMCpy 0.3/0.4 input file (YAML/JSON).")
    parser.add_argument("-o", "--output", required=True, help="Converted input file (YAML/JSON by suffix).")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite the output file.")
    return parser


def run_convert_command(args: argparse.Namespace) -> Path:
    output_path, notes = convert_input_file(args.input, args.output, force=args.force)
    for note in notes:
        print(f"  {note}")
    print(f"Converted input written to: {output_path}")
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=CONVERT_DESCRIPTION)
    run_convert_command(configure_parser(parser).parse_args(argv))
    return 0
