"""Which species sits on each active site of a lattice."""

from __future__ import annotations

import warnings
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import h5py
import numpy as np
from ase import Atoms
from monty.serialization import dumpfn
from pymatgen.core import Lattice, Structure

from kmcpy.structure.sites import atoms_of_structure
from kmcpy.structure.species import normalize_species, species_label

if TYPE_CHECKING:
    from kmcpy.structure.lattice_structure import LatticeStructure

#: Initial-state files with these suffixes are HDF5 (others JSON or YAML).
HDF5_SUFFIXES = (".h5", ".hdf5")
OCCUPATION_FILETYPE = "kmcpy.occupation"
OCCUPATION_FORMAT_VERSION = 1


class Occupation:
    """One configuration of a lattice: the state of every active site.

    ``values`` is an array (``int8``) with one state index per active site
    of ``lattice_structure`` (the simulated cell): index ``i`` is the
    ``i``-th allowed species of that site, e.g. ``0`` = Na and ``1`` = vacancy for a site allowing
    ``["Na", "X"]``. Fixed sites are not included.

    Create one with ``random``, ``from_atoms`` (ASE) or ``from_structure`` (pymatgen), from values
    (``Occupation(lattice, [0, 1, ...])``), or from an input-file entry or
    initial-state file (``from_dict``, ``from_file``); pass it as a
    simulation's ``occupation``. Values of the full structure (fixed sites
    included) are accepted too and reduced to the active sites.
    """

    def __init__(self, lattice_structure: "LatticeStructure", values: Sequence[int]):
        order = lattice_structure.active_site_order
        values = _integer_array(values)
        if len(values) == order.original_site_count and len(values) != order.active_site_count:
            values = values[order.active_to_original]
        if len(values) != order.active_site_count:
            raise ValueError(
                f"Expected {order.active_site_count} occupation values (one per active site) or "
                f"{order.original_site_count} (one per site), got {len(values)}"
            )
        counts = [len(states) for states in order.allowed_species_by_active_unit]
        rows = values.reshape(len(counts), order.n_cells)
        for position, count in enumerate(counts):
            bad = np.flatnonzero((rows[position] < 0) | (rows[position] >= count))
            if len(bad):
                site = position * order.n_cells + int(bad[0])
                raise ValueError(f"Active site {site} allows states 0..{count - 1}, got {int(values[site])}")
        self.lattice_structure = lattice_structure
        self.values = values.astype(occupation_dtype(max(counts, default=1)))

    @classmethod
    def random(
        cls,
        lattice_structure: "LatticeStructure",
        fractions: Mapping[str, float],
        seed: int | None = None,
    ) -> "Occupation":
        """Random occupation with given species fractions.

        Each ``species: fraction`` puts ``species`` on that fraction (rounded)
        of the active sites that allow it, chosen at random among the sites
        no earlier entry took. The remaining sites get their first allowed
        species that is not listed (e.g. the vacancy when only ``"Na"`` and
        ``"K"`` are given); sites whose allowed species are all listed (left
        over from rounding) get the listed species furthest below its target.
        Sites not covered by any entry keep their first allowed species. Use
        ``"X"`` (or ``"Va"``) for vacancies.

        Example: ``Occupation.random(lattice, {"Na": 0.75, "P": 0.5}, seed=1)``
        fills 75% of the Na/vacancy sites with Na and half of the Si/P sites
        with P; on Na/K/vacancy sites, ``{"Na": 0.5, "K": 0.25}`` gives 50% Na,
        25% K and 25% vacancies.
        """
        order = lattice_structure.active_site_order
        unit_states = order.allowed_species_by_active_unit
        n_cells = order.n_cells
        rng = np.random.default_rng(seed)
        tokens = {}
        for species, fraction in fractions.items():
            if not 0.0 <= float(fraction) <= 1.0:
                raise ValueError(f"Fraction for {species!r} must be between 0 and 1")
            tokens[species_label(normalize_species(species))] = (species, float(fraction))
        # Active site ``position * n_cells + cell`` is row ``position``, column ``cell``.
        dtype = occupation_dtype(max((len(states) for states in unit_states), default=1))
        values = np.full((len(unit_states), n_cells), -1, dtype=dtype)
        shortfall = {}
        for token, (species, fraction) in tokens.items():
            positions = [position for position, states in enumerate(unit_states) if token in states]
            if not positions:
                raise ValueError(f"No active site allows species {species!r}")
            n_sites = len(positions) * n_cells
            count = round(fraction * n_sites)
            free = np.concatenate(
                [position * n_cells + np.flatnonzero(values[position] < 0) for position in positions]
            )
            if count > len(free):
                raise ValueError(
                    f"Fraction for {species!r} needs {count} sites, but only {len(free)} of the "
                    f"{n_sites} sites allowing it are left; the fractions add up to more than 1"
                )
            chosen = rng.choice(free, size=count, replace=False)
            state_of_position = np.array([states.index(token) if token in states else -1 for states in unit_states])
            values.flat[chosen] = state_of_position[chosen // n_cells]
            shortfall[token] = fraction * n_sites - count
        for position, states in enumerate(unit_states):
            row = values[position]
            unlisted = [state for state, label in enumerate(states) if label not in tokens]
            if unlisted:
                row[row < 0] = unlisted[0]
                continue
            for cell in np.flatnonzero(row < 0).tolist():
                token = max(states, key=lambda label: shortfall[label])
                shortfall[token] -= 1
                row[cell] = states.index(token)
        return cls(lattice_structure, values.ravel())

    @classmethod
    def from_structure(
        cls, lattice_structure: "LatticeStructure", structure: Structure, tol: float | None = None
    ) -> "Occupation":
        """Read an ordered structure of the simulated cell, e.g. a relaxed one.

        ``structure`` has the cell of ``lattice_structure`` (lattice vectors
        within 5%, so a strained cell is fine), all its fixed atoms, and one atom
        within ``tol`` Angstrom (default 1) of each occupied active site;
        vacancies are left out. Atom order does not matter. Raises
        ``ValueError`` instead of guessing when an atom is not on a site that
        allows it (for example a structure shifted against the cell), two atoms
        share a site, or a fixed atom is missing.

        For large cells ``from_atoms`` is faster: an ASE ``Atoms`` is a few
        arrays, a pymatgen ``Structure`` one Python object per atom.
        """
        return cls._from_positions(lattice_structure, *atoms_of_structure(structure), tol=tol)

    @classmethod
    def from_atoms(cls, lattice_structure: "LatticeStructure", atoms, tol: float | None = None) -> "Occupation":
        """Read an ASE ``Atoms`` of the simulated cell, e.g. a relaxed one.

        Same rules as ``from_structure`` (cell within 5%, every fixed atom,
        vacancies left out, any atom order); the reverse is ``as_atoms``.
        """
        cell = np.asarray(atoms.cell, dtype=float)
        return cls._from_positions(lattice_structure, cell, atoms.positions, atoms.get_chemical_symbols(), tol=tol)

    @classmethod
    def _from_positions(cls, lattice_structure, cell, cart_coords, labels, tol) -> "Occupation":
        """The occupation of atoms at ``cart_coords`` (Angstrom) with species ``labels`` in ``cell``."""
        order = lattice_structure.active_site_order
        site_of_atom = order.sites_of_atoms(cell, cart_coords, labels, tol=tol)
        missing = sorted(set(order.fixed_original_indices) - set(site_of_atom.tolist()))
        if missing:
            raise ValueError(
                f"{len(missing)} fixed site(s) of the cell have no atom, e.g. site {missing[0]}; "
                "give the whole structure, not only the mobile atoms."
            )
        unit_states = order.allowed_species_by_active_unit
        active_of = np.full(order.original_site_count, -1, dtype=np.int64)
        active_of[order.active_to_original] = np.arange(order.active_site_count)
        values = np.full(order.active_site_count, -1, dtype=np.int64)
        for label, active in zip(labels, active_of[site_of_atom].tolist()):
            if active >= 0:
                values[active] = unit_states[active // order.n_cells].index(label)
        for site in np.flatnonzero(values < 0).tolist():
            states = unit_states[site // order.n_cells]
            if "X" not in states:
                raise ValueError(f"Active site {site} ({'/'.join(states)}) has no atom and no vacancy state")
            values[site] = states.index("X")
        return cls(lattice_structure, values)

    @property
    def species(self) -> list[str]:
        """Species label on each active site (``"X"`` for a vacancy)."""
        order = self.lattice_structure.active_site_order
        rows = self.values.reshape(-1, order.n_cells)
        return [label for states, row in zip(order.allowed_species_by_active_unit, rows) for label in np.asarray(states)[row].tolist()]

    def counts(self) -> dict[str, int]:
        """Number of active sites holding each species, e.g. ``{"Na": 21, "X": 7}``."""
        order = self.lattice_structure.active_site_order
        counts: Counter = Counter()
        for states, row in zip(order.allowed_species_by_active_unit, self.values.reshape(-1, order.n_cells)):
            for state, count in enumerate(np.bincount(row, minlength=len(states)).tolist()):
                if count:
                    counts[states[state]] += count
        return dict(counts)

    def as_atoms(self) -> Atoms:
        """This configuration as an ASE ``Atoms`` (vacancies left out), in the site order of ``as_structure``."""
        lattice, frac_coords, _, labels = self._occupied_sites()
        return Atoms(labels.tolist(), scaled_positions=frac_coords, cell=lattice.matrix, pbc=True)

    def as_structure(self) -> Structure:
        """This configuration as an ordered pymatgen ``Structure`` (vacancies left out).

        Sites are in the order of ``LatticeStructure.as_structure`` and keep
        the template's species (with oxidation states) and site properties
        such as CIF labels; the reverse is ``from_structure``.
        """
        lattice, frac_coords, unit_site, labels = self._occupied_sites()
        template = self.lattice_structure.active_site_order.template_structure
        own = [site.specie for site in template]
        species = [
            own[unit] if label == species_label(own[unit]) else normalize_species(label)
            for unit, label in zip(unit_site.tolist(), labels.tolist())
        ]
        properties = {
            name: [values[unit] for unit in unit_site.tolist()]
            for name, values in template.site_properties.items()
            if not name.startswith("_kmcpy_")
        }
        return Structure(lattice, species, frac_coords, site_properties=properties)

    def _occupied_sites(self) -> tuple[Lattice, np.ndarray, np.ndarray, np.ndarray]:
        """Lattice, fractional coordinates, unit-cell site and species label of every occupied site."""
        order = self.lattice_structure.active_site_order
        lattice, frac_coords, unit_site = order.supercell_sites()
        labels = np.asarray(order.species_by_primitive_site, dtype=object)[unit_site]
        labels[np.asarray(order.active_to_original, dtype=np.int64)] = self.species
        occupied = labels != "X"
        return lattice, frac_coords[occupied], unit_site[occupied], labels[occupied]

    def copy(self) -> "Occupation":
        """An independent copy on the same lattice structure."""
        copy = object.__new__(Occupation)
        copy.lattice_structure = self.lattice_structure
        copy.values = self.values.copy()
        return copy

    def as_dict(self) -> dict[str, Any]:
        """Values and the fingerprint of the lattice's active sites."""
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "values": self.values.tolist(),
            "active_site_fingerprint": self.lattice_structure.active_site_order.fingerprint,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], lattice_structure: "LatticeStructure") -> "Occupation":
        """An occupation on ``lattice_structure`` from ``as_dict`` or an input-file entry.

        Accepted forms:

        - ``{"values": [...]}`` (``as_dict``; its active-site fingerprint
          must match), or ``{"occupations": [...]}``;
        - ``{"type": "random", "fractions": {"Na": 0.75}, "seed": 1}``
          (``random``);
        - ``{"structure": <Structure.as_dict()>}`` (``from_structure``);
        - an initial-state file's ``{"occupation": [...]}``.
        """
        d = {key: value for key, value in d.items() if not str(key).startswith("@")}
        kind = d.pop("type", None)
        if kind is not None:
            if kind != "random":
                raise ValueError(f"Unknown occupation type {kind!r}; the only type is 'random'")
            unknown = sorted(set(d) - {"fractions", "seed"})
            if unknown or "fractions" not in d:
                raise ValueError(f"A random occupation takes fractions and seed, got {sorted(d)}")
            return cls.random(lattice_structure, d["fractions"], seed=d.get("seed"))
        if set(d) == {"structure"}:
            structure = d["structure"]
            if not isinstance(structure, Structure):
                structure = Structure.from_dict(structure)
            return cls.from_structure(lattice_structure, structure)
        fingerprint = d.pop("active_site_fingerprint", None)
        if fingerprint and fingerprint != lattice_structure.active_site_order.fingerprint:
            raise ValueError("This occupation belongs to a lattice with different active sites")
        for key in ("values", "occupations", "occupation"):
            if key in d:
                values = d[key]
                if isinstance(values, Mapping):  # a SimulationState's {"occupation": {"values": ...}}
                    return cls.from_dict(values, lattice_structure)
                return cls(lattice_structure, values)
        raise ValueError(
            f"Cannot read an occupation from keys {sorted(d)}: expected values, type: random, "
            "structure, or occupation"
        )

    def to(self, filename: str | Path) -> None:
        """Write an initial-state file: the values and the lattice's active-site fingerprint.

        JSON or YAML (``as_dict``), or HDF5 for a ``.h5``/``.hdf5`` name: the
        values as a compressed ``int8`` dataset, a few MB instead of about
        3 bytes per site of JSON text for large cells.
        """
        if Path(filename).suffix.lower() not in HDF5_SUFFIXES:
            dumpfn(self.as_dict(), str(filename), indent=2)
            return
        with h5py.File(filename, "w") as handle:
            handle.attrs["filetype"] = OCCUPATION_FILETYPE
            handle.attrs["format_version"] = OCCUPATION_FORMAT_VERSION
            handle.attrs["active_site_fingerprint"] = self.lattice_structure.active_site_order.fingerprint
            handle.create_dataset("values", data=self.values, compression="gzip", compression_opts=4)

    @classmethod
    def from_file(cls, filename: str | Path, lattice_structure: "LatticeStructure") -> "Occupation":
        """Read an initial-state file (JSON/YAML in any form ``from_dict`` accepts, or HDF5 from ``to``).

        Files written by ``to`` (or ``SimulationState.to``) carry the
        active-site fingerprint, which must match ``lattice_structure``. A
        hand-written list of species indices (``{"occupation": [...]}``, one
        per active site or per site of the supercell) has none: only its
        length can be checked, so it loads with a warning.
        """
        from kmcpy.io.files import load_raw_data, strip_file_header

        if Path(filename).suffix.lower() in HDF5_SUFFIXES:
            with h5py.File(filename, "r") as handle:
                data = {**handle.attrs, "values": handle["values"][()]}
            data = strip_file_header(data, OCCUPATION_FILETYPE, OCCUPATION_FORMAT_VERSION, str(filename))
            return cls.from_dict(data, lattice_structure)
        data = load_raw_data(filename)
        # Only species indices depend on the site order (random fractions and structures do not).
        indices = data
        if isinstance(data, Mapping):
            indices = next((data[key] for key in ("values", "occupations", "occupation") if key in data), None)
        if isinstance(indices, Sequence) and not (isinstance(data, Mapping) and data.get("active_site_fingerprint")):
            warnings.warn(
                f"{filename} has no active_site_fingerprint, so only its length was checked "
                "against the lattice; Occupation.to writes files with one.",
                UserWarning,
                stacklevel=2,
            )
        if isinstance(data, Mapping):
            return cls.from_dict(data, lattice_structure)
        if isinstance(data, Sequence) and not isinstance(data, str):
            return cls(lattice_structure, data)
        raise ValueError(f"{filename} does not hold an occupation")

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self):
        return iter(self.values.tolist())

    def __getitem__(self, index):
        return self.values[index]

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Occupation)
            and np.array_equal(self.values, other.values)
            and self.lattice_structure.active_site_order.fingerprint
            == other.lattice_structure.active_site_order.fingerprint
        )

    def __repr__(self) -> str:
        counts = ", ".join(f"{label}: {count}" for label, count in sorted(self.counts().items()))
        return f"Occupation({len(self)} active sites; {counts})"


def occupation_dtype(n_states: int) -> type:
    """The smallest integer type for state indices ``0..n_states-1`` (``int8`` up to 127 states)."""
    return np.int8 if n_states <= 127 else np.int16 if n_states <= 32767 else np.int32


def _integer_array(values) -> np.ndarray:
    """``values`` as a 1-D integer array (integer arrays as they are); floats must be whole numbers."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"Occupation values must be a flat sequence, got shape {array.shape}")
    if array.dtype.kind in "iu":
        return array
    if array.dtype.kind == "b":
        return array.astype(np.int8)
    try:
        converted = array.astype(np.int64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Occupation values must be integers: {error}") from None
    if not np.array_equal(converted, array.astype(float)):
        raise ValueError("Occupation values must be whole numbers")
    return converted
