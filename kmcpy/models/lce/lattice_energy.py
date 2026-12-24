"""The constraint that makes a fitted Delta E the difference of one lattice energy.

Rates obey detailed balance only if the energy changes of the hops all come
from one energy ``E`` of the whole configuration, ``Delta E = E(after) -
E(before)``: then they add up to zero around every closed loop of hops. A
Delta E fitted freely for each hop does not, and the ions keep drifting
around the loops.

``LatticeEnergy`` is a cluster expansion ``E = sum_t J_t sum_c Phi_c`` whose
terms ``t`` are the clusters related by the crystal's space group. Only the
clusters with an end of the hop change when it happens, so Delta E is a local
cluster expansion around the hop whose coefficients are linear in ``J``:
``keci = tie_matrix @ J``. Fitting ``J`` through that matrix is fitting the
difference of the correlations of ``E`` to Delta E; the result is an ordinary
``LocalClusterExpansion``, evaluated like any other.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product

import numpy as np
from pymatgen.core import Molecule
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from kmcpy.structure.cluster import enumerate_clusters
from kmcpy.structure.species import species_label

# Largest distance (fractional coordinates) between a site and its symmetry image.
_FRAC_TOL = 1e-2


class LatticeEnergy:
    """A cluster expansion of the lattice energy, seen from the hop of a cluster space.

    Args:
        space: Hop-centered ``LocalClusterSpace``. Its environment must reach
            as far from both ends as the largest cluster.
        cutoffs: ``[pair, triplet, quadruplet]`` largest cluster size of the
            energy (Angstrom; 0 leaves that size out).

    Attributes:
        tie_matrix: ``(functions of the space, terms of E)``: the space's
            coefficients for each unit coefficient of ``E``.
        fit_intercept: Whether Delta E has a free constant: the difference of
            the site energies of the two ends, if they are different sites.
    """

    def __init__(self, space, cutoffs) -> None:
        if space.hop_vector is None:
            raise ValueError("A lattice energy needs a hop-centered cluster space (hop=, not site=)")
        self.space = space
        self._place_sites()
        self.fit_intercept = self._term([0], [0]) != self._term([1], [0])
        self.tie_matrix = self._build_tie_matrix(self._changes(cutoffs))

    def _place_sites(self) -> None:
        """The hop's ends (0, 1) and the local sites (2, ...): positions, states and symmetry images."""
        cell = self.space.unit_cell
        template = cell.template_structure
        hop_vector = np.asarray(self.space.hop_vector)
        start = template[cell.template_site_index(self.space.hop[0])].coords
        offsets = np.asarray(self.space.local_env_structure.cart_coords).reshape(-1, 3)
        self.coords = np.vstack([start, start + hop_vector, start + hop_vector / 2 + offsets])
        frac = template.lattice.get_fractional_coords(self.coords)
        units, _ = _on_lattice(frac, template.frac_coords)

        allowed = [[species_label(species) for species in cell.allowed_species[unit]] for unit in units]
        mobile = [species for species in cell.mobile_species if species in allowed[0] and species in allowed[1]]
        if len(mobile) != 1:
            raise ValueError(
                f"Delta E needs one species that hops between {self.space.hop}, found {mobile}; "
                "build the model with delta_e=False for barriers without an energy change"
            )
        self.site_values = [self.space.basis.site_basis_values(len(species)) for species in allowed]
        self.occupied = [allowed[end].index(mobile[0]) for end in (0, 1)]
        self.vacant = [allowed[end].index("X") for end in (0, 1)]

        # Every site's image (unit-cell site, cell) under each space-group operation.
        operations = SpacegroupAnalyzer(template).get_symmetry_operations(cartesian=False)
        images = [_on_lattice(operation.operate_multi(frac), template.frac_coords) for operation in operations]
        self.image_units = np.array([image_units for image_units, _ in images])
        self.image_cells = np.array([image_cells for _, image_cells in images])

    def _term(self, sites, functions) -> tuple:
        """The energy term of a cluster: the same for every cluster the space group maps onto it."""
        units, cells = self.image_units[:, sites], self.image_cells[:, sites]
        return min(
            tuple(sorted(zip(units[op].tolist(), map(tuple, (cells[op] - cells[op, anchor]).tolist()), functions)))
            for op in range(len(units))
            for anchor in range(len(sites))
        )

    def _changes(self, cutoffs) -> dict[tuple, dict[tuple, float]]:
        """What a forward hop adds to E: ``{local cluster function: {term: factor}}``.

        A cluster of E with an end of the hop changes by the change of the
        end's site function times the functions of its other sites, which are
        a cluster of local sites: a tuple of ``(local site, function)``.
        """
        changes = defaultdict(lambda: defaultdict(float))
        for cluster in enumerate_clusters(Molecule(["X"] * len(self.coords), self.coords), cutoffs):
            sites = list(cluster.site_indices)
            ends = [k for k, site in enumerate(sites) if site < 2]
            if not ends:
                continue
            for functions in product(*(range(self.site_values[site].shape[1]) for site in sites)):
                before = after = 1.0
                for k in ends:
                    values = self.site_values[sites[k]][:, functions[k]]
                    first, last = values[self.occupied[sites[k]]], values[self.vacant[sites[k]]]
                    if sites[k] == 1:  # the end of the hop: vacant before it
                        first, last = last, first
                    before, after = before * first, after * last
                if abs(after - before) > 1e-12:
                    rest = tuple(sorted((site - 2, f) for site, f in zip(sites, functions) if site >= 2))
                    changes[rest][self._term(sites, functions)] += after - before
        return changes

    def _build_tie_matrix(self, changes) -> np.ndarray:
        constant = changes.pop((), {})
        terms = sorted({term for factors in changes.values() for term in factors})
        if not self.fit_intercept:
            # Without a constant, terms that add one to Delta E are left out.
            terms = [term for term in terms if abs(constant.get(term, 0.0)) < 1e-9]
        tie = np.zeros((self.space.n_functions, len(terms)))
        for row, (clusters, functions) in enumerate(
            zip(self.space.cluster_site_indices, self.space.correlation_basis_indices)
        ):
            members = Counter(
                tuple(sorted(zip(map(int, sites), map(int, f)))) for sites, f in zip(clusters, functions)
            )
            rows = [
                [changes.get(member, {}).get(term, 0.0) / count for term in terms]
                for member, count in members.items()
            ]
            if not np.allclose(rows, rows[0], atol=1e-9):
                raise RuntimeError("The hop's symmetry does not follow from the crystal's; please report this")
            tie[row] = rows[0]
            for member in members:
                changes.pop(member, None)
        if changes:
            raise ValueError("The cluster space lacks clusters of the lattice energy; build it with larger cutoffs")
        return tie


def _on_lattice(frac, unit_frac) -> tuple[np.ndarray, np.ndarray]:
    """Unit-cell site and cell of each position (fractional coordinates of the unit cell)."""
    delta = np.asarray(frac)[:, None, :] - np.asarray(unit_frac)[None, :, :]
    cells = np.round(delta).astype(int)
    error = np.abs(delta - cells).max(axis=2)
    units = error.argmin(axis=1)
    rows = np.arange(len(units))
    if len(units) and error[rows, units].max() > _FRAC_TOL:
        raise ValueError("A site of the environment has no symmetry image in the unit cell")
    return units, cells[rows, units]
