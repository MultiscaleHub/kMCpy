"""Two properties every LCE model's rates must have, whatever its coefficients.

- Detailed balance: around any closed loop of hops, the product of the rates
  equals that of the reversed loop (Kolmogorov's criterion).
- Symmetry mapping: moving the whole configuration by a symmetry of the
  crystal moves the rates with it, so each hop's surroundings are read in the
  right order and equivalent hop directions are equivalent.

Each check is also run on a model that is broken on purpose.
"""

from pathlib import Path

import numpy as np
import pytest
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import kmcpy
from kmcpy.event import EventLibrary, HopEvent
from kmcpy.models.lce.lattice_energy import LatticeEnergy
from kmcpy.simulator import SimulationSettings
from kmcpy.simulator.state import SimulationState
from kmcpy.structure import Occupation

CIF = Path(__file__).parent / "files" / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
SETTINGS = SimulationSettings(temperature=573.0, attempt_frequency=5e12, kmc_passes=1)


@pytest.fixture(scope="module")
def lattice():
    return kmcpy.LatticeStructure.from_cif(CIF, {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True)


@pytest.fixture(scope="module")
def supercell(lattice):
    return lattice.make_supercell((2, 2, 2), in_place=False)


class Rates:
    """Rates of a model with random coefficients, for any occupation of ``supercell``."""

    def __init__(self, lattice, supercell, *, from_energy=True, **where):
        self.model = kmcpy.LCEBarrierModel.build(lattice, cutoff=4.0, cluster_cutoffs={2: 4.0, 3: 4.0}, **where)
        rng = np.random.default_rng(4)
        for part, constant in ((self.model.kra_model, 350.0), (self.model.delta_e_model, 30.0)):
            keci = rng.normal(scale=10.0, size=part.cluster_space.n_functions)
            if part.energy_cutoffs is not None and from_energy:
                tie = LatticeEnergy(part.cluster_space, part.energy_cutoffs).tie_matrix
                keci = tie @ rng.normal(scale=10.0, size=tie.shape[1])
            part.set_parameters({"keci": keci.tolist(), "empty_cluster": constant,
                                 "orbit_fingerprints": part.get_orbit_fingerprints()})
        self.supercell = supercell
        self.events = self.model.hop_events().generate(supercell)
        self.ends = np.asarray(self.events.mobile_site_indices)

    def __call__(self, occupations, events=None):
        events = self.events if events is None else events
        state = SimulationState(Occupation(self.supercell, occupations))
        # Without initialize_state the rates come from the Python path, event by event.
        return self.model.compute_rates(
            events=events, event_indices=np.arange(len(events)), settings=SETTINGS, state=state
        )


def _loop_imbalance(rates, occupations, n_pairs=40):
    """Largest ``|ln(forward / backward)|`` of the loops A, B, A back, B back of two nearby hops."""
    occupations = np.array(occupations)
    ends = rates.ends
    possible = [i for i in range(len(ends)) if occupations[ends[i, 0]] != occupations[ends[i, 1]]]
    pairs = [
        (a, b) for a in possible for b in possible
        if a < b and not set(ends[a]) & set(ends[b]) and set(ends[a]) & set(rates.events[b].local_site_indices)
    ]
    assert len(pairs) >= n_pairs
    worst = 0.0
    for pick in np.random.default_rng(0).permutation(len(pairs))[:n_pairs]:
        a, b = pairs[pick]
        current, log_ratio = occupations.copy(), 0.0
        for hop in (a, b, a, b):
            forward = rates(current)[hop]
            current[ends[hop]] = current[ends[hop][::-1]]
            log_ratio += np.log(forward / rates(current)[hop])
        np.testing.assert_array_equal(current, occupations)
        worst = max(worst, abs(log_ratio))
    return worst


def _symmetry_error(rates, occupations, events=None):
    """Largest relative change of a rate when a crystal symmetry moves the configuration and the hop."""
    supercell, ends = rates.supercell, rates.ends
    shape = np.array(supercell.supercell_shape)
    positions = np.asarray(supercell.active_site_order.active_structure().frac_coords) * shape
    event_at = {frozenset(pair): index for index, pair in enumerate(ends.tolist())}
    before = rates(occupations, events)
    worst = 0.0
    operations = SpacegroupAnalyzer(supercell.template_structure).get_symmetry_operations(cartesian=False)
    assert len(operations) == 12
    for operation in operations:
        delta = operation.operate_multi(positions)[:, None] - positions[None]
        distance = np.abs(delta - shape * np.round(delta / shape)).max(axis=2)
        image = distance.argmin(axis=1)
        assert distance.min(axis=1).max() < 1e-3 and len(set(image)) == len(image)
        moved = np.empty_like(occupations)
        moved[image] = occupations
        after = rates(moved, events)[[event_at[frozenset(pair)] for pair in image[ends].tolist()]]
        possible = before > 0
        assert np.array_equal(possible, after > 0)
        worst = max(worst, np.abs(after[possible] / before[possible] - 1).max())
    return worst


@pytest.fixture(scope="module")
def occupations(supercell):
    return np.array(Occupation.random(supercell, {"Na": 0.6, "P": 0.5}, seed=2).values)


@pytest.mark.unit
def test_rates_obey_detailed_balance(lattice, supercell, occupations):
    rates = Rates(lattice, supercell, hop=("Na1", "Na2"))
    assert _loop_imbalance(rates, occupations) < 1e-9


@pytest.mark.unit
def test_rates_of_a_free_delta_e_break_detailed_balance(lattice, supercell, occupations):
    rates = Rates(lattice, supercell, hop=("Na1", "Na2"), from_energy=False)
    assert _loop_imbalance(rates, occupations) > 0.1


@pytest.mark.unit
@pytest.mark.parametrize("where", [{"hop": ("Na1", "Na2")}, {"site": "Na1"}], ids=["hop", "site"])
def test_rates_move_with_the_symmetry_of_the_crystal(lattice, supercell, occupations, where):
    assert _symmetry_error(Rates(lattice, supercell, **where), occupations) < 1e-9


@pytest.mark.unit
def test_a_wrong_order_of_the_local_sites_breaks_the_symmetry(lattice, supercell, occupations):
    """Sites listed by index instead of in the reference hop's order: the mapping the check is for."""
    rates = Rates(lattice, supercell, hop=("Na1", "Na2"))
    library = EventLibrary()
    for event in rates.events:
        library.add_event(HopEvent(event.mobile_site_indices, sorted(event.local_site_indices)))
    assert _symmetry_error(rates, occupations, library) > 0.1


@pytest.mark.unit
def test_hop_models_tell_the_directions_from_one_site_apart(lattice, supercell, occupations):
    """Hops from one Na1 to different Na2 see different surroundings; a site-centered model cannot."""
    different = {}
    for name, where in (("hop", {"hop": ("Na1", "Na2")}), ("site", {"site": "Na1"})):
        rates = Rates(lattice, supercell, **where)
        values, starts = rates(occupations), rates.ends[:, 0]
        forward = (occupations[rates.ends[:, 0]] == 0) & (occupations[rates.ends[:, 1]] == 1)
        different[name] = sum(np.ptp(values[forward & (starts == start)]) > 1e-6 * values.max()
                              for start in np.unique(starts[forward]))
    assert different["hop"] > 0
    assert different["site"] == 0
