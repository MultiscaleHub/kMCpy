"""Delta E of hop-centered models is the difference of one lattice energy (detailed balance)."""

import warnings
from collections import deque
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import kmcpy
from kmcpy.event.direction import event_direction
from kmcpy.io.neb import match_neb_entry
from kmcpy.models.lce.lattice_energy import LatticeEnergy
from kmcpy.simulator.state import SimulationState
from kmcpy.structure import Occupation

CIF = Path(__file__).parent / "files" / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"


def _nasicon():
    return kmcpy.LatticeStructure.from_cif(CIF, {"Na": ["Na", "X"], "Si": ["Si", "P"]}, primitive=True)


def _layered(framework):
    """Li layers (hops between identical sites) with ``framework`` species between them."""
    structure = Structure(Lattice.hexagonal(2.8, 4.7), ["Li", "Co"], [[0, 0, 0], [1 / 3, 2 / 3, 0.5]])
    return kmcpy.LatticeStructure(structure, {"Li": ["Li", "X"], "Co": framework})


# lattice, hop labels, energy cutoffs (= environment), supercell, mobile species
CASES = {
    "different ends": (_nasicon, {2: 4.0, 3: 4.0}, 4.0, (2, 2, 2), "Na"),
    "identical ends": (lambda: _layered(["Co", "Ni"]), {2: 3.6, 3: 3.6, 4: 3.6}, 3.6, (6, 6, 2), "Li"),
    "three species": (lambda: _layered(["Co", "Ni", "Mn"]), {2: 3.6, 3: 3.6}, 3.6, (6, 6, 2), "Li"),
}


def _model(case, tie=True, seed=0):
    """The case's model with random coefficients that obey (or not) the lattice-energy constraint."""
    make, sizes, cutoff, shape, mobile = CASES[case]
    lattice = make()
    labels = [site.properties["label"] for site in lattice.template_structure]
    hop = ("Na1", "Na2") if mobile == "Na" else (labels[0], labels[0])
    model = kmcpy.LCEBarrierModel.build(lattice, hop=hop, cutoff=cutoff, cluster_cutoffs=sizes)
    rng = np.random.default_rng(seed)
    part = model.delta_e_model
    energy = LatticeEnergy(part.cluster_space, part.energy_cutoffs)
    keci = energy.tie_matrix @ rng.normal(scale=20, size=energy.tie_matrix.shape[1])
    if not tie:
        keci = rng.normal(scale=20, size=len(keci))
    constant = 37.0 if energy.fit_intercept else 0.0
    part.set_parameters({"keci": keci.tolist(), "empty_cluster": constant,
                         "orbit_fingerprints": part.get_orbit_fingerprints()})
    supercell = lattice.make_supercell(shape, in_place=False)
    occupation = Occupation.random(supercell, {mobile: 0.6}, seed=seed + 1)
    return model, energy, supercell, SimulationState(occupation)


def _loop_errors(model, supercell, state, n_states=400):
    """Walk the hops breadth first, giving each configuration an energy; how far other hops into it are off."""
    events = model.hop_events().generate(supercell)
    model.delta_e_model.initialize_state(state=state, event_library=events)
    values = state.occupations
    start = np.array(values)
    energy, queue, errors = {start.tobytes(): 0.0}, deque([start]), []
    indices = np.arange(len(events))
    ends = np.asarray(events.mobile_site_indices)
    while queue:
        current = queue.popleft()
        values[:] = current
        possible = [i for i in indices if event_direction(values, events[i]) != 0]
        delta = model.delta_e_model.predict(events=events, event_indices=possible, state=state)
        for i, change in zip(possible, delta):
            after = current.copy()
            after[ends[i]] = after[ends[i][::-1]]
            reached = energy[current.tobytes()] + change
            known = energy.get(after.tobytes())
            if known is not None:
                errors.append(abs(reached - known))
            elif len(energy) < n_states:
                energy[after.tobytes()] = reached
                queue.append(after)
    values[:] = start
    return np.array(errors)


@pytest.mark.integration
@pytest.mark.parametrize("case", CASES)
def test_delta_e_adds_up_to_zero_around_every_loop(case):
    model, _, supercell, state = _model(case)
    errors = _loop_errors(model, supercell, state)
    assert len(errors) > 1000
    assert errors.max() < 1e-8


@pytest.mark.integration
def test_a_free_fit_would_not_add_up():
    """The check above finds a Delta E that is not the difference of an energy."""
    model, _, supercell, state = _model("different ends", tie=False)
    assert _loop_errors(model, supercell, state).max() > 10


def _pair_and_triplet_energy(supercell, cutoff, seed=5):
    """An energy written independently of kMCpy's clusters: random terms by species and distances."""
    active = supercell.active_site_order.active_structure()
    labels = [site.properties["label"] for site in active]
    distances = active.distance_matrix
    rng = np.random.default_rng(seed)
    coefficients, terms = {}, []
    near = distances < cutoff
    sites = [(i,) for i in range(len(active))]
    sites += [(i, j) for i, j in combinations(range(len(active)), 2) if near[i, j]]
    sites += [(i, j, k) for i, j in sites[len(active):] for k in range(j + 1, len(active)) if near[i, k] and near[j, k]]
    for cluster in sites:
        kind = (tuple(sorted(labels[i] for i in cluster)),
                tuple(sorted(round(distances[i, j], 2) for i, j in combinations(cluster, 2))))
        terms.append((list(cluster), coefficients.setdefault(kind, rng.normal(scale=20))))
    return lambda occupations: sum(J * np.prod(2.0 * occupations[cluster] - 1) for cluster, J in terms)


@pytest.mark.integration
@pytest.mark.parametrize("case", ["different ends", "identical ends"])
def test_the_constraint_holds_every_lattice_energy(case):
    """Any energy with clusters up to the cutoffs is reproduced exactly, for hops in every orientation."""
    model, energy, supercell, state = _model(case)
    total = _pair_and_triplet_energy(supercell, CASES[case][2])
    events = model.hop_events().generate(supercell)
    space = model.delta_e_model.cluster_space
    rng = np.random.default_rng(3)
    rows, targets = [], []
    for index in rng.permutation(len(events))[:120]:
        first, last = events[int(index)].mobile_site_indices
        occupations = rng.integers(2, size=supercell.n_active_sites)
        occupations[first], occupations[last] = 0, 1
        after = occupations.copy()
        after[[first, last]] = 1, 0
        rows.append(space.correlations(occupations[list(events[int(index)].local_site_indices)]) @ energy.tie_matrix)
        targets.append(total(after) - total(occupations))
    rows = np.array(rows)
    if energy.fit_intercept:
        rows = np.column_stack([rows, np.ones(len(rows))])
    assert np.linalg.matrix_rank(rows) < len(rows)
    solution = np.linalg.lstsq(rows, np.array(targets), rcond=None)[0]
    np.testing.assert_allclose(rows @ solution, targets, atol=1e-7)


@pytest.mark.unit
def test_site_centered_spaces_have_no_lattice_energy():
    space = kmcpy.LCEBarrierModel.build(_nasicon(), site="Na1", cutoff=4.0).delta_e_model.cluster_space
    with pytest.raises(ValueError, match="hop-centered"):
        LatticeEnergy(space, [4.0, 0.0, 0.0])


def _entry(supercell, occupations, hops, delta_e=0.0, name=""):
    """The NEB entry (energies in eV) in which the ions make ``hops``, pairs of active sites."""
    active = supercell.active_site_order.active_structure()
    initial = Occupation(supercell, occupations).as_structure()
    final = initial.copy()
    for first, last in hops:
        moving = next(i for i, site in enumerate(initial) if site.distance(active[first]) < 1e-6)
        final.replace(moving, initial[moving].species, coords=active[last].frac_coords)
    return kmcpy.NEBEntry(initial, final, [0.0, 1.0 + delta_e / 2, delta_e], name=name)


def _entries(supercell, total, n, seed=0):
    """NEB entries of Na1-Na2 hops with a made-up barrier and the Delta E of ``total`` (meV)."""
    events = kmcpy.HopEvents(cutoff=4.0, hop=("Na1", "Na2")).generate(supercell)
    rng = np.random.default_rng(seed)
    entries = []
    for index in rng.permutation(len(events))[:n]:
        first, last = events[int(index)].mobile_site_indices
        occupations = rng.integers(2, size=supercell.n_active_sites)
        occupations[first], occupations[last] = 0, 1
        after = occupations.copy()
        after[[first, last]] = 1, 0
        delta_e = (total(after) - total(occupations)) / 1000
        entry = _entry(supercell, occupations, [(first, last)], delta_e, name=f"neb/{len(entries)}")
        entries.append(entry.reversed() if len(entries) % 3 == 0 else entry)
    return entries


@pytest.mark.integration
def test_fit_finds_the_lattice_energy_and_its_rates_obey_detailed_balance(tmp_path):
    lattice = _nasicon()
    supercell = lattice.make_supercell((2, 2, 2), in_place=False)
    total = _pair_and_triplet_energy(supercell, 4.0)
    model = kmcpy.LCEBarrierModel.build(lattice, hop=("Na1", "Na2"), cutoff=4.0)
    assert "from a lattice energy" in str(model)
    report = model.fit(_entries(supercell, total, 40), alpha=1e-4)
    assert report.parts["delta_e"].rmse < 0.1
    assert report.parts["delta_e"].n_features < model.delta_e_model.cluster_space.n_functions
    state = SimulationState(Occupation.random(supercell, {"Na": 0.6, "P": 0.5}, seed=2))
    assert _loop_errors(model, supercell, state, n_states=150).max() < 1e-8

    # The constraint is part of the model file: a refit keeps it.
    model.to(tmp_path / "model.json")
    restored = kmcpy.RateModel.from_file(tmp_path / "model.json")
    assert restored.delta_e_model.energy_cutoffs == [4.0, 4.0, 0.0]
    restored.fit(restored.entries, alpha=1e-4)
    np.testing.assert_allclose(restored.delta_e_model.keci, model.delta_e_model.keci, atol=1e-9)


@pytest.mark.integration
def test_simulations_warn_about_a_delta_e_that_is_not_from_an_energy():
    for tie in (True, False):
        model, _, supercell, state = _model("different ends")
        if not tie:
            model.delta_e_model.energy_cutoffs = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.kra_model.set_parameters({
                "keci": [0.0] * model.kra_model.cluster_space.n_functions, "empty_cluster": 300.0,
                "orbit_fingerprints": model.kra_model.get_orbit_fingerprints(),
            })
            model.initialize_state(state=state, event_library=model.hop_events().generate(supercell))
        assert any("detailed balance" in str(warning.message) for warning in caught) == (not tie)


@pytest.mark.unit
def test_an_entry_in_which_another_ion_hops_too_warns():
    supercell = _nasicon().make_supercell((2, 2, 2), in_place=False)
    model = kmcpy.LCEBarrierModel.build(_nasicon(), hop=("Na1", "Na2"), cutoff=4.0)
    space = model.kra_model.cluster_space
    events = model.hop_events().generate(supercell)
    hop = tuple(events[0].mobile_site_indices)
    other = next(
        tuple(event.mobile_site_indices) for event in events
        if not set(event.mobile_site_indices) & set(hop)
        and set(event.mobile_site_indices) & set(events[0].local_site_indices)
    )
    occupations = np.zeros(supercell.n_active_sites, dtype=int)
    occupations[[hop[1], other[1]]] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        match_neb_entry(space, _entry(supercell, occupations, [hop]))
    with pytest.warns(UserWarning, match="another atom moved"):
        match_neb_entry(space, _entry(supercell, occupations, [hop, other]))
