"""SiteNetworkModel (site and saddle energies) and NetworkEvents (hops without local sites)."""

import math

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import kmcpy
from kmcpy.models.base import Model
from kmcpy.simulator.compiled_steps import CompiledSteps
from kmcpy.simulator.engine import KMCEngine
from kmcpy.simulator import SimulationSettings, SimulationState
from kmcpy.structure import Occupation
from kmcpy.units import BOLTZMANN_CONSTANT_MEV_PER_K

N_SITES = 24


@pytest.fixture(scope="module")
def network():
    """A random network of Li sites (no two within 2 Angstrom) in a 9 Angstrom cube, as an 'amorphous' cell."""
    rng = np.random.default_rng(0)
    points = []
    while len(points) < N_SITES:
        point = rng.random(3)
        if all(np.linalg.norm(((point - other + 0.5) % 1 - 0.5) * 9.0) > 2.0 for other in points):
            points.append(point)
    structure = Structure(Lattice.cubic(9.0), ["Li"] * N_SITES, points)
    return kmcpy.LatticeStructure(structure, {"Li": ["Li", "X"]}), rng.uniform(0.0, 120.0, N_SITES)


def _model(energies, **kwargs):
    return kmcpy.SiteNetworkModel(list(energies), {}, default_saddle_energy=400.0, **kwargs)


def _simulation(lattice, model, events="cutoff", **settings):
    return kmcpy.Simulation(
        lattice,
        events=kmcpy.NetworkEvents(cutoff=3.5) if events == "cutoff" else events,
        model=model,
        occupation=Occupation.random(lattice, {"Li": 0.25}, seed=1),
        temperature=600,
        attempt_frequency=1e13,
        equilibration_passes=2,
        kmc_passes=20,
        random_seed=3,
        mobile_charge=1,
        **settings,
    )


def _rates(model, lattice, library, occupations):
    settings = SimulationSettings(temperature=600, attempt_frequency=1e13, kmc_passes=1)
    state = SimulationState(Occupation(lattice, occupations))
    model.initialize_state(state=state, event_library=library, settings=settings)
    indices = np.arange(len(library))
    return model.compute_rates(events=library.events, event_indices=indices, settings=settings, state=state)


@pytest.mark.parametrize("shape", [(1, 1, 1), (3, 3, 3)])
def test_rates_obey_detailed_balance_with_the_site_energies(network, shape):
    lattice, energies = network
    lattice = lattice.make_supercell(shape, in_place=False)
    library = kmcpy.NetworkEvents(cutoff=3.5).generate(lattice)
    assert library.max_local_sites() == 0
    assert (library.periodic is not None) == (shape == (3, 3, 3))
    model = _model(energies)
    n_cells = int(np.prod(shape))
    units = library.mobile_site_indices // n_cells
    kt = BOLTZMANN_CONSTANT_MEV_PER_K * 600
    # Ion on the first end site, then on the second.
    forward = np.ones(len(lattice.active_site_order.active_to_original), dtype=np.int8)
    backward = forward.copy()
    rows = np.arange(len(library))
    forward_rates, backward_rates = [], []
    for event in rows[: min(len(rows), 300)]:
        forward[:] = backward[:] = 1
        start, end = library.mobile_site_indices[event]
        forward[start] = 0
        backward[end] = 0
        forward_rates.append(_rates(model, lattice, library, forward)[event])
        backward_rates.append(_rates(model, lattice, library, backward)[event])
    sample = rows[: len(forward_rates)]
    start_energy, end_energy = energies[units[sample, 0]], energies[units[sample, 1]]
    np.testing.assert_allclose(forward_rates, 1e13 * np.exp(-(400.0 - start_energy) / kt), rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(forward_rates) / np.asarray(backward_rates), np.exp(-(end_energy - start_energy) / kt), rtol=1e-12
    )


def test_blocked_hops_have_rate_zero(network):
    lattice, energies = network
    library = kmcpy.NetworkEvents(cutoff=3.5).generate(lattice)
    assert not _rates(_model(energies), lattice, library, np.zeros(N_SITES, dtype=np.int8)).any()
    assert not _rates(_model(energies), lattice, library, np.ones(N_SITES, dtype=np.int8)).any()


def test_compiled_steps_match_python_steps(network, tmp_path, monkeypatch):
    lattice, energies = network
    lattice = lattice.make_supercell((2, 2, 2), in_place=False)
    runs = []
    for compiled in (False, True):
        if not compiled:
            monkeypatch.setattr(CompiledSteps, "for_kmc", classmethod(lambda cls, kmc: None))
        kmc = KMCEngine(_simulation(lattice, _model(energies)))
        results = kmc.run(output=tmp_path / f"{compiled}.h5")
        if compiled:
            assert CompiledSteps.for_kmc(kmc) is not None
        monkeypatch.undo()
        runs.append((kmc, results))
    (python_kmc, python_results), (compiled_kmc, compiled_results) = runs
    assert python_kmc.state.step == compiled_kmc.state.step
    assert python_kmc.state.time == compiled_kmc.state.time
    assert python_kmc.state.occupations.tolist() == compiled_kmc.state.occupations.tolist()
    np.testing.assert_array_equal(python_kmc.prob_list, compiled_kmc.prob_list)
    np.testing.assert_array_equal(python_results.final_displacement, compiled_results.final_displacement)


def test_label_keys_image_keys_and_index_keys():
    # A chain of two sites per cell along x: A at 0, B at 0.5; A-B inside the cell and B-A' across it.
    structure = Structure(Lattice.orthorhombic(5.0, 9.0, 9.0), ["Li", "Li"], [[0, 0, 0], [0.5, 0, 0]])
    structure.add_site_property("label", ["A", "B"])
    lattice = kmcpy.LatticeStructure(structure, {"Li": ["Li", "X"]}).make_supercell((4, 1, 1), in_place=False)
    library = kmcpy.NetworkEvents(cutoff=3.0).generate(lattice)
    assert len(library) == 8
    kt = BOLTZMANN_CONSTANT_MEV_PER_K * 600

    def barriers(model):
        rates = []  # the ion on either end of each hop
        for end in (0, 1):
            for event in range(len(library)):
                occupations = np.ones(8, dtype=np.int8)
                occupations[library.mobile_site_indices[event, end]] = 0
                rates.append(_rates(model, lattice, library, occupations)[event])
        return np.round(-kt * np.log(np.asarray(rates) / 1e13), 6)

    by_label = kmcpy.SiteNetworkModel({"A": 0.0, "B": 50.0}, {("B", "A"): 300.0})
    np.testing.assert_allclose(sorted(set(barriers(by_label))), [250.0, 300.0])
    # The hop across the cell boundary (A to the B of the cell before) gets its own saddle.
    by_image = kmcpy.SiteNetworkModel(
        {"A": 0.0, "B": 50.0}, {("A", "B"): 300.0, (0, 1, (-1, 0, 0)): 500.0}
    )
    assert sorted(set(barriers(by_image))) == [250.0, 300.0, 450.0, 500.0]
    same = kmcpy.SiteNetworkModel({0: 0.0, "B": 50.0}, {(1, 0, (1, 0, 0)): 500.0, ("A", "B"): 300.0})
    np.testing.assert_array_equal(barriers(same), barriers(by_image))


def test_missing_or_inconsistent_energies_raise(network):
    lattice, energies = network
    library = kmcpy.NetworkEvents(cutoff=3.5).generate(lattice)
    occupations = np.ones(N_SITES, dtype=np.int8)
    with pytest.raises(ValueError, match="No saddle energy"):
        _rates(kmcpy.SiteNetworkModel(list(energies), {}), lattice, library, occupations)
    with pytest.raises(ValueError, match="below an end site"):
        _rates(kmcpy.SiteNetworkModel(list(energies), {}, default_saddle_energy=50.0), lattice, library, occupations)
    with pytest.raises(ValueError, match="No site energy"):
        _rates(kmcpy.SiteNetworkModel({0: 0.0}, {}, default_saddle_energy=500.0), lattice, library, occupations)
    with pytest.raises(ValueError, match="two saddle energies"):
        kmcpy.SiteNetworkModel([0.0, 0.0], {(0, 1): 300.0, (1, 0): 310.0})


def test_forbidden_hops_and_events_from_the_saddles(network, tmp_path):
    lattice, energies = network
    hops, images = kmcpy.NetworkEvents(cutoff=3.5).hops(lattice)
    observed = {(a, b, tuple(image)): 300.0 + a for (a, b), image in zip(hops.tolist()[::3], images.tolist()[::3])}
    model = kmcpy.SiteNetworkModel(list(energies), observed)
    # Only the listed hops become events: index keys list them.
    library = model.hop_events().generate(lattice)
    assert len(library) == len(observed)
    results = _simulation(lattice, model, events=None).run(output=tmp_path / "listed.h5")
    # The same hops among all within the cutoff, the others forbidden.
    forbidding = kmcpy.SiteNetworkModel(list(energies), observed, default_saddle_energy=math.inf)
    assert forbidding.hop_events() is None
    library = kmcpy.NetworkEvents(cutoff=3.5).generate(lattice)
    rates = _rates(forbidding, lattice, library, np.r_[np.zeros(N_SITES // 2), np.ones(N_SITES // 2)].astype(np.int8))
    assert np.isfinite(rates).all() and (rates == 0).sum() > 0
    assert results.final_displacement is not None


def test_round_trip_through_dicts_files_and_inputs(network, tmp_path):
    lattice, energies = network
    model = kmcpy.SiteNetworkModel(
        {**dict(enumerate(energies[:3].tolist())), "Li": 10.0},
        {(0, 1): 300.0, (2, 1, (1, 0, -1)): 320.0, ("Li", "Li"): 400.0},
        default_saddle_energy=math.inf,
        name="network",
    )
    again = kmcpy.SiteNetworkModel.from_dict(model.as_dict())
    assert again.site_energies == model.site_energies
    assert again.saddle_energies == model.saddle_energies
    assert again.default_saddle_energy == math.inf
    model.to(tmp_path / "model.json")
    loaded = Model.load(tmp_path / "model.json")
    assert isinstance(loaded, kmcpy.SiteNetworkModel) and loaded.saddle_energies == model.saddle_energies

    simulation = _simulation(lattice, _model(energies), events=kmcpy.NetworkEvents(pairs=[(0, 1), (2, 3, (0, 0, 1))]))
    simulation.to(tmp_path / "input.yaml")
    read = kmcpy.Simulation.from_file(tmp_path / "input.yaml")
    assert read.events.as_dict() == simulation.events.as_dict()
    assert read.resolved_model().as_dict() == simulation.resolved_model().as_dict()


def test_network_events_hops_and_errors(network):
    lattice, _ = network
    structure = lattice.template_structure
    hops, images = kmcpy.NetworkEvents(cutoff=3.5).hops(lattice)
    # Every pair of sites within the cutoff, once.
    expected = sum(len(structure.get_neighbors(site, 3.5)) for site in structure) // 2
    assert len(hops) == expected
    lengths = [structure.lattice.get_cartesian_coords(structure[b].frac_coords + image - structure[a].frac_coords)
               for (a, b), image in zip(hops, images)]
    assert max(np.linalg.norm(lengths, axis=1)) <= 3.5
    with pytest.raises(ValueError, match="listed twice"):
        kmcpy.NetworkEvents(pairs=[(0, 1), (1, 0)]).hops(lattice)
    with pytest.raises(ValueError, match="one of cutoff= or pairs="):
        kmcpy.NetworkEvents()
    # A hop to its own image in a one-cell supercell joins a site to itself.
    with pytest.raises(ValueError, match="too small"):
        kmcpy.NetworkEvents(pairs=[(0, 0, (1, 0, 0))]).generate(lattice)
