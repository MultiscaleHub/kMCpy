"""Both directions of one hop must see the same LCE environment.

E_KRA belongs to the saddle point and is the same for a hop and its reverse;
Delta E changes sign. In a site-centered environment the hop's end site is
one of the local sites; it is read in its state before the hop in the
model's orientation (its state in every NEB entry), so a hop backwards does
not see the moving atom as its own neighbor.
"""

from pathlib import Path

import numpy as np
import pytest

import kmcpy
from kmcpy.event.direction import event_direction
from kmcpy.models.lce.cluster_space import LocalClusterSpace
from kmcpy.models.lce.expansion import LocalClusterExpansion, environment_states
from kmcpy.simulator.engine import KMCEngine
from kmcpy.structure import Occupation

CIF = Path(__file__).parent / "files" / "EntryWithCollCode15546_Na4Zr2Si3O12_573K.cif"
SITE_MAPPING = {"Na": ["Na", "X"], "Si": ["Si", "P"]}
CASES = {
    "site": (dict(site="Na1"), {2: 8, 3: 6}),
    "hop": (dict(hop=("Na1", "Na2")), {2: 6, 3: 0}),
}


def _engine(centering):
    """A NASICON engine with random LCE coefficients for both parts."""
    where, cluster_cutoffs = CASES[centering]
    lattice = kmcpy.LatticeStructure.from_cif(CIF, SITE_MAPPING, primitive=True)
    space = LocalClusterSpace.build(lattice, cutoff=4.0, cluster_cutoffs=cluster_cutoffs, **where)
    rng = np.random.default_rng(1)
    parts = {}
    for target, empty in (("kra", 350.0), ("delta_e", 100.0)):
        part = LocalClusterExpansion(space, target=target)
        part.set_parameters({
            "keci": rng.normal(scale=20.0, size=len(space.orbits)).tolist(),
            "empty_cluster": empty,
            "orbit_fingerprints": part.get_orbit_fingerprints(),
        })
        parts[target] = part
    supercell = lattice.make_supercell((3, 3, 3))
    simulation = kmcpy.Simulation(
        supercell,
        events=kmcpy.HopEvents(cutoff=4.0, **where),
        model=kmcpy.LCEBarrierModel(kra_model=parts["kra"], delta_e_model=parts["delta_e"]),
        occupation=Occupation.random(supercell, {"Na": 0.6}, seed=3),
        temperature=573.0,
        attempt_frequency=5e12,
        kmc_passes=1,
        random_seed=1,
    )
    return KMCEngine(simulation), parts


def _swap(occupations, event):
    first, second = event.mobile_site_indices
    occupations[first], occupations[second] = occupations[second], occupations[first]


@pytest.mark.integration
@pytest.mark.parametrize("centering", sorted(CASES))
def test_a_hop_and_its_reverse_see_the_same_environment(centering):
    engine, parts = _engine(centering)
    state, events = engine.state, engine.event_lib
    occupations = state.occupations
    ends_in_environment = 0
    checked = 0
    for index in range(len(events)):
        event = events[index]
        if event_direction(occupations, event) == 0:
            continue
        ends_in_environment += bool(set(event.mobile_site_indices) & set(event.local_site_indices))
        values = {}
        for side in ("forward", "backward"):
            values[side] = [
                float(part.predict(events=events, event_indices=np.array([index]), state=state)[0])
                for part in (parts["kra"], parts["delta_e"])
            ]
            values[side + "_environment"] = environment_states(occupations, event)
            _swap(occupations, event)
        (kra_forward, delta_forward), (kra_backward, delta_backward) = values["forward"], values["backward"]
        assert kra_forward == kra_backward
        assert delta_forward == -delta_backward
        np.testing.assert_array_equal(values["forward_environment"], values["backward_environment"])
        checked += 1
    assert checked > 50
    if centering == "site":
        assert ends_in_environment == checked  # the end site is a local site in every site-centered event
    else:
        assert ends_in_environment == 0


@pytest.mark.integration
@pytest.mark.parametrize("centering", sorted(CASES))
def test_compiled_rates_equal_python_rates_in_both_directions(centering):
    """The compiled kernel (with its rate table) gives the Python rates, also for hops backwards."""
    engine, _ = _engine(centering)
    events = engine.event_lib
    model, state, settings = engine.model, engine.state, engine.simulation.settings
    indices = np.arange(len(events))
    compiled = np.asarray(engine.prob_list, dtype=np.float64)
    python = np.asarray(
        kmcpy.models.base.BarrierModel.compute_rates(model, events=events, event_indices=indices, settings=settings, state=state)
    )
    directions = np.array([event_direction(state.occupations, events[i]) for i in indices])
    assert (directions == -1).sum() > 20 and (directions == 1).sum() > 20
    np.testing.assert_allclose(compiled, python, rtol=1e-12, atol=0.0)
