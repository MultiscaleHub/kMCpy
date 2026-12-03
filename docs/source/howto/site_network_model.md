# Site-Network Models

Use `SiteNetworkModel` when every site has its own energy and every hop its
own saddle-point energy, and the barriers do not depend on the neighbors'
occupations. Typical cases:

- an amorphous electrolyte or a grain boundary: the sites and hops come from
  molecular dynamics (MD) or from NEB calculations with a machine-learned
  potential, and the whole MD cell is the unit cell;
- a crystal with a few distinct sites, where you know each site's energy
  and each hop's barrier and want a model with no fitting.

## The Model

The ion's energy on site $i$ is $E_i$ and the energy at the top of the path
between sites $i$ and $j$ is $E_{ij}$, both in meV. The hop from $i$ to $j$
has the barrier $E_{ij} - E_i$:

$$
k_{i \to j} = \nu \exp\left(-\frac{E_{ij} - E_i}{k_B T}\right),
\qquad
\frac{k_{i \to j}}{k_{j \to i}} = \exp\left(-\frac{E_j - E_i}{k_B T}\right).
$$

So the forward and backward rates obey detailed balance by construction, and
a single ion visits the sites with Boltzmann weights $e^{-E_i / k_B T}$.
Only differences of energies matter. A saddle energy below either end
site's energy raises an error.

The barrier depends only on the hop's two end sites. Neighboring ions
block sites, but they do not change the energies.

## Events: `NetworkEvents`

`HopEvents` puts the sites around every hop in the same order, so that a
local cluster expansion can read them, and that fails in a disordered cell.
`NetworkEvents` lists each hop once between its two sites, without local
sites:

```python
kmcpy.NetworkEvents(cutoff=3.5)                       # every two sites within 3.5 Angstrom
kmcpy.NetworkEvents(pairs=[(0, 5), (5, 9, (0, 0, 1))]) # these hops (unit-cell site indices)
```

A pair `(a, b, image)` joins site `a` to the image of site `b` in the cell
`image` (in lattice vectors). Without the image it joins `b`'s nearest image.
Each pair is repeated in every cell of the supercell. A cell used as a
`(1, 1, 1)` supercell must be larger than twice the longest hop, so that two
hops never join the same two sites.

## A Crystal: Energies By Site Label

Keys can be CIF labels; one saddle energy then covers every hop between
sites with those labels:

```python
import kmcpy
from kmcpy.structure import Occupation

lattice = kmcpy.LatticeStructure.from_cif(
    "example/files/nasicon.cif", {"Na": ["Na", "X"], "Zr": "Zr", "Si": ["Si", "P"], "O": "O"}, primitive=True
).make_supercell((4, 4, 4))
model = kmcpy.SiteNetworkModel({"Na1": 0.0, "Na2": 50.0}, {("Na1", "Na2"): 400.0})
simulation = kmcpy.Simulation(
    lattice,
    events=kmcpy.NetworkEvents(cutoff=4.0),
    model=model,
    occupation=Occupation.random(lattice, {"Na": 0.75, "Si": 2 / 3}, seed=1),
    temperature=573,
    attempt_frequency=5e12,
    equilibration_passes=100,
    kmc_passes=1000,
    random_seed=2,
)
results = simulation.run()
print(results.conductivity, results.conductivity_error)  # mS/cm
```

## A Disordered Cell: Energies Per Site

For an MD cell, make each site of the mobile ion a site of the template
structure (for example from the cluster centers of the MD trajectory),
then give one energy per site and one saddle per observed hop, keyed by
site indices:

```python
import numpy as np
from pymatgen.core import Lattice, Structure

rng = np.random.default_rng(0)
points = []
while len(points) < 24:  # stand-in for the sites found in an MD run
    point = rng.random(3)
    if all(np.linalg.norm(((point - other + 0.5) % 1 - 0.5) * 9.0) > 2.0 for other in points):
        points.append(point)
cell = kmcpy.LatticeStructure(Structure(Lattice.cubic(9.0), ["Li"] * 24, points), {"Li": ["Li", "X"]})

site_energies = rng.uniform(0.0, 120.0, 24)          # meV, one per site
hops, images = kmcpy.NetworkEvents(cutoff=3.5).hops(cell)
saddles = {                                          # meV, one per hop
    (a, b, tuple(image)): max(site_energies[a], site_energies[b]) + 250.0
    for (a, b), image in zip(hops.tolist(), images.tolist())
}
model = kmcpy.SiteNetworkModel(site_energies, saddles)

supercell = cell.make_supercell((2, 2, 2), in_place=False)
simulation = kmcpy.Simulation(
    supercell,
    model=model,  # events=None: one event per saddle (index keys list the hops)
    occupation=Occupation.random(supercell, {"Li": 0.25}, seed=1),
    temperature=600,
    attempt_frequency=1e13,
    equilibration_passes=10,
    kmc_passes=200,
    random_seed=3,
    mobile_charge=1,
)
results = simulation.run()
print(results.tracer_diffusivity, results.tracer_diffusivity_error)  # cm^2/s
```

With index keys and no `default_saddle_energy` the model lists its hops,
so `events` can be left out. To use only the hops seen in MD among all
sites within a cutoff, pass `events=kmcpy.NetworkEvents(cutoff=...)` and
`default_saddle_energy=math.inf` (the hops that were not seen get rate 0).

## Keys And Their Order

Site energies are keyed by site index or CIF label (an index key wins), or
given as a list with one value per unit-cell site. Saddle keys are
`(site_a, site_b)` or `(site_a, site_b, image)`, in either order. When
several keys fit a hop, the most specific one is used: indices with image,
indices, labels with image, labels.

## Files

The model saves and loads like the others (`model.to("network.json")`,
`kmcpy.SiteNetworkModel.from_file`, `Model.load`; `model_type:
site_network`). In an input file, the events section is
`events: {type: network, cutoff: 3.5}` or with `pairs`.

## Speed

Barriers are looked up once, before the run: one forward and one backward
barrier per hop (per hop template of a periodic event library), and the
compiled steps read them from those two tables.
