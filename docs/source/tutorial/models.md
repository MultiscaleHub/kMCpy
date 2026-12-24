# Choose And Build A Model

Every kMC event needs a rate. In kMCpy, rates come from a model. Choose the
smallest model that represents the physics you need, then build that model
before preparing the final simulation input.

| Model | Use When | Data Needed |
|---|---|---|
| [`RuleBarrierModel`][kmcpy.models.rule.model.RuleBarrierModel] | Barriers can be written as explicit local rules. | Constants, count rules, or exact local environments. |
| [`LocalClusterExpansion`][kmcpy.models.lce.expansion.LocalClusterExpansion] | A local scalar should be fitted from local-environment data. | A reference local lattice, cluster cutoffs, and fitted coefficients from NEB or other target data. |
| [`LCEBarrierModel`][kmcpy.models.lce.barrier_model.LCEBarrierModel] | You have one model for `E_KRA` and optionally another for the energy change ΔE of a hop. | A fitted KRA model and an optional ΔE model. |
| [`ExternalDeltaEModel`][kmcpy.models.external.delta_e.ExternalDeltaEModel] | A callable or external code supplies ΔE. | A runtime object or callable plus site/state mappings. |

## Local Barrier Branch

Use `RuleBarrierModel` when the barrier rule is direct and readable. A constant
barrier is the smallest valid model:

```python
from kmcpy.models import RuleBarrierModel

model = RuleBarrierModel.constant_barrier(300.0)  # meV
model.to("rule_barrier_model.json")
```

`constant_barrier(barrier)` takes one required argument:

- `barrier`: activation barrier in meV, used for every valid event.

Rules are evaluated in order. The first matching rule provides the barrier; if
no rule matches, `default_barrier` is used. A count rule counts the sites
around the hop that carry a species; species are named as in the lattice
structure (`"X"` is a vacancy):

```python
from kmcpy.models import RuleBarrierModel

model = RuleBarrierModel(default_barrier=350.0)
model.add_count_rule(name="si_rich", species="Si", min_count=3, barrier=420.0)
model.to("rule_barrier_model.json")
```

The important arguments are:

- `default_barrier`: fallback barrier in meV.
- `species`: a species name, or a list of names (any of them counts).
- `sites`: which sites of the event are counted: `"local"` (default, the
  event's local sites), `"mobile"` (its two end sites) or `"all"`.
- `min_count`, `max_count`, or `count`: the count condition.
- `barrier`: barrier in meV returned when the rule matches.

Rules never refer to "the k-th local site": an environment with a symmetry
axis has several equally valid site orders. For tables of exact local
environments (matched in every symmetry-equivalent order) and more examples,
see [Use local barrier rules](../howto/local_barrier_model.md).

## LCE Branch

Use a local cluster expansion (LCE) when barriers should be fitted to NEB
calculations. A `LCEBarrierModel` holds two LCEs on the same local
environment: one for `E_KRA` and one for the energy change ΔE of a hop. The
effective barrier of a hop is

$$
E_{\mathrm{eff}} = E_{\mathrm{KRA}} + \frac{\Delta E_{\mathrm{site}}}{2}
$$

Building the model is the first of three steps: choose the cluster space
(like choosing a basis set), then [collect NEB entries](local_environments_neb.md),
then [fit](lce_fitting.md). Three objects are involved:

- `LocalLatticeStructure`: the sites around one hop (center, cutoff, order);
- `LocalClusterSpace`: those sites plus the clusters and cluster functions on
  them, i.e. the basis set; it predicts nothing;
- `LocalClusterExpansion`: a cluster space plus fitted coefficients, i.e. a
  barrier model. `LCEBarrierModel` holds two of them (KRA and ΔE),
  sharing one cluster space.

```python
import kmcpy

lattice = kmcpy.LatticeStructure.from_cif(
    "nasicon.cif",
    site_mapping={"Na": ["Na", "X"], "Si": ["Si", "P"]},
    primitive=True,
)

model = kmcpy.LCEBarrierModel.build(
    lattice,
    hop=("Na1", "Na2"),         # Na1-Na2 hops; an environment around each hop
    cutoff=4.0,                 # the sites within 4 Angstrom of either end
    cluster_cutoffs={2: 4.0},   # pairs up to 4 Angstrom
)
print(model)
# LCEBarrierModel (0 NEB entries)
#   Na1-Na2 hops, local environment 4.0 Angstrom around either end
#   kra: 14 local sites, 32 cluster functions, not fitted
#   delta_e: 14 local sites, 14 cluster functions, not fitted
#     from a lattice energy with clusters up to 4 Angstrom
```

Check the number of cluster functions before running NEBs: you need clearly
more NEB calculations than cluster functions. Reduce `cluster_cutoffs` (or drop
triplets) if there are too many.

The arguments:

- `hop`: the two ends of the hops (CIF labels); the environment holds the
  sites within `cutoff` of either end.
- `site` instead of `hop`: the site the hops start from, e.g. `"Na1"`, with
  the environment centered on it (see
  [below](#site-centered-environments) for its limits).
- `cutoff`: radius of the local environment in angstrom. Use the cutoff of
  your events (`kmcpy.HopEvents(cutoff=...)`).
- `cluster_cutoffs`: largest pair (`2`), triplet (`3`), and quadruplet (`4`)
  size in angstrom; sizes not listed are not used. Point clusters are always
  included. `{"kra": {...}, "delta_e": {...}}` gives the two parts different
  clusters. Those of `delta_e` are clusters of the lattice energy (see
  below) and are at most as large as `cutoff`.
- `delta_e=False`: build only the KRA part (no ΔE term).

The model records its hop and local environment. It lists NEB configurations
for that hop (`model.endpoint_pairs(...)`) and generates matching events, so
a simulation with this model needs no `events=`.

### Hop-centered environments

With `hop=`, each hop has its own environment, listed relative to the hop
direction. The site just ahead of the moving ion is the same local site for
every hop, whichever way it points in the crystal, so all hops share one set
of coefficients.

Clusters share a coefficient only if a symmetry of the crystal that keeps
the hop maps one onto the other. A hop has less symmetry than a site, so a
hop-centered model usually has more cluster functions; keep
`cluster_cutoffs` small. For a hop between two sites of the same kind (for
example Li-Li in LiCoO2), reversing the hop is a symmetry too: the fit keeps
the KRA unchanged and ΔE opposite under reversal.

NEB entries are read the same way: kMCpy places the environment on the
midpoint of the moving atom's path, turned to match its direction. The
simulation cell (and the cells passed to `model.endpoint_pairs`) must be
large enough that no site appears twice in a hop's environment.

### Energy changes and detailed balance

ΔE is the difference of the energy of the lattice after and before the hop.
All hops must take it from the same energy: then the energy changes along
any closed loop of hops add up to zero, and the rates obey detailed balance.
If ΔE is fitted to each hop's environment on its own, they do not, and the
ions keep drifting around the loops. The jump diffusivity and the
conductivity then grow with the length of the run and the Haven ratio goes
to zero, however good the fit is.

A `hop=` model is therefore fitted through a cluster expansion of the lattice
energy,

$$
E(\sigma) = \sum_t J_t \sum_{c \in t} \Phi_c(\sigma), \qquad
\Delta E = \sum_t J_t \left[\Phi_t(\text{after}) - \Phi_t(\text{before})\right]
$$

where a term `t` holds the clusters that the crystal's space group maps onto
each other. Only clusters that contain an end of the hop change, so ΔE needs
nothing beyond the local environment, and `model.fit(entries)` fits the `J`
to the same `delta_e` values. There are fewer of them than free coefficients
(8 instead of 32 for pairs and triplets up to 4 Angstrom around the Na1-Na2
hop), so fewer NEB calculations are needed. A larger fitting error than that
of a free fit is the part of the data that no such energy describes: use
larger clusters, or check whether other atoms moved between the end points
(kMCpy warns when they changed sites).

### Site-centered environments

With `site="Na1"`, the environment is a sphere around the start site and
every hop from that site shares it. The model cannot tell the hops from one
site to its neighbors apart, and its ΔE is fitted for each hop on its own,
without detailed balance; kMCpy warns when such a model runs. Use it to
reproduce earlier work, or for barriers without ΔE (`delta_e=False`).

The model uses the local-site order of the event generator, so it lines up
with events from `kmcpy.HopEvents`; the simulation checks this when it starts.

The fitted scalar of each part is

$$
y(\sigma) = E_0 + \sum_j \alpha_j \Phi_j(\sigma)
$$

where `sigma` is the ordered local occupation vector, `Phi_j` are decorated
cluster-orbit features, and `alpha_j` are fitted coefficients (ECIs).

### Assemble Parts Yourself

`LCEBarrierModel(kra_model=..., delta_e_model=...)` combines separately built
models, for example with your own cluster space or a non-LCE ΔE
model. `delta_e_model` may be omitted.

```python
from kmcpy.models import LocalClusterExpansion, LocalClusterSpace

space = LocalClusterSpace.build(
    lattice, hop=("Na1", "Na2"), cutoff=4.0, cluster_cutoffs={2: 4.0}
)
kra = LocalClusterExpansion(space)                       # target="kra" (default)
delta_e = LocalClusterExpansion(space, target="delta_e", energy_cutoffs=[4.0, 4.0, 0.0])
model = kmcpy.LCEBarrierModel(kra_model=kra, delta_e_model=delta_e)
```
An LCE with `target="delta_e"` returns the energy change ΔE for the event's
current direction: its features describe the canonical orientation (from the
first to the second site), and the prediction changes sign when the hop runs
the other way. `LCEBarrierModel` checks that each part has the right target.

## External Site-Energy Models

Use `ExternalDeltaEModel` when an external runtime, such as a cluster-expansion
evaluator, supplies only ΔE. kMCpy initializes the
external occupation once, precomputes array-backed site/state mappings, and then
passes only the changed endpoints to the callable for each proposed event.

See [Use energy changes from external codes](../howto/external_site_energy.md) for
the external-code workflow.
