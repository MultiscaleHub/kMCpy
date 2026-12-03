"""Site-network barriers: one energy per site and one saddle-point energy per hop.

The ion's energy on site ``i`` is ``E_i`` and the top of the path between
sites ``i`` and ``j`` is ``E_ij`` (both in meV). A hop from ``i`` to ``j``
has the barrier ``E_ij - E_i`` and the reverse hop ``E_ij - E_j``, so the
forward and backward rates obey detailed balance with the site energies by
construction, and a long run fills the sites with Boltzmann weights
``exp(-E_i / kT)`` (dilute limit).

This is the usual model for disordered networks of sites (amorphous
electrolytes, grain boundaries) whose energies come from molecular dynamics
or from NEB with a machine-learned potential: a whole MD cell is the unit
cell of the ``LatticeStructure`` (supercell shape ``(1, 1, 1)``, or larger to
repeat it), each site gets its own energy, and each observed hop gets its
own saddle. In a crystal the energies are given per symmetry-distinct site
label instead (``{"Na1": 0.0, "Na2": 40.0}``, saddle ``("Na1", "Na2")``).

A barrier depends only on the hop's two end sites (no local environment),
so the energies do not change with the occupation of neighboring sites:
the model is exact for a single ion (or a tracer) and a mean-field picture
of interacting ions.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numba as nb
import numpy as np

from kmcpy.event.base import EventLibrary
from kmcpy.event.hop import DEFAULT_HOP_STATE_CODES, event_direction
from kmcpy.models.base import BarrierModel, CompiledRates
from kmcpy.models.lce_kernels import arrhenius_rate
from kmcpy.models.registry import register_model
from kmcpy.units import BOLTZMANN_CONSTANT_MEV_PER_K

SiteKey = int | str


@nb.njit(cache=True)
def site_network_rates(rates, event_indices, occupations, end_sites, hop_codes, forward_rates, backward_rates):
    """Rates in Hz of ``SiteNetworkModel`` events.

    Event ``e`` uses entry ``e % len(forward_rates)`` of the rate tables
    (one entry per event, or per template of a periodic event library):
    ``forward_rates`` when the ion is on ``end_sites[e, 0]``,
    ``backward_rates`` when it is on ``end_sites[e, 1]``, and 0 when the hop
    cannot happen.
    """
    period = len(forward_rates)
    for position in range(len(event_indices)):
        event = event_indices[position]
        start_occ = occupations[end_sites[event, 0]]
        end_occ = occupations[end_sites[event, 1]]
        key = event - (event // period) * period
        if start_occ == hop_codes[event, 0] and end_occ == hop_codes[event, 1]:
            rates[position] = forward_rates[key]
        elif start_occ == hop_codes[event, 2] and end_occ == hop_codes[event, 3]:
            rates[position] = backward_rates[key]
        else:
            rates[position] = 0.0


class _NetworkTables:
    """Barriers of one event library: per event, or per template of a periodic library."""

    def __init__(self, events, end_sites, hop_codes, forward, backward):
        self.events = events
        self.end_sites = end_sites
        self.hop_codes = hop_codes
        self.forward = forward
        self.backward = backward

    def compiled_rates(self, settings, state) -> CompiledRates:
        attempt_frequency = float(settings.attempt_frequency)
        k_times_temperature = float(BOLTZMANN_CONSTANT_MEV_PER_K * settings.temperature)

        def rates(barriers):
            return np.array(
                [arrhenius_rate(attempt_frequency, float(b), k_times_temperature) for b in barriers],
                dtype=np.float64,
            )

        arguments = (self.end_sites, self.hop_codes, rates(self.forward), rates(self.backward))
        return CompiledRates(site_network_rates, arguments, state.occupations, lambda state: None)


@register_model("site_network")
class SiteNetworkModel(BarrierModel):
    """Barriers from site energies and saddle-point energies (see the module docstring).

    Args:
        site_energies: Energy in meV of the mobile ion on each site of the
            lattice's unit cell (``lattice_structure.template_structure``),
            keyed by site index or by CIF label (the ``label`` site
            property, as ``HopEvents(site=...)`` reads it); an index key wins over a
            label key. A sequence gives one value per unit-cell site.
        saddle_energies: Energy in meV at the top of each hop, keyed by
            ``(site_a, site_b)`` or ``(site_a, site_b, image)``, with sites as
            in ``site_energies``; the order of the two sites does not matter.
            ``image`` is the cell of ``site_b`` relative to ``site_a`` in
            unit-cell lattice vectors (e.g. ``(1, 0, 0)``), for two sites
            joined by more than one hop; a key without it applies to every
            image. More specific keys win: index with image, index, label with
            image, label.
        default_saddle_energy: Saddle energy of hops with no key. ``None``
            (default) makes such a hop an error; ``math.inf`` forbids it
            (rate 0), for a network that lists only the hops it has seen.
        name: Name of the model.

    The energies are used as given: only differences matter (a hop's
    barrier is its saddle energy minus its start site's energy, which must
    not be negative).

    Example:
        Two sites of a crystal, joined by one kind of hop::

            model = SiteNetworkModel({"Na1": 0.0, "Na2": 40.0}, {("Na1", "Na2"): 350.0})
    """

    MODEL_TYPE = "site_network"

    def __init__(
        self,
        site_energies: Mapping[SiteKey, float] | Sequence[float],
        saddle_energies: Mapping[tuple, float],
        default_saddle_energy: float | None = None,
        name: str = "SiteNetworkModel",
    ) -> None:
        super().__init__(name=name)
        if not isinstance(site_energies, Mapping):
            site_energies = dict(enumerate(site_energies))
        self.site_energies: dict[SiteKey, float] = {
            _site_key(key): float(value) for key, value in site_energies.items()
        }
        self.saddle_energies: dict[tuple, float] = {}
        for key, value in saddle_energies.items():
            key = _saddle_key(key)
            if key in self.saddle_energies or _reversed(key) in self.saddle_energies:
                raise ValueError(f"The hop {key} has two saddle energies")
            self.saddle_energies[key] = float(value)
        self.default_saddle_energy = None if default_saddle_energy is None else float(default_saddle_energy)
        self._tables: _NetworkTables | None = None

    def hop_events(self):
        """``NetworkEvents`` with one hop per saddle energy, when every saddle is keyed by site indices.

        A simulation with ``events=None`` uses it. With label keys or a
        ``default_saddle_energy`` the hops are not all listed: give
        ``events=`` (e.g. ``NetworkEvents(cutoff=...)``) and this returns ``None``.
        """
        if self.default_saddle_energy is not None or not self.saddle_energies:
            return None
        if not all(isinstance(a, int) and isinstance(b, int) for a, b, _ in self.saddle_energies):
            return None
        from kmcpy.event.generators import NetworkEvents

        return NetworkEvents(pairs=list(self.saddle_energies))

    @property
    def uses_local_sites(self) -> bool:
        """A barrier reads only the hop's two end sites."""
        return False

    def initialize_state(self, *, state, event_library=None, settings=None) -> None:
        """Look up the barriers of every hop of ``event_library`` (once per template of a periodic library)."""
        self._tables = None
        if not isinstance(event_library, EventLibrary):
            return
        lattice_structure = state.lattice_structure
        representative = event_library.representative_events()
        pairs = np.asarray(event_library.mobile_site_indices[representative], dtype=np.int64)
        units, images = _unit_sites_and_images(lattice_structure, pairs)
        labels = [str(site.properties.get("label", site.label)) for site in lattice_structure.template_structure]
        site_energy = self._site_energy_table(labels)
        lookup = self._saddle_lookup()
        forward = np.empty(len(pairs))
        backward = np.empty(len(pairs))
        for row, ((first, second), image) in enumerate(zip(units.tolist(), map(tuple, images.tolist()))):
            energies = [site_energy[first], site_energy[second]]
            for site, energy in zip((first, second), energies):
                if energy is None:
                    raise ValueError(f"No site energy for unit-cell site {site} ({labels[site]})")
            saddle = _find_saddle(lookup, first, second, image, labels)
            if saddle is None:
                saddle = self.default_saddle_energy
            if saddle is None:
                raise ValueError(
                    f"No saddle energy for the hop between unit-cell sites {first} ({labels[first]}) and "
                    f"{second} ({labels[second]}), image {image}; add it or set default_saddle_energy"
                )
            if saddle < max(energies):
                raise ValueError(
                    f"The saddle energy {saddle} meV of the hop between unit-cell sites {first} and {second} "
                    f"is below an end site's energy ({energies[0]}, {energies[1]} meV)"
                )
            forward[row] = saddle - energies[0]
            backward[row] = saddle - energies[1]
        hop_codes = (
            event_library.hop_codes
            if event_library.hop_codes is not None
            else np.tile(np.asarray(DEFAULT_HOP_STATE_CODES, dtype=np.int8), (len(event_library), 1))
        )
        self._tables = _NetworkTables(
            event_library.events,
            np.ascontiguousarray(event_library.mobile_site_indices),
            hop_codes,
            forward,
            backward,
        )

    def _site_energy_table(self, labels: list[str]) -> list[float | None]:
        """Energy of each unit-cell site (``None`` where none is given)."""
        table = [self.site_energies.get(label) for label in labels]
        for key, value in self.site_energies.items():
            if isinstance(key, int):
                if not 0 <= key < len(labels):
                    raise ValueError(f"Site energy for site {key}, but the unit cell has {len(labels)} sites")
                table[key] = value
            elif key not in labels:
                raise ValueError(f"Site energy for label {key!r}, which no unit-cell site has")
        return table

    def _saddle_lookup(self) -> dict[tuple, float]:
        """Saddle energies under both orders of their two sites."""
        lookup = {}
        for key, value in self.saddle_energies.items():
            lookup[key] = value
            lookup[_reversed(key)] = value
        return lookup

    def _tables_for(self, events) -> _NetworkTables:
        tables = self._tables
        if tables is None or tables.events is not events:
            raise RuntimeError(
                "SiteNetworkModel looks its barriers up for one event library: run it in a Simulation, "
                "or call initialize_state(state=..., event_library=...) first"
            )
        return tables

    def compute_barriers(self, *, events, event_indices, settings, state) -> np.ndarray:
        tables = self._tables_for(events)
        period = len(tables.forward)
        barriers = np.empty(len(event_indices))
        for position, index in enumerate(np.asarray(event_indices, dtype=np.int64).tolist()):
            direction = event_direction(state.occupations, events[index])
            table = tables.forward if direction >= 0 else tables.backward
            barriers[position] = table[index % period]
        return barriers

    def compute_rates(self, *, events, event_indices, settings, state) -> np.ndarray:
        """Rates in Hz (see ``BarrierModel.compute_rates``), from the compiled kernel."""
        kernel, arguments, occupations, _ = self.compiled_rates(events=events, settings=settings, state=state)
        rates = np.empty(len(event_indices), dtype=np.float64)
        kernel(rates, np.asarray(event_indices, dtype=np.int64), occupations, *arguments)
        return rates

    def compiled_rates(self, *, events, settings, state) -> CompiledRates:
        return self._tables_for(events).compiled_rates(settings, state)

    def as_dict(self) -> dict[str, Any]:
        return {
            "@module": self.__class__.__module__,
            "@class": self.__class__.__name__,
            "name": self.name,
            "site_energies": [[key, value] for key, value in self.site_energies.items()],
            "saddle_energies": [
                {"sites": [key[0], key[1]], "image": None if key[2] is None else list(key[2]), "energy": value}
                for key, value in self.saddle_energies.items()
            ],
            "default_saddle_energy": self.default_saddle_energy,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SiteNetworkModel":
        data = cls._unwrap_model_file(data)
        saddles = {}
        for entry in data["saddle_energies"]:
            image = entry.get("image")
            key = (*entry["sites"], tuple(image)) if image is not None else tuple(entry["sites"])
            saddles[key] = entry["energy"]
        return cls(
            site_energies={key: value for key, value in data["site_energies"]},
            saddle_energies=saddles,
            default_saddle_energy=data.get("default_saddle_energy"),
            name=data.get("name", "SiteNetworkModel"),
        )


def _site_key(key) -> SiteKey:
    if isinstance(key, (bool, np.bool_)):
        raise TypeError(f"A site key is a site index or label, not {key!r}")
    if isinstance(key, (int, np.integer)):
        return int(key)
    if isinstance(key, str):
        return key
    raise TypeError(f"A site key is a site index or label, not {key!r}")


def _saddle_key(key) -> tuple:
    """``(site_a, site_b, image or None)`` from a saddle key."""
    if not isinstance(key, tuple) or len(key) not in (2, 3):
        raise ValueError(f"A saddle key is (site_a, site_b) or (site_a, site_b, image); got {key!r}")
    first, second = _site_key(key[0]), _site_key(key[1])
    image = None
    if len(key) == 3 and key[2] is not None:
        image = tuple(int(value) for value in key[2])
        if len(image) != 3:
            raise ValueError(f"A hop image is three integers; got {key[2]!r}")
    return first, second, image


def _reversed(key: tuple) -> tuple:
    first, second, image = key
    return second, first, None if image is None else tuple(-value for value in image)


def _find_saddle(lookup, first: int, second: int, image: tuple, labels: list[str]) -> float | None:
    """The most specific saddle energy of a hop: index with image, index, label with image, label."""
    for a, b in ((first, second), (labels[first], labels[second])):
        for key in ((a, b, image), (a, b, None)):
            if key in lookup:
                return lookup[key]
    return None


def _unit_sites_and_images(lattice_structure, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit-cell site of both ends of each hop, and the second end's cell relative to the first.

    ``pairs`` holds active-site indices; the hop goes to the nearest image
    of its second site, as the tracker records it.
    """
    order = lattice_structure.active_site_order
    template = lattice_structure.template_structure
    units = np.asarray(order.active_to_primitive, dtype=np.int64)[pairs]
    vectors = order.active_site_vectors(pairs)
    frac = template.frac_coords
    cells = vectors @ np.linalg.inv(template.lattice.matrix) - (frac[units[:, 1]] - frac[units[:, 0]])
    return units, np.round(cells).astype(np.int64)
