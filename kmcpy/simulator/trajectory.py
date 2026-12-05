"""``Trajectory``: the occupations of a run, from keyframes and the event log.

A run with ``trajectory_keyframe_interval`` records the occupation every so
many steps (keyframes) and, with ``trajectory_events``, every event; the
occupation after any step is replayed from the nearest earlier keyframe.
The arrays stay in memory or are read from the result file on use
(``ArraySource``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Mapping

import h5py
import numba as nb
import numpy as np

if TYPE_CHECKING:
    from kmcpy.structure.lattice_structure import LatticeStructure
    from kmcpy.structure.occupation import Occupation


@nb.njit(cache=True)
def _replay_swaps(occupation, event_sites, events):
    """Apply hop events (swap the two sites of each event) to ``occupation`` in place."""
    for event in events:
        first = event_sites[event, 0]
        second = event_sites[event, 1]
        swap = occupation[first]
        occupation[first] = occupation[second]
        occupation[second] = swap


class ArraySource:
    """Arrays of a trajectory, held in memory or read from a result file on use."""

    def __init__(self, arrays: Mapping[str, np.ndarray] | None = None, path: Path | None = None):
        self.arrays = dict(arrays) if arrays is not None else None
        self.path = path

    def has(self, name: str) -> bool:
        if self.arrays is not None:
            return name in self.arrays
        with h5py.File(self.path, "r") as handle:
            return f"trajectory/{name}" in handle

    def read(self, name: str, selection=slice(None)) -> np.ndarray:
        if self.arrays is not None:
            return np.asarray(self.arrays[name][selection])
        with h5py.File(self.path, "r") as handle:
            return handle[f"trajectory/{name}"][selection]

    def length(self, name: str) -> int:
        if self.arrays is not None:
            return len(self.arrays[name])
        with h5py.File(self.path, "r") as handle:
            return handle[f"trajectory/{name}"].shape[0]


class Trajectory:
    """Occupations recorded during a run: keyframes, and optionally every event.

    Keyframes are the full occupation every ``keyframe_interval`` steps
    (and at the start of production, ``start_step``). With the event log,
    applying the logged events to a keyframe reproduces every later step
    exactly. Step numbers count all steps, equilibration included; only
    production steps are recorded.
    """

    def __init__(
        self,
        source: ArraySource,
        *,
        keyframe_interval: int,
        start_step: int,
        event_sites: np.ndarray | None,
        lattice_structure: "LatticeStructure | None" = None,
    ) -> None:
        self._source = source
        self.keyframe_interval = int(keyframe_interval)
        self.start_step = int(start_step)
        # The two end sites of each event (only with the event log, which they replay).
        self.event_sites = None if event_sites is None else np.asarray(event_sites, dtype=np.int64)
        self.lattice_structure = lattice_structure

    @property
    def keyframe_steps(self) -> np.ndarray:
        """Step of each keyframe."""
        return self._source.read("keyframe_step")

    @property
    def keyframe_times(self) -> np.ndarray:
        """Simulated time of each keyframe in s."""
        return self._source.read("keyframe_time")

    @property
    def has_events(self) -> bool:
        """Whether every step was recorded (``trajectory_events``)."""
        return self._source.has("event")

    @property
    def events(self) -> np.ndarray:
        """Index of the event of every recorded step (``trajectory_events``)."""
        self._require_events()
        return self._source.read("event")

    @property
    def times(self) -> np.ndarray:
        """Simulated time after every recorded step in s (``trajectory_events``)."""
        self._require_events()
        return self._source.read("time")

    @property
    def last_step(self) -> int:
        """Last step that can be reconstructed."""
        if self.has_events:
            return self.start_step + self._source.length("event")
        return int(self.keyframe_steps[-1])

    def _require_events(self) -> None:
        if not self.has_events:
            raise ValueError("This trajectory has keyframes only; run with trajectory_events=True")

    def occupation_at(self, step: int) -> "Occupation | np.ndarray":
        """Occupation after ``step``, replayed from the nearest earlier keyframe.

        Without the event log only keyframe steps are available. Returns an
        ``Occupation`` when the lattice structure is known, else the array
        of species indices.
        """
        step = int(step)
        steps = self.keyframe_steps
        index = int(np.searchsorted(steps, step, side="right")) - 1
        if index < 0 or step > self.last_step:
            raise ValueError(
                f"Step {step} is outside the recorded steps {self.start_step}..{self.last_step}"
            )
        occupation = self._source.read("keyframe_occupation", index).astype(np.int64)
        if step != steps[index]:
            self._require_events()
            first = int(steps[index]) - self.start_step
            events = self._source.read("event", slice(first, step - self.start_step))
            _replay_swaps(occupation, self.event_sites, events.astype(np.int64))
        return self._as_occupation(occupation)

    def frames(self, every: int | None = None) -> Iterator[tuple[int, float, "Occupation | np.ndarray"]]:
        """Yield ``(step, time, occupation)`` for the keyframes, or every ``every`` steps.

        ``every`` needs the event log; steps are counted from ``start_step``.
        """
        if every is None:
            for step, time, index in zip(self.keyframe_steps, self.keyframe_times, range(len(self.keyframe_steps))):
                occupation = self._source.read("keyframe_occupation", index).astype(np.int64)
                yield int(step), float(time), self._as_occupation(occupation)
            return
        self._require_events()
        if every < 1:
            raise ValueError("every must be a positive number of steps")
        events = self.events.astype(np.int64)
        times = self.times
        occupation = self._source.read("keyframe_occupation", 0).astype(np.int64)
        yield self.start_step, float(self.keyframe_times[0]), self._as_occupation(occupation.copy())
        done = 0
        for offset in range(every, len(events) + 1, every):
            _replay_swaps(occupation, self.event_sites, events[done:offset])
            done = offset
            yield self.start_step + offset, float(times[offset - 1]), self._as_occupation(occupation.copy())

    def _as_occupation(self, values: np.ndarray):
        if self.lattice_structure is None:
            return values
        from kmcpy.structure.occupation import Occupation

        return Occupation(self.lattice_structure, values.tolist())

    def __repr__(self) -> str:
        return (
            f"Trajectory({len(self.keyframe_steps)} keyframes every {self.keyframe_interval} "
            f"steps{', with events' if self.has_events else ''})"
        )
