"""Event dependencies: the events whose rates change when an event happens.

An event changes the occupation of its two end sites, so event ``j``
depends on event ``i`` when one of the sites ``j``'s rate uses is an end
site of ``i``. ``EventLibrary.generate_event_dependencies`` finds them,
either as CSR rows (``dependency_rows``) or, for a periodic library, as
unit-cell templates (``PeriodicEventLayout.dependency_source``);
``fill_dependents`` reads one row from either form in compiled code.
"""

import numba as nb
import numpy as np


@nb.njit(inline="always")
def fill_dependents(buffer, event, dependency_offsets, dependencies, template_offsets, templates, delta_index, neighbors):
    """Write the events whose rates change after ``event`` to ``buffer`` (sorted, no repeats); return their count.

    Reads ``PeriodicEventLayout.dependency_source`` arrays when
    ``template_offsets`` has entries, else the CSR rows
    ``dependencies[dependency_offsets[event]:dependency_offsets[event + 1]]``
    (which are sorted).
    """
    if len(template_offsets) == 0:
        start = dependency_offsets[event]
        count = dependency_offsets[event + 1] - start
        for position in range(count):
            buffer[position] = dependencies[start + position]
        return count
    n_templates = len(template_offsets) - 1
    cell = event // n_templates
    template = event - cell * n_templates
    count = 0
    ordered = True
    for entry in range(template_offsets[template], template_offsets[template + 1]):
        value = neighbors[cell, delta_index[entry]] * n_templates + templates[entry]
        if count > 0 and value <= buffer[count - 1]:
            ordered = False
        buffer[count] = value
        count += 1
    if ordered:
        return count
    # Shifts across the supercell boundary: insertion sort, and one entry
    # per event (shifts can land on the same cell in a small supercell).
    unique = 0
    for position in range(count):
        value = buffer[position]
        place = unique
        while place > 0 and buffer[place - 1] > value:
            place -= 1
        if place > 0 and buffer[place - 1] == value:
            continue
        for move in range(unique, place, -1):
            buffer[move] = buffer[move - 1]
        buffer[place] = value
        unique += 1
    return unique


@nb.njit(cache=True)
def dependency_csr(n_events, row_capacity, dependency_offsets, dependencies, template_offsets, templates, delta_index, neighbors, index_type):
    """Every row of ``fill_dependents`` as CSR arrays ``(offsets, indices)``."""
    buffer = np.empty(row_capacity, dtype=np.int64)
    offsets = np.zeros(n_events + 1, dtype=np.int64)
    for event in range(n_events):
        offsets[event + 1] = offsets[event] + fill_dependents(
            buffer, event, dependency_offsets, dependencies, template_offsets, templates, delta_index, neighbors
        )
    indices = np.empty(offsets[n_events], dtype=index_type.dtype)
    for event in range(n_events):
        count = fill_dependents(buffer, event, dependency_offsets, dependencies, template_offsets, templates, delta_index, neighbors)
        for position in range(count):
            indices[offsets[event] + position] = buffer[position]
    return offsets, indices


@nb.njit(cache=True)
def fill_dependents_py(buffer, event, dependency_offsets, dependencies, template_offsets, templates, delta_index, neighbors):
    """``fill_dependents`` as a compiled function callable from Python."""
    return fill_dependents(buffer, event, dependency_offsets, dependencies, template_offsets, templates, delta_index, neighbors)


@nb.njit(cache=True)
def dependency_rows(end_sites, uses, lengths, n_sites, index_type):
    """Rows of ``generate_event_dependencies``: for each event, the sorted events using one of its end sites.

    ``uses`` lists the sites each event's rate uses (``lengths[i]`` of them
    for event ``i``, in event order). Returns ``(offsets, dependencies)``
    with dependencies of the dtype of ``index_type``; ``offsets`` are
    ``int64`` (``generate_event_dependencies`` narrows them).
    """
    n_events = len(lengths)
    # Events using each site, in rising event order (a counting sort).
    site_offsets = np.zeros(n_sites + 1, dtype=np.int64)
    for site in uses:
        site_offsets[site + 1] += 1
    for site in range(n_sites):
        site_offsets[site + 1] += site_offsets[site]
    fill = site_offsets[:-1].copy()
    users = np.empty(len(uses), dtype=index_type.dtype)
    position = 0
    for event in range(n_events):
        for _ in range(lengths[event]):
            site = uses[position]
            users[fill[site]] = event
            fill[site] += 1
            position += 1
    # Each row once without repeats (a stamp per event), then sorted.
    stamp = np.full(n_events, -1, dtype=index_type.dtype)
    offsets = np.zeros(n_events + 1, dtype=np.int64)
    for event in range(n_events):
        count = 0
        for end in range(2):
            site = end_sites[event, end]
            for k in range(site_offsets[site], site_offsets[site + 1]):
                if stamp[users[k]] != event:
                    stamp[users[k]] = event
                    count += 1
        offsets[event + 1] = offsets[event] + count
    dependencies = np.empty(offsets[n_events], dtype=index_type.dtype)
    stamp[:] = -1
    for event in range(n_events):
        row = offsets[event]
        for end in range(2):
            site = end_sites[event, end]
            for k in range(site_offsets[site], site_offsets[site + 1]):
                if stamp[users[k]] != event:
                    stamp[users[k]] = event
                    dependencies[row] = users[k]
                    row += 1
        dependencies[offsets[event]:row].sort()
    return offsets, dependencies
