"""ChebyshevBasis: the site basis of the local cluster expansion and its model-file entry.

The site-function values are tested in ``test_multicomponent_chebyshev.py``.
"""

import json

import numpy as np
import pytest

from kmcpy.models.lce.basis import ChebyshevBasis
from kmcpy.models.lce.expansion import LocalClusterExpansion
from pathlib import Path

FILES = Path(__file__).parent / "files"


@pytest.mark.unit
def test_round_trip_and_function_counts():
    basis = ChebyshevBasis(max_states=3)
    again = ChebyshevBasis.from_dict(json.loads(json.dumps(basis.as_dict())))
    assert again.max_states == 3
    assert [basis.num_site_basis_functions(n) for n in (1, 2, 3, 4)] == [1, 1, 2, 3]
    assert basis.site_basis_values(3).shape == (3, 2)
    with pytest.raises(ValueError):
        ChebyshevBasis(max_states=1)


@pytest.mark.unit
def test_bundled_models_use_chebyshev():
    model = LocalClusterExpansion.from_file(FILES / "input" / "lce.json")
    assert isinstance(model.cluster_space.basis, ChebyshevBasis)
    assert np.array_equal(model.cluster_space.site_basis_values[:, :2, 0], np.tile([-1.0, 1.0], (12, 1)))
