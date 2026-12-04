"""Rate models.

``RuleBarrierModel`` (direct barrier rules), ``LCEBarrierModel`` (KRA and
site-energy cluster expansions, built and fitted from NEB entries), its parts
``LocalClusterExpansion`` (a ``LocalClusterSpace`` plus coefficients), and
``ExternalDeltaEModel``/``ExternalSiteMapping`` for energy changes from
external codes. Models that are fitted have a ``fit``
method; ``register_model`` (``kmcpy.register_model``) adds your own model types.
``ChebyshevBasis`` is the site basis of the cluster expansions.
"""

from .base import BarrierModel, Model, PropertyModel, RateModel
from .lce.basis import ChebyshevBasis
from .lce.cluster_space import LocalClusterSpace
from .lce.expansion import LocalClusterExpansion
from .rule.model import BarrierRule, RuleBarrierModel
from .external import ExternalSiteMapping
from .external import ExternalDeltaEModel, ExternalPropertyModel, MappedOccupationChange
from .lce.barrier_model import LCEBarrierModel
from .lce.fitting.report import FitReport

__all__ = [
    "Model",
    "PropertyModel",
    "RateModel",
    "BarrierModel",
    "LocalClusterSpace",
    "LocalClusterExpansion",
    "RuleBarrierModel",
    "BarrierRule",
    "MappedOccupationChange",
    "ExternalPropertyModel",
    "ExternalDeltaEModel",
    "ExternalSiteMapping",
    "LCEBarrierModel",
    "FitReport",
    "ChebyshevBasis",
]
