"""Local cluster expansion (LCE) models.

``basis`` (``ChebyshevBasis``, the site functions), ``cluster_space``
(``LocalClusterSpace``: the sites around a hop and their orbits),
``expansion`` (``LocalClusterExpansion``: a cluster space plus coefficients),
``barrier_model`` (``LCEBarrierModel``: KRA and Delta E parts as a rate
model), ``kernels`` and ``batch_rates`` (compiled evaluation),
``parameters`` (``LCEParameters``) and ``fitting`` (Lasso fits, ``FitReport``).
Import the classes from ``kmcpy.models``.
"""
