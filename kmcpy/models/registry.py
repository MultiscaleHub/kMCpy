"""Model types for model files and resolution of serialized model classes.

Built-in model types are listed in ``MODEL_CLASS_REGISTRY`` (a
``kmcpy.registry.Registry``). Register your own model class with
``register_model`` so that model files, YAML inputs, and ``Model.load`` can
refer to it by name::

    @register_model("my_model")
    class MyModel(RateModel):
        ...
"""

from __future__ import annotations

import importlib
from typing import Any

from kmcpy.registry import Registry, entry_path

# ``model_type`` names; paths are imported on first use, which avoids import cycles.
MODEL_CLASS_REGISTRY = Registry("model type", {
    "lce_barrier": "kmcpy.models.lce.barrier_model.LCEBarrierModel",
    "lce": "kmcpy.models.lce.expansion.LocalClusterExpansion",
    "local_cluster_expansion": "kmcpy.models.lce.expansion.LocalClusterExpansion",
    "rule_barrier": "kmcpy.models.rule.model.RuleBarrierModel",
    "external_delta_e": "kmcpy.models.external.delta_e.ExternalDeltaEModel",
    # Names before 0.5; files with them still load.
    "composite_lce": "kmcpy.models.lce.barrier_model.LCEBarrierModel",
    "local_barrier": "kmcpy.models.rule.model.RuleBarrierModel",
    "site_energy": "kmcpy.models.external.delta_e.ExternalDeltaEModel",
})

# Model classes renamed in 0.5: a payload's ``@class`` from before still loads.
RENAMED_CLASSES = {
    "CompositeLCEModel": "LCEBarrierModel",
    "LocalBarrierModel": "RuleBarrierModel",
    "SiteEnergyModel": "ExternalDeltaEModel",
}


def register_model(model_type: str, *, replace: bool = False):
    """Class decorator that registers a model class under ``model_type``.

    Registering a different class under an existing name raises
    ``ValueError`` unless ``replace=True``.
    """
    return MODEL_CLASS_REGISTRY.register(model_type, replace=replace)


def model_class_for_type(model_type: str) -> type:
    """Return the model class registered for ``model_type``."""
    return MODEL_CLASS_REGISTRY.load(model_type)


def model_class_for_payload(payload: dict[str, Any]) -> type:
    """Return the class named by a payload's ``@module`` and ``@class``.

    If that import fails (for example, the module moved between kMCpy
    versions), a registered model class with the same class name is used.
    """
    module_path = payload["@module"]
    class_name = RENAMED_CLASSES.get(payload["@class"], payload["@class"])
    try:
        return getattr(importlib.import_module(module_path), class_name)
    except (ImportError, AttributeError) as exc:
        for model_type, entry in MODEL_CLASS_REGISTRY.items():
            if entry_path(entry).rsplit(".", 1)[1] == class_name:
                return MODEL_CLASS_REGISTRY.load(model_type)
        raise ValueError(f"Cannot import model class '{module_path}.{class_name}': {exc}")
