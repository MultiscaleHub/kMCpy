"""Names that input and model files use for classes and functions.

A ``Registry`` maps names to classes (or functions) of one kind: model types
(``kmcpy.models.registry.MODEL_CLASS_REGISTRY``), event generators
(``kmcpy.event.registry.EVENT_GENERATORS``) and transport estimators
(``kmcpy.simulator.transport.TRANSPORT_ESTIMATORS``). Reading a file looks a
name up with ``load``; writing one finds the name of a class with
``name_of``; ``register`` adds your own::

    @kmcpy.register_model("my_model")
    class MyModel(RateModel):
        ...
"""

from __future__ import annotations

import importlib
from typing import Any, Callable


class Registry(dict):
    """``{name: entry}`` for one kind of component; a ``dict`` with lookups for files.

    An entry is a class or function, or a ``"module.attribute"`` path that is
    imported when first loaded (built-in entries use paths, so that the
    registry imports nothing). Several names may give one entry, e.g. a name
    from an older version; ``name_of`` returns the first.
    """

    def __init__(self, kind: str, entries: dict[str, Any] | None = None) -> None:
        super().__init__(entries or {})
        self.kind = kind

    def register(self, name: str, *, replace: bool = False) -> Callable[[Any], Any]:
        """Decorator adding a class or function under ``name``.

        Registering a different entry under a taken name raises
        ``ValueError`` unless ``replace=True``.
        """

        def decorator(entry: Any) -> Any:
            existing = self.get(name)
            if existing is not None and not replace and entry_path(existing) != entry_path(entry):
                raise ValueError(
                    f"{self.kind.capitalize()} {name!r} is already registered to {entry_path(existing)}; "
                    "pass replace=True to override it."
                )
            self[name] = entry
            return entry

        return decorator

    def load(self, name: str) -> Any:
        """The entry registered as ``name`` (imported if it is a path)."""
        if name not in self:
            raise ValueError(f"Unknown {self.kind} {name!r}. Available: {sorted(self)}")
        entry = self[name]
        if isinstance(entry, str):
            module_path, attribute = entry.rsplit(".", 1)
            try:
                entry = getattr(importlib.import_module(module_path), attribute)
            except (ImportError, AttributeError) as exc:
                raise ValueError(f"Cannot import {self.kind} {name!r} from '{entry}': {exc}") from exc
        return entry

    def name_of(self, entry: Any) -> str | None:
        """The first name of ``entry`` (a class or function, or its path), or ``None``."""
        path = entry_path(entry)
        return next((name for name, value in self.items() if entry_path(value) == path), None)


def entry_path(entry: Any) -> str:
    """``"module.qualname"`` of a class or function (a path string is returned as it is)."""
    if isinstance(entry, str):
        return entry
    return f"{entry.__module__}.{entry.__qualname__}"
