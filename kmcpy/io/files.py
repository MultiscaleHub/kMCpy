"""Plain JSON/YAML file loading, and the filetype/format_version header of kMCpy files."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from monty.serialization import loadfn


def load_raw_data(filename: str | Path) -> Any:
    """Load a JSON/YAML file as plain data, without decoding ``@module`` objects.

    Files written by kMCpy contain ``@module`` and ``@class`` keys. Newer monty
    releases decode those into objects for YAML unless ``cls=None`` is passed;
    older releases reject ``cls`` for YAML and never decode it.
    """
    try:
        return loadfn(str(filename), cls=None)
    except TypeError:
        return loadfn(str(filename))


def with_file_header(payload: Mapping[str, Any], filetype: str, format_version: int, **extra: Any) -> dict[str, Any]:
    """``payload`` as a file: ``@module``/``@class`` first, then ``filetype``, ``format_version`` and ``extra``."""
    head = {key: payload[key] for key in ("@module", "@class") if key in payload}
    return {**head, "filetype": filetype, "format_version": format_version, **extra, **payload}


def strip_file_header(
    data: Any, filetype: str, format_version: int, source: str | Path, hint: str = ""
) -> dict[str, Any]:
    """The payload of a file written with ``with_file_header``, without ``filetype`` and ``format_version``.

    A file without them was written before kMCpy 0.5 (or is another kind of
    file); a newer ``format_version`` needs a newer kMCpy. Both raise
    ``ValueError``, the first one with ``hint`` added.
    """
    if not isinstance(data, Mapping) or data.get("filetype") != filetype or "format_version" not in data:
        raise ValueError(
            f"{source} is not a {filetype} file with a format_version: files written "
            f"before kMCpy 0.5 do not load. {hint}".rstrip()
        )
    if data["format_version"] != format_version:
        raise ValueError(
            f"{source} has {filetype} format_version {data['format_version']!r}; this "
            f"kMCpy reads format_version {format_version}. Update kMCpy."
        )
    return {key: value for key, value in data.items() if key not in ("filetype", "format_version")}
