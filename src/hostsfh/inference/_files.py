"""Small file helpers shared by the sampler and the exporter."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


def json_ready(value):
    """Return ``value`` built only from types that strict JSON can hold.

    NumPy arrays and scalars become lists and Python numbers, paths and dictionary keys become
    strings. JSON has no infinities or NaN: those become ``"inf"``, ``"-inf"`` and ``None``.
    """
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else "inf" if value > 0 else "-inf"
    return value


def write_json(path, value):
    """Write ``value`` as indented JSON; readers see the old file or the new one, never a part."""
    path = Path(path)
    temporary = path.with_name(path.name+".tmp")
    try:
        temporary.write_text(json.dumps(json_ready(value), indent=2, allow_nan=False)+"\n",
                             encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    """Read a JSON file; a missing or broken file is named in the error."""
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error


def file_sha256(path):
    """Return the SHA-256 of a file as 64 hexadecimal digits."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
