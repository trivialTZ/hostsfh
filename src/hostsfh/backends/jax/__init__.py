"""Optional native-discrete FP64 JAX backend; import does not load JAX.

Numeric contexts come from the real native BAGPIPES export. This package does
not ship templates, download data, or replace a missing physical model.
"""
from pathlib import Path

BACKEND_REVISION = "HOSTSFH_NATIVE_DISCRETE_JAX_20261015_V1"


def backend_directory():
    """Return the installed numeric backend directory for target provenance."""
    return Path(__file__).resolve().parent
