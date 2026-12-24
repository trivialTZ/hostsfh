"""Optional JAX version of the galaxy model and likelihood (64-bit floats, CPU or GPU).

Importing this package does not load JAX. Importing ``science_model``, ``science_sed`` or
``science_likelihood`` does, and switches JAX to 64-bit floats for the whole Python process.

The modules read a *context*: a nested dictionary of numeric arrays with the sections ``sed``
(stellar templates, filters, age cells), ``prior`` and ``likelihood`` (data and responses).
:mod:`hostsfh.backends.jax.array_bundle` lists every array. No stellar templates are shipped;
:func:`hostsfh.synthetic.write_bundle` makes a SYNTHETIC context to try things with.

======================  ===================================================================
``array_bundle``        read, write and check a context (NumPy only)
``science_prior``       unit cube -> physical parameters
``science_sed``         parameters of one stellar population -> photometry, spectrum, masses
``science_likelihood``  photometry and spectra -> log-likelihood, held-band predictions
``science_model``       the whole chain, for one or two populations ("zones")
======================  ===================================================================
"""
from pathlib import Path

BACKEND_REVISION = "HOSTSFH_JAX_V2"
#: Fits made with any of these revisions describe the same likelihood (|difference| < 1e-6).
COMPATIBLE_REVISIONS = ("HOSTSFH_NATIVE_DISCRETE_JAX_20261015_V1", BACKEND_REVISION)


def backend_directory():
    """Return the folder of the installed backend."""
    return Path(__file__).resolve().parent


def require_x64():
    """Raise if JAX is not using 64-bit floats; 32-bit results would be silently wrong."""
    import jax
    if not jax.config.jax_enable_x64:
        raise RuntimeError("The hostsfh likelihood needs 64-bit JAX. Call "
                           "jax.config.update('jax_enable_x64', True) and try again.")
