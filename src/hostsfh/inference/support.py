"""Names that a fit records about itself, and the check that a fit can be interpreted."""
from hostsfh.backends.jax import COMPATIBLE_REVISIONS

PACKAGED_SAMPLER = "hostsfh.inference.sampling"
PACKAGED_BACKEND = "hostsfh.backends.jax.science_model.loglike_cube"


def check_fit_status(status, source="status.json"):
    """Check that ``status.json`` belongs to a fit whose parameters this version understands.

    The likelihood revision and the comparison with the 32 reference rows are recorded by
    ``hostsfh fit``. Where the package is installed does not matter.

    Returns
    -------
    dict
        The settings of the fit.
    """
    settings = status.get("settings") or {}
    if (settings.get("package_sampler") != PACKAGED_SAMPLER
            or (status.get("backend") or {}).get("likelihood_backend") != PACKAGED_BACKEND):
        raise ValueError(f"{source} was not written by 'hostsfh fit'; only its fits can be used "
                         "here")
    if settings.get("runtime_revision") not in COMPATIBLE_REVISIONS:
        raise ValueError(f"{source}: the fit used likelihood revision "
                         f"{settings.get('runtime_revision')!r}; this version of hostsfh reads "
                         f"{', '.join(COMPATIBLE_REVISIONS)}")
    if (settings.get("native_setup_parity") or {}).get("passed") is not True:
        raise ValueError(f"{source} does not say that the likelihood reproduced the reference "
                         "rows of the prepared host; run the fit again")
    return settings
