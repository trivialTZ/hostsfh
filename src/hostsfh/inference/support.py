"""Pure posterior storage support and packaged target identity checks."""
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

from hostsfh.backends.jax import BACKEND_REVISION, backend_directory

PACKAGED_SAMPLER = "hostsfh.inference.sampling"
PACKAGED_BACKEND = "hostsfh.backends.jax.science_model.loglike_cube"


def validate_packaged_sampler_status(status):
    """Reject legacy/synthetic/changed-target archives before re-derivation.

    Legacy product tables remain readable through the core readers. Producing
    new physical products requires a packaged sampling run with its own saved
    32-row comparison against an authentic native model export.
    """
    settings = status.get("settings", {})
    if settings.get("package_sampler") != PACKAGED_SAMPLER:
        raise ValueError("Product export requires packaged sampler output; read legacy products with the core readers")
    if (settings.get("runtime_revision") != BACKEND_REVISION
            or Path(settings.get("runtime_code", "")).resolve() != backend_directory()):
        raise ValueError("Product backend differs from the recorded packaged sampler target")
    parity = settings.get("native_setup_parity", {})
    if (parity.get("passed") is not True or parity.get("rows") != 32
            or not parity.get("source")):
        raise ValueError("Packaged sampler lacks its recorded native 32-row setup comparison")
    if status.get("backend", {}).get("likelihood_backend") != PACKAGED_BACKEND:
        raise ValueError("Product export requires the recorded packaged physical backend")
    return settings



def validate_recorded_posterior(status, posterior):
    """Bind the archive to its packaged sampler status before creating outputs."""
    if status.get("posterior_available") is not True:
        raise ValueError("Sampler status declares no available posterior")
    recorded = status.get("posterior")
    if (not isinstance(recorded, str) or not recorded
            or Path(posterior).resolve() != Path(recorded).resolve()):
        raise ValueError("Requested posterior differs from the sampler's recorded posterior")
    return Path(recorded).resolve()

def materialized_support(log_weight, tolerance=1e-12):
    """Compact deterministic history materialization with a probability bound.

    Every original parameter row/log weight remains in posterior_joint.npz and
    reconstructs its full history. Only the redundant dense SFH/Q matrices omit
    a tail whose *total* posterior probability is at most tolerance. This is
    numerical storage compression, never a selection by an SFH or SN outcome.
    """
    log_weight=np.asarray(log_weight,float)
    if not 0<=tolerance<1e-6:raise ValueError('history compression needs a small explicit bound')
    order=np.argsort(log_weight,kind='stable')
    cumulative=np.cumsum(np.exp(log_weight[order]))
    omitted=order[cumulative<=tolerance]
    keep=np.ones(len(log_weight),bool);keep[omitted]=False
    keep&=np.isfinite(log_weight)
    support=np.flatnonzero(keep)
    if not len(support):raise ValueError('empty weighted history support')
    log_mass=float(logsumexp(log_weight[~keep])) if (~keep).any() else -np.inf
    lost=float(np.exp(log_mass))
    if lost>tolerance*(1+1e-10)+1e-16:raise ValueError('tail probability exceeds declared compression bound')
    exported=log_weight[support]-logsumexp(log_weight[support])
    return support,exported,dict(total_omitted_posterior_probability=lost,
        omitted_log_probability=log_mass,omitted_original_rows=np.flatnonzero(~keep),
        tolerance=tolerance,maximum_Q_probability_error_bound=lost,
        all_original_parameters_and_weights_preserved=True,
        semantics='Only dense derived arrays compressed; all native histories remain reconstructible from original parameters')
