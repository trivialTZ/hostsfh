"""Read a finished fit: check its files against each other, and rebuild its histories."""
from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np

from hostsfh.posterior import normalized_log_weights
from hostsfh.sfh import SFHPosterior
from ._files import file_sha256, read_json
from .products import load_age_grid
from .sampling import check_descriptions, likelihood_tolerance, resume_advice
from .support import check_fit_status


@dataclass(frozen=True, eq=False)
class FitFiles:
    """A fit whose files belong together, see :func:`open_fit`."""
    folder: Path
    status: dict        # Content of status.json.
    result: dict        # Its description of the posterior on disk.
    model: dict         # MODEL.json
    reference: dict     # REFERENCE.json
    family: str
    posterior: Path
    context: Path
    history_grid: Path

    @property
    def host_id(self):
        return str(self.reference.get("host") or "")


def open_fit(fit, *, bundle=None, family=None, **paths):
    """Find and check the files of a finished fit.

    Parameters
    ----------
    fit : str or Path
        Folder written by ``hostsfh fit``.
    bundle : str or Path, optional
        Folder of the prepared host. Default: where it was when the fit was made. It is only read,
        and its context must have the content that the fit has recorded.
    family : {"delayed", "continuity4"}, optional
        Refuse a fit of the other family.
    **paths
        ``status``, ``posterior``, ``model``, ``reference``, ``context``, ``history_grid``: single
        files that are not at their usual place.

    Returns
    -------
    FitFiles

    Warns
    -----
    UserWarning
        If the fit has stopped before its targets.
    """
    given = {name: Path(path) for name, path in paths.items() if path is not None}
    folder = Path(fit)
    status_path = given.get("status", folder/"status.json")
    if not status_path.is_file():
        raise FileNotFoundError(f"{status_path} is missing; {folder} is not a folder written by "
                                "'hostsfh fit'")
    status = read_json(status_path)
    settings = check_fit_status(status, status_path)
    # Version 0.1 described the posterior in the status itself.
    result = status.get("last_exported_posterior") or (
        status if status.get("posterior_available") else None)
    posterior = given.get("posterior", folder/"posterior.npz")
    if not result or not posterior.is_file():
        raise FileNotFoundError(f"the fit in {folder} has no posterior yet (posterior.npz is "
                                "missing, or status.json does not describe it)")

    context = given.get("context")
    if context is None:
        context = (Path(bundle)/"context.npz" if bundle is not None
                   else Path(settings.get("context") or "context.npz"))
    for path in (context, context.with_suffix(".schema.json")):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. If the prepared host has moved, give its "
                                    "folder with --bundle (Python: bundle=...)")
    recorded = (status.get("inputs") or settings.get("inputs") or {}).get("context_sha256")
    if recorded and file_sha256(context) != recorded:
        raise ValueError(f"{context} is not the file that was fitted in {folder}: its content has "
                         "changed")
    history_grid = given.get("history_grid", context.parent/"history_grid.npz")
    if not history_grid.is_file():
        raise FileNotFoundError(f"{history_grid} is missing; it holds the age cells of the "
                                "prepared host. Another place can be given with --history-grid")

    model = _description(folder, context.parent, "MODEL.json", given.get("model"))
    reference = _description(folder, context.parent, "REFERENCE.json", given.get("reference"))
    if family is not None and family != settings.get("family"):
        raise ValueError(f"the fit in {folder} is of family {settings.get('family')!r}, not "
                         f"{family!r}")
    family = check_descriptions(model, reference, settings.get("family"))
    _warn_unfinished(folder, result, settings, status.get("numerical_stop_reason"))
    return FitFiles(folder, status, result, model, reference, family, posterior, context,
                    history_grid)


def _description(folder, bundle, name, given):
    """Content of MODEL.json or REFERENCE.json; the copy in the fit folder counts."""
    copy = folder/name
    if not copy.is_file():
        return read_json(given if given is not None else bundle/name)
    content = read_json(copy)
    if given is not None and read_json(given) != content:
        raise ValueError(f"{given} differs from {copy}, the copy made when the fit was started")
    return content


def _warn_unfinished(folder, result, settings, stop_reason):
    if result.get("native_numerical_targets_reached") is True:
        return
    if not result.get("explored"):
        text = ("before the prior was explored to the end. The posterior can miss the best "
                "region, whatever its effective sample size")
    elif (result.get("n_eff") or 0.) >= (settings.get("n_eff") or 0.):
        text = (f"before every shell of the sampler had {settings.get('n_shell')} points. The "
                "tails of the posterior can be too short")
    else:
        text = (f"at an effective sample size of {result.get('n_eff') or 0.:.0f}, below its "
                f"target of {settings.get('n_eff') or 0.:g}")
    warnings.warn(f"the fit in {folder} stopped early, {text}. "
                  + resume_advice(folder, stop_reason), stacklevel=4)


def read_posterior(fit):
    """Return ``theta`` (row, parameter), normalized ``log_weight`` and ``log_likelihood``."""
    with np.load(fit.posterior, allow_pickle=False) as source:
        missing = {"theta", "log_weight", "log_likelihood"}-set(source.files)
        if missing:
            raise ValueError(f"{fit.posterior} lacks the arrays {', '.join(sorted(missing))}")
        theta, log_weight, log_likelihood = (
            source[name] for name in ("theta", "log_weight", "log_likelihood"))
        calls = int(source["n_like"]) if "n_like" in source.files else None
    rows, order = len(theta), fit.model["sampled_parameter_order"]
    if theta.shape != (rows, len(order)) or any(x.shape != (rows,) for x in (log_weight,
                                                                             log_likelihood)):
        raise ValueError(f"{fit.posterior}: theta has shape {theta.shape}, log_weight "
                         f"{log_weight.shape} and log_likelihood {log_likelihood.shape}; expected "
                         f"{len(order)} parameters, and one weight and likelihood per row")
    if (rows != fit.result.get("posterior_rows", rows)
            or (calls is not None and calls != fit.result.get("n_like", calls))):
        raise ValueError(f"{fit.posterior} has {rows} rows and is not the posterior described in "
                         f"status.json ({fit.result.get('posterior_rows')} rows). If the fit was "
                         "killed while writing, continue it with --resume")
    if not np.isfinite(theta).all():
        raise ValueError(f"{fit.posterior} has parameters that are not finite")
    return theta.astype(float), normalized_log_weights(log_weight), log_likelihood.astype(float)


def zone_names(fit, zones):
    """Names of the zones of a fit, in the order of its parameters."""
    names = fit.model.get("zones") or (["inner", "outer"] if zones == 2 else ["global"])
    if len(names) != zones or (zones == 2 and "global" in names):
        raise ValueError(f"MODEL.json names the zones {names}, but the prepared host has {zones}")
    return tuple(names)


def check_likelihood(actual, recorded, weight, context):
    """Compare recomputed ln L with the values stored in the posterior.

    This ties the posterior to the prepared host: other data or another model would give other
    numbers. Only rows of positive weight count. Returns the largest difference.
    """
    used = weight > 0
    difference = np.abs(actual[used]-recorded[used])
    wrong = ~(difference <= likelihood_tolerance(recorded[used]))
    if wrong.any():
        raise ValueError(
            f"the likelihood of {wrong.sum()} of {used.sum()} checked posterior rows does not "
            f"agree with {context}: ln L differs by up to {np.max(difference[wrong]):.3g} "
            "(allowed: 1e-6). This is not the prepared host of this fit, or it has been changed")
    return float(difference.max(initial=0.))


def load_fit_sfh(fit, *, bundle=None, max_draws=20000, **paths):
    """Star-formation histories of a finished fit, for :func:`hostsfh.convolve`.

    Parameters
    ----------
    fit : str or Path
        Folder written by ``hostsfh fit``.
    bundle : str or Path, optional
        Folder of the prepared host, if it has moved since the fit.
    max_draws : int or None
        Largest number of draws to return. If the fit has more rows, some are picked at equal steps
        of the cumulative posterior weight and weighted by how often they are picked: an unbiased,
        repeatable subsample. Otherwise, or with None, every row of positive weight is returned
        with its own weight.
    **paths
        Single files that are not in these folders, see :func:`open_fit`.

    Returns
    -------
    hostsfh.SFHPosterior
        Formed mass in the age cells of the model, with the zones "inner" and "outer", or "global"
        for a fit with one zone. ``.with_global()`` adds the sum of inner and outer.

    Notes
    -----
    The histories take 8 bytes x draws x zones x age cells, half a gigabyte for 20 000 draws of two
    zones with 1650 cells, and a fit can have 100 000 rows or more. ``hostsfh export`` uses all
    rows and needs little memory for any number of them.

    The likelihood of the returned rows is computed again and must agree with the fit, so a wrong
    or changed bundle is noticed.

    Examples
    --------
    >>> sfh = load_fit_sfh("fits/host1", max_draws=4000)                       # doctest: +SKIP
    >>> kernels = hostsfh.convolve(sfh, delay_edges_gyr=edges, dtds=dtds)      # doctest: +SKIP
    """
    files = open_fit(fit, bundle=bundle, **paths)
    theta, log_weight, log_likelihood = read_posterior(files)
    rows, log_weight = _pick_rows(log_weight, max_draws)

    import jax
    from hostsfh.backends.jax.array_bundle import check_context, load_tree
    from hostsfh.backends.jax.science_model import evaluate_theta
    context = load_tree(files.context)
    zones = zone_names(files, check_context(context)["zones"])
    grid = load_age_grid(files.history_grid, context["sed"])
    max_age_gyr = float(context["sed"]["universe_age_year"])/1e9
    context = jax.device_put(context)

    batch = min(128, len(rows))
    mass = np.empty((len(rows), len(zones), len(grid.cells)))
    total = np.empty(len(rows))
    for start in range(0, len(rows), batch):
        part = rows[start:start+batch]
        # Every batch has the same size, so that the model is compiled only once.
        filled = np.concatenate((part, np.repeat(part[-1:], batch-len(part))))
        model = evaluate_theta(theta[filled], context, files.family)
        mass[start:start+len(part)] = np.asarray(model["sfh_mass"])[:len(part), :, grid.cells]
        total[start:start+len(part)] = np.asarray(model["total"])[:len(part)]
    check_likelihood(total, log_likelihood[rows], np.ones(len(rows)), files.context)
    return SFHPosterior(mass, grid.lower_gyr, grid.upper_gyr, log_weight, zones, files.host_id,
                        str(files.model.get("imf") or ""), max_age_gyr)


def _pick_rows(log_weight, max_draws):
    """Rows to use and their log weights."""
    weight = np.exp(log_weight)
    rows = np.flatnonzero(weight > 0)
    if max_draws is None or len(rows) <= max_draws:
        return rows, log_weight[rows]
    if max_draws < 1:
        raise ValueError(f"max_draws must be 1 or larger, got {max_draws}")
    cumulative = np.cumsum(weight[rows])
    steps = (np.arange(max_draws)+.5)/max_draws*cumulative[-1]
    picked, times = np.unique(np.searchsorted(cumulative, steps), return_counts=True)
    return rows[picked], np.log(times)
