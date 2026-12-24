"""Two SYNTHETIC galaxies for the documentation and for a first try.

Nothing here was fitted to a real galaxy. ``hostsfh demo --out DIR`` writes the
input files of ``hostsfh events`` for both.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from .io import save_sfh
from .sfh import SFHPosterior, universe_age_gyr

REDSHIFT = 0.05
TIMESCALE_GYR = {"passive": 0.8, "star_forming": 6.}

# "event" because the demo asks the usual question: a supernova was seen in this
# galaxy, and its history was fitted like that of any other galaxy.
CONFIG = {
    "delay_edges_gyr": [0.04, 0.1, 0.2, 0.5, 1., 2., 4., 7., 13.],
    "dtds": [{"preset": "maoz-graur-2017"}, {"preset": "heringer-2019"}],
    "conditioning": "event",
}


def synthetic_host(kind, draws=400):
    """SYNTHETIC posterior of a galaxy of 1e10 formed Msun at redshift 0.05.

    Parameters
    ----------
    kind : {"passive", "star_forming"}
        The rate is ``t * exp(-t / tau)`` with a timescale ``tau`` near 0.8 or
        6 Gyr, from a start 0.5 to 3 Gyr after the Big Bang.
    draws : int
        Number of posterior draws. ``tau`` scatters by 25 per cent between them.

    Returns
    -------
    SFHPosterior
        One zone and 72 age cells: one below 30 Myr, 23 of 0.066 dex up to 1 Gyr
        and 48 of 0.25 Gyr. The draws are
        a fixed quasi-random sequence, so the numbers are always the same.
    """
    if kind not in TIMESCALE_GYR:
        raise ValueError(f"kind must be one of {', '.join(TIMESCALE_GYR)}; got {kind!r}")
    now = universe_age_gyr(REDSHIFT)
    edges = np.concatenate(([0.], np.geomspace(.03, 1., 24), np.linspace(1., now, 49)[1:]))
    index = np.arange(draws)
    tau = TIMESCALE_GYR[kind] * np.exp(.25 * ndtri((index + .5) / draws))
    start = .5 + 2.5 * (index * .5 * (5.**.5 - 1.) % 1.)
    middle = .5 * (edges[1:] + edges[:-1])
    elapsed = np.maximum(now - middle - start[:, None], 0.)
    mass = elapsed * np.exp(-elapsed / tau[:, None]) * np.diff(edges)
    mass *= 1e10 / mass.sum(axis=1, keepdims=True)
    return SFHPosterior(mass[:, None], edges[:-1], edges[1:], np.zeros(draws), ("global",),
                        f"SYNTHETIC_{kind}", "Kroupa 2001", now)


def write_demo(directory):
    """Write the two histories and ``events.json`` to a new folder.

    Returns the paths of the two history files: ``SYNTHETIC_passive_sfh.npz`` and
    ``SYNTHETIC_star_forming_sfh.npz``.
    """
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"{directory} exists; choose a new name or remove it first")
    directory.mkdir(parents=True)
    paths = []
    for kind in TIMESCALE_GYR:
        paths.append(directory / f"SYNTHETIC_{kind}_sfh.npz")
        save_sfh(paths[-1], synthetic_host(kind))
    (directory / "events.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
    return paths
