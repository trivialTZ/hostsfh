"""Read, write and check contexts: nested dictionaries of numeric arrays, without pickle.

A context has everything the likelihood of one galaxy needs. Sizes: A age cells, S template
ages, M metallicities, W template wavelengths, F bands, Z zones (1 or 2), D parameters, n
parameters per zone (5 or 6), N wavelengths of the spectral model, P pixels, K anything.

``sed``
    ``schema_version`` = 1; ``family_code`` 0 = delayed, 1 = continuity4;
    ``parameter_bounds`` (n, 2);
    ``age_year``, ``age_width_year`` (A,): centre and width of the age cells;
    ``universe_age_year``;
    ``histogram_edge_index`` (S+1,): template s collects the cells from entry s up to, not
    including, entry s+1;
    ``continuity_mask`` (A, 4): cells of the four age bins, youngest bin first, and
    ``bin_edges_year`` (5,), both only used by continuity4;
    ``wavelength_rest_A`` (W,), ``wavelength_delta_A`` (W-1,): grid and its steps;
    ``metallicity_nodes`` (M,): solar units;
    ``stellar_young_flat``, ``stellar_old_flat``, ``nebular_flat`` (M*S, W): Lsun/A per formed
    Msun, ages of the first metallicity first; young starlight is the part that shines on gas;
    ``ionizing`` (W,): True where gas absorbs the young starlight;
    ``attenuation_cont`` (W,): dust attenuation in magnitudes for Av = 1;
    ``dust_emission_template`` (W,): 1/A, integral 1; ``igm_transmission`` (W,);
    ``solar_luminosity_erg_s``; ``luminosity_flux_denominator``: 4 pi D_L^2 (1+z) in cm2;
    ``photometry_matrix`` (F, W): turns observed erg/s/cm2/A into microJy in each band, with
    the filter curve and Milky Way dust;
    ``spectral_index``, ``spectral_weight`` (N, K): interpolation from the template grid to
    ``model_wave``, only with spectra.

``prior``
    See :func:`hostsfh.backends.jax.science_prior.prior_arrays`.

``likelihood``
    ``photometry_weights`` (F, Z): share of each zone's light that a band measures;
    ``photometry``: dict of ``observed`` (F,) and ``covariance`` (F, F) in microJy,
    ``fraction`` and ``absolute`` (F,), model errors relative to the model flux and in microJy,
    and for the fitted and the held bands ``fit_index``, ``fit_mask``, ``fit_count``,
    ``held_index``, ``held_mask``, ``held_count`` (mask False = empty slot);
    ``spectra``: tuple of dicts, empty for photometry only. The remaining entries are only
    used with spectra:
    ``model_wave`` (N,): rest wavelengths in A, uniform in log with step ``dlog``;
    ``speed_kms``: speed of light; ``sigma_max_kms``: upper limit of the dispersion, needed
    whenever the prior has one;
    ``kernel_offsets``: -r ... r with r at least 4 sigma_max in pixels of ``model_wave``.

Each spectrum
    ``zone_weights`` (Z,): share of each zone's light in the slit or fibre;
    ``foreground`` (N,): Milky Way transmission;
    ``response_index``, ``response_weight`` (P, K): model pixels that make up a data pixel,
    line-spread function included; only relative values matter;
    ``basis_sd`` (P, K): calibration polynomials times their prior standard deviation, first
    column = overall amplitude;
    ``inverse_chol`` (P, P), ``white_y`` (P,), ``yy``: L^-1, L^-1 y and its square, for data y
    with covariance L L^T;
    ``noise_a``, ``noise_b``: inverse-gamma prior of the factor on that covariance;
    ``log_constant``: lnGamma(a+P/2) - lnGamma(a) + a ln b - P/2 ln(2 pi) - ln det L;
    ``pixel_mask`` (P,), ``pixel_count``.
"""
import json
from pathlib import Path

import numpy as np

FAMILY_CODES = ("delayed", "continuity4")
ZONE_PARAMETER_COUNT = {"delayed": 5, "continuity4": 6}


def _npz_path(path):
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(f"The file name must end in .npz, got {str(path)!r}")
    return path


def save_tree(path, tree):
    """Write nested dicts, lists and tuples of numbers to ``NAME.npz`` + ``NAME.schema.json``.

    Parameters
    ----------
    path : str or Path
        File name ending in ``.npz``.
    tree : dict, list or tuple
        May be nested; every leaf must be numeric or boolean.
    """
    path = _npz_path(path)
    leaves = {}

    def encode(value):
        if isinstance(value, dict):
            return {"kind": "dict", "items": [[k, encode(v)] for k, v in value.items()]}
        if isinstance(value, (tuple, list)):
            return {"kind": "tuple" if isinstance(value, tuple) else "list",
                    "items": [encode(v) for v in value]}
        array = np.asarray(value)
        if array.dtype.kind not in "biufc":
            raise TypeError(f"Only numeric arrays can be stored, got {type(value).__name__}")
        key = f"array_{len(leaves):04d}"
        leaves[key] = array
        return {"kind": "array", "key": key}

    schema = encode(tree)
    np.savez(path, **leaves)
    path.with_suffix(".schema.json").write_text(json.dumps(schema, indent=2)+"\n")


def load_tree(path):
    """Read what :func:`save_tree` wrote; the schema file must lie beside the ``.npz`` file."""
    path = _npz_path(path)
    schema = json.loads(path.with_suffix(".schema.json").read_text())
    with np.load(path, allow_pickle=False) as source:
        def decode(node):
            kind = node["kind"]
            if kind == "array":
                return source[node["key"]].copy()
            if kind == "dict":
                return {k: decode(v) for k, v in node["items"]}
            if kind in ("list", "tuple"):
                values = [decode(v) for v in node["items"]]
                return tuple(values) if kind == "tuple" else values
            raise ValueError(f"Unknown entry {kind!r} in {path.with_suffix('.schema.json')}")
        return decode(schema)


def check_context(context):
    """Check that the arrays of a context fit together and return its layout.

    Returns
    -------
    dict
        ``family`` ("delayed" or "continuity4"), ``zones`` (1 or 2), ``n_dim``,
        ``kinematics`` (True if velocity and dispersion are sampled), ``bands``, ``spectra``.

    Raises
    ------
    ValueError
        Names the first array that does not fit.
    """
    def need(condition, message):
        if not condition:
            raise ValueError("context: "+message)

    need(set(context) >= {"sed", "prior", "likelihood"}, "needs sed, prior and likelihood")
    sed, likelihood = context["sed"], context["likelihood"]
    phot, spectra = likelihood["photometry"], likelihood["spectra"]
    code = int(sed["family_code"])
    need(code in (0, 1), f"sed/family_code must be 0 or 1, got {code}")
    family = FAMILY_CODES[code]
    n = ZONE_PARAMETER_COUNT[family]
    bands, zones = np.shape(likelihood["photometry_weights"])
    need(zones in (1, 2), f"photometry_weights must have 1 or 2 columns, got {zones}")
    n_dim = len(context["prior"]["kind"])
    need(n_dim in (zones*n, zones*n+2), f"{family} with {zones} zone(s) has {zones*n} or "
         f"{zones*n+2} parameters, prior/kind has {n_dim}")
    kinematics = n_dim == zones*n+2
    need(kinematics or not spectra, "spectra need the velocity and dispersion parameters")
    need("sigma_max_kms" in likelihood or not kinematics,
         "a prior with velocity and dispersion needs likelihood/sigma_max_kms")
    for name in ("interpolation_bounds", "physical_bounds", "student_loc_scale",
                 "student_cdf_bounds"):
        need(np.shape(context["prior"][name]) == (n_dim, 2),
             f"prior/{name} must have shape ({n_dim}, 2)")

    ages, waves = len(sed["age_year"]), len(sed["wavelength_rest_A"])
    templates = len(sed["metallicity_nodes"])*(len(sed["histogram_edge_index"])-1)
    shapes = dict(parameter_bounds=(n, 2), age_width_year=(ages,), wavelength_delta_A=(waves-1,),
                  photometry_matrix=(bands, waves))
    shapes.update(dict.fromkeys(("stellar_young_flat", "stellar_old_flat", "nebular_flat"),
                                (templates, waves)))
    shapes.update(dict.fromkeys(("ionizing", "attenuation_cont", "dust_emission_template",
                                 "igm_transmission"), (waves,)))
    if family == "continuity4":
        shapes["continuity_mask"] = (ages, 4)
    for name, shape in shapes.items():
        need(np.shape(sed[name]) == shape,
             f"sed/{name} must have shape {shape}, got {np.shape(sed[name])}")
    edge_index = np.asarray(sed["histogram_edge_index"])
    need(np.all(np.diff(edge_index) >= 0) and edge_index[0] >= 0 and edge_index[-1] <= ages,
         f"sed/histogram_edge_index must increase within 0 ... {ages}")
    for name, shape in dict(observed=(bands,), fraction=(bands,), absolute=(bands,),
                            covariance=(bands, bands)).items():
        need(np.shape(phot[name]) == shape,
             f"likelihood/photometry/{name} must have shape {shape}, got {np.shape(phot[name])}")
    used = np.concatenate((phot["fit_index"], phot["held_index"]))
    need(len(set(used)) == len(used) and np.all((used >= 0) & (used < bands)),
         f"fit_index and held_index must be different bands within 0 ... {bands-1}")

    def inside(index, size):                 # JAX would silently use the nearest valid entry
        return np.min(index) >= 0 and np.max(index) < size

    if spectra:
        wave = np.asarray(likelihood["model_wave"])
        need(np.shape(sed["spectral_index"])[0] == len(wave),
             "sed/spectral_index needs one row per likelihood/model_wave entry")
        need(np.allclose(np.diff(np.log(wave)), likelihood["dlog"], rtol=1e-6, atol=0),
             "likelihood/model_wave must be uniform in log wavelength with step dlog")
        need(inside(sed["spectral_index"], waves), "sed/spectral_index points outside the grid")
        reach = int(4*likelihood["sigma_max_kms"]/likelihood["speed_kms"]/likelihood["dlog"]+.5)
        need(len(likelihood["kernel_offsets"]) >= 2*reach+1,
             f"likelihood/kernel_offsets must reach {reach} pixels for sigma_max_kms")
        for i, exposure in enumerate(spectra):
            need(np.shape(exposure["zone_weights"]) == (zones,),
                 f"likelihood/spectra/{i}/zone_weights must have {zones} entries")
            need(len(exposure["foreground"]) == len(wave),
                 f"likelihood/spectra/{i}/foreground must have {len(wave)} entries")
            need(inside(exposure["response_index"], len(wave)),
                 f"likelihood/spectra/{i}/response_index points outside model_wave")
    return dict(family=family, zones=zones, n_dim=n_dim, kinematics=kinematics, bands=bands,
                spectra=len(spectra))
