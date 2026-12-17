"""CPU-only exact-shape padding for current spatial science runtime contexts.

Padding changes array capacities and photometric ordering, not observations,
priors, response operators or likelihood normalization. Unsupported shared
physical-grid/exposure structures raise instead of pretending compile reuse.
No model construction, JAX import or physical evaluation occurs here.
"""
from copy import deepcopy
import numpy as np

VERSION = "SCIENCE_SAME_SHAPE_CONTEXT_PADDING_20261013_V1"


def _pad(value, shape, fill=0):
    value = np.asarray(value)
    if len(shape) != value.ndim or any(a > b for a, b in zip(value.shape, shape)):
        raise ValueError("Padding target cannot truncate or change array rank")
    result = np.full(shape, fill, dtype=value.dtype)
    result[tuple(slice(0, n) for n in value.shape)] = value
    return result


def _leaves(tree, prefix=""):
    if isinstance(tree, dict):
        for key in sorted(tree):
            yield from _leaves(tree[key], prefix+"/"+key)
    elif isinstance(tree, tuple):
        for i, value in enumerate(tree):
            yield from _leaves(value, prefix+"/"+str(i))
    else:
        value = np.asarray(tree)
        if value.dtype.kind not in "biuf":
            raise ValueError("Context must contain only numeric arrays and tuples/dictionaries")
        yield prefix, value


def _indices(phot, name, n):
    index = np.asarray(phot[name+"_index"])
    mask = np.asarray(phot[name+"_mask"])
    if (index.ndim != 1 or index.dtype.kind not in "iu" or mask.shape != index.shape
            or not mask.all() or int(phot[name+"_count"]) != len(index)
            or np.any(index < 0) or np.any(index >= n) or len(np.unique(index)) != len(index)):
        raise ValueError("pad_contexts requires unpadded native fit/held indices and counts")
    return index


def pad_contexts(contexts):
    """Return ``(padded_contexts, layout)`` with identical numeric pytree shapes.

    Inputs have exactly {sed, prior, likelihood}. Photometric outputs are
    remapped to distinct fit/held/unused blocks. Layout provides each original
    row's padded position and original exposure sizes to strip predictions.
    Fine-age/SSP/metallicity grids and exposure count must agree. Stellar
    output wavelength arrays retain each host's values but require the same
    length. Physical array contents are never borrowed from another host.
    """
    if not contexts:
        raise ValueError("Need at least one science context")
    if any(set(c) != {"sed", "prior", "likelihood"} for c in contexts):
        raise ValueError("Expected context keys {sed, prior, likelihood}")
    first = contexts[0]
    family = int(first["sed"]["family_code"])
    if family not in (0, 1):
        raise ValueError("Only current delayed/continuity4 contexts supported")
    nstar = len(first["likelihood"]["model_wave"])
    nexposure = len(first["likelihood"]["spectra"])
    original = []
    for c in contexts:
        sed, prior, like = c["sed"], c["prior"], c["likelihood"]
        if (int(sed["schema_version"]) != 1 or int(like["schema_version"]) != 1
                or int(sed["family_code"]) != family
                or len(like["spectra"]) != nexposure):
            raise ValueError("Group requires one native family/schema and equal exposure count")
        for key in ("age_year", "age_width_year", "histogram_edge_index", "metallicity_nodes"):
            if not np.array_equal(sed[key], first["sed"][key]):
                raise ValueError("Group requires identical native fine-age/SSP/metallicity coordinates: "+key)
        if any(np.asarray(sed[k]).shape[0] != np.asarray(first["sed"][k]).shape[0]
               for k in ("stellar_young_flat", "stellar_old_flat", "nebular_flat")):
            raise ValueError("Native SSP/metallicity contraction dimensions differ")
        if (len(like["model_wave"]) != nstar
                or not np.array_equal(sed["spectral_wavelength_rest_A"], like["model_wave"])
                or sed["spectral_index"].shape[0] != nstar
                or not np.array_equal(like["kernel_offsets"], first["likelihood"]["kernel_offsets"])):
            raise ValueError("Group requires common stellar-output length and kernel-offset capacity")
        prior_shapes = {p: a.shape for p, a in _leaves(prior)}
        if prior_shapes != {p: a.shape for p, a in _leaves(first["prior"])}:
            raise ValueError("Native same-family prior array structures differ")
        phot = like["photometry"]
        n = len(phot["observed"])
        fit, held = _indices(phot, "fit", n), _indices(phot, "held", n)
        if np.intersect1d(fit, held).size:
            raise ValueError("Native fit/held observations must be disjoint")
        unused = np.setdiff1d(np.arange(n), np.r_[fit, held])
        if (sed["photometry_matrix"].shape != (n, len(sed["wavelength_rest_A"]))
                or like["photometry_weights"].shape != (n, 2)
                or phot["covariance"].shape != (n, n)):
            raise ValueError("Native photon/photometric response ordering differs")
        for exp in like["spectra"]:
            p = len(exp["white_y"])
            if (exp["pixel_mask"].shape != (p,) or not exp["pixel_mask"].all()
                    or int(exp["pixel_count"]) != p or p < 1
                    or exp["inverse_chol"].shape != (p, p)
                    or exp["response_index"].shape != exp["response_weight"].shape
                    or exp["response_index"].shape[0] != p
                    or exp["basis_sd"].shape[0] != p or exp["basis_sd"].shape[1] < 1
                    or exp["foreground"].shape != (nstar,)):
                raise ValueError("Expected unpadded retained spectral rows and whitening")
        original.append(dict(photometry_count=n, fit_index=fit, held_index=held,
            unused_index=unused, sed_wavelength_count=len(sed["wavelength_rest_A"]),
            shapes={path: list(a.shape) for path, a in _leaves(c)}))
    fitmax = max(len(x["fit_index"]) for x in original)
    heldmax = max(len(x["held_index"]) for x in original)
    unusedmax = max(len(x["unused_index"]) for x in original)
    nphot = fitmax+heldmax+unusedmax
    wmax = max(x["sed_wavelength_count"] for x in original)
    sed_projection_width = max(c["sed"]["spectral_index"].shape[1] for c in contexts)
    exposure_sizes = []
    for i in range(nexposure):
        exps = [c["likelihood"]["spectra"][i] for c in contexts]
        exposure_sizes.append(dict(pixels=max(len(e["white_y"]) for e in exps),
            response_width=max(e["response_index"].shape[1] for e in exps),
            basis_columns=max(e["basis_sd"].shape[1] for e in exps),
            banded_rows=max(e["cholesky_banded"].shape[0] for e in exps)))
    padded, host_layout = [], []
    for c, old in zip(contexts, original):
        new = deepcopy(c)
        sed, like = new["sed"], new["likelihood"]
        fit, held, unused = (old[k] for k in ("fit_index", "held_index", "unused_index"))
        mapping = np.empty(old["photometry_count"], dtype=np.int32)
        mapping[fit] = np.arange(len(fit))
        mapping[held] = fitmax+np.arange(len(held))
        mapping[unused] = fitmax+heldmax+np.arange(len(unused))
        phot = like["photometry"]
        for key in ("observed", "fraction", "absolute"):
            value = np.zeros(nphot, dtype=phot[key].dtype)
            value[mapping] = phot[key]
            phot[key] = value
        covariance = np.eye(nphot, dtype=phot["covariance"].dtype)
        covariance[np.ix_(mapping, mapping)] = phot["covariance"]
        phot["covariance"] = covariance
        for name, indices, start, capacity in (("fit", fit, 0, fitmax),
                                                ("held", held, fitmax, heldmax)):
            phot[name+"_index"] = np.arange(start, start+capacity, dtype=np.int32)
            phot[name+"_mask"] = np.arange(capacity) < len(indices)
            # Native fit_count/held_count intentionally retained.
        for key in ("photometry_weights", "photometry_compensated"):
            value = np.zeros((nphot,)+like[key].shape[1:], dtype=like[key].dtype)
            value[mapping] = like[key]
            like[key] = value
        matrix = np.zeros((nphot, wmax), dtype=sed["photometry_matrix"].dtype)
        matrix[mapping, :old["sed_wavelength_count"]] = sed["photometry_matrix"]
        sed["photometry_matrix"] = matrix
        for key in ("stellar_young_flat", "stellar_old_flat", "nebular_flat"):
            sed[key] = _pad(sed[key], (sed[key].shape[0], wmax))
        for key, fill in (("attenuation_cont", 0.), ("dust_emission_template", 0.),
                          ("igm_transmission", 1.), ("ionizing", False)):
            sed[key] = _pad(sed[key], (wmax,), fill)
        # Repeated final wavelength is descriptive only. Crucially every
        # added trapezoid interval has zero width, hence no artificial energy.
        sed["wavelength_rest_A"] = _pad(sed["wavelength_rest_A"], (wmax,),
                                         sed["wavelength_rest_A"][-1])
        sed["wavelength_delta_A"] = _pad(sed["wavelength_delta_A"], (wmax-1,), 0.)
        for key in ("spectral_index", "spectral_weight"):
            sed[key] = _pad(sed[key], (nstar, sed_projection_width))
        exps = []
        sizes = []
        for exp, capacity in zip(like["spectra"], exposure_sizes):
            p, k = len(exp["white_y"]), exp["basis_sd"].shape[1]
            size = capacity["pixels"]
            inverse = np.eye(size, dtype=exp["inverse_chol"].dtype)
            inverse[:p, :p] = exp["inverse_chol"]
            exp["inverse_chol"] = inverse
            for key in ("response_index", "response_weight"):
                exp[key] = _pad(exp[key], (size, capacity["response_width"]))
            exp["basis_sd"] = _pad(exp["basis_sd"], (size, capacity["basis_columns"]))
            exp["white_y"] = _pad(exp["white_y"], (size,))
            exp["pixel_mask"] = _pad(exp["pixel_mask"], (size,), False)
            exp["cholesky_banded"] = _pad(exp["cholesky_banded"], (capacity["banded_rows"], size))
            exp["cholesky_banded"][0, p:] = 1.
            # Original n, yy, determinant, noise prior and log_constant remain.
            exps.append(exp)
            sizes.append(dict(pixels=p, basis_columns=k))
        like["spectra"] = tuple(exps)
        padded.append(new)
        host_layout.append(dict(original_shapes=old["shapes"],
            photometry_original_to_padded=mapping.tolist(),
            original_fit_index=fit.tolist(), original_held_index=held.tolist(),
            fit_count=len(fit), held_count=len(held), unused_count=len(unused),
            sed_wavelength_count=old["sed_wavelength_count"], spectra=sizes))
    signature = {p: (a.shape, a.dtype.str) for p, a in _leaves(padded[0])}
    if any({p: (a.shape, a.dtype.str) for p, a in _leaves(c)} != signature for c in padded[1:]):
        raise ValueError("Unsupported context leaf shape/dtype differs after explicit padding")
    return padded, dict(version=VERSION, family_code=family, host_layout=host_layout,
        padded_photometry_count=nphot, fit_capacity=fitmax, held_capacity=heldmax,
        unused_capacity=unusedmax, sed_wavelength_capacity=wmax,
        stellar_wavelength_count=nstar, exposure_capacities=exposure_sizes)
