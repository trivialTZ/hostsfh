"""FP64 batched native spatial science likelihood with runtime array inputs.

This evaluates GaussianMeasurement and MarginalSpectrumLikelihood, including
the positive-amplitude Student-t correction. It does not use the old JF1
spectral likelihood, infer physical spectra, or apply a second AIR/VAC factor.
"""
from __future__ import annotations

import math
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import betainc

VERSION = "SCIENCE_SPATIAL_BATCH_LIKELIHOOD_20261013_V2"

_CDF_ROUNDING_LOG_BOUND = -60.*math.log(2.)


def _positive_tail_log_upper_bound(value, df):
    """Conservative Student-t upper-tail bound for finite t>0 and nu>1.

    H(x)=(1+x²/nu)^(-(nu-1)/2) implies
    tail(t) <= C_nu*nu/((nu-1)*t)*H(t).
    C_nu <= 1/sqrt(2*pi): Gamma(z+1/2)/Gamma(z)=E[sqrt(Gamma(z))]
    <=sqrt(z) by Jensen. Using this larger normalizing constant avoids a
    gamma-ratio numerical estimate in the certificate. Invalid domains get
    +inf, so they cannot activate the rounding branch.
    """
    value, df = jnp.broadcast_arrays(jnp.asarray(value, jnp.float64), jnp.asarray(df, jnp.float64))
    valid = jnp.isfinite(value)&jnp.isfinite(df)&(value > 0.)&(df > 1.)
    t, nu = jnp.where(valid, value, 1.), jnp.where(valid, df, 2.)
    # logaddexp avoids overflow in t² and loss of 1+t²/nu near unity.
    log_one_plus = jnp.logaddexp(0., 2.*jnp.log(t)-jnp.log(nu))
    bound = (-.5*math.log(2.*math.pi)+jnp.log1p(1./(nu-1.))-jnp.log(t)
             -.5*(nu-1.)*log_one_plus)
    return jnp.where(valid, bound, jnp.inf)


def _student_cdf(value, df):
    """Native Student-t CDF, skipping only certified FP64 rounding to one.

    A tail smaller than 2^-54 rounds 1-tail to one in round-to-nearest FP64.
    The all-positive batch branch requires a conservative bound <2^-60,
    providing six further bits of numerical slack. No negative/central tail
    is saturated. Other batches retain the exact incomplete-beta identities.
    """
    value, df = jnp.broadcast_arrays(jnp.asarray(value, jnp.float64), jnp.asarray(df, jnp.float64))
    certified = _positive_tail_log_upper_bound(value, df) < _CDF_ROUNDING_LOG_BOUND

    def fallback(operands):
        t, nu = operands
        central_mask = jnp.abs(t) <= 1.

        def tail_only(operands):
            t, nu = operands
            tail = .5*betainc(nu/2., .5, nu/(nu+t*t))
            return jnp.where(t >= 0., 1.-tail, tail)

        def central_only(operands):
            t, nu = operands
            square = jnp.where(jnp.abs(t) <= 1., t*t, 1.)
            return .5+.5*jnp.sign(t)*betainc(.5, nu/2., square/(nu+square))

        def has_central(operands):
            return jax.lax.cond(jnp.all(central_mask), central_only,
                lambda pair: jnp.where(central_mask, central_only(pair), tail_only(pair)), operands)

        # A branch rather than elementwise where avoids evaluating the unused
        # central beta identity for an all-far batch (and vice versa).
        return jax.lax.cond(jnp.any(central_mask), has_central, tail_only, operands)

    return jax.lax.cond(jnp.all(certified), lambda pair: jnp.ones_like(pair[0]),
                        fallback, (value, df))


def _response(stellar, kinematics, root, exposure):
    spectrum = (stellar[:, 0, :]*exposure["zone_weights"][0]
                + stellar[:, 1, :]*exposure["zone_weights"][1])
    spectrum = spectrum*exposure["foreground"][None, :]
    sigma = kinematics[:, 1]/root["speed_kms"]/root["dlog"]
    safe_sigma = jnp.where(sigma > 0., sigma, 1.)
    offsets = root["kernel_offsets"]
    radius = jnp.floor(4.*sigma+.5)
    weight = jnp.exp(-.5*(offsets[None, :]/safe_sigma[:, None])**2)
    weight = jnp.where(jnp.abs(offsets[None, :]) <= radius[:, None], weight, 0.)
    weight = weight/jnp.sum(weight, axis=1)[:, None]
    # scipy gaussian_filter1d(order=0, mode='nearest', truncate=4): the
    # finite symmetric kernel and int(4*sigma+.5) radius are retained.
    padding = (offsets.shape[0]-1)//2
    padded = jnp.pad(spectrum, ((0, 0), (padding, padding)), mode="edge")
    smoothed = jax.vmap(lambda f, w: jnp.convolve(f, w, mode="valid"))(padded, weight)
    wave = root["model_wave"]
    shifted = jax.vmap(lambda f, v: jnp.interp(wave*jnp.exp(-v/root["speed_kms"]), wave, f))(
        smoothed, kinematics[:, 0])
    return jnp.sum(shifted[:, exposure["response_index"]]*exposure["response_weight"][None, :, :], axis=-1)


def _marginal_spectrum(model, exposure):
    mask = exposure["pixel_mask"]
    valid = jnp.all((~mask[None, :]) | (jnp.isfinite(model) & (model > 0.)), axis=1)
    safe = jnp.where(mask[None, :] & valid[:, None], model, 0.)
    norm = jnp.sum(safe, axis=1)/exposure["pixel_count"]
    norm = jnp.where(valid, norm, 1.)
    shape = safe/norm[:, None]
    design = shape[:, :, None]*exposure["basis_sd"][None, :, :]
    U = jnp.einsum("ij,bjk->bik", exposure["inverse_chol"], design,
                   precision=jax.lax.Precision.HIGHEST)
    A = jnp.eye(U.shape[-1])[None, :, :] + jnp.einsum("bnk,bnl->bkl", U, U)
    b = jnp.einsum("bnk,n->bk", U, exposure["white_y"])
    chol = jnp.linalg.cholesky(A)
    z = solve_triangular(chol, b[:, :, None], lower=True)
    mean = solve_triangular(jnp.swapaxes(chol, -1, -2), z, lower=False)[:, :, 0]
    first = jnp.zeros_like(b).at[:, 0].set(1.)
    first_white = solve_triangular(chol, first[:, :, None], lower=True)[:, :, 0]
    variance00 = jnp.sum(first_white*first_white, axis=1)
    q = exposure["yy"]-jnp.sum(b*mean, axis=1)
    valid &= q >= -1e-7*jnp.maximum(1., exposure["yy"])
    q = jnp.maximum(q, 0.)
    ap = exposure["noise_a"]+exposure["pixel_count"]/2.
    bp = exposure["noise_b"]+q/2.
    positive = _student_cdf(mean[:, 0]/jnp.sqrt(bp/ap*variance00), 2.*ap)
    value = (exposure["log_constant"]-ap*jnp.log(bp)
             -jnp.sum(jnp.log(jnp.diagonal(chol, axis1=1, axis2=2)), axis=1)
             +jnp.log(2.*positive))
    return jnp.where(valid & (positive > 0.) & jnp.isfinite(value), value, -jnp.inf)


def _photometry(model, a):
    batch = model.shape[0]
    variance = a["absolute"]**2+(a["fraction"][None, :]*model)**2
    covariance = a["covariance"][None, :, :]+jnp.eye(model.shape[1])[None, :, :]*variance[:, None, :]
    fi, hi = a["fit_index"], a["held_index"]
    fm, hm = a["fit_mask"], a["held_mask"]
    fit_cov = covariance[:, fi[:, None], fi[None, :]]
    fit_cov = jnp.where((fm[:, None]&fm[None, :])[None, :, :], fit_cov,
                        jnp.eye(len(fi))[None, :, :])
    residual = jnp.where(fm[None, :], a["observed"][fi][None, :]-model[:, fi], 0.)
    if len(fi):
        chol = jnp.linalg.cholesky(fit_cov)
        white = solve_triangular(chol, residual[:, :, None], lower=True)[:, :, 0]
        value = -.5*(jnp.sum(white*white, axis=1)+a["fit_count"]*jnp.log(2.*jnp.pi))
        value -= jnp.sum(jnp.log(jnp.diagonal(chol, axis1=1, axis2=2)), axis=1)
    else:
        value, chol = jnp.zeros(batch), fit_cov
    cross = covariance[:, hi[:, None], fi[None, :]]
    cross = jnp.where((hm[:, None]&fm[None, :])[None, :, :], cross, 0.)
    if len(fi):
        lower_cross = solve_triangular(chol, jnp.swapaxes(cross, -1, -2), lower=True)
        solved = solve_triangular(jnp.swapaxes(chol, -1, -2), lower_cross, lower=False)
    else:
        solved = jnp.swapaxes(cross, -1, -2)
    held_mean = jnp.where(hm[None, :], model[:, hi]+jnp.einsum("bfh,bf->bh", solved, residual), 0.)
    held_cov = covariance[:, hi[:, None], hi[None, :]]-jnp.matmul(cross, solved)
    held_cov = jnp.where((hm[:, None]&hm[None, :])[None, :, :], held_cov,
                         jnp.eye(len(hi))[None, :, :])
    if len(hi):
        held_chol = jnp.linalg.cholesky(held_cov)
        held_residual = jnp.where(hm[None, :], a["observed"][hi][None, :]-held_mean, 0.)
        white = solve_triangular(held_chol, held_residual[:, :, None], lower=True)[:, :, 0]
        held_score = -.5*(jnp.sum(white*white, axis=1)+a["held_count"]*jnp.log(2.*jnp.pi))
        held_score -= jnp.sum(jnp.log(jnp.diagonal(held_chol, axis1=1, axis2=2)), axis=1)
    else:
        held_score = jnp.zeros(batch)
    valid = jnp.all(jnp.isfinite(model), axis=1)&jnp.isfinite(value)
    return (jnp.where(valid, value, -jnp.inf),
            jnp.where(valid[:, None], held_mean, jnp.nan),
            jnp.where(valid[:, None, None], held_cov, jnp.nan),
            jnp.where(valid, held_score, -jnp.inf))


def evaluate_likelihood(photometry, stellar_spectra, kinematics, arrays):
    """Evaluate native targets with all model/configuration values dynamic.

    Inputs: already spatially mixed photometry [B,Nphot], PRE_MW stellar-only
    spectra [B,2,Nwave] on exported model_wave, shared (velocity,sigma) [B,2].
    Rows may have signed photometric predictions and signed compensated W.
    Spectral W rows need not sum to one. Dispersion support is the actual
    exported prior's [0,sigma_max] and fixes the maximum finite kernel shape.
    The photometry and spectral masks/counts permit exact numeric padding;
    inactive fit/held covariance slots have unit diagonal and no residual.
    Returned held outputs retain padded positions for caller mask stripping.
    """
    phot = jnp.asarray(photometry, dtype=jnp.float64)
    stellar = jnp.asarray(stellar_spectra, dtype=jnp.float64)
    kin = jnp.asarray(kinematics, dtype=jnp.float64)
    a = jax.tree.map(jnp.asarray, arrays)
    if (phot.ndim != 2 or stellar.ndim != 3 or stellar.shape[1] != 2
            or kin.shape != (phot.shape[0], 2) or stellar.shape[0] != phot.shape[0]
            or phot.shape[1] != a["photometry"]["observed"].shape[0]
            or stellar.shape[2] != a["model_wave"].shape[0]):
        raise ValueError("Native spatial photometry/spectra/kinematics shapes differ")
    phot_ll, held_mean, held_cov, held_score = _photometry(phot, a["photometry"])
    valid = (jnp.all(jnp.isfinite(stellar), axis=(1, 2))&jnp.all(jnp.isfinite(kin), axis=1)
             &(kin[:, 1] >= 0.)&(kin[:, 1] <= a["sigma_max_kms"]))
    safe_kin = jnp.where(valid[:, None], kin, 0.)
    safe_stellar = jnp.where(valid[:, None, None], stellar, 1.)
    spectra_ll = [_marginal_spectrum(_response(safe_stellar, safe_kin, a, exposure), exposure)
                  for exposure in a["spectra"]]
    spectra_ll = jnp.stack(spectra_ll, axis=1) if spectra_ll else jnp.empty((phot.shape[0], 0))
    spectra_ll = jnp.where(valid[:, None], spectra_ll, -jnp.inf)
    total = phot_ll+jnp.sum(spectra_ll, axis=1)
    total = jnp.where(valid&jnp.isfinite(total), total, -jnp.inf)
    return dict(total=total, photometry_loglike=phot_ll, spectra_loglike=spectra_ll,
                held_mean=held_mean, held_covariance=held_cov, held_log_score=held_score)
