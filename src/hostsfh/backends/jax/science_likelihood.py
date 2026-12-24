"""Log-likelihood of photometry and spectra for a batch of model rows.

Photometry: multivariate Gaussian in linear flux (negative fluxes are fine) with the full
covariance plus a fractional and an absolute model error. Spectra: only the shape is used; a
calibration polynomial and the noise scale are integrated out analytically, see
:func:`_marginal_spectrum`. Importing this module switches JAX to 64-bit floats.
"""
import math

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import betainc
from scipy.fft import next_fast_len

from . import require_x64

_ROUNDS_TO_ONE = -60.*math.log(2.)


def _log_upper_tail_bound(value, df):
    """Upper bound of log P(T > value) of a Student t; +inf unless value > 0 and df > 1.

    From tail(t) <= C df/((df-1) t) (1+t^2/df)^(-(df-1)/2) with C <= 1/sqrt(2 pi).
    """
    value, df = jnp.broadcast_arrays(value, df)
    usable = jnp.isfinite(value) & jnp.isfinite(df) & (value > 0.) & (df > 1.)
    t, nu = jnp.where(usable, value, 1.), jnp.where(usable, df, 2.)
    log_one_plus = jnp.logaddexp(0., 2.*jnp.log(t)-jnp.log(nu))   # no overflow of t**2
    bound = (-.5*math.log(2.*math.pi)+jnp.log1p(1./(nu-1.))-jnp.log(t)
             - .5*(nu-1.)*log_one_plus)
    return jnp.where(usable, bound, jnp.inf)


def _student_cdf(value, df):
    """Student-t cumulative probability, accurate in the lower tail and near zero.

    If every row is so far in the upper tail that the result rounds to one, the slow incomplete
    beta function is skipped. This is the usual case for a spectrum with good signal to noise.
    """
    value, df = jnp.broadcast_arrays(jnp.asarray(value, jnp.float64),
                                     jnp.asarray(df, jnp.float64))

    def exact(operands):
        t, nu = operands
        tail = .5*betainc(nu/2., .5, nu/(nu+t*t))
        central = jnp.abs(t) <= 1.
        square = jnp.where(central, t*t, 1.)
        middle = .5+.5*jnp.sign(t)*betainc(.5, nu/2., square/(nu+square))
        return jnp.where(central, middle, jnp.where(t > 0., 1.-tail, tail))

    rounds_to_one = jnp.all(_log_upper_tail_bound(value, df) < _ROUNDS_TO_ONE)
    return jax.lax.cond(rounds_to_one, lambda pair: jnp.ones_like(pair[0]), exact, (value, df))


def _broaden(spectrum, sigma, offsets):
    """Convolve each row with its own Gaussian, ``sigma`` in pixels.

    Same definition as ``scipy.ndimage.gaussian_filter1d(mode="nearest", truncate=4)``. The
    product is taken with a real FFT: a batch of convolutions with different kernels is very
    slow in XLA on a CPU.
    """
    reach = (offsets.shape[0]-1)//2
    kernel = jnp.exp(-.5*(offsets/jnp.where(sigma > 0., sigma, 1.)[:, None])**2)
    kernel = jnp.where(jnp.abs(offsets) <= jnp.floor(4.*sigma+.5)[:, None], kernel, 0.)
    kernel = kernel/jnp.sum(kernel, axis=1, keepdims=True)
    n = spectrum.shape[1]
    size = next_fast_len(n+2*reach, real=True)
    padded = jnp.pad(spectrum, ((0, 0), (reach, reach)), mode="edge")
    product = jnp.fft.irfft(jnp.fft.rfft(padded, size)*jnp.fft.rfft(kernel, size), size)
    # The first 2*reach pixels contain wrapped-around light; the next n are the result.
    return product[:, 2*reach:2*reach+n]


def _shift(spectrum, velocity, speed, dlog):
    """Redshift each row by exp(velocity/speed), interpolating linearly in wavelength.

    On a grid that is uniform in log wavelength the shift is the same number of pixels
    everywhere, and so is the interpolation weight. Beyond the ends the end values are used.
    """
    n = spectrum.shape[1]
    pixels = -velocity/speed/dlog
    whole = jnp.floor(pixels)
    weight = (jnp.expm1((pixels-whole)*dlog)/jnp.expm1(dlog))[:, None]
    index = jnp.clip(jnp.arange(n+1)+whole.astype(jnp.int32)[:, None], 0, n-1)
    values = jnp.take_along_axis(spectrum, index, axis=1)
    return values[:, :-1]*(1.-weight)+values[:, 1:]*weight


def _response(stellar, kinematics, root, exposure):
    """Predicted spectrum (row, pixel) from stellar spectra (row, zone, wavelength)."""
    light = sum(stellar[:, zone]*exposure["zone_weights"][zone]
                for zone in range(stellar.shape[1]))*exposure["foreground"]
    velocity, dispersion = kinematics.T
    speed, dlog = root["speed_kms"], root["dlog"]
    light = _broaden(light, dispersion/speed/dlog, root["kernel_offsets"])
    # The barrier stops XLA from repeating the shift for every pixel that looks a value up.
    light = jax.lax.optimization_barrier(_shift(light, velocity, speed, dlog))
    return jnp.sum(light[:, exposure["response_index"]]*exposure["response_weight"], axis=-1)


def _marginal_spectrum(model, exposure):
    """Log-likelihood of one spectrum, integrated over calibration and noise scale.

    Data y ~ Normal(D beta, s2 C) with D = model/mean(model) * basis_sd, beta ~ Normal(0, s2),
    s2 ~ InverseGamma(noise_a, noise_b) and beta[0] > 0. ``inverse_chol`` is L^-1 with
    C = L L^T, ``white_y`` = L^-1 y, ``yy`` = white_y . white_y, and ``log_constant`` holds all
    terms that do not depend on the model, except the log 2 of the condition beta[0] > 0.
    """
    mask = exposure["pixel_mask"]
    count = exposure["pixel_count"]
    valid = jnp.all(~mask | (jnp.isfinite(model) & (model > 0.)), axis=1)
    safe = jnp.where(mask & valid[:, None], model, 0.)
    mean_flux = jnp.where(valid, jnp.sum(safe, axis=1)/count, 1.)
    shape = safe/mean_flux[:, None]
    design = shape[:, :, None]*exposure["basis_sd"]
    design = jnp.einsum("ij,bjk->bik", exposure["inverse_chol"], design)
    precision = jnp.eye(design.shape[-1])+jnp.einsum("bnk,bnl->bkl", design, design)
    b = jnp.einsum("bnk,n->bk", design, exposure["white_y"])
    chol = jnp.linalg.cholesky(precision)
    half = solve_triangular(chol, b[:, :, None], lower=True)
    beta = solve_triangular(jnp.swapaxes(chol, -1, -2), half, lower=False)[:, :, 0]
    first = jnp.zeros_like(b).at[:, 0].set(1.)
    first = solve_triangular(chol, first[:, :, None], lower=True)[:, :, 0]
    variance = jnp.sum(first*first, axis=1)
    q = exposure["yy"]-jnp.sum(b*beta, axis=1)
    valid &= q >= -1e-7*jnp.maximum(1., exposure["yy"])
    a_post = exposure["noise_a"]+count/2.
    b_post = exposure["noise_b"]+jnp.maximum(q, 0.)/2.
    positive = _student_cdf(beta[:, 0]/jnp.sqrt(b_post/a_post*variance), 2.*a_post)
    log_diagonal = jnp.sum(jnp.log(jnp.diagonal(chol, axis1=1, axis2=2)), axis=1)
    value = (exposure["log_constant"]-a_post*jnp.log(b_post)-log_diagonal
             + jnp.log(2.*positive))
    return jnp.where(valid & (positive > 0.) & jnp.isfinite(value), value, -jnp.inf)


def _gaussian_block(residual, covariance, count):
    """Gaussian log-density (row,) and the Cholesky factor of each row's covariance."""
    chol = jnp.linalg.cholesky(covariance)
    white = solve_triangular(chol, residual[:, :, None], lower=True)[:, :, 0]
    log_diagonal = jnp.sum(jnp.log(jnp.diagonal(chol, axis1=1, axis2=2)), axis=1)
    return -.5*(jnp.sum(white*white, axis=1)+count*jnp.log(2.*jnp.pi))-log_diagonal, chol


def _photometry(model, a):
    """Log-likelihood of the fitted bands and the conditional prediction of the held bands.

    Entries with a False mask are empty slots; they get unit variance and no residual.
    """
    rows, bands = model.shape
    variance = a["absolute"]**2+(a["fraction"]*model)**2
    covariance = a["covariance"]+jnp.eye(bands)*variance[:, None, :]
    fit, held = a["fit_index"], a["held_index"]
    fit_mask, held_mask = a["fit_mask"], a["held_mask"]

    def block(i, j, i_mask, j_mask, empty=0.):
        return jnp.where(i_mask[:, None] & j_mask, covariance[:, i[:, None], j], empty)

    def residual_to(prediction, index, mask):
        return jnp.where(mask, a["observed"][index]-prediction, 0.)

    residual = residual_to(model[:, fit], fit, fit_mask)
    if len(fit):
        loglike, chol = _gaussian_block(
            residual, block(fit, fit, fit_mask, fit_mask, jnp.eye(len(fit))), a["fit_count"])
    else:
        loglike = jnp.zeros(rows)
    held_mean = model[:, held]
    held_cov = block(held, held, held_mask, held_mask, jnp.eye(len(held)))
    if len(fit) and len(held):
        cross = block(held, fit, held_mask, fit_mask)
        gain = solve_triangular(chol, jnp.swapaxes(cross, -1, -2), lower=True)
        gain = solve_triangular(jnp.swapaxes(chol, -1, -2), gain, lower=False)
        held_mean = held_mean+jnp.einsum("bfh,bf->bh", gain, residual)
        held_cov = held_cov-cross @ gain
    held_mean = jnp.where(held_mask, held_mean, 0.)
    if len(held):
        held_score, _ = _gaussian_block(residual_to(held_mean, held, held_mask), held_cov,
                                        a["held_count"])
    else:
        held_score = jnp.zeros(rows)
    valid = jnp.all(jnp.isfinite(model), axis=1) & jnp.isfinite(loglike)
    return (jnp.where(valid, loglike, -jnp.inf),
            jnp.where(valid[:, None], held_mean, jnp.nan),
            jnp.where(valid[:, None, None], held_cov, jnp.nan),
            jnp.where(valid, held_score, -jnp.inf))


def evaluate_likelihood(photometry, stellar_spectra, kinematics, arrays):
    """Compare model rows with the data.

    Parameters
    ----------
    photometry : array (row, band)
        Model flux in the units of the data (microJy).
    stellar_spectra : array (row, zone, wavelength) or None
        Spectra on ``arrays["model_wave"]``, not yet dimmed by Milky Way dust. Not used, and
        may be None, when there is no spectrum among the data.
    kinematics : array (row, 2) or None
        Velocity (positive = redshift) and velocity dispersion in km/s.
    arrays : dict
        ``context["likelihood"]``.

    Returns
    -------
    dict
        ``total``, ``photometry_loglike`` and ``held_log_score`` (row,), ``spectra_loglike``
        (row, spectrum), ``held_mean`` (row, held band), ``held_covariance`` (row, held, held).
        The held bands do not enter ``total``.
    """
    require_x64()
    photometry = jnp.asarray(photometry, dtype=jnp.float64)
    arrays = jax.tree.map(jnp.asarray, arrays)
    rows, bands = photometry.shape
    if bands != len(arrays["photometry"]["observed"]):
        raise ValueError(f"The model has {bands} bands, the data have "
                         f"{len(arrays['photometry']['observed'])}")
    loglike, held_mean, held_cov, held_score = _photometry(photometry, arrays["photometry"])
    valid = jnp.ones(rows, dtype=bool)
    if kinematics is not None:
        kinematics = jnp.asarray(kinematics, dtype=jnp.float64)
        if kinematics.shape != (rows, 2):
            raise ValueError(f"kinematics must have shape ({rows}, 2), got {kinematics.shape}")
        valid = (jnp.all(jnp.isfinite(kinematics), axis=1) & (kinematics[:, 1] >= 0.)
                 & (kinematics[:, 1] <= arrays["sigma_max_kms"]))
    if arrays["spectra"]:
        if stellar_spectra is None or kinematics is None:
            raise ValueError("The data contain a spectrum: stellar_spectra and kinematics are "
                             "both needed")
        stellar = jnp.asarray(stellar_spectra, dtype=jnp.float64)
        expected = (rows, len(arrays["spectra"][0]["zone_weights"]), len(arrays["model_wave"]))
        if stellar.shape != expected:
            raise ValueError(f"stellar_spectra must have shape {expected}, got {stellar.shape}")
        valid &= jnp.all(jnp.isfinite(stellar), axis=(1, 2))
        stellar = jnp.where(valid[:, None, None], stellar, 1.)
        kinematics = jnp.where(valid[:, None], kinematics, 0.)
        spectra_loglike = jnp.stack(
            [_marginal_spectrum(_response(stellar, kinematics, arrays, exposure), exposure)
             for exposure in arrays["spectra"]], axis=1)
        spectra_loglike = jnp.where(valid[:, None], spectra_loglike, -jnp.inf)
    else:
        spectra_loglike = jnp.empty((rows, 0))
    total = loglike+jnp.sum(spectra_loglike, axis=1)
    return dict(total=jnp.where(valid & jnp.isfinite(total), total, -jnp.inf),
                photometry_loglike=loglike, spectra_loglike=spectra_loglike,
                held_mean=held_mean, held_covariance=held_cov, held_log_score=held_score)
