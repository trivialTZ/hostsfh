"""Slow NumPy/SciPy version of the galaxy likelihood in :mod:`hostsfh.backends.jax`.

It evaluates one parameter row at a time, follows the definitions literally and shares no
code with the JAX version. The tests compare every stage of the JAX likelihood with it;
:mod:`hostsfh.synthetic` and :mod:`hostsfh.prepare` use it for the check rows
(``native_probes.npz``), and :mod:`hostsfh.inference.quality` for the fluxes of the best model.
"""
import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import solve_triangular
from scipy.ndimage import gaussian_filter1d
from scipy.special import gammaln
from scipy.stats import t as student_t

N_ZONE_PARAMETERS = {"delayed": 5, "continuity4": 6}


def split_theta(theta, context, family):
    """Return the per-zone parameter rows and the (velocity, dispersion) pair or None."""
    n = N_ZONE_PARAMETERS[family]
    zones = np.shape(context["likelihood"]["photometry_weights"])[1]
    if len(theta) not in (zones*n, zones*n+2):
        raise ValueError(f"{family} with {zones} zone(s) needs {zones*n} or {zones*n+2} "
                         f"parameters, got {len(theta)}")
    rows = np.reshape(theta[:zones*n], (zones, n))
    return rows, (theta[zones*n:] if len(theta) > zones*n else None)


def theta_from_cube(cube, prior):
    """Map unit-cube coordinates to parameters with SciPy distributions."""
    theta = np.empty(len(cube))
    for i, u in enumerate(cube):
        low, high = prior["physical_bounds"][i]
        kind = int(prior["kind"][i])
        if kind == 0:
            theta[i] = low+u*(high-low)
        elif kind == 1:
            theta[i] = 10**(np.log10(low)+u*(np.log10(high)-np.log10(low)))
        else:
            loc, scale = prior["student_loc_scale"][i]
            a, b = student_t.cdf([low, high], 2, loc=loc, scale=scale)
            theta[i] = student_t.ppf(a+u*(b-a), 2, loc=loc, scale=scale)
    return np.clip(theta, *np.transpose(prior["physical_bounds"]))


def cube_from_theta(theta, prior):
    """Inverse of :func:`theta_from_cube`."""
    cube = np.empty(len(theta))
    for i, value in enumerate(theta):
        low, high = prior["physical_bounds"][i]
        kind = int(prior["kind"][i])
        if kind == 2:
            loc, scale = prior["student_loc_scale"][i]
            value, low, high = student_t.cdf([value, low, high], 2, loc=loc, scale=scale)
        elif kind == 1:
            value, low, high = np.log10([value, low, high])
        cube[i] = (value-low)/(high-low)
    return cube


def formed_mass(zone, sed, family):
    """Formed mass (Msun) in every age cell; the star-formation rate is taken at the centre."""
    age, width = sed["age_year"], sed["age_width_year"]
    sfr = np.zeros(len(age))
    if family == "delayed":
        start, log_mass, _, tau, _ = zone
        since_start = start*1e9-age[age < start*1e9]
        sfr[age < start*1e9] = since_start*np.exp(-since_start/(tau*1e9))
    else:
        log_mass, steps = zone[0], zone[3:6]
        edges = sed["bin_edges_year"][::-1]
        for i in range(4):       # oldest bin first; steps[0] is the change after that bin
            inside = (age < edges[i]) & (age > edges[i+1])
            sfr[inside] += 10**np.sum(steps[:i])
    return sfr*width*10**log_mass/np.sum(sfr*width)


def zone_light(zone, sed, family):
    """Mass and light of one population.

    Returns ``mass`` (Msun per age cell), ``flux`` (observed erg/s/cm2/A on
    ``sed["wavelength_rest_A"]``, stars + gas + dust), ``photometry`` (microJy) and
    ``stellar`` (observed erg/s/cm2/A without gas on ``likelihood["model_wave"]``, or None
    when the context has no spectral grid).
    """
    mass = formed_mass(zone, sed, family)
    metallicity, av = (zone[2], zone[4]) if family == "delayed" else (zone[1], zone[2])
    first, last = sed["histogram_edge_index"][:-1], sed["histogram_edge_index"][1:]
    ssp_mass = np.array([mass[a:b].sum() for a, b in zip(first, last)])
    nodes = sed["metallicity_nodes"]
    share = np.array([np.interp(metallicity, nodes, unit) for unit in np.eye(len(nodes))])

    def mix(name):
        grid = np.reshape(sed[name], (len(nodes), len(ssp_mass), -1))
        return np.einsum("k,s,ksw->w", share, ssp_mass, grid)

    young, old, gas = (mix(name) for name in
                       ("stellar_young_flat", "stellar_old_flat", "nebular_flat"))
    transmission = 10**(-0.4*av*sed["attenuation_cont"])

    def observed(emitted):
        absorbed = trapezoid(emitted*(1-transmission), sed["wavelength_rest_A"])
        light = emitted*transmission+absorbed*sed["dust_emission_template"]
        return (light*sed["igm_transmission"]*sed["solar_luminosity_erg_s"]
                / sed["luminosity_flux_denominator"])

    # Gas absorbs the ionising light of young stars and returns it as lines and continuum.
    flux = observed(old+np.where(sed["ionizing"], 0, young)+gas)
    stellar = None
    if len(sed.get("spectral_index", ())):
        starlight = observed(old+young)
        stellar = np.array([starlight[i] @ w for i, w in
                            zip(sed["spectral_index"], sed["spectral_weight"])])
    return dict(mass=mass, flux=flux, photometry=sed["photometry_matrix"] @ flux,
                stellar=stellar)


def photometry(theta, context, family):
    """Model flux of every band (band,) in microJy: the light of all zones that it measures."""
    rows, _ = split_theta(np.asarray(theta, float), context, family)
    weights = np.transpose(context["likelihood"]["photometry_weights"])
    return sum(zone_light(row, context["sed"], family)["photometry"]*weight
               for row, weight in zip(rows, weights))


def photometry_covariance(flux, block):
    """Covariance (band, band) of the data around model fluxes, model errors included."""
    return block["covariance"]+np.diag(block["absolute"]**2+(block["fraction"]*flux)**2)


def spectrum_model(stellar, kinematics, likelihood, exposure):
    """Predicted counts per pixel of one spectrum; ``stellar`` is (zone, wavelength)."""
    velocity, dispersion = kinematics
    light = np.dot(exposure["zone_weights"], stellar)*exposure["foreground"]
    c, wave = likelihood["speed_kms"], likelihood["model_wave"]
    if dispersion > 0:
        light = gaussian_filter1d(light, dispersion/c/likelihood["dlog"],
                                  mode="nearest", truncate=4.)
    light = np.interp(wave*np.exp(-velocity/c), wave, light)
    return np.array([light[i] @ w for i, w in
                     zip(exposure["response_index"], exposure["response_weight"])])


def spectrum_loglike(model, exposure):
    """Log-likelihood of one spectrum, integrated over calibration polynomial and noise scale.

    The data are ``y ~ Normal(D beta, s2 C)`` with ``D = model/mean(model) * basis_sd``,
    ``beta ~ Normal(0, s2)``, ``s2 ~ InverseGamma(a, b)`` and a positive overall amplitude
    ``beta[0]``. Integrated over beta and s2, y follows a multivariate Student t; the condition
    beta[0] > 0 multiplies it by twice the posterior probability of a positive amplitude.
    """
    if not np.all(model > 0) or not np.all(np.isfinite(model)):
        return -np.inf
    a, b, p = float(exposure["noise_a"]), float(exposure["noise_b"]), len(model)
    lower = np.linalg.inv(exposure["inverse_chol"])
    y = lower @ exposure["white_y"]
    design = (model/np.mean(model))[:, None]*exposure["basis_sd"]
    chol = np.linalg.cholesky(lower @ lower.T+design @ design.T)
    white = solve_triangular(chol, y, lower=True)
    q = white @ white
    density = (gammaln(a+p/2)-gammaln(a)-p/2*np.log(2*np.pi*b)-np.log(np.diag(chol)).sum()
               - (a+p/2)*np.log1p(q/2/b))
    column = solve_triangular(chol, design[:, 0], lower=True)
    mean, variance = column @ white, (1-column @ column)*(2*b+q)/(2*a+p)
    return density+np.log(2)+student_t.logcdf(mean/np.sqrt(variance), 2*a+p)


def whiten(residual, covariance):
    """Turn residuals into independent ones of unit variance.

    Returns L^-1 residual and ln det L, for covariance = L L^T.
    """
    if not len(residual):                   # old versions of SciPy refuse empty systems
        return np.zeros(0), 0.
    sd = np.sqrt(np.diag(covariance))       # first, because bands can differ by many decades
    chol = np.linalg.cholesky(covariance/np.outer(sd, sd))
    return (solve_triangular(chol, residual/sd, lower=True),
            np.sum(np.log(sd*np.diag(chol))))


def _normal_logpdf(residual, covariance):
    white, log_det = whiten(residual, covariance)
    return -.5*(white @ white+len(white)*np.log(2*np.pi))-log_det


def photometry_loglike(model, block):
    """Gaussian log-likelihood of the fitted bands and the prediction for the held bands.

    Returns ``(loglike, held_mean, held_covariance, held_log_score)``; the held quantities are
    conditional on the fitted bands.
    """
    y = block["observed"]
    cov = photometry_covariance(model, block)
    f, h = block["fit_index"], block["held_index"]
    loglike = _normal_logpdf(y[f]-model[f], cov[np.ix_(f, f)])
    if not len(h):
        return loglike, np.empty(0), np.empty((0, 0)), 0.
    mean, held_cov = model[h], cov[np.ix_(h, h)]
    if len(f):
        gain = cov[np.ix_(h, f)] @ np.linalg.inv(cov[np.ix_(f, f)])
        mean = mean+gain @ (y[f]-model[f])
        held_cov = held_cov-gain @ cov[np.ix_(f, h)]
    held_cov = (held_cov+held_cov.T)/2
    return loglike, mean, held_cov, _normal_logpdf(y[h]-mean, held_cov)


def evaluate(theta, context, family):
    """All stages for one parameter row; ``total`` is -inf outside the prior bounds."""
    sed, likelihood = context["sed"], context["likelihood"]
    if int(sed["family_code"]) != (family == "continuity4"):
        raise ValueError(f"The context was not made for the {family} family")
    rows, kinematics = split_theta(np.asarray(theta, float), context, family)
    low, high = np.transpose(sed["parameter_bounds"])
    if not np.all((rows >= low) & (rows <= high)):
        return dict(total=-np.inf)
    if kinematics is not None and not 0 <= kinematics[1] <= likelihood["sigma_max_kms"]:
        return dict(total=-np.inf)
    light = [zone_light(row, sed, family) for row in rows]
    photometry = sum(zone["photometry"]*weight for zone, weight in
                     zip(light, np.transpose(likelihood["photometry_weights"])))
    loglike, mean, cov, score = photometry_loglike(photometry, likelihood["photometry"])
    stellar = np.array([zone["stellar"] for zone in light]) if likelihood["spectra"] else None
    spectra = [spectrum_model(stellar, kinematics, likelihood, exposure)
               for exposure in likelihood["spectra"]]
    spectra_loglike = np.array([spectrum_loglike(model, exposure) for model, exposure in
                                zip(spectra, likelihood["spectra"])])
    return dict(total=loglike+spectra_loglike.sum(), photometry=photometry,
                photometry_loglike=loglike, spectra=spectra, spectra_loglike=spectra_loglike,
                stellar=stellar, sfh_mass=np.array([zone["mass"] for zone in light]),
                held_mean=mean, held_covariance=cov, held_log_score=score)
