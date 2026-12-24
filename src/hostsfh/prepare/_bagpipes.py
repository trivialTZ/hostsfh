"""Stellar, gas and dust templates of the installed BAGPIPES (Carnall et al. 2018).

Nothing of BAGPIPES is part of hostsfh. This module asks the user's own copy for its template
grids, resampled the way BAGPIPES does for the given filters, and for model fluxes that BAGPIPES
computes from start to finish; :mod:`hostsfh.prepare` compares the two routes.
"""
from dataclasses import dataclass
import importlib.metadata
from pathlib import Path
import tempfile
from typing import Callable

import numpy as np

SOLAR_METALLICITY = .02          # Z of the unit of metallicity, the convention of the BC03 models
BIRTH_CLOUD_YEAR = 1e7           # stars younger than this ionise the gas around them
LOG_U = -3.                      # ionisation parameter of that gas
CONTINUITY_EDGES_MYR = (0., 30., 300., 3000.)      # the fifth edge is the age of the Universe
TESTED_VERSIONS = ("1.3.6", "1.5.1")


@dataclass
class Templates:
    """What :mod:`hostsfh.prepare` needs to know about the light of a galaxy at one redshift.

    W rest wavelengths, M metallicities, S template ages, A cells of the star-formation history,
    L emission lines. Light is in Lsun (per A for spectra) per Msun formed.
    """

    wave_A: np.ndarray               #: (W,), increasing
    metallicity: np.ndarray          #: (M,), in units of Z = 0.02
    template_edge_year: np.ndarray   #: (S+1,), age range of each template
    stars: np.ndarray                #: (M, S, W), starlight
    gas: np.ndarray                  #: (M, S, W), nebular light, lines included
    dust_curve: np.ndarray           #: (W,), attenuation relative to the V band
    dust_emission: np.ndarray        #: (W,), 1/A, integral 1
    igm: np.ndarray                  #: (W,), transmission of the intergalactic medium
    surviving: np.ndarray            #: (M, S), share of the formed mass in stars still alive
    cell_age_year: np.ndarray        #: (A,), age at which the star-formation rate is evaluated
    cell_edge_year: np.ndarray       #: (A+1,)
    universe_age_year: float
    distance_mpc: float              #: luminosity distance
    flux_denominator_cm2: float      #: 4 pi D^2 (1+z)
    solar_luminosity_erg_s: float
    #: Zone parameters in sampling order -> microJy per band, computed by BAGPIPES alone.
    photometry: Callable
    #: Unit cube (parameter,) and prior arrays -> parameters, with the prior code of BAGPIPES.
    transform: Callable
    # Only for BAGPIPES versions that put each line at its own wavelength in the photometry,
    # although the spectrum holds it in the nearest wavelength cell; else None.
    line_wave_A: np.ndarray | None = None     #: (L,)
    line_light: np.ndarray | None = None      #: (M, S, L), Lsun
    line_dust_curve: np.ndarray | None = None  #: (L,)
    line_igm: np.ndarray | None = None        #: (L,)


class Bagpipes:
    """The installed BAGPIPES package as a source of :class:`Templates`."""

    imf = "Kroupa 2001"

    def __init__(self):
        import bagpipes
        self.package = bagpipes
        self.version = importlib.metadata.version("bagpipes")
        self.sps = (f"BAGPIPES {self.version}: {bagpipes.config.stellar_file}, "
                    f"{bagpipes.config.neb_cont_file}")

    def max_age_gyr(self, redshift):
        """Age of the Universe; flat, H0 = 70 km/s/Mpc, Omega_m = 0.3."""
        utils = self.package.utils
        return float(np.interp(redshift, utils.z_array, utils.age_at_z))

    def components(self, theta, family, redshift):
        """Parameters of one zone in the form that ``bagpipes.model_galaxy`` takes."""
        theta = [float(value) for value in theta]
        if family == "delayed":
            age, mass, metallicity, tau, av = theta
            history = {"delayed": dict(age=age, tau=tau, massformed=mass,
                                       metallicity=metallicity)}
        else:
            mass, metallicity, av, *steps = theta
            edges = [*CONTINUITY_EDGES_MYR, self.max_age_gyr(redshift) * 1e3]
            history = {"continuity": dict(
                massformed=mass, metallicity=metallicity, bin_edges=edges,
                **{f"dsfr{i}": step for i, step in enumerate(steps, 1)})}
        return dict(redshift=redshift, t_bc=BIRTH_CLOUD_YEAR / 1e9, nebular=dict(logU=LOG_U),
                    dust=dict(type="Calzetti", Av=av, eta=1.), **history)

    def load(self, redshift, family, curves, example, resolution):
        """Templates for one galaxy.

        Parameters
        ----------
        redshift : float
        family : {"delayed", "continuity4"}
        curves : sequence of array (N, 2)
            Filter curves: wavelength (A) and photon response.
        example : array
            Any allowed parameter row; BAGPIPES needs one to set up a model.
        resolution : float
            Wavelength / step of the templates at the filters, ``config.R_phot`` of BAGPIPES
            (the grid has two points per step).
        """
        model = self._model(self.components(example, family, redshift), curves, resolution)

        def photometry(theta):
            model.update(self.components(theta, family, redshift))
            if model.sfh.unphysical:
                raise ValueError(f"BAGPIPES calls the parameters {list(theta)} unphysical")
            return np.atleast_1d(model.photometry).astype(float)

        config, utils, sfh = self.package.config, self.package.utils, model.sfh
        # BAGPIPES ends its age cells at the present age of the Universe, which gives the last
        # cell a negative width. No star can be that old at a positive redshift.
        cells = int(np.count_nonzero(sfh.age_widths > 0))
        if np.any(sfh.age_widths[:cells] <= 0) or sfh.ages[cells - 1] < sfh.age_of_universe:
            raise ValueError("Unexpected age cells in this version of BAGPIPES")
        return Templates(
            wave_A=model.wavelengths.copy(), metallicity=np.array(config.metallicities, float),
            template_edge_year=np.array(config.age_bins, float),
            stars=np.moveaxis(model.stellar.grid, 0, -1),
            gas=self._gas(model.nebular.combined_grid), dust_curve=model.dust_atten.A_cont.copy(),
            dust_emission=np.array(model.dust_emission.spectrum(2., 1., .01)),
            igm=np.array(model.igm.trans(redshift)),
            surviving=np.array(sfh.live_frac_grid, float),
            cell_age_year=sfh.ages[:cells].copy(), cell_edge_year=sfh.age_lhs[:cells + 1].copy(),
            universe_age_year=float(sfh.age_of_universe),
            distance_mpc=float(np.interp(redshift, utils.z_array, utils.ldist_at_z)),
            flux_denominator_cm2=float(model.lum_flux * (1 + redshift)),
            solar_luminosity_erg_s=3.826e33, photometry=photometry, transform=self._transform,
            **(self._lines(model, redshift) if hasattr(model, "_line_photometry") else {}))

    def _model(self, components, curves, resolution):
        config = self.package.config
        # Newer versions keep a copy of the resampled grids for every new set of filters inside
        # the installed package. That can fill a disk, and making them takes less than a second.
        changes = dict(R_phot=float(resolution))
        if hasattr(config, "cache_grids"):
            changes["cache_grids"] = False
        saved = {name: getattr(config, name) for name in changes}
        with tempfile.TemporaryDirectory() as folder:
            files = [str(Path(folder) / f"{i}.dat") for i in range(len(curves))]
            for name, curve in zip(files, curves):
                np.savetxt(name, curve, fmt="%.17e")
            try:
                vars(config).update(changes)
                return self.package.model_galaxy(components, filt_list=files, phot_units="mujy")
            finally:
                vars(config).update(saved)

    def _gas(self, grid):
        """Nebular grid (wavelength or line, metallicity, log U, age) at the fixed log U."""
        node = int(np.argmin(np.abs(self.package.config.logU - LOG_U)))
        if abs(self.package.config.logU[node] - LOG_U) > 1e-9:
            raise ValueError(f"The nebular grid of BAGPIPES has no node at log U = {LOG_U}")
        ages = len(self.package.config.age_bins) - 1
        light = np.zeros((grid.shape[1], ages, grid.shape[0]))
        light[:, :grid.shape[3]] = np.moveaxis(grid[:, :, node], 0, -1)
        return light

    def _lines(self, model, redshift):
        from bagpipes.models.igm_model import igm
        wave = np.array(self.package.config.line_wavs, float)
        # As in BAGPIPES, Lyman alpha itself is absorbed like the light just blueward of it.
        absorbed_at = np.where(np.abs(wave - 1215.67) < 1e-3, 1215.67 - 1e-6, wave)
        order = np.argsort(absorbed_at)
        transmission = np.empty(len(wave))
        transmission[order] = igm(absorbed_at[order]).trans(redshift)
        return dict(line_wave_A=wave, line_light=self._gas(model.nebular.line_grid),
                    line_dust_curve=np.array(model.dust_atten.A_line), line_igm=transmission)

    def _transform(self, cube, prior):
        from bagpipes.fitting.prior import prior as bagpipes_prior
        kinds = [("uniform", "log_10", "student_t")[int(kind)] for kind in prior["kind"]]
        options = [dict(df=2., loc=loc, scale=scale) if kind == "student_t" else {}
                   for kind, (loc, scale) in zip(kinds, prior["student_loc_scale"])]
        limits = [tuple(row) for row in prior["physical_bounds"]]
        return bagpipes_prior(limits, kinds, options).transform(np.array(cube, dtype=float))
