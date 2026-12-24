"""Write the SYNTHETIC galaxy of this folder: filters, photometry and truth.

The files are already here; this script shows where they come from. It needs BAGPIPES. The fluxes
are integrals over a finely sampled BAGPIPES spectrum, done here and not with hostsfh.prepare,
plus random errors. No real galaxy and no real filter is involved.

    python make_synthetic.py --out NEW_FOLDER
"""
import argparse
import json
from pathlib import Path

import bagpipes
import numpy as np
from scipy.integrate import trapezoid

from hostsfh.prepare import fitzpatrick99

FILTERS = dict(nuv=(2300, 500), u=(3600, 400), g=(4800, 900), r=(6200, 900), i=(7600, 900),
               z=(9000, 900), J=(12500, 1300), H=(16500, 2000), K=(21600, 2200),
               W1=(33800, 5000))                                # centre and half width (A)
REDSHIFT, EBV_MW, SEED = .05, .04, 7
TRUTH = {"delayed:age": 7., "delayed:massformed": 10.6, "delayed:metallicity": .8,
         "delayed:tau": 2., "dust:Av": .5}
ERROR, SYSTEMATIC = .02, .02                                    # both relative to the flux


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    (out / "filters").mkdir(parents=True)
    bagpipes.config.R_phot = 4000.                              # fine wavelength steps
    rng = np.random.default_rng(SEED)
    curves = {}
    for name, (centre, half_width) in FILTERS.items():
        wave = np.linspace(centre - 1.4 * half_width, centre + 1.4 * half_width, 29)
        curves[name] = np.column_stack((wave, np.exp(-((wave - centre) / half_width)**6)))
        np.savetxt(out / f"filters/SYNTHETIC_{name}.dat", curves[name], fmt="%.1f %.6f",
                   header="SYNTHETIC filter: wavelength (Angstrom), photon response")
        curves[name] = np.loadtxt(out / f"filters/SYNTHETIC_{name}.dat")

    history = {name.split(":")[1]: value for name, value in TRUTH.items() if "delayed" in name}
    galaxy = bagpipes.model_galaxy(
        dict(redshift=REDSHIFT, t_bc=.01, delayed=history, nebular=dict(logU=-3.),
             dust=dict(type="Calzetti", Av=TRUTH["dust:Av"], eta=1.)),
        filt_list=[str(out / f"filters/SYNTHETIC_{name}.dat") for name in FILTERS])
    bands = []
    for name, curve in curves.items():
        wave = np.linspace(curve[0, 0], curve[-1, 0], 20001)
        response = np.interp(wave, *curve.T)
        spectrum = np.interp(wave, galaxy.wavelengths * (1 + REDSHIFT), galaxy.spectrum_full)
        spectrum *= 10**(-.4 * EBV_MW * fitzpatrick99(wave))
        flux = (trapezoid(spectrum * response * wave, wave)
                / trapezoid(response / wave, wave) / 2.99792458e18 * 1e29)     # microJy
        observed = flux * (1 + np.hypot(ERROR, SYSTEMATIC) * rng.normal())
        bands.append(dict(band=name, filter_file=f"filters/SYNTHETIC_{name}.dat",
                          flux_ujy=round(observed, 2), error=round(ERROR * flux, 2)))
    note = "SYNTHETIC galaxy written by make_synthetic.py; not an observation"
    (out / "SYNTHETIC_photometry.json").write_text(json.dumps(dict(
        note=note, host="SYNTHETIC galaxy", redshift=REDSHIFT, ebv_mw=EBV_MW,
        systematic_fraction=SYSTEMATIC, bands=bands), indent=1) + "\n")
    (out / "SYNTHETIC_truth.json").write_text(json.dumps(dict(
        note=note, family="delayed", parameters=TRUTH,
        mass_weighted_age_gyr=float(galaxy.sfh.mass_weighted_age),
        log10_surviving_mass=float(galaxy.sfh.stellar_mass)), indent=1) + "\n")


if __name__ == "__main__":
    main()
