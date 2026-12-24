"""hostsfh against published numbers. Runs offline in under a second.

The cosmic star-formation history is treated as the history of one galaxy: the
stars that formed in one comoving Mpc^3. Its convolution with a published
delay-time distribution (DTD) predicts

* the median delay of the supernovae at a given redshift, which four papers
  quote, and
* the volumetric supernova rate, which surveys have measured.

This checks the integrals and the units. It says nothing about a fit to a
galaxy. No parameter is adjusted.

    python examples/published_checks.py

``delay_checks()`` and ``rate_checks()`` return the numbers, for example for a
figure. A flat universe with H0 = 70 km/s/Mpc and Omega_m = 0.3 is used, and star
formation begins at redshift 20.
"""
import numpy as np

from hostsfh import PowerLawDTD, convolve, preset, universe_age_gyr
from hostsfh.importers import from_binned_sfr

FIRST_STARS_REDSHIFT = 20.

# Star-formation rate density in Msun / yr / Mpc^3 at redshift z.
COSMIC_SFR = {
    # Behroozi, Wechsler & Conroy 2013, ApJ 770, 57, fit "This Work", Chabrier IMF.
    "Behroozi+2013": lambda z: 0.180 / (10**(-0.997 * (z - 1.243)) + 10**(0.241 * (z - 1.243))),
    # Madau & Dickinson 2014, ARA&A 52, 415, eq. 15, Salpeter IMF.
    "Madau & Dickinson 2014": lambda z: 0.015 * (1 + z)**2.7 / (1 + ((1 + z) / 2.9)**5.6),
    # Madau & Fragos 2017, ApJ 840, 39, Kroupa IMF; as in Maoz & Graur 2017, eq. 1.
    "Madau & Fragos 2017": lambda z: 0.01 * (1 + z)**2.6 / (1 + ((1 + z) / 3.2)**6.2),
}

# Median delay in Gyr at redshift z1, or its change from z1 to z2:
# cosmic history, DTD power, DTD onset in Gyr, z1, z2, published value, last digit, source.
PUBLISHED_DELAYS = [
    ("Behroozi+2013", 1.07, 0.04, 0., None, 3.8, 0.1, "Murakami+2026, arXiv:2604.16597"),
    ("Madau & Dickinson 2014", 1.07, 0.04, 0., None, 3.1, 0.1,
     "Murakami+2026, arXiv:2604.16597"),
    # The DTD of the next two is given by Murakami+2026 and Wiseman+2026. Son+2025 use a
    # universe with evolving dark energy; here it is a cosmological constant.
    ("Behroozi+2013", 1.0, 0.3, 0., None, 6.5, 0.1, "fig. 2 of Son+2025, arXiv:2510.13121"),
    ("Behroozi+2013", 1.0, 0.3, 0., 1., 5.3, 0.1, "Son+2025, arXiv:2510.13121"),
]
# Volumetric rates in 1e-4 SN / yr / Mpc^3, from table 1 of Maoz & Graur 2017 (ApJ 848, 25):
# redshift, rate, statistical error up and down, systematic error up and down, source.
VOLUMETRIC_RATES = [
    (0., 0.265, 0.034, 0.033, 0.043, 0.043, "Li+2011"),
    (0.0375, 0.278, 0.112, 0.083, 0.015, 0., "Dilday+2010"),
    (0.1, 0.259, 0.052, 0.044, 0.018, 0.001, "Dilday+2010"),
    (0.11, 0.247, 0.029, 0.026, 0.016, 0.031, "Graur & Maoz 2013"),
    (0.15, 0.307, 0.038, 0.034, 0.035, 0.005, "Dilday+2010"),
    (0.2, 0.348, 0.032, 0.030, 0.082, 0.007, "Dilday+2010"),
    (0.26, 0.32, 0.08, 0.08, 0.07, 0.08, "Perrett+2012"),
    (0.35, 0.41, 0.07, 0.07, 0.07, 0.07, "Perrett+2012"),
    (0.45, 0.41, 0.07, 0.07, 0.05, 0.06, "Perrett+2012"),
    (0.55, 0.55, 0.07, 0.07, 0.05, 0.06, "Perrett+2012"),
    (0.65, 0.55, 0.06, 0.06, 0.05, 0.07, "Perrett+2012"),
    (0.75, 0.67, 0.07, 0.07, 0.06, 0.08, "Perrett+2012"),
    (0.85, 0.66, 0.06, 0.06, 0.07, 0.08, "Perrett+2012"),
    (0.95, 0.89, 0.09, 0.09, 0.12, 0.14, "Perrett+2012"),
    (1.05, 0.85, 0.14, 0.14, 0.12, 0.15, "Perrett+2012"),
    (1.23, 0.84, 0.25, 0.28, 0., 0., "Graur+2011"),
    (1.59, 0.45, 0.34, 0.22, 0.05, 0.09, "Graur+2014"),
    (1.61, 0.42, 0.39, 0.23, 0.19, 0.14, "Dahlen+2008"),
    (1.69, 1.02, 0.54, 0.37, 0., 0., "Graur+2011"),
    (1.75, 0.71, 0.45, 0.29, 0.50, 0.30, "Rodney+2014"),
    (2.25, 0.55, 0.97, 0.41, 0.53, 0.29, "Rodney+2014"),
]


def redshift_of_age(age_gyr, hubble=70., omega_m=0.3):
    """Redshift at which the flat universe had this age; inverse of ``universe_age_gyr``."""
    phase = 1.5 * np.sqrt(1. - omega_m) * np.asarray(age_gyr) * hubble / 977.7922216807891
    return (np.sqrt((1. - omega_m) / omega_m) / np.sinh(phase))**(2. / 3.) - 1.


def cosmic_history(name, redshift, cells=600):
    """Stars formed in one comoving Mpc^3 before ``redshift``, as an SFHPosterior of one draw."""
    now = universe_age_gyr(redshift)
    oldest = now - universe_age_gyr(FIRST_STARS_REDSHIFT)
    edges = np.append(0., np.geomspace(1e-3, oldest, cells))
    middle = .5 * (edges[1:] + edges[:-1])
    return from_binned_sfr(COSMIC_SFR[name](redshift_of_age(now - middle)), edges,
                           age_unit="Gyr", imf="Kroupa" if "Fragos" in name else "",
                           max_age_gyr=now)


def median_delay(name, redshift, power, onset):
    """Median delay in Gyr of the supernovae that explode at ``redshift``."""
    kernels = convolve(cosmic_history(name, redshift), delay_edges_gyr=[onset, 14.],
                       dtds=[PowerLawDTD(power, onset)])
    return kernels.summary(conditioning="host")[0]["median_delay_gyr"]


def volumetric_rate(redshift, dtd, name="Madau & Fragos 2017"):
    """Supernova rate in SN / yr / comoving Mpc^3, in the rest frame."""
    kernels = convolve(cosmic_history(name, redshift), delay_edges_gyr=[dtd.min_delay_gyr, 14.],
                       dtds=[dtd])
    return kernels.rate_per_year(conditioning="host")[0, 0]


def delay_checks():
    """One dictionary per published median delay, with the value computed here."""
    rows = []
    for name, power, onset, z1, z2, published, digit, source in PUBLISHED_DELAYS:
        value = median_delay(name, z1, power, onset)
        if z2 is not None:
            value -= median_delay(name, z2, power, onset)
        rows.append(dict(cosmic_sfr=name, power=power, onset_gyr=onset, z1=z1, z2=z2,
                         published=published, last_digit=digit, computed=value, source=source))
    return rows


def rate_checks():
    """Arrays for the volumetric rates in SN / yr / Mpc^3, and the chi^2 of the prediction.

    Statistical and systematic errors are added in quadrature, and the error on
    the side of the prediction is used.
    """
    z, rate, *errors = (1e-4 * np.array(column) for column in list(zip(*VOLUMETRIC_RATES))[:6])
    z = z * 1e4
    up, down = np.hypot(errors[0], errors[2]), np.hypot(errors[1], errors[3])
    computed = np.array([volumetric_rate(x, preset("maoz-graur-2017")) for x in z])
    pull = (computed - rate) / np.where(computed > rate, up, down)
    return dict(redshift=z, measured=rate, error_up=up, error_down=down, computed=computed,
                pull=pull, chi2=float(np.sum(pull**2)),
                source=[row[-1] for row in VOLUMETRIC_RATES])


def main():
    print("Median delay between star formation and supernova, in Gyr\n")
    print(f"{'cosmic SFR':24s}{'DTD':22s}{'at redshift':14s}{'hostsfh':>8s}{'published':>11s}  "
          "source")
    for row in delay_checks():
        dtd = f"t^-{row['power']:g} from {row['onset_gyr']:g} Gyr"
        where = f"{row['z1']:g}" if row["z2"] is None else f"{row['z1']:g} minus {row['z2']:g}"
        print(f"{row['cosmic_sfr']:24s}{dtd:22s}{where:14s}{row['computed']:8.2f}"
              f"{row['published']:11.1f}  {row['source']}")
    rates = rate_checks()
    print("\nVolumetric rate in 1e-4 SN / yr / Mpc^3: Madau & Fragos 2017 with the DTD of Maoz & "
          "Graur 2017\n")
    print(f"{'redshift':>8s}{'hostsfh':>9s}{'measured':>10s}  {'error':15s}{'pull':>6s}  source")
    for k, z in enumerate(rates["redshift"]):
        error = f"+{1e4 * rates['error_up'][k]:.3f} -{1e4 * rates['error_down'][k]:.3f}"
        print(f"{z:8.4g}{1e4 * rates['computed'][k]:9.3f}{1e4 * rates['measured'][k]:10.3f}  "
              f"{error:15s}{rates['pull'][k]:+6.2f}  {rates['source'][k]}")
    print(f"\nchi^2 = {rates['chi2']:.1f} for {len(rates['redshift'])} rates and no free "
          "parameter. The DTD was fitted to these rates\nby its authors, so this tests the "
          "calculation and not the DTD.")


if __name__ == "__main__":
    main()
