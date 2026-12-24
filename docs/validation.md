# Validation

What was tested for version 0.2, how, and what was not. Everything marked SYNTHETIC is invented data
with a known answer.

## The integral

- Every closed formula was compared with 90-digit arithmetic for random galaxies and laws: the
  differences are at the rounding level (10⁻¹³ or less). A separate program that uses only numerical
  integration agrees for eleven laws on four age grids.
- [`examples/published_checks.py`](https://github.com/trivialTZ/hostsfh/blob/main/examples/published_checks.py) treats
  the Universe as one galaxy. No number is adjusted.

| Quantity | Published | hostsfh |
|---|---|---|
| Median delay today, star formation of Behroozi+2013, slope −1.07 from 40 Myr | 3.8 Gyr | 3.81 |
| The same with Madau & Dickinson 2014 | 3.1 Gyr | 3.10 |
| Behroozi+2013, slope −1 from 300 Myr | 6.5 Gyr | 6.53 |
| Change of the last from redshift 0 to 1 | 5.3 Gyr | 5.29 |
| 21 measured supernova rates, redshift 0 to 2.25 | | χ² = 8.1 |

The delays are from Murakami et al. (arXiv:2604.16597) and Son et al. (arXiv:2510.13121), the rates from table 1
of Maoz & Graur (2017). The law was fitted to these rates by its authors, so the last row tests the
arithmetic and the units.

## The likelihood

- `hostsfh prepare` and the fitter against BAGPIPES 1.3.6 and 1.5.1, 9,024 parameter rows at redshifts
  0.02 to 1, one and two zones, both families: fluxes agree to 4 × 10⁻¹⁴.
- A separate small program that reads the raw template tables agrees with the fluxes to about 0.5 per
  cent from the near ultraviolet to H, also at redshift 2, at 0.05 solar metallicity and at A_V = 3.
- The JAX model is compared in the test suite with a second one written in NumPy, for one and two
  zones and up to two spectra. Eighteen errors put in on purpose were all caught.
- Version 0.2 against 0.1 with the same settings, for real galaxies with two zones and a spectrum: the same
  posterior rows, with log-likelihoods that agree to 3 × 10⁻⁹.
- The evidence and the posterior of the example galaxy were computed again without the sampler, by
  weighting draws from the prior: ln Z = −66.13 against −66.12.

## Are the error bars honest?

2,400 SYNTHETIC galaxies went through the whole chain with the default settings: noisy fluxes from the
second, NumPy version of the model with the BAGPIPES templates, fit, delay times. One zone, redshifts 0.03 to 0.3, half `delayed` and half
`continuity4`.

**Ordinary galaxies**, 400 drawn from the prior of the fit, ten bands with 3 per cent errors. How often
does the interval hold the truth?

| | 68% interval | 95% interval |
|---|---|---|
| formed mass | 69.8% | 95.5% |
| A_V | 67.7% | 94.5% |
| metallicity | 67.5% | 96.5% |
| mean age | 68.8% | 94.8% |
| median delay | 68.5% | 95.0% |
| share of supernovae below 0.5 Gyr | 68.0% | 94.5% |

The sampling error of these numbers is 2.3 and 1.1 per cent.

**Supernova hosts**, 1,000 drawn in proportion to their supernova rate, six bands with 5 per cent
errors. For each, one supernova with its true delay was drawn too. This tests
[which average is right](methods.md#two-averages):

| | Predicted share below 0.5 Gyr | True share |
|---|---|---|
| `"event"` | 68.8% | 68.8 ± 0.4% |
| `"host"` | 65.4% | 68.8 ± 0.4% |

With the event average the 95% intervals of the six quantities above hold the truth in 93.0 to 95.6 per cent
of these hosts, with a sampling error of 0.7; the lowest is the share below 0.5 Gyr.

In a second set of 1,000 hosts, without the most massive ones, where the photometry leaves more freedom, the
event average is 0.7 ± 0.4 points low and the host average 4.5 points. The 95% intervals hold the truth in
93.7 to 94.9 per cent.

```{image} ../assets/gallery/calibration-light.png
:alt: True minus predicted share of young supernovae in four groups of SYNTHETIC hosts. With the event average it is between 0.6 and 0.8 points, with the host average between 3 and 6 points
:class: only-light
:width: 660px
```

```{image} ../assets/gallery/calibration-dark.png
:alt: True minus predicted share of young supernovae in four groups of SYNTHETIC hosts. With the event average it is between 0.6 and 0.8 points, with the host average between 3 and 6 points
:class: only-dark
:width: 660px
```

This test found a fault. With the standard setting of the sampler, one point per shell, the 95 per cent
intervals of `continuity4` fits held the truth in only 89 to 92 per cent of the cases, and twice as many live
points did not remove the bias behind it. `--n-shell 4000` is the default since then. A small remainder is left for
`continuity4`: errors about 3 per cent too small, and 0.4 points in the share of young supernovae.

[`validation/calibration.py`](https://github.com/trivialTZ/hostsfh/blob/main/validation/calibration.py) repeats the test;
the results are beside it.

## Does the sampler find the solution?

Fits of real galaxies with two zones and a spectrum, among them some on which 256 live points had failed,
were repeated with a second seed and with twice the live points and networks. No solution was missed. The
posterior means of two seeds differ by 0.02 of the error in the median and by 0.13 at most.

## Does it notice bad input?

| SYNTHETIC galaxy with | χ² for 10 bands | |
|---|---|---|
| correct input | 3 | no warning |
| a WISE magnitude in the Vega system taken as AB | 1058 | warning, names the band |
| magnitudes entered as fluxes | 841 | warning |
| a K filter in nm instead of Å | 2234 | warning |

Of 84 correct galaxies none gave this warning. An error of 0.10 mag in one optical band is not noticed.

## What was not tested

- **Wrong models.** Every synthetic galaxy had the templates, the dust law and the form of history that the
  fit assumed, and the true delay-time distribution. Real galaxies do not. The calibration says that
  the calculation is honest, not that the assumptions hold.
- The calibration covers one zone and photometry. Two zones and spectra were compared between settings
  and versions, not calibrated.
- A whole fit with version 0.2 on a GPU. The likelihood did run on NVIDIA V100 and RTX 6000 cards and the
  export on an A100, and they agree with the CPU.
- Prospector and Dense Basis fits of real galaxies. Their importers were tested with the functions of
  those codes on invented parameters; the one for BAGPIPES with real BAGPIPES fits to synthetic
  photometry.
- Windows.
