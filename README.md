<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img alt="hostsfh: galaxy histories, and how long supernovae waited" src="assets/logo-light.svg" width="520">
</picture>

**Give it a galaxy's star-formation history. Get how long its Type Ia supernovae waited to explode, with errors.**

[![CI](https://github.com/trivialTZ/hostsfh/actions/workflows/ci.yml/badge.svg)](https://github.com/trivialTZ/hostsfh/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.2.0-D97706)](CHANGELOG.md)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-2563EB)](pyproject.toml)
[![License: BSD-3](https://img.shields.io/badge/license-BSD--3-0D9488)](LICENSE)

[**Quick start**](#quick-start) · [**Which average?**](#which-average) · [**Gallery**](#gallery) · [**Tested**](#tested) · [**Documentation**](https://trivialtz.github.io/hostsfh/) · [**Limits**](docs/limits.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gallery/two-galaxies-dark.png">
  <img alt="Left: star formation of two SYNTHETIC galaxies, one still forming stars and one that stopped long ago. Middle: the delay-time distribution of supernovae. Right: in the first galaxy half of the supernovae explode within 0.6 billion years of the birth of their star, in the second within 9" src="assets/gallery/two-galaxies-light.png" width="838">
</picture>

<sub>The same supernova law in two SYNTHETIC galaxies. Bands show the spread of the posterior draws. Law: <a href="https://doi.org/10.3847/1538-4357/aa8b6e">Maoz & Graur 2017</a>. Drawn by <a href="examples/two_galaxies.py">two_galaxies.py</a>.</sub>

</div>

A Type Ia supernova explodes some time after its star was born: 40 million years, or 10 billion. Nobody can see that delay in one supernova. The history of its host galaxy and the *delay-time distribution* (DTD: how the supernova rate of a population falls with age) say which delays are likely. `hostsfh` does that integral exactly, carries the uncertainty of the history through, and can also fit the history from photometry.

## Quick start

```bash
python -m pip install "git+https://github.com/trivialTZ/hostsfh"

hostsfh demo --out demo        # two SYNTHETIC galaxies and their delay times
hostsfh events demo/SYNTHETIC_star_forming_sfh.npz --config demo/events.json --out delays
```

The core needs only NumPy and SciPy and takes a fraction of a second. The same in Python:

```python
from hostsfh import convolve, preset
from hostsfh.demo import synthetic_host     # for your own fit: hostsfh.importers

sfh = synthetic_host("star_forming")        # 400 posterior draws of a history
kernels = convolve(sfh, delay_edges_gyr=[0.04, 0.1, 0.5, 1, 3, 13],
                   dtds=[preset("maoz-graur-2017")])
result = kernels.summary(conditioning="event")[0]

result["median_delay_gyr"]                  # 0.56 Gyr
result["median_delay_gyr_draws"]            # 0.47, 0.55, 0.68: the error from the history
result["young_fraction"]                    # 0.48 of its supernovae come within 0.5 Gyr
result["rate_per_year"]                     # 0.0012 supernovae per year in this galaxy
```

## What do you have?

| You have | Use | You get |
|---|---|---|
| A fit by BAGPIPES, Prospector or another code | [`hostsfh.importers`](docs/inputs.md) → `convolve` | Delay times, prompt fraction, supernova rate |
| A table of star formation against age | [`from_binned_sfr`](docs/inputs.md) → `convolve` | The same |
| Photometry of the galaxy | [`hostsfh prepare` → `fit` → `export`](docs/prepare.md), with the extras `[inference,prepare]` | The history and the delay times |
| Your own delay-time distribution | [`TabulatedDTD`](docs/dtds.md) | Any form, also multiplied by a survey's efficiency |

## Which average?

Photometry often allows two histories, one old and one young. How should they be averaged? It depends on why the galaxy is in your sample.

| Your galaxy | `conditioning=` | Why |
|---|---|---|
| is there **because a supernova was seen in it**, and was fitted like any other galaxy | `"event"` | A young history makes more supernovae, so it is the more likely one to have made yours |
| was chosen without regard to supernovae | `"host"` | Every posterior draw counts by its own weight |

There is no default: the two can differ by billions of years. The [methods page](docs/methods.md#two-averages) has the derivation, the test, and the rule for samples.

## Gallery

Each picture is made by a script in [`examples/`](examples/), from published data or from data marked SYNTHETIC.

<table>
<tr>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/which-average-dark.png"><img alt="One SYNTHETIC galaxy with an old and a young solution: the median delay is 0.9 billion years if it was chosen because a supernova exploded in it, and 6 if it was chosen for any other reason" src="assets/gallery/which-average-light.png" width="410"></picture><br><a href="examples/which_average.py"><b>Ask the right question.</b></a> Half of the draws say this galaxy is old, half say it is young. The answer moves from 6 to 0.9 billion years.</td>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/cosmic-rate-dark.png"><img alt="Supernova rate per volume against redshift: the hostsfh curve agrees with 21 measured rates between redshift 0 and 2.25 within 1.4 sigma each" src="assets/gallery/cosmic-rate-light.png" width="410"></picture><br><a href="examples/cosmic_rate.py"><b>Check the arithmetic.</b></a> The star formation of the whole Universe in, its supernova rate out. The law was fitted to these rates by its authors, so this tests the integral and its units, not the law.<br><sub>Rates and law: Maoz & Graur 2017; star formation: Madau & Fragos 2017</sub></td>
</tr>
<tr></tr>
<tr>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/fit-photometry-dark.png"><img alt="Top: the brightness of a SYNTHETIC galaxy in ten bands from 0.2 to 3.4 micron with the fitted spectrum. Bottom: the fitted star-formation history with its 68% band, and the true history, which stays inside the band most of the time" src="assets/gallery/fit-photometry-light.png" width="410"></picture><br><a href="examples/fit_photometry.py"><b>Start from photometry.</b></a> Three commands turn ten brightnesses into a history. Recent star formation is well measured; when the old stars formed is not, and the band says so.</td>
<td width="50%" valign="top"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/gallery/which-law-dark.png"><img alt="Seven published delay-time distributions applied to one SYNTHETIC galaxy give median delays between 0.44 and 0.57 billion years" src="assets/gallery/which-law-light.png" width="410"></picture><br><a href="examples/which_law.py"><b>Try every published law.</b></a> Seven are built in, with slope, onset, source and, for five of them, the amplitude. Bars: the middle 68% of the supernovae.</td>
</tr>
</table>

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/workflow-dark.svg">
  <img alt="Photometry goes through prepare, fit and export; histories from other codes go through the importers; both reach the star-formation history, which is integrated with a delay-time distribution to give delay times, prompt fraction and rate" src="assets/workflow-light.svg" width="838">
</picture>

- **Exact integrals.** Star formation is constant inside each age cell and the DTD is a power law in pieces, so medians, means and fractions are closed formulas. Nothing is read off bin centres.
- **It says when it does not know.** Delays outside your grid, bins that only show the assumed DTD, few effective draws, unfinished fits and models that miss the photometry are all reported.
- **The fitter runs on a laptop.** A galaxy with ten bands takes about a minute, without a GPU. A large fit that took version 0.1 an hour on 8 cores takes three minutes with the same settings and gives the same result; see [Fitting](docs/inference.md#speed).

## Tested

| Question | Test | Result |
|---|---|---|
| Is the integral right? | Median delays published in two papers | 3.81, 3.10, 6.53, 5.29 Gyr for 3.8, 3.1, 6.5, 5.3 |
| Is the model right? | 9,024 models against BAGPIPES itself | fluxes agree to 4 × 10⁻¹⁴ |
| Are the error bars honest? | 400 SYNTHETIC galaxies, photometry to delay times | 95% intervals hold the truth in 94.5 to 96.5% |
| Is it the right average? | 1,000 SYNTHETIC supernova hosts | young supernovae: predicted 68.8%, true 68.8 ± 0.4% (with the other average 65.4%) |
| Does it notice a wrong unit? | One magnitude in the wrong system | warning, with the name of the band |

The synthetic galaxies follow the assumptions of the fit; real ones do not have to.

What was tested, how, and what was not is in the [validation record](docs/validation.md). Read the [limits](docs/limits.md) before you publish a number.

## Documentation

| Page | For |
|---|---|
| [Bring your own history](docs/inputs.md) | BAGPIPES, Prospector, tables; units; the file format |
| [Delay-time distributions](docs/dtds.md) | The published ones, your own, survey efficiency, uncertain slopes |
| [From photometry](docs/prepare.md) · [Fitting](docs/inference.md) | Make the input, fit it, resume, judge convergence |
| [Methods](docs/methods.md) | Every formula, and which average to use |
| [Python API](https://trivialtz.github.io/hostsfh/api.html) | All functions |

Questions and bug reports are welcome in the [issues](https://github.com/trivialTZ/hostsfh/issues). To cite `hostsfh`, use "Cite this repository" on GitHub and cite the DTD and the stellar models you used. License: BSD-3.
