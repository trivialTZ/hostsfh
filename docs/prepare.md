# From photometry to a fit

`hostsfh prepare` turns the photometry of one galaxy into the input folder of `hostsfh fit`. It
takes the stellar, gas and dust templates from [BAGPIPES](https://bagpipes.readthedocs.io)
(Carnall et al. 2018), a separate program that you install yourself. You need Python 3.12 or newer. A
complete example with a **synthetic** galaxy, whose true history is known:

```bash
git clone https://github.com/trivialTZ/hostsfh
cd hostsfh
python -m pip install '.[inference,prepare]'      # JAX, Nautilus and BAGPIPES (a 250 MB download)

cd examples/prepare_photometry
hostsfh prepare SYNTHETIC_photometry.json --out bundle
hostsfh fit --bundle bundle --seed 1 --out fit
hostsfh export --fit fit --events events.json --out products
```

`prepare` prints a table of the bands and tries a quick fit. If no model comes near the data it warns and
names the worst band: usually a wrong unit, magnitude system, filter file or redshift.

The first use of BAGPIPES on a computer takes about a minute, because it computes a table; after
that `prepare` needs a few seconds. This fit takes about a minute on a laptop, one with two zones
a few minutes. `SYNTHETIC_truth.json` holds the true parameters.

## The input file

```json
{
  "host": "my galaxy",
  "redshift": 0.05,
  "ebv_mw": 0.03,
  "systematic_fraction": 0.03,
  "bands": [
    {"band": "FUV", "filter_file": "filters/fuv.dat", "flux_ujy": 0.0, "error": 4.1},
    {"band": "g", "filter_file": "filters/g.dat", "flux_ujy": 812.0, "error": 9.0},
    {"band": "r", "filter_file": "filters/r.dat", "mag_ab": 16.52, "error": 0.02}
  ]
}
```

| Key | Meaning |
|---|---|
| `host` | Name of the galaxy, free text |
| `redshift` | Observed (heliocentric) redshift. It also sets the distance, see below |
| `ebv_mw` | Milky Way E(B−V) in mag. The dust is applied to the model, so give fluxes that are **not** corrected for it. If yours are corrected, write 0 |
| `systematic_fraction` | Optional, default 0: extra relative error of every band for imperfect templates and zero points. 0.02 to 0.05 is usual. It is multiplied by the *model* flux and added in quadrature. A band can have its own value |
| `bands` | One entry per measurement, in any order |
| `error_correlation` | Optional list of `["band", "band", coefficient]` for measurements whose errors are correlated |
| `note` | Optional, ignored; also allowed inside a band |

Each entry of `bands`:

| Key | Meaning |
|---|---|
| `band` | A name, used once |
| `filter_file` | Text file with two columns: wavelength in Å and photon response in any unit. Relative paths start at the folder of the photometry file |
| `flux_ujy` or `mag_ab` | Total flux in µJy, or AB magnitude |
| `error` | One standard deviation, in µJy or in magnitudes |
| `zone` | Optional, for two zones: `inner`, `outer` or `global` |
| `zone_weights` | Optional, instead of `zone`: shares of the inner and of the outer light in this measurement |

Points that often go wrong:

- **Upper limits** are fluxes: give `flux_ujy` 0 (or the measured value, even if it is negative)
  and the 1σ error. Do not leave faint bands out; a missing ultraviolet detection says that there
  are few young stars. For signal to noise below about 5 give fluxes, not magnitudes.
- **Units.** 1 nanomaggy (Legacy Surveys, SDSS) = 3.631 µJy. 2MASS and WISE catalogues give Vega
  magnitudes; convert them to AB first.
- **Filter response.** The file must hold the response per *photon*. The
  [SVO filter service](http://svo2.cab.inta-csic.es/theory/fps/) says under "Detector Type" which
  kind a curve is; divide the response of an "energy counter" by the wavelength.
- **Total light.** All bands of a zone must measure the same stars: use matched apertures or total
  model fluxes.
- **E(B−V).** The extinction law is Fitzpatrick (1999) with R_V = 3.1. For the map of Schlegel et
  al. (1998) multiply by 0.86 (Schlafly & Finkbeiner 2011).

## Two zones

With apertures around the centre, or around the site of the supernova, the fit can separate two
populations with their own histories, metallicities and dust. Mark the measurements in the small
aperture with `"zone": "inner"` and those of the whole galaxy with `"zone": "global"` (or measure
the rest of the galaxy and call it `outer`). Give the bands different names, such as `g_inner` and
`g_global`. The outer zone is everything outside the small aperture.

If seeing moves light across the edge of the aperture, replace `zone` by `zone_weights`: with
`[0.9, 0.05]` a measurement holds 90 % of the inner and 5 % of the outer light.

Two apertures on the same image share noise. If the noise is that of the pixels, the correlation
coefficient of a small aperture inside a large one is the ratio of their errors, σ_inner/σ_global;
write it into `error_correlation`.

## The model

- **Stars**: Bruzual & Charlot (2003) templates, 2016 version, Kroupa (2001) IMF, one metallicity
  per zone.
- **Gas**: Cloudy templates of lines and continuum around stars younger than 10 Myr, ionisation
  parameter log U = −3, metallicity of the stars.
- **Dust**: Calzetti et al. (2000), the same A_V for all stars and the gas of a zone. The absorbed
  energy returns in the infrared with a Draine & Li (2007) spectrum of fixed shape.
- **Intergalactic medium**: Inoue et al. (2014).
- **Distance and age of the Universe**: flat ΛCDM, H₀ = 70 km/s/Mpc, Ω_m = 0.3, from the redshift.
  For galaxies nearer than about 50 Mpc, where peculiar velocities matter, add
  2 log₁₀(D/D_model) to log₁₀ of the mass, with D_model from `MODEL.json`. Ages, dust and the
  *shape* of the history do not depend on the distance.

| Parameter | Prior |
|---|---|
| log₁₀ of the formed mass in M☉ | uniform, 6 to 13 |
| metallicity in solar units (solar is Z = 0.02, as in the templates) | uniform in log, 0.05 to 2.5 |
| A_V in mag | uniform, 0 to 3 |
| `delayed`: SFR ∝ t exp(−t/τ) | start 0.1 Gyr ago to the age of the Universe, uniform; τ 0.1 to 15 Gyr, uniform in log |
| `continuity4`: constant SFR in four age bins, 0–30 Myr, 30–300 Myr, 0.3–3 Gyr, 3 Gyr to the age of the Universe | log₁₀ ratios of the SFRs in adjacent bins: Student t with 2 degrees of freedom and scale 0.3, cut at ±3 (Leja et al. 2019) |

*Formed* mass includes stars that have died since. It is the mass a delay-time distribution needs;
the mass in stars that are still alive is 0.2 to 0.4 dex smaller for populations older than 1 Gyr. Many
catalogues also count white dwarfs, neutron stars and black holes; their masses are about 0.2 dex
below the formed mass.

Broad-band photometry constrains the last few hundred million years well and the order of the old
stars badly. Fit both families (`--family delayed` and `--family continuity4`) and compare them:
differences come from the assumed form of the history and not from the data.

`--held-band NAME` leaves a band out of the fit. The export then compares its measured flux with
the prediction, which is a real test of the model.

## Accuracy

`hostsfh fit` computes the same model as BAGPIPES in its own way, with arrays. For 32 parameter rows
`prepare` lets BAGPIPES compute the fluxes itself, from start to finish, and refuses to write the
folder if the two differ by more than 10⁻⁸ of the flux. The rows are stored, and `hostsfh fit`
repeats the comparison with its own code before it starts. In a test with 9,024 rows (redshifts
0.02 to 1, both families, one and two zones, BAGPIPES 1.3.6 and 1.5.1) the largest difference was
4 × 10⁻¹⁴ of the flux.

The whole chain was tested with 2,400 synthetic galaxies; see
[Validation](validation.md#are-the-error-bars-honest).

BAGPIPES samples its templates at a resolution of 100 inside the filters, too coarse for the lines
and breaks in the spectrum of a young galaxy. `prepare` uses 300 by default. Largest and rms error
of the flux in 14 bands from 0.15 to 22 µm, for 240 random galaxies at redshifts 0.02 to 1, against
a resolution of 4000:

| `--resolution` | rms, ultraviolet to z | rms, infrared | largest | size of the folder |
|---|---|---|---|---|
| 100 | 0.9 % | 0.1 % | 6 % | 10 MB |
| 300 | 0.3 % | 0.03 % | 2 % | 26 MB |
| 1000 | 0.03 % | 0.01 % | 0.3 % | 80 MB |

The likelihood takes 11, 18 and 42 µs per galaxy model on a laptop, little compared with the rest
of the sampler. The accuracy of the templates themselves is a different matter; that is what
`systematic_fraction` is for.

## Python

```python
from hostsfh.prepare import prepare_bundle

prepare_bundle("PHOTOMETRY.json", "bundle", family="continuity4", held_bands=["W1"])
```

The folder holds `context.npz` with `context.schema.json` (templates, filters, prior and data as
plain arrays), `MODEL.json` and `REFERENCE.json` (what they mean), `native_probes.npz` (the 32
rows), `history_grid.npz` (age cells) and a copy of your input file. The template arrays come from
BAGPIPES; keep its terms in mind before you publish the folder. BAGPIPES is distributed under the GPL version 3;
`hostsfh` (BSD) contains none of its code and none of its templates.

If you use this command, cite Carnall et al. (2018, MNRAS 480, 4379) for BAGPIPES and Bruzual &
Charlot (2003, MNRAS 344, 1000) for the stellar models.
