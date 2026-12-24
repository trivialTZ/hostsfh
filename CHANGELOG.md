# Changelog

## 0.2.0

A galaxy's photometry is now enough: `hostsfh prepare`, `fit` and `export` go from ten brightnesses to
delay times on a laptop.

**New**

- `hostsfh prepare` makes the input of a fit from photometry, with the templates of BAGPIPES. One
  zone, or an inner and an outer one.
- `hostsfh demo`, and tables of results instead of metadata from `hostsfh events`.
- `EventKernels.summary()`: median, mean and quantiles of the delay, fraction of young supernovae,
  supernovae per year, each with its spread. Computed exactly over all delays, not from bins.
- Seven published delay-time distributions with their source, five with amplitude (`preset`), tabulated and
  other forms (`TabulatedDTD`), and `marginalize_dtd` for an uncertain one.
- `hostsfh.importers` for BAGPIPES, Prospector, binned tables and rates at cosmic times.
- `hostsfh.inference.load_fit_sfh` gives the histories of a fit; `load_kernels` reads saved results.
- `hostsfh.synthetic.write_bundle` writes a SYNTHETIC input with a known truth.
- Checks against published delay times and supernova rates, a calibration with 2,400 synthetic
  galaxies, and a documentation site.

**Fixed**

- Ages in years or Myr were taken as Gyr without a word. They are refused now.
- The fitter used 256 live points by default, too few: error bars came out too narrow and a solution
  could be missed. The default is 1000. The sampler also stopped with a single point in some shells and
  lost the tails of the posterior; the new `--n-shell` asks for 4000. **Repeat important fits made
  with 0.1.**
- A fit stopped by its time limit lost the work since the last checkpoint, for short limits all of it.
- `--resume` accepted a changed input. It is recognised by its content now, and folders may move.
- `export` counted delays by the centre of their bin; with wide bins the young fraction was wrong. It
  also wrote only the average for galaxies chosen without regard to supernovae, and says both now.
- A covariance with only one triangle filled was accepted in most flux units.
- `compare` stopped when the tables held more hosts, families or seeds than were asked for.
- User mistakes give one line and exit code 2 instead of a traceback, Ctrl-C one line and 130.
- A published slope copied with its minus sign (`power=-1.07`) gave a rising law. It is refused.
- `prepare`, `fit` and `export` warn when no model fits the photometry, and name the worst band.

**Faster**

- Likelihood on CPUs 250 to 400 times faster, on a GPU 1.4 to 1.8 times, with the same values.
  The restriction to an old cuDNN on V100 cards is gone.
- Export of 20,000 rows in 14 s instead of 17 minutes on 8 cores.

**Changed**

- `outside_grid_fraction` is NaN, not 0, for a history without supernovae.
- `hostsfh export` takes `--events events.json` instead of an axis file, and `SUMMARY.json` holds the
  results. Its other files have changed. Fits made with 0.1 can still be exported.
- `pad_contexts`, `history_storage` and `posterior_summary` are gone.

## 0.1.0a0

First public version.
