# Limits

Read this before you publish a number.

- **A delay time is a statement about a population.** `hostsfh` gives the distribution of delays of the
  supernovae in a galaxy, not the age of the star that exploded.
- **The answer contains the assumed delay-time distribution.** In an old galaxy it hardly matters. In a
  galaxy that still forms stars the fraction of short delays follows the slope and the onset you choose.
- **Photometry says little about old stars.** With ultraviolet bands the star formation of the last few
  hundred million years is well measured. When the older stars formed is not: look at the spread over the
  draws, and try a second form of the history.
- **The form of the history is an assumption.** A `t exp(-t/tau)` history cannot have a late burst.
  Compare `delayed` with `continuity4`, and do not take the smaller error bar as the better answer.
- **A zone is not the site of the supernova.** An inner and an outer population describe light, not the
  place of the explosion.
- **Dust in the host fit is not the dust in front of the supernova.**
- **A small error bar is not a good fit.** One magnitude in the wrong system gives a confident, wrong answer.
  `hostsfh fit` prints how well the best model matches every band; read that line first.
- **An efficient sampler can still miss a solution.** Repeat important fits with another seed and with
  more live points, and compare `log_evidence`; see [Fitting](inference.md#has-it-converged).
- **The fitter uses one set of stellar models** (the BC03 grids that come with BAGPIPES), one dust law
  (Calzetti) and one IMF (Kroupa). Differences between stellar models are larger than most error bars of a fit.
- **`hostsfh prepare` starts from photometry you trust.** It does no source detection, no deblending
  and no zero-point correction. The fitter accepts spectra, but no command makes that input yet.
- **It is young software.** Version 0.2 is a beta; names may still change.
