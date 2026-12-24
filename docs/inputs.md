# Bring your own history

`hostsfh` needs posterior draws of a star-formation history: for every draw, the mass formed in each
age cell. `hostsfh.importers` makes them from the output of other codes.

## BAGPIPES

```python
from hostsfh.importers import from_bagpipes

fit.fit()                                   # your BAGPIPES fit
sfh = from_bagpipes(fit.posterior)          # reads the draws and the age cells
```

The age of the Universe at the redshift of the galaxy is read too. The IMF is taken as Kroupa (2001),
as in the grids that come with BAGPIPES; pass `imf=` if you installed others.

## Prospector

```python
from hostsfh.importers import from_prospector

# masses: (draw, bin) in Msun, from logsfr_ratios_to_masses for the continuity model
sfh = from_prospector(model.params["agebins"], masses, weights=weights, imf="Kroupa 2001")
```

Bins that differ between draws (a fitted redshift, "flex" or "psb" models) are accepted as
`(draw, bin, 2)`.

## A table

```python
from hostsfh.importers import from_binned_sfr

sfh = from_binned_sfr(sfr, age_edges, age_unit="Myr", imf="Chabrier 2003")
```

`sfr` is in Msun per year with the axes `(cell,)`, `(draw, cell)` or `(draw, zone, cell)`. The unit of the
ages has no default, because a wrong one is the most common mistake: BAGPIPES stores years and
Prospector log10 years. For rates given at cosmic *times*, such as those of Dense Basis, use
`from_sfr_at_times`; its docstring says how to restore the mass of a Dense Basis fit.

## Directly

```python
from hostsfh import SFHPosterior, universe_age_gyr

sfh = SFHPosterior(formed_mass, age_lower_gyr, age_upper_gyr, log_weight,
                   zones=("inner", "outer"), host_id="my galaxy", imf="Kroupa 2001",
                   max_age_gyr=universe_age_gyr(0.05))
```

| Field | Meaning |
|---|---|
| `formed_mass` | Msun formed in each cell, axes `(draw, zone, cell)`. Not the mass that survives today |
| `age_lower_gyr`, `age_upper_gyr` | Edges of the age cells in Gyr, youngest first, counted back from the epoch at which the galaxy is observed. Gaps are allowed, overlaps are not |
| `log_weight` | Log posterior weight of each draw; zeros if all count the same |
| `zones` | Names of zones that do not overlap. Keep the zones of one draw together |
| `imf` | Initial mass function of the masses; compared with that of the DTD |
| `max_age_gyr` | Age of the Universe at the redshift of the galaxy. Mass formed earlier is refused |

Ages above 20 Gyr are always refused: they are years or Myr.

## Files and the command line

```python
from hostsfh.io import save_sfh
save_sfh("my_sfh.npz", sfh)
```

```bash
hostsfh events my_sfh.npz --config events.json --out delays
```

`events.json`:

```json
{
  "delay_edges_gyr": [0.04, 0.1, 0.2, 0.5, 1, 2, 4, 7, 13],
  "dtds": [{"preset": "maoz-graur-2017"},
           {"power": 1.34, "min_delay_gyr": 0.1, "name": "steep"}],
  "conditioning": "event"
}
```

[Which average?](methods.md#two-averages) explains `conditioning`. Add `"add_global": true` to include the
sum of all zones. The folder `delays` holds `KERNELS.npz` (every draw) and `METADATA.json` (the
summary numbers and what was asked); `hostsfh.io.load_kernels` reads both. The history file is a plain
NumPy archive without pickled objects; its keys are listed under `hostsfh.io.load_sfh` in the
[API](api.md).

## Photometry and covariances

To fit a galaxy yourself, start from [photometry](prepare.md). `hostsfh.likelihood.GaussianMeasurement` is the
likelihood of correlated fluxes on its own: signed fluxes, a full covariance, any subset of bands,
and the prediction of the bands left out. `scope="holdout"` removes `held_indices` from the fit;
the default `scope="full"` keeps them in. It changes no units and applies no corrections.
