# Inputs and units

## Existing SFH posteriors

`SFHPosterior` accepts arrays with axes `(posterior draw, zone, age cell)`.
Keep the original posterior weights and retain pairing between populations
within each draw. Missing or failed histories are not zero-mass measurements.

| Field | Meaning |
|---|---|
| `formed_mass` | Msun formed in each native age cell, before stellar mass loss |
| `age_lower_gyr`, `age_upper_gyr` | Exact lookback-age cell boundaries in Gyr |
| `log_weight` | One log posterior weight per joint draw |
| `zones` | Explicit spatial population labels in array order |
| `host_id` | Original host identifier |

Use `SFHPosterior.from_sfr` only when the source explicitly supplies a
cell-constant linear SFR in Msun/year. A sampled SFR evaluated at time nodes,
log(SFR), surviving stellar mass, and formed mass per bin are different
quantities. Their source-specific conversions must be established before import.

For small files, `hostsfh.io.save_sfh` / `load_sfh` implement schema v1 NPZ:
`formed_mass_msun`, `age_lower_gyr`, `age_upper_gyr`, `log_weight`, Unicode
`zones`, Unicode `host_id`, and integer `schema_version=1`. No pickle is used.
The API accepts gaps in native age cells and rejects overlaps. It does not
invent histories outside the supplied support.

## Photometry and spectra

The extracted `GaussianMeasurement` takes signed fluxes, the **full covariance**,
an explicit `observable_order`, available indices and optional held indices.
It supports model discrepancy terms with the required log-determinant. Its
units must match those of the supplied physical model; it performs no
magnitude conversion, zero-point correction, K correction, or foreground removal.

An upstream native bundle must record:

- object/host identity and redshift frame;
- actual passband curves and flux units, including Vega versus AB conventions;
- covariance ordering and the active/held observations;
- applied Milky Way corrections and calibration assumptions;
- spectrum wavelength frame, LSF, mask and physical aperture;
- the response of each measurement to each stellar population;
- neighbour/background/foreground limitations and unavailable data.

An aperture response is the captured fraction of each population's light.
Its row need not sum to one. Global photometry, a central fibre spectrum,
and an SN-site aperture are distinct measurements.

## Prepared inference contexts

The optional inference backend reads a numeric `context.npz` plus
`context.schema.json`, `MODEL.json`, `REFERENCE.json`, and
`native_probes.npz`. The context has `sed`, `prior`, and `likelihood` sections.
The model/reference provide sampled parameter order and the likelihood target.
Native probes contain 32 real model evaluations (`cube`, `theta`, `total`),
not replacement observations.

For physical export, retain the native history-grid NPZ and event-axis NPZ.
These carry template survival fractions, age-cell bounds, DTD definitions
and the declared frozen response diagnostic.

There is no raw-catalogue-to-context command in this alpha. Contexts are
currently prepared outside the package from a BAGPIPES stellar-population
model and measured spatial/spectral responses. A packaged adapter is planned.
No survey-specific adapter is included yet.
