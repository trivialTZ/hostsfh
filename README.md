# hostsfh

**Galaxy histories and Type Ia supernova delay distributions.**

`hostsfh` connects uncertain host-galaxy star-formation histories (SFHs) to
SN Ia delay distributions. It preserves posterior weights, spatial populations,
measurement caveats and failed numerical targets so downstream analyses can use
the information the observations actually support.

**Status: alpha, `0.1.0a0`.** Interfaces may still change. Installing and
running the package does not establish the accuracy of any host model; see
[Known limitations](release/v0.1.0a0.md#known-limitations).

## Start with the data you have

| You have | Start here | Available in this release |
|---|---|---|
| Posterior SFH draws from an existing fit | `SFHPosterior` → `convolve` | CPU, offline |
| Saved cohort result tables | `hostsfh inspect` / `hostsfh compare` | All rows and quality flags retained |
| A prepared native two-zone model context | `hostsfh fit` → `hostsfh export` | Optional JAX/Nautilus research backend |
| Raw images, survey catalogues or spectra | [Input preparation](docs/inputs.md) | Contract and migration plan; survey preparation is not yet packaged |

The package uses a discrete stellar-population model and exact constant-SFR
cell integrals. It does not supply a new SPS engine. Preparing a native model
context from raw survey data is not yet part of the package.

## Install

Requires Python 3.11 or newer. Core dependencies are NumPy and SciPy.

```bash
python -m pip install "git+https://github.com/trivialTZ/hostsfh"
# or, from a checked-out copy:
python -m pip install .
hostsfh --help
python examples/synthetic_sfh.py --out example-output
```

The example is explicitly **synthetic**. It downloads nothing, fits no galaxy,
and writes paired inner/outer/global histories and both event-averaging
conventions. For an editable install and the offline tests:

```bash
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
```

The inference extra is separate. See [GPU and sampling setup](docs/inference.md)
before installing it; GPU drivers and CUDA libraries depend on the machine.

## Five-minute Python example

```python
import numpy as np
from hostsfh import SFHPosterior, PowerLawDTD, convolve

# SYNTHETIC: two joint posterior draws, two disjoint zones, two age cells.
sfh = SFHPosterior(
    formed_mass=np.array([[[1., 4.], [3., 2.]],
                          [[2., 5.], [4., 1.]]]) * 1e8,
    age_lower_gyr=[0.0, 1.0],
    age_upper_gyr=[1.0, 13.8],
    log_weight=np.log([0.4, 0.6]),
    zones=("inner", "outer"),
    host_id="SYNTHETIC_HOST",
).with_global()

kernels = convolve(
    sfh,
    delay_edges_gyr=[0.04, 0.1, 0.5, 1., 3., 10., 13.8],
    dtds=[PowerLawDTD(power=1.0, min_delay_gyr=0.04)],
)
host_mean = kernels.mean(conditioning="host")    # E[Q]
event_mean = kernels.mean(conditioning="event")  # E[R Q] / E[R]
print(host_mean.shape)  # (3 zones, 1 DTD, 6 delay bins)
```

The conditioning choice is required. `host` averages normalized delay
distributions under the host posterior. `event` additionally weights histories
by their relative SN event measure inside the supplied delay grid. These are
different scientific assumptions; see [Methods](docs/methods.md).

## Pipeline structure

```mermaid
flowchart LR
    A[Images / photometry / spectra] --> B[Measured inputs and spatial response]
    B --> C[Native SPS model and numeric context]
    C --> D[Optional JAX likelihood and Nautilus sampling]
    D --> E[Weighted SFH posterior]
    F[Existing external SFH draws] --> E
    E --> G[Exact SFH × DTD integration]
    G --> H[Delay distributions and uncertainty]
    D --> I[Held-out predictions and numerical status]
    B --> J[Measurement conditions]
    H --> K[Downstream SN analysis]
    I --> K
    J --> K
```

Survey preparation and native context construction are not yet included.
The numerical backend and the SFH/event-product stages are. The library does
not schedule jobs, open SSH connections or manage clusters.

## Scientific conventions

- SFH inputs are **formed mass in Msun per native age cell**. Cell boundaries
  are lookback age in **Gyr**. `from_sfr` explicitly accepts **Msun/year**.
- Delay outputs are **probability masses per bin**, not densities per Gyr.
- A global history is the sum of disjoint zone masses before DTD integration.
  Aperture flux weights are a separate observation operator.
- Two seeds and two SFH families remain separate results. They are not four
  independent galaxies or an automatically pooled posterior.
- Numerical convergence, seed consistency, held-out prediction and measurement
  quality are separate assessments. `conditional_use` is not a clean-data label.
- Inner/outer stellar populations are not automatically the SN site. Host
  attenuation is not a measurement of SN line-of-sight extinction.

## Documentation

- [Inputs and units](docs/inputs.md)
- [Methods and averaging conventions](docs/methods.md)
- [Inference, GPU setup and bounded runs](docs/inference.md)
- [Results and quality flags](docs/results.md)
- [Python API](docs/api.md)
- [Architecture and package boundaries](docs/architecture.md)
- [Release notes](release/v0.1.0a0.md)
- [Contributing](CONTRIBUTING.md) and [citation guidance](CITATION.md)

No template grid or survey archive is bundled. Catalogue/spectrum coverage and
redistribution rights belong to their source releases. The package is a
research alpha; the current validation record is described in the release notes.

## License and citation

Released under the BSD 3-Clause License; see [LICENSE](LICENSE). If you use
`hostsfh` in published work, please cite it using [CITATION.cff](CITATION.cff)
and also cite the stellar-population library, sampler and survey data you used
([details](CITATION.md)).
