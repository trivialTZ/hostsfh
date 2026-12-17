# Contributing

Contributions should make a scientific operation easier to use or better
specified. Start with a small reproducible example and state the expected
quantity, units and data scope.

```bash
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
```

Core tests use small, labelled synthetic inputs and run without network or
GPU access. Inference tests use an explicit fake sampler to check accounting
and checkpoint behavior; they are not evidence of posterior convergence.
JAX-specific numerical checks skip when JAX is absent and must be reported
separately from passing tests.

Preserve original IDs, weighted rows, parameter/covariance order, negative
fluxes and quality conditions. A new survey adapter should document actual
passbands, redshift frame, corrections, aperture response and missing data.
Never use SN residuals to tune a held-out host or silently select its SFH family.

For backend changes, compare the same physical points against the reference
implementation. For product changes, test an analytic case and the relevant
covariance/support identity. Keep tests proportional to the actual change.

Report timing as setup/compilation, sampling, export and total wall time.
Do not add overlapping timers. Preserve failed/unfinished cases in summaries.
Record source versions, settings and outcomes; repeated file hashing is not
part of the routine development workflow.

Please do not attach private spectra, credentials, full survey archives or
large posterior banks to issues. Use the minimal public or synthetic example
needed to reproduce the problem.
