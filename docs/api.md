# Python API

## Core

```{automodule} hostsfh.sfh
:members:
```

```{automodule} hostsfh.events
:members: PowerLawDTD, EventKernels, convolve, history_kernels
```

```{automodule} hostsfh.likelihood
:members: GaussianMeasurement, gaussian_logpdf
```

```{automodule} hostsfh.posterior
:members:
```

```{automodule} hostsfh.results
:members:
```

```{automodule} hostsfh.io
:members:
```

## Research backend

`hostsfh.backends.jax.science_model` supplies `physical_from_theta`,
`evaluate_theta`, `evaluate_cube`, and `loglike_cube`. Import this module only
after installing JAX and enabling the required FP64 configuration.
`array_bundle.load_tree` reads the numeric prepared context without pickle.

The optional entry points are
`hostsfh.inference.sampling.main(argv=None)` and
`hostsfh.inference.export.main(argv=None)`. Their help is available without
JAX. Low-level context dictionaries and inference internals remain experimental
in this alpha; the documented SFH/event and compact-reader interfaces are the
initial public API.
