# Contributing

Bug reports with a small example are the most useful contribution. Use synthetic or public data, and
write the units.

```bash
git clone https://github.com/trivialTZ/hostsfh
cd hostsfh
python -m pip install -e '.[inference,plots,dev]'
python -m unittest discover -s tests                      # about half a minute
HOSTSFH_SLOW_TESTS=1 python -m unittest tests.test_sampling     # real sampler, about four minutes
ruff check .
```

Tests run offline. Those that need JAX or BAGPIPES are skipped when it is not installed.

## Where things are

| Module | Content |
|---|---|
| `sfh`, `events`, `dtds` | Histories, the integral, delay-time distributions |
| `importers`, `io` | Other codes, files |
| `posterior`, `likelihood` | Weighted statistics, correlated photometry |
| `prepare` | Input of a fit from photometry, with BAGPIPES |
| `backends/jax` | The model and its likelihood in JAX |
| `inference` | Sampler and export |
| `_numpy_model` | The same model written a second time in NumPy, to test the JAX version |
| `synthetic`, `demo` | SYNTHETIC inputs for tests and tutorials |
| `results`, `comparison` | Summary tables of many hosts |

## Rules

- A bug fix comes with a test that fails without it.
- A change of the JAX model is checked against `_numpy_model`, a change of `prepare` against BAGPIPES.
- Units are part of every name or docstring. Negative fluxes are kept. Nothing is dropped silently.
- A number in the documentation can be repeated with a script in the repository, or its source is
  cited.
- The pictures are made by `examples/*.py` and `assets/make_*.py`; do not edit them by hand.
