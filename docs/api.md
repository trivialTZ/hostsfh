# Python API

## Histories and delay times

```{eval-rst}
.. automodule:: hostsfh.sfh
   :members:

.. automodule:: hostsfh.events
   :members: convolve, EventKernels, marginalize_dtd, MarginalKernel, cell_delay_integrals

.. automodule:: hostsfh.dtds
   :members:

.. automodule:: hostsfh.importers
   :members:

.. automodule:: hostsfh.io
   :members:
```

## Posterior and likelihood tools

```{eval-rst}
.. automodule:: hostsfh.posterior
   :members:

.. automodule:: hostsfh.likelihood
   :members:
```

## Synthetic data

```{eval-rst}
.. automodule:: hostsfh.demo
   :members:

.. automodule:: hostsfh.synthetic
   :members:
```

## Fitting

Importing the JAX modules switches JAX to 64-bit floats for the whole Python process.

```{eval-rst}
.. automodule:: hostsfh.inference
   :members:

.. automodule:: hostsfh.backends.jax.science_model
   :members:

.. automodule:: hostsfh.backends.jax.array_bundle
   :members:
```
