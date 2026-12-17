# Changelog

## 0.1.0a0 — first public alpha

- Standalone package with a NumPy/SciPy core and optional inference extras.
- Formed-mass SFH interface, paired spatial zones and exact power-law DTD
  convolution, with explicit host- versus event-conditioned averaging.
- Correlated held-out predictions, posterior weights and quality annotations
  preserved when reading or comparing cohort products.
- Optional FP64 JAX two-zone likelihood, Nautilus sampling adapter and
  streaming all-row SFH/event exporter.
- Offline synthetic example, scientific contract tests and documentation.

The installed GPU inference path and raw survey preparation are not certified
by this alpha.
