# Architecture and the public boundary

## Modules

```text
hostsfh/
  sfh.py                 explicit native-cell SFH posterior
  events.py              public exact DTD convolution and conditioning
  _event_reference.py    extracted reference integrals/covariance routines
  likelihood.py          signed-flux Gaussian block and conditional holdouts
  posterior.py           weighted moments and predictive mixtures
  io.py                  small numeric SFH interchange
  results.py             compact cohort reader, all quality rows retained
  comparison.py          paired old/new compact-table comparisons
  cli.py                 local commands; no scheduler integration
  backends/jax/          optional discrete FP64 stellar/likelihood backend
  inference/             optional Nautilus adapter and streaming exporter
```

`hostsfh` can be imported without JAX, Nautilus, BAGPIPES, credentials or
network access. A low-level backend module is imported only when requested.
The package contains no cluster username, allocation account or host roster.

## Design references

| Reference | Observed design | Applied here |
|---|---|---|
| [lenstronomy](https://github.com/lenstronomy/lenstronomy) | Separately usable modules, getting-started material and extended examples | Small public SFH/event API; one offline example before the research backend |
| [hierArc](https://github.com/TDCOSMO/hierArc) and its [analysis release](https://github.com/TDCOSMO/hierarchy_analysis_2020_public) | Reusable inference software and paper-specific analysis live separately | Library modules exclude run manifests, sample ownership and queue control |
| [JAXtronomy](https://github.com/lenstronomy/JAXtronomy) | A declared subset of a reference implementation, with function-level comparisons and documented differences | Preserve native math, optional JAX backend, native comparison before sampling, explicit extraction limits |

These are organizational influences, not a dependency, copied implementation,
endorsement or claim that the projects solve the same physical problem.

## Next implementation boundary

The next useful extension is a portable **measured-input → native model →
numeric context** adapter. It should be added together with its actual
passband, spectral-frame, aperture and covariance contracts.

It should expose one documented host bundle rather than one public Python
class for every survey. Survey adapters can create that bundle while keeping
their original measurements, identity and correction records. A user's first
real fit should require data paths and scientific configuration, not edits
to package code.

The present alpha deliberately identifies this missing entry point. It does
not substitute analytic colours for real SPS predictions or fabricate a
universally available host spectrum. Raw-data acquisition and PSF/deblending
remain measurement work with survey-specific limitations.

## Release scope

The initial API is SFH/event products, saved-result interpretation and an
optional prepared-context research backend. A later release may add raw-data
adapters after one real object passes through their installed interfaces.
Accuracy claims require held-out predictions and recovery checks; package
installation and a smaller posterior interval do not establish accuracy.
