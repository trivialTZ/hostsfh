# hostsfh

```{image} ../assets/gallery/two-galaxies-light.png
:alt: The same supernova law in two SYNTHETIC galaxies. In the one that still forms stars half of the supernovae explode within 0.6 billion years, in the one that stopped long ago within 9
:class: only-light
```

```{image} ../assets/gallery/two-galaxies-dark.png
:alt: The same supernova law in two SYNTHETIC galaxies. In the one that still forms stars half of the supernovae explode within 0.6 billion years, in the one that stopped long ago within 9
:class: only-dark
```

**Give it a galaxy's star-formation history. Get how long its Type Ia supernovae waited to explode,
with errors.**

```bash
python -m pip install "git+https://github.com/trivialTZ/hostsfh"
hostsfh demo --out demo
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Bring your own history
:link: inputs
:link-type: doc
From BAGPIPES, Prospector or a table to delay times.
:::

:::{grid-item-card} Start from photometry
:link: prepare
:link-type: doc
Make the input, fit the history, get the delay times.
:::

:::{grid-item-card} Which average?
:link: methods
:link-type: doc
Why a galaxy chosen by its supernova needs a different average.
:::

:::{grid-item-card} Supernova laws
:link: dtds
:link-type: doc
The published delay-time distributions, and your own.
:::

::::

```{toctree}
:hidden:
:caption: Use it

inputs
dtds
prepare
inference
```

```{toctree}
:hidden:
:caption: Understand it

methods
validation
limits
```

```{toctree}
:hidden:
:caption: Reference

api
results
Changelog <https://github.com/trivialTZ/hostsfh/blob/main/CHANGELOG.md>
GitHub <https://github.com/trivialTZ/hostsfh>
```
