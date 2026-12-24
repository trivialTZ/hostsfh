# Delay-time distributions

The delay-time distribution (DTD) is the supernova rate of stars born together, against the time
since their birth. `hostsfh` takes any number of them at once.

## Published ones

```python
from hostsfh import preset, presets

law = preset("maoz-graur-2017")          # in events.json: {"preset": "maoz-graur-2017"}
presets()["maoz-graur-2017"]             # slope, onset, amplitude, their errors, IMF, DOI, notes
```

| Name | Slope | Onset | Supernovae per formed 1000 Msun | IMF | Measured in | Source |
|---|---|---|---|---|---|---|
| `maoz-graur-2017` | −1.07 +0.09 −0.08 | 40 Myr | 1.3 ± 0.1 | Kroupa 2001 | field, from volumetric rates at z < 2.3 | [Maoz & Graur 2017, ApJ 848, 25](https://doi.org/10.3847/1538-4357/aa8b6e) |
| `maoz-graur-2017-field` | −1.13 ± 0.06 | 40 Myr | 1.6 ± 0.3 | Kroupa 2001 | field, mean of several methods | [Maoz & Graur 2017, ApJ 848, 25](https://doi.org/10.3847/1538-4357/aa8b6e) |
| `wiseman-2021` | −1.13 +0.04 −0.06 | 40 Myr | 0.9 +4.0 −0.7 | Chabrier 2003 | field, rate per galaxy at 0.2 < z < 0.6 | [Wiseman et al. 2021, MNRAS 506, 3330](https://doi.org/10.1093/mnras/stab1943) |
| `heringer-2019` | −1.34 +0.19 −0.17 | 100 Myr | 4.0 +2.0 −1.0 | Kroupa 2001 | field, rate against galaxy colour | [Heringer et al. 2019, ApJ 882, 52](https://doi.org/10.3847/1538-4357/ab32dd) |
| `freundlich-maoz-2021` | −1.09 +0.15 −0.12 | 40 Myr | 3.1 +1.1 −1.0 | Kroupa 2001 | galaxy clusters | [Freundlich & Maoz 2021, MNRAS 502, 5882](https://doi.org/10.1093/mnras/stab493) |
| `chen-2021` | −1.41 +0.32 −0.33 | 120 Myr (fitted) | shape only | Kroupa 2002 | hosts with spatially resolved histories | [Chen, Hu & Wang 2021, ApJ 922, 15](https://doi.org/10.3847/1538-4357/ac178d) |
| `castrillo-2021` | −1.10 ± 0.30 | 50 Myr (fitted) | shape only | Salpeter 1955 | nearby hosts with spatially resolved histories | [Castrillo et al. 2021, MNRAS 501, 3122](https://doi.org/10.1093/mnras/staa3876) |

The slope is the exponent of the delay; in `PowerLawDTD` and `events.json` it is written without the
minus sign, `power=1.07`. A negative power is refused. Every number was read in the paper it is credited to, and
notes in `presets()` say where one was derived. Errors are as printed in the papers; those of Castrillo
et al. are 50 per cent intervals. If an onset is not marked as fitted, the authors fixed it.
`rate_per_year` uses the rate at a delay of 1 Gyr that the papers give. Integrated over a Hubble time it
yields 1.3 supernovae per 1000 Msun for Wiseman et al. and 2.5 for Freundlich & Maoz, which differs from
the numbers they print but lies within their errors.

**Which one?** For field galaxies start with `maoz-graur-2017`. In an old galaxy the choice hardly
matters. In one that still forms stars, slope and onset both do, and they can hide each other. Median
delay of the star-forming demo galaxy:

| | onset 40 Myr | onset 100 Myr |
|---|---|---|
| slope −1.07 | 0.56 Gyr | 0.94 Gyr |
| slope −1.34 | 0.22 Gyr | 0.48 Gyr |

So vary them one at a time, or average over both as [below](#an-uncertain-dtd).

**Rates.** With an amplitude, `summary()` also gives `rate_per_year`: supernovae per year in the rest
frame of the galaxy. Amplitudes are per *formed* solar mass and for the IMF in the table. A warning
appears when the IMF of your masses is a different one.

## Your own

```python
from hostsfh import PowerLawDTD, TabulatedDTD

PowerLawDTD(power=1.2, min_delay_gyr=0.05, name="mine")
TabulatedDTD.broken_power_law(early_power=0.5, late_power=1.5, break_gyr=1., min_delay_gyr=0.04)
TabulatedDTD.plateau(plateau_end_gyr=0.3, power=1.1, min_delay_gyr=0.04)
TabulatedDTD.exponential(timescale_gyr=1.5, min_delay_gyr=0.04)
TabulatedDTD.binned([0.04, 0.42, 2.4, 14.], [1., 0.2, 0.03])
TabulatedDTD.from_function(my_rate, np.geomspace(0.04, 14., 200))
```

A table is joined by power laws and integrated exactly in that form. In `events.json` the same forms
are written with `"kind"`, for example `{"kind": "exponential", "timescale_gyr": 1.5, "min_delay_gyr": 0.04}`.

## Survey efficiency

If a survey finds supernovae with some delays less often, the delays *of its supernovae* follow the
DTD times that efficiency:

```python
found = TabulatedDTD.from_function(lambda t: t**-1.07 * efficiency(t), np.geomspace(0.04, 14., 200))
```

## An uncertain DTD

```python
import numpy as np
from hostsfh import PowerLawDTD, marginalize_dtd

rng = np.random.default_rng(1)
dtds = [PowerLawDTD(p, t) for p, t in zip(rng.normal(1.07, 0.09, 300),      # published error
                                          10**rng.uniform(-1.5, -1.0, 300))]  # assumed onset: 32-100 Myr
result = marginalize_dtd(sfh, dtds, delay_edges_gyr=edges, conditioning="event")
result.statistics["mean_log10_delay"]     # mean, the part of its error from the history, and from the DTD
```

The DTDs are not weighted by the rate of this one galaxy, because the law is common to all galaxies.
