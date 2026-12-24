"""One supernova law, two galaxies, very different waiting times. SYNTHETIC galaxies.

    python examples/two_galaxies.py [--out assets/gallery]

Left: the star-formation histories, with the spread of their posterior draws. Middle: the
delay-time distribution of Maoz & Graur (2017). Right: how long the Type Ia supernovae
that explode in each galaxy today have waited since their stars formed.
"""
import argparse
from pathlib import Path

import numpy as np

from _style import age_axis, both, save
from hostsfh import convolve, preset
from hostsfh.demo import synthetic_host
from hostsfh.posterior import weighted_quantiles

EDGES = np.geomspace(.04, 12.6, 121)
GALAXIES = (("star_forming", "blue"), ("passive", "amber"))


def panels(c, results, dtd):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8.38, 3.45))
    history = fig.add_axes((.056, .160, .262, .690))
    law = fig.add_axes((.400, .160, .178, .690))
    delay = fig.add_axes((.695, .160, .280, .690))
    for name, colour in GALAXIES:
        sfh, kernels, row = results[name]
        colour = getattr(c, colour)
        age = .5 * (sfh.age_upper_gyr + sfh.age_lower_gyr)
        rate = sfh.formed_mass[:, 0] / sfh.width_years
        low, middle, high = np.percentile(rate, (16, 50, 84), axis=0)
        history.fill_between(age, low, high, color=colour, alpha=.22, lw=0)
        history.plot(age, middle, color=colour)

        share = np.cumsum(kernels.probability[:, 0, 0], axis=1) * 100
        weight = np.exp(kernels.log_weight) * kernels.relative_event_weight[:, 0, 0]
        low, high = (np.array([weighted_quantiles(column, weight, [q])[0] for column in share.T])
                     for q in (.16, .84))
        delay.fill_between(EDGES[1:], low, high, color=colour, alpha=.22, lw=0)
        mean = np.cumsum(kernels.mean(conditioning="event")[0, 0]) * 100
        delay.plot(EDGES, np.r_[0, mean], color=colour, clip_on=False)
        median = row["delay_quantiles_gyr"][1]
        delay.plot([median, median], [0, 50], color=colour, lw=1.2)
        delay.plot(median, 50, "o", color=colour, ms=8, mec=c.surface, mew=1.6, zorder=5)
    t = np.geomspace(.04, 13., 200)
    height = dtd.rate(t) / dtd.rate(.04)
    law.fill_between(t, 1e-3, height, color=c.violet, alpha=.16, lw=0)
    law.plot(np.r_[.04, t], np.r_[1e-3, height], color=c.violet)

    history.set(xlim=(0, 13), ylim=(0, 5.2), title="When its stars formed",
                xlabel="Billion years ago", ylabel="Suns formed per year")
    history.set_xticks((0, 4, 8, 12))
    history.set_yticks((0, 2, 4))
    history.text(.35, 4.85, "SYNTHETIC galaxies", fontsize=8.5, color=c.muted)
    history.text(.35, 1.42, "still forming stars", color=c.ink)
    history.text(5.6, 3.1, "stopped\nlong ago", color=c.ink, ha="center")
    age_axis(law, .025, 14., "Waiting time (Gyr)")
    law.set(yscale="log", ylim=(1e-3, 2.), title="Supernova law")
    law.set_yticks(())
    law.minorticks_off()
    law.set_ylabel("Supernova rate")
    age_axis(delay, .03, 13., "Waiting time (Gyr)")
    delay.set(ylim=(0, 100), title="How long its supernovae waited",
              ylabel="Share that waited less")
    delay.set_yticks((0, 50, 100), ("0", "50%", "100%"))
    delay.axhline(50, color=c.grid, lw=.8, zorder=0)
    young, old = (results[k][2]["delay_quantiles_gyr"][1] for k, _ in GALAXIES)
    delay.text(young * .80, 56, f"half within\n{young:.1f} Gyr", color=c.ink, ha="right")
    delay.text(old * .56, 10, f"half within\n{old:.0f} Gyr", color=c.ink, ha="right")
    for x, sign in ((.352, "×"), (.604, "=")):
        fig.text(x, .49, sign, fontsize=22, color=c.muted, ha="center", va="center")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "assets/gallery")
    out = parser.parse_args().out
    dtd = preset("maoz-graur-2017")
    results = {}
    for name, _ in GALAXIES:
        sfh = synthetic_host(name)
        kernels = convolve(sfh, delay_edges_gyr=EDGES, dtds=[dtd])
        row = kernels.summary(conditioning="event")[0]
        results[name] = sfh, kernels, row
        low, middle, high = row["median_delay_gyr_draws"]
        print(f"SYNTHETIC {name}: median delay {row['median_delay_gyr']:.2f} Gyr "
              f"({low:.2f}-{high:.2f}), younger than 0.5 Gyr {row['young_fraction']:.0%}")
    for c in both():
        save(panels(c, results, dtd), out / f"two-galaxies-{c.name}.png")


if __name__ == "__main__":
    main()
