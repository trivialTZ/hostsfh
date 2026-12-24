"""Which average? One galaxy whose photometry allows two histories. SYNTHETIC.

    python examples/which_average.py [--out assets/gallery]

Half of the posterior draws say the galaxy is old, half say it still forms stars. A young
draw makes several times more supernovae. If the galaxy is in the sample because a
supernova was seen in it, the young draws must count more: conditioning="event".
"""
import argparse
from pathlib import Path

import numpy as np

from _style import age_axis, both, save
from hostsfh import SFHPosterior, convolve, preset
from hostsfh.demo import synthetic_host

EDGES = np.geomspace(.04, 12.6, 121)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "assets/gallery")
    out = parser.parse_args().out
    old, young = synthetic_host("passive", 200), synthetic_host("star_forming", 200)
    sfh = SFHPosterior(np.concatenate((old.formed_mass, young.formed_mass)), old.age_lower_gyr,
                       old.age_upper_gyr, np.zeros(400), host_id="SYNTHETIC_two_solutions")
    kernels = convolve(sfh, delay_edges_gyr=EDGES, dtds=[preset("maoz-graur-2017")])
    rate = kernels.relative_event_weight[:, 0, 0]
    print(f"A young draw makes {rate[200:].mean() / rate[:200].mean():.1f} times more supernovae")
    median = {}
    for name in ("host", "event"):
        median[name] = kernels.summary(conditioning=name)[0]["delay_quantiles_gyr"][1]
        print(f"SYNTHETIC, conditioning={name}: median delay {median[name]:.2f} Gyr")

    import matplotlib.pyplot as plt
    for c in both(12.5):
        fig, ax = plt.subplots(figsize=(5.2, 3.9))
        fig.subplots_adjust(left=.15, right=.975, top=.885, bottom=.155)
        for name, colour in (("event", c.blue), ("host", c.amber)):
            curve = 100 * np.cumsum(kernels.mean(conditioning=name)[0, 0])
            ax.plot(EDGES, np.r_[0, curve], color=colour, lw=2.5)
            ax.plot([median[name]] * 2, [0, 50], color=colour, lw=1.2)
            ax.plot(median[name], 50, "o", color=colour, ms=9, mec=c.surface, mew=1.6, zorder=5)
        ax.text(median["event"] * .80, 56, "chosen because a\nsupernova exploded in it:\n"
                f"{median['event']:.1f} Gyr", ha="right")
        ax.text(median["host"] * .82, 5, "chosen for any\nother reason:\n"
                f"{median['host']:.0f} Gyr", ha="right")
        ax.text(.031, 93, " SYNTHETIC galaxy", fontsize=9.5, color=c.muted)
        ax.axhline(50, color=c.grid, lw=.8, zorder=0)
        age_axis(ax, .03, 13., "Waiting time (Gyr)")
        ax.set(ylim=(0, 100), ylabel="Share that waited less",
               title="One galaxy, two questions")
        ax.set_yticks((0, 50, 100), ("0", "50%", "100%"))
        save(fig, out / f"which-average-{c.name}.png", 1040)


if __name__ == "__main__":
    main()
