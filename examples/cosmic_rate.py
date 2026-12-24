"""The supernova rate of the Universe, computed and measured.

    python examples/cosmic_rate.py [--out assets/gallery]

Line: the measured cosmic star-formation history (Madau & Fragos 2017) with the delay-time
distribution of Maoz & Graur (2017), through the same function that treats one galaxy. Points:
measured rates of Type Ia supernovae, collected in table 1 of Maoz & Graur (2017). Nothing is
adjusted here; the authors fitted the distribution to these rates, so the figure tests the
calculation and its units, not the distribution.
"""
import argparse
from pathlib import Path

import numpy as np

from _style import both, save
from hostsfh import preset
from published_checks import rate_checks, volumetric_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "assets/gallery")
    out = parser.parse_args().out
    data = rate_checks()
    z = np.linspace(0., 2.4, 80)
    law = preset("maoz-graur-2017")
    line = 1e4 * np.array([volumetric_rate(x, law) for x in z])
    print(f"chi^2 = {data['chi2']:.1f} for {len(data['redshift'])} measured rates")

    import matplotlib.pyplot as plt
    for c in both(12.5):
        fig, ax = plt.subplots(figsize=(5.2, 3.9))
        fig.subplots_adjust(left=.13, right=.97, top=.885, bottom=.155)
        ax.errorbar(data["redshift"], 1e4 * data["measured"],
                    yerr=1e4 * np.array((data["error_down"], data["error_up"])), fmt="o",
                    color=c.amber, ms=5.5, mec=c.surface, mew=.8, elinewidth=1.1, zorder=2)
        ax.plot(z, line, color=c.blue, lw=2.8, zorder=3)
        ax.text(1.86, .945, "hostsfh", color=c.ink, weight="bold")
        ax.text(.90, 1.13, "21 measured rates", color=c.ink, ha="center")
        ax.set(xlim=(-.05, 2.4), ylim=(0, 1.6), xlabel="Redshift",
               ylabel="SNe Ia per year per 10,000 Mpc$^3$",
               title="Supernova rate of the Universe")
        ax.set_yticks((0, .5, 1, 1.5))
        save(fig, out / f"cosmic-rate-{c.name}.png", 1040)


if __name__ == "__main__":
    main()
