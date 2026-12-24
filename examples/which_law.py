"""How much does the published delay-time distribution matter? SYNTHETIC galaxy.

    python examples/which_law.py [--out assets/gallery]

The same star-forming galaxy with every published distribution the package knows, each at
its best-fit slope and onset. Dot: half of the supernovae waited less. Bar: the middle 68%.
"""
import argparse
import re
from pathlib import Path

from _style import age_axis, both, save
from hostsfh import convolve, preset, presets
from hostsfh.demo import synthetic_host


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "assets/gallery")
    out = parser.parse_args().out
    laws = [preset(name) for name in presets()]
    kernels = convolve(synthetic_host("star_forming"), delay_edges_gyr=(.04, 1., 13.), dtds=laws)
    rows = []
    for law, row in zip(laws, kernels.summary(conditioning="event")):
        info = presets()[law.name]
        rows.append((row["delay_quantiles_gyr"], law, info))
        print(f"{info['reference']:34s} t^-{law.power:.2f} above {law.min_delay_gyr:.2f} Gyr: "
              f"median delay {row['median_delay_gyr']:.2f} Gyr ({info['environment']})")
    rows.sort(key=lambda r: r[0][1])

    import matplotlib.pyplot as plt
    for c in both(12.5):
        fig, ax = plt.subplots(figsize=(5.2, 3.9))
        fig.subplots_adjust(left=.40, right=.97, top=.885, bottom=.155)
        for y, ((low, middle, high), law, info) in enumerate(rows):
            ax.plot((low, high), (y, y), color=c.blue, lw=5, alpha=.28)
            ax.plot(middle, y, "o", color=c.blue, ms=9, mec=c.surface, mew=1.6)
            label = re.match(r".*? \d{4}", info["reference"])[0]
            ax.text(-.04, y + .13, label, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=11.5)
            form = f"$t^{{-{law.power:.2f}}}$ from {1e3 * law.min_delay_gyr:.0f} Myr"
            ax.text(-.04, y - .23, form,
                    transform=ax.get_yaxis_transform(), ha="right", va="center", color=c.muted,
                    fontsize=9)
        age_axis(ax, .03, 13., "Waiting time (Gyr)")
        ax.set(ylim=(-.6, len(rows) - .4))
        ax.set_yticks(())
        ax.spines["left"].set_visible(False)
        fig.text(.02, .935, "Seven published laws, one galaxy", weight="bold", fontsize=13.5)
        fig.text(.97, .935, "SYNTHETIC galaxy", fontsize=9.5, color=c.muted, ha="right")
        save(fig, out / f"which-law-{c.name}.png", 1040)


if __name__ == "__main__":
    main()
