"""Does the right average give the right answer? 1000 SYNTHETIC supernova hosts.

    python examples/calibration.py [--out assets/gallery]

Each galaxy was drawn with a probability proportional to its supernova rate, observed in six
bands with 5 per cent errors and fitted. The plot compares the predicted share of supernovae
younger than 0.5 Gyr with the true one, in four groups of 250 galaxies. The numbers come from
validation/calibration.py, test "faint_hosts".
"""
import argparse
import json
from pathlib import Path

import numpy as np

from _style import both, save

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "assets/gallery")
    out = parser.parse_args().out
    results = json.loads((ROOT / "validation/results/SYNTHETIC_calibration.json").read_text())
    test = results["tests"]["faint_hosts"]["both"]

    import matplotlib.pyplot as plt
    for c in both(12.5):
        fig, ax = plt.subplots(figsize=(6.6, 3.7))
        fig.subplots_adjust(left=.115, right=.98, top=.885, bottom=.165)
        ax.axhline(0, color=c.muted, lw=1)
        for name, colour, label, place in (("host", c.amber, 'conditioning="host"', (38, 7.4)),
                                           ("event", c.blue, 'conditioning="event"', (38, -2.2))):
            bins = test[name]["young_supernovae"]["bins"]
            x, truth, error = (100 * np.array([b[key] for b in bins])
                               for key in ("predicted", "true", "true_error"))
            ax.errorbar(x, truth - x, yerr=error, fmt="o", color=colour, ms=9, mec=c.surface,
                        mew=1.4, elinewidth=1.6)
            ax.text(*place, label, color=c.ink, ha="center", family="monospace", fontsize=11)
            print(name, "predicted", np.round(x, 1), "true minus predicted", np.round(truth - x, 1))
        ax.set(xlim=(10, 90), ylim=(-5, 10), title="Only one average is right for supernova hosts",
               xlabel="Predicted share of supernovae younger than 0.5 Gyr (%)",
               ylabel="True minus predicted (points)")
        ax.set_yticks((-5, 0, 5, 10), ("−5", "0", "+5", "+10"))
        fig.text(.98, .845, "SYNTHETIC galaxies", fontsize=9.5, color=c.muted, ha="right")
        save(fig, out / f"calibration-{c.name}.png", 1320)


if __name__ == "__main__":
    main()
