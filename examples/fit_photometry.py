"""Ten brightnesses in, a star-formation history out. SYNTHETIC galaxy, so the truth is known.

Run the four commands of docs/prepare.md in examples/prepare_photometry first, then

    python examples/fit_photometry.py examples/prepare_photometry [--out assets/gallery]

The folder must contain ``bundle`` (from hostsfh prepare) and ``fit`` (from hostsfh fit). The
points are corrected for the dust of the Milky Way, like the spectrum.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from _style import both, save
from hostsfh._numpy_model import formed_mass, zone_light
from hostsfh.backends.jax.array_bundle import load_tree
from hostsfh.posterior import weighted_quantiles


def band(rows, weight):
    """16, 50 and 84 per cent quantiles of every column."""
    return np.array([weighted_quantiles(column, weight, (.16, .5, .84)) for column in rows.T]).T


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bundle", type=Path, help="default: FOLDER/bundle")
    parser.add_argument("--fit", type=Path, help="default: FOLDER/fit")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[1] / "assets/gallery")
    args = parser.parse_args()
    bundle = args.bundle or args.folder / "bundle"
    sed = load_tree(bundle / "context.npz")["sed"]
    passbands = json.loads((bundle / "MODEL.json").read_text())["model"]["passbands"]
    truth = json.loads((args.folder / "SYNTHETIC_truth.json").read_text())
    with np.load((args.fit or args.folder / "fit") / "posterior.npz") as data:
        weight = np.exp(data["log_weight"])
        rows = np.random.default_rng(0).choice(len(weight), 400, p=weight / weight.sum())
        theta = data["theta"][rows]
    equal = np.ones(len(theta))

    age, width = sed["age_year"] / 1e9, sed["age_width_year"]
    low, middle, high = band(np.array([formed_mass(row, sed, "delayed") for row in theta]) / width,
                             equal)
    true = formed_mass(np.array(list(truth["parameters"].values())), sed, "delayed") / width
    wave = sed["wavelength_rest_A"]
    observed = wave * 1.05                                  # redshift 0.05
    light = np.array([zone_light(row, sed, "delayed")["flux"] for row in theta[:80]])
    spectrum = np.median(light, axis=0) * observed**2 / 2.998e18 * 1e29      # microJy

    import matplotlib.pyplot as plt
    for c in both(12.5):
        fig = plt.figure(figsize=(5.2, 3.9))
        top, bottom = fig.add_axes((.125, .60, .85, .29)), fig.add_axes((.125, .15, .85, .26))
        shown = (observed > 1700) & (observed < 40000)
        top.plot(observed[shown] / 1e4, spectrum[shown] / 1e3, color=c.blue, lw=1.1, alpha=.55)
        for entry in passbands:
            flux = entry["flux_ujy"] * 10**(.4 * entry["milky_way_extinction_mag"])
            top.plot(entry["pivot_A"] / 1e4, flux / 1e3, "o", color=c.amber, ms=7,
                     mec=c.surface, mew=1.2, zorder=4)
        top.set(xscale="log", yscale="log", xlim=(.17, 4.5), ylim=(.06, 9),
                title="Ten brightnesses in ...")
        top.set_xticks((.2, .5, 1, 2, 4), ("0.2", "0.5", "1", "2", "4 µm"))
        top.set_yticks((.1, 1), ("0.1", "1"))
        top.minorticks_off()
        top.set_ylabel("Flux (mJy)")
        bottom.fill_between(age, low, high, color=c.blue, alpha=.22, lw=0)
        bottom.plot(age, middle, color=c.blue)
        bottom.plot(age, true, color=c.ink, lw=1.6, ls=(0, (4, 2.5)))
        bottom.set(xlim=(0, 13), ylim=(0, 1.15 * max(high.max(), true.max())),
                   xlabel="Billion years ago", ylabel="Suns / yr",
                   title="... the star-formation history out")
        bottom.set_xticks((0, 4, 8, 12))
        bottom.text(5.35, .97, "truth", va="top", transform=bottom.get_xaxis_transform())
        bottom.text(8.5, .30, "fit, middle 68%", transform=bottom.get_xaxis_transform())
        fig.text(.975, .925, "SYNTHETIC galaxy", fontsize=9.5, color=c.muted, ha="right")
        save(fig, args.out / f"fit-photometry-{c.name}.png", 1040)


if __name__ == "__main__":
    main()
