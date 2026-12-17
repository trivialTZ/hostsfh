"""SYNTHETIC two-zone histories. Runs offline; no real galaxy is fitted."""
import argparse
import json
from pathlib import Path

import numpy as np

from hostsfh import SFHPosterior, PowerLawDTD, convolve
from hostsfh.io import save_sfh, save_kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    # Three joint posterior draws, two disjoint populations, four age cells.
    # Numbers are deliberately SYNTHETIC and are not a galaxy/SPS inference.
    mass = np.array([[[1, 2, 4, 10], [3, 2, 2, 3]],
                     [[2, 2, 3, 8], [5, 3, 1, 2]],
                     [[1, 1, 5, 14], [2, 1, 3, 5]]], float) * 1e8
    sfh = SFHPosterior(mass, [0., .1, 1., 5.], [.1, 1., 5., 13.8],
                       np.log([.2, .5, .3]), ("inner", "outer"), "SYNTHETIC_HOST")
    save_sfh(out / "sfh.npz", sfh)
    config = dict(delay_edges_gyr=[.04, .1, .3, 1., 3., 5., 10., 13.8],
                  dtds=[dict(power=1., min_delay_gyr=.04, name="p1_floor40Myr"),
                        dict(power=1.34, min_delay_gyr=.1, name="p1p34_floor100Myr")],
                  conditioning="host", add_global=True)
    (out / "events.json").write_text(json.dumps(config, indent=2) + "\n")
    kernels = convolve(sfh.with_global(), delay_edges_gyr=config["delay_edges_gyr"],
                       dtds=[PowerLawDTD(**d) for d in config["dtds"]])
    for conditioning in ("host", "event"):
        save_kernels(out / conditioning, kernels, conditioning=conditioning, source="SYNTHETIC")
    print(json.dumps(dict(label="SYNTHETIC, no galaxy fit", zones=kernels.zones,
                         host_mean_global=kernels.mean(conditioning="host")[-1].tolist(),
                         event_mean_global=kernels.mean(conditioning="event")[-1].tolist()), indent=2))


if __name__ == "__main__":
    main()
