"""Small numeric SFH interchange, with units stated in array names."""
import json
from pathlib import Path

import numpy as np

from .sfh import SFHPosterior


def load_sfh(path):
    """Load schema v1: paired formed-mass histories, explicit Gyr edges, no pickle.

    Required NPZ keys: formed_mass_msun, age_lower_gyr, age_upper_gyr,
    log_weight, zones (Unicode strings), host_id (Unicode scalar), schema_version.
    """
    with np.load(path, allow_pickle=False) as data:
        if int(data["schema_version"]) != 1:
            raise ValueError("Unsupported SFH interchange schema")
        return SFHPosterior(data["formed_mass_msun"], data["age_lower_gyr"],
                            data["age_upper_gyr"], data["log_weight"],
                            tuple(data["zones"].tolist()), str(data["host_id"]))


def save_sfh(path, sfh):
    """Write one small interchange file; refuses to overwrite a result."""
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, schema_version=np.array(1),
                            formed_mass_msun=sfh.formed_mass,
                            age_lower_gyr=sfh.age_lower_gyr,
                            age_upper_gyr=sfh.age_upper_gyr,
                            log_weight=sfh.log_weight,
                            zones=np.asarray(sfh.zones), host_id=np.array(sfh.host_id))


def save_kernels(directory, kernels, *, conditioning, source):
    """Write explicit mean convention plus per-history kernels and tail support."""
    mean = kernels.mean(conditioning=conditioning)
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "KERNELS.npz", probability_per_history=kernels.probability,
                        relative_event_weight=kernels.relative_event_weight,
                        outside_grid_fraction=kernels.outside_grid_fraction,
                        mean_probability=mean, delay_edges_gyr=kernels.delay_edges_gyr,
                        log_weight=kernels.log_weight)
    meta = dict(schema_version=1, host_id=kernels.host_id, source=str(source),
                zones=kernels.zones,
                dtds=[dict(power=d.power, min_delay_gyr=d.min_delay_gyr, name=d.name)
                      for d in kernels.dtds], conditioning=conditioning,
                mean_formula="E[Q]" if conditioning == "host" else "E[R Q]/E[R]",
                probability_unit="bin probability mass", delay_unit="Gyr",
                axes=["posterior_draw", "zone", "DTD", "delay_bin"],
                event_rate_unit="relative within each DTD; arbitrary amplitude",
                support="Conditional on delay inside the supplied grid; inspect outside_grid_fraction",
                sn_site_identified=False)
    (out / "METADATA.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
