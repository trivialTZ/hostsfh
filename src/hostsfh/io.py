"""Files: star-formation histories (NPZ) and delay distributions (NPZ + JSON)."""
import errno
import json
import os
from pathlib import Path
import shutil
import uuid
import zipfile
import zlib

import numpy as np

from .dtds import dtd_from_dict
from .events import EventKernels, convolve
from .sfh import SFHPosterior

_SFH_KEYS = ("schema_version", "formed_mass_msun", "age_lower_gyr", "age_upper_gyr", "log_weight",
             "zones", "host_id")
_KERNEL_KEYS = ("probability_per_history", "relative_event_weight", "outside_grid_fraction",
                "delay_edges_gyr", "log_weight")


def load_sfh(path):
    """Read a star-formation history file (schema 1).

    An NPZ file with the arrays ``formed_mass_msun`` (draw, zone, cell),
    ``age_lower_gyr`` and ``age_upper_gyr`` (cell,), ``log_weight`` (draw,),
    ``zones`` (text, one per zone), ``host_id`` (one text) and ``schema_version``
    (1). Optional: ``imf`` (text) and ``max_age_gyr``. See :class:`SFHPosterior` for
    the meaning. Nothing in the file is executed (no pickle).
    """
    data = _read_npz(path, _SFH_KEYS, "hostsfh.io.save_sfh")
    if data["schema_version"].shape != () or data["schema_version"] != 1:
        raise ValueError(f"{path} has schema_version {data['schema_version']}; this version of "
                         "hostsfh reads 1")
    for key, axes in (("zones", 1), ("host_id", 0), ("imf", 0)):
        if key in data and (data[key].dtype.kind != "U" or data[key].ndim != axes):
            what = "one text" if axes == 0 else "a one-dimensional array of text"
            raise ValueError(f"{key} in {path} must be {what} (NumPy type 'U'); got shape "
                             f"{data[key].shape}, type {data[key].dtype}")
    return SFHPosterior(data["formed_mass_msun"], data["age_lower_gyr"], data["age_upper_gyr"],
                        data["log_weight"], tuple(data["zones"].tolist()), str(data["host_id"]),
                        str(data.get("imf", "")),
                        float(data["max_age_gyr"]) if "max_age_gyr" in data else None)


def save_sfh(path, sfh):
    """Write one star-formation history file for :func:`load_sfh`.

    An existing file is not overwritten, and a failed write leaves no file.
    """
    arrays = dict(schema_version=np.array(1), formed_mass_msun=sfh.formed_mass,
                  age_lower_gyr=sfh.age_lower_gyr, age_upper_gyr=sfh.age_upper_gyr,
                  log_weight=sfh.log_weight, zones=np.asarray(sfh.zones),
                  host_id=np.array(sfh.host_id))
    if sfh.imf:
        arrays["imf"] = np.array(sfh.imf)
    if sfh.max_age_gyr is not None:
        arrays["max_age_gyr"] = np.array(sfh.max_age_gyr)
    path = _new_target(path)
    temporary = _temporary(path)
    try:
        with temporary.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        _move_into_place(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_kernels(directory, kernels, *, conditioning, source, on_undefined="raise"):
    """Write delay distributions to a new folder and return its metadata.

    ``KERNELS.npz`` holds the bin probabilities of every draw and their mean
    under ``conditioning``; ``METADATA.json`` the labels, the DTDs, units and the
    summary table of :meth:`EventKernels.summary`. ``source`` is a free text that
    says where the histories come from. ``on_undefined`` is as in
    :meth:`EventKernels.mean`; undefined numbers are null in the JSON file.

    An existing folder is not touched, and a failed write leaves no folder.
    """
    mean = kernels.mean(conditioning=conditioning, on_undefined=on_undefined)
    arrays = dict(probability_per_history=kernels.probability,
                  relative_event_weight=kernels.relative_event_weight,
                  outside_grid_fraction=kernels.outside_grid_fraction, mean_probability=mean,
                  delay_edges_gyr=kernels.delay_edges_gyr, log_weight=kernels.log_weight)
    if kernels.outside_event_weight is not None:
        arrays["outside_event_weight"] = kernels.outside_event_weight
    summary = None
    if kernels.sfh is not None:
        summary = _without_nan(kernels.summary(conditioning=conditioning,
                                               on_undefined=on_undefined))
    meta = dict(schema_version=2, host_id=kernels.host_id, source=str(source),
                zones=list(kernels.zones), dtds=[dtd.to_dict() for dtd in kernels.dtds],
                conditioning=conditioning,
                mean_formula="E[Q]" if conditioning == "host" else "E[R Q]/E[R]",
                probability_unit="bin probability mass", delay_unit="Gyr",
                axes=["posterior_draw", "zone", "DTD", "delay_bin"],
                event_rate_unit="relative within each DTD; times rate_at_1gyr: supernovae per "
                                "year in the rest frame of the galaxy",
                support="Bin probabilities are conditional on a delay inside the grid, see "
                        "outside_grid_fraction; the summary covers all delays",
                sn_site_identified=False, summary=summary)
    text = json.dumps(meta, indent=2, allow_nan=False) + "\n"
    directory = _new_target(directory)
    temporary = _temporary(directory)
    temporary.mkdir()
    try:
        # Not compressed: probabilities are nearly random digits, and compression
        # takes far longer than the calculation.
        with (temporary / "KERNELS.npz").open("xb") as stream:
            np.savez(stream, **arrays)
        (temporary / "METADATA.json").write_text(text)
        _move_into_place(temporary, directory)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return meta


def load_kernels(directory, sfh=None):
    """Read a folder written by :func:`save_kernels` as :class:`EventKernels`.

    Averages work for either ``conditioning``, whatever was chosen when saving.
    The folder does not hold the star-formation histories: pass them as ``sfh``
    (with the global zone, if there was one) to use ``summary`` and ``per_draw``.
    Histories that do not give the stored event rates again are refused.
    """
    directory = Path(directory)
    path = directory / "METADATA.json"
    try:
        meta = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not a JSON file: {error}") from error
    if not isinstance(meta, dict) or meta.get("schema_version") not in (1, 2):
        raise ValueError(f"{path} was not written by a known version of hostsfh.io.save_kernels")
    data = _read_npz(directory / "KERNELS.npz", _KERNEL_KEYS, "hostsfh.io.save_kernels")
    zones = tuple(meta["zones"])
    if sfh is not None and (sfh.zones != zones or sfh.host_id != meta["host_id"]
                            or sfh.log_weight.shape != data["log_weight"].shape
                            or not np.allclose(sfh.log_weight, data["log_weight"], atol=1e-9)):
        raise ValueError(f"The given SFHPosterior is not the source of {directory}: host, zones, "
                         f"draws or weights differ (the kernels are for host {meta['host_id']!r}, "
                         f"zones {zones}, {len(data['log_weight'])} draws)")
    kernels = EventKernels(data["probability_per_history"], data["relative_event_weight"],
                           data["outside_grid_fraction"], data["delay_edges_gyr"],
                           data["log_weight"], zones,
                           tuple(dtd_from_dict(value) for value in meta["dtds"]), meta["host_id"],
                           data.get("outside_event_weight"), sfh)
    if sfh is not None:
        # Labels and weights can agree by chance, for example two galaxies without a
        # name and with equal weights. Their event rates cannot.
        again = convolve(sfh, delay_edges_gyr=kernels.delay_edges_gyr, dtds=kernels.dtds)
        for name in ("relative_event_weight", "outside_grid_fraction"):
            # A fraction of no events at all is NaN, and was 0 in version 0.1.
            new, stored = (np.nan_to_num(getattr(k, name)) for k in (again, kernels))
            if not np.allclose(new, stored, rtol=1e-9, atol=1e-12 * stored.max()):
                raise ValueError(f"The given SFHPosterior is not the source of {directory}: it "
                                 "gives other event rates than the stored ones")
    return kernels


def _read_npz(path, required, writer):
    with open(path, "rb") as stream:
        if not zipfile.is_zipfile(stream):
            raise ValueError(f"{path} is not an NPZ file written by {writer}, or it is incomplete")
    try:
        with np.load(path, allow_pickle=False) as source:
            data = {key: source[key] for key in source.files}
    except (ValueError, zipfile.BadZipFile, zlib.error, EOFError) as error:
        raise ValueError(f"{path} is damaged, or holds Python objects instead of plain arrays; "
                         f"write it with {writer}") from error
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{path} lacks the arrays {', '.join(missing)}")
    return data


def _new_target(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{path} exists; choose a new name or remove it first")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(path.parent, os.W_OK | os.X_OK):
        raise PermissionError(errno.EACCES, "cannot be written, because the folder "
                              f"{path.parent.resolve()} is read-only", str(path))
    return path


def _temporary(path):
    """Unused name in the same folder, so that the final rename is a single step."""
    return path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")


def _move_into_place(temporary, path):
    if path.exists():
        raise FileExistsError(f"{path} was created by another process during the write")
    os.rename(temporary, path)


def _without_nan(value):
    """Copy with None in place of numbers that JSON cannot hold."""
    if isinstance(value, dict):
        return {key: _without_nan(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_nan(item) for item in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value
