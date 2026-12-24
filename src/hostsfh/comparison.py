"""Compare two sets of summary tables of the same galaxies: before and after a change.

Rows are joined on galaxy, family of histories and seed. Predictions of held-out
measurements are compared only if the measurements are identical in both sets.
Nothing is fitted again, and the input tables are not changed.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import sys

from ._errors import UserError
from .io import _move_into_place, _new_target, _temporary
from .results import (RUN_COLUMNS, describe_key, parse_flag, read_json_object, read_table,
                      row_key)

BASE_KEYS = RUN_COLUMNS
TABLES = ("PHYSICAL", "EVENT_FUNCTIONALS", "HELD", "HELD_COVARIANCE")
# Together with BASE_KEYS these identify a row.
KEYS = {"PHYSICAL": ("zone", "quantity"),
        "EVENT_FUNCTIONALS": ("zone", "dtd_index", "functional"),
        "HELD": ("band",),
        "HELD_COVARIANCE": ("row_band", "column_band")}
# Further required columns.
LABELS = {"PHYSICAL": (),
          "EVENT_FUNCTIONALS": (),
          "HELD": ("kind", "held_order", "flux_unit", "joint_log_predictive_density_nat"),
          "HELD_COVARIANCE": ("held_order", "flux_unit_squared")}
# Numbers whose differences are written; an empty cell or nan means "not available".
VALUES = {"PHYSICAL": ("mean", "sd", "q16", "q50", "q84"),
          "EVENT_FUNCTIONALS": ("mean", "sd_between_history", "q16", "q50", "q84",
                                "outside_grid_fraction", "posterior_mixture_log10_delay_sd"),
          "HELD": ("observed", "predictive_mean", "predictive_sd",
                   "observed_minus_mean_in_predictive_sd"),
          "HELD_COVARIANCE": ("predictive_covariance", "within_conditional_covariance",
                              "between_history_covariance")}
DTD_COLUMNS = ("dtd_power", "dtd_floor_gyr")
SCORE = "joint_log_predictive_density_nat"
# All other columns are labels, carried along with the prefixes old_ and new_.
KNOWN_COLUMNS = {"record_key", "held_set_key", *BASE_KEYS, *DTD_COLUMNS,
                 *(column for group in (KEYS, LABELS, VALUES) for columns in group.values()
                   for column in columns)}
MANIFEST_KEYS = ("hosts", "families", "seeds")
# Meaning of a column that no table of a fit fills in.
DEFAULTS = {"measurement_variant": "original", "target_revision": "original"}
# Tables and manifests may still use the longer default name of version 0.1.
OLD_DEFAULT_VARIANT = "original_measurements"


def number(value, where="value"):
    """Finite float, or None for an empty cell."""
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except ValueError:
        raise UserError(f"{where}: {value!r} is not a number") from None
    if not math.isfinite(result):
        raise UserError(f"{where}: {value!r} is not finite")
    return result


def base(row):
    return row_key(row, BASE_KEYS)


def held_block(rows):
    """The held-out prediction of one fit, from its rows: one row per band.

    The joint log density is repeated in every row; it is checked, not added up.
    """
    if not rows:
        return dict(available=False, reason="held_rows_missing")
    kinds = {row.get("kind") for row in rows}
    if kinds == {"prediction_unavailable"}:
        return dict(available=False, reason="prediction_unavailable")
    if kinds == {"no_held_observations"}:
        if len(rows) != 1 or rows[0].get(SCORE) not in (None, ""):
            raise UserError(_at(rows) + "a fit without held observations needs a single row "
                            "without a score")
        return dict(available=False, reason="no_held_observations", order=[])
    if kinds != {"held_prediction"}:
        raise UserError(_at(rows) + "kind must be held_prediction, prediction_unavailable or "
                        f"no_held_observations, the same in all rows; got "
                        f"{sorted(map(str, kinds))}")
    orders = [_json_list(row, "held_order") for row in rows]
    order = orders[0]
    if not order or len(set(order)) != len(order) or any(other != order for other in orders):
        raise UserError(_at(rows) + "held_order is empty, repeats a band, or differs between rows")
    by_band = {row["band"]: row for row in rows}
    if len(by_band) != len(rows) or set(by_band) != set(order):
        raise UserError(_at(rows) + "Duplicate/missing scored band rows; held_order is "
                        f"{order}, the rows are for {[row['band'] for row in rows]}")
    # Optional; tables made for version 0.1 have it.
    if any(row.get("held_set_key") and _json_list(row, "held_set_key") != sorted(order)
           for row in rows):
        raise UserError(_at(rows) + "held_set_key must be the sorted held_order")
    units = {row.get("flux_unit") for row in rows}
    if len(units) != 1 or not next(iter(units)):
        raise UserError(_at(rows) + "flux_unit is missing or differs between rows")
    scores = [number(row.get(SCORE), _at(rows) + SCORE) for row in rows]
    if None in scores or any(score != scores[0] for score in scores):
        raise UserError(_at(rows) + "Repeated full-block score differs between rows, or is missing")
    observed = {band: number(by_band[band].get("observed"), _at(rows) + "observed")
                for band in order}
    if None in observed.values():
        raise UserError(_at(rows) + "an observed flux is missing")
    return dict(available=True, order=order, unit=next(iter(units)), observed=observed,
                score=scores[0], bands=by_band)


def held_compatibility(old, new):
    """Whether two held-out predictions are for identical measurements, and why not."""
    a, b = held_block(old), held_block(new)
    result = dict(compatible=False, old_block=a, new_block=b)
    if not a["available"] or not b["available"]:
        result["reason"] = "old_or_new_held_prediction_not_available"
    elif a["order"] != b["order"]:
        result["reason"] = "held_order_changed"
    elif a["unit"] != b["unit"]:
        result["reason"] = "observed_flux_unit_changed"
    elif a["observed"] != b["observed"]:
        result["reason"] = "held_observations_changed"
    else:
        result.update(compatible=True, reason="same_exact_held_order_units_observed",
                      score_difference_nat=b["score"] - a["score"])
    return result


def compare(tables_old, tables_new, manifest):
    """Join and difference two sets of tables.

    Parameters
    ----------
    tables_old, tables_new : dict
        Table name (see ``TABLES``) -> list of rows, each a dictionary of text.
        Rows of fits that the manifest does not select are ignored.
    manifest : dict
        ``hosts``, ``families`` and ``seeds``; see ``hostsfh compare --help``.

    Returns
    -------
    outputs : dict
        Table name -> list of rows with ``old_``, ``new_`` and ``delta_`` columns.
    runs : list of dict
        One row per selected fit.
    """
    variants = {}
    for host in manifest["hosts"]:
        for family in manifest["families"]:
            case = (host.get("cases") or {}).get(family) or {}
            for seed in manifest["seeds"]:
                key = row_key(dict(host, family=family, seed=str(seed)), BASE_KEYS)
                if key in variants:
                    raise UserError(f"The manifest selects {describe_key(BASE_KEYS, key)} twice")
                variants[key] = _variant(case)
    old, new = ({name: _by_run(tables[name], variants) for name in TABLES}
                for tables in (tables_old, tables_new))
    present = [{key for groups in side.values() for key in groups} for side in (old, new)]
    if not present[0] and not present[1]:
        seen = next((base(row) for tables in (tables_old, tables_new) for name in TABLES
                     for row in tables[name]), None)
        raise UserError(
            "No fit selected by the manifest is in the tables. The first one selected is "
            + describe_key(BASE_KEYS, next(iter(variants)))
            + (f"; the first one in the tables is {describe_key(BASE_KEYS, seen)}" if seen
               else "; the tables are empty"))

    runs, held = [], {}
    for key, variant in variants.items():
        held[key] = result = held_compatibility(old["HELD"][key], new["HELD"][key])
        for side, block in ((old, result["old_block"]), (new, result["new_block"])):
            _check_covariance(side["HELD_COVARIANCE"][key], block)
        missing = [name for name, keys in zip(("old", "new"), present) if key not in keys]
        if missing:
            result["reason"] = "run_not_in_" + ("" if len(missing) == 2
                                                else missing[0] + "_") + "tables"
        given = {_variant(row) for groups in new.values() for row in groups[key]
                 if row.get("measurement_variant")}
        for found in sorted(given) or [DEFAULTS["measurement_variant"]]:
            if key in present[1] and found != variant:
                raise UserError(f"{describe_key(BASE_KEYS, key)}: measurement_variant is {found!r} "
                                f"in the new tables, but {variant!r} in the manifest")
        a, b = result["old_block"], result["new_block"]
        run = dict(zip(BASE_KEYS, key))
        run |= _run_annotations(old, key, "old_") | _run_annotations(new, key, "new_")
        run.update(held_comparison_compatible=result["compatible"],
                   held_comparison_reason=result["reason"],
                   old_held_order=json.dumps(a.get("order")),
                   new_held_order=json.dumps(b.get("order")),
                   old_held_flux_unit=a.get("unit"), new_held_flux_unit=b.get("unit"),
                   old_held_joint_log_score_nat=a.get("score"),
                   new_held_joint_log_score_nat=b.get("score"),
                   delta_held_joint_log_score_nat=result.get("score_difference_nat"))
        runs.append(run)

    outputs = {name: [] for name in TABLES}
    for name in TABLES:
        for run in variants:
            if name.startswith("HELD") and not held[run]["compatible"]:
                continue
            rows_old, rows_new = (_unique(name, side[name][run]) for side in (old, new))
            for key in sorted(set(rows_old) | set(rows_new)):
                outputs[name].append(_contrast(name, run + key, rows_old.get(key),
                                               rows_new.get(key)))
    return outputs, runs


def _variant(row):
    """The set of measurements that a table row or an entry of the manifest names."""
    name = row.get("measurement_variant")
    return DEFAULTS["measurement_variant"] if name in (None, "", OLD_DEFAULT_VARIANT) else name


def _by_run(rows, selected):
    groups = defaultdict(list)
    for row in rows:
        key = base(row)
        if key in selected:
            groups[key].append(row)
    return groups


def _unique(name, rows):
    result = {}
    for row in rows:
        key = tuple(str(row.get(column) or "") for column in KEYS[name])
        if key in result:
            raise UserError(f"{name}: two rows for {describe_key(BASE_KEYS, base(row))}, "
                            f"{describe_key(KEYS[name], key)}")
        result[key] = row
    return result


def _check_covariance(rows, block):
    if not block["available"]:
        return
    pairs = [(row["row_band"], row["column_band"]) for row in rows]
    expected = {(a, b) for a in block["order"] for b in block["order"]}
    if len(pairs) != len(set(pairs)) or set(pairs) != expected:
        raise UserError(_at(rows or block["bands"].values())
                        + "HELD_COVARIANCE needs exactly one row for each pair of held bands")
    for row in rows:
        if (_json_list(row, "held_order") != block["order"]
                or row.get("flux_unit_squared") != block["unit"] + "^2"):
            raise UserError(_at(rows) + "HELD_COVARIANCE must have the held_order of HELD and "
                            f"flux_unit_squared {block['unit']}^2")


def _annotations(row, prefix):
    """The columns that are neither keys nor numbers, e.g. quality labels."""
    return {prefix + column: value for column, value in (row or {}).items()
            if column not in KNOWN_COLUMNS}


def _run_annotations(side, key, prefix):
    """Annotations that do not contradict each other in the rows of a fit, in all tables."""
    values = defaultdict(set)
    for groups in side.values():
        for row in groups[key]:
            for column, value in _annotations(row, prefix).items():
                if value:
                    values[column].add(value)
    result = {column: next(iter(found)) for column, found in values.items() if len(found) == 1}
    if any(groups[key] for groups in side.values()):
        for column, default in DEFAULTS.items():
            if prefix + column not in values:
                result[prefix + column] = default
    return result


def _contrast(name, key, old, new):
    """One output row: both values and their difference for every number."""
    result = dict(zip(BASE_KEYS + KEYS[name], key))
    if old and new and old.get("record_key") != new.get("record_key"):
        raise UserError(f"{name}: record_key differs between the old and the new tables for "
                        + describe_key(BASE_KEYS + KEYS[name], key))
    result["record_key"] = (new or old).get("record_key")
    result.update(_annotations(old, "old_") | _annotations(new, "new_"),
                  old_row_available=old is not None, new_row_available=new is not None)
    comparable = True
    if name == "EVENT_FUNCTIONALS":
        comparable, reason = _same_dtd(old, new)
        result.update(event_comparison_compatible=comparable, event_comparison_reason=reason)
        for column in DTD_COLUMNS:
            result["old_" + column] = _value(old, column)
            result["new_" + column] = _value(new, column)
    for column in VALUES[name]:
        a, b = _value(old, column), _value(new, column)
        known = a is not None and b is not None and comparable is not False
        result.update({"old_" + column: a, "new_" + column: b,
                       "delta_" + column: b - a if known else None})
    if name == "HELD":
        result["flux_unit"] = (new or old)["flux_unit"]
    if name == "HELD_COVARIANCE":
        result["flux_unit_squared"] = (new or old)["flux_unit_squared"]
    return result


def _same_dtd(old, new):
    """(True, False or None for unknown, reason)"""
    if old is None or new is None:
        return False, "old_or_new_row_missing"
    pairs = [(_value(old, column), _value(new, column)) for column in DTD_COLUMNS]
    if any(None not in pair and pair[0] != pair[1] for pair in pairs):
        return False, "dtd_changed"
    if any(None in pair for pair in pairs):
        return None, "dtd_not_given"
    return True, "same_dtd"


def _value(row, column):
    text = (row or {}).get(column)
    if isinstance(text, str) and text.strip().lower() == "nan":
        return None
    return number(text, column)


def _at(rows):
    """Start of an error message: which fit the rows belong to."""
    return describe_key(BASE_KEYS, base(next(iter(rows)))) + ": "


def _json_list(row, column):
    try:
        value = json.loads(row.get(column) or "")
    except ValueError:
        value = None
    if not isinstance(value, list):
        raise UserError(_at([row]) + f"{column} must be a JSON list such as [\"g\", \"r\"], got "
                        f"{row.get(column)!r}")
    return value


def load_tables(directory):
    """Read and check the four tables of a folder.

    Returns the tables and a report: for each table the number columns that are
    absent and the number of cells that hold ``nan``.
    """
    directory = Path(directory)
    tables, missing, nan_cells, snapshots = {}, {}, {}, set()
    for name in TABLES:
        path = directory / (name + ".csv")
        rows = tables[name] = read_table(path, BASE_KEYS + KEYS[name] + LABELS[name])
        columns = VALUES[name] + (DTD_COLUMNS if name == "EVENT_FUNCTIONALS" else ())
        absent = [column for column in columns if rows and column not in rows[0]]
        if absent:
            missing[name] = absent
        count = 0
        for line, row in enumerate(rows, 2):
            if not all(base(row)):
                raise UserError(f"{path}, line {line}: {', '.join(BASE_KEYS)} must not be empty")
            snapshots.add(row.get("snapshot_id") or None)
            # Where a held-out measurement is scored, nan would hide a broken prediction.
            strict = ("observed", SCORE) if row.get("kind") == "held_prediction" else ()
            for column in (*columns, *(strict[1:] if name == "HELD" else ())):
                text = row.get(column)
                if text and text.strip().lower() == "nan" and column not in strict:
                    count += 1
                else:
                    number(text, f"{path}, line {line}, column {column}")
        if count:
            nan_cells[name] = count
    if len(snapshots - {None}) > 1:
        raise UserError(f"The tables in {directory} have different snapshot_id: "
                        f"{', '.join(sorted(snapshots - {None}))}")
    return tables, dict(missing_columns=missing, nan_cells=nan_cells)


def read_manifest(path):
    """Read and check the JSON file that selects the fits."""
    manifest = read_json_object(path)
    missing = [key for key in MANIFEST_KEYS if key not in manifest]
    if missing:
        raise UserError(f"{path}: missing key {', '.join(missing)}. 'hostsfh compare --help' shows "
                        "an example.")
    for key in ("hosts", "families", "seeds"):
        if not isinstance(manifest[key], list) or not manifest[key]:
            raise UserError(f"{path}: {key} must be a list with at least one entry")
    for index, host in enumerate(manifest["hosts"]):
        if not isinstance(host, dict) or "catalog_index" not in host or "source_id" not in host:
            raise UserError(f"{path}: hosts[{index}] needs catalog_index and source_id")
        cases = host.get("cases") or {}
        if not isinstance(cases, dict) or not all(isinstance(case, dict)
                                                  for case in cases.values()):
            raise UserError(f"{path}: hosts[{index}]: cases must map each family to an object")
    return manifest


def _write_csv(path, rows, columns):
    fields = list(dict.fromkeys(column for row in rows for column in row)) or list(columns)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _help():
    lines = ["The tables are files that you write yourself from your own fits; no hostsfh command",
             "writes them. OLD and NEW each hold four CSV files. A file may be empty.", "",
             f"Every table needs {', '.join(BASE_KEYS)}: the number and the",
             "name of the galaxy in your list, the form of its history and the seed of the fit.",
             "Further columns:"]
    for name in TABLES:
        lines += [f"  {name}.csv", f"    required: {', '.join(KEYS[name] + LABELS[name])}",
                  f"    numbers:  {', '.join(VALUES[name][:5])}"]
        if VALUES[name][5:]:
            lines.append(f"              {', '.join(VALUES[name][5:])}")
        if name == "EVENT_FUNCTIONALS":
            lines.append(f"              {', '.join(DTD_COLUMNS)}")
    lines += ["", "HELD is for bands that were left out of the fit and predicted by it, one row",
              "per band. held_order is the JSON list of these bands, kind is held_prediction,",
              "prediction_unavailable or no_held_observations.",
              "A number that is empty or nan counts as missing. Other columns are carried along",
              "with the prefixes old_ and new_. With the column products_valid (true or false) the",
              "good fits in NEW are counted; without it the count is null.", "",
              "The manifest selects the fits, for example:", "",
              '  {"families": ["delayed"], "seeds": [1, 2],',
              '   "hosts": [{"catalog_index": 1, "source_id": "galaxy A"}]}', "",
              "\"target_revision\", a text of your own, is copied to SUMMARY.json. If a galaxy",
              "was fitted to other measurements than the rest, name them in the column",
              "measurement_variant and in its entry of the manifest:",
              '"cases": {FAMILY: {"measurement_variant": NAME}}. Without a name they are called',
              f"{DEFAULTS['measurement_variant']}."]
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="hostsfh compare", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="For tables that you write yourself: compare two versions of them, for "
                    "example before\nand after a change of the photometry. Writes one table of "
                    "differences per input table,\nRUN_COMPARISONS.csv and SUMMARY.json.",
        epilog=_help())
    parser.add_argument("--old", required=True, metavar="OLD", help="folder with the old tables")
    parser.add_argument("--new", required=True, metavar="NEW", help="folder with the new tables")
    parser.add_argument("--manifest", required=True, metavar="FILE",
                        help="JSON file that selects the fits, see below")
    parser.add_argument("--out", required=True, metavar="DIR", help="new folder for the results")
    return parser


def main(argv=None):
    options = build_parser().parse_args(argv)
    out = _new_target(options.out)
    manifest = read_manifest(options.manifest)
    old, old_report = load_tables(options.old)
    new, new_report = load_tables(options.new)
    outputs, runs = compare(old, new, manifest)
    selected = {tuple(row[key] for key in BASE_KEYS) for row in runs}
    ignored = {side: {name: count for name in TABLES
                      if (count := sum(base(row) not in selected for row in tables[name]))}
               for side, tables in (("old", old), ("new", new))}
    valid = defaultdict(set)
    for name in TABLES:
        for row in new[name]:
            valid[base(row)].add(parse_flag(row.get("products_valid"),
                                            f"{name}.csv of the new tables, column products_valid"))
    summary = dict(
        old_tables=str(Path(options.old).resolve()), new_tables=str(Path(options.new).resolve()),
        manifest=str(Path(options.manifest).resolve()),
        target_revision=manifest.get("target_revision"),
        hosts=len(manifest["hosts"]), runs=len(runs),
        new_runs_with_valid_products=sum(
            True in valid[key] and False not in valid[key] for key in selected)
        if any("products_valid" in row for rows in new.values() for row in rows) else None,
        held_comparable_runs=sum(row["held_comparison_compatible"] for row in runs),
        held_not_comparable=[{key: row[key] for key in (*BASE_KEYS, "held_comparison_reason")}
                             for row in runs if not row["held_comparison_compatible"]],
        event_rows_with_changed_dtd=sum(row["event_comparison_reason"] == "dtd_changed"
                                        for row in outputs["EVENT_FUNCTIONALS"]),
        table_rows={name: len(rows) for name, rows in outputs.items()},
        rows_of_other_runs_ignored=ignored,
        missing_columns=dict(old=old_report["missing_columns"], new=new_report["missing_columns"]),
        nan_cells_read_as_missing=dict(old=old_report["nan_cells"], new=new_report["nan_cells"]))
    text = json.dumps(summary, indent=2) + "\n"
    temporary = _temporary(out)
    temporary.mkdir()
    try:
        for name, rows in outputs.items():
            _write_csv(temporary / f"{name}_DIFFERENCES.csv", rows, BASE_KEYS + KEYS[name])
        _write_csv(temporary / "RUN_COMPARISONS.csv", runs, BASE_KEYS)
        (temporary / "SUMMARY.json").write_text(text)
        _move_into_place(temporary, out)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    for side in ("old", "new"):
        for name, columns in summary["missing_columns"][side].items():
            print(f"hostsfh compare: warning: {name}.csv of the {side} tables has no column "
                  f"{', '.join(columns)}", file=sys.stderr)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
