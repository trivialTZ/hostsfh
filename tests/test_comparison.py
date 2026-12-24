"""``hostsfh inspect`` and ``hostsfh compare`` on SYNTHETIC tables; no real galaxies."""
import contextlib
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from hostsfh import comparison, results
from hostsfh.cli import main
from hostsfh.comparison import compare, held_block, held_compatibility
from hostsfh.results import CohortResults, parse_flag

FIT = dict(catalog_index="1", source_id="SYNTHETIC_host",
           record_key="SYNTHETIC:SYNTHETIC_host", family="delayed", seed="11",
           products_valid="True", numerical_targets_met="True", family_quality="good",
           measurement_variant="original", snapshot_id="SYNTHETIC")
MANIFEST = dict(target_revision="v2", families=["delayed"], seeds=[11],
                hosts=[dict(catalog_index=1, source_id="SYNTHETIC_host")])


def held_rows(score, order=("g", "r"), **changes):
    common = dict(FIT, held_order=json.dumps(order), kind="held_prediction", flux_unit="microJy",
                  joint_log_predictive_density_nat=str(score), **changes)
    return [dict(common, band=band, observed=str(i + 1), predictive_mean=str(i + .5),
                 predictive_sd="1.", observed_minus_mean_in_predictive_sd=".5")
            for i, band in enumerate(order)]


def covariance(rows):
    return [dict(a, row_band=a["band"], column_band=b["band"], flux_unit_squared="microJy^2",
                 predictive_covariance=str(float(a is b)),
                 within_conditional_covariance=str(float(a is b)),
                 between_history_covariance="0.") for a in rows for b in rows]


def tables(score=-7., shift=0., power="1.0", **changes):
    """Complete tables of one fit; ``changes`` overwrite its key columns."""
    fit = dict(FIT, **changes)
    held = [dict(row, **changes) for row in held_rows(score)]
    return dict(
        PHYSICAL=[dict(fit, zone=zone, quantity="log10_formed_mass", mean=str(10. + shift),
                       sd=".1", q16="9.9", q50="10", q84="10.1") for zone in ("inner", "outer")],
        EVENT_FUNCTIONALS=[dict(fit, zone="global", dtd_index="0", functional="mean_log10_delay",
                                dtd_power=power, dtd_floor_gyr="0.04", mean=str(.2 + shift),
                                sd_between_history=".1", q16=".1", q50=".2", q84=".3",
                                outside_grid_fraction="0", posterior_mixture_log10_delay_sd=".5")],
        HELD=held, HELD_COVARIANCE=covariance(held))


def joined(*parts):
    return {name: [row for part in parts for row in part[name]] for name in comparison.TABLES}


class Blocks(unittest.TestCase):
    def test_changed_held_order_is_explicitly_not_comparable(self):
        old = held_rows(-7.)
        new = copy.deepcopy(old)
        for row in new:
            row["held_order"] = json.dumps(["r", "g"])
        result = held_compatibility(old, new)
        self.assertFalse(result["compatible"])
        self.assertEqual(result["reason"], "held_order_changed")
        self.assertNotIn("score_difference_nat", result)

    def test_duplicate_scored_band_rejected(self):
        rows = held_rows(-7.)
        with self.assertRaisesRegex(ValueError, "Duplicate/missing scored band"):
            held_block(rows + [copy.deepcopy(rows[0])])

    def test_observed_flux_unit_or_value_change_is_not_scored(self):
        old = held_rows(-7.)
        new = [dict(row, flux_unit="Jy") for row in old]
        self.assertEqual(held_compatibility(old, new)["reason"], "observed_flux_unit_changed")
        new = copy.deepcopy(old)
        new[0]["observed"] = "1.000000000000001"
        self.assertEqual(held_compatibility(old, new)["reason"], "held_observations_changed")

    def test_inconsistent_repeated_block_score_rejected(self):
        rows = held_rows(-7.)
        rows[1]["joint_log_predictive_density_nat"] = "-6.9"
        with self.assertRaisesRegex(ValueError, "Repeated full-block score differs"):
            held_block(rows)

    def test_flags_have_one_reading_and_unknown_text_is_an_error(self):
        for text, value in (("True", True), ("true", True), ("1", True), ("1.0", True),
                            ("FALSE", False), ("0", False), ("", None), ("nan", None),
                            (None, None)):
            self.assertIs(parse_flag(text, "column"), value)
        with self.assertRaisesRegex(ValueError, "RUNS.csv: 'maybe'"):
            parse_flag("maybe", "RUNS.csv")


class Compare(unittest.TestCase):
    def test_repeated_band_score_is_counted_once_per_run(self):
        old, new = tables(-7., family_quality="poor"), tables(-6.)
        outputs, runs = compare(old, new, MANIFEST)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["delta_held_joint_log_score_nat"], 1.)
        self.assertEqual(len(outputs["HELD"]), 2)
        self.assertNotIn("delta_held_joint_log_score_nat", outputs["HELD"][0])
        self.assertEqual((runs[0]["old_family_quality"], runs[0]["new_family_quality"]),
                         ("poor", "good"))

    def test_missing_dtd_columns_are_missing_values_not_a_changed_dtd(self):
        new = tables(power="")
        new["EVENT_FUNCTIONALS"][0].update(dtd_floor_gyr="", mean="")
        row = compare(tables(), new, MANIFEST)[0]["EVENT_FUNCTIONALS"][0]
        self.assertEqual((row["old_dtd_power"], row["new_dtd_power"], row["delta_mean"]),
                         (1., None, None))
        self.assertEqual(row["event_comparison_reason"], "dtd_not_given")

    def test_changed_dtd_leaves_other_hosts_untouched(self):
        other = dict(catalog_index="2", source_id="SYNTHETIC_two", record_key="two")
        manifest = dict(MANIFEST, hosts=MANIFEST["hosts"] + [dict(catalog_index=2,
                                                                  source_id="SYNTHETIC_two")])
        outputs, runs = compare(joined(tables(), tables(**other)),
                                joined(tables(shift=.1, power="1.34"), tables(shift=.1, **other)),
                                manifest)
        changed, same = outputs["EVENT_FUNCTIONALS"]
        self.assertEqual((changed["event_comparison_compatible"],
                          changed["event_comparison_reason"]), (False, "dtd_changed"))
        self.assertIsNone(changed["delta_mean"])
        self.assertAlmostEqual(changed["new_mean"], .3)
        self.assertEqual(same["event_comparison_reason"], "same_dtd")
        self.assertAlmostEqual(same["delta_mean"], .1)
        self.assertEqual(len(outputs["PHYSICAL"]), 4)
        self.assertTrue(all(run["held_comparison_compatible"] for run in runs))

    def test_families_and_seeds_outside_the_manifest_are_ignored(self):
        both = joined(tables(), tables(family="continuity4"), tables(seed="12"))
        for manifest, count in ((MANIFEST, 1), (dict(MANIFEST, seeds=[11, 12]), 2)):
            outputs, runs = compare(both, both, manifest)
            self.assertEqual(len(runs), count)
            self.assertEqual(len(outputs["PHYSICAL"]), 2 * count)
            self.assertEqual({row["family"] for rows in outputs.values() for row in rows},
                             {"delayed"})

    def test_measurement_variant_has_the_same_default_everywhere(self):
        new = tables(-6.)
        for rows in new.values():
            for row in rows:
                del row["measurement_variant"]
        self.assertEqual(compare(tables(), new, MANIFEST)[1][0]["new_measurement_variant"],
                         "original")
        new["HELD"][0]["measurement_variant"] = "original"  # Given in one table only.
        self.assertTrue(compare(tables(), new, MANIFEST)[1][0]["held_comparison_compatible"])
        host = dict(MANIFEST["hosts"][0], cases=dict(delayed=dict(measurement_variant="repaired")))
        with self.assertRaisesRegex(ValueError, "'original' in the new tables, but 'repaired'"):
            compare(tables(), new, dict(MANIFEST, hosts=[host]))

    def test_tables_made_for_the_first_version_still_work(self):
        """They have the longer default name of the measurements and the column held_set_key."""
        first = tables(measurement_variant="original_measurements")
        for row in first["HELD"]:
            row["held_set_key"] = json.dumps(["g", "r"])
        case = dict(delayed=dict(measurement_variant="original_measurements"))
        manifests = MANIFEST, dict(MANIFEST, hosts=[dict(MANIFEST["hosts"][0], cases=case)])
        for new, manifest in ((first, manifests[0]), (tables(), manifests[1])):
            run = compare(first, new, manifest)[1][0]
            self.assertTrue(run["held_comparison_compatible"])
            self.assertEqual(run["old_measurement_variant"], "original_measurements")
            self.assertNotIn("old_held_set_key", run)
        first["HELD"][0]["held_set_key"] = json.dumps(["r", "g"])
        with self.assertRaisesRegex(ValueError, "held_set_key must be the sorted held_order"):
            compare(first, first, MANIFEST)

    def test_fits_that_are_absent_say_so(self):
        absent = dict(catalog_index=999, source_id="SYNTHETIC_absent")
        manifest = dict(MANIFEST, hosts=MANIFEST["hosts"] + [absent])
        runs = compare(tables(), tables(), manifest)[1]
        self.assertEqual([run["held_comparison_reason"] for run in runs],
                         ["same_exact_held_order_units_observed", "run_not_in_tables"])
        empty = {name: [] for name in comparison.TABLES}
        self.assertEqual(compare(tables(), empty, MANIFEST)[1][0]["held_comparison_reason"],
                         "run_not_in_new_tables")
        with self.assertRaisesRegex(ValueError, "No fit selected.*999.*in the tables is.*'1'"):
            compare(tables(), tables(), dict(MANIFEST, hosts=[absent]))


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write_tables(self, name, content, encoding="utf-8"):
        directory = self.folder / name
        directory.mkdir()
        for table, rows in content.items():
            with (directory / (table + ".csv")).open("w", newline="", encoding=encoding) as stream:
                if rows:
                    writer = csv.DictWriter(stream, list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
        return directory

    def call(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main([str(argument) for argument in arguments])
        return status, out.getvalue(), err.getvalue()

    def compare(self, new, manifest=MANIFEST, encoding="utf-8"):
        """Run the command against ``tables()``; returns status, output, errors, output folder."""
        number = len(list(self.folder.iterdir()))
        old = self.write_tables(f"old{number}", tables())
        new = self.write_tables(f"new{number}", new, encoding)
        path, out = self.folder / f"manifest{number}.json", self.folder / f"out{number}"
        path.write_text(json.dumps(manifest))
        return *self.call("compare", "--old", old, "--new", new, "--manifest", path,
                          "--out", out), out

    def test_summary_and_differences(self):
        new = joined(tables(-6., .1), tables(family="continuity4"))
        status, text, errors, out = self.compare(new)
        self.assertEqual((status, errors), (0, ""))
        summary = json.loads(text)
        self.assertEqual(summary, json.loads((out / "SUMMARY.json").read_text()))
        self.assertEqual(summary["target_revision"], "v2")
        self.assertEqual(summary["table_rows"], dict(PHYSICAL=2, EVENT_FUNCTIONALS=1, HELD=2,
                                                     HELD_COVARIANCE=4))
        self.assertEqual(summary["rows_of_other_runs_ignored"],
                         dict(old={}, new=dict(PHYSICAL=2, EVENT_FUNCTIONALS=1, HELD=2,
                                               HELD_COVARIANCE=4)))
        self.assertEqual((summary["held_comparable_runs"], summary["new_runs_with_valid_products"]),
                         (1, 1))
        rows = results.read_table(out / "PHYSICAL_DIFFERENCES.csv")
        self.assertAlmostEqual(float(rows[0]["delta_mean"]), .1)

    def test_spreadsheet_and_pandas_habits(self):
        new = tables(-6., catalog_index="1.0", products_valid="true")
        status, text, _, _ = self.compare(new, encoding="utf-8-sig")
        summary = json.loads(text)
        self.assertEqual((status, summary["held_comparable_runs"],
                          summary["new_runs_with_valid_products"]), (0, 1, 1))

    def test_target_revision_is_optional(self):
        manifest = {key: value for key, value in MANIFEST.items() if key != "target_revision"}
        status, text, _, _ = self.compare(tables(), manifest)
        self.assertEqual((status, json.loads(text)["target_revision"]), (0, None))

    def test_a_fit_is_valid_only_if_no_table_denies_it(self):
        new = tables()
        new["PHYSICAL"][0]["products_valid"] = "yes"
        new["HELD"][0]["products_valid"] = ""
        self.assertEqual(json.loads(self.compare(new)[1])["new_runs_with_valid_products"], 1)
        new["PHYSICAL"][0]["products_valid"] = "0"
        self.assertEqual(json.loads(self.compare(new)[1])["new_runs_with_valid_products"], 0)
        # Without the column nothing is known, and that is not a count of zero.
        silent = {name: [{key: value for key, value in row.items() if key != "products_valid"}
                         for row in rows] for name, rows in tables().items()}
        self.assertIsNone(json.loads(self.compare(silent)[1])["new_runs_with_valid_products"])
        new["PHYSICAL"][0]["products_valid"] = "perhaps"
        status, _, errors, out = self.compare(new)
        self.assertEqual((status, out.exists()), (2, False))
        self.assertRegex(errors, "PHYSICAL.csv of the new tables, column products_valid: 'perhaps'")

    def test_nan_is_missing_except_where_it_would_hide_a_broken_prediction(self):
        new = tables(shift=.1)
        new["PHYSICAL"][0]["mean"] = "nan"
        status, text, _, out = self.compare(new)
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(text)["nan_cells_read_as_missing"],
                         dict(old={}, new=dict(PHYSICAL=1)))
        rows = results.read_table(out / "PHYSICAL_DIFFERENCES.csv")
        self.assertEqual((rows[0]["new_mean"], rows[0]["delta_mean"]), ("", ""))
        self.assertAlmostEqual(float(rows[1]["delta_mean"]), .1)
        for table, column, value in (("HELD", "observed", "nan"), ("PHYSICAL", "sd", "inf"),
                                     ("HELD", "joint_log_predictive_density_nat", "nan"),
                                     ("EVENT_FUNCTIONALS", "q16", "--")):
            with self.subTest(column):
                new = tables()
                new[table][0][column] = value
                status, _, errors, out = self.compare(new)
                self.assertEqual((status, out.exists()), (2, False))
                self.assertRegex(errors, rf"{table}.csv, line 2, column {column}: '{value}'")

    def test_missing_columns(self):
        new = tables()
        for row in new["PHYSICAL"]:
            del row["q50"]
        status, text, errors, _ = self.compare(new)
        self.assertEqual((status, json.loads(text)["missing_columns"]["new"]),
                         (0, dict(PHYSICAL=["q50"])))
        self.assertRegex(errors, "warning: PHYSICAL.csv of the new tables has no column q50")
        for row in new["PHYSICAL"]:
            del row["zone"]
        status, _, errors, out = self.compare(new)
        self.assertEqual((status, out.exists()), (2, False))
        self.assertRegex(errors, "PHYSICAL.csv: missing column zone")

    def test_bad_manifest_leaves_no_folder(self):
        for change, message in ((dict(families=None), "missing key families"),
                                (dict(hosts=[dict(source_id="x")]), r"hosts\[0\] needs"),
                                (dict(seeds=[]), "seeds must be a list")):
            manifest = {key: value for key, value in dict(MANIFEST, **change).items()
                        if value is not None}
            status, _, errors, out = self.compare(tables(), manifest)
            self.assertEqual((status, out.exists(), len(errors.splitlines())), (2, False, 1))
            self.assertRegex(errors, message)

    def test_help_lists_every_required_column(self):
        text = comparison.build_parser().format_help()
        for name in comparison.TABLES:
            for column in comparison.KEYS[name] + comparison.LABELS[name]:
                self.assertIn(column, text)
        self.assertIn("write yourself", text)
        for column in results.RUN_COLUMNS + results.FAMILY_COLUMNS + results.RUN_FLAGS:
            self.assertIn(column, results.INSPECT_HELP)

    def cohort(self, name, runs, families, encoding="utf-8"):
        directory = self.write_tables(name, dict(RUNS=runs, FAMILIES=families), encoding)
        (directory / "SUMMARY.json").write_text('{"snapshot_id": "SYNTHETIC"}')
        return directory

    def test_inspect_counts(self):
        case = dict(catalog_index="1", source_id="SYNTHETIC", family="delayed")
        run, family = dict(case, seed="1"), dict(case, quality_label="good")
        flags = [dict(run, products_valid="1", numerical_targets_met="yes"),
                 dict(run, seed="2", products_valid="TRUE", numerical_targets_met="no")]
        status, text, _ = self.call("inspect", self.cohort("ok", flags, [family], "utf-8-sig"))
        counts = json.loads(text)
        self.assertEqual((status, counts["runs"], counts["hosts"], counts["valid_products"],
                          counts["numerical_targets_met"]), (0, 2, 1, 2, 1))
        self.assertEqual(counts["family_quality"], dict(good=1))
        # An absent column is unknown, not a count of zero.
        absent = CohortResults.open(self.cohort("absent", [run], [family])).overview()
        self.assertIsNone(absent["valid_products"])

    def test_inspect_mistakes(self):
        case = dict(catalog_index="1", source_id="SYNTHETIC", family="delayed")
        run = dict(case, seed="1")
        for name, runs, families, message in (
                ("label", [run], [dict(case, family_quality="good")],
                 "FAMILIES.csv: missing column quality_label"),
                ("twice", [run, run], [dict(case, quality_label="good")], "more than one row"),
                ("flag", [dict(run, products_valid="ok")], [dict(case, quality_label="good")],
                 "column products_valid: 'ok'")):
            status, _, errors = self.call("inspect", self.cohort(name, runs, families))
            self.assertEqual((status, len(errors.splitlines())), (2, 1))
            self.assertRegex(errors, message)
        status, _, errors = self.call("inspect", self.folder / "nowhere")
        self.assertEqual(status, 2)
        self.assertRegex(errors, "SUMMARY.json: No such file")


if __name__ == "__main__":
    unittest.main()
