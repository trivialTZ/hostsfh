"""The ``hostsfh`` command as a user runs it: new processes, real files. SYNTHETIC data, offline."""
import contextlib
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from hostsfh import PowerLawDTD, SFHPosterior
from hostsfh.cli import main, read_events_config
from hostsfh.demo import CONFIG, synthetic_host
from hostsfh.io import load_kernels, load_sfh, save_sfh

ROOT = Path(__file__).parents[1]
EDGES = [0.04, 0.1, 0.5, 1., 3., 6., 13.]


class Command(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_command(self, *arguments):
        """Run ``hostsfh`` in the test folder and return the finished process."""
        return subprocess.run([sys.executable, "-m", "hostsfh", *map(str, arguments)],
                              cwd=self.folder, capture_output=True, text=True, timeout=60)

    def assert_user_error(self, result, command, *words):
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(len(result.stderr.splitlines()), 1, result.stderr)
        self.assertTrue(result.stderr.startswith(f"hostsfh {command}: error: "), result.stderr)
        for word in words:
            self.assertIn(word, result.stderr)

    def write(self, name, value):
        (self.folder / name).write_text(value if isinstance(value, str) else json.dumps(value))


class Demo(Command):
    def test_printed_commands_reproduce_the_printed_numbers(self):
        result = self.run_command("demo", "--out", "my demo")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertIn("SYNTHETIC", result.stdout.splitlines()[0])
        commands = [shlex.split(line) for line in result.stdout.splitlines()
                    if line.startswith("  hostsfh events ")]
        self.assertEqual(len(commands), 2)
        rows = [line for line in result.stdout.splitlines() if "maoz-graur-2017" in line]
        for command, row in zip(commands, rows):
            again = self.run_command(*command[1:])
            self.assertEqual((again.returncode, again.stderr), (0, ""))
            self.assertIn(row, again.stdout)
        medians = [float(row.split()[2]) for row in rows]
        self.assertGreater(medians[0], 8.)
        self.assertLess(medians[1], 1.)
        self.assert_user_error(self.run_command("demo", "--out", "my demo"), "demo",
                               "my demo exists")

    def test_example_script_is_the_same_command(self):
        result = subprocess.run([sys.executable, str(ROOT / "examples" / "synthetic_sfh.py"),
                                 "--out", "example"], cwd=self.folder, capture_output=True,
                                text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sorted(path.name for path in (self.folder / "example").iterdir()),
                         ["SYNTHETIC_passive_sfh.npz", "SYNTHETIC_star_forming_sfh.npz",
                          "events.json"])

    def test_histories_are_labelled_and_resolved(self):
        for kind in ("passive", "star_forming"):
            sfh = synthetic_host(kind, draws=50)
            self.assertIn("SYNTHETIC", sfh.host_id)
            np.testing.assert_allclose(sfh.formed_mass.sum(axis=2), 1e10, rtol=1e-12)
            # Every output bin holds several age cells, so its content comes from the galaxy.
            for low, high in zip(CONFIG["delay_edges_gyr"], CONFIG["delay_edges_gyr"][1:]):
                inside = (sfh.age_lower_gyr < high) & (sfh.age_upper_gyr > low)
                self.assertGreater(inside.sum(), 2)
        self.assertEqual(CONFIG["conditioning"], "event")


class Events(Command):
    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(5)
        cells = np.append(0., np.geomspace(.03, 12.5, 25))
        self.sfh = SFHPosterior(rng.exponential(1e9, (30, 2, 25)), cells[:-1], cells[1:],
                                rng.normal(0., .3, 30), ("inner", "outer"), "SYNTHETIC_1")
        save_sfh(self.folder / "sfh.npz", self.sfh)
        self.config = dict(delay_edges_gyr=EDGES, conditioning="event", add_global=True,
                           dtds=[dict(power=1.07, min_delay_gyr=.04), dict(preset="chen-2021")])

    def events(self, *options, config=None, sfh="sfh.npz", out="out"):
        self.write("events.json", self.config if config is None else config)
        return self.run_command("events", sfh, "--config", "events.json", "--out", out, *options)

    def test_table_and_json_hold_the_same_numbers(self):
        table = self.events()
        self.assertEqual((table.returncode, table.stderr), (0, ""))
        self.assertIn("SYNTHETIC_1: delay times in Gyr, for a galaxy selected by its supernova\n",
                      table.stdout)
        rows = re.findall(r"^(inner|outer|global)  .*$", table.stdout, re.M)
        self.assertEqual(rows, ["inner", "inner", "outer", "outer", "global", "global"])
        result = self.events("--json", out="out2")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        meta = json.loads(result.stdout)
        self.assertEqual(meta, json.loads((self.folder / "out2" / "METADATA.json").read_text()))
        self.assertEqual(meta["zones"], ["inner", "outer", "global"])
        smallest = min(row["ess"] for row in meta["summary"])
        self.assertIn(f"\n30 posterior draws, effective number {smallest:.0f}\n", table.stdout)
        for row in meta["summary"]:
            draws, single = row["median_delay_gyr_draws"], row["delay_quantiles_gyr"]
            cells = [row["zone"], row["dtd"], f"{row['median_delay_gyr']:.2f}",
                     f"{draws[0]:.2f}-{draws[2]:.2f}", f"{single[0]:.2f}-{single[2]:.2f}",
                     f"{100 * row['young_fraction']:.1f}%",
                     f"{100 * row['outside_grid_fraction']:.1f}%"]
            self.assertRegex(table.stdout, re.compile(
                "^" + " +".join(map(re.escape, cells)) + "$", re.M))
        kernels = load_kernels(self.folder / "out", load_sfh(self.folder / "sfh.npz").with_global())
        self.assertAlmostEqual(kernels.summary(conditioning="event")[0]["median_delay_gyr"],
                               meta["summary"][0]["median_delay_gyr"], places=12)

    def test_a_posterior_that_rests_on_one_draw_is_not_reported_as_precise(self):
        log_weight = np.full(500, -40.)
        log_weight[250] = 0.
        save_sfh(self.folder / "one.npz",
                 replace(synthetic_host("star_forming", draws=500), log_weight=log_weight))
        result = self.events(sfh="one.npz", config=dict(self.config, add_global=False))
        self.assertEqual(result.returncode, 0)
        self.assertIn("\n500 posterior draws, effective number 1.0\n", result.stdout)
        self.assertRegex(result.stderr, "^hostsfh events: warning: the effective number of "
                                        "posterior draws is only 1.0 of 500, so .*\n$")

    def test_mistakes_in_the_config_name_the_key(self):
        def changed(**values):
            return {**self.config, **values}

        without = {key: value for key, value in self.config.items() if key != "conditioning"}
        for config, words in (
                ("{not json", ["events.json is not a JSON file"]),
                ("[1, 2]", ["one JSON object"]),
                (without, ["missing key conditioning"]),
                (dict(without, conditionning="event"), ["'conditionning'", "did you mean "
                                                        "'conditioning'"]),
                (changed(add_globl=True), ["'add_globl'", "did you mean 'add_global'"]),
                (changed(delay_unit="Myr"), ["'delay_unit'", "delay_edges_gyr, dtds"]),
                (changed(add_global="false"), ["add_global must be true or false", '"false"']),
                (changed(conditioning="host-galaxy"), ["conditioning must be", "host-galaxy"]),
                (changed(dtds=dict(power=1., min_delay_gyr=.04)), ["dtds must be a list"]),
                (changed(dtds=[dict(power=1., floor=.04)]), ["dtds[0]", "'floor'",
                                                             "'min_delay_gyr'"]),
                (changed(dtds=[dict(power=1., min_delay_gyr=40.)]), ["dtds[0]", "40 Myr = 0.04"]),
                (changed(dtds=[dict(power=-1.07, min_delay_gyr=.04)]),
                 ["events.json: dtds[0]: power is -1.07", "is written power=1.07"]),
                (changed(delay_edges_gyr=[40., 100., 13000.]), ["delay_edges_gyr", "13000", "Gyr"]),
                (changed(delay_edges_gyr=["0.04", "1"]), ["list of two or more numbers"]),
                (changed(delay_edges_gyr=[1., .5]), ["delay_edges_gyr", "increasing"])):
            with self.subTest(words[0]):
                self.assert_user_error(self.events(config=config), "events", *words)
        self.assertFalse((self.folder / "out").exists())

    def test_wrong_files(self):
        self.assert_user_error(self.events(sfh="absent.npz"), "events", "absent.npz")
        self.assert_user_error(self.events(sfh="events.json"), "events", "events.json",
                               "not an NPZ file written by hostsfh.io.save_sfh")
        np.savez(self.folder / "other.npz", a=1.)
        self.assert_user_error(self.events(sfh="other.npz"), "events", "other.npz", "formed_mass")
        result = self.run_command("events", "sfh.npz", "--config", "absent.json", "--out", "out")
        self.assert_user_error(result, "events", "absent.json: No such file")
        (self.folder / "taken").mkdir()
        # Reported before anything is read.
        self.assert_user_error(self.events(sfh="absent.npz", out="taken"), "events",
                               "taken exists; choose a new name")

    def test_zone_without_supernovae(self):
        mass = self.sfh.formed_mass.copy()
        mass[7, 1] = 0.
        save_sfh(self.folder / "gap.npz",
                 SFHPosterior(mass, self.sfh.age_lower_gyr, self.sfh.age_upper_gyr,
                              self.sfh.log_weight, self.sfh.zones))
        config = dict(self.config, conditioning="host")
        self.assert_user_error(self.events(config=config, sfh="gap.npz"), "events", "'outer'",
                               "1 of 30 draws", "draw 7")
        result = self.events("--on-undefined", "nan", config=config, sfh="gap.npz")
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertRegex(result.stdout, r"(?m)^outer .* undefined +undefined ")
        self.assertRegex(result.stdout, r"(?m)^global .* \d+\.\d\d ")

    def test_narrow_grid_warns_on_stderr_and_json_stays_clean(self):
        result = self.events("--json", config=dict(self.config, delay_edges_gyr=[1., 2., 3.]))
        self.assertEqual(result.returncode, 0)
        self.assertGreater(json.loads(result.stdout)["summary"][0]["outside_grid_fraction"], .3)
        self.assertRegex(result.stderr, r"^hostsfh events: warning: \d+ per cent of the events")
        self.assertNotIn(".py", result.stderr)

    def test_bins_inside_one_age_cell_are_pointed_out(self):
        save_sfh(self.folder / "coarse.npz",
                 SFHPosterior(np.ones((2, 1, 2)), [0., 1.], [1., 12.], [0., 0.]))
        result = self.events(sfh="coarse.npz", config=dict(self.config, add_global=False))
        self.assertIn("the 3 bins from 0.04 to 1 Gyr lie in one age cell", result.stdout)

    def test_reader_of_a_pipe_may_stop_early(self):
        self.write("events.json", self.config)
        process = subprocess.Popen([sys.executable, "-m", "hostsfh", "events", "sfh.npz",
                                    "--config", "events.json", "--out", "out", "--json"],
                                   cwd=self.folder, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        process.stdout.close()
        errors = process.stderr.read()
        process.stderr.close()
        self.assertEqual((process.wait(timeout=60), errors), (1, b""))
        self.assertTrue((self.folder / "out" / "METADATA.json").exists())

    @unittest.skipIf(os.name != "posix", "needs a POSIX shell")
    def test_closed_output(self):
        self.write("events.json", self.config)
        command = shlex.join([sys.executable, "-m", "hostsfh", "events", "sfh.npz", "--config",
                              "events.json", "--out", "out"])
        result = subprocess.run(command + " >&-", shell=True, cwd=self.folder, text=True,
                                stderr=subprocess.PIPE, timeout=60)
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertTrue((self.folder / "out" / "METADATA.json").exists())

    @unittest.skipIf(os.name != "posix" or os.geteuid() == 0, "needs a folder without permission")
    def test_read_only_folder(self):
        (self.folder / "locked").mkdir(mode=0o555)
        self.assert_user_error(self.events(out="locked/x"), "events", "locked/x: cannot be written",
                               "locked is read-only")

    def test_debug_shows_the_traceback(self):
        result = self.events("--debug", sfh="absent.npz")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Traceback", result.stderr)

    def test_config_reader_for_other_commands(self):
        path = self.folder / "events.json"
        self.write("events.json", dict(delay_edges_gyr=[.04, 1], dtds=[dict(power=1,
                                                                          min_delay_gyr=.04)]))
        config = read_events_config(path, conditioning_required=False)
        self.assertEqual(config, dict(delay_edges_gyr=[.04, 1], dtds=[PowerLawDTD(1., .04)],
                                      conditioning=None, add_global=False))
        with self.assertRaisesRegex(ValueError, "missing key conditioning"):
            read_events_config(path)


class Dispatch(unittest.TestCase):
    """Commands that live in other modules, without starting them."""

    def call(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                status = main(list(arguments))
            except SystemExit as stop:
                status = stop.code
        return status, out.getvalue(), err.getvalue()

    def test_help_names_the_command_and_explains_every_option(self):
        for command in ("demo", "events", "inspect", "compare"):
            with self.subTest(command):
                status, out, _ = self.call(command, "--help")
                self.assertEqual(status, 0)
                self.assertTrue(out.startswith(f"usage: hostsfh {command} "), out[:60])
        status, out, _ = self.call("--help")
        self.assertEqual(re.findall(r"(?m)^    (\w+) +\S", out),
                         ["demo", "events", "prepare", "fit", "export", "inspect", "compare"])
        self.assertEqual(re.findall(r"(?m)^    (\w+) +for tables that you write yourself", out),
                         ["inspect", "compare"])
        self.assertIn('a published slope of -1.07 is "power": 1.07', self.call("events", "-h")[1])
        self.assertEqual(self.call()[0], 2)
        self.assertEqual(self.call("evnts")[0], 2)

    def test_exit_status_of_a_command_is_passed_on(self):
        for returned, status in ((None, 0), (0, 0), (3, 3)):
            module = SimpleNamespace(main=mock.Mock(return_value=returned))
            with mock.patch("importlib.import_module", return_value=module):
                self.assertEqual(self.call("fit", "--seed", "1", "--debug")[0], status)
            module.main.assert_called_once_with(["--seed", "1"])

    def test_ctrl_c_is_one_line_for_every_command(self):
        for message, text in (((), "stopped by Ctrl-C"), (("the state is saved in x",),
                                                          "the state is saved in x")):
            module = SimpleNamespace(main=mock.Mock(side_effect=KeyboardInterrupt(*message)))
            for command in ("prepare", "fit", "export", "compare"):
                with mock.patch("importlib.import_module", return_value=module):
                    self.assertEqual(self.call(command), (130, "", f"hostsfh {command}: {text}\n"))
        for command, target in ((("demo", "--out", "x"), "hostsfh.demo.write_demo"),
                                (("events", "x", "--config", "x", "--out", "/nowhere/x"),
                                 "hostsfh.cli.read_events_config"),
                                (("inspect", "x"), "hostsfh.results.CohortResults.open")):
            with mock.patch(target, side_effect=KeyboardInterrupt):
                self.assertEqual(self.call(*command),
                                 (130, "", f"hostsfh {command[0]}: stopped by Ctrl-C\n"))

    def test_missing_optional_package_says_what_to_install(self):
        error = ModuleNotFoundError("No module named 'jax'", name="jax")
        with mock.patch("importlib.import_module", side_effect=error):
            status, _, text = self.call("fit")
        self.assertEqual(status, 2)
        self.assertRegex(text, r"^hostsfh fit: error: the package 'jax' is not installed.*"
                               r"pip install .hostsfh\[inference\]")

    def test_errors_inside_the_package_are_not_reported_as_user_mistakes(self):
        module = SimpleNamespace(main=mock.Mock(side_effect=KeyError("internal")))
        with (mock.patch("importlib.import_module", return_value=module),
              self.assertRaises(KeyError)):
            self.call("export")


if __name__ == "__main__":
    unittest.main()
