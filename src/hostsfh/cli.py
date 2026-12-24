"""The ``hostsfh`` command."""
import argparse
import difflib
import importlib
import json
import os
from pathlib import Path
import shlex
import sys
import textwrap
import warnings

from . import __version__
from ._errors import UserError

# These commands have their own option parser: main(argv) -> exit status or None.
_DELEGATED = {
    "prepare": ("hostsfh.prepare", "make the input folder of 'fit' from photometry (needs "
                                   "BAGPIPES)"),
    "fit": ("hostsfh.inference.sampling", "sample the star-formation history of a prepared "
                                          "galaxy (needs JAX)"),
    "export": ("hostsfh.inference.export", "histories and delay distributions of a finished fit "
                                           "(needs JAX)"),
    "compare": ("hostsfh.comparison", "for tables that you write yourself: differences between "
                                      "two versions"),
}
_INFERENCE = ('python -m pip install "hostsfh[inference] @ '
              'git+https://github.com/trivialTZ/hostsfh" (Python 3.12 or newer)')
_INSTALL = {"jax": _INFERENCE, "jaxlib": _INFERENCE, "nautilus": _INFERENCE, "h5py": _INFERENCE,
            "bagpipes": "python -m pip install bagpipes"}

CONFIG_KEYS = ("delay_edges_gyr", "dtds", "conditioning", "add_global")
_CONFIG_HELP = """\
CONFIG is a JSON file with these keys, for example:

  {
    "delay_edges_gyr": [0.04, 0.1, 0.5, 1, 3, 6, 13],
    "dtds": [{"preset": "maoz-graur-2017"},
             {"power": 1.34, "min_delay_gyr": 0.1, "name": "steep"}],
    "conditioning": "event",
    "add_global": false
  }

delay_edges_gyr  edges of the output bins in Gyr
dtds             list of delay-time distributions: t**-power from min_delay_gyr on
                 (a published slope of -1.07 is "power": 1.07, without the sign),
                 or a published fit by name:
                 {presets}
conditioning     "event": the galaxy is in the sample because a supernova was
                 seen in it, and its history was fitted like that of any galaxy.
                 "host": the galaxy was chosen without regard to supernovae
add_global       optional; true adds the sum of all zones as the zone "global"
"""


def main(argv=None):
    """Run ``hostsfh`` with the given arguments and return the exit status.

    0 means done, 2 a mistake in the input, 130 stopped by Ctrl-C; ``hostsfh fit``
    has more values.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    debug = "--debug" in args
    args = [arg for arg in args if arg != "--debug"]
    command = args[0] if args else ""
    try:
        if command in _DELEGATED:
            status = importlib.import_module(_DELEGATED[command][0]).main(args[1:])
        else:
            options = _parser().parse_args(args)
            with warnings.catch_warnings():
                warnings.showwarning = _short_warning(command)
                status = options.run(options)
        if sys.stdout is not None:  # Closed by "hostsfh ... >&-".
            sys.stdout.flush()
        return int(status or 0)
    except KeyboardInterrupt as error:
        print(f"hostsfh {command}: {str(error) or 'stopped by Ctrl-C'}", file=sys.stderr)
        return 130  # As shells report a program that was stopped by this signal.
    except BrokenPipeError:
        # The reader of a pipe is gone, e.g. "hostsfh events ... | head -3".
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except ModuleNotFoundError as error:
        package = (error.name or "").partition(".")[0]
        if debug or package not in _INSTALL:
            raise
        return _fail(command, f"the package {package!r} is not installed. Install it with: "
                              f"{_INSTALL[package]}")
    except (ValueError, OSError) as error:
        if debug:
            raise
        return _fail(command, _message(error))


def _parser():
    from .dtds import presets
    from .results import INSPECT_HELP
    parser = argparse.ArgumentParser(
        prog="hostsfh", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Star-formation histories of galaxies and the delay times of their Type Ia\n"
                    "supernovae.",
        epilog="'hostsfh COMMAND --help' explains one command. --debug after any command shows\n"
               "the Python traceback of an error. Exit status: 0 done, 2 wrong input, 1\n"
               "an internal error, 130 stopped by Ctrl-C; 'hostsfh fit --help' lists more for\n"
               "that command.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name, run, text, **options):
        command = commands.add_parser(name, help=text, description=text[0].upper() + text[1:] + ".",
                                      formatter_class=argparse.RawDescriptionHelpFormatter,
                                      **options)
        command.set_defaults(run=run)
        return command

    demo = add("demo", _demo, "write two synthetic galaxies and show their delay times")
    demo.add_argument("--out", required=True, metavar="DIR", help="new folder")
    names = textwrap.fill(", ".join(presets()), 60, break_on_hyphens=False)
    events = add("events", _events, "delay times of supernovae from a star-formation history",
                 epilog=_CONFIG_HELP.replace("{presets}", names.replace("\n", "\n" + 17 * " ")))
    events.add_argument("input", metavar="SFH.npz",
                        help="history file written by hostsfh.io.save_sfh")
    events.add_argument("--config", required=True, help="JSON file, see below")
    events.add_argument("--out", required=True, metavar="DIR",
                        help="new folder for KERNELS.npz and METADATA.json")
    events.add_argument("--json", action="store_true",
                        help="print METADATA.json instead of the table")
    events.add_argument("--on-undefined", choices=("raise", "nan"), default="raise",
                        help="what to do with a zone without supernovae: stop (raise, the "
                             "default), or leave it empty and keep the others (nan)")
    for name in ("prepare", "fit", "export"):
        commands.add_parser(name, help=_DELEGATED[name][1])
    inspect = add("inspect", _inspect, "for tables that you write yourself: count your fits",
                  epilog=INSPECT_HELP)
    inspect.add_argument("directory", metavar="DIR",
                         help="folder with RUNS.csv, FAMILIES.csv and SUMMARY.json")
    commands.add_parser("compare", help=_DELEGATED["compare"][1])
    return parser


def _events(options):
    from .events import convolve
    from .io import load_sfh, save_kernels
    if os.path.lexists(options.out):
        raise FileExistsError(f"{options.out} exists; choose a new name or remove it first")
    config = read_events_config(options.config)
    sfh = load_sfh(options.input)
    if config["add_global"]:
        sfh = sfh.with_global()
    kernels = convolve(sfh, delay_edges_gyr=config["delay_edges_gyr"], dtds=config["dtds"])
    meta = save_kernels(options.out, kernels, conditioning=config["conditioning"],
                        source=options.input, on_undefined=options.on_undefined)
    if options.json:
        print(json.dumps(meta, indent=2))
        return
    print(events_table(meta["summary"], meta["host_id"], len(sfh.log_weight),
                       config["delay_edges_gyr"]))
    print(f"\nWritten to {options.out}: METADATA.json (these numbers and more), KERNELS.npz (the "
          "delay bins\nof every draw).")


def _demo(options):
    from .demo import CONFIG, write_demo
    from .events import convolve
    from .io import load_sfh
    paths = write_demo(options.out)
    config = Path(options.out) / "events.json"
    print("SYNTHETIC data: two invented galaxies that formed the same stellar mass. No real "
          "galaxy\nis involved.\n")
    dtds = read_events_config(config)["dtds"]
    for path in paths:
        sfh = load_sfh(path)
        kernels = convolve(sfh, delay_edges_gyr=CONFIG["delay_edges_gyr"], dtds=dtds)
        rows = kernels.summary(conditioning=CONFIG["conditioning"])
        print(events_table(rows, sfh.host_id, len(sfh.log_weight), CONFIG["delay_edges_gyr"],
                           legend=path == paths[-1]) + "\n")
    print(f"Written to {options.out}: {', '.join(p.name for p in paths)}, events.json.\n"
          "\"conditioning\": \"event\" in events.json is the choice for a galaxy in which a "
          "supernova was\nseen; 'hostsfh events --help' explains it. Get the same numbers from the "
          "files:\n")
    for path in paths:
        result = Path(options.out) / path.stem.removeprefix("SYNTHETIC_").removesuffix("_sfh")
        print("  " + shlex.join(["hostsfh", "events", str(path), "--config", str(config),
                                 "--out", str(result)]))


def _inspect(options):
    from .results import CohortResults
    print(json.dumps(CohortResults.open(options.directory).overview(), indent=2))


def read_events_config(path, *, conditioning_required=True):
    """Read and check the JSON file of ``hostsfh events``.

    Returns a dictionary with ``delay_edges_gyr`` (list of numbers), ``dtds`` (list
    of DTD objects), ``conditioning`` ("event", "host", or None if absent and not
    required) and ``add_global`` (bool). Raises :class:`UserError` with the name of
    the file and the key.
    """
    from .dtds import dtd_from_dict
    from .events import CONDITIONINGS
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except ValueError as error:  # Not JSON, or not text at all.
        raise UserError(f"{path} is not a JSON file: {error}") from error
    if not isinstance(config, dict):
        raise UserError(f"{path} must hold one JSON object with the keys {', '.join(CONFIG_KEYS)}")
    for key in config:
        if key not in CONFIG_KEYS:
            close = difflib.get_close_matches(key, CONFIG_KEYS, 1)
            raise UserError(f"{path}: unknown key {key!r}"
                            + (f", did you mean {close[0]!r}?" if close else "")
                            + f" The keys are {', '.join(CONFIG_KEYS)}.")
    required = CONFIG_KEYS[:3] if conditioning_required else CONFIG_KEYS[:2]
    missing = [key for key in required if key not in config]
    if missing:
        raise UserError(f"{path}: missing key {', '.join(missing)}. 'hostsfh events --help' shows "
                        "an example.")
    edges = config["delay_edges_gyr"]
    if (not isinstance(edges, list) or len(edges) < 2
            or not all(type(x) in (int, float) for x in edges)):
        raise UserError(f"{path}: delay_edges_gyr must be a list of two or more numbers in Gyr, "
                        f"got {json.dumps(edges)[:80]}")
    if max(edges) > 100:
        raise UserError(f"{path}: delay_edges_gyr goes up to {max(edges):g}. The unit is Gyr "
                        "(40 Myr = 0.04).")
    if not isinstance(config["dtds"], list) or not config["dtds"]:
        raise UserError(f"{path}: dtds must be a list with one or more objects, for example "
                        '[{"preset": "maoz-graur-2017"}]')
    dtds = []
    for index, value in enumerate(config["dtds"]):
        try:
            dtds.append(dtd_from_dict(value))
        except ValueError as error:
            raise UserError(f"{path}: dtds[{index}]: {error}") from error
    conditioning = config.get("conditioning")
    if conditioning not in CONDITIONINGS and (conditioning is not None or conditioning_required):
        raise UserError(f"{path}: conditioning must be \"event\" (the galaxy was selected by its "
                        "supernova) or \"host\" (it was not), got "
                        f"{json.dumps(conditioning)[:80]}")
    add_global = config.get("add_global", False)
    if not isinstance(add_global, bool):
        raise UserError(f"{path}: add_global must be true or false without quotes, got "
                        f"{json.dumps(add_global)[:80]}")
    return dict(delay_edges_gyr=edges, dtds=dtds, conditioning=conditioning,
                add_global=add_global)


def events_table(summary, host_id, draws, delay_edges_gyr, *, legend=True):
    """Text table of :meth:`hostsfh.EventKernels.summary` with the default ``probs``.

    ``draws`` is the number of posterior draws; the effective number printed beside
    it is the smallest one of the rows.
    """
    from .events import draw_count
    average = {"event": "a galaxy selected by its supernova",
               "host": "a galaxy selected without regard to supernovae"}
    first = summary[0]
    young = f"< {first['young_gyr']:g} Gyr"
    rows = [("zone", "DTD", "median", "its error", "16-84% of SNe", young, "off grid")]
    for row in summary:
        rows.append((row["zone"], row["dtd"], _gyr(row["median_delay_gyr"]),
                     _range(row["median_delay_gyr_draws"]), _range(row["delay_quantiles_gyr"]),
                     _percent(row["young_fraction"]), _percent(row["outside_grid_fraction"])))
    widths = [max(len(row[k]) for row in rows) for k in range(len(rows[0]))]
    ess = [row["ess"] for row in summary if _gyr(row["ess"]) != "undefined"]
    effective = draw_count(min(ess)) if ess else "undefined"
    lines = [f"{host_id or 'galaxy'}: delay times in Gyr, for {average[first['conditioning']]}",
             f"{draws} posterior draws, effective number {effective}", ""]
    for row in rows:
        cells = [cell.ljust(width) if k < 2 else cell.rjust(width)
                 for k, (cell, width) in enumerate(zip(row, widths))]
        lines.append("  ".join(cells).rstrip())
    if legend:
        lines += ["", "median         half of the supernovae explode sooner than this",
                  "its error      how well the median is known: its 16-84% range over the "
                  "posterior draws",
                  "16-84% of SNe  delays of the middle 68% of the supernovae",
                  f"{young:13s}  share of the supernovae with a shorter delay",
                  "off grid       share with a delay outside delay_edges_gyr; the other columns "
                  "include them"]
    for row in summary:
        for group in row["bins_sharing_one_age_cell"]:
            low, high = delay_edges_gyr[group[0]], delay_edges_gyr[group[-1] + 1]
            note = (f"note: the {len(group)} bins from {low:g} to {high:g} Gyr lie in one age cell "
                    "of the history. How the\n      supernovae divide among them comes from the "
                    "DTD alone.")
            if note not in lines:
                lines.append(note)
    return "\n".join(lines)


def _gyr(value):
    return "undefined" if value is None or value != value else f"{value:.2f}"


def _range(values):
    if _gyr(values[0]) == "undefined":
        return "undefined"
    return f"{values[0]:.2f}-{values[-1]:.2f}"


def _percent(value):
    return "undefined" if value is None or value != value else f"{100 * value:.1f}%"


def _short_warning(command):
    def show(message, category, filename, lineno, file=None, line=None):
        print(f"hostsfh {command}: warning: {message}", file=sys.stderr)
    return show


def _fail(command, text):
    print(f"hostsfh {command}: error: {' '.join(text.split())}", file=sys.stderr)
    return 2


def _message(error):
    if isinstance(error, OSError) and error.filename is not None:
        return f"{error.filename}: {error.strerror}"
    return str(error) or type(error).__name__
