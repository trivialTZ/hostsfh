"""Command-line entry points with no scheduler or network side effects."""
import argparse
import json
import sys

from . import __version__


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    # Pass through complete argument lists to the maintained optional adapters.
    if args and args[0] in {"fit", "export", "compare"}:
        name = args.pop(0)
        if name == "fit":
            from .inference.sampling import main as execute
        elif name == "export":
            from .inference.export import main as execute
        else:
            from .comparison import main as execute
        try:
            return execute(args)
        except ModuleNotFoundError as error:
            if error.name in {"jax", "nautilus", "h5py"}:
                raise SystemExit("Optional inference dependency missing. Install '.[inference]' "
                                 "from the package source; see docs/inference.md for GPU setup.") from error
            raise
    parser = argparse.ArgumentParser(description="Host SFHs, SN Ia event kernels, and saved result inspection")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Summarize existing cohort CSV/JSON products")
    inspect.add_argument("directory")
    events = commands.add_parser("events", help="Convolve a formed-mass SFH NPZ with declared DTDs")
    events.add_argument("input")
    events.add_argument("--config", required=True, help="JSON with delay_edges_gyr, dtds and conditioning")
    events.add_argument("--out", required=True)
    for name, helptext in (("fit", "Sample a prepared numeric host context (optional inference)"),
                           ("export", "Export packaged sampler SFHs and event products"),
                           ("compare", "Compare existing old/new compact prediction tables")):
        commands.add_parser(name, help=helptext)
    parsed = parser.parse_args(args)
    if parsed.command == "inspect":
        from .results import CohortResults
        print(json.dumps(CohortResults.open(parsed.directory).overview(), indent=2))
    elif parsed.command == "events":
        from pathlib import Path
        from .events import PowerLawDTD, convolve
        from .io import load_sfh, save_kernels
        config = json.loads(Path(parsed.config).read_text())
        sfh = load_sfh(parsed.input)
        if config.get("add_global", False):
            sfh = sfh.with_global()
        result = convolve(sfh, delay_edges_gyr=config["delay_edges_gyr"],
                          dtds=[PowerLawDTD(**d) for d in config["dtds"]])
        print(json.dumps(save_kernels(parsed.out, result, conditioning=config["conditioning"],
                                     source=parsed.input), indent=2))
