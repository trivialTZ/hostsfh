"""Are the errors honest? A test of the whole chain with SYNTHETIC galaxies of known history.

Every galaxy is drawn at random, gets noisy photometry, and is fitted with ``hostsfh fit`` at its
default settings. Then the truth is ranked among the posterior draws: rank = posterior
probability below the true value. If the chain is right, ranks are uniform between 0 and 1, so
that 68 per cent of the truths lie inside the 68 per cent intervals (Talts et al. 2018,
arXiv:1804.06788). There are three tests, which differ in how a galaxy gets into the sample:

``galaxies``
    drawn from the prior of the fit, without regard to supernovae.
``hosts``
    chosen because a supernova was seen: probability = prior x supernova rate. The fit still uses
    the ordinary prior, as for any real host.
``faint_hosts``
    as ``hosts``, but only those that look fainter than the faintest galaxy of the largest mass
    in the prior (10^13 Msun). Otherwise most hosts lie next to that limit, because the rate is
    proportional to the mass, and the limit rather than the data removes the old, heavy histories.
    A cut on the observed flux must not change the answer.

In each galaxy one supernova explodes, with a delay drawn from the galaxy's true delay
distribution. Its rank in the predicted distribution must be uniform for the right average:
"host" for ``galaxies`` and "event" for the other two.

The truth does not use the code under test: parameters, star-formation history and fluxes come
from ``hostsfh._numpy_model`` (the fit uses JAX), rate and delay from the formulas below.

    python calibration.py prepare BUNDLES                                 # needs BAGPIPES
    python calibration.py run BUNDLES PARTS --test hosts --count 300      # about a minute each
    python calibration.py run BUNDLES PARTS --test hosts --count 300 --task 7 --tasks 50
    python calibration.py combine PARTS results/SYNTHETIC_calibration     # .csv and .json

Galaxy number i of a test is always the same one, whatever the number of tasks. A repeated ``run``
skips the galaxies that are done. To see what a setting of the fit is worth, add for example
``--fit-options "--n-shell 1"``.
"""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from scipy.stats import kstest

from hostsfh import _numpy_model as reference
from hostsfh import convolve, preset

DTD = preset("maoz-graur-2017")
YOUNG_GYR = .5
MAX_DRAWS = 20000       # A fit has about 100 000 posterior rows; their histories fill gigabytes.
FAMILIES, REDSHIFTS = ("delayed", "continuity4"), (.03, .1, .3)
# Bands and relative error. The second set leaves real ambiguity between age, dust and metals.
PHOTOMETRY = {"tenband": ("nuv u g r i z J H K W1".split(), .03),
              "sixband": ("u g r i z H".split(), .05)}
TESTS = {"galaxies": "tenband", "hosts": "sixband", "faint_hosts": "sixband"}
QUANTITIES = ("log_mass", "av", "log_metallicity", "mean_age", "median_delay", "young_fraction")


def prepare(out):
    """Write the bundles; their fluxes are placeholders that :func:`run` replaces."""
    from hostsfh.prepare import prepare_bundle
    filters = Path(__file__).resolve().parents[1]/"examples/prepare_photometry/filters"
    for name, (bands, error) in PHOTOMETRY.items():
        for redshift in REDSHIFTS:
            photometry = out/f"SYNTHETIC_{name}_z{redshift}.json"
            photometry.parent.mkdir(parents=True, exist_ok=True)
            # The error is a fraction of the model flux in the fit and in the noise drawn here. An
            # error in microJy derived from the true flux would tell the fit what that flux is.
            photometry.write_text(json.dumps(dict(
                host="SYNTHETIC galaxy", redshift=redshift, ebv_mw=.03, systematic_fraction=error,
                bands=[dict(band=b, filter_file=str(filters/f"SYNTHETIC_{b}.dat"), flux_ujy=100.,
                            error=1e-6) for b in bands])))
            for family in FAMILIES:
                prepare_bundle(photometry, out/f"{name}_{family}_z{redshift}", family=family)


class Galaxies:
    """Draws SYNTHETIC galaxies and supernovae for one bundle."""

    def __init__(self, bundle):
        from hostsfh.backends.jax.array_bundle import check_context, load_tree
        self.bundle, self.context = bundle, load_tree(bundle/"context.npz")
        self.family = check_context(self.context)["family"]
        self.names = json.loads((bundle/"MODEL.json").read_text())["sampled_parameter_order"]
        self.mass, self.av, self.metallicity = (
            next(i for i, name in enumerate(self.names) if name.endswith(end))
            for end in ("massformed", "Av", "metallicity"))
        with np.load(bundle/"history_grid.npz") as grid:
            self.cells = np.flatnonzero(grid["age_width_years"] > 0)
            lower, upper = (grid[f"age_{side}_Gyr"][self.cells] for side in ("lower", "upper"))
        self.lower, self.upper = lower, upper
        # Integral of t**-p over each age cell, per Gyr of its width: supernova rate per Msun.
        k = 1-DTD.power
        self.start = np.minimum(np.maximum(lower, DTD.min_delay_gyr), upper)
        self.rate = (upper**k-self.start**k)/k/(upper-lower)
        self.young = ((np.clip(YOUNG_GYR, self.start, upper)**k-self.start**k)/k/(upper-lower))
        self.flux_limit = None

    def formed_mass(self, theta):
        return reference.formed_mass(theta, self.context["sed"], self.family)[self.cells]

    def flux(self, theta):
        return reference.zone_light(theta, self.context["sed"], self.family)["photometry"]

    def noise(self, flux, rng):
        """Errors drawn from the covariance that the likelihood assumes for this model flux."""
        block = self.context["likelihood"]["photometry"]
        extra = block["absolute"]**2+(block["fraction"]*flux)**2
        return np.linalg.cholesky(block["covariance"]+np.diag(extra)) @ rng.normal(size=len(flux))

    def draw(self, test, rng):
        """True parameters and observed fluxes of one galaxy."""
        prior = self.context["prior"]
        low, high = prior["physical_bounds"][self.mass]
        if test == "faint_hosts" and self.flux_limit is None:
            heavy = np.random.default_rng(0).uniform(size=(1000, len(self.names)))
            heavy[:, self.mass] = 1
            self.flux_limit = min(self.flux(reference.theta_from_cube(row, prior))[-1]
                                  for row in heavy)
        while True:
            theta = reference.theta_from_cube(rng.uniform(size=len(self.names)), prior)
            if test != "galaxies":
                # prior x rate = (uniform in log mass) x mass x (rate per Msun of this history).
                # The first two make the mass itself uniform; the third is a rejection step.
                theta[self.mass] = np.log10(rng.uniform(10**low, 10**high))
                mass = self.formed_mass(theta)
                if rng.uniform()*self.rate.max() > mass @ self.rate/mass.sum():
                    continue
            flux = self.flux(theta)
            observed = flux+self.noise(flux, rng)
            if test != "faint_hosts" or observed[-1] < self.flux_limit:
                return theta, observed

    def supernova(self, theta, rng):
        """A delay (Gyr) from the true delay distribution of this galaxy."""
        share = np.cumsum(self.formed_mass(theta)*self.rate)
        cell = np.searchsorted(share, rng.uniform()*share[-1])
        k, a, b = 1-DTD.power, self.start[cell], self.upper[cell]
        return (a**k+rng.uniform()*(b**k-a**k))**(1/k)

    def truth(self, theta):
        """True values in the order of QUANTITIES."""
        mass = self.formed_mass(theta)
        rate = np.cumsum(mass*self.rate)
        k, half = 1-DTD.power, .5*rate[-1]
        cell = np.searchsorted(rate, half)
        a, b = self.start[cell], self.upper[cell]
        part = 1-(rate[cell]-half)/(mass[cell]*self.rate[cell])
        return np.array([theta[self.mass], theta[self.av], np.log10(theta[self.metallicity]),
                         mass @ (self.lower+self.upper)/2/mass.sum(),
                         (a**k+part*(b**k-a**k))**(1/k), mass @ self.young/rate[-1]])

    def write_bundle(self, observed, out):
        """Copy of the bundle with new data, and new likelihoods for its 32 check rows."""
        from hostsfh.backends.jax.array_bundle import save_tree
        photometry = dict(self.context["likelihood"]["photometry"], observed=observed)
        context = dict(self.context, likelihood=dict(self.context["likelihood"],
                                                     photometry=photometry))
        out.mkdir()
        save_tree(out/"context.npz", context)
        for name in ("MODEL.json", "REFERENCE.json", "history_grid.npz"):
            shutil.copyfile(self.bundle/name, out/name)
        with np.load(self.bundle/"native_probes.npz") as rows:
            cube, theta = rows["cube"], rows["theta"]
        total = [reference.evaluate(row, context, self.family)["total"] for row in theta]
        np.savez(out/"native_probes.npz", cube=cube, theta=theta, total=total)


def fit(folder, seed, options):
    """Run ``hostsfh fit``; return its result line, parameter rows and star-formation histories."""
    from hostsfh.inference import load_fit_sfh, sampling
    from hostsfh.inference.load import _pick_rows, open_fit, read_posterior
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        code = sampling.main(["--bundle", str(folder/"bundle"), "--out", str(folder/"fit"),
                              "--seed", str(seed), "--quiet", *options])
    result = json.loads(text.getvalue().splitlines()[-1])
    if code not in (0, 3):
        raise RuntimeError(f"hostsfh fit stopped with exit code {code}: {result}")
    theta, log_weight, _ = read_posterior(open_fit(folder/"fit"))
    rows, _ = _pick_rows(log_weight, MAX_DRAWS)      # the rows that load_fit_sfh returns
    return result, theta[rows], load_fit_sfh(folder/"fit", max_draws=MAX_DRAWS)


def evaluate(galaxies, test, number, options):
    """Draw, fit and rank one galaxy; returns one row of the results."""
    rng = np.random.default_rng([list(TESTS).index(test), number])
    theta, observed = galaxies.draw(test, rng)
    delay, truth = galaxies.supernova(theta, rng), galaxies.truth(theta)
    # Ties: in a galaxy younger than 0.5 Gyr the young fraction is exactly 1, in every draw.
    ties = rng.uniform(size=len(QUANTITIES))
    with tempfile.TemporaryDirectory(dir=options.scratch) as folder:
        galaxies.write_bundle(observed, Path(folder)/"bundle")
        result, draws, sfh = fit(Path(folder), number, options.fit_options.split())
    # With the true delay as an edge, the first bin is the cumulative probability at that delay.
    kernels = convolve(sfh, delay_edges_gyr=[DTD.min_delay_gyr, delay, 20.], dtds=[DTD])
    each = kernels.per_draw(young_gyr=YOUNG_GYR)
    mass = sfh.formed_mass[:, 0]
    values = np.column_stack((
        draws[:, galaxies.mass], draws[:, galaxies.av], np.log10(draws[:, galaxies.metallicity]),
        mass @ (sfh.age_lower_gyr+sfh.age_upper_gyr)/2/mass.sum(axis=1),
        each["median_delay_gyr"][:, 0, 0], each["young_fraction"][:, 0, 0]))
    weight = dict(host=np.exp(sfh.log_weight))
    weight["event"] = weight["host"]*kernels.relative_event_weight[:, 0, 0]
    row = dict(test=test, number=number, family=galaxies.family, bundle=galaxies.bundle.name,
               delay_gyr=delay)
    for name, value in zip(QUANTITIES, truth):
        row[f"true_{name}"] = value
    for average, w in weight.items():
        w = w/w.sum()
        summary = kernels.summary(conditioning=average)[0]
        row[f"{average}_delay_rank"] = kernels.mean(conditioning=average)[0, 0, 0]
        row[f"{average}_young_fraction"] = summary["young_fraction"]
        row[f"{average}_ess"] = summary["ess"]
        for name, column, true, share in zip(QUANTITIES, values.T, truth, ties):
            same = np.isclose(column, true, rtol=0, atol=1e-9)
            row[f"{average}_rank_{name}"] = w @ ((column < true) & ~same)+share*(w @ same)
            row[f"{average}_sd_{name}"] = np.sqrt(w @ (column-w @ column)**2)
    return dict(row, targets_reached=int(result["targets_reached"]),
                likelihood_calls=result["n_like"], fit_seconds=result["sampling_seconds"])


def run(options):
    """Fit the galaxies of one task, one line of JSON each."""
    bundles = sorted(options.bundles.glob(f"{TESTS[options.test]}_*/"))
    if not bundles:
        raise SystemExit(f"{options.bundles} has no bundles {TESTS[options.test]}_*")
    options.out.mkdir(parents=True, exist_ok=True)
    part = options.out/f"SYNTHETIC_{options.test}_{options.task}of{options.tasks}.jsonl"
    done = {json.loads(line)["number"] for line in part.open()} if part.exists() else set()
    loaded = {}
    for number in range(options.task, options.count, options.tasks):
        if number in done:
            continue
        bundle = bundles[number % len(bundles)]
        if bundle not in loaded:
            loaded[bundle] = Galaxies(bundle)
        row = evaluate(loaded[bundle], options.test, number, options)
        with part.open("a") as file:
            file.write(json.dumps(row)+"\n")


def uniformity(rank):
    """Coverage of the central intervals, with binomial errors, and a Kolmogorov-Smirnov test."""
    n = len(rank)
    out = dict(n=n, mean_rank=np.mean(rank), ks_p=kstest(rank, "uniform").pvalue,
               histogram=np.histogram(rank, 10, (0, 1))[0].tolist())
    for level in (.68, .95):
        inside = np.mean(np.abs(rank-.5) < level/2)
        out.update({f"in_{level:.0%}": inside, f"in_{level:.0%}_error": (level*(1-level)/n)**.5})
    return out


def reliability(predicted, delay, true, bins=4):
    """Predicted fraction of supernovae with short delays against the fraction that had one.

    ``seen`` counts the one supernova per galaxy; its binomial error is the one expected if the
    predictions are right. ``true`` is the mean of the true fractions of the same galaxies, which
    has no counting noise: a sharper test of the same prediction.
    """
    young = delay < YOUNG_GYR

    def compare(rows):
        p, seen, n = predicted[rows], young[rows].mean(), len(rows)
        return dict(n=n, predicted=p.mean(), seen=seen, seen_error=np.sum(p*(1-p))**.5/n,
                    true=true[rows].mean(), true_error=np.std(true[rows]-p)/n**.5)
    order = np.argsort(predicted)
    return dict(all=compare(order), bins=[
        compare(rows) for rows in np.array_split(order, min(bins, len(order)))])


def combine(parts, out):
    """Write OUT.csv, one line per galaxy, and OUT.json with the tables."""
    rows = [json.loads(line) for part in sorted(parts.glob("SYNTHETIC_*.jsonl"))
            for line in part.open()]
    rows.sort(key=lambda row: (row["test"], row["number"]))
    summary = dict(note="SYNTHETIC galaxies only; made by validation/calibration.py", tests={})
    for test in TESTS:
        for family in (*FAMILIES, "both"):
            mine = [r for r in rows if r["test"] == test and family in (r["family"], "both")]
            if not mine:
                continue
            data = {key: np.array([row[key] for row in mine]) for key in mine[0]}
            table = dict(n=len(mine), unfinished=int(np.sum(data["targets_reached"] == 0)),
                         median_fit_seconds=np.median(data["fit_seconds"]),
                         median_likelihood_calls=np.median(data["likelihood_calls"]))
            for average in ("host", "event"):
                table[average] = dict(
                    delay=uniformity(data[f"{average}_delay_rank"]),
                    young_supernovae=reliability(data[f"{average}_young_fraction"],
                                                 data["delay_gyr"], data["true_young_fraction"]),
                    # Error of a typical fit relative to the spread of the sample: 1 = no
                    # information, and then uniform ranks prove little.
                    galaxy={name: dict(uniformity(data[f"{average}_rank_{name}"]), relative_error=(
                        np.median(data[f"{average}_sd_{name}"])/np.std(data[f"true_{name}"])))
                        for name in QUANTITIES})
            summary["tests"].setdefault(test, {})[family] = table
    out.parent.mkdir(parents=True, exist_ok=True)
    rounded = json.loads(json.dumps(summary, default=float),
                         parse_float=lambda x: float(f"{float(x):.4g}"))
    out.with_suffix(".json").write_text(json.dumps(rounded)+"\n")
    columns = [name for name in rows[0] if "_sd_" not in name]
    with out.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([f"{row[name]:.4g}" if isinstance(row[name], float) else row[name]
                          for name in columns] for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="make the bundles").add_argument("out", type=Path)
    command = commands.add_parser("run", help="draw and fit galaxies")
    command.add_argument("bundles", type=Path)
    command.add_argument("out", type=Path, help="folder for the results of all tasks")
    command.add_argument("--test", choices=TESTS, required=True)
    command.add_argument("--count", type=int, default=200, help="galaxies in all tasks together")
    command.add_argument("--task", type=int, default=0)
    command.add_argument("--tasks", type=int, default=1)
    command.add_argument("--scratch", help="folder for temporary files, 50 MB")
    command.add_argument("--fit-options", default="", metavar="TEXT",
                         help="options of 'hostsfh fit' in quotes, for example \"--workers 0\"")
    command = commands.add_parser("combine", help="make the tables")
    command.add_argument("parts", type=Path)
    command.add_argument("out", type=Path, help="name of the results, without ending")
    options = parser.parse_args()
    if options.command == "prepare":
        prepare(options.out)
    elif options.command == "run":
        run(options)
    else:
        combine(options.parts, options.out)


if __name__ == "__main__":
    main()
