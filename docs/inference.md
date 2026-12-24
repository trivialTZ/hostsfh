# Fitting

The fitter finds the star-formation histories that agree with the photometry of a galaxy. It needs
Python 3.12 or newer and two more packages:

```bash
python -m pip install "hostsfh[inference,prepare] @ git+https://github.com/trivialTZ/hostsfh"
```

`inference` brings JAX and the sampler Nautilus, `prepare` brings BAGPIPES (250 MB) for its stellar
templates.

## Three commands, and a check

```bash
hostsfh prepare photometry.json --family delayed --out bundle      # templates, filters, prior, data
hostsfh fit --bundle bundle --seed 1 --out fit                     # posterior draws
hostsfh export --fit fit --events events.json --out products       # histories and delay times
```

The check is a second `hostsfh fit` with another seed; see [below](#has-it-converged).
[From photometry](prepare.md) describes the input file and the model, and
[`events.json`](inputs.md#files-and-the-command-line) is the same as for `hostsfh events`.

A one-zone fit to photometry takes about a minute on a laptop and a two-zone fit a few minutes. With
spectra, count on 7 to 30 minutes on 8 cores. A GPU is not needed: it
makes the likelihood faster, but most of the time goes into the sampler, which runs on the CPU in four
worker processes (`--workers`).

## What comes out

`hostsfh fit` writes a folder with `posterior.npz` (parameters, log weights and likelihoods),
`status.json` (what happened), `config.json` (the settings) and `checkpoint.hdf5`. Progress goes to
the error stream; the last line on standard output is JSON for scripts.

| Exit code | Meaning |
|---|---|
| 0 | The targets were reached |
| 3 | Stopped early. A posterior was written, but do not use it as a result |
| 4 | Stopped without a posterior |
| 2 | Wrong command or input |
| 1 | Crash |
| 130 | Stopped by Ctrl-C; continue with `--resume` |

**Look at the line `best model` first.** It says how well the best model matches the photometry:

```text
best model: chi-square 3.3 for 10 bands; worst band H, 1.4 sigma above the model
```

If no model fits, `prepare`, `fit` and `export` warn and name the worst band; the exit code stays 0. The
usual cause is a wrong unit, magnitude system, filter file or redshift. No warning is not a proof: in the
example galaxy a zero point that is wrong by 0.10 mag in one optical band is absorbed by age and dust. A
second warning appears if the posterior piles up at a limit of the prior where hardly any galaxy lies.

`hostsfh export` prints the delay times and writes them to `SUMMARY.json`, for **both**
[averages](methods.md#two-averages), with mass, metallicity, dust and mean age of every zone. The arrays
beside it hold every posterior row; `hostsfh export --help` lists the files. In Python:

```python
from hostsfh.inference import load_fit_sfh

sfh = load_fit_sfh("fit")          # an SFHPosterior: use it like any other history
```

You can move or copy the folders. The fit remembers its input by content, and the export computes
the likelihood of every row again before it writes anything.

## Stop and resume

`--timeout` (seconds) and `--maxcalls` count all attempts of a fit together. A fit that ran out of time
goes on with

```bash
hostsfh fit --out fit --resume --timeout 7200
```

All other settings are read from the folder. Ctrl-C is safe: at most the last seconds are lost.
Resume also takes a finished fit further: to a larger effective sample size (`--n-eff`) or to more points per
shell (`--n-shell`).

## Has it converged?

The sampler, [Nautilus](https://nautilus-sampler.readthedocs.io), divides the prior into shells around
the best region. Two settings decide whether it finds everything, and neither problem shows in the
effective sample size:

- `--n-live`, default 1000. With few live points it can miss a solution. In our tests with two-zone models
  256 points gave error bars several per cent too narrow, and now and then the wrong solution, although a
  second seed agreed.
- `--n-shell`, default 4000: the least number of points in every shell. Nautilus itself is content with
  one and sends points where it has already found something, so thin tails are lost. With one point per
  shell, 95 per cent intervals of `continuity4` fits held the truth in only about 90 per cent of our
  synthetic test cases; see [Validation](validation.md#are-the-error-bars-honest).

For a result that matters:

1. Run a second seed. The numbers should agree to about a tenth of their error.
2. Run once with `--n-live 2000`. `log_evidence` in the JSON line should agree to about 0.1. If it rises,
   the first fit had missed something.
3. Prepare and fit the other family too: `hostsfh prepare photometry.json --family continuity4 --out bundle2`,
   then `hostsfh fit --bundle bundle2`. If the answers differ, the difference is not in the
   data but in the assumed form of the history.
4. Leave out a band (`hostsfh prepare --held-band NAME`). `export` prints its measured and its predicted
   flux.

A large effective sample size alone proves none of this.

## Speed

Time for a batch of 128 model evaluations of a two-zone model with a spectrum:

| | version 0.1 | version 0.2 |
|---|---|---|
| 1 CPU core | 85 s | 0.20 s |
| 8 CPU cores | 11 to 13 s | 0.04 s |
| NVIDIA V100 | 0.0045 s | 0.0025 s |

The export of 20,000 posterior rows went from 17 minutes to 14 seconds on 8 cores. Fit and export of two
galaxies with two zones and a spectrum, with the settings of version 0.1, went from 65 and 53 minutes
to under 3. The numbers are the same; see [Validation](validation.md#the-likelihood). The new defaults spend
some of the gain on a better posterior.

Four workers make a fit 1.5 times as fast as none; more workers, more networks or more than 8 cores
change little. On a cluster, give each fit 4 to 8 cores and run different galaxies as separate jobs.

## GPU

Install JAX for your machine first, following its
[guide](https://docs.jax.dev/en/latest/installation.html). `--require-gpu` stops the fit if none is found.
JAX needs the package cuDNN to start on an NVIDIA card and falls back to the CPU without it. Any recent version
will do: the likelihood contains no convolution any more, and the restriction of `hostsfh` 0.1 to an old cuDNN
on V100 cards is gone.

## Spectra

The likelihood accepts spectra, with a free calibration polynomial and noise scale and a common velocity
and dispersion of the stars. No command makes that input yet. The format is described in
`hostsfh.backends.jax.array_bundle` ([API](api.md)), and `hostsfh.synthetic.write_bundle` writes a small SYNTHETIC
example with spectra that you can fit and export.
