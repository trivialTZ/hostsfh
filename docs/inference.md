# Optional inference backend

This alpha includes the real two-zone discrete JAX likelihood, the native
Nautilus adapter, and the all-row streaming SFH/event exporter. It requires
an already prepared native context; see [Inputs](inputs.md).

Offline tests cover the callbacks and file formats. The installed GPU path
has not yet been run end to end on a real galaxy in this packaged form. The
same numerical backend was used in earlier research fits; that is supporting
provenance, not a performance or accuracy certification of this package.

## Environment

```bash
python -m pip install '.[inference]'
```

Use **Python 3.12 or newer** for this extra; JAX 0.11.2 does not support
Python 3.11. The NumPy/SciPy core remains usable on Python 3.11.
[JAX package metadata](https://pypi.org/project/jax/0.11.2/).

This pins the research adapter to JAX 0.11.2 and Nautilus 1.0.6. The base JAX
installation alone does not provide an NVIDIA GPU runtime. Follow the
[official JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for your machine. One tested NVIDIA V100 environment used CUDA 12 and
`nvidia-cudnn-cu12==9.10.2.21`; cuDNN 9.27 failed on those V100s. That is a
single environment observation, not a universal cluster recipe.

The sampler enables FP64. Both SFH populations are represented explicitly:
`delayed` has 12 sampled parameters and `continuity4` has 14, including two
shared kinematic parameters. It retains the native prior and likelihood.

## Fit a prepared host

Usage example:

```bash
hostsfh fit \
  --context prepared/context.npz \
  --model prepared/MODEL.json \
  --reference prepared/REFERENCE.json \
  --native-probes prepared/native_probes.npz \
  --family delayed --seed 11 \
  --n-live 256 --n-eff 1000 --maxcalls 2500000 --timeout 900 \
  --require-gpu --out results/host_delayed_seed1
```

Use separate output directories for each host, model and seed. A fresh run
checks 32 saved native evaluations before sampling. Sampling keeps the
original weighted posterior and writes `config.json`, `status.json`,
`checkpoint.hdf5`, and `posterior.npz` when posterior rows exist.

`--resume` resumes that same target in the same directory. Time/call budgets
are cumulative, including work discarded during checkpoint rollback. A run
that reaches its cap can still export available products with a numerical
warning. This is not a reason to restart it with a fresh budget.

## Export

```bash
hostsfh export \
  --posterior results/host_delayed_seed1/posterior.npz \
  --status results/host_delayed_seed1/status.json \
  --context prepared/context.npz \
  --model prepared/MODEL.json \
  --reference prepared/REFERENCE.json \
  --history-grid prepared/history_grid.npz \
  --event-axes prepared/EVENT_AXES.npz \
  --family delayed --out results/host_delayed_seed1/products
```

The exporter processes all weighted rows in bounded blocks. Native parameters
and weights remain available to reconstruct histories; summary curves alone
are not the joint posterior. It writes SFH/physical moments, inner/outer/global
dual-DTD event moments, held predictions, covariance and timing metadata.

The exporter accepts only sampling output from this packaged backend.
Results produced by other pipelines should be read with `CohortResults`
rather than passed to the exporter.

## Batch operation

The library launches no SSH connection or scheduler command. A batch job can
run hosts serially inside each allocated GPU worker, retaining one output
directory per case. Keep completed, partial and unstarted cases distinct.
Assign every case to one cluster; migration applies only to confirmed
unstarted work. Scheduler allocation hours, actual CPU time, sampler time,
compilation and export time are separate quantities.

The budgets in the example above are illustrative operational settings,
not universal defaults for every galaxy or a guarantee of convergence.
