# Reading results and quality

```python
from hostsfh.results import CohortResults

results = CohortResults.open("cohort-summary")
print(results.overview())
all_runs = results.runs
all_families = results.families
held_rows = results.table("HELD")
```

```bash
hostsfh inspect cohort-summary
hostsfh compare --old old-summary --new corrected-summary \
  --manifest selected-hosts.json --out paired-comparison
```

The reader accepts a compact CSV/JSON cohort format: `SUMMARY.json`,
`RUNS.csv` and `FAMILIES.csv`. `RUNS.csv`
retains one original host/family/seed per row. `FAMILIES.csv` retains each
host/family assessment. The reader reports the snapshot it read, does not
open remote paths, and does not contact a scheduler. It keeps unknown columns
so measurement evidence and survey-specific annotations remain available.

## Independent quality dimensions

| Dimension | Readout | What it does not establish |
|---|---|---|
| Product availability | `products_valid`, completion/stop fields | Convergence or physical correctness |
| Numerical targets | ESS, budget stop, `numerical_targets_met` | Clean photometry or a complete SFH family |
| Replication | two-seed flags, `family_quality` | Calibrated posterior coverage |
| Measurement conditions | contamination, PS1 quality, foreground and aperture notes | A numeric pass does not clear these warnings |
| Prediction | held order, conditional score, residuals | Empty blocks are not validation |

Existing family labels include `conditional_use`, `seed_inconsistent`,
`numerical_target_unmet`, and unavailable/pending states. The package does not
choose a preferred family, pool seeds, or drop problematic objects. Downstream
work must state how these conditions enter its inference or sensitivity study.

## Old/new comparisons

The comparer joins original catalog index, host ID, family and seed. Its
manifest declares `hosts` (each with `catalog_index`, `source_id`, and
`cases` keyed by family), `families`, `seeds`, and `target_revision`.
Each input table directory contains `PHYSICAL.csv`, `EVENT_FUNCTIONALS.csv`,
`HELD.csv`, and `HELD_COVARIANCE.csv` in the existing exporter format.

Held scores are compared only for identical ordering, flux units and observed
values. A repeated block score on five band rows is still one score. Missing
new products remain missing, not a zero change. DTD changes are reported as
incompatible rather than mixed into an apparent gain. Measurement conditions
are carried alongside the numerical labels.

Smaller SFH intervals alone are not evidence of improvement. Examine paired
held predictions and scientific downstream quantities, retaining family/seed
structure and the measurement assumptions.
