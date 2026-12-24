# Tables of many hosts

`hostsfh inspect` and `hostsfh compare` read summary tables that **you** write for a sample of fits, one
row per host, family and seed. Nothing in the package writes these tables for you. `hostsfh inspect --help` and
`hostsfh compare --help` list every column.

```bash
hostsfh inspect my-sample
hostsfh compare --old sample-v1 --new sample-v2 --manifest hosts.json --out comparison
```

`inspect` counts products, targets reached and quality labels, and drops no row. A count is `null` when
the table lacks its column.

`compare` joins two versions of the same sample by host, family and seed, and writes the differences.
Scores of held-out bands are compared only when the bands, their order, their units and their measured
values are the same. If a delay-time distribution changed between the versions, both values are kept, the
difference is left empty and the reason is written down. Missing results stay missing; they do not become zero.

A smaller error bar is not an improvement. Compare the predictions of held-out bands, and the numbers
you need in the end.
