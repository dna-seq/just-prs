# An observed score distribution for rs334

This one-term identity model counts copies of A at GRCh38 11:5227002 T>A. A reader that
only checks for a Catalog binding or an analytic reference will miss its distribution.
The local model in `model_terms.csv` and its outcome in `meta.csv` share the handle
`rs334_dosage` with the rows in `score_references.csv`.

From the repository root, with the compiler pinned to the same release as the spec, run

```bash
uv run just-dna-compiler compile reference_examples/rs334_dosage /tmp/rm681-dosage --strict
```

Read `score_references.parquet` in authored order. The mean and population SD have null
`level`. The median is zero copies and the 99.9th percentile is one copy. Both quantiles
carry their probability in `level`. All four rows describe the same pooled cohort, so
`ancestry` is blank.

## Reproducing the numbers

The placement comes from the rs334 row in `pathogenic_clinvar/resolution.csv`. The statistics
are calculated here from the published gnomAD v4.1 joint counts recorded in
`assets/gnomad_v4.1_variant_payload.json` under `data.sickle.joint`. The payload identifies
this allele as `11-5227002-T-A`. The other alternate alleles at rs334 do not count toward
this score. Only the spec directory is needed to compile.

For this diploid locus, let N = AN / 2 and H = the alternate homozygote count.
The counts for two, one and zero copies are H, AC − 2H and N − AC + H. The mean is
AC / N and the population SD is √((AC + 2H) / N − mean²). Each quantile is the first
dosage whose cumulative fraction reaches its level. These are observed frequencies.
No Hardy–Weinberg assumption or clinical interpretation enters the example.

## What the example exposed

The complete module compiles under `--strict`. When the corpus test adds an extra cell to
the sole term, validation rejects the row. Before 0.14.2 both modes then also issued
`meta_selector_matches_nothing` for the outcome, although with the term unread the compiler
cannot establish that the selector is wrong. Since 0.14.2 the selector check withholds there,
as it already did for selectors over the other tables (RM565, RM681).
