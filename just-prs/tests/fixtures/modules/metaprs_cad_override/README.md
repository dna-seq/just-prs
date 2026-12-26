# A bound metaPRS with one replacement

A reader that uses PGS002262 unchanged will miss this edit. The original
[metaPRS example](../metaprs_cad/README.md) carries two separate models. Here the
`pgs.csv` binding and the one row in `model_terms.csv` **share the handle**
`metaprs_cad_catalog`, so the row replaces a term in the bound model.

From the repository root, with the compiler pinned to the same release as the spec, run

```bash
uv run just-dna-compiler compile reference_examples/metaprs_cad_override /tmp/rm681-override --strict
```

The entire spec travels in this directory. It needs no download. Compare the two parquets
at rs10757274 (GRCh38 chromosome 9, position 22096056).

| File | Counted allele | Coefficient |
| --- | --- | --- |
| `catalog_score_terms.parquet` | G | 0.171 |
| `model_terms.parquet` | G | 0.1712 |

Count each copy of G once at the replacement weight. The compiler reports one alteration
and zero redundant overrides. In `manifest.json`, compare `scoring.bound_models.metaprs_cad_catalog`
with the original example. The Catalog `scoring_digest` stays the same, the `effective_signature`
changes and `catalog_identical` is false.

The complete Catalog base, its digest pin, the placement and the source terms come from
`metaprs_cad`. The replacement comes from its transcription of Table S3 of Lu et al.
(2022, PMID 35195259). The two sources differ in precision. This fixture uses that difference
to test replay and makes no claim about which precision the paper intended.
