# Sample genetic ancestry

## What changed with just-vcf

`just_vcf.ancestry` now owns panel construction, projection, neighbour voting,
mixture estimation, uncertainty and consensus. `just_prs.ancestry_adapter` converts
normalized genotypes to a `Loaded` with the wheel's `CALLS`, `FACETS` and `BLOCKS`
schemas. It maps the answers to the existing `AncestryInference` and
`AncestryConsensus` fields. `PRSCatalog` still downloads panels, lifts coordinates,
checks ancestry coherence and produces the compact `SampleAncestry` for each PRS.

A neighbour vote gives the share of nearby reference samples in each group.
A mixture fits the projected sample to group centroids. These two readings use
the same sites and the same people. Multiplying them used to overstate support
for the leading group. just-vcf pools them as one witness and also pools panels
unless their reference samples are known to be disjoint. The default 1000G
and HGDP+1kGP panels overlap. Their four readings contribute to one mean after
mapping labels to continental groups. `methods` still lists the readings.
`posterior` and `confidence` now report relative support, not calibrated
probabilities. Single-panel confidence remains the leading vote fraction.
The library can estimate jackknife errors, which the existing PRS models omit.

### Measured on the public genomes

On 2026-12-16 we compared the old reader and ancestry code against the new
reader and just-vcf 0.1.0, using the same locally staged GRCh38 panels and
the PASS / unfiltered normalization profile. Both samples remained EUR.
The nearest cohorts and vote fractions were unchanged on both panels.

| Sample | 1000G nearest cohort | HGDP+1kGP nearest cohort | Previous EUR consensus | New EUR support |
|---|---|---|---:|---:|
| Anton | CEU (0.75) | CEU (0.90) | 1.0000 | 0.9825 |
| Livia | IBS (0.65) | TSI (0.60) | 1.0000 | 0.9695 |

Cohorts describe proximity in the reference data. They do not establish
nationality. Publication uses 1000G alone and records `1000g-knn-v2`.
Republishing the sample table is a separate operation.

The separate raw VCF check includes filtered records. Both readers gave
EUR with vote fraction 1.00 on 1000G. They used the same 52,756 of 53,526
sites for Anton and 53,112 of 53,526 for Livia. DeepVariant `RefCall` rows
do not change the facet's variant-only absence semantics.

## Reading panel sites

A present diploid call contributes the count of the panel's effect allele.
For a WGS call the record must describe the panel's allele pair in either
orientation. A matching homozygous genotype alone cannot establish this.
The adapter recognizes arrays by their `ref=alt` homozygotes, which count
as zero or two. Compact WGS frames can have exactly the same columns. A missing or partial call stays unknown, as do incompatible alleles
and ambiguous duplicate records. A missing row in a variant-only WGS
sample can support reference dosage zero (`weak_reference`) if the sample
carries SNVs. Untyped array positions remain unknown. The gVCF adapter
does not extend a block start across its interval. Absent sites stay unknown.
Coverage counts sites used, including sites read as reference by absence.
Below the panel coverage floor the call is `UNKNOWN`.

**A file that leaves out its reference calls gets no call** (2026-12-29). When a file's gaps are unknown (a gVCF, or
any `<*>` record), only its written sites are read. If it wrote the sites where the person differs from the reference
and dropped the rest, those sites can cover over half of the panel and still be a tilted sample. In a complete genome
43.5 to 50.1% of the called sites of the 1000G panel are homozygous reference (all 3,202 people); below 40% the call is
`UNKNOWN`. What a tilted file costs: just-vcf's lead measured 11 of 56 real people in the wrong broad group on the
1000G panel and 7 on HGDP+1kGP. Among 78 people of the 1000G panel itself, each left out of the vote, no broad group
changed, but wrong fine cohorts rose from 26 to 37%; that test is lenient, since they helped build the panel. A
variant-only whole genome is not affected: its gaps are read as reference. Arrays are exempt. Privé joins a consensus
only when some panel answered; its own command (`--mode prive`) has no such check until just-vcf's fix.

## Panels and portability

Dagster runs PLINK2 for LD pruning at build time and calls
`just_vcf.ancestry.build_pca_panel` for PCA and leave-one-out validation.
Runtime inference uses `just-vcf[ancestry]` without PLINK2. The catalog
pulls each bundle from `just-dna-seq/pgs-catalog/data/ancestry` into
`<cache>/ancestry`. `load_pca_panel` reads the existing three files.

- `ancestry_model_<panel>_<build>.parquet` holds sites and loadings.
- `ancestry_refpcs_<panel>_<build>.parquet` holds reference PCs and labels.
- `ancestry_model_<panel>_<build>_meta.json` records dimensions, singular values, neighbour count and validation.

The default panels use GRCh38. The catalog lifts GRCh37 positions first.
The optional Privé reference and AADR Human Origins panel use GRCh37 and
are built locally with `just_vcf.ancestry.build_prive_reference` and
`build_aadr_panel`. Their data licensing remains separate.

## Reading results

Use `PRSCatalog.infer_ancestry` for one panel, `infer_ancestry_consensus`
for pooled support, and `infer_sample_ancestry` for the summary. Resolution
`population` keeps the nearest cohort in `fine_population` and its
panel-native group in `superpopulation`, including HGDP's `MID` and `CSA`.
The continental mapping applies to consensus. The summary obtains its broad
result separately and uses the finest available panel for the cohort.
For closely related groups the leading cohort can vary with panel
composition. Read the distribution alongside the leading label.

## The coherence verdict

`catalog.assess_ancestry_coherence(pgs_id, ancestry)` accepts a panel result
or a super-population code. A missing or unknown sample label yields
`unknown`. The catalog checks whether a percentile distribution is available
for that group (`panel_mismatch`) and whether the development cohort has a
different dominant group or less than 25% representation (`dev_mismatch`).
The remaining verdicts are `both` and `coherent`. These warnings leave the
score unchanged.

## Sources

- FRAPOSA — <https://github.com/PGScatalog/fraposa_pgsc>
- PGS Catalog calculator, genetic ancestry — <https://pgsc-calc.readthedocs.io/en/latest/explanation/geneticancestry.html>
- PGS Catalog reference resources — <https://ftp.ebi.ac.uk/pub/databases/spot/pgs/resources/> · <https://pgsc-calc.readthedocs.io/en/latest/how-to/database.html>
- PCA vs admixture proportions — <https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0040115>
- peddy — <https://github.com/brentp/peddy> · somalier (MIT) — <https://github.com/brentp/somalier>

> Backlogged engines (sgkit, fastmixture, ADMIXTURE/RFMix) and their licenses are catalogued in
> `docs/features_backlog.md`.
