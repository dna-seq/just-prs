# Module consumer plan: just-dna-format's model modules in just-prs

**Status:** triaged 2026-12-24 by the lead seat (winternewt's side), from twelve items just-dna-format's seats sent
on 2026-12-14/15, read against `main` at 7e2446c. **Decided 2026-12-24 by winternewt: just-prs becomes the module
consumer** ("A: 1"), through an opt-in strict mode; the default scoring stays as it is. Items A1 to A7 are taken and
built in order, A1 first. Anton's side has not weighed in yet.

just-dna-format 0.12 (developed in [just-dna-compiler](https://github.com/dna-seq/just-dna-compiler)) adds modules that
carry polygenic and multi-SNP models: one row per coefficient, outcome rows, published reference statistics per
cohort, and a binding of a PGS Catalog score to a local model with authored overrides. just-prs reads no module today,
so nothing breaks; the items say where a module consumer would not meet the format's contract.

**Why one library:** just-prs already holds every matching rule a module scorer needs (allele-aware matching, strand
flips, karyotype, restoration scopes). A second scorer in another project would re-learn them and drift. The strict
mode is a second *mode* inside just-prs, beside the default engines, not a second project; just-dna-lite keeps
depending on just-prs and gets it from there.

## A. The strict module path (decided 2026-12-24: built, A1 first)

The engines' default stays as `CLAUDE.md` documents it ("Regular VCF vs gVCF scoring semantics"). Each item below is
taken only as an opt-in strict mode, never as a change of the default.

| # | Item | Where it stands on `main` | Verdict |
|---|---|---|---|
| A1 (1) | Present-only scoring; no MAF fill, no LD proxy; a no-call or allele mismatch stays missing | `compute_array_prs(ld_proxy=True, maf_fill=True)` by default; engines default `maf_fill=False` | Done in 8e938f0 (just-prs main, unreleased): `ScoringContract.STRICT` on both engines, `compute_prs_batch`, `PRSCatalog.compute_prs` / `compute_prs_batch`, `compute_array_prs` and `prs compute --strict`. `maf_fill=True` raises, `compute_array_prs` also refuses `ld_proxy=True` and scores the array's own calls with no restoration; an allele mismatch stays missing even inside a callable set; with no callable set strict equals `plink_present_only`. The catalog never answers a strict call from a precomputed public result. Limit: the callable set is collected into memory before DuckDB registers it (fine for module-sized sets; a genome-wide set would want a parquet read inside the join) |
| A2 (2) | Hom-ref fill from the scoring file's `reference_allele` in variant-only mode with restoration off | Documented default behaviour (variant-only VCF: an absent locus with a known REF is hom-ref) | Done in 8e938f0 (just-prs main, unreleased): under strict only a caller-supplied position set (`Path` / `pl.DataFrame` as `reference_restoration`) is callability; the set gates the hom-ref per row, also for a row with its own `reference_allele`. `True` (whole genome) or a `Chip` raises: a declaration is not evidence |
| A3 (3) | `variants_matched` counts assumed hom-ref and MAF-filled loci | Still so; the parts are already split (`variants_observed`, `variants_assumed_hom_ref`, `variants_maf_filled`) | Done in 8e938f0 (just-prs main, unreleased): new `variants_callable_reference`; under strict `variants_assumed_hom_ref` is 0 and `variants_matched` / weight-mass coverage count observed calls plus callable reference only. Until A4, a partial strict score (coverage below 1) carries no theoretical mean/SD/percentile and `enrich_prs_result` gives it no reference percentile. `PRSResult.scoring_contract` names the contract; default counts unchanged |
| A4 (5) | Theoretical mean/SD sums every row with a frequency, matched or not (`_scoring_theoretical_stats`) | Still so | Take for the strict mode (matched terms only). Also check whether the default path ever pairs a partial score with full-score theoretical stats; if it does, that is a defect of its own |
| A5 (6) | A bound model marked `catalog_identical: false` scores from the module's terms, never the Catalog file or a precomputed public result, and inherits no Catalog calibration or risk | `resolve_official_prs` has no notion of a module binding | Take: the strict mode never calls `resolve_official_prs` for such a model |
| A6 (7) | A multinomial evaluator (intercepts, a reference class, softmax) for IrisPlex-style models | Does not exist | Take as a new evaluator; design after A1 |
| A7 (8) | Empirical quantile brackets (ties, open tails) instead of a normal CDF; an externally published mean/SD is labelled `theoretical` | `percentile_full` uses `_norm_cdf` everywhere; the passed mean/SD path sets `method = "theoretical"`. Published curves carry p5..p95, not per-person scores | Take: a distinct method name for published statistics; brackets from the quantiles a module publishes |

## B. Fixes that stand either way

| # | Item | Where it stands on `main` | Verdict and state |
|---|---|---|---|
| B1 (4) | No EUR default; no `sorted(avail)[0]` fallback; withhold a percentile on unknown or mismatched ancestry | Ancestry is autodetected; the EUR fallback is documented and warns; #11 withholds uncalibrated percentiles. `sorted(avail)[0]` remains only in `assess_ancestry_coherence`, which names the alphabetically first panel (AFR) as the fallback population while setting `panel_mismatch` | Coherence fix done: with no curve for the sample's population the verdict names no panel (`panel_ancestry` None) and says so. Withholding on unknown ancestry belongs to the strict mode (A) |
| B2 (9) | `quality.py` says restored hom-ref loci add no matched weight; the engines count them | Confirmed: both engines add a locus's weight to `weight_mass_matched` whenever `resolved_dosage` is not null, which includes restored hom-ref and MAF-filled loci; `test_grch37_wgs_restoration` pins that restoration raises `weight_mass_coverage` | Two parts. MAF-filled loci are no genotype: done, both engines leave them out of `weight_mass_matched`. Whether restored hom-ref counts as covered changes what quality tiers mean for the restored profile: asked on [desk #979](https://github.com/fogbank-isles/desk/issues/979); its default (keep counting) is built: the `quality.py` comment and `docs/reference-restoration.md` now say restored loci count. Option 2 would rebuild the restored profile's labels |
| B3 (10-12) | The checkpoint column `scoring_fingerprint` holds `scoring_file_fingerprint` (file bytes plus the score's strand-flip rows since #16); the logical `scoring_fingerprint()` has no producer; the format pins its own logical digest `jdf1:<hex>` | Confirmed (`sample_scores/checkpoints.py` `RUNTIME_KEY`, `engine.py`, `lookup.py`) | Take: keep the bytes key for planning, give the column a name that says what it holds, and publish a logical digest beside it once a shared test vector with just-dna-format fixes the algorithm. The rename changes the published `runtime_results.parquet` schema, so it lands with the next runtime publish and consumers are told. `unattended`, after the v4 reference republish (#16/#17) |
