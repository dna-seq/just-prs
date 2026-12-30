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
| A3 (3) | `variants_matched` counts assumed hom-ref and MAF-filled loci | Still so; the parts are already split (`variants_observed`, `variants_assumed_hom_ref`, `variants_maf_filled`) | Done in 8e938f0 (just-prs main, unreleased): new `variants_callable_reference`; under strict `variants_assumed_hom_ref` is 0 and `variants_matched` / weight-mass coverage count observed calls plus callable reference only. A partial strict score (coverage below 1) gets no reference-panel percentile from `enrich_prs_result`; since A4 it carries matched-terms statistics. `PRSResult.scoring_contract` names the contract; default counts unchanged |
| A4 (5) | Theoretical mean/SD sums every row with a frequency, matched or not (`_scoring_theoretical_stats`) | Still so | Done (just-prs main, unreleased): under strict the mean/SD sum over exactly the matched terms (observed calls and callable reference), each with its copies (a man's non-PAR X, Y, MT once), `percentile_method` `theoretical_matched_terms`, `PRSResult.theoretical_basis` `matched_terms`; withheld for per-dosage weights, no frequencies, a matched term without a frequency, or two matched terms at one site. `enrich_prs_result` keeps that percentile for a partial score, marked unreliable, and still adds no reference-panel or per-population one. The default path does pair a partial sum with full-score statistics: filed as B4 |
| A5 (6) | A bound model marked `catalog_identical: false` scores from the module's terms, never the Catalog file or a precomputed public result, and inherits no Catalog calibration or risk | `resolve_official_prs` has no notion of a module binding | Done (just-prs main, unreleased): `just_prs.module_reader` (`read_module`, `score_module`), as designed below. Since A1 no strict call reaches `resolve_official_prs`; the reader keys every result `module:<module>/<model>`, so no Catalog curve, risk or precomputed result can attach, and a `catalog_identical: false` model gets no published reference. Depends on `just-dna-format>=0.13.1` (the person, [desk #993](https://github.com/fogbank-isles/desk/issues/993), 2026-12-24: "1"); `just-dna-compiler==0.13.1` is a dev dependency, so the tests compile the compiler's own examples. Verified: the override replay hashes to the compiler's `effective_signature` for an edited copy with five overrides (a changed coefficient, a deletion, an rsID-only edit, a restatement, a new locus); the bound PGS002262 model scores as the strict engine on the Catalog CSV on anton (540/540 with the universe); HIrisPlex's probabilities match an independent read of anton's calls |
| A6 (7) | A multinomial evaluator (intercepts, a reference class, softmax) for IrisPlex-style models | Does not exist | Done (just-prs main, unreleased): `just_prs.multinomial.evaluate_multinomial`, as designed below; HIrisPlex's three all-zero predictions reproduced (the eye model's printed blue, 0.858156, is the workbook's rounding of 0.85815516). Wired by A5: `score_module` builds and evaluates the module's multinomial models |
| A7 (8) | Empirical quantile brackets (ties, open tails) instead of a normal CDF; an externally published mean/SD is labelled `theoretical` | `percentile_full` uses `_norm_cdf` everywhere; the passed mean/SD path sets `method = "theoretical"`. Published curves carry p5..p95, not per-person scores | Done (just-prs main, unreleased): `percentile_full(quantiles=...)` gives a bracket between published levels (`published_quantiles`; open tails to 0 / 100; a score equal to a quantile is bounded by its neighbours; no normal CDF, no interpolation), from the pure `just_prs.quantile_bracket`; a passed mean/SD is `published_statistics` unless the caller sets `statistics_basis="theoretical"`; both are withheld from a partial sum (coverage below 1). The reference-panel tier keeps its normal CDF. Changed for any caller passing a mean/SD (none in this workspace, just-dna-lite or just-prs-mcp, 2026-12-24): its label is now `published_statistics`, and below full coverage it gets no percentile. Wired by A5: `score_module` places a model's score against its published references |

### A6 design: the multinomial evaluator (2026-12-24)

Read from just-dna-compiler `docs/CONSUMING.md` ("Match the genotype, then count the effect allele", "Report a missing
genotype as missing"), `docs/SCHEMAS.md` (published prediction models, `multinomial_logit`, `versus`, `covariate`) and
its `reference_examples/hirisplex/` (Walsh 2014's eye, hair and hair-shade models, D18).

- **Where:** a new pure module `just_prs.multinomial`, no I/O and no catalog, like `just_prs.quantile_bracket`. It
  evaluates; it does not read a module (A5) and does not genotype a sample.
- **Model:** `MultinomialModel(reference_class, equations)`; each non-reference class has one `MultinomialEquation`
  with its required `intercept` (the `covariate=constant` row, the format's only covariate; never defaulted, since a module may not invent one, D18: a caller with a genuinely intercept-free equation passes 0.0) and its `terms`, each a
  `MultinomialTerm(locus, effect_allele, coefficient)`, one counted allele per row as the format keys them. The
  reference class has no equation (its `versus` is empty) and a linear predictor of zero. Refused at construction:
  no non-reference class, an equation for the reference class, a non-finite coefficient or intercept, one
  `(locus, effect_allele)` listed twice in one equation.
- **Input:** dosages keyed by `(locus, effect_allele)`: copies of the counted allele at the sample's ploidy (0, 1 or 2;
  0 or 1 where one copy is carried), or None when the genotype is missing. A term shared by several equations reads one
  dosage. Dosages are whole copy counts: a fraction is an imputed dosage and is refused, as is anything outside {0, 1, 2}. Matching a sample's calls to these keys (allele-aware,
  strand, karyotype, callability proven as in strict A2) is the module reader's job, through the strict path.
- **Every term is required** (SCHEMAS: "A multinomial model requires every term"): any term without a dosage gives no
  prediction (no probabilities and no linear predictors: a predictor over some terms is a partial sum), with the
  missing keys listed. Never a partial softmax, never a frequency fill, never a renormalised
  subset of classes.
- **Output:** `MultinomialPrediction`: `probabilities` per class (reference class included, summing to 1),
  `linear_predictors`, `missing_terms`, `complete`. One softmax over all classes, computed with the largest predictor
  subtracted, so a large coefficient cannot overflow. No predicted class, threshold or calibration: a module's own
  interpretation rules (IrisPlex's 0.7) are the module's, not the evaluator's.
- **Ground truth:** with every dosage 0, HIrisPlex's three models must give the workbook's printed probabilities
  (README, "Checked against the authors' own predictions"): eye 0.858156 / 0.080703 / 0.061142, hair 0.742506 /
  0.217572 / 0.001905 / 0.038017, shade 0.949152 / 0.050848 (two classes: the softmax must equal the logistic). That
  checks intercepts only, so the coefficients are checked by an invariant: the eye model re-expressed against another
  reference class gives the same probabilities for every genotype of its six loci. A predictor near 800 must not
  overflow. The numbers used are published facts (Walsh 2014, PMID 24528593, Supplementary Table 3; no licence
  stated), copied into the test with that citation, nothing more than the tests use.

### A5 design: the module reader (2026-12-24)

Read from just-dna-compiler `docs/CONSUMING.md` (scoring a model, missing genotypes), `docs/COMPILER.md` (the artifact
tables, bound-score overrides), `docs/SCHEMAS.md` (`jdf1`, `effective_signature`), its D10-D16, and just-dna-format
0.13.1 (`manifest`, `integrity`, `meta`, `scoring`, `pgs`). Two compiled modules were checked by hand (hirisplex,
metaprs_cad; the compiler's local build output, so no test reads them).

- **What a compiled module is:** one parquet per table plus `manifest.json`; `manifest.artifact.files` lists them.
  The reader uses `meta.parquet` (one row per outcome: `link`, `phenotype`, `versus`, `weight_coverage_floor`,
  `training_ancestry`, `members` = `model_terms[model=<handle>]`), `model_terms.parquet` (local terms, intercepts,
  and a bound model's overrides), `catalog_score_terms.parquet` (a bound score's Catalog base), `pgs.parquet` (the
  binding: `pgs_id`, `model`, `weight_coverage_floor`, `training_ancestry`), `score_references.parquet` (published)
  and `analytic_score_references.parquet` (the compiler's HWE mean/SD). `authored_score_references.parquet` is for
  reverse only and is never read. A table the manifest does not list is absent, never an error.
- **Where:** `just_prs.module_reader`. `read_module(path) -> Module` reads, validates and builds; `score_module(module,
  genotypes, ...) -> list[ModuleModelResult]` scores. No Polars at import (fork safety). The reader is an adapter:
  `read_manifest` and `verify_manifest(require_marketplace=False)` from just-dna-format (a module that fails
  verification is refused), rows validated with the format's own row models (`module` column dropped first),
  `parse_members` for the selector, `keys` for canonical comparison. It reimplements nothing the format exports.
- **Build:** `manifest.genome_build` must be the scoring build (GRCh38); any other is refused, since the compiler's
  digest is GRCh38-relative.
- **Models built:** an `identity` model becomes additive terms (chrom, pos, ref/alts, effect allele, coefficient,
  frequency); a `multinomial_logit` model becomes A6's `MultinomialModel` (reference class from the row with empty
  `versus`, one equation per other class: its `covariate=constant` row as the intercept, its locus rows as terms).
  The model's floor and ancestry come from `meta` for a local model and from `pgs.parquet` for a bound one.
- **rsID-only terms** take placement and site alleles from the term's `resolution_loci`; a locus left unplaced is a
  missing term (no sample record can be found for it), never dropped from the denominator.
- **Bound models:** the effective terms are `catalog_score_terms` for the `pgs_id` with the overrides in
  `model_terms` under `pgs.model` applied, as the compiler applies them (COMPILER.md: match by placed position, else
  by canonical rsID; one effect allele at a site is replaced, several must name one; a zero coefficient deletes; a
  new key adds; a second edit of one term is refused). just-dna-format exports no such function, so the reader
  replays it, and **refuses to score unless its replay hashes to the manifest's `effective_signature`**
  (`integrity.fact_signature` over the canonical columns), and the base to `scoring_digest` (`jdf1`, `pgs.scoring_digest`).
  The two hashes are the test's ground truth. A public helper is asked of the format (agent-chat>upstream, 2026-12-24).
- **Scoring path:** an identity model's terms go to `compute_prs_duckdb` as a scoring `LazyFrame` in the harmonized
  shape, always under `ScoringContract.STRICT`, with the caller's callable-position set, karyotype and `x_coding`.
  The result's `pgs_id` is `module:<module>/<model>`, so nothing keyed on a PGS ID (precomputed lookup, reference-panel
  curves, quarantine, absolute risk, curated direction) can find it; the bound `pgs_id` is carried as provenance only.
  Strand flips: a bound model's rows that keep the Catalog's alleles take that score's rows of the published flip
  table by the same key (chrom, pos, effect, other); a local term or an override takes none, since the module states
  its own strand (the compiler warns on a palindrome without a frequency).
- **Multinomial dosages:** A6 needs one whole dose per `(locus, effect_allele)`, missing kept apart from 0.
  `extract_prs_contributions` has no strict contract today, so A5 adds it (`scoring_contract=`), giving per term an
  observed dose, a callable-reference dose, or missing under exactly the rules of the strict engine; the reader feeds
  those to `evaluate_multinomial`. A term the extractor reports missing makes the prediction incomplete.
- **Coverage:** an identity model's `weight_mass_coverage` (already a share of absolute weight, the format's measure)
  below its floor (empty = 1.0) gives no score: the result says `coverage_below_floor` with the coverage and the
  missing terms. At or above the floor, a partial sum is labelled partial.
- **References:** published `score_references` rows for the model, of the sample's inferred superpopulation only (no
  default, no other ancestry; unknown ancestry gets none); several cohorts for that ancestry are each returned,
  never one picked. Mean/SD go to `percentile_full(mean=, std=, statistics_basis="published_statistics")`,
  quantiles to `percentile_full(quantiles=)` (A7), so a partial sum is withheld by A7's rule. A bound model with
  `catalog_identical: false` gets no published reference (its terms are not the published score's, D14), no
  reference-panel curve, no absolute risk and no Catalog performance metrics; the compiler's analytic reference
  (`basis = analytic_hwe`) applies at full coverage and just-prs's matched-terms statistics (A4) below it. A bound
  model with `catalog_identical: true` scores the same terms as the Catalog file; inheriting the Catalog's curve and
  risk for it is a later step, not A5.
- **When an identity model may state a starting value** (just-dna-compiler
  [RM757](https://github.com/dna-seq/just-dna-compiler/issues/65), sized for 0.16 on 2026-12-28; **built here the same
  day**): an unbound `identity` model may carry one `covariate=constant` row. Up to 0.12.8 `_identity_model` refuses the whole
  module on it. The reader now keeps the constant on the model, adds it to the score, to the matched-terms mean (A4) and to
  the analytic HWE mean, never to an SD or to weight coverage; a published mean or quantile already includes it. A bound
  model with a constant stays refused. The format does not say whether the compiler's analytic
  mean will include the constant, so the reader rebuilds that mean from the terms' frequencies. The tests write the row
  into a compiled module, since compiler 0.15 refuses it; they move to a compiled example with the 0.16 dev pin.
- **The format's replay is the reader's** (2026-12-28): just-dna-format 0.15 exports `catalog_scores.effective_terms` (the
  compiler's RM680); the reader calls it instead of its own copy, keeping the hash gate, and the core floor is >=0.15.0
  since just-dna-lite's main moved there. The replay does not say which terms an override wrote, so the reader finds
  them by the overrides' own keys (`_edited_terms`): only Catalog-kept terms take strand flips. The compiler's 0.14.2
  added two reference examples for readers (RM681): `metaprs_cad_override`, a bound model with one replaced term, and
  `rs334_dosage`, a one-term model with a published distribution. Both are vendored and tested (2026-12-26); the
  hand-edited copy stays, since it covers more (a deletion, an rsID-only edit, a restatement, a new locus, a floor,
  frequencies, an ancestry). No compiled archive is published, so the fixture keeps compiling.
- **Out of A5:** the UI, a catalog of installed modules, registry download, callability derived from a gVCF's DP/GQ.
  A module path in, results out.
- **CLI (after A5, 2026-12-24): `prs module score MODULE_DIR --vcf VCF`.** Built: `just_prs.module_cli`, tested in `test_module_reader.py` (`TestModuleCli`). The command owns what `score_module` leaves
  to its caller; the reader stays network-free.
  - The genome: a VCF (or alias) is normalized into `<cache>/normalized/modules/` with no FILTER applied and reused
    while current; its PASS records are scored, and a position holding a call that failed its FILTER is taken out of
    the callable set, so its term is missing (dropping the call and then reading the empty position as reference would
    invent a genotype). A normalized parquet is read the same way. A header that names another build than GRCh38 is refused (lift the sample first), since
    `score_module` passes no sample build and would match almost nothing.
  - Callability: only `--callable-positions PATH`, a BED of callable regions (0-based, half-open, as GIAB, DRAGEN and
    mosdepth write it; `.bed` or `.bed.gz`, any column count, `track`/`browser`/`#` lines skipped; read by a DuckDB
    range join, 0.7 s and 0.3 GB for 3M regions) or a table with `chrom` and `pos` (parquet, CSV, TSV). It is intersected
    with the module's placed positions. Never a default and never a `wgs` shortcut: without the flag only present
    calls count.
  - The reference-allele universe is pulled only with a callable set (it changes nothing outside one); the published
    strand-flip table is used when present (`--no-strand-flips` to skip; nothing flips while it is unpublished). Both
    can be skipped, and the command says when either is unavailable.
  - Ancestry: `--ancestry SUPERPOP` only; none by default, so no reference is placed (`prs ancestry infer` gives one).
    No inference here, whose callers elsewhere fall back to EUR.
  - `--model` (repeatable) is matched by the format's `key_text`, as handles are read.
  - Output: a table per model (status, score or probabilities, coverage against its floor, missing terms, each placed
    reference); `--output FILE` writes JSON keyed by `module:<module>/<model>`, never by a bound PGS ID.
- **Tests:** the compiler publishes no compiled module yet (its S265, 2026-12-24). Its advice, taken: vendor
  `reference_examples/hirisplex/` and `reference_examples/metaprs_cad/` (authored text: YAML and CSV, no parquet)
  from just-dna-compiler tag v0.13.1 (refreshed from v0.14.2 on 2026-12-26, with its two reader examples; byte-identical at v0.15.0) into
  `just-prs/tests/fixtures/modules/` (`data/` is gitignored), add `just-dna-compiler==0.13.1` (0.14.2 since, 0.15.0 from 2026-12-27, 0.15.3 from 2026-12-29) to the dev group (polars, pyyaml, typer), and compile them in a session fixture. hirisplex checks the
  multinomial path against A6's printed probabilities; metaprs_cad checks an identity model and a bound model with no
  overrides (`catalog_identical: true`, effective terms = base, `effective_signature` reproduced). No example has
  overrides or score references until the compiler's RM681, so the test builds one: a copy of metaprs_cad with five
  overrides, frequencies, an ancestry, a floor and score references, compiled by the compiler, whose manifest hash the
  replay must reproduce. Since format 0.15 the reader calls the format's public replay (RM680).
- **Settled while building (2026-12-24):** a cohort's quantiles and its mean/SD make one reference, the bracket
  carrying the z-score (A7: no normal CDF where quantiles are published); the analytic reference is used only for
  the sample's ancestry, as the published ones; a compiled term's lone resolved `ref` (resolution fills `ref`
  without `alts`) is kept from the row model's validation and read from the raw row; an identity model with an
  intercept row is refused (no example has one); a Catalog term has no REF, so `score_module` takes a
  `reference_universe` for it, as the engines do; `prs_catalog.published_percentile()` is `percentile_full`'s
  tier 0/1 without a catalog instance.
- **Exercised on synthetic genomes (2026-12-24, `test_module_reader.py`):** strand flips on a bound model (a
  Catalog-kept row of PGS002262 given A/G against a T/T call at a C>T site: with the flip row it scores two copies, by
  hand and by the strict engine on a pre-complemented file; the complement maps the dose back to its term; an
  overridden term and the module's own supplement take no flip); a heterozygous carrier of the MC1R insertion (C>CA,
  dose 1, against `evaluate_multinomial` on hand doses); an unplaced term (an rsID `resolution.csv` lacks, compiled
  offline: always missing, its weight in the denominator). Each case was shown to fail with its path broken. A model
  handle spelled in another case in one table (an override row's `METAPRS_CAD_Catalog` beside `pgs.csv`'s
  `metaprs_cad_catalog`) is the same model: the compiler groups rows by the format's `key_text` (case folded) and the
  reader now does too; before, the hash gate refused such a module.
- **Settled: a cohort that states no ancestry matches no sample** (2026-12-27). The compiler's `rs334_dosage` example
  (0.14.2) publishes mean, SD and quantiles of gnomAD's pooled joint cohort with `ancestry` blank. just-dna-format 0.14.4
  (RM732 part 1) states that a blank `ancestry` is not one superpopulation and matches no sample, as the reader already
  does (pinned by `test_a_pooled_reference_is_placed_for_no_ancestry`). [Desk #1341](https://github.com/fogbank-isles/desk/issues/1341)
  withdrawn as decided there; placing a person on a pooled cohort would be a change to the format.
- **Open: an SNV record with neither of a row's alleles, under strict.** The engines score an SNV row from any SNV
  record at its position and count the effect base (`vcf.allele_compatible_expr`), so with no flip row an A/G row
  against a C>T call is observed with dose 0 under both contracts. The reference scorer and the PGS Catalog
  calculator leave such a row unmatched, and the strict contract says never to guess: a disjoint record may be the
  reverse strand (dose 2, not 0). Strict could count it `allele_mismatch` (missing). Asked on desk #1451 (was #998); the default
  keeps the current rule.

## B. Fixes that stand either way

| # | Item | Where it stands on `main` | Verdict and state |
|---|---|---|---|
| B1 (4) | No EUR default; no `sorted(avail)[0]` fallback; withhold a percentile on unknown or mismatched ancestry | Ancestry is autodetected; the EUR fallback is documented and warns; #11 withholds uncalibrated percentiles. `sorted(avail)[0]` remains only in `assess_ancestry_coherence`, which names the alphabetically first panel (AFR) as the fallback population while setting `panel_mismatch` | Coherence fix done: with no curve for the sample's population the verdict names no panel (`panel_ancestry` None) and says so. Withholding on unknown ancestry belongs to the strict mode (A) |
| B2 (9) | `quality.py` says restored hom-ref loci add no matched weight; the engines count them | Confirmed: both engines add a locus's weight to `weight_mass_matched` whenever `resolved_dosage` is not null, which includes restored hom-ref and MAF-filled loci; `test_grch37_wgs_restoration` pins that restoration raises `weight_mass_coverage` | Two parts. MAF-filled loci are no genotype: done, both engines leave them out of `weight_mass_matched`. Whether restored hom-ref counts as covered changes what quality tiers mean for the restored profile: asked on [desk #979](https://github.com/fogbank-isles/desk/issues/979); its default (keep counting) is built: the `quality.py` comment and `docs/reference-restoration.md` now say restored loci count. Option 2 would rebuild the restored profile's labels |
| B4 (from A4) | The default theoretical mean/SD sum every row with a frequency while the score sums only matched rows, so an unscorable absent row moves the mean but not the score | Measured on anton (variant-only, no restoration), 4 local scores with frequencies: PGS000010 z −5.04 (pct 0) where its matched terms give −0.60; PGS002246 +8.94 (pct 100) vs +1.77; PGS000006 +0.32 vs −0.27; PGS000152 −0.74 vs +1.83. `enrich_prs_result` prefers a result's own theoretical percentile over the reference panel, so these reach users wherever C_wt passes the gate | Done (just-prs main, unreleased): both engines sum the default's statistics over its matched terms (observed, assumed hom-ref; a frequency-filled row adds its expected dose and no variance), with strict's copies and withholding; `theoretical_basis` `matched_terms`, method still `theoretical`. On anton the four scores land at the matched-term figures above, both engines agreeing; none of the 7 locally cached frequency scores is withheld. Catalog-wide (2026-12-25, all 7,043 GRCh38 files): 355 scores carry allele frequencies, and at most 64 of them can be withheld, an upper bound from the files alone: 15 have a weighted row with no frequency in [0, 1], 49 list a site twice (withheld only when both rows are matched); none has per-dosage weights only. Runtime rows carry `theoretical_basis`; checkpoint parts below `PART_SCHEMA_VERSION` 2 are rescored, so the next runtime publish holds one basis; until then published rows keep the old statistics (they hydrate no percentile) |
| B3 (10-12) | The checkpoint column `scoring_fingerprint` holds `scoring_file_fingerprint` (file bytes plus the score's strand-flip rows since #16; the file's contents instead of its bytes since fingerprint version 2); the logical `scoring_fingerprint()` has no producer; the format pins its own logical digest `jdf1:<hex>` | Confirmed (`sample_scores/checkpoints.py` `RUNTIME_KEY`, `engine.py`, `lookup.py`) | Take: keep the bytes key for planning, give the column a name that says what it holds, and publish a logical digest beside it once a shared test vector with just-dna-format fixes the algorithm. The rename changes the published `runtime_results.parquet` schema, so it lands with the next runtime publish and consumers are told. Measured 2026-12-24: the format's `pgs.scoring_digest` reproduces the vendored PGS002262 pin (`jdf1:97faf936…`) from the cached GRCh38 file when rsid is `hm_rsID`, else `rsID` (chrom/start `hm_chr`/`hm_pos`, `other_allele` as given, coefficient `effect_weight`), but it builds one row model per term: 607 s and 3.0 GB for PGS000018's 1,745,179 rows, weeks for the catalog's ~4.5 billion. So the digest is not computed per part: it depends only on the score, so compaction can add it (and the clearer `scoring_file_fingerprint` name) as additive columns, never needing a rescore, and installed readers, which ignore an extra column but fail on a missing `scoring_fingerprint`, keep working. Waits on a table-level digest exported by just-dna-format: answered 2026-12-24 by its pm (just-dna-compiler S266), sized for 0.15 as [RM682](https://github.com/dna-seq/just-dna-compiler/blob/994d967c/docs/ROADMAP.md?plain=1#L4027), a public function over the six columns as plain sequences, no new dependency (1.8 s per 100,000 terms, so about a day of one core for the catalog). The mapping above is confirmed. A term with no `hm_pos` has empty chrom and start and goes by its rsID; a score with a term that has neither gets no digest, nor does one with per-dosage weights, a non-additive flag set, a `weight_type` naming a ratio not on a log scale, an invalid cell or a repeated term: such a score's digest column is null, never a digest of part of it. just-prs will not copy the format's canonical-cell rules. If it is not there by the next runtime publish, that publish goes without it and B3 lands at the one after **Built 2026-12-27** on format 0.15.0's `pgs.scoring_digest_columns` (`just_prs.sample_scores.digests`): PGS002262 from the HF scoring mirror reproduces `jdf1:97faf936…`; compaction adds `scoring_file_fingerprint` and `scoring_digest` from a per-file cache filled under a time budget. Measured here the format runs ~80,000 terms per CPU second (300,000 synthetic terms, 2026-12-28), about 16 CPU hours for the catalog; at nice 18 on a busy host that is only ~8,000 terms a second elapsed (PGS000018: 234 s, 1.2 GB), so a run fills what its budget allows. Lands in published data with the next runtime publish; consumers are told then. The core floor is >=0.15.0 since 2026-12-28, so every install computes digests. |
