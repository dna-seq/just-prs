# VCF / array input flow — from upload to score

How a genotype input travels from a file on disk to a PRS, where each decision is
made, and how reference restoration is scoped. This documents the *actual* code
paths (verified), including the compression edge case and the generalized
restoration interface.

## End-to-end path

```
file on disk
  │  (no extension trust — compression is detected by CONTENT)
  ├─ VCF  ─────────► normalize_vcf()            [normalize.py]
  │                    just_vcf.load(path) → rejoin_split for flagged sites
  │                    project source REF and GT, sort alleles, PASS/DP/QUAL filter
  │                    → normalized parquet (chrom,pos,ref,alt,GT,genotype)
  │
  └─ array ───────► normalize_array()           [arrays.py]
       (23andMe/      _read_array_text() ← just_prs.genome_build / .zip
        Ancestry)     observed-allele encoding → SAME normalized parquet schema

normalized parquet
  │
  ├─ detect_genome_build()        [vcf.py]  ← just_prs.genome_build
  │     raw VCF → header evidence only
  │
  ├─ genotype_input_mode resolution  [prs.py _resolve_genotype_input_mode]
  │     "auto" → _infer_genotype_input_mode():
  │         absence_means = blocks                 → ALL_SITES
  │         other facet absence semantics         → VARIANT_ONLY
  │         legacy <NON_REF>, <*> or RefCall       → ALL_SITES
  │         otherwise                                   → VARIANT_ONLY
  │
  ├─ scoring join              [prs.py compute_prs / compute_prs_duckdb]
  │     VARIANT_ONLY : scoring LEFT JOIN genotypes   (absent loci retained)
  │     ALL_SITES    : genotypes INNER JOIN scoring  (absent loci dropped = missing)
  │
  └─ reference restoration (scope-gated, VARIANT_ONLY only)
        _normalize_restoration_scope() + _apply_reference_resolution()
        fills a missing reference_allele from the reference-allele universe so an
        absent locus scores as hom-ref — within the chosen scope.
```

## The reader boundary

`normalize_vcf` and raw `read_genotypes` share the just-vcf projection. A multi-sample
file needs explicit selection with `just_vcf.load(path, sample=...)`. Gzip and BGZF are
recognized by content even with a `.vcf` suffix. The loader spills genotype data under
`JUST_VCF_CACHE_DIR` (default `<cache>/just-vcf`). The UI, canary and public-score
workers reuse readable parquets only when both file age and `just_prs.normalization_version` agree.

Coordinates are 1-based. `chrM` becomes `MT` and non-primary contigs retain the old
prefix stripping. REF comes from `source_ref`. GT preserves phase and copy count,
including haploid X and diploid-written X. Rejoined and VCF 4.4+ calls reconstruct
GT from indices and phase. A partial no-call has an empty genotype. DP comes from FORMAT.
When asked for PL, the reader converts just-vcf's log likelihoods back to phred units.
If both GL and PL are declared, just-vcf combines them without retaining the source per
row, so request GL. Requesting PL for that ambiguous case raises a clear error.

All three raw entry points reject consumer exports and direct callers to
`normalize_array`. Build detection reads header evidence without selecting a
sample or loading calls. Explicit hints in `##source` and `##DRAGENCommandLine`
can supply the build when contig information is missing. Normalization saves
the same build. Only declared FORMAT fields are projected. Without FORMAT/DP,
`min_depth` has no effect. QUAL and FILTER are fixed VCF fields and their
thresholds still apply.

Raw scoring uses `chrom, pos, ref, alt, GT`. The reader carries the facet's
absence semantics through a scan marker when needed, even on an empty
frame. A DeepVariant `RefCall` filter alone cannot disable WGS restoration.
Only legacy parquets and external frames without that evidence use the
column fallback.

For gVCFs, the wheel separates reference blocks from calls. The reader
recovers the source records at block starts, including GT, REF, quality and
depth. Both engines score called starts, including per-base records.
Block interiors and no-calls remain unscored. A second scan is needed only
for block inputs because the block table omits several source fields.
For an external frame stripped of metadata and block markers, pass `genotype_input_mode="all_sites"`.

## genotype_input_mode semantics

| mode | absent scoring locus means | join |
|---|---|---|
| `VARIANT_ONLY` (default for plain VCFs) | sample is hom-ref there (callability assumed) | LEFT (scoring-driven) |
| `ALL_SITES` (gVCF or legacy block evidence) | unavailable — stays missing | INNER (genotype-driven) |
| `PLINK_PRESENT_ONLY` | only present variants scored (PLINK parity) | INNER |

Note: a normalized **array auto-infers `VARIANT_ONLY`** (no `NON_REF`/`RefCall`
markers). Arrays actually report *all typed sites* (incl. hom-ref), so "absent" means
*untyped/off-chip*, which must **not** be blanket hom-ref — that's why restoration is
**scope-gated** (below) rather than applied to every absent locus.

## Which record is a scoring row's variant (allele-aware matching)

Both engines join on `(chrom, pos)` and then check that the record is the scoring
row's variant (`vcf.allele_compatible_expr`, mirrored in SQL by
`prs._duckdb_matched_sql`). Position alone is not identity: an indel shares its
anchor base with any SNV at the same position.

| scoring row | record | result |
|---|---|---|
| SNV (single-base effect and other alleles) | one-base REF with an SNV ALT (incl. `REF=G, ALT=A\|AA`) | dose = called alleles equal to the effect base |
| SNV | deletion / MNV (`REF=AT, ALT=A`) or pure insertion (`REF=A, ALT=AT`) | allele mismatch |
| indel | record whose alleles include the effect allele and a known other allele | dose counted |
| indel | a different indel (`CAAA>C` vs scored `CAAAA/C`) | allele mismatch |

- The other allele is `other_allele`, or else the `/`-separated
  `hm_inferOtherAllele` candidates. With none known, an indel row needs only its
  effect allele among the record's alleles.
- Multi-allelic ALTs (`G|T` in normalized parquet, `G,T` in VCF text) are split, so a
  GT index selects its own allele. A third allele at an SNV (scoring `T/C`,
  sample `T/G`) still counts the REF copy.
- A position whose only records fail the check is scored as an **absent** locus
  (hom-ref when `reference_allele` is known, otherwise unscorable) and counted in
  `variants_allele_mismatch`. Several records at one position never score a row twice.
- A consumer array's homozygous encoding (`ref=alt`) skips the other-allele check.
- **Copies follow the karyotype.** A man has one X. Many callers do not write it
  that way: DeepVariant 1.1.0 writes anton's non-PAR X as 99,903 `1/1` and 4,818
  `0/1` and has no haploid GT, while DRAGEN writes it sex-aware and declares
  `##referenceSexKaryotype`. So the engines do not trust the GT's length.
  `just_prs.karyotype` infers XX / XY / XXY / X0 from the non-PAR X het rate
  (relative to the autosomes) and the called Y records, or takes
  `sample_karyotype=`. In a one-copy region (a man's non-PAR X and Y, MT in
  anyone), `1` and `1/1` both count once, a het (or any call on Y without a Y) is
  a no-call counted in `variants_ploidy_conflict`, and an absent hom-ref locus
  counts one copy. PAR is diploid. `unknown` scores every GT as written.
- **Coding.** `x_coding="copies"` (default) counts copies, 0..1 on a man's X.
  `"dosage_compensation"` counts a man's non-PAR X 0..2 (one active X in either
  sex), as PLINK2's default `--xchr-model 2` and many GWAS do; Y and MT stay one
  copy, because PLINK2 counts them once under every model (measured on a6.33 with
  anton marked male: 10 hom-alt X sites score 10 under `--xchr-model 1` and 20
  under `2`; Y and MT score 1 per site under both). `copies` is `--xchr-model 1`.
- **The legacy 1000G curves count every one-copy call twice.** pgenlib returns a
  haploid call as `{0, 2}` (a read of the GRCh38 panel: a man's non-PAR X `{0, 2}`
  with 3 hets in 2.4M calls, his Y `{0, 2}`, a woman's Y missing, MT `{0, 2}` in
  both sexes with ~430 hets each), and the scorer summed it as two copies. A
  result with any one-copy row that is not doubled carries
  `reference_coding_mismatch=True` against `{panel}_distributions.parquet`.
- **Per-sex curves.** The reference scorer also writes each 1000G sample's
  `copies` and `dosage_compensation` score, and the batch publishes
  `{panel}_distributions_by_sex.parquet` beside the unchanged legacy file: a
  both-sexes curve per coding for every score, and a male and a female curve only
  for a score with non-PAR X or Y rows (elsewhere the sexes score alike, and a
  curve of 224 to 459 people per sex and superpopulation only adds noise). A
  percentile lookup that knows the karyotype reads the matching curve (XX female,
  XY male, else both sexes) and says which one in
  `PercentileResult.reference_sex` / `reference_x_coding`; the flag above then
  no longer applies to that percentile. The panel's PAR1/PAR2 contigs, never
  matched before, now score as two copies in either sex.
- **Provenance.** `normalize_vcf` stores the caller, its version, the declared
  karyotype, the caller's ploidy model (`sex_aware` / `diploid`) and the
  inferred karyotype as parquet metadata; read them with
  `normalize.read_genotype_provenance`.
- **Strand-flipped SNV rows are complemented once, per row, before matching**
  ([#16](https://github.com/dna-seq/just-prs/issues/16)). Most harmonized rows are
  on the forward strand, but some are not (PGS003429's rsID-crosswalk rows give
  effect `G` at a C>T site). Before #16 such a row matched any SNV record and
  scored dose 0, while the reference scorer left it unmatched. `just_prs.strand`
  decides it from the reference panel's SNV records at the row's position, never
  from one sample's record (which cannot tell a flip from a locus restored from
  REF, a third allele or an array's `ref=alt` hom): the row flips when the site
  holds the complement of its effect allele and not the allele itself, the site
  is neither palindromic (A and T, or C and G) nor multi-allelic, and a one-base
  author `other_allele` is absent while its complement is present (a multi-base
  one holds the row; `hm_inferOtherAllele` is not read). PAR1/PAR2 are named X.
  The decisions are built once per build into `strand_flips[_<build>].parquet`
  (pipeline asset `strand_flips`, published to `data/reference/` in
  `just-dna-seq/pgs-catalog`). The engines take it as `strand_flips=` (a frame or
  path; `None` flips nothing and nothing is fetched) and complement the listed
  rows right after column normalization, before restoration, matching, dosage and
  ploidy: the effect allele, a one-base `other_allele` and a one-base author
  `reference_allele` become their complements. `PRSCatalog`, `prs compute`,
  `prs contributions` and the UI pass the published table (absent until it is
  published: then nothing flips). `PRSResult.variants_strand_flipped` counts the
  rows flipped, and a contributions row carries `strand_flipped`. The reference
  scorer decides the same rows from the panel it scans (`REFERENCE_SCORES_VERSION`
  4). An effect allele that is neither REF nor any ALT of an SNV record, and is
  not a flipped row, still scores 0.
- A dominant row scores `min(dose, 1)` and a recessive row `max(dose - 1, 0)`,
  as PLINK2 `--score` computes them (#23): a recessive row of weight 0.5 gives
  0 / 0 / 0.5 for 0/0, 0/1, 1/1. Diploid sites only: on a man's non-PAR X, Y or
  MT such a row has no formula, so a call there is a ploidy-conflict no-call and
  an absent row is unscorable. A restored hom-ref row takes the formula of two
  copies; a frequency-filled row its expected dose, 1 - (1 - f)^2 or f^2.
- Scores the additive sum only approximates (interaction/diplotype/haplotype rows,
  a row marked both dominant and recessive, ratio-scale weights, ignored
  per-dosage weights) are still summed additively, listed in
  `PRSResult.model_flags` and labelled `formula_status` `approximated`.

## Reference restoration scope

`reference_restoration` (on `compute_prs` / `compute_prs_duckdb` / `compute_prs_batch` /
`PRSCatalog` / `prs compute --reference-restoration`) selects *which absent positions may
be hom-ref filled*. The reference-allele **universe** parquet
(`(genome_build, chrom, pos, ref, ref_source)`, published to `just-dna-seq/pgs-catalog
data/reference/`) is always the REF source of truth; the scope only gates eligibility.

Type: `RestorationScope = bool | Chip | Path | pl.DataFrame` (`Chip` is a `StrEnum`;
`Path`/`DataFrame` are the embedder escape hatch). Normalized by
`_normalize_restoration_scope()`:

| value | meaning | eligible set |
|---|---|---|
| `False` (default) | off — old behavior | none (absent + unknown ref → `variants_unscorable_absent`) |
| `True` | **WGS** | the whole universe (the universe index *is* the set — no duplication) |
| `Chip` (e.g. `Chip.GSA_V3`) | **array/chip** | chip-typed positions ∩ universe |
| `Path` / `DataFrame` | custom | that `(chrom,pos)` set ∩ universe |

Policy: **WGS → `True`; unknown → `False`; chip → `Chip`.** Default is still
`False` until the caller opts in — a `.vcf` is not proof of genome-wide WGS,
and `ALL_SITES` never restores. Why, with the intelligence report
gotcha: [reference-restoration.md](reference-restoration.md). Only positions whose
`reference_allele` was null/empty are filled; existing values always win. Counters
`variants_ref_resolved_panel` / `variants_ref_resolved_fasta` (subsets of
`variants_assumed_hom_ref`) record the source from the universe's `ref_source`
(`RefSource` StrEnum). Point-sets today; interval/range scopes (e.g. a callability BED)
are a planned overlap-join extension.

### What a reference curve is compared with (#24)

A scoring row the reference panel does not hold counts in a person's `score` and for nobody
on the curve. With a universe handle and its per-row panel table (`panel_rows[_<build>].parquet`)
both engines also sum `PRSResult.panel_score` over only the rows the curves counted, and every
reference-panel percentile (`percentile_full(..., panel_score=)`) uses it. `score` itself, and
published or theoretical statistics, are untouched. `variants_outside_panel` and
`weight_mass_outside_panel` say what was left out. The sum also reads the person's records as the curve
read the panel's: a deletion where the curve counted the insertion of the same letters is no copy of it
(`prs._record_events_sql`), and a row that names only its REF, counted on an insertion because the place
has no SNV record, loses a copy to an insertion and not to an SNV (`counted_snv` in the table). On anton PGS000081 leaves out 2 of 14 rows
and moves from the 99th to the 62nd percentile.

The universe's `ref_source` alone does not say that the panel lacks a place (`fasta` also covers
chrX PAR and places with several REFs), so without the table, or with restoration off, the three
fields are None and the percentile is of `score`, as before.

### Build-gating (important)

Restoration is correct only when the input build, the chip-manifest build, and the
universe build all agree. The published universe + GSA **A2** manifest are **GRCh38**,
while current consumer arrays are **GRCh37**. So array chip restoration
(`array_scoring.compute_array_prs` → `_resolve_array_restoration`) **no-ops on GRCh37
today** (logged) and activates once the GRCh37 universe + GSA **A1** manifest land
(see [grch37-universe-build.md](grch37-universe-build.md)). The chip-manifest gate in
`chip_typed_positions(chip, build=...)` raises rather than mixing builds.

## Array path specifics

`compute_array_prs` chains: normalize → `detect_chip_generation` → LD-proxy substitution
(impute untyped scoring positions from a typed proxy via the LD table) → reference
restoration (chip-typed hom-ref, build-gated) → `maf_fill` (2·MAF for remaining gaps) →
score. Restoration composes **before** maf_fill: a restored hom-ref locus is ref-known,
so the dosage chain takes it ahead of the MAF fill. LD-proxy and restoration are
complementary — LD-proxy estimates *untyped* positions; restoration recovers *typed*
positions absent from the file (no-calls).
