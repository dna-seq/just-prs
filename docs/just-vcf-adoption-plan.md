# Adopting just-vcf as the genotype backend

**Status (2026-12-16): Phases 1 and 2 implemented. Phase 3 trial complete.** Branch `build/just-vcf`. Pin: `just-vcf[ancestry]>=0.1.0` from PyPI.

winternewt, 2026-12-16: "see just-dna-lite just-vcf branch and do same. Adopt as backend, retire our superseeded
code, suggest our code for adoption if you see it as belonging there"; and "Yes, ancestry moves there".

The model is just-dna-lite's RM15 (`build/RM15`, merged there as 9de0cab): just-vcf reads every VCF inside one
function, the normalized parquet every consumer reads keeps its shape, parity is shown on public genomes, and the old
reader is deleted in the same branch. Much of just-vcf was ported from here (its `docs/PROVENANCE.md`), so most of this
is replacing an original with its maintained copy.

## What does not change

- The normalized parquet: `chrom, start, end, pos, rsid, ref, alt, qual, filter, GT, DP, genotype`, and its
  `just_prs.*` provenance keys. `load_genotypes(path)` and every embedder rely on it.
- `normalize_vcf`, `VcfFilterConfig`, `read_genotypes`, `detect_genome_build`, `normalize_array`: names that
  just-dna-lite or just-prs-mcp import. They stay as the entry points, with just-vcf behind them.
- The scoring engines: allele matching, dosage, restoration, karyotype-aware copies. They are about scores, not files.

## Phase 1: the VCF reader (done)

`normalize_vcf` and `read_genotypes` (a raw VCF given to `prs compute`) load through `just_vcf.load`.

| Retired | Replaced by |
|---|---|
| `vcf.scan_vcf`, `_vcf_registration_key`, the registration lock and the `start + 1` shift | `just_vcf.load` |
| `vcf._build_from_hint_line` and the contig vote in `detect_genome_build` | the facet's `assembly_label` (a thin delegate stays) |
| `vcf.read_vcf_provenance` header regexes | `facets.caller`, `caller_version`, `vcf_version`, as far as they cover it |
| `normalize.genotype_expr` | `calls.gt_alleles`, sorted |
| `sample_scores.publish._plain_vcf_from_gzip` and the "invalid BGZF" retry | just-vcf's container peeling, if the file that needed it loads |

Behaviour to pin, each with a test that fails on a plain swap:

1. **Published scores stay valid.** `genotype_sha256_v1` hashes chrom, pos, ref, alt and genotype. The rows must be the
   same for the public genomes, or every precomputed lookup misses. Measured by `scripts/vcf_reader_parity.py` (below).
2. **A gVCF stays `all_sites`.** `_infer_genotype_input_mode` looks for `NON_REF` in `alt` and `RefCall` in `filter`.
   just-vcf writes `<NON_REF>` as `<*>` and moves reference blocks out of `calls`, so a plain swap reads a gVCF as
   variant-only and scores every absent locus as homozygous reference. The facet's `absence_means` goes into the
   parquet's provenance and decides first; the column check stays for parquets without it, and learns `<*>`.
3. **REF is the file's** (`source_ref`): just-vcf's `ref` is null until a reference is read.
4. **GT text** is the file's (`source_gt`), rebuilt from the call where VCF 4.4+ withholds it. A haploid `1` and a
   diploid-written male-X `1/1` both survive; the ploidy model is still read from them.
5. **Split multi-allelic files** (`bcftools norm -m-`) are rejoined (`just_vcf.rejoin_split`). Today their `0` reads as
   REF where it is the other ALT: a fix, stated in the changelog.
6. **`chrom`**: the mitochondrion becomes `MT` (today `chrM` becomes `M`). Every reader of `chrom` is checked.
7. **`DP`** is FORMAT/DP only. Skip the depth threshold when the header omits FORMAT/DP.
   Fixed QUAL and FILTER columns retain their thresholds.
8. **A parquet written by the old reader is not reused silently**: the caches compare file times only. A normalization
   version goes into the provenance and is compared.
9. **just-vcf's spill directory** is `<cache>/just-vcf` (`JUST_VCF_CACHE_DIR` when set), listed in
   `cache_audit.CACHE_MANIFEST`; tests point it at pytest's temp directory.

Raw VCFs use the facet alone to decide absence semantics. `RefCall` in a
DeepVariant file is compatible with variant-only WGS. Only inputs lacking
facet evidence use the old column heuristics. Both engines retain the old
gVCF behavior for normalized and raw inputs. They score called block starts
and leave interiors and no-calls unknown. Normalization version 3 invalidates
older parquets and CLI plot results.

Only VCF-family inputs enter the raw reader. Build detection reads the header
without loading samples, including `##source` and `##DRAGENCommandLine` hints.
The old multi-sample scan failed looking for a top-level GT. just-vcf now gives an explicit `sample=` selection error.

## Phase 2: ancestry (done)

Decided: it moves. just-vcf's `ancestry` is our package ported and extended (a jackknife standard error on each
estimate; its consensus counts one panel's methods as one witness, where ours multiplies them as if independent).

Retired: `just_prs/ancestry/` whole (`__init__`, `_projection`, `prive`, `aadr`, `eigenstrat`) and its method tests.
Kept here: `PRSCatalog.infer_ancestry*`, the Hugging Face pull, `assess_ancestry_coherence`, the result models the UI and
just-dna-lite read, and the plink2 panel build in prs-pipeline, which calls `just_vcf.ancestry.build_pca_panel`.

- **The obstacle:** just-vcf's functions take a `Loaded` (calls plus a facet that says the build and what an absence
  means). Our callers hold a normalized parquet or frame. One adapter here builds a `Loaded` from the frame, its build
  and its input mode. An entry point that takes a frame is suggested upstream; the adapter goes when it exists.
- **The models on Hugging Face** have the layout just-vcf reads. Loading each published one is the first test.
- **Results will move**: the consensus confidence by construction. The super-population and nearest-cohort calls of the
  public genomes are compared before and after and the differences stated in `docs/sample-ancestry-methodology.md`.
  `ANCESTRY_INFERENCE_VERSION` is raised; republishing `sample_ancestry.parquet` is a separate step.
- `vcf.site_allele_match_expr` (added 2026-12-16 for PR #14) goes with its two callers. PR #14's cases (homozygous array
  calls, no-calls) become tests of the adapter, so the contributor's fix stays pinned.

## Phase 3: consumer arrays (trial done)

just-vcf loads many more vendors, and detects chips better than `arrays.detect_chip_generation`. But it gives an array
row no REF until `resolve_ref` reads one from a local reference store (about 1 GB per build), while `normalize_array`
needs no download because it encodes a homozygous call as `ref = alt`. A download for every array user is too dear as
a default. To settle by trying it: parse with `just_vcf.load` and keep our encoding by building the frame from
`gt_alleles`. If that holds, the parsers and chip bands in `arrays.py` retire and only the encoding stays.

## Kept, with the reason

| Module | Why |
|---|---|
| `liftover.py` | Lifts bare positions (chip manifests, a frame) with a chain file alone. just-vcf's lift reads both assemblies (about 2.2 GB) and works on calls. Suggested upstream. |
| `karyotype.py` | Feeds every scoring join: copies per row, and which per-sex reference curve applies. just-vcf's `sex_chromosome_evidence` can replace the inference half once both agree on the public genomes: a follow-up, since a changed call changes published X scores. |
| `reference_allele.py` | Build-time, over 34 million catalog positions, with a panel tier just-vcf rejects on purpose. |
| `chip_coverage.py` | Scores against chips: ours. |

## Suggestions to just-vcf

Filed in its `docs/FEEDBACK.md` once each is checked against 0.1.0:

1. **The 1000G and HGDP+1kGP panels it waits for** (its ancestry item waits until 2027-01-13 for one): we publish both
   on Hugging Face, in the layout it reads.
2. **Ancestry from a genotype frame**: an entry point taking rows, build and absence meaning, without a file.
3. **A position-only lift**: ours (`lift_frame`, `LiftOver.lift_position`), for coordinates that carry no alleles.

## Order, and what proves each step

1. Parity on the two public genomes (anton, livia). A difference is explained or fixed before any code is swapped.
2. Phase 1 on the branch; full suite; scores of a sample of PGS IDs equal before and after on both genomes.
3. Phase 2; calls compared; the lock exported for Windows (`uv export --python-platform x86_64-pc-windows-msvc`), as
   `CLAUDE.md` asks. gtars and polars-bio 0.38.0 both publish `win_amd64` wheels.
4. Phase 3's trial, then its own decision.
5. `CLAUDE.md`/`AGENTS.md`, README, `docs/vcf_flow.md` and the methodology pages change in the commit that changes the
   behaviour. Merge to `main` when the suite passes. No version bump or upload is part of this plan.

## Parity, measured

`scripts/vcf_reader_parity.py ours` and `compare` against the existing old parquets found
4,661,444 shared rows for Anton and 5,043,861 for Livia. Both had zero differing keys,
zero unmatched sites and no differences in GT, DP, quality, identifiers, filters, end or
genotype tokens. Direct `genotype_sha256_v1` checks on each old and new parquet also matched.
Stripping the remaining `chr` prefix on non-primary contigs accounted for
17,039 rows in Livia's direct loader comparison. PGS001108 matched 18,383 sites for Anton
and 18,631 for Livia on both readers. DuckDB scores differed by less than 1e-12.
See [ancestry results](sample-ancestry-methodology.md) for the panel comparison.

## Array trial without a reference store

On 2026-12-16, `just_vcf.load` 0.1.0 accepted all four rows of a synthetic
23andMe TSV with a build 37 header. It recognized `23andme`, `GRCh37` and
`callset_type=array` with `absence_means=unknown`. It warned that four rows
were too few to identify a chip generation. It refused no rows and produced
no blocks.

| Contig | `source_gt` | `gt_alleles` |
|---|---|---|
| 1 | `AG` | `["A", "G"]` |
| 1 | `GG` | `["G", "G"]` |
| 1 | `--` | `[null, null]` |
| X | `T` | `["T"]` |

Identifiers and positions survived. `ref`, `source_ref`, `alts` and numeric
`gt` were null throughout. The observed letters suffice for our current
encoding, including `ref=alt` for homozygotes, provided null alleles are
handled as missing. This trial leaves `arrays.py` unchanged. It did not
test full-size chip detection, other vendors, strand conventions or indels.
