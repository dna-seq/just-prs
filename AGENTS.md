# Python Coding Standards & Best Practices

## Project Architecture

This project is a **uv workspace** with a non-published root wrapper and three subprojects:

- **`just-prs/src/just_prs/`** — Core library: PRS computation, PGS Catalog REST API client, FTP downloads, VCF reading, scoring file parsing. CLI entrypoint via Typer. Published to PyPI as `just-prs`.
- **`prs-ui/`** — Reflex web app for interactive PRS computation. Has its own `pyproject.toml` and depends on `just_prs`. Run with `uv run ui` or `uv run start` from workspace root or `uv run reflex run` from inside `prs-ui/`. Published to PyPI as `prs-ui`.
- **`prs-pipeline/`** — Dagster pipeline for computing PRS reference distributions from the 1000G panel. Has its own `pyproject.toml` and depends on `just_prs`. All pipeline commands (`run`, `score`, `catalog`, `launch`) default to launching the Dagster UI for monitoring. Use `--headless` on `run`/`score`/`catalog` for in-process execution without UI.

The workspace root (`pyproject.toml` at repo root) is a non-published wrapper named `just-prs-workspace`. It depends on all three subprojects and **must re-export all CLI entry points** from subprojects so that every command is available via `uv run <name>` from the workspace root. The pipeline CLI has four main commands: `pipeline run` (full pipeline with Dagster UI), `pipeline score` (score new PGS IDs and push percentiles; alias `score-and-push`), `pipeline catalog` (catalog pipeline with Dagster UI), and `pipeline launch` (Dagster UI only, no specific job pre-selected). All four launch the Dagster UI by default. Use `--headless` on `run`/`score`/`catalog` for in-process execution without UI. Tests live in `just-prs/tests/`.

## Agentic Capabilities & Test Genomes

This repository is built with **AI-first / Agentic workflows** in mind. If you are an AI coding agent (like Claude Code, Cursor, Codex, etc.) working in this workspace, you should know that:

1. **Model Context Protocol (MCP)**: The repository is paired with **[just-prs-mcp](https://github.com/dna-seq/just-prs-mcp)**, which exposes the core library's capabilities (catalog search, VCF normalization, PRS computation, absolute risk estimation, and reference panel scoring) as standard MCP tools.
2. **Pre-configured Test Genomes**: For testing, benchmarking, or demonstration purposes, two public whole-genome sequencing (WGS) datasets are pre-configured and documented:
   - **Anton Kulaga's Genome** (CC0 / Public Domain): [Zenodo Record 18370498](https://zenodo.org/records/18370498)
     - VCF File: `antonkulaga.vcf` (~482 MB)
     - Direct URL: `https://zenodo.org/api/records/18370498/files/antonkulaga.vcf/content`
   - **Livia Zaharia's Genome** (CC-BY-4.0): [Zenodo Record 19487816](https://zenodo.org/records/19487816)
     - VCF File: `SIMHIFQTILQ.hard-filtered.vcf.gz` (~349 MB)
     - Direct URL: `https://zenodo.org/api/records/19487816/files/SIMHIFQTILQ.hard-filtered.vcf.gz/content`

### Quick Play for Agents:
If you need to verify or demonstrate any PRS functionality, do not hesitate to download or use these genomes.
- If the `just-prs-mcp` server is running, you can use the `download_sample_genome` tool with `sample="anton"` or `sample="livia"`.
- If you need to run tests or benchmarks, you can use the cached Zenodo download helpers already present in the test suite and benchmark scripts.
- **LLM prompts:** `uv run prs prompt intelligence --vcf Anton=anton --vcf Livia=livia` prints the same multi-sample interpretation prompt the UI Ask-AI buttons use (progress on stderr, prompt on stdout). Pipe it into an agent (`| claude`) or pass `--assistant claude --url`. From already-computed JSON: `uv run prs prompt intelligence --results family.json`. Add `--reference-restoration wgs` to score with the WGS fill (default `off`, same as `prs compute` / `prs plot`). Why default is off, why gVCF never restores, and why two intelligence HTML reports can disagree: [docs/reference-restoration.md](docs/reference-restoration.md).

**ALL PIPELINE COMMANDS LAUNCH DAGSTER UI BY DEFAULT (CRITICAL).** `pipeline run`, `pipeline score`, `pipeline catalog`, and `pipeline launch` all start the Dagster webserver with monitoring UI. Headless in-process execution is only available via the explicit `--headless` flag on `run`/`score`/`catalog`. The Dagster UI URL (`http://<host>:<port>`) must always be printed prominently at startup. The startup sensor's `jobs=` allowlist must include every job a dedicated command submits — `score_and_push` is required for `pipeline score` (a missing name raises `Expected one of: [...]` and the run never starts).

**EVERY CLI THAT STARTS A SERVER MUST PRINT ITS URL (CRITICAL).** When any CLI command starts a web server or UI (Reflex UI via `uv run ui` or `uv run start`, Dagster UI via `pipeline run`/`catalog`/`launch`), the URL (`http://<host>:<port>`) must be printed prominently in the first lines of output so the user always knows where to open their browser.

**ALL CLIs LOAD `.env` VIA `python-dotenv` AT STARTUP (CRITICAL).** Both `prs_ui.cli` and `prs_pipeline.cli` call `load_dotenv()` before reading any configuration. Users override defaults by setting env vars in `.env` (see `.env.template`). Key config env vars: `PRS_UI_HOST`, `PRS_UI_PORT` (Reflex frontend, default `0.0.0.0:3000`), `PRS_UI_BACKEND_PORT` (Reflex backend, default `8000`; frontend and backend ports must both be passed explicitly to Reflex after port conflict resolution), `PRS_UI_DATA_DIR` (runtime data root for UI uploads, default `./data` from the directory where the launcher was invoked, so `uvx` runs never write into the installed package), `PRS_UI_PRESELECT_VCF` (optional local VCF path used only by `uv run preselect`), `PRS_UI_PRESELECT_QUERY` (optional `uv run preselect` text query that preselects matching PGS IDs, e.g. `diabetes`), `PRS_PIPELINE_HOST`, `PRS_PIPELINE_PORT` (Dagster UI, default `0.0.0.0:3010`), `PRS_CACHE_DIR`, `HF_TOKEN`, `PRS_PIPELINE_PANEL`, `PRS_PIPELINE_STARTUP_JOB`, `PLINK2_BIN` (path to the plink2 binary — **build-time only**, used by the ancestry-model pipeline for LD-pruning; resolved `PLINK2_BIN` > PATH > `<cache>/plink2/plink2`; runtime ancestry inference never needs it), `PRS_ANCESTRY_PANELS` / `PRS_ANCESTRY_BUILDS` (comma-separated panels/builds the ancestry-model build covers; default both panels, **GRCh38 only** — GRCh37 samples are lifted to GRCh38 at inference, so a native GRCh37 ancestry model is redundant), `PRS_DUCKDB_MEMORY_LIMIT` (DuckDB per-connection memory cap for pvar joins, e.g. `"8GB"`; default: 50% of total RAM), `PRS_DUCKDB_MEMORY_PERCENT` (percentage of total RAM for DuckDB if `PRS_DUCKDB_MEMORY_LIMIT` is not set, default `50`), `PRS_GENO_CHUNK_SIZE` (override auto-sized genotype chunk, default auto), `PRS_MEMORY_SAFETY_PERCENT` (percent of total RAM kept as safety floor, default `10`), `PRS_MEMORY_SAFETY_MIN_MB` (minimum safety floor in MB, default `512`), `PRS_SAMPLE_SCORE_MEMORY_PERCENT` (worker RSS budget as a percent of RAM, default `65`), `PRS_SAMPLE_SCORE_MEMORY_LIMIT_GB` (optional explicit worker RSS cap in GB), `PRS_SAMPLE_SCORE_CHECKPOINT_SIZE` (PGS IDs per atomic checkpoint part, default `10`), `PRS_SCORING_JOIN_CHUNK_SIZE` (DuckDB scoring-file rows per join chunk; unset = auto-sized from available RAM between `250000` and `2000000`), `PRS_SAMPLE_SCORE_LARGE_VARIANT_THRESHOLD`, `PRS_SAMPLE_SCORE_LARGE_RECYCLE_RSS_GB` (variant count that forces a singleton public-sample checkpoint, default `1000000`), `PRS_SAMPLE_SCORE_WORKERS` (parent concurrency, default `1`), `PRS_SAMPLE_SCORE_INPROCESS` (set `1` to score checkpoints in-process for tests), `PRS_SAMPLE_SCORE_RETRY_FAILED` (set `1` / `pipeline sample-scores --retry-failed` to re-score failed checkpoint rows while keeping successful cache and continuing into missing IDs), `PRS_SAMPLE_SCORE_REPAIR_INVALID` (set `1` / `pipeline sample-scores --repair-invalid` to quarantine parts whose ok rows fail numeric invariants or whose scoring fingerprints drifted, then rescore only those parts), `PRS_SAMPLE_SCORE_DIGEST_BUDGET_MINUTES` (minutes `public_sample_runtime_results` spends filling the logical scoring-digest cache per run, default `60`; B3), `PRS_PIPELINE_PROGRESS_EVERY` (Dagster compute-log interval for long batch jobs, default `10`; hours-long jobs such as `public_sample_scores_job` must honor this — do not accept and ignore it), `PRS_MEMORY_SAMPLE_INTERVAL` (process-tree RSS sample interval in seconds, default `1`), `PRS_HARMONIZED_PENALTY` (quality penalty multiplier for harmonized cross-build PRS scores, float 0-1, default `0.90`; set to `1.0` to disable), `PRS_SAMPLE_SCORES_REPO` (Hugging Face dataset of published public-genome PRS plus catalog evidence tables, default `just-dna-seq/prs-sample-scores`), `PRS_EVIDENCE_ALLOW_NETWORK` (set `0`/`false`/`no` to skip OLS / Europe PMC / guideline URL confirmation in `pipeline evidence`; default on), `PRS_INTEGRATION_ALLOW_NETWORK` (set `0`/`false`/`no` to fail closed if a pinned sample-score integration source is not already staged; default on), `PRS_INTEGRATION_PARENT_COMMIT` (optional override of the six-path integration publish parent; default `pins.INTEGRATION_PARENT_REVISION`, the prs-sample-scores head after the last integration publish, moved with each pin change and each publish; the published docs still name the runtime/evidence revision `SAMPLE_SCORES_REVISION`), `PRS_CURATION_MAX_AGE_HOURS` (re-pull the published curation tables when the cached copy is older, default `24`; `0` = once per catalog instance), `PRS_CURATION_DIR` (read a local `prs curation build` output instead of the HF curation tables; nothing is pulled while set), `PRS_CATALOG_MAX_AGE_HOURS` (how often an installed catalog asks HF whether the published cleaned metadata is newer than its own copy, default `24`; `0` = at every catalog load). When adding new configurable values, always read them from env vars with sensible defaults, document them in `.env.template`, and mention them in `AGENTS.md`.

**CRITICAL: All subproject CLI entry points must be registered in the workspace root `pyproject.toml` `[project.scripts]`.** When adding a new CLI entry point to any subproject, always add it to the root `pyproject.toml` as well. Users run commands from the workspace root with `uv run <script>`, and scripts not registered at the root level will not be found. Current entry points:

| Script | Entry point | Subproject |
|--------|-------------|------------|
| `prs` | `just_prs.cli:run` | `just-prs` |
| `just-prs` | `just_prs.cli:run` | `just-prs` |
| `ui` | `prs_ui.cli:launch_ui` | `prs-ui` |
| `start` | `prs_ui.cli:launch_ui` | `prs-ui` (alias of `ui`, general startup) |
| `preselect` | `prs_ui.cli:launch_preselect_ui` | `prs-ui` (loads configured test VCF and preselects matching scores) |
| `pipeline` | `prs_pipeline.cli:app` | `prs-pipeline` |

### Optional dependencies

`just-vcf[ancestry]>=0.1.0` is a core dependency. Set `JUST_VCF_CACHE_DIR` to override the reader spill directory (default `<cache>/just-vcf`). Spills contain genotype data.

`just-dna-format>=0.15.0` is a core dependency (desk #993): the schema of just-dna annotation modules, which the module reader (A5, [docs/module-consumer-plan.md](docs/module-consumer-plan.md)) validates a module's model terms and score references against. Pure Python (pydantic, cryptography), so it installs on Windows. `just-dna-compiler==0.15.3` is a **dev** dependency only (just-dna-format 0.15.3 in the lock): the module-reader tests compile the vendored reference examples (`just-prs/tests/fixtures/modules/`, from its tag v0.14.2, byte-identical at v0.15.0) with it, offline.

`pgenlib` is **optional** — it is only needed for reference panel operations (`.pgen` file reading, batch scoring). `duckdb` is a **core dependency** since `compute_prs_duckdb()` (the default UI engine) uses it for variant-matching joins and weighted-sum aggregation. The core PRS computation from VCF, scoring file parsing, `PRSCatalog`, quality assessment, and all UI components require `duckdb` but work without `pgenlib`.

Install the `reference` extra when you need reference panel features:

```bash
pip install just-prs[reference]
# or in pyproject.toml:
"just-prs[reference]>=0.3.8"
```

**Why is pgenlib optional?** `pgenlib` requires C compilation and does not ship Windows wheels. Making it optional allows `just-prs` to be used on Windows (e.g. in `just-dna-lite`) for VCF-based PRS computation without requiring a C compiler. Functions that need `pgenlib` raise a clear `ImportError` with installation instructions when called without the extra.

`pyliftover` is **optional** too, in a separate `liftover` extra (`pip install just-prs[liftover]`), needed only for GRCh37⇄GRCh38 coordinate liftover (`just_prs.liftover`). Unlike `pgenlib`/`pysam` it is **pure-Python with no `sys_platform` marker**, so it installs everywhere including Windows; it is lazy-imported and raises a clear `ImportError` when missing. The workspace root depends on `just-prs[reference,liftover]`.

**Windows: pgenlib is excluded by an environment marker (CRITICAL).** The `reference` extra is declared as `"pgenlib>=0.93.0; sys_platform != 'win32'"` in `just-prs/pyproject.toml`. This means even though both the workspace root and `prs-pipeline` depend on `just-prs[reference]`, a Windows `uv sync` / `uv run ui` resolves **without** pgenlib and never attempts the (failing) MSVC build. The bundled libdeflate C in pgenlib 0.94.0 does not compile with MSVC even when Visual C++ Build Tools are installed (it tries to build ARM-only sources on x64), so excluding it on Windows is the only robust option. The marker propagates everywhere `[reference]` is used, so the **entire workspace is installable on Windows** — only the reference-panel / `.pgen` features are unavailable there. Windows users who need reference scoring or the pipeline should use **WSL or Linux**. When changing reference dependencies, keep this `sys_platform != 'win32'` marker and run `uv lock`; verify with `uv export --python-platform x86_64-pc-windows-msvc` that pgenlib is absent on Windows and `uv tree --package just-prs` that it is present on Linux/macOS.

### Key modules

| Module | Purpose |
|--------|---------|
| `just_prs.prs_catalog` | **`PRSCatalog`** — high-level class for search, PRS computation, and percentile estimation using cleaned bulk metadata (no REST API calls). Persists cleaned parquets locally with HuggingFace sync; percentile lookup refreshes reference distributions from HF on miss; `reference_data_status()` reports whether precomputed reference data exists for a PGS ID, which superpopulations are available, and whether source is local cache vs HF sync. |
| `just_prs.cleanup` | Pure-function pipeline: genome build normalization, column renaming, metric string parsing, performance metric cleanup, publications cleanup, development-ancestry aggregation. `clean_score_development_samples()` collapses the `score_development_samples` sheet (up to ~75 rows/PGS across the GWAS-discovery and Score-Development/Training stages) into one row per `pgs_id` with the **development** ancestry (distinct from the *evaluation* ancestry): `dev_ancestry_broad` (dominant, sample-weighted), `dev_ancestries`, `dev_ancestry_distribution` (JSON `{ancestry: fraction}`), `dev_is_multi_ancestry`, `dev_sample_size` (larger of GWAS/training stage totals), and per-stage breakdowns. This is the F19/F21 development-ancestry surface (the structured input a score×sample×panel coherence veto would read; the veto itself stays deferred P3). |
| `just_prs.absolute_risk` | Absolute risk estimation from PRS z-scores and population prevalence. Two methods: OR-per-SD (`estimate_absolute_risk_or`) and AUC-bivariate-normal (`estimate_absolute_risk_auc`). Facade `estimate_absolute_risk` picks the best available method. **Only a population prevalence (`lifetime`/`point`) yields an absolute figure** ([#19](https://github.com/dna-seq/just-prs/issues/19)): `is_population_prevalence` is the one gate, failing closed (`cohort`, empty or missing type → none); a withheld bundle has `status` `withheld_no_population_prevalence`, no estimates, the h² values and the prevalence-free `odds_ratio_vs_average` (`OR^z` or `exp(d·z)`); rows show `NO_POPULATION_PREVALENCE` ("N/A (no population prevalence)"). **A figure for one sex is given to that sex only ([#22](https://github.com/dna-seq/just-prs/issues/22)):** `absolute_risk_bundle(..., sex=)` withholds it (`withheld_sex_specific`) from the other sex and where no sex is given; result rows take the sex from their `karyotype` (`sex_from_karyotype`: XX / XY, else none). **A score mapped to several traits gets no one trait's figure** (`withheld_several_traits`, `ontology.names_several_traits`): the cleaned `trait_efo_id` joins them with `|` (508 of 5,337 scores), `normalize_trait_id` reads the first only, and "endocrine and diabetes diseases" is not diabetes; the odds ratio stays, and the integration does the same. Every shown figure names what the population average counts (`prevalence_basis_text`: lifetime risk or share who have or had it, the sex, the ages; `prevalence_basis` on bundles and rows), and a trait summary aggregates rows of one basis only, since a lifetime risk and a current share do not compare. Until a table built with the seed is published, every published prevalence is a cohort case share. See [methodology doc](docs/absolute-risk-methodology.md). |
| `just_prs.prevalence` | Prevalence data sourcing and consolidation. 3-tier merge: curated population figures, `just_prs/trait_prevalence_seed.csv` inside the package (Tier 1; 29 traits; one row per trait ID, each copied from one published source whose link ends `source_detail`, never estimated; `test_prevalence_seed.py` holds the rules) > GWAS Catalog cohort fractions (Tier 2) > PGS eval cohort fractions (Tier 3). `build_prevalence_table()`, `pull_prevalence_from_hf()`, `push_prevalence_to_hf()`, `query_ols_xrefs()`, `build_efo_xrefs()`. |
| `just_prs.gwas` | GWAS Catalog bulk data download and parsing. `download_gwas_studies()` fetches the bulk TSV and parses case/control counts from free-text sample descriptions. `download_gwas_trait_mappings()` fetches trait-to-EFO mappings. `build_gwas_trait_summary()` joins and aggregates per-EFO-trait. |
| `just_prs.hf` | HuggingFace Hub integration: `strand_flips_filename(build)` / `push_strand_flips()` / `pull_strand_flips()` (the strand-flip table, `data/reference/strand_flips[_<build>].parquet`, modelled on the reference-allele universe); `pull_cleaned_parquets()` pulls cleaned metadata parquets from `just-dna-seq/pgs-catalog` (`data/metadata/`); `push_pgs_catalog()` uploads combined metadata+scores to `just-dna-seq/pgs-catalog` and rewrites `data/metadata/scores.parquet` to parquet-first scoring links (`ftp_link`) while preserving original EBI links in `ftp_link_ebi`. |
| `just_prs.normalize` | `normalize_vcf` writes the stable one-based parquet, applies FILTER, declared FORMAT/DP and QUAL thresholds and records caller, karyotype, ploidy, `absence_means` and `normalization_version`. UI, canary and sample-score caches use `normalized_cache_is_current`. |
| `just_prs.prs` | `compute_prs()` / `compute_prs_duckdb()` / `compute_prs_batch()` — core PRS engines. Two engines: **polars** (lazy in-memory, default for API) and **DuckDB** (SQL, spills to disk, default in UI). Scoring files larger than `PRS_SCORING_JOIN_CHUNK_SIZE` (auto-sized from free RAM, 250_000–2_000_000) are joined in bounded chunks with `check_memory_pressure` before each slice — the same idea as 1000G genotype chunking, so a 9.5M-variant score cannot native-crash one LEFT JOIN. `PRSEngine` str enum (`POLARS`, `DUCKDB`) for type-safe engine selection and `GenotypeInputMode` str enum (`AUTO`, `VARIANT_ONLY`, `ALL_SITES`, `PLINK_PRESENT_ONLY`) for absent-locus semantics. `compute_prs_duckdb()` accepts `genotypes_parquet` (preferred — DuckDB reads directly) or `genotypes_lf`, plus `memory_limit` param (falls back to `PRS_DUCKDB_MEMORY_LIMIT` env var, then 75% of RAM). **`prepare_genotype_tables(samples) -> PreparedGenotypeTables`** materializes each genome parquet as a DuckDB table on one connection (same idea as `prepare_reference_universe`); `compute_prs_duckdb(..., genotype_tables=, genotype_table_key=)` then only swaps the scoring relation. The sample-scores worker loads all genomes once and keeps them across PGS IDs. Both engines support standard additive (`effect_weight`) and per-dosage (GenoBoost) weight formats, theoretical stats, and percentile computation. `is_dosage_weight_format()` detects the format; `_normalize_scoring_columns()` handles both transparently. Both engines accept **`reference_restoration: RestorationScope`** (`bool \| Chip \| Path \| pl.DataFrame`, default `False`) + `reference_universe_path=` to restore a missing `reference_allele` from the precomputed `reference_allele_universe.parquet` so absent loci score as hom-ref — **scope-gated** (variant-only only): `False` = off; `True` = whole universe (WGS — the universe index *is* the eligible set, no duplication); `Chip` = chip-typed positions ∩ universe (arrays); `Path`/`DataFrame` = a custom `(chrom,pos)` set (embedder escape hatch). `_normalize_restoration_scope()` resolves the scope (build-gated for `Chip` — no-op + log when no build-matched manifest **or** no published universe for that build; GSA now ships both A2/GRCh38 and A1/GRCh37 manifests, so `Chip` scope unlocks per build as soon as that build's universe is published); `_apply_reference_resolution()` fills only null `reference_allele` from the eligible REF set and records `variants_ref_resolved_panel`/`_fasta` (subsets of `variants_assumed_hom_ref`); **the restoration join runs in DuckDB SQL, never in polars** — the universe is `read_parquet`-ed inside the join so DuckDB streams and spills it under the connection's `memory_limit`, the same reason the reference-panel path scans the 75M-row `.pvar` instead of loading it. Polars cannot join 34M rows without hashing them on the heap even from a `LazyFrame`, which is what made this the peak-RSS step: measured on a 6.9M-variant score, the polars join was 3.3 s / 7.6 GB against 2.1 s / 3.2 GB in SQL. A scope is a SQL semi-join against the registered position set (a chip is ~648K positions, bounded); the universe itself is never registered. **Prepare-once / dependency injection (perf, F-restore-once):** the universe is catalog-wide and identical for every score, so re-parsing + re-joining it per score dominated multi-score runs (~8.4→~1.2 s/score). **`prepare_reference_universe(source, *, genome_build, scope=None) -> ReferenceUniverse`** resolves it **once** and keeps it as a `LazyFrame` plus its parquet `source_path` — the handle is **never materialized in Python** (holding the `DataFrame` cost ~2.7 GB resident per worker and bought nothing, since the SQL join reads the parquet directly); an injected `DataFrame`/`LazyFrame` is streamed to a temp parquet so DuckDB always has a path to read; pass the handle into `compute_prs`/`compute_prs_duckdb`/`compute_prs_batch` (+ `PRSCatalog.*`) via **`reference_universe=`** — it takes precedence over `reference_universe_path`, skips the re-parse, and the scope is baked in (the handle's presence **is** the restoration intent, so an embedder can fully own universe loading/subsetting). `compute_prs_batch` (module + `PRSCatalog`) builds the handle **once before the loop** when restoration is on and none was injected, so even the non-injecting batch pays the universe cost once; the corrupt-cache retry path now threads restoration too. `PRSCatalog.prepare_reference_universe(genome_build, *, reference_restoration=)` HF-pulls + parses the build-aware universe into a handle. Restoration stays variant-only-gated; in DuckDB the genotype mode is resolved up front (cheap schema probe) so restoration is skipped outside variant-only. The universe filename is **build-aware** via `hf.reference_allele_universe_filename(build)` (GRCh38 keeps the historical unsuffixed `reference_allele_universe.parquet` for back-compat; other builds are `_<build>`-suffixed, e.g. `reference_allele_universe_GRCh37.parquet`); `PRSCatalog._reference_universe_path(genome_build)`, `hf.push_/pull_reference_allele_universe(..., genome_build=)`, and `array_scoring._resolve_array_restoration` all resolve it per build. **Default OFF, caller opts in** — `True` is correct only for genome-wide variant-only WGS (validated: coverage ~27%→~99.9%, `variants_unscorable_absent` ~7.5M→~6.6K); unknown → off; arrays → `Chip` (a blanket `True` on an array would phantom-hom-ref untyped off-chip positions). Degrades to no-op when the universe is unavailable. `PRSCatalog.compute_prs/compute_prs_batch` thread the scope + lazily pull the universe; CLI `prs compute --reference-restoration [off\|wgs\|<chip>]` (default off). Rebuild/publish via `scripts/build_reference_allele_universe.py [--push] [--genome-build GRCh38\|GRCh37]` (the build script sets `PRS_PIPELINE_GENOME_BUILD`, which drives the build-parameterized universe assets). **Full flow + the gz edge case: [docs/vcf_flow.md](docs/vcf_flow.md).** GRCh37 universe build: [docs/grch37-universe-build.md](docs/grch37-universe-build.md). **Build-mismatch guard:** all three engines (+ `PRSCatalog`) take **`sample_build=`** (`_assert_sample_build_matches`); set + differing from `genome_build` ⇒ **raise** instead of silently matching ~0 across builds. `prs compute` auto-detects via `detect_genome_build(vcf)` (None ⇒ no guard). Remedy a real mismatch by lifting (`compute_array_prs(target_build=)` / `liftover.lift_frame`). |
| `just_prs.contributions` | **Per-variant PRS contributions** — `extract_prs_contributions()` joins a scoring file to a genome in DuckDB (same dosage / restoration / chunking rules as `compute_prs_duckdb`) and writes one parquet row per scoring variant (`chrom`, `pos`, `rsid`, `effect_weight`, `dosage`, `contribution`, `strand_flipped`, `status`, `contribution_share`; `strand_flips=` as in the engines, #16). `compute_prs` / `prs compute` only return a scalar score plus match counts — they do not keep contributor rows. Extract-only: `--min-contribution-pct` can drop tiny-weight scoring rows before the join; `--top-n` / `top_n` keeps this sample's N largest `\|contribution\|` after the join. **Neither filter touches `compute_prs` / `prs compute` / `score_and_push`.** `scoring_contract=ScoringContract.STRICT` resolves each row as the strict engine does (A5, [docs/module-consumer-plan.md](docs/module-consumer-plan.md)): `observed`, `callable_reference` (absent inside the caller's callable set, variant-only input only), `no_call`, `ploidy_conflict`, `allele_mismatch`, or `unscorable` with a null dosage (missing, never a zero dose); `maf_fill`, `True` and a `Chip` are refused; an all-sites input writes present records only, so a term with no row is missing. The kept rows sum to the strict engine's score; `PRSContributionResult.scoring_contract` names the contract. Import `from just_prs.contributions import extract_prs_contributions`; CLI `prs contributions --vcf anton --pgs-id PGS000001 --top-n 500 -o contrib.parquet`. |
| `just_prs.strand` | **Strand-flipped SNV rows ([#16](https://github.com/dna-seq/just-prs/issues/16)), decided once per scoring row from the reference panel's site alleles.** The rule (pgscatalog-match defaults) is in "Matching is allele-aware" below. `decide_strand_flips(rows, pvar)` (DuckDB over a pvar parquet or an in-memory pvar frame) and `decide_strand_flips_on(con, rows_relation, pvar_source)` return the flip table (`STRAND_FLIP_COLUMNS`: `pgs_id, chrom, pos, effect_allele, other_allele, flipped_effect_allele, flipped_other_allele`; key `STRAND_FLIP_KEY`, `other_allele` null when not given); `scoring_rows_for_flips` (raw file) / `normalized_rows_for_flips` (normalized frame) give its keys; `site_bits_sql` (a site's A/C/G/T bit set, PAR as X), `flip_case_sql`, `strand_flip_rows_sql`, `register_macros` are the SQL. `flips_for_score(table, pgs_id)` and `apply_strand_flips(normalized_lf, flips)` complement a listed row (effect, one-base other and author reference allele; `other_candidates` becomes the flipped author other allele; order kept) and add `strand_flipped`. `build_strand_flip_table(scores_dir, pvar_parquet, out_path, build)` streams the cached scoring parquets into `strand_flips[_<build>].parquet` (panel site bits written once, rows joined in batches) → `StrandFlipBuildStats`. `StrandFlips` = DataFrame \| LazyFrame \| Path. |
| `just_prs.panel_rows` | **How the panel reads a scoring row where its place alone does not say ([#24](https://github.com/dna-seq/just-prs/issues/24)).** The reference-allele universe holds one REF per place, so a place whose panel records have several (an indel beside another record; 991,188 places) has none: an absent row there was unscorable for a reader while the curve counted it (anton: PGS004895 at the 25th percentile instead of the 58th). `build_panel_row_table(scores_dir, pvar_parquet, out_path, build)` writes `panel_rows[_<build>].parquet`: `ref` of the panel record `_count_rows_once` picks for rows at such places, and `matched` False for rows at a panel place that no record matches. Exceptions only (5.0 M rows, 19 MB for GRCh38, 4 minutes): every other row is told by its place. The key is the row **after strand flips** (`chrom, pos, effect_allele, other_allele, other_candidates, has_other`, upper-cased), without a PGS ID; `has_other` is whether the file has an `other_allele` column, since the curve matches nothing on an empty cell and any record of the effect allele without the column. `prepare_reference_universe(..., panel_rows=)` carries it, by default the build's file beside the universe parquet; both engines and `contributions` fill a missing `reference_allele` from it before the universe's, under the same scope. The `panel_rows` pipeline asset builds it and `hf_panel_rows` publishes it to `data/reference/` in `just-dna-seq/pgs-catalog`, in the same jobs as the strand flips; `PRSCatalog` and `prs module score` pull it with the universe (`hf.ensure_panel_rows`, kept current as the flip table is), the CLI result-cache token names it and `reference_universe_fingerprint` hashes it, so a score made without it is recomputed. **It also says what the curve is compared with (point 2):** a row the panel does not hold counts in the reader's sum and for nobody on the curve (anton: PGS000081 at the 99th percentile with its two such rows, the 62nd without). Both engines sum `PRSResult.panel_score` over only the rows the curves counted, with `variants_outside_panel` and `weight_mass_outside_panel`; `score` never changes. `percentile_full(..., panel_score=)` / `percentile()` / `absolute_risk_from_score` use it against the reference panel only, never against a passed mean / SD, quantiles or theoretical statistics, and `enrich_prs_result`, the CLI, the canary audit, custom files and the sample-score integration pass it (`RuntimeResultRow` carries it, `PART_SCHEMA_VERSION` 3; 4 since the scoring fingerprint is of contents). A row is outside (`_outside_panel`, `prs._duckdb_scoring_relation` ⇄ `_apply_reference_resolution`) when the table says `matched` False, or when the universe's `ref_source` is `fasta` / `unresolved`, the table does not know the place and it is not in chrX PAR. **The panel sum counts the curve's own change, never its letters:** at a repeat the panel can hold both T>TTTTA and TTTTA>T, and the curve counts a row on one of them, so a person with the deletion is 0/0 in the insertion's record; matching their letters gave them one copy (anton: PGS000097 at the 69th percentile instead of the 59th). `_record_events_sql` / `_panel_copies_polars` count, over all the person's records at the place, the called alleles that are the counted record's REF and ALT without the letters both end in (`prs_event`, so a joined `CAAA>C,CAA` is read allele by allele); the row's panel dose is those copies, or the ploidy minus them on the REF. A row whose file has no `other_allele` column, on its REF, loses a copy to any ALT of its own kind from that REF. Rows whose dose is missing or a frequency's, PAR places the universe labels `fasta`, and records whose `ref` is not a REF (arrays) keep the score's dose. Which kind of record such a row was counted on is `counted_snv` in the table: the curve takes the place's SNV record and, where there is none, its insertion, whatever `hm_inferOtherAllele` says, so the table also lists the rows whose letters say the other kind (21,582 rows of 374 published scores, up to 7% of a score's weight). `score` never changes: the file does not say which event its weight belongs to. **`ref_source` alone never proves it:** the universe reads the panel's PAR1/PAR2 contigs as absent and labels places with several REFs `fasta` too (of 82,263 `fasta` rows in 251 scores the curves counted 3,667). The three fields are None, and `score` is compared as before, without the table or with restoration off (no universe handle or path); an all-sites / gVCF input given a universe gets them and still has nothing filled. Published for GRCh38 since 2027-01-01 (pgs-catalog commit 1ed924c4); without the file, or for GRCh37, nothing changes. Tests: `just-prs/tests/test_panel_rows.py` (ground truth: the curve's matcher), `prs-pipeline/tests/test_panel_rows_asset.py`. |
| `just_prs.reference` | Reference panel utilities and pgen operations: `download_reference_panel()` (panel-aware: `panel="1000g"` or `"hgdp_1kg"`), `parse_pvar()` (parse .pvar.zst with parquet caching), `parse_psam()` (parse .psam sample files), `read_pgen_genotypes()` (extract genotypes from .pgen via pgenlib), `match_scoring_to_pvar()` (allele-aware variant matching via polars — standalone use only), `compute_reference_prs_polars()` (single-PGS scoring using pgenlib + numpy; uses DuckDB for variant matching against pvar parquet to avoid loading 75M rows into memory), `compute_reference_prs_batch()` (memory-efficient batch scoring: resolves panel once via `_ResolvedRefPanel`, uses DuckDB for variant matching, aggregates distributions per PGS ID immediately and discards raw scores, returns `BatchScoringResult`), `compute_reference_prs_plink2()` (legacy, for cross-validation), `aggregate_distributions()`, `aggregate_sex_aware_distributions()` (per-sex curves, below), `distribution_quality_issues()` (one row per non-finite/zero-variance distribution anomaly for manual triage and exclusion decisions), `enrich_distributions()` (join distributions with cleaned metadata: traits, EFO, AUROC, OR, C-index, ancestry), `ancestry_percentile()`, `ReferencePanelError`. Panel-aware constants: `REFERENCE_PANELS` dict, `DEFAULT_PANEL = "1000g"`. Result models: `ScoringOutcome` (per-ID outcome), `BatchScoringResult` (panel, distributions_df, outcomes, quality_df, distribution_issues_df — no raw scores held in memory). `_ResolvedRefPanel` caches file paths, psam, and variant count once per batch; variant matching uses DuckDB to scan the pvar parquet (~434 MB on disk) without materializing 75M rows in polars (~6 GB). Also hosts the **reference-allele FASTA resource** (precompute-only): `REFERENCE_FASTA` registry (Ensembl primary assembly per build, release via `PRS_ENSEMBL_RELEASE`), `download_reference_fasta()` (streams the `.fa.gz`, decompresses to a plain `.fa` since faidx cannot index plain-gzip, builds `.fai` via `pysam.faidx`), `reference_fasta_path()`, and `REFERENCE_FASTA_CHR1_LENGTH` (chr1-length build fingerprint for the contig/build guard). **Sex-aware reference curves:** pgenlib returns a haploid call as 0/2, so the legacy `score` counts a man's X and Y and everyone's MT twice. `compute_reference_prs_polars` also writes `score_copies` (`XChromosomeCoding.COPIES`) and `score_dosage_compensation` (a man's non-PAR X 0..2, Y and MT once, as PLINK2) plus `sex` from the psam (`parse_psam` maps SEX 1/2 to male/female) in one pass, via `_one_copy_deltas` over the chunk's X/Y/MT rows only; a het there is a no-call; per-dosage-weight scores with one-copy rows get null one-copy scores. The batch writes `{panel}_distributions_by_sex.parquet` (pgs_id × superpopulation × x_coding × sex: `all` always, `male`/`female` only for a score with matched non-PAR X or Y rows, since elsewhere the sexes score alike and a half-size curve — 224 to 459 samples per sex and superpopulation in 1000G — only adds noise) beside the unchanged legacy `{panel}_distributions.parquet`; a cached per-PGS `scores.parquet` whose `scores_version` is below `REFERENCE_SCORES_VERSION` (2: genotype chunks summed in float64, since the chunk size follows free RAM and float32 chunk sums moved ~1M-variant curves by up to 4e-4 SD between runs) is stale and recomputed. The panel's PAR1/PAR2 contigs are matched as X (they were never matched before). **One scoring row counts once** (`_count_rows_once`, [#13](https://github.com/dna-seq/just-prs/issues/13), `REFERENCE_SCORES_VERSION` 3): the panel splits a multi-allelic site into one record per ALT and can hold an indel pair both ways (T>TAA and TAA>T), and every record matching a row used to add its weight again (PGS000059 by ~0.7 SD). The row's own record is an SNV record for a base, then one whose other allele is a candidate, then the lowest (REF, ALT), as the sample engines pick; for a REF effect allele the site's other ALTs are subtracted, so the dose is 2 minus every ALT copy. `variants_matched` counts rows, never records. Per-dosage weights take the row's own record only; `match_mode="id"` keeps PLINK2's every-ID behaviour. **Strand-flipped rows are matched as their complements** ([#16](https://github.com/dna-seq/just-prs/issues/16), `REFERENCE_SCORES_VERSION` 4): `match_scoring` decides each chunk's flips from the panel records it reads and records `variants_strand_flipped`; see `just_prs.strand`. The sample file is picked by build: a panel directory holds both builds' psam with different samples. |
| `just_prs.liftover` | **GRCh37 ⇄ GRCh38 coordinate liftover** — canonical wrapper around pure-Python `pyliftover` + UCSC chain files (do not import `pyliftover` directly). `normalize_build()` (reuses `cleanup.BUILD_NORMALIZATION`; 37/38 only), `LiftOver.lift_position()` (strand-`+` only) / `lift_position_full()` / `lift_records()` → `LiftRecordResult(lifted, dropped)` with `liftover_reason ∈ {missing_coordinates, invalid_position, unmapped, strand_flipped}`, `get_liftover()` (lru-cached), `liftover_preflight()`, `download_chain_file()`, `lift_frame(df, src, tgt)` → `(lifted, dropped)` (vectorized polars lift; dropped rows carry `liftover_reason`). 1-based VCF coords in/out; `chr`-style round-tripped. Chains auto-download to `<cache>/liftover/`. **Chip-agnostic** (chip-extension contract). Optional `[liftover]` extra (`pyliftover>=0.4`, pure-Python → installs on Windows, no marker); lazy-imported via `_require_pyliftover()`. Design borrowed from genomi's `runtime/liftover.py`. Wired into the array lift bridge (`array_scoring.compute_array_prs(target_build=...)`). |
| `just_prs.reference_allele` | **Reference-allele resolution** for absent PGS scoring variants (the F15 coverage lever). `resolve_reference_alleles(positions_df, genome_build, *, panel_pvar_path=, fasta_path=)` resolves the REF base at a set of `(chrom,pos)` positions in two tiers: **panel** (reference-panel `.pvar` REF via DuckDB scan — free, indel-correct) then **FASTA** (single-base SNV faidx via `pysam` for the long tail). Returns `(genome_build, chrom, pos, ref, ref_source ∈ {panel, fasta, unresolved})`. FASTA tier resolves single-base SNV only (multi-base/indel positions stay `unresolved`); a contig/build mismatch (chr1-length fingerprint) **fails loudly** rather than injecting a wrong base. Self-contained / extractable into a future `just-vcf-ops`. `ref_source` is a `RefSource` StrEnum. Built once into `reference_allele_universe.parquet` by the pipeline and consumed at runtime by `prs.py` via `reference_restoration` (see the `just_prs.prs` row). |
| `just_prs.karyotype` | **Sex-chromosome karyotype of one sample.** `infer_karyotype(genotypes_lf, build)` / `infer_karyotype_from_file(path, build)` (cached per file version; parquet or VCF) → `KaryotypeCall` (`Karyotype` XX/XY/XXY/X0/unknown + evidence). X copies from non-PAR X heterozygosity relative to the same file's autosomes (anton XY 0.088, livia XX 0.96; a haploid-written X decides it), Y from called non-PAR Y records relative to X (anton 0.063, a GSA array 0.017, livia 0). Between bands → `unknown`, which changes nothing. XYY needs depth and is not called. `PAR_REGIONS` per build; `ploidy_expr` / `ploidy_sql` give each scoring row its copies (0/1/2); `XChromosomeCoding` (`copies` default, `dosage_compensation`). Normalization stores the call in the parquet (`normalize.read_genotype_provenance`). |
| `just_prs.io_utils` | `open_maybe_compressed` and `is_gzip` detect gzip and BGZF by magic bytes for array text and supplementary VCF metadata. just-vcf handles VCF containers. |
| `just_prs.canary_audit` | **Canary-collapse quarantine** backing `pipeline sample-scores --vcf ...` (alias: `pipeline canary-audit`). Scores the catalog on the supplied genomes and flags a PGS ID when a **majority** land at percentile 0 or close to it **and** fail a scale check (median `\|z\|` ≥ 6 or match < 50%). Writes `catalog_scoring_flags.parquet`; `PRSCatalog.scores()` / `search()` hide those IDs and `reference_distributions()` drops their percentiles. The same Dagster job (`public_sample_scores_job`) then publishes full runtime PRS for **publication-allowed** public genomes (anton, livia, o-family) to `just-dna-seq/prs-sample-scores` via `just_prs.sample_scores.publish`. Unknown/private `--vcf` labels stay in the canary audit and are never uploaded; the scoring asset logs those labels only when they are present. Workers emit a Dagster progress line after each checkpoint (`Sample scores {profile}: N/M PGS …`). A native worker death (SIGSEGV) does not fail the job: the parent isolates that checkpoint to one PGS, records `failed` rows, and continues. Scores ≥ `PRS_SAMPLE_SCORE_LARGE_VARIANT_THRESHOLD` variants (default 1M) are singleton checkpoints and recycle the worker afterwards. Canary scoring uses the low-level engine (`PrecomputedPolicy.OFF`). Does **not** recompute 1000G scores. Type specimen: `PGS003724` (IQ). |
| `just_prs.sample_scores.evidence` | **Catalog-level evidence tables** for `just-dna-seq/prs-sample-scores` (traits, papers, guidelines, three-status actionability, extra-clinical `trait_contexts`, `record_search_terms`). Built by `pipeline evidence` / `sample_score_evidence_job` from **one pinned catalog snapshot** (scores parquet hash/revision recorded in `evidence_manifest.json`). Does **not** score genomes and does **not** wait for `runtime_results`. Join keys only (`pgs_id`, `trait_id`, `paper_id`). Evidence may contain PGS IDs outside the runtime snapshot. Missing evidence is `not_assessed`, never “not actionable.” Abstracts only when CC-compatible. One shared drug-response predicate assigns and validates `pharmacology`. Evidence owns the nine parquets plus `data/evidence_manifest.json` and must **not** write final `data/manifest.json`, root `README.md`, or root `AGENTS.md`. Atomic HF publish uses an explicit allowlist + `parent_commit`. |
| `just_prs.sample_scores.integration` | **Offline integration** of pinned runtime + evidence + catalog + percentile snapshots into `model_analysis.parquet`, ancestry-selected `trait_summaries.parquet`, final `manifest.json`, and root README/AGENTS/`ANALYSIS.md`. Built by `pipeline sample-score-integration` / `sample_score_integration_job`. Does **not** rescore genomes. Stages exact revisions, then fails closed (no HF HEAD / `PRSCatalog` / OLS). Selected percentile population is `sample_ancestry.superpopulation` only; CEU/IBS are nearest cohorts. Restoration is not imputation. Ineligible rows stay in analysis with null metrics. Atomic six-path `create_commit` with `parent_commit`. |
| `just_prs.cache_audit` | **Read-only cache audit / duplication canary** backing `prs cache report`. `scan_cache(cache_dir, primary_build, profile)` classifies every path via the declarative `CACHE_MANIFEST` into `ArtifactClass` (`RUNTIME`, `WARM_CATALOG`, `SECONDARY_BUILD`, `LEAK`, `REBUILD`, `DEV`, `UNKNOWN`) and returns a `CacheAuditReport` with per-class bytes, expected-vs-actual delta for the `CacheProfile` (`warm` = compute-only, `rebuild` = build host), catalog completeness, and `CacheFlag`s. An unrecognised path is reported as `UNKNOWN` **by construction**, so artifacts nobody planned for surface as a signal instead of silent growth. Walks with `os.scandir` and dedupes hardlinks by `(st_dev, st_ino)`. Never mutates the filesystem. |
| `just_prs.ancestry_adapter` | Converts normalized frames into schema-conformant `just_vcf.Loaded` inputs. `just_vcf.ancestry` builds panels and performs inference, Privé projection and consensus. Overlapping readings share one witness. A population call retains its panel's own superpopulation. The adapter recognizes arrays by homozygotes with `ref=alt` and checks WGS allele pairs against panel sites. Gaps in a variant-only file mean reference only if it has records at 40% or more of the panel's sites (`MIN_WHOLE_GENOME_SITE_SHARE`; each of 3,202 people of 1000G has 50 to 57%), else the call is `UNKNOWN`: a near-empty, cut-off or targeted VCF must never get a population. An explicit `assume_homref_absent` overrides the check. A file whose gaps are unknown (a gVCF, or any `<*>` or RefCall record) must write its reference calls: below 40% homozygous reference among its called panel sites (`MIN_REFERENCE_CALL_SHARE`; a complete genome has 43 to 50%, 1000G) it wrote only where the person differs, and the call is `UNKNOWN`; arrays are exempt. Privé joins a consensus only when some panel answered; `infer_ancestry_prive` alone has no such check yet. The catalog owns liftover, HF pulls and coherence checks. See [sample ancestry methodology](docs/sample-ancestry-methodology.md). |
| `just_prs.chip_coverage` | Consumer-genotyping-chip coverage of PGS scoring files. `CHIPS` / `CHIPS_BY_ID` define supported chips (currently `gsa_v3` — Illumina Global Screening Array v3, the platform the current consumer market converged on: 23andMe v5, AncestryDNA v2, MyHeritage 2019+, FamilyTreeDNA v2, LivingDNA). `download_chip_manifest(chip, cache_dir, *, build=)` fetches the GSA per-build manifest zip from the chip's `manifests` map (**A2** = GRCh38, **A1** = GRCh37); `parse_gsa_manifest()` extracts ~648K typed `(chr_norm, pos)` markers (format-identical across A1/A2); `chip_typed_positions(chip, cache_dir, *, build=)` caches unique positions to parquet per build (raises `ValueError` only for a build the chip has no manifest for — no longer `NotImplementedError` for GRCh37); `compute_chip_coverage()` intersects each GRCh38 scoring parquet's `hm_chr`/`hm_pos` against the chip's typed positions and returns one row per `pgs_id × chip` with `n_typed`, `n_total`, `coverage_ratio`, and `array_ready` (bool: `coverage_ratio >= ARRAY_READY_THRESHOLD`, default 0.90, and the score has mapped coordinates). Answers "which PRS are array-ready vs imputation-required" per chip. **Coverage is a position-set intersection in a single build** — A2=GRCh38 means no liftover is needed against the GRCh38 harmonized scoring files. The GSA manifest is the shared platform core; it omits each vendor's custom add-on markers, so coverage is a slight under-estimate. Older arrays (Illumina OmniExpress — pre-2019 kits — and deCODEme Omni) are a different platform and not represented. **Imputation itself is per-individual and cannot be precomputed/downloaded** (it infers untyped genotypes from one person's observed alleles against a reference panel); only this static per-chip coverage map is precomputable. `PRSCatalog.scores()` left-joins the coverage (pivoted to wide per-chip columns `{chip}_array_ready` / `{chip}_coverage`) via `_load_chip_coverage()`, pulling `chip_coverage.parquet` from HF (`pull_chip_coverage`) on local miss — same lazy pattern as `quality_label`. |
| `just_prs.arrays` | Consumer genotyping-array ingestion. `normalize_array()` parses a 23andMe / AncestryDNA / MyHeritage raw file (`.txt`/`.txt.gz`/`.csv`/`.zip`) into the **same** normalized Parquet schema as `normalize_vcf()` (`chrom`, `pos`, `rsid`, `ref`, `alt`, `GT`, `genotype`), so `compute_prs()` / `compute_prs_duckdb()` consume array data unchanged. `detect_array_format()` auto-detects vendor: 4-col TSV 23andMe, 5-col TSV AncestryDNA, or comma-CSV `myheritage` (header `RSID,CHROMOSOME,POSITION,RESULT` — also covers FamilyTreeDNA's identical layout, by vendor name or comma-delimiter shape). **Encoding trick:** arrays report observed alleles directly, so het `a1≠a2` → `ref=a1,alt=a2,GT="0/1"` and hom `a1==a2` → `ref=alt=a,GT="1/1"`, which makes the existing GT/ref/alt dosage logic count the effect allele correctly. Defaults to `genome_build="GRCh37"` (the build 23andMe v5 / AncestryDNA v2 report) — the caller must score against the matching GRCh37 harmonized file. **Known limitations** (documented, not silently handled): strand flips, indels (`I`/`D` codes); a one-letter call (male X/Y, MT) is kept as one allele (`GT="1"`, one copy at most). **An unreadable marker is kept as `ref=alt="."`, `GT="./."`** (unless the chip read the place under another marker): dropped, it looked like a missing line and chip restoration gave it two reference copies. It is a no-call for any row, proxies nothing, and may itself be proxied; `maf_fill` gives it the average dose, as it does any place the file has and could not read (not a call the karyotype forbids). `ARRAY_NORMALIZATION_VERSION` renews cached files. |
| `just_prs.array_scoring` | `compute_array_prs(..., genome_build="GRCh37", target_build=None, ...)`: normalize → detect chip → optional **liftover** → LD-proxy → MAF fill → score → coverage tier. **Lift bridge (`target_build` set):** lifts genotypes `genome_build→target_build` (`liftover.lift_frame`), scores against target-build harmonized files + universe (→ target-build percentiles). Restoration scope in the lift path = chip typed positions **lifted into the target build** (`_lifted_chip_positions`, cached); a position that fails to lift is excluded from scope, so lift-dropped loci are never assumed hom-ref. Native path (`target_build` None) uses `_resolve_array_restoration` unchanged. `ArrayPRSResult` adds `source_build`/`lifted_to_build`/`genotypes_lift_dropped`. |
| `just_prs.viz` | Altair-based PRS visualizations (altair is a core dependency; `viz` extra adds `vl-convert-python` for PNG/SVG export). `plot_prs_bell_curve()` (single model + ancestry), `plot_prs_multi_ancestry()` (five population curves overlaid), `plot_trait_scores()` (trait-grouped reference bell curve + per-model z-score dots colored by quality, optional summary table; `ancestries` parameter accepts a list of population codes to overlay multiple color-coded bell curves with independent color legends via `resolve_scale`), `plot_prs_percentile_strip()` (horizontal strip with risk bands and percentile dots). `save_chart(chart, path)` auto-detects format from extension (`.html`, `.json` work out of the box; `.png`, `.svg` require `viz` extra). CLI: `prs plot bell-curve`, `prs plot multi-ancestry`, `prs plot trait` (`--all-ancestries` / `--ancestries` for multi-population overlay, `--fuzzy` for substring trait matching, `--no-cache` to bypass result cache), `prs plot strip`. **PGS-ID selection in `plot trait`:** the trait positional also accepts comma-separated PGS IDs (`prs plot trait PGS000001,PGS000002 --vcf ...`) — detected by `cli._parse_pgs_id_list()`, threaded as `pgs_ids=` through `_compute_trait_results()` (skips trait search) and `plot_trait_scores()` (selects distributions by ID; title derived from the scores' traits), so a single/multi PGS ID chart is the one-score edge case of the trait comparison and reuses the full HTML report; IDs spanning multiple traits render a per-row Trait column. **Multi-sample comparison:** `plot trait` and `plot bell-curve` accept repeated `--vcf` flags with optional `Label=path_or_alias` syntax (`_parse_vcf_spec`; label falls back to the file stem) — each sample gets its own color (per-sample dots + median lines on the shared reference curve via `multi_user_results`), and the HTML report adds a side-by-side per-sample comparison table with percentiles and coverage. **Ancestry auto-detection in `plot trait` (default):** `--ancestry` is optional — when omitted, each sample's reference population is inferred from its genotypes via `cli._infer_vcf_ancestry` (thin wrapper over `PRSCatalog.infer_ancestry` — one eager genotype read, then two passes on the same frame: super-pop resolution for the percentile-driving label + confidence, and `resolution="population"` for the informational fine sub-population, e.g. 1000G's CEU/IBS; both cached in the PRS result cache under `__ancestry2__{build}_{vcf_fingerprint}` — the `fine_confidence` key marks the current cache format, older entries recompute once; UNKNOWN/model-unavailable falls back to EUR with a loud warning). Percentiles/risk are computed per sample against its own detected super-population, `sample_files[label]["ancestry"]`+`["fine_population"]` feed the report legend's two ancestry columns — `Population` (super-pop, drives percentiles) and `Closest 1000G Cohort` (fine call, code resolved to a readable name + IGSR link via `viz.FINE_POPULATION_LABELS`/`fine_population_label`/`fine_population_html`; unknown codes like HGDP's descriptive names pass through unlinked; a footnote explains the cohort is the nearest reference point, not a nationality — e.g. Eastern European genomes map to CEU because 1000G has no Slavic cohort). The legend table renders directly under the title and **replaces** the old `Samples: … · Ancestry: …` subtitle line (the subtitle only appears when there is no `sample_files` legend, e.g. `--results` JSON input), and every detected population's reference curve is visible by default (`default_visible`). An explicit `--ancestry` pins one population for all samples (old behavior). PRS results are cached per `(pgs_id, build, ancestry, normalization_version, vcf_size, vcf_mtime)` in `<cache>/results/prs_results_cache.json` for instant repeated plotting, so adding one more sample to a comparison only computes the new genome. |
| `just_prs.vcf` | `load_vcf_frame` adapts `just_vcf.load` and `rejoin_split` for normalization and raw scoring. `detect_genome_build` uses only header evidence or normalized provenance. `read_genotypes` preserves called block starts. Facet absence semantics take precedence over legacy RefCall detection. Import just-vcf and the ancestry adapter inside functions to keep Reflex fork-safe. Dosage and scoring allele matching remain here. |
| `just_prs.scoring` | Download, parse, and cache PGS scoring files. `SCORING_FILE_SCHEMA` — comprehensive column type map from the PGS Catalog spec (30+ columns). **`ensure_scoring_file(pgs_id, cache_dir, genome_build, force=False)` is the single canonical resolver** and the only owner of the `.txt.gz` lifecycle: readable parquet → return it with no network; corrupt → unlink and rebuild; miss → download → parse → verify → **unlink the gz**. `load_scoring()` is a thin wrapper over it. **When EBI cannot be reached** (refused, cut, timed out or 429 / 5xx on every try; never a 404), `mirror=True` returns the Hugging Face mirror's copy instead (GRCh38, 5,337 scores), kept in `<cache>/scores.mirror/` and never in `scores/`; it serves for an hour (`MIRROR_COPY_MAX_AGE_SECONDS`), then EBI is asked again, and it goes once EBI's file is here. `load_scoring`, a score given by PGS ID and the published-result lookup pass it; the default is off, so what is published (reference curves, public genomes' scores) is computed from EBI's file only. Checked 2027-01-01 against the December downloads: 0 of 2,685 mirror files had another row count, and 513,986 rows of 72 scores had the same alleles and weights. **`parse_scoring_file()` never deletes its input**, so a user-supplied scoring file passed directly is never touched. `parquet_cache_is_readable()` is the shared corrupt-cache guard (also used by `ftp.py` and `hf.py`). `scoring_parquet_path()` computes cache paths; `read_scoring_header()` reads PGS header metadata from parquet or `.txt.gz`. |
| `just_prs.ftp` | Bulk FTP/HTTPS downloads of raw metadata sheets and scoring files via `fsspec`. Sheets, the score list and `stream_scoring_file` are fetched whole by `_fetch_bytes` before parsing, with a refused or cut transfer retried twice (EBI does both at times; polars reading the remote file itself turned a cut into a `PanicException` that `except Exception` misses); a timeout is not retried. The single-score download (`scoring.download_scoring_file`) and the REST lookup before it (`PGSCatalogClient._get_json`) retry a refused or cut connection too. Test: `just-prs/tests/test_ftp_cut_transfers.py` |
| `just_prs.catalog` | Synchronous REST API client (`PGSCatalogClient`) for PGS Catalog — used for individual lookups, not for bulk metadata |
| `just_prs.models` | Pydantic v2 models (`ScoreInfo`, `PRSResult`, `PerformanceInfo`, `AbsoluteRisk`, `PublicationInfo`, etc.) |
| `just_prs.quality` | **The single home for ALL PRS quality classification — never reinvent quality thresholds anywhere else (not in `viz.py`, not in a mixin, not in the UI).** Pure-logic helpers: `classify_model_quality()` (genotype-aware: match_rate + AUROC → High/Moderate/Low/Very Low), `classify_synthetic_quality()` / `classify_combined_quality()` / `synthetic_quality_score()` / `synthetic_quality_tier()` (metadata-based 0–100 scoring + bands), `resolve_quality_key()` (canonical label→`high`/`moderate`/`low`/`very_low` tier key shared by the chart **and** the report table so they can never disagree — prefer the `quality_label` already on a scored row, fall back to variant-count/AUROC only for unscored reference-context models), `interpret_prs_result()`, `format_effect_size()`, `format_classification()`. No Reflex dependency -- shared between core library and UI. **Lesson:** the chart once classified quality by a private variant-count heuristic in `viz.py` while the table read a never-populated `quality` key (defaulted everything to "low"), so the graph showed High/Moderate but the table showed all Low. Consumers must read the `quality_label` carried on each result row (computed once in `enrich.py`) and normalize via `resolve_quality_key()` — do not classify quality inline. |
| `just_prs.score_direction` | **Curated score direction, consumed.** `score_direction_table(annotations, review)` → one row per PGS ID with `SCORE_DIRECTION_COLUMNS` (`curation_status` = `resolved` / `in_review` / `no_direction`, `higher_percentile_means`, direction, target, concept, axis, valence, phenotype, polarity, review reason, `correction_kinds`); row helpers `axis_percentile` (p for polarity +1, 100 − p for −1), `direction_tone` (valence colour for resolved rows, neutral in review, legacy tone uncurated), `higher_score_means`, `curation_badge`, `direction_detail`. Pure logic; `PRSCatalog` loads the tables. Policy: "Consuming curated directions" below. |
| `just_prs.trait_summary` | **Canonical trait-group aggregation** — `summarize_trait_rows(rows, *, model_scope, selected_ancestry, percentile_source)` returns `TraitSummaryStats` (median/best/absolute-risk/heritability/outliers) under one explicit scope (`usable` / `all` / `high_quality` / `high_moderate`). Match rates are normalized once (`0.7` and `70` both mean 70%). **Quality scopes require ≥50% match** — a published-famous score with poor coverage is never High *or* Moderate-scoped for this genome (`is_high_quality_model` **and** `is_high_or_moderate_model` both gate on `is_usable_model`, so the scopes form a strict hierarchy all ⊇ usable ⊇ high_moderate ⊇ high_quality; both ignore `synthetic_quality_label`; `pick_best_model` prefers usable coverage over published rank). Headline wording is **"most reliable of N models", never "best of"** (`best_of_label`) — the ranking is by model quality, and for direction-dependent traits (intelligence, longevity) "best" reads as "best outcome". The median card leads; the quality-best model's percentile is secondary context. Absolute risk is the **median across in-scope rows with risk data** (`_aggregate_risk_fields`; representative row via `pick_median_risk_row`; `N/A (no usable model with risk data)` otherwise) and must be recomputed from the dashboard percentile / population — never a frozen compute-time `1.00x` and never pinned to the single quality-best model. Heritability lists ancestries detected in the loaded samples (selected/majority first); Combined is fallback-only when none of those have a mapped estimate. A dashboard Population override keeps that one ancestry. **Curated axis** (rule 5 of "Consuming curated directions"): with resolved curated rows the stats are on the concept axis (`axis_aligned`, `curated_*`, `raw_pct_by_id`, `flipped_ids`, `not_counted`, `risk_phenotype`, `median_tone`, `direction_note`); `axis_aligned_rows()` prepares rows for charts/reports and is never double-flipped; `curated_axis=False` restores face value. The UI mixin, `just_prs.viz` prompts/HTML reports, and just-prs-mcp must consume this module — never re-implement usable/best/risk rules. Chart visibility is quality-tier **checkboxes**; dashboard card numbers come from two dropdowns (quality threshold + population). |
| `prs_ui.state` | Reflex `AppState` + grid states + `PRSComputeStateMixin(rx.State, mixin=True)`. The mixin encapsulates all PRS computation logic (score loading, selection, batch compute, trait summary aggregation, CSV export) and is the genotype **consumer** (genotypes are pushed in via its additive `load_genotypes(path)` hook). `GenomicGridState` is the detachable VCF **source** that normalizes an upload and fans the normalized parquet + detected build out to its registered `_consumer_states`. `ComputeGridState` (By PRS) and `TraitBrowserState` (By Trait) subclass the mixin as the two consumers in the single Compute workbench. |
| `prs_ui.components` | **Reusable UI components**: `prs_workbench(source_section, prs_state, trait_state, mode_state, trait_selector, ...)` (the unified single-tab layout: shared source + By PRS / By Trait sub-tabs), `vcf_source_section(source_state)` (compact VCF upload + collapsed normalized preview), `prs_shared_build_bar(source_state)` (one genome-build selector that fans out to all consumers), plus the per-state pieces `prs_section(state)`, `prs_scores_selector(state)`, `prs_results_table(state)`, `trait_summary_table(state)`, `prs_progress_section(state)`, `prs_build_selector(state)`, `prs_compute_button(state)`, `prs_engine_selector(state)`, `prs_ancestry_selector(state)`. Each takes a state class parameter so the same components work with any concrete state inheriting `PRSComputeStateMixin`. |
| `prs_ui.pages.*` | UI panels: `metadata` (grid browser), `scoring` (file viewer), `compute` (the unified Compute PRS workbench assembled from `prs_workbench` + `vcf_source_section`), `traits` (exposes the reusable `trait_selector` grid used by the workbench's By Trait sub-tab, with `trait_search_bar`; hosts with their own search pass `show_search=False`), `curation` (the Curated tab) |
| `prs_pipeline.runtime` | `ResourceReport` (Pydantic model) and `resource_tracker` context manager — tracks CPU%, peak memory, duration via `psutil` and logs to Dagster output metadata |
| `prs_pipeline.utils` | `resource_summary_hook` — Dagster `@success_hook` that aggregates per-asset resource metrics into a run-level summary |
| `prs_pipeline.checks` | Dagster `@asset_check` definitions for data quality validation. Checks run after asset materialization and surface in the Dagster UI. `ALL_ASSET_CHECKS` collects all checks for registration in `Definitions`. |

### Cleanup pipeline (`just_prs.cleanup`)

Raw PGS Catalog CSVs have data quality issues that `cleanup.py` fixes:
- **Genome build normalization**: 9 raw variants (hg19, hg37, hg38, NCBI36, hg18, NCBI35, GRCh37, GRCh38, NR) are mapped to canonical `GRCh37`, `GRCh38`, `GRCh36`, or `NR` via `BUILD_NORMALIZATION` dict.
- **Column renaming**: Verbose PGS column names (e.g. `Polygenic Score (PGS) ID`) become snake_case (`pgs_id`). The full mapping is `_SCORES_COLUMN_RENAME` / `_PERF_COLUMN_RENAME` / `_EVAL_COLUMN_RENAME` / `_PUBLICATIONS_COLUMN_RENAME` / `_DEV_SAMPLES_COLUMN_RENAME`.
- **Licence per score** ([#20](https://github.com/dna-seq/just-prs/issues/20)): `License/Terms of Use` is kept as `license`. Most scores carry the Catalog's default terms, but 93 of 7,037 (2026-12-25) carry their own, some limiting use, so the sheet is not one licence.
- **Metric string parsing**: Performance metrics stored as strings like `"1.55 [1.52,1.58]"` or `"-0.7 (0.15)"` are parsed into `{estimate, ci_lower, ci_upper, se}` via `parse_metric_string()`.
- **Performance flattening**: `clean_performance_metrics()` joins with evaluation sample sets and produces numeric columns for OR, HR, Beta, AUROC, and C-index. Evaluation sample sets now preserve `n_cases` and `n_controls` for prevalence estimation. `best_performance_per_score()` selects one row per PGS ID (largest sample, European-preferred).
- **Publications cleaning**: `clean_publications()` transforms raw `pgs_all_metadata_publications.csv` into snake_case with columns: `pgp_id`, `first_author`, `title`, `journal`, `year`, `doi`, `pmid`.
- **Development-ancestry aggregation** (F19/F21): `clean_score_development_samples()` turns the raw `pgs_all_metadata_score_development_samples.csv` sheet into one row per `pgs_id`. Per-stage rows (GWAS discovery vs Score-Development/Training) and per-ancestry partitions are collapsed into a sample-size-weighted broad-ancestry distribution. Buckets keep admixed labels intact (e.g. `"European, East Asian"`) for the distribution; `dev_ancestries` additionally splits them into the distinct set. This is the **development** (training) ancestry — distinct from the *evaluation* ancestry that `clean_performance_metrics()` exposes — and is the axis a coherence check needs.

### PRSCatalog class (`just_prs.prs_catalog`)

`PRSCatalog` is the primary interface for working with PGS Catalog data. It produces and persists 5 cleaned parquet files (`scores.parquet`, `performance.parquet`, `best_performance.parquet`, `publications.parquet`, `score_development_ancestry.parquet`) and loads them as LazyFrames. Loading uses a 3-tier fallback chain: local cleaned parquets -> HuggingFace pull -> raw FTP download + cleanup. Raw FTP parquets are cached separately in a `raw/` subdirectory to avoid collision with cleaned files.

Key methods: `scores()`, `search()` (substring + synonym-aware `search_pgs_ids()` over `search_terms()`), `score_directions()` / `score_direction()` / `refresh_curation()` / `curation_tables()` / `curation_manifest()` (curated directions, `<cache>/metadata/curation/`), `best_performance()`, `publications()`, `development_ancestry()`, `score_info_row()`, `compute_prs()`, `compute_prs_batch()`, `percentile()`, `absolute_risk()`, `reference_data_status()`, `reference_distributions()`, `reference_distributions_by_sex()`, `reference_individual_scores()`, `build_cleaned_parquets()`, `push_to_hf()`. **Real people lead (desk #1531):** a score whose file lists allele frequencies has two percentiles, the reference panel's and one calculated from those frequencies. `enrich_prs_result(..., percentile_basis=PercentileBasis.REFERENCE_PANEL)` leads with the panel's by default and `THEORETICAL` with the calculated one; the other is the fallback, and `EnrichedPRSResult` keeps both (`percentile_reference_panel`, `percentile_theoretical`; `percentile_method` names the one shown). Before, the calculated one hid the curve's (PGS000056: 49th for 92nd). A strict partial sum still gets no place among people; a default one below 95% of the score's weight says so in the summary and caveat, with the calculated number beside it. In the UI the "Percentile from" switch (`prs_percentile_basis_selector`, `set_percentile_basis`) swaps them without recomputing: a result row with both carries the fields that differ in `other_basis` (`rows_on_basis`). **Percentiles follow the karyotype:** `percentile_full(..., karyotype=, x_coding=)` (and `percentile()`) read the per-sex curves from `reference_distributions_by_sex()` (`{panel}_distributions_by_sex.parquet`, HF-pulled on miss, the same quarantined IDs dropped) — XX the female curve, XY the male one, XXY/X0/`unknown` and any score without X or Y rows the both-sexes curve (`karyotype.reference_curve_sex`), coding `x_coding` (default `copies`) — and record `PercentileResult.reference_sex` / `reference_x_coding`; without a karyotype or a per-sex curve for the score they fall back to the legacy curve and leave both None. `enrich_prs_result`, the CLI and the canary audit pass `PRSResult.karyotype` / `x_coding`. The `absolute_risk(pgs_id, z_score, sex=None)` method joins scores, best_performance, prevalence, and publications data to produce an `AbsoluteRisk` estimate using the best available method (OR-per-SD or AUC-bivariate-normal). `score_info_row(pgs_id, genome_build=None)` adds build-relative **`is_harmonized`** when a build is given. `reference_individual_scores(pgs_id, superpopulation=None, panel="1000g")` returns per-individual reference PRS `(iid, superpopulation, prs_score)` from the cached `reference_scores/{panel}/{pgs_id}/scores.parquet` (raw values for an empirical cohort histogram; raises `FileNotFoundError` if not locally cached — not published to HF). `development_ancestry(pgs_id=None)` returns the per-score **development**-ancestry row(s) from `clean_score_development_samples()` (F19/F21); `scores()` left-joins the lean scalars (`dev_ancestry_broad`, `dev_sample_size`, `dev_is_multi_ancestry`) into the wide grid while `score_info_row()` merges the full breakdown (incl. `dev_ancestry_distribution`, per-stage `gwas_ancestry_broad`/`training_ancestry_broad`). Old caches missing the parquet are transparently rebuilt from the raw FTP sheet (same pattern as `publications.parquet`). `infer_ancestry(genotypes_path|genotypes_lf, *, panel="1000g", sample_build=None)` infers the **sample's** super-population via `just_prs.ancestry_adapter` (implicit build GRCh38 when undetected, lifts if sample build ≠ model build, lazily pulls the model from HF) → `AncestryInference`. `assess_ancestry_coherence(pgs_id, ancestry, *, genome_build=None)` → `AncestryCoherence` verdict (coherent / panel_mismatch / dev_mismatch / both / unknown) comparing sample vs score-development (`development_ancestry`) vs percentile-panel (`reference_data_status`) ancestry, with plain-English text; uses the curated `_PGS_BROAD_TO_SUPERPOP` map (admixed labels abstain). `infer_ancestry_consensus(genotypes, panels=("1000g","hgdp_1kg"), include_prive=False)` fuses every panel's KNN + mixture (+ Privé) into an `AncestryConsensus` (`just_vcf.ancestry.consensus`, pooling overlapping readings). `infer_ancestry_prive(genotypes)` → Privé/bigsnpr 21-group proportions + continental rollup (`just_vcf.ancestry.prive`: UKB ref, GRCh37, 16-PC projection + shrinkage correction + simplex-QP; built locally, GPL data not HF-published). CLI: `prs ancestry infer --mode label|mixture|prive|consensus|all [--prive] [--resolution superpop|population]` (default `all`). `resolution="population"` classifies at the model's fine-pop level (HGDP 73 pops incl. East-Slavic `Russian`, LOO 25/25); broad rollup kept in `superpopulation`, fine call in `fine_population`. Bounded by PC depth + biology (West-Slavic≈Germanic); full Slavic granularity via the **`aadr_ho` panel** (`just_vcf.ancestry.build_aadr_panel`: builds from local AADR Human Origins present-day West-Eurasians, GRCh37, 194 pops; `PRSCatalog._ANCESTRY_PANEL_BUILD` lifts samples 38→37; built locally, not HF-published). Soft proportions resolve East-Slavic/Balkan (anton→40% Ukrainian, livia→Moldavian/Balkan); hard sub-label limited by biology (East Slavs ≈ one autosomal cluster → use the distribution, not the hard call). **Result metafield:** `PRSResult.sample_ancestry` (compact `SampleAncestry`: consensus super-pop+confidence, fine population+confidence+panel+soft mixture, informational super-pop mixture) is filled by `compute_prs`/`compute_prs_batch(infer_ancestry=True, ancestry_include_prive=, ancestry_include_aadr=)` — inferred once per sample and shared across batch results via `PRSCatalog.infer_sample_ancestry()` (super-pop from the superpop-resolution consensus, fine call from a separate population-resolution pass on the finest in-play panel). CLI: `prs compute --ancestry [--ancestry-prive] [--ancestry-aadr]`.

The package public API (`just_prs.__init__`) exports: `PRSCatalog`, `infer_ancestry`, `AncestryInference`, `AncestryConsensus`, `SampleAncestry`, `AncestryCoherence`, `ReferencePanelError`, `AbsoluteRisk`, `normalize_vcf`, `VcfFilterConfig`, `read_genotype_provenance`, `Karyotype`, `KaryotypeCall`, `XChromosomeCoding`, `infer_karyotype`, `infer_karyotype_from_file`, `resolve_cache_dir`, `classify_model_quality`, `interpret_prs_result`, `format_effect_size`, `format_classification`, `summarize_trait_rows`, `summarize_heritability`, `TraitSummaryStats`, `best_of_label`, `axis_aligned_rows`, `CurationStatus`, `SCORE_DIRECTION_COLUMNS`, `direction_tone`, `higher_score_means`, `PRSEngine`, `GenotypeInputMode`, `ScoringContract`, `PercentileBasis`, `PercentileMethod`, `QuantileBracket`, `quantile_bracket`, `MultinomialModel`, `MultinomialEquation`, `MultinomialTerm`, `MultinomialPrediction`, `evaluate_multinomial`, `Module`, `ModuleError`, `ModuleModelResult`, `ModuleScoreStatus`, `read_module`, `score_module`, `compute_reference_prs_polars`, `compute_reference_prs_batch`, `download_reference_panel`, `reference_panel_dir`, `parse_pvar`, `parse_psam`, `read_pgen_genotypes`, `match_scoring_to_pvar`, `aggregate_distributions`, `distribution_quality_issues`, `reference_distribution_audit_issues`, `enrich_distributions`, `ancestry_percentile`, `ReferenceDistribution`, `ScoringOutcome`, `BatchScoringResult`, `REFERENCE_PANELS`, `DEFAULT_PANEL`, `REFERENCE_FASTA`, `download_reference_fasta`, `reference_fasta_path`, `resolve_reference_alleles`, `Chip`, `RefSource`, `RestorationScope`, `ReferenceUniverse`, `prepare_reference_universe`, `PreparedGenotypeTables`, `prepare_genotype_tables`, `__version__`, `__package_name__`.

The `prs-ui` package public API (`prs_ui.__init__`) exports: `PRSComputeStateMixin`, `prs_workbench`, `vcf_source_section`, `prs_shared_build_bar`, `prs_section`, `prs_scores_selector`, `prs_results_table`, `trait_summary_table`, `prs_progress_section`, `prs_build_selector`, `prs_engine_selector`, `prs_compute_button`, `prs_percentile_basis_selector`, `prs_ancestry_selector`.

### Cache hygiene and the duplication canary (`prs cache report`)

The cache mixes artifacts with very different lifetimes, and every duplication
mechanism below was reachable from a **compute-only** host with no pipeline
running. A 301 GB dev cache and a disk-full server crash traced to five of them:

| Duplication | Cost when found | Fix |
|---|---|---|
| `.txt.gz` retained beside its parquet | 115 GiB | `ensure_scoring_file()` / inline conversion — parquet-only invariant |
| `download_scoring_file` checked only for the gz, never the parquet | re-downloads on 6 CLI paths | `ensure_scoring_file()` is now the single resolver |
| Panel `.tar.zst` unlinked only on the *failure* path | 22 GiB | `_extract_panel_tarball()` discards on success |
| UI wrote a second, write-only layout `<cache>/scoring/{build}/` | grows per download | UI writes the canonical `<cache>/scores/` |
| Every HF pull `copy2`-ed out of `local_dir/data/...` and left the original | 145 MiB, every pull | `hf._pull_flat()` moves with `os.replace` and prunes |

**Invariants to preserve** (all three are asserted by `prs cache report`):

1. `<cache>/scores` holds **parquet only**. On a miss, `ensure_scoring_file` takes a per-score and build file lock in `<cache>/.scores.locks`, rechecks the parquet and holds the lock through gzip cleanup.
2. **No `data/` directory anywhere under the cache.** `hf_hub_download` replicates
   the repo layout under `local_dir` and offers no flat option (`subfolder` is
   merged into `filename`), so pulls must **move** the file to the flat name via
   `hf._pull_flat()` — never copy. The rename is same-filesystem by construction,
   so it cannot fail with `EXDEV` and, unlike a copy, cannot truncate on a full disk.
3. **Cache gates check readability, not existence.** A file that exists but cannot
   be parsed is never refetched by an `if not path.exists()` gate — it poisons the
   cache permanently. Use `hf.needs_pull()` / `scoring.parquet_cache_is_readable()`.

```bash
prs cache report                                   # human table, current cache
prs cache report --cache-dir /srv/prs-cache        # audit another host's cache
prs cache report --primary-build GRCh37            # host serving native GRCh37
prs cache report --profile rebuild                 # build host: panels/FASTA expected
prs cache report --json | jq .flags                # monitoring
prs cache report --strict                          # exit 1 on any ERROR flag (cron canary)
```

Read-only — it prints reclaimable paths as shell commands but never deletes.
Flags: `scoring_gz_present`, `hf_nested_data_dir`, `panel_tarball_present`,
`legacy_scoring_dir` (ERROR); `secondary_build_scores`, `rebuild_artifacts_present`,
`dev_artifacts_present`, `stray_scores_at_cache_root`, `unknown_path` (WARN);
`catalog_incomplete` (INFO).

**Disk expectations** (measured 2026-07-28, full catalog):

| Tier | What it holds | Steady |
|---|---|---|
| Thin compute | runtime core + lazy per-score fetch | ~200 MB + ~10 MB/score |
| **Warm, one build** | + all 5,385 scoring parquets for that build | **~55 G** |
| Warm, both builds | + the second build | ~108 G |
| + reference percentiles | + 1000G panel | ~74 G (one build) |
| Full rebuild | both builds, both panels, both FASTAs | ~165 G (~190 G peak) |

**One build is the whole catalog.** Every score is published in *both* harmonized
position files (`_hmPOS_GRCh37` and `_hmPOS_GRCh38`) — verified: identical 5,385-ID
sets, zero asymmetry. Only ~604 scores are natively GRCh38; the other ~4,700 are
harmonized into it, and the harmonization loses ~0.016% of variants (0.091% for the
worst score with coordinates; the 4 HLA/allelotype scores PGS000343, PGS000941, PGS000966
and PGS003757 have no position on any row, so they lose 100% and are unscorable). So a GRCh38-only cache serves the entire catalog. The GRCh37 file set is
needed **only** to score a GRCh37 *sample* natively — lift the sample instead
(`compute_array_prs(target_build="GRCh38")`) and drop 111 G.

### HuggingFace sync (`just_prs.hf`)

Cleaned metadata parquets (including `publications.parquet`, `score_development_ancestry.parquet`, and `trait_prevalence.parquet`) are synced to/from the HuggingFace dataset repo `just-dna-seq/pgs-catalog` under the `data/metadata/` prefix. The metadata files synced by `push_pgs_catalog`/`pull_cleaned_parquets` are enumerated in `hf.CLEANED_PARQUET_FILES`. The HF token is resolved from: explicit argument > `.env` file (via `python-dotenv`) > `HF_TOKEN` environment variable. CLI commands: `just-prs catalog bulk clean-metadata`, `push-catalog`, `pull-hf`.

**An installed catalog notices a newer published list** (up to 0.12.3 it never did: an install that had the three core files kept them forever, and HF's list sat at 5,337 scores from 2026-06 while the PGS Catalog grew to 7,037). At catalog load, at most once per `PRS_CATALOG_MAX_AGE_HOURS` (stamp `<cache>/metadata/.catalog_checked_at`, touched on every check so an offline host waits a full period), `PRSCatalog` reads the date of the last HF commit that changed `data/metadata/scores.parquet` (`hf.published_cleaned_metadata_time`, one API call) and pulls all `CLEANED_PARQUET_FILES` into a staging folder only when that date is newer than the local `scores.parquet`. The files are swapped in together once every core file reads back; any failure keeps the local copy. A local copy newer than the published one (a pipeline host's own build) is never replaced. A running process checks again once per period in a background thread (`_check_catalog_age`; readers keep the current snapshot, the cleaned projections rebuild after a swap; age `0` checks at load only). `push_to_hf` and `prs catalog bulk push-catalog` always rebuild the cleaned metadata from EBI's current sheets before uploading, since a local copy may be the HF one. The pipeline's `raw_pgs_metadata` likewise re-downloads a cached sheet when EBI's `Last-Modified` is newer (`ftp.metadata_sheet_is_stale`; unreachable EBI keeps the cache). Test: `just-prs/tests/test_catalog_freshness.py`.

### Precomputed public-genome scores (`just_prs.sample_scores`)

Published individual PRS for registered public genomes live in `just-dna-seq/prs-sample-scores` (override with `PRS_SAMPLE_SCORES_REPO`). Pipeline scoring is PGS-major: one scoring file, then every public sample. Scores ≥ `PRS_SAMPLE_SCORE_LARGE_VARIANT_THRESHOLD` variants (default 1M) are singleton checkpoints; DuckDB joins them in `PRS_SCORING_JOIN_CHUNK_SIZE` slices and the worker recycles after a large score only when process-tree RSS reaches `PRS_SAMPLE_SCORE_LARGE_RECYCLE_RSS_GB` (default 8). Low-level `compute_prs()` / `compute_prs_duckdb()` stay network-free. `PRSCatalog.compute_prs` / `compute_prs_batch` and `prs compute --precomputed auto|off|require` call `resolve_official_prs`: a hit requires matching `source_sha256` or `genotype_sha256_v1`, a published score profile (`grch38-wgs-pass-unrestored-v1` or `grch38-wgs-pass-restored-v1`), scoring-fingerprint agreement (always checked, on the scoring file's contents, never its bytes: hosts that parse one file with different library versions write different parquet bytes; a file not in the cache is downloaded first, as computing would, and with `pull=False` or no network the lookup misses; the content hash is remembered per file version in `<cache>/scores.fingerprints/`; plus the score's rows of the strand-flip table in `<cache>/reference/`, #16, and the sample-score engine scores and fingerprints with the same table), a row scored under the current `SCORE_ALGORITHM_VERSION` (**raise it in any commit that changes a number a runtime row carries**: the fingerprint follows the file, not the engine, and up to 0.12.11 the 0.9.0 table of 2026-08 was served as current, PGS000001 for anton 0.030 instead of 0.075), and passing runtime numeric invariants. Until a table of the current version is published every lookup misses and the score is computed. **An install's copy of the dataset is kept current** (`store.ensure_local_dataset`; before, a copy pulled once was never renewed): at most once per `PRS_CATALOG_MAX_AGE_HOURS` (stamp `<cache>/sample_scores/.checked_at`; `0` = once per process) a lookup asks HF when `runtime_results.parquet` last changed, and swaps in the whole set, staged and read back first, when that is newer; a newer local copy is never replaced, and a failure keeps the copy. `--repair-invalid` quarantines whole atomic parts whose ok rows fail those invariants or whose fingerprints drifted from the current scoring snapshot, then rescores only those parts; valid checkpoints stay. Private ingest aliases (`oksana` → `o-mom`) canonicalize locally but are absent from published `samples.parquet`. **B3: compaction adds two columns, never to parts:** `scoring_file_fingerprint` (the same value as `scoring_fingerprint`, under a name that says it is the scoring file's key; the old column stays, installed readers require it) and `scoring_digest`, just-dna-format's logical `jdf1:` digest of the scoring file (`pgs.scoring_digest_columns`, format 0.15; rsid `hm_rsID` else `rsID`, chrom/start `hm_chr`/`hm_pos`, alleles unflipped, coefficient `effect_weight`; PGS002262 reproduces the compiler's pin). `just_prs.sample_scores.digests` caches it per `(pgs_id, scoring_build, scoring_file_fingerprint)` in `<cache>/sample_scores/scoring_digests.parquet` (never uploaded) and fills it under `PRS_SAMPLE_SCORE_DIGEST_BUDGET_MINUTES`, smallest files first, resuming next run (~80,000 terms per CPU second, about 16 CPU hours for the catalog; ~8,000 a second elapsed at nice 18 on a busy host); compaction only joins it. The digest is null, never partial, for a score not yet digested, a row scored from another file version, per-dosage weights, any model flag (dominant/recessive included), a ratio weight type, a repeated term or a term with neither position nor rsID (`digest_status` in the cache says which). Test: `just-prs/tests/test_scoring_digests.py`. Runtime also publishes `sample_ancestry.parquet` (1000G inference once per public genome, bound to `genotype_sha256_v1`): all seven public genomes are `EUR`; Anton and o-family nearest 1000G cohort is `CEU`; Livia is `IBS`. CEU/IBS are nearest reference cohorts, not nationality. Unknown genomes always compute and are never uploaded. **`genotype_sha256_v1` hashes each call as polars 1.x prints it** (`shape: (2,)`, ..., alleles in the call's own order, cut after 30 characters), not as sorted alleles: every published digest is made that way, so `identity._genotype_token` spells the text out and it must not be tidied without a new hash version and a republish. A lookup hashes a genome once: per file version in `identity_cache.json` when it comes as a parquet path, per LazyFrame object otherwise, so pass one frame for all scores of a genome. Result provenance is `computation_source` (not UI `score_source`). Cache lands under `<cache>/sample_scores/`. Evidence tables live in the same HF repo and are published separately via `uv run pipeline evidence` as the nine parquets plus `evidence_manifest.json` — never final `manifest.json` or root docs. Those tables join a catalog PGS or a canonical trait — never a sample. Runtime `samples.parquet` / `runtime_results.parquet` / `sample_ancestry.parquet` may be absent; do not invent scores. Family concordance is a later query over `trait_summaries` + `samples.family_id`, not an evidence table.

### UI architecture notes

- **One catalog per backend process.** Each `PRSCatalog` shares materialized scores by build, harmonization and exclusion settings, plus curated directions, search terms and searchable text. The same instance owns the enriched score grid, audit columns and trait groups. One producer builds each missing key. Downloads run outside the catalog lock and readers keep the current snapshot. Curation changes invalidate directions, search and selectors. A percentile refresh replaces panel curves and leaves selectors ready unless the audit sidecar changed. Cleaned metadata rebuilds replace score, publication and performance projections. Only `reload()` resets everything.
- **Keep catalog work off the event loop.** The standalone Reflex lifespan task calls `warm_prs_ui_caches` in an executor for both builds. Event handlers read cached frames, filter in memory and count via `height`. A cold grid load defers to a worker and resumes after warm-up. Never cache visitor queries, genotypes, selections or result rows in the catalog.

- **Dashboard risk lookup.** One catalog indexes score traits, prevalence, heritability, best performance and publications. It remembers local alias enrichment even if zero rows were added and checks the ICD fallback once per missing ID and table. Summary cards and charts still recompute risk for each visitor’s percentile and ancestry. Only the open trait report renders immediately. Other reports render on first selection and are keyed to that summary.
- **Single Compute PRS tab with two sub-tabs.** The top-level tabs are `Compute PRS`, `Metadata Sheets`, `Scoring File` (the old separate `Browse by Trait` top-level tab was removed). The Compute PRS tab is a unified workbench (`prs_workbench`): one shared, compact, **detachable** genotype source (VCF upload) at the top, then native `rx.tabs` sub-tabs `Select by PRS` (individual scores) and `Select by Trait` (trait groups). Results are shown for the **active** sub-tab only — By PRS renders the individual `prs_results_table`, By Trait renders the trait-grouped `trait_summary_table`. The sub-tab is bound to `AppState.compute_mode` (`"prs"` / `"trait"`) via `set_compute_mode`.
- **Loose-coupling contract (genotype source ⇄ consumer).** The source never lives in the mixin; it pushes normalized genotypes into each consumer via the additive `load_genotypes(path)` hook (and optionally `set_genome_build(build)`). This keeps `PRSComputeStateMixin` swappable: a host app such as just-dna-lite can supply its own source (public genome, consumer-array file, pre-normalized parquet) without touching the consumers or the mixin. **Multi-sample comparison:** the mixin also exposes `load_samples([{"label", "path"}, ...])` — a registry of several normalized genomes (each gets a stable color from `just_prs.viz.SAMPLE_COLORS`, matching the CLI `--vcf Label=path` palette). With >1 sample loaded, `compute_selected_prs` scores every selected PGS ID once per sample, result rows carry `sample`/`sample_color`, the results grid adds a colored Sample badge column and overlays every sample's percentile on each row's bell curve, and the trait summary shows per-sample median cards + sample-colored model dots (diamond = sample median). `GenomicGridState.handle_vcf_upload` accepts multiple dropped VCFs (`max_files=8` in `vcf_source_section`), keeps a `vcf_samples` registry with per-sample chips/remove buttons, warns on mixed detected builds, and fans out via `load_samples` (a single upload is just a registry of one). **Ancestry autodetection (UI):** after each sample normalizes, `GenomicGridState._infer_sample_ancestry` mirrors the CLI's `_infer_vcf_ancestry` two-pass logic — `PRSCatalog.infer_ancestry` on the normalized parquet at super-population resolution (label + confidence that drive percentiles) and again at `resolution="population"` (closest 1000G cohort + its own posterior). Each sample row shows a green `European (EUR) 97%` badge plus the closest 1000G cohort as a **clickable IGSR population-page link** with its confidence (e.g. `Northern/Western European (CEU) 55%`, cohort description as tooltip); when any sample has a cohort call, a footnote explains the cohort is a reference point, not a nationality (many populations, e.g. Slavic, have no dedicated 1000G cohort). The **majority** detected super-population across loaded samples is auto-selected as each consumer's `selected_ancestry` (fallback when a score has no native evaluation panel, and for heritability ordering). There is no toolbar population dropdown — sample rows already show the call, and the trait dashboard Population control is the override for card numbers. `load_samples` payload entries optionally carry `ancestry`/`ancestry_confidence`/`fine_population`/`fine_confidence` so host-app sources can supply their own detection. Inference degrades to a no-op (empty result + status message) when the ancestry model cannot be pulled or the call is UNKNOWN, so uploads never fail on it. **Auto-rendered chart:** after `compute_selected_prs`, the chart panel renders without a row click — individual mode auto-selects the current (or first) PGS result (`_auto_select_prs_chart`), grouped mode auto-selects the current (or first) trait group (`_auto_select_trait_chart` at the end of `build_trait_summary`). The embedded trait report gets **no** `sample_files` legend table — samples (with build + ancestry) are already shown in the source rows above the workbench, so the report would only duplicate them.
- **State classes** with independent MUI DataGrids via `LazyFrameGridMixin` (which uses `mixin=True`). Each concrete mixin subclass gets its own independent set of reactive grid vars:
  - `AppState(rx.State)` — shared vars: `active_tab`, `compute_mode`, `genome_build`, `cache_dir`, `status_message`, `pgs_id_input`. Provides `set_compute_mode` for the By PRS / By Trait sub-tab switch.
  - `MetadataGridState(LazyFrameGridMixin, AppState)` — metadata browser + scoring file viewer grid.
  - `GenomicGridState(LazyFrameGridMixin, AppState)` — **the reference detachable VCF source.** Owns all VCF UI state (`vcf_filename`, `detected_build`, `build_detection_message`, `_vcf_path`, `vcf_normalizing`, normalized parquet + preview grid). `handle_vcf_upload()` saves + `normalize_uploaded_vcf()` runs `normalize_vcf()` (strip chr prefix, compute genotype, PASS filter), then `_push_to_consumers()` feeds the normalized parquet + detected build to every state in the `_consumer_states: ClassVar[list[type]]` registry (assigned at module bottom: `GenomicGridState._consumer_states = [ComputeGridState, TraitBrowserState]`). `initialize_source()` does the same for an optional preloaded VCF; `set_shared_genome_build()` fans a manual build change to all consumers. **Fan-out mutates consumers directly via `await self.get_state(...)`** — never by yielding cross-state `EventSpec`s after the blocking `normalize_vcf()` call (that triggers Reflex's "Cannot add a child to an EventFuture that is already done" error and stalls the event queue, which manifests as sluggish/broken grid checkbox selection).
  - `PRSComputeStateMixin(rx.State, mixin=True)` — **reusable** genotype-consumer mixin: score loading via `PRSCatalog`, row selection, batch PRS computation, quality assessment, CSV export. Accepts genotypes via the additive `load_genotypes(path)` hook (the loose-coupling entry point used by any source), or directly via `set_prs_genotypes_lf()` / `prs_genotypes_path`. Designed for embedding in any Reflex app.
  - `ComputeGridState(PRSComputeStateMixin, LazyFrameGridMixin, AppState)` — the **By PRS** consumer. Owns no VCF/upload logic (genotypes are pushed in). `prs_view_mode` is fixed to `"individual"`, so it always renders the individual results table and never builds a trait summary.
  - `TraitBrowserState(PRSComputeStateMixin, LazyFrameGridMixin, AppState)` — the **By Trait** consumer. Groups PGS Catalog scores by EFO trait, tracks selected traits, resolves them to PGS IDs. `prs_view_mode` is `"grouped"`; its `compute_selected_prs()` override calls the base mixin then `build_trait_summary()` so the grouped view is the output.
  - **Important**: `AppState` must NOT inherit from `LazyFrameGridMixin` — otherwise substates that also list the mixin create an unresolvable MRO diamond.
- **Reusable components** (`prs_ui.components`): Each component function accepts a `state` class parameter, so the same UI works with any concrete state inheriting `PRSComputeStateMixin`. `prs_workbench(...)` is the unified single-tab layout (pluggable `source_section`, `prs_state`, `trait_state`, `mode_state`, `trait_selector`, optional `build_bar`, plus forwarded `results_table_kwargs` / `trait_summary_kwargs`) — render it in a host app with your own `source_section` to reuse the whole By PRS / By Trait experience. `vcf_source_section(source_state)` is the reference compact upload (collapsed normalized-VCF preview); `prs_shared_build_bar(source_state)` is the one-control build selector that fans out. `prs_section(state)` remains the older single-state entry point (build selector, score grid, compute button, progress, results). `trait_summary_table(state)` can be used independently for trait-grouped views. The per-mode controls are deliberately compact: engine selector, Include harmonized scores, Recover absent loci (WGS), and Refresh reference/audit cache. The WGS recovery checkbox is `reference_restoration` (default off): it fills missing reference alleles so absent scoring sites can count as hom-ref, correct only for genome-wide variant-only WGS. Recovered and unrestored result rows live in separate session caches (`prs_results_restored` / `prs_results_unrestored`); ticking the box switches caches when both already cover the selected scores, and computes only the missing side. Ancestry is autodetected per sample (majority vote becomes `selected_ancestry`); the trait dashboard Population dropdown is the only population override. All population percentiles are always computed and the chart carries its own per-population curve checkboxes. `prs_ancestry_selector(state)` is the cache-refresh control (kept for `prs_section` embedders).
- **Bell curve sizing is configurable** in both result tables. `prs_results_table(state, bell_curve_height=360, bell_curve_max_width=1200, detail_height="auto", bell_curve_config=None)` and `trait_summary_table(state, bell_curve_height=380, bell_curve_max_width=1200, large_bell_curve_threshold=4, large_bell_curve_height=460, large_bell_curve_max_width=1600, detail_height="auto", bell_curve_config=None)` expose the chart dimensions. **`detail_height` defaults to `"auto"`** so the detail panel grows to fit the bell curve — never pass a fixed numeric height unless you specifically need internal scroll within the panel. `bell_curve_config` is a shallow-merged dict of extra renderer keys (`labelTiers`, `labelMinGapZ`, `bands`, `marginTop`, etc.) for full per-app overrides. `prs_section(state, results_table_kwargs=None, trait_summary_kwargs=None)` forwards those dicts so embedders never need to fork the sub-tables to bump chart size. Default bell curve dimensions are sized to fit alongside the side panel without changing the underlying renderer layout; do not override `marginTop`/`marginBottom`/`legendY`/`yAxisMax` defaults unless you specifically need more headroom (changing them alters the curve aspect ratio).
- The Metadata tab shows **raw** PGS Catalog columns for general-purpose browsing of all 7 sheets.
- The Compute tab (default tab) uses **cleaned** data from `PRSCatalog` with normalized genome builds and snake_case column names. Scores are loaded into the MUI DataGrid with server-side virtual scrolling — no manual pagination. By default, **harmonized scores are included** (`include_harmonized=True`): when a user selects GRCh38, all ~5,300 scores are shown (not just ~600 native GRCh38), with a "Source" badge column distinguishing "Native" (green) from "Harmonized" (orange). The "Original Build" column shows each score's development build. The "Include harmonized scores" checkbox lives in each sub-tab's per-mode controls (`_workbench_mode_controls`), since it is a per-consumer setting. Harmonized scores receive a configurable quality penalty (`PRS_HARMONIZED_PENALTY`, default 0.90) in `synthetic_quality_score()` because coordinate liftover may introduce minor mapping errors.
- VCF upload triggers automatic normalization via `GenomicGridState.normalize_uploaded_vcf()` which runs `normalize_vcf()` (strip chr prefix, compute genotype, PASS filter) and shows the result in a browsable, collapsed-by-default preview grid. The normalized parquet is then pushed into **both** consumers (`ComputeGridState` and `TraitBrowserState`) via `load_genotypes(path)`, so a single upload powers both the By PRS and By Trait sub-tabs. The genome build is shared the same way via `prs_shared_build_bar` → `set_shared_genome_build`.
- **Normalization is the slow step, not upload — and it is content-aware cached (CRITICAL).** `normalize_uploaded_vcf()` reuses an existing normalized parquet when the normalization version matches and it is at least as recent as the source VCF (mtime check), so re-uploading the same file is instant. **Do NOT wire `on_upload_progress` on the VCF dropzone:** `normalize_vcf()` is synchronous CPU-bound work that blocks the asyncio event loop, so buffered upload-progress events replay *after* normalization completes and re-set the "uploading" flag with nothing left to clear it — which is what made normalization appear to "never finish" and "fire twice". Feedback is a single boolean gate `GenomicGridState.vcf_normalizing` driving a spinner + **indeterminate** `rx.progress` (no `value`); never show a fake determinate percentage for normalization.
- **A grid's table belongs to one visitor (CRITICAL: a genome leaked between visitors up to prs-ui 0.5.1).** `LazyFrameGridMixin.set_lazyframe` (reflex-mui-datagrid 0.3.14) files the table under the state's class name, one for the whole server, so every grid state must set `set_lazyframe = set_visitor_lazyframe` (`prs_ui.mixin`; `PRSComputeStateMixin` does). Uploads go to one folder per content (`data/input/vcf/<sha256>/<name>`), since two visitors may both upload a `sample.vcf`. Sorts pass `with_tie_breakers`, and selection handlers ask `header_checkbox_click` first: the header checkbox means every match, loaded or not. Test: `prs-ui/tests/test_visitors_are_separate.py`.
- **A search never clears a selection** ([#4](https://github.com/dna-seq/just-prs/issues/4)). `selected_pgs_ids` / `selected_traits` outlive the grid's rows: `load_compute_scores` and `load_traits` clear them only when `_selection_view()` changes (genome build, harmonized scores, and for traits the grouping), then re-project them onto the new rows. Select Filtered and the header checkbox add every match of the applied search and column filters, not only the 500 rows loaded so far.
- **Selection grids are read-only until genotypes load.** Both `prs_scores_selector` and the trait `trait_selector` gate on `selection_ready = (state.prs_genotypes_path != "") & ~GenomicGridState.vcf_normalizing`: the checkbox column is hidden (`checkbox_selection=selection_ready`), the grid box is dimmed (`opacity 0.55`) and made non-interactive (`pointer_events="none"`), the Select/Clear buttons are disabled, and an explicit callout tells the user to upload a VCF first (switching to a "normalizing…" message while `vcf_normalizing`). Scores/traits still load and render on page open so the catalog is browsable; only selection is locked.
- PRS results include **quality assessment**: AUROC-based model quality labels (High/Moderate/Low/Very Low), effect sizes (OR/HR/Beta with CI), classification metrics (AUROC/C-index), evaluation population ancestry, and plain-English interpretation summaries. Results can be exported as CSV via `download_prs_results_csv()`. Individual By PRS also offers an extract-only per-variant Parquet/CSV (`download_selected_contributions_*`, default this sample's top 500 `|contribution|`) — that filter never changes `compute_selected_prs`. The Trait Distribution report (and the individual Distribution chart) can be saved as a PNG via the header **Download PNG** button (`download_selected_distribution_png`).
- PRS result rows use **foldable detail panels** (reflex-mui-datagrid >= 0.2.0 `detail_columns`) to show interpretation, quality summary, population percentiles, reference source, and effect size inline below each row. The old separate "Detailed interpretation cards" section has been replaced by these inline expandable panels.
- PRS result rows show explicit **reference percentile status**: whether precomputed 1000G reference data exists (`precomputed(...)` vs `not precomputed`), which populations are available, and the source (`HuggingFace prs-percentiles` vs local cache). UI text clarifies these reference distributions are precomputed from reference panel scoring, not direct PGS Catalog API percentiles.
- `lazyframe_grid()` already sets `pagination=False`, `hide_footer=True`, and `on_row_selection_model_change` internally — do NOT pass any of these again or you get a duplicate kwarg error. To customize row selection handling, override `handle_lf_grid_row_selection` in the concrete state class.
- **Server-side grid selection MUST be re-projected onto the loaded rows after every sort/filter/scroll, keyed by the grid's own stable column (CRITICAL).** The MUI selection model is keyed by the positional `__row_id__` that `lazyframe_grid()` renumbers on every sort/filter, so it is *not* a durable selection store — keep the durable selection in your own var (`selected_pgs_ids`, `selected_traits`, `metadata_selected_ids`) and re-derive the MUI model from it whenever the loaded rows change. Use the shared pure helpers `prs_ui.mixin.loaded_grid_selection_model(rows, selected_keys, key_field)` (rebuild the `{type:"include", ids:[...]}` model) and `merge_loaded_grid_selection(rows, current_selection, model, key_field)` (merge a checkbox event while preserving off-page/filtered-out selections). The `key_field` **differs per grid** and must match the column actually present in that grid's rows: `pgs_id` for the By-PRS scores grid, `trait` for the By-Trait grid, `"Polygenic Score (PGS) ID"` for the raw metadata grid. A concrete state must override `handle_lf_grid_row_selection`, `handle_lf_grid_sort`, `handle_lf_grid_filter`, `clear_lf_grid_filters`, and `handle_lf_grid_scroll_end` to call its own `_sync_loaded_*_selection()` after delegating to `LazyFrameGridMixin.<handler>(self, ...)`. **Re-syncing with the wrong key field (e.g. inheriting the `pgs_id`-keyed sync on a grid whose rows have no `pgs_id`) silently pushes an empty model on every sort — the durable badge stays correct while the checkboxes clear, and the next click collapses the selection.** Regression coverage: `prs-ui/tests/test_grid_selection.py`.

### Running the UI

**An installed prs-ui runs from its own app folder.** Reflex needs `rxconfig.py` and `assets/` in its working directory and writes `.web/` there. A checkout has them in `prs-ui/`; a wheel ships them as `prs_ui/_reflex/rxconfig.py` and `prs_ui/assets`, and `cli._reflex_app_dir` copies them into `platformdirs.user_data_dir("prs-ui")/app` on every start (up to 0.5.2 an installed `ui` never started: `rxconfig.py not found`). Test: `prs-ui/tests/test_standalone_launch.py`; before a release, start the built wheel from a clean venv.

The web UI is a Reflex app in the `prs-ui/` workspace member:

```bash
uv sync --all-packages
uv run ui   # alias: uv run start
```

Or equivalently:

```bash
cd prs-ui
uv run reflex run
```

This launches a local web server (default http://0.0.0.0:3000 with backend on port 8000). The CLI uses Reflex's port conflict handling for both frontend and backend, passes both resolved ports explicitly to Reflex, and always prints the UI URL prominently at startup. The `ui` and `start` script entry points (aliases) are defined in both the root `pyproject.toml` (convenience) and `prs-ui/pyproject.toml`, pointing to `prs_ui.cli:launch_ui`.

### Computing PRS on a custom VCF

**Via CLI:**

```bash
# Normalize a VCF to Parquet first (optional, but recommended for repeated analyses)
prs normalize --vcf /path/to/your/sample.vcf.gz --pass-filters "PASS,." --min-depth 10

# Single score
prs compute --vcf /path/to/your/sample.vcf.gz --pgs-id PGS000001

# Multiple scores at once
prs compute --vcf /path/to/your/sample.vcf.gz --pgs-id PGS000001,PGS000002,PGS000003

# Explicit genome build + JSON output
prs compute --vcf /path/to/your/sample.vcf.gz --pgs-id PGS000001 --build GRCh37 --output results.json
```

**Regular VCF vs gVCF scoring semantics:** `compute_prs()` and `compute_prs_duckdb()` default to `genotype_input_mode="auto"`. Regular uploaded VCFs are treated as **variant-only**: an absent scoring locus can be inferred as homozygous-reference only when the scoring file provides an explicit `reference_allele`; if the reference allele is unknown, the locus is counted as `variants_unscorable_absent` and is not silently guessed. gVCF/all-sites/ref-block inputs are treated as `all_sites`, where an absent locus remains unavailable. Use `genotype_input_mode="plink_present_only"` when validating against PLINK2 on a PGEN converted from a variant-only VCF, because PLINK only scores variants present in that PGEN and does not infer absent loci as homozygous-reference. The UI exposes `variants_observed`, `variants_assumed_hom_ref`, `variants_unscorable_absent`, and `variants_no_call` so low coverage is not confused with ancestry mismatch. **Matching is allele-aware, not position-only** (both engines, `vcf.allele_compatible_expr` ⇄ `prs._duckdb_matched_sql`): an SNV row scores only from an SNV record, an indel row needs its effect allele and a known other allele (`other_allele`, else `hm_inferOtherAllele` candidates) among the record's alleles, multi-allelic ALTs are split, and a position with only incompatible records is scored as absent and counted in `variants_allele_mismatch`. **A strand-flipped SNV row is complemented once, per row, against the panel's site ([#16](https://github.com/dna-seq/just-prs/issues/16)).** Some files give an SNV on the reverse strand (PGS003429's rsID-crosswalk rows: effect `G` at a C>T site), and before #16 the sample engines scored such a row as matched with dose 0 while the reference scorer left it unmatched. A row flips (its effect allele, a one-base `other_allele` and a one-base author `reference_allele` become their complements) when the reference panel's SNV records at its position hold the complement of its effect allele and not the effect allele itself, the site is neither palindromic (A and T, or C and G, among its alleles) nor multi-allelic, and a one-base author `other_allele` is absent from the site while its complement is present. A multi-base `other_allele` holds the row; `hm_inferOtherAllele` is not read (its strand is undocumented). The panel's PAR1/PAR2 contigs count as X, as the matcher names them. These are the PGS Catalog calculator's defaults (pgscatalog-match: flips on, `--keep_ambiguous` and `--keep_multiallelic` off, an unflipped match always first). **The decision is made from the panel's alleles, never from one sample's record:** a record cannot tell a flip from a locus restored from REF, a real third allele or an array's `ref=alt` hom. `just_prs.strand` holds the rule (`decide_strand_flips`, SQL in `site_bits_sql` / `flip_case_sql`) and `apply_strand_flips`. The `strand_flips` pipeline asset builds it once per build into `strand_flips[_<build>].parquet` (`pgs_id, chrom, pos, effect_allele, other_allele` → flipped alleles) from the pipeline panel (`PRS_PIPELINE_PANEL`, default 1000G), and `hf_strand_flips` publishes it to `data/reference/` in `just-dna-seq/pgs-catalog`. Both run in `score_and_push` as well as `reference_allele_pipeline` and `full_pipeline`, so a score that gets its curves gets its flips in the same run; an unreadable scoring parquet is re-fetched once and the table rebuilt, and an asset that still misses a score fails rather than publish a table the curves disagree with (the reference decides flips from the panel it scans, the sample engines only from the table). Every matcher applies the same flips before matching: both sample engines and `compute_prs_batch` (`strand_flips=`, a frame or path, right after `_normalize_scoring_columns` and before restoration, so the REF fill, dosage and ploidy see the flipped allele; the low-level engines stay network-free and flip nothing without it), `PRSCatalog.compute_prs` / `compute_prs_batch` (`strand_flips_path(build)` goes through `hf.ensure_strand_flips`: pulled when missing or unreadable, and pulled again when HF holds a newer one, asked at most once per `PRS_CATALOG_MAX_AGE_HOURS` (stamp `.strand_flips[_<build>].parquet.checked_at` beside it), since the table grows with the catalog; HF is asked at most once per build and catalog instance; while it is unpublished, or a local copy is unreadable, nothing flips and an eliot message says so; a PGS ID matches the table case-insensitively), `prs compute`, `prs contributions`, `prs plot` / `prs prompt` (their result-cache key names the table's size and mtime, so a score cached before it was published is recomputed) and the UI (they pass the published table), `compute_array_prs` (`strand_flips=`, else the published table for the build it scores, pulled like the universe), `contributions` (a `strand_flipped` column), the canary audit, and the sample-score engine. The reference scorer decides the same rows from the panel it scans: `_ResolvedRefPanel.match_scoring` reads a chunk's panel records once, decides and applies flips, then joins, so `_count_rows_once` and the one-copy deltas see the flipped alleles; `match_scoring_to_pvar` does the same in memory; `match_mode="id"` keeps PLINK2's behaviour; `REFERENCE_SCORES_VERSION` 4, and `backfill-quality` recounts with flips any cached score whose match counts lack `variants_strand_flipped`. The sample-score fingerprint includes the score's flip rows (unchanged for a score with none), so a published result scored without them is stale. `PRSResult.variants_strand_flipped` counts the rows flipped; the reference records it in each per-PGS `scores.parquet`, `ScoringOutcome` and `{panel}_quality.parquet`. **Copies follow the karyotype** (`just_prs.karyotype`): both engines take `sample_karyotype=` (XX/XY/XXY/X0/`unknown`; default `None` infers it from the genotypes, cached per file) and `x_coding=` (`XChromosomeCoding.COPIES` default = PLINK2 `--xchr-model 1`; `DOSAGE_COMPENSATION` = `--xchr-model 2`: a man's non-PAR X 0..2, Y and MT still once, as PLINK2 counts them under every model). A man's non-PAR X and Y, and MT in anyone, are one-copy regions: a haploid GT (`"1"`) and a diploid-written hom (`1/1`, which DeepVariant 1.1.0 writes for every male X call) both count once; a het there, or any call on Y without a Y, is a `variants_ploidy_conflict` no-call; an absent hom-ref locus counts the region's copies. PAR is diploid. The GT is never rewritten; the normalized `genotype` of a haploid GT is one-element (`["G"]`). `PRSResult` carries `karyotype`, `karyotype_source`, `x_coding`, `variants_hemizygous` and `reference_coding_mismatch` (True when any scored one-copy row was not doubled: the legacy `{panel}_distributions.parquet` counts a man's X and Y and everyone's MT twice, because pgenlib returns a haploid call as 0/2). Never "fix" a man's X back to 2 copies by default: a man has one X. Details: [docs/vcf_flow.md](docs/vcf_flow.md). **Non-additive scores are flagged; dominant and recessive rows are modelled:** `PRSResult.model_flags` lists `ScoringModelFlag` values (`dominant`, `recessive`, `interaction`, `diplotype`, `haplotype` from the typed `is_*` columns; `ratio_weights` from a `weight_type` header such as PGS000152's "Odds Ratio over expected risk"; `dosage_weights_ignored` when `effect_weight` sits beside `dosage_*_weight`, PGS002246). **A dominant row scores `min(dose, 1)` and a recessive row `max(dose - 1, 0)`, as PLINK2 `--score` computes them ([#23](https://github.com/dna-seq/just-prs/issues/23) part 2):** `_normalize_scoring_columns` gives each row `_formula` (`FORMULA_ADDITIVE` / `FORMULA_DOMINANT` / `FORMULA_RECESSIVE`; a row marked both, or a per-dosage-weight file, stays additive), and both sample engines (`_formula_dose_expr` ⇄ `_with_formula_sql`, applied to every resolved dose, so `contributions` follows), the reference scorer (`reference._formula_row_scores`: the row's dose assembled over its records after `_count_rows_once`, REF-effect subtraction included, then the formula, from one small separate genotype read) and the theoretical statistics (a Bernoulli dose: P = 1 − (1 − f)² dominant, f² recessive; a frequency-filled row takes P as its expected dose) compute it. Diploid only: off the diploid genome (a man's non-PAR X, Y, MT) such a row has no formula, so a call there is a `variants_ploidy_conflict` no-call and an absent row is unscorable (PLINK2 refuses them there); the reference leaves it out of the sum, the match counts and the manifest. In the catalogue (2026-12-27) that is PGS000318/319 (2 recessive rows each) and PGS000802 (14 rows); PGS004700's recessive rows are HLA haplotypes with no position and stay approximated. Staleness is scoped to those scores, never a global version bump: a cached `scores.parquet` without `formula_terms_modelled` is stale only when its scoring file has modelled rows (`_cached_scores_current(..., scoring_parquet)`), `with_formula_columns` labels such an additive-era curve `approximated`, and `scoring_file_fingerprint` adds a `formula_v1` line only for such a file, so a public-genome result summed before #23 misses the precomputed lookup and `--repair-invalid` rescores its part. The CLI result cache adds `+formula1` to such a score's key, and `enrich_prs_result` gives a strict modelled score no reference percentile from a curve whose quality row lacks `formula_terms_modelled` (`PRSCatalog.reference_curve_models_formula`: scored before #23); the default places it with a caveat. Every other non-additive model stays `sum(effect_weight * dosage)`. **The formula is labelled, and strict claims no scale for an approximation ([#23](https://github.com/dna-seq/just-prs/issues/23)):** `prs.scoring_formula(scoring_lf, header)` → `ScoringFormula` (`flags`, `status` `FormulaStatus.EXACT` / `APPROXIMATED`, `unsupported_terms`: rows an unsupported `is_*` column marks, rows marked both dominant and recessive, or every row for a whole-file flag; `modelled_terms`: rows computed as dominant or recessive); every flag in `APPROXIMATED_FLAGS` (all but dominant and recessive) makes a score approximated. `PRSResult.formula_status` / `formula_unsupported_terms` / `formula_terms_modelled` carry it under both contracts. Under strict an approximated score keeps its additive sum, labelled, but gets no theoretical statistics (`prs:matched_terms_statistics_withheld` reason `formula_approximated`) and no reference percentile (`enrich_prs_result`: method `strict_unsupported_formula`, a caveat naming the flags). The reference side reads the same from the scoring file, not the panel: `reference.with_formula_columns` fills `formula_status`, `formula_flags`, `formula_unsupported_terms` in `{panel}_quality.parquet` (beside `formula_terms_modelled`, which the scorer writes into each `scores.parquet`) (null when the scoring parquet is not cached: unknown, never assumed exact), and the published `{panel}_matched_rows_index.parquet` and dataset card carry them, so a consumer can tell a curve of the file's own score from an additive approximation. Test: `just-prs/tests/test_scoring_formula.py`.

**Strict scoring contract (opt-in; the default above is unchanged).** `scoring_contract=ScoringContract.STRICT` (`just_prs.prs.ScoringContract`, exported; default `DEFAULT`) on `compute_prs`, `compute_prs_duckdb`, `compute_prs_batch`, `PRSCatalog.compute_prs` / `compute_prs_batch` and `array_scoring.compute_array_prs`, and `prs compute --strict`, scores as just-dna-format's model modules require ("report a missing genotype as missing; never read absent from a variant-only callset as hom-reference; never impute from a training frequency"; plan: [docs/module-consumer-plan.md](docs/module-consumer-plan.md) A1-A4). A called genotype scores as always, and a no-call stays missing. In a variant-only input an absent scoring row gets a hom-ref dose only when the caller has proven the position callable: its `(chrom, pos)` is in a caller-supplied position set (a `Path` or `pl.DataFrame` passed as `reference_restoration`, checked per row), its reference allele is known (the scoring file's own, or the universe's when one is given, scoped as in the default), and its position holds no incompatible record (an allele mismatch stays missing even inside the set). Such a row counts its region's copies, one for a man's non-PAR X, and is reported in `variants_callable_reference`; `variants_assumed_hom_ref` is 0, `variants_unscorable_absent` counts every other absent row, `variants_ref_resolved_*` count only rows given a callable reference, and `variants_matched`, `weight_mass_matched` and `weight_mass_coverage` count observed calls plus callable reference, nothing else. With no set, strict scores present calls only (the same score and matched count as `plink_present_only`). `reference_restoration=True` or a `Chip` raises `ValueError`, since a whole-genome or chip declaration is not evidence that a position was callable; `maf_fill=True` raises, and `compute_array_prs` also refuses `ld_proxy=True` (pass both `False`) and scores the array's own calls with no restoration. All-sites and gVCF inputs keep their mode. A strict score's theoretical mean and SD sum over exactly its matched terms (A4; just-dna-format D14): an observed call or a callable reference, each with the copies the score counts (`_dose_scale · _ploidy · f` for the mean, `_dose_scale² · _ploidy · f(1−f)` for the variance, Hardy–Weinberg, independent loci; a fixed allele, `f` = 1, adds its dose and no variance). `percentile_method` is then `theoretical_matched_terms` and `PRSResult.theoretical_basis` `matched_terms`, at the coverage `weight_mass_coverage` gives. They are withheld, not approximated, for per-dosage weights, a file without frequencies, a matched non-zero-weight term with no frequency in [0, 1], and two matched terms at one site (dependent dosages, as the compiler withholds its analytic reference). A strict score whose weight-mass coverage is below 1 (one part in 10⁹ tolerated, since two float sums can differ in the last digit) gets no reference-panel or per-population percentile from `enrich_prs_result`, which keeps its matched-terms percentile marked unreliable with a caveat that it is not a population percentile; `prs compute --strict` gives such a score no custom-file percentile; and the catalog never answers a strict call from a precomputed public result (`resolve_official_prs` / `lookup_precomputed_prs` are not called; `prs compute --strict --precomputed require` is refused). `PRSResult.scoring_contract` names the contract (`default` / `strict`); under `DEFAULT` every count and score is the same as before the contract existed. Test: `just-prs/tests/test_strict_contract.py`.

**Theoretical statistics sum over the terms the score sums, under both contracts (B4, [docs/module-consumer-plan.md](docs/module-consumer-plan.md)).** The default's matched terms are observed calls and assumed hom-ref (restored) loci, with the same copies and the same withholding as strict; a frequency-filled row (`maf_fill`) adds its expected dose to the mean and no variance, so filling never moves the z-score. The default keeps `percentile_method` `theoretical` and sets `theoretical_basis` `matched_terms`. Before B4 the default summed every row with a frequency, so an absent row the score could not count moved the mean but not the score: on anton, PGS000010 sat at z −5.04 (percentile 0) where its scored rows give −0.60, and PGS002246 at +8.94 where they give +1.77. `RuntimeResultRow.theoretical_basis` carries it into `runtime_results.parquet` (null in rows written before), and a checkpoint part below `PART_SCHEMA_VERSION` 2 is quarantined and rescored, so one published table never mixes the two bases. Tests: `test_strict_contract.py` (`TestDefaultMatchedTermStatistics`), `test_percentile.py` (anton ground truth), `test_sample_score_checkpoints.py`.

**A published reference is labelled published and placed empirically (A7, [docs/module-consumer-plan.md](docs/module-consumer-plan.md)).** `PRSCatalog.percentile_full(..., quantiles=[(level, value), ...])` places a score among published quantiles (just-dna-format `score_references` rows with `statistic = quantile`, `level` a probability in [0, 1]) as a bracket, never a normal CDF and never interpolated: `method` `published_quantiles`, `percentile` None, `percentile_lower` / `percentile_upper` the highest level whose quantile lies below the score and the lowest whose quantile lies above it (0 and 100 for the open tails; a score equal to a quantile, as a discrete score of a few loci often is, is bounded by its neighbours). With Q(p) = inf{x : F(x) >= p} the bracket holds every rank a person with that score can have, whatever the distribution's shape. `just_prs.quantile_bracket.quantile_bracket` is the pure function; it refuses a level outside [0, 1], a level published twice with two values and a set whose values fall as the level rises. A passed `mean` / `std` is labelled by `statistics_basis`: `published_statistics` (default; before A7 it was called `theoretical`) or `theoretical`. Both published methods describe the full score, so a `weight_mass_coverage` below 1 (one part in 10⁹ tolerated) withholds them: no percentile, bracket or z-score. The reference-panel tier keeps its normal CDF over the panel's mean and SD. `PercentileMethod` (`just_prs.models`) names every method value. Nothing reads a module yet (A5), so only a caller passing published values reaches this. Test: `just-prs/tests/test_quantile_brackets.py`.

**A multinomial-logit model is evaluated whole or not at all (A6, [docs/module-consumer-plan.md](docs/module-consumer-plan.md)).** `just_prs.multinomial.evaluate_multinomial(model, dosages)` evaluates an IrisPlex-style model (just-dna-format `link = multinomial_logit`): `MultinomialModel(reference_class, equations)`, one `MultinomialEquation` per non-reference class with a required `intercept` (the format's only covariate, `constant`; never defaulted, since a module may not invent one) and `MultinomialTerm(locus, effect_allele, coefficient)` rows. Dosages are keyed by `(locus, effect_allele)` and are whole copy counts (0, 1, 2; a fraction is an imputed dosage and is refused), or None when missing. The reference class's predictor is 0 and one softmax, computed with the largest predictor subtracted, covers every class. Any missing term gives `complete=False` with `missing_terms` and no probabilities or predictors: never a partial sum, a frequency fill or a renormalised subset. No predicted class or threshold: those are the module's. Pure logic; matching a sample's calls to the keys is the module reader's job (A5). Checked against HIrisPlex (Walsh 2014): with every dosage 0 its eye, hair and hair-shade models give the workbook's printed probabilities. Test: `just-prs/tests/test_multinomial.py`.

**A compiled module is read, verified and scored strictly (A5, [docs/module-consumer-plan.md](docs/module-consumer-plan.md)).** `just_prs.module_reader.read_module(path) -> Module` reads a just-dna-format module directory (one parquet per table plus `manifest.json`) through the format: `verify_manifest(require_marketplace=False)` (a module whose files do not hash to it is refused, `ModuleError`), rows validated with the format's row models, `parse_members` for the `meta` selector; a module not compiled on GRCh38 is refused. It builds an `identity` model as additive terms and a `multinomial_logit` model as A6's `MultinomialModel` (reference class: the outcome row with empty `versus`; each class's `covariate=constant` row its intercept); placement and site alleles of an rsID-only term come from the compile (its `resolution_loci`), an unplaced term is always missing. A **bound** model's effective terms are the `catalog_score_terms` base with the module's overrides applied by the format's own replay (`catalog_scores.effective_terms`, 0.15; model handles compared as the format's `key_text` compares them, case folded, as the compiler groups rows), and the module is refused unless the replay hashes to the manifest's `effective_signature` and the base to its `scoring_digest` (`jdf1`). `score_module(module, genotypes_parquet, *, callable_positions=, ancestry=, sample_karyotype=, x_coding=, strand_flips=, reference_universe=, models=)` scores under `ScoringContract.STRICT` only and reads no network: an identity model through `compute_prs_duckdb`, below its `weight_coverage_floor` (empty: 1.0) no score (`coverage_below_floor`, with the coverage and missing terms), at or above it `scored` or `partial`; a multinomial model from per-term strict doses (`extract_prs_contributions`), `incomplete` with no probabilities when any term is missing. An unbound identity model may carry one `covariate=constant` row, its published starting value (just-dna-compiler RM757, format 0.16): it is added to the score and to the matched-terms and analytic means, never to an SD or to coverage, a published mean or quantile already includes it, and the analytic mean is then rebuilt from the terms' frequencies so it is never counted twice; two of them, one without a locus term, one naming a phenotype or one on a bound model refuse the module. A result is keyed `module:<module>/<model>`, so nothing keyed on a PGS ID (precomputed results, reference-panel curves, quarantine, absolute risk, curated direction) attaches to it; a bound PGS ID is provenance only, and only Catalog-kept rows of a bound model take that score's strand flips. References are of exactly the sample's `ancestry` (None: none; a cohort that states no ancestry, as the compiler's pooled `rs334_dosage` example, or states `multi`, as format 0.16 writes it, matches no sample): a cohort's published quantiles with its mean/SD give one bracket carrying the z-score (A7), mean/SD alone a normal CDF, both withheld from a partial sum; the compiler's analytic HWE reference only at full coverage; a bound model with `catalog_identical` false gets no published reference. `prs_catalog.published_percentile()` is the pure tier 0/1 of `percentile_full` the reader uses. CLI `prs module score MODULE_DIR --vcf VCF [--callable-positions BED_OR_TABLE] [--ancestry SUPERPOP] [--model H] [-o JSON]` (`just_prs.module_cli`): normalizes the VCF into `<cache>/normalized/modules/` with no FILTER applied and scores its PASS records, a position holding a non-PASS call never callable (missing, not reference), refuses a non-GRCh38 header, takes callability only from the named file (a BED, 0-based half-open, any column count, `track`/`#` lines skipped, read by a DuckDB range join; or a `chrom,pos` table; never assumed), pulls the universe only with a callable set, uses the published strand-flip table when present, places no reference without `--ancestry`, and writes JSON keyed `module:<module>/<model>`. Out of scope: the UI, a catalog of modules, registry download. Test: `just-prs/tests/test_module_reader.py` (compiles the vendored examples, the compiler's two reader examples `metaprs_cad_override` and `rs334_dosage` among them, and an edited copy with overrides, a floor and references; anton for scoring).

**Via Python API (recommended for scripting):**

```python
from just_prs import PRSCatalog, normalize_vcf, VcfFilterConfig
from pathlib import Path

catalog = PRSCatalog()

# Normalize VCF to Parquet (strip chr prefix, compute genotype, quality filter)
config = VcfFilterConfig(pass_filters=["PASS", "."], min_depth=10)
parquet_path = normalize_vcf(Path("/path/to/your/sample.vcf.gz"), Path("normalized.parquet"), config=config)

# Search for scores related to a trait
scores = catalog.search("type 2 diabetes", genome_build="GRCh38").collect()
print(scores.select("pgs_id", "name", "trait_reported"))

# Compute PRS for a single score
result = catalog.compute_prs(vcf_path=Path("/path/to/your/sample.vcf.gz"), pgs_id="PGS000001")
print(f"Score: {result.score:.6f}, Match rate: {result.match_rate:.1%}")

# Batch computation for multiple scores
results = catalog.compute_prs_batch(
    vcf_path=Path("/path/to/your/sample.vcf.gz"),
    pgs_ids=["PGS000001", "PGS000002", "PGS000003"],
)
for r in results:
    print(f"{r.pgs_id}: score={r.score:.6f}, matched={r.variants_matched}/{r.variants_total}")

# Look up best evaluation performance for a score
best = catalog.best_performance(pgs_id="PGS000001").collect()
```

**Via Web UI:** Open the Compute PRS tab and upload your VCF once (drag-and-drop) into the shared source at the top; the genome build is auto-detected. Then pick a sub-tab: **Select by PRS** to check individual scores and compute an individual results table, or **Select by Trait** to select entire trait groups (e.g. "type 2 diabetes mellitus") — all associated PGS models are computed and automatically grouped into a trait summary with consensus bell curves, outlier detection, and quality breakdown. Both sub-tabs share the same uploaded VCF.

### VCF aliases (`prs alias`)

Named shortcuts for frequently used VCF files. Built-in aliases `anton` and `livia` point to `~/.cache/just-prs/genomes/` and **auto-download from Zenodo** on first use. The `--vcf` option on `compute`, `plot bell-curve`, `plot multi-ancestry`, and `plot trait` accepts either a file path or an alias name.

| Alias | File | Zenodo |
|-------|------|--------|
| `anton` | `antonkulaga.vcf` (~482 MB) | [18370498](https://zenodo.org/records/18370498) |
| `livia` | `SIMHIFQTILQ.hard-filtered.vcf.gz` (~333 MB) | [19487816](https://zenodo.org/records/19487816) |

User aliases are stored in `~/.cache/just-prs/vcf_aliases.json`. CLI commands: `prs alias list`, `prs alias set <name> <path>`, `prs alias remove <name>`. Downloads use atomic writes (`.tmp` + rename) and content-length validation to prevent truncated files.

### Visualization via CLI (`prs plot`)

Altair is a core dependency — HTML/JSON export works out of the box. PNG/SVG requires the `viz` extra (`pip install "just-prs[viz]"`). Reference distributions are loaded from cache automatically (pulled from HuggingFace on first use). All plot commands except `strip` accept `--vcf` (path or alias) to auto-compute PRS and plot in one step. `--reference-restoration` is the same contract as `prs compute` (`off` / `wgs` / a chip id; default `off` — [docs/reference-restoration.md](docs/reference-restoration.md)). PRS results are cached per `(pgs_id, build, ancestry, normalization_version, vcf_size, vcf_mtime, restoration)` — `off` keeps the historical key so unrestored hits still match. Use `--no-cache` to force recomputation. Trait matching uses the UI EFO label (e.g. `intelligence`) first, then the catalog reported name; `--fuzzy` is only needed when a substring hits several traits.

```bash
# One-liner: compute + plot for a trait using an alias (auto-downloads VCF)
prs plot trait "type 1 diabetes" --vcf livia -o t1d.html --show-table
prs plot trait BMI --vcf anton -o bmi.html --show-table

# Fuzzy trait matching (substring)
prs plot trait thrombosis --vcf anton -o dvt.html --fuzzy --show-table

# Overlay all 5 population reference curves on trait chart
prs plot trait BMI --vcf anton -o bmi.html --show-table --all-ancestries

# Or select specific populations
prs plot trait BMI --vcf anton -o bmi.html --ancestries EUR,AFR,EAS

# Single PGS bell curve with auto-computed score
prs plot bell-curve PGS000001 --vcf anton -o bell.html
prs plot bell-curve PGS000001 -o bell.html -a AFR --user-score 0.274

# All five population curves overlaid (single PGS ID)
prs plot multi-ancestry PGS000001 --vcf livia -o multi.html
prs plot multi-ancestry PGS000001 -o multi.html --ancestries EUR,AFR,EAS

# Trait-grouped from pre-computed results
prs plot trait "type 2 diabetes" -o t2d.html --results my_results.json

# Percentile strip chart (requires computed results JSON)
prs plot strip results.json -o strip.html --title "My PRS Report"

# Force recompute (bypass result cache)
prs plot trait BMI --vcf anton -o bmi.html --no-cache

# WGS reference-allele fill (same flag as `prs compute`)
prs plot trait intelligence --vcf anton --reference-restoration wgs -o compare.html
```

Output format is auto-detected from file extension (`.png`, `.svg`, `.html` with hover tooltips, `.json` Vega-Lite spec). All plot commands accept `--width`, `--height`, `--panel`, `--cache-dir`, and `--no-cache`. The `trait` and `strip` commands accept `--results` with a JSON file of user PRS results (list of `{pgs_id, score, percentile, ...}`).

### AI prompts for agents (`prs prompt`)

The UI Ask-AI buttons are also a CLI. Progress goes to stderr; the prompt is stdout.

```bash
prs prompt intelligence --vcf Anton=anton --vcf Livia=livia
prs prompt BMI --vcf anton | claude
prs prompt intelligence --results family.json -o prompt.txt
prs prompt PGS000001 --vcf anton --assistant claude --url
prs prompt intelligence --vcf Anton=anton --vcf Livia=livia --reference-restoration wgs
```

`--assistant other` (default) prints the full prompt. `--url` emits a prefilled
Claude/ChatGPT/Perplexity/Grok link. Repeat `--vcf` the same way as `plot trait`.

### Score curation: direction and trait clusters (`curation/`)

PGS Catalog metadata does not say what a *higher* score means, and one ontology term can mix opposite phenotypes (`age at death` holds both "All-cause mortality", HR 1.10, and longevity-direction scores). Curation fixes this in reviewable text under `curation/`: `clusters.yaml` (domain → concept → phenotype, each concept with an axis and a valence, each phenotype with `sign: ±1` against the axis) and `publications/<PGP>.yaml` (per-score `score_effect.direction` + `target`, `polarity`, verbatim provenance, `agent_proposed` → `human_verified`). Three Claude Code skills drive it: `curate-papers` (publication queue `curation/queue.csv`), `curate-trait` (one trait, interactively; worklist `curation/traits/<slug>.yaml`), and `curate-traits` (map-reduce over many traits: `prs curation stage <slug>` gives each fresh `trait-curator` agent a private copy under the gitignored `curation/staging/`, `prs curation merge <slug>` merges it back three-way and reports conflicts; `prs curation prioritize` ranks all trait groups into `data/output/curation/trait_priorities.csv`). Both share one helper `uv run prs curation`, the low-effort `score-lookup` subagent, and the rules in [docs/curation-rules.md](docs/curation-rules.md). The skills (`prs`, `curate-papers`, `curate-trait`) and the agent live in the Claude Code plugin `plugins/just-prs/`; the repo root is also its marketplace (`.claude-plugin/marketplace.json`, `/plugin marketplace add dna-seq/just-prs`). Keep real files inside the plugin (symlinks pointing out of a plugin are not reliably followed) and bump `plugin.json` `version` with the `just-prs` package version. Design: [docs/score-annotation-plan.md](docs/score-annotation-plan.md).

Rules: never guess a direction (no verbatim quote → `score_effect: null` + `unannotated_reason`); only a human sets `human_verified`; `queue.csv` and `progress.txt` are written only by the helper. Quote checks read raw sources under `<cache>/annotation_lookups/<PGP>/` (the `annotation_lookups` DEV entry in `cache_audit.CACHE_MANIFEST`), never the agent's `lookup.json`. `NOT_RUN` checks are not passes. Curation agents never score genomes or panels (`prs compute`/`plot`/`reference`, `pipeline`): parallel million-variant scoring exhausts RAM, and `curation context --top-variants` is the only scoring-file read — streaming `top_k` on a cache hit, and on a miss one fetch at a time under `<cache>/annotation_lookups/.scoring_fetch.lock`, HF parquet mirror first (`scoring.mirror_scoring_file`), EBI parse as fallback. `prs curation build` compiles `curation/` into `score_annotations.parquet` (grain `pgs_id`, **resolved rows only** — the published table) + `curation_review.parquet` (same columns + `review_reason`: no direction, explicit `review_reason`, low-confidence-only evidence, or lead variants `disagree`/`mixed`, or an unverified `corrections` entry; a `human_verified` direction is always resolved). **`corrections`** records every deliberate deviation from the paper — `deposit_inverted` (whole-file allele swap: direction/polarity are recorded *as distributed* and `paper_direction` keeps the paper's claim), `partial_allele_inconsistency`, `broken_weights` (proposed quarantine), `metric_not_from_file` (paper metrics describe the authors' score, not the file) — with evidence, date, author and an `upstream_report` slot; scoring weights are never edited. Published as `corrections_json` / `correction_kinds` + `trait_clusters.parquet` + `concept_search_terms.parquet` (grain `cluster, phenotype, term`: concept/phenotype labels, curated `aliases`, and every catalog name of member scores — ontology label and ID, reported trait, score name — so merging never hides a score from search) + `curation_manifest.json`. Every row carries source links (`pgs_catalog_url`, `publication_url`, `pubmed_url`, `europepmc_url`, `doi_url`) plus `lookup_files_json` (cached raw sources under `<cache>/annotation_lookups/<PGP>/`, not published) next to `provenance_json`, so a reviewer agent can reopen the evidence. A score that moves to review drops its old published row at push. `prs curation push` publishes them to `just-dna-seq/pgs-catalog` `data/metadata/` in one commit (`hf.push_curation_tables` / `pull_curation_tables`, `hf.CURATION_FILES`). They are deliberately **not** in `CLEANED_PARQUET_FILES` until the first push exists, so catalog pulls never fail on a missing file. The Curated tab browses resolved scores, the review queue, and trait clusters (`prs_ui.pages.curation`): what a higher score means, review status, valence, and the provenance quote. Inside a checkout with `curation/` it compiles the YAML (curators see unpublished edits; Reload picks them up); everywhere else (pip/uvx installs, just-dna-lite) it shows the published tables `PRSCatalog` pulled from HF. Selected PGS IDs can be sent to By PRS.

#### Consuming curated directions (policy; the code follows it)

The curation is consumed, not only published. `just_prs.score_direction` is the single home of these rules; `PRSCatalog`, `enrich`, `trait_summary`, `viz`, prs-ui and just-dna-lite read them from there and never re-derive a direction.

1. **Source.** `PRSCatalog` lazily pulls `hf.CURATION_FILES` from `just-dna-seq/pgs-catalog` `data/metadata/` into `<cache>/metadata/curation/`, gated like chip coverage (`hf.needs_pull()`: readable, not merely existing), and re-pulls a copy older than `PRS_CURATION_MAX_AGE_HOURS` (default `24`; `0` re-pulls once per catalog instance). A warmed score, search, direction or grid read that notices expired curation starts one background refresh and continues with the current tables. A failed refresh keeps the last good copy; no copy at all means every score is uncurated, never an error. `PRS_CURATION_DIR` points the catalog at a local build directory instead (e.g. `data/output/curation` after `prs curation build`) to preview curation before a push; `prs curation pull` forces a refresh. The catalog never compiles `curation/` YAML.
2. **Per-score columns.** `scores()`, `score_info_row()`, `EnrichedPRSResult` and UI result rows carry `curation_status` (`resolved` = a published row; `in_review` = review queue with a proposed direction; `no_direction` = review queue without one; null = not curated), `higher_percentile_means`, `direction`, `target`, `cluster`, `concept_label`, `axis`, `valence`, `phenotype`, `phenotype_label`, `phenotype_sign`, `polarity`, `annotation_status`, `curation_review_reason` and `correction_kinds`. If a cache ever holds the same ID in both tables, the resolved row wins.
3. **Axis.** `polarity` = `phenotype_sign` × (+1 increases, −1 decreases): +1 means a higher score moves up the concept axis. The axis percentile is `p` for polarity +1 and `100 − p` for −1. A `deposit_inverted` file records direction and polarity *as distributed*, so the same multiply is right for the file the user actually scored.
4. **Colour on rows.** Only `resolved` rows get valence colour. The unfavourable percentile is the axis percentile for an `undesirable` concept and `100 −` it for a `desirable` one; ≥ 90 is red, ≥ 75 orange, < 25 green, otherwise neutral (the thresholds the legacy percentile tone used, now pointing the right way). `neutral` and `context_dependent` concepts are never green or red. `in_review` rows show the proposed direction with an "in review" badge and no valence colour. Uncurated rows keep the legacy tone (high percentile = more of the reported trait) and say that the direction is not curated. Every row with a curated direction shows "higher score means …".
5. **Trait summary.** The default grouping is the curated concept (`trait_group_by="concept"`, titled with `concept_label`); a score without a concept falls back to its ontology label, and `ontology` / `reported` grouping stay available. In a group with resolved rows the axis is the concept shared by most of them, and every headline number (median, mean, spread, outliers, signal, most-reliable model) uses axis percentiles of resolved rows of that concept only. Listed with their reason but not counted: `in_review` rows (so every unconfirmed `deposit_inverted` file), `no_direction` rows, uncurated rows, and resolved rows of another concept. A resolved row with a `deposit_inverted` correction (a human verified it) is counted and always flagged. Absolute risk aggregates counted rows of the group's most common phenotype only, because risks of opposite phenotypes (mortality vs longevity) do not compare. A group without any resolved row keeps the face-value aggregation and is flagged "direction not curated". The median is coloured by the concept valence under rule 4. Charts plot axis percentiles and say so; raw per-model percentiles stay on the result rows. Callers whose rows carry no curation columns (the sample-score integration) get the legacy aggregation unchanged.
6. **Search.** By Trait search and `PRSCatalog.search()` also match `concept_search_terms` through `just_prs.trait_search` (token-AND over every name of a score), and By Trait rows show an "also known as" column, so merging scores into concepts never hides one.

### PLINK2 binary format operations

The `just_prs.reference` module provides pure Python operations on PLINK2 binary format files (.pgen/.pvar.zst/.psam) using `pgenlib` + polars + numpy:

| PLINK2 command | just-prs equivalent | Description |
|---|---|---|
| `plink2 --make-just-pvar` | `parse_pvar(path)` | Parse .pvar.zst with parquet caching |
| `plink2 --make-just-psam` | `parse_psam(path)` | Parse .psam sample file |
| `plink2 --extract` (genotype read) | `read_pgen_genotypes(...)` | Read genotypes for selected variants |
| `plink2 --score` | `compute_reference_prs_polars(...)` | Full PRS scoring pipeline |

**Via CLI (`prs pgen` — works with any .pgen dataset):**

```bash
# Read variant table from .pvar.zst
prs pgen read-pvar /path/to/panel.pvar.zst

# Read sample table from .psam
prs pgen read-psam /path/to/panel.psam

# Extract genotypes for a genomic region
prs pgen genotypes panel.pgen panel.pvar.zst panel.psam --chrom 11 --start 69M --end 70M

# Score a PGS ID against any .pgen dataset
prs pgen score PGS000001 /path/to/pgen_dir/
```

**Via CLI (`prs reference` — reference panel operations):**

```bash
# Download a reference panel (~7 GB for 1000g, ~15 GB for hgdp_1kg)
prs reference download
prs reference download --panel hgdp_1kg

# Batch score all PGS IDs (primary workflow for building distributions)
prs reference score-batch
prs reference score-batch --pgs-ids PGS000001,PGS000002,PGS000003
prs reference score-batch --limit 50 --panel hgdp_1kg

# Score a single PGS ID (for testing)
prs reference score PGS000001

# Compare both engines side-by-side (cross-validation)
prs reference compare PGS000001

# Test multiple PGS IDs with automated validation
prs reference test-score
prs reference test-score --pgs-ids PGS000001,PGS000003,PGS000007

# Show which reference PGS IDs are filtered as untrustworthy (what reference_distributions() drops on read)
prs reference audit --panel 1000g                 # ERROR-severity (filtered) breakdown + affected IDs
prs reference audit --panel 1000g --severity all  # also show WARN (kept-but-flagged) issues
```

`prs reference audit` is a lightweight, read-only inspector of `{panel}_distribution_quality_issues.parquet` (recomputed from `{panel}_distributions.parquet` + `{panel}_quality.parquet` if the sidecar is absent). It mirrors exactly what `PRSCatalog.reference_distributions()` excludes — every PGS ID with an `ERROR`-severity audit issue (e.g. `quality_low_match_rate`, zero-variance, non-finite, quantile-ordering) is dropped so the UI never surfaces percentiles from a degenerate/low-coverage reference distribution. Distinct from the heavy `uv run pipeline audit` job, which recomputes and *uploads* the sidecars.

**Set `NUMPY_MADVISE_HUGEPAGE=0` for long reference scoring runs.** On a host whose memory is fragmented, numpy's transparent huge pages make each genotype chunk wait for memory compaction: a score took 54 s with them and 2.8 s without (october, 2026-12-16, rescoring 1,145 scores for #13). The setting changes no number.

**Via Python API (batch scoring — primary workflow):**

```python
from pathlib import Path
from just_prs import compute_reference_prs_batch, reference_panel_dir
from just_prs.scoring import resolve_cache_dir

cache_dir = resolve_cache_dir()
ref_dir = reference_panel_dir(cache_dir, panel="1000g")

result = compute_reference_prs_batch(
    pgs_ids=["PGS000001", "PGS000002", "PGS000003"],
    ref_dir=ref_dir,
    cache_dir=cache_dir,
    genome_build="GRCh38",
    panel="1000g",
    skip_existing=True,
)
# result.distributions_df: pgs_id, superpopulation, mean, std, n, ...
# result.outcomes: list[ScoringOutcome] with status, error, timing per ID
# result.quality_df: polars DataFrame version of outcomes
# result.distribution_issues_df: distribution-level anomalies for manual exclusion triage
```

**Via Python API (single PGS scoring + building blocks):**

```python
from pathlib import Path
from just_prs import (
    compute_reference_prs_polars, reference_panel_dir,
    aggregate_distributions, parse_pvar, parse_psam, read_pgen_genotypes,
)

ref_dir = reference_panel_dir()
scoring_file = Path("~/.cache/just-prs/scores/PGS000001_hmPOS_GRCh38.txt.gz").expanduser()

scores_df = compute_reference_prs_polars(
    pgs_id="PGS000001",
    scoring_file=scoring_file,
    ref_dir=ref_dir,
    out_dir=Path("/tmp/pgs000001"),
    genome_build="GRCh38",
)
dist_df = aggregate_distributions(scores_df)

# Or use building blocks individually:
pvar_df = parse_pvar(ref_dir / "some_panel.pvar.zst")
psam_df = parse_psam(ref_dir / "some_panel.psam")
geno = read_pgen_genotypes(
    pgen_path=ref_dir / "some_panel.pgen",
    pvar_zst_path=ref_dir / "some_panel.pvar.zst",
    variant_indices=pvar_df.head(100)["variant_idx"].cast(pl.UInt32).to_numpy(),
    n_samples=psam_df.height,
)
```

**Via Python API (PLINK2 engine — for cross-validation, requires binary):**

```python
from pathlib import Path
from just_prs.reference import compute_reference_prs_plink2, reference_panel_dir

ref_dir = reference_panel_dir()
plink2_bin = Path("~/.cache/just-prs/plink2/plink2").expanduser()
scoring_file = Path("~/.cache/just-prs/scores/PGS000001_hmPOS_GRCh38.txt.gz").expanduser()

scores_df = compute_reference_prs_plink2(
    pgs_id="PGS000001",
    scoring_file=scoring_file,
    ref_dir=ref_dir,
    out_dir=Path("/tmp/pgs000001"),
    plink2_bin=plink2_bin,
    genome_build="GRCh38",
)
```

### Embedding the PRS UI in another Reflex app (e.g. just-dna-lite)

The PRS computation UI is packaged as reusable Reflex components. The genotype source is **loosely coupled**: a host app feeds normalized genotypes into one or more consumer states via the additive `load_genotypes(path)` hook, then renders either the whole `prs_workbench` (single tab, By PRS / By Trait sub-tabs) or the older single-state `prs_section`. The host supplies its **own** source — it does not have to use `vcf_source_section` / `GenomicGridState` (e.g. just-dna-lite can drive the same consumers from a public-genome selector).

```python
import polars as pl
import reflex as rx
from reflex_mui_datagrid import LazyFrameGridMixin
from prs_ui import PRSComputeStateMixin, prs_workbench


class MyAppState(rx.State):
    genome_build: str = "GRCh38"
    cache_dir: str = "/path/to/cache"
    status_message: str = ""
    compute_mode: str = "prs"

    def set_compute_mode(self, value: str | list[str]) -> None:
        self.compute_mode = value if isinstance(value, str) else (value[0] if value else "prs")


class ByPRSState(PRSComputeStateMixin, LazyFrameGridMixin, MyAppState):
    """By PRS consumer."""
    prs_view_mode: str = "individual"


class ByTraitState(PRSComputeStateMixin, LazyFrameGridMixin, MyAppState):
    """By Trait consumer (auto-builds the trait summary)."""
    prs_view_mode: str = "grouped"

    def compute_selected_prs(self):  # type: ignore[override]
        yield from PRSComputeStateMixin.compute_selected_prs(self)
        self.build_trait_summary()


def my_genome_source() -> rx.Component:
    """Host app's own source: it just needs to call consumer.load_genotypes(path)."""
    ...  # e.g. a public-genome dropdown whose handler does:
    #   for C in (ByPRSState, ByTraitState):
    #       consumer = await self.get_state(C)
    #       consumer.load_genotypes(parquet_path)
    #       for event in consumer.set_genome_build(build): yield event


def prs_page() -> rx.Component:
    return prs_workbench(
        source_section=my_genome_source(),
        prs_state=ByPRSState,
        trait_state=ByTraitState,
        mode_state=MyAppState,
        trait_selector=lambda: ...,  # your trait-selection grid (or reuse prs_ui.pages.traits.trait_selector)
        results_table_kwargs={"bell_curve_height": 360, "bell_curve_max_width": 1200},
        trait_summary_kwargs={"bell_curve_height": 460},
    )
```

Key integration points:

- **Warm the same instance the handlers use.** After configuring `prs_ui.mixin._catalog`, run `await asyncio.get_running_loop().run_in_executor(None, warm_prs_ui_caches)` in a backend lifespan task. Import `warm_prs_ui_caches` from `prs_ui.mixin`. It reads the current module catalog at call time or accepts an explicit catalog. Defaults cover GRCh38 with and without harmonized scores. Pass `genome_builds=("GRCh38", "GRCh37")` to cover both builds. Repeat after a refresh. `catalog.warm_ui_caches()` prepares the core frames alone. Dashboard summaries and charts use local data only, including on cold starts. The UI passes `allow_network=False` through the risk refresh helpers to `absolute_risk_bundle`. Both `absolute_risk_bundle` and `absolute_risk` default to `allow_network=True` for library and CLI calls. The single-estimate API retains its exact-ID lookup.
- **Resolve missing aliases after the page is ready.** Once local indexes and selectors are ready, `warm_prs_ui_caches` starts one daemon thread per catalog for unresolved ICD aliases. It schedules requests for up to 15 seconds with an HTTP timeout of at most two seconds per request. It saves both hits and misses in `metadata/raw/ontology_xrefs` and clears the corresponding local ICD lookup results at the end. The next page read can use the new answers. Missing data stays unavailable while offline. Pass `resolve_aliases=False` to skip this background pass. Never join it from a page handler.
- **Reuse the selector logic in a worker.** `prs_ui.mixin.compute_scores_grid_frame(catalog, genome_build, include_harmonized, query="")` and `trait_group_frame(catalog, genome_build, include_harmonized, group_by, query="")` return Polars DataFrames without touching Reflex state. A trait match includes every model in the group. Warm before invoking synchronous event-loop handlers so they only read caches.
- **`load_genotypes(path)` is the loose-coupling contract.** Any source pushes a normalized genotypes parquet into a consumer with `consumer.load_genotypes(path)` (it sets `prs_genotypes_path`, rescans the LazyFrame, and resets stale results). Mutate consumers directly via `await self.get_state(...)` from the source handler — do NOT yield cross-state `EventSpec`s after a long blocking normalize (causes the "EventFuture already done" error and stalls the event queue).
- **LazyFrame is still the in-state input** -- `load_genotypes` resolves the path to a `pl.scan_parquet()` LazyFrame internally; you can also call `set_prs_genotypes_lf(lf)` directly. Memory-efficient and avoids re-reading on each computation.
- The host app's state must provide `genome_build`, `cache_dir`, and `status_message` vars (inherited from a shared parent or defined directly). For `prs_workbench`, the `mode_state` must provide `compute_mode` + `set_compute_mode`.
- Call `initialize_prs()` (By PRS) / `initialize_traits()` (By Trait) on page load to auto-load scores/traits into the grids.
- **`prs_workbench` is the whole reusable layout** (shared source + By PRS / By Trait sub-tabs via `rx.tabs`, per-mode controls, compute button, per-mode results). Individual sub-components (`prs_scores_selector`, `prs_results_table`, `trait_summary_table`, `prs_compute_button`, `prs_shared_build_bar`, etc.) can still be used independently for custom layouts, and the single-state `prs_section(state)` remains available. Host apps with their own genotype source can pass `normalizing=<state_var>` to `prs_workbench`, `prs_scores_selector`, `prs_compute_button`, and `trait_selector` so selection/compute controls stay disabled while that source prepares genotypes; the default remains `GenomicGridState.vcf_normalizing` for the standalone app.
- **Trait summary** is available via `trait_summary_table(state)` — groups PRS results by EFO trait and shows consensus bell curves, outlier detection, quality breakdown, and per-trait aggregated statistics. Call `state.build_trait_summary()` after `compute_selected_prs()` completes to populate it, or override `compute_selected_prs()` in a concrete state to auto-build (as `ByTraitState`/`TraitBrowserState` does).
- **Bell curve dimensions are first-class config**: `prs_workbench` and `prs_section` forward `results_table_kwargs` and `trait_summary_kwargs` to the underlying tables. Use `bell_curve_height` / `bell_curve_max_width` / `detail_height` for size, and `bell_curve_config={"labelTiers": 12, "bands": [...], ...}` to layer on any `bell_curve` renderer key. Defaults preserve the standard layout.

#### Rendering checkpoint and batch results in a worker

Import `build_results_grid` and `build_trait_summary_rows` from `prs_ui` or
`prs_ui.mixin`. Both take plain snapshots and can run on a worker thread.
The synchronous mixin methods call the same builders inline. For large batches,
release the Reflex state lock during rendering and publish both results in one
`async with self` block. A background event can use this pattern with the host's
configured `catalog` and a revision that changes when the input or view changes.

```python
import asyncio
from copy import deepcopy
from functools import partial

from prs_ui import build_results_grid, build_trait_summary_rows

# Inside a background event, snapshot the rows for the active restoration mode.
async with self:
    revision = self.results_revision  # host-owned
    rows, samples = deepcopy((self.prs_results, self.prs_samples))
    colors = self._sample_color_map()
    ancestry, source = self._trait_dashboard_axes()
    make_grid = partial(
        build_results_grid, rows, samples=samples, sample_colors=colors,
        selected_ancestry=self.selected_ancestry,
        selected_reference_populations=list(self.selected_reference_populations),
        genome_build=self.genome_build,
        show_all_risk_estimates=self.show_all_risk_estimates,
    )
    make_summary = partial(
        build_trait_summary_rows, rows, self.trait_group_by, self.trait_model_scope,
        ancestry, source, samples=samples, sample_colors=colors, catalog=catalog,
        genotypes_path=self.prs_genotypes_path, view_mode=self.prs_view_mode,
        selected_result_id=self.selected_result_id,
    )

loop = asyncio.get_running_loop()
grid = await loop.run_in_executor(None, make_grid)
summary = await loop.run_in_executor(None, make_summary)
async with self:
    if revision == self.results_revision:
        self.prs_results_rows, self.prs_results_columns, self.prs_results_column_groups = grid
        self._apply_trait_summary(*summary)
```

The summary tuple contains rows, columns and a mapping from the selected trait
ID to its chart spec, HTML, height and selection info. Individual mode and empty
summaries return an empty mapping. `_apply_trait_summary` updates visibility,
status and the open chart and caches that report for this summary. Other trait
reports render on demand. Workers never access Reflex state or publish reports.

#### Rendering in a spawn process pool

Pickle and deepcopy carry the catalog's cache directory. Each copy starts with
fresh locks and empty in-memory caches. Put the initializer in an importable
module and create the pool once in the backend lifespan, after Reflex forks.

```python
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from just_prs.prs_catalog import PRSCatalog
from prs_ui import mixin


def init_prs_worker(catalog: PRSCatalog) -> None:
    mixin._catalog = catalog
    mixin.warm_prs_ui_caches()


def create_prs_pool(catalog: PRSCatalog) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        max_workers=1, mp_context=get_context("spawn"),
        initializer=init_prs_worker, initargs=(catalog,),
    )
```

Use `pool` in place of `None` in both executor calls above. Omit `catalog=catalog`
from `make_summary` so tasks reuse the initialized worker catalog. Passing a
catalog with each task creates a fresh copy each time. Keep the snapshot and
publication steps in the parent. Shut down the pool at backend shutdown.

### Reflex-specific patterns (CRITICAL)

- **Nothing imported by the app may run a Polars operation at import (CRITICAL).** Reflex forks its server from the process that imported the app, and a fork keeps none of the threads of Polars' pool, which starts with the first Polars operation. A pool started at import therefore leaves every Polars call in the server waiting forever, while the server still answers pings: the page stays at "Loading traits...". `import just_vcf` 0.1.0 does this, so `just_vcf` and `just_prs.ancestry_adapter` are imported inside the functions that use them, never at module level (`just_prs.vcf`). Test: `prs-ui/tests/test_import_fork_safety.py`. Unit tests cannot see it: before a release that touches the UI, open the page in a browser and wait for the grid.
- **State var mixin classes MUST use `rx.State` with `mixin=True`**: Declare mixins as `class MyMixin(rx.State, mixin=True)` so vars are injected independently into each concrete subclass. Each subclass must also inherit from `rx.State` (or another non-mixin state class). `LazyFrameGridMixin` already uses `mixin=True`, so `AppState` and `ComputeGridState` each get their own `lf_grid_rows`, `lf_grid_loaded`, etc.

  ```python
  # CORRECT — mixin=True, each child gets independent vars
  class MyMixin(rx.State, mixin=True):
      my_count: int = 0
  class GridA(MyMixin, rx.State): ...
  class GridB(MyMixin, rx.State): ...
  # GridA.my_count and GridB.my_count are INDEPENDENT rx.Var objects

  # WRONG — without mixin=True, all children share the SAME vars
  class MyMixin(rx.State):
      my_count: int = 0
  class GridA(MyMixin): ...
  class GridB(MyMixin): ...

  # ALSO WRONG — plain Python mixin without rx.State, vars stay as raw types
  class MyMixin:
      my_count: int = 0
  class AppState(MyMixin, rx.State): ...
  ```
- **No keyword-only arguments in mixin event handler methods**: Reflex's `_copy_fn` copies `__defaults__` but not `__kwdefaults__`. Always use regular positional arguments with defaults in mixin event handlers.
- **`pagination=False` for scrollable grids**: `WrappedDataGrid` defaults to `pagination=True`. You MUST pass `pagination=False` and `hide_footer=True` to get a continuously scrollable grid. NOTE: `lazyframe_grid()` already does this internally — only pass these when using `data_grid()` directly.
- **Detail panel height MUST be `"auto"` (CRITICAL — bell curve visibility).** When `detail_height` is omitted or `None`, the datagrid JS computes a tiny fallback (`max(120, columns×32+24)` ≈ 184px for 5 columns) that clips bell curves configured at 360–460px. Always pass `detail_height="auto"` so the panel grows to fit its content. Never use a fixed numeric `detail_height` unless you specifically need internal scroll within the panel.
- **Grids with auto-height detail panels MUST use the viewport-bounded flex column layout (CRITICAL — prevents page-scroll regression).** When `detail_height="auto"`, the expanded detail panel grows inside the grid's virtual scroller. Without a constrained flex host, the grid can push the page scroll instead of scrolling internally. The required pattern:

  ```python
  # CORRECT — grid scrolls internally, detail panels expand freely
  rx.box(
      sibling_above,                          # flex_shrink="0"
      rx.box(
          data_grid_scroll_container(
              data_grid(..., height="100%"),   # fills the flex slot
          ),
          flex="1 1 0%",
          min_height="0",
          overflow="hidden",                   # prevents leakage
          width="100%",
      ),
      sibling_below,                          # flex_shrink="0"
      display="flex",
      flex_direction="column",
      height="calc(100vh - <chrome>px)",      # viewport-bounded
      min_height="0",
      width="100%",
  )

  # WRONG — grid has its own calc height but sits in an unconstrained vstack
  rx.vstack(
      data_grid_scroll_container(
          data_grid(..., height="calc(100vh - 380px)"),
      ),
  )
  ```

  Key rules: (1) the flex root has a viewport-bounded height; (2) the grid wrapper gets `flex="1 1 0%"`, `min_height="0"`, `overflow="hidden"`; (3) non-grid siblings get `flex_shrink="0"`; (4) the grid itself uses `height="100%"` (not a calc); (5) `data_grid_scroll_container` passes `height="100%"` through to maintain the chain. Do NOT put `calc(100vh - N)` on the grid directly when using auto detail panels — put it on the flex root.

### polars-bio caveats

- **Do not use polars-bio for PGEN reads.** `scan_pgen` / `read_pgen` / `read_pgen_matrix` / `describe_pgen` refuse the published PGS Catalog 1000G `.pvar.zst` (~567 MB) because of a hardcoded 512 MB `max_companion_bytes` cap ([polars-bio#453](https://github.com/biodatageeks/polars-bio/issues/453)); that knob is not exposed in Python. All PGEN genotype reads go through `pgenlib` (`read_pgen_genotypes`). Revisit only after the upstream cap is raised.

---

## Data Directory Conventions

**Data must be strictly separated from code.** Generated data, downloaded files, uploaded files, and computation outputs must NEVER be written to the project root or source tree. This project works with genomic data (VCF files, scoring files) that can be hundreds of megabytes — committing them to git will break pushes to GitHub (100 MB limit) and bloat the repository permanently.

### Input data (`data/input/`)

User-provided input files (VCF uploads, custom scoring files, etc.) go to `data/input/`. This directory is gitignored. The Reflex UI must write uploaded files under `PRS_UI_DATA_DIR/input/` (default: `./data/input/` from the directory where `uv run ui` / `uvx` was invoked), never to `prs-ui/uploaded_files/`, site-packages, or any source package directory.

| Subdirectory | Contents |
|---|---|
| `data/input/vcf/` | User-uploaded VCF files |
| `data/input/scoring/` | User-provided custom scoring files |

### Output data (`data/output/`)

All CLI commands that produce data default to writing under `data/output/`:

| Subdirectory | Contents |
|---|---|
| `data/output/pgs_metadata/` | Bulk metadata parquets (raw and cleaned) from FTP / HF |
| `data/output/pgs_scores/` | Bulk-downloaded per-score parquet files |
| `data/output/scores/` | Individual scoring file downloads |
| `data/output/results/` | PRS computation results |

### Legacy output directory (`output/`)

For backward compatibility, `output/` is also gitignored. New code should prefer `data/output/`.

### Cache directory (cross-platform via `platformdirs`)

Long-lived cached data used by `PRSCatalog` and tests goes to the OS-appropriate user cache directory, resolved by `resolve_cache_dir()` (re-exported from `just_prs`). The base path is determined by `platformdirs.user_cache_dir("just-prs")`:

| OS | Default base path |
|---|---|
| Linux | `~/.cache/just-prs/` |
| macOS | `~/Library/Caches/just-prs/` |
| Windows | `%LOCALAPPDATA%\just-prs\Cache\` |

Override with the `PRS_CACHE_DIR` environment variable (or set it in `.env`).

| Subdirectory | Contents |
|---|---|
| `<cache>/metadata/` | Cleaned parquets (auto-populated by `PRSCatalog`) |
| `<cache>/metadata/raw/` | Raw FTP parquets cached by `PRSCatalog` |
| `<cache>/.scores.locks/` | File locks shared by processes converting the same PGS ID and build. |
| `<cache>/scores/` | Cached scoring files for PRS computation. **Parquet only** (spec-driven, zstd-9, embedded PGS header metadata): every `.txt.gz` is a transient download artifact, discarded as soon as its parquet is verified readable. Keeping both formats costs **124 GB measured** for a two-build catalog and buys ~7% of compression — the historical "~5.5 GB savings" estimate was wrong by ~20× and is why the deletion was left opt-in until a disk-full crash. Enforced by `ensure_scoring_file()` (runtime), `ftp._convert_and_discard_gz()` (bulk download, inline so peak disk stays bounded), and the `scoring_files_parquet` asset (legacy drain). `prs cache report` flags any surviving gz as an ERROR. |
| `<cache>/normalized/` | Normalized VCF parquets (auto-populated by the web UI) |
| `<cache>/reference_scores/{panel}/{pgs_id}/` | Per-ID reference panel scores (cached by `compute_reference_prs_batch`): `scores.parquet` plus `matched_rows.parquet`, the matched-row manifest ([#17](https://github.com/dna-seq/just-prs/issues/17), `MATCHED_ROWS_VERSION`): one row per panel record the score read, the file's row (`scoring_row`, alleles as the file gives them, `strand_flipped`), the panel record (`panel_id`, null where it is `{panel_chrom}:{hm_pos}:{panel_ref}:{panel_alt}`, see `matched_rows_panel_id()`; REF/ALT), `effect_is_alt`, the weight applied and `role` (`scored` rows number `variants_matched`; `other_alt_subtracted` rows are a REF-effect row's other ALTs, weight negated). The manifest plus the panel's genotypes reproduces the score. `scores.parquet` carries `scoring_file_sha256` (the parsed parquet), `scoring_source_sha256` / `scoring_source_url` (the `.txt.gz` as downloaded, null when unrecorded), `just_prs_version`, `just_prs_commit` (null for a PyPI wheel, `-dirty` for a modified checkout), `matched_rows_version` and `matched_rows_sha256`; all reach `{panel}_quality.parquet` through `ScoringOutcome`. A cached score whose manifest is missing, unreadable or older is rescored. |
| `<cache>/scores.mirror/` | Scoring parquets from the Hugging Face mirror, used while EBI cannot be reached (`scoring.mirror_scoring_file`) and by the curation lookups; the mirror may be older than EBI, so they never go into `scores/` |
| `<cache>/scores.fingerprints/` | One small JSON per scoring parquet: the hash of its contents, with the file size and time it was taken at (`fingerprints.scoring_file_fingerprint`), so a published result is checked without reading the file again |
| `<cache>/scores.sources/` | Source records (#17), one JSON per scoring parquet: the SHA-256, size and EBI address of the `.txt.gz` it was parsed from, taken just before the gz is discarded (`scoring.record_scoring_source`, called by `ensure_scoring_file`, the bulk downloader and the pipeline's legacy drain), plus the parquet's own SHA-256. `scoring_source_record()` drops a record whose parquet bytes changed since (a mirror pull, a re-parse): the source is then unknown, never guessed. Kept outside `scores/`, which stays parquet only, and outside the parquet's bytes, which the sample-score fingerprint hashes. |
| `<cache>/reference_fasta/` | Ensembl primary-assembly `.fa` + `.fai` (precompute-only input for the reference-allele FASTA tier; `download_reference_fasta`) |
| `<cache>/liftover/` | UCSC chain files (`hg19ToHg38`/`hg38ToHg19.over.chain.gz`) auto-downloaded by `just_prs.liftover` |
| `<cache>/reference/` | Runtime reference-allele universe pulled from HF (build-aware `reference_allele_universe[_<build>].parquet` — GRCh38 unsuffixed; via `PRSCatalog._reference_universe_path(build)`) and the strand-flip table (`strand_flips[_<build>].parquet`, GRCh38 unsuffixed; via `PRSCatalog.strand_flips_path(build)`, #16) and the per-row panel table (`panel_rows[_<build>].parquet`, #24) |
| `<cache>/percentiles/` | Distribution and quality parquets (`{panel}_distributions.parquet`, `{panel}_quality.parquet`, `{panel}_distribution_quality_issues.parquet`) plus the precompute outputs (build-aware `reference_allele_universe[_<build>].parquet` and `strand_flips[_<build>].parquet`) |
| `<cache>/results/` | PRS result cache (`prs_results_cache.json`) — keyed by `(pgs_id, build, ancestry, normalization_version, vcf_size, vcf_mtime)` for instant repeated plotting |
| `<cache>/genomes/` | Built-in alias VCFs (auto-downloaded from Zenodo on first use of `--vcf anton` or `--vcf livia`) |
| `<cache>/test-data/` | Test VCF files and fixtures |
| `<cache>/plink2/` | Auto-downloaded PLINK2 binary |

### Rules

- **NEVER commit large data files.** VCF (`.vcf`, `.vcf.gz`), parquet (`.parquet`), gzipped data (`.gz`, `.bgz`), FASTA (`.fa`, `.fasta`), and BAM/CRAM files must NEVER be added to git. GitHub rejects files > 100 MB and large files in history are extremely difficult to remove.
- **CLI defaults** must always point to `data/output/<subdir>` (or `./output/<subdir>` for legacy), never `./` or `./pgs_metadata/` etc.
- **Library code** (`PRSCatalog`, `scoring.py`) must use `resolve_cache_dir()` from `just_prs.scoring` (or accept explicit paths). Never hardcode OS-specific cache paths.
- **Tests** must use `resolve_cache_dir() / "test-data"`, never write to the project tree.
- **UI uploaded files** must go to `PRS_UI_DATA_DIR/input/` (default invocation-directory `data/input/`), never inside `prs-ui/`, site-packages, or any source directory.
- **Never add data directories** (parquet, CSV, VCF, gz) to git. The `.gitignore` blocks `data/`, `output/`, `pgs_metadata/`, `pgs_scores/`, `scores/`, and `**/uploaded_files/`.

---

## uv Project Management

- **Dependency Management**: Use `uv sync` and `uv add`. NEVER use `uv pip install`.
- **Python execution**: In this uv workspace, always run Python through uv: use `uv run python ...` for one-off scripts, `uv run python -m pytest ...` for tests, and `uv run <script>` for registered CLIs. Never call bare `python` or `python3` from the shell, because it may bypass the workspace environment or fail on systems without a `python` shim.
- **Project Configuration**: Use `project.toml` as the single source of truth for dependencies and project metadata.
- **Versioning**: Do not hardcode versions in `__init__.py`; rely on `project.toml`.

---

## PyPI Publishing

Both `just-prs` and `prs-ui` are published to PyPI. The publish token is stored in `.env` as `UV_PUBLISH_TOKEN` (and `PYPI_TOKEN` alias).

**`uv publish` does NOT load `.env` automatically** — unlike the project CLIs which use `python-dotenv`. You must extract the token explicitly:

```bash
# Build both packages
uv build --package just-prs
uv build --package prs-ui

# Publish (extract token from .env since uv publish doesn't load dotenv)
export UV_PUBLISH_TOKEN=$(grep '^UV_PUBLISH_TOKEN=' .env | sed 's/^UV_PUBLISH_TOKEN=//' | tr -d '"')
uv publish dist/just_prs-<version>-py3-none-any.whl dist/just_prs-<version>.tar.gz
uv publish dist/prs_ui-<version>-py3-none-any.whl dist/prs_ui-<version>.tar.gz
```

**Release checklist:**
1. Bump versions in `just-prs/pyproject.toml` and/or `prs-ui/pyproject.toml`
2. Run `uv lock` to update the lockfile
3. Run the full test suite: `nice -n 18 uv run python -m pytest just-prs/tests/ prs-pipeline/tests/ prs-ui/tests/ -q -rfE` (serial, about an hour; pytest-xdist is not a dependency, so `-n` is not available and a run with it does nothing useful)
4. Commit, push, build, publish
5. Create a GitHub release: `gh release create v<version> --title "..." --notes "..."`

---

## Coding Standards

- **Type Hints**: Mandatory for all Python code to ensure type safety and better IDE support.
- **Pathlib**: Always use `pathlib.Path` for all file path operations. Avoid string-based path manipulation.
- **Imports**: Always use absolute imports. Avoid relative imports (e.g., `from . import utils`).
- **Error Handling**: Avoid nested `try-catch` blocks. Only catch exceptions that are truly unavoidable or where you have a specific recovery strategy.
- **CLI Tools**: Use the `Typer` library for all command-line interface tools.
- **Data Classes**: Use `Pydantic 2` for all data validation and settings management.
- **Logging**: Use `Eliot` for structured, action-based logging and tracking.
- **No Placeholders**: Never use temporary or custom local paths (e.g., `/my/custom/path/`) in committed code.
- **Refactoring**: Prioritize clean, modern code. Refactor aggressively and do not maintain legacy API functions unless explicitly required.
- **Terminal Warnings**: Pay close attention to terminal output. Deprecation warnings are critical hints that APIs need updating.

---

## Data Engineering (Polars)

- **Prefer Polars over Pandas**: Use `Polars` for data manipulation.
- **Efficiency**: Use `LazyFrame` (`scan_parquet`) and streaming (`sink_parquet`) for memory-efficient processing of large datasets.
- **Memory Optimization**: Pre-filter dataframes before performing joins to avoid unnecessary materialization.
- **Large joins go through DuckDB, not polars (CRITICAL).** A `LazyFrame` is not a memory-safe join: polars hashes the build side on the heap regardless, so a join against a multi-million-row table (the ~34M-row reference-allele universe, the 75M-row panel `.pvar`) must be expressed as SQL over `read_parquet` on an explicit `duckdb.connect()` with a configured `memory_limit`, which streams and spills to disk. Keep such a table as a path plus a `LazyFrame`; never `.collect()` it to hand polars a join operand. Polars stays the right tool for the small side, projections, and streaming `sink_parquet` writes.

---

## Test Generation Guidelines

- **Real Data + Ground Truth**: Use actual source data (auto-download if necessary) and compute expected values at runtime rather than hardcoding them.
- **Deterministic Coverage**: Use fixed seeds for sampling and explicit filters to ensure tests are reproducible.
- **Meaningful Assertions**: 
    - Prefer relationship and aggregate checks (e.g., set equality, sums, means) over simple existence checks.
    - **Good**: `assert set(source_ids) == set(output_ids)`
    - **Bad**: `assert len(df) > 0`
- **No Mocking**: Do not mock data transformations. Run real pipelines to ensure integration integrity.
- **Verification**: Before claiming a test catches a bug, demonstrate the failure by running the buggy code against the test.

### Anti-Patterns to Avoid
- Testing only the "happy path" with trivial data.
- Hardcoding expected values that drift from the source data.
- Ignoring edge cases (nulls, empty strings, boundary values, malformed data).
- Redundant tests (e.g., checking `len()` if you are already checking set equality).


### Dagster 1.12.x+ API Notes & Gotchas

Many older Dagster tutorials use deprecated APIs. Keep these rules in mind for modern Dagster versions:

**Context Access:** `get_dagster_context()` does NOT exist. You must pass `context: AssetExecutionContext` explicitly to your functions.

**Metadata Logging:** `context.log.info()` does NOT accept a `metadata` keyword argument. Use `context.add_output_metadata()` separately.

**Run Logs:** `EventRecordsFilter` does NOT have a `run_ids` parameter. Instead, use `instance.all_logs(run_id, of_type=...)`.

**Asset Materializations:** Use `EventLogEntry.asset_materialization` (which returns `Optional[AssetMaterialization]`), not `DagsterEvent.asset_materialization`.

**Job Hooks:** The `hooks` parameter in `define_asset_job` must be a set, not a list (e.g., `hooks={my_hook}`).

**Asset Resolution:** Use `defs.resolve_all_asset_specs()` instead of the deprecated `defs.get_all_asset_specs()`.

**Asset Job Config:** Asset job config uses the `"ops"` key, not `"assets"`. Using `"assets"` causes a `DagsterInvalidConfigError`.

**CLI deprecation:** `dagster dev` is superseded by `dg dev`. The old command still works but emits a `SupersessionWarning`.

**Deprecation policy (CRITICAL):** treat all deprecation warnings as blockers for new changes in touched code. Investigate current upstream docs/APIs, update the implementation to non-deprecated APIs, and update `AGENTS.md` rules/examples so future changes do not reintroduce deprecated patterns.

**Definitions jobs deprecation warning fix:** do not pass unresolved asset jobs directly in `Definitions(jobs=[...])` when warning suggests resolution; resolve jobs by creating a temporary `Definitions` inside a function (local variable) to get the asset graph, then build the final `Definitions` with the resolved jobs. **CRITICAL: Dagster 1.12+ rejects multiple `Definitions` objects at module scope** — never assign a temporary `Definitions` to a module-level variable (even prefixed with `_`).

**Automation (CRITICAL — DO NOT USE `AutomationCondition`):** `AutomationCondition.on_missing()` and `.eager()` are **broken** for triggering initial materializations in Dagster 1.12. `on_missing()` on root assets silently produces 0 runs on every tick due to `InitialEvaluationCondition` canceling `SinceCondition`. `eager()` on root assets never fires (no upstream updates). `AutomationConditionSensorDefinition` starts `STOPPED` by default, and even when forced to `RUNNING`, the underlying conditions still produce 0 runs. The `dagster.yaml` `auto_materialize: enabled: true` is the legacy daemon and has no effect on the sensor system. **For startup, use a run-once bootstrap sensor** (`@dg.sensor` with `default_status=RUNNING`) that checks `instance.get_latest_materialization_event()` and submits a `RunRequest` with a `run_key` for deduplication. **For ongoing correctness, add a separate recompute sensor that triggers when upstream assets are newer than downstream outputs.** See the "Dagster Single-Command Startup Pattern" section below.

### Resource Tracking (MANDATORY)

**Always track CPU and RAM consumption** for all compute-heavy assets using `resource_tracker` from `prs_pipeline.runtime`:

```python
from prs_pipeline.runtime import resource_tracker

@asset
def my_asset(context: AssetExecutionContext) -> Output[Path]:
    with resource_tracker("my_asset", context=context):
        # ... compute-heavy code ...
        pass
```

**Important:** Always pass `context=context` to enable Dagster UI metadata. Without it, metrics only go to the Dagster logger.
This automatically logs to Dagster UI: `duration_sec`, `cpu_percent`, `peak_memory_mb`, `memory_delta_mb`.

### Intermediate Progress Logging (MANDATORY)

A start-line plus an end-line is **not** progress tracking. Any loop that can run for more than about a minute — catalog scoring, scoring-file downloads, Hugging Face uploads, evidence builds, `public_sample_scores_job`, `reference_scores` — MUST emit periodic `context.log.info` lines **while work is happening**. Hours-long jobs (`public_sample_scores_job` over ~5,300 PGS × 7 genomes × 2 profiles; `reference_scores`) must log after every checkpoint / every `PRS_PIPELINE_PROGRESS_EVERY` items (default 10). Do not wait for the user to ask. A silent Dagster compute log on a multi-hour run is a bug.

Each progress line must include: `done/total`, percent, current item or ID span, ok/failed this batch, batch elapsed seconds, and peak RSS when the work is memory-sensitive. Example: `Sample scores grch38-wgs-pass-unrestored-v1: 40/5385 PGS (0.7%), checkpoint 4/539 PGS000031..PGS000040, +70 ok / +0 failed this batch (7 samples), 8.2s, peak=4500 MB`.

Rules:
- Pass `log=context.log.info` into library functions and **honor** `progress_every` / `PRS_PIPELINE_PROGRESS_EVERY`. Never `del progress_every` or accept the argument and ignore it.
- If work runs in a subprocess, the worker must flush each line to stdout and the **parent** must forward those lines to `context.log.info`. `Popen` + `wait()` with no pipe leaves the Dagster UI empty even when the worker printed.
- Also log on the last item and on worker recycle. Conditional leftovers (unpublished `--vcf` labels, skipped IDs) log **only when the condition is true**.
- `resource_tracker` end-of-asset metrics do not replace in-loop progress. Disk side effects (part files appearing) are not a substitute for the compute log.

### Run-Level Resource Summaries (MANDATORY)

All jobs must include the `resource_summary_hook` from `prs_pipeline.utils` to provide aggregated resource metrics at the run level:

```python
from prs_pipeline.utils import resource_summary_hook

my_job = define_asset_job(
    name="my_job",
    selection=AssetSelection.assets(...),
    hooks={resource_summary_hook},  # Note: must be a set, not a list
)
```

This hook logs a summary at the end of each successful run: Total Duration, Max Peak Memory, and Top memory consumers.

### Key files for resource tracking

| File | What it does |
|------|-------------|
| `prs_pipeline/runtime.py` | `ResourceReport` model, `resource_tracker` context manager (uses `psutil`) |
| `prs_pipeline/utils.py` | `resource_summary_hook` — aggregates per-asset metrics into a run-level summary |

### Asset checks (`prs_pipeline/checks.py`)

| Check | Asset | Severity | What it validates |
|-------|-------|----------|-------------------|
| `check_distributions_superpop_completeness` | `reference_scores` | ERROR | Every PGS ID has exactly 5 superpopulation rows |
| `check_distributions_no_inf_nan` | `reference_scores` | ERROR/WARN | No inf, NaN, or zero-std in distributions; writes `{panel}_distribution_quality_issues.parquet` for full manual triage |
| `check_distributions_quantile_ordering` | `reference_scores` | ERROR | p5 ≤ p25 ≤ median ≤ p75 ≤ p95 for all rows |
| `check_distributions_vs_raw_scores` | `reference_scores` | ERROR | Spot-checks 20 PGS IDs: distributions match re-aggregation from raw scores (catches stale data) |
| `check_distributions_sample_sizes` | `reference_scores` | ERROR | Sample sizes within 1000G panel range (400–1000) |
| `check_distributions_by_sex_valid` | `reference_scores` | ERROR | `{panel}_distributions_by_sex.parquet` covers every legacy PGS ID; each (superpopulation, coding) has all/male/female curves whose counts add up; finite mean/std |
| `check_enriched_has_metadata_columns` | `hf_prs_percentiles` | ERROR/WARN | Enriched distributions have all required stats + metadata columns |
| `check_cleaned_metadata_quality` | `cleaned_pgs_metadata` | ERROR | Non-empty scores, normalized genome builds, best_performance exists |
| `check_dev_ancestry_valid` | `cleaned_pgs_metadata` | ERROR | `score_development_ancestry.parquet`: one row per PGS ID (no dupes), distribution fractions sum to ~1, `dev_is_multi_ancestry` agrees with `dev_n_ancestries`, sample sizes ≥ 0 |
| `check_chip_coverage_valid` | `chip_coverage` | ERROR | Coverage ratios in [0,1], `n_typed` ≤ `n_total`, every chip covers the same PGS-ID set, table non-empty |
| `check_panel_rows_valid` | `panel_rows` | ERROR (blocking) | Unique null-safe row keys; a REF exactly on the rows the panel matched; rows of both kinds; `counted_snv` exactly on the matched rows that name only their REF |
| `check_reference_allele_universe_valid` | `reference_allele_universe` | ERROR | `ref_source ∈ {panel,fasta,unresolved}`, resolved rows non-null & unresolved rows null, FASTA REF is a single A/C/G/T, no duplicate `(chrom,pos)`, table non-empty |
| `check_strand_flips_valid` | `strand_flips` | ERROR (blocking) | Unique `(pgs_id, chrom, pos, effect_allele, other_allele)` keys (null-safe), one-base A/C/G/T alleles, flipped alleles are the complements, no palindromic (A/T, C/G) pair flipped |
| `check_sample_score_evidence_valid` | `sample_score_evidence` | ERROR (blocking) | Unique keys; no actionability without a cited guideline; no pharmacology without a drug-response PGS; longevity traits carry `aging`; no abstract without a compatible license |
| `check_sample_score_integration_valid` | `sample_score_integration` | ERROR (blocking) | Unique analysis/summary keys; eligibility matches status/quarantine/reference validity; five-pop metrics; ancestry-selected summaries match `summarize_trait_rows`; no private aliases |

Checks are included in job selections via `AssetSelection.checks_for_assets()` so they run automatically after their target asset materializes. Jobs that include checks: `full_pipeline`, `score_and_push`, `catalog_pipeline`, `chip_coverage_pipeline`, `reference_allele_pipeline`, `metadata_pipeline`, `sample_score_evidence_job`, `sample_score_integration_job`.

### Consumer-chip coverage pipeline assets

A separate lineage answers "which PRS are usable on raw consumer-array data (no imputation)?". The `chip_coverage_pipeline` job is lightweight — it reuses cached scoring parquets and never touches the reference panel.

| Asset | Group | What it does |
|-------|-------|-------------|
| `illumina_gsa_manifest` | `external` (SourceAsset) | Illumina GSA v3 manifests (A2 = GRCh38, A1 = GRCh37), ~67 MB zip / ~648K markers each; GRCh38/A2 URL in metadata |
| `chip_coverage` | `compute` | `compute_chip_coverage()` over all cached GRCh38 scoring parquets → `percentiles/chip_coverage.parquet` (one row per `pgs_id × chip`). Result: only ~2.4% of PGS are array-ready (≥80% direct coverage) on GSA; ~93.5% need imputation (median ~15%) — this is the data backing the UI's array-ready vs imputation-required labels |
| `hf_chip_coverage` | `upload` | Pushes `chip_coverage.parquet` to `just-dna-seq/prs-percentiles` (`data/chip_coverage.parquet`) via `push_chip_coverage()` |

### Reference-allele universe pipeline assets

The `reference_allele_pipeline` job (`uv run pipeline reference-allele`, also part of `full_pipeline`) precomputes the reference base at every catalog scoring position lacking a `reference_allele`, so a plain WGS VCF recovers its ~50% genome-wide coverage at runtime (`variants_unscorable_absent → ~0`). The 3 GB genome FASTA is a **precompute-only input** — what ships to users is the small position-bounded parquet, not the genome. Position universe is bounded by the catalog's scoring files (built by iterating cached scoring parquets, the `chip_coverage` precedent). The same job (and `full_pipeline`) also builds and publishes the strand-flip table (`strand_flips` / `hf_strand_flips`, #16) from the same panel and scoring parquets; nothing in the runtime needs the panel.

| Asset | Group | What it does |
|-------|-------|-------------|
| `ensembl_grch38_fasta` | `external` (SourceAsset) | Ensembl GRCh38 primary-assembly FASTA (~900 MB gzip / ~3 GB uncompressed); URL in metadata |
| `reference_fasta` | `download` | `download_reference_fasta()` → `reference_fasta/*.fa` + `.fai` (decompresses plain-gzip to plain `.fa` for faidx; precompute-only) |
| `reference_allele_universe` | `compute` | Unions catalog scoring positions missing a `reference_allele` (`_ref_resolution_targets`), runs `resolve_reference_alleles()` (panel `.pvar` tier → FASTA SNV tier) → `percentiles/reference_allele_universe[_<build>].parquet` `(genome_build, chrom, pos, ref, ref_source)`. Build selected by `PRS_PIPELINE_GENOME_BUILD` (default GRCh38); metadata logs `genome_build`/`n_panel`/`n_fasta`/`n_unresolved`/`resolved_ratio` |
| `hf_reference_allele_universe` | `upload` | Pushes the build-aware `reference_allele_universe[_<build>].parquet` to `just-dna-seq/pgs-catalog` (`data/reference/`) via `push_reference_allele_universe(..., genome_build=)` |
| `strand_flips` | `compute` | `build_strand_flip_table()` over every cached `*_hmPOS_<build>.parquet` against the pipeline panel's `.pvar` parquet → `percentiles/strand_flips[_<build>].parquet` (the strand-flip table, #16). Metadata: `n_total`/`n_ok`/`n_failed`/`n_flips`/`n_scores_with_flips`/`coverage_ratio` plus scoring-parquet coverage against the EBI list; progress every `PRS_PIPELINE_PROGRESS_EVERY` files |
| `hf_strand_flips` | `upload` | Pushes it to `just-dna-seq/pgs-catalog` (`data/reference/`) via `push_strand_flips(..., genome_build=)`; `PRSCatalog` pulls it from there |

### LD-proxy pipeline guardrails

`uv run pipeline ld-proxy` is memory-sensitive because it reads PLINK2 `.pgen` genotypes and builds LD correlations for untyped scoring positions. Never test it by launching the full job unless the user explicitly asks; use synthetic tests or tiny `--pgs-ids` / `--limit` pilots. The **catalog table is built once over the off-chip universe**, not per-PGS — a proxy for every off-chip catalog position computed exactly once (`build_ld_proxy_over_universe`). It reads the sample-agnostic `reference_allele_universe[_<build>].parquet` (union of all catalog scoring positions, ~35M for GRCh38 — the `ref_missing` filter is a no-op since scoring files carry no `reference_allele`), filters to off-chip via a **subprocess** DuckDB COPY (disk-spill, **interleaved by chromosome** so each batch stays parallel) to `universe/_offchip_positions.parquet`, then processes it in fixed **1M-position serial batches** (each a resumable `universe/batch_NNNNN.parquet`) and streaming-dedup-merges them (`merge_ld_proxy_tables`) into the single published table `{panel}_ld_proxy_{chip}_{build}.parquet` (pushed via `push_ld_proxy_table`). Memory-deterministic (peak RSS ~hundreds of MB; the off-chip set is on disk, sliced per batch) with a clear linear ETA, and no per-PGS redundancy. **The DuckDB materialize MUST run in a subprocess** (`_materialize_offchip_universe_subprocess`) so its retained virtual memory is reclaimed before the parent opens concurrent `pgenlib` readers under `RLIMIT_AS` — else `MemoryError` in `PgenReader.__cinit__`. **The old global union staging path (a catalog-wide union in *Python memory*) must still not be reintroduced**; the on-disk-sliced universe satisfies that rule. LD proxies are **position-keyed** (no `pgs_id` column), so the merge dedup is lossless and `compute_array_prs` pulls the one table **once** via `pull_ld_proxy_table`, reused across every scored PGS (`apply_ld_proxies` joins on target position). A **per-PGS path is retained for targeted/interactive single-score builds** (`--pgs-ids` → `build_ld_proxy_batch` → per-PGS intermediates → merge, with a `PRS_LD_MAX_UNTYPED_TARGETS` cap, default 2M); the per-PGS HF push/pull path was removed in favor of the single table. `--full-catalog` / `PRS_LD_FULL_CATALOG=1` runs the universe build over all off-chip positions (publishes to HF); `--limit N` bounds it to the first N off-chip positions (pilot, no HF push). Run the full build under OS containment (for example `systemd-run --user --scope -p MemoryMax=30G env PRS_DUCKDB_MEMORY_LIMIT=12GB uv run pipeline ld-proxy --panel 1000g --full-catalog --headless --memory-limit-gb 24 --workers 8`); `PRS_DUCKDB_MEMORY_LIMIT` caps the subprocess materialize. LD-specific gap/retry sensors are gated behind `PRS_LD_ENABLE_SENSORS=1` or `PRS_LD_FULL_CATALOG=1` so they never silently launch heavy LD work. Guardrails are controlled by: `PRS_LD_MEMORY_LIMIT_GB` (explicit cooperative RSS cap), `PRS_LD_MEMORY_LIMIT_PERCENT` (default 65% of RAM), `PRS_LD_TARGET_BATCH_SIZE` (default 10000 untyped targets submitted per batch), `PRS_LD_MAX_TARGETS_PER_CHUNK` (default 256 in-memory targets per correlation chunk), `PRS_LD_CHUNK_SIZE_BP` (default 250000 bp), `PRS_LD_MAX_WORKERS` (default 1), `PRS_LD_DUCKDB_MEMORY_LIMIT`, and `PRS_LD_BLAS_THREADS` (default 1). Lower `--limit`, `PRS_LD_TARGET_BATCH_SIZE`, `PRS_LD_MAX_TARGETS_PER_CHUNK`, and `PRS_LD_CHUNK_SIZE_BP` before raising workers. The pipeline should stream temporary parquet parts and keep only `PRS_LD_MAX_WORKERS` target batches in flight for the current PGS ID, never all catalog positions in Python memory.

### Prevalence and Absolute Risk Pipeline Assets

The metadata pipeline includes two additional assets for disease prevalence and absolute risk:

| Asset | Group | What it does |
|-------|-------|-------------|
| `gwas_studies` | `download` | Downloads GWAS Catalog bulk studies TSV + trait mappings, parses case/control counts from free-text sample descriptions via regex, produces `gwas_studies.parquet` |
| `trait_prevalence` | `compute` | Merges 3 tiers of prevalence data (seed CSV → GWAS cohort fractions → PGS eval cohorts), builds EFO cross-references via OLS4, produces `trait_prevalence.parquet`, synced to HF |
| `trait_heritability` | `download` | Downloads Pan-UKBB SNP heritability plus GWAS Atlas v20191115 as an archival 2019 fallback, maps source traits to EFO where possible, and must publish ontology-resolved aliases so MONDO/OBA/HP PGS traits can still find EFO-keyed h² estimates |
| `hf_pgs_catalog_risk_metadata` | `upload` | Uploads `trait_prevalence.parquet` and `trait_heritability.parquet` to `just-dna-seq/pgs-catalog` under `data/metadata/`; this is the HF source of truth for absolute-risk metadata |

The `hf_prs_percentiles` asset enriches distributions with absolute risk columns (`abs_risk_at_mean`, `abs_risk_method`, `abs_risk_prevalence`) using the `estimate_absolute_risk` facade; a trait whose prevalence is a cohort case share gets null columns (#19). See [Absolute Risk Methodology](docs/absolute-risk-methodology.md) for the mathematical details.

Before publishing percentiles, `hf_prs_percentiles` must run `reference_distribution_audit_issues()` and quarantine every PGS ID with any `ERROR` issue from `{panel}_distributions.parquet`; `WARN` rows remain published but visible in the sidecar. The sidecar `{panel}_distribution_quality_issues.parquet` and compact `{panel}_distribution_audit_summary.json` are uploaded for audit/debugging. **Every published curve ships the matched-row manifest it was computed with ([#17](https://github.com/dna-seq/just-prs/issues/17)):** `just_prs.reference_publish.collect_matched_rows` checks, for each published PGS ID, that its `{panel}_quality.parquet` row carries a manifest checksum at the current `MATCHED_ROWS_VERSION` and that `reference_scores/{panel}/{pgs_id}/matched_rows.parquet` hashes to it, and **raises before anything is uploaded** otherwise (a quality report without those columns predates #17: rescore). `hf.push_reference_distributions` then uploads the manifests byte for byte to `data/matched_rows/{panel}/{pgs_id[:6]}/{pgs_id}.parquet` (a folder per thousand IDs: HF advises under 10,000 files a folder) (`push_matched_rows`: batches of 500, one commit each, skipping a file HF already holds with the same SHA-256, so an interrupted upload resumes) and makes **one** commit of the curves, every sidecar, `data/{panel}_matched_rows_index.parquet` (`pgs_id, path_in_repo, matched_rows_version, sha256, bytes, n_rows`) and the dataset card (`reference_percentiles_card`: `license: mit`, what each file is, how to check a local `.txt.gz` against `scoring_source_sha256`), its message naming `REFERENCE_SCORES_VERSION`, the manifest version and the generator. No token: nothing is published and the asset says so. The asset logs and records how many published curves lack a recorded scoring-file download (`scoring_source_sha256` null), a just-prs commit, or come from uncommitted code (`provenance_coverage`). Manifests are never pulled with the curves (`pull_reference_distributions`); `hf.pull_matched_rows(pgs_id)` fetches one. A manifest costs about 9 bytes per matched row with `panel_id` left null where it is the canonical `chrom:pos:ref:alt` (`reference.matched_rows_panel_id()` fills it back; 13 bytes with it, measured on PGS000018), so the catalog's 4.5 billion scoring rows (7,037 scores, 2026-12-24) come to roughly 40 GB for one panel. `PRSCatalog.reference_distributions()` also defensively filters untrustworthy PGS IDs on read, so stale local/HF parquets cannot expose bad percentiles to users.

Reference percentile audits must be quality-aware, not only numeric. Use `reference_distribution_audit_issues(distributions_df, quality_df)` before publishing or trusting cached/HF percentiles. It includes the distribution-shape checks plus per-PGS quality metadata checks for missing match counts, low reference-panel match rate, non-OK scoring status, sample-count mismatch, and stale mean/std aggregates. A finite, non-degenerate distribution is still suspicious if `{panel}_quality.parquet` has null `variants_total`, `variants_matched`, or `match_rate`, because the UI cannot tell whether the reference population had the same low-coverage problem as the user.

Catalog-level evidence for the same HF repo is a separate Dagster job `sample_score_evidence_job`, launched with `uv run pipeline evidence` (Dagster UI by default, `--headless` optional, `--offline` skips OLS / Europe PMC / URL HEAD). It reads **one pinned catalog snapshot**, writes the nine evidence parquets plus `evidence_manifest.json` (schema/source revisions, SHA256s, licenses, blocking-check verdicts), and uploads those files atomically with an explicit allowlist + `parent_commit`. It must **not** write or upload final `data/manifest.json`, root `README.md`, or root `AGENTS.md`. Does not score genomes and does not wait for `runtime_results`. Do not attach this path to the scoring asset body. A publish counts as completed only when `HF_TOKEN` is set; tokenless runs materialize locally and report “not published.”

Pinned-source integration is a third job `sample_score_integration_job`, launched with `uv run pipeline sample-score-integration` (Dagster UI by default, `--headless` optional, `--offline` sets `PRS_INTEGRATION_ALLOW_NETWORK=0`). It stages exact runtime/evidence/catalog/percentile revisions, builds `model_analysis.parquet` and ancestry-selected `trait_summaries.parquet`, writes the final `manifest.json` plus root README/AGENTS/`ANALYSIS.md`, and publishes those six paths in one `create_commit` guarded by the pinned parent. It must **not** rescore genomes, overwrite runtime/evidence tables, or invent analysis rows for evidence-only PGS IDs. Completeness sensors stay quiet while this CLI job is requested.

Canary-collapse quarantine plus public-genome PRS publish is the thin orchestration job `public_sample_scores_job` (`uv run pipeline sample-scores --vcf Label=/abs/path --vcf Label=/abs/path`; alias `pipeline canary-audit`; Dagster UI by default, `--headless` optional). When telling a human to run it, resolve every alias to an existing absolute path first — never `--vcf anton` and never `/path/to/...`. Pass `--vcf` at least twice. The job is four assets: `public_sample_score_parts` (PGS-major unrestored then restored phases, bounded workers, atomic checkpoint parts; `--repair-invalid` quarantines invalid/stale parts and rescores only those), `public_sample_runtime_results` (one compaction to `runtime_results.parquet` plus blocking matrix **and** numeric-invariant / fingerprint-parity checks, plus `sample_ancestry.parquet`), `public_sample_canary_audit` (percentiles + flags from unrestored `public-wgs-pass-v1` runtime rows; unknown/private `--vcf` keep a separate non-publishing scorer), and `hf_public_sample_runtime` (atomic allowlisted commit of `samples.parquet`, `runtime_results.parquet`, `runtime_manifest.json`, `sample_ancestry.parquet`, plus catalog flags and percentile audit sidecars). It must not recompute 1000G reference scores, must not upload `identity_cache.json`, checkpoint parts, worker reports, or cache directories, and must not write evidence tables or the combined root `manifest.json` / `README.md` / `AGENTS.md`. o-family derived PRS are published before the VCFs go on Zenodo; labels are `o-*`, never original filenames; private ingest aliases stay local. Thin `canary_scores.parquet` rows are never converted into runtime hits. Unknown genomes stay in the canary audit and are never uploaded. `PRSCatalog.scores()` / `search()` hide flagged IDs; `reference_distributions()` drops their percentiles; precomputed lookup also refuses quarantined PGS IDs and invalid repaired-but-unpublished rows. A native worker death (SIGSEGV) isolates that checkpoint to one PGS, records `failed` rows, and continues — it must not fail the job. A later `pipeline audit` must re-merge those flags so it cannot wipe the quarantine. A publish counts as completed only when `HF_TOKEN` is set.

Reference percentile auditing has a first-class Dagster asset `reference_percentile_audit` and job `reference_percentile_audit_job`, launched with `uv run pipeline audit` (Dagster UI by default, `--headless` optional). The job name must not equal the asset/op name because Dagster requires unique op/graph definition names in a repository. It audits cached or HuggingFace-pulled percentile parquets and writes `{panel}_distribution_quality_issues.parquet` plus `{panel}_distribution_audit_summary.json` without recomputing reference scores. The audit job must log a clear pass/warn/fail summary and upload audit sidecars to `just-dna-seq/prs-percentiles` when `HF_TOKEN` is available; if no token is available, it should warn and keep local sidecars. The PRS UI exposes a `Refresh reference/audit cache` checkbox that force-pulls the latest percentile/audit sidecars before computing selected PRS results, so stale in-process annotations can be refreshed without restarting the app. Keep this job registered in `Definitions`, included in pipeline docs, and available as a CLI entrypoint whenever audit behavior changes.

**Ontology-resolved risk metadata is mandatory.** PGS Catalog `trait_efo_id` values are not always EFO IDs; many shipped scores use MONDO, OBA, HP, or other ontology prefixes. Risk metadata must therefore be resolved at the data layer, not patched only in the UI. The pipeline should build/persist ontology aliases for prevalence and heritability (EFO ⇄ MONDO/OBA/HP where OLS4 or source mappings support it), publish the enriched parquets via `hf_pgs_catalog_risk_metadata`, and log alias coverage in Dagster metadata. `PRSCatalog` should exact-match cached IDs first, then use the same ontology resolver as a fallback for old caches or newly observed IDs. The UI must explicitly show when an h²-liability estimate was used and when all heritability mapping failed; silent omission of h² methods is not acceptable.

**Explain h² and ontology mappings for citizen scientists.** UI and public docs must not assume users know what `h²`, EFO, MONDO, OBA, or HP mean. When showing h²-liability, explain that h² is population-level heritability: the fraction of trait variation statistically associated with genetic differences in a studied population, not an individual causal percentage. Explain that EFO/MONDO/OBA/HP are different biomedical vocabularies and ontology mapping lets the app recognize that IDs from different vocabularies may refer to the same or closely related trait. Prefer plain text like `No mapped heritability estimate is available for this trait` over internal-only phrases.

**GWAS Atlas is archival only.** `atlas.ctglab.nl` is still reachable but effectively frozen at Release 3 (`v20191115`, last curated August 2019). Keep it as a reproducible secondary fallback for LDSC SNP-heritability coverage, but do not describe it as current. Pan-UKBB remains the primary h² source; GWAS Atlas rows should be labeled as archival 2019 data and should not receive `high` confidence.

After changing risk metadata resolution, run `uv run pipeline catalog --no-cache` so Dagster UI opens for monitoring while old local risk assets are rewritten and enriched `trait_prevalence.parquet` / `trait_heritability.parquet` are uploaded to HuggingFace. Use `uv run pipeline catalog --headless --no-cache` only when explicitly running in a non-interactive/scripted context.

### Best Practices for Assets & IO

**Declarative Assets:** Prioritize Software-Defined Assets (SDA) over imperative ops. Include all assets in `Definitions(assets=[...])` for complete lineage visibility in the UI.

**Polars Integration:** Use `dagster-polars` with `PolarsParquetIOManager` for `pl.LazyFrame` assets to automatically get schema and row counts in the Dagster UI.

**Large Data / Streaming:** Use `lazy_frame.sink_parquet()` and NEVER `.collect().write_parquet()` on large data to avoid out-of-memory errors.

**Path Assets:** When returning a `Path` from an asset, add `"dagster/column_schema": polars_schema_to_table_schema(path)` to ensure schema visibility in the UI.

**Asset Checks:** Use `@asset_check` for validation and include them in your job via `AssetSelection.checks_for_assets(...)`.

### Execution & Concurrency Patterns

**Concurrency Limits:** Use `op_tags={"dagster/concurrency_key": "name"}` to limit parallel execution for resource-intensive assets.

**Timestamps:** Timestamps are on `RunRecord`, not `DagsterRun`. `run.start_time` will raise an `AttributeError`. Retrieve `instance.get_run_records()` and use `record.start_time`/`record.end_time` (Unix floats) or `record.create_timestamp` (datetime).

**Partition Keys for Runs:** `create_run_for_job` doesn't accept a direct `partition_key` parameter. Pass it via tags instead: `tags={"dagster/partition": partition_key}`.

**Dynamic Partitions Pattern:**
- Create partition def: `PARTS = DynamicPartitionsDefinition(name="files")`
- Discovery asset registers partitions: `context.instance.add_dynamic_partitions(PARTS.name, keys)`
- Partitioned assets use: `partitions_def=PARTS` and access `context.partition_key`
- Collector depends on partitioned output via `deps=[partitioned_asset]` and scans the filesystem/storage for results.

### Web UI / Asynchronous Execution Pattern

If you are running Dagster alongside a Web UI (like Reflex, FastAPI, etc.), use the Try-Daemon-With-Fallback pattern:

**Submission vs Execution:**
Attempt to submit the run to the daemon first: `instance.submit_run(run_id, workspace=None)`. If this fails (e.g., due to missing `ExternalPipelineOrigin` in web contexts), fall back to `job.execute_in_process()`.

**Rust/PyO3 Thread Safety:**
NEVER use `asyncio.to_thread()` or `asyncio.create_task()` with Dagster objects (it causes PyO3 panics: "Cannot drop pointer into Python heap without the thread being attached"). Use `loop.run_in_executor(None, sync_execution_function, ...)` for thread-safe background execution that doesn't block your UI.

**Orphaned Run Cleanup:**
If you use `execute_in_process` inside a web server process, runs will be abandoned (stuck in `STARTED` status) if the server restarts. Add startup cleanup logic targeting `DagsterRunStatus.NOT_STARTED`. Use `atexit` or signal handlers (`SIGTERM`/`SIGINT`) to mark active in-process runs as `CANCELED` on graceful server shutdown.

### Common Anti-Patterns to Avoid

- Using `dagster job execute` CLI: This is deprecated.
- Hardcoding asset names: Resolve them dynamically using defs.
- Suspended jobs holding locks: If a job crashes while querying local DBs (like DuckDB/SQLite), it can hold file locks. Handle connections properly via context managers or resources.
- Processing failures in exception handlers: Keep business logic out of exception handlers when executing runs. Catch the exception, register the failure, and cleanly proceed to your fallback mechanism.
- **Compute-heavy assets without `resource_tracker`** — if a process gets OOM-killed, there are no metrics to diagnose it. Always wrap with `resource_tracker(name, context=context)`.
- **Hours-long jobs that only log at start/end** — a silent Dagster compute log is a bug. Emit `context.log.info` every `PRS_PIPELINE_PROGRESS_EVERY` items (default 10) with done/total, percent, current span, and timing. Forward subprocess stdout; never `del progress_every`.
- **Jobs without `resource_summary_hook`** — without it, run-level resource consumption is invisible. Always pass `hooks={resource_summary_hook}` to `define_asset_job`.
- **NEVER use `AutomationCondition` for hands-free pipeline launch.** `on_missing()` silently produces 0 runs on root assets, `eager()` never fires on root assets, and `AutomationConditionSensorDefinition` doesn't fix either issue. Use a run-once `@dg.sensor` instead.
- **NEVER use `auto_materialize: enabled: true` in `dagster.yaml`.** This is the legacy daemon and has no effect on `AutomationCondition` or sensors.
- **NEVER use `AutomationConditionSensorDefinition`** as a fix for the above — the underlying `AutomationCondition` logic is what's broken, not the sensor wrapper.
- **Default to caching; force re-materialization only via explicit `--no-cache`.** No `FORCE_RUN_ON_STARTUP` env vars, no timestamp-based run keys to bypass deduplication. If cached data exists, use it. The `--no-cache` flag (which sets `PRS_PIPELINE_NO_CACHE=1`) is the only way to bypass caches, and it must default to `False`.
- **NEVER use `os.execvp` for headless pipeline execution.** Use `job.execute_in_process()` for `--headless` runs. `os.execvp` is only for the default UI mode (used by all commands without `--headless`).

For a detailed overview of the pipelines in this project, see [Dagster Pipelines Documentation](docs/DAGSTER.md).

---

## Dagster Pipeline Robustness Policy (CRITICAL)

Standard bioinformatics pipeline engines (Nextflow, WDL/Cromwell, Snakemake) provide out-of-the-box guarantees: timestamp-based cache invalidation, automatic failure retry, interrupted-run resume, and completeness validation. Dagster does NOT provide these by default — sensors only check metadata events (a database flag), not actual data state. Every Dagster asset, sensor, and job in this project MUST implement the 8 guarantees below to match or exceed these standards.

### The 8 Robustness Guarantees

**1. Input-change invalidation (mtime-based).**
If an upstream input file changes (new scoring file downloaded, reference panel updated, metadata refreshed), downstream cached results that depended on the old input MUST be recomputed. Detection mechanism: compare input file mtime against output file mtime. If the input is newer than the output, the cache is stale — recompute. This matches `make`/Nextflow/Snakemake timestamp-based rebuild. In `skip_existing` checks, file existence alone is NOT sufficient — always verify that the output is at least as recent as its input.

**2. Interrupted-run recovery (gap detection).**
If a process crashes, is OOM-killed, or is interrupted mid-batch, the next run MUST detect incomplete work and resume from where it left off. Detection mechanism: compare the set of expected outputs (e.g. all PGS IDs in the EBI catalog) against the set of outputs that actually exist on disk. Any gap triggers recomputation of the missing items only — not a full re-run. The `completeness_sensor` implements this by scanning `reference_scores/{panel}/*/scores.parquet` against `list_all_pgs_ids()`.

**3. Automatic failure retry.**
If individual items in a batch fail (e.g. a PGS ID scoring throws an exception), those failures MUST be automatically retried on subsequent runs. Detection mechanism: read the quality/status report parquet from the previous run, extract items with `status == "failed"`, and resubmit them. After N consecutive retries with the same failure set (configurable via `PRS_PIPELINE_MAX_FAILURE_RETRIES`, default 3), stop retrying and log a permanent-failure warning — do not retry forever. The `failure_retry_sensor` implements this.

**4. Completeness validation before publishing.**
Before uploading results to an external destination (HuggingFace, S3, etc.), the asset MUST validate that the output has acceptable coverage. Detection: compare the number of unique entities in the output against the total expected (e.g. `distributions["pgs_id"].n_unique()` vs `len(list_all_pgs_ids())`). Log `coverage_ratio`, `n_scored`, `n_catalog_total`, `n_failed`, `n_missing` in output metadata. Warn (but still upload) if coverage is below a configurable threshold (`PRS_PIPELINE_MIN_COVERAGE`, default 0.90). NEVER silently upload a near-empty dataset.

**5. Content-aware cache validity (skip_existing).**
`skip_existing` checks MUST NOT only test for file existence. They must also verify that the cached output is not stale relative to its inputs. Minimum check: compare output file mtime against input file mtime. If input is newer, the cache is invalid and the item must be recomputed. This is the Nextflow `-resume` / Snakemake / Make default behavior.

**6. Rich batch metadata.**
Every asset that processes a batch of items MUST emit in its Dagster output metadata: `n_total` (items attempted), `n_ok` (succeeded), `n_failed` (failed), `n_cached` (reused from cache), `coverage_ratio` (`n_ok / n_total`). This makes the Dagster UI a self-documenting data catalog where you can see at a glance whether a run was complete or partial.

**7. Sensor intelligence hierarchy.**
Sensors MUST check data state in this priority order:
  1. Is a run already active for this job? Skip — never double-submit.
  2. Was this an explicit user command (`PRS_PIPELINE_FORCE_RUN=1`)? Submit unconditionally.
  3. Are there failed items from the last run that should be retried? Submit targeted retry.
  4. Are there missing items (catalog gap vs on-disk scores)? Submit full job with `skip_existing`.
  5. Have upstream inputs changed (fingerprint/mtime changed)? Submit full job.
  6. Are all items present and up-to-date? Skip — everything is healthy.

**8. Corrupted file detection and recovery.**
A file that exists on disk but cannot be parsed (truncated writes, OOM-killed mid-flush, invalid thrift headers, etc.) is **worse than a missing file** — existence checks pass, recomputation is skipped, but reading the file later raises an exception that crashes the entire run. Every place that reads a cached parquet MUST catch parse errors (`polars.exceptions.ComputeError` and similar) and treat the file as missing:
- In `skip_existing` loops (`compute_reference_prs_batch`): catch `_CorruptParquet` from `_aggregate_single_pgs`, delete the corrupt file, and fall through to recompute.
- In the `completeness_sensor`: validate each `scores.parquet` with `scan_parquet` + `collect_schema()` before counting it as "scored". Delete any corrupt file and count it as missing so the gap triggers recomputation.
- Any other cache reader that wraps `scan_parquet` or `read_parquet` in a `skip_existing` guard MUST apply the same try/delete/recompute pattern.
The `_CorruptParquet` sentinel exception in `just_prs.reference` distinguishes "bad file" from legitimate scoring failures so the two can be handled differently (delete+retry vs permanent failure after N retries).

### Robustness Anti-Patterns (NEVER)

- **NEVER** use Dagster materialization events as the sole indicator of completeness. Materialization means "the asset function returned" — it says nothing about how many items succeeded, failed, or were skipped.
- **NEVER** upload to an external destination without logging coverage metrics. Silent uploads of near-empty datasets are worse than no upload.
- **NEVER** skip a cached result without checking that its input is older than the output. Existence-only checks lead to stale data that is never refreshed.
- **NEVER** ignore failures from a previous run. If a quality report exists with `status == "failed"` entries, the next run must attempt to resolve them.
- **NEVER** rely on a single sensor for all orchestration concerns. Separate sensors for: startup/force-run, failure-retry, completeness-gap, and upstream-freshness. Each has different check intervals and submission logic.
- **NEVER** treat file existence as proof of a valid cache. A truncated write or OOM-killed process leaves a corrupt parquet that passes the existence check but crashes the run when read. Always validate readability (`scan_parquet` + `collect_schema()`) before skipping recomputation. Delete and recompute any file that fails to parse.
- **NEVER** ship a multi-minute or multi-hour loop that only logs at start and end. Intermediate `context.log.info` progress is mandatory; see Intermediate Progress Logging.

### Sensor Architecture

The pipeline uses 4 sensors with distinct responsibilities:

| Sensor | Interval | Purpose |
|--------|----------|---------|
| `startup_sensor` | 30s | Handles `PRS_PIPELINE_FORCE_RUN` and initial materialization check |
| `completeness_sensor` | 5min | Compares on-disk scored IDs vs EBI catalog; submits when gap exists. Stays quiet when `PRS_PIPELINE_STARTUP_JOB` is an explicit non-1000G CLI job (`public_sample_scores_job`, catalog, audit, evidence, …) so it cannot steal the slot with `score_and_push`. |
| `failure_retry_sensor` | 15min | Reads quality parquet, retries failed IDs up to N times |
| `upstream_freshness_sensor` | 6h | Compares live HTTP fingerprint vs stored; submits when upstream changes |

### Quick Checklist — Before Finishing Any Dagster Asset

- [ ] `skip_existing` checks compare mtimes, not just existence.
- [ ] `skip_existing` cache readers validate parquet readability (`collect_schema()`), delete corrupt files, and fall through to recompute.
- [ ] Output metadata includes `n_total`, `n_ok`, `n_failed`, `n_cached`, `coverage_ratio`.
- [ ] Upload assets validate coverage and log `n_scored`, `n_catalog_total`, `n_missing`.
- [ ] Failures are recorded in a quality parquet that sensors can read for retry.
- [ ] The asset handles partial prior results (resumes from where it left off).
- [ ] Long loops emit intermediate `context.log.info` progress (`done/total`, percent, current item, timing); subprocess stdout is forwarded; `PRS_PIPELINE_PROGRESS_EVERY` is honored.

---

## Dagster Asset Lineage Rules (CRITICAL)

Incomplete lineage is a recurring mistake. Every time you write a Dagster asset, apply ALL of the rules below before finishing.

### 1. SourceAssets for every external data source

Any data that Dagster **downloads but does not produce** — an FTP tarball, a remote API, a HuggingFace dataset, an S3 bucket — must be declared as a `SourceAsset`. This gives it a visible node in the lineage graph.

```python
from dagster import SourceAsset

ebi_reference_panel = SourceAsset(
    key="ebi_reference_panel",
    group_name="external",
    description="1000G reference panel tarball at EBI FTP (~7 GB).",
    metadata={"url": REFERENCE_PANEL_URL},
)
```

Register every `SourceAsset` in `Definitions(assets=[...])`. Without this, the left edge of the graph is a dangling node with no visible origin.

### 1b. NEVER put SourceAsset keys in computed asset `deps`

SourceAssets are visualization-only nodes — Dagster never materializes them. If a computed asset lists a SourceAsset in `deps`, Dagster will see the SourceAsset as permanently missing, which can block job execution and sensor-based automation.

```python
# WRONG — ebi_reference_panel is a SourceAsset → deps check will fail
@asset(deps=["ebi_reference_panel"])
def reference_panel(...): ...

# CORRECT — no SourceAsset in deps; document the source URL in output metadata instead
@asset()
def reference_panel(context, ...):
    ...
    context.add_output_metadata({"source_url": REFERENCE_PANEL_URL})
```

SourceAssets remain in `Definitions(assets=[...])` as standalone lineage nodes. The computed-to-computed dep chain (`a → b → c`) is all that automation needs. SourceAssets become "orphan" visualization nodes in the UI — that is acceptable since each computed asset documents its download URL in output metadata.

### 2. Always declare `deps` when an asset reads filesystem side effects of another asset

If an asset scans a directory that was populated by another asset (common pattern: partitioned writer → non-partitioned aggregator), it MUST declare a `deps` relationship. Without `deps`, Dagster draws NO edge between them even though there is a real data dependency.

```python
from dagster import AssetDep, asset

@asset(
    deps=[AssetDep("per_pgs_scores")],   # <-- REQUIRED for lineage even if no data is loaded via AssetIn
    ...
)
def reference_distributions(...):
    # scans cache_dir/reference_scores/**/*.parquet populated by per_pgs_scores partitions
    ...
```

Rule: if you write "scan for parquets produced by X" anywhere in a docstring or comment, you MUST add `deps=[AssetDep("X")]` to the decorator.

### 3. Use `AssetIn` only when data is passed through the IOManager

`AssetIn` means "load the output of asset X via the IOManager and inject it as a function argument". Use it when:
- The upstream returns a `pl.DataFrame` / `pl.LazyFrame` and you use `PolarsParquetIOManager`
- The upstream returns a picklable Python object and the default IOManager is acceptable

Do NOT use `AssetIn` with `Path` or `Output[Path]` unless you have a custom `UPathIOManager`. Passing a `Path` via the default IOManager only works within the same Python process (in-memory pickle) and will silently break across runs or when using a persistent IOManager.

For `Path`-based data flow, use `deps` for lineage and reconstruct the path inside the downstream asset from a shared resource (e.g. `CacheDirResource`).

### 4. Separate assets into named groups by pipeline stage

Every `@asset` and `SourceAsset` must have a `group_name`. Use a consistent stage-based taxonomy so the Dagster UI shows a clear left-to-right graph:

| group_name | What belongs here |
|---|---|
| `external` | `SourceAsset`s for remote data (FTP, HF, S3, API) |
| `download` | Assets that fetch external data into local cache |
| `compute` | Transformation / scoring / aggregation assets |
| `upload` | Assets that push results to external destinations (HF, S3, DB) |

The final upload asset (e.g. `hf_prs_percentiles`) IS the representation of the remote dataset in the lineage — name it after the destination, not after the action.

### 5. SourceAssets must be registered in `Definitions`

```python
import dagster as dg

full_pipeline = dg.define_asset_job(
    name="full_pipeline",
    selection=["reference_panel", "reference_scores", "hf_prs_percentiles"],
)

defs = dg.Definitions(
    assets=[
        ebi_pgs_catalog_reference_panel,   # SourceAsset — must be listed
        ebi_pgs_catalog_scoring_files,     # SourceAsset — must be listed
        reference_panel,
        reference_scores,
        hf_prs_percentiles,
    ],
    sensors=[run_pipeline_on_startup],     # run-once sensor for auto-launch
    jobs=[full_pipeline],
    ...
)
```

Omitting a `SourceAsset` from `Definitions` makes it invisible in the UI even if assets declare `deps` on it. Omitting the run-once sensor means the pipeline won't auto-start on `dagster dev` launch.

### Quick checklist before finishing any Dagster asset file

- [ ] Every remote data origin has a `SourceAsset` with `group_name="external"` and a `metadata={"url": ...}`.
- [ ] Every `SourceAsset` is listed in `Definitions(assets=[...])`.
- [ ] Every asset that scans a directory written by another asset has `deps=[AssetDep("that_asset")]`.
- [ ] No `AssetIn` is used with `Output[Path]` unless a `UPathIOManager` is configured.
- [ ] Every `@asset` has `group_name` set (never omit it).
- [ ] The final destination asset (HF upload, S3 push, DB write) is named after the destination, not the action.
- [ ] All 4 smart sensors (`startup_sensor`, `completeness_sensor`, `failure_retry_sensor`, `upstream_freshness_sensor`) are registered in `Definitions(sensors=[...])` via `make_all_sensors()`.
- [ ] The sensor uses `run_key` to prevent duplicate submissions across ticks (fresh key only on retry after failure).
- [ ] Every asset checks on-disk cache and short-circuits if data already exists — no redundant downloads or computations.
- [ ] Every compute-heavy asset is wrapped with `resource_tracker(name, context=context)`.
- [ ] Long-running loops emit intermediate `context.log.info` progress (see Intermediate Progress Logging); subprocess stdout is forwarded.
- [ ] Every job has `hooks={resource_summary_hook}` for run-level resource aggregation.
- [ ] Assets that produce statistical data (distributions, aggregations) have `@asset_check`s in `checks.py` validating invariants.
- [ ] Jobs that include checked assets use `AssetSelection.checks_for_assets(...)` in their selection.
- [ ] All checks are collected in `ALL_ASSET_CHECKS` and registered in `Definitions(asset_checks=...)`.
- [ ] The `check_distributions_vs_raw_scores` spot-check guards against stale distributions after scoring engine changes.

### 6. Universal Dagster Principles (Mindset & Architecture)

- **Assets over Tasks (Declarative Mindset)**: Focus on *what data should exist*, not *how to run a function*. Dependencies are expressed as data assets, not task wiring (e.g., `asset_b` depends on `asset_a`, rather than `task_a >> task_b`). Lineage is automatic based on these data dependencies.
- **Dynamic Partitions for Entities**: When processing many independent entities (like Users/Samples in a web app), use Dynamic Partitions for targeted materialization, backfills, and deletions. However, when each entity processes in seconds and shares expensive setup (as with PGS ID scoring via the polars engine), a batch approach in a single asset with in-process iteration and error tracking (`compute_reference_prs_batch`) is more efficient than thousands of partitions + sensor orchestration.
- **Assets vs. Jobs Separation**: Use Software-Defined Assets (`@asset`) for the declarative data graph and lineage. Use Jobs (`define_asset_job` / `ops`) strictly as operational entry points (for sensors, schedules, CLI, or UI triggers).
- **Abstracted Storage (IO Managers & Resources)**: Avoid hardcoding paths inside asset logic. Either return a value and let an IO Manager write it, or reconstruct the path from a shared resource (like `CacheDirResource`). This prevents path conflicts and separates business logic from storage concerns.
- **Rich Metadata**: Always add meaningful output metadata (`context.add_output_metadata(...)`), such as row counts, file sizes, schema details, or external URLs. This turns Dagster into an inspectable data catalog rather than just a task runner.
- **Freshness Over Presence**: "Asset exists" is not sufficient. Sensors/schedules must compare upstream vs downstream materialization recency and trigger recompute when lineage indicates stale outputs.

---

## Dagster Pipeline Execution Model (CRITICAL)

### Core principle: never force re-materialization

Every pipeline command respects caches. If data is already on disk, it is reused. No CLI command or sensor should ever force a full re-run when cached data exists. The only triggers for re-computation are: (1) assets have never been materialized, or (2) an upstream asset has been freshly materialized (making downstream stale).

### CLI commands

All pipeline commands launch the Dagster UI by default. Headless mode requires explicit `--headless`.

| Command | What it does | When it re-materializes |
|---------|-------------|------------------------|
| `pipeline run` | Launches Dagster UI; startup sensor submits `full_pipeline` if assets are missing. | Each asset checks disk cache and short-circuits if data exists. |
| `pipeline run --headless` | Executes `full_pipeline` in-process (no UI). | Same cache-respecting behavior, but no UI monitoring. |
| `pipeline run --no-cache` | Launches Dagster UI, submits a fresh explicit startup run, and bypasses all on-disk caches. | Metadata is re-downloaded, parquets are re-parsed, scores are recomputed. |
| `pipeline score` | Launches Dagster UI; startup sensor submits `score_and_push` (`score-and-push` alias). Always sets a startup request id so a previous materialization does not skip the gap fill. | Downloads new EBI IDs and scores only missing PGS IDs. `--no-cache` recomputes everything. |
| `pipeline score --headless` | Executes `score_and_push` in-process (no UI). | Same skip-existing behavior, but no UI monitoring. |
| `pipeline catalog` | Launches Dagster UI; startup sensor submits `catalog_pipeline`. | Same cache-respecting behavior. |
| `pipeline catalog --headless` | Executes `catalog_pipeline` in-process (no UI). | Same cache-respecting behavior, but no UI monitoring. |
| `pipeline launch` | Launches Dagster UI (no specific job pre-selected). | The sensor submits a job only if key assets are unmaterialized. |

**Caching is the default. Re-materialization is opt-in via `--no-cache`.** No `FORCE_RUN_ON_STARTUP`, no timestamp-based run keys to bypass deduplication. If the user explicitly passes `--no-cache`, the CLI must set `PRS_PIPELINE_NO_CACHE=1` and, in Dagster UI mode, set a fresh `PRS_PIPELINE_STARTUP_REQUEST_ID` so the startup sensor submits the selected job even when previous materializations already exist. Without `--no-cache`, all on-disk caches are respected.

### Dagster UI (all commands)

All pipeline commands use `os.execvp` to replace the current process with `dagster dev`. The startup sensor (`startup_sensor`) checks whether key assets are materialized. If any are missing, it submits the job. If all are present, it skips. It never forces re-runs. Three additional sensors (`completeness_sensor`, `failure_retry_sensor`, `upstream_freshness_sensor`) handle gap detection, failure retry, and upstream change detection per the Robustness Policy above. The Dagster UI URL is always printed prominently at startup.

### `--headless` in-process execution

When `--headless` is passed to `pipeline run` or `pipeline catalog`, the command calls `job.execute_in_process()` which materializes assets in dependency order. Each asset is responsible for checking its own disk cache:

- **Fingerprint assets** (`ebi_scoring_files_fingerprint`, `ebi_reference_panel_fingerprint`): Always run — they're lightweight HTTP HEAD requests.
- **Download assets** (`scoring_files`, `reference_panel`, `raw_pgs_metadata`): Check if files exist on disk. `scoring_files` skips any score whose parquet is present and readable, and converts each new download to parquet inline (discarding the gz) so a full rebuild never accumulates the whole catalog's `.txt.gz` first. `reference_panel` discards the `.tar.zst` once the extracted panel validates (`PRS_KEEP_PANEL_TARBALL=1` to retain). `download_metadata_sheet()` returns cached parquet if it exists (`overwrite=False`).
- **Compute assets** (`scoring_files_parquet`, `cleaned_pgs_metadata`, `reference_scores`): Check if output already exists. `scoring_files_parquet` skips per-file if `.parquet` cache exists. `reference_scores` uses `skip_existing=True`.
- **Upload assets** (`hf_pgs_catalog`, `hf_prs_percentiles`): Always run — uploading IS the point. They re-upload even if data hasn't changed (HF handles dedup).

### Why `os.execvp` (not `subprocess.run` or `Popen`)

Dagster's daemon uses complex internal signal handling. When trapped inside a `subprocess.run()` or `Popen()`, SIGINT/SIGTERM do not propagate correctly and the daemon does not shut down cleanly. `os.execvp` **replaces** the current Python process with `dagster`, so Dagster becomes the primary process and owns all signal handling. Ctrl+C works correctly.

### Why startup sensor (DO NOT use `AutomationCondition`)

Because `os.execvp` replaces the current process, there is no opportunity to submit a job "after dagster starts". **Do NOT use `AutomationCondition`** (`on_missing()`, `eager()`, or `AutomationConditionSensorDefinition`) for hands-free pipeline launch — they are broken for initial materialization in Dagster 1.12:

- `AutomationCondition.on_missing()` on root assets (no deps) silently produces **0 runs on every tick** — `InitialEvaluationCondition` resets `SinceCondition`, canceling the trigger permanently.
- `AutomationCondition.eager()` on root assets never fires (no upstream updates exist to trigger it).
- `AutomationConditionSensorDefinition` starts `STOPPED` by default. Even when forced to `RUNNING` with `default_status=DefaultSensorStatus.RUNNING`, the conditions above still produce 0 runs.
- `dagster.yaml` `auto_materialize: enabled: true` is the legacy daemon — it has no effect on the `AutomationCondition` sensor system.

**Reliable pattern is a run-once bootstrap sensor** that checks materialization status and submits a job only when assets are missing:

```python
import dagster as dg

@dg.sensor(
    job_name="full_pipeline",
    default_status=dg.DefaultSensorStatus.RUNNING,
    minimum_interval_seconds=60,
)
def run_pipeline_on_startup(context: dg.SensorEvaluationContext) -> dg.SensorResult | dg.SkipReason:
    check_keys = [
        dg.AssetKey("scoring_files"),
        dg.AssetKey("reference_scores"),
        dg.AssetKey("hf_prs_percentiles"),
    ]
    missing = [k for k in check_keys if context.instance.get_latest_materialization_event(k) is None]
    if not missing:
        return dg.SkipReason("All pipeline assets already materialized.")

    # Don't submit if a run is already active
    active = context.instance.get_runs(
        filters=dg.RunsFilter(job_name="full_pipeline", statuses=[
            dg.DagsterRunStatus.STARTED, dg.DagsterRunStatus.NOT_STARTED, dg.DagsterRunStatus.QUEUED,
        ])
    )
    if active:
        return dg.SkipReason(f"Already in progress (run {active[0].run_id[:8]}).")

    # Use a fresh run_key on retry after failure so dedup doesn't block it
    last_runs = context.instance.get_runs(filters=dg.RunsFilter(job_name="full_pipeline"), limit=1)
    if last_runs and last_runs[0].status == dg.DagsterRunStatus.FAILURE:
        run_key = f"pipeline_startup_retry_{int(time.time())}"
    else:
        run_key = "pipeline_startup"

    return dg.SensorResult(
        run_requests=[dg.RunRequest(run_key=run_key, job_name="full_pipeline")],
    )
```

The `run_key="pipeline_startup"` prevents duplicate submissions. The sensor only generates a fresh key after a failure, allowing retries.

### Anti-patterns to NEVER use

- **`FORCE_RUN_ON_STARTUP` env var** — bypasses cache checks, causes unnecessary re-downloads. Use `--no-cache` instead (explicit, opt-in, defaults to off).
- **Timestamp-based run keys** (e.g. `f"startup_{int(time.time())}"`) — defeats Dagster's deduplication, forces re-runs every time.
- **Implicit force-run on startup** — the sensor should only submit when assets are missing. If the user wants to force, they pass `--no-cache` to `pipeline run` or `pipeline catalog`.
- **`os.execvp` for headless execution** — use `execute_in_process()` only for `--headless` runs. `os.execvp` is for the default UI mode (all commands without `--headless`).

### `dagster.yaml` template

```yaml
telemetry:
  enabled: false
```

Generate this file at `{DAGSTER_HOME}/dagster.yaml` if it does not exist. The `telemetry: enabled: false` setting prevents `RotatingFileHandler` crashes in Dagster's event log writer. Do NOT add `auto_materialize: enabled: true` — that is the legacy daemon approach and does not work with the sensor pattern above.

### Port cleanup helper

```python
def _kill_port(port: int) -> None:
    import subprocess, signal, time, os
    result = subprocess.run(["lsof", "-t", f"-iTCP:{port}"], capture_output=True, text=True)
    pids = [int(p) for p in result.stdout.strip().splitlines() if p.strip()]
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
    if pids:
        time.sleep(1)
        result2 = subprocess.run(["lsof", "-t", f"-iTCP:{port}"], capture_output=True, text=True)
        for pid in [int(p) for p in result2.stdout.strip().splitlines() if p.strip()]:
            os.kill(pid, signal.SIGKILL)
```

### Orphaned run cleanup helper

```python
def _cancel_orphaned_runs() -> None:
    from dagster import DagsterInstance, DagsterRunStatus, RunsFilter
    with DagsterInstance.get() as instance:
        stuck = instance.get_run_records(
            filters=RunsFilter(statuses=[DagsterRunStatus.STARTED, DagsterRunStatus.NOT_STARTED])
        )
        for record in stuck:
            instance.report_run_canceled(record.dagster_run, message="Orphaned run from previous session")
```

### Thread-safety note for Web UI contexts

If a Web UI (Reflex, FastAPI) needs to trigger a Dagster job in the background, **never use `asyncio.to_thread()`**. Dagster's Rust/PyO3 internals panic when the GIL is released across asyncio threads. Use `loop.run_in_executor(None, sync_func)` instead.

---

## Learned User Preferences

- Pipeline sensors and assets must be as robust as Nextflow/WDL/Snakemake: materialization-only checks are unacceptable, and data completeness must be verified from actual files and quality reports.
- Long-running jobs must log intermediate progress in the Dagster compute log without being asked. A start/end pair is not enough; emit `context.log.info` every `PRS_PIPELINE_PROGRESS_EVERY` items (default 10) with done/total, percent, current span, and timing. `public_sample_scores_job` and `reference_scores` take hours. Forward subprocess stdout; never ignore `progress_every`.
- Pipeline commands with a UI must launch the UI by default, with headless execution only via explicit flags; every server-starting CLI must print its URL prominently and load `.env` at startup. When suggesting commands to the user, prefer the Dagster UI form (`uv run pipeline run`, `uv run pipeline run --no-cache`, `uv run pipeline audit`) unless the user explicitly asks for headless, non-interactive, CI, or script-friendly execution. UI-mode `--no-cache` must submit a fresh startup run; setting only `PRS_PIPELINE_NO_CACHE=1` is not enough because the startup sensor otherwise skips when assets are already materialized.
- Policy and persistent rules should be written first, then code should comply; for major features, update `AGENTS.md`, README, and methodology/design docs without being asked.
- Treat deprecation warnings in touched code as blockers: investigate current upstream APIs and update rules/examples so deprecated patterns do not return.
- Integration tests should use real requests and real data unless the user explicitly asks for mocks or the data is multi-gigabyte; PLINK comparison tests must be opt-in and default clean-clone test runs must not download PLINK2.
- Avoid full `collect()` on large LazyFrames when lazy aggregations or `pl.collect_all()` can stream the result.
- When redundant functionality or bugs live in user-maintained upstream libraries such as `reflex-mui-datagrid`, provide a prompt/fix for that project instead of local monkey-patching.
- UI must distinguish unavailable data from zero with explicit `N/A`; use green for favorable/low-risk and red only for alarming/high-risk results.
- Long UI text in detail panels must word-wrap, badges should stay short, and foldable datagrid detail panels are preferred over separate cards; expanded PRS views should start with the percentile/reference curve and explain AUROC, variant match, risk agreement, and h² in plain language.
- Datagrid detail panels with rich content (bell curves, metric cards) must use `detail_height="auto"` and the viewport-bounded flex column layout to ensure content is fully visible while preserving internal grid scrolling; never omit `detail_height` (the JS fallback formula produces ~184px which clips 360–460px bell curves) and never put `calc(100vh)` directly on the grid when using auto detail panels.
- Use full population names in UI display, with column grouping for per-population fields; abbreviations like AFR/EUR are for data/internal columns.
- Do not hardcode memory limits, resource caps, or arbitrary column widths; use RAM percentages/env overrides and content-aware column sizing.
- For public demos such as just-dna-lite, prefer an immutable public-genome mode: no user uploads on the server, only permissively licensed public genomes, with an FAQ guiding users to install locally for private data.
- When giving the user a command to run, `--vcf` must be `Label=/absolute/existing/path` after resolving aliases (`<cache>/vcf_aliases.json`, built-in genomes under `<cache>/genomes/`). Never hand them a bare alias (`--vcf anton`) and never a placeholder (`/path/to/mom.vcf.gz`). The CLI accepts aliases; a pasteable command does not. Resolve first, then write the path. Same rule for any other file the user is asked to pass.

## Learned Workspace Facts

- Dagster 1.12+ rejects multiple module-scope `Definitions`, `AutomationCondition` is unreliable for initial materialization, jobs must use `in_process_executor` because DuckDB/pgenlib/Arrow are not fork-safe under `dagster dev` multiprocessing, and `@asset_check` is non-blocking by default (`severity=ERROR` is only a UI label) so checks that must prevent a bad upload need `blocking=True` to fail the run and skip downstream assets.
- The pipeline processes about 5,300 EBI PGS IDs; a full reference scoring run takes hours at roughly 0.18 IDs/second with peak RSS around 3-5 GB.
- `just-dna-seq/pgs-catalog` is the HF source of truth for cleaned metadata, scoring parquet mirrors, and risk metadata, while `just-dna-seq/prs-percentiles` stores precomputed reference population distributions; catalog uploads use Hugging Face `upload_large_folder`, where pre-uploaded blobs may be committed incrementally and reruns resume from staging cache unless `--no-cache` or cache deletion forces more work.
- The scores cache is **parquet only**; retaining `.txt.gz` alongside it cost **124 GB measured** across a two-build catalog for ~7% of compression (the old "~5.5 GB" estimate was wrong by ~20× and caused a disk-full server crash). Downloads must reject zero-byte/corrupt files, and every cache reader must treat unreadable/truncated files as missing and refetch — existence checks alone poison a cache permanently (`parquet_cache_is_readable()`, `hf.needs_pull()`). `PRSCatalog.percentile()` performs a one-time HF refresh on cache miss so newly computed reference distributions are picked up without manual cache cleanup.
- `reflex-mui-datagrid` lazy grids own row-selection handling internally; customize by overriding `handle_lf_grid_row_selection`, use native `detail_columns`, badge props, `column_overrides`, and `link_list` renderers for PRS UI links/details, and do not inflate `getRowHeight` for community detail panels because MUI already renders panels after rows; bell-curve rows that should mirror the demo’s beside-chart metric stack must populate `sideItems` (and column renderer keys like `sidePanelTitle` / width hints), not only the chart `summary` text.
- The 1000G `.pvar` `ID` is `CHROM:POS:REF:ALT`; `parse_pvar()` must preserve it, `compute_reference_prs_polars(match_mode="id")` supports PLINK-parity scoring, and PLINK2 parity uses `scoresums`.
- Reference batch scoring quality reports must have non-null `variants_total`, `variants_matched`, and `match_rate` for current per-PGS score parquets. `compute_reference_prs_polars()` persists these fields into each `reference_scores/{panel}/{pgs_id}/scores.parquet`, and `_aggregate_single_pgs()` must carry them into `ScoringOutcome`; otherwise `reference_distribution_audit_issues()` correctly emits `quality_match_metadata_missing` even after a no-cache run.
- To repair missing reference quality match metadata without recomputing pgen PRS scores, use `uv run prs reference backfill-quality --panel 1000g`. It reuses cached `reference_scores/{panel}/{pgs_id}/scores.parquet`, recomputes only scoring-file-to-pvar match counts, rewrites `{panel}_quality.parquet` and audit issues, and persists match metadata back into per-PGS score parquets. Partial trial runs must use `--output-subdir` so they do not overwrite full percentiles files.
- GenoBoost includes 15 per-dosage-weight scores handled by `is_dosage_weight_format()`; five known PGS IDs are permanently unscorable with SNP-based reference panels due to HLA/no-coordinate data or upstream allele defects.
- DuckDB joins against the 75M-row pvar parquet must use explicit `duckdb.connect()`, configured memory limits, closed connections, allele-length filtering, and `SET arrow_large_buffer_size = true` before Polars conversion.
- The stored `1000g_distributions.parquet` from Mar 17 2026 was generated with PLINK2 AVG-mode and is stale versus current SUM-mode raw scores; delete that distribution parquet to re-aggregate from cached per-PGS scores.
- Absolute-risk data combines prevalence and heritability sources; `hf_pgs_catalog_risk_metadata` publishes ontology-resolved `trait_prevalence.parquet` and `trait_heritability.parquet`, `PRSCatalog` pulls those from HF when local cache is missing and falls back through the shared ontology resolver when exact IDs miss, and the UI shows all available risk methods plus explicit h² used/unavailable status by default.
- Metadata browsing must cache raw PGS sheets under `metadata/raw/` so it cannot overwrite cleaned metadata; cleaned `publications.parquet` must contain `pgp_id`, and Reflex backend exception logs must escape Rich markup to avoid masking real errors.
