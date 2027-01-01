"""Dagster Software-Defined Assets for the PRS reference distribution pipeline.

This pipeline computes population-level Polygenic Risk Score (PRS) distributions
using a reference panel (default: 1000 Genomes) and PGS Catalog scoring files.
The output is a per-score, per-superpopulation percentile table that lets
end-users compare their personal PRS against a global reference.

Asset lineage (left to right):

  [external]                        [download]                         [compute]                     [upload]
  ebi_pgs_catalog_reference_panel    ebi_reference_panel_fingerprint → reference_panel ──────→ reference_scores ──→ hf_prs_percentiles
  ebi_pgs_catalog_scoring_files  →   ebi_scoring_files_fingerprint  → scoring_files → scoring_files_parquet ↗       ↗
                                                                             raw_pgs_metadata → cleaned_pgs_metadata

hf_prs_percentiles enriches the raw distribution statistics with cleaned
PGS Catalog metadata (trait names, EFO terms, performance metrics) before
pushing to HuggingFace, creating a cross-pipeline dependency.

Each computed asset logs its source URL in output metadata.
SourceAssets (external group) are visualisation-only nodes that document remote
data Dagster observes but does not create.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Callable
from typing import Any

import polars as pl
from dagster import (
    AssetDep,
    AssetExecutionContext,
    Failure,
    Output,
    SourceAsset,
    asset,
)

from just_prs.chip_coverage import CHIPS, CHIPS_BY_ID, compute_chip_coverage
from just_prs.ftp import PGS_FTP_BASE, PGS_SCORES_LIST_URL, bulk_download_scoring_files, list_all_pgs_ids
from just_prs.canary_audit import (
    catalog_flags_path,
    flag_canary_collapses,
    parse_canary_samples_env,
    write_catalog_flags,
)
from just_prs.hf import (
    DEFAULT_HF_PERCENTILES_REPO,
    pull_reference_distributions,
    push_catalog_scoring_flags,
    push_ld_proxy_table,
    push_reference_audit_sidecars,
    push_chip_coverage,
    push_reference_allele_universe,
    push_reference_distributions,
    distributions_by_sex_filename,
    reference_allele_universe_filename,
)
from just_prs.sample_scores.publish import (
    compact_public_sample_runtime,
    is_publication_allowed,
    score_public_sample_catalog,
)
from just_prs.sample_scores.store import sample_scores_dir
from just_prs.ld_proxy import (
    _ld_hard_memory_limit,
    _ld_memory_limit_bytes,
    build_ld_proxy_batch,
    build_ld_proxy_over_universe,
    ld_proxy_dir,
    ld_proxy_table_path,
    merge_ld_proxy_tables,
)
from just_prs.reference import (
    DEFAULT_PANEL,
    REFERENCE_FASTA,
    REFERENCE_PANELS,
    REFERENCE_PANEL_URL,
    _find_reference_panel_file,
    compute_reference_prs_batch,
    download_reference_fasta,
    download_reference_panel,
    enrich_distributions,
    reference_distribution_audit_issues,
    reference_fasta_path,
    reference_panel_dir,
)
from just_prs.reference_allele import resolve_reference_alleles
from just_prs.reference_publish import collect_matched_rows, provenance_coverage
from prs_pipeline.fingerprint import fingerprint_http_resource
from prs_pipeline.resources import CacheDirResource, HuggingFaceResource
from prs_pipeline.runtime import resource_tracker


def _no_cache() -> bool:
    """Return True if PRS_PIPELINE_NO_CACHE is set (user passed --no-cache)."""
    return os.environ.get("PRS_PIPELINE_NO_CACHE", "").strip().lower() in {"1", "true", "yes"}


def _pipeline_genome_build() -> str:
    """Genome build the universe lineage targets (``PRS_PIPELINE_GENOME_BUILD``).

    Defaults to ``GRCh38``. The reference-allele-universe build script sets this
    to ``GRCh37`` to produce the GRCh37 universe + scoring parquets without code
    edits (see docs/grch37-universe-build.md).
    """
    return os.environ.get("PRS_PIPELINE_GENOME_BUILD", "GRCh38").strip() or "GRCh38"


# ---------------------------------------------------------------------------
# Source assets — external data that Dagster observes but does not create
# ---------------------------------------------------------------------------

ebi_pgs_catalog_reference_panel = SourceAsset(
    key="ebi_pgs_catalog_reference_panel",
    group_name="external",
    description=(
        "PGS Catalog 1000 Genomes reference panel (pgsc_1000G_v1.tar.zst, ~7 GB) "
        "hosted on the EBI PGS Catalog FTP server. "
        "Contains binary genotype files (.pgen/.pvar/.psam) for 2,504 individuals "
        "across 5 superpopulations (AFR, AMR, EAS, EUR, SAS). "
        "This is the baseline population panel against which all PRS scores are computed."
    ),
    metadata={"url": REFERENCE_PANEL_URL},
)

ebi_pgs_catalog_scoring_files = SourceAsset(
    key="ebi_pgs_catalog_scoring_files",
    group_name="external",
    description=(
        "PGS Catalog scoring files and metadata hosted on the EBI PGS Catalog FTP server "
        "(https://www.pgscatalog.org). "
        "Includes harmonised scoring files for all 5,000+ published Polygenic Scores "
        "(variant weights mapped to GRCh37/GRCh38), plus metadata CSVs describing "
        "each score's trait, development method, and validation performance."
    ),
    metadata={"url": PGS_FTP_BASE},
)

illumina_gsa_manifest = SourceAsset(
    key="illumina_gsa_manifest",
    group_name="external",
    description=(
        "Illumina Global Screening Array v3.0 manifests (A2 = GRCh38, A1 = GRCh37 "
        "coordinates; ~67 MB zip, ~648K typed markers each). The GSA is the platform "
        "underlying 23andMe v5 and AncestryDNA v2 consumer genotyping chips. Used to "
        "compute, per PGS score, how many variants are directly typed on the array vs "
        "require imputation. Chip coverage uses the GRCh38 (A2) manifest so it "
        "intersects the harmonized GRCh38 scoring files without liftover."
    ),
    metadata={"url": CHIPS_BY_ID["gsa_v3"]["manifests"]["GRCh38"]},
)

ensembl_grch38_fasta = SourceAsset(
    key="ensembl_grch38_fasta",
    group_name="external",
    description=(
        "Ensembl GRCh38 primary-assembly FASTA (~900 MB gzip / ~3 GB uncompressed). "
        "Universal reference-base source for the reference-allele FASTA tier. Touched "
        "ONLY by the reference_allele_universe precompute (faidx), never at runtime. "
        "Unprefixed contigs (1..22, X, Y, MT) match this package's normalized coords."
    ),
    metadata={"url": REFERENCE_FASTA["GRCh38"]["url"]},
)

ols4_ontology = SourceAsset(
    key="ols4_ontology",
    group_name="external",
    description="OLS4 public term API used to enrich catalog trait IDs with labels, definitions, synonyms, aliases, and ICD-10 xrefs.",
    metadata={"url": "https://www.ebi.ac.uk/ols4/api/terms"},
)

europe_pmc = SourceAsset(
    key="europe_pmc",
    group_name="external",
    description="Europe PMC public search API for citation metadata and license-gated abstracts.",
    metadata={"url": "https://www.ebi.ac.uk/europepmc/webservices/rest/search"},
)

uspstf_public_recommendations = SourceAsset(
    key="uspstf_public_recommendations",
    group_name="external",
    description="USPSTF public recommendation pages (grade, title, URL). Login/API-approval feeds are not used.",
    metadata={"url": "https://www.uspreventiveservicestaskforce.org/uspstf/recommendation-topics"},
)

clingen_actionability = SourceAsset(
    key="clingen_actionability",
    group_name="external",
    description="ClinGen Clinical Actionability public summaries (CC-BY-4.0). Condition/genetic context, not automatic PRS actionability.",
    metadata={"url": "https://actionability.clinicalgenome.org/"},
)

who_cdc_public_guidance = SourceAsset(
    key="who_cdc_public_guidance",
    group_name="external",
    description="WHO fact sheets and CDC public-domain pages used as obtainable public artifacts.",
    metadata={"url": "https://www.who.int/news-room/fact-sheets"},
)

nice_public_guidance = SourceAsset(
    key="nice_public_guidance",
    group_name="external",
    description="NICE public guidance pages (ID, title, URL). No syndication licence and no AI-use carve-out.",
    metadata={"url": "https://www.nice.org.uk/guidance"},
)

hf_prs_sample_scores_repo = SourceAsset(
    key="hf_prs_sample_scores_repo",
    group_name="external",
    description=(
        "Hugging Face dataset just-dna-seq/prs-sample-scores. Visualization only; "
        "the integration job stages a pinned revision and must not list this in deps."
    ),
    metadata={"url": "https://huggingface.co/datasets/just-dna-seq/prs-sample-scores"},
)

hf_pgs_catalog_repo = SourceAsset(
    key="hf_pgs_catalog_repo",
    group_name="external",
    description=(
        "Hugging Face dataset just-dna-seq/pgs-catalog. Visualization only; "
        "integration stages a pinned revision and must not list this in deps."
    ),
    metadata={"url": "https://huggingface.co/datasets/just-dna-seq/pgs-catalog"},
)

hf_prs_percentiles_repo = SourceAsset(
    key="hf_prs_percentiles_repo",
    group_name="external",
    description=(
        "Hugging Face dataset just-dna-seq/prs-percentiles. Visualization only; "
        "integration stages a pinned revision and must not list this in deps."
    ),
    metadata={"url": "https://huggingface.co/datasets/just-dna-seq/prs-percentiles"},
)


@asset(
    group_name="download",
    description=(
        "Computes a stable fingerprint for the remote reference panel tarball "
        "from HTTP metadata (ETag / Last-Modified / Content-Length). "
        "Downstream assets depend on this fingerprint for freshness checks "
        "without depending directly on SourceAssets."
    ),
)
def ebi_reference_panel_fingerprint(context: AssetExecutionContext) -> Output[str]:
    """Fingerprint the remote reference panel artifact for dependency tracking."""
    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    panel_url = REFERENCE_PANELS[panel]["url"]
    fingerprint, metadata = fingerprint_http_resource(panel_url)
    context.add_output_metadata({"panel": panel, **metadata})
    return Output(fingerprint)


@asset(
    group_name="download",
    description=(
        "Computes a fingerprint for the remote PGS scoring manifest "
        "(pgs_scores_list.txt) using HTTP metadata plus body SHA256. "
        "Used as a freshness dependency for metadata/scoring assets."
    ),
)
def ebi_scoring_files_fingerprint(context: AssetExecutionContext) -> Output[str]:
    """Fingerprint the remote scoring index for downstream freshness dependencies."""
    fingerprint, metadata = fingerprint_http_resource(PGS_SCORES_LIST_URL, include_body_hash=True)
    context.add_output_metadata(metadata)
    return Output(fingerprint)

# ---------------------------------------------------------------------------
# Download asset — bulk-fetch all scoring .txt.gz files from EBI FTP
# ---------------------------------------------------------------------------

@asset(
    group_name="download",
    deps=[AssetDep("ebi_scoring_files_fingerprint")],
    description=(
        "Bulk-downloads all harmonized PGS scoring files (.txt.gz) from the "
        "EBI FTP server into the local cache. Uses direct HTTPS URLs (no REST "
        "API calls) with concurrent connections. Files that already exist on "
        "disk are skipped. The reference_scores asset depends on this to "
        "ensure all scoring files are available before computation begins."
    ),
)
def scoring_files(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[int]:
    """Download all PGS scoring .txt.gz files from EBI FTP."""
    cache_dir = cache_dir_resource.get_path()
    scores_dir = cache_dir / "scores"
    genome_build = _pipeline_genome_build()

    context.log.info("Fetching PGS ID list from EBI FTP...")
    pgs_ids = list_all_pgs_ids()
    context.log.info(f"Found {len(pgs_ids)} PGS IDs. Starting bulk download to {scores_dir}")

    def _dagster_progress(payload: dict[str, int]) -> None:
        completed = payload.get("completed", 0)
        total = payload.get("total", 0)
        downloaded = payload.get("downloaded", 0)
        cached = payload.get("cached", 0)
        parquet_cached = payload.get("parquet_cached", 0)
        failed = payload.get("failed", 0)
        percent = (completed / total * 100) if total > 0 else 0
        context.log.info(
            f"Download progress: {completed}/{total} ({percent:.1f}%), "
            f"downloaded={downloaded}, cached={cached}, parquet_cached={parquet_cached}, failed={failed}"
        )

    with resource_tracker("scoring_files", context=context):
        result = bulk_download_scoring_files(
            pgs_ids=pgs_ids,
            output_dir=scores_dir,
            genome_build=genome_build,
            progress_callback=_dagster_progress,
        )

    context.log.info(
        f"Bulk download complete: {result.downloaded} downloaded, "
        f"{result.cached} cached, {result.parquet_cached} parquet_cached, "
        f"{result.failed} failed (out of {result.total} total)."
    )
    if result.failed_ids:
        context.log.warning(
            f"Failed to download {result.failed} scoring files: "
            f"{result.failed_ids[:20]}{'...' if result.failed > 20 else ''}"
        )

    n_ok = result.total - result.failed
    coverage_ratio = n_ok / result.total if result.total > 0 else 0.0
    context.add_output_metadata({
        "n_total": result.total,
        "n_ok": n_ok,
        "n_failed": result.failed,
        "n_cached": result.cached + result.parquet_cached,
        "coverage_ratio": round(coverage_ratio, 4),
        "downloaded": result.downloaded,
        "cached": result.cached,
        "parquet_cached": result.parquet_cached,
        "scores_dir": str(scores_dir),
        "genome_build": genome_build,
    })
    return Output(n_ok)


# ---------------------------------------------------------------------------
# Compute asset — convert scoring .txt.gz files to parquet caches
# ---------------------------------------------------------------------------

@asset(
    group_name="compute",
    deps=[AssetDep("scoring_files")],
    description=(
        "Drains any legacy PGS scoring .txt.gz into parquet caches with "
        "spec-driven schema overrides and zstd-9 compression, discarding each "
        ".txt.gz once its parquet is verified readable. "
        "The scores cache holds parquet only: keeping both formats costs ~124 GB "
        "for a two-build catalog and buys ~7% of compression. "
        "scoring_files already converts inline, so in the steady state this asset "
        "finds nothing and acts as a verifier. "
        "Failures are tracked per-file without aborting the loop and written "
        "to a conversion_failures.parquet report for post-hoc error analysis. "
        "The reference_scores asset depends on this to ensure all scoring "
        "files are available as parquet before batch computation begins."
    ),
)
def scoring_files_parquet(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[int]:
    """Convert any remaining scoring .txt.gz to parquet and discard the gz."""
    import datetime

    from eliot import log_message as _log

    from just_prs.scoring import _scoring_parquet_cache_path, parse_scoring_file, record_scoring_source_by_name

    cache_dir = cache_dir_resource.get_path()
    scores_dir = cache_dir / "scores"

    gz_files = sorted(scores_dir.glob("*_hmPOS_*.txt.gz"))
    total = len(gz_files)
    context.log.info(f"Found {total} scoring .txt.gz files in {scores_dir}")

    converted = 0
    already_cached = 0
    failed = 0
    deleted_gz_count = 0
    total_gz_bytes = 0
    total_parquet_bytes = 0
    failures: list[dict[str, str]] = []
    progress_every = max(total // 20, 50)
    
    import time
    last_log_time = time.monotonic()

    force = _no_cache()
    if force:
        context.log.info("NO-CACHE: will re-parse all .txt.gz files even if parquet cache exists.")

    with resource_tracker("scoring_files_parquet", context=context):
        for i, gz_path in enumerate(gz_files):
            pgs_id = gz_path.name.split("_hmPOS_")[0] if "_hmPOS_" in gz_path.name else gz_path.stem
            parquet_path = _scoring_parquet_cache_path(gz_path)
            gz_size = gz_path.stat().st_size
            total_gz_bytes += gz_size

            if gz_size == 0:
                failures.append({
                    "pgs_id": pgs_id,
                    "gz_path": str(gz_path),
                    "error": f"Scoring file {gz_path} is 0 bytes (corrupt download)",
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                })
                failed += 1
                gz_path.unlink()
                continue

            use_existing_cache = False
            if parquet_path.exists() and not force:
                try:
                    pl.scan_parquet(parquet_path).collect_schema()
                    use_existing_cache = True
                except Exception as exc:
                    _log(
                        message_type="scoring:parquet_cache_corrupt",
                        pgs_id=pgs_id,
                        parquet_path=str(parquet_path),
                        error=str(exc),
                    )
                    parquet_path.unlink(missing_ok=True)

            if use_existing_cache:
                already_cached += 1
                total_parquet_bytes += parquet_path.stat().st_size
                gz_path.unlink(missing_ok=True)
                deleted_gz_count += 1
            else:
                try:
                    lf = parse_scoring_file(gz_path)
                    row_count = lf.select(pl.len()).collect().item()

                    if not parquet_path.exists() or row_count == 0:
                        raise RuntimeError(
                            f"Parquet not created or empty after parse (rows={row_count})"
                        )
                    total_parquet_bytes += parquet_path.stat().st_size
                    converted += 1

                    # Parquet verified: the gz is redundant.  Keeping it would
                    # double the catalog on disk (~124 GB for two builds).
                    # Its checksum is kept first, in the source record (#17).
                    record_scoring_source_by_name(gz_path, parquet_path)
                    gz_path.unlink(missing_ok=True)
                    deleted_gz_count += 1
                except Exception as exc:
                    failed += 1
                    failures.append({
                        "pgs_id": pgs_id,
                        "gz_path": str(gz_path),
                        "error": str(exc),
                        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    })
                    _log(
                        message_type="scoring:parquet_conversion_failed",
                        pgs_id=pgs_id,
                        error=str(exc),
                    )

            current_time = time.monotonic()
            should_log = ((i + 1) % progress_every == 0) or (current_time - last_log_time > 15.0) or ((i + 1) == total)
            
            if should_log:
                last_log_time = current_time
                context.log.info(
                    f"Parquet conversion: {i + 1}/{total} "
                    f"(converted={converted}, cached={already_cached}, failed={failed}, "
                    f"deleted_gz={deleted_gz_count})"
                )

    failure_report_path = ""
    if failures:
        failure_df = pl.DataFrame(failures)
        report_path = scores_dir / "conversion_failures.parquet"
        failure_df.write_parquet(report_path)
        failure_report_path = str(report_path)
        context.log.warning(
            f"{failed} conversions failed. Report: {report_path}"
        )

    n_ok = converted + already_cached
    coverage_ratio = n_ok / total if total > 0 else 0.0
    context.add_output_metadata({
        "n_total": total,
        "n_ok": n_ok,
        "n_failed": failed,
        "n_cached": already_cached,
        "coverage_ratio": round(coverage_ratio, 4),
        "converted": converted,
        "deleted_gz_files": deleted_gz_count,
        "reclaimed_gz_bytes": total_gz_bytes,
        "failure_report_path": failure_report_path,
        "total_gz_bytes": total_gz_bytes,
        "total_parquet_bytes": total_parquet_bytes,
        "compression_ratio": round(total_parquet_bytes / max(total_gz_bytes, 1), 3),
        "scores_dir": str(scores_dir),
    })
    return Output(n_ok)


# ---------------------------------------------------------------------------
# Compute asset — consumer-chip coverage of scoring files
# ---------------------------------------------------------------------------

@asset(
    group_name="compute",
    deps=[AssetDep("scoring_files_parquet")],
    description=(
        "Computes, per PGS score and per consumer genotyping chip (Illumina GSA "
        "v3 = 23andMe v5 / AncestryDNA v2 platform), how many of the score's "
        "variants are directly typed on the array vs require imputation. "
        "Intersects the GRCh38 GSA manifest positions against the GRCh38 "
        "harmonized scoring parquets (the same hm_chr/hm_pos used by compute_prs). "
        "Output chip_coverage.parquet lets the UI label each PRS 'array-ready' or "
        "'imputation-required' for a given chip before a user even uploads data."
    ),
)
def chip_coverage(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[pl.DataFrame]:
    """Compute per-PGS, per-chip direct-typing coverage and cache the parquet."""
    cache_dir = cache_dir_resource.get_path()
    scores_dir = cache_dir / "scores"
    coverage_dir = cache_dir / "percentiles"
    coverage_dir.mkdir(parents=True, exist_ok=True)
    out_path = coverage_dir / "chip_coverage.parquet"

    def _progress(payload: dict[str, int]) -> None:
        context.log.info(
            f"Chip coverage: chip {payload['chip_index'] + 1}/{payload['n_chips']}, "
            f"{payload['completed']}/{payload['total']} scores"
        )

    with resource_tracker("chip_coverage", context=context):
        df = compute_chip_coverage(
            scores_dir=scores_dir,
            cache_dir=cache_dir,
            chips=CHIPS,
            progress_callback=_progress,
        )
        df.write_parquet(out_path)

    n_scores = df["pgs_id"].n_unique() if df.height > 0 else 0
    # Per-chip summary: how many scores are array-ready (array_ready bool) vs need imputation.
    array_ready_by_chip: dict[str, int] = {}
    for chip in df["chip"].unique().to_list() if df.height > 0 else []:
        chip_df = df.filter(pl.col("chip") == chip)
        array_ready_by_chip[chip] = int(chip_df.filter(pl.col("array_ready")).height)

    context.add_output_metadata({
        "n_rows": df.height,
        "n_scores": n_scores,
        "n_chips": len(CHIPS),
        "chips": ", ".join(c["chip"] for c in CHIPS),
        "median_coverage_ratio": round(float(df["coverage_ratio"].median()), 4) if df.height > 0 else 0.0,
        "array_ready_by_chip": str(array_ready_by_chip),
        "n_array_ready_total": int(df.filter(pl.col("array_ready")).height) if df.height > 0 else 0,
        "coverage_path": str(out_path),
    })
    return Output(df)


# ---------------------------------------------------------------------------
# Upload asset — publish chip coverage to HuggingFace
# ---------------------------------------------------------------------------

@asset(
    group_name="upload",
    deps=[AssetDep("chip_coverage")],
    description=(
        "Uploads chip_coverage.parquet to the HuggingFace dataset "
        "just-dna-seq/prs-percentiles. Published so the just-prs UI can label, per "
        "consumer chip, which PRS models are usable on raw array data without "
        "imputation. Named after the destination per lineage convention. "
        "Reads the parquet from cache (never via AssetIn pickle)."
    ),
)
def hf_chip_coverage(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Publish the chip coverage parquet to HuggingFace."""
    repo_id = hf_resource.percentiles_repo
    token = hf_resource.get_token()
    cache_dir = cache_dir_resource.get_path()
    parquet_path = cache_dir / "percentiles" / "chip_coverage.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"chip_coverage.parquet missing at {parquet_path}. "
            "Materialize chip_coverage first."
        )
    coverage = pl.read_parquet(parquet_path)

    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    if test_spec:
        context.log.info("TEST MODE: skipping HuggingFace push of chip_coverage.parquet.")
        context.add_output_metadata({
            "test_mode": True, "hf_push_skipped": True,
            "coverage_path": str(parquet_path), "n_rows": coverage.height,
        })
        return Output(str(parquet_path))

    with resource_tracker("hf_chip_coverage", context=context):
        push_chip_coverage(parquet_path=parquet_path, repo_id=repo_id, token=token)

    url = f"https://huggingface.co/datasets/{repo_id}"
    context.log.info(f"Pushed chip_coverage.parquet to {url}")
    context.add_output_metadata({
        "repo_id": repo_id, "url": url,
        "coverage_path": str(parquet_path),
        "n_rows": coverage.height,
        "n_scores": coverage["pgs_id"].n_unique() if coverage.height > 0 else 0,
    })
    return Output(url)


# ---------------------------------------------------------------------------
# Reference-allele universe — precompute REF at catalog scoring positions
# ---------------------------------------------------------------------------

def _scoring_parquet_coverage(
    scores_dir: Path, genome_build: str, catalog_ids: list[str]
) -> tuple[int, int, float, list[str]]:
    """Coverage of the catalog by cached ``*_hmPOS_{build}.parquet`` scoring files.

    Returns ``(n_present, n_catalog, coverage_ratio, missing_ids)`` where coverage
    is over the EBI catalog id set. The reference-allele universe is built only from
    the parquets present on disk, so a download/convert gap silently shrinks it —
    this is the completeness signal used to gate publishing (robustness guarantee #4).
    """
    present = {
        p.name.split("_hmPOS_")[0]
        for p in scores_dir.glob(f"*_hmPOS_{genome_build}.parquet")
    }
    catalog = set(catalog_ids)
    n_catalog = len(catalog)
    missing = sorted(catalog - present)
    n_present = n_catalog - len(missing)
    coverage = (n_present / n_catalog) if n_catalog else 0.0
    return n_present, n_catalog, coverage, missing


def _ref_resolution_targets(
    scores_dir: Path,
    genome_build: str = "GRCh38",
    log: "Callable[[str], None] | None" = None,
) -> pl.DataFrame:
    """Union of scoring positions that need reference-allele resolution.

    Iterates every cached ``*_hmPOS_{build}.parquet`` (the chip_coverage pattern)
    and returns unique ``(chrom, pos)`` where ``reference_allele`` is missing in at
    least one record, with a conservative ``snv_only`` flag (True only when
    effect/other alleles are single-base across every record at that position).

    Memory-safe for the full catalog. Two structural choices keep it bounded:

    1. Each file is filtered to its ``ref_missing`` positions **before** writing a
       temp part. The target set is exactly "positions lacking a reference allele in
       ≥1 file", so ref-present rows are never needed; ``snv_only`` is taken over the
       ref-missing occurrences (the only ones the runtime ever fills), which is the
       precise gate. Files with a fully populated ``reference_allele`` contribute
       nothing. This shrinks the streamed input from "all catalog positions" (~10⁹
       rows) to just the genuinely-unresolved positions.
    2. The cross-file union runs in DuckDB with disk spill and is written straight to
       a parquet via ``COPY`` — never materialised through ``.pl()`` (a huge Arrow
       result + the aggregate state together is what OOM'd even at a 20 GB cap).
    """
    import shutil

    from just_prs.reference import _resolve_duckdb_memory_limit

    _log = log or (lambda _m: None)
    files = sorted(scores_dir.glob(f"*_hmPOS_{genome_build}.parquet"))
    cache_root = scores_dir.parent
    # Build-namespaced scratch: a stopped/interrupted run leaves a _DONE marker +
    # parts behind, and these are reused on the next run. Without the {build} suffix
    # a GRCh38 run's parts would be reused by a subsequent GRCh37 run (skipping
    # Phase 1), producing a GRCh37 universe filled with GRCh38 coordinates.
    parts_dir = cache_root / f"_ref_targets_parts_{genome_build}"  # on the cache volume, never /tmp
    done_marker = parts_dir / "_DONE"
    by_chrom = cache_root / f"_ref_targets_bychrom_{genome_build}"
    result_dir = cache_root / f"_ref_targets_result_{genome_build}"
    spill_dir = parts_dir / "duckdb_spill"

    # --- Phase 1: stream each file's positions to a part (resumable) ----------
    # ``reference_allele`` is absent across the catalog (files carry other_allele),
    # so ref_missing is true everywhere → every position is a target; the filter is
    # a correct no-op here and still excludes ref-present rows where the column does
    # exist. Guarded by a _DONE marker so a failed aggregation never re-streams the
    # whole catalog (~2e9 rows across 5,385 files).
    if not done_marker.exists():
        if parts_dir.exists():
            shutil.rmtree(parts_dir)
        parts_dir.mkdir(parents=True, exist_ok=True)
        n_files = len(files)
        progress_every = max(n_files // 20, 50)
        n_parts = 0
        _log(f"ref-target Phase 1: scanning {n_files} {genome_build} scoring files for unresolved positions")
        for idx, parquet_path in enumerate(files):
            schema = pl.scan_parquet(parquet_path).collect_schema().names()
            if "hm_chr" in schema and "hm_pos" in schema:
                chr_col, pos_col = "hm_chr", "hm_pos"
            elif "chr_name" in schema and "chr_position" in schema:
                chr_col, pos_col = "chr_name", "chr_position"
            else:
                continue
            ea = pl.col("effect_allele").cast(pl.Utf8) if "effect_allele" in schema else pl.lit(None, dtype=pl.Utf8)
            oa = pl.col("other_allele").cast(pl.Utf8) if "other_allele" in schema else pl.lit(None, dtype=pl.Utf8)
            ra = pl.col("reference_allele").cast(pl.Utf8) if "reference_allele" in schema else pl.lit(None, dtype=pl.Utf8)
            frame = (
                pl.scan_parquet(parquet_path)
                .select(
                    pl.col(chr_col).cast(pl.Utf8).str.replace("(?i)^chr", "").alias("chrom"),
                    pl.col(pos_col).cast(pl.Int64).alias("pos"),
                    (
                        (ea.str.len_chars() == 1).fill_null(False)
                        & (oa.is_null() | (oa.str.len_chars() == 1))
                    ).alias("snv_only"),
                    (ra.is_null() | (ra.str.len_chars() == 0)).alias("ref_missing"),
                )
                .filter(pl.col("pos").is_not_null() & (pl.col("pos") > 0))
                .filter(pl.col("ref_missing"))
                .group_by("chrom", "pos")
                .agg(pl.col("snv_only").min().alias("snv_only"))
                .collect()
            )
            if frame.height:
                frame.write_parquet(parts_dir / f"{parquet_path.stem}.parquet")
                n_parts += 1
            if (idx + 1) % progress_every == 0 or (idx + 1) == n_files:
                _log(f"ref-target Phase 1: {idx + 1}/{n_files} files scanned ({n_parts} parts written)")
        done_marker.write_text("ok")

    part_files = list(parts_dir.glob("*.parquet"))
    if not part_files:
        shutil.rmtree(parts_dir, ignore_errors=True)
        return pl.DataFrame(schema={"chrom": pl.Utf8, "pos": pl.Int64, "snv_only": pl.Boolean})

    # --- Phase 2+3: per-chromosome union (bounds each GROUP BY to one chrom) ---
    # The catalog-wide distinct-position set is ~10^8 rows; a single hash aggregate
    # OOMs (DuckDB builds per-thread partial tables). Repartitioning by chromosome
    # (a streaming, low-memory routing) then aggregating each chromosome separately
    # keeps every GROUP BY bounded to one chromosome's positions.
    import duckdb

    for d in (by_chrom, result_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    spill_dir.mkdir(exist_ok=True)

    con = duckdb.connect(config={"memory_limit": _resolve_duckdb_memory_limit()})
    try:
        con.execute("SET arrow_large_buffer_size = true")
        con.execute(f"SET temp_directory = '{spill_dir}'")
        con.execute("SET preserve_insertion_order = false")
        con.execute("SET threads = 4")
        # Phase 2: repartition by chromosome (streaming; chrom encoded in the path).
        _log(f"ref-target Phase 2: repartitioning {len(part_files)} parts by chromosome")
        con.execute(
            f"""
            COPY (SELECT chrom, pos, snv_only FROM read_parquet('{parts_dir}/*.parquet'))
            TO '{by_chrom}' (FORMAT PARQUET, PARTITION_BY (chrom), OVERWRITE_OR_IGNORE)
            """
        )
        # Phase 3: aggregate each chromosome partition independently.
        chrom_dirs = sorted(by_chrom.glob("chrom=*"))
        _log(f"ref-target Phase 3: aggregating {len(chrom_dirs)} chromosomes")
        for ci, cdir in enumerate(chrom_dirs):
            cval = cdir.name.split("=", 1)[1].replace("'", "''")
            con.execute(
                f"""
                COPY (
                    SELECT '{cval}' AS chrom, pos, bool_and(snv_only) AS snv_only
                    FROM read_parquet('{cdir}/*.parquet')
                    GROUP BY pos
                ) TO '{result_dir}/chrom_{cval}.parquet' (FORMAT PARQUET)
                """
            )
            _log(f"ref-target Phase 3: {ci + 1}/{len(chrom_dirs)} chromosomes aggregated (chr{cval})")
    finally:
        con.close()

    out = pl.read_parquet(f"{result_dir}/*.parquet")
    # Success — clean all scratch.
    for d in (parts_dir, by_chrom, result_dir):
        shutil.rmtree(d, ignore_errors=True)
    return out


@asset(
    group_name="download",
    description=(
        "Downloads + decompresses the Ensembl GRCh38 primary-assembly FASTA and "
        "builds its faidx (~3 GB uncompressed). Precompute-only input for the "
        "reference-allele FASTA tier; never read at runtime. Skips if already cached."
    ),
)
def reference_fasta(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[Path]:
    """Download the Ensembl primary-assembly FASTA and ensure its faidx exists."""
    cache_dir = cache_dir_resource.get_path()
    build = _pipeline_genome_build()
    with resource_tracker("reference_fasta", context=context):
        fa = download_reference_fasta(build, cache_dir=cache_dir, overwrite=_no_cache())
    context.add_output_metadata({
        "path": str(fa),
        "size_mb": round(fa.stat().st_size / 1e6, 1),
        "genome_build": build,
        "source_url": REFERENCE_FASTA[build]["url"],
    })
    return Output(fa)


@asset(
    group_name="compute",
    deps=[
        AssetDep("scoring_files_parquet"),
        AssetDep("reference_panel"),
        AssetDep("reference_fasta"),
    ],
    description=(
        "Precomputes the reference base at every catalog scoring position that is "
        "missing a reference_allele. Panel tier (reference-panel .pvar REF, free, "
        "indel-correct) then FASTA tier (single-base SNV faidx). Writes "
        "percentiles/reference_allele_universe.parquet — a small "
        "(genome_build, chrom, pos, ref, ref_source) table consumed at runtime to "
        "dissolve variants_unscorable_absent on WGS inputs."
    ),
)
def reference_allele_universe(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[pl.DataFrame]:
    """Build and cache the catalog-wide reference-allele universe parquet."""
    from just_prs.hf import reference_allele_universe_filename

    cache_dir = cache_dir_resource.get_path()
    build = _pipeline_genome_build()
    scores_dir = cache_dir / "scores"
    out_dir = cache_dir / "percentiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / reference_allele_universe_filename(build)
    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    ref_dir = reference_panel_dir(cache_dir, panel=panel)
    pvar_zst = _find_reference_panel_file(ref_dir, build, ".pvar.zst")
    fasta = reference_fasta_path(build, cache_dir)

    # Completeness signal: the universe is built only from scoring parquets present
    # on disk, so a download/convert gap silently shrinks it. Log coverage vs the
    # EBI catalog and warn below the floor (the build script enforces the hard
    # publish gate). Guarded so an offline catalog-list fetch can't fail the build.
    min_coverage = float(os.environ.get("PRS_PIPELINE_MIN_COVERAGE", "0.90"))
    n_present = n_catalog = 0
    scoring_coverage = 1.0
    n_missing = 0
    try:
        n_present, n_catalog, scoring_coverage, missing = _scoring_parquet_coverage(
            scores_dir, build, list_all_pgs_ids()
        )
        n_missing = len(missing)
        if scoring_coverage < min_coverage:
            context.log.warning(
                f"Scoring-parquet coverage {scoring_coverage:.4f} "
                f"({n_present}/{n_catalog}) is below the {min_coverage} floor for "
                f"build {build}; {n_missing} scores missing (e.g. {missing[:10]}). "
                f"The universe will be SHORT — the build script refuses --push below the floor."
            )
    except Exception as exc:  # offline / catalog-list fetch failed — don't block the build
        context.log.warning(f"Could not compute scoring-parquet coverage: {exc}")

    with resource_tracker("reference_allele_universe", context=context):
        targets = _ref_resolution_targets(scores_dir, build, log=context.log.info)
        context.log.info(
            f"{targets.height} catalog positions need reference-allele resolution; "
            f"resolving REF (panel .pvar tier → FASTA SNV tier) — this step runs silently"
        )
        result = resolve_reference_alleles(
            targets,
            build,
            panel_pvar_path=pvar_zst,
            fasta_path=fasta,
        )
        context.log.info(
            f"reference-allele resolution complete: {result.height} rows; writing {out_path.name}"
        )
        result.write_parquet(out_path)

    by_source = dict(
        zip(*result.group_by("ref_source").len().to_dict(as_series=False).values())
    ) if result.height else {}
    n_total = result.height
    n_resolved = n_total - int(by_source.get("unresolved", 0))
    context.add_output_metadata({
        "genome_build": build,
        "n_positions": n_total,
        "n_panel": int(by_source.get("panel", 0)),
        "n_fasta": int(by_source.get("fasta", 0)),
        "n_unresolved": int(by_source.get("unresolved", 0)),
        "resolved_ratio": round(n_resolved / n_total, 4) if n_total else 0.0,
        "n_scoring_files": n_present,
        "n_catalog_total": n_catalog,
        "scoring_coverage_ratio": round(scoring_coverage, 4),
        "n_scoring_missing": n_missing,
        "universe_path": str(out_path),
    })
    return Output(result)


@asset(
    group_name="upload",
    deps=[AssetDep("reference_allele_universe")],
    description=(
        "Uploads reference_allele_universe.parquet to the HuggingFace dataset "
        "just-dna-seq/pgs-catalog (data/reference/). Published so the just-prs "
        "runtime can fill missing reference alleles from a small parquet instead of "
        "shipping the 3 GB genome. Named after the destination per lineage convention. "
        "Reads the parquet from cache (never via AssetIn pickle)."
    ),
)
def hf_reference_allele_universe(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Publish the reference-allele universe parquet to HuggingFace."""
    from just_prs.hf import reference_allele_universe_filename

    repo_id = hf_resource.catalog_repo
    token = hf_resource.get_token()
    build = _pipeline_genome_build()
    filename = reference_allele_universe_filename(build)
    parquet_path = cache_dir_resource.get_path() / "percentiles" / filename
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"{filename} missing at {parquet_path}. "
            "Materialize reference_allele_universe first."
        )
    n_rows = pl.scan_parquet(parquet_path).select(pl.len()).collect().item()

    if os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip():
        context.log.info(f"TEST MODE: skipping HuggingFace push of {filename}.")
        context.add_output_metadata({
            "test_mode": True, "hf_push_skipped": True, "genome_build": build,
            "universe_path": str(parquet_path), "n_rows": n_rows,
        })
        return Output(str(parquet_path))

    with resource_tracker("hf_reference_allele_universe", context=context):
        push_reference_allele_universe(
            parquet_path=parquet_path, repo_id=repo_id, token=token, genome_build=build
        )

    url = f"https://huggingface.co/datasets/{repo_id}"
    context.log.info(f"Pushed {filename} to {url}")
    context.add_output_metadata({
        "repo_id": repo_id, "url": url, "genome_build": build,
        "universe_path": str(parquet_path), "n_rows": n_rows,
    })
    return Output(url)


@asset(
    group_name="compute",
    deps=[AssetDep("scoring_files_parquet"), AssetDep("reference_panel")],
    description=(
        "Decides, once per scoring row, which SNV rows are given on the reverse strand "
        "(issue #16): the 1000G panel's SNV site holds the complement of the effect "
        "allele and not the allele itself, the site is neither palindromic nor "
        "multi-allelic, and a one-base author other_allele agrees (just_prs.strand). "
        "Streams every cached scoring parquet of the build against the panel's site "
        "alleles and writes percentiles/strand_flips[_<build>].parquet, the table every "
        "matcher applies before matching."
    ),
)
def strand_flips(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[Path]:
    """Build the catalog-wide strand-flip table for the pipeline's genome build."""
    from just_prs.hf import strand_flips_filename
    from just_prs.reference import _pvar_parquet_cache_path, _resolve_duckdb_memory_limit, parse_pvar
    from just_prs.scoring import ensure_scoring_file
    from just_prs.strand import StrandFlipBuildStats, build_strand_flip_table

    cache_dir = cache_dir_resource.get_path()
    build = _pipeline_genome_build()
    scores_dir = cache_dir / "scores"
    out_path = cache_dir / "percentiles" / strand_flips_filename(build)
    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    pvar_zst = _find_reference_panel_file(reference_panel_dir(cache_dir, panel=panel), build, ".pvar.zst")
    pvar_parquet = _pvar_parquet_cache_path(pvar_zst)
    if not pvar_parquet.exists():
        parse_pvar(pvar_zst)
    progress_every_raw = os.environ.get("PRS_PIPELINE_PROGRESS_EVERY", "10").strip()
    progress_every = max(int(progress_every_raw), 1) if progress_every_raw else 10

    # Completeness: the table covers only the scoring parquets on disk (guarantee #4).
    min_coverage = float(os.environ.get("PRS_PIPELINE_MIN_COVERAGE", "0.90"))
    n_present = n_catalog = n_missing = 0
    scoring_coverage = 1.0
    try:
        n_present, n_catalog, scoring_coverage, missing = _scoring_parquet_coverage(
            scores_dir, build, list_all_pgs_ids()
        )
        n_missing = len(missing)
        if scoring_coverage < min_coverage:
            context.log.warning(
                f"Scoring-parquet coverage {scoring_coverage:.4f} ({n_present}/{n_catalog}) is below "
                f"the {min_coverage} floor for {build}; {n_missing} scores missing (e.g. {missing[:10]}). "
                "Their rows are not in the strand-flip table."
            )
    except Exception as exc:  # offline catalog-list fetch must not block the build
        context.log.warning(f"Could not compute scoring-parquet coverage: {exc}")

    def _build() -> StrandFlipBuildStats:
        return build_strand_flip_table(
            scores_dir,
            pvar_parquet,
            out_path,
            build,
            memory_limit=_resolve_duckdb_memory_limit(),
            progress_every=progress_every,
            log=context.log.info,
        )

    with resource_tracker("strand_flips", context=context):
        stats = _build()
        if stats.failed_ids:
            # An unreadable scoring parquet leaves its score out of the table while the
            # reference curves (which decide flips from the panel themselves) still flip
            # it: samples and curves would disagree. Re-fetch those files once (a corrupt
            # parquet is unlinked and rebuilt), rebuild, and refuse to publish a table
            # that still misses one (robustness guarantees #3 and #4).
            context.log.warning(
                f"{len(stats.failed_ids)} scoring parquets unreadable; re-fetching and rebuilding: "
                f"{stats.failed_ids[:20]}"
            )
            for pgs_id in stats.failed_ids:
                try:
                    ensure_scoring_file(pgs_id, scores_dir, build)
                except Exception as exc:
                    context.log.warning(f"{pgs_id}: re-fetch failed: {exc}")
            stats = _build()
        if stats.failed_ids:
            raise Failure(
                description=(
                    f"Strand-flip table misses {len(stats.failed_ids)} scores whose scoring "
                    f"parquets stay unreadable after a re-fetch: {stats.failed_ids[:50]}"
                ),
                metadata={"failed_ids": str(stats.failed_ids)},
            )

    n_total = stats.n_files
    context.add_output_metadata({
        "genome_build": build,
        "panel": panel,
        "n_total": n_total,
        "n_ok": stats.n_ok,
        "n_failed": stats.n_failed,
        "n_skipped": stats.n_skipped,
        "n_cached": 0,
        "coverage_ratio": round(stats.n_ok / n_total, 4) if n_total else 0.0,
        "n_rows_checked": stats.n_rows_checked,
        "n_flips": stats.n_flips,
        "n_scores_with_flips": stats.n_scores_with_flips,
        "failed_ids": str(stats.failed_ids[:50]),
        "n_scoring_files": n_present,
        "n_catalog_total": n_catalog,
        "scoring_coverage_ratio": round(scoring_coverage, 4),
        "n_scoring_missing": n_missing,
        "strand_flips_path": str(out_path),
    })
    return Output(out_path)


@asset(
    group_name="upload",
    deps=[AssetDep("strand_flips")],
    description=(
        "Uploads strand_flips[_<build>].parquet to the HuggingFace dataset "
        "just-dna-seq/pgs-catalog (data/reference/), where PRSCatalog pulls it so the "
        "sample engines flip the same rows the reference scorer flips. Named after the "
        "destination per lineage convention. Reads the parquet from cache."
    ),
)
def hf_strand_flips(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Publish the strand-flip table to HuggingFace."""
    from just_prs.hf import push_strand_flips, strand_flips_filename

    repo_id = hf_resource.catalog_repo
    token = hf_resource.get_token()
    build = _pipeline_genome_build()
    filename = strand_flips_filename(build)
    parquet_path = cache_dir_resource.get_path() / "percentiles" / filename
    if not parquet_path.exists():
        raise FileNotFoundError(f"{filename} missing at {parquet_path}. Materialize strand_flips first.")
    summary = pl.scan_parquet(parquet_path).select(
        pl.len().alias("n_rows"), pl.col("pgs_id").n_unique().alias("n_scores")
    ).collect()
    n_rows, n_scores = int(summary["n_rows"][0]), int(summary["n_scores"][0])

    if os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip():
        context.log.info(f"TEST MODE: skipping HuggingFace push of {filename}.")
        context.add_output_metadata({
            "test_mode": True, "hf_push_skipped": True, "genome_build": build,
            "strand_flips_path": str(parquet_path), "n_rows": n_rows, "n_scores": n_scores,
        })
        return Output(str(parquet_path))

    with resource_tracker("hf_strand_flips", context=context):
        push_strand_flips(parquet_path=parquet_path, repo_id=repo_id, token=token, genome_build=build)

    url = f"https://huggingface.co/datasets/{repo_id}"
    context.log.info(f"Pushed {filename} ({n_rows} rows, {n_scores} scores) to {url}")
    context.add_output_metadata({
        "repo_id": repo_id, "url": url, "genome_build": build,
        "strand_flips_path": str(parquet_path), "n_rows": n_rows, "n_scores": n_scores,
    })
    return Output(url)


@asset(
    group_name="compute",
    deps=[AssetDep("reference_panel"), AssetDep("scoring_files_parquet")],
    description=(
        "Builds panel_rows[_<build>].parquet (#24): for a scoring row at a place whose panel records "
        "have several REFs, the REF of the record the curves use; and the rows at a panel place that "
        "no record matches. Same scoring parquets and panel as the strand flips."
    ),
)
def panel_rows(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[Path]:
    """Build the catalog-wide per-row panel table for the pipeline's genome build."""
    from just_prs.panel_rows import build_panel_row_table, panel_rows_filename
    from just_prs.reference import _pvar_parquet_cache_path, _resolve_duckdb_memory_limit, parse_pvar
    from just_prs.scoring import ensure_scoring_file

    cache_dir = cache_dir_resource.get_path()
    build = _pipeline_genome_build()
    scores_dir = cache_dir / "scores"
    out_path = cache_dir / "percentiles" / panel_rows_filename(build)
    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    pvar_zst = _find_reference_panel_file(reference_panel_dir(cache_dir, panel=panel), build, ".pvar.zst")
    pvar_parquet = _pvar_parquet_cache_path(pvar_zst)
    if not pvar_parquet.exists():
        parse_pvar(pvar_zst)

    with resource_tracker("panel_rows", context=context):
        for attempt in (1, 2):
            stats = build_panel_row_table(
                scores_dir, pvar_parquet, out_path, build,
                memory_limit=_resolve_duckdb_memory_limit(), log=context.log.info,
            )
            if not stats.failed_ids or attempt == 2:
                break
            context.log.warning(f"{len(stats.failed_ids)} scoring parquets unreadable; re-fetching: {stats.failed_ids[:20]}")
            for pgs_id in stats.failed_ids:
                try:
                    ensure_scoring_file(pgs_id, scores_dir, build)
                except Exception as exc:
                    context.log.warning(f"{pgs_id}: re-fetch failed: {exc}")
        if stats.failed_ids:
            raise Failure(
                description=f"Panel-row table misses {len(stats.failed_ids)} unreadable scores: {stats.failed_ids[:50]}",
                metadata={"failed_ids": str(stats.failed_ids)},
            )
    context.add_output_metadata({
        "genome_build": build, "panel": panel, "n_total": stats.n_files, "n_ok": stats.n_ok,
        "n_failed": stats.n_failed, "n_skipped": stats.n_skipped, "n_cached": 0,
        "coverage_ratio": round(stats.n_ok / stats.n_files, 4) if stats.n_files else 0.0,
        "n_row_keys": stats.n_keys, "n_with_ref": stats.n_with_ref, "n_unmatched": stats.n_unmatched,
        "n_other_kind": stats.n_other_kind, "panel_rows_path": str(out_path),
    })
    return Output(out_path)


@asset(
    group_name="upload",
    deps=[AssetDep("panel_rows")],
    description=(
        "Uploads panel_rows[_<build>].parquet to the HuggingFace dataset just-dna-seq/pgs-catalog "
        "(data/reference/), where PRSCatalog pulls it beside the reference-allele universe."
    ),
)
def hf_panel_rows(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Publish the per-row panel table to HuggingFace."""
    from just_prs.hf import push_panel_rows
    from just_prs.panel_rows import panel_rows_filename

    build = _pipeline_genome_build()
    path = cache_dir_resource.get_path() / "percentiles" / panel_rows_filename(build)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Materialize panel_rows first.")
    metadata = {"genome_build": build, "panel_rows_path": str(path), "n_rows": pl.scan_parquet(path).select(pl.len()).collect().item()}
    if os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip():
        context.log.info(f"TEST MODE: skipping HuggingFace push of {path.name}.")
        context.add_output_metadata({**metadata, "test_mode": True, "hf_push_skipped": True})
        return Output(str(path))
    repo_id = hf_resource.catalog_repo
    with resource_tracker("hf_panel_rows", context=context):
        push_panel_rows(path, repo_id=repo_id, token=hf_resource.get_token(), genome_build=build)
    url = f"https://huggingface.co/datasets/{repo_id}"
    context.log.info(f"Pushed {path.name} ({metadata['n_rows']} rows) to {url}")
    context.add_output_metadata({**metadata, "repo_id": repo_id, "url": url})
    return Output(url)


# ---------------------------------------------------------------------------
# Download asset — fetch reference panel into local cache
# ---------------------------------------------------------------------------

@asset(
    group_name="download",
    deps=[AssetDep("ebi_reference_panel_fingerprint")],
    description=(
        "Downloads the reference panel from the EBI FTP server and extracts the "
        "binary genotype files (.pgen/.pvar/.psam) into the local cache. "
        "This only runs once — subsequent materializations skip if files already exist."
    ),
)
def reference_panel(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[Path]:
    """Download the reference panel tarball from the EBI PGS Catalog FTP and extract it."""
    cache_dir = cache_dir_resource.get_path()
    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)

    with resource_tracker("reference_panel", context=context):
        dest = download_reference_panel(cache_dir=cache_dir, panel=panel)

    context.log.info(f"Reference panel ready at: {dest}")
    context.add_output_metadata({
        "ref_dir": str(dest),
        "exists": dest.exists(),
        "panel": panel,
        "source_url": REFERENCE_PANELS[panel]["url"],
    })
    return Output(dest)


# ---------------------------------------------------------------------------
# Compute asset — batch score all PGS IDs and aggregate distributions
# ---------------------------------------------------------------------------

@asset(
    group_name="compute",
    deps=[AssetDep("reference_panel"), AssetDep("scoring_files_parquet")],
    description=(
        "Scores all PGS IDs (or a test subset) against the reference panel in a "
        "single process using pgenlib + polars. Depends on the scoring_files_parquet "
        "asset which converts all .txt.gz files to parquet first, so this asset "
        "reads pre-parsed parquet caches instead of decompressing gzip on every ID. "
        "Failures are logged and tracked but do not abort the batch. "
        "Produces per-sample scores, aggregated per-superpopulation distribution "
        "statistics, and a quality report. "
        "The distributions parquet is the input for hf_prs_percentiles. "
        "Resolves the panel path from cache (never via AssetIn/Path pickle) — "
        "the default FS IOManager cannot reliably load Output[Path] across runs."
    ),
)
def reference_scores(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[pl.DataFrame]:
    """Score all PGS IDs against the reference panel and aggregate distributions."""
    import random
    import psutil

    cache_dir = cache_dir_resource.get_path()
    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    # Reconstruct from cache — do NOT AssetIn the upstream Path (IOManager pickle
    # at data/output/dagster/storage/reference_panel is wiped across sessions).
    ref_dir = download_reference_panel(cache_dir=cache_dir, panel=panel)
    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()

    context.log.info("Fetching PGS ID list from EBI FTP...")
    all_pgs_ids = list_all_pgs_ids()
    context.log.info(f"Fetched {len(all_pgs_ids)} PGS IDs from EBI catalog.")

    if test_spec:
        if test_spec.startswith("random:"):
            n = int(test_spec.split(":", 1)[1])
            pgs_ids = sorted(random.sample(all_pgs_ids, min(n, len(all_pgs_ids))))
            context.log.info(
                f"TEST MODE: randomly selected {len(pgs_ids)} PGS IDs from {len(all_pgs_ids)} total."
            )
        else:
            requested = [s.strip() for s in test_spec.split(",") if s.strip()]
            valid = set(all_pgs_ids)
            pgs_ids = [pid for pid in requested if pid in valid]
            invalid = [pid for pid in requested if pid not in valid]
            if invalid:
                context.log.warning(f"TEST MODE: ignoring unknown PGS IDs: {invalid}")
            context.log.info(
                f"TEST MODE: using {len(pgs_ids)} specified PGS IDs (from {len(all_pgs_ids)} total)."
            )
    else:
        pgs_ids = all_pgs_ids

    is_test = bool(test_spec)
    output_subdir = "test" if is_test else None
    progress_every_raw = os.environ.get("PRS_PIPELINE_PROGRESS_EVERY", "10").strip()
    progress_every = max(int(progress_every_raw), 1) if progress_every_raw else 10
    process = psutil.Process(os.getpid())
    process.cpu_percent(interval=None)
    peak_rss_mb = process.memory_info().rss / (1024 * 1024)

    scores_dir = cache_dir / "reference_scores" / panel
    existing_cached = 0
    if scores_dir.exists():
        existing_cached = sum(1 for p in scores_dir.rglob("scores.parquet") if p.is_file())

    context.log.info(
        f"Batch scoring {len(pgs_ids)} PGS IDs against {panel} panel. "
        f"Found {existing_cached} already cached scores on disk."
    )

    def _dagster_progress(payload: dict[str, Any]) -> None:
        nonlocal peak_rss_mb
        processed = int(payload.get("processed", 0))
        total = int(payload.get("total", 0))
        if total <= 0:
            return

        rss_mb = process.memory_info().rss / (1024 * 1024)
        peak_rss_mb = max(peak_rss_mb, rss_mb)
        cpu_percent = process.cpu_percent(interval=None)
        last_status = str(payload.get("last_status", "n/a"))

        if last_status == "panel_resolved":
            panel_sec = payload.get("panel_resolve_sec", "?")
            pvar_variants = payload.get("pvar_variants", "?")
            n_samples = payload.get("n_samples", "?")
            context.log.info(
                f"Panel resolved in {panel_sec}s: "
                f"{pvar_variants} variants, {n_samples} samples. "
                f"rss={rss_mb:.1f}MB, cpu={cpu_percent:.1f}%. "
                f"Starting scoring loop for {total} PGS IDs..."
            )
            return

        percent = 100.0 * processed / total
        ok = int(payload.get("ok", 0))
        failed = int(payload.get("failed", 0))
        problematic = int(payload.get("problematic", 0))
        cached = int(payload.get("cached", 0))
        rate_per_sec = float(payload.get("rate_per_sec", 0.0))
        eta_sec = payload.get("eta_sec")
        eta_text = "unknown"
        if isinstance(eta_sec, (int, float)):
            eta_text = f"{int(eta_sec)}s"
        recent_ids: list[str] = payload.get("recent_ids", [])
        ids_text = ",".join(recent_ids) if recent_ids else str(payload.get("last_pgs_id", "n/a"))
        context.log.info(
            "Scoring progress: "
            f"{processed}/{total} ({percent:.1f}%), "
            f"ok={ok}, failed={failed}, problematic={problematic}, cached={cached}, "
            f"rate={rate_per_sec:.2f}/s, eta={eta_text}, "
            f"rss={rss_mb:.1f}MB, peak_rss={peak_rss_mb:.1f}MB, cpu={cpu_percent:.1f}%, "
            f"ids=[{ids_text}] ({last_status})"
        )

    skip_existing = not _no_cache()
    if not skip_existing:
        context.log.info("NO-CACHE: will recompute all PGS scores, ignoring cached results.")

    with resource_tracker("reference_scores", context=context):
        result = compute_reference_prs_batch(
            pgs_ids=pgs_ids,
            ref_dir=ref_dir,
            cache_dir=cache_dir,
            genome_build=_pipeline_genome_build(),
            panel=panel,
            skip_existing=skip_existing,
            output_subdir=output_subdir,
            progress_callback=_dagster_progress,
            progress_every=progress_every,
        )

    n_ok = sum(1 for o in result.outcomes if o.status == "ok")
    n_failed = sum(1 for o in result.outcomes if o.status == "failed")
    n_problematic = sum(1 for o in result.outcomes if o.status in ("low_match", "zero_variance"))

    scores_dir = cache_dir / "reference_scores" / panel
    percentiles_dir = cache_dir / "percentiles"
    if output_subdir:
        percentiles_dir = percentiles_dir / output_subdir
    context.log.info(
        f"Scoring complete: {n_ok} ok, {n_failed} failed, {n_problematic} problematic. "
        f"Per-PGS scores: {scores_dir}/<PGS_ID>/scores.parquet  "
        f"Distributions: {percentiles_dir / f'{panel}_distributions.parquet'}  "
        f"Distribution issues: {percentiles_dir / f'{panel}_distribution_quality_issues.parquet'}"
    )
    n_distribution_errors = result.distribution_issues_df.filter(pl.col("severity") == "ERROR").height
    n_distribution_warnings = result.distribution_issues_df.filter(pl.col("severity") == "WARN").height
    if result.distribution_issues_df.height > 0:
        examples = result.distribution_issues_df.select(
            "pgs_id", "superpopulation", "severity", "issue", "recommended_action"
        ).head(20).to_dicts()
        context.log.warning(
            "Distribution-quality issues detected: "
            f"errors={n_distribution_errors}, warnings={n_distribution_warnings}, "
            f"examples={examples}"
        )

    n_total = len(pgs_ids)
    n_cached = sum(1 for o in result.outcomes if o.status == "ok" and o.elapsed_sec is None)
    coverage_ratio = n_ok / n_total if n_total > 0 else 0.0
    context.add_output_metadata({
        "panel": panel,
        "n_total": n_total,
        "n_ok": n_ok,
        "n_failed": n_failed,
        "n_cached": n_cached,
        "n_problematic": n_problematic,
        "n_distribution_quality_errors": n_distribution_errors,
        "n_distribution_quality_warnings": n_distribution_warnings,
        "coverage_ratio": round(coverage_ratio, 4),
        "n_distributions": result.distributions_df.height,
        "n_pgs_with_distributions": result.distributions_df["pgs_id"].n_unique() if result.distributions_df.height > 0 else 0,
        "per_pgs_scores_dir": str(scores_dir),
        "percentiles_dir": str(percentiles_dir),
        "distribution_quality_issues_path": str(percentiles_dir / f"{panel}_distribution_quality_issues.parquet"),
        "engine": "polars",
        "test_mode": is_test,
    })
    return Output(result.distributions_df)


# ---------------------------------------------------------------------------
# Helper — enrich distributions with precomputed absolute risk
# ---------------------------------------------------------------------------


def _enrich_with_absolute_risk(
    enriched: pl.DataFrame,
    metadata_dir: Path,
    context: "AssetExecutionContext",
) -> pl.DataFrame:
    """Add absolute risk columns for key percentile z-scores.

    For each row (pgs_id × superpopulation), computes absolute risk at the
    mean z-score (0.0) using whichever effect size is available (OR preferred,
    then AUROC). Requires trait_prevalence.parquet in metadata_dir.
    """
    from just_prs.absolute_risk import estimate_absolute_risk, is_population_prevalence

    prevalence_path = metadata_dir / "trait_prevalence.parquet"
    if not prevalence_path.exists():
        context.log.info("No trait_prevalence.parquet found; skipping absolute risk enrichment.")
        return enriched

    if "trait_efo_id" not in enriched.columns:
        context.log.info("No trait_efo_id column in enriched data; skipping absolute risk enrichment.")
        return enriched

    prevalence_df = pl.read_parquet(prevalence_path)
    if prevalence_df.height == 0:
        context.log.info("Empty prevalence table; skipping absolute risk enrichment.")
        return enriched

    prev_map: dict[str, tuple[float, str, str, str]] = {}
    for row in prevalence_df.iter_rows(named=True):
        efo_id = row.get("efo_id")
        prev = row.get("prevalence")
        # These columns describe both sexes together, so a figure for one sex has no place in them (#22).
        if efo_id and prev and 0 < prev < 1.0 and not row.get("sex"):
            prev_map[efo_id] = (
                float(prev),
                row.get("source", ""),
                row.get("prevalence_type"),  # no default: an unlabelled row gets no figure (#19)
                row.get("confidence", "moderate"),
            )

    abs_risk_at_mean: list[float | None] = []
    abs_risk_method: list[str | None] = []
    abs_risk_prevalence: list[float | None] = []

    for row in enriched.iter_rows(named=True):
        efo_ids_raw = row.get("trait_efo_id", "")
        or_est = row.get("or_estimate")
        auroc_est = row.get("auroc_estimate")

        if not efo_ids_raw:
            abs_risk_at_mean.append(None)
            abs_risk_method.append(None)
            abs_risk_prevalence.append(None)
            continue

        efo_ids = [e.strip() for e in str(efo_ids_raw).split(",")]
        prev_data = None
        for eid in efo_ids:
            if eid in prev_map:
                prev_data = prev_map[eid]
                break

        if prev_data is None:
            abs_risk_at_mean.append(None)
            abs_risk_method.append(None)
            abs_risk_prevalence.append(None)
            continue

        prevalence, prev_source, prev_type, confidence = prev_data
        result = estimate_absolute_risk(
            z_score=0.0,
            prevalence=prevalence,
            or_estimate=float(or_est) if or_est is not None else None,
            auroc_estimate=float(auroc_est) if auroc_est is not None else None,
            prevalence_source=prev_source,
            prevalence_type=prev_type,
            confidence=confidence,
        )

        if result is not None:
            abs_risk_at_mean.append(result.absolute_risk)
            abs_risk_method.append(result.method)
            abs_risk_prevalence.append(result.population_prevalence)
        else:
            abs_risk_at_mean.append(None)
            abs_risk_method.append(None)
            abs_risk_prevalence.append(None)

    enriched = enriched.with_columns(
        pl.Series("abs_risk_at_mean", abs_risk_at_mean, dtype=pl.Float64),
        pl.Series("abs_risk_method", abs_risk_method, dtype=pl.Utf8),
        pl.Series("abs_risk_prevalence", abs_risk_prevalence, dtype=pl.Float64),
    )

    n_with_risk = sum(1 for v in abs_risk_at_mean if v is not None)
    n_withheld = sum(1 for prev in prev_map.values() if not is_population_prevalence(prev[2]))
    context.log.info(
        f"Absolute risk enrichment: {n_with_risk}/{enriched.height} rows "
        f"have precomputed absolute risk at mean z-score; {n_withheld}/{len(prev_map)} prevalence "
        f"rows are a study's case share, so their traits get none (#19)."
    )
    return enriched


def _write_distribution_audit_summary(
    *,
    issue_df: pl.DataFrame,
    path: Path,
    panel: str,
    input_rows: int,
    published_rows: int,
    input_pgs_ids: int,
    published_pgs_ids: int,
    fully_removed_pgs_ids: list[str],
) -> dict[str, Any]:
    """Write a compact JSON audit summary for the HF percentiles dataset."""
    issue_counts_by_severity = (
        {
            row["severity"]: row["len"]
            for row in issue_df.group_by("severity").len().iter_rows(named=True)
        }
        if issue_df.height > 0
        else {}
    )
    issue_counts_by_type = (
        {
            row["issue"]: row["len"]
            for row in issue_df.group_by("issue").len().iter_rows(named=True)
        }
        if issue_df.height > 0
        else {}
    )
    affected_pgs_ids = sorted(issue_df["pgs_id"].unique().to_list()) if issue_df.height > 0 else []
    quarantined_rows = (
        issue_df.select("pgs_id", "superpopulation").unique().height
        if issue_df.height > 0
        else 0
    )
    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "panel": panel,
        "input_rows": input_rows,
        "published_rows": published_rows,
        "quarantined_distribution_rows": quarantined_rows,
        "input_pgs_ids": input_pgs_ids,
        "published_pgs_ids": published_pgs_ids,
        "fully_removed_pgs_ids": fully_removed_pgs_ids,
        "issue_rows": issue_df.height,
        "issue_counts_by_severity": issue_counts_by_severity,
        "issue_counts_by_type": issue_counts_by_type,
        "affected_pgs_ids": affected_pgs_ids,
        "policy": (
            "Rows with ERROR distribution quality issues are quarantined from the "
            "published distributions parquet. WARN rows remain published but are "
            "retained in the issue parquet as an audit/debugging sidecar."
        ),
    }
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def _load_canary_flags_df(cache_dir: Path) -> pl.DataFrame | None:
    """Read catalog scoring flags if the parquet is present and readable."""
    path = catalog_flags_path(cache_dir)
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    return df if df.height > 0 else None


@asset(
    group_name="compute",
    description=(
        "Audit cached or HuggingFace reference percentile distributions without "
        "recomputing reference scores. Writes {panel}_distribution_quality_issues.parquet "
        "and {panel}_distribution_audit_summary.json, using {panel}_quality.parquet "
        "when available to flag missing match metadata, low match rate, stale aggregates, "
        "and other suspicious reference percentile rows."
    ),
)
def reference_percentile_audit(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Run the quality-aware reference percentile audit as a standalone asset."""
    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    is_test = bool(test_spec)
    cache_dir = cache_dir_resource.get_path()
    percentiles_dir = cache_dir / "percentiles"
    if is_test:
        percentiles_dir = percentiles_dir / "test"
    percentiles_dir.mkdir(parents=True, exist_ok=True)

    dist_path = percentiles_dir / f"{panel}_distributions.parquet"
    quality_path = percentiles_dir / f"{panel}_quality.parquet"
    issue_report_path = percentiles_dir / f"{panel}_distribution_quality_issues.parquet"
    audit_summary_path = percentiles_dir / f"{panel}_distribution_audit_summary.json"

    with resource_tracker("reference_percentile_audit", context=context):
        if not dist_path.exists() and not is_test:
            context.log.info(
                f"No local {dist_path.name}; pulling reference distributions from {hf_resource.percentiles_repo}."
            )
            pull_reference_distributions(
                percentiles_dir,
                repo_id=hf_resource.percentiles_repo,
                token=hf_resource.get_token(),
                panel=panel,
            )

        if not dist_path.exists():
            raise FileNotFoundError(
                f"Reference distributions not found: {dist_path}. "
                "Run reference_scores/hf_prs_percentiles first or pull from HuggingFace."
            )

        distributions = pl.read_parquet(dist_path)
        quality_df = pl.read_parquet(quality_path) if quality_path.exists() else None
        issue_df = reference_distribution_audit_issues(
            distributions,
            quality_df,
            canary_flags_df=_load_canary_flags_df(cache_dir),
        )
        issue_df.write_parquet(issue_report_path)

        error_issue_df = issue_df.filter(pl.col("severity") == "ERROR")
        warning_issue_df = issue_df.filter(pl.col("severity") == "WARN")
        affected_error_ids = (
            sorted(error_issue_df["pgs_id"].unique().to_list())
            if error_issue_df.height > 0
            else []
        )
        affected_warning_ids = (
            sorted(warning_issue_df["pgs_id"].unique().to_list())
            if warning_issue_df.height > 0
            else []
        )
        published_pgs_ids = distributions["pgs_id"].n_unique() if distributions.height > 0 else 0
        warn_only_ids = sorted(set(affected_warning_ids) - set(affected_error_ids))
        passed_pgs_ids = max(published_pgs_ids - len(set(affected_error_ids) | set(affected_warning_ids)), 0)
        audit_summary = _write_distribution_audit_summary(
            issue_df=issue_df,
            path=audit_summary_path,
            panel=panel,
            input_rows=distributions.height,
            published_rows=distributions.height,
            input_pgs_ids=published_pgs_ids,
            published_pgs_ids=published_pgs_ids,
            fully_removed_pgs_ids=affected_error_ids,
        )

        context.log.info(
            "Reference percentile audit summary: "
            f"passed={passed_pgs_ids}, warnings={len(warn_only_ids)}, failed={len(affected_error_ids)}, "
            f"issue_rows={issue_df.height}, error_rows={error_issue_df.height}, warning_rows={warning_issue_df.height}."
        )
        if issue_df.height > 0:
            issue_counts = audit_summary["issue_counts_by_type"]
            context.log.info(f"Reference percentile audit issue counts: {issue_counts}")
            examples = issue_df.select(
                "pgs_id", "superpopulation", "severity", "issue", "recommended_action"
            ).head(20).to_dicts()
            context.log.info(f"Reference percentile audit examples: {examples}")

        hf_audit_uploaded = False
        if not is_test:
            hf_token = hf_resource.get_token()
            if hf_token:
                push_reference_audit_sidecars(
                    quality_report_path=quality_path if quality_path.exists() else None,
                    issue_report_path=issue_report_path,
                    audit_summary_path=audit_summary_path,
                    repo_id=hf_resource.percentiles_repo,
                    token=hf_token,
                    panel=panel,
                )
                hf_audit_uploaded = True
                context.log.info(
                    f"Uploaded reference percentile audit sidecars to HuggingFace dataset "
                    f"{hf_resource.percentiles_repo}."
                )
            else:
                context.log.warning(
                    "HF_TOKEN is not set; reference percentile audit sidecars were written locally "
                    "but not uploaded to HuggingFace."
                )

    context.add_output_metadata({
        "panel": panel,
        "test_mode": is_test,
        "hf_audit_uploaded": hf_audit_uploaded,
        "hf_repo": hf_resource.percentiles_repo,
        "distributions_path": str(dist_path),
        "quality_path": str(quality_path) if quality_path.exists() else "",
        "distribution_quality_issues_path": str(issue_report_path),
        "distribution_audit_summary_path": str(audit_summary_path),
        "n_distribution_rows": distributions.height,
        "n_pgs_ids": published_pgs_ids,
        "n_passed_pgs_ids": passed_pgs_ids,
        "n_warning_pgs_ids": len(warn_only_ids),
        "n_failed_pgs_ids": len(affected_error_ids),
        "n_issue_rows": issue_df.height,
        "n_error_rows": error_issue_df.height,
        "n_warning_rows": warning_issue_df.height,
        "n_error_pgs_ids": len(affected_error_ids),
        "issue_counts_by_type": audit_summary["issue_counts_by_type"],
    })
    return Output(str(audit_summary_path))


def _public_sample_run_args(
    cache_dir: Path,
) -> tuple[list, list[str] | None, int | None, bool, bool, bool, int]:
    """Shared CLI/env parsing for the split public-sample assets."""
    from just_prs.sample_scores.engine import repair_invalid_enabled, retry_failed_enabled

    vcf_env = os.environ.get("PRS_CANARY_VCFS", "").strip()
    samples = parse_canary_samples_env(vcf_env, cache_dir) if vcf_env else []
    if len(samples) < 2:
        raise ValueError(
            "public sample-score assets need at least two --vcf samples "
            "(pipeline sample-scores --vcf ... --vcf ...)."
        )
    pgs_ids_raw = os.environ.get("PRS_CANARY_PGS_IDS", "").strip()
    requested_ids = [part.strip() for part in pgs_ids_raw.split(",") if part.strip()] or None
    limit_raw = os.environ.get("PRS_CANARY_LIMIT", "").strip()
    limit = int(limit_raw) if limit_raw else None
    skip_existing = os.environ.get("PRS_PIPELINE_NO_CACHE", "").strip().lower() not in {
        "1", "true", "yes",
    }
    progress_every_raw = os.environ.get("PRS_PIPELINE_PROGRESS_EVERY", "10").strip()
    progress_every = int(progress_every_raw) if progress_every_raw else 10
    return (
        samples,
        requested_ids,
        limit,
        skip_existing,
        retry_failed_enabled(),
        repair_invalid_enabled(),
        progress_every,
    )


@asset(
    group_name="compute",
    description=(
        "PGS-major unrestored then restored scoring of publication-allowed "
        "public genomes into immutable checkpoint parts. Bounded workers; "
        "does not compact, does not load 1000G distributions, does not upload."
    ),
)
def public_sample_score_parts(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[str]:
    """Write atomic runtime parts for anton/livia/o-family under both WGS profiles."""
    cache_dir = cache_dir_resource.get_path()
    samples, requested_ids, limit, skip_existing, retry_failed, repair_invalid, progress_every = (
        _public_sample_run_args(cache_dir)
    )
    with resource_tracker("public_sample_score_parts", context=context) as tracked:
        published = [sample.label for sample in samples if is_publication_allowed(sample.label)]
        skipped = [sample.label for sample in samples if not is_publication_allowed(sample.label)]
        context.log.info(
            "Scoring publication-allowed public genomes (PGS-major, two serial "
            f"profiles): {', '.join(published) or 'none'}."
        )
        if retry_failed and skip_existing:
            context.log.info(
                "Retrying failed checkpoint rows; successful cache is kept "
                "and missing PGS IDs still run."
            )
        if repair_invalid and skip_existing:
            context.log.info(
                "Repair-invalid: quarantine invalid/stale ok parts and re-score "
                "only those checkpoints; valid cache is kept."
            )
        if skipped:
            context.log.info(
                "Skipped unpublished --vcf labels (canary-only, never uploaded): "
                + ", ".join(skipped)
            )
        progress = score_public_sample_catalog(
            samples,
            cache_dir,
            pgs_ids=requested_ids,
            limit=limit,
            skip_existing=skip_existing,
            retry_failed=retry_failed,
            repair_invalid=repair_invalid,
            progress_every=progress_every,
            log=context.log.info,
        )
        tracked["checkpoints"] = progress.failed_ids
    parts_root = sample_scores_dir(cache_dir) / "parts" / "runtime"
    context.add_output_metadata({
        "n_total": progress.n_total,
        "n_ok": progress.n_ok,
        "n_failed": progress.n_failed,
        "n_cached": progress.n_cached,
        "coverage_ratio": (
            (progress.n_ok + progress.n_cached) / progress.n_total if progress.n_total else 1.0
        ),
        "published_sample_ids": progress.published_sample_ids,
        "skipped_unpublished_labels": progress.skipped_labels,
        "parts_dir": str(parts_root),
    })
    return Output(str(parts_root))


@asset(
    group_name="compute",
    deps=[AssetDep("public_sample_score_parts")],
    description=(
        "Compact runtime checkpoint parts once into runtime_results.parquet, "
        "write runtime_manifest.json, and enforce the complete outcome matrix."
    ),
)
def public_sample_runtime_results(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[str]:
    """One atomic compaction plus blocking completeness checks."""
    from just_prs.sample_scores.completeness import validate_runtime_results
    from just_prs.sample_scores.engine import _catalog_pgs_ids, expected_checkpoint_keys
    from just_prs.prs_catalog import PRSCatalog

    cache_dir = cache_dir_resource.get_path()
    samples, requested_ids, limit, _skip, _retry, _repair, every = _public_sample_run_args(cache_dir)
    with resource_tracker("public_sample_runtime_results", context=context):
        expected_keys = expected_checkpoint_keys(
            samples, cache_dir, pgs_ids=requested_ids, limit=limit
        )
        catalog = PRSCatalog(cache_dir=cache_dir)
        expected_pgs_ids = _catalog_pgs_ids(catalog, "GRCh38", requested_ids, limit)
        from just_prs.sample_scores.digests import DEFAULT_DIGEST_BUDGET_MINUTES, fill_scoring_digests

        # B3: the logical digest is cached per scoring file and filled under a budget
        # (about 16 CPU hours for the whole catalog); compaction joins what is cached.
        digest_stats = fill_scoring_digests(
            cache_dir,
            expected_pgs_ids,
            budget_minutes=float(
                os.environ.get("PRS_SAMPLE_SCORE_DIGEST_BUDGET_MINUTES", DEFAULT_DIGEST_BUDGET_MINUTES)
            ),
            progress_every=every,
            log=context.log.info,
        )
        dest = compact_public_sample_runtime(
            cache_dir,
            expected_keys=expected_keys,
            expected_pgs_ids=expected_pgs_ids,
        )
        from just_prs.sample_scores.engine import current_scoring_fingerprints

        report = validate_runtime_results(
            cache_dir,
            expected_pgs_ids=expected_pgs_ids,
            expected_checkpoint_keys=expected_keys,
            current_scoring_fingerprints=current_scoring_fingerprints(
                cache_dir, expected_pgs_ids
            ),
            require_ancestry=True,
        )
        report.raise_if_failed()
    context.add_output_metadata({
        "n_total": report.n_expected,
        "n_ok": report.n_ok,
        "n_failed": report.n_failed,
        "n_cached": 0,
        "coverage_ratio": (
            (report.n_ok + report.n_failed) / report.n_expected if report.n_expected else 1.0
        ),
        "n_runtime_rows": report.n_rows,
        "n_samples": report.n_samples,
        "n_pgs_ids": report.n_pgs_ids,
        "runtime_results_path": str(dest),
        **{f"digests_{key}": value for key, value in digest_stats.items()},
    })
    return Output(str(dest))


@asset(
    group_name="compute",
    deps=[AssetDep("public_sample_runtime_results")],
    description=(
        "Derive public canary rows from unrestored public-wgs-pass-v1 runtime "
        "scores, score only unknown/private --vcf inputs separately, attach "
        "percentiles, write catalog flags and audit sidecars. Does not recompute "
        "1000G reference scores."
    ),
)
def public_sample_canary_audit(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Canary collapse flags from unrestored runtime + optional private scorer."""
    from just_prs.sample_scores.canary import (
        canary_rows_from_unrestored_runtime,
        compact_canary_scores,
        private_canary_samples,
        public_canary_labels,
        score_private_canary_catalog,
    )
    from just_prs.sample_scores.publish import canonical_sample_id

    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    cache_dir = cache_dir_resource.get_path()
    percentiles_dir = cache_dir / "percentiles"
    percentiles_dir.mkdir(parents=True, exist_ok=True)
    dist_path = percentiles_dir / f"{panel}_distributions.parquet"
    quality_path = percentiles_dir / f"{panel}_quality.parquet"
    issue_report_path = percentiles_dir / f"{panel}_distribution_quality_issues.parquet"
    audit_summary_path = percentiles_dir / f"{panel}_distribution_audit_summary.json"
    ancestry = os.environ.get("PRS_CANARY_ANCESTRY", "EUR").strip() or "EUR"
    samples, requested_ids, limit, skip_existing, _retry, _repair, progress_every = (
        _public_sample_run_args(cache_dir)
    )

    with resource_tracker("public_sample_canary_audit", context=context):
        if not dist_path.exists():
            pull_reference_distributions(
                percentiles_dir,
                repo_id=hf_resource.percentiles_repo,
                token=hf_resource.get_token(),
                panel=panel,
            )
        if not dist_path.exists():
            raise FileNotFoundError(
                f"Reference distributions not found: {dist_path}. "
                "Pull percentiles first; this job does not recompute 1000G scores."
            )
        distributions = pl.read_parquet(dist_path)
        public_ids = public_canary_labels(samples)
        public_rows = canary_rows_from_unrestored_runtime(cache_dir, sample_ids=public_ids)
        context.log.info(
            f"Derived {public_rows.height} public canary rows from unrestored "
            f"runtime ({', '.join(public_ids) or 'none'})."
        )
        private_rows, private_progress = score_private_canary_catalog(
            samples,
            cache_dir,
            pgs_ids=requested_ids,
            limit=limit,
            skip_existing=skip_existing,
            progress_every=progress_every,
            log=context.log.info,
        )
        if private_canary_samples(samples):
            context.log.info(
                "Private/unknown canary inputs scored on the separate low-level path: "
                + ", ".join(sample.label for sample in private_canary_samples(samples))
            )
        rows = compact_canary_scores(
            public_rows,
            private_rows,
            distributions,
            cache_dir,
            ancestry=ancestry,
        )
        n_samples = len({canonical_sample_id(sample.label) for sample in samples})
        flags_df = flag_canary_collapses(rows, n_samples=n_samples)
        flags_path = write_catalog_flags(flags_df, cache_dir)
        excluded_ids = (
            sorted(flags_df["pgs_id"].unique().to_list()) if flags_df.height > 0 else []
        )
        context.log.info(
            f"Canary collapse flags: {flags_df.height} PGS IDs from "
            f"{rows.height} canary result rows. Excluded: {excluded_ids}"
        )
        quality_df = pl.read_parquet(quality_path) if quality_path.exists() else None
        issue_df = reference_distribution_audit_issues(
            distributions,
            quality_df,
            canary_flags_df=flags_df,
        )
        issue_df.write_parquet(issue_report_path)
        published_pgs_ids = distributions["pgs_id"].n_unique() if distributions.height > 0 else 0
        error_ids = (
            sorted(issue_df.filter(pl.col("severity") == "ERROR")["pgs_id"].unique().to_list())
            if issue_df.height > 0
            else []
        )
        audit_summary = _write_distribution_audit_summary(
            issue_df=issue_df,
            path=audit_summary_path,
            panel=panel,
            input_rows=distributions.height,
            published_rows=distributions.height,
            input_pgs_ids=published_pgs_ids,
            published_pgs_ids=published_pgs_ids,
            fully_removed_pgs_ids=error_ids,
        )

    context.add_output_metadata({
        "panel": panel,
        "n_total": rows.height,
        "n_ok": int(rows.filter(pl.col("percentile").is_not_null()).height) if rows.height else 0,
        "n_failed": private_progress.n_failed,
        "n_cached": private_progress.n_cached,
        "coverage_ratio": 1.0,
        "n_canary_result_rows": rows.height,
        "n_public_canary_rows": public_rows.height,
        "n_private_canary_rows": private_rows.height,
        "n_flagged_pgs_ids": flags_df.height,
        "flagged_pgs_ids": excluded_ids,
        "catalog_flags_path": str(flags_path),
        "distribution_quality_issues_path": str(issue_report_path),
        "issue_counts_by_type": audit_summary["issue_counts_by_type"],
    })
    return Output(str(flags_path))


@asset(
    group_name="upload",
    deps=[AssetDep("public_sample_canary_audit")],
    description=(
        "Upload runtime-owned sample-score artifacts (samples, runtime_results, "
        "runtime_manifest, sample_ancestry) plus catalog flags and percentile "
        "audit sidecars. Does not upload evidence tables, final manifest.json, "
        "or root docs."
    ),
)
def hf_public_sample_runtime(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Push explicit runtime paths only."""
    from just_prs.hf import push_sample_score_runtime
    from just_prs.sample_scores.completeness import validate_runtime_results

    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    cache_dir = cache_dir_resource.get_path()
    percentiles_dir = cache_dir / "percentiles"
    quality_path = percentiles_dir / f"{panel}_quality.parquet"
    issue_report_path = percentiles_dir / f"{panel}_distribution_quality_issues.parquet"
    audit_summary_path = percentiles_dir / f"{panel}_distribution_audit_summary.json"
    flags_path = catalog_flags_path(cache_dir)
    local_dir = sample_scores_dir(cache_dir)
    repo_id = hf_resource.get_sample_scores_repo()
    token = hf_resource.get_token()
    uploaded: list[str] = []
    hf_flags_uploaded = False
    hf_audit_uploaded = False

    with resource_tracker("hf_public_sample_runtime", context=context):
        from just_prs.sample_scores.engine import current_scoring_fingerprints

        report = validate_runtime_results(
            cache_dir,
            current_scoring_fingerprints=current_scoring_fingerprints(cache_dir),
            require_ancestry=True,
        )
        report.raise_if_failed()
        if token:
            uploaded = push_sample_score_runtime(local_dir, repo_id=repo_id, token=token)
            if flags_path.exists():
                push_catalog_scoring_flags(
                    flags_path,
                    repo_id=hf_resource.catalog_repo,
                    token=token,
                )
                hf_flags_uploaded = True
            push_reference_audit_sidecars(
                quality_report_path=quality_path if quality_path.exists() else None,
                issue_report_path=issue_report_path if issue_report_path.exists() else None,
                audit_summary_path=audit_summary_path if audit_summary_path.exists() else None,
                repo_id=hf_resource.percentiles_repo,
                token=token,
                panel=panel,
            )
            hf_audit_uploaded = True
            context.log.info(
                f"Uploaded runtime files {uploaded} to {repo_id}; flags to "
                f"{hf_resource.catalog_repo}; audit sidecars to "
                f"{hf_resource.percentiles_repo}."
            )
        else:
            context.log.warning(
                "HF_TOKEN is not set; runtime artifacts, canary flags, and audit "
                "sidecars were written locally but not published."
            )

    context.add_output_metadata({
        "published": bool(uploaded),
        "n_total": report.n_rows,
        "n_ok": report.n_ok,
        "n_failed": report.n_failed,
        "n_cached": 0,
        "coverage_ratio": (
            (report.n_ok + report.n_failed) / report.n_expected if report.n_expected else 1.0
        ),
        "hf_sample_scores_repo": repo_id,
        "uploaded_files": uploaded,
        "hf_flags_uploaded": hf_flags_uploaded,
        "hf_audit_uploaded": hf_audit_uploaded,
        "sample_scores_dir": str(local_dir),
    })
    return Output(str(local_dir))


@asset(
    group_name="compute",
    description=(
        "Build catalog-level evidence tables (traits, papers, guidelines, "
        "actionability, trait_contexts, record_search_terms) from cleaned PGS "
        "Catalog metadata and public guideline adapters. Does not score genomes "
        "and does not wait for runtime_results."
    ),
)
def sample_score_evidence(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[str]:
    """Write evidence parquets + evidence_manifest.json. No sample scoring or root docs."""
    from just_prs.sample_scores.evidence import build_sample_score_evidence

    cache_dir = cache_dir_resource.get_path()
    allow_network = os.environ.get("PRS_EVIDENCE_ALLOW_NETWORK", "1").strip().lower() not in {
        "0", "false", "no",
    }
    with resource_tracker("sample_score_evidence", context=context):
        result = build_sample_score_evidence(
            cache_dir,
            allow_network=allow_network,
            push=False,
        )
    context.add_output_metadata({
        "n_total": result.n_traits,
        "n_ok": result.n_traits,
        "n_failed": 0,
        "n_cached": 0,
        "coverage_ratio": 1.0,
        "n_traits": result.n_traits,
        "n_score_trait_links": result.n_score_trait_links,
        "n_papers": result.n_papers,
        "n_score_paper_links": result.n_score_paper_links,
        "n_guidelines": result.n_guidelines,
        "n_actionability": result.n_actionability,
        "n_trait_contexts": result.n_trait_contexts,
        "n_record_search_terms": result.n_record_search_terms,
        "sample_scores_dir": str(result.output_dir),
        "runtime_results_pending": True,
    })
    return Output(str(result.output_dir))


@asset(
    group_name="upload",
    deps=[AssetDep("sample_score_evidence")],
    description=(
        "Upload the nine evidence parquets plus evidence_manifest.json to "
        "just-dna-seq/prs-sample-scores. Never uploads runtime files or root docs."
    ),
)
def hf_sample_score_evidence(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Push evidence files only. Does not invent or wait for sample scores."""
    from just_prs.sample_scores.evidence import publish_sample_score_evidence
    from just_prs.sample_scores.store import sample_scores_dir

    cache_dir = cache_dir_resource.get_path()
    local_dir = sample_scores_dir(cache_dir)
    repo_id = hf_resource.get_sample_scores_repo()
    token = hf_resource.get_token()
    uploaded = False
    with resource_tracker("hf_sample_score_evidence", context=context):
        if token:
            uploaded = bool(publish_sample_score_evidence(local_dir, repo_id=repo_id, token=token))
            if not uploaded:
                context.log.warning("Evidence publish returned not published.")
        else:
            context.log.warning(
                "HF_TOKEN is not set; evidence tables were written locally "
                "but not published."
            )
    context.add_output_metadata({
        "hf_sample_scores_repo": repo_id,
        "published": uploaded,
        "hf_uploaded": uploaded,
        "sample_scores_dir": str(local_dir),
        "runtime_results_pending": True,
    })
    return Output(str(local_dir))


@asset(
    group_name="compute",
    description=(
        "Stage pinned runtime/evidence/catalog/percentile snapshots and build "
        "model_analysis.parquet, trait_summaries.parquet, and final docs. "
        "Does not rescore genomes."
    ),
)
def sample_score_integration(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[str]:
    """Offline integration of repaired public-sample sources."""
    from just_prs.sample_scores.integration import build_sample_score_integration

    cache_dir = cache_dir_resource.get_path()
    progress_every = int(os.environ.get("PRS_PIPELINE_PROGRESS_EVERY", "10") or "10")
    allow_network = os.environ.get("PRS_INTEGRATION_ALLOW_NETWORK", "1").strip().lower() not in {
        "0", "false", "no",
    }
    with resource_tracker("sample_score_integration", context=context):
        result = build_sample_score_integration(
            cache_dir,
            allow_network=allow_network,
            push=False,
            log=context.log.info,
            progress_every=progress_every,
        )
    context.add_output_metadata({
        "n_total": result.n_analysis_rows,
        "n_ok": result.n_eligible,
        "n_failed": result.n_analysis_rows - result.n_eligible,
        "n_cached": 0,
        "coverage_ratio": (
            result.n_eligible / result.n_analysis_rows if result.n_analysis_rows else 0.0
        ),
        "n_summaries": result.n_summaries,
        "sample_scores_dir": str(result.output_dir),
        "blocking_check_verdict": "passed" if result.check.passed else "failed",
    })
    return Output(str(result.output_dir))


@asset(
    group_name="upload",
    deps=[AssetDep("sample_score_integration")],
    description=(
        "Atomic six-path commit of model_analysis, trait_summaries, final "
        "manifest.json, README.md, AGENTS.md, and ANALYSIS.md. Never uploads runtime, "
        "evidence, identity cache, or checkpoint parts."
    ),
)
def hf_sample_score_dataset(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Publish integration-owned paths only."""
    from just_prs.sample_scores.integration.pins import INTEGRATION_PARENT_REVISION
    from just_prs.sample_scores.integration.publish import publish_sample_score_integration
    from just_prs.sample_scores.store import sample_scores_dir

    cache_dir = cache_dir_resource.get_path()
    local_dir = sample_scores_dir(cache_dir)
    repo_id = hf_resource.get_sample_scores_repo()
    token = hf_resource.get_token()
    parent = os.environ.get("PRS_INTEGRATION_PARENT_COMMIT", INTEGRATION_PARENT_REVISION).strip()
    revision = None
    with resource_tracker("hf_sample_score_dataset", context=context):
        if token:
            revision = publish_sample_score_integration(
                local_dir,
                repo_id=repo_id,
                token=token,
                parent_commit=parent,
            )
            if not revision:
                context.log.warning("Integration publish returned not published.")
        else:
            context.log.warning(
                "HF_TOKEN is not set; integration tables were written locally "
                "but not published."
            )
    context.add_output_metadata({
        "hf_sample_scores_repo": repo_id,
        "published": bool(revision),
        "hf_uploaded": bool(revision),
        "published_revision": revision or "",
        "parent_commit": parent,
        "sample_scores_dir": str(local_dir),
    })
    return Output(revision or str(local_dir))


# ---------------------------------------------------------------------------
# Upload asset — push to HuggingFace (represents the HF dataset as an asset)
# ---------------------------------------------------------------------------

@asset(
    group_name="upload",
    deps=[
        AssetDep("reference_scores"),
        AssetDep("cleaned_pgs_metadata"),
        AssetDep("trait_prevalence"),
    ],
    description=(
        "Enriches the raw distribution statistics with cleaned PGS Catalog metadata "
        "(trait names, EFO terms, best performance metrics like AUROC/OR/C-index, "
        "ancestry info) and precomputed absolute risk estimates at key percentile "
        "buckets, then uploads the enriched parquet to the HuggingFace dataset "
        "just-dna-seq/prs-percentiles. This makes the population-level PRS percentiles "
        "self-contained and publicly available. End-users of the just-prs library pull "
        "this dataset via PRSCatalog.percentile() to compare their personal scores "
        "against the reference panel. This asset represents the final published artefact. "
        "Reads `{panel}_distributions.parquet` from cache (never via AssetIn pickle)."
    ),
)
def hf_prs_percentiles(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Enrich distributions with metadata and upload to HuggingFace."""
    repo_id = hf_resource.percentiles_repo
    token = hf_resource.get_token()
    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    is_test = bool(test_spec)

    cache_dir = cache_dir_resource.get_path()
    metadata_dir = cache_dir / "metadata"
    percentiles_dir = cache_dir / "percentiles"
    if is_test:
        percentiles_dir = percentiles_dir / "test"
    percentiles_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = percentiles_dir / f"{panel}_distributions.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"{parquet_path.name} missing at {parquet_path}. "
            "Materialize reference_scores first."
        )
    distributions = pl.read_parquet(parquet_path)

    min_coverage_str = os.environ.get("PRS_PIPELINE_MIN_COVERAGE", "0.90").strip()
    min_coverage = float(min_coverage_str) if min_coverage_str else 0.90

    with resource_tracker("hf_prs_percentiles", context=context):
        issue_report_path = percentiles_dir / f"{panel}_distribution_quality_issues.parquet"
        audit_summary_path = percentiles_dir / f"{panel}_distribution_audit_summary.json"
        input_rows = distributions.height
        input_pgs_ids_set = set(distributions["pgs_id"].unique().to_list()) if distributions.height > 0 else set()
        quality_path = percentiles_dir / f"{panel}_quality.parquet"
        quality_df = pl.read_parquet(quality_path) if quality_path.exists() else None
        issue_df = reference_distribution_audit_issues(
            distributions,
            quality_df,
            canary_flags_df=_load_canary_flags_df(cache_dir),
        )
        issue_df.write_parquet(issue_report_path)
        n_quarantined_rows = 0
        n_error_rows = issue_df.filter(pl.col("severity") == "ERROR").height
        n_warn_rows = issue_df.filter(pl.col("severity") == "WARN").height
        error_issue_df = issue_df.filter(pl.col("severity") == "ERROR")
        if error_issue_df.height > 0:
            bad_ids = error_issue_df.select("pgs_id").unique()
            bad_keys = distributions.join(bad_ids, on="pgs_id", how="semi").select(
                "pgs_id", "superpopulation"
            ).unique()
            n_quarantined_rows = bad_keys.height
            distributions = distributions.join(
                bad_ids,
                on="pgs_id",
                how="anti",
            )
            context.log.warning(
                "Quarantined untrustworthy reference distribution rows before publication: "
                f"{bad_keys.height} unique pgs_id/superpopulation rows "
                f"({n_error_rows} error issue rows; {n_warn_rows} warning issue rows retained in sidecar). "
                f"Full issue report: {issue_report_path}"
            )

        published_pgs_ids_set = set(distributions["pgs_id"].unique().to_list()) if distributions.height > 0 else set()
        fully_removed_pgs_ids = sorted(input_pgs_ids_set - published_pgs_ids_set)
        audit_summary = _write_distribution_audit_summary(
            issue_df=issue_df,
            path=audit_summary_path,
            panel=panel,
            input_rows=input_rows,
            published_rows=distributions.height,
            input_pgs_ids=len(input_pgs_ids_set),
            published_pgs_ids=len(published_pgs_ids_set),
            fully_removed_pgs_ids=fully_removed_pgs_ids,
        )

        enriched = enrich_distributions(distributions, metadata_dir)
        n_metadata_cols = len(enriched.columns) - len(distributions.columns)
        context.log.info(
            f"Enriched distributions with {n_metadata_cols} metadata columns "
            f"({distributions.height} rows, {len(enriched.columns)} total columns)."
        )

        enriched = _enrich_with_absolute_risk(enriched, metadata_dir, context)

        n_scored = enriched["pgs_id"].n_unique() if enriched.height > 0 else 0
        try:
            all_pgs_ids = list_all_pgs_ids()
            n_catalog_total = len(all_pgs_ids)
        except Exception as exc:
            context.log.warning(f"Could not fetch EBI catalog for coverage check: {exc}")
            n_catalog_total = n_scored

        coverage_ratio = n_scored / n_catalog_total if n_catalog_total > 0 else 0.0
        n_missing = n_catalog_total - n_scored
        if coverage_ratio < min_coverage:
            context.log.warning(
                f"Coverage below threshold: {n_scored}/{n_catalog_total} "
                f"({coverage_ratio:.1%} < {min_coverage:.0%}). "
                f"Missing {n_missing} PGS IDs. Uploading partial data anyway."
            )
        else:
            context.log.info(
                f"Coverage check passed: {n_scored}/{n_catalog_total} ({coverage_ratio:.1%})."
            )

        enriched.write_parquet(parquet_path)

        # The per-sex curves publish exactly the PGS IDs the legacy curves publish.
        by_sex_path = percentiles_dir / distributions_by_sex_filename(panel)
        if by_sex_path.exists():
            by_sex = pl.read_parquet(by_sex_path)
            by_sex = by_sex.filter(pl.col("pgs_id").is_in(list(published_pgs_ids_set)))
            by_sex.write_parquet(by_sex_path)
            context.log.info(
                f"Per-sex curves: {by_sex['pgs_id'].n_unique()} PGS IDs, {by_sex.height} rows ({by_sex_path})."
            )
        else:
            context.log.warning(f"No per-sex curves at {by_sex_path}; publishing the legacy curves only.")

        # Every published curve ships its matched-row manifest, checked against its quality
        # row; one missing or different stops the publish here, before anything is uploaded (#17).
        if quality_df is None:
            raise FileNotFoundError(
                f"{quality_path} missing: the curves cannot be published without the quality report "
                "that names their scoring files and matched-row manifests."
            )
        matched_rows_index = collect_matched_rows(
            cache_dir, panel, quality_df, published_pgs_ids_set,
            log=context.log.info, progress_every=50 * max(int(os.environ.get("PRS_PIPELINE_PROGRESS_EVERY", "10") or "10"), 1),
        )
        manifest_bytes = int(matched_rows_index["bytes"].sum()) if matched_rows_index.height else 0
        context.log.info(
            f"Matched-row manifests: {matched_rows_index.height} for {len(published_pgs_ids_set)} published "
            f"scores, {manifest_bytes / 1e9:.2f} GB, {int(matched_rows_index['n_rows'].sum()):,} rows."
        )

        provenance = provenance_coverage(quality_df, published_pgs_ids_set)
        context.log.info(
            f"Provenance of {provenance['n_published']} published curves: {provenance['no_source_sha256']} without "
            f"a recorded scoring-file download, {provenance['no_commit']} without a just-prs commit, "
            f"{provenance['dirty_commit']} from uncommitted code."
        )
        if provenance["no_source_sha256"] or provenance["dirty_commit"]:
            context.log.warning(
                "Some published curves cannot be traced to a downloaded scoring file or to committed code; "
                "a reader cannot check those (#17)."
            )

        if is_test:
            context.log.info(
                f"TEST MODE: skipping HuggingFace push. "
                f"Results saved locally:\n"
                f"  Distributions: {parquet_path}\n"
                f"  Quality report: {percentiles_dir / f'{panel}_quality.parquet'}\n"
                f"  Distribution issues: {percentiles_dir / f'{panel}_distribution_quality_issues.parquet'}\n"
                f"  Audit summary: {audit_summary_path}"
            )
            context.add_output_metadata({
                "panel": panel,
                "test_mode": True,
                "hf_push_skipped": True,
                "distributions_path": str(parquet_path),
                "quality_path": str(percentiles_dir / f"{panel}_quality.parquet"),
                "distribution_quality_issues_path": str(percentiles_dir / f"{panel}_distribution_quality_issues.parquet"),
                "distribution_audit_summary_path": str(audit_summary_path),
                "n_quarantined_distribution_rows": n_quarantined_rows,
                "n_distribution_quality_error_rows": n_error_rows,
                "n_distribution_quality_warning_rows": n_warn_rows,
                "n_distribution_quality_issue_rows": audit_summary["issue_rows"],
                "n_rows": enriched.height,
                "n_columns": len(enriched.columns),
                "n_metadata_columns_added": n_metadata_cols,
                "n_scored": n_scored,
                "n_catalog_total": n_catalog_total,
                "n_missing": n_missing,
                "coverage_ratio": round(coverage_ratio, 4),
            })
            return Output(str(parquet_path))

        hf_revision = push_reference_distributions(
            parquet_path=parquet_path,
            repo_id=repo_id,
            token=token,
            panel=panel,
            quality_report_path=percentiles_dir / f"{panel}_quality.parquet",
            issue_report_path=issue_report_path,
            audit_summary_path=audit_summary_path,
            by_sex_path=percentiles_dir / distributions_by_sex_filename(panel),
            matched_rows_index=matched_rows_index,
            log=context.log.info,
        )

    url = f"https://huggingface.co/datasets/{repo_id}"
    if hf_revision is None:
        context.log.warning(f"No HF token: {panel} curves materialized locally, not published.")
    else:
        context.log.info(f"Pushed {panel} curves and {matched_rows_index.height} matched-row manifests to {url} ({hf_revision})")
    context.log.info(
        f"Results saved locally:\n"
        f"  Distributions: {parquet_path}\n"
        f"  Quality report: {percentiles_dir / f'{panel}_quality.parquet'}\n"
        f"  Distribution issues: {percentiles_dir / f'{panel}_distribution_quality_issues.parquet'}\n"
        f"  Audit summary: {audit_summary_path}\n"
        f"  HuggingFace: {url}"
    )
    context.add_output_metadata({
        "repo_id": repo_id,
        "url": url,
        "panel": panel,
        "distributions_path": str(parquet_path),
        "quality_path": str(percentiles_dir / f"{panel}_quality.parquet"),
        "distribution_quality_issues_path": str(percentiles_dir / f"{panel}_distribution_quality_issues.parquet"),
        "distribution_audit_summary_path": str(audit_summary_path),
        "n_quarantined_distribution_rows": n_quarantined_rows,
        "n_distribution_quality_error_rows": n_error_rows,
        "n_distribution_quality_warning_rows": n_warn_rows,
        "n_distribution_quality_issue_rows": audit_summary["issue_rows"],
        "n_rows": enriched.height,
        "n_columns": len(enriched.columns),
        "n_metadata_columns_added": n_metadata_cols,
        "n_scored": n_scored,
        "n_catalog_total": n_catalog_total,
        "n_missing": n_missing,
        "coverage_ratio": round(coverage_ratio, 4),
        "hf_revision": hf_revision or "not published",
        "n_matched_row_manifests": matched_rows_index.height,
        "matched_row_manifest_bytes": manifest_bytes,
        **{f"provenance_{key}": value for key, value in provenance.items()},
    })
    return Output(url)


# ---------------------------------------------------------------------------
# Compute asset — build LD-proxy tables for consumer genotyping arrays
# ---------------------------------------------------------------------------

# GSA v3 A2 manifest is GRCh38. GRCh37 requires a build-matched manifest or
# liftover-backed typed positions, so keep it explicit until those inputs exist.
_LD_PROXY_CHIP_BUILD_COMBOS = [
    ("gsa_v3", "GRCh38"),
]


@asset(
    group_name="compute",
    deps=[AssetDep("reference_panel"), AssetDep("scoring_files_parquet")],
    description=(
        "Builds LD-proxy lookup tables for consumer genotyping arrays. For each "
        "PRS variant not directly typed on the chip, finds the best proxy among "
        "chip-typed variants within ±500kb using Pearson correlation of reference "
        "panel genotypes. Produces one parquet per PGS ID under each "
        "(panel, chip, build) combination, so full-catalog coverage is built "
        "as a resumable per-PGS batch rather than one catalog-wide union table. "
        "Currently builds GSA v3 × GRCh38; add GRCh37 only when build-matched "
        "typed positions are available. "
        "Resolves the panel path from cache (never via AssetIn/Path pickle)."
    ),
)
def ld_proxy_table(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
) -> Output[dict[str, str]]:
    """Build per-PGS LD-proxy tables for each chip × build combination."""
    cache_dir = cache_dir_resource.get_path()
    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    # Reconstruct from cache — same Path/AssetIn anti-pattern as reference_scores.
    ref_dir = download_reference_panel(cache_dir=cache_dir, panel=panel)
    percentiles_dir = cache_dir / "percentiles"
    percentiles_dir.mkdir(parents=True, exist_ok=True)
    no_cache = _no_cache()

    results: dict[str, str] = {}
    total_proxied = 0
    total_ok = 0
    total_cached = 0
    total_failed = 0
    total_skipped = 0
    skipped_untyped_sum = 0
    total_merged_rows = 0

    for chip, build in _LD_PROXY_CHIP_BUILD_COMBOS:
        label = f"{panel}_{chip}_{build}"
        table_path = ld_proxy_table_path(cache_dir, chip, build, panel)

        hard_limit = _ld_memory_limit_bytes()
        if hard_limit is not None:
            context.log.info(
                f"LD proxy hard/cooperative memory limit: {hard_limit / (1024 ** 3):.1f} GB"
            )
        else:
            context.log.warning("LD proxy memory guard is disabled.")

        pgs_ids_spec = os.environ.get("PRS_LD_PGS_IDS", "").strip()

        if pgs_ids_spec:
            # Targeted/interactive path: build specific scores per-PGS, then merge the
            # per-PGS intermediates. (The catalog table is built via the universe path.)
            pgs_ids = [pid.strip().upper() for pid in pgs_ids_spec.split(",") if pid.strip()]
            context.log.info(f"Building LD proxy (per-PGS): {label} ({len(pgs_ids)} PGS IDs)")

            def _progress(payload: dict) -> None:
                if "pgs_id" in payload:
                    context.log.info(
                        f"  [{label}] PGS {payload['index']}/{payload['total']} "
                        f"{payload['pgs_id']} status={payload['status']} "
                        f"ok={payload['n_ok']} failed={payload['n_failed']}"
                    )

            try:
                with _ld_hard_memory_limit(), resource_tracker(f"ld_proxy_{label}", context=context):
                    build_result = build_ld_proxy_batch(
                        pgs_ids=pgs_ids, chip=chip, build=build, ref_dir=ref_dir,
                        cache_dir=cache_dir, panel=panel, skip_existing=not no_cache,
                        progress_callback=_progress,
                    )
            except FileNotFoundError as e:
                context.log.warning(f"Skipping {label}: {e}")
                continue
            total_ok += build_result.n_ok
            total_cached += build_result.n_cached
            total_failed += build_result.n_failed
            total_skipped += build_result.n_skipped
            merge_result = merge_ld_proxy_tables(ld_proxy_dir(cache_dir, chip, build, panel), table_path)
        else:
            # Catalog path: compute a proxy for every off-chip catalog position exactly
            # once, over the sample-agnostic reference-allele universe, in 1M-row serial
            # batches (resumable per batch) → streaming dedup-merge → single table.
            # PRS_LD_LIMIT_TARGETS bounds the number of off-chip positions (pilot).
            universe_parquet = percentiles_dir / reference_allele_universe_filename(build)
            if not universe_parquet.exists():
                context.log.warning(
                    f"Skipping {label}: universe parquet missing ({universe_parquet.name}). "
                    "Build it with scripts/build_reference_allele_universe.py."
                )
                continue
            limit_spec = os.environ.get("PRS_LD_LIMIT_TARGETS", "").strip()
            max_positions = int(limit_spec) if limit_spec else None
            scope_label = f"limit:{max_positions}" if max_positions else "full_universe"
            context.log.info(f"Building LD proxy (universe, {scope_label}): {label}")

            def _uprogress(payload: dict) -> None:
                if payload.get("status") == "built":
                    context.log.info(
                        f"  [{label}] batch {payload['batch_index']}/{payload['n_batches']} "
                        f"built in {payload['elapsed_sec']:.0f}s, "
                        f"ETA {payload['eta_sec'] / 3600:.1f}h"
                    )

            with _ld_hard_memory_limit(), resource_tracker(f"ld_proxy_{label}", context=context):
                uni = build_ld_proxy_over_universe(
                    universe_parquet=universe_parquet, chip=chip, build=build,
                    ref_dir=ref_dir, cache_dir=cache_dir, panel=panel,
                    max_positions=max_positions, progress_callback=_uprogress,
                )
            merge_result = uni.merge
            context.log.info(
                f"  {label}: off-chip universe={uni.n_offchip}, batches={uni.n_batches} "
                f"(built={uni.n_batches_built}, cached={uni.n_batches_cached})"
            )

        results[label] = str(table_path)
        total_proxied += merge_result.n_rows
        total_merged_rows += merge_result.n_rows
        context.log.info(
            f"  {label}: merged → {merge_result.n_rows} rows "
            f"({merge_result.n_targets} unique targets, mean_r2="
            f"{merge_result.mean_r2 if merge_result.mean_r2 is not None else 'n/a'}) "
            f"→ {table_path.name}"
        )

    context.add_output_metadata({
        "n_tables": len(results),
        "combinations": str(_LD_PROXY_CHIP_BUILD_COMBOS),
        "panel": panel,
        "total_proxies": total_proxied,
        "total_merged_rows": total_merged_rows,
        "n_ok": total_ok,
        "n_cached": total_cached,
        "n_failed": total_failed,
        "n_skipped_over_cap": total_skipped,
        "skipped_untyped_sum": skipped_untyped_sum,
        "max_untyped_targets": int(os.environ.get("PRS_LD_MAX_UNTYPED_TARGETS", "2000000")),
        "coverage_ratio": round((total_ok + total_cached) / max(total_ok + total_cached + total_failed, 1), 4),
        "paths": str(results),
    })
    return Output(results)


# ---------------------------------------------------------------------------
# Upload asset — publish LD-proxy tables to HuggingFace
# ---------------------------------------------------------------------------


@asset(
    group_name="upload",
    deps=[AssetDep("ld_proxy_table")],
    description=(
        "Uploads the merged LD-proxy table parquet (one deduplicated table per "
        "panel × chip × build) to the HuggingFace dataset just-dna-seq/prs-percentiles. "
        "Published so compute_array_prs() can pull the single table once and apply "
        "LD-proxy substitution for consumer array users. Named after the destination "
        "per lineage convention. Resolves table paths from cache (never via AssetIn "
        "pickle of the upstream path dict)."
    ),
)
def hf_ld_proxy_table(
    context: AssetExecutionContext,
    cache_dir_resource: CacheDirResource,
    hf_resource: HuggingFaceResource,
) -> Output[str]:
    """Publish the merged LD-proxy table parquet(s) to HuggingFace."""
    repo_id = hf_resource.percentiles_repo
    token = hf_resource.get_token()
    panel = os.environ.get("PRS_PIPELINE_PANEL", DEFAULT_PANEL)
    cache_dir = cache_dir_resource.get_path()
    ld_tables = {
        f"{panel}_{chip}_{build}": str(ld_proxy_table_path(cache_dir, chip, build, panel))
        for chip, build in _LD_PROXY_CHIP_BUILD_COMBOS
    }

    test_spec = os.environ.get("PRS_PIPELINE_TEST_IDS", "").strip()
    limit_spec = os.environ.get("PRS_LD_LIMIT_TARGETS", "").strip()
    if test_spec or limit_spec:
        context.log.info("Test/pilot LD proxy run: skipping HuggingFace push of LD proxy tables.")
        context.add_output_metadata({
            "test_mode": bool(test_spec),
            "limit_spec": limit_spec,
            "hf_push_skipped": True,
            "local_paths": str(ld_tables),
        })
        return Output("skipped")

    pushed = 0
    with resource_tracker("hf_ld_proxy_table", context=context):
        for chip, build in _LD_PROXY_CHIP_BUILD_COMBOS:
            label = f"{panel}_{chip}_{build}"
            parquet_path = Path(ld_tables[label])
            if not parquet_path.exists():
                context.log.warning(f"LD proxy table file missing: {parquet_path}, skipping upload.")
                continue

            push_ld_proxy_table(
                parquet_path=parquet_path,
                chip=chip,
                build=build,
                panel=panel,
                repo_id=repo_id,
                token=token,
            )
            pushed += 1
            context.log.info(f"Pushed merged LD proxy table {parquet_path.name} to {repo_id}")

    url = f"https://huggingface.co/datasets/{repo_id}"
    context.add_output_metadata({
        "repo_id": repo_id,
        "url": url,
        "n_tables_pushed": pushed,
        "tables": str(list(ld_tables.keys())),
    })
    return Output(url)
