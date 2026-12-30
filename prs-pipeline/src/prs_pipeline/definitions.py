"""Dagster Definitions for the PRS reference panel and metadata pipelines."""

import dagster as dg
from dagster import in_process_executor

from prs_pipeline.assets import (
    chip_coverage,
    ebi_reference_panel_fingerprint,
    ebi_pgs_catalog_reference_panel,
    ebi_pgs_catalog_scoring_files,
    ebi_scoring_files_fingerprint,
    ensembl_grch38_fasta,
    hf_chip_coverage,
    hf_ld_proxy_table,
    hf_prs_percentiles,
    hf_reference_allele_universe,
    hf_strand_flips,
    hf_panel_rows,
    illumina_gsa_manifest,
    ld_proxy_table,
    public_sample_score_parts,
    public_sample_runtime_results,
    public_sample_canary_audit,
    hf_public_sample_runtime,
    sample_score_evidence,
    hf_sample_score_evidence,
    sample_score_integration,
    hf_sample_score_dataset,
    hf_prs_sample_scores_repo,
    hf_pgs_catalog_repo,
    hf_prs_percentiles_repo,
    ols4_ontology,
    europe_pmc,
    uspstf_public_recommendations,
    clingen_actionability,
    who_cdc_public_guidance,
    nice_public_guidance,
    reference_allele_universe,
    strand_flips,
    panel_rows,
    reference_fasta,
    reference_percentile_audit,
    reference_panel,
    reference_scores,
    scoring_files,
    scoring_files_parquet,
)
from prs_pipeline.metadata_assets import (
    cleaned_pgs_metadata,
    gwas_studies,
    hf_pgs_catalog,
    hf_pgs_catalog_risk_metadata,
    raw_pgs_metadata,
    trait_heritability,
    trait_prevalence,
)
from prs_pipeline.checks import ALL_ASSET_CHECKS
from prs_pipeline.resources import CacheDirResource, HuggingFaceResource
from prs_pipeline.sensors import make_all_sensors
from prs_pipeline.ancestry_assets import (
    ancestry_pca_model,
    hf_ancestry_model,
    pgsc_reference_panel,
)
from prs_pipeline.utils import resource_summary_hook

download_reference_data = dg.define_asset_job(
    name="download_reference_data",
    selection=["ebi_reference_panel_fingerprint", "reference_panel"],
    description="Download the reference panel from the EBI FTP server.",
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

_score_and_push_assets = dg.AssetSelection.assets(
    "ebi_scoring_files_fingerprint", "scoring_files",
    "scoring_files_parquet", "reference_scores",
    "raw_pgs_metadata", "cleaned_pgs_metadata",
    "gwas_studies", "trait_prevalence", "trait_heritability",
    "hf_pgs_catalog_risk_metadata", "hf_prs_percentiles",
    # New scores get their strand flips (#16) in the run that scores their curves,
    # so samples and curves never disagree on them.
    "strand_flips", "hf_strand_flips", "panel_rows", "hf_panel_rows",
)

score_and_push = dg.define_asset_job(
    name="score_and_push",
    selection=_score_and_push_assets | dg.AssetSelection.checks_for_assets(
        "reference_scores", "hf_prs_percentiles", "cleaned_pgs_metadata", "strand_flips", "panel_rows",
    ),
    description=(
        "Score all PGS IDs against the reference panel in a single batch, "
        "download and clean metadata, enrich distributions, and push to HuggingFace. "
        "Includes data quality checks on distributions and metadata."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

chip_coverage_pipeline = dg.define_asset_job(
    name="chip_coverage_pipeline",
    selection=dg.AssetSelection.assets(
        "scoring_files", "scoring_files_parquet",
        "chip_coverage", "hf_chip_coverage",
    ) | dg.AssetSelection.checks_for_assets("chip_coverage"),
    description=(
        "Compute consumer-chip (Illumina GSA) coverage of all PGS scoring files "
        "and publish chip_coverage.parquet to HuggingFace. Lightweight: reuses "
        "cached scoring parquets and does not touch the reference panel."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

reference_percentile_audit_job = dg.define_asset_job(
    name="reference_percentile_audit_job",
    selection=dg.AssetSelection.assets("reference_percentile_audit"),
    description=(
        "Audit cached or HuggingFace reference percentile distributions and write "
        "quality sidecars without recomputing reference scores."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

public_sample_scores_job = dg.define_asset_job(
    name="public_sample_scores_job",
    selection=(
        dg.AssetSelection.assets(
            "public_sample_score_parts",
            "public_sample_runtime_results",
            "public_sample_canary_audit",
            "hf_public_sample_runtime",
        )
        | dg.AssetSelection.checks_for_assets("public_sample_runtime_results")
    ),
    description=(
        "Memory-safe public-genome scoring: checkpoint parts, compact runtime "
        "results, canary quarantine from unrestored rows, and runtime-only HF "
        "upload. Does not recompute 1000G reference scores or write evidence."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

sample_score_evidence_job = dg.define_asset_job(
    name="sample_score_evidence_job",
    selection=(
        dg.AssetSelection.assets("sample_score_evidence", "hf_sample_score_evidence")
        | dg.AssetSelection.checks_for_assets("sample_score_evidence")
    ),
    description=(
        "Build and upload catalog-level evidence tables for "
        "just-dna-seq/prs-sample-scores. Does not score genomes and does not "
        "wait for runtime_results."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

sample_score_integration_job = dg.define_asset_job(
    name="sample_score_integration_job",
    selection=(
        dg.AssetSelection.assets("sample_score_integration", "hf_sample_score_dataset")
        | dg.AssetSelection.checks_for_assets("sample_score_integration")
    ),
    description=(
        "Stage pinned public-sample sources and publish model_analysis, "
        "trait_summaries, final manifest, and root docs. Does not rescore genomes."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

ld_proxy_pipeline = dg.define_asset_job(
    name="ld_proxy_pipeline",
    selection=dg.AssetSelection.assets(
        "reference_panel", "scoring_files", "scoring_files_parquet",
        "ld_proxy_table", "hf_ld_proxy_table",
    ) | dg.AssetSelection.checks_for_assets("ld_proxy_table"),
    description=(
        "Build LD-proxy lookup tables for consumer genotyping arrays (GSA v3) "
        "from the 1000G reference panel and publish to HuggingFace. "
        "Currently produces a GRCh38 table. Includes schema validation checks."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

reference_allele_pipeline = dg.define_asset_job(
    name="reference_allele_pipeline",
    selection=dg.AssetSelection.assets(
        "reference_panel", "scoring_files", "scoring_files_parquet",
        "reference_fasta", "reference_allele_universe", "hf_reference_allele_universe",
        "strand_flips", "hf_strand_flips", "panel_rows", "hf_panel_rows",
    ) | dg.AssetSelection.checks_for_assets("reference_allele_universe", "strand_flips", "panel_rows"),
    description=(
        "Precompute the reference-allele universe: faidx the GRCh38 FASTA + reference "
        "panel .pvar to resolve REF at every catalog scoring position lacking a "
        "reference_allele, then publish the small parquet to HuggingFace. Recovers "
        "genome-wide WGS coverage at runtime without shipping the 3 GB genome. Also "
        "builds and publishes the strand-flip table (#16) from the same panel."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

ancestry_model_pipeline = dg.define_asset_job(
    name="ancestry_model_pipeline",
    selection=dg.AssetSelection.assets(
        "ancestry_pca_model", "hf_ancestry_model",
    ) | dg.AssetSelection.checks_for_assets("ancestry_pca_model"),
    description=(
        "Build the sample-ancestry reference-PCA model (plink2 LD-prune + numpy SVD, "
        "per panel x build) and publish it to HuggingFace. plink2 is build-time only; "
        "runtime ancestry inference is pure-Python."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

_full_pipeline_assets = dg.AssetSelection.assets(
    "ebi_reference_panel_fingerprint", "ebi_scoring_files_fingerprint",
    "reference_panel", "scoring_files", "scoring_files_parquet",
    "chip_coverage", "hf_chip_coverage",
    "reference_fasta", "reference_allele_universe", "hf_reference_allele_universe",
    "strand_flips", "hf_strand_flips", "panel_rows", "hf_panel_rows",
    "reference_scores",
    "raw_pgs_metadata", "cleaned_pgs_metadata",
    "gwas_studies", "trait_prevalence", "trait_heritability",
    "hf_pgs_catalog", "hf_pgs_catalog_risk_metadata", "hf_prs_percentiles",
)

full_pipeline = dg.define_asset_job(
    name="full_pipeline",
    selection=_full_pipeline_assets | dg.AssetSelection.checks_for_assets(
        "reference_scores", "hf_prs_percentiles", "cleaned_pgs_metadata", "chip_coverage",
        "reference_allele_universe", "strand_flips", "panel_rows",
    ),
    description=(
        "Full pipeline: download reference panel, batch-score all PGS IDs, "
        "download and clean PGS Catalog metadata, enrich distributions with "
        "metadata, and push to HuggingFace. Includes data quality checks. "
        "Triggered automatically by run_pipeline_on_startup sensor when "
        "assets are unmaterialized."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

catalog_pipeline = dg.define_asset_job(
    name="catalog_pipeline",
    selection=dg.AssetSelection.assets(
        "ebi_scoring_files_fingerprint",
        "scoring_files", "scoring_files_parquet",
        "raw_pgs_metadata", "cleaned_pgs_metadata",
        "gwas_studies", "trait_prevalence", "trait_heritability",
        "hf_pgs_catalog", "hf_pgs_catalog_risk_metadata",
    ) | dg.AssetSelection.checks_for_assets("cleaned_pgs_metadata"),
    description=(
        "Build and push the combined PGS Catalog dataset to HuggingFace "
        "(just-dna-seq/pgs-catalog): download scoring files, convert to parquet, "
        "download and clean metadata, then upload both to HF. "
        "Includes metadata quality checks."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

metadata_pipeline = dg.define_asset_job(
    name="metadata_pipeline",
    selection=dg.AssetSelection.assets(
        "ebi_scoring_files_fingerprint",
        "raw_pgs_metadata", "cleaned_pgs_metadata",
    ) | dg.AssetSelection.checks_for_assets("cleaned_pgs_metadata"),
    description=(
        "End-to-end metadata pipeline: download raw PGS Catalog sheets from EBI FTP "
        "and run the cleanup pipeline. Includes metadata quality checks. "
        "Metadata is published to HuggingFace via the catalog_pipeline (hf_pgs_catalog "
        "asset) together with scoring files."
    ),
    hooks={resource_summary_hook},
    executor_def=in_process_executor,
)

_assets = [
    ebi_pgs_catalog_reference_panel,
    ebi_pgs_catalog_scoring_files,
    illumina_gsa_manifest,
    ensembl_grch38_fasta,
    ebi_reference_panel_fingerprint,
    ebi_scoring_files_fingerprint,
    scoring_files,
    scoring_files_parquet,
    chip_coverage,
    hf_chip_coverage,
    hf_ld_proxy_table,
    ld_proxy_table,
    reference_fasta,
    reference_allele_universe,
    hf_reference_allele_universe,
    strand_flips,
    panel_rows,
    hf_strand_flips,
    hf_panel_rows,
    pgsc_reference_panel,
    ancestry_pca_model,
    hf_ancestry_model,
    ols4_ontology,
    europe_pmc,
    uspstf_public_recommendations,
    clingen_actionability,
    who_cdc_public_guidance,
    nice_public_guidance,
    public_sample_score_parts,
    public_sample_runtime_results,
    public_sample_canary_audit,
    hf_public_sample_runtime,
    sample_score_evidence,
    hf_sample_score_evidence,
    sample_score_integration,
    hf_sample_score_dataset,
    hf_prs_sample_scores_repo,
    hf_pgs_catalog_repo,
    hf_prs_percentiles_repo,
    reference_percentile_audit,
    reference_panel,
    reference_scores,
    hf_prs_percentiles,
    raw_pgs_metadata,
    cleaned_pgs_metadata,
    gwas_studies,
    trait_prevalence,
    trait_heritability,
    hf_pgs_catalog,
    hf_pgs_catalog_risk_metadata,
]
_asset_checks = ALL_ASSET_CHECKS
_resources = {
    "cache_dir_resource": CacheDirResource(),
    "hf_resource": HuggingFaceResource(),
}
_unresolved_jobs = [
    download_reference_data,
    score_and_push,
    full_pipeline,
    catalog_pipeline,
    chip_coverage_pipeline,
    ld_proxy_pipeline,
    reference_allele_pipeline,
    ancestry_model_pipeline,
    reference_percentile_audit_job,
    public_sample_scores_job,
    sample_score_evidence_job,
    sample_score_integration_job,
    metadata_pipeline,
]


def _build_definitions() -> dg.Definitions:
    """Resolve unresolved asset jobs and build the final Definitions.

    The temporary Definitions used for resolution is a local variable so
    Dagster's module scanner only finds one Definitions object (the returned one).
    """
    tmp = dg.Definitions(
        assets=_assets,
        asset_checks=_asset_checks,
        resources=_resources,
    )
    asset_graph = tmp.resolve_asset_graph()
    resolved_jobs = [
        uj.resolve(asset_graph=asset_graph, resource_defs=_resources)
        for uj in _unresolved_jobs
    ]
    jobs_by_name = {j.name: j for j in resolved_jobs}

    return dg.Definitions(
        assets=_assets,
        asset_checks=_asset_checks,
        sensors=make_all_sensors(
            full_pipeline_job=jobs_by_name["full_pipeline"],
            catalog_pipeline_job=jobs_by_name["catalog_pipeline"],
            score_and_push_job=jobs_by_name["score_and_push"],
            reference_percentile_audit_job=jobs_by_name["reference_percentile_audit_job"],
            public_sample_scores_job=jobs_by_name["public_sample_scores_job"],
            sample_score_evidence_job=jobs_by_name["sample_score_evidence_job"],
            sample_score_integration_job=jobs_by_name["sample_score_integration_job"],
            ld_proxy_pipeline_job=jobs_by_name["ld_proxy_pipeline"],
        ),
        resources=_resources,
        jobs=resolved_jobs,
    )


defs = _build_definitions()


def main() -> None:
    """Launch the Dagster webserver for the PRS pipeline."""
    import subprocess
    import sys
    subprocess.run(
        [sys.executable, "-m", "dagster", "dev", "-m", "prs_pipeline.definitions"],
        check=True,
    )
