import os
from importlib.metadata import metadata

from just_prs.scoring import resolve_cache_dir

os.environ.setdefault("JUST_VCF_CACHE_DIR", str(resolve_cache_dir() / "just-vcf"))

from just_prs.array_scoring import compute_array_prs
from just_prs.arrays import detect_array_format, detect_chip_generation, normalize_array
from just_prs.chip_coverage import (
    CHIPS,
    CHIPS_BY_ID,
    Chip,
    chip_typed_positions,
    compute_chip_coverage,
    parse_gsa_manifest,
)
from just_prs.enrich import enrich_prs_result
from just_prs.ld_proxy import (
    apply_ld_proxies,
    build_ld_proxy_table,
    ld_proxy_table_path,
    merge_ld_proxy_tables,
)
from just_prs.models import (
    AbsoluteRisk,
    AbsoluteRiskBundle,
    AbsoluteRiskEstimate,
    AncestryCoherence,
    AncestryConsensus,
    AncestryInference,
    SampleAncestry,
    ArrayPRSResult,
    ChipGeneration,
    EnrichedPRSResult,
    PercentileBasis,
    PercentileMethod,
    PercentileResult,
    PerformanceInfo,
    PRSBatchOutcome,
    PRSBatchResult,
    PRSResult,
    ReferenceDistribution,
    classify_coverage_tier,
)
from just_prs.karyotype import Karyotype, KaryotypeCall, XChromosomeCoding, infer_karyotype, infer_karyotype_from_file
from just_prs.normalize import VcfFilterConfig, normalize_vcf, read_genotype_provenance
from just_prs.prs import (
    GenotypeInputMode,
    PRSEngine,
    ReferenceUniverse,
    RestorationScope,
    ScoringContract,
    compute_prs,
    compute_prs_batch,
    compute_prs_duckdb,
    PreparedGenotypeTables,
    prepare_genotype_tables,
    prepare_reference_universe,
)
from just_prs.prs_catalog import PRSCatalog
from just_prs.quantile_bracket import QuantileBracket, quantile_bracket
from just_prs.multinomial import (
    MultinomialEquation,
    MultinomialModel,
    MultinomialPrediction,
    MultinomialTerm,
    evaluate_multinomial,
)
from just_prs.module_reader import (
    Module,
    ModuleError,
    ModuleModelResult,
    ModuleScoreStatus,
    read_module,
    score_module,
)
from just_prs.quality import (
    classify_combined_quality,
    classify_model_quality,
    classify_synthetic_quality,
    format_classification,
    format_effect_size,
    interpret_prs_result,
    synthetic_quality_score,
    synthetic_quality_tier,
)
from just_prs.reference import (
    BatchScoringResult,
    DEFAULT_PANEL,
    REFERENCE_FASTA,
    REFERENCE_PANELS,
    ReferencePanelError,
    ScoringOutcome,
    aggregate_distributions,
    aggregate_sex_aware_distributions,
    ancestry_percentile,
    compute_reference_prs_batch,
    compute_reference_prs_polars,
    distribution_quality_issues,
    download_reference_fasta,
    download_reference_panel,
    enrich_distributions,
    match_scoring_to_pvar,
    parse_psam,
    parse_pvar,
    read_pgen_genotypes,
    reference_fasta_path,
    reference_panel_dir,
    reference_distribution_audit_issues,
)
from just_prs.reference_allele import RefSource, resolve_reference_alleles
from just_prs.liftover import (
    LiftOver,
    LiftoverConfigurationError,
    LiftRecordResult,
    download_chain_file,
    get_liftover,
    lift_frame,
    liftover_preflight,
)
from just_prs.canary_audit import (
    CANARY_COLLAPSE_ISSUE,
    flag_canary_collapses,
    load_canary_result_rows,
)
from just_prs.cache_audit import (
    ArtifactClass,
    CacheAuditReport,
    CacheProfile,
    scan_cache,
)
from just_prs.sample_scores import (
    ComputationSource,
    PrecomputedPolicy,
    lookup_precomputed_prs,
    match_score_profile,
    resolve_official_prs,
)
from just_prs.score_direction import (
    SCORE_DIRECTION_COLUMNS,
    CurationStatus,
    direction_tone,
    higher_score_means,
)
from just_prs.scoring import ensure_scoring_file
from just_prs.trait_summary import (
    TraitSummaryStats,
    axis_aligned_rows,
    best_of_label,
    summarize_heritability,
    summarize_trait_rows,
)

_meta = metadata("just-prs")
__version__: str = _meta["Version"]
__package_name__: str = _meta["Name"]


def __getattr__(name: str) -> object:
    """``infer_ancestry`` on first use: its module imports just-vcf, which must not run at import (``just_prs.vcf``)."""
    if name == "infer_ancestry":
        from just_prs.ancestry_adapter import infer_ancestry

        return infer_ancestry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
