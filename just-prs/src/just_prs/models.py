"""Pydantic v2 models for PGS Catalog data and PRS computation results."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class PercentileMethod(StrEnum):
    """How a percentile was placed (``PercentileResult.method``, ``percentile_method``).

    Each member equals the plain string the tables and consumers already carry.
    """

    REFERENCE_PANEL = "reference_panel"
    """A reference panel's per-population curve (normal CDF over its mean and SD)."""
    THEORETICAL = "theoretical"
    """Mean and SD derived from the scoring file's allele frequencies."""
    THEORETICAL_MATCHED_TERMS = "theoretical_matched_terms"
    """Strict: a theoretical distribution recomputed over exactly the matched terms."""
    PUBLISHED_STATISTICS = "published_statistics"
    """A mean and SD the caller supplies from a publication (normal CDF over them)."""
    PUBLISHED_QUANTILES = "published_quantiles"
    """A bracket between published quantiles, empirical: no normal CDF, no interpolation."""
    AUROC_APPROX = "auroc_approx"
    """Only an AUROC: no calibrated percentile."""
    UNAVAILABLE = "unavailable"


class PercentileBasis(StrEnum):
    """Which percentile leads when a score has both (``enrich_prs_result``, desk #1531).

    The other one leads where the preferred one does not exist, and both stay on the result.
    """

    REFERENCE_PANEL = "reference_panel"
    """Real people: the reference panel's curve for the ancestry (default)."""
    THEORETICAL = "theoretical"
    """Calculated from the scoring file's own allele frequencies, without any people."""


class AbsoluteRiskStatus(StrEnum):
    """Whether an ``AbsoluteRiskBundle`` holds absolute figures (``AbsoluteRiskBundle.status``)."""

    ESTIMATED = "estimated"
    """Absolute risks measured against a population prevalence (lifetime or point)."""
    WITHHELD_NO_POPULATION_PREVALENCE = "withheld_no_population_prevalence"
    """The only prevalence is a study's share of cases (``prevalence_type`` cohort, or none given):
    it follows how the study recruited, so no absolute figure is given (#19)."""
    WITHHELD_SEX_SPECIFIC = "withheld_sex_specific"
    """The population prevalence is for one sex, and the person is of the other or their sex is not known (#22)."""
    WITHHELD_SEVERAL_TRAITS = "withheld_several_traits"
    """The catalog maps the score to several traits at once, and a population prevalence is one trait's."""
    UNAVAILABLE = "unavailable"
    """No prevalence row, or no effect size and no h² to estimate from."""


class PublicationInfo(BaseModel):
    """Publication metadata from PGS Catalog."""

    id: str = Field(description="PGS Catalog Publication ID (PGP)")
    title: str | None = Field(default=None, description="Publication title")
    doi: str | None = Field(default=None, description="Digital Object Identifier")
    PMID: int | None = Field(default=None, description="PubMed ID")
    journal: str | None = Field(default=None, description="Journal name")
    firstauthor: str | None = Field(default=None, description="First author")
    date_publication: str | None = Field(default=None, description="Publication date")


class HarmonizedFileInfo(BaseModel):
    """URLs for harmonized scoring files by genome build."""

    positions: str | None = Field(default=None, description="URL for position-harmonized file")


class ScoreInfo(BaseModel):
    """Polygenic Score metadata from PGS Catalog REST API."""

    id: str = Field(description="PGS Catalog Score ID (e.g. PGS000001)")
    name: str | None = Field(default=None, description="Score name")
    trait_reported: str | None = Field(default=None, description="Reported trait")
    trait_additional: str | None = Field(default=None, description="Additional trait info")
    variants_number: int | None = Field(default=None, description="Number of variants in score")
    variants_genomebuild: str | None = Field(default=None, description="Original genome build")
    weight_type: str | None = Field(default=None, description="Weight type (beta, OR, HR, etc.)")
    ftp_scoring_file: str | None = Field(default=None, description="URL for original scoring file")
    ftp_harmonized_scoring_files: dict[str, HarmonizedFileInfo] | None = Field(
        default=None, description="Harmonized scoring file URLs by genome build"
    )
    publication: PublicationInfo | None = Field(default=None, description="Source publication")
    matches_publication: bool | None = Field(default=None)
    license: str | None = Field(default=None, description="License text")

    def get_download_url(self, genome_build: str = "GRCh38") -> str | None:
        """Get the harmonized scoring file download URL for a given genome build."""
        if self.ftp_harmonized_scoring_files is None:
            return self.ftp_scoring_file
        build_info = self.ftp_harmonized_scoring_files.get(genome_build)
        if build_info is not None and build_info.positions is not None:
            return build_info.positions
        return self.ftp_scoring_file


class TraitInfo(BaseModel):
    """Trait metadata from PGS Catalog REST API."""

    id: str = Field(description="EFO trait ID (e.g. EFO_0001645)")
    label: str | None = Field(default=None, description="Trait label")
    description: str | None = Field(default=None, description="Trait description")
    url: str | None = Field(default=None, description="EFO URL")
    trait_categories: list[str] = Field(default_factory=list, description="Trait categories")
    trait_synonyms: list[str] = Field(default_factory=list, description="Trait synonyms")
    associated_pgs_ids: list[str] = Field(
        default_factory=list, description="Associated PGS IDs"
    )
    child_associated_pgs_ids: list[str] = Field(
        default_factory=list, description="Child trait associated PGS IDs"
    )


class EffectSizeInfo(BaseModel):
    """A single effect size or classification accuracy metric."""

    name_short: str = Field(description="Short name (e.g. OR, HR, AUROC, C-index)")
    name_long: str | None = Field(default=None, description="Full metric name")
    estimate: float = Field(description="Point estimate")
    ci_lower: float | None = Field(default=None, description="Lower bound of confidence interval")
    ci_upper: float | None = Field(default=None, description="Upper bound of confidence interval")
    se: float | None = Field(default=None, description="Standard error")


class PerformanceInfo(BaseModel):
    """Performance metrics for a PGS score from PGS Catalog evaluation studies."""

    ppm_id: str = Field(description="Performance Metric ID (PPM)")
    effect_sizes: list[EffectSizeInfo] = Field(default_factory=list)
    class_acc: list[EffectSizeInfo] = Field(default_factory=list)
    sample_number: int | None = Field(default=None, description="Evaluation sample size")
    ancestry_broad: str | None = Field(default=None, description="Broad ancestry of evaluation cohort")
    phenotyping_reported: str | None = Field(default=None, description="Phenotype evaluated")
    covariates: str | None = Field(default=None, description="Covariates used in evaluation")


class ReferenceDistribution(BaseModel):
    """Per-superpopulation PRS distribution statistics from the 1000G reference panel."""

    pgs_id: str = Field(description="PGS Catalog Score ID")
    superpopulation: str = Field(description="1000G superpopulation code (AFR, AMR, EAS, EUR, SAS)")
    mean: float = Field(description="Mean PRS in this ancestry group")
    std: float = Field(description="Standard deviation of PRS in this ancestry group")
    n: int = Field(description="Number of reference individuals in this group")
    median: float | None = Field(default=None, description="Median PRS")
    p5: float | None = Field(default=None, description="5th percentile PRS")
    p25: float | None = Field(default=None, description="25th percentile PRS")
    p75: float | None = Field(default=None, description="75th percentile PRS")
    p95: float | None = Field(default=None, description="95th percentile PRS")


class AbsoluteRisk(BaseModel):
    """Absolute disease risk estimate derived from PRS z-score and prevalence."""

    absolute_risk: float = Field(description="Estimated absolute risk on the scale of population_prevalence (lifetime, point or a cohort case share, as prevalence_type says; e.g. 0.18 = 18%)")
    population_prevalence: float = Field(description="Population baseline prevalence (e.g. 0.11 = 11%)")
    risk_ratio: float = Field(description="Risk ratio vs population average (e.g. 1.64x)")
    method: str = Field(description="Estimation method: 'or_per_sd' or 'auc_bivariate'")
    confidence: str = Field(description="Data quality confidence: 'high', 'moderate', or 'low'")
    prevalence_source: str = Field(description="Where the prevalence data came from")
    prevalence_type: str = Field(description="Type of prevalence: 'lifetime', 'point', or 'cohort'")
    effect_size_citation: str | None = Field(
        default=None,
        description="Paper citation for the OR/AUROC used (e.g. 'Smith et al. 2023, JAMA (PMID: 12345678)')",
    )
    caveats: list[str] = Field(
        default_factory=list,
        description="Warnings about estimation quality (e.g. 'cohort prevalence used, not population')",
    )


class AbsoluteRiskEstimate(BaseModel):
    """A single absolute risk estimate from one specific method and data source."""

    absolute_risk: float = Field(description="Estimated disease probability (0-1), e.g. 0.132 = 13.2%")
    population_prevalence: float = Field(description="Baseline prevalence used, e.g. 0.11 = 11%")
    risk_ratio: float = Field(description="User's risk relative to population average, e.g. 1.20x")
    method: str = Field(description="Estimation method: 'or_per_sd', 'auc_bivariate', 'h2_liability'")
    method_label: str = Field(description="Human-readable label: 'OR per SD', 'AUROC model', 'h² EUR', etc.")
    ancestry: str | None = Field(default=None, description="Ancestry of the data used (EUR, AFR, etc.)")
    h2_value: float | None = Field(default=None, description="h² value used (for h2_liability method)")
    h2_source: str | None = Field(default=None, description="Source of h² data: 'pan_ukbb', 'gwas_atlas'")
    h2_source_detail: str | None = Field(default=None, description="Detailed h² source description")
    confidence: str = Field(description="Data quality: 'high', 'moderate', or 'low'")
    prevalence_source: str = Field(description="Where the prevalence data came from")
    prevalence_type: str = Field(description="Type of prevalence: 'lifetime', 'point', or 'cohort'")
    effect_size_citation: str | None = Field(default=None, description="Paper citation for the effect size")
    caveats: list[str] = Field(default_factory=list, description="Warnings about estimation quality")


class AbsoluteRiskBundle(BaseModel):
    """All available risk estimates for a single PGS score.

    Multiple methods may produce different risk numbers for the same score.
    This bundle presents all of them for transparency, with a recommended
    best estimate and an agreement indicator.
    """

    estimates: list[AbsoluteRiskEstimate] = Field(
        default_factory=list, description="All computed risk estimates"
    )
    best_estimate: AbsoluteRiskEstimate | None = Field(
        default=None, description="System's recommended best estimate"
    )
    agreement: str = Field(
        default="unknown",
        description="How well estimates agree: 'high' (<2pp spread), 'moderate' (2-5pp), 'low' (>5pp)",
    )
    spread_pp: float | None = Field(
        default=None,
        description="Spread between min and max risk estimates in percentage points",
    )
    heritability_status: str = Field(
        default="not_checked",
        description=(
            "h² lookup status: 'used', 'no_mapped_h2', 'table_unavailable', "
            "or 'not_checked'"
        ),
    )
    heritability_detail: str = Field(
        default="",
        description="Plain-language detail about h² usage or why it was unavailable",
    )
    heritability_trait_ids: list[str] = Field(
        default_factory=list,
        description="Trait IDs considered during h² lookup after ontology expansion",
    )
    heritability_values: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Mapped h² values found for the trait (h2_liability, ancestry, source, confidence, "
            "source_detail), kept even when the absolute risk is withheld: h² needs no prevalence"
        ),
    )
    status: str = Field(
        default="unavailable",
        description=(
            "AbsoluteRiskStatus: 'estimated' (estimates hold absolute risks), "
            "'withheld_no_population_prevalence' (the only prevalence is a study's share of cases, "
            "so no absolute figure is given; odds_ratio_vs_average may still be set), "
            "'withheld_sex_specific' (the prevalence is for one sex and does not apply to this person), "
            "'withheld_several_traits' (the score is mapped to several traits, the prevalence is for one), "
            "or 'unavailable'"
        ),
    )
    odds_ratio_vs_average: float | None = Field(
        default=None,
        description=(
            "Odds of the trait at this z-score against the odds of a person at the population mean "
            "(z = 0): OR per SD ** z, or exp(d * z) with d from the AUROC. Needs no prevalence"
        ),
    )
    odds_ratio_method: str | None = Field(
        default=None, description="Where odds_ratio_vs_average came from: 'or_per_sd' or 'auc_bivariate'",
    )
    prevalence_type: str | None = Field(
        default=None, description="Type of the prevalence row looked up: 'lifetime', 'point', 'cohort' or None",
    )
    prevalence_source: str | None = Field(default=None, description="Source of the prevalence row looked up")
    prevalence_source_detail: str | None = Field(default=None, description="Country, years, method and link of that source")
    prevalence_sex: str | None = Field(default=None, description="'male' / 'female' where the prevalence is for one sex only")
    prevalence_age_range: str | None = Field(default=None, description="Ages the prevalence covers, e.g. '65+'")
    prevalence_basis: str = Field(
        default="", description="What the population figure counts, e.g. 'lifetime risk, women'; empty when withheld",
    )


class PercentileResult(BaseModel):
    """Population percentile plus the intermediate statistics used to derive it.

    Returned by ``PRSCatalog.percentile_full()`` so callers get the true z-score
    and reference mean/std directly, instead of re-deriving z by inverting the
    percentile (which is lossy and collapses to 0 at the 0/100 extremes).
    """

    percentile: float | None = Field(
        default=None, description="Population percentile (0-100), or None if unavailable"
    )
    method: str = Field(
        default="unavailable",
        description=(
            "Percentile method (PercentileMethod): 'reference_panel', 'theoretical', "
            "'published_statistics' (a mean and SD the caller took from a publication), "
            "'published_quantiles' (a bracket between published quantiles: percentile is None, "
            "percentile_lower/percentile_upper hold it), 'auroc_approx', or 'unavailable'. "
            "'auroc_approx' identifies an unsupported fallback; its percentile is None."
        ),
    )
    percentile_lower: float | None = Field(
        default=None,
        description=(
            "published_quantiles only: lowest percentile (0-100) the score can hold, the highest "
            "published level whose quantile lies below the score (0 below every quantile)"
        ),
    )
    percentile_upper: float | None = Field(
        default=None,
        description=(
            "published_quantiles only: highest percentile (0-100) the score can hold, the lowest "
            "published level whose quantile lies above the score (100 above every quantile)"
        ),
    )
    z_score: float | None = Field(
        default=None, description="Standardized score (prs_score - reference_mean) / reference_std"
    )
    reference_mean: float | None = Field(
        default=None, description="Reference distribution mean used to standardize the score"
    )
    reference_std: float | None = Field(
        default=None, description="Reference distribution std used to standardize the score"
    )
    ancestry: str | None = Field(
        default=None,
        description="Superpopulation of the reference distribution used (reference_panel method only)",
    )
    panel: str | None = Field(
        default=None, description="Reference panel identifier used (reference_panel method only)"
    )
    reliable: bool = Field(
        default=True,
        description="False when calibration is unavailable or coverage makes the percentile unreliable",
    )
    caveat: str = Field(
        default="", description="Human-readable reliability caveat when reliable is False"
    )
    reference_sex: str | None = Field(
        default=None,
        description=(
            "Sex of the per-sex reference curve used ('male', 'female' or 'all'); None when the "
            "legacy curve was used, which counts a man's X and Y and everyone's MT twice"
        ),
    )
    reference_x_coding: str | None = Field(
        default=None,
        description="X coding of the per-sex reference curve used ('copies' or 'dosage_compensation')",
    )


class PRSResult(BaseModel):
    """Result of a polygenic risk score computation."""

    pgs_id: str = Field(description="PGS Catalog Score ID")
    score: float = Field(description="Computed polygenic risk score")
    variants_matched: int = Field(description="Number of scoring variants matched in VCF")
    variants_total: int = Field(description="Total number of variants in scoring file")
    match_rate: float = Field(description="Fraction of scoring variants matched (0-1)")
    variants_observed: int = Field(
        default=0,
        description="Scoring loci present in the genotype input with a genotype row",
    )
    variants_assumed_hom_ref: int = Field(
        default=0,
        description="Absent loci treated as homozygous-reference under variant-only VCF semantics (always 0 under the strict contract; see variants_callable_reference)",
    )
    variants_unscorable_absent: int = Field(
        default=0,
        description="Absent loci that could not be scored because the reference allele was unknown (strict contract: every absent locus not given a callable reference)",
    )
    variants_no_call: int = Field(
        default=0,
        description="Scoring loci present in the genotype input but carrying a missing/no-call GT",
    )
    variants_allele_mismatch: int = Field(
        default=0,
        description=(
            "Scoring loci whose position has genotype records but none for this variant "
            "(e.g. an SNV row at a called indel sharing its anchor base). They are scored "
            "as absent loci, so they are also counted in variants_assumed_hom_ref or "
            "variants_unscorable_absent"
        ),
    )
    variants_maf_filled: int = Field(
        default=0,
        description="Loci given the population's average dose (ploidy * allelefrequency_effect): absent ones that would be unscorable, and unreadable ones (also counted in variants_no_call)",
    )
    variants_callable_reference: int = Field(
        default=0,
        description=(
            "Strict scoring contract only: absent loci given a hom-ref dose because their "
            "position is in the caller-supplied callable set, their reference allele is "
            "known and the position holds no incompatible record. Always 0 under the "
            "default contract, whose absent hom-ref loci are variants_assumed_hom_ref"
        ),
    )
    variants_ref_resolved_panel: int = Field(
        default=0,
        description="Absent loci whose missing reference allele was resolved from the reference panel .pvar (subset of variants_assumed_hom_ref; strict: of variants_callable_reference)",
    )
    variants_ref_resolved_fasta: int = Field(
        default=0,
        description="Absent loci whose missing reference allele was resolved from the reference FASTA faidx (subset of variants_assumed_hom_ref; strict: of variants_callable_reference)",
    )
    variants_strand_flipped: int = Field(
        default=0,
        description=(
            "Scoring rows given on the reverse strand that were complemented before matching "
            "(just_prs.strand, #16): the panel's SNV site held the complement of the effect allele"
        ),
    )
    weight_mass_matched: float | None = Field(
        default=None,
        description="Sum of |effect_weight| over matched scoring variants (per-dosage formats use max|dosage_k_weight|)",
    )
    weight_mass_total: float | None = Field(
        default=None,
        description="Sum of |effect_weight| over all scoring variants (per-dosage formats use max|dosage_k_weight|)",
    )
    weight_mass_coverage: float | None = Field(
        default=None,
        description="C_wt: weight_mass_matched / weight_mass_total — fraction of total effect-weight mass carried by matched variants",
    )
    panel_score: float | None = Field(
        default=None,
        description=(
            "The score summed over only the rows the reference curves counted (#24): what a "
            "reference-panel percentile compares. Rows the panel does not hold count in "
            "'score' and for nobody on the curve, and a record of another change than the one "
            "the curve counted is no copy of it. None when the per-row panel table was not "
            "used (restoration off, or the table is not on this host)"
        ),
    )
    variants_outside_panel: int | None = Field(
        default=None, description="Scored rows left out of panel_score; None when unknown"
    )
    weight_mass_outside_panel: float | None = Field(
        default=None, description="Sum of |effect_weight| over the rows left out of panel_score; None when unknown"
    )
    genotype_input_mode: str = Field(
        default="plink_present_only",
        description="How absent genotype loci were interpreted during scoring",
    )
    scoring_contract: str = Field(
        default="default",
        description=(
            "ScoringContract the engine followed: 'default' (documented engine behaviour) or "
            "'strict' (just-dna-format's module contract: absent is missing unless proven "
            "callable; no frequency fill)"
        ),
    )
    detected_genome_build: str | None = Field(
        default=None,
        description="Genome build inferred from the VCF header/contigs (None if undetectable or genotypes were pre-normalized)",
    )
    build_mismatch: bool = Field(
        default=False,
        description="True when the detected VCF build differs from the genome_build used for scoring",
    )
    trait_reported: str | None = Field(default=None, description="Reported trait for the score")
    performance: PerformanceInfo | None = Field(
        default=None, description="Best available performance metric from PGS Catalog"
    )
    has_allele_frequencies: bool = Field(
        default=False,
        description="Whether the scoring file contained allelefrequency_effect data",
    )
    karyotype: str | None = Field(
        default=None,
        description=(
            "Sex-chromosome karyotype used for scoring (XX, XY, XXY, X0, unknown); "
            "it sets how many copies non-PAR X, Y and MT have (just_prs.karyotype)"
        ),
    )
    karyotype_source: str | None = Field(
        default=None, description="'provided' by the caller or 'inferred' from the genotypes"
    )
    x_coding: str = Field(
        default="copies",
        description=(
            "How a one-copy region is counted: 'copies' (0..1, a man has one X) or "
            "'dosage_compensation' (0..2, PLINK2 --xchr-model 2 / 1000G pgen parity)"
        ),
    )
    variants_ploidy_conflict: int = Field(
        default=0,
        description=(
            "Present loci whose GT the karyotype rules out (a het on a man's non-PAR X/Y "
            "or MT, any call on Y without a Y). Treated as no-calls, so also counted in "
            "variants_no_call"
        ),
    )
    variants_hemizygous: int = Field(
        default=0,
        description="Scored loci in a one- or zero-copy region (male non-PAR X/Y, MT, a woman's Y)",
    )
    reference_coding_mismatch: bool = Field(
        default=False,
        description=(
            "True when x_coding is 'copies' and hemizygous loci were scored: the 1000G "
            "reference distributions count a man's X twice (pgen stores it 0/2), so a "
            "chrX/Y/MT-weighted percentile is biased until the reference is rescored"
        ),
    )
    model_flags: list[str] = Field(
        default_factory=list,
        description=(
            "ScoringModelFlag values for a scoring model that the additive sum only "
            "approximates (dominant/recessive/interaction/diplotype/haplotype rows, "
            "ratio-scale weights, ignored per-dosage weights). Empty for a plain "
            "additive score. The score is still sum(effect_weight * dosage)"
        ),
    )
    formula_status: str | None = Field(
        default=None,
        description=(
            "FormulaStatus (#23): 'exact' when the engines compute the scoring file's formula "
            "as it defines it, 'approximated' when the file defines another formula (a flagged "
            "model) and the score is the additive sum. Under the strict contract an approximated "
            "score gets no theoretical statistics and no reference percentile. None: a result "
            "written before #23"
        ),
    )
    formula_unsupported_terms: int | None = Field(
        default=None,
        description=(
            "Scoring rows whose formula the engines do not implement: rows marked by a flagged "
            "is_* column, or every row when the flag covers the whole file (ratio weights, "
            "ignored per-dosage weights). 0 for an exact formula"
        ),
    )
    formula_terms_modelled: int | None = Field(
        default=None,
        description=(
            "Rows computed as dominant (min(dose, 1)) or recessive (max(dose - 1, 0)), "
            "as PLINK2 --score computes them, rather than summed additively (#23)."
        ),
    )
    theoretical_mean: float | None = Field(
        default=None,
        description=(
            "Theoretical population mean of the score as computed: sum(w_i * copies_i * p_i) over the "
            "terms the score summed (see theoretical_basis)"
        ),
    )
    theoretical_std: float | None = Field(
        default=None,
        description=(
            "Theoretical population SD of the score as computed: sqrt(sum(w_i^2 * copies_i * p_i * (1-p_i))) "
            "over the genotyped terms the score summed (a frequency-filled term adds no variance)"
        ),
    )
    theoretical_basis: str | None = Field(
        default=None,
        description=(
            "Which terms theoretical_mean/theoretical_std sum over. 'matched_terms' (both "
            "contracts): exactly the terms that contributed a dose, each with its copies, at "
            "the coverage weight_mass_coverage gives (default: observed calls, assumed hom-ref "
            "and frequency-filled loci; strict: observed calls and callable reference). The "
            "percentile method is 'theoretical' (default) or 'theoretical_matched_terms' "
            "(strict). None: no statistics, or a precomputed result written before B4, whose "
            "statistics summed every row with a frequency, matched or not"
        ),
    )
    percentile: float | None = Field(
        default=None,
        description="Estimated population percentile (0-100) from theoretical distribution",
    )
    ancestry: str | None = Field(
        default=None,
        description="Ancestry superpopulation used for percentile (AFR, AMR, EAS, EUR, SAS)",
    )
    percentile_method: str | None = Field(
        default=None,
        description=(
            "Method used to compute percentile (PercentileMethod): 'reference_panel', "
            "'theoretical', 'theoretical_matched_terms' (strict: a distribution recomputed over "
            "the matched terms only, see theoretical_basis), 'published_statistics' or "
            "'published_quantiles' (from percentile_full with a published reference); "
            "'auroc_approx' marks a score with only an AUROC, which gets no percentile"
        ),
    )
    z_score: float | None = Field(
        default=None,
        description="Standardized score (score - reference_mean) / reference_std, set when a percentile was computed",
    )
    reference_mean: float | None = Field(
        default=None, description="Reference/theoretical distribution mean used for the percentile and z-score",
    )
    reference_std: float | None = Field(
        default=None, description="Reference/theoretical distribution std used for the percentile and z-score",
    )
    absolute_risk: AbsoluteRisk | None = Field(
        default=None,
        description="Absolute disease risk estimate based on PRS z-score and prevalence data",
    )
    sample_ancestry: "SampleAncestry | None" = Field(
        default=None,
        description="Inferred genetic ancestry of the sample (super-pop + confidence, fine population, informational mixture); populated when ancestry inference is requested",
    )
    computation_source: str | None = Field(
        default=None,
        description="How this result was obtained: 'precomputed' (HF/local public sample) or 'computed'. Not the UI Native/Harmonized score_source.",
    )
    precomputed_repo: str | None = Field(
        default=None,
        description="Hugging Face dataset repo a precomputed hit came from",
    )
    precomputed_revision: str | None = Field(
        default=None,
        description="Dataset revision for a precomputed hit, when known",
    )
    score_profile_id: str | None = Field(
        default=None,
        description="Published scoring-profile id when the result is a precomputed hit",
    )


class EnrichedPRSResult(BaseModel):
    """Fully enriched PRS result: raw computation + quality, percentile, risk, reference data.

    Produced by ``enrich_prs_result()`` from a ``PRSResult`` plus catalog context.
    Every field the UI needs is present here so consumers (UI, CLI, batch scripts)
    share a single enrichment path.
    """

    pgs_id: str
    trait: str = ""
    trait_reported: str = Field(
        "",
        description="PGS Catalog reported phenotype (the study outcome, not the mapped ontology term)",
    )
    trait_efo: str = Field("", description="EFO trait label (the trait-grouping key the UI selector uses)")
    trait_efo_id: str = Field("", description="EFO/MONDO/OBA/HP trait ontology ID(s) from PGS Catalog")
    score: float = 0.0
    variants_matched: int = 0
    variants_total: int = 0
    match_rate: float = Field(0.0, description="Match rate as percentage 0-100")
    variants_observed: int = 0
    variants_assumed_hom_ref: int = 0
    variants_unscorable_absent: int = 0
    variants_no_call: int = 0
    weight_mass_coverage: float | None = Field(
        default=None,
        description="C_wt: fraction of total effect-weight mass carried by matched variants (0-1)",
    )
    genotype_input_mode: str = ""
    has_allele_frequencies: bool = False
    genome_build: str = ""
    detected_genome_build: str | None = None
    build_mismatch: bool = False
    is_harmonized: bool = Field(
        False,
        description="True if the score's original build differs from the computation build (coordinates are lifted over)",
    )

    # Synthetic quality ranking (0-100)
    synthetic_quality: float = Field(0.0, description="Synthetic quality score for model ranking (0-100)")
    synthetic_quality_label: str = Field("", description="Synthetic quality label: High/Normal/Moderate/Low")
    synthetic_quality_color: str = Field("", description="Semantic color for synthetic quality label")
    quality_tier: str = Field("", description="Quality tier: T1a_auroc, T1b_beta, T2_or_hr, T3_none")
    quality_tier_metric: str = Field("", description="Primary metric for this tier, e.g. 'AUROC=0.72', 'Beta=0.24'")

    # Resolved percentile: the one ``percentile_basis`` prefers, else the other
    percentile: float | None = None
    percentile_method: str = ""
    percentile_basis: PercentileBasis = Field(
        PercentileBasis.REFERENCE_PANEL, description="Which percentile was preferred; percentile_method says which one leads",
    )
    percentile_reference_panel: float | None = Field(
        None, description="Percentile among the reference panel's people of the selected ancestry, whichever leads",
    )
    percentile_theoretical: float | None = Field(
        None, description="Percentile calculated from the scoring file's allele frequencies, whichever leads",
    )
    z_score: float | None = None
    reference_mean: float | None = None
    reference_std: float | None = None
    reference_panel_ancestry: str | None = None
    reference_panel: str | None = None
    percentile_reliable: bool = True
    percentile_caveat: str = ""

    # Quality assessment
    match_color: str = ""
    quality_label: str = ""
    quality_color: str = ""
    summary: str = ""

    # Performance metrics from best evaluation
    effect_size: str = ""
    classification: str = ""
    auroc: float | None = None
    ancestry: str = ""
    n_individuals: int = 0

    # Risk level derived from percentile
    risk_level: str = ""
    risk_level_color: str = ""
    risk_hint: str = ""

    # Per-superpopulation reference percentiles
    selected_ancestry: str = "EUR"
    all_population_percentiles: str = ""
    pct_AFR: float | None = None
    pct_AMR: float | None = None
    pct_EAS: float | None = None
    pct_EUR: float | None = None
    pct_SAS: float | None = None

    # Reference panel status
    reference_status: str = ""
    reference_source: str = ""
    reference_source_code: str = ""
    reference_audit_status: str = ""
    reference_audit_warning_count: int = 0
    reference_audit_error_count: int = 0
    reference_audit_issues: str = ""

    # Absolute risk
    absolute_risk_text: str = ""
    absolute_risk_percent: float | None = None
    population_average_percent: float | None = None
    risk_ratio_value: float | None = None
    absolute_risk_method: str = ""
    absolute_risk_detail: str = ""
    absolute_risk_status: str = "unavailable"
    """``AbsoluteRiskStatus``: a withheld figure shows ``NO_POPULATION_PREVALENCE`` (#19)."""
    prevalence_basis: str = ""
    """What the population figure counts: lifetime risk or current share, the sex and the ages (#22)."""
    karyotype: str | None = None
    """Karyotype the score used; its sex picks the prevalence."""
    odds_ratio_vs_average: float | None = None
    """Odds at this z-score against the odds at the population mean; needs no prevalence."""

    # Heritability
    heritability: str = "N/A"
    heritability_detail: str = ""
    heritability_metrics: list[dict[str, str]] = Field(default_factory=list)

    # Multi-method risk agreement
    risk_agreement: str = ""
    risk_estimates_by_method: dict[str, str] = Field(default_factory=dict)
    risk_estimate_methods: list[str] = Field(default_factory=list)

    # Curated direction (just_prs.score_direction; null = not curated)
    curation_status: str | None = Field(
        None, description="resolved / in_review / no_direction; None when the score is not curated"
    )
    higher_percentile_means: str | None = Field(None, description="Curated: what a higher score means")
    direction: str | None = Field(None, description="increases / decreases (the score's effect on its target)")
    target: str | None = None
    cluster: str | None = Field(None, description="Curated concept key, domain.concept")
    concept_label: str | None = None
    axis: str | None = None
    valence: str | None = Field(None, description="desirable / undesirable / neutral / context_dependent")
    phenotype: str | None = None
    phenotype_label: str | None = None
    phenotype_sign: int | None = None
    polarity: int | None = Field(None, description="+1 when a higher score moves up the concept axis, -1 down")
    annotation_status: str | None = Field(None, description="agent_proposed / human_verified")
    curation_review_reason: str | None = None
    correction_kinds: str | None = Field(None, description="Semicolon-joined correction kinds, e.g. deposit_inverted")


class ArrayPRSResult(PRSResult):
    """PRS result from consumer genotyping array data with coverage and proxy metadata."""

    chip: str = Field(default="", description="Chip identifier (e.g. 'gsa_v3')")
    coverage_ratio: float = Field(
        default=0.0,
        description="Fraction of scoring variants directly typed on the chip (0-1)",
    )
    variants_proxied: int = Field(
        default=0,
        description="Scoring variants recovered via LD-proxy substitution",
    )
    effective_coverage: float = Field(
        default=0.0,
        description="(typed + proxied + maf_filled) / total — effective variant coverage after all recovery methods",
    )
    coverage_tier: str = Field(
        default="unreliable",
        description="Coverage quality tier: 'reliable' (>=90%), 'usable' (>=60%), 'low' (>=40%), 'unreliable' (<40%)",
    )
    proxy_r2_mean: float | None = Field(
        default=None,
        description="Mean LD r² of used proxy variants",
    )
    score_uncorrected: float = Field(
        default=0.0,
        description="Raw PRS score before LD-proxy weight adjustment",
    )
    source_build: str | None = Field(
        default=None,
        description="Native genome build of the array coordinates before any liftover (e.g. GRCh37)",
    )
    lifted_to_build: str | None = Field(
        default=None,
        description="Target build the genotypes were lifted to before scoring (None if no liftover was applied)",
    )
    genotypes_lift_dropped: int = Field(
        default=0,
        description="Genotype records dropped during coordinate liftover (chain gap / strand flip); honestly unscorable, never assumed hom-ref",
    )


@dataclass
class ChipGeneration:
    """Detected consumer genotyping chip generation from raw array data."""

    chip_id: str
    platform: str
    generation_label: str
    ld_proxy_available: bool
    marker_count: int


# Coverage tier thresholds for array scoring
COVERAGE_TIERS: dict[str, float] = {
    "reliable": 0.90,
    "usable": 0.60,
    "low": 0.40,
}


def classify_coverage_tier(effective_coverage: float) -> str:
    """Classify effective coverage into a quality tier."""
    for tier, threshold in COVERAGE_TIERS.items():
        if effective_coverage >= threshold:
            return tier
    return "unreliable"


class PRSBatchOutcome(BaseModel):
    """Per-ID outcome from a batch PRS computation."""

    pgs_id: str = Field(description="PGS Catalog Score ID")
    status: str = Field(description="'ok', 'failed', or 'cache_repaired'")
    error: str | None = Field(default=None, description="Error message if status is 'failed'")
    attempts: int = Field(default=1, description="Number of attempts (2 if cache was repaired)")


class PRSBatchResult(BaseModel):
    """Result of a batch PRS computation with per-ID error tracking."""

    results: list["PRSResult"] = Field(default_factory=list, description="Successfully computed results")
    outcomes: list[PRSBatchOutcome] = Field(default_factory=list, description="Per-ID status/error tracking")
    n_total: int = Field(default=0, description="Total IDs attempted")
    n_ok: int = Field(default=0, description="Successfully computed")
    n_failed: int = Field(default=0, description="Failed IDs")
    failed_ids: list[str] = Field(default_factory=list, description="PGS IDs that failed")


class AncestryInference(BaseModel):
    """Inferred genetic ancestry of a single sample (Level-1 super-population call).

    Produced by ``PRSCatalog.infer_ancestry()`` / ``just_prs.ancestry_adapter.infer_ancestry``.
    ``probabilities`` are classifier posteriors (NOT genome-fraction admixture);
    ``mixture`` is the forward-compatible admixture-fraction field, left None at
    Level 1 and populated later by a proportions estimator (e.g. the Prive reference).
    """

    panel: str = Field(description="Reference panel identifier (e.g. '1000g', 'hgdp_1kg')")
    genome_build: str = Field(description="Genome build the sample was projected in")
    superpopulation: str = Field(
        description="Predicted super-population (AFR/AMR/EAS/EUR/SAS) or 'UNKNOWN'"
    )
    probabilities: dict[str, float] = Field(
        default_factory=dict, description="Classifier posterior per super-population (sums ~1)"
    )
    pc_coords: list[float] = Field(
        default_factory=list, description="Projected principal-component coordinates"
    )
    n_variants_used: int = Field(default=0, description="Model sites matched in the sample")
    n_variants_model: int = Field(default=0, description="Total sites in the ancestry model")
    coverage: float = Field(default=0.0, description="n_variants_used / n_variants_model")
    confidence: float = Field(
        default=0.0, description="Top-class posterior (0-1); low => unreliable / UNKNOWN"
    )
    fine_population: str | None = Field(
        default=None, description="Finer population call where the panel supports it"
    )
    mixture: dict[str, float] | None = Field(
        default=None,
        description="Ancestry FRACTIONS summing to ~1 (admixture); None at Level 1",
    )
    mixture_method: str | None = Field(
        default=None, description="Provenance of `mixture`: 'pca_nnls' | 'prive_qp' | None"
    )


class SampleAncestry(BaseModel):
    """Compact inferred-ancestry summary attached to a PRS result (advisory metadata).

    A flat, UI-friendly projection of the richer ``AncestryConsensus`` /
    ``AncestryInference``: the consensus super-population with its confidence, the
    finest within-continent call available (with its own confidence and source panel),
    and — purely informational — the admixture-style proportions. Fine-population calls
    should be read together with ``fine_mixture`` (the soft distribution), not as a hard
    label: tight-cluster regions (e.g. East-Slavic Russian/Ukrainian/Belarusian) collapse
    to the plurality in the hard call while the mixture stays informative.
    """

    superpopulation: str = Field(
        description="Consensus super-population (AFR/AMR/EAS/EUR/SAS) or 'UNKNOWN'"
    )
    confidence: float = Field(
        default=0.0, description="Consensus posterior of the super-population label (0-1)"
    )
    fine_population: str | None = Field(
        default=None, description="Finest within-continent population call available"
    )
    fine_confidence: float | None = Field(
        default=None, description="Confidence (top-class posterior) of the fine call"
    )
    fine_panel: str | None = Field(
        default=None, description="Panel that produced the fine-population call"
    )
    fine_mixture: dict[str, float] | None = Field(
        default=None,
        description="Informational soft proportions behind the fine call (sums ~1)",
    )
    mixture: dict[str, float] | None = Field(
        default=None,
        description="Informational super-population proportions (admixture fractions; sums ~1)",
    )
    mixture_method: str | None = Field(
        default=None, description="Provenance of `mixture`: 'consensus' | 'pca_nnls' | 'prive_qp'"
    )
    source: str = Field(
        default="consensus", description="'consensus' (fused) or a single panel name"
    )
    panels: list[str] = Field(
        default_factory=list, description="Panels fused into the consensus"
    )
    n_methods: int = Field(default=0, description="Number of methods fused into the consensus")


class AncestryConsensus(BaseModel):
    """Continental support pooled by just-vcf across overlapping panels.

    Methods retain the individual readings for display. Their count is
    distinct from the number of independent witnesses.
    """

    consensus_superpopulation: str = Field(
        description="Fused consensus super-population (AFR/AMR/EAS/EUR/SAS) or 'UNKNOWN'"
    )
    posterior: dict[str, float] = Field(
        default_factory=dict, description="Consensus posterior over canonical super-pops"
    )
    confidence: float = Field(default=0.0, description="Posterior of the consensus label")
    methods: list[dict] = Field(
        default_factory=list,
        description="Fused inputs: [{panel, method, superpopulation, distribution}]",
    )
    per_panel: dict[str, "AncestryInference"] = Field(
        default_factory=dict, description="Per-panel single-model inferences"
    )


class AncestryCoherence(BaseModel):
    """Score x sample x reference-panel ancestry coherence verdict (advisory).

    Compares the sample's inferred super-population against the score's development
    ancestry and the percentile reference panel's ancestry, all in the broad
    super-population vocabulary. Advisory only (a reliability caveat), never a hard block.
    """

    level: str = Field(
        description="coherent | panel_mismatch | dev_mismatch | both | unknown"
    )
    sample_superpopulation: str | None = Field(
        default=None, description="Sample's inferred super-population"
    )
    panel_ancestry: str | None = Field(
        default=None, description="Percentile reference-panel ancestry (broad)"
    )
    dev_ancestry: str | None = Field(
        default=None, description="Score's dominant development ancestry (broad)"
    )
    dev_sample_fraction: float | None = Field(
        default=None,
        description="Fraction of the score's development cohort matching the sample's ancestry",
    )
    reliable: bool = Field(
        default=True, description="False when an ancestry mismatch likely degrades the percentile"
    )
    message: str = Field(default="", description="Plain-English explanation for the user")


# Resolve the forward reference from PRSResult.sample_ancestry (SampleAncestry is
# defined after PRSResult in this module).
PRSResult.model_rebuild()
