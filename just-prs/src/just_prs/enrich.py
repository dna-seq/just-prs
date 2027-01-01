"""Pure enrichment of a PRSResult with catalog context: percentiles, quality, risk, heritability.

No Reflex dependency.  The single entry point ``enrich_prs_result()`` accepts
all dependencies as parameters and returns an ``EnrichedPRSResult`` — shared
between the web UI, CLI, and batch scripts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl

from just_prs.absolute_risk import (
    NO_POPULATION_PREVALENCE,
    SEVERAL_TRAITS,
    SEVERAL_TRAITS_CAVEAT,
    WITHHELD_CAVEAT,
    _norm_ppf,
    absolute_risk_text,
    sex_from_karyotype,
    sex_specific_text,
)
from just_prs.models import AbsoluteRiskStatus, EnrichedPRSResult, PercentileBasis, PercentileMethod, PRSResult
from just_prs.prs import (
    MATCHED_TERMS_PERCENTILE_METHOD,
    FormulaStatus,
    ScoringContract,
    strict_coverage_is_full,
)
from just_prs.prs_catalog import MIN_RELIABLE_WEIGHT_MASS_COVERAGE
from just_prs.quality import (
    classify_model_quality,
    classify_synthetic_quality,
    format_classification,
    format_effect_size,
    interpret_prs_result,
    synthetic_quality_score,
    synthetic_quality_tier,
)
from just_prs.reference import SUPERPOPULATIONS
from just_prs.score_direction import (
    SCORE_DIRECTION_COLUMNS,
    curation_status,
    direction_tone,
    is_resolved,
)

if TYPE_CHECKING:
    from just_prs.prs_catalog import PRSCatalog

SUPERPOPULATION_LABELS: dict[str, str] = {
    "AFR": "African",
    "AMR": "Admixed American",
    "EAS": "East Asian",
    "EUR": "European",
    "SAS": "South Asian",
}
MIN_PERCENTILE_MATCH_RATE = 0.50
# Below this share of a score's weight, a partial sum set against real people's full sums
# is said beside the percentile when the calculated one, free of that, exists (desk #1531).
FULL_ENOUGH_WEIGHT_COVERAGE = 0.95


def _partial_sum_note(coverage: float | None, panel: float | None, theoretical: float | None, method: str) -> str:
    if method != PercentileMethod.REFERENCE_PANEL or panel is None or theoretical is None:
        return ""
    if coverage is None or coverage >= FULL_ENOUGH_WEIGHT_COVERAGE:
        return ""
    return (
        f"Your file covers {coverage * 100:.0f}% of this score's weight, and this percentile compares your partial sum "
        f"with other people's full sums, so it can be far off. Calculated for just the places you have, it is {theoretical:.1f}%."
    )


def _percentile_allowed(weight_mass_coverage: float | None, match_rate: float) -> bool:
    """Whether to resolve a percentile for a score on a given genome.

    Judged on weight-mass coverage (C_wt) when known: a genome-wide score near
    its achievable weight-mass ceiling is trustworthy even at modest variant-
    *count* coverage, while a tiny score missing one high-|β| variant is not.
    Gating on the count ``match_rate`` inverts this (F9/F20), so when C_wt is
    known we always resolve the percentile and let ``percentile_full`` flag a
    low-C_wt value as unreliable (the value is kept and surfaced with a caveat,
    never silently dropped). Only when C_wt is unavailable — dosage / no-weight
    scoring formats carry no weight mass — do we fall back to the legacy count
    gate.
    """
    if weight_mass_coverage is not None:
        return True
    return match_rate >= MIN_PERCENTILE_MATCH_RATE


def enrich_prs_result(
    result: PRSResult,
    catalog: PRSCatalog,
    best_perf_df: pl.DataFrame,
    genome_build: str = "GRCh38",
    selected_ancestry: str = "EUR",
    compute_all_populations: bool = True,
    is_harmonized: bool = False,
    percentile_basis: PercentileBasis | str = PercentileBasis.REFERENCE_PANEL,
) -> EnrichedPRSResult:
    """Enrich a raw PRS computation result with quality, percentile, risk and reference data.

    This replicates the full enrichment logic that the UI performs inline,
    producing a single structured result suitable for display, CSV export,
    or parquet storage.

    Args:
        result: Raw PRS computation result from ``compute_prs()``.
        catalog: ``PRSCatalog`` instance (used for percentile, absolute risk,
            reference status lookups).
        best_perf_df: Pre-collected ``catalog.best_performance().collect()``
            DataFrame — passed in so callers load it once per batch.
        genome_build: Genome build used for computation.
        selected_ancestry: Default ancestry for percentile lookup.
        compute_all_populations: If True, fetch percentiles for all 1000G
            superpopulations.
        percentile_basis: Which percentile leads when the score has both: the
            reference panel's (default, real people) or the one calculated from
            the scoring file's allele frequencies. The other is the fallback, and
            both are kept on the result.

    Returns:
        Fully enriched result with all fields populated.
    """
    match_pct = round(result.match_rate * 100, 1)
    match_color = "red" if match_pct < 10 else ("orange" if match_pct < 50 else "green")

    # --- EFO label + ID from catalog ---
    score_info = catalog.score_info_row(result.pgs_id)
    trait_efo_id = str(score_info.get("trait_efo_id") or "") if score_info else ""
    trait_efo = str(score_info.get("trait_efo") or "") if score_info else ""
    catalog_reported = str(score_info.get("trait_reported") or "") if score_info else ""
    trait_reported = catalog_reported or (result.trait_reported or "")

    # Gate the percentile on weight-mass coverage (C_wt), not count match_rate
    # (F9/F20) — see _percentile_allowed.
    percentile_allowed = _percentile_allowed(
        result.weight_mass_coverage, result.match_rate
    )
    # A partial strict sum carries no full-score statistic: no reference
    # percentile, for any population. Its own percentile against a distribution
    # recomputed over exactly its matched terms (A4) is kept, labelled as such.
    strict_partial = (
        result.scoring_contract == ScoringContract.STRICT
        and not strict_coverage_is_full(result.weight_mass_coverage)
    )
    matched_terms_percentile = (
        strict_partial
        and result.percentile is not None
        and result.percentile_method == MATCHED_TERMS_PERCENTILE_METHOD
    )
    # Strict scores a model as its file defines it, or claims no scale (#23): an
    # approximated formula's additive sum gets no reference percentile either.
    strict_unsupported = (
        result.scoring_contract == ScoringContract.STRICT
        and result.formula_status == FormulaStatus.APPROXIMATED
    )
    if strict_partial or strict_unsupported:
        percentile_allowed = False
    # A score whose dominant / recessive rows the engines model (#23) is not the
    # score a reference curve scored before #23 summed additively.
    curve_sums_modelled_rows = bool(result.formula_terms_modelled) and not catalog.reference_curve_models_formula(
        result.pgs_id
    )
    curve_mismatch_caveat = (
        f"This score's {result.formula_terms_modelled} dominant/recessive rows are computed as the scoring "
        "file defines them, but the published reference curve summed them additively, so the reference "
        "percentile is of a slightly different score."
    )

    # --- Percentile resolution: the preferred basis, else the other ---
    basis = PercentileBasis(percentile_basis)
    pct_panel: float | None = None
    pct_theoretical = result.percentile if percentile_allowed or matched_terms_percentile else None
    pct_value = result.percentile
    pct_method = result.percentile_method or (
        "theoretical" if result.has_allele_frequencies else ""
    )
    z_val = result.z_score
    ref_mean = result.reference_mean
    ref_std = result.reference_std
    ref_panel_ancestry: str | None = None
    ref_panel: str | None = None
    pct_reliable = True
    pct_caveat = ""
    if matched_terms_percentile:
        coverage_pct = (result.weight_mass_coverage or 0.0) * 100
        pct_reliable = False
        pct_caveat = (
            f"Strict scoring: the scored variants carry {coverage_pct:.0f}% of this score's "
            "effect-weight mass. The percentile places the partial sum on a theoretical "
            "distribution recomputed from the scoring file's allele frequencies over those "
            "variants only; it is not a published or reference-panel population percentile."
        )
    elif not percentile_allowed:
        pct_value = None
        pct_method = (
            "strict_unsupported_formula" if strict_unsupported
            else "strict_partial_score" if strict_partial
            else "insufficient_coverage"
        )
        z_val = None
        ref_mean = None
        ref_std = None
        if strict_unsupported:
            pct_reliable = False
            pct_caveat = (
                "Strict scoring: this scoring file defines a formula the engines do not compute "
                f"({', '.join(result.model_flags)}); its additive sum is an approximation and has "
                "no population percentile."
            )
        elif strict_partial:
            pct_reliable = False
            pct_caveat = (
                "Strict scoring: observed calls and callable-reference loci carry only part "
                "of this score's effect-weight mass, and a partial sum has no population "
                "percentile."
            )
    elif curve_sums_modelled_rows and result.scoring_contract == ScoringContract.STRICT:
        # Strict places a score only on a distribution of that score (#23): its own
        # calculated one, never a curve that summed other terms.
        percentile_allowed = False
        if pct_value is None:
            pct_method = "strict_unsupported_formula"
            z_val = ref_mean = ref_std = None
            pct_reliable = False
            pct_caveat = curve_mismatch_caveat
    else:
        pr = catalog.percentile_full(
            result.score,
            result.pgs_id,
            ancestry=selected_ancestry,
            weight_mass_coverage=result.weight_mass_coverage,
            karyotype=result.karyotype,
            x_coding=result.x_coding,
            panel_score=result.panel_score,
        )
        if pr.method == PercentileMethod.REFERENCE_PANEL:
            pct_panel = pr.percentile
        if pct_value is None or (pct_panel is not None and basis == PercentileBasis.REFERENCE_PANEL):
            pct_value = pr.percentile
            pct_method = pr.method
            z_val = pr.z_score
            ref_mean = pr.reference_mean
            ref_std = pr.reference_std
            ref_panel_ancestry = pr.ancestry
            ref_panel = pr.panel
            pct_reliable = pr.reliable
            pct_caveat = pr.caveat
            if curve_sums_modelled_rows and pct_value is not None:
                pct_caveat = f"{pct_caveat} {curve_mismatch_caveat}".strip()

    # The theoretical percentile carried on the result (has_allele_frequencies)
    # bypasses percentile_full, so apply the same C_wt reliability flag here so
    # both percentile paths agree.
    if (
        pct_value is not None
        and result.weight_mass_coverage is not None
        and result.weight_mass_coverage < MIN_RELIABLE_WEIGHT_MASS_COVERAGE
    ):
        pct_reliable = False
        if not pct_caveat:
            pct_caveat = (
                f"Only {result.weight_mass_coverage * 100:.0f}% of this score's "
                f"effect-weight mass was matched in this genome (C_wt). The "
                f"percentile is likely a low-coverage artifact, not an "
                f"authoritative population position."
            )

    # --- Per-population percentiles ---
    all_pop_values: dict[str, float] = {}
    if compute_all_populations and percentile_allowed:
        all_pop_values = _all_population_percentiles(
            catalog, result.score, result.pgs_id, karyotype=result.karyotype, x_coding=result.x_coding,
            panel_score=result.panel_score,
        )
    all_pop_text = (
        ", ".join(f"{sp}: {pct:.1f}%" for sp, pct in sorted(all_pop_values.items()))
        if all_pop_values
        else ""
    )

    # --- Performance metrics ---
    auroc_val: float | None = None
    effect_size_str = ""
    classification_str = ""
    ancestry_str = ""
    n_individuals: int | None = None

    perf_rows = best_perf_df.filter(pl.col("pgs_id") == result.pgs_id)
    perf_dict: dict = {}
    if perf_rows.height > 0:
        perf_dict = perf_rows.row(0, named=True)
        effect_size_str = format_effect_size(perf_dict) or ""
        classification_str = format_classification(perf_dict) or ""
        auroc_val = perf_dict.get("auroc_estimate")
        ancestry_str = perf_dict.get("ancestry_broad") or ""
        n_individuals = perf_dict.get("n_individuals")

    # --- Synthetic quality score and tier ---
    # Compound score from docs/prs-quality-score.md:
    #   100 × discrimination × cohort × match × penalty
    # After a genome is scored, match is this sample's weight-mass coverage
    # (C_wt), falling back to count match_rate.  Metadata-only browse still
    # omits match (factor 1.0).
    sq_auroc = perf_dict.get("auroc_estimate") if perf_dict else None
    sq_cindex = perf_dict.get("cindex_estimate") if perf_dict else None
    sq_or = perf_dict.get("or_estimate") if perf_dict else None
    sq_hr = perf_dict.get("hr_estimate") if perf_dict else None
    sq_beta = perf_dict.get("beta_estimate") if perf_dict else None
    sq_n = perf_dict.get("n_individuals") if perf_dict else None
    quality_coverage = (
        result.weight_mass_coverage
        if result.weight_mass_coverage is not None
        else result.match_rate
    )

    sq_score = synthetic_quality_score(
        auroc=sq_auroc, cindex=sq_cindex,
        or_estimate=sq_or, hr_estimate=sq_hr,
        beta_estimate=sq_beta, n_individuals=sq_n,
        match_rate=quality_coverage,
        is_harmonized=is_harmonized,
    )
    sq_label, sq_color = classify_synthetic_quality(sq_score)
    q_tier, q_tier_metric = synthetic_quality_tier(
        auroc=sq_auroc, cindex=sq_cindex,
        or_estimate=sq_or, hr_estimate=sq_hr,
        beta_estimate=sq_beta,
    )

    # --- Quality ---
    interp = interpret_prs_result(
        pct_value,
        result.match_rate,
        auroc_val,
        percentile_method=pct_method,
        reliable=pct_reliable,
        caveat=pct_caveat,
    )
    partial_note = _partial_sum_note(result.weight_mass_coverage, pct_panel, pct_theoretical, pct_method)
    if partial_note:
        pct_caveat = f"{pct_caveat} {partial_note}".strip()
        interp["summary"] = f"{interp['summary']} {partial_note}"
    # Coarse High still requires well-covered + AUROC ≥ 0.7.  Continuous
    # traits without AUROC land Moderate even when the compound score is high.
    quality_label, quality_color = classify_model_quality(
        quality_coverage, auroc_val, is_harmonized=is_harmonized
    )

    # --- Reference status (after percentile lookups which may trigger HF refresh) ---
    ref_status = catalog.reference_data_status(result.pgs_id, panel="1000g")
    ref_superpops: list[str] = list(ref_status["available_superpopulations"])
    ref_has_data = bool(ref_status["has_reference_data"])
    ref_source_label = str(ref_status["source_label"])
    ref_source_code = str(ref_status["source_code"])
    ref_audit_issues = ref_status.get("audit_issues", [])
    ref_audit_issues_text = (
        ", ".join(str(issue) for issue in ref_audit_issues)
        if isinstance(ref_audit_issues, list)
        else str(ref_audit_issues or "")
    )

    if all_pop_values:
        ref_has_data = True
        ref_superpops = sorted(set(ref_superpops) | set(all_pop_values.keys()))

    ref_status_text = (
        f"precomputed ({', '.join(ref_superpops)})" if ref_has_data else "not precomputed"
    )

    # --- Curated direction (AGENTS.md "Consuming curated directions", rule 4) ---
    curated = {column: (score_info or {}).get(column) for column in SCORE_DIRECTION_COLUMNS}

    # --- Risk level ---
    risk_level, risk_level_color = _risk_level_from_percentile(pct_value, curated)

    # --- Risk hint ---
    risk_hint = _build_risk_hint(
        result, pct_value, risk_level, ancestry_str, selected_ancestry,
        all_pop_text, ref_has_data, ref_source_label, compute_all_populations,
        curated,
    )

    # --- Absolute risk & heritability ---
    # Prefer the TRUE z-score from percentile_full (score - mean)/std; fall back to
    # inverting the percentile only when no true z is available. The inversion is
    # lossy and collapses to 0 at the 0/100 extremes, so it is the last resort.
    z_score = z_val if z_val is not None else _compute_z_score(pct_value)
    abs_risk = _enrich_absolute_risk(
        catalog, result.pgs_id, z_score, selected_ancestry=selected_ancestry,
        sex=sex_from_karyotype(result.karyotype),
    )

    return EnrichedPRSResult(
        pgs_id=result.pgs_id,
        trait=trait_reported,
        trait_reported=trait_reported,
        trait_efo=trait_efo,
        trait_efo_id=trait_efo_id,
        score=round(result.score, 6),
        variants_matched=result.variants_matched,
        variants_total=result.variants_total,
        variants_observed=result.variants_observed,
        variants_assumed_hom_ref=result.variants_assumed_hom_ref,
        variants_unscorable_absent=result.variants_unscorable_absent,
        variants_no_call=result.variants_no_call,
        weight_mass_coverage=result.weight_mass_coverage,
        genotype_input_mode=result.genotype_input_mode,
        detected_genome_build=result.detected_genome_build,
        build_mismatch=result.build_mismatch,
        match_rate=match_pct,
        has_allele_frequencies=result.has_allele_frequencies,
        genome_build=genome_build,
        is_harmonized=is_harmonized,
        synthetic_quality=sq_score,
        synthetic_quality_label=sq_label,
        synthetic_quality_color=sq_color,
        quality_tier=q_tier,
        quality_tier_metric=q_tier_metric,
        percentile=pct_value,
        percentile_method=pct_method or "",
        percentile_basis=basis,
        percentile_reference_panel=pct_panel,
        percentile_theoretical=pct_theoretical,
        z_score=z_val,
        reference_mean=ref_mean,
        reference_std=ref_std,
        reference_panel_ancestry=ref_panel_ancestry,
        reference_panel=ref_panel,
        percentile_reliable=pct_reliable,
        percentile_caveat=pct_caveat,
        match_color=match_color,
        quality_label=quality_label,
        quality_color=quality_color,
        summary=interp["summary"],
        effect_size=effect_size_str,
        classification=classification_str,
        auroc=auroc_val,
        ancestry=ancestry_str,
        n_individuals=n_individuals if n_individuals is not None else 0,
        risk_level=risk_level,
        risk_level_color=risk_level_color,
        risk_hint=risk_hint,
        selected_ancestry=selected_ancestry,
        all_population_percentiles=all_pop_text,
        pct_AFR=all_pop_values.get("AFR"),
        pct_AMR=all_pop_values.get("AMR"),
        pct_EAS=all_pop_values.get("EAS"),
        pct_EUR=all_pop_values.get("EUR"),
        pct_SAS=all_pop_values.get("SAS"),
        reference_status=ref_status_text,
        reference_source=ref_source_label,
        reference_source_code=ref_source_code,
        reference_audit_status=str(ref_status.get("audit_status") or ""),
        reference_audit_warning_count=int(ref_status.get("audit_warning_count") or 0),
        reference_audit_error_count=int(ref_status.get("audit_error_count") or 0),
        reference_audit_issues=ref_audit_issues_text,
        absolute_risk_text=abs_risk["absolute_risk_text"],
        absolute_risk_percent=abs_risk["absolute_risk_percent"],
        population_average_percent=abs_risk["population_average_percent"],
        risk_ratio_value=abs_risk["risk_ratio_value"],
        absolute_risk_method=abs_risk["absolute_risk_method"],
        absolute_risk_detail=abs_risk["absolute_risk_detail"],
        heritability=abs_risk["heritability"],
        heritability_detail=abs_risk["heritability_detail"],
        heritability_metrics=abs_risk["heritability_metrics"],
        risk_agreement=abs_risk["risk_agreement"],
        risk_estimates_by_method=abs_risk["risk_estimates_by_method"],
        risk_estimate_methods=abs_risk["risk_estimate_methods"],
        absolute_risk_status=abs_risk["absolute_risk_status"],
        odds_ratio_vs_average=abs_risk["odds_ratio_vs_average"],
        prevalence_basis=abs_risk["prevalence_basis"],
        karyotype=result.karyotype,
        **curated,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _all_population_percentiles(
    catalog: PRSCatalog,
    score: float,
    pgs_id: str,
    karyotype: str | None = None,
    x_coding: str | None = None,
    panel_score: float | None = None,
) -> dict[str, float]:
    values: dict[str, float] = {}
    for sp in SUPERPOPULATIONS:
        pct, method = catalog.percentile(
            score, pgs_id, ancestry=sp, karyotype=karyotype, x_coding=x_coding, panel_score=panel_score
        )
        if pct is not None and method == "reference_panel":
            values[sp] = round(pct, 1)
    return values


def _compute_z_score(pct_value: float | None) -> float | None:
    """Invert a percentile to a z-score.

    Extremes are clamped to ``(0.1, 99.9)`` so a 0th/100th percentile does not
    collapse to z=0 (which would fake a 1.00x risk ratio).
    """
    if pct_value is None:
        return None
    try:
        clamped = min(99.9, max(0.1, float(pct_value)))
        return _norm_ppf(clamped / 100.0)
    except (TypeError, ValueError):
        return None


_TONE_COLORS: dict[str, str] = {"danger": "red", "warning": "orange", "good": "green", "neutral": "gray"}


def _risk_level_from_percentile(
    pct_value: float | None, curated: dict[str, Any] | None = None
) -> tuple[str, str]:
    """Percentile band label + colour.

    A score with a resolved curated direction is described by what its percentile
    means ("High score: more LDL cholesterol") and coloured by valence (red only for
    the alarming end, green for the favourable end, grey for neutral concepts).
    Uncurated scores keep the legacy predisposition wording.
    """
    if pct_value is None:
        return "", "gray"
    if curated and is_resolved(curated):
        target = str(curated.get("target") or "").strip()
        increases = str(curated.get("direction") or "") == "increases"
        if pct_value >= 90:
            band, high = "High score", True
        elif pct_value >= 75:
            band, high = "Above-average score", True
        elif pct_value >= 25:
            band, high = "Average score", None
        else:
            band, high = "Below-average score", False
        label = band if high is None or not target else f"{band}: {'more' if high == increases else 'less'} {target}"
        return label, _TONE_COLORS[direction_tone(pct_value, curated)]
    if pct_value >= 90:
        return "High predisposition", "red"
    if pct_value >= 75:
        return "Above average predisposition", "orange"
    if pct_value >= 25:
        return "Average predisposition", "gray"
    return "Below average predisposition", "blue"


def _build_risk_hint(
    result: PRSResult,
    pct_value: float | None,
    risk_level: str,
    ancestry_str: str,
    selected_ancestry: str,
    all_pop_text: str,
    ref_has_data: bool,
    ref_source_label: str,
    compute_all_populations: bool,
    curated: dict[str, Any] | None = None,
) -> str:
    trait_name = result.trait_reported or result.pgs_id
    pop_label = ancestry_str or selected_ancestry or "the reference population"

    if pct_value is not None:
        pct_int = int(pct_value)
        sfx = "th"
        if pct_int % 100 not in (11, 12, 13):
            sfx = {1: "st", 2: "nd", 3: "rd"}.get(pct_int % 10, "th")
        status = curation_status(curated or {})
        means = str((curated or {}).get("higher_percentile_means") or "")
        if status == "resolved" and means:
            direction_sentence = f"For this score, {means} (curated from its paper)."
        elif status == "in_review" and means:
            direction_sentence = f"Proposed for this score, still in curation review: {means}."
        else:
            direction_sentence = (
                "This score's direction is not curated yet; for most PRS models a higher "
                "percentile means more genetic variants associated with increased risk."
            )
        hint = (
            f"Your PRS for {trait_name} is at the {pct_int}{sfx} percentile — "
            f"{risk_level.lower()} compared to the {pop_label} reference population. "
            f"{direction_sentence}"
        )
        if all_pop_text:
            hint += f" Available 1000G population percentiles: {all_pop_text}."
    else:
        hint = (
            f"No reference percentile is available for {trait_name}. "
            "The raw score is model-specific and cannot be read as protective or risky "
            "without a population reference. Try selecting a different ancestry or "
            "checking whether a reference panel exists for this score."
        )
        if compute_all_populations:
            hint += (
                " All-population lookup is enabled, but no 1000G reference "
                "distribution is currently available for this PGS ID."
            )

    if ref_has_data:
        hint += (
            f" Reference distributions source: {ref_source_label}. "
            "These are precomputed from reference panel scoring and are not "
            "provided directly by the PGS Catalog API."
        )
    else:
        hint += (
            f" Reference distributions source status: {ref_source_label}. "
            "A theoretical percentile requires explicit population mean/SD; "
            "AUROC alone cannot establish a population percentile."
        )
    return hint


_ODDS_METHOD_LABELS = {"or_per_sd": "OR per SD", "auc_bivariate": "AUROC model"}


def _enrich_absolute_risk(
    catalog: PRSCatalog,
    pgs_id: str,
    z_score: float | None,
    selected_ancestry: str = "EUR",
    *, allow_network: bool = True,
    sex: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "absolute_risk_text": "",
        "absolute_risk_percent": None,
        "population_average_percent": None,
        "risk_ratio_value": None,
        "absolute_risk_method": "",
        "absolute_risk_detail": "",
        "heritability": "N/A",
        "heritability_detail": "Absolute risk was not computed, so h²-liability was not checked.",
        "heritability_metrics": [],
        "risk_agreement": "",
        "risk_estimates_by_method": {},
        "risk_estimate_methods": [],
        "absolute_risk_status": AbsoluteRiskStatus.UNAVAILABLE.value,
        "odds_ratio_vs_average": None,
        "prevalence_basis": "",
    }
    if z_score is None:
        return out

    bundle = catalog.absolute_risk_bundle(
        pgs_id, z_score, sex=sex, selected_ancestry=selected_ancestry, allow_network=allow_network,
    )
    sex_specific = bundle.status == AbsoluteRiskStatus.WITHHELD_SEX_SPECIFIC
    several_traits = bundle.status == AbsoluteRiskStatus.WITHHELD_SEVERAL_TRAITS
    withheld_text = (
        sex_specific_text(bundle.prevalence_sex) if sex_specific
        else SEVERAL_TRAITS if several_traits else NO_POPULATION_PREVALENCE
    )

    # --- Heritability ---
    from just_prs.trait_summary import sort_by_selected_ancestry

    out["absolute_risk_status"] = str(bundle.status)
    out["odds_ratio_vs_average"] = bundle.odds_ratio_vs_average
    out["prevalence_basis"] = bundle.prevalence_basis
    h2_estimates = [est for est in bundle.estimates if est.h2_value is not None]
    heritability_metrics: list[dict[str, str]] = []
    if not h2_estimates and bundle.heritability_values:
        # Absolute figures withheld (#19): the h² values need no prevalence, so they stay.
        h_parts_withheld = [
            "h² means population-level heritability: the fraction of trait variation "
            "statistically associated with genetic differences in a studied population, "
            "not an individual causal percentage."
        ]
        for value in bundle.heritability_values:
            ancestry = value.get("ancestry")
            h2_val = float(value["h2_liability"])
            source_label = str(value.get("source") or "heritability table")
            heritability_metrics.append({
                "population": SUPERPOPULATION_LABELS.get(ancestry, ancestry) if ancestry else "Combined population",
                "h2": f"{h2_val:.3f}",
                "source": source_label,
                "risk": withheld_text,
                "ratio": "N/A",
                "confidence": str(value.get("confidence") or ""),
            })
            h_parts_withheld.append(f"{(ancestry + ' ') if ancestry else ''}h²={h2_val:.3f} ({source_label})")
        h_parts_withheld.append("No h²-liability risk: the population prevalence is for one sex only and does not apply here."
            if sex_specific else "No h²-liability risk: the score covers several traits, the prevalence one of them."
            if several_traits else "No h²-liability risk: the trait has no population prevalence.")
        out["heritability_detail"] = " | ".join(h_parts_withheld)
    elif h2_estimates:
        h_parts: list[str] = []
        h_detail_parts = [
            "h² means population-level heritability: the fraction of trait variation "
            "statistically associated with genetic differences in a studied population, "
            "not an individual causal percentage."
        ]
        for est in h2_estimates:
            ancestry_label = f"{est.ancestry} " if est.ancestry else ""
            population_label = (
                SUPERPOPULATION_LABELS.get(est.ancestry, est.ancestry)
                if est.ancestry
                else "Combined population"
            )
            source_label = est.h2_source or est.method_label
            h_parts.append(f"{ancestry_label}h²={est.h2_value:.3f} ({source_label})")
            heritability_metrics.append({
                "population": population_label,
                "h2": f"{est.h2_value:.3f}",
                "source": source_label,
                "risk": f"{est.absolute_risk * 100:.1f}%",
                "ratio": f"{est.risk_ratio:.2f}x",
                "confidence": est.confidence,
            })
            detail = (
                f"{est.method_label}: h²={est.h2_value:.3f}, "
                f"risk={est.absolute_risk * 100:.1f}%, "
                f"ratio={est.risk_ratio:.2f}x, confidence={est.confidence}"
            )
            if est.h2_source_detail:
                detail += f", source detail={est.h2_source_detail}"
            h_detail_parts.append(detail)
        out["heritability_detail"] = " | ".join(h_detail_parts)
    else:
        out["heritability"] = "No mapped h²"
        out["heritability_detail"] = (
            bundle.heritability_detail
            or "No mapped h²-liability estimate is available for this trait."
        )
    heritability_metrics = sort_by_selected_ancestry(
        heritability_metrics,
        selected_ancestry,
        label_key="population",
    )
    if heritability_metrics:
        out["heritability"] = "; ".join(
            f"{metric.get('population', 'Population')} h²={metric.get('h2', 'N/A')}"
            + (f" ({metric.get('source')})" if metric.get("source") else "")
            for metric in heritability_metrics
        )
    out["heritability_metrics"] = heritability_metrics

    # --- Best absolute risk estimate ---
    if bundle.best_estimate is not None:
        best = bundle.best_estimate
        user_pct = best.absolute_risk * 100
        pop_pct = best.population_prevalence * 100
        out["absolute_risk_percent"] = user_pct
        out["population_average_percent"] = pop_pct
        out["risk_ratio_value"] = best.risk_ratio
        out["absolute_risk_method"] = best.method_label
        out["absolute_risk_text"] = absolute_risk_text(user_pct, pop_pct, bundle.prevalence_basis)

        detail_parts = [
            f"Best estimate: {user_pct:.1f}% via {best.method_label}",
            f"Population average: {pop_pct:.1f}%",
            f"Risk ratio: {best.risk_ratio:.2f}x",
            f"Population figure: {bundle.prevalence_basis}",
            f"Prevalence source: {best.prevalence_source}"
            + (f" ({bundle.prevalence_source_detail})" if bundle.prevalence_source_detail else ""),
            f"Confidence: {best.confidence}",
        ]
        if best.effect_size_citation:
            detail_parts.append(f"Citation: {best.effect_size_citation}")
        if len(bundle.estimates) > 1:
            detail_parts.append(
                f"Agreement: {bundle.agreement} "
                f"(spread: {bundle.spread_pp:.1f}pp across {len(bundle.estimates)} methods)"
            )
            for est in bundle.estimates:
                est_pct = est.absolute_risk * 100
                md = (
                    f"  {est.method_label}: {est_pct:.1f}% "
                    f"(ratio: {est.risk_ratio:.2f}x, conf: {est.confidence})"
                )
                if est.h2_value is not None:
                    md += f", h²={est.h2_value:.3f}, source={est.h2_source or 'heritability table'}"
                detail_parts.append(md)
        if best.caveats:
            detail_parts.append(f"Caveats: {'; '.join(best.caveats)}")
        out["absolute_risk_detail"] = " | ".join(detail_parts)

        agreement_label = bundle.agreement
        out["risk_agreement"] = "single" if agreement_label == "single_estimate" else agreement_label

        estimates_by_method: dict[str, str] = {}
        methods: list[str] = []
        for est in bundle.estimates:
            est_pct = est.absolute_risk * 100
            risk_text = f"{est_pct:.1f}%"
            if est.h2_value is not None:
                risk_text += f" (h²={est.h2_value:.3f})"
            estimates_by_method[est.method_label] = risk_text
            if est.method_label not in methods:
                methods.append(est.method_label)
        out["risk_estimates_by_method"] = estimates_by_method
        out["risk_estimate_methods"] = methods

    elif bundle.status in (
        AbsoluteRiskStatus.WITHHELD_NO_POPULATION_PREVALENCE, AbsoluteRiskStatus.WITHHELD_SEX_SPECIFIC,
        AbsoluteRiskStatus.WITHHELD_SEVERAL_TRAITS,
    ):
        # The only prevalence is a study's share of cases (#19), another sex's (#22) or one of several traits'. No absolute
        # figure, no risk ratio against it; the odds ratio against the average person stays.
        out["absolute_risk_text"] = withheld_text
        why = (
            "Absolute risk withheld: the population prevalence is for one sex, and this sample is of "
            "the other or its sex could not be determined"
            if sex_specific else SEVERAL_TRAITS_CAVEAT if several_traits else WITHHELD_CAVEAT
        )
        detail_parts = [why + f" (source: {bundle.prevalence_source or 'unknown'})"]
        if bundle.odds_ratio_vs_average is not None:
            method_label = _ODDS_METHOD_LABELS.get(bundle.odds_ratio_method or "", bundle.odds_ratio_method or "")
            out["absolute_risk_method"] = method_label
            detail_parts.append(
                f"Odds vs the average person: {bundle.odds_ratio_vs_average:.2f}x ({method_label}); "
                "this needs no prevalence"
            )
        out["absolute_risk_detail"] = " | ".join(detail_parts)

    elif bundle.estimates:
        abs_risk_legacy = catalog.absolute_risk(pgs_id, z_score, sex=sex)
        if abs_risk_legacy is not None:
            user_pct = abs_risk_legacy.absolute_risk * 100
            pop_pct = abs_risk_legacy.population_prevalence * 100
            out["absolute_risk_percent"] = user_pct
            out["population_average_percent"] = pop_pct
            out["risk_ratio_value"] = abs_risk_legacy.risk_ratio
            out["absolute_risk_method"] = abs_risk_legacy.method
            out["absolute_risk_text"] = f"{user_pct:.1f}% (pop. avg: {pop_pct:.1f}%)"

    return out


def apply_absolute_risk_to_row(
    row: dict[str, Any],
    risk: dict[str, Any],
) -> dict[str, Any]:
    """Overwrite a result row's absolute-risk / h² fields from a fresh estimate.

    Clears stale compute-time ``1.00x`` snapshots when the bundle has no
    usable estimate for this percentile / ancestry.
    """
    out = dict(row)
    user_pct = risk.get("absolute_risk_percent")
    pop_pct = risk.get("population_average_percent")
    ratio = risk.get("risk_ratio_value")
    text = str(risk.get("absolute_risk_text") or "").strip()
    out["absolute_risk_text"] = text
    out["absolute_risk_percent"] = user_pct
    out["population_average_percent"] = pop_pct
    out["risk_ratio_value"] = ratio
    out["risk_ratio"] = ratio
    out["absolute_risk_method"] = risk.get("absolute_risk_method") or ""
    out["absolute_risk_detail"] = risk.get("absolute_risk_detail") or ""
    out["risk_agreement"] = risk.get("risk_agreement") or ""
    out["risk_estimates_by_method"] = risk.get("risk_estimates_by_method") or {}
    out["risk_estimate_methods"] = risk.get("risk_estimate_methods") or []
    out["heritability"] = risk.get("heritability") or "N/A"
    out["heritability_detail"] = risk.get("heritability_detail") or ""
    out["heritability_metrics"] = list(risk.get("heritability_metrics") or [])
    out["absolute_risk_status"] = risk.get("absolute_risk_status") or AbsoluteRiskStatus.UNAVAILABLE.value
    out["odds_ratio_vs_average"] = risk.get("odds_ratio_vs_average")
    out["prevalence_basis"] = risk.get("prevalence_basis") or ""
    if user_pct is not None and pop_pct is not None:
        out["absolute_risk"] = text or absolute_risk_text(user_pct, pop_pct, out["prevalence_basis"])
        out["population_prevalence"] = float(pop_pct) / 100.0
    else:
        out["absolute_risk"] = text
        out["population_prevalence"] = None
    return out


def refresh_absolute_risk_for_percentile(
    catalog: "PRSCatalog",
    pgs_id: str,
    percentile: float | None,
    selected_ancestry: str = "EUR",
    *, allow_network: bool = True,
    sex: str | None = None,
) -> dict[str, Any]:
    """Recompute absolute-risk fields for a dashboard percentile and ancestry.

    Without *sex* a trait whose prevalence is for one sex gets no absolute figure.
    """
    if not pgs_id:
        return _enrich_absolute_risk(catalog, "", None, selected_ancestry)
    return _enrich_absolute_risk(
        catalog,
        pgs_id,
        _compute_z_score(percentile),
        selected_ancestry=selected_ancestry, allow_network=allow_network, sex=sex,
    )


def refresh_row_absolute_risk(
    row: dict[str, Any],
    catalog: "PRSCatalog",
    percentile_source: str = "native",
    selected_ancestry: str = "EUR",
    *, allow_network: bool = True,
) -> dict[str, Any]:
    """Recompute one result row's risk from its dashboard percentile / population.

    Ignores the compute-time ``z_score`` so Quality / Population dropdowns
    cannot keep a frozen ``1.00x`` snapshot. The row's ``karyotype`` gives the sex.
    """
    from just_prs.trait_summary import resolve_row_percentile

    pgs_id = str(row.get("pgs_id") or "")
    percentile, _panel = resolve_row_percentile(
        row,
        percentile_source=percentile_source,
        selected_ancestry=selected_ancestry,
    )
    risk = refresh_absolute_risk_for_percentile(
        catalog, pgs_id, percentile, selected_ancestry=selected_ancestry, allow_network=allow_network,
        sex=sex_from_karyotype(row.get("karyotype")),
    )
    return apply_absolute_risk_to_row(row, risk)
