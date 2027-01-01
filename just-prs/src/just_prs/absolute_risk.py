"""Absolute risk estimation from PRS z-scores and population prevalence.

Three methods:
  1. OR-per-SD: Uses odds ratio per standard deviation of PRS.
  2. AUC-bivariate: Uses AUROC and Cohen's d via the bivariate normal model.
  3. h²-liability: Uses SNP heritability on the liability scale via the
     liability threshold model. Works for any binary trait with known h² and
     prevalence, even when no per-score OR or AUROC is available.

The multi-estimate architecture computes ALL available methods and returns
them as an AbsoluteRiskBundle so the user can see where methods agree or
diverge.
"""

import math

from just_prs.models import AbsoluteRisk, AbsoluteRiskBundle, AbsoluteRiskEstimate, AbsoluteRiskStatus

#: Prevalence types an absolute risk may be measured against (#19). A ``cohort``
#: prevalence is a study's share of cases, which follows how the study recruited
#: (a case-control GWAS often holds 30-50 % cases), not how common the trait is.
POPULATION_PREVALENCE_TYPES: frozenset[str] = frozenset({"lifetime", "point"})

#: What a result shows in place of an absolute figure it withholds.
NO_POPULATION_PREVALENCE = "N/A (no population prevalence)"

#: Caveat carried by a bundle whose absolute figures were withheld.
WITHHELD_CAVEAT = (
    "Absolute risk withheld: the only prevalence for this trait is a study's share of cases, "
    "which follows how the study recruited, not how common the trait is in the population"
)


#: What a result shows for a score the catalog maps to several traits at once.
SEVERAL_TRAITS = "N/A (the score covers several traits)"

#: Caveat carried by such a score's bundle.
SEVERAL_TRAITS_CAVEAT = (
    "Absolute risk withheld: the PGS Catalog maps this score to several traits at once, "
    "and the population prevalence is for one of them only"
)


def is_population_prevalence(prevalence_type: str | None) -> bool:
    """True when an absolute risk may be measured against a prevalence of this type.

    The one gate for absolute figures (#19): only ``lifetime`` and ``point``
    pass. It fails closed: ``cohort``, an empty value and ``None`` (a prevalence
    row that does not say what it is) do not.
    """
    return (prevalence_type or "").strip().lower() in POPULATION_PREVALENCE_TYPES


_SEX_WORDS = {"female": "women", "male": "men"}


def normalize_sex(sex: str | None) -> str | None:
    """``male`` / ``female`` for a sex given in any case, None for anything else."""
    value = (sex or "").strip().lower()
    return value if value in _SEX_WORDS else None


def sex_from_karyotype(karyotype: str | None) -> str | None:
    """The sex whose prevalence applies to a sample: XX female, XY male, any other None.

    XXY, X0 and ``unknown`` have no figure of their own in a table of women and men.
    """
    return {"XX": "female", "XY": "male"}.get(str(karyotype or ""))


def prevalence_applies_to_sex(row_sex: str | None, sex: str | None) -> bool:
    """Whether a prevalence row describes a person of this sex (#22).

    A figure for one sex is never used for the other, nor for a person whose
    sex is not known: a man must not get the women's breast cancer figure.
    """
    wanted = (row_sex or "").strip().lower()
    return not wanted or wanted == normalize_sex(sex)


def sex_specific_text(row_sex: str | None) -> str:
    """What a result shows where the only population prevalence is another sex's."""
    return f"N/A (prevalence known for {_SEX_WORDS.get((row_sex or '').lower(), 'one sex')} only)"


def prevalence_basis_text(
    prevalence_type: str | None, sex: str | None = None, age_range: str | None = None,
) -> str:
    """What the population figure counts, in plain words, e.g. ``lifetime risk, women``.

    A lifetime risk and a share of people who have the condition now are not
    comparable, and some figures start at an age, so every shown figure says which.
    """
    kind = (prevalence_type or "").strip().lower()
    if kind not in POPULATION_PREVALENCE_TYPES:
        return ""
    parts = ["lifetime risk" if kind == "lifetime" else "share who have or had it"]
    if word := _SEX_WORDS.get((sex or "").strip().lower()):
        parts.append(word)
    ages = (age_range or "").strip()
    if ages and ages.lower() != "all ages":
        parts.append(f"from age {ages[:-1]}" if ages.endswith("+") else f"ages {ages}")
    return ", ".join(parts)


def absolute_risk_text(user_pct: float, pop_pct: float, basis: str = "") -> str:
    """``18.2% (pop. avg: 13.0%; lifetime risk, women)``."""
    return f"{user_pct:.1f}% (pop. avg: {pop_pct:.1f}%{f'; {basis}' if basis else ''})"


def odds_ratio_vs_average(
    z_score: float,
    or_per_sd: float | None = None,
    auroc: float | None = None,
) -> tuple[float, str] | None:
    """Odds at *z_score* against the odds at the population mean (z = 0), with its method.

    Needs no prevalence, so it survives where the absolute figure is withheld.
    OR per SD gives ``OR ** z``. Under the AUROC model (equal-variance normal
    scores in cases and controls, d = sqrt(2) * Phi^-1(AUROC)) the log odds are
    linear in the score with slope d, so the ratio is ``exp(d * z)``, the same
    ratio ``estimate_absolute_risk_auc`` implies at any prevalence. Returns None
    without a usable effect size. h² gives none: the liability model needs the
    prevalence for the threshold.
    """
    if or_per_sd is not None and or_per_sd > 0:
        return or_per_sd ** z_score, "or_per_sd"
    if auroc is not None and 0.5 < auroc < 1.0:
        d = math.sqrt(2.0) * _norm_ppf(auroc)
        if d > 0:
            return math.exp(d * z_score), "auc_bivariate"
    return None

#: Absolute risk is asymptotic — a logistic/liability model can approach but
#: never reach either certainty or impossibility, so a PRS estimate of a literal
#: 100% (or 0%) is always an artifact of clamping.  Bound it just inside (0, 1)
#: so the strongest predisposition reads ">99.9%" and the weakest "<0.01%"
#: rather than the impossible "100.0%" / "0.0%".
_MAX_ABSOLUTE_RISK = 0.999
_MIN_ABSOLUTE_RISK = 0.0001


def _norm_cdf(x: float) -> float:
    """Standard normal CDF using math.erfc (no scipy dependency)."""
    return 0.5 * math.erfc(-x / math.sqrt(2))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (quantile function).

    Rational approximation from Abramowitz & Stegun, accurate to ~4.5e-4.
    """
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    if p < 0.5:
        return -_norm_ppf(1.0 - p)
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    c0 = 2.515517
    c1 = 0.802853
    c2 = 0.010328
    d1 = 1.432788
    d2 = 0.189269
    d3 = 0.001308
    return t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t)


def risk_ratio_vs_population(user_risk: float, prevalence: float) -> float:
    """Compute the risk ratio of the user's risk vs population average.

    Args:
        user_risk: User's absolute risk (0-1).
        prevalence: Population prevalence (0-1).

    Returns:
        Risk ratio (e.g. 1.64 means 64% higher risk than average).
    """
    if prevalence <= 0:
        return float("inf")
    return user_risk / prevalence


def estimate_absolute_risk_or(
    z_score: float,
    or_per_sd: float,
    prevalence: float,
    prevalence_source: str = "",
    prevalence_type: str = "lifetime",
    confidence: str = "moderate",
    effect_size_citation: str | None = None,
    caveats: list[str] | None = None,
) -> AbsoluteRisk:
    """Estimate absolute risk using odds ratio per standard deviation of PRS.

    The model:
        baseline_odds = prevalence / (1 - prevalence)
        user_odds = baseline_odds * OR^z_score
        user_risk = user_odds / (1 + user_odds)

    Args:
        z_score: PRS z-score (how many SDs above/below the mean).
        or_per_sd: Odds ratio per standard deviation of PRS.
        prevalence: Population prevalence (0-1).
        prevalence_source: Description of prevalence data source.
        prevalence_type: Type of prevalence ('lifetime', 'point', 'cohort').
        confidence: Data quality level ('high', 'moderate', 'low').
        effect_size_citation: Citation for the OR value.
        caveats: Additional warning messages.

    Returns:
        AbsoluteRisk model with estimated risk.
    """
    all_caveats = list(caveats or [])

    if prevalence <= 0 or prevalence >= 1:
        all_caveats.append(f"Prevalence {prevalence} is outside valid range (0, 1)")
        prevalence = max(0.001, min(0.999, prevalence))

    if or_per_sd <= 0:
        all_caveats.append(f"OR per SD {or_per_sd} is invalid; using 1.0")
        or_per_sd = 1.0

    baseline_odds = prevalence / (1.0 - prevalence)
    user_odds = baseline_odds * (or_per_sd ** z_score)
    user_risk = user_odds / (1.0 + user_odds)
    user_risk = max(_MIN_ABSOLUTE_RISK, min(_MAX_ABSOLUTE_RISK, user_risk))

    return AbsoluteRisk(
        absolute_risk=round(user_risk, 6),
        population_prevalence=prevalence,
        risk_ratio=round(risk_ratio_vs_population(user_risk, prevalence), 4),
        method="or_per_sd",
        confidence=confidence,
        prevalence_source=prevalence_source,
        prevalence_type=prevalence_type,
        effect_size_citation=effect_size_citation,
        caveats=all_caveats,
    )


def estimate_absolute_risk_auc(
    z_score: float,
    auc: float,
    prevalence: float,
    prevalence_source: str = "",
    prevalence_type: str = "lifetime",
    confidence: str = "moderate",
    effect_size_citation: str | None = None,
    caveats: list[str] | None = None,
) -> AbsoluteRisk:
    """Estimate absolute risk using AUROC via the bivariate normal model.

    Derives Cohen's d from AUC: d = sqrt(2) * Phi^{-1}(AUC)
    Then uses the bivariate normal model to compute the probability that
    a person at the given z-score is a case.

    The model assumes PRS is normally distributed in both cases and controls,
    with equal variance and means separated by d. The case mean is shifted
    by +d relative to the control mean.

    For a person at z-score z in the combined population:
        P(case | z) = prevalence * phi_case(z) / phi_combined(z)

    where phi_case is N(d*prevalence, 1) and phi_combined is the mixture.

    Args:
        z_score: PRS z-score.
        auc: AUROC from a case-control study.
        prevalence: Population prevalence (0-1).
        prevalence_source: Description of prevalence data source.
        prevalence_type: Type of prevalence.
        confidence: Data quality level.
        effect_size_citation: Citation for the AUROC value.
        caveats: Additional warning messages.

    Returns:
        AbsoluteRisk model with estimated risk.
    """
    all_caveats = list(caveats or [])

    if prevalence <= 0 or prevalence >= 1:
        all_caveats.append(f"Prevalence {prevalence} is outside valid range (0, 1)")
        prevalence = max(0.001, min(0.999, prevalence))

    if auc <= 0.5 or auc >= 1.0:
        all_caveats.append(f"AUROC {auc} is outside useful range (0.5, 1.0)")
        return AbsoluteRisk(
            absolute_risk=round(prevalence, 6),
            population_prevalence=prevalence,
            risk_ratio=1.0,
            method="auc_bivariate",
            confidence="low",
            prevalence_source=prevalence_source,
            prevalence_type=prevalence_type,
            effect_size_citation=effect_size_citation,
            caveats=all_caveats,
        )

    d = math.sqrt(2.0) * _norm_ppf(auc)

    if d <= 0:
        all_caveats.append("Cohen's d derived from AUROC is non-positive")
        return AbsoluteRisk(
            absolute_risk=round(prevalence, 6),
            population_prevalence=prevalence,
            risk_ratio=1.0,
            method="auc_bivariate",
            confidence="low",
            prevalence_source=prevalence_source,
            prevalence_type=prevalence_type,
            effect_size_citation=effect_size_citation,
            caveats=all_caveats,
        )

    K = prevalence
    mean_case = d * (1.0 - K)
    mean_control = -d * K

    def _phi(x: float, mu: float, sigma: float = 1.0) -> float:
        return math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))

    phi_case = _phi(z_score, mean_case)
    phi_control = _phi(z_score, mean_control)
    phi_combined = K * phi_case + (1.0 - K) * phi_control

    if phi_combined <= 0:
        user_risk = prevalence
    else:
        user_risk = K * phi_case / phi_combined

    user_risk = max(_MIN_ABSOLUTE_RISK, min(_MAX_ABSOLUTE_RISK, user_risk))

    return AbsoluteRisk(
        absolute_risk=round(user_risk, 6),
        population_prevalence=prevalence,
        risk_ratio=round(risk_ratio_vs_population(user_risk, prevalence), 4),
        method="auc_bivariate",
        confidence=confidence,
        prevalence_source=prevalence_source,
        prevalence_type=prevalence_type,
        effect_size_citation=effect_size_citation,
        caveats=all_caveats,
    )


def estimate_absolute_risk(
    z_score: float,
    prevalence: float,
    or_estimate: float | None = None,
    auroc_estimate: float | None = None,
    prevalence_source: str = "",
    prevalence_type: str | None = "lifetime",
    confidence: str = "moderate",
    effect_size_citation: str | None = None,
    caveats: list[str] | None = None,
) -> AbsoluteRisk | None:
    """Facade: estimate absolute risk using the best available method.

    Prefers OR-per-SD (more direct) when available, falls back to
    AUC-bivariate.

    Args:
        z_score: PRS z-score.
        prevalence: Population prevalence (0-1).
        or_estimate: OR per SD, if available.
        auroc_estimate: AUROC, if available.
        prevalence_source: Where the prevalence came from.
        prevalence_type: Type of prevalence.
        confidence: Data quality level.
        effect_size_citation: Citation for the effect size.
        caveats: Additional warnings.

    Returns:
        AbsoluteRisk, or None if neither OR nor AUROC is available or the
        prevalence is not a population prevalence (``is_population_prevalence``).
    """
    if not is_population_prevalence(prevalence_type):
        return None
    if prevalence <= 0 or prevalence >= 1.0:
        if prevalence == 1.0:
            return None
        if prevalence <= 0:
            return None

    if or_estimate is not None and or_estimate > 0:
        return estimate_absolute_risk_or(
            z_score=z_score,
            or_per_sd=or_estimate,
            prevalence=prevalence,
            prevalence_source=prevalence_source,
            prevalence_type=prevalence_type,
            confidence=confidence,
            effect_size_citation=effect_size_citation,
            caveats=caveats,
        )

    if auroc_estimate is not None and 0.5 < auroc_estimate < 1.0:
        return estimate_absolute_risk_auc(
            z_score=z_score,
            auc=auroc_estimate,
            prevalence=prevalence,
            prevalence_source=prevalence_source,
            prevalence_type=prevalence_type,
            confidence=confidence,
            effect_size_citation=effect_size_citation,
            caveats=caveats,
        )

    return None


def estimate_absolute_risk_h2(
    z_score: float,
    h2_liability: float,
    prevalence: float,
    n_variants_score: int | None = None,
    n_variants_gwas: int | None = None,
    prevalence_source: str = "",
    prevalence_type: str = "lifetime",
    confidence: str = "moderate",
    h2_source: str = "",
    h2_source_detail: str | None = None,
    ancestry: str | None = None,
    caveats: list[str] | None = None,
) -> AbsoluteRiskEstimate:
    """Estimate absolute risk using SNP heritability via the liability threshold model.

    The model assumes disease liability follows a standard normal distribution
    with a threshold t = Phi^{-1}(1 - K). The PRS captures a fraction r² of
    the total genetic variance h². A person at z-score z has shifted liability:

        P(disease | z) = Phi((z * sqrt(r²) - t) / sqrt(1 - r²))

    When r² is unknown, we use h2_liability as an upper bound (assumes PRS
    captures all SNP heritability, which overestimates risk).

    Args:
        z_score: PRS z-score (SDs from population mean).
        h2_liability: SNP heritability on the liability scale (0-1).
        prevalence: Population prevalence (0-1).
        n_variants_score: Number of variants in the PRS (for r² estimation).
        n_variants_gwas: Number of genome-wide significant variants (for r² estimation).
        prevalence_source: Where the prevalence data came from.
        prevalence_type: Type of prevalence.
        confidence: Data quality level.
        h2_source: Source of h² data (e.g. 'pan_ukbb', 'gwas_atlas').
        ancestry: Ancestry of the h² estimate.
        caveats: Additional warnings.

    Returns:
        AbsoluteRiskEstimate with the liability threshold estimate.
    """
    all_caveats = list(caveats or [])

    if prevalence <= 0 or prevalence >= 1:
        all_caveats.append(f"Prevalence {prevalence} is outside valid range (0, 1)")
        prevalence = max(0.001, min(0.999, prevalence))

    if h2_liability <= 0 or h2_liability >= 1:
        all_caveats.append(f"h² liability {h2_liability} is outside valid range (0, 1)")
        h2_liability = max(0.001, min(0.999, h2_liability))

    r_squared = h2_liability
    if r_squared > 0.95:
        r_squared = 0.95
    all_caveats.append(
        "Assumes PRS captures all SNP heritability (upper bound on risk shift). "
        "True PRS r² is typically much less than h²_SNP."
    )

    t = _norm_ppf(1.0 - prevalence)
    shifted = z_score * math.sqrt(r_squared)
    denominator = math.sqrt(1.0 - r_squared)
    if denominator <= 0:
        denominator = 0.01

    user_risk = _norm_cdf((shifted - t) / denominator)
    user_risk = max(_MIN_ABSOLUTE_RISK, min(_MAX_ABSOLUTE_RISK, user_risk))

    ancestry_label = f" {ancestry}" if ancestry else ""
    method_label = f"h²{ancestry_label} ({h2_source})" if h2_source else f"h² liability{ancestry_label}"

    return AbsoluteRiskEstimate(
        absolute_risk=round(user_risk, 6),
        population_prevalence=prevalence,
        risk_ratio=round(risk_ratio_vs_population(user_risk, prevalence), 4),
        method="h2_liability",
        method_label=method_label,
        ancestry=ancestry,
        h2_value=h2_liability,
        h2_source=h2_source,
        h2_source_detail=h2_source_detail,
        confidence=confidence,
        prevalence_source=prevalence_source,
        prevalence_type=prevalence_type,
        effect_size_citation=None,
        caveats=all_caveats,
    )


def _absolute_risk_to_estimate(
    risk: AbsoluteRisk,
    method_label: str,
    ancestry: str | None = None,
) -> AbsoluteRiskEstimate:
    """Convert a legacy AbsoluteRisk to the new AbsoluteRiskEstimate model."""
    return AbsoluteRiskEstimate(
        absolute_risk=risk.absolute_risk,
        population_prevalence=risk.population_prevalence,
        risk_ratio=risk.risk_ratio,
        method=risk.method,
        method_label=method_label,
        ancestry=ancestry,
        h2_value=None,
        h2_source=None,
        confidence=risk.confidence,
        prevalence_source=risk.prevalence_source,
        prevalence_type=risk.prevalence_type,
        effect_size_citation=risk.effect_size_citation,
        caveats=risk.caveats,
    )


def _compute_agreement(estimates: list[AbsoluteRiskEstimate]) -> tuple[str, float | None]:
    """Compute agreement level across multiple risk estimates.

    Returns (agreement_label, spread_in_percentage_points).
    """
    if len(estimates) < 2:
        return "single_estimate", None

    risks = [e.absolute_risk for e in estimates]
    spread = (max(risks) - min(risks)) * 100.0

    if spread < 2.0:
        return "high", round(spread, 1)
    if spread < 5.0:
        return "moderate", round(spread, 1)
    return "low", round(spread, 1)


def estimate_all_absolute_risks(
    z_score: float,
    prevalence: float,
    or_estimate: float | None = None,
    auroc_estimate: float | None = None,
    h2_estimates: list[dict] | None = None,
    prevalence_source: str = "",
    prevalence_type: str | None = "lifetime",
    confidence: str = "moderate",
    effect_size_citation: str | None = None,
    caveats: list[str] | None = None,
) -> AbsoluteRiskBundle:
    """Compute ALL available absolute risk estimates and return as a bundle.

    Runs every method for which input data is available:
    - OR-per-SD (if or_estimate provided)
    - AUC-bivariate (if auroc_estimate provided)
    - h²-liability (for each entry in h2_estimates)

    Args:
        z_score: PRS z-score.
        prevalence: Population prevalence (0-1).
        or_estimate: OR per SD, if available.
        auroc_estimate: AUROC, if available.
        h2_estimates: List of dicts with keys: h2_liability, ancestry, source,
            confidence, source_detail. One entry per ancestry/source combination.
        prevalence_source: Where the prevalence came from.
        prevalence_type: Type of prevalence.
        confidence: Data quality level for OR/AUROC methods.
        effect_size_citation: Citation for the OR/AUROC.
        caveats: Additional warnings for OR/AUROC methods.

    Returns:
        AbsoluteRiskBundle with all estimates, a best pick, and agreement info.
        A prevalence that is not a population prevalence
        (``is_population_prevalence``) gives no estimates, status
        ``withheld_no_population_prevalence``, and still the odds ratio against
        the average person.
    """
    odds = odds_ratio_vs_average(z_score, or_per_sd=or_estimate, auroc=auroc_estimate)
    context = {
        "odds_ratio_vs_average": round(odds[0], 6) if odds is not None else None,
        "odds_ratio_method": odds[1] if odds is not None else None,
        "prevalence_type": prevalence_type,
        "prevalence_source": prevalence_source,
    }
    if not is_population_prevalence(prevalence_type):
        return AbsoluteRiskBundle(status=AbsoluteRiskStatus.WITHHELD_NO_POPULATION_PREVALENCE, **context)
    if prevalence <= 0 or prevalence >= 1.0:
        return AbsoluteRiskBundle(**context)

    estimates: list[AbsoluteRiskEstimate] = []

    if or_estimate is not None and or_estimate > 0:
        or_risk = estimate_absolute_risk_or(
            z_score=z_score,
            or_per_sd=or_estimate,
            prevalence=prevalence,
            prevalence_source=prevalence_source,
            prevalence_type=prevalence_type,
            confidence=confidence,
            effect_size_citation=effect_size_citation,
            caveats=caveats,
        )
        estimates.append(_absolute_risk_to_estimate(or_risk, "OR per SD"))

    if auroc_estimate is not None and 0.5 < auroc_estimate < 1.0:
        auc_risk = estimate_absolute_risk_auc(
            z_score=z_score,
            auc=auroc_estimate,
            prevalence=prevalence,
            prevalence_source=prevalence_source,
            prevalence_type=prevalence_type,
            confidence=confidence,
            effect_size_citation=effect_size_citation,
            caveats=caveats,
        )
        estimates.append(_absolute_risk_to_estimate(auc_risk, "AUROC model"))

    if h2_estimates:
        for h2_entry in h2_estimates:
            h2_val = h2_entry.get("h2_liability")
            if h2_val is None or h2_val <= 0:
                continue
            h2_est = estimate_absolute_risk_h2(
                z_score=z_score,
                h2_liability=float(h2_val),
                prevalence=prevalence,
                prevalence_source=prevalence_source,
                prevalence_type=prevalence_type,
                confidence=h2_entry.get("confidence", "moderate"),
                h2_source=h2_entry.get("source", ""),
                h2_source_detail=h2_entry.get("source_detail"),
                ancestry=h2_entry.get("ancestry"),
                caveats=list(caveats or []),
            )
            estimates.append(h2_est)

    if not estimates:
        return AbsoluteRiskBundle(**context)

    best: AbsoluteRiskEstimate | None = None
    for est in estimates:
        if est.method == "or_per_sd":
            best = est
            break
    if best is None:
        for est in estimates:
            if est.method == "auc_bivariate":
                best = est
                break
    if best is None:
        best = estimates[0]

    agreement, spread = _compute_agreement(estimates)

    return AbsoluteRiskBundle(
        estimates=estimates,
        best_estimate=best,
        agreement=agreement,
        spread_pp=spread,
        status=AbsoluteRiskStatus.ESTIMATED,
        **context,
    )
