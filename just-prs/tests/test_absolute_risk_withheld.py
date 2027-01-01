"""Absolute risk is withheld where the only prevalence is a study's share of cases (#19).

A ``cohort`` prevalence follows how a study recruited, not how common the trait
is, so no absolute figure is measured against it. The odds ratio against the
average person needs no prevalence and stays; so do the h² values.
"""

import math
from pathlib import Path

import polars as pl
import pytest

from just_prs.absolute_risk import (
    NO_POPULATION_PREVALENCE,
    estimate_absolute_risk,
    estimate_absolute_risk_auc,
    estimate_all_absolute_risks,
    is_population_prevalence,
    odds_ratio_vs_average,
)
from just_prs.enrich import refresh_absolute_risk_for_percentile
from just_prs.models import AbsoluteRiskStatus
from just_prs.prs_catalog import PRSCatalog
from just_prs.trait_summary import summarize_trait_rows

OR_PER_SD = 1.5
H2 = 0.25


@pytest.mark.parametrize(
    ("prevalence_type", "expected"),
    [("lifetime", True), ("point", True), ("Lifetime", True), ("cohort", False), ("", False), (None, False)],
)
def test_only_population_prevalence_passes(prevalence_type: str | None, expected: bool) -> None:
    assert is_population_prevalence(prevalence_type) is expected


def test_facade_withholds_a_case_share() -> None:
    kwargs = {"z_score": 1.0, "prevalence": 0.3, "or_estimate": OR_PER_SD}
    assert estimate_absolute_risk(**kwargs, prevalence_type="cohort") is None
    assert estimate_absolute_risk(**kwargs, prevalence_type=None) is None
    lifetime = estimate_absolute_risk(**kwargs, prevalence_type="lifetime")
    assert lifetime is not None and lifetime.population_prevalence == 0.3


@pytest.mark.parametrize("z", [-2.0, 0.0, 1.3])
def test_bundle_withheld_keeps_prevalence_free_odds_ratio(z: float) -> None:
    withheld = estimate_all_absolute_risks(
        z_score=z, prevalence=0.4, or_estimate=OR_PER_SD,
        h2_estimates=[{"h2_liability": H2, "ancestry": "EUR"}], prevalence_type="cohort",
    )
    assert withheld.status == AbsoluteRiskStatus.WITHHELD_NO_POPULATION_PREVALENCE
    assert withheld.estimates == [] and withheld.best_estimate is None
    assert withheld.odds_ratio_method == "or_per_sd"
    assert withheld.odds_ratio_vs_average == pytest.approx(OR_PER_SD**z, rel=1e-6)

    # The same inputs on a population prevalence estimate every method, with the same odds ratio.
    estimated = estimate_all_absolute_risks(
        z_score=z, prevalence=0.4, or_estimate=OR_PER_SD,
        h2_estimates=[{"h2_liability": H2, "ancestry": "EUR"}], prevalence_type="lifetime",
    )
    assert estimated.status == AbsoluteRiskStatus.ESTIMATED
    assert {est.method for est in estimated.estimates} == {"or_per_sd", "h2_liability"}
    assert estimated.odds_ratio_vs_average == withheld.odds_ratio_vs_average


@pytest.mark.parametrize("prevalence", [0.01, 0.2, 0.5])
def test_auroc_odds_ratio_matches_the_auc_model_at_any_prevalence(prevalence: float) -> None:
    """exp(d * z) is the ratio of the AUC model's odds at z and at 0, whatever the prevalence."""
    auc, z = 0.62, 1.7
    odds = odds_ratio_vs_average(z, auroc=auc)
    assert odds is not None and odds[1] == "auc_bivariate"

    def model_odds(at: float) -> float:
        risk = estimate_absolute_risk_auc(z_score=at, auc=auc, prevalence=prevalence).absolute_risk
        return risk / (1.0 - risk)

    assert odds[0] == pytest.approx(model_odds(z) / model_odds(0.0), rel=1e-3)


def test_no_effect_size_gives_no_odds_ratio() -> None:
    assert odds_ratio_vs_average(1.0) is None
    assert odds_ratio_vs_average(1.0, auroc=0.5) is None
    assert math.isclose(odds_ratio_vs_average(0.0, or_per_sd=2.0)[0], 1.0)


def _seed_catalog(root: Path, prevalence_type: str | None) -> PRSCatalog:
    catalog = PRSCatalog(root)
    meta = catalog.metadata_dir
    meta.mkdir(parents=True, exist_ok=True)
    catalog.percentiles_dir.mkdir(exist_ok=True)
    ids = ["PGS000001", "PGS000002"]
    pl.DataFrame({
        "pgs_id": ids, "pgp_id": ["PGP000001"] * 2, "name": ["A", "B"],
        "trait_reported": ["Disease"] * 2, "trait_efo": ["disease"] * 2,
        "trait_efo_id": ["EFO_0000001"] * 2, "n_variants": [10, 20], "genome_build": ["GRCh38"] * 2,
    }).write_parquet(meta / "scores.parquet")
    pl.DataFrame({
        "pgp_id": ["PGP000001"], "first_author": ["Smith"], "authors": ["Smith"], "title": ["Study"],
        "journal": ["Journal"], "pmid": [1], "doi": [""], "date_publication": ["2024"],
    }).write_parquet(meta / "publications.parquet")
    for name in ("performance", "best_performance"):
        pl.DataFrame({
            "pgs_id": ids, "pgp_id": ["PGP000001"] * 2, "or_estimate": [OR_PER_SD] * 2,
        }).write_parquet(meta / f"{name}.parquet")
    prevalence = {"efo_id": ["EFO_0000001"], "prevalence": [0.35], "source": ["gwas_catalog_cohort"]}
    if prevalence_type is not None:
        prevalence["prevalence_type"] = [prevalence_type]
    pl.DataFrame(prevalence).write_parquet(meta / "trait_prevalence.parquet")
    pl.DataFrame({
        "efo_id": ["EFO_0000001"], "h2_liability": [H2], "ancestry": ["EUR"], "source": ["pan_ukbb"],
    }).write_parquet(meta / "trait_heritability.parquet")
    mappings = catalog.raw_metadata_dir / "heritability"
    mappings.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(schema={"ukb_code": pl.String, "efo_id": pl.String}).write_parquet(mappings / "efo_ukb_mappings.parquet")
    pl.DataFrame(schema={"pgs_id": pl.String}).write_parquet(meta / "catalog_scoring_flags.parquet")
    (meta / ".catalog_checked_at").touch()
    return catalog


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PRS_CURATION_DIR", str(tmp_path / "curation"))


@pytest.mark.parametrize("prevalence_type", ["cohort", None])
def test_catalog_withholds_case_share_and_unlabelled_rows(
    tmp_path: Path, offline: None, prevalence_type: str | None,
) -> None:
    catalog = _seed_catalog(tmp_path / "cache", prevalence_type)
    assert catalog.absolute_risk("PGS000001", 1.0, allow_network=False) is None
    bundle = catalog.absolute_risk_bundle("PGS000001", 1.0, allow_network=False)
    assert bundle.status == AbsoluteRiskStatus.WITHHELD_NO_POPULATION_PREVALENCE
    assert bundle.estimates == []
    assert bundle.odds_ratio_vs_average == pytest.approx(OR_PER_SD)
    assert bundle.heritability_status == "used"
    assert [value["h2_liability"] for value in bundle.heritability_values] == [H2]

    # The result row shows N/A, no ratio against the case share, the odds ratio, and h².
    z1_percentile = 84.1344746
    row = refresh_absolute_risk_for_percentile(catalog, "PGS000001", z1_percentile, allow_network=False)
    assert row["absolute_risk_text"] == NO_POPULATION_PREVALENCE
    assert row["absolute_risk_percent"] is None and row["risk_ratio_value"] is None
    assert row["absolute_risk_status"] == AbsoluteRiskStatus.WITHHELD_NO_POPULATION_PREVALENCE
    assert row["odds_ratio_vs_average"] == pytest.approx(OR_PER_SD, rel=1e-3)
    assert [metric["h2"] for metric in row["heritability_metrics"]] == [f"{H2:.3f}"]


def test_catalog_estimates_on_a_lifetime_prevalence(tmp_path: Path, offline: None) -> None:
    catalog = _seed_catalog(tmp_path / "cache", "lifetime")
    risk = catalog.absolute_risk("PGS000001", 1.0, allow_network=False)
    assert risk is not None and risk.population_prevalence == 0.35
    bundle = catalog.absolute_risk_bundle("PGS000001", 1.0, allow_network=False)
    assert bundle.status == AbsoluteRiskStatus.ESTIMATED
    assert {est.method for est in bundle.estimates} == {"or_per_sd", "h2_liability"}


def test_trait_summary_says_why_and_keeps_median_odds() -> None:
    rows = [
        {
            "pgs_id": f"PGS00000{i}", "trait": "Disease", "percentile": pct, "match_rate": 0.95,
            "quality_label": "High", "absolute_risk_text": NO_POPULATION_PREVALENCE,
            "absolute_risk_status": "withheld_no_population_prevalence", "odds_ratio_vs_average": odds,
        }
        for i, (pct, odds) in enumerate([(60.0, 1.1), (70.0, 1.3), (80.0, 1.5)], start=1)
    ]
    stats = summarize_trait_rows(rows, model_scope="usable", selected_ancestry="EUR", percentile_source="native")
    assert stats.absolute_risk == NO_POPULATION_PREVALENCE
    assert stats.risk_vs_average == "N/A"
    assert stats.odds_vs_average == pytest.approx(1.3)
    assert stats.user_risk_pct is None and stats.n_risk_models == 0


def test_integration_risk_table_withholds_case_share() -> None:
    from just_prs.sample_scores.integration.build import _estimate_risk_table

    keys = pl.DataFrame({
        "analysis_eligible": [True, True, True],
        "z_score": [1.0, 1.0, 1.0],
        "trait_prevalence": [0.35, 0.35, 0.35],
        "or_per_sd": [OR_PER_SD] * 3,
        "auroc": [None, None, None],
        "prevalence_source": ["gwas_catalog_cohort", "gwas_catalog_cohort", "seed"],
        "prevalence_type": ["cohort", None, "lifetime"],
    }, schema_overrides={"auroc": pl.Float64})
    out = _estimate_risk_table(keys, log=None, progress_every=0)
    assert out["unavailable_reason"].to_list() == ["no_population_prevalence", "no_population_prevalence", None]
    assert out["absolute_risk"].to_list()[:2] == [None, None]
    assert out["absolute_risk"][2] == pytest.approx(0.4468, abs=1e-3)


def test_integration_gives_nobody_a_figure_for_one_sex() -> None:
    """The published samples table does not say a sample's sex (#22)."""
    from just_prs.sample_scores.integration.build import _estimate_risk_table, _ontology_lookup

    keys = pl.DataFrame({
        "analysis_eligible": [True, True], "z_score": [1.0, 1.0], "trait_prevalence": [0.13, 0.13],
        "or_per_sd": [OR_PER_SD] * 2, "auroc": [None, None], "prevalence_source": ["seed"] * 2,
        "prevalence_type": ["lifetime"] * 2, "prevalence_sex": ["female", None],
    }, schema_overrides={"auroc": pl.Float64})
    out = _estimate_risk_table(keys, log=None, progress_every=0)
    assert out["unavailable_reason"].to_list() == ["prevalence_for_one_sex", None]
    assert out["absolute_risk"][0] is None and out["absolute_risk"][1] is not None

    table = pl.DataFrame({
        "efo_id": ["EFO_0000001", "MONDO_0000001"], "canonical_efo_id": ["MONDO_0000001"] * 2,
        "prevalence": [0.5, 0.1], "prevalence_type": ["cohort", "lifetime"],
    })
    lookup = _ontology_lookup(table, value_cols=["prevalence", "prevalence_type"])
    assert lookup.filter(pl.col("join_id") == "MONDO_0000001")["prevalence"].to_list() == [0.1]
