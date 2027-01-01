"""Population prevalences shipped with the library, and which one a person gets (#22)."""

from pathlib import Path

import polars as pl
import pytest

from just_prs.absolute_risk import (
    POPULATION_PREVALENCE_TYPES,
    SEVERAL_TRAITS,
    SEVERAL_TRAITS_CAVEAT,
    absolute_risk_text,
    prevalence_basis_text,
    sex_from_karyotype,
)
from just_prs.enrich import refresh_row_absolute_risk
from just_prs.models import AbsoluteRiskStatus
from just_prs.ontology import normalize_trait_id
from just_prs.prevalence import _SEED_CSV_PATH, build_prevalence_table, load_seed_prevalence
from just_prs.prs_catalog import PRSCatalog
from just_prs.trait_summary import parse_percentile, prefer_prevalence_row, summarize_trait_rows

BREAST, PROSTATE, CAD, T2D = "MONDO_0004989", "MONDO_0005159", "MONDO_0005010", "MONDO_0005148"
TRAITS = {"PGS000001": BREAST, "PGS000002": PROSTATE, "PGS000003": CAD, "PGS000004": T2D}
OR_PER_SD = 1.5


@pytest.fixture(scope="module")
def seed() -> pl.DataFrame:
    return load_seed_prevalence().collect()


def test_seed_rows_name_their_source_and_their_kind(seed: pl.DataFrame) -> None:
    raw = pl.read_csv(_SEED_CSV_PATH, null_values=[""])
    assert seed["efo_id"].to_list() == raw["efo_id"].to_list()
    assert seed["efo_id"].is_unique().all()
    assert [normalize_trait_id(value) for value in seed["efo_id"]] == seed["efo_id"].to_list()
    assert set(seed["prevalence_type"]) <= POPULATION_PREVALENCE_TYPES
    assert set(seed["sex"].drop_nulls()) <= {"male", "female"}
    for column in ("trait_label", "source", "age_range"):
        assert seed[column].null_count() == 0, column
    assert seed["source_detail"].str.contains(r"https://\S+$").all()
    assert seed["prevalence"].is_between(0, 1, closed="none").all()
    bounded = seed.filter(pl.col("prevalence_lower").is_not_null() | pl.col("prevalence_upper").is_not_null())
    assert bounded.select(
        pl.col("prevalence").is_between(pl.col("prevalence_lower"), pl.col("prevalence_upper")).fill_null(False).all()
    ).item()


def _write_catalog(root: Path) -> PRSCatalog:
    """The real seed merged with a case share for every trait, as the pipeline builds it."""
    catalog = PRSCatalog(root)
    meta = catalog.metadata_dir
    meta.mkdir(parents=True, exist_ok=True)
    catalog.percentiles_dir.mkdir(exist_ok=True)
    ids = list(TRAITS)
    scores = pl.DataFrame({
        "pgs_id": ids, "pgp_id": ["PGP000001"] * 4, "name": ids, "trait_reported": ids, "trait_efo": ids,
        "trait_efo_id": list(TRAITS.values()), "n_variants": [10] * 4, "genome_build": ["GRCh38"] * 4,
    })
    scores.write_parquet(meta / "scores.parquet")
    pl.DataFrame({
        "pgp_id": ["PGP000001"], "first_author": ["Smith"], "authors": ["Smith"], "title": ["Study"],
        "journal": ["Journal"], "pmid": [1], "doi": [""], "date_publication": ["2024"],
    }).write_parquet(meta / "publications.parquet")
    performance = pl.DataFrame({
        "pgs_id": ids, "pgp_id": ["PGP000001"] * 4, "or_estimate": [OR_PER_SD] * 4,
        "n_cases": [500] * 4, "n_controls": [500] * 4,
    })
    for name in ("performance", "best_performance"):
        performance.write_parquet(meta / f"{name}.parquet")
    build_prevalence_table(scores.lazy(), performance.lazy()).write_parquet(meta / "trait_prevalence.parquet")
    pl.DataFrame({
        "efo_id": [BREAST], "h2_liability": [0.2], "ancestry": ["EUR"], "source": ["pan_ukbb"],
    }).write_parquet(meta / "trait_heritability.parquet")
    mappings = catalog.raw_metadata_dir / "heritability"
    mappings.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(schema={"ukb_code": pl.String, "efo_id": pl.String}).write_parquet(mappings / "efo_ukb_mappings.parquet")
    pl.DataFrame(schema={"pgs_id": pl.String}).write_parquet(meta / "catalog_scoring_flags.parquet")
    (meta / ".catalog_checked_at").touch()
    return catalog


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PRSCatalog:
    monkeypatch.setenv("PRS_CURATION_DIR", str(tmp_path / "curation"))
    return _write_catalog(tmp_path / "cache")


def test_table_keeps_the_population_figure_over_a_case_share(catalog: PRSCatalog, seed: pl.DataFrame) -> None:
    table = pl.read_parquet(catalog.metadata_dir / "trait_prevalence.parquet")
    assert table["efo_id"].to_list() == sorted(seed["efo_id"])  # every case share here has a seed row
    assert dict(table.select("efo_id", "prevalence").iter_rows()) == dict(seed.select("efo_id", "prevalence").iter_rows())


def test_a_population_figure_beats_a_case_share_in_any_order_and_ancestry() -> None:
    share = {"prevalence": 0.4, "prevalence_type": "cohort", "ancestry": "European"}
    lifetime = {"prevalence": 0.1, "prevalence_type": "lifetime", "ancestry": None}
    for rows in ([share, lifetime], [lifetime, share]):
        assert prefer_prevalence_row(rows, "EUR") is lifetime
        assert prefer_prevalence_row(rows, None) is lifetime
    assert prefer_prevalence_row([share], "EUR") is share


def test_a_case_share_under_an_alias_cannot_mask_a_population_figure(catalog: PRSCatalog) -> None:
    """The alias row (EFO, a case share) and the trait's own row (a population figure) are both candidates."""
    path = catalog.metadata_dir / "trait_prevalence.parquet"
    table = pl.read_parquet(path)
    alias = table.filter(pl.col("efo_id") == CAD).with_columns(
        efo_id=pl.lit("EFO_0001645"), canonical_efo_id=pl.lit(CAD), prevalence=pl.lit(0.5), prevalence_type=pl.lit("cohort"),
        source=pl.lit("gwas_catalog_cohort"),
    )
    pl.concat([alias, table]).write_parquet(path)
    bundle = catalog.absolute_risk_bundle("PGS000003", 1.0, allow_network=False)
    expected = table.filter(pl.col("efo_id") == CAD)["prevalence"][0]
    assert bundle.status == AbsoluteRiskStatus.ESTIMATED
    assert bundle.best_estimate is not None and bundle.best_estimate.population_prevalence == expected


@pytest.mark.parametrize(
    ("pgs_id", "sex", "other"), [("PGS000001", "female", "male"), ("PGS000002", "male", "female")],
)
def test_a_figure_for_one_sex_is_given_to_that_sex_only(
    catalog: PRSCatalog, seed: pl.DataFrame, pgs_id: str, sex: str, other: str,
) -> None:
    row = seed.row(by_predicate=pl.col("efo_id") == TRAITS[pgs_id], named=True)
    assert row["sex"] == sex
    own = catalog.absolute_risk_bundle(pgs_id, 1.0, sex=sex, allow_network=False)
    assert own.status == AbsoluteRiskStatus.ESTIMATED
    assert own.best_estimate is not None and own.best_estimate.population_prevalence == row["prevalence"]
    assert own.prevalence_basis == prevalence_basis_text(row["prevalence_type"], sex, row["age_range"])
    for wrong in (other, None):
        bundle = catalog.absolute_risk_bundle(pgs_id, 1.0, sex=wrong, allow_network=False)
        assert bundle.status == AbsoluteRiskStatus.WITHHELD_SEX_SPECIFIC
        assert bundle.estimates == [] and bundle.prevalence_sex == sex
        assert bundle.odds_ratio_vs_average == pytest.approx(OR_PER_SD)
        assert catalog.absolute_risk(pgs_id, 1.0, sex=wrong, allow_network=False) is None
    assert catalog.absolute_risk(pgs_id, 1.0, sex=sex, allow_network=False) is not None


@pytest.mark.parametrize(("karyotype", "given"), [("XX", True), ("XY", False), ("XXY", False), ("unknown", False), (None, False)])
def test_a_result_row_gets_the_figure_its_karyotype_allows(catalog: PRSCatalog, karyotype: str | None, given: bool) -> None:
    row = {"pgs_id": "PGS000001", "percentile": 84.1344746, "karyotype": karyotype}
    out = refresh_row_absolute_risk(row, catalog, allow_network=False)
    if given:
        assert "lifetime risk, women" in out["absolute_risk_text"]
        assert parse_percentile(out["absolute_risk_text"]) == pytest.approx(out["absolute_risk_percent"], abs=0.05)
    else:
        assert out["absolute_risk_text"] == "N/A (prevalence known for women only)"
        assert out["absolute_risk_percent"] is None and out["risk_ratio_value"] is None
        assert out["heritability_metrics"][0]["risk"] == out["absolute_risk_text"]
        stats = summarize_trait_rows([{**out, "match_rate": 0.99}], model_scope="usable", selected_ancestry="EUR")
        assert stats.absolute_risk == out["absolute_risk_text"] and stats.n_risk_models == 0
        assert stats.odds_vs_average == pytest.approx(OR_PER_SD, rel=1e-3)


def test_a_figure_for_everyone_needs_no_sex(catalog: PRSCatalog) -> None:
    risks = [catalog.absolute_risk_bundle("PGS000004", 1.0, sex=sex, allow_network=False) for sex in (None, "male", "female")]
    assert {bundle.status for bundle in risks} == {AbsoluteRiskStatus.ESTIMATED}
    assert len({bundle.best_estimate.absolute_risk for bundle in risks if bundle.best_estimate}) == 1


@pytest.mark.parametrize("pgs_id", ["PGS000001", "PGS000003", "PGS000004"])
def test_a_score_of_several_traits_gets_no_one_traits_figure(catalog: PRSCatalog, pgs_id: str) -> None:
    """PGS002324's "diabetes mellitus|endocrine system disorder": the lookups match the first ID only."""
    alone = catalog.absolute_risk_bundle(pgs_id, 1.0, sex="female", allow_network=False)
    assert alone.status == AbsoluteRiskStatus.ESTIMATED

    path = catalog.metadata_dir / "scores.parquet"
    pl.read_parquet(path).with_columns(trait_efo_id=pl.col("trait_efo_id") + "|MONDO_0005151").write_parquet(path)
    several = PRSCatalog(catalog.cache_dir)
    for sex in ("female", "male", None):
        bundle = several.absolute_risk_bundle(pgs_id, 1.0, sex=sex, allow_network=False)
        assert bundle.status == AbsoluteRiskStatus.WITHHELD_SEVERAL_TRAITS
        assert bundle.estimates == [] and bundle.prevalence_basis == ""
        assert bundle.odds_ratio_vs_average == pytest.approx(OR_PER_SD)
        assert several.absolute_risk(pgs_id, 1.0, sex=sex, allow_network=False) is None
    row = {"pgs_id": pgs_id, "percentile": 84.1344746, "karyotype": "XX", "match_rate": 0.99}
    out = refresh_row_absolute_risk(row, several, allow_network=False)
    assert out["absolute_risk_text"] == SEVERAL_TRAITS and SEVERAL_TRAITS_CAVEAT in out["absolute_risk_detail"]
    assert out["absolute_risk_percent"] is None and out["risk_ratio_value"] is None
    stats = summarize_trait_rows([out], model_scope="usable", selected_ancestry="EUR")
    assert stats.absolute_risk == SEVERAL_TRAITS and stats.n_risk_models == 0


def test_sex_from_karyotype() -> None:
    assert [sex_from_karyotype(k) for k in ("XX", "XY", "XXY", "X0", "unknown", None)] == ["female", "male"] + [None] * 4


def test_the_shown_text_names_what_is_counted() -> None:
    assert prevalence_basis_text("lifetime", "female", "all ages") == "lifetime risk, women"
    assert prevalence_basis_text("lifetime", None, "45+") == "lifetime risk, from age 45"
    assert prevalence_basis_text("point", None, "65+") == "share who have or had it, from age 65"
    assert prevalence_basis_text("cohort") == ""
    assert absolute_risk_text(18.24, 13.0, "lifetime risk, women") == "18.2% (pop. avg: 13.0%; lifetime risk, women)"
    assert absolute_risk_text(18.24, 13.0) == "18.2% (pop. avg: 13.0%)"


def test_a_trait_summary_never_mixes_a_lifetime_risk_with_a_current_share() -> None:
    def row(i: int, pct: float, basis: str) -> dict:
        return {
            "pgs_id": f"PGS00000{i}", "percentile": 60.0 + i, "match_rate": 0.95, "quality_label": "High",
            "absolute_risk_percent": pct, "population_average_percent": pct / 2, "risk_ratio_value": 2.0,
            "absolute_risk_text": absolute_risk_text(pct, pct / 2, basis), "prevalence_basis": basis,
            "absolute_risk_status": "estimated",
        }

    lifetime, share = prevalence_basis_text("lifetime"), prevalence_basis_text("point")
    stats = summarize_trait_rows(
        [row(1, 30.0, lifetime), row(2, 4.0, share), row(3, 40.0, lifetime)], model_scope="usable", selected_ancestry="EUR",
    )
    assert stats.n_risk_models == 2 and stats.prevalence_basis == lifetime
    assert stats.absolute_risk == absolute_risk_text(35.0, 17.5, lifetime)
