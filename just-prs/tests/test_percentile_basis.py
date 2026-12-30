"""Which percentile leads: the one among real people by default (desk #1531)."""

import polars as pl
import pytest

from just_prs import PercentileBasis, PRSCatalog
from just_prs.enrich import enrich_prs_result
from just_prs.models import PRSResult


@pytest.fixture(scope="module")
def catalog() -> PRSCatalog:
    return PRSCatalog()


def _result(catalog: PRSCatalog, pgs_id: str, panel_z: float, own_percentile: float | None, **extra: object) -> PRSResult:
    """A person ``panel_z`` SD from the European mean of the published curve, with the file's own percentile."""
    curve = catalog.reference_distributions().filter(
        pl.col("pgs_id") == pgs_id, pl.col("superpopulation") == "EUR").collect().row(0, named=True)
    score = curve["mean"] + panel_z * curve["std"]
    own = {} if own_percentile is None else {
        "percentile": own_percentile, "percentile_method": "theoretical", "has_allele_frequencies": True,
        "z_score": -0.5, "reference_mean": score + 1.0, "reference_std": 2.0}
    return PRSResult(**{"pgs_id": pgs_id, "score": score, "variants_matched": 9, "variants_total": 10, "match_rate": 0.9,
                        "weight_mass_coverage": 0.97, **own, **extra})


def _enrich(catalog: PRSCatalog, result: PRSResult, **kwargs: object):  # noqa: ANN202
    return enrich_prs_result(result, catalog, catalog.best_performance().collect(), compute_all_populations=False, **kwargs)


def test_real_people_lead_and_the_calculated_one_is_kept(catalog: PRSCatalog) -> None:
    """PGS000056, Anton's example: its file lists frequencies, so the calculated percentile hid the curve's."""
    result = _result(catalog, "PGS000056", 1.4, 49.0)
    shown = _enrich(catalog, result)
    assert (shown.percentile_method, shown.reference_panel_ancestry) == ("reference_panel", "EUR")
    assert shown.percentile == pytest.approx(91.9, abs=0.1)
    assert shown.z_score == pytest.approx(1.4)
    assert (shown.percentile_reference_panel, shown.percentile_theoretical) == (shown.percentile, 49.0)

    calculated = _enrich(catalog, result, percentile_basis="theoretical")
    assert (calculated.percentile, calculated.percentile_method, calculated.z_score) == (49.0, "theoretical", -0.5)
    assert calculated.reference_panel_ancestry is None
    assert calculated.percentile_reference_panel == shown.percentile
    assert "calculated" not in shown.summary and shown.summary != calculated.summary


@pytest.mark.parametrize(("coverage", "said"), [(0.52, True), (0.94, True), (0.95, False), (1.0, False)])
def test_a_partial_sum_among_full_ones_is_said(catalog: PRSCatalog, coverage: float, said: bool) -> None:
    """Half of PGS000056 on anton: 0.3 among real people, 63.4 calculated for the places the file has."""
    result = _result(catalog, "PGS000056", -2.7, 63.4, weight_mass_coverage=coverage)
    shown = _enrich(catalog, result)
    assert shown.percentile < 1 and shown.percentile_method == "reference_panel"
    for text in (shown.summary, shown.percentile_caveat):
        assert (f"covers {coverage:.0%} of this score's weight" in text and "63.4%" in text) == said
    assert "partial sum" not in _enrich(catalog, result, percentile_basis="theoretical").summary
    alone = _enrich(catalog, _result(catalog, "PGS000056", -2.7, None, weight_mass_coverage=coverage))
    assert "partial sum" not in alone.summary


@pytest.mark.parametrize("basis", list(PercentileBasis))
def test_the_other_one_is_the_fallback(catalog: PRSCatalog, basis: PercentileBasis) -> None:
    only_people = _enrich(catalog, _result(catalog, "PGS000056", 0.0, None), percentile_basis=basis)
    assert (only_people.percentile_method, only_people.percentile_theoretical) == ("reference_panel", None)
    no_curve = PRSResult(pgs_id="PGS999999", score=1.0, variants_matched=9, variants_total=10, match_rate=0.9, weight_mass_coverage=0.97,
                         percentile=30.0, percentile_method="theoretical", has_allele_frequencies=True, z_score=-0.5)
    only_calculated = _enrich(catalog, no_curve, percentile_basis=basis)
    assert (only_calculated.percentile, only_calculated.percentile_method) == (30.0, "theoretical")
    assert only_calculated.percentile_reference_panel is None


@pytest.mark.parametrize("basis", list(PercentileBasis))
def test_a_partial_strict_sum_still_gets_no_place_among_people(catalog: PRSCatalog, basis: PercentileBasis) -> None:
    result = _result(catalog, "PGS000056", 0.0, 40.0, scoring_contract="strict", weight_mass_coverage=0.6).model_copy(
        update={"percentile_method": "theoretical_matched_terms"})
    shown = _enrich(catalog, result, percentile_basis=basis)
    assert (shown.percentile, shown.percentile_method, shown.percentile_reference_panel) == (40.0, "theoretical_matched_terms", None)
