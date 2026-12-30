"""The "Percentile from" switch swaps both percentiles of a result without recomputing (desk #1531)."""

import csv
import io
from pathlib import Path

import polars as pl
import pytest
import reflex as rx
from just_prs.models import EnrichedPRSResult, PercentileBasis
from just_prs.scoring import ensure_scoring_file, resolve_cache_dir

from prs_ui import mixin, prs_percentile_basis_selector
from prs_ui.mixin import _enriched_to_row_dict, row_with_other_basis, rows_on_basis
from prs_ui.state import ComputeGridState, TraitBrowserState

PEOPLE, CALCULATED = PercentileBasis.REFERENCE_PANEL.value, PercentileBasis.THEORETICAL.value


def _row(pgs_id: str) -> dict:
    both = {"pgs_id": pgs_id, "score": 1.0, "match_rate": 90.0, "percentile_reference_panel": 91.9, "percentile_theoretical": 49.0}
    people = EnrichedPRSResult(**both, percentile=91.9, percentile_method=PEOPLE, percentile_basis=PEOPLE, risk_level="High", summary="people")
    calculated = EnrichedPRSResult(**both, percentile=49.0, percentile_method=CALCULATED, percentile_basis=CALCULATED, risk_level="Average", summary="calculated")
    return row_with_other_basis(_enriched_to_row_dict(people), _enriched_to_row_dict(calculated)) | {"sample": "", "sample_color": ""}


def _only_people(pgs_id: str) -> dict:
    return _enriched_to_row_dict(EnrichedPRSResult(pgs_id=pgs_id, score=1.0, match_rate=90.0, percentile=20.0, percentile_method=PEOPLE, percentile_reference_panel=20.0))


def test_a_row_swaps_everything_that_follows_from_the_percentile_and_back() -> None:
    rows = [_row("PGS000056"), _only_people("PGS000001")]
    swapped = rows_on_basis(rows, CALCULATED)
    assert [(r["percentile"], r["percentile_method"]) for r in swapped] == [("49.0", CALCULATED), ("20.0", PEOPLE)]
    assert (swapped[0]["risk_level"], swapped[0]["summary"]) == ("Average", "calculated")
    assert (swapped[0]["percentile_reference_panel"], swapped[0]["percentile_theoretical"]) == ("91.9", "49.0")
    assert rows_on_basis(swapped, PEOPLE) == rows and rows_on_basis(swapped, CALCULATED) == swapped


@pytest.mark.parametrize("state_class", [ComputeGridState, TraitBrowserState])
def test_the_switch_moves_the_shown_rows_and_both_caches(state_class: type[rx.State], monkeypatch: pytest.MonkeyPatch) -> None:
    state = state_class(_reflex_internal_init=True)
    monkeypatch.setattr(state_class, "_refresh_displayed_prs_results", lambda self: None)
    assert state.percentile_basis == PEOPLE
    state.prs_results = state.prs_results_restored = [_row("PGS000056")]
    state.prs_results_unrestored = [_row("PGS000340")]
    state.set_percentile_basis(CALCULATED)
    for rows in (state.prs_results, state.prs_results_restored, state.prs_results_unrestored):
        assert [r["percentile"] for r in rows] == ["49.0"]
    state.set_percentile_basis(PEOPLE)
    assert state.prs_results[0]["percentile"] == "91.9"


def test_the_export_names_both(monkeypatch: pytest.MonkeyPatch) -> None:
    state = ComputeGridState(_reflex_internal_init=True)
    state.prs_results = [_row("PGS000056")]
    monkeypatch.setattr(mixin.rx, "download", lambda data, filename: data)
    exported = next(csv.DictReader(io.StringIO(state.download_prs_results_csv())))
    assert (exported["percentile"], exported["percentile_method"]) == ("91.9", PEOPLE)
    assert (exported["percentile_reference_panel"], exported["percentile_theoretical"]) == ("91.9", "49.0")
    assert "other_basis" not in exported


@pytest.mark.parametrize("state_class", [ComputeGridState, TraitBrowserState])
def test_the_switch_explains_both_choices(state_class: type[rx.State]) -> None:
    shown = str(prs_percentile_basis_selector(state_class))
    assert "Real people" in shown and "Calculated" in shown
    assert "real people of the 1000 Genomes project" in shown and "how common each letter is" in shown


def test_the_compute_event_gives_both_and_the_switch_shows_the_other(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The real event on PGS000056, whose file lists frequencies, and a genome heterozygous at all its places."""
    rows = pl.read_parquet(ensure_scoring_file("PGS000056", resolve_cache_dir() / "scores", "GRCh38")).filter(pl.col("hm_pos").is_not_null())
    other = "other_allele" if "other_allele" in rows.columns else "hm_inferOtherAllele"
    genome = rows.select(
        pl.col("hm_chr").cast(pl.Utf8).alias("chrom"), pl.col("hm_pos").cast(pl.Int64).alias("pos"), pl.col(other).alias("ref"),
        pl.col("effect_allele").alias("alt"), pl.lit("0/1").alias("GT"), pl.concat_list(other, "effect_allele").list.sort().alias("genotype"),
    ).unique(["chrom", "pos"], maintain_order=True)
    genome.write_parquet(tmp_path / "genome.parquet")
    monkeypatch.setattr(ComputeGridState, "_refresh_displayed_prs_results", lambda self: None)
    state = ComputeGridState(_reflex_internal_init=True)
    state.cache_dir = str(resolve_cache_dir())
    state.load_genotypes(str(tmp_path / "genome.parquet"))
    state.selected_pgs_ids = ["PGS000056"]
    for _ in state.compute_selected_prs():
        pass
    (row,) = state.prs_results
    assert row["percentile_method"] == PEOPLE
    assert row["percentile"] == row["percentile_reference_panel"] != row["percentile_theoretical"] != ""
    state.set_percentile_basis(CALCULATED)
    (switched,) = state.prs_results
    assert (switched["percentile"], switched["percentile_method"]) == (row["percentile_theoretical"], CALCULATED)
    assert switched["score"] == row["score"] and switched["summary"] != row["summary"]
    # The chart keeps the real people's curve, and the panel under it says so.
    assert row["percentile"] in state._build_result_info(switched)["chart_note"]
    assert state._build_result_info(row)["chart_note"] == ""
    (shown,), _, _ = mixin.build_results_grid([switched])
    assert "calculated" in shown.values() and "theoretical" not in shown.values()
