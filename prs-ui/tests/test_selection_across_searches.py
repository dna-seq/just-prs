"""A selection survives a new search, and Select Filtered takes every match, not only the loaded rows (issue #4)."""

from pathlib import Path

import polars as pl
import pytest

from just_prs.prs_catalog import PRSCatalog
from prs_ui import mixin, state

N_TRAITS = 620  # the grid loads 500 rows at a time


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PRSCatalog:
    cat = PRSCatalog(tmp_path)
    meta = cat.metadata_dir
    meta.mkdir(parents=True, exist_ok=True)
    cat.percentiles_dir.mkdir(exist_ok=True)
    traits = ["asthma", "asthma", "diabetes"] + [f"trait {i:04}" for i in range(N_TRAITS - 2)]
    n = len(traits)
    ids = [f"PGS{i:06}" for i in range(n)]
    pl.DataFrame({
        "pgs_id": ids, "pgp_id": ["PGP000001"] * n, "name": [f"Model {i}" for i in range(n)],
        "trait_reported": traits, "trait_efo": traits, "trait_efo_id": [f"EFO_{t}" for t in traits],
        "n_variants": [10] * n, "genome_build": ["GRCh38"] * n,
    }).write_parquet(meta / "scores.parquet")
    pl.DataFrame({
        "pgs_id": ids, "quality_label": ["High"] * n, "synthetic_score": [90] * n, "combined_quality_score": [91] * n,
    }).write_parquet(meta / "pgs_quality_scores.parquet")
    pl.DataFrame({
        "pgs_id": ids, "dev_ancestry_broad": ["European"] * n, "dev_ancestry_distribution": ["{}"] * n,
    }).write_parquet(meta / "score_development_ancestry.parquet")
    pl.DataFrame({
        "pgp_id": ["PGP000001"], "first_author": ["Smith"], "authors": ["Smith"], "title": ["Study"],
        "journal": ["Journal"], "pmid": [123], "doi": [""], "date_publication": ["2024"],
    }).write_parquet(meta / "publications.parquet")
    for name in ("performance", "best_performance"):
        pl.DataFrame({"pgs_id": ids, "pgp_id": ["PGP000001"] * n, "or_estimate": [1.2] * n}).write_parquet(meta / f"{name}.parquet")
    pl.DataFrame(schema={"pgs_id": pl.String}).write_parquet(meta / "catalog_scoring_flags.parquet")
    pl.DataFrame(schema={"pgs_id": pl.String}).write_parquet(cat.percentiles_dir / "chip_coverage.parquet")
    monkeypatch.setenv("PRS_CURATION_DIR", str(tmp_path / "curation"))
    monkeypatch.setattr(mixin, "_catalog", cat)
    return cat


def _by_trait() -> state.TraitBrowserState:
    visitor = state.TraitBrowserState(_reflex_internal_init=True)
    list(visitor.load_traits())
    return visitor


def _search_traits(visitor: state.TraitBrowserState, query: str) -> None:
    visitor.set_trait_query(query)
    list(visitor.apply_trait_query())


def _checked(visitor: object, key: str) -> set[str]:
    ids = set(visitor.lf_grid_row_selection_model["ids"])
    return {row[key] for row in visitor.lf_grid_rows if row["__row_id__"] in ids}


def test_traits_accumulate_over_searches(catalog: PRSCatalog) -> None:
    visitor = _by_trait()
    _search_traits(visitor, "asthma")
    visitor.select_filtered_traits()
    assert visitor.selected_pgs_ids == ["PGS000000", "PGS000001"]

    _search_traits(visitor, "diabetes")
    assert visitor.selected_traits == ["asthma"]
    assert _checked(visitor, "trait") == set()
    visitor.select_filtered_traits()
    assert visitor.selected_traits == ["asthma", "diabetes"]
    assert visitor.selected_pgs_ids == ["PGS000000", "PGS000001", "PGS000002"]

    list(visitor.clear_trait_query())
    assert visitor.selected_pgs_ids == ["PGS000000", "PGS000001", "PGS000002"]
    loaded = {row["trait"] for row in visitor.lf_grid_rows}
    assert "asthma" in loaded
    assert _checked(visitor, "trait") == {"asthma", "diabetes"} & loaded


def test_unticking_under_another_search_drops_only_that_trait(catalog: PRSCatalog) -> None:
    visitor = _by_trait()
    for query in ("asthma", "diabetes"):
        _search_traits(visitor, query)
        visitor.select_filtered_traits()
    visitor.handle_lf_grid_row_selection({"type": "include", "ids": []})  # diabetes is the only row on show
    assert visitor.selected_traits == ["asthma"]
    assert visitor.selected_pgs_ids == ["PGS000000", "PGS000001"]


def test_select_filtered_takes_every_trait_not_only_the_loaded_rows(catalog: PRSCatalog) -> None:
    visitor = _by_trait()
    assert len(visitor.lf_grid_rows) == 500
    visitor.select_filtered_traits()
    assert len(visitor.selected_traits) == N_TRAITS
    assert len(visitor.selected_pgs_ids) == N_TRAITS + 1


def test_select_filtered_follows_the_column_filter(catalog: PRSCatalog) -> None:
    visitor = _by_trait()
    list(visitor.handle_lf_grid_filter({"items": [{"field": "trait", "operator": "contains", "value": "trait 00"}]}))
    visitor.select_filtered_traits()
    assert len(visitor.selected_traits) == 100
    assert all(trait.startswith("trait 00") for trait in visitor.selected_traits)


def test_typed_but_not_applied_search_changes_nothing(catalog: PRSCatalog) -> None:
    visitor = _by_trait()
    _search_traits(visitor, "asthma")
    visitor.set_trait_query("diabetes")  # typed, Enter not pressed: the grid still shows asthma
    visitor.select_filtered_traits()
    assert visitor.selected_traits == ["asthma"]


def test_header_checkbox_adds_the_rows_of_this_search(catalog: PRSCatalog) -> None:
    visitor = _by_trait()
    _search_traits(visitor, "asthma")
    visitor.select_filtered_traits()
    _search_traits(visitor, "diabetes")
    visitor.handle_lf_grid_row_selection({"type": "exclude", "ids": []})
    assert visitor.selected_traits == ["asthma", "diabetes"]


@pytest.mark.parametrize("change", ["build", "harmonized", "grouping"])
def test_a_different_catalogue_view_still_clears_traits(catalog: PRSCatalog, change: str) -> None:
    visitor = _by_trait()
    _search_traits(visitor, "asthma")
    visitor.select_filtered_traits()
    if change == "build":
        visitor.genome_build = "GRCh37"
    elif change == "harmonized":
        visitor.include_harmonized = False
    else:
        visitor.trait_group_by = "reported"
    list(visitor.load_traits())
    assert visitor.selected_traits == [] and visitor.selected_pgs_ids == []


def test_scores_accumulate_over_searches(catalog: PRSCatalog) -> None:
    visitor = state.ComputeGridState(_reflex_internal_init=True)
    list(visitor.load_compute_scores())
    for query in ("asthma", "diabetes"):
        visitor.prs_catalog_query = query
        list(visitor.apply_prs_catalog_query())
        visitor.select_filtered_scores()
    assert visitor.selected_pgs_ids == ["PGS000000", "PGS000001", "PGS000002"]
    list(visitor.clear_prs_catalog_query())
    assert visitor.selected_pgs_ids == ["PGS000000", "PGS000001", "PGS000002"]
    assert _checked(visitor, "pgs_id") == {"PGS000000", "PGS000001", "PGS000002"}

    visitor.include_harmonized = False
    list(visitor.load_compute_scores())
    assert visitor.selected_pgs_ids == []


def test_header_untick_takes_back_every_match_not_only_the_loaded_rows(catalog: PRSCatalog) -> None:
    visitor = _by_trait()
    _search_traits(visitor, "asthma")
    visitor.select_filtered_traits()
    _search_traits(visitor, "trait")
    visitor.handle_lf_grid_row_selection({"type": "exclude", "ids": []})
    assert len(visitor.selected_traits) == N_TRAITS - 1 and len(visitor.lf_grid_rows) == 500
    visitor.handle_lf_grid_row_selection({"type": "include", "ids": []})
    assert visitor.selected_traits == ["asthma"] and len(visitor.selected_pgs_ids) == 2

    scores = state.ComputeGridState(_reflex_internal_init=True)
    list(scores.load_compute_scores())
    scores.handle_lf_grid_row_selection({"type": "exclude", "ids": []})
    assert len(scores.selected_pgs_ids) == N_TRAITS + 1
    scores.handle_lf_grid_row_selection({"type": "include", "ids": []})
    assert scores.selected_pgs_ids == []


def test_header_tick_under_a_column_filter_takes_every_match(catalog: PRSCatalog) -> None:
    """MUI then sends the ids of the loaded rows instead of "exclude nothing"."""
    visitor = _by_trait()
    list(visitor.handle_lf_grid_filter({"items": [{"field": "trait", "operator": "contains", "value": "trait"}]}))
    ids = [row["__row_id__"] for row in visitor.lf_grid_rows]
    visitor.handle_lf_grid_row_selection({"type": "include", "ids": ids})
    assert len(ids) == 500 and len(visitor.selected_traits) == N_TRAITS - 2


def test_one_click_is_not_the_header(catalog: PRSCatalog) -> None:
    visitor = _by_trait()
    ids = [row["__row_id__"] for row in visitor.lf_grid_rows]
    visitor.handle_lf_grid_row_selection({"type": "include", "ids": ids[:1]})
    visitor.handle_lf_grid_row_selection({"type": "include", "ids": []})
    assert visitor.selected_traits == []
    visitor.handle_lf_grid_row_selection({"type": "include", "ids": ids[:-1]})
    visitor.handle_lf_grid_row_selection({"type": "include", "ids": ids})
    assert len(visitor.selected_traits) == 500


@pytest.mark.parametrize("sort", ["asc", "desc"])
def test_a_sort_with_ties_shows_every_row_once(catalog: PRSCatalog, sort: str) -> None:
    for visitor, key in ((_by_trait(), "trait"), (state.ComputeGridState(_reflex_internal_init=True), "pgs_id")):
        if key == "pgs_id":
            list(visitor.load_compute_scores())
        list(visitor.handle_lf_grid_sort([{"field": "n_models" if key == "trait" else "n_variants", "sort": sort}]))
        while len(visitor.lf_grid_rows) < visitor.lf_grid_row_count:
            list(visitor.handle_lf_grid_scroll_end({}))
        assert len({row[key] for row in visitor.lf_grid_rows}) == visitor.lf_grid_row_count
