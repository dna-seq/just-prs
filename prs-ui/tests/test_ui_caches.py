"""Offline grid and dashboard tests against the real catalog and Reflex states."""

import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
from cProfile import Profile
from pathlib import Path
from threading import Barrier
from types import FrameType

import polars as pl
import pytest

from just_prs.prs_catalog import PRSCatalog
from prs_ui import mixin, state


class CountingCatalog(PRSCatalog):
    builds = 0

    def excluded_catalog_pgs_ids(self) -> list[str]:
        # The last step in every default scores plan.
        self.builds += 1
        return super().excluded_catalog_pgs_ids()


def seed_catalog(root: Path, n: int = 6) -> CountingCatalog:
    catalog = CountingCatalog(root)
    meta = catalog.metadata_dir
    meta.mkdir(parents=True, exist_ok=True)
    catalog.percentiles_dir.mkdir(exist_ok=True)
    ids = [f"PGS{i:06}" for i in range(n)]
    pl.DataFrame({
        "pgs_id": ids, "pgp_id": ["PGP000001"] * n, "name": [f"Model {i}" for i in range(n)],
        "trait_reported": ["Height"] * n, "trait_efo": ["height"] * n,
        "trait_efo_id": ["OBA_000001"] * n, "n_variants": list(range(1, n + 1)),
        "genome_build": ["GRCh38" if i % 2 else "GRCh37" for i in range(n)],
    }).write_parquet(meta / "scores.parquet")
    pl.DataFrame({
        "pgs_id": ids, "quality_label": ["High"] * n,
        "synthetic_score": [90] * n, "combined_quality_score": [91] * n,
    }).write_parquet(meta / "pgs_quality_scores.parquet")
    pl.DataFrame({
        "pgs_id": ids, "dev_ancestry_broad": ["European"] * n, "dev_ancestry_distribution": ["{}"] * n,
    }).write_parquet(meta / "score_development_ancestry.parquet")
    pl.DataFrame({
        "pgp_id": ["PGP000001"], "first_author": ["Smith"], "authors": ["Smith, Jones"],
        "title": ["Study"], "journal": ["Journal"], "pmid": [123], "doi": [""], "date_publication": ["2024"],
    }).write_parquet(meta / "publications.parquet")
    for name in ("performance", "best_performance"):
        pl.DataFrame({
            "pgs_id": ids, "pgp_id": ["PGP000001"] * n, "or_estimate": [1.2] * n,
        }).write_parquet(meta / f"{name}.parquet")
    pl.DataFrame({"efo_id": ["EFO_000001"], "prevalence": [0.1]}).write_parquet(meta / "trait_prevalence.parquet")
    pl.DataFrame({"efo_id": ["EFO_000001"], "h2_liability": [0.2]}).write_parquet(meta / "trait_heritability.parquet")
    mappings = catalog.raw_metadata_dir / "heritability"
    mappings.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(schema={"ukb_code": pl.String, "efo_id": pl.String}).write_parquet(mappings / "efo_ukb_mappings.parquet")
    pl.DataFrame(schema={"pgs_id": pl.String}).write_parquet(meta / "catalog_scoring_flags.parquet")
    pl.DataFrame(schema={"pgs_id": pl.String}).write_parquet(catalog.percentiles_dir / "chip_coverage.parquet")
    return catalog


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CountingCatalog:
    cat = seed_catalog(tmp_path)
    monkeypatch.setenv("PRS_CURATION_DIR", str(tmp_path / "curation"))
    monkeypatch.setattr(mixin, "_catalog", cat)
    return cat


def test_load_compute_scores_twice(catalog: CountingCatalog) -> None:
    for _ in range(2):
        visitor = state.ComputeGridState(_reflex_internal_init=True)
        list(mixin.PRSComputeStateMixin.load_compute_scores(visitor))
        assert len(visitor.lf_grid_rows) == 6
    assert catalog.builds == 1


def test_trait_grid_twice(catalog: CountingCatalog) -> None:
    for _ in range(2):
        visitor = state.TraitBrowserState(_reflex_internal_init=True)
        assert visitor._build_trait_df()["n_models"].to_list() == [6]
    assert catalog.builds == 1


def test_concurrent_visitors(catalog: CountingCatalog) -> None:
    ready = Barrier(2)

    def visit() -> int:
        builds = 0

        def count(frame: FrameType, event: str, arg: object) -> None:
            nonlocal builds
            if event == "call" and frame.f_code is mixin._build_trait_groups.__code__:
                builds += 1

        ready.wait(timeout=30)
        sys.setprofile(count)
        try:
            mixin.warm_prs_ui_caches(include_harmonized=(True,))
        finally:
            sys.setprofile(None)
        return builds

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(visit) for _ in range(2)]
        assert sum(future.result() for future in futures) == len(mixin.TRAIT_GROUP_BY_VALUES)
    assert catalog.builds == 1


def test_search_and_refresh(catalog: CountingCatalog, tmp_path: Path) -> None:
    mixin.warm_prs_ui_caches()
    assert catalog.builds == 2
    args = (catalog, "GRCh38", True)
    assert mixin.compute_scores_grid_frame(*args, "Model 3")["pgs_id"].to_list() == ["PGS000003"]
    assert mixin.trait_group_frame(*args, "concept", "Model 3")["n_models"].to_list() == [6]
    assert mixin.trait_group_frame(*args, "concept", "nothing").is_empty()
    assert mixin.compute_scores_grid_frame(catalog, "GRCh38", False).height == 3
    assert catalog.builds == 2

    # Changing catalogs must not leak results, even with identical build keys.
    other = seed_catalog(tmp_path / "other", 2)
    assert mixin.compute_scores_grid_frame(other, "GRCh38", True).height == 2
    audit = catalog.percentiles_dir / "1000g_distribution_quality_issues.parquet"
    pl.DataFrame({"pgs_id": ["PGS000003"], "issue": ["test"], "severity": ["WARN"]}).write_parquet(audit)
    catalog.refresh_curation(force=True)
    assert mixin.compute_scores_grid_frame(*args, "Model 3")["reference_audit_label"].item() == "Warnings"
    assert catalog.builds == 3


def test_cold_event_defers_to_worker(catalog: CountingCatalog) -> None:
    async def visit() -> None:
        visitor = state.ComputeGridState(_reflex_internal_init=True)
        events = list(mixin.PRSComputeStateMixin.load_compute_scores(visitor))
        assert events[-1].handler.fn.__name__ == "prepare_prs_selectors"
        assert catalog.builds == 0
        resume = [event async for event in mixin.PRSComputeStateMixin.prepare_prs_selectors(visitor, "scores")]
        assert resume[-1].handler.fn.__name__ == "load_compute_scores"
        list(mixin.PRSComputeStateMixin.load_compute_scores(visitor))
        mixin.PRSComputeStateMixin.select_filtered_scores(visitor)
        assert len(visitor.selected_pgs_ids) == 6
        assert catalog.builds == 1

    async def check_responsiveness() -> None:
        task = asyncio.create_task(visit())
        await asyncio.sleep(0)
        assert not task.done()
        while not task.done():
            await asyncio.sleep(0.01)
        await task

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(asyncio.wait_for(check_responsiveness(), timeout=30))
    finally:
        loop.close()


def test_no_alias_is_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from just_prs.ontology import enrich_with_trait_aliases

    monkeypatch.setenv("PRS_CURATION_DIR", str(tmp_path / "curation"))
    cat = seed_catalog(tmp_path, 100)
    ids = [f"PGS{i:06}" for i in range(100)]
    # Every score has the same unmapped ontology ID. The cold result must
    # retain its not_checked status and original ID on every cache hit.
    expected = PRSCatalog(tmp_path).absolute_risk_bundle(ids[0], 1.0)
    assert expected.heritability_status == "not_checked"
    with Profile() as profile:
        actual = [cat.absolute_risk_bundle(pid, 1.0) for pid in ids]
    assert actual == [expected] * len(ids)
    assert sum(entry.callcount for entry in profile.getstats() if entry.code is enrich_with_trait_aliases.__code__) == 1


def test_summary_before_and_after_warming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the full summary, including its generated links and chart markers."""
    monkeypatch.setenv("PRS_CURATION_DIR", str(tmp_path / "curation"))
    cat = seed_catalog(tmp_path, 600)
    monkeypatch.setattr(mixin, "_catalog", cat)
    rows = [
        {
            "pgs_id": f"PGS{i:06}", "trait": "Height", "trait_reported": "Height",
            "trait_efo": "height", "trait_efo_id": "OBA_000001", "score": 0.2,
            "match_rate": 90.0, "quality_label": "High", "synthetic_quality": 90.0,
            "synthetic_quality_label": "High", "percentile": str(i % 99 + 1),
        }
        for i in range(600)
    ]

    def summary() -> list[dict]:
        visitor = state.ComputeGridState(_reflex_internal_init=True)
        visitor.prs_results = rows
        mixin.PRSComputeStateMixin.build_trait_summary(visitor)
        return [dict(row) for row in visitor.trait_summary_rows]

    before = summary()
    assert before[0]["n_models"] == len(rows)
    mixin.warm_prs_ui_caches()
    assert summary() == before


def test_matched_risk_lookups_and_invalidation(catalog: CountingCatalog) -> None:
    meta = catalog.metadata_dir
    pl.DataFrame({
        "efo_id": ["OBA_000001"] * 2, "sex": ["male", "female"],
        "prevalence": [0.1, 0.3], "ancestry": ["EUR", "AFR"],
    }).write_parquet(meta / "trait_prevalence.parquet")
    pl.DataFrame({
        "efo_id": ["OBA_000001"], "h2_liability": [0.2], "ancestry": ["EUR"],
    }).write_parquet(meta / "trait_heritability.parquet")
    first = catalog.absolute_risk("PGS000000", 1.0, sex="female")
    assert first is not None and first.population_prevalence == 0.3
    assert first.effect_size_citation == "Smith, Journal, PMID: 123"
    expected = catalog.absolute_risk_bundle("PGS000001", 1.0, selected_ancestry="AFR")
    assert expected.heritability_status == "used"
    with Profile() as profile:
        for i in range(6):
            assert catalog.absolute_risk(f"PGS{i:06}", 1.0, sex="female") == first
            assert catalog.absolute_risk_bundle(f"PGS{i:06}", 1.0, selected_ancestry="AFR") == expected
    assert not any(getattr(entry.code, "co_name", "") == "collect" for entry in profile.getstats())

    pl.DataFrame({"efo_id": ["OBA_000001"], "prevalence": [0.4]}).write_parquet(meta / "trait_prevalence.parquet")
    catalog.refresh_curation(force=True)
    updated = catalog.absolute_risk("PGS000000", 1.0)
    assert updated is not None and updated.population_prevalence == 0.4


def test_cache_hits_do_not_wait_for_writer(catalog: CountingCatalog) -> None:
    pl.DataFrame({
        "pgs_id": ["PGS000002"], "exclude_from_catalog": [True],
    }).write_parquet(catalog.metadata_dir / "catalog_scoring_flags.parquet")
    mixin.warm_prs_ui_caches(catalog)
    assert catalog.scores("GRCh38", include_excluded=True).collect().height == 6

    def read() -> tuple[int, int]:
        scores = mixin.compute_scores_grid_frame(catalog, "GRCh38", True, "Height")
        groups = mixin.trait_group_frame(catalog, "GRCh38", True, "ontology", "Model 1")
        return scores.height, groups["n_models"].item()

    with ThreadPoolExecutor(max_workers=1) as pool, catalog._cache_lock:
        assert pool.submit(read).result(timeout=10) == (5, 5)


def test_select_by_query_uses_warmed_frames(catalog: CountingCatalog) -> None:
    mixin.warm_prs_ui_caches()
    visitor = state.ComputeGridState(_reflex_internal_init=True)
    list(mixin.PRSComputeStateMixin.filter_and_select_scores_by_query(visitor, "Model 3"))
    assert visitor.selected_pgs_ids == ["PGS000003"]
    mixin.PRSComputeStateMixin.select_scores_by_query(visitor, "Model 2")
    mixin.PRSComputeStateMixin.select_filtered_scores(visitor)
    assert visitor.selected_pgs_ids == ["PGS000002", "PGS000003"]
    assert catalog.builds == 2
