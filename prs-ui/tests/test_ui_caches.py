"""Offline grid and dashboard tests against the real catalog and Reflex states."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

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
    monkeypatch.setattr(state, "_catalog", cat)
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

    def visit() -> None:
        ready.wait()
        mixin.warm_prs_ui_caches(include_harmonized=(True,))

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(visit) for _ in range(2)]
        for future in futures:
            future.result()
    assert catalog.builds == 1

    assert len([key for key in catalog._derived if key[0] == "ui_traits"]) == len(mixin.TRAIT_GROUP_BY_VALUES)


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
