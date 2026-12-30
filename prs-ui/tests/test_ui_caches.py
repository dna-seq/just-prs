"""Offline grid and dashboard tests against the real catalog and Reflex states."""

import asyncio
import json
import multiprocessing
import os
import pickle
import sys
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from cProfile import Profile
from functools import partial
from pathlib import Path
from threading import Barrier, Event, Thread, current_thread
from types import FrameType

import httpx
import polars as pl
import pytest

import just_prs.prs_catalog as pc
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
    pl.DataFrame({"efo_id": ["EFO_000001"], "prevalence": [0.1], "prevalence_type": ["lifetime"]}).write_parquet(meta / "trait_prevalence.parquet")
    pl.DataFrame({"efo_id": ["EFO_000001"], "h2_liability": [0.2]}).write_parquet(meta / "trait_heritability.parquet")
    mappings = catalog.raw_metadata_dir / "heritability"
    mappings.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(schema={"ukb_code": pl.String, "efo_id": pl.String}).write_parquet(mappings / "efo_ukb_mappings.parquet")
    pl.DataFrame(schema={"pgs_id": pl.String}).write_parquet(meta / "catalog_scoring_flags.parquet")
    pl.DataFrame(schema={"pgs_id": pl.String}).write_parquet(catalog.percentiles_dir / "chip_coverage.parquet")
    # A seeded cache stands for a warm host that already asked HF for a newer list
    # today, as PRS_CURATION_DIR stands for its curation; these tests count network calls.
    (meta / ".catalog_checked_at").touch()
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
        "prevalence": [0.1, 0.3], "ancestry": ["EUR", "AFR"], "prevalence_type": ["lifetime"] * 2,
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

    pl.DataFrame({"efo_id": ["OBA_000001"], "prevalence": [0.4], "prevalence_type": ["lifetime"]}).write_parquet(meta / "trait_prevalence.parquet")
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


def _render_inputs() -> tuple[list[dict], list[dict]]:
    samples = [
        {"label": "a", "color": "#113377", "ancestry": "EUR"},
        {"label": "b", "color": "#662244", "ancestry": "AFR"},
    ]
    results = [
        {
            "pgs_id": f"PGS{i:06}", "sample": sample["label"], "trait": trait,
            "trait_reported": trait, "trait_efo": trait.lower(), "trait_efo_id": "OBA_000001",
            "score": 0.2, "match_rate": 90.0, "quality_label": "High",
            "synthetic_quality": 90.0, "synthetic_quality_label": "High",
            "percentile": str(60 + j), "pct_AFR": str(54 + j), "pct_EUR": str(70 + j),
            "risk_estimate_methods": ["OR per SD"], "risk_estimates_by_method": {"OR per SD": "2.5%"},
            "build_mismatch": True, "detected_genome_build": "GRCh38",
        }
        for i, trait in enumerate(("Height", "Weight"))
        for j, sample in enumerate(samples)
    ]
    return results, samples


def _in_worker[T](build: Callable[[], T]) -> T:
    """Return a worker's actual output and propagate any exception to pytest."""
    output: Future[T] = Future()

    def run() -> None:
        try:
            output.set_result(build())
        except BaseException as exc:
            output.set_exception(exc)

    thread = Thread(target=run)
    thread.start()
    thread.join(timeout=60)
    return output.result(timeout=0)


@pytest.mark.parametrize("show_risk", [True, False])
def test_build_results_grid_in_worker(show_risk: bool) -> None:
    from prs_ui import build_results_grid

    results, samples = _render_inputs()
    original = deepcopy((results, samples))
    grid = _in_worker(lambda: build_results_grid(
        results, samples=samples, selected_ancestry="AFR", selected_reference_populations=["AFR", "EUR"],
        genome_build="GRCh37", show_all_risk_estimates=show_risk,
    ))
    assert (results, samples) == original
    json.dumps(grid)

    visitor = state.ComputeGridState(_reflex_internal_init=True)
    visitor.prs_results = results
    visitor.prs_samples = samples
    visitor.selected_ancestry = "AFR"
    visitor.selected_reference_populations = ["AFR", "EUR"]
    visitor.genome_build = "GRCh37"
    visitor.show_all_risk_estimates = show_risk
    visitor._build_prs_results_grid()
    assert grid == (visitor.prs_results_rows, visitor.prs_results_columns, visitor.prs_results_column_groups)
    assert [group["groupId"] for group in grid[2]] == (
        ["pop_percentiles", "risk_estimates"] if show_risk else ["pop_percentiles"]
    )


@pytest.mark.parametrize(("selected", "expected"), [("weight", "weight"), ("PGS000000", "height")])
def test_build_trait_summary_in_worker(catalog: CountingCatalog, selected: str, expected: str) -> None:
    from prs_ui import build_trait_summary_rows

    pl.DataFrame({
        "pgs_id": ["PGS000000", "PGS000001"], "superpopulation": ["AFR", "AFR"],
        "mean": [0., 0.], "std": [1., 1.], "n": [200, 200], "n_variants": [100, 90],
        "trait_reported": ["Height", "Weight"],
    }).write_parquet(catalog.percentiles_dir / "1000g_distributions.parquet")
    pl.DataFrame(schema={"pgs_id": pl.String, "severity": pl.String}).write_parquet(
        catalog.percentiles_dir / "1000g_distribution_quality_issues.parquet"
    )
    results, samples = _render_inputs()
    original = deepcopy((results, samples))
    reports_before = dict(mixin._TRAIT_CHART_CACHE)
    rows, columns, charts = _in_worker(lambda: build_trait_summary_rows(
        results, "ontology", "high_moderate", "AFR", "selected",
        samples=samples, selected_result_id=selected, catalog=catalog,
        large_chart_threshold=1, large_chart_height=460, large_chart_max_width=1700,
    ))
    assert (results, samples) == original
    assert mixin._TRAIT_CHART_CACHE == reports_before
    json.dumps((rows, columns, charts))

    visitor = state.TraitBrowserState(_reflex_internal_init=True)
    visitor.prs_results = results
    visitor.prs_samples = samples
    visitor.trait_dashboard_population = "AFR"
    visitor.trait_group_by = "ontology"
    visitor.selected_result_id = selected
    mixin.PRSComputeStateMixin.build_trait_summary(visitor, 1, 460, 1700)
    assert rows == visitor.trait_summary_rows
    assert columns == visitor.trait_summary_columns
    assert visitor.selected_result_id == expected
    assert visitor.selected_result_html
    assert charts == {expected: {
        "spec": visitor.selected_result_spec, "html": visitor.selected_result_html,
        "height": visitor.selected_result_html_height, "info": visitor.selected_result_info,
    }}

    # The embedder can publish the same output without calling the renderer again.
    recipient = state.TraitBrowserState(_reflex_internal_init=True)
    recipient.trait_dashboard_population = "AFR"
    recipient.trait_group_by = "ontology"
    recipient._apply_trait_summary(rows, columns, charts)
    assert recipient.selected_result_info == visitor.selected_result_info
    assert recipient.selected_result_html == visitor.selected_result_html
    assert recipient.status_message == visitor.status_message
    assert recipient._trait_chart_scope != visitor._trait_chart_scope
    assert mixin.get_cached_trait_chart(recipient._trait_chart_cache_key(expected)) == {
        key: charts[expected][key] for key in ("spec", "html", "height")
    }


@pytest.mark.parametrize("empty", [True, False])
def test_summary_in_worker_without_open_chart(catalog: CountingCatalog, empty: bool) -> None:
    from prs_ui import build_trait_summary_rows

    results, samples = _render_inputs()
    mode = "grouped" if empty else "individual"
    results = [] if empty else results[:1]
    samples = [] if empty else samples[:1]
    rows, columns, charts = _in_worker(lambda: build_trait_summary_rows(
        results, samples=samples, view_mode=mode, catalog=catalog,
    ))
    assert charts == {}
    visitor = state.ComputeGridState(_reflex_internal_init=True)
    visitor.prs_results = results
    visitor.prs_samples = samples
    visitor.prs_view_mode = mode
    visitor.selected_result_id = "PGS000000"
    mixin.PRSComputeStateMixin.build_trait_summary(visitor)
    assert rows == visitor.trait_summary_rows
    assert columns == visitor.trait_summary_columns
    assert visitor.trait_summary_visible == (not empty)
    assert visitor.selected_result_id == "PGS000000"


def _seed_icd(catalog: PRSCatalog) -> None:
    pl.DataFrame({"ukb_code": ["I10"], "efo_id": ["EFO_000001"]}).write_parquet(
        catalog.raw_metadata_dir / "heritability" / "efo_ukb_mappings.parquet"
    )


def _summary(catalog: PRSCatalog) -> list[dict]:
    results, _ = _render_inputs()
    return mixin.build_trait_summary_rows(results[:1], catalog=catalog, view_mode="individual")[0]


def test_offline_summary_preserves_live_library_lookup(catalog: CountingCatalog, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_icd(catalog)
    calls = []

    def send(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        calls.append(request.url)
        return httpx.Response(200, json={"_embedded": {"terms": [{"obo_xref": ["ICD10:I10"]}]}}, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    assert _summary(catalog)
    assert calls == []
    assert catalog.absolute_risk_bundle("PGS000000", 1.0).estimates
    assert len(calls) == 1
    assert _summary(catalog)
    assert len(calls) == 1


@pytest.mark.parametrize("found", [True, False])
def test_background_alias_warmup(catalog: CountingCatalog, monkeypatch: pytest.MonkeyPatch, found: bool) -> None:
    _seed_icd(catalog)
    entered, release = Event(), Event()
    calls = []

    def send(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        calls.append(current_thread())
        entered.set()
        release.wait(5)
        if not found:
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(200, json={"_embedded": {"terms": [{"obo_xref": ["ICD10:I10"]}]}}, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            pool.submit(mixin.warm_prs_ui_caches, catalog).result(timeout=2)
            assert entered.wait(2)
            assert ("ui_ready", "GRCh38", True) in catalog._derived
            pool.submit(mixin.warm_prs_ui_caches, catalog).result(timeout=2)
            assert pool.submit(_summary, catalog).result(timeout=2)
            assert len(calls) == 1
        finally:
            release.set()
    calls[0].join(timeout=5)
    assert not calls[0].is_alive()
    path = catalog.raw_metadata_dir / "ontology_xrefs" / "OBA_000001.json"
    assert bool(json.loads(path.read_text())["icd10_codes"]) == found
    assert bool(catalog.absolute_risk_bundle("PGS000000", 1.0, allow_network=False).estimates) == found
    assert len(calls) == 1


def _annotations(directory: Path, label: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "score_annotations.parquet"
    pl.DataFrame({"pgs_id": ["PGS000000"], "concept_label": [label]}).write_parquet(path)
    return path


@pytest.mark.parametrize("source", ["reference", "by_sex", "curation"])
def test_summary_during_download(catalog: CountingCatalog, monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    monkeypatch.delenv(pc.CURATION_DIR_ENV)
    _annotations(catalog.curation_dir, "Before")
    (catalog.curation_dir / ".pulled_at").touch()
    mixin.warm_prs_ui_caches(catalog)
    entered, release = Event(), Event()
    calls = []

    def download(directory: Path, **kwargs: object) -> Path | dict[str, Path]:
        calls.append(directory)
        entered.set()
        release.wait(5)
        if source == "curation":
            return {"score_annotations.parquet": _annotations(directory, "After")}
        if source == "by_sex":
            path = directory / pc.distributions_by_sex_filename("1000g")
            pl.DataFrame({"pgs_id": ["PGS000000"], "sex": ["female"]}).write_parquet(path)
            return path
        path = directory / "1000g_distributions.parquet"
        pl.DataFrame({"pgs_id": ["PGS000000"]}).write_parquet(path)
        return path

    if source == "curation":
        monkeypatch.setattr(pc, "pull_curation_tables", download)
        refresh = partial(catalog.refresh_curation, force=True)
    elif source == "by_sex":
        pl.DataFrame({"pgs_id": ["PGS000000"]}).write_parquet(catalog.percentiles_dir / "1000g_distributions.parquet")
        pl.DataFrame(schema={"pgs_id": pl.String, "severity": pl.String}).write_parquet(
            catalog.percentiles_dir / "1000g_distribution_quality_issues.parquet"
        )
        monkeypatch.setattr(pc, "pull_reference_distributions_by_sex", download)
        refresh = catalog.reference_distributions_by_sex
    else:
        monkeypatch.setattr(pc, "pull_reference_distributions", download)
        refresh = catalog._refresh_reference_distributions
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(refresh)
        try:
            assert entered.wait(2)
            second = pool.submit(refresh)
            assert pool.submit(_summary, catalog).result(timeout=2)
            assert catalog.score_directions()["concept_label"].item() == "Before"
        finally:
            release.set()
        first.result()
        second.result()
    assert len(calls) == 1


def test_a_late_reader_does_not_pull_the_by_sex_curves_again(catalog: CountingCatalog, monkeypatch: pytest.MonkeyPatch) -> None:
    """It saw no file, then waited while another reader's pull finished."""
    local = catalog.percentiles_dir / pc.distributions_by_sex_filename("1000g")
    local.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"pgs_id": ["PGS000000"]}).write_parquet(local.with_name("1000g_distributions.parquet"))
    pl.DataFrame(schema={"pgs_id": pl.String, "severity": pl.String}).write_parquet(
        local.with_name("1000g_distribution_quality_issues.parquet")
    )
    pulls, cached = [], catalog._cached

    def after_the_other(key: tuple[str, ...], *args: object, **kwargs: object) -> object:
        if key[0] == "pull_by_sex":
            pl.DataFrame({"pgs_id": ["PGS000000"], "sex": ["female"]}).write_parquet(local)
        return cached(key, *args, **kwargs)

    monkeypatch.setattr(catalog, "_cached", after_the_other)
    monkeypatch.setattr(pc, "pull_reference_distributions_by_sex", lambda directory, **_: pulls.append(directory))
    curves = catalog.reference_distributions_by_sex()
    assert pulls == [] and curves is not None and curves.collect()["sex"].to_list() == ["female"]


def test_percentile_miss_keeps_selectors_and_risk(catalog: CountingCatalog, monkeypatch: pytest.MonkeyPatch) -> None:
    mixin.warm_prs_ui_caches(catalog)
    _summary(catalog)
    before = dict(catalog._derived)

    def download(directory: Path, panel: str) -> Path:
        path = directory / f"{panel}_distributions.parquet"
        pl.DataFrame({"pgs_id": ["PGS000000"]}).write_parquet(path)
        return path

    monkeypatch.setattr(pc, "pull_reference_distributions", download)
    catalog._refresh_reference_distributions()
    for key, value in before.items():
        assert catalog._derived[key] is value, key
    assert catalog.builds == 2


@pytest.mark.parametrize("reader", ["scores", "search", "directions", "ui"])
def test_stale_curation_read_refreshes_once(
    catalog: CountingCatalog, monkeypatch: pytest.MonkeyPatch, reader: str,
) -> None:
    monkeypatch.delenv(pc.CURATION_DIR_ENV)
    monkeypatch.setenv(pc.CURATION_MAX_AGE_ENV, "24")
    _annotations(catalog.curation_dir, "Before")
    stamp = catalog.curation_dir / ".pulled_at"
    stamp.touch()
    mixin.warm_prs_ui_caches(catalog)
    risk = catalog._derived[("risk", "prevalence")]
    workers = []
    entered, release = Event(), Event()

    def pull(directory: Path) -> dict[str, Path]:
        workers.append(current_thread())
        entered.set()
        release.wait(5)
        return {"score_annotations.parquet": _annotations(directory, "After")}

    monkeypatch.setattr(pc, "pull_curation_tables", pull)
    catalog._curation_checked_at = 0
    os.utime(stamp, (0, 0))

    def read() -> str:
        if reader == "directions":
            frame = catalog.score_directions()
        elif reader == "ui":
            frame = mixin.compute_scores_grid_frame(catalog, "GRCh38", True)
        elif reader == "search":
            frame = catalog.search("height", "GRCh38").collect()
        else:
            frame = catalog.scores("GRCh38").collect()
        return frame.filter(pl.col("pgs_id") == "PGS000000")["concept_label"].item()

    try:
        assert read() == "Before"
        assert entered.wait(1)
        assert read() == "Before"
        assert workers != [current_thread()]
    finally:
        release.set()
    workers[0].join(5)
    assert read() == "After"
    assert len(workers) == 1
    assert catalog._derived[("risk", "prevalence")] is risk


def _init_worker(catalog: PRSCatalog) -> None:
    mixin._catalog = catalog
    mixin.warm_prs_ui_caches()


def _worker_ready() -> bool:
    return ("ui_ready", "GRCh38", True) in mixin._catalog._derived


def test_catalog_spawn_and_deepcopy(catalog: CountingCatalog) -> None:
    mixin.warm_prs_ui_caches(catalog)
    results, samples = _render_inputs()
    grid = mixin.build_results_grid(results, samples=samples)
    summary = mixin.build_trait_summary_rows(results, samples=samples, view_mode="individual")
    for other in (deepcopy(catalog), pickle.loads(pickle.dumps(catalog))):
        assert other.cache_dir == catalog.cache_dir
        assert other._cache_lock is not catalog._cache_lock
        assert not other._derived
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker, initargs=(catalog,),
    ) as pool:
        assert pool.submit(_worker_ready).result(timeout=60)
        assert pool.submit(mixin.build_results_grid, results, samples=samples).result() == grid
        for kwargs in ({}, {"catalog": catalog}):
            assert pool.submit(
                mixin.build_trait_summary_rows, results, samples=samples, view_mode="individual", **kwargs,
            ).result() == summary


def test_curation_zero_age_and_failed_refresh(catalog: CountingCatalog, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(pc.CURATION_DIR_ENV)
    monkeypatch.setenv(pc.CURATION_MAX_AGE_ENV, "0")
    _annotations(catalog.curation_dir, "Published")
    (catalog.curation_dir / ".pulled_at").touch()
    attempts = []

    def interrupted(directory: Path) -> None:
        attempts.append(directory)
        _annotations(directory, "Incomplete")
        raise OSError("connection lost")

    monkeypatch.setattr(pc, "pull_curation_tables", interrupted)
    catalog.refresh_curation()
    catalog._curation_checked_at = 0
    for _ in range(2):
        assert catalog.score_directions()["concept_label"].item() == "Published"
    assert len(attempts) == 1


def test_changed_audit_only_rebuilds_ui(catalog: CountingCatalog, monkeypatch: pytest.MonkeyPatch) -> None:
    mixin.warm_prs_ui_caches(catalog)
    previous = catalog._derived[("scores", "GRCh38", True, False)]

    def pull(directory: Path, panel: str) -> Path:
        path = directory / f"{panel}_distributions.parquet"
        pl.DataFrame({"pgs_id": ["PGS000000"]}).write_parquet(path)
        pl.DataFrame({"pgs_id": ["PGS000000"], "severity": ["WARN"], "issue": ["warning"]}).write_parquet(
            directory / f"{panel}_distribution_quality_issues.parquet"
        )
        return path

    monkeypatch.setattr(pc, "pull_reference_distributions", pull)
    catalog.refresh_reference_cache()
    assert ("ui_ready", "GRCh38", True) not in catalog._derived
    frame = mixin.compute_scores_grid_frame(catalog, "GRCh38", True, "PGS000000")
    assert frame["reference_audit_label"].item() == "Warnings"
    assert catalog._derived[("scores", "GRCh38", True, False)] is previous


def test_cold_dashboard_skips_missing_downloads(catalog: CountingCatalog, monkeypatch: pytest.MonkeyPatch) -> None:
    """No score bootstrap, mapping, risk or chart request on a partially staged host."""
    for path in (
        catalog.raw_metadata_dir / "heritability/efo_ukb_mappings.parquet",
        catalog.metadata_dir / "publications.parquet",
        catalog.metadata_dir / "trait_heritability.parquet",
        catalog.metadata_dir / "catalog_scoring_flags.parquet",
    ):
        path.unlink()
    calls = []

    def refused(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        calls.append(request.url)
        raise httpx.ConnectError("offline", request=request)

    monkeypatch.setattr(httpx.Client, "send", refused)
    results, _ = _render_inputs()
    rows, _, charts = mixin.build_trait_summary_rows(results[:1], catalog=catalog)
    assert rows and charts and not calls
    assert ("metadata",) not in catalog._derived
    assert "1000g" not in catalog._ref_dist_cache


def test_single_risk_local_only(catalog: CountingCatalog) -> None:
    path = catalog.metadata_dir / "scores.parquet"
    pl.read_parquet(path).with_columns(trait_efo_id=pl.lit("EFO_000001")).write_parquet(path)
    local = catalog.absolute_risk("PGS000000", 1.0, allow_network=False)
    assert ("metadata",) not in catalog._derived
    assert local is not None and local == catalog.absolute_risk("PGS000000", 1.0)


def test_dashboard_does_not_join_library_ols(catalog: CountingCatalog, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_icd(catalog)
    entered, release = Event(), Event()
    calls = []

    def delayed(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        calls.append(request.url)
        entered.set()
        release.wait(5)
        return httpx.Response(200, request=request, json={"_embedded": {"terms": []}})

    monkeypatch.setattr(httpx.Client, "send", delayed)
    with ThreadPoolExecutor(max_workers=3) as pool:
        live = [pool.submit(catalog.absolute_risk_bundle, f"PGS{i:06}", 1.0) for i in range(2)]
        try:
            assert entered.wait(2)
            assert pool.submit(_summary, catalog).result(timeout=2)
        finally:
            release.set()
        for result in live:
            assert not result.result().estimates
    assert len(calls) == 1


def test_uncalibrated_row_is_not_called_low_coverage() -> None:
    """A score with only an AUROC has no percentile (issue #10); it must not be shown
    as a low-coverage percentile, while a real low-coverage percentile still is."""
    from prs_ui import build_results_grid

    base = {
        "trait": "Height", "trait_reported": "Height", "trait_efo": "height",
        "score": 0.2, "match_rate": 90.0, "quality_label": "High",
        "percentile_reliable": False,
    }
    uncalibrated = {
        **base, "pgs_id": "PGS000001", "percentile": "", "percentile_method": "auroc_approx",
        "percentile_caveat": "AUROC alone does not establish the raw-score population mean or SD.",
    }
    low_coverage = {
        **base, "pgs_id": "PGS000002", "percentile": "97.0", "percentile_method": "reference_panel",
        "weight_mass_coverage": 0.1, "percentile_caveat": "Only 10% of the weight mass matched.",
    }
    rows, _, _ = build_results_grid([uncalibrated, low_coverage])
    by_id = {row["pgs_id"]: row for row in rows}

    def side_labels(row: dict) -> list[str]:
        return [item["label"] for item in row["population_percentiles_chart"]["sideItems"]]

    def badges(row: dict) -> list[str]:
        return [badge["label"] for badge in row["result_suggestions"]]

    first = by_id["PGS000001"]
    assert first["percentile_method"] == "No calibration"
    assert "No calibrated percentile" in side_labels(first)
    assert "⚠ Low-coverage percentile" not in side_labels(first)
    assert not any("weight-mass coverage" in label for label in badges(first))

    second = by_id["PGS000002"]
    assert second["percentile_method"] == "1000G ref"
    assert "⚠ Low-coverage percentile" in side_labels(second)
    assert "No calibrated percentile" not in side_labels(second)
    assert any("weight-mass coverage" in label for label in badges(second))


def test_heritability_column_shows_the_samples_population_summary() -> None:
    """The grid's Heritability column shows the same population-filtered h² as the
    row's own detail panel, not the raw every-population string it once overwrote it with."""
    from prs_ui import build_results_grid

    metrics = [
        {"population": "European", "h2": "0.40", "source": "Pan-UKBB"},
        {"population": "African", "h2": "0.10", "source": "Pan-UKBB"},
    ]
    row = {
        "pgs_id": "PGS000001", "trait": "Height", "trait_reported": "Height", "trait_efo": "height",
        "score": 0.2, "percentile": "60.0", "percentile_method": "reference_panel",
        "percentile_reliable": True, "match_rate": 90.0, "quality_label": "High",
        "heritability": "European h²=0.40 (Pan-UKBB); African h²=0.10 (Pan-UKBB)",
        "heritability_metrics": metrics,
    }
    rows, _, _ = build_results_grid([row], selected_ancestry="EUR")
    shown = rows[0]["heritability"]
    panel = [
        item["value"] for item in rows[0]["population_percentiles_chart"]["sideItems"]
        if item["label"].startswith("Heritability")
    ]
    assert "African" not in shown
    assert "European h²=0.40" in shown
    assert panel and panel[0] == shown
