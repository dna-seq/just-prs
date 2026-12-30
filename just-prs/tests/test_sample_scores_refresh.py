"""An install's copy of the public genomes' published scores follows the published one.

The bug: a copy pulled once was never renewed, so an install that held the table of
2026-08 would not have seen a republished one. Real requests, no mocks.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import polars as pl
import pytest

from just_prs.hf import DEFAULT_HF_SAMPLE_SCORES_REPO, HF_DATA_PREFIX, published_file_time
from just_prs.prs_catalog import CATALOG_MAX_AGE_ENV
from just_prs.sample_scores.store import (
    ensure_local_dataset,
    load_samples,
    runtime_results_path,
    samples_path,
)

_OLD = time.mktime((2020, 1, 1, 0, 0, 0, 0, 0, -1))
_RESULTS = f"{HF_DATA_PREFIX}/runtime_results.parquet"


def _plant(cache_dir: Path, mtime: float) -> None:
    """A stand-in for an install's copy, dated ``mtime``."""
    samples_path(cache_dir).parent.mkdir(parents=True)
    for path in (samples_path(cache_dir), runtime_results_path(cache_dir)):
        pl.DataFrame({"sample_id": ["planted"]}).write_parquet(path)
        os.utime(path, (mtime, mtime))


def _is_planted(cache_dir: Path) -> bool:
    return pl.read_parquet(runtime_results_path(cache_dir))["sample_id"].to_list() == ["planted"]


@pytest.mark.parametrize("max_age", ["24", "0"])
def test_an_older_copy_is_replaced_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_age: str) -> None:
    monkeypatch.setenv(CATALOG_MAX_AGE_ENV, max_age)
    _plant(tmp_path, _OLD)
    local = ensure_local_dataset(tmp_path)
    assert not _is_planted(tmp_path)
    assert {"anton", "livia"} <= {sample.sample_id for sample in load_samples(tmp_path)}
    assert set(pl.read_parquet(runtime_results_path(tmp_path), columns=["sample_id"])["sample_id"]) == {
        sample.sample_id for sample in load_samples(tmp_path)
    }
    assert not list(local.glob(".refresh-*")), "the staging folder must not be left behind"

    # Asked once: the next lookup of the same period or process does not ask again.
    for path in (samples_path(tmp_path), runtime_results_path(tmp_path)):
        pl.DataFrame({"sample_id": ["planted"]}).write_parquet(path)
        os.utime(path, (_OLD, _OLD))
    ensure_local_dataset(tmp_path)
    assert _is_planted(tmp_path)


def test_a_copy_newer_than_the_published_one_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pipeline host's own results must never give way to an older published table."""
    monkeypatch.setenv(CATALOG_MAX_AGE_ENV, "24")
    published = published_file_time(_RESULTS, DEFAULT_HF_SAMPLE_SCORES_REPO)
    assert published is not None
    _plant(tmp_path, published + 3600)
    local = ensure_local_dataset(tmp_path)
    assert _is_planted(tmp_path)
    assert (local / ".checked_at").exists()


def test_a_failed_check_keeps_the_copy_and_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CATALOG_MAX_AGE_ENV, "24")
    _plant(tmp_path, _OLD)
    ensure_local_dataset(tmp_path, repo_id="just-dna-seq/no-such-dataset-anywhere")
    assert _is_planted(tmp_path)
    ensure_local_dataset(tmp_path)
    assert _is_planted(tmp_path), "the failed check counts as this period's"


def test_no_pull_asks_nothing(tmp_path: Path) -> None:
    _plant(tmp_path, _OLD)
    local = ensure_local_dataset(tmp_path, pull=False)
    assert _is_planted(tmp_path)
    assert not (local / ".checked_at").exists()
