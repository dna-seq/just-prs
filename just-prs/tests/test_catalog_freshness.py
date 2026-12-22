"""An installed catalog and the pipeline notice when the published source is newer.

Up to just-prs 0.12.3 both trusted file existence: an install that once pulled the
cleaned catalog from Hugging Face never asked again, and the pipeline reused its
first download of each PGS Catalog sheet forever. Real requests, no mocks.
"""

import os
import time
from pathlib import Path

import polars as pl
import pytest
from huggingface_hub import hf_hub_download

from just_prs.ftp import metadata_sheet_is_stale
from just_prs.hf import DEFAULT_HF_CATALOG_REPO, published_cleaned_metadata_time
from just_prs.prs_catalog import CATALOG_MAX_AGE_ENV, PRSCatalog

_OLD = time.mktime((2020, 1, 1, 0, 0, 0, 0, 0, -1))
_CORE = ("scores.parquet", "performance.parquet", "best_performance.parquet")


def _plant_old_copy(metadata_dir: Path, mtime: float) -> None:
    """A one-row stand-in for an install's cached catalog, dated ``mtime``."""
    metadata_dir.mkdir(parents=True, exist_ok=True)
    for name in _CORE:
        path = metadata_dir / name
        pl.DataFrame({"pgs_id": ["PGS999999"]}).write_parquet(path)
        os.utime(path, (mtime, mtime))


def _published_pgs_ids(tmp_path: Path) -> set[str]:
    path = hf_hub_download(
        DEFAULT_HF_CATALOG_REPO, "data/metadata/scores.parquet",
        repo_type="dataset", local_dir=tmp_path / "expected",
    )
    return set(pl.read_parquet(path, columns=["pgs_id"])["pgs_id"])


def test_an_install_with_an_older_copy_loads_the_published_list(tmp_path, monkeypatch):
    monkeypatch.setenv(CATALOG_MAX_AGE_ENV, "24")
    catalog = PRSCatalog(cache_dir=tmp_path / "cache")
    _plant_old_copy(catalog.metadata_dir, _OLD)

    catalog._load_metadata()

    loaded = set(pl.read_parquet(catalog.metadata_dir / "scores.parquet", columns=["pgs_id"])["pgs_id"])
    assert loaded == _published_pgs_ids(tmp_path)
    assert not list(catalog.metadata_dir.glob("tmp*")), "the staging folder must not be left behind"


def test_a_local_copy_newer_than_the_published_one_is_kept(tmp_path, monkeypatch):
    """A pipeline host's own fresh build must never be replaced by an older HF copy."""
    monkeypatch.setenv(CATALOG_MAX_AGE_ENV, "24")
    published = published_cleaned_metadata_time()
    assert published is not None
    catalog = PRSCatalog(cache_dir=tmp_path / "cache")
    _plant_old_copy(catalog.metadata_dir, published + 3600)

    assert catalog._refresh_cleaned_parquets_if_newer() is False
    assert pl.read_parquet(catalog.metadata_dir / "scores.parquet")["pgs_id"].to_list() == ["PGS999999"]
    assert (catalog.metadata_dir / ".catalog_checked_at").exists()


def test_a_recent_check_does_not_ask_again(tmp_path, monkeypatch):
    monkeypatch.setenv(CATALOG_MAX_AGE_ENV, "24")
    catalog = PRSCatalog(cache_dir=tmp_path / "cache")
    _plant_old_copy(catalog.metadata_dir, _OLD)
    (catalog.metadata_dir / ".catalog_checked_at").touch()

    assert catalog._refresh_cleaned_parquets_if_newer() is False
    assert pl.read_parquet(catalog.metadata_dir / "scores.parquet")["pgs_id"].to_list() == ["PGS999999"]


@pytest.mark.parametrize("age", ["0", "24"])
def test_an_expired_check_asks_again(tmp_path, monkeypatch, age):
    monkeypatch.setenv(CATALOG_MAX_AGE_ENV, age)
    catalog = PRSCatalog(cache_dir=tmp_path / "cache")
    _plant_old_copy(catalog.metadata_dir, _OLD)
    stamp = catalog.metadata_dir / ".catalog_checked_at"
    stamp.touch()
    if age != "0":
        os.utime(stamp, (_OLD, _OLD))

    assert catalog._refresh_cleaned_parquets_if_newer() is True



def test_a_running_catalog_picks_up_a_newer_published_list(tmp_path, monkeypatch):
    """A long-running UI used to keep its first list until restart or ``reload()``."""
    monkeypatch.setenv(CATALOG_MAX_AGE_ENV, "24")
    catalog = PRSCatalog(cache_dir=tmp_path / "cache")
    _plant_old_copy(catalog.metadata_dir, _OLD)
    stamp = catalog.metadata_dir / ".catalog_checked_at"
    stamp.touch()  # checked moments ago: the load keeps the planted copy
    assert catalog._ensure_scores().select("pgs_id").collect()["pgs_id"].to_list() == ["PGS999999"]

    catalog._catalog_checked_at = _OLD  # a day later, in the same process
    os.utime(stamp, (_OLD, _OLD))
    catalog._ensure_scores()
    thread = getattr(catalog, "_catalog_refresh_thread", None)
    if thread is not None:
        thread.join(timeout=300)

    loaded = set(catalog._ensure_scores().select("pgs_id").collect()["pgs_id"])
    assert loaded == _published_pgs_ids(tmp_path)


def test_a_running_catalog_follows_a_list_another_process_pulled(tmp_path, monkeypatch):
    """Processes sharing a cache share the stamp, so the check is not due in the one that did not pull."""
    monkeypatch.setenv(CATALOG_MAX_AGE_ENV, "24")
    running = PRSCatalog(cache_dir=tmp_path / "cache")
    _plant_old_copy(running.metadata_dir, _OLD)
    stamp = running.metadata_dir / ".catalog_checked_at"
    stamp.touch()
    assert running._ensure_scores().select("pgs_id").collect()["pgs_id"].to_list() == ["PGS999999"]

    os.utime(stamp, (_OLD, _OLD))
    PRSCatalog(cache_dir=tmp_path / "cache")._load_metadata()  # another worker starts and pulls
    assert time.time() - stamp.stat().st_mtime < 3600

    running._catalog_checked_at = _OLD
    running._ensure_scores()
    thread = getattr(running, "_catalog_refresh_thread", None)
    if thread is not None:
        thread.join(timeout=300)

    loaded = set(running._ensure_scores().select("pgs_id").collect()["pgs_id"])
    assert loaded == _published_pgs_ids(tmp_path)

def test_a_metadata_sheet_older_than_ebis_is_stale(tmp_path):
    cached = tmp_path / "scores.parquet"
    assert metadata_sheet_is_stale("scores", cached) is True  # missing

    pl.DataFrame({"x": [1]}).write_parquet(cached)
    os.utime(cached, (_OLD, _OLD))
    assert metadata_sheet_is_stale("scores", cached) is True

    now = time.time()
    os.utime(cached, (now, now))
    assert metadata_sheet_is_stale("scores", cached) is False


def test_push_to_hf_publishes_ebis_current_list_not_the_local_copy(tmp_path, monkeypatch):
    """A local copy may be the one pulled from HF; pushing it back republished the old list.

    Only the upload itself is replaced, by a recorder: the rebuild runs on EBI's real sheets.
    """
    import just_prs.hf

    catalog = PRSCatalog(cache_dir=tmp_path / "cache")
    _plant_old_copy(catalog.metadata_dir, _OLD)
    scores_dir = tmp_path / "cache" / "scores"
    scores_dir.mkdir()
    pl.DataFrame({"x": [1]}).write_parquet(scores_dir / "PGS000001_hmPOS_GRCh38.parquet")
    pushed: dict[str, set[str]] = {}

    def record(*, metadata_dir: Path, **_: object) -> None:
        pushed["ids"] = set(pl.read_parquet(metadata_dir / "scores.parquet", columns=["pgs_id"])["pgs_id"])

    monkeypatch.setattr(just_prs.hf, "push_pgs_catalog", record)
    catalog.push_to_hf(token="unused")

    assert pushed["ids"] != {"PGS999999"}, "the planted local copy was pushed"
    raw = pl.read_parquet(catalog.raw_metadata_dir / "scores.parquet")
    assert pushed["ids"] == set(raw["Polygenic Score (PGS) ID"])
