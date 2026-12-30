"""Local parquet IO for the public sample-score dataset."""

from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path

import polars as pl
from eliot import log_message, start_action

from just_prs.sample_scores.models import (
    DEFAULT_SAMPLE_SCORES_REPO,
    SCORE_ALGORITHM_VERSION,
    RuntimeResultRow,
    SampleAncestryRecord,
    SampleRecord,
)
from just_prs.scoring import parquet_cache_is_readable, resolve_cache_dir

SAMPLES_FILENAME = "samples.parquet"
RUNTIME_RESULTS_FILENAME = "runtime_results.parquet"
MANIFEST_FILENAME = "manifest.json"
EVIDENCE_MANIFEST_FILENAME = "evidence_manifest.json"
RUNTIME_MANIFEST_FILENAME = "runtime_manifest.json"
SAMPLE_ANCESTRY_FILENAME = "sample_ancestry.parquet"
# Touched on every check for newer published results.
_CHECK_STAMP = ".checked_at"
_refresh_lock = threading.Lock()
_checked_by_this_process: set[Path] = set()


def sample_scores_dir(cache_dir: Path | None = None) -> Path:
    root = cache_dir if cache_dir is not None else resolve_cache_dir()
    return root / "sample_scores"


def samples_path(cache_dir: Path | None = None) -> Path:
    return sample_scores_dir(cache_dir) / SAMPLES_FILENAME


def runtime_results_path(cache_dir: Path | None = None) -> Path:
    return sample_scores_dir(cache_dir) / RUNTIME_RESULTS_FILENAME


def sample_ancestry_path(cache_dir: Path | None = None) -> Path:
    return sample_scores_dir(cache_dir) / SAMPLE_ANCESTRY_FILENAME


def load_samples(cache_dir: Path | None = None) -> list[SampleRecord]:
    path = samples_path(cache_dir)
    if not parquet_cache_is_readable(path):
        return []
    frame = pl.read_parquet(path)
    return [SampleRecord.model_validate(row) for row in frame.iter_rows(named=True)]


def write_samples(samples: list[SampleRecord], cache_dir: Path | None = None) -> Path:
    path = samples_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([sample.model_dump() for sample in samples]).write_parquet(path)
    return path


def load_runtime_results(cache_dir: Path | None = None) -> pl.DataFrame:
    path = runtime_results_path(cache_dir)
    if not parquet_cache_is_readable(path):
        return pl.DataFrame()
    return pl.read_parquet(path)


def load_sample_ancestry(cache_dir: Path | None = None) -> list[SampleAncestryRecord]:
    path = sample_ancestry_path(cache_dir)
    if not parquet_cache_is_readable(path):
        return []
    frame = pl.read_parquet(path)
    return [SampleAncestryRecord.model_validate(row) for row in frame.iter_rows(named=True)]


def write_sample_ancestry(
    rows: list[SampleAncestryRecord],
    cache_dir: Path | None = None,
) -> Path:
    path = sample_ancestry_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([row.model_dump() for row in rows]).write_parquet(path)
    return path


def write_runtime_results(
    rows: list[RuntimeResultRow] | pl.DataFrame,
    cache_dir: Path | None = None,
) -> Path:
    path = runtime_results_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = rows if isinstance(rows, pl.DataFrame) else pl.DataFrame(
        [row.model_dump() for row in rows]
    )
    frame.write_parquet(path)
    return path


def has_current_runtime_row(
    *, pgs_id: str, scoring_build: str, score_profile_id: str, cache_dir: Path | None = None,
) -> bool:
    """Whether any genome has a published ok row of this score made by today's engine."""
    path = runtime_results_path(cache_dir)
    if not parquet_cache_is_readable(path):
        return False
    return not (
        pl.scan_parquet(path)
        .filter(
            pl.col("pgs_id") == pgs_id,
            pl.col("scoring_build") == scoring_build,
            pl.col("score_profile_id") == score_profile_id,
            pl.col("status") == "ok",
            pl.col("score_algorithm_version") == SCORE_ALGORITHM_VERSION,
        )
        .head(1).collect().is_empty()
    )


def lookup_runtime_row(
    *,
    sample_id: str,
    pgs_id: str,
    scoring_build: str,
    score_profile_id: str,
    scoring_fingerprint: str | None = None,
    cache_dir: Path | None = None,
) -> RuntimeResultRow | None:
    """Return the published runtime row when keys (and optional fingerprint) match."""
    frame = load_runtime_results(cache_dir)
    if frame.is_empty():
        return None
    filtered = frame.filter(
        (pl.col("sample_id") == sample_id)
        & (pl.col("pgs_id") == pgs_id)
        & (pl.col("scoring_build") == scoring_build)
        & (pl.col("score_profile_id") == score_profile_id)
        & (pl.col("status") == "ok")
    )
    if scoring_fingerprint is not None and "scoring_fingerprint" in filtered.columns:
        filtered = filtered.filter(pl.col("scoring_fingerprint") == scoring_fingerprint)
    if filtered.is_empty():
        return None
    return RuntimeResultRow.model_validate(filtered.row(0, named=True))


def ensure_local_dataset(
    cache_dir: Path | None = None,
    *,
    repo_id: str = DEFAULT_SAMPLE_SCORES_REPO,
    pull: bool = True,
) -> Path:
    """Return the local sample-scores directory: pulled from HF when missing, and kept current.

    A readable copy is compared with the published results' last commit at most once per
    ``PRS_CATALOG_MAX_AGE_HOURS`` (``0`` = once per process), and replaced when that commit is
    newer. A copy newer than the published one, a pipeline host's own, is never replaced. A
    failed check or pull keeps the copy.
    """
    local = sample_scores_dir(cache_dir)
    if not pull:
        return local
    if not parquet_cache_is_readable(samples_path(cache_dir)):
        with start_action(action_type="sample_scores:ensure_local_dataset", repo_id=repo_id):
            from just_prs.hf import pull_sample_scores

            pull_sample_scores(local, repo_id=repo_id)
        return local
    if _refresh_check_is_due(local):
        try:
            _refresh_local_dataset(local, repo_id)
        except Exception as exc:  # offline: the copy stays, every row in it is still checked
            log_message(message_type="sample_scores:refresh_failed", repo_id=repo_id, error=str(exc))
    return local


def _refresh_check_is_due(local: Path) -> bool:
    """Whether to ask HF now. Saying yes stamps it, so an offline host waits a full period."""
    from just_prs.prs_catalog import _catalog_max_age_hours

    max_age_hours = _catalog_max_age_hours()
    stamp = local / _CHECK_STAMP
    with _refresh_lock:
        if max_age_hours == 0:
            if local in _checked_by_this_process:
                return False
        elif stamp.exists() and time.time() - stamp.stat().st_mtime < max_age_hours * 3600:
            return False
        _checked_by_this_process.add(local)
        try:
            stamp.touch()
        except OSError:
            return False  # A read-only cache could not take a newer copy either.
        return True


def _refresh_local_dataset(local: Path, repo_id: str) -> bool:
    """Replace the copy when the published results are newer; True when it was replaced."""
    from just_prs.hf import HF_DATA_PREFIX, published_file_time, pull_sample_scores

    results = local / RUNTIME_RESULTS_FILENAME
    if not parquet_cache_is_readable(results):
        pull_sample_scores(local, repo_id=repo_id)  # fills only what is missing
        return True
    published = published_file_time(f"{HF_DATA_PREFIX}/{RUNTIME_RESULTS_FILENAME}", repo_id)
    if published is None or published <= results.stat().st_mtime:
        return False
    # Beside the copy, so each file is swapped in by a rename, and only once the two that
    # answer lookups are whole.
    with tempfile.TemporaryDirectory(dir=local, prefix=".refresh-") as staging_name:
        staging = pull_sample_scores(Path(staging_name), repo_id=repo_id)
        if not all(parquet_cache_is_readable(staging / name) for name in (SAMPLES_FILENAME, RUNTIME_RESULTS_FILENAME)):
            return False
        for path in sorted(staging.iterdir()):
            if path.is_file():
                os.replace(path, local / path.name)
    log_message(message_type="sample_scores:refreshed", repo_id=repo_id, published=published)
    return True
