"""Bulk download of PGS Catalog data via EBI FTP/HTTPS using fsspec."""

import gzip
import io
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable, Literal

import fsspec
import httpx
import polars as pl
from eliot import log_message, start_action

from just_prs.scoring import parquet_cache_is_readable, parse_scoring_file, record_scoring_source_by_name

PGS_FTP_BASE = "https://ftp.ebi.ac.uk/pub/databases/spot/pgs"
PGS_SCORES_LIST_URL = f"{PGS_FTP_BASE}/pgs_scores_list.txt"
PGS_METADATA_BASE = f"{PGS_FTP_BASE}/metadata"

MetadataSheet = Literal[
    "scores",
    "publications",
    "efo_traits",
    "score_development_samples",
    "performance_metrics",
    "evaluation_sample_sets",
    "cohorts",
]

METADATA_FILES: dict[str, str] = {
    "scores": "pgs_all_metadata_scores.csv",
    "publications": "pgs_all_metadata_publications.csv",
    "efo_traits": "pgs_all_metadata_efo_traits.csv",
    "score_development_samples": "pgs_all_metadata_score_development_samples.csv",
    "performance_metrics": "pgs_all_metadata_performance_metrics.csv",
    "evaluation_sample_sets": "pgs_all_metadata_evaluation_sample_sets.csv",
    "cohorts": "pgs_all_metadata_cohorts.csv",
}

_FETCH_ATTEMPTS = 3


def _fetch_bytes(url: str) -> bytes:
    """The whole body of ``url``, retried when EBI refuses the connection or cuts the transfer.

    The body is complete before anything parses it. Polars reading straight from the remote file
    turns a cut transfer into a Rust ``PanicException``, a ``BaseException`` no caller's
    ``except Exception`` catches; here the last attempt's own exception is raised. A timeout is
    not retried: it already waited, and offline it would only wait again.
    """
    for attempt in range(1, _FETCH_ATTEMPTS + 1):
        try:
            with fsspec.open(url, "rb") as remote:
                return remote.read()
        except TimeoutError:
            raise
        except Exception as exc:
            log_message(
                message_type="ftp:fetch_failed", url=url, attempt=attempt, error=f"{type(exc).__name__}: {exc}"
            )
            if attempt == _FETCH_ATTEMPTS:
                raise
            time.sleep(2 ** (attempt - 1))
    raise AssertionError("unreachable")


def list_all_pgs_ids() -> list[str]:
    """Fetch the complete list of PGS IDs from the EBI FTP in a single request.

    Returns:
        List of PGS ID strings (e.g. ['PGS000001', 'PGS000002', ...])
    """
    with start_action(action_type="ftp:list_all_pgs_ids"):
        lines = _fetch_bytes(PGS_SCORES_LIST_URL).decode("utf-8").splitlines()
        return [line.strip() for line in lines if line.strip()]


def _atomic_write_parquet(df: pl.DataFrame, dest: Path) -> None:
    """Write a DataFrame to parquet atomically (temp file + rename)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".parquet.tmp", dir=dest.parent)
    try:
        os.close(fd)
        df.write_parquet(tmp)
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def metadata_sheet_is_stale(sheet: MetadataSheet, cached_path: Path) -> bool:
    """Whether EBI's copy of a metadata sheet is newer than ``cached_path``.

    Missing cache is stale. The remote ``Last-Modified`` is read with a one-byte
    range GET (EBI answers HEAD inconsistently). If the server cannot be asked,
    the cache is kept: a stale catalog is better than none.
    """
    if not cached_path.exists():
        return True
    url = f"{PGS_METADATA_BASE}/{METADATA_FILES[sheet]}"
    try:
        transport = httpx.HTTPTransport(retries=3)
        with httpx.Client(transport=transport, follow_redirects=True, timeout=30.0) as client:
            response = client.get(url, headers={"Range": "bytes=0-0"})
            response.raise_for_status()
    except httpx.HTTPError as exc:
        log_message(message_type="ftp:metadata_freshness_unknown", sheet=sheet, error=str(exc))
        return False
    last_modified = response.headers.get("last-modified")
    if not last_modified:
        return False
    remote_time = parsedate_to_datetime(last_modified).timestamp()
    return remote_time > cached_path.stat().st_mtime


def download_metadata_sheet(
    sheet: MetadataSheet,
    output_path: Path,
    overwrite: bool = False,
) -> pl.DataFrame:
    """Download one PGS Catalog metadata CSV sheet and save it as parquet.

    These pre-built CSVs cover the entire catalog in a single HTTP request,
    making this far faster than paginating the REST API.

    Args:
        sheet: Which metadata sheet to download (e.g. 'scores', 'publications')
        output_path: Destination .parquet file path
        overwrite: If True, re-download and overwrite an existing parquet

    Returns:
        The loaded DataFrame
    """
    with start_action(action_type="ftp:download_metadata_sheet", sheet=sheet):
        if output_path.exists() and not overwrite:
            return pl.read_parquet(output_path)

        filename = METADATA_FILES[sheet]
        url = f"{PGS_METADATA_BASE}/{filename}"

        # Read as text, as before: newlines inside quoted cells are normalised.
        with io.TextIOWrapper(io.BytesIO(_fetch_bytes(url)), encoding="utf-8") as f:
            df = pl.read_csv(f, infer_schema_length=10000, null_values=["", "NA", "None"])

        _atomic_write_parquet(df, output_path)
        return df


def download_all_metadata(
    output_dir: Path,
    overwrite: bool = False,
) -> dict[str, pl.DataFrame]:
    """Download all PGS Catalog metadata sheets and save each as a parquet file.

    Args:
        output_dir: Directory to write parquet files (one per sheet)
        overwrite: If True, re-download existing parquet files

    Returns:
        Dict mapping sheet name to its DataFrame
    """
    with start_action(action_type="ftp:download_all_metadata", output_dir=str(output_dir)):
        output_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, pl.DataFrame] = {}
        for sheet in METADATA_FILES:
            output_path = output_dir / f"{sheet}.parquet"
            df = download_metadata_sheet(sheet, output_path, overwrite=overwrite)  # type: ignore[arg-type]
            results[sheet] = df
        return results


def _scoring_url(pgs_id: str, genome_build: str) -> str:
    """Build the HTTPS URL for a harmonized scoring file."""
    padded = pgs_id.upper()
    return (
        f"{PGS_FTP_BASE}/scores/{padded}/ScoringFiles/Harmonized/"
        f"{padded}_hmPOS_{genome_build}.txt.gz"
    )


def stream_scoring_file(
    pgs_id: str,
    genome_build: str = "GRCh38",
) -> pl.LazyFrame:
    """Stream a harmonized PGS scoring file directly from EBI FTP via fsspec.

    Reads the gzipped TSV without saving a local copy, skipping `#` comment
    header lines. Returns a LazyFrame for memory-efficient downstream use.

    Args:
        pgs_id: PGS Catalog score ID (e.g. 'PGS000001')
        genome_build: Genome build (GRCh37 or GRCh38)

    Returns:
        LazyFrame with scoring file columns
    """
    from just_prs.scoring import SCORING_FILE_SCHEMA

    with start_action(
        action_type="ftp:stream_scoring_file",
        pgs_id=pgs_id,
        genome_build=genome_build,
    ):
        url = _scoring_url(pgs_id, genome_build)
        with gzip.open(io.BytesIO(_fetch_bytes(url)), "rt", encoding="utf-8") as gz:
            data_lines = [line for line in gz if not line.startswith("#")]

        tsv_content = "".join(data_lines)

        col_header_line = data_lines[0] if data_lines else ""
        present_cols = {c.strip() for c in col_header_line.split("\t")}
        overrides = {k: v for k, v in SCORING_FILE_SCHEMA.items() if k in present_cols}

        df = pl.read_csv(
            io.StringIO(tsv_content),
            separator="\t",
            infer_schema_length=10000,
            null_values=["", "NA", "None"],
            schema_overrides=overrides,
        )
        return df.lazy()


def download_scoring_as_parquet(
    pgs_id: str,
    output_dir: Path,
    genome_build: str = "GRCh38",
    overwrite: bool = False,
) -> Path:
    """Stream a scoring file from EBI FTP and save it as parquet.

    Adds a `pgs_id` column so multiple scores can be concatenated later.

    Args:
        pgs_id: PGS Catalog score ID
        output_dir: Directory to write the parquet file
        genome_build: Genome build (GRCh37 or GRCh38)
        overwrite: If True, overwrite an existing parquet

    Returns:
        Path to the written parquet file
    """
    with start_action(
        action_type="ftp:download_scoring_as_parquet",
        pgs_id=pgs_id,
        genome_build=genome_build,
    ):
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{pgs_id}.parquet"
        if output_path.exists() and not overwrite:
            if parquet_cache_is_readable(output_path):
                return output_path
            log_message(
                message_type="ftp:scoring_parquet_cache_corrupt",
                pgs_id=pgs_id,
                parquet_path=str(output_path),
            )
            output_path.unlink(missing_ok=True)

        lf = stream_scoring_file(pgs_id, genome_build=genome_build)
        df = lf.with_columns(pl.lit(pgs_id).alias("pgs_id")).collect()
        _atomic_write_parquet(df, output_path)
        return output_path


def bulk_download_scoring_parquets(
    output_dir: Path,
    genome_build: str = "GRCh38",
    pgs_ids: list[str] | None = None,
    overwrite: bool = False,
    progress_every: int = 100,
    progress_callback: Callable[[dict[str, int]], None] | None = None,
) -> list[Path]:
    """Download all (or a subset of) PGS scoring files as individual parquet files.

    When `pgs_ids` is None, the full list of IDs is fetched from
    `pgs_scores_list.txt` in a single request.

    Args:
        output_dir: Directory to write parquet files
        genome_build: Genome build (GRCh37 or GRCh38)
        pgs_ids: Explicit list of PGS IDs to download. If None, download all.
        overwrite: If True, overwrite existing parquet files
        progress_every: Log progress every N completed files.
        progress_callback: Optional callback for progress updates.

    Returns:
        List of paths to written (or already-existing) parquet files
    """
    with start_action(
        action_type="ftp:bulk_download_scoring_parquets",
        genome_build=genome_build,
    ):
        ids = pgs_ids if pgs_ids is not None else list_all_pgs_ids()
        written: list[Path] = []
        total = len(ids)
        
        import time
        last_log_time = time.monotonic()
        
        for i, pgs_id in enumerate(ids):
            path = download_scoring_as_parquet(
                pgs_id,
                output_dir=output_dir,
                genome_build=genome_build,
                overwrite=overwrite,
            )
            written.append(path)
            
            completed = i + 1
            current_time = time.monotonic()
            should_log = (completed % progress_every == 0) or (current_time - last_log_time > 15.0) or (completed == total)
            
            if should_log:
                last_log_time = current_time
                log_message(
                    message_type="ftp:bulk_download_parquets_progress",
                    completed=completed,
                    total=total,
                )
                if progress_callback is not None:
                    progress_callback({
                        "completed": completed,
                        "total": total,
                    })
                    
        return written


_DEFAULT_DOWNLOAD_WORKERS = 4
_DEFAULT_DOWNLOAD_PROGRESS_EVERY = 100


@dataclass
class BulkDownloadResult:
    """Summary of a bulk scoring file download."""
    total: int = 0
    downloaded: int = 0
    cached: int = 0
    parquet_cached: int = 0
    failed: int = 0
    failed_ids: list[str] = field(default_factory=list)


# Number of download attempts per scoring file (override via env). Large files
# (100+ MB) occasionally drop under concurrency; a couple of retries absorb that.
_SCORING_DOWNLOAD_ATTEMPTS = max(1, int(os.environ.get("PRS_SCORING_DOWNLOAD_ATTEMPTS", "3")))


def _convert_and_discard_gz(gz_path: Path, parquet_path: Path) -> bool:
    """Parse a freshly downloaded gz to parquet and unlink the gz.

    Converting inline keeps peak disk bounded by the files in flight.  Deferring
    it to a later pass means the whole catalog's ``.txt.gz`` accumulates first —
    124 GB for a two-build cache — before a single byte is reclaimed.

    Returns whether the parquet was produced; on failure the gz is kept so the
    caller still has the data.
    """
    try:
        parse_scoring_file(gz_path)
    except Exception as exc:
        log_message(
            message_type="ftp:scoring_parquet_convert_failed",
            gz_path=str(gz_path),
            error=f"{type(exc).__name__}: {exc}",
        )
        return False

    if not parquet_cache_is_readable(parquet_path):
        log_message(
            message_type="ftp:scoring_parquet_unreadable_after_convert",
            gz_path=str(gz_path),
            parquet_path=str(parquet_path),
        )
        return False

    record_scoring_source_by_name(gz_path, parquet_path)
    gz_path.unlink(missing_ok=True)
    return True


def _download_one_scoring_file(
    pgs_id: str,
    output_dir: Path,
    genome_build: str,
    convert: bool = True,
) -> tuple[str, str]:
    """Download a single scoring .txt.gz file via fsspec. Returns (pgs_id, status).

    Status is one of: "cached" (.txt.gz exists), "parquet_cached" (parquet
    cache exists so .txt.gz is not needed), "downloaded", or "failed".

    With ``convert`` (the default) the gz is parsed to parquet and discarded
    immediately, upholding the parquet-only invariant of the managed cache.
    """
    filename = f"{pgs_id}_hmPOS_{genome_build}.txt.gz"
    output_path = output_dir / filename
    parquet_path = output_dir / f"{pgs_id}_hmPOS_{genome_build}.parquet"

    if parquet_cache_is_readable(parquet_path):
        return pgs_id, "parquet_cached"
    parquet_path.unlink(missing_ok=True)

    if output_path.exists() and output_path.stat().st_size > 0:
        # Legacy cache: a gz survives from before the parquet-only invariant.
        if convert and _convert_and_discard_gz(output_path, parquet_path):
            return pgs_id, "parquet_cached"
        return pgs_id, "cached"

    # Remove stale 0-byte file from a previous failed download
    if output_path.exists():
        output_path.unlink()

    url = _scoring_url(pgs_id, genome_build)
    tmp_path = output_path.with_suffix(".tmp")
    # Bounded retry with capped exponential backoff: the largest harmonized files
    # (100+ MB) are the ones that drop/time out under concurrent download, and a
    # silent single-attempt failure silently shrinks the reference-allele universe
    # downstream. The actual error is logged (not swallowed) so failures are
    # diagnosable instead of a bare "failed".
    last_error = "unknown"
    for attempt in range(1, _SCORING_DOWNLOAD_ATTEMPTS + 1):
        try:
            with fsspec.open(url, "rb") as remote:
                with tmp_path.open("wb") as local:
                    while True:
                        chunk = remote.read(65536)
                        if not chunk:
                            break
                        local.write(chunk)
            if tmp_path.stat().st_size == 0:
                tmp_path.unlink()
                last_error = "empty download (0 bytes)"
            else:
                tmp_path.rename(output_path)
                if convert:
                    _convert_and_discard_gz(output_path, parquet_path)
                return pgs_id, "downloaded"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if tmp_path.exists():
                tmp_path.unlink()
        if attempt < _SCORING_DOWNLOAD_ATTEMPTS:
            time.sleep(min(2 ** (attempt - 1), 10))  # 1s, 2s, 4s, … capped at 10s

    log_message(
        message_type="ftp:scoring_download_failed",
        pgs_id=pgs_id,
        genome_build=genome_build,
        url=url,
        attempts=_SCORING_DOWNLOAD_ATTEMPTS,
        error=last_error,
    )
    return pgs_id, "failed"


def bulk_download_scoring_files(
    pgs_ids: list[str],
    output_dir: Path,
    genome_build: str = "GRCh38",
    max_workers: int | None = None,
    progress_every: int | None = None,
    progress_callback: Callable[[dict[str, int]], None] | None = None,
    convert: bool = True,
) -> BulkDownloadResult:
    """Bulk-download harmonized PGS scoring files via fsspec.

    Uses direct HTTPS URLs to the EBI FTP server (no REST API calls).
    Downloads concurrently with a configurable number of workers and
    skips scores whose parquet cache is already present and readable.

    Concurrency and progress frequency can be set via env vars
    ``PRS_DOWNLOAD_WORKERS`` and ``PRS_DOWNLOAD_PROGRESS_EVERY``.

    Args:
        pgs_ids: List of PGS IDs to download.
        output_dir: Managed scores cache directory.
        genome_build: Genome build (GRCh37 or GRCh38).
        max_workers: Number of concurrent download threads.
            Defaults to ``PRS_DOWNLOAD_WORKERS`` env var or 4.
        progress_every: Log progress every N completed files.
            Defaults to ``PRS_DOWNLOAD_PROGRESS_EVERY`` env var or 100.
        convert: Convert each download to parquet and discard the ``.txt.gz``
            immediately, keeping peak disk bounded by the files in flight.

    Returns:
        BulkDownloadResult with counts of downloaded, cached, and failed files.
    """
    if max_workers is None:
        env_val = os.environ.get("PRS_DOWNLOAD_WORKERS", "").strip()
        max_workers = int(env_val) if env_val else _DEFAULT_DOWNLOAD_WORKERS
    if progress_every is None:
        env_val = os.environ.get("PRS_DOWNLOAD_PROGRESS_EVERY", "").strip()
        progress_every = int(env_val) if env_val else _DEFAULT_DOWNLOAD_PROGRESS_EVERY

    output_dir.mkdir(parents=True, exist_ok=True)
    result = BulkDownloadResult(total=len(pgs_ids))

    with start_action(
        action_type="ftp:bulk_download_scoring_files",
        genome_build=genome_build,
        n_ids=len(pgs_ids),
        max_workers=max_workers,
    ):
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    _download_one_scoring_file, pgs_id, output_dir, genome_build, convert
                ): pgs_id
                for pgs_id in pgs_ids
            }
            import time
            last_log_time = time.monotonic()
            
            for future in as_completed(futures):
                pgs_id = futures[future]
                try:
                    _, status = future.result()
                except Exception:
                    status = "failed"
                if status == "cached":
                    result.cached += 1
                elif status == "parquet_cached":
                    result.parquet_cached += 1
                elif status == "downloaded":
                    result.downloaded += 1
                else:
                    result.failed += 1
                    result.failed_ids.append(pgs_id)

                completed += 1
                current_time = time.monotonic()
                time_elapsed = current_time - last_log_time
                
                # Log if we hit the file count threshold OR 15 seconds have passed
                should_log = (completed % progress_every == 0) or (time_elapsed > 15.0) or (completed == len(pgs_ids))
                
                if should_log:
                    last_log_time = current_time
                    log_message(
                        message_type="ftp:bulk_download_progress",
                        completed=completed,
                        total=len(pgs_ids),
                        downloaded=result.downloaded,
                        cached=result.cached,
                        parquet_cached=result.parquet_cached,
                        failed=result.failed,
                    )
                    if progress_callback is not None:
                        progress_callback({
                            "completed": completed,
                            "total": len(pgs_ids),
                            "downloaded": result.downloaded,
                            "cached": result.cached,
                            "parquet_cached": result.parquet_cached,
                            "failed": result.failed,
                        })

    return result
