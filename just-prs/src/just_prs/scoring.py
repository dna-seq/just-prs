"""Download and parse PGS Catalog scoring files into Polars DataFrames.

Includes a transparent parquet cache: on first parse of a ``.txt.gz`` file,
a ``.parquet`` sibling is written with zstd-9 compression and the PGS Catalog
header metadata embedded as file-level metadata.  Subsequent reads hit the
parquet cache (5-60x faster, no gzip decompression).

Column types are enforced via ``SCORING_FILE_SCHEMA`` — a comprehensive type
map derived from the `PGS Catalog scoring file specification
<https://www.pgscatalog.org/downloads/#dl_ftp_scoring>`_.
"""

import gzip
import io
import json
import os
import tempfile
from pathlib import Path

import httpx
import polars as pl
from eliot import log_message, start_action
from filelock import FileLock
from platformdirs import user_cache_dir
from pydantic import BaseModel

from just_prs.catalog import PGSCatalogClient

_APP_CACHE_DIR = Path(user_cache_dir("just-prs", appauthor=False))


def resolve_cache_dir() -> Path:
    """Return the root cache directory, respecting PRS_CACHE_DIR env var.

    Resolution order: PRS_CACHE_DIR env var > platformdirs user cache dir.
    On Linux: ``~/.cache/just-prs``, macOS: ``~/Library/Caches/just-prs``,
    Windows: ``%LOCALAPPDATA%/just-prs/Cache``.
    """
    raw = os.environ.get("PRS_CACHE_DIR", "")
    if raw:
        return Path(raw)
    return _APP_CACHE_DIR


DEFAULT_CACHE_DIR = resolve_cache_dir() / "scores"

# ---------------------------------------------------------------------------
# PGS Catalog scoring file specification — canonical column type map
# https://www.pgscatalog.org/downloads/#dl_ftp_scoring
# ---------------------------------------------------------------------------

SCORING_FILE_SCHEMA: dict[str, pl.DataType] = {
    # -- Variant description (required + optional) --
    "rsID": pl.Utf8,
    "chr_name": pl.Utf8,
    "chr_position": pl.Int64,
    "effect_allele": pl.Utf8,
    "other_allele": pl.Utf8,
    "reference_allele": pl.Utf8,  # v1.0 legacy name for other_allele
    "locus_name": pl.Utf8,
    "is_haplotype": pl.Utf8,
    "is_diplotype": pl.Utf8,
    "imputation_method": pl.Utf8,
    "variant_description": pl.Utf8,
    "inclusion_criteria": pl.Utf8,
    # -- Weight information --
    "effect_weight": pl.Float64,
    "is_interaction": pl.Utf8,
    "is_dominant": pl.Utf8,
    "is_recessive": pl.Utf8,
    "dosage_0_weight": pl.Float64,
    "dosage_1_weight": pl.Float64,
    "dosage_2_weight": pl.Float64,
    # -- Other information --
    "OR": pl.Float64,
    "HR": pl.Float64,
    "allelefrequency_effect": pl.Float64,
    # -- Harmonized columns --
    "hm_source": pl.Utf8,
    "hm_rsID": pl.Utf8,
    "hm_chr": pl.Utf8,
    "hm_pos": pl.Int64,
    "hm_inferOtherAllele": pl.Utf8,
    "hm_match_chr": pl.Utf8,
    "hm_match_pos": pl.Utf8,
}

_PARQUET_COMPRESSION = "zstd"
_PARQUET_COMPRESSION_LEVEL = 9
_PGS_HEADER_METADATA_KEY = "pgs_catalog_header"


# ---------------------------------------------------------------------------
# Header metadata parsing
# ---------------------------------------------------------------------------

def _parse_scoring_header(header_lines: list[str]) -> dict[str, str]:
    """Parse ``#key=value`` lines from a PGS Catalog scoring file header.

    Skips section separators (lines starting with ``##`` or ``###``) that
    do not contain ``=``.

    Returns:
        Dict mapping lowercase keys (without ``#`` prefix) to their values,
        e.g. ``{"pgs_id": "PGS000001", "genome_build": "GRCh38", ...}``.
    """
    metadata: dict[str, str] = {}
    for line in header_lines:
        stripped = line.strip().lstrip("#")
        if "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        value = value.strip()
        if key and value:
            metadata[key] = value
    return metadata


def read_scoring_header(path: Path) -> dict[str, str]:
    """Read PGS Catalog header metadata from a scoring file or its parquet cache.

    When *path* points to a ``.parquet`` file, reads the embedded
    ``pgs_catalog_header`` file-level metadata (instant, no data scan).
    Otherwise falls back to gzip-decompressing the ``.txt.gz`` and parsing
    the ``#`` header lines.

    Args:
        path: Path to a ``.txt.gz`` scoring file or its ``.parquet`` cache.

    Returns:
        Dict of header key-value pairs (e.g. ``pgs_id``, ``genome_build``);
        empty for a parquet that embeds no header (one not written by
        ``parse_scoring_file``), which is never read as gzip.
    """
    if str(path).endswith(".parquet") and path.exists():
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        raw = pf.schema_arrow.metadata or {}
        json_bytes = raw.get(_PGS_HEADER_METADATA_KEY.encode("utf-8"), b"")
        return json.loads(json_bytes) if json_bytes else {}

    parquet_sibling = _scoring_parquet_cache_path(path)
    if parquet_sibling.exists() and not str(path).endswith(".parquet"):
        return read_scoring_header(parquet_sibling)

    with gzip.open(path, "rt") as f:
        header_lines = [line for line in f if line.startswith("#")]
    return _parse_scoring_header(header_lines)


# ---------------------------------------------------------------------------
# Parquet cache path helpers
# ---------------------------------------------------------------------------

def _scoring_parquet_cache_path(gz_path: Path) -> Path:
    """Return the ``.parquet`` sibling path for a given ``.txt.gz`` scoring file."""
    name = gz_path.name
    if name.endswith(".txt.gz"):
        return gz_path.parent / (name[: -len(".txt.gz")] + ".parquet")
    return gz_path.with_suffix(".parquet")


def scoring_parquet_path(
    pgs_id: str,
    cache_dir: Path,
    genome_build: str = "GRCh38",
) -> Path:
    """Compute the expected parquet cache path for a PGS ID.

    This does NOT check whether the file exists — it merely computes the path.

    Args:
        pgs_id: PGS Catalog score ID (e.g. ``"PGS000001"``).
        cache_dir: Scores cache directory (e.g. ``resolve_cache_dir() / "scores"``).
        genome_build: Genome build (``GRCh37`` or ``GRCh38``).

    Returns:
        Expected parquet path, e.g. ``cache_dir / "PGS000001_hmPOS_GRCh38.parquet"``.
    """
    return cache_dir / f"{pgs_id}_hmPOS_{genome_build}.parquet"


def parquet_cache_is_readable(path: Path) -> bool:
    """Return whether an existing parquet cache can be scanned by Polars.

    A file that exists but cannot be parsed (truncated write, OOM-killed flush,
    disk-full during a copy) is worse than a missing file: existence checks pass
    and recomputation is skipped, but every later read raises.  Callers guarding
    a cache with ``skip_existing`` semantics must use this instead of
    ``Path.exists()``.
    """
    try:
        if path.stat().st_size == 0:
            return False
        pl.scan_parquet(path).collect_schema()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Source records: what each cached parquet was parsed from (#17)
# ---------------------------------------------------------------------------

#: Version of the source-record JSON layout.
SCORING_SOURCE_RECORD_VERSION = 1


class ScoringSourceRecord(BaseModel):
    """What a cached scoring parquet was parsed from: the ``.txt.gz`` as downloaded.

    The gz is discarded once its parquet reads back (the parquet-only invariant), so
    its checksum is taken just before and kept here, beside the scores directory
    rather than in it. ``parquet_sha256`` ties the record to the parquet it was
    written for: a parquet replaced later (an HF mirror pull, a re-parse) no longer
    matches, and its source is then unknown rather than guessed.
    """

    record_version: int = SCORING_SOURCE_RECORD_VERSION
    pgs_id: str
    genome_build: str
    source_url: str | None = None
    source_sha256: str
    source_bytes: int
    parquet_sha256: str
    recorded_at: str


def scoring_sources_dir(scores_dir: Path) -> Path:
    """Directory of source records for a scores directory: ``<scores>.sources`` beside it.

    Kept out of ``scores/`` itself, which holds parquet only (``prs cache report``).
    """
    return scores_dir.parent / f"{scores_dir.name}.sources"


def _source_record_path(parquet_path: Path) -> Path:
    return scoring_sources_dir(parquet_path.parent) / f"{parquet_path.stem}.json"


def harmonized_scoring_url(pgs_id: str, genome_build: str) -> str:
    """The EBI address of a harmonized scoring file, as the bulk downloader builds it."""
    from just_prs.ftp import _scoring_url

    return _scoring_url(pgs_id, genome_build)


def record_scoring_source(
    gz_path: Path,
    parquet_path: Path,
    pgs_id: str,
    genome_build: str,
    source_url: str | None = None,
) -> ScoringSourceRecord:
    """Write the source record of ``parquet_path``, parsed from ``gz_path``.

    Call it after the parquet reads back and before the gz is unlinked. The write is
    atomic, so a reader never sees half a record.
    """
    from datetime import datetime, timezone

    from just_prs.io_utils import sha256_file

    record = ScoringSourceRecord(
        pgs_id=pgs_id,
        genome_build=genome_build,
        source_url=source_url,
        source_sha256=sha256_file(gz_path),
        source_bytes=gz_path.stat().st_size,
        parquet_sha256=sha256_file(parquet_path),
        recorded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    path = _source_record_path(parquet_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".json.tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(record.model_dump_json(indent=1))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return record


def record_scoring_source_by_name(gz_path: Path, parquet_path: Path) -> ScoringSourceRecord | None:
    """``record_scoring_source`` for a managed-cache gz named ``<PGS>_hmPOS_<build>.txt.gz``.

    The bulk downloader and the pipeline's legacy drain know only the paths. A file
    named otherwise gets no record (None): its source is then unknown, never guessed.
    """
    name = gz_path.name
    if not name.endswith(".txt.gz") or "_hmPOS_" not in name:
        return None
    pgs_id, genome_build = name[: -len(".txt.gz")].split("_hmPOS_", 1)
    return record_scoring_source(
        gz_path, parquet_path, pgs_id, genome_build,
        source_url=harmonized_scoring_url(pgs_id, genome_build),
    )


def scoring_source_record(
    parquet_path: Path,
    parquet_sha256: str | None = None,
) -> ScoringSourceRecord | None:
    """The source record of a cached parquet, or None when unknown.

    None when no record was written (a parquet pulled from the HF mirror, or parsed
    before #17), when the record cannot be read, or when it was written for other
    bytes than the parquet now holds. Pass ``parquet_sha256`` when already computed.
    """
    from just_prs.io_utils import sha256_file

    path = _source_record_path(parquet_path)
    try:
        record = ScoringSourceRecord.model_validate_json(path.read_text())
    except (OSError, ValueError):
        return None
    current = parquet_sha256 or sha256_file(parquet_path)
    if record.parquet_sha256 != current:
        log_message(
            message_type="scoring:source_record_stale",
            parquet_path=str(parquet_path),
            reason="parquet bytes differ from the recorded parse",
        )
        return None
    return record


# ---------------------------------------------------------------------------
# Core parsing + caching
# ---------------------------------------------------------------------------

def _parse_gz_scoring_file(path: Path) -> tuple[pl.DataFrame, dict[str, str]]:
    """Parse a gzipped PGS Catalog scoring file into a DataFrame + header dict.

    Applies ``SCORING_FILE_SCHEMA`` overrides for all columns present in the
    file, ensuring correct types regardless of polars auto-inference.

    Returns:
        Tuple of (DataFrame, header_metadata_dict).
    """
    with gzip.open(path, "rt") as f:
        header_lines: list[str] = []
        data_lines: list[str] = []
        for line in f:
            if line.startswith("#"):
                header_lines.append(line)
            else:
                data_lines.append(line)

    header_metadata = _parse_scoring_header(header_lines)

    if not data_lines:
        raise ValueError(f"Scoring file {path} contains no data lines")

    tsv_content = "".join(data_lines)

    col_header_line = data_lines[0]
    present_cols = {c.strip() for c in col_header_line.split("\t")}
    overrides = {k: v for k, v in SCORING_FILE_SCHEMA.items() if k in present_cols}

    # Position columns are declared Int64, but some harmonized files serialize them
    # in scientific notation (e.g. "7.2e+07"), which a hard i64 parse rejects
    # mid-file. Read Int64 columns as Float64 (which parses scientific notation)
    # and cast back to Int64 afterwards — genomic positions are < 2^53 so the
    # round-trip is exact. Without this, such files fail to convert and their score
    # is silently dropped from the reference-allele universe.
    int_cols = [k for k, v in overrides.items() if v == pl.Int64]
    read_overrides = {
        k: (pl.Float64 if v == pl.Int64 else v) for k, v in overrides.items()
    }

    df = pl.read_csv(
        io.StringIO(tsv_content),
        separator="\t",
        infer_schema_length=10000,
        null_values=["", "NA", "None"],
        schema_overrides=read_overrides,
    )

    if int_cols:
        df = df.with_columns(
            [pl.col(c).cast(pl.Int64, strict=False) for c in int_cols]
        )

    if "rsID" not in df.columns and "id" in df.columns:
        df = df.rename({"id": "rsID"})

    return df, header_metadata


def _write_scoring_parquet(
    df: pl.DataFrame,
    header_metadata: dict[str, str],
    parquet_path: Path,
) -> None:
    """Write a scoring DataFrame as parquet with PGS header metadata embedded.

    Uses atomic write (temp file + rename) so concurrent readers never see
    a half-written file.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = df.to_arrow()

    existing_meta = table.schema.metadata or {}
    existing_meta[_PGS_HEADER_METADATA_KEY.encode("utf-8")] = json.dumps(
        header_metadata
    ).encode("utf-8")
    table = table.replace_schema_metadata(existing_meta)

    fd, tmp = tempfile.mkstemp(
        suffix=".parquet.tmp", dir=parquet_path.parent,
    )
    try:
        os.close(fd)
        pq.write_table(
            table,
            tmp,
            compression=_PARQUET_COMPRESSION,
            compression_level=_PARQUET_COMPRESSION_LEVEL,
        )
        os.replace(tmp, parquet_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def parse_scoring_file(path: Path) -> pl.LazyFrame:
    """Parse a PGS Catalog scoring file into a LazyFrame, with transparent parquet caching.

    Accepts either a ``.txt.gz`` or ``.parquet`` path.  When given a ``.txt.gz``:

    1. If a ``.parquet`` sibling already exists, returns ``pl.scan_parquet()``
       (fast path, ~90ms even for 10M-variant files).
    2. Otherwise parses the gzipped TSV with spec-driven schema overrides,
       writes a zstd-9 parquet cache with PGS header metadata embedded, and
       returns ``pl.scan_parquet()`` on the new cache.

    When given a ``.parquet`` path directly, returns ``pl.scan_parquet()``.

    Thread/process safe: parquet cache writes use atomic rename, and corrupt
    cache reads (e.g. from a partially-written file) fall back to re-parsing
    the source gz.

    Args:
        path: Path to a ``.txt.gz`` scoring file or a ``.parquet`` cache.

    Returns:
        LazyFrame with columns from the scoring file, including at minimum:
        effect_allele (str), effect_weight (float), and positional columns.
    """
    if str(path).endswith(".parquet"):
        if not Path(path).exists():
            raise FileNotFoundError(f"Scoring file not found: {path}")
        try:
            lf = pl.scan_parquet(path)
            lf.collect_schema()
        except Exception as exc:
            log_message(
                message_type="scoring:parse_parquet_corrupt",
                path=str(path),
                error=str(exc),
            )
            try:
                path.unlink()
            except OSError:
                pass
            raise ValueError(
                f"Corrupt parquet cache deleted: {path}. "
                "Re-run to trigger re-download from source."
            ) from exc
        log_message(
            message_type="scoring:parse_from_parquet",
            path=str(path),
        )
        return lf

    parquet_cache = _scoring_parquet_cache_path(path)
    if parquet_cache.exists():
        try:
            lf = pl.scan_parquet(parquet_cache)
            lf.collect_schema()
            log_message(
                message_type="scoring:parse_cache_hit",
                gz_path=str(path),
                parquet_path=str(parquet_cache),
            )
            return lf
        except Exception as exc:
            log_message(
                message_type="scoring:parse_cache_corrupt",
                gz_path=str(path),
                parquet_path=str(parquet_cache),
                error=str(exc),
            )
            try:
                parquet_cache.unlink()
            except OSError:
                pass

    with start_action(action_type="scoring:parse_and_cache", path=str(path)):
        df, header_metadata = _parse_gz_scoring_file(path)

        try:
            _write_scoring_parquet(df, header_metadata, parquet_cache)
            log_message(
                message_type="scoring:parquet_cache_written",
                gz_path=str(path),
                parquet_path=str(parquet_cache),
                rows=df.height,
                gz_bytes=path.stat().st_size,
                parquet_bytes=parquet_cache.stat().st_size,
            )
            return pl.scan_parquet(parquet_cache)
        except Exception as exc:
            log_message(
                message_type="scoring:parquet_cache_write_failed",
                gz_path=str(path),
                parquet_path=str(parquet_cache),
                error=str(exc),
            )
            try:
                if parquet_cache.exists():
                    parquet_cache.unlink()
            except OSError:
                pass
            return df.lazy()


_DOWNLOAD_RETRY_STATUSES = {429, 500, 502, 503, 504}
_DOWNLOAD_MAX_RETRIES = 4
_DOWNLOAD_BACKOFF_BASE = 2.0
_DOWNLOAD_TIMEOUT = 120.0

#: How long a mirror copy is used before EBI is asked again.
MIRROR_COPY_MAX_AGE_SECONDS = 3600


class ScoringFileUnreachable(RuntimeError):
    """EBI did not hand over a scoring file: refused, cut, timed out or a 429 / 5xx, every try."""


def _ebi_unreachable(exc: BaseException) -> bool:
    """Whether a failed download says nothing about the file itself, as a 404 does."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _DOWNLOAD_RETRY_STATUSES
    return isinstance(exc, (httpx.TransportError, ScoringFileUnreachable))


def scoring_mirror_dir(scores_dir: Path) -> Path:
    """Where copies from the Hugging Face mirror go: ``<scores>.mirror`` beside the scores directory.

    Never ``scores/`` itself, whose files all came from EBI: the mirror can be older.
    """
    return scores_dir.parent / f"{scores_dir.name}.mirror"


def mirror_scoring_file(pgs_id: str, cache_dir: Path, genome_build: str = "GRCh38") -> Path | None:
    """The mirror's copy of a scoring file, pulled when not already here; None when it cannot be had.

    ``cache_dir`` is the scores directory; the copy lands in :func:`scoring_mirror_dir`. The
    mirror holds GRCh38 files only.
    """
    from just_prs.hf import pull_scoring_parquet

    mirror_dir = scoring_mirror_dir(cache_dir)
    copy = scoring_parquet_path(pgs_id, mirror_dir, genome_build)
    if not parquet_cache_is_readable(copy):
        copy.unlink(missing_ok=True)
        try:
            pulled = pull_scoring_parquet(pgs_id, mirror_dir, genome_build)
        except Exception as exc:  # Hugging Face is out of reach too: the caller reports EBI's failure.
            log_message(message_type="scoring:mirror_unavailable", pgs_id=pgs_id, error=str(exc))
            return None
        if pulled is None:
            return None
    os.utime(copy)
    return copy


def _mirror_copy_is_recent(copy: Path) -> bool:
    import time

    try:
        age = time.time() - copy.stat().st_mtime
    except OSError:
        return False
    return age < MIRROR_COPY_MAX_AGE_SECONDS and parquet_cache_is_readable(copy)


def download_scoring_file(
    pgs_id: str,
    output_dir: Path,
    genome_build: str = "GRCh38",
) -> Path:
    """Download a harmonized PGS scoring file from the EBI FTP server.

    Uses a unique temp file per caller so parallel downloads of the same
    score don't corrupt each other.  The final rename is atomic.
    Retries with exponential backoff on 429 / 5xx, a refused connection, a timeout and a
    transfer cut before its end.

    Args:
        pgs_id: PGS Catalog score ID (e.g. "PGS000001")
        output_dir: Directory to save the downloaded file
        genome_build: Genome build (GRCh37 or GRCh38)

    Returns:
        Path to the downloaded gzipped scoring file
    """
    import time

    with start_action(
        action_type="scoring:download",
        pgs_id=pgs_id,
        genome_build=genome_build,
        output_dir=str(output_dir),
    ):
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{pgs_id}_hmPOS_{genome_build}.txt.gz"
        output_path = output_dir / filename

        if output_path.exists() and output_path.stat().st_size > 0:
            return output_path

        with PGSCatalogClient() as client:
            url = client.get_score_download_url(pgs_id, genome_build)

        last_exc: Exception | None = None
        for attempt in range(_DOWNLOAD_MAX_RETRIES):
            fd, tmp = tempfile.mkstemp(suffix=".txt.gz.tmp", dir=output_dir)
            try:
                os.close(fd)
                with httpx.Client(timeout=_DOWNLOAD_TIMEOUT, follow_redirects=True) as http:
                    with http.stream("GET", url) as response:
                        if response.status_code in _DOWNLOAD_RETRY_STATUSES:
                            raise httpx.HTTPStatusError(
                                f"{response.status_code} for {url}",
                                request=response.request,
                                response=response,
                            )
                        response.raise_for_status()
                        with open(tmp, "wb") as f:
                            for chunk in response.iter_bytes(chunk_size=65536):
                                f.write(chunk)

                if os.path.getsize(tmp) == 0:
                    raise RuntimeError(f"Downloaded scoring file for {pgs_id} is empty (0 bytes)")
                os.replace(tmp, output_path)
                return output_path
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                last_exc = exc
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                if attempt < _DOWNLOAD_MAX_RETRIES - 1:
                    delay = _DOWNLOAD_BACKOFF_BASE ** attempt
                    log_message(
                        message_type="scoring:download_retry",
                        pgs_id=pgs_id,
                        attempt=attempt + 1,
                        error=str(exc),
                        retry_in_seconds=delay,
                    )
                    time.sleep(delay)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise

        failure = ScoringFileUnreachable if last_exc is not None and _ebi_unreachable(last_exc) else RuntimeError
        raise failure(
            f"Failed to download {pgs_id} after {_DOWNLOAD_MAX_RETRIES} attempts: {last_exc}"
        ) from last_exc


def ensure_scoring_file(
    pgs_id: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    genome_build: str = "GRCh38",
    force: bool = False,
    mirror: bool = False,
) -> Path:
    """Resolve a PGS ID to a readable parquet in the managed cache.

    **Managed-cache invariant: the scores cache holds parquet only.**  A
    ``.txt.gz`` is a transient download artifact, unlinked as soon as the
    parquet is verified readable.  Keeping both formats doubles the catalog on
    disk for roughly 7% of compression gain — measured at 124 GB of redundant
    ``.txt.gz`` across a two-build cache.

    This is the single entry point for resolving a PGS ID against the managed
    cache, and deliberately the only place that owns the gz lifecycle:
    :func:`parse_scoring_file` never deletes its input, so a user-supplied
    scoring file handed to it directly is never touched.

    Args:
        pgs_id: PGS Catalog score ID.
        cache_dir: Managed scores cache directory.
        genome_build: Genome build (``GRCh37`` or ``GRCh38``).
        force: Discard any cached copy and re-download.
        mirror: When EBI cannot be reached, return the Hugging Face mirror's copy, kept in
            :func:`scoring_mirror_dir`. It is used for ``MIRROR_COPY_MAX_AGE_SECONDS``, then EBI is
            asked again, and it goes once EBI's file is here. Off by default: what is published
            (reference curves, public genomes' scores) is computed from EBI's file only.

    Returns:
        Path to the parquet cache.  Falls back to the ``.txt.gz`` path only if
        the parquet could not be written, so the data is never lost.
    """
    parquet = scoring_parquet_path(pgs_id, cache_dir, genome_build)
    if not force and parquet_cache_is_readable(parquet):
        return parquet

    # Keep locks outside the parquet-only scores directory. A waiter must
    # recheck the parquet: its predecessor may already have discarded the gzip.
    lock_dir = cache_dir.parent / f".{cache_dir.name}.locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_dir / f"{parquet.name}.lock"), start_action(
        action_type="scoring:ensure",
        pgs_id=pgs_id,
        genome_build=genome_build,
    ):
        gz_path = cache_dir / f"{pgs_id}_hmPOS_{genome_build}.txt.gz"
        if force:
            parquet.unlink(missing_ok=True)
            gz_path.unlink(missing_ok=True)
            _source_record_path(parquet).unlink(missing_ok=True)
        elif parquet_cache_is_readable(parquet):
            log_message(
                message_type="scoring:parquet_cache_hit",
                pgs_id=pgs_id,
                parquet_path=str(parquet),
            )
            return parquet
        elif parquet.exists():
            log_message(
                message_type="scoring:parquet_cache_corrupt",
                pgs_id=pgs_id,
                parquet_path=str(parquet),
            )
            parquet.unlink(missing_ok=True)

        mirror_copy = scoring_parquet_path(pgs_id, scoring_mirror_dir(cache_dir), genome_build)
        if mirror and not force and _mirror_copy_is_recent(mirror_copy):
            return mirror_copy
        try:
            downloaded = download_scoring_file(pgs_id, cache_dir, genome_build)
        except (httpx.HTTPError, ScoringFileUnreachable) as exc:
            if not mirror or not _ebi_unreachable(exc):
                raise
            copy = mirror_scoring_file(pgs_id, cache_dir, genome_build)
            if copy is None:
                raise
            log_message(
                message_type="scoring:mirror_copy_used",
                pgs_id=pgs_id,
                parquet_path=str(copy),
                error=str(exc),
            )
            return copy
        parse_scoring_file(downloaded)

        if parquet_cache_is_readable(parquet):
            record_scoring_source(
                downloaded, parquet, pgs_id, genome_build,
                source_url=harmonized_scoring_url(pgs_id, genome_build),
            )
            downloaded.unlink(missing_ok=True)
            mirror_copy.unlink(missing_ok=True)
            log_message(
                message_type="scoring:gz_discarded",
                pgs_id=pgs_id,
                parquet_path=str(parquet),
            )
            return parquet

        log_message(
            message_type="scoring:parquet_cache_unavailable",
            pgs_id=pgs_id,
            gz_path=str(downloaded),
        )
        return downloaded


def load_scoring(
    pgs_id: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    genome_build: str = "GRCh38",
) -> pl.LazyFrame:
    """Download (if needed) and parse a PGS scoring file, with local caching.

    Thin wrapper over :func:`ensure_scoring_file` — see there for the
    parquet-only cache invariant. When EBI cannot be reached it reads the Hugging Face
    mirror's copy (``mirror=True``).

    Args:
        pgs_id: PGS Catalog score ID
        cache_dir: Directory for caching downloaded files
        genome_build: Genome build (GRCh37 or GRCh38)

    Returns:
        LazyFrame with scoring file data
    """
    return parse_scoring_file(ensure_scoring_file(pgs_id, cache_dir, genome_build, mirror=True))
