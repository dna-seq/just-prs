"""The logical digest of a scoring file, published beside the file fingerprint (B3).

``runtime_results.parquet`` keys each row by ``scoring_fingerprint``, which holds
``scoring_file_fingerprint``: the parquet's bytes plus the score's strand-flip rows.
That key is right for planning and caching but says nothing a module consumer can
compare against. just-dna-format pins a score by its own logical digest,
``jdf1:<hex>`` over six canonical columns (``pgs.scoring_digest_columns``, format 0.15),
which is what a bound model's ``scoring_digest`` holds.

The digest depends only on the score's file, so it is computed once per file and
cached, never per checkpoint part: the format canonicalises every cell, about
7,000 terms a second on this host (PGS000018, 1,745,179 terms: 234 s, 1.2 GB), so the
catalog's ~4.5 billion terms take days of one core. ``fill_scoring_digests`` fills
the cache under a time budget and resumes where it stopped; compaction only joins
it, so a score not yet digested publishes a null digest, never a partial one.

A digest is withheld (null, with ``digest_status`` saying why) for a score whose sum
is not the plain additive one the pin describes: per-dosage weights, any model flag
(dominant and recessive included, even though #23 computes them), a ratio weight
type, a repeated term, a term with neither position nor rsID, or a cell the format
refuses. It is computed only from the local parquet whose file fingerprint is the one
the runtime row was scored with, so a digest always describes the file that was scored.

Column mapping (confirmed against the vendored PGS002262 pin, ``jdf1:97faf936…``):
rsid ``hm_rsID`` else ``rsID``; chrom ``hm_chr`` and start ``hm_pos`` (both empty when
``hm_pos`` is); effect and other allele as the file gives them, unflipped;
coefficient ``effect_weight``.
"""

from __future__ import annotations

import enum
import time
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
from eliot import start_action
from pydantic import BaseModel

from just_prs.sample_scores.checkpoints import write_parquet_atomic
from just_prs.sample_scores.store import sample_scores_dir

SCORING_DIGESTS_FILENAME = "scoring_digests.parquet"
DIGEST_ALGORITHM = "jdf1"
DEFAULT_DIGEST_BUDGET_MINUTES = 60.0
# Measured on PGS000018 (1,745,179 terms): 1.2 GB peak, so about 700 bytes a term.
DIGEST_BYTES_PER_TERM = 800

DIGEST_KEY = ("pgs_id", "scoring_build", "scoring_file_fingerprint")
DIGEST_SCHEMA: dict[str, pl.DataType] = {
    "pgs_id": pl.Utf8(),
    "scoring_build": pl.Utf8(),
    "scoring_file_fingerprint": pl.Utf8(),
    "scoring_digest": pl.Utf8(),
    "digest_status": pl.Utf8(),
    "n_terms": pl.Int64(),
    "digest_format_version": pl.Utf8(),
    "computed_at": pl.Utf8(),
}


class DigestStatus(enum.StrEnum):
    """Why a score has, or has no, logical digest."""

    COMPUTED = "computed"
    DOSAGE_WEIGHTS = "dosage_weights"
    MODEL_FLAGGED = "model_flagged"
    REPEATED_TERM = "repeated_term"
    INVALID_TERM = "invalid_term"
    EMPTY = "empty"


class ScoringDigest(BaseModel):
    """One score's logical digest, or the reason it has none."""

    scoring_digest: str | None
    digest_status: DigestStatus
    n_terms: int


def scoring_digests_path(cache_dir: Path) -> Path:
    return sample_scores_dir(cache_dir) / SCORING_DIGESTS_FILENAME


def digest_function() -> Callable[..., str] | None:
    """just-dna-format's table-level digest, or None when the installed format predates it (0.15).

    The core dependency floor stays below 0.15 (just-dna-lite locks format 0.14), so a
    host with an older format publishes no digest rather than failing.
    """
    try:
        from just_dna_format import pgs
    except ImportError:
        return None
    return getattr(pgs, "scoring_digest_columns", None)


def _format_version() -> str:
    from importlib.metadata import version

    return version("just-dna-format")


def logical_scoring_digest(
    path: Path,
    pgs_id: str,
    genome_build: str,
    digest_columns: Callable[..., str],
) -> ScoringDigest:
    """The jdf1 digest of one scoring parquet, or the reason it is withheld."""
    from just_prs.prs import is_dosage_weight_format, scoring_formula
    from just_prs.scoring import read_scoring_header

    names = pl.read_parquet_schema(path)
    lf = pl.scan_parquet(path)
    n_terms = int(lf.select(pl.len()).collect().item())
    if n_terms == 0:
        return ScoringDigest(scoring_digest=None, digest_status=DigestStatus.EMPTY, n_terms=0)
    if is_dosage_weight_format(list(names)):
        return ScoringDigest(scoring_digest=None, digest_status=DigestStatus.DOSAGE_WEIGHTS, n_terms=n_terms)
    if scoring_formula(lf, read_scoring_header(path)).flags:
        return ScoringDigest(scoring_digest=None, digest_status=DigestStatus.MODEL_FLAGGED, n_terms=n_terms)

    def _text(column: str) -> pl.Expr:
        if column not in names:
            return pl.lit(None, pl.Utf8)
        text = pl.col(column).cast(pl.Utf8)
        # An empty cell is a missing one: an empty hm_rsID must not hide the author's rsID.
        return pl.when(text.str.strip_chars() == "").then(None).otherwise(text)

    rsid = pl.coalesce(_text("hm_rsID"), _text("rsID"))
    placed = pl.col("hm_pos").is_not_null() if "hm_pos" in names else pl.lit(False)
    terms = lf.select(
        rsid.alias("rsid"),
        pl.when(placed).then(_text("hm_chr")).otherwise(None).alias("chrom"),
        (pl.col("hm_pos") if "hm_pos" in names else pl.lit(None, pl.Int64)).alias("start"),
        _text("effect_allele").alias("effect_allele"),
        _text("other_allele").alias("other_allele"),
        pl.col("effect_weight").alias("coefficient"),
    ).collect()
    # A term is its locus (position, else rsID) and the allele it counts: twice is no single sum.
    locus = pl.when(pl.col("start").is_not_null()).then(
        pl.concat_str([pl.col("chrom"), pl.col("start").cast(pl.Utf8)], separator=":")
    ).otherwise(pl.col("rsid"))
    if terms.select(locus.is_null().any()).item():
        return ScoringDigest(scoring_digest=None, digest_status=DigestStatus.INVALID_TERM, n_terms=n_terms)
    if terms.select(pl.struct(locus, pl.col("effect_allele")).is_duplicated().any()).item():
        return ScoringDigest(scoring_digest=None, digest_status=DigestStatus.REPEATED_TERM, n_terms=n_terms)
    try:
        digest = digest_columns(
            pgs_id=[pgs_id] * n_terms,
            source_build=[genome_build] * n_terms,
            **{column: terms[column].to_list() for column in terms.columns},
        )
    except ValueError:
        # pydantic's ValidationError is a ValueError: a cell the format refuses.
        return ScoringDigest(scoring_digest=None, digest_status=DigestStatus.INVALID_TERM, n_terms=n_terms)
    return ScoringDigest(scoring_digest=digest, digest_status=DigestStatus.COMPUTED, n_terms=n_terms)


def _fits_in_memory(n_terms: int) -> bool:
    """Whether the format's in-memory canonicalisation of ``n_terms`` leaves the safety floor free."""
    import psutil

    from just_prs.memory import memory_safety_floor_bytes

    return psutil.virtual_memory().available - memory_safety_floor_bytes() > n_terms * DIGEST_BYTES_PER_TERM


def load_scoring_digests(cache_dir: Path) -> pl.DataFrame:
    """The digest cache, or an empty frame of its schema (also when unreadable)."""
    from just_prs.scoring import parquet_cache_is_readable

    path = scoring_digests_path(cache_dir)
    if not parquet_cache_is_readable(path):
        return pl.DataFrame(schema=DIGEST_SCHEMA)
    return pl.read_parquet(path)


def _write_cache(cache_dir: Path, frame: pl.DataFrame) -> None:
    frame = frame.unique(subset=list(DIGEST_KEY), keep="last").sort(list(DIGEST_KEY))
    write_parquet_atomic(frame, scoring_digests_path(cache_dir))


def fill_scoring_digests(
    cache_dir: Path,
    pgs_ids: Iterable[str],
    *,
    genome_build: str = "GRCh38",
    budget_minutes: float = DEFAULT_DIGEST_BUDGET_MINUTES,
    progress_every: int = 10,
    log: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Digest every listed score not yet cached for its current file, within a time budget.

    Smallest files first, so a budget covers as many scores as it can; saved after each
    ``progress_every`` scores and at the end, so an interrupted run resumes. A score whose
    parquet is missing or unreadable is skipped (it scored nothing to describe).
    """
    from just_prs.sample_scores.engine import current_scoring_fingerprints
    from just_prs.scoring import parquet_cache_is_readable, scoring_parquet_path

    emit = log if log is not None else (lambda _line: None)
    stats = {"n_total": 0, "n_cached": 0, "n_computed": 0, "n_withheld": 0, "n_skipped": 0, "n_left": 0}
    digest_columns = digest_function()
    ids = sorted(set(pgs_ids))
    stats["n_total"] = len(ids)
    if digest_columns is None:
        emit("Scoring digests: just-dna-format has no scoring_digest_columns (needs 0.15); none computed")
        stats["n_left"] = len(ids)
        return stats
    scores_cache = cache_dir / "scores"
    fingerprints = current_scoring_fingerprints(cache_dir, ids)
    cache = load_scoring_digests(cache_dir)
    done = {tuple(row) for row in cache.select(DIGEST_KEY).iter_rows()}
    todo: list[tuple[int, str, Path, str]] = []
    for pgs_id in ids:
        path = scoring_parquet_path(pgs_id, scores_cache, genome_build)
        fingerprint = fingerprints.get(pgs_id)
        if fingerprint is None or not parquet_cache_is_readable(path):
            stats["n_skipped"] += 1
        elif (pgs_id, genome_build, fingerprint) in done:
            stats["n_cached"] += 1
        else:
            todo.append((path.stat().st_size, pgs_id, path, fingerprint))
    todo.sort()
    version = _format_version()
    deadline = time.monotonic() + budget_minutes * 60.0
    new_rows: list[dict[str, object]] = []
    with start_action(action_type="sample_scores:fill_scoring_digests", n_todo=len(todo)):
        for index, (_size, pgs_id, path, fingerprint) in enumerate(todo, start=1):
            if time.monotonic() >= deadline:
                stats["n_left"] = len(todo) - index + 1
                emit(f"Scoring digests: budget of {budget_minutes:g} min spent; {stats['n_left']} left for the next run")
                break
            n_rows = pl.scan_parquet(path).select(pl.len()).collect().item()
            if not _fits_in_memory(int(n_rows)):
                # Files go smallest first, so every later one needs more: stop, resume next run.
                stats["n_left"] = len(todo) - index + 1
                emit(f"Scoring digests: {pgs_id} ({n_rows} terms) needs more RAM than is free; "
                     f"{stats['n_left']} left for the next run")
                break
            started = time.monotonic()
            result = logical_scoring_digest(path, pgs_id, genome_build, digest_columns)
            new_rows.append({
                "pgs_id": pgs_id,
                "scoring_build": genome_build,
                "scoring_file_fingerprint": fingerprint,
                "scoring_digest": result.scoring_digest,
                "digest_status": str(result.digest_status),
                "n_terms": result.n_terms,
                "digest_format_version": version,
                "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
            key = "n_computed" if result.digest_status == DigestStatus.COMPUTED else "n_withheld"
            stats[key] += 1
            if index % max(progress_every, 1) == 0 or index == len(todo):
                cache = pl.concat([cache, pl.DataFrame(new_rows, schema=DIGEST_SCHEMA)])
                new_rows = []
                _write_cache(cache_dir, cache)
                emit(
                    f"Scoring digests: {index}/{len(todo)} ({100 * index / len(todo):.1f}%), "
                    f"{pgs_id} {result.digest_status} ({result.n_terms} terms, "
                    f"{time.monotonic() - started:.1f}s); {stats['n_computed']} computed, "
                    f"{stats['n_withheld']} withheld"
                )
        if new_rows:
            _write_cache(cache_dir, pl.concat([cache, pl.DataFrame(new_rows, schema=DIGEST_SCHEMA)]))
    return stats


def attach_scoring_digests(runtime: pl.LazyFrame, cache_dir: Path) -> pl.LazyFrame:
    """Add ``scoring_file_fingerprint`` and ``scoring_digest`` to runtime rows.

    ``scoring_file_fingerprint`` repeats ``scoring_fingerprint`` under a name that says
    what it holds; the old column stays, since installed readers require it.
    ``scoring_digest`` comes from the cache entry for the same file fingerprint, null
    when none exists or the digest was withheld.
    """
    cache = load_scoring_digests(cache_dir).select(*DIGEST_KEY, "scoring_digest")
    with_file = runtime.with_columns(pl.col("scoring_fingerprint").alias("scoring_file_fingerprint"))
    return with_file.join(cache.lazy(), on=list(DIGEST_KEY), how="left")
