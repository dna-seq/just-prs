"""Source-file and canonical genotype hashes for public-sample identity."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import weakref
from pathlib import Path
from collections.abc import Callable
from typing import Any

import polars as pl
from eliot import start_action

from just_prs.sample_scores.models import (
    HASH_SCHEMA_VERSION,
    NORMALIZATION_PROFILE_ID,
    SampleRecord,
)

_CHUNK = 1 << 20
_HASH_ROWS = 500_000
_SHOWN_ALLELE = 30
_AUTOSOME = {str(i) for i in range(1, 23)}


def normalize_chrom(chrom: str) -> str:
    """Strip a ``chr`` prefix and canonicalize mitochondrial contig names."""
    value = str(chrom).strip()
    if value.lower().startswith("chr"):
        value = value[3:]
    upper = value.upper()
    if upper in {"M", "MT"}:
        return "MT"
    if upper in {"X", "Y"}:
        return upper
    return value


def _chrom_sort_key(chrom: str) -> tuple[int, str]:
    if chrom in _AUTOSOME:
        return (int(chrom), "")
    if chrom == "X":
        return (23, "")
    if chrom == "Y":
        return (24, "")
    if chrom == "MT":
        return (25, "")
    return (26, chrom)


def source_sha256(path: Path) -> str:
    """SHA-256 of the exact source bytes (VCF, gzip, or other)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _genotype_token(call: list[str | None] | str | None) -> str:
    """The text one call is hashed as.

    A list of alleles is written as polars 1.x prints a Series of them, in the call's own
    order and with an allele cut after 30 characters. That was never meant (the format was
    described as sorted alleles joined by ``/``), but every published
    ``genotype_sha256_v1`` is made of it, so it is the format. It is spelled out here so
    that no polars release or display setting can change a genome's identity.
    """
    if call is None:
        return "."
    if isinstance(call, str):
        return call.strip() or "."
    shown = []
    for allele in call:
        if allele is None:
            shown.append("null")
        elif len(allele) > _SHOWN_ALLELE:
            shown.append(f'"{allele[:_SHOWN_ALLELE]}…')
        else:
            shown.append(f'"{allele}"')
    lines = "".join(f"\t{allele}\n" for allele in shown)
    return f"shape: ({len(call)},)\nSeries: '' [str]\n[\n{lines}]"


def _genotype_tokens(calls: pl.Series) -> pl.Series:
    """``_genotype_token`` of every call, worked out once per distinct call.

    Millions of calls have some ten thousand distinct ones (indel alleles, mostly); a
    Python call per row is what made hashing one genome take minutes.
    """
    if isinstance(calls.dtype, pl.Array):
        calls = calls.arr.to_list()
    is_list = isinstance(calls.dtype, pl.List)
    calls = calls.cast(pl.List(pl.Utf8) if is_list else pl.Utf8)
    distinct = calls.unique()
    tokens = [_genotype_token(call) for call in distinct.to_list()]
    known = pl.DataFrame({"call": distinct, "gt": pl.Series(tokens, dtype=pl.Utf8)})
    return (
        pl.DataFrame({"call": calls})
        .join(known, on="call", how="left", nulls_equal=True, maintain_order="left")
        .get_column("gt")
    )


def genotype_sha256_v1(
    genotypes: pl.DataFrame | pl.LazyFrame,
    *,
    normalization_profile_id: str = NORMALIZATION_PROFILE_ID,
    hash_schema_version: int = HASH_SCHEMA_VERSION,
) -> str:
    """SHA-256 of the versioned canonical genotype stream.

    Stream format (UTF-8), after a one-line preamble:

        {chrom}\\t{pos}\\t{ref}\\t{alt}\\t{gt}\\n

    Rows are sorted by canonical chromosome, position, ref, alt. ``gt`` is
    the call as ``_genotype_token`` writes it, or ``.`` when missing. Independent of
    path, gzip, parquet compression, and row-group layout.
    """
    frame = genotypes.collect() if isinstance(genotypes, pl.LazyFrame) else genotypes
    required = {"chrom", "pos", "ref", "alt"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Genotype frame missing columns for identity hash: {sorted(missing)}")
    gt_col = "genotype" if "genotype" in frame.columns else ("GT" if "GT" in frame.columns else None)
    if gt_col is None:
        raise ValueError("Genotype frame must have a 'genotype' or 'GT' column")

    chroms = frame.get_column("chrom").cast(pl.Utf8).unique().to_list()
    names = {chrom: normalize_chrom(chrom) for chrom in chroms}
    ranks = pl.DataFrame(
        {
            "chrom": chroms,
            "chrom_norm": [names[chrom] for chrom in chroms],
            "rank": [_chrom_sort_key(names[chrom])[0] for chrom in chroms],
        },
        schema={"chrom": pl.Utf8, "chrom_norm": pl.Utf8, "rank": pl.Int64},
    )
    work = frame.select(
        pl.col("chrom").cast(pl.Utf8),
        pl.col("pos").cast(pl.Int64),
        # A missing allele is written "None": the digests published so far were.
        pl.col("ref").cast(pl.Utf8).fill_null("None"),
        pl.col("alt").cast(pl.Utf8).fill_null("None"),
        _genotype_tokens(frame.get_column(gt_col)),
    )
    if work["pos"].null_count():
        raise ValueError("Genotype frame has rows without a position; they cannot be hashed")
    # Chromosomes outside 1-22, X, Y, MT share the last rank and sort by name.
    work = work.join(ranks, on="chrom", how="left", nulls_equal=True, maintain_order="left").sort(
        "rank", "chrom_norm", "pos", "ref", "alt", maintain_order=True
    )

    digest = hashlib.sha256()
    digest.update(
        f"genotype_sha256_v1\t{hash_schema_version}\t{normalization_profile_id}\n".encode()
    )
    for part in work.iter_slices(_HASH_ROWS):
        lines = part.select(
            pl.format("{}\t{}\t{}\t{}\t{}\n", "chrom_norm", "pos", "ref", "alt", "gt").str.join("")
        ).item()
        digest.update(lines.encode())
    return digest.hexdigest()


_frame_digests: dict[int, tuple[weakref.ref[pl.LazyFrame], str]] = {}


def _frame_genotype_sha256(genotypes: pl.DataFrame | pl.LazyFrame) -> str:
    """``genotype_sha256_v1``, once per LazyFrame object.

    A caller scoring one genome passes the same LazyFrame for every score, and hashing
    reads every row of it. A DataFrame can be changed in place, so it is hashed each time.
    """
    if not isinstance(genotypes, pl.LazyFrame):
        return genotype_sha256_v1(genotypes)
    key = id(genotypes)
    known = _frame_digests.get(key)
    if known is not None and known[0]() is genotypes:
        return known[1]
    digest = genotype_sha256_v1(genotypes)
    # An id is reused once its object is gone, so the entry goes with the frame.
    _frame_digests[key] = (weakref.ref(genotypes, lambda _: _frame_digests.pop(key, None)), digest)
    return digest


def identity_cache_path(cache_dir: Path) -> Path:
    return cache_dir / "sample_scores" / "identity_cache.json"


def _cache_key(path: Path) -> dict[str, int | str]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _read_identity_cache(cache_dir: Path) -> list[dict[str, Any]]:
    cache_file = identity_cache_path(cache_dir)
    if not cache_file.exists():
        return []
    try:
        return json.loads(cache_file.read_text())
    except json.JSONDecodeError:
        # A write cut short: the digests are recomputed.
        return []


def _write_identity_cache(cache_dir: Path, records: list[dict[str, Any]]) -> None:
    cache_file = identity_cache_path(cache_dir)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    # Replaced whole: another process may be reading it.
    whole = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.{threading.get_ident()}")
    whole.write_text(json.dumps(records, indent=2))
    os.replace(whole, cache_file)


def _cached_digest(path: Path, cache_dir: Path, field: str, compute: Callable[[], str]) -> str:
    key = _cache_key(path)
    records = _read_identity_cache(cache_dir)
    for record in records:
        if (
            record.get("path") == key["path"]
            and record.get("size") == key["size"]
            and record.get("mtime_ns") == key["mtime_ns"]
            and record.get(field)
        ):
            return str(record[field])
    digest = compute()
    updated = [record for record in records if record.get("path") != key["path"]]
    previous = next((record for record in records if record.get("path") == key["path"]), {})
    updated.append({**previous, **key, field: digest})
    _write_identity_cache(cache_dir, updated)
    return digest


def cached_source_sha256(path: Path, cache_dir: Path) -> str:
    """Return ``source_sha256``, reusing a path/size/mtime cache entry when valid."""
    return _cached_digest(path, cache_dir, "source_sha256", lambda: source_sha256(path))


def cached_genotype_sha256(
    genotypes: pl.DataFrame | pl.LazyFrame,
    parquet_path: Path,
    cache_dir: Path,
) -> str:
    """Return ``genotype_sha256_v1``, reusing a parquet path/size/mtime cache entry."""
    return _cached_digest(
        parquet_path,
        cache_dir,
        "genotype_sha256_v1",
        lambda: genotype_sha256_v1(genotypes),
    )


def resolve_sample(
    samples: list[SampleRecord],
    *,
    source_path: Path | None = None,
    genotypes: pl.DataFrame | pl.LazyFrame | None = None,
    genotypes_path: Path | None = None,
    alias: str | None = None,
    cache_dir: Path | None = None,
) -> SampleRecord | None:
    """Return the registered sample whose hashes match, or None.

    An alias only selects candidates. A user-defined alias never proves identity.
    ``genotypes_path`` is the parquet ``genotypes`` is a plain scan of, when it is one:
    with a ``cache_dir`` its digest is then kept per file version, across processes.
    """
    with start_action(action_type="sample_scores:resolve_sample", alias=alias):
        candidates = samples
        if alias:
            from just_prs.sample_scores.models import PRIVATE_INGEST_ALIASES

            key = alias.strip().casefold()
            mapped = PRIVATE_INGEST_ALIASES.get(key)
            aliased = [
                sample
                for sample in samples
                if sample.sample_id.casefold() == key
                or (mapped is not None and sample.sample_id == mapped)
                or key in {item.casefold() for item in sample.aliases}
            ]
            if aliased:
                candidates = aliased

        if source_path is not None and source_path.exists():
            digest = (
                cached_source_sha256(source_path, cache_dir)
                if cache_dir is not None
                else source_sha256(source_path)
            )
            for sample in candidates:
                if sample.source_sha256 == digest:
                    return sample

        if genotypes is not None:
            digest = (
                cached_genotype_sha256(genotypes, genotypes_path, cache_dir)
                if genotypes_path is not None and cache_dir is not None
                else _frame_genotype_sha256(genotypes)
            )
            for sample in candidates:
                if sample.genotype_sha256_v1 == digest:
                    return sample
        return None
