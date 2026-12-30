"""Logical fingerprints for scoring files and the reference-allele universe."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

import polars as pl

from just_prs.prs import _normalize_scoring_columns, is_dosage_weight_format
from just_prs.strand import STRAND_FLIP_COLUMNS

SCORING_FINGERPRINT_VERSION = 1
# 2: the file's contents, not its bytes.
SCORING_FILE_FINGERPRINT_VERSION = 2
UNIVERSE_FINGERPRINT_VERSION = 1
STRAND_FLIPS_FINGERPRINT_VERSION = 1
FORMULA_FINGERPRINT_VERSION = 1
_TEXT_CHUNK_ROWS = 500_000


def _models_formula(path: Path) -> bool:
    """Whether the scoring parquet has rows the engines model as dominant or recessive (#23)."""
    from just_prs.prs import FORMULA_ADDITIVE, _formula_expr

    try:
        names = list(pl.read_parquet_schema(path))
        if not {"is_dominant", "is_recessive"} & set(names):
            return False
        return bool(pl.scan_parquet(path).select((_formula_expr(names) != FORMULA_ADDITIVE).any()).collect().item())
    except (OSError, pl.exceptions.PolarsError):
        # The caller hashes the same file and raises on an unreadable one.
        return False


def _content_sha256(path: Path) -> str:
    """SHA-256 of what a scoring parquet holds: every column's values, in the file's row order.

    The file's bytes do not say this. Two hosts that parse one PGS Catalog file with
    different library versions write different parquet bytes for the same rows. Values are hashed
    in fixed binary forms, never as printed text, so a library's number format cannot move
    it. A column with no values is left out: a newer parser may add one. One column is in
    memory at a time (6.9 M rows: 7 s).
    """
    digest = hashlib.sha256()
    lf = pl.scan_parquet(path)
    schema = lf.collect_schema()
    digest.update(f"rows\t{lf.select(pl.len()).collect().item()}\n".encode())
    for name in sorted(schema.names()):
        values = lf.select(name).collect().to_series()
        if values.null_count() == values.len():
            continue
        digest.update(f"column\t{name}\n".encode())
        digest.update(values.is_null().cast(pl.UInt8).to_numpy().tobytes())
        dtype = schema[name]
        if dtype.is_float():
            digest.update(values.cast(pl.Float64).fill_null(0.0).to_numpy().tobytes())
        elif dtype.is_integer() or dtype == pl.Boolean:
            digest.update(values.cast(pl.Int64).fill_null(0).to_numpy().tobytes())
        else:
            text = values.cast(pl.Utf8).fill_null("")
            digest.update(text.str.len_bytes().cast(pl.Int64).to_numpy().tobytes())
            for start in range(0, text.len(), _TEXT_CHUNK_ROWS):
                digest.update("".join(text.slice(start, _TEXT_CHUNK_ROWS).to_list()).encode())
    return digest.hexdigest()


def scoring_fingerprints_dir(scores_cache: Path) -> Path:
    """Where the content hashes of ``scores_cache``'s files are remembered (that folder is parquet only)."""
    return scores_cache.parent / f"{scores_cache.name}.fingerprints"


def _remembered_content_sha256(path: Path) -> str:
    """``_content_sha256``, computed once per version of the file on disk."""
    stat = path.stat()
    key = {"version": SCORING_FILE_FINGERPRINT_VERSION, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    record = scoring_fingerprints_dir(path.parent) / f"{path.stem}.json"
    try:
        known = json.loads(record.read_text())
        if {name: known.get(name) for name in key} == key and isinstance(known.get("content_sha256"), str):
            return known["content_sha256"]
    except (OSError, ValueError, AttributeError):
        pass  # No record, or a cut one: hash the file again.
    content = _content_sha256(path)
    tmp = record.with_name(f"{record.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        record.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({**key, "content_sha256": content}))
        os.replace(tmp, record)
    except OSError:
        tmp.unlink(missing_ok=True)  # A read-only cache only costs the next hash.
    return content


def scoring_file_fingerprint(path: Path, strand_flip_rows: pl.DataFrame | None = None) -> str:
    """SHA-256 of a scoring parquet's contents plus the score's strand-flip rows.

    Used for checkpoint keys and for the lookup of published results. Any changed value
    (a weight, a position, an allele) moves it; writing the same rows again does not. Until
    version 2 it hashed the file's bytes, so an install that had parsed the scoring file
    itself never matched a published result.

    ``strand_flip_rows`` are this score's rows of the strand-flip table (#16,
    ``strand.flips_for_score``). They are what the engines scored, so a result
    made without them is stale once the table lists the score.
    """
    digest = hashlib.sha256()
    digest.update(f"scoring_file_fingerprint_v{SCORING_FILE_FINGERPRINT_VERSION}\n".encode())
    digest.update(path.name.encode() + b"\n")
    digest.update(_remembered_content_sha256(path).encode() + b"\n")
    if _models_formula(path):
        # Dominant / recessive rows are modelled since #23: a result summed additively
        # before it is stale.
        digest.update(f"formula_v{FORMULA_FINGERPRINT_VERSION}\n".encode())
    if strand_flip_rows is not None and strand_flip_rows.height > 0:
        digest.update(f"strand_flips_v{STRAND_FLIPS_FINGERPRINT_VERSION}\n".encode())
        columns = [c for c in STRAND_FLIP_COLUMNS if c != "pgs_id"]
        for row in strand_flip_rows.select(columns).unique().sort(columns, nulls_last=True).iter_rows():
            digest.update(("\t".join("" if part is None else str(part) for part in row) + "\n").encode())
    return digest.hexdigest()


def local_strand_flips_path(cache_dir: Path, genome_build: str = "GRCh38") -> Path | None:
    """The strand-flip table already in ``<cache>/reference/``, if readable. Never pulls.

    ``PRSCatalog.strand_flips_path`` pulls it; fingerprinting reads the same file.
    """
    from just_prs.hf import needs_pull, strand_flips_filename

    path = cache_dir / "reference" / strand_flips_filename(genome_build)
    return None if needs_pull(path) else path


def scoring_fingerprint(scoring: pl.DataFrame | pl.LazyFrame) -> str:
    """SHA-256 of the logical score definition (positions, alleles, weights).

    A PGS ID is not immutable. This digest changes when the scoring file's
    variant set or weights change, independent of parquet compression.
    """
    frame = scoring.collect() if isinstance(scoring, pl.LazyFrame) else scoring
    normalized = _normalize_scoring_columns(frame.lazy()).collect()
    columns = normalized.columns
    dosage = is_dosage_weight_format(columns)
    weight_cols = (
        ["dosage_0_weight", "dosage_1_weight", "dosage_2_weight"]
        if dosage
        else ["effect_weight"]
    )
    other = "other_allele" if "other_allele" in columns else None
    select_cols = ["chr_name_norm", "chr_pos_norm", "effect_allele", *weight_cols]
    if other:
        select_cols.append(other)
    rows = (
        normalized
        .select(select_cols)
        .sort(select_cols)
        .iter_rows()
    )
    digest = hashlib.sha256()
    digest.update(f"scoring_fingerprint_v{SCORING_FINGERPRINT_VERSION}\n".encode())
    for row in rows:
        digest.update(("\t".join("" if part is None else str(part) for part in row) + "\n").encode())
    return digest.hexdigest()


def reference_universe_fingerprint(universe: pl.DataFrame | pl.LazyFrame | Path) -> str:
    """SHA-256 of the published universe file or a streaming column digest.

    Never materializes the catalog-wide universe (~34M rows) in Python.
    """
    digest = hashlib.sha256()
    digest.update(f"reference_universe_fingerprint_v{UNIVERSE_FINGERPRINT_VERSION}\n".encode())
    if isinstance(universe, Path):
        # The per-row panel table (#24) beside the universe restores rows too; without it the digest is as before.
        from just_prs.panel_rows import panel_rows_filename

        build = universe.stem.removeprefix("reference_allele_universe").removeprefix("_") or "GRCh38"
        rows = universe.with_name(panel_rows_filename(build))
        for path in (universe, *([rows] if rows.exists() else [])):
            digest.update(b"file\n")
            digest.update(path.name.encode() + b"\n")
            with path.open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
        return digest.hexdigest()
    lf = universe.lazy() if isinstance(universe, pl.DataFrame) else universe
    stats = lf.select(
        pl.len().alias("n"),
        pl.col("chrom").hash(10).sum().alias("chrom_h"),
        pl.col("pos").hash(10).sum().alias("pos_h"),
        pl.col("ref").hash(10).sum().alias("ref_h"),
    ).collect()
    digest.update(b"frame\n")
    digest.update(str(stats.to_dicts()[0]).encode())
    return digest.hexdigest()
