"""Logical fingerprints for scoring files and the reference-allele universe."""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from just_prs.prs import _normalize_scoring_columns, is_dosage_weight_format
from just_prs.strand import STRAND_FLIP_COLUMNS

SCORING_FINGERPRINT_VERSION = 1
SCORING_FILE_FINGERPRINT_VERSION = 1
UNIVERSE_FINGERPRINT_VERSION = 1
STRAND_FLIPS_FINGERPRINT_VERSION = 1
FORMULA_FINGERPRINT_VERSION = 1


def _models_formula(path: Path) -> bool:
    """Whether the scoring parquet has rows the engines model as dominant or recessive (#23)."""
    from just_prs.prs import FORMULA_ADDITIVE, _formula_expr

    try:
        names = list(pl.read_parquet_schema(path))
        if not {"is_dominant", "is_recessive"} & set(names):
            return False
        return bool(pl.scan_parquet(path).select((_formula_expr(names) != FORMULA_ADDITIVE).any()).collect().item())
    except (OSError, pl.exceptions.PolarsError):
        # An unreadable file is fingerprinted by its bytes alone; it scores nothing.
        return False


def scoring_file_fingerprint(path: Path, strand_flip_rows: pl.DataFrame | None = None) -> str:
    """SHA-256 of a scoring parquet's bytes plus the score's strand-flip rows.

    Used for checkpoint keys and lookup so planning 5k+ catalog files stays
    bounded. A byte change (weights, positions, or a re-parse) invalidates
    the key. In-memory logical identity is ``scoring_fingerprint``.

    ``strand_flip_rows`` are this score's rows of the strand-flip table (#16,
    ``strand.flips_for_score``). They are what the engines scored, so a result
    made without them is stale once the table lists the score. A score with no
    flip rows keeps the digest it had before #16, byte for byte.
    """
    digest = hashlib.sha256()
    digest.update(f"scoring_file_fingerprint_v{SCORING_FILE_FINGERPRINT_VERSION}\n".encode())
    digest.update(path.name.encode() + b"\n")
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    if _models_formula(path):
        # Dominant / recessive rows are modelled since #23: a result summed additively
        # before it is stale. Every other score keeps its digest byte for byte.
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
