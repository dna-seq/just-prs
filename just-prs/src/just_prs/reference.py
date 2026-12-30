"""Reference panel utilities and PLINK2-free pgen operations.

Pure Python functions for working with PLINK2 binary format files
(.pgen/.pvar.zst/.psam) and the PGS Catalog reference panels:
  - Parsing .pvar.zst and .psam files (no PLINK2 binary needed)
  - Reading genotypes from .pgen via pgenlib
  - Variant matching between scoring files and .pvar
  - PRS scoring via pgenlib + polars + numpy
  - Downloading and extracting reference panel tarballs
  - Batch scoring across multiple PGS IDs with error/quality tracking
  - Aggregating per-superpopulation distribution statistics
  - Ancestry-matched percentile estimation

A legacy ``compute_reference_prs_plink2()`` function is retained for
cross-validation against the PLINK2 binary via ``prs reference compare``.
"""

from __future__ import annotations

import functools
import gc
import math
import re as _re
import shutil
import subprocess
import tarfile
import time
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable, Literal, TYPE_CHECKING

import httpx
import polars as pl
from eliot import log_message, start_action
from pydantic import BaseModel, ConfigDict

from just_prs.scoring import resolve_cache_dir

if TYPE_CHECKING:
    import numpy as np


def _require_pgenlib() -> None:
    """Raise ImportError with a helpful message if pgenlib is not installed."""
    try:
        import pgenlib as _pgenlib  # noqa: F401
    except ImportError:
        raise ImportError(
            "pgenlib is required for reference panel operations but is not installed. "
            "On Linux/macOS install it with: pip install just-prs[reference] (or uv sync). "
            "On Windows pgenlib is intentionally excluded (no Windows wheels and its "
            "bundled C fails to compile with MSVC) — use WSL or Linux for reference-panel "
            "/ .pgen features. The UI and VCF-based PRS computation do not need pgenlib."
        ) from None


def _require_duckdb() -> None:
    """Raise ImportError with a helpful message if duckdb is not installed."""
    try:
        import duckdb as _duckdb  # noqa: F401
    except ImportError:
        raise ImportError(
            "duckdb is required for reference panel variant matching but is not installed. "
            "Install it with: pip install just-prs[reference]"
        ) from None


# ---------------------------------------------------------------------------
# Reference panel registry
# ---------------------------------------------------------------------------

REFERENCE_PANELS: dict[str, dict[str, str]] = {
    "1000g": {
        "url": "https://ftp.ebi.ac.uk/pub/databases/spot/pgs/resources/pgsc_1000G_v1.tar.zst",
        "dir_name": "pgsc_1000G_v1",
        "description": "1000 Genomes Project (3,202 individuals, 5 superpopulations)",
    },
    "hgdp_1kg": {
        "url": "https://ftp.ebi.ac.uk/pub/databases/spot/pgs/resources/pgsc_HGDP+1kGP_v1.tar.zst",
        "dir_name": "pgsc_HGDP+1kGP_v1",
        "description": "HGDP + 1000 Genomes merged panel",
    },
}
DEFAULT_PANEL = "1000g"

REFERENCE_PANEL_URL = REFERENCE_PANELS[DEFAULT_PANEL]["url"]

SUPERPOPULATIONS = ("AFR", "AMR", "EAS", "EUR", "SAS")
MatchMode = Literal["position", "id"]
_REFERENCE_PANEL_BUILDS = ("GRCh37", "GRCh38")


# ---------------------------------------------------------------------------
# Reference FASTA registry (precompute-only input for reference-allele tier B)
# ---------------------------------------------------------------------------

# The Ensembl primary-assembly FASTA is the universal REF-base source for the
# reference-allele FASTA tier. It is touched ONLY by the precompute (faidx),
# never at runtime. Ensembl uses unprefixed contigs (1..22, X, Y, MT), matching
# this package's chr-stripped normalization. The assembly sequence is identical
# across Ensembl releases, so the release is pinned but env-overridable; any
# release that still hosts the file works.
import os as _os

_ENSEMBL_RELEASE = _os.environ.get("PRS_ENSEMBL_RELEASE", "113").strip() or "113"


def _ensembl_fasta_url(build: str, species_file: str) -> str:
    return (
        f"https://ftp.ensembl.org/pub/release-{_ENSEMBL_RELEASE}/fasta/"
        f"homo_sapiens/dna/{species_file}"
    )


REFERENCE_FASTA: dict[str, dict[str, str]] = {
    "GRCh38": {
        "url": _ensembl_fasta_url(
            "GRCh38", "Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz"
        ),
        "description": "Ensembl GRCh38 primary assembly (unprefixed contigs).",
    },
    "GRCh37": {
        # GRCh37 lives on the dedicated grch37 archive endpoint.
        "url": (
            f"https://ftp.ensembl.org/pub/grch37/release-{_ENSEMBL_RELEASE}/fasta/"
            "homo_sapiens/dna/Homo_sapiens.GRCh37.dna.primary_assembly.fa.gz"
        ),
        "description": "Ensembl GRCh37 primary assembly (unprefixed contigs).",
    },
}

# Length of chromosome 1 per assembly — a cheap, unambiguous build fingerprint
# (the contig *names* are identical across builds, so name alone cannot tell
# GRCh37 from GRCh38). Used as the build/contig guard before trusting REF bases.
REFERENCE_FASTA_CHR1_LENGTH: dict[str, int] = {
    "GRCh38": 248_956_422,
    "GRCh37": 249_250_621,
}

# A primary-assembly .fa.gz is ~900 MB; reject anything obviously truncated.
_MIN_FASTA_GZ_BYTES = 100_000_000


def _require_pysam() -> None:
    """Raise ImportError with a helpful message if pysam is not installed."""
    try:
        import pysam as _pysam  # noqa: F401
    except ImportError:
        raise ImportError(
            "pysam is required for the reference-allele FASTA tier (faidx) but is not "
            "installed. On Linux/macOS install it with: pip install just-prs[reference] "
            "(or uv sync). On Windows pysam is intentionally excluded (no Windows wheels) "
            "— use WSL or Linux for the FASTA precompute. Runtime reference-allele "
            "resolution reads a precomputed parquet and does NOT need pysam."
        ) from None


# ---------------------------------------------------------------------------
# Batch scoring result models
# ---------------------------------------------------------------------------

class ScoringOutcome(BaseModel):
    """Per-PGS-ID outcome from batch reference scoring."""

    pgs_id: str
    status: str
    variants_total: int | None = None
    variants_matched: int | None = None
    match_rate: float | None = None
    variants_strand_flipped: int | None = None
    n_samples: int | None = None
    score_mean: float | None = None
    score_std: float | None = None
    elapsed_sec: float | None = None
    error: str | None = None
    scoring_file_sha256: str | None = None
    scoring_source_sha256: str | None = None
    scoring_source_url: str | None = None
    just_prs_version: str | None = None
    just_prs_commit: str | None = None
    scores_version: int | None = None
    matched_rows_version: int | None = None
    matched_rows_sha256: str | None = None
    # Rows the curve models as dominant / recessive (#23); null for a curve scored
    # before #23, which summed them additively.
    formula_terms_modelled: int | None = None
    # The scoring file's formula (#23): whether the curve is the file's own score
    # or an additive approximation of it. Read from the scoring file, not the panel.
    formula_status: str | None = None
    formula_flags: str | None = None
    formula_unsupported_terms: int | None = None


QUALITY_DF_SCHEMA: dict[str, pl.DataType] = {
    "pgs_id": pl.Utf8,
    "status": pl.Utf8,
    "variants_total": pl.Int64,
    "variants_matched": pl.Int64,
    "match_rate": pl.Float64,
    "variants_strand_flipped": pl.Int64,
    "n_samples": pl.Int64,
    "score_mean": pl.Float64,
    "score_std": pl.Float64,
    "elapsed_sec": pl.Float64,
    "error": pl.Utf8,
    # Provenance (#17): what each curve was computed from and by.
    "scoring_file_sha256": pl.Utf8,
    "scoring_source_sha256": pl.Utf8,
    "scoring_source_url": pl.Utf8,
    "just_prs_version": pl.Utf8,
    "just_prs_commit": pl.Utf8,
    "scores_version": pl.Int32,
    "matched_rows_version": pl.Int32,
    "matched_rows_sha256": pl.Utf8,
    "formula_terms_modelled": pl.Int32,
    # Formula family (#23): 'exact' or 'approximated', the flags (comma-joined) and
    # the rows the additive sum does not compute as the file defines them.
    "formula_status": pl.Utf8,
    "formula_flags": pl.Utf8,
    "formula_unsupported_terms": pl.Int64,
}

#: Quality columns read from the scoring file itself (#23), filled by
#: ``with_formula_columns`` for every row whose scoring parquet is cached.
FORMULA_QUALITY_COLUMNS = ("formula_status", "formula_flags", "formula_unsupported_terms")


def with_formula_columns(quality_df: pl.DataFrame, cache_dir: Path, genome_build: str) -> pl.DataFrame:
    """Fill each row's formula family from its cached scoring parquet (#23).

    The reference scorer models dominant and recessive rows as PLINK2 ``--score``
    does and sums everything else additively, so a score whose file defines another
    formula (interaction, haplotype, diplotype rows, a row marked both dominant and
    recessive, ratio-scale weights, ignored per-dosage weights) gets
    ``formula_status`` 'approximated'. So does a curve with dominant or recessive
    rows whose ``formula_terms_modelled`` is null: it was scored before they were
    modelled, and those rows count as unsupported. A row whose scoring parquet is
    not cached or not readable keeps nulls: unknown, never assumed exact.
    """
    from just_prs.prs import scoring_formula
    from just_prs.scoring import parquet_cache_is_readable, read_scoring_header, scoring_parquet_path

    if quality_df.height == 0:
        return quality_df
    status: list[str | None] = []
    flags: list[str | None] = []
    unsupported: list[int | None] = []
    modelled_in_curve = (
        quality_df["formula_terms_modelled"].to_list()
        if "formula_terms_modelled" in quality_df.columns
        else [None] * quality_df.height
    )
    for pgs_id, curve_modelled in zip(quality_df["pgs_id"].to_list(), modelled_in_curve, strict=True):
        path = scoring_parquet_path(pgs_id, cache_dir / "scores", genome_build)
        if not parquet_cache_is_readable(path):
            status.append(None)
            flags.append(None)
            unsupported.append(None)
            continue
        formula = scoring_formula(pl.scan_parquet(path), read_scoring_header(path))
        if formula.modelled_terms and curve_modelled is None:
            # Scored before #23: its dominant / recessive rows were summed additively.
            status.append("approximated")
            unsupported.append(formula.unsupported_terms + formula.modelled_terms)
        else:
            status.append(formula.status.value)
            unsupported.append(formula.unsupported_terms)
        flags.append(",".join(formula.flags))
    return quality_df.with_columns(
        pl.Series("formula_status", status, dtype=pl.Utf8),
        pl.Series("formula_flags", flags, dtype=pl.Utf8),
        pl.Series("formula_unsupported_terms", unsupported, dtype=pl.Int64),
    )

#: Columns of a per-PGS ``scores.parquet`` copied into its ``ScoringOutcome``.
_OUTCOME_PROVENANCE_FIELDS = (
    "scoring_file_sha256", "scoring_source_sha256", "scoring_source_url",
    "just_prs_version", "just_prs_commit", "scores_version",
    "matched_rows_version", "matched_rows_sha256", "formula_terms_modelled",
)

DISTRIBUTION_ISSUE_SCHEMA: dict[str, pl.DataType] = {
    "pgs_id": pl.Utf8,
    "superpopulation": pl.Utf8,
    "severity": pl.Utf8,
    "issue": pl.Utf8,
    "recommended_action": pl.Utf8,
    "mean": pl.Float64,
    "std": pl.Float64,
    "n": pl.Int64,
    "median": pl.Float64,
    "p5": pl.Float64,
    "p25": pl.Float64,
    "p75": pl.Float64,
    "p95": pl.Float64,
}


class BatchScoringResult(BaseModel):
    """Result of batch reference PRS scoring across multiple PGS IDs.

    Does NOT hold raw per-sample scores — those are written to disk per PGS ID
    and discarded to avoid OOM when scoring thousands of IDs.  Only the small
    aggregated distribution summaries (~5 rows per PGS ID) are kept in memory.
    """

    panel: str
    distributions_df: pl.DataFrame
    outcomes: list[ScoringOutcome]
    quality_df: pl.DataFrame
    distribution_issues_df: pl.DataFrame
    distributions_by_sex_df: pl.DataFrame | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)


def _norm_cdf(x: float) -> float:
    """Standard normal CDF using math.erfc (no scipy dependency)."""
    return 0.5 * math.erfc(-x / math.sqrt(2))


def reference_panel_dir(cache_dir: Path | None = None, panel: str = DEFAULT_PANEL) -> Path:
    """Return the local directory where the reference panel is (or will be) extracted."""
    base = cache_dir or resolve_cache_dir()
    panel_info = REFERENCE_PANELS.get(panel)
    if panel_info is None:
        raise ValueError(f"Unknown panel {panel!r}. Known panels: {list(REFERENCE_PANELS)}")
    return base / "reference_panel" / panel_info["dir_name"]


def _build_name_tokens(genome_build: str) -> tuple[str, ...]:
    """Return filename tokens used by PGS reference panels for a genome build."""
    normalized = genome_build.upper()
    if normalized in {"GRCH38", "HG38"}:
        return ("GRCh38", "hg38")
    if normalized in {"GRCH37", "HG19"}:
        return ("GRCh37", "hg19")
    raise ReferencePanelError(f"Unsupported reference panel build: {genome_build!r}")


def _find_reference_panel_file(
    ref_dir: Path,
    genome_build: str,
    extension: str,
    allow_single_fallback: bool = True,
) -> Path:
    """Find a build-specific reference panel file without silently crossing builds."""
    tokens = tuple(token.lower() for token in _build_name_tokens(genome_build))
    # "._name" files are macOS AppleDouble metadata copied off a Mac, not panel data.
    all_files = sorted(
        path for path in ref_dir.rglob(f"*{extension}") if path.is_file() and not path.name.startswith("._")
    )
    matches = [path for path in all_files if any(token in path.name.lower() for token in tokens)]
    if matches:
        return matches[0]
    if allow_single_fallback and len(all_files) == 1:
        return all_files[0]

    available = ", ".join(path.name for path in all_files[:10]) or "none"
    raise ReferencePanelError(
        f"No {extension} file in {ref_dir} for build {genome_build!r} "
        f"(expected tokens: {', '.join(_build_name_tokens(genome_build))}; available: {available})"
    )


def _reference_panel_complete(ref_dir: Path) -> bool:
    """Check whether an extracted panel has the files needed for supported builds."""
    if not ref_dir.exists():
        return False
    if not any(path.is_file() for path in ref_dir.rglob("*.psam")):
        return False
    for build in _REFERENCE_PANEL_BUILDS:
        try:
            _find_reference_panel_file(ref_dir, build, ".pgen", allow_single_fallback=False)
            _find_reference_panel_file(ref_dir, build, ".pvar.zst", allow_single_fallback=False)
        except ReferencePanelError:
            return False
    return True


def _extract_panel_tarball(tarball: Path, dest: Path) -> None:
    """Extract a panel tarball to ``dest`` and discard the archive.

    The tarball is a **transient download artifact**: once the panel is
    extracted and validated it is dead weight (7 GB for 1000G, 15 GB for
    HGDP+1kGP).  It used to be unlinked only on the failure path, so a
    successful download kept both forever — 22 GB across the two panels.

    Set ``PRS_KEEP_PANEL_TARBALL=1`` to retain it for debugging.

    Raises:
        ReferencePanelError: if the extracted panel is missing required files.
    """
    import zstandard as zstd

    tmp_dest = dest.with_name(f"{dest.name}.extracting")
    if tmp_dest.exists():
        shutil.rmtree(tmp_dest)

    keep_tarball = _os.environ.get("PRS_KEEP_PANEL_TARBALL", "0") == "1"

    with start_action(action_type="reference:extract_panel", tarball=str(tarball)):
        tmp_dest.mkdir(parents=True, exist_ok=True)
        try:
            with tarball.open("rb") as fh:
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(fh) as reader:
                    with tarfile.open(fileobj=reader, mode="r|") as tar:
                        # filter="data" becomes the default in Python 3.14 and
                        # rejects absolute paths, escaping symlinks and special
                        # files — correct for an archive fetched over the network.
                        tar.extractall(tmp_dest, filter="data")
            if not _reference_panel_complete(tmp_dest):
                raise ReferencePanelError(
                    f"Extracted reference panel is incomplete: {tmp_dest}"
                )
            tmp_dest.replace(dest)
        except Exception:
            shutil.rmtree(tmp_dest, ignore_errors=True)
            tarball.unlink(missing_ok=True)
            raise

        if keep_tarball:
            log_message(
                message_type="reference:panel_tarball_kept",
                tarball=str(tarball),
                reason="PRS_KEEP_PANEL_TARBALL=1",
            )
            return

        reclaimed = tarball.stat().st_size if tarball.exists() else 0
        tarball.unlink(missing_ok=True)
        log_message(
            message_type="reference:panel_tarball_discarded",
            tarball=str(tarball),
            reclaimed_bytes=reclaimed,
        )


def download_reference_panel(
    cache_dir: Path | None = None,
    overwrite: bool = False,
    panel: str = DEFAULT_PANEL,
) -> Path:
    """Download and extract a reference panel tarball from the PGS Catalog FTP.

    Args:
        cache_dir: Root cache directory. Defaults to resolve_cache_dir().
        overwrite: Re-download even if already extracted.
        panel: Panel identifier (``1000g`` or ``hgdp_1kg``).

    Returns:
        Path to the extracted reference panel directory.
    """
    panel_info = REFERENCE_PANELS.get(panel)
    if panel_info is None:
        raise ValueError(f"Unknown panel {panel!r}. Known panels: {list(REFERENCE_PANELS)}")

    base = cache_dir or resolve_cache_dir()
    dest = reference_panel_dir(cache_dir, panel=panel)
    url = panel_info["url"]
    tarball_name = url.rsplit("/", 1)[-1]

    if dest.exists() and not overwrite and _reference_panel_complete(dest):
        log_message(
            message_type="reference:panel_already_exists",
            path=str(dest),
            panel=panel,
        )
        return dest
    if dest.exists():
        log_message(
            message_type="reference:removing_incomplete_panel",
            path=str(dest),
            panel=panel,
        )
        shutil.rmtree(dest)

    tarball = base / "reference_panel" / tarball_name
    tarball.parent.mkdir(parents=True, exist_ok=True)

    with start_action(
        action_type="reference:download_panel",
        url=url,
        tarball=str(tarball),
        panel=panel,
    ):
        with httpx.stream("GET", url, follow_redirects=True, timeout=None) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            downloaded = 0
            with tarball.open("wb") as f:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        log_message(
                            message_type="reference:download_progress",
                            downloaded_mb=round(downloaded / 1e6, 1),
                            total_mb=round(total / 1e6, 1),
                        )

    _extract_panel_tarball(tarball, dest)

    log_message(message_type="reference:panel_extracted", dest=str(dest), panel=panel)
    return dest


def reference_fasta_dir(cache_dir: Path | None = None) -> Path:
    """Return the local directory where reference FASTA files are cached."""
    base = cache_dir or resolve_cache_dir()
    return base / "reference_fasta"


def reference_fasta_path(genome_build: str = "GRCh38", cache_dir: Path | None = None) -> Path:
    """Return the cached uncompressed FASTA path for a build (may not exist yet)."""
    if genome_build not in REFERENCE_FASTA:
        raise ValueError(
            f"Unknown genome_build {genome_build!r}. Known: {list(REFERENCE_FASTA)}"
        )
    return reference_fasta_dir(cache_dir) / f"Homo_sapiens.{genome_build}.dna.primary_assembly.fa"


def download_reference_fasta(
    genome_build: str = "GRCh38",
    cache_dir: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Download + decompress the Ensembl primary-assembly FASTA and build its faidx.

    This is a **precompute-only** resource for the reference-allele FASTA tier; it
    is never read at runtime (runtime reads the small precomputed universe parquet).

    Ensembl ships a *plain-gzip* ``.fa.gz`` which faidx cannot index, so the file
    is decompressed to a plain ``.fa`` and the transient ``.gz`` is removed. The
    ``.fai`` is built with ``pysam.faidx`` if missing.

    Returns:
        Path to the uncompressed ``.fa`` (with a sibling ``.fai``).
    """
    import gzip

    _require_pysam()
    import pysam

    info = REFERENCE_FASTA.get(genome_build)
    if info is None:
        raise ValueError(
            f"Unknown genome_build {genome_build!r}. Known: {list(REFERENCE_FASTA)}"
        )

    fa_path = reference_fasta_path(genome_build, cache_dir)
    fai_path = fa_path.with_name(fa_path.name + ".fai")
    fa_path.parent.mkdir(parents=True, exist_ok=True)

    if fa_path.exists() and fa_path.stat().st_size > 0 and not overwrite:
        if not fai_path.exists():
            pysam.faidx(str(fa_path))
        log_message(
            message_type="reference:fasta_already_exists",
            path=str(fa_path),
            genome_build=genome_build,
        )
        return fa_path

    url = info["url"]
    gz_tmp = fa_path.with_name(fa_path.name + ".gz.downloading")
    fa_tmp = fa_path.with_name(fa_path.name + ".decompressing")
    for stale in (gz_tmp, fa_tmp):
        stale.unlink(missing_ok=True)

    with start_action(
        action_type="reference:download_fasta",
        url=url,
        genome_build=genome_build,
        dest=str(fa_path),
    ):
        with httpx.stream("GET", url, follow_redirects=True, timeout=None) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            downloaded = 0
            with gz_tmp.open("wb") as f:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        log_message(
                            message_type="reference:fasta_download_progress",
                            downloaded_mb=round(downloaded / 1e6, 1),
                            total_mb=round(total / 1e6, 1),
                        )

        if gz_tmp.stat().st_size < _MIN_FASTA_GZ_BYTES:
            size = gz_tmp.stat().st_size
            gz_tmp.unlink(missing_ok=True)
            raise ReferencePanelError(
                f"Downloaded FASTA for {genome_build} is only {size} bytes "
                f"(expected >= {_MIN_FASTA_GZ_BYTES}); refusing truncated/corrupt file."
            )

        try:
            with gzip.open(gz_tmp, "rb") as src, fa_tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
            gz_tmp.unlink(missing_ok=True)
            if fa_tmp.stat().st_size == 0:
                raise ReferencePanelError(f"Decompressed FASTA is empty: {genome_build}")
            fa_tmp.replace(fa_path)
        except Exception:
            gz_tmp.unlink(missing_ok=True)
            fa_tmp.unlink(missing_ok=True)
            raise

        pysam.faidx(str(fa_path))

    log_message(
        message_type="reference:fasta_ready",
        path=str(fa_path),
        genome_build=genome_build,
        size_mb=round(fa_path.stat().st_size / 1e6, 1),
    )
    return fa_path


def parse_psam(psam_path: Path) -> pl.DataFrame:
    """Parse a PLINK2 .psam file and return a DataFrame with sample population labels.

    Expected columns: #IID (or IID), SuperPop (or SUP), Population (or POP), and
    optionally SEX (PLINK coding: 1 male, 2 female, anything else unknown).
    The '#' prefix on the first column header is stripped automatically.

    Returns:
        DataFrame with columns: iid, superpop, population, sex
        (``male`` / ``female`` / ``unknown``)
    """
    with start_action(action_type="reference:parse_psam", path=str(psam_path)):
        df = pl.read_csv(
            psam_path, separator="\t", comment_prefix="##", infer_schema=False,
        )
        df = df.rename({c: c.lstrip("#") for c in df.columns})

        col_map: dict[str, str] = {}
        for raw, canonical in [("IID", "iid"), ("SuperPop", "superpop"), ("Population", "population")]:
            match = next((c for c in df.columns if c.upper() == raw.upper()), None)
            if match:
                col_map[match] = canonical

        sex_col = next((c for c in df.columns if c.upper() == "SEX"), None)
        sex = (
            pl.col(sex_col).replace_strict({"1": "male", "2": "female"}, default="unknown")
            if sex_col
            else pl.lit("unknown")
        )
        df = df.rename(col_map).select(["iid", "superpop", "population", sex.alias("sex")])
        log_message(
            message_type="reference:psam_loaded",
            n_samples=df.height,
            superpops=df["superpop"].unique().sort().to_list(),
        )
        return df


def _parse_plink2_timing(log_text: str) -> dict[str, object]:
    """Extract timing, memory, and variant match stats from a PLINK2 log.

    Returns a dict with keys like ``ram_mb``, ``variants_loaded``,
    ``variants_matched``, ``variants_skipped``, ``samples_loaded``.
    Missing fields are omitted (caller can safely ``**`` the result).
    """
    info: dict[str, object] = {}

    m = _re.search(r"(\d+)\s+MiB RAM detected,\s*~(\d+)\s+available", log_text)
    if m:
        info["ram_total_mb"] = int(m.group(1))
        info["ram_available_mb"] = int(m.group(2))

    m = _re.search(r"reserving\s+(\d+)\s+MiB", log_text)
    if m:
        info["ram_reserved_mb"] = int(m.group(1))

    m = _re.search(r"(\d+)\s+samples?\b.*loaded from", log_text)
    if m:
        info["samples_loaded"] = int(m.group(1))

    m = _re.search(r"(\d+)\s+variants?\s+loaded from", log_text)
    if m:
        info["variants_loaded"] = int(m.group(1))

    m = _re.search(r"--score:\s+(\d+)\s+variants?\s+processed", log_text)
    if m:
        info["variants_matched"] = int(m.group(1))

    m = _re.search(r"--score:\s+(\d+)\s+valid predictor", log_text)
    if m:
        info["variants_matched"] = int(m.group(1))

    m = _re.search(r"(\d+)\s+entries?\s+.*were skipped due to missing variant IDs", log_text)
    if m:
        info["variants_skipped"] = int(m.group(1))

    m = _re.search(r"Using up to\s+(\d+)\s+compute threads", log_text)
    if m:
        info["threads_used"] = int(m.group(1))

    return info


class ReferencePanelError(RuntimeError):
    """Raised when reference panel files are missing or unusable."""


class ScoringFileError(RuntimeError):
    """Raised when a PGS scoring file cannot be parsed."""


# Keep old name for compute_reference_prs_plink2 internals
Plink2Error = ReferencePanelError


def compute_reference_prs_plink2(
    pgs_id: str,
    scoring_file: Path,
    ref_dir: Path,
    out_dir: Path,
    plink2_bin: Path,
    genome_build: str = "GRCh38",
    memory_mb: int = 16384,
    threads: int = 4,
) -> pl.DataFrame:
    """Run PLINK2 --score on the 1000G reference panel for a single PGS ID.

    The scoring file must be a tab-separated PGS Catalog harmonized file with
    columns: chr_name / hm_chr, chr_position / hm_pos, effect_allele, effect_weight.
    We convert it to the 3-column format PLINK2 expects: variant_id, allele, weight.

    Args:
        pgs_id: PGS Catalog Score ID (used for output file naming and labeling).
        scoring_file: Path to the downloaded harmonized scoring file (.txt.gz).
        ref_dir: Path to extracted reference panel directory (contains .pgen, .pvar, .psam).
        out_dir: Directory for PLINK2 output files.
        plink2_bin: Path to the plink2 binary.
        genome_build: Genome build to select the correct reference panel files (GRCh37 or GRCh38).
        memory_mb: PLINK2 --memory limit in MiB (default 16384 = 16 GB).
        threads: Number of PLINK2 compute threads (default 4).

    Returns:
        DataFrame with columns: iid, superpop, population, score, pgs_id

    Raises:
        ScoringFileError: If the scoring file cannot be parsed.
        Plink2Error: If PLINK2 fails or produces unusable output.
    """
    t_total_start = time.monotonic()
    with start_action(
        action_type="reference:compute_plink2_score",
        pgs_id=pgs_id,
        scoring_file=str(scoring_file),
        genome_build=genome_build,
        memory_mb=memory_mb,
        threads=threads,
    ):
        out_dir.mkdir(parents=True, exist_ok=True)

        build_suffix = "hg38" if genome_build in ("GRCh38", "hg38") else "hg19"
        pgen_files = list(ref_dir.rglob(f"*{build_suffix}*.pgen")) + list(
            ref_dir.rglob("*.pgen")
        )
        if not pgen_files:
            raise Plink2Error(
                f"[{pgs_id}] No .pgen file found in {ref_dir} for build suffix '{build_suffix}'"
            )
        pgen = pgen_files[0]
        pfile_prefix = str(pgen).removesuffix(".pgen")

        t0 = time.monotonic()
        score_input = _prepare_plink2_score_input(scoring_file, pgs_id, out_dir)
        t_prepare = time.monotonic() - t0
        if score_input is None:
            raise ScoringFileError(
                f"[{pgs_id}] Could not parse scoring file {scoring_file} into PLINK2 input"
            )
        score_input_lines = sum(1 for _ in score_input.open()) - 1
        log_message(
            message_type="reference:phase_prepare_score_input",
            pgs_id=pgs_id,
            elapsed_sec=round(t_prepare, 3),
            score_input_rows=score_input_lines,
            score_input_bytes=score_input.stat().st_size,
        )

        out_prefix = out_dir / pgs_id
        cmd = [
            str(plink2_bin),
            "--pfile", pfile_prefix, "vzs",
            "--score", str(score_input), "1", "2", "3", "header", "no-mean-imputation", "cols=scoresums",
            "--out", str(out_prefix),
            "--memory", str(memory_mb),
            "--threads", str(threads),
        ]
        log_message(message_type="reference:plink2_cmd", cmd=" ".join(cmd))

        t0 = time.monotonic()
        result = subprocess.run(cmd, capture_output=True, text=True)
        t_plink2 = time.monotonic() - t0

        log_path = Path(str(out_prefix) + ".log")
        plink2_log = log_path.read_text() if log_path.exists() else ""

        plink2_stats = _parse_plink2_timing(plink2_log)
        log_message(
            message_type="reference:phase_plink2_execution",
            pgs_id=pgs_id,
            elapsed_sec=round(t_plink2, 3),
            returncode=result.returncode,
            **plink2_stats,
        )

        if result.returncode != 0:
            stderr_tail = result.stderr[-2000:] if result.stderr else ""
            log_tail = plink2_log[-2000:] if plink2_log else ""
            raise Plink2Error(
                f"[{pgs_id}] PLINK2 exited with code {result.returncode}\n"
                f"--- stderr ---\n{stderr_tail}\n"
                f"--- log tail ---\n{log_tail}"
            )

        sscore_file = Path(str(out_prefix) + ".sscore")
        if not sscore_file.exists():
            raise Plink2Error(
                f"[{pgs_id}] PLINK2 completed but no .sscore file at {sscore_file}\n"
                f"--- log tail ---\n{plink2_log[-2000:]}"
            )

        t0 = time.monotonic()
        scores_df = pl.read_csv(sscore_file, separator="\t")
        scores_df = scores_df.rename({c: c.lstrip("#") for c in scores_df.columns})
        iid_col = next((c for c in scores_df.columns if c.upper() in ("IID", "#IID")), None)
        score_col = next(
            (c for c in scores_df.columns if "SCORE" in c.upper() and "SUM" in c.upper()),
            None,
        )
        if score_col is None:
            score_col = next(
                (c for c in scores_df.columns if "SCORE" in c.upper() and "AVG" in c.upper()),
                None,
            )
        if iid_col is None or score_col is None:
            raise Plink2Error(
                f"[{pgs_id}] .sscore file missing expected columns. "
                f"Found: {scores_df.columns}, need IID and *SCORE*SUM* or *SCORE*AVG*"
            )

        scores_df = scores_df.rename({iid_col: "iid", score_col: "score"}).select(
            ["iid", "score"]
        )

        # The scored pgen's own sample file: the panel directory holds both builds'.
        psam_df = parse_psam(Path(pfile_prefix + ".psam"))

        joined = scores_df.join(psam_df, on="iid", how="inner").with_columns(
            pl.lit(pgs_id).alias("pgs_id")
        )
        t_parse = time.monotonic() - t0
        t_total = time.monotonic() - t_total_start

        log_message(
            message_type="reference:phase_parse_results",
            pgs_id=pgs_id,
            elapsed_sec=round(t_parse, 3),
            sscore_bytes=sscore_file.stat().st_size,
            n_samples=joined.height,
        )
        log_message(
            message_type="reference:plink2_score_done",
            pgs_id=pgs_id,
            n_samples=joined.height,
            total_elapsed_sec=round(t_total, 3),
            prepare_sec=round(t_prepare, 3),
            plink2_sec=round(t_plink2, 3),
            parse_sec=round(t_parse, 3),
            **plink2_stats,
        )
        return joined


def _prepare_plink2_score_input(
    scoring_file: Path,
    pgs_id: str,
    out_dir: Path,
) -> Path | None:
    """Convert a PGS Catalog scoring file to the 3-column PLINK2 --score format.

    PLINK2 --score expects: variant_id, effect_allele, effect_weight (tab-separated).

    The pgen datasets here use ``CHROM:POS:REF:ALT`` variant IDs. The scoring
    file does not say which allele is REF, so each variant is written in **both
    orders** (``11:69516650:C:T`` and ``11:69516650:T:C``); PLINK2 matches the
    one in the .pvar and skips the other with a warning.

    The other allele is the row's ``other_allele``, else every ``/``-separated
    ``hm_inferOtherAllele`` candidate (the sample's ALT may be any of them, not
    only the first), else ``reference_allele``. With none of these, the ID falls
    back to ``CHROM:POS``, which only works with panels using that scheme.

    PLINK2 aborts when a (variant, allele) pair appears twice. Harmonized files
    contain such pairs: two GRCh37 variants can lift over to the same GRCh38
    variant (PGS000013/014/016/017). Their weights are summed into one line,
    which is what just-prs computes when it scores both rows against the same
    genotype.

    Accepts a ``.txt.gz`` scoring file or its cached parquet.
    Returns the path to the prepared score input file, or None if there is no data.
    """
    from just_prs.scoring import parse_scoring_file

    df = parse_scoring_file(Path(scoring_file)).collect()
    df = df.rename({c: c.lstrip("#") for c in df.columns})
    if df.height == 0:
        log_message(
            message_type="reference:score_no_data_lines",
            pgs_id=pgs_id,
            scoring_file=str(scoring_file),
        )
        return None

    chr_col = "hm_chr" if "hm_chr" in df.columns else "chr_name"
    pos_col = "hm_pos" if "hm_pos" in df.columns else "chr_position"

    if chr_col not in df.columns or pos_col not in df.columns:
        log_message(
            message_type="reference:score_missing_coords",
            pgs_id=pgs_id,
            columns=df.columns,
        )
        return None

    df = df.filter(
        pl.col("effect_allele").is_not_null()
        & pl.col("effect_weight").is_not_null()
        & pl.col(chr_col).is_not_null()
        & pl.col(pos_col).is_not_null()
    )
    chrom_expr = pl.col(chr_col).cast(pl.Utf8).str.replace("(?i)^chr", "")
    pos_expr = pl.col(pos_col).cast(pl.Utf8)
    effect = pl.col("effect_allele").cast(pl.Utf8)

    other: pl.Expr = pl.lit(None, dtype=pl.Utf8)
    other_sources = [
        c for c in ("reference_allele", "hm_inferOtherAllele", "other_allele") if c in df.columns
    ]
    for col in other_sources:
        value = pl.col(col).cast(pl.Utf8)
        other = pl.when(value.str.len_chars() > 0).then(value).otherwise(other)

    if other_sources:
        df = (
            df.with_columns(other.str.split("/").alias("_other"))
            .filter(pl.col("_other").is_not_null())
            .explode("_other", empty_as_null=True)
            .filter((pl.col("_other").str.len_chars() > 0) & (pl.col("_other") != effect))
        )
        prefix = chrom_expr + pl.lit(":") + pos_expr + pl.lit(":")
        df_fwd = df.select(
            (prefix + pl.col("_other") + pl.lit(":") + effect).alias("variant_id"),
            effect.alias("effect_allele"),
            pl.col("effect_weight").cast(pl.Float64),
        )
        df_rev = df.select(
            (prefix + effect + pl.lit(":") + pl.col("_other")).alias("variant_id"),
            effect.alias("effect_allele"),
            pl.col("effect_weight").cast(pl.Float64),
        )
        id_lines = pl.concat([df_fwd, df_rev])
        message_type = "reference:score_input_4part_ids"
    else:
        id_lines = df.select(
            (chrom_expr + pl.lit(":") + pos_expr).alias("variant_id"),
            effect.alias("effect_allele"),
            pl.col("effect_weight").cast(pl.Float64),
        )
        message_type = "reference:score_input_2part_ids_fallback"

    # A liftover duplicate emits an (id, allele) line a second time; sum it.
    out_df = (
        id_lines.group_by(["variant_id", "effect_allele"], maintain_order=True)
        .agg(pl.col("effect_weight").sum(), pl.len().alias("_rows"))
    )
    n_merged = int(out_df.filter(pl.col("_rows") > 1).height)
    out_df = out_df.drop("_rows")

    log_message(
        message_type=message_type,
        pgs_id=pgs_id,
        n_variants=df.height,
        n_score_lines=out_df.height,
        n_duplicate_pairs_summed=n_merged,
        other_allele_sources=other_sources,
    )

    score_input = out_dir / f"{pgs_id}_score_input.txt"
    out_df.write_csv(score_input, separator="\t", include_header=True)
    return score_input


def _allele_offsets_cache_path(pvar_zst_path: Path) -> Path:
    """Return the path where cached allele-count diffs are stored."""
    return pvar_zst_path.parent / (pvar_zst_path.stem.replace(".pvar", "") + "_allele_cts.u8.zst")


def _build_allele_offsets_cache(pvar_zst_path: Path) -> Path:
    """Build a compact allele-count cache from a .pvar.zst file (one-time cost).

    Stores per-variant allele counts as uint8 diffs compressed with zstd.
    The resulting file is typically <1 MB (99.65% of variants are biallelic).
    These diffs can be reconstructed into the ``allele_idx_offsets`` array
    needed by ``pgenlib.PgenReader`` without re-parsing the .pvar.zst.

    Returns the path to the cache file.
    """
    _require_pgenlib()
    import numpy as np
    import pgenlib
    import zstandard as zstd

    cache_path = _allele_offsets_cache_path(pvar_zst_path)
    if cache_path.exists():
        return cache_path

    log_message(
        message_type="reference:building_allele_offsets_cache",
        pvar_zst=str(pvar_zst_path),
        cache_path=str(cache_path),
    )

    with pgenlib.PvarReader(str(pvar_zst_path).encode("utf-8")) as pvar:
        offsets = pvar.get_allele_idx_offsets()
        variant_ct = pvar.get_variant_ct()

    offsets_arr = np.array(offsets, dtype=np.uint64)
    diffs = np.diff(offsets_arr).astype(np.uint8)

    cctx = zstd.ZstdCompressor(level=3)
    cache_path.write_bytes(cctx.compress(diffs.tobytes()))

    log_message(
        message_type="reference:allele_offsets_cache_built",
        variant_ct=variant_ct,
        cache_bytes=cache_path.stat().st_size,
    )
    return cache_path


def _load_allele_idx_offsets(cache_path: Path, variant_ct: int) -> object:
    """Load cached allele-count diffs and reconstruct allele_idx_offsets.

    Returns a numpy array of shape ``(variant_ct + 1,)`` with dtype ``uintp``
    suitable for passing to ``pgenlib.PgenReader``.
    """
    import numpy as np
    import zstandard as zstd

    dctx = zstd.ZstdDecompressor()
    raw = dctx.decompress(cache_path.read_bytes())
    diffs = np.frombuffer(raw, dtype=np.uint8)

    offsets = np.empty(variant_ct + 1, dtype=np.uintp)
    offsets[0] = 0
    np.cumsum(diffs, out=offsets[1:])
    return offsets


def _pvar_parquet_cache_path(pvar_zst_path: Path) -> Path:
    """Return the parquet cache path for a .pvar.zst file."""
    return pvar_zst_path.parent / (pvar_zst_path.stem.replace(".pvar", "") + "_pvar.parquet")


def parse_pvar(pvar_zst_path: Path) -> pl.DataFrame:
    """Load a PLINK2 .pvar.zst variant table, using a parquet cache when available.

    On first call, decompresses and parses the .pvar.zst (~2.5 GB text, ~7s)
    and writes a parquet cache (~455 MB, subsequent reads ~0.5s).

    This is a pure Python alternative to ``plink2 --make-just-pvar``.

    Args:
        pvar_zst_path: Path to the .pvar.zst file.

    Returns:
        DataFrame with columns: variant_idx (u32), chrom (str),
        POS (i64), ID (str), REF (str), ALT (str). The variant_idx column corresponds
        to the 0-based row index in the .pgen file (needed by pgenlib).
    """
    parquet_cache = _pvar_parquet_cache_path(pvar_zst_path)

    if parquet_cache.exists():
        cached = pl.read_parquet(parquet_cache)
        if "ID" in cached.columns:
            return cached
        log_message(
            message_type="reference:pvar_parquet_cache_missing_id_rebuild",
            pvar_zst=str(pvar_zst_path),
            parquet_cache=str(parquet_cache),
        )
        parquet_cache.unlink()

    import io

    import zstandard as zstd

    log_message(
        message_type="reference:building_pvar_parquet_cache",
        pvar_zst=str(pvar_zst_path),
        parquet_cache=str(parquet_cache),
    )

    dctx = zstd.ZstdDecompressor()
    with pvar_zst_path.open("rb") as fh:
        reader = dctx.stream_reader(fh)
        chunks: list[bytes] = []
        while True:
            chunk = reader.read(64 * 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)

    df = pl.read_csv(
        io.BytesIO(raw),
        separator="\t",
        comment_prefix="##",
        has_header=True,
        schema_overrides={
            "#CHROM": pl.Utf8,
            "POS": pl.Int64,
            "ID": pl.Utf8,
            "REF": pl.Utf8,
            "ALT": pl.Utf8,
        },
        columns=["#CHROM", "POS", "ID", "REF", "ALT"],
    )
    del raw, chunks

    result = df.with_row_index("variant_idx").with_columns(
        pl.col("#CHROM").str.replace("(?i)^chr", "").alias("chrom"),
    )

    result.write_parquet(parquet_cache, compression="zstd", compression_level=3)
    log_message(
        message_type="reference:pvar_parquet_cache_built",
        rows=result.height,
        cache_bytes=parquet_cache.stat().st_size,
    )

    return result


def _count_rows_once(matched: pl.DataFrame, scoring: pl.DataFrame) -> pl.DataFrame:
    """Make each scoring row (``_srow``) count its effect allele once over all the records it matched.

    The panel holds one record per ALT, so a row whose effect allele is the REF of a
    split site matches every record there, and at an indel site both T>TAA and TAA>T
    can hold the row's pair. Summing them added the row's weight once per record.

    One record is taken as the row's own (``counts_row``): an SNV record for a base, then
    one whose other allele is among the row's ``other_candidates``, then the lowest
    (REF, ALT), as the sample engines order a person's records (``prs._duckdb_matched_sql``).
    When that record's REF is the effect allele, the site's other ALTs are subtracted, since
    a person has ``2 - (copies of every ALT)`` REF alleles and not ``2 - (copies of one)``:
    each such record stays with ``effect_is_alt`` True and the weight negated. Every other
    record is dropped. A per-dosage weight does not add over records, so there the row's
    own record answers alone.
    """
    repeated = matched["_srow"].is_duplicated()
    matched = matched.with_columns(pl.lit(True).alias("counts_row"))
    if not repeated.any():
        return matched

    if "other_candidates" in scoring.columns:
        candidates = scoring.select("_srow", pl.col("other_candidates").str.split("/").alias("_others"))
    else:
        candidates = scoring.select("_srow", pl.lit(None, dtype=pl.List(pl.Utf8)).alias("_others"))
    record_other = pl.when("effect_is_alt").then("REF").otherwise("ALT")
    order = ["_srow", "_not_snv", "_not_candidate", "REF", "ALT", "variant_idx"]
    rows = (
        matched.filter(repeated)
        .join(candidates, on="_srow", how="left")
        .with_columns(
            ((pl.col("REF").str.len_bytes() > 1) | (pl.col("ALT").str.len_bytes() > 1)).alias("_not_snv"),
            (~pl.col("_others").list.contains(record_other)).fill_null(True).alias("_not_candidate"),
        )
        .sort(order)
        .with_columns((pl.int_range(pl.len()).over("_srow") == 0).alias("counts_row"))
    )
    own = pl.col("counts_row")
    if "effect_weight" in rows.columns:
        another_alt = (
            ~pl.col("effect_is_alt")
            & ~pl.col("effect_is_alt").first().over("_srow")
            & (pl.col("REF") == pl.col("REF").first().over("_srow"))
            & (pl.col("_not_snv") == pl.col("_not_snv").first().over("_srow"))
            & pl.struct("_srow", "ALT").is_first_distinct()
        )
        rows = rows.filter(own | another_alt).with_columns(
            pl.when(own).then("effect_weight").otherwise(-pl.col("effect_weight")).alias("effect_weight"),
            (pl.col("effect_is_alt") | ~own).alias("effect_is_alt"),
        )
    else:
        rows = rows.filter(own)
    return pl.concat([matched.filter(~repeated), rows.select(matched.columns)])


def match_scoring_to_pvar(
    pvar_df: pl.DataFrame,
    scoring_df: pl.DataFrame,
    match_mode: MatchMode = "position",
) -> pl.DataFrame:
    """Join scoring file variants with .pvar variants by position and alleles.

    Matches on (chrom, pos) and then verifies that effect_allele and
    other_allele correspond to the REF/ALT pair in the .pvar.  Adds an
    ``effect_is_alt`` boolean column indicating whether the effect allele
    is the ALT allele (True) or the REF allele (False).

    This is the variant-matching step of PRS computation — a pure polars
    replacement for PLINK2's internal variant matching in ``--score``.

    Args:
        pvar_df: DataFrame from ``parse_pvar()`` (columns: variant_idx, chrom, POS, REF, ALT).
        scoring_df: Scoring DataFrame with columns: chr_name_norm, chr_pos_norm,
            effect_allele, effect_weight, and optionally other_allele.

    Returns:
        DataFrame with columns from both inputs plus ``effect_is_alt`` and ``counts_row``
        (True on one record per scoring row, see ``_count_rows_once``). In position mode
        a strand-flipped row (#16, ``just_prs.strand``) is complemented first, decided from
        ``pvar_df``'s sites, and carries ``strand_flipped`` True. ``"id"`` mode scores
        every matching ID, as PLINK2 does, flips nothing and has no ``counts_row``.
    """
    if match_mode == "id":
        if "ID" not in pvar_df.columns:
            raise ReferencePanelError("pvar DataFrame is missing ID column required for id-based matching")
        scoring_ids = _prepare_id_match_scoring_df(scoring_df)
        return pvar_df.join(
            scoring_ids,
            left_on="ID",
            right_on="variant_id",
            how="inner",
        )

    if "_srow" not in scoring_df.columns:
        scoring_df = scoring_df.with_row_index("_srow")
    from just_prs.strand import apply_strand_flips, decide_strand_flips, normalized_rows_for_flips

    flips = decide_strand_flips(normalized_rows_for_flips(scoring_df.lazy(), "_"), pvar_df)
    scoring_df = apply_strand_flips(scoring_df.lazy(), flips).collect()
    joined = pvar_df.join(
        scoring_df,
        left_on=["chrom", "POS"],
        right_on=["chr_name_norm", "chr_pos_norm"],
        how="inner",
    )

    if "other_allele" in joined.columns:
        matched = joined.filter(
            (
                (pl.col("effect_allele") == pl.col("ALT"))
                & (pl.col("other_allele") == pl.col("REF"))
            )
            | (
                (pl.col("effect_allele") == pl.col("REF"))
                & (pl.col("other_allele") == pl.col("ALT"))
            )
        )
    else:
        matched = joined.filter(
            (pl.col("effect_allele") == pl.col("ALT"))
            | (pl.col("effect_allele") == pl.col("REF"))
        )

    matched = matched.with_columns((pl.col("effect_allele") == pl.col("ALT")).alias("effect_is_alt"))
    return _count_rows_once(matched, scoring_df)


def _prepare_id_match_scoring_df(scoring_df: pl.DataFrame) -> pl.DataFrame:
    """Build PLINK-parity synthetic variant IDs from normalized scoring rows.

    The reference panel .pvar uses ``CHROM:POS:REF:ALT`` IDs. To mirror the PLINK2
    test path, emit both allele orderings for each scoring row so exactly one ID
    matches the pvar when ``other_allele`` is available.
    """
    required = {"chr_name_norm", "chr_pos_norm", "effect_allele", "effect_weight", "other_allele"}
    missing = sorted(required - set(scoring_df.columns))
    if missing:
        raise ReferencePanelError(
            "id-based matching requires normalized scoring columns "
            f"{sorted(required)}; missing {missing}"
        )

    chrom_expr = pl.col("chr_name_norm").cast(pl.Utf8).str.replace("(?i)^chr", "")
    pos_expr = pl.col("chr_pos_norm").cast(pl.Int64).cast(pl.Utf8)
    effect_expr = pl.col("effect_allele").cast(pl.Utf8)
    other_expr = pl.col("other_allele").cast(pl.Utf8).str.split("/").list.first()

    filtered = scoring_df.filter(
        pl.col("effect_allele").is_not_null()
        & pl.col("effect_weight").is_not_null()
        & pl.col("chr_name_norm").is_not_null()
        & pl.col("chr_pos_norm").is_not_null()
        & pl.col("other_allele").is_not_null()
        & (pl.col("other_allele").cast(pl.Utf8).str.len_chars() > 0)
    )

    id_fwd = chrom_expr + pl.lit(":") + pos_expr + pl.lit(":") + other_expr + pl.lit(":") + effect_expr
    id_rev = chrom_expr + pl.lit(":") + pos_expr + pl.lit(":") + effect_expr + pl.lit(":") + other_expr

    fwd = filtered.with_columns(
        id_fwd.alias("variant_id"),
        pl.lit(True).alias("effect_is_alt"),
    ).select(["variant_id", "effect_weight", "effect_is_alt"])
    rev = filtered.with_columns(
        id_rev.alias("variant_id"),
        pl.lit(False).alias("effect_is_alt"),
    ).select(["variant_id", "effect_weight", "effect_is_alt"])
    return pl.concat([fwd, rev])


def read_pgen_genotypes(
    pgen_path: Path,
    pvar_zst_path: Path,
    variant_indices: "np.ndarray[Any, np.dtype[np.uint32]]",
    n_samples: int,
    pvar_variant_ct: int | None = None,
) -> "np.ndarray[Any, np.dtype[np.int8]]":
    """Read genotype data for specific variants from a PLINK2 .pgen file.

    Pure Python alternative to PLINK2's genotype extraction. Uses ``pgenlib``
    to read the binary .pgen format directly, with an automatic allele-offset
    cache for multiallelic variant support.

    Args:
        pgen_path: Path to the .pgen binary genotype file.
        pvar_zst_path: Path to the corresponding .pvar.zst file (used for
            allele offset caching — needed by pgenlib for multiallelic sites).
        variant_indices: 0-based variant row indices to extract (from
            ``parse_pvar()``'s ``variant_idx`` column). Must be uint32.
        n_samples: Number of samples in the .pgen file (from .psam).
        pvar_variant_ct: Total variant count from pvar. If provided, avoids
            re-reading the entire pvar just to get its row count.

    Returns:
        int8 numpy array of shape ``(len(variant_indices), n_samples)`` where
        values are ALT allele counts: 0 = hom-ref, 1 = het, 2 = hom-alt,
        -9 = missing.
    """
    _require_pgenlib()
    import numpy as np
    import pgenlib

    if pvar_variant_ct is None:
        pvar_variant_ct = pl.scan_parquet(
            _pvar_parquet_cache_path(pvar_zst_path)
        ).select(pl.len()).collect().item()

    sort_order = np.argsort(variant_indices)
    sorted_indices = variant_indices[sort_order]

    offsets_cache = _allele_offsets_cache_path(pvar_zst_path)
    if not offsets_cache.exists():
        _build_allele_offsets_cache(pvar_zst_path)
    allele_offsets = _load_allele_idx_offsets(offsets_cache, variant_ct=pvar_variant_ct)

    with pgenlib.PgenReader(
        str(pgen_path).encode("utf-8"),
        raw_sample_ct=n_samples,
        variant_ct=pvar_variant_ct,
        allele_idx_offsets=allele_offsets,
    ) as greader:
        actual_samples = greader.get_raw_sample_ct()
        geno_buf = np.empty((len(sorted_indices), actual_samples), dtype=np.int8)
        greader.read_list(sorted_indices, geno_buf)

    unsort_order = np.argsort(sort_order)
    return geno_buf[unsort_order]


# PLINK2 panels split the pseudoautosomal ends of X into contigs PAR1 and PAR2 (both
# pgsc_1000G_v1 builds do), while scoring files place those rows on X. Joining on the
# raw contig left every PAR row unmatched; ``chrom`` itself keeps PAR1/PAR2, which is
# how the scorer tells PAR (two copies in either sex) from non-PAR X.
_PANEL_CHROM_AS_SCORING_SQL = "(CASE WHEN p.chrom IN ('PAR1', 'PAR2') THEN 'X' ELSE p.chrom END)"
# Temp table of the panel records at one scoring chunk's positions (``match_scoring``).
_PANEL_RECORDS = "_panel_records"

# Region codes for the reference scorer's per-row copy number.
_REGION_DIPLOID, _REGION_X, _REGION_Y, _REGION_MT = 0, 1, 2, 3


def _panel_region_codes(chrom: pl.Series) -> "np.ndarray[Any, np.dtype[np.int8]]":
    """Region of each matched panel row: diploid (autosome or PAR), non-PAR X, Y or MT."""
    return (
        pl.select(
            pl.when(chrom == "X").then(_REGION_X)
            .when(chrom == "Y").then(_REGION_Y)
            .when(chrom.is_in(["MT", "M"])).then(_REGION_MT)
            .otherwise(_REGION_DIPLOID)
            .cast(pl.Int8)
        )
        .to_series()
        .to_numpy()
    )


def _one_copy_deltas(
    geno: "np.ndarray[Any, np.dtype[np.int8]]",
    contrib: "np.ndarray[Any, np.dtype[np.float32]]",
    region: "np.ndarray[Any, np.dtype[np.int8]]",
    male: "np.ndarray[Any, np.dtype[np.bool_]]",
    female: "np.ndarray[Any, np.dtype[np.bool_]]",
) -> tuple["np.ndarray[Any, np.dtype[np.float64]]", "np.ndarray[Any, np.dtype[np.float64]]"]:
    """Per-sample change from the legacy sum under ``copies`` and ``dosage_compensation``.

    ``geno`` and ``contrib`` hold only one-copy-capable rows (non-PAR X, Y, MT):
    pgenlib's call (0/1/2, -9 missing; a haploid call reads as 0 or 2) and the legacy
    contribution ``weight x dose`` with missing already 0. The legacy sum counted a
    haploid call as two copies. The rules match the sample engines
    (``just_prs.karyotype``): one copy halves the call and a het there is a no-call;
    ``dosage_compensation`` keeps a man's X at 0..2 (hets still no-calls) and counts Y
    and MT once, as PLINK2 does; a woman has no Y, so any Y call counts 0; a sample of
    unknown sex keeps X and Y as written, MT once.
    """
    import numpy as np

    het = geno == 1
    once = np.where(het, np.float32(0.0), contrib * np.float32(0.5))
    called_twice = np.where(het, np.float32(0.0), contrib)
    male_row = male[np.newaxis, :]
    female_row = female[np.newaxis, :]
    is_x = (region == _REGION_X)[:, np.newaxis]
    is_y = (region == _REGION_Y)[:, np.newaxis]

    y_once = np.where(male_row, once, np.where(female_row, np.float32(0.0), contrib))
    copies = np.where(is_x, np.where(male_row, once, contrib), np.where(is_y, y_once, once))
    compensated = np.where(is_x, np.where(male_row, called_twice, contrib), np.where(is_y, y_once, once))
    return (
        (copies - contrib).sum(axis=0, dtype=np.float64),
        (compensated - contrib).sum(axis=0, dtype=np.float64),
    )


def _formula_rows(scoring_norm: pl.LazyFrame) -> pl.DataFrame:
    """``_srow, _formula`` of the rows scored as dominant or recessive (#23)."""
    from just_prs.prs import FORMULA_ADDITIVE

    return scoring_norm.filter(pl.col("_formula") != FORMULA_ADDITIVE).select("_srow", "_formula").collect()


def _drop_rows_without_a_formula(matched: pl.DataFrame, formula_rows: pl.DataFrame) -> pl.DataFrame:
    """``matched`` without the dominant and recessive rows off the diploid genome.

    Neither formula exists there, so such a row adds nothing to any sum; it is not
    matched, as in the sample engines, where it is a no-call or unscorable.
    """
    if formula_rows.height == 0:
        return matched
    haploid = pl.Series(_panel_region_codes(matched["chrom"]) != _REGION_DIPLOID)
    return matched.filter(~(haploid & matched["_srow"].is_in(formula_rows["_srow"].implode())))


def _formula_row_scores(
    greader: Any,
    matched_formula: pl.DataFrame,
    n_samples: int,
) -> "np.ndarray[Any, np.dtype[np.float64]]":
    """Per-sample sum of the dominant and recessive rows, as PLINK2 ``--score`` models them (#23).

    ``matched_formula`` holds every panel record of the rows whose ``_formula`` is
    dominant or recessive, as ``_count_rows_once`` left them: the row's own record
    (``counts_row``) and, for a REF effect allele at a split site, the site's other
    ALT records (weight negated). The row's dose is assembled first, exactly as the
    additive sum counts it: ``g`` or ``2 - g`` from its own record minus every other
    ALT copy. Only then is the formula applied, ``min(d, 1)`` dominant and
    ``max(d - 1, 0)`` recessive, times the row's weight. A row with a missing call
    in any of its records adds 0, as a missing call does in the additive sum. A row
    off the diploid genome (non-PAR X, Y, MT) has no such formula (PLINK2 refuses them
    there): ``_drop_rows_without_a_formula`` has taken it out.
    """
    import numpy as np

    from just_prs.prs import FORMULA_DOMINANT

    total = np.zeros(n_samples, dtype=np.float64)
    if matched_formula.height == 0:
        return total
    rows = matched_formula
    record_idx = rows["variant_idx"].cast(pl.UInt32).to_numpy()
    unique_idx = np.unique(record_idx)
    buf = np.empty((len(unique_idx), n_samples), dtype=np.int8)
    greader.read_list(unique_idx, buf)
    geno = buf[np.searchsorted(unique_idx, record_idx)]
    missing = geno == -9
    called = geno.astype(np.float64)
    own = rows["counts_row"].to_numpy()[:, np.newaxis]
    is_alt = rows["effect_is_alt"].to_numpy()[:, np.newaxis]
    record_dose = np.where(own, np.where(is_alt, called, 2.0 - called), -called)

    row_ids, inverse = np.unique(rows["_srow"].to_numpy(), return_inverse=True)
    dose = np.zeros((len(row_ids), n_samples), dtype=np.float64)
    np.add.at(dose, inverse, record_dose)
    row_missing = np.zeros((len(row_ids), n_samples), dtype=bool)
    np.logical_or.at(row_missing, inverse, missing)

    own_rows = rows.filter("counts_row").sort("_srow")
    assert own_rows["_srow"].to_numpy().tolist() == row_ids.tolist()
    weight = own_rows["effect_weight"].to_numpy().astype(np.float64)[:, np.newaxis]
    dominant = (own_rows["_formula"].to_numpy() == FORMULA_DOMINANT)[:, np.newaxis]
    formula_dose = np.where(dominant, np.minimum(dose, 1.0), np.maximum(dose - 1.0, 0.0))
    formula_dose[row_missing] = 0.0
    total += (formula_dose * weight).sum(axis=0, dtype=np.float64)
    return total


class _ResolvedRefPanel:
    """Pre-resolved reference panel paths and shared data.

    Resolves file paths once and caches the pvar variant count + psam.
    The 75M-row pvar is NOT loaded into memory — variant matching uses
    DuckDB to query the pvar parquet directly (~400 MB scan vs 6 GB polars).
    """

    __slots__ = (
        "pvar_variant_ct", "psam_df", "pgen_path",
        "pvar_zst_path", "pvar_parquet_path", "_allele_offsets",
    )

    def __init__(self, ref_dir: Path, genome_build: str = "GRCh38") -> None:
        self.pvar_zst_path = _find_reference_panel_file(ref_dir, genome_build, ".pvar.zst")

        self.pvar_parquet_path = _pvar_parquet_cache_path(self.pvar_zst_path)
        if not self.pvar_parquet_path.exists():
            parse_pvar(self.pvar_zst_path)
        else:
            pvar_schema = pl.read_parquet_schema(self.pvar_parquet_path)
            if "ID" not in pvar_schema:
                parse_pvar(self.pvar_zst_path)

        self.pgen_path = _find_reference_panel_file(ref_dir, genome_build, ".pgen")
        self._allele_offsets: Any = None

        # By build: a panel directory holds the GRCh37 and GRCh38 sample files side by
        # side, with different samples (2,504 vs 3,202 in pgsc_1000G_v1).
        self.psam_df = parse_psam(_find_reference_panel_file(ref_dir, genome_build, ".psam"))

        _require_duckdb()
        import duckdb
        con = duckdb.connect(config={"memory_limit": _resolve_duckdb_memory_limit()})
        self.pvar_variant_ct = con.sql(
            f"SELECT count(*) FROM '{self.pvar_parquet_path}'"
        ).fetchone()[0]  # type: ignore[index]
        con.close()

        log_message(
            message_type="reference:panel_resolved",
            pvar_variants=self.pvar_variant_ct,
            n_samples=self.psam_df.height,
            pvar_parquet=str(self.pvar_parquet_path),
        )

    def allele_offsets(self) -> Any:
        """pgenlib's ``allele_idx_offsets`` for the panel, built once per resolved panel.

        A cumulative sum over every panel variant (75M for 1000G GRCh38, 573 MB):
        rebuilding it per PGS ID cost about 1.4 s of a ~1.5 s warm score.
        """
        if self._allele_offsets is None:
            offsets_cache = _allele_offsets_cache_path(self.pvar_zst_path)
            if not offsets_cache.exists():
                _build_allele_offsets_cache(self.pvar_zst_path)
            self._allele_offsets = _load_allele_idx_offsets(offsets_cache, variant_ct=self.pvar_variant_ct)
        return self._allele_offsets

    def match_scoring(
        self,
        scoring: pl.DataFrame | pl.LazyFrame,
        match_mode: MatchMode = "position",
        pgs_id: str = "",
    ) -> pl.DataFrame:
        """Join scoring file variants with pvar using DuckDB (memory-efficient).

        Scans the 434 MB pvar parquet with DuckDB instead of loading 75M rows
        into polars (which spikes to 6+ GB). Returns a small DataFrame with
        only the matched variants, including ``variant_idx`` and ``effect_is_alt``.

        The scoring side is registered in bounded chunks sized by
        ``scoring_join_chunk_size``, the same guard ``compute_prs_duckdb`` uses.
        Without it a multi-million-variant score arrives as one unbounded Arrow
        buffer plus the DuckDB hash table built over it, on top of the polars
        frame it was copied from — three simultaneous copies of the scoring file,
        which is the shape that took the reference scorer down partway through
        the catalog. Pass a ``LazyFrame`` (the batch path does) and no full copy
        is ever resident; a ``DataFrame`` is still accepted and sliced in place.
        """
        _require_duckdb()
        import duckdb

        from just_prs.memory import check_memory_pressure, scoring_join_chunk_size
        from just_prs.prs import DOSAGE_WEIGHT_COLUMNS, is_dosage_weight_format

        _MAX_ALLELE_LEN = 1000
        label = pgs_id or "match_scoring"
        pvar = str(self.pvar_parquet_path)

        scoring_lf = scoring.lazy()
        columns = scoring_lf.collect_schema().names()
        if "_srow" not in columns:
            scoring_lf = scoring_lf.with_row_index("_srow")

        allele_filter = pl.col("effect_allele").str.len_bytes() <= _MAX_ALLELE_LEN
        if "other_allele" in columns:
            allele_filter = allele_filter & (
                pl.col("other_allele").is_null()
                | (pl.col("other_allele").str.len_bytes() <= _MAX_ALLELE_LEN)
            )
        n_before = int(scoring_lf.select(pl.len()).collect().item())
        scoring_lf = scoring_lf.filter(allele_filter)
        variants_total = int(scoring_lf.select(pl.len()).collect().item())
        n_dropped = n_before - variants_total
        if n_dropped > 0:
            log_message(
                message_type="reference:match_scoring_allele_filter",
                dropped=n_dropped,
                max_allele_len=_MAX_ALLELE_LEN,
                remaining=variants_total,
            )

        dosage_weight = is_dosage_weight_format(columns)
        weight_cols_sql = (
            ", ".join(f's."{c}"' for c in DOSAGE_WEIGHT_COLUMNS)
            if dosage_weight
            else "s.effect_weight"
        )

        if match_mode == "id":
            query = f"""
                SELECT
                    p.variant_idx,
                    p.chrom,
                    p."POS",
                    p."ID",
                    p."REF",
                    p."ALT",
                    {weight_cols_sql},
                    s.effect_is_alt
                FROM '{pvar}' p
                INNER JOIN scoring_ids s
                    ON p."ID" = s.variant_id
            """
        else:
            has_other = "other_allele" in columns
            if has_other:
                query = f"""
                    SELECT
                        p.variant_idx,
                        p.chrom,
                        p."POS",
                        p."ID",
                        p."REF",
                        p."ALT",
                        s._srow,
                        s.chr_name_norm,
                        s.effect_allele,
                        {weight_cols_sql},
                        s.other_allele,
                        s.strand_flipped,
                        CASE
                            WHEN s.effect_allele = p."ALT" AND s.other_allele = p."REF" THEN true
                            WHEN s.effect_allele = p."REF" AND s.other_allele = p."ALT" THEN false
                            ELSE NULL
                        END AS effect_is_alt
                    FROM {_PANEL_RECORDS} p
                    INNER JOIN scoring s
                        ON {_PANEL_CHROM_AS_SCORING_SQL} = s.chr_name_norm AND p."POS" = s.chr_pos_norm
                    WHERE
                        (s.effect_allele = p."ALT" AND s.other_allele = p."REF")
                        OR (s.effect_allele = p."REF" AND s.other_allele = p."ALT")
                """
            else:
                query = f"""
                    SELECT
                        p.variant_idx,
                        p.chrom,
                        p."POS",
                        p."ID",
                        p."REF",
                        p."ALT",
                        s._srow,
                        s.chr_name_norm,
                        s.effect_allele,
                        {weight_cols_sql},
                        s.strand_flipped,
                        CASE
                            WHEN s.effect_allele = p."ALT" THEN true
                            WHEN s.effect_allele = p."REF" THEN false
                            ELSE NULL
                        END AS effect_is_alt
                    FROM {_PANEL_RECORDS} p
                    INNER JOIN scoring s
                        ON {_PANEL_CHROM_AS_SCORING_SQL} = s.chr_name_norm AND p."POS" = s.chr_pos_norm
                    WHERE s.effect_allele = p."ALT" OR s.effect_allele = p."REF"
                """

        chunk_size = scoring_join_chunk_size(variants_total)
        chunked = variants_total > chunk_size > 0

        con = duckdb.connect(config={"memory_limit": _resolve_duckdb_memory_limit()})
        con.execute("SET arrow_large_buffer_size = true")
        try:
            if not chunked:
                return self._join_scoring_chunk(con, scoring_lf.collect(), match_mode, query, pgs_id)

            log_message(
                message_type="reference:match_scoring_chunked",
                pgs_id=pgs_id,
                variants_total=variants_total,
                chunk_size=chunk_size,
                n_chunks=-(-variants_total // chunk_size),
            )
            parts: list[pl.DataFrame] = []
            offset = 0
            while offset < variants_total:
                check_memory_pressure(label)
                take = min(chunk_size, variants_total - offset)
                chunk = scoring_lf.slice(offset, take).collect()
                parts.append(self._join_scoring_chunk(con, chunk, match_mode, query, pgs_id))
                del chunk
                gc.collect()
                offset += take
            return pl.concat(parts, how="vertical_relaxed")
        finally:
            con.close()

    def _join_scoring_chunk(
        self,
        con: Any,
        chunk: pl.DataFrame,
        match_mode: MatchMode,
        query: str,
        pgs_id: str = "",
    ) -> pl.DataFrame:
        """Register one scoring chunk, run the pvar join, and unregister it.

        Unregistering is what lets the chunk's Arrow buffer be released before the
        next slice is collected; leaving it bound would accumulate every chunk on
        the connection and defeat the chunking.

        In position mode the panel records at the chunk's positions are read once
        into a temp table; strand flips (#16, ``just_prs.strand``) are decided
        from those records and applied to the chunk before the allele join, so
        the reference matches the rows the sample engines match with the
        published flip table. ``"id"`` mode keeps PLINK2's behaviour: no flips.
        """
        if match_mode == "id":
            con.register("scoring_ids", _prepare_id_match_scoring_df(chunk).to_arrow())
            try:
                matched = con.sql(query).pl()
            finally:
                con.unregister("scoring_ids")
            # PLINK2 parity mode scores every matching ID, as PLINK2 does.
            return matched.with_columns(pl.lit(True).alias("counts_row"))

        from just_prs.strand import (
            apply_strand_flips,
            decide_strand_flips_on,
            normalized_rows_for_flips,
            register_macros,
        )

        pvar = str(self.pvar_parquet_path)
        con.register("scoring", chunk.select("chr_name_norm", "chr_pos_norm").to_arrow())
        try:
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE {_PANEL_RECORDS} AS
                SELECT p.variant_idx, p.chrom, p."POS", p."ID", p."REF", p."ALT"
                FROM '{pvar}' p
                SEMI JOIN (SELECT DISTINCT chr_name_norm, chr_pos_norm FROM scoring) k
                    ON {_PANEL_CHROM_AS_SCORING_SQL} = k.chr_name_norm AND p."POS" = k.chr_pos_norm
            """)
        finally:
            con.unregister("scoring")
        register_macros(con)
        con.register("flip_rows_in", normalized_rows_for_flips(chunk.lazy(), pgs_id or "_").collect().to_arrow())
        try:
            flips = decide_strand_flips_on(con, "flip_rows_in", _PANEL_RECORDS)
        finally:
            con.unregister("flip_rows_in")
        chunk = apply_strand_flips(chunk.lazy(), flips).collect()
        con.register("scoring", chunk.to_arrow())
        try:
            matched = con.sql(query).pl()
        finally:
            con.unregister("scoring")
            con.execute(f"DROP TABLE IF EXISTS {_PANEL_RECORDS}")
        return _count_rows_once(matched, chunk)


_DEFAULT_MEMORY_SAFETY_PERCENT = 10
_DEFAULT_MEMORY_SAFETY_MIN_MB = 512
_BYTES_PER_VARIANT_SAMPLE = 13
_DEFAULT_DUCKDB_MEMORY_PERCENT = 75


def _resolve_duckdb_memory_limit() -> str:
    """Compute DuckDB per-connection memory limit.

    The premise this function used to carry — "actual usage is well under 1 GB,
    the limit only exists to stop a runaway query" — is true for a *small*
    scoring side and stops being true well before the catalog's largest scores.
    The limit is applied **per connection**, and ``match_scoring`` opens a fresh
    connection for every PGS ID, so a default of 75 % of *total* RAM permitted
    ~70 GB on a 94 GB host that has 7 GB of swap to absorb it. Sizing against
    total RAM also ignores everything already resident: the pgen reader, the
    scoring frame, and whatever else shares the box.

    Sizing against what is *available right now* is what the sample-score path
    already does (``duckdb_limit_for_resident`` subtracts resident RSS and the
    safety floor, then halves the remainder so non-DuckDB frames keep headroom).
    The reference scorer never picked that up. Both env overrides still win, so
    an operator who wants the old behaviour can ask for it explicitly.

    Resolution order:
      1. ``PRS_DUCKDB_MEMORY_LIMIT`` env var (e.g. ``"8GB"``) — used as-is.
      2. ``PRS_DUCKDB_MEMORY_PERCENT`` env var — percentage of total RAM.
      3. Default: bounded by currently-available RAM minus the safety floor.

    Returns a string suitable for DuckDB's ``memory_limit`` config key.
    """
    import os

    import psutil

    from just_prs.memory import duckdb_limit_for_resident

    explicit = os.environ.get("PRS_DUCKDB_MEMORY_LIMIT", "").strip()
    if explicit:
        return explicit

    pct_str = os.environ.get("PRS_DUCKDB_MEMORY_PERCENT", "").strip()
    if pct_str:
        limit_bytes = int(psutil.virtual_memory().total * int(pct_str) / 100)
        return f"{max(limit_bytes / (1024 ** 3), 1.0):.1f}GB"

    return duckdb_limit_for_resident(psutil.Process().memory_info().rss)


def _memory_safety_floor_bytes() -> int:
    """Return the memory safety floor in bytes, respecting env overrides."""
    import os
    import psutil

    total = psutil.virtual_memory().total
    pct_str = os.environ.get("PRS_MEMORY_SAFETY_PERCENT", "").strip()
    pct = int(pct_str) if pct_str else _DEFAULT_MEMORY_SAFETY_PERCENT
    min_str = os.environ.get("PRS_MEMORY_SAFETY_MIN_MB", "").strip()
    min_mb = int(min_str) if min_str else _DEFAULT_MEMORY_SAFETY_MIN_MB
    return max(int(total * pct / 100), min_mb * 1024 * 1024)


def _resolve_geno_chunk_size(n_samples: int, variants_remaining: int) -> int:
    """Determine genotype chunk size based on env var or available memory.

    Per-chunk peak memory accounts for all arrays alive simultaneously:
      - geno_buf:       chunk × n_samples × 1 byte   (int8, freed after cast)
      - geno_float:     chunk × n_samples × 4 bytes  (float32)
      - missing_mask:   chunk × n_samples × 1 byte   (bool)
      - multiply temp:  chunk × n_samples × 4 bytes  (float32, broadcast result)
    Peak ≈ chunk × n_samples × 10 bytes (after geno_buf is freed, before
    multiply temp is reduced by .sum()).  We use 13 bytes as a conservative
    estimate to cover numpy internal temporaries.

    When ``PRS_GENO_CHUNK_SIZE`` is set, that value is used directly.
    Otherwise, we auto-size to use up to 50% of currently free RAM
    (always keeping a safety floor of ``_MEMORY_SAFETY_PERCENT`` % of
    total RAM, minimum ``_MEMORY_SAFETY_MIN_MB``), clamped to
    [10_000, variants_remaining].

    This function is called **before each chunk** so the budget adapts
    to live memory pressure from other processes.
    """
    import os

    env_val = os.environ.get("PRS_GENO_CHUNK_SIZE", "").strip()
    if env_val:
        return min(max(int(env_val), 1000), variants_remaining)

    import psutil

    available_bytes = psutil.virtual_memory().available
    safety_floor = _memory_safety_floor_bytes()
    usable_bytes = max(available_bytes - safety_floor, 0)
    budget_bytes = usable_bytes // 2
    bytes_per_variant = n_samples * _BYTES_PER_VARIANT_SAMPLE
    auto_chunk = max(budget_bytes // bytes_per_variant, 10_000)
    return min(auto_chunk, variants_remaining)


def _check_memory_pressure(pgs_id: str) -> None:
    """Raise ``MemoryError`` if available RAM drops below the safety floor."""
    from just_prs.memory import check_memory_pressure

    check_memory_pressure(pgs_id)


#: Version of the per-score matched-row manifest layout (#17). A cached score whose
#: manifest is older, missing or unreadable is rescored. 2: ``panel_id`` null where canonical.
MATCHED_ROWS_VERSION = 2
MATCHED_ROWS_FILENAME = "matched_rows.parquet"

#: Provenance a per-PGS ``scores.parquet`` carries, one value per file, through to
#: ``{panel}_quality.parquet`` (#17). Every one may be null: a scoring parquet pulled
#: from the HF mirror has no recorded download, and an installed wheel no commit.
SCORE_PROVENANCE_COLUMNS: dict[str, pl.DataType] = {
    "scoring_file_sha256": pl.Utf8,
    "scoring_source_sha256": pl.Utf8,
    "scoring_source_url": pl.Utf8,
    "just_prs_version": pl.Utf8,
    "just_prs_commit": pl.Utf8,
    "matched_rows_version": pl.Int32,
    "matched_rows_sha256": pl.Utf8,
}


class MatchedRowRole(StrEnum):
    """What a matched-row manifest row did in the score."""

    SCORED = "scored"
    """The scoring row's own panel record: its weight times the effect-allele dose."""
    OTHER_ALT_SUBTRACTED = "other_alt_subtracted"
    """Another ALT record at a REF-effect row's split site, weight negated (``_count_rows_once``)."""


_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


@functools.lru_cache(maxsize=1)
def generator_identity() -> tuple[str | None, str | None]:
    """``(just-prs version, commit)`` of the code scoring now.

    The commit comes from a git checkout around the package (``-dirty`` when its
    tracked files differ from it), else from the install's PEP 610 ``direct_url.json``
    (a VCS install), else None: a wheel from PyPI records no commit.
    """
    import importlib.metadata as md
    import json

    try:
        version: str | None = md.version("just-prs")
    except md.PackageNotFoundError:
        version = None
    here = Path(__file__).resolve().parent
    git = shutil.which("git")
    if git is not None:
        head = subprocess.run(
            [git, "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True, check=False,
        )
        if head.returncode == 0 and head.stdout.strip():
            dirty = subprocess.run(
                [git, "-C", str(here), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True, text=True, check=False,
            )
            commit = head.stdout.strip()
            return version, f"{commit}-dirty" if dirty.stdout.strip() else commit
    try:
        direct = md.distribution("just-prs").read_text("direct_url.json")
    except md.PackageNotFoundError:
        direct = None
    if direct:
        commit = json.loads(direct).get("vcs_info", {}).get("commit_id")
        if commit:
            return version, str(commit)
    return version, None


def _scoring_provenance(scoring_file: Path) -> dict[str, str | None]:
    """Checksums of the scoring file a score was computed from.

    ``scoring_file_sha256`` is the parsed parquet's bytes; ``scoring_source_sha256``
    the harmonized ``.txt.gz`` as downloaded, from the source record kept when the
    parquet was parsed (``scoring.scoring_source_record``), else null. A ``.txt.gz``
    passed directly is its own source.
    """
    from just_prs.io_utils import sha256_file
    from just_prs.scoring import _scoring_parquet_cache_path, scoring_source_record

    if scoring_file.name.endswith(".gz"):
        parquet = _scoring_parquet_cache_path(scoring_file)
        return {
            "scoring_file_sha256": sha256_file(parquet) if parquet.exists() else None,
            "scoring_source_sha256": sha256_file(scoring_file),
            "scoring_source_url": None,
        }
    parquet_sha = sha256_file(scoring_file)
    record = scoring_source_record(scoring_file, parquet_sha256=parquet_sha)
    return {
        "scoring_file_sha256": parquet_sha,
        "scoring_source_sha256": record.source_sha256 if record else None,
        "scoring_source_url": record.source_url if record else None,
    }


def _canonical_panel_id(chrom: pl.Expr, pos: pl.Expr, ref: pl.Expr, alt: pl.Expr) -> pl.Expr:
    return pl.concat_str([chrom, pos.cast(pl.Utf8), ref, alt], separator=":")


def matched_rows_panel_id() -> pl.Expr:
    """The panel record's ID in a matched-row manifest, null filled.

    A manifest leaves ``panel_id`` null where it is ``{panel_chrom}:{hm_pos}:{panel_ref}:{panel_alt}``
    (every 1000G record): the string is a third of a manifest's bytes and says nothing the
    other columns do not.
    """
    return pl.coalesce(
        pl.col("panel_id"),
        _canonical_panel_id(pl.col("panel_chrom"), pl.col("hm_pos"), pl.col("panel_ref"), pl.col("panel_alt")),
    ).alias("panel_id")


def _matched_rows_frame(matched: pl.DataFrame, pgs_id: str) -> pl.DataFrame:
    """The matched-row manifest of one score: which scoring row was scored from which panel record.

    One row per panel record the score read (``_count_rows_once``'s output): the
    scoring file's row (``scoring_row``, its 0-based data row), its position and its
    alleles **as the file gives them** (a strand-flipped row is listed unflipped, with
    ``strand_flipped``), the panel record (``panel_id``, null when it is the canonical
    ``chrom:pos:ref:alt``, see ``matched_rows_panel_id``, and its alleles), whether the
    effect allele is the record's ALT, the weight applied, and the record's role. The
    rows of role ``scored`` number ``variants_matched``.
    """
    flipped = pl.col("strand_flipped").fill_null(False)

    def unflip(column: str) -> pl.Expr:
        return (
            pl.when(flipped & (pl.col(column).str.len_bytes() == 1))
            .then(pl.col(column).replace(_COMPLEMENT))
            .otherwise(pl.col(column))
        )

    weight_columns = [c for c in ("effect_weight", "dosage_0_weight", "dosage_1_weight", "dosage_2_weight") if c in matched.columns]
    other = unflip("other_allele") if "other_allele" in matched.columns else pl.lit(None, dtype=pl.Utf8)
    return matched.select(
        pl.lit(pgs_id).alias("pgs_id"),
        pl.col("_srow").cast(pl.Int64).alias("scoring_row"),
        pl.col("chr_name_norm").alias("hm_chr"),
        pl.col("POS").cast(pl.Int64).alias("hm_pos"),
        unflip("effect_allele").alias("effect_allele"),
        other.alias("other_allele"),
        flipped.alias("strand_flipped"),
        pl.when(pl.col("ID") == _canonical_panel_id(pl.col("chrom"), pl.col("POS"), pl.col("REF"), pl.col("ALT")))
        .then(pl.lit(None, dtype=pl.Utf8))
        .otherwise(pl.col("ID"))
        .alias("panel_id"),
        pl.col("chrom").alias("panel_chrom"),
        pl.col("REF").alias("panel_ref"),
        pl.col("ALT").alias("panel_alt"),
        pl.col("effect_is_alt"),
        *[pl.col(c) for c in weight_columns],
        pl.when("counts_row")
        .then(pl.lit(MatchedRowRole.SCORED.value))
        .otherwise(pl.lit(MatchedRowRole.OTHER_ALT_SUBTRACTED.value))
        .alias("role"),
    ).sort("scoring_row", "role", "panel_id")


def _write_matched_rows(frame: pl.DataFrame, path: Path) -> str:
    """Write a matched-row manifest atomically and return its SHA-256."""
    from just_prs.io_utils import sha256_file

    tmp = path.with_name(f".{path.name}.tmp")
    frame.write_parquet(tmp, compression="zstd", compression_level=9)
    tmp.replace(path)
    return sha256_file(path)


def compute_reference_prs_polars(
    pgs_id: str,
    scoring_file: Path,
    ref_dir: Path,
    out_dir: Path,
    genome_build: str = "GRCh38",
    match_mode: MatchMode = "position",
    _panel: "_ResolvedRefPanel | None" = None,
) -> pl.DataFrame:
    """Score a PGS ID against the 1000G panel using pgenlib + polars (no PLINK2).

    Uses pgenlib to extract genotypes from the .pgen binary, computes
    dosage-weighted PRS per sample in numpy, and joins with .psam for
    population labels.

    When called from ``compute_reference_prs_batch``, a pre-loaded
    ``_ResolvedRefPanel`` is passed to avoid re-reading the 75M-row pvar
    (1.3 GB) on every PGS ID.

    Args:
        pgs_id: PGS Catalog Score ID.
        scoring_file: Path to the downloaded harmonized scoring file (.txt.gz).
        ref_dir: Path to the extracted reference panel directory.
        out_dir: Directory for intermediate files.
        genome_build: Genome build (GRCh37 or GRCh38).
        match_mode: Variant matching strategy. Default ``"position"`` matches on
            chromosome + position + allele logic. ``"id"`` is an opt-in PLINK-parity
            mode which matches on synthetic ``CHROM:POS:REF:ALT`` IDs.
        _panel: Pre-resolved panel data. If None, resolved from ref_dir
            (loads pvar into memory — fine for single calls, wasteful for batches).

    Returns:
        DataFrame with columns: iid, superpop, population, sex, pgs_id, the match
        counts, and three scores. ``score`` is the legacy sum (pgenlib reads a haploid
        call as 0/2, so a man's X and Y and everyone's MT count twice), kept so the
        published ``{panel}_distributions.parquet`` stays reproducible.
        ``score_copies`` counts copies (``XChromosomeCoding.COPIES``) and
        ``score_dosage_compensation`` a man's non-PAR X 0..2 with Y and MT once
        (``DOSAGE_COMPENSATION``); both are null for a per-dosage-weight score with
        one-copy rows. PAR1/PAR2 rows are matched as X and count two copies.
    """
    import os

    import numpy as np

    from just_prs.prs import _normalize_scoring_columns
    from just_prs.scoring import parse_scoring_file

    panel = _panel or _ResolvedRefPanel(ref_dir, genome_build)

    t_total_start = time.monotonic()
    with start_action(
        action_type="reference:compute_polars_score",
        pgs_id=pgs_id,
        scoring_file=str(scoring_file),
        genome_build=genome_build,
        match_mode=match_mode,
    ):
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        scoring_lf = parse_scoring_file(scoring_file)
        scoring_norm = _normalize_scoring_columns(scoring_lf)
        # Stay lazy: match_scoring slices this in bounded chunks, so the full
        # scoring frame is never resident. Collecting here is what made a
        # 9.5M-variant score hold three simultaneous copies of itself.
        variants_total = int(scoring_norm.select(pl.len()).collect().item())
        t_scoring = time.monotonic() - t0
        log_message(
            message_type="reference:phase_parse_scoring",
            pgs_id=pgs_id,
            elapsed_sec=round(t_scoring, 3),
            variants_total=variants_total,
        )

        t0 = time.monotonic()
        matched = panel.match_scoring(scoring_norm, match_mode=match_mode, pgs_id=pgs_id)
        if match_mode == "position":
            formula_rows = _formula_rows(scoring_norm)
            matched = _drop_rows_without_a_formula(matched, formula_rows)
        n_records = matched.height
        variants_matched = int(matched["counts_row"].sum())
        variants_strand_flipped = (
            int((matched["counts_row"] & matched["strand_flipped"]).sum())
            if "strand_flipped" in matched.columns
            else 0
        )
        t_pvar = time.monotonic() - t0
        log_message(
            message_type="reference:phase_duckdb_match",
            pgs_id=pgs_id,
            elapsed_sec=round(t_pvar, 3),
            variants_matched=variants_matched,
            variants_strand_flipped=variants_strand_flipped,
        )

        from just_prs.prs import DOSAGE_WEIGHT_COLUMNS, FORMULA_ADDITIVE, is_dosage_weight_format

        t0 = time.monotonic()
        variant_indices = matched["variant_idx"].cast(pl.UInt32).to_numpy()
        n_samples = panel.psam_df.height
        t_geno = 0.0

        t0 = time.monotonic()
        if variants_matched == 0:
            raise ReferencePanelError(f"[{pgs_id}] No variants matched between scoring file and reference panel.")

        # PLINK2-parity ID mode has no scoring row to name, so it writes no manifest.
        matched_rows_sha256: str | None = None
        if match_mode == "position":
            matched_rows_sha256 = _write_matched_rows(
                _matched_rows_frame(matched, pgs_id), out_dir / MATCHED_ROWS_FILENAME,
            )
        provenance = _scoring_provenance(scoring_file)
        just_prs_version, just_prs_commit = generator_identity()

        dosage_weight = is_dosage_weight_format(matched.columns)
        # Dominant / recessive rows (#23) are scored per row once their records are
        # assembled (``_formula_row_scores``); the rest stay in the additive loop.
        formula_terms_modelled = 0
        matched_formula = matched.clear()
        if match_mode == "position" and not dosage_weight:
            formula_terms_modelled = formula_rows.height
            if formula_rows.height:
                matched = matched.join(formula_rows, on="_srow", how="left").with_columns(
                    pl.col("_formula").fill_null(FORMULA_ADDITIVE)
                )
                matched_formula = matched.filter(pl.col("_formula") != FORMULA_ADDITIVE)
                matched = matched.filter(pl.col("_formula") == FORMULA_ADDITIVE)
                n_records = matched.height
                variant_indices = matched["variant_idx"].cast(pl.UInt32).to_numpy()
        if dosage_weight:
            w0 = matched["dosage_0_weight"].to_numpy().astype(np.float32)
            w1 = matched["dosage_1_weight"].to_numpy().astype(np.float32)
            w2 = matched["dosage_2_weight"].to_numpy().astype(np.float32)
        else:
            weights = matched["effect_weight"].to_numpy().astype(np.float32)
        is_alt = matched["effect_is_alt"].to_numpy()
        region = _panel_region_codes(matched["chrom"])
        counts_row = matched["counts_row"].to_numpy()
        variants_matched_par = int(matched.filter("counts_row")["chrom"].is_in(["PAR1", "PAR2"]).sum())
        del matched
        variants_matched_one_copy = int((region[counts_row] != _REGION_DIPLOID).sum())
        variants_matched_sex_linked = int(np.isin(region[counts_row], (_REGION_X, _REGION_Y)).sum())
        sex = panel.psam_df["sex"].to_numpy()
        male = sex == "male"
        female = sex == "female"

        _require_pgenlib()
        import pgenlib

        sort_order = np.argsort(variant_indices)
        sorted_all = variant_indices[sort_order]
        is_alt_sorted = is_alt[sort_order]
        region_sorted = region[sort_order]
        del region
        if dosage_weight:
            w0_sorted = w0[sort_order]
            w1_sorted = w1[sort_order]
            w2_sorted = w2[sort_order]
            del w0, w1, w2
        else:
            weights_sorted = weights[sort_order]
            del weights
        del is_alt, variant_indices

        allele_offsets = panel.allele_offsets()

        prs_sum = np.zeros(n_samples, dtype=np.float64)
        delta_copies = np.zeros(n_samples, dtype=np.float64)
        delta_compensated = np.zeros(n_samples, dtype=np.float64)

        geno_t0 = time.monotonic()
        with pgenlib.PgenReader(
            str(panel.pgen_path).encode("utf-8"),
            raw_sample_ct=n_samples,
            variant_ct=panel.pvar_variant_ct,
            allele_idx_offsets=allele_offsets,
        ) as greader:
            actual_samples = greader.get_raw_sample_ct()
            prs_sum += _formula_row_scores(greader, matched_formula, actual_samples)
            del matched_formula
            chunk_size = 0
            start = 0
            while start < n_records:
                _check_memory_pressure(pgs_id)
                chunk_size = _resolve_geno_chunk_size(n_samples, n_records - start)
                end = min(start + chunk_size, n_records)
                batch_indices = sorted_all[start:end]
                batch_is_alt = is_alt_sorted[start:end]

                geno_buf = np.empty((end - start, actual_samples), dtype=np.int8)
                greader.read_list(batch_indices, geno_buf)

                missing_mask = geno_buf == -9

                if dosage_weight:
                    batch_w0 = w0_sorted[start:end]
                    batch_w1 = w1_sorted[start:end]
                    batch_w2 = w2_sorted[start:end]

                    geno_int = geno_buf.copy()
                    ref_effect_mask = np.logical_not(batch_is_alt)
                    if ref_effect_mask.any():
                        geno_int[ref_effect_mask, :] = 2 - geno_int[ref_effect_mask, :]
                    geno_int[missing_mask] = -9

                    contrib = np.where(
                        geno_int == 0,
                        batch_w0[:, np.newaxis],
                        np.where(
                            geno_int == 1,
                            batch_w1[:, np.newaxis],
                            np.where(
                                geno_int == 2,
                                batch_w2[:, np.newaxis],
                                np.float32(0.0),
                            ),
                        ),
                    )
                    prs_sum += contrib.sum(axis=0, dtype=np.float64)
                    del geno_int, contrib, batch_w0, batch_w1, batch_w2
                else:
                    batch_weights = weights_sorted[start:end]
                    geno_float = geno_buf.astype(np.float32)

                    ref_effect_mask = np.logical_not(batch_is_alt)
                    if ref_effect_mask.any():
                        geno_float[ref_effect_mask, :] = np.float32(2.0) - geno_float[ref_effect_mask, :]
                    geno_float[missing_mask] = 0.0

                    contrib = geno_float * batch_weights[:, np.newaxis]
                    prs_sum += contrib.sum(axis=0, dtype=np.float64)
                    one_copy_rows = region_sorted[start:end] != _REGION_DIPLOID
                    if one_copy_rows.any():
                        d_copies, d_compensated = _one_copy_deltas(
                            geno_buf[one_copy_rows],
                            contrib[one_copy_rows],
                            region_sorted[start:end][one_copy_rows],
                            male,
                            female,
                        )
                        delta_copies += d_copies
                        delta_compensated += d_compensated
                    del geno_float, batch_weights, contrib, one_copy_rows

                del geno_buf, missing_mask, batch_indices, batch_is_alt
                start = end

        t_geno = time.monotonic() - geno_t0

        if dosage_weight:
            del sorted_all, is_alt_sorted, w0_sorted, w1_sorted, w2_sorted, allele_offsets
        else:
            del sorted_all, weights_sorted, is_alt_sorted, allele_offsets
        del region_sorted
        prs_scores = prs_sum
        if dosage_weight and variants_matched_one_copy > 0:
            # A per-dosage weight (GenoBoost) has no defined value for one copy of a
            # haploid locus, so the one-copy codings are left unscored rather than guessed.
            scores_copies = np.full(n_samples, np.nan)
            scores_compensated = np.full(n_samples, np.nan)
            log_message(
                message_type="reference:one_copy_codings_skipped",
                pgs_id=pgs_id,
                reason="per-dosage weights on one-copy rows",
                variants_matched_one_copy=variants_matched_one_copy,
            )
        else:
            scores_copies = prs_sum + delta_copies
            scores_compensated = prs_sum + delta_compensated
        t_compute = time.monotonic() - t0
        log_message(
            message_type="reference:phase_pgen_read",
            pgs_id=pgs_id,
            elapsed_sec=round(t_geno, 3),
            n_samples=n_samples,
            n_variants_read=n_records,
            genotype_batch_size=chunk_size,
        )
        log_message(
            message_type="reference:phase_numpy_compute",
            pgs_id=pgs_id,
            elapsed_sec=round(t_compute, 3),
            variants_matched=variants_matched,
            n_samples=n_samples,
        )

        t0 = time.monotonic()
        result = (
            pl.DataFrame({
                "iid": panel.psam_df["iid"].to_list(),
                "score": prs_scores,
                "score_copies": scores_copies,
                "score_dosage_compensation": scores_compensated,
            })
            .with_columns(pl.col("score_copies", "score_dosage_compensation").fill_nan(None))
            .join(panel.psam_df, on="iid", how="inner")
            .with_columns(
                pl.lit(pgs_id).alias("pgs_id"),
                pl.lit(variants_total).alias("variants_total"),
                pl.lit(variants_matched).alias("variants_matched"),
                pl.lit(variants_matched / variants_total if variants_total > 0 else None).alias("match_rate"),
                pl.lit(variants_strand_flipped).alias("variants_strand_flipped"),
                pl.lit(variants_matched_one_copy).alias("variants_matched_one_copy"),
                pl.lit(variants_matched_sex_linked).alias("variants_matched_sex_linked"),
                pl.lit(variants_matched_par).alias("variants_matched_par"),
                pl.lit(REFERENCE_SCORES_VERSION, dtype=pl.Int32).alias("scores_version"),
                pl.lit(provenance["scoring_file_sha256"], dtype=pl.Utf8).alias("scoring_file_sha256"),
                pl.lit(provenance["scoring_source_sha256"], dtype=pl.Utf8).alias("scoring_source_sha256"),
                pl.lit(provenance["scoring_source_url"], dtype=pl.Utf8).alias("scoring_source_url"),
                pl.lit(just_prs_version, dtype=pl.Utf8).alias("just_prs_version"),
                pl.lit(just_prs_commit, dtype=pl.Utf8).alias("just_prs_commit"),
                pl.lit(MATCHED_ROWS_VERSION if matched_rows_sha256 else None, dtype=pl.Int32).alias("matched_rows_version"),
                pl.lit(matched_rows_sha256, dtype=pl.Utf8).alias("matched_rows_sha256"),
                pl.lit(formula_terms_modelled, dtype=pl.Int32).alias("formula_terms_modelled"),
            )
        )
        del prs_scores, scores_copies, scores_compensated
        t_join = time.monotonic() - t0
        t_total = time.monotonic() - t_total_start

        log_message(
            message_type="reference:score_done",
            pgs_id=pgs_id,
            n_samples=result.height,
            variants_total=variants_total,
            variants_matched=variants_matched,
            total_elapsed_sec=round(t_total, 3),
            scoring_sec=round(t_scoring, 3),
            pvar_sec=round(t_pvar, 3),
            genotypes_sec=round(t_geno, 3),
            compute_sec=round(t_compute, 3),
            join_sec=round(t_join, 3),
        )
        return result


class _SinglePgsAgg(BaseModel):
    """Aggregated distribution + outcome for a single cached PGS ID."""
    df: pl.DataFrame
    outcome: ScoringOutcome
    by_sex: pl.DataFrame
    model_config = ConfigDict(arbitrary_types_allowed=True)


SEX_AWARE_SCORE_COLUMNS = {"score_copies": "copies", "score_dosage_compensation": "dosage_compensation"}
"""Per-sample score column -> the ``XChromosomeCoding`` value it was counted under."""

DISTRIBUTIONS_BY_SEX_SCHEMA: dict[str, pl.DataType] = {
    "pgs_id": pl.Utf8, "superpopulation": pl.Utf8, "sex": pl.Utf8, "x_coding": pl.Utf8,
    "mean": pl.Float64, "std": pl.Float64, "n": pl.UInt32, "median": pl.Float64,
    "p5": pl.Float64, "p25": pl.Float64, "p75": pl.Float64, "p95": pl.Float64,
}


def aggregate_sex_aware_distributions(scores: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """Per-superpopulation curves by X coding, and by sex where sex changes the score.

    Reads the per-sample ``score_copies`` / ``score_dosage_compensation`` and ``sex``
    columns of a reference score frame. Every score gets an ``all`` curve per coding.
    A ``male`` and a ``female`` curve are added only when the score matched non-PAR X
    or Y rows (``variants_matched_sex_linked > 0``): elsewhere the sexes score alike,
    and a curve of half the samples (224 to 459 per sex and superpopulation in 1000G)
    would only add sampling noise. A coding that is null for every sample (a
    per-dosage-weight score with one-copy rows) yields no rows for that coding.
    Samples of unknown sex count toward ``all`` only.
    """
    lf = scores.lazy()
    sex_linked = lf.select(pl.col("variants_matched_sex_linked").max()).collect().item() or 0
    lf = lf.unpivot(
        index=["pgs_id", "superpop", "sex"],
        on=list(SEX_AWARE_SCORE_COLUMNS),
        variable_name="x_coding",
        value_name="value",
    ).with_columns(pl.col("x_coding").replace_strict(SEX_AWARE_SCORE_COLUMNS))
    parts = [lf.with_columns(pl.lit("all").alias("sex"))]
    if sex_linked > 0:
        parts.append(lf.filter(pl.col("sex").is_in(["male", "female"])))
    by_sex = pl.concat(parts)
    return (
        by_sex.filter(pl.col("value").is_not_null())
        .group_by(["pgs_id", "superpop", "sex", "x_coding"])
        .agg(
            pl.col("value").mean().alias("mean"),
            pl.col("value").std().alias("std"),
            pl.len().cast(pl.UInt32).alias("n"),
            pl.col("value").median().alias("median"),
            pl.col("value").quantile(0.05).alias("p5"),
            pl.col("value").quantile(0.25).alias("p25"),
            pl.col("value").quantile(0.75).alias("p75"),
            pl.col("value").quantile(0.95).alias("p95"),
        )
        .rename({"superpop": "superpopulation"})
        .sort(["pgs_id", "superpopulation", "sex", "x_coding"])
        .collect()
        .cast(DISTRIBUTIONS_BY_SEX_SCHEMA)
    )


# Version of a per-PGS ``scores.parquet``. A cached file with an older version is
# stale, not corrupt. 1: sex-aware columns and PAR matching (0.10.4). 2: genotype
# chunks summed in float64, so a score no longer depends on where the chunks end. 3: a
# scoring row counts once over the records of a split or two-way indel site (issue #13).
# 4: a strand-flipped SNV row is complemented before matching and counted in
# ``variants_strand_flipped`` (issue #16).
REFERENCE_SCORES_VERSION = 4


def _scoring_models_formula(scoring_parquet: Path | None) -> bool:
    """Whether a cached scoring parquet has rows the engines model as dominant or recessive (#23)."""
    from just_prs.prs import FORMULA_ADDITIVE, _formula_expr

    if scoring_parquet is None or not scoring_parquet.exists():
        return False
    try:
        names = list(pl.read_parquet_schema(scoring_parquet))
        if not {"is_dominant", "is_recessive"} & set(names):
            return False
        return bool(pl.scan_parquet(scoring_parquet).select((_formula_expr(names) != FORMULA_ADDITIVE).any()).collect().item())
    except (OSError, pl.exceptions.PolarsError):
        return False


def _cached_scores_current(parquet_path: Path, scoring_parquet: Path | None = None) -> bool:
    """Whether a cached per-PGS score parquet was written by the current scoring code.

    A file without ``scores_version`` predates version 2; one without the sex-aware
    columns predates version 1; one without ``matched_rows_version``, or whose
    ``matched_rows.parquet`` beside it is missing or unreadable, predates #17. A score
    whose scoring file has dominant or recessive rows (``scoring_parquet``) and whose
    cached file lacks ``formula_terms_modelled`` was summed additively before #23 and is
    stale; no other score is, so the version stays. An unreadable score file answers
    True here so the aggregator's corrupt-file path handles it.
    """
    from just_prs.scoring import parquet_cache_is_readable

    try:
        schema = pl.read_parquet_schema(parquet_path)
        if "scores_version" not in schema or "matched_rows_version" not in schema:
            return False
        if "formula_terms_modelled" not in schema and _scoring_models_formula(scoring_parquet):
            return False
        first = pl.read_parquet(parquet_path, columns=["scores_version", "matched_rows_version"], n_rows=1)
    except Exception:
        return True
    if first.height == 0 or first["scores_version"][0] is None or first["scores_version"][0] < REFERENCE_SCORES_VERSION:
        return False
    # Its matched-row manifest (#17) is published with the curve, so a score without a
    # readable one of the current layout is rescored rather than published bare.
    manifest_version = first["matched_rows_version"][0]
    return (
        manifest_version is not None
        and manifest_version >= MATCHED_ROWS_VERSION
        and parquet_cache_is_readable(parquet_path.parent / MATCHED_ROWS_FILENAME)
    )


class _CorruptParquet(Exception):
    """Raised when a cached parquet file is found to be corrupted."""


def _first_score_match_fields(
    df: pl.DataFrame,
) -> tuple[int | None, int | None, float | None, int | None]:
    """Read match metadata from a scored reference frame before it is discarded."""
    if df.height == 0:
        return None, None, None, None

    def _scalar(column: str, cast: type) -> int | float | None:
        if column not in df.columns:
            return None
        value = df[column][0]
        if value is None:
            return None
        return cast(value)

    return (
        _scalar("variants_total", int),
        _scalar("variants_matched", int),
        _scalar("match_rate", float),
        _scalar("variants_strand_flipped", int),
    )


def _first_score_provenance(frame: pl.DataFrame | pl.LazyFrame) -> dict[str, Any]:
    """The provenance fields of a per-PGS scores frame (first row), null where absent."""
    lf = frame.lazy()
    names = set(lf.collect_schema().names())
    present = [c for c in _OUTCOME_PROVENANCE_FIELDS if c in names]
    values: dict[str, Any] = dict.fromkeys(_OUTCOME_PROVENANCE_FIELDS)
    if present:
        row = lf.select(pl.col(c).first() for c in present).collect()
        if row.height:
            values.update({c: row[c][0] for c in present})
    return values


def _aggregate_single_pgs(parquet_path: Path, pgs_id: str) -> _SinglePgsAgg | None:
    """Read a cached per-PGS scores parquet, aggregate distributions, discard raw scores.

    Returns None if the parquet is empty or unreadable.
    Raises _CorruptParquet if the file exists but cannot be parsed at any stage
    (truncated write, invalid thrift header, corrupt row-group data, etc.).
    collect_schema() only reads the footer metadata — actual data corruption is
    only detected when collect() reads the row groups.  The entire read sequence
    is therefore wrapped so any polars read error triggers delete-and-recompute.
    The caller should delete the file and fall through to recompute.
    """
    try:
        lf = pl.scan_parquet(parquet_path)
        schema = lf.collect_schema()
        if "score" not in schema.names():
            return None
        # Run all aggregations lazily — group_by + quantiles are fully supported
        # in the lazy engine so we never materialise the full per-sample frame.
        agg_lf = (
            lf.group_by(["pgs_id", "superpop"])
            .agg(
                pl.col("score").mean().alias("mean"),
                pl.col("score").std().alias("std"),
                pl.col("score").count().alias("n"),
                pl.col("score").median().alias("median"),
                pl.col("score").quantile(0.05).alias("p5"),
                pl.col("score").quantile(0.25).alias("p25"),
                pl.col("score").quantile(0.75).alias("p75"),
                pl.col("score").quantile(0.95).alias("p95"),
            )
            .rename({"superpop": "superpopulation"})
            .sort(["pgs_id", "superpopulation"])
        )
        # Also need overall n / mean / std and, for current score parquets,
        # reference match metadata for ScoringOutcome. Older caches won't have
        # these columns, so keep nulls and let the audit flag them.
        stat_exprs: list[pl.Expr] = [
            pl.col("score").mean().alias("mean"),
            pl.col("score").std().alias("std"),
            pl.len().alias("n"),
        ]
        schema_names = set(schema.names())
        if {"variants_total", "variants_matched", "match_rate"}.issubset(schema_names):
            stat_exprs.extend([
                pl.col("variants_total").first().alias("variants_total"),
                pl.col("variants_matched").first().alias("variants_matched"),
                pl.col("match_rate").first().alias("match_rate"),
            ])
        else:
            stat_exprs.extend([
                pl.lit(None, dtype=pl.Int64).alias("variants_total"),
                pl.lit(None, dtype=pl.Int64).alias("variants_matched"),
                pl.lit(None, dtype=pl.Float64).alias("match_rate"),
            ])
        stat_exprs.append(
            pl.col("variants_strand_flipped").first().cast(pl.Int64).alias("variants_strand_flipped")
            if "variants_strand_flipped" in schema_names
            else pl.lit(None, dtype=pl.Int64).alias("variants_strand_flipped")
        )
        stats_lf = lf.select(stat_exprs)
        dist, stats = pl.collect_all([agg_lf, stats_lf])
        provenance = _first_score_provenance(lf)
        by_sex = (
            aggregate_sex_aware_distributions(lf)
            if {"sex", "variants_matched_sex_linked", *SEX_AWARE_SCORE_COLUMNS}.issubset(schema.names())
            else pl.DataFrame(schema=DISTRIBUTIONS_BY_SEX_SCHEMA)
        )
    except _CorruptParquet:
        raise
    except Exception as exc:
        raise _CorruptParquet(str(exc)) from exc
    if stats["n"][0] == 0:
        return None
    score_std = float(stats["std"][0]) if stats["std"][0] is not None else None
    status = "zero_variance" if score_std is not None and score_std < 1e-10 else "ok"
    return _SinglePgsAgg(
        df=dist,
        by_sex=by_sex,
        outcome=ScoringOutcome(
            pgs_id=pgs_id,
            status=status,
            variants_total=int(stats["variants_total"][0]) if stats["variants_total"][0] is not None else None,
            variants_matched=int(stats["variants_matched"][0]) if stats["variants_matched"][0] is not None else None,
            match_rate=float(stats["match_rate"][0]) if stats["match_rate"][0] is not None else None,
            variants_strand_flipped=(
                int(stats["variants_strand_flipped"][0])
                if stats["variants_strand_flipped"][0] is not None
                else None
            ),
            n_samples=int(stats["n"][0]),
            score_mean=float(stats["mean"][0]) if stats["mean"][0] is not None else None,
            score_std=score_std,
            **provenance,
        ),
    )


def _write_match_metadata_to_score_parquet(
    parquet_path: Path,
    variants_total: int,
    variants_matched: int,
    match_rate: float,
    variants_strand_flipped: int,
) -> None:
    """Persist reference match metadata into an existing per-PGS scores parquet.

    The scores themselves are left as they are: a file older than
    ``REFERENCE_SCORES_VERSION`` keeps its version and is rescored by the next batch.
    """
    tmp_path = parquet_path.with_name(f"{parquet_path.stem}.match-metadata.tmp{parquet_path.suffix}")
    (
        pl.scan_parquet(parquet_path)
        .with_columns(
            pl.lit(variants_total).alias("variants_total"),
            pl.lit(variants_matched).alias("variants_matched"),
            pl.lit(match_rate).alias("match_rate"),
            pl.lit(variants_strand_flipped).alias("variants_strand_flipped"),
        )
        .sink_parquet(tmp_path)
    )
    tmp_path.replace(parquet_path)


def _compute_reference_match_metadata(
    pgs_id: str,
    scores_cache: Path,
    genome_build: str,
    resolved: _ResolvedRefPanel,
) -> tuple[int, int, float, int]:
    """Match counts of a scoring file against the panel without reading pgen genotypes.

    The same match as scoring (``match_scoring``), strand flips included (#16).
    """
    from just_prs.prs import _normalize_scoring_columns
    from just_prs.scoring import ensure_scoring_file, parse_scoring_file

    scoring_file = ensure_scoring_file(pgs_id, scores_cache, genome_build)
    scoring_norm = _normalize_scoring_columns(parse_scoring_file(scoring_file))
    variants_total = int(scoring_norm.select(pl.len()).collect().item())
    matched = _drop_rows_without_a_formula(
        resolved.match_scoring(scoring_norm, pgs_id=pgs_id), _formula_rows(scoring_norm)
    )
    variants_matched = int(matched["counts_row"].sum())
    variants_strand_flipped = int((matched["counts_row"] & matched["strand_flipped"]).sum())
    match_rate = variants_matched / variants_total if variants_total > 0 else 0.0
    return variants_total, variants_matched, match_rate, variants_strand_flipped


def _read_cached_match_metadata(parquet_path: Path) -> tuple[int, int, float, int] | None:
    """Match metadata from the first row of a per-PGS score parquet, if counted with flips.

    A file without ``variants_strand_flipped`` was matched before #16, so its counts
    are not reused.
    """
    columns = ("variants_total", "variants_matched", "match_rate", "variants_strand_flipped")
    schema = pl.read_parquet_schema(parquet_path)
    if not set(columns).issubset(set(schema)):
        return None
    row = (
        pl.scan_parquet(parquet_path)
        .select(pl.col(c).first().alias(c) for c in columns)
        .collect()
    )
    if row.height == 0 or any(row[c][0] is None for c in columns):
        return None
    return (
        int(row["variants_total"][0]),
        int(row["variants_matched"][0]),
        float(row["match_rate"][0]),
        int(row["variants_strand_flipped"][0]),
    )


def _outcome_from_distribution_rows(
    pgs_id: str,
    pgs_rows: pl.DataFrame,
) -> ScoringOutcome | None:
    """Build score summary fields from already-aggregated distribution rows."""
    if pgs_rows.height == 0:
        return None
    total_n = int(pgs_rows["n"].sum())
    if total_n <= 0:
        return None
    weighted_mean = float((pgs_rows["mean"] * pgs_rows["n"]).sum() / total_n)
    pooled_second = float((((pgs_rows["std"] ** 2) + (pgs_rows["mean"] ** 2)) * pgs_rows["n"]).sum() / total_n)
    pooled_var = max(pooled_second - weighted_mean**2, 0.0)
    pooled_std = math.sqrt(pooled_var)
    status = "zero_variance" if pooled_std < 1e-10 else "ok"
    return ScoringOutcome(
        pgs_id=pgs_id,
        status=status,
        n_samples=total_n,
        score_mean=weighted_mean,
        score_std=pooled_std,
    )


def backfill_reference_quality_metadata(
    pgs_ids: list[str],
    ref_dir: Path,
    cache_dir: Path,
    genome_build: str = "GRCh38",
    panel: str = DEFAULT_PANEL,
    match_rate_threshold: float = 0.1,
    output_subdir: str | None = None,
    rewrite_score_parquets: bool = True,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> BatchScoringResult:
    """Rebuild reference quality/audit parquets from cached scores without pgen scoring.

    This repairs quality reports produced by older buggy batch runs where
    per-PGS score parquets existed but `variants_total`, `variants_matched`,
    and `match_rate` were missing from `{panel}_quality.parquet`.
    """
    scores_cache = cache_dir / "scores"
    scores_cache.mkdir(parents=True, exist_ok=True)
    scores_dir = cache_dir / "reference_scores" / panel
    percentiles_dir = cache_dir / "percentiles"
    if output_subdir:
        percentiles_dir = percentiles_dir / output_subdir
    percentiles_dir.mkdir(parents=True, exist_ok=True)
    existing_distributions_path = cache_dir / "percentiles" / f"{panel}_distributions.parquet"
    existing_distributions = (
        pl.read_parquet(existing_distributions_path)
        if existing_distributions_path.exists()
        else None
    )
    selected_pgs_ids = set(pgs_ids)
    if existing_distributions is not None:
        existing_distributions = existing_distributions.filter(pl.col("pgs_id").is_in(selected_pgs_ids))

    t_resolve_start = time.monotonic()
    resolved = _ResolvedRefPanel(ref_dir, genome_build)
    t_resolve = time.monotonic() - t_resolve_start
    if progress_callback is not None:
        progress_callback({
            "processed": 0,
            "total": len(pgs_ids),
            "ok": 0,
            "failed": 0,
            "problematic": 0,
            "cached": 0,
            "last_pgs_id": "panel_init",
            "last_status": "panel_resolved",
            "elapsed_sec": t_resolve,
            "is_complete": False,
        })

    outcomes: list[ScoringOutcome] = []
    dist_parts: list[pl.DataFrame] = []
    n_ok = 0
    n_failed = 0
    n_problematic = 0
    started_at = time.monotonic()

    for i, pgs_id in enumerate(pgs_ids):
        result_parquet = scores_dir / pgs_id / "scores.parquet"
        if not result_parquet.exists():
            outcomes.append(ScoringOutcome(
                pgs_id=pgs_id,
                status="failed",
                error=f"cached score parquet not found: {result_parquet}",
            ))
            n_failed += 1
            continue

        try:
            aggregated: _SinglePgsAgg | None = None
            if existing_distributions is not None:
                pgs_distribution_rows = existing_distributions.filter(pl.col("pgs_id") == pgs_id)
                outcome = _outcome_from_distribution_rows(pgs_id, pgs_distribution_rows)
            else:
                outcome = None

            if outcome is None:
                aggregated = _aggregate_single_pgs(result_parquet, pgs_id)
                if aggregated is None:
                    outcomes.append(ScoringOutcome(
                        pgs_id=pgs_id,
                        status="failed",
                        error=f"cached score parquet is empty or missing score column: {result_parquet}",
                    ))
                    n_failed += 1
                    continue
                outcome = aggregated.outcome

            cached_match = _read_cached_match_metadata(result_parquet)
            if cached_match is not None:
                variants_total, variants_matched, match_rate, variants_strand_flipped = cached_match
            else:
                variants_total, variants_matched, match_rate, variants_strand_flipped = (
                    _compute_reference_match_metadata(pgs_id, scores_cache, genome_build, resolved)
                )
                if rewrite_score_parquets:
                    _write_match_metadata_to_score_parquet(
                        result_parquet,
                        variants_total,
                        variants_matched,
                        match_rate,
                        variants_strand_flipped,
                    )
            outcome.variants_total = variants_total
            outcome.variants_matched = variants_matched
            outcome.match_rate = match_rate
            outcome.variants_strand_flipped = variants_strand_flipped

            if outcome.status == "ok" and outcome.match_rate is not None and outcome.match_rate < match_rate_threshold:
                outcome.status = "low_match"
            if outcome.status in {"low_match", "zero_variance"}:
                n_problematic += 1

            if aggregated is not None:
                dist_parts.append(aggregated.df)
            outcomes.append(outcome)
            n_ok += 1
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            outcomes.append(ScoringOutcome(
                pgs_id=pgs_id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            ))
            n_failed += 1

        if progress_callback is not None:
            progress_callback({
                "processed": i + 1,
                "total": len(pgs_ids),
                "ok": n_ok,
                "failed": n_failed,
                "problematic": n_problematic,
                "cached": n_ok,
                "last_pgs_id": pgs_id,
                "last_status": outcomes[-1].status if outcomes else "unknown",
                "elapsed_sec": time.monotonic() - started_at,
                "is_complete": i + 1 >= len(pgs_ids),
            })
        if (i + 1) % 100 == 0:
            gc.collect()

    quality_rows = [o.model_dump() for o in outcomes]
    quality_df = pl.DataFrame(quality_rows, schema=QUALITY_DF_SCHEMA) if quality_rows else pl.DataFrame(
        schema=QUALITY_DF_SCHEMA
    )
    quality_df = with_formula_columns(quality_df, cache_dir, genome_build)
    if existing_distributions is not None:
        distributions_df = existing_distributions
    elif dist_parts:
        distributions_df = pl.concat(dist_parts, how="diagonal_relaxed")
    else:
        distributions_df = pl.DataFrame(schema={
            "pgs_id": pl.Utf8, "superpopulation": pl.Utf8,
            "mean": pl.Float64, "std": pl.Float64, "n": pl.UInt32,
            "median": pl.Float64, "p5": pl.Float64, "p25": pl.Float64,
            "p75": pl.Float64, "p95": pl.Float64,
        })
    distribution_issues_df = reference_distribution_audit_issues(
        distributions_df,
        quality_df,
        min_match_rate=match_rate_threshold,
    )
    quality_df.write_parquet(percentiles_dir / f"{panel}_quality.parquet")
    distribution_issues_df.write_parquet(percentiles_dir / f"{panel}_distribution_quality_issues.parquet")
    distributions_df.write_parquet(percentiles_dir / f"{panel}_distributions.parquet")

    return BatchScoringResult(
        panel=panel,
        distributions_df=distributions_df,
        outcomes=outcomes,
        quality_df=quality_df,
        distribution_issues_df=distribution_issues_df,
    )


def distribution_quality_issues(distributions_df: pl.DataFrame) -> pl.DataFrame:
    """Return one row per distribution-level quality issue.

    The per-PGS quality report tracks scoring outcomes, but some failures only
    appear after aggregation, e.g. one ancestry group has zero variance or a
    stale cached distribution contains non-finite values.  This report is meant
    for manual triage and downstream exclusion decisions.
    """
    if distributions_df.height == 0:
        return pl.DataFrame(schema=DISTRIBUTION_ISSUE_SCHEMA)

    issues: list[dict[str, object]] = []
    numeric_cols = ("mean", "std", "n", "median", "p5", "p25", "p75", "p95")
    required_cols = {"pgs_id", "superpopulation", *numeric_cols}
    missing_cols = required_cols - set(distributions_df.columns)
    if missing_cols:
        return pl.DataFrame(
            [{
                "pgs_id": "",
                "superpopulation": "",
                "severity": "ERROR",
                "issue": "missing_distribution_columns",
                "recommended_action": f"fix_distribution_schema:{','.join(sorted(missing_cols))}",
                "mean": None,
                "std": None,
                "n": None,
                "median": None,
                "p5": None,
                "p25": None,
                "p75": None,
                "p95": None,
            }],
            schema=DISTRIBUTION_ISSUE_SCHEMA,
        )

    for row in distributions_df.iter_rows(named=True):
        pgs_id = str(row["pgs_id"])
        superpopulation = str(row["superpopulation"])
        stats = {col: row[col] for col in numeric_cols}

        def add_issue(severity: str, issue: str, recommended_action: str) -> None:
            issues.append({
                "pgs_id": pgs_id,
                "superpopulation": superpopulation,
                "severity": severity,
                "issue": issue,
                "recommended_action": recommended_action,
                **stats,
            })

        mean = row["mean"]
        std = row["std"]
        if mean is None:
            add_issue("ERROR", "mean_null", "exclude_pgs_until_recomputed")
        elif not math.isfinite(float(mean)):
            add_issue("ERROR", "mean_nonfinite", "exclude_pgs_until_recomputed")

        if std is None:
            add_issue("ERROR", "std_null", "exclude_pgs_until_recomputed")
            continue

        std_float = float(std)
        if not math.isfinite(std_float):
            add_issue("ERROR", "std_nonfinite", "exclude_pgs_until_recomputed")
        elif std_float == 0.0:
            add_issue("WARN", "std_zero", "review_or_exclude_superpopulation_percentile")

        median = row["median"]
        p5 = row["p5"]
        p95 = row["p95"]
        if (
            mean is not None
            and std is not None
            and median is not None
            and p5 is not None
            and p95 is not None
            and all(math.isfinite(float(v)) for v in (mean, std, median, p5, p95))
        ):
            robust_span = abs(float(p95) - float(p5))
            tolerance = max(robust_span * 100.0, 1e-6)
            absolute_scale = max(abs(float(mean)), std_float)
            if absolute_scale > 1e4 and (abs(float(mean) - float(median)) > tolerance or std_float > tolerance):
                add_issue("ERROR", "robust_outlier_suspected", "exclude_pgs_until_recomputed")

    if not issues:
        return pl.DataFrame(schema=DISTRIBUTION_ISSUE_SCHEMA)
    return pl.DataFrame(issues, schema=DISTRIBUTION_ISSUE_SCHEMA)


def reference_distribution_audit_issues(
    distributions_df: pl.DataFrame,
    quality_df: pl.DataFrame | None = None,
    min_match_rate: float = 0.50,
    canary_flags_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Return distribution issues plus quality-report audit findings.

    ``distribution_quality_issues()`` catches mathematically invalid percentile
    rows. This helper adds provenance checks from the per-PGS quality report, so
    finite-looking distributions are still flagged when we cannot audit how many
    variants the reference panel actually matched, or when the reference scoring
    run itself reported low match / failed / stale metadata.

    ``canary_flags_df`` (from ``just_prs.canary_audit``) adds ERROR
    ``canary_collapsed_percentile`` rows so a later ``pipeline audit`` does not
    wipe canary exclusions.
    """
    base_issues = distribution_quality_issues(distributions_df)
    if distributions_df.height == 0:
        return base_issues

    issues = base_issues.to_dicts() if base_issues.height > 0 else []
    numeric_cols = ("mean", "std", "n", "median", "p5", "p25", "p75", "p95")
    if not {"pgs_id", "superpopulation", *numeric_cols}.issubset(set(distributions_df.columns)):
        return base_issues

    def issue_from_row(
        row: dict[str, object],
        severity: str,
        issue: str,
        recommended_action: str,
    ) -> dict[str, object]:
        return {
            "pgs_id": str(row["pgs_id"]),
            "superpopulation": str(row["superpopulation"]),
            "severity": severity,
            "issue": issue,
            "recommended_action": recommended_action,
            **{col: row[col] for col in numeric_cols},
        }

    if quality_df is None:
        issues.append({
            "pgs_id": "",
            "superpopulation": "",
            "severity": "WARN",
            "issue": "quality_report_missing",
            "recommended_action": "download_or_recompute_quality_report_before_publication",
            **{col: None for col in numeric_cols},
        })
        return pl.DataFrame(issues, schema=DISTRIBUTION_ISSUE_SCHEMA)

    required_quality_cols = {
        "pgs_id", "status", "variants_total", "variants_matched",
        "match_rate", "n_samples", "score_mean", "score_std",
    }
    missing_quality_cols = required_quality_cols - set(quality_df.columns)
    if missing_quality_cols:
        issues.append({
            "pgs_id": "",
            "superpopulation": "",
            "severity": "ERROR",
            "issue": "missing_quality_columns",
            "recommended_action": f"fix_quality_schema:{','.join(sorted(missing_quality_cols))}",
            **{col: None for col in numeric_cols},
        })
        return pl.DataFrame(issues, schema=DISTRIBUTION_ISSUE_SCHEMA)

    quality_by_id: dict[str, dict[str, object]] = {
        str(row["pgs_id"]): row for row in quality_df.iter_rows(named=True)
    }

    for pgs_id, pgs_rows in distributions_df.group_by("pgs_id", maintain_order=True):
        pgs_id_str = str(pgs_id[0] if isinstance(pgs_id, tuple) else pgs_id)
        q = quality_by_id.get(pgs_id_str)
        row_dicts = list(pgs_rows.iter_rows(named=True))
        if q is None:
            for row in row_dicts:
                issues.append(issue_from_row(
                    row,
                    "WARN",
                    "quality_row_missing",
                    "recompute_reference_scores_or_pull_quality_sidecar",
                ))
            continue

        status = str(q.get("status") or "")
        variants_total = q.get("variants_total")
        variants_matched = q.get("variants_matched")
        match_rate = q.get("match_rate")
        n_samples = q.get("n_samples")
        score_mean = q.get("score_mean")
        score_std = q.get("score_std")

        q_issues: list[tuple[str, str, str]] = []
        if status not in {"ok", "cached"}:
            severity = "ERROR" if status == "failed" else "WARN"
            q_issues.append((severity, f"quality_status_{status or 'unknown'}", "review_reference_scoring_outcome"))
        if variants_total is None or variants_matched is None or match_rate is None:
            q_issues.append(("WARN", "quality_match_metadata_missing", "recompute_reference_scores_with_match_counts"))
        elif float(match_rate) < min_match_rate:
            q_issues.append(("ERROR", "quality_low_match_rate", "exclude_pgs_until_reference_scoring_improves"))
        if n_samples is None:
            q_issues.append(("WARN", "quality_sample_count_missing", "recompute_reference_scores_with_sample_count"))
        elif int(n_samples) != int(pgs_rows["n"].sum()):
            q_issues.append(("ERROR", "quality_sample_count_mismatch", "recompute_distributions_from_raw_scores"))

        if score_mean is not None and score_std is not None:
            total_n = int(pgs_rows["n"].sum())
            if total_n > 0:
                weighted_mean = float((pgs_rows["mean"] * pgs_rows["n"]).sum() / total_n)
                pooled_second = float((((pgs_rows["std"] ** 2) + (pgs_rows["mean"] ** 2)) * pgs_rows["n"]).sum() / total_n)
                pooled_var = max(pooled_second - weighted_mean**2, 0.0)
                pooled_std = math.sqrt(pooled_var)
                mean_tol = max(abs(float(score_mean)) * 0.01, 1e-6)
                std_tol = max(abs(float(score_std)) * 0.01, 1e-6)
                if abs(weighted_mean - float(score_mean)) > mean_tol:
                    q_issues.append(("ERROR", "quality_score_mean_mismatch", "reaggregate_distributions_from_raw_scores"))
                if abs(pooled_std - float(score_std)) > std_tol:
                    q_issues.append(("ERROR", "quality_score_std_mismatch", "reaggregate_distributions_from_raw_scores"))

        for severity, issue, action in q_issues:
            for row in row_dicts:
                issues.append(issue_from_row(row, severity, issue, action))

    issue_df = (
        pl.DataFrame(issues, schema=DISTRIBUTION_ISSUE_SCHEMA)
        if issues
        else pl.DataFrame(schema=DISTRIBUTION_ISSUE_SCHEMA)
    )
    if canary_flags_df is None or canary_flags_df.height == 0:
        return issue_df
    from just_prs.canary_audit import canary_collapse_issues, merge_audit_issues
    return merge_audit_issues(
        issue_df,
        canary_collapse_issues(distributions_df, canary_flags_df),
    )


def compute_reference_prs_batch(
    pgs_ids: list[str],
    ref_dir: Path,
    cache_dir: Path,
    genome_build: str = "GRCh38",
    panel: str = DEFAULT_PANEL,
    skip_existing: bool = True,
    match_rate_threshold: float = 0.1,
    output_subdir: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    progress_every: int = 0,
) -> BatchScoringResult:
    """Score multiple PGS IDs against a reference panel in a single process.

    Iterates over *pgs_ids*, downloading scoring files and calling
    ``compute_reference_prs_polars`` for each.  Per-sample scores are
    aggregated into distribution summaries (5 rows per PGS ID) immediately
    and then discarded to avoid OOM.  Failures are logged and recorded
    in the returned ``outcomes`` list — the loop never aborts.

    Writes the per-PGS quality report, distribution-quality issue report, and
    distributions parquet to *cache_dir/percentiles/* (or
    *cache_dir/percentiles/{output_subdir}/*).

    Args:
        pgs_ids: PGS Catalog Score IDs to score.
        ref_dir: Extracted reference panel directory (contains .pgen/.pvar/.psam).
        cache_dir: Root cache directory for scoring files and output.
        genome_build: Genome build (GRCh37 or GRCh38).
        panel: Panel identifier used for output file naming.
        skip_existing: Skip PGS IDs whose ``scores.parquet`` already exists.
        match_rate_threshold: Flag scores with match rate below this as ``low_match``.
        output_subdir: Optional subdirectory under ``percentiles/`` for output isolation
            (e.g. ``"test"`` to avoid overwriting full-panel results).
        progress_callback: Optional callback invoked with throttled progress payloads.
        progress_every: Emit callback every N processed IDs (0 disables periodic emits;
            final completion event is still emitted when callback is provided).

    Returns:
        ``BatchScoringResult`` with aggregated distributions, per-ID outcomes,
        and a quality DataFrame.  Raw per-sample scores are NOT held in
        memory — they are written to disk per PGS ID and discarded.
    """
    from just_prs.memory import check_memory_pressure, large_score_variant_threshold
    from just_prs.scoring import ensure_scoring_file, scoring_parquet_path

    large_variant_threshold = large_score_variant_threshold()
    scores_cache = cache_dir / "scores"
    scores_cache.mkdir(parents=True, exist_ok=True)

    t_resolve_start = time.monotonic()
    resolved = _ResolvedRefPanel(ref_dir, genome_build)
    t_resolve = time.monotonic() - t_resolve_start

    if progress_callback is not None:
        progress_callback({
            "processed": 0,
            "total": len(pgs_ids),
            "ok": 0, "failed": 0, "problematic": 0, "cached": 0,
            "last_pgs_id": "panel_init",
            "last_status": "panel_resolved",
            "elapsed_sec": t_resolve,
            "eta_sec": None,
            "rate_per_sec": 0.0,
            "is_complete": False,
            "recent_ids": [],
            "panel_resolve_sec": round(t_resolve, 2),
            "pvar_variants": resolved.pvar_variant_ct,
            "n_samples": resolved.psam_df.height,
        })

    outcomes: list[ScoringOutcome] = []
    dist_parts: list[pl.DataFrame] = []
    by_sex_parts: list[pl.DataFrame] = []
    _DIST_FLUSH_EVERY = 200  # compact dist_parts every N IDs to release small frames
    total = len(pgs_ids)
    started_at = time.monotonic()
    n_processed = 0
    n_ok = 0
    n_failed = 0
    n_problematic = 0
    n_cached = 0
    recent_ids: list[str] = []

    def _emit_progress(last_pgs_id: str, last_status: str, force: bool = False) -> None:
        nonlocal n_processed, n_ok, n_failed, n_problematic, n_cached, recent_ids
        if progress_callback is None:
            return
        
        current_time = time.monotonic()
        # Hack to attach last_log_time to the function object to persist state across calls
        if not hasattr(_emit_progress, "last_log_time"):
            _emit_progress.last_log_time = started_at
            
        time_elapsed = current_time - _emit_progress.last_log_time
        
        should_log = force or (progress_every > 0 and n_processed % progress_every == 0) or (time_elapsed > 15.0)
        if not should_log:
            return
            
        _emit_progress.last_log_time = current_time

        elapsed_sec = current_time - started_at
        rate_per_sec = (n_processed / elapsed_sec) if elapsed_sec > 0 else 0.0
        remaining = max(total - n_processed, 0)
        eta_sec = (remaining / rate_per_sec) if rate_per_sec > 0 else None
        progress_callback({
            "processed": n_processed,
            "total": total,
            "ok": n_ok,
            "failed": n_failed,
            "problematic": n_problematic,
            "cached": n_cached,
            "last_pgs_id": last_pgs_id,
            "last_status": last_status,
            "elapsed_sec": elapsed_sec,
            "eta_sec": eta_sec,
            "rate_per_sec": rate_per_sec,
            "is_complete": n_processed >= total,
            "recent_ids": list(recent_ids),
        })
        recent_ids = []

    with start_action(
        action_type="reference:batch_score",
        panel=panel,
        genome_build=genome_build,
        n_pgs_ids=len(pgs_ids),
    ):
        for i, pgs_id in enumerate(pgs_ids):
            out_dir = cache_dir / "reference_scores" / panel / pgs_id
            out_dir.mkdir(parents=True, exist_ok=True)
            result_parquet = out_dir / "scores.parquet"

            if skip_existing and result_parquet.exists():
                stale = False
                input_parquet = scoring_parquet_path(pgs_id, scores_cache, genome_build)
                if input_parquet.exists() and input_parquet.stat().st_mtime > result_parquet.stat().st_mtime:
                    stale = True
                    log_message(
                        message_type="reference:batch_cache_stale",
                        pgs_id=pgs_id,
                        reason="scoring input newer than cached score",
                        input_mtime=input_parquet.stat().st_mtime,
                        output_mtime=result_parquet.stat().st_mtime,
                    )

                if not stale and not _cached_scores_current(result_parquet, input_parquet):
                    stale = True
                    log_message(
                        message_type="reference:batch_cache_stale",
                        pgs_id=pgs_id,
                        reason=f"cached score predates scores_version {REFERENCE_SCORES_VERSION}",
                    )

                if not stale:
                    try:
                        dist = _aggregate_single_pgs(result_parquet, pgs_id)
                    except _CorruptParquet as exc:
                        log_message(
                            message_type="reference:batch_corrupt_cache",
                            pgs_id=pgs_id,
                            path=str(result_parquet),
                            error=str(exc),
                        )
                        result_parquet.unlink(missing_ok=True)
                        dist = None
                    if dist is not None:
                        dist_parts.append(dist.df)
                        by_sex_parts.append(dist.by_sex)
                        outcomes.append(dist.outcome)
                        n_processed += 1
                        n_ok += 1
                        n_cached += 1
                        recent_ids.append(pgs_id)
                        log_message(
                            message_type="reference:batch_skip_cached",
                            pgs_id=pgs_id,
                            progress=f"{i + 1}/{len(pgs_ids)}",
                        )
                        _emit_progress(last_pgs_id=pgs_id, last_status="cached")
                        if len(dist_parts) >= _DIST_FLUSH_EVERY:
                            dist_parts = [pl.concat(dist_parts, how="diagonal_relaxed")]
                            by_sex_parts = [pl.concat(by_sex_parts, how="vertical")]
                            gc.collect()
                        continue

            t0 = time.monotonic()
            try:
                # Fail this ID rather than the host. Without this the catalog's
                # handful of multi-million-variant scores drive the machine into
                # swap thrash, which takes the whole batch (and the desktop) with
                # it instead of surfacing as one recorded failure.
                check_memory_pressure(pgs_id)
                scoring_file = ensure_scoring_file(pgs_id, scores_cache, genome_build)
                df = compute_reference_prs_polars(
                    pgs_id=pgs_id,
                    scoring_file=scoring_file,
                    ref_dir=ref_dir,
                    out_dir=out_dir,
                    genome_build=genome_build,
                    _panel=resolved,
                )
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                elapsed = round(time.monotonic() - t0, 3)
                exc_type = type(exc).__name__
                error_msg = f"{exc_type}: {exc}"
                log_message(
                    message_type="reference:batch_score_failed",
                    pgs_id=pgs_id,
                    error=error_msg,
                    elapsed_sec=elapsed,
                    progress=f"{i + 1}/{len(pgs_ids)}",
                )
                outcomes.append(ScoringOutcome(
                    pgs_id=pgs_id,
                    status="failed",
                    elapsed_sec=elapsed,
                    error=error_msg,
                ))
                n_processed += 1
                n_failed += 1
                recent_ids.append(pgs_id)
                _emit_progress(last_pgs_id=pgs_id, last_status="failed")
                gc.collect()
                continue

            elapsed = round(time.monotonic() - t0, 3)
            df.write_parquet(result_parquet)

            n_samples = df.height
            mean_val = df["score"].mean()
            std_val = df["score"].std()
            variants_total, variants_matched, match_rate, variants_strand_flipped = _first_score_match_fields(df)
            provenance = _first_score_provenance(df)

            status = "ok"
            if std_val is not None and std_val < 1e-10:
                status = "zero_variance"

            per_pgs_dist = aggregate_distributions(df)
            dist_parts.append(per_pgs_dist)
            by_sex_parts.append(aggregate_sex_aware_distributions(df))
            del df

            # Reclaim eagerly after a large score instead of waiting for the
            # periodic flush: the next ID's pre-score pressure check is only
            # meaningful once this one's arrow/duckdb buffers are actually gone.
            if variants_total is not None and variants_total >= large_variant_threshold:
                gc.collect()
                log_message(
                    message_type="reference:batch_large_score_reclaimed",
                    pgs_id=pgs_id,
                    variants_total=variants_total,
                    threshold=large_variant_threshold,
                )

            outcomes.append(ScoringOutcome(
                pgs_id=pgs_id,
                status=status,
                variants_total=variants_total,
                variants_matched=variants_matched,
                match_rate=match_rate,
                variants_strand_flipped=variants_strand_flipped,
                n_samples=n_samples,
                score_mean=mean_val,
                score_std=std_val,
                elapsed_sec=elapsed,
                **provenance,
            ))
            n_processed += 1
            recent_ids.append(pgs_id)
            if status in ("low_match", "zero_variance"):
                n_problematic += 1
                n_ok += 1
            else:
                n_ok += 1

            log_message(
                message_type="reference:batch_score_done",
                pgs_id=pgs_id,
                status=status,
                n_samples=n_samples,
                elapsed_sec=elapsed,
                progress=f"{i + 1}/{len(pgs_ids)}",
            )
            _emit_progress(last_pgs_id=pgs_id, last_status=status)

            # Periodically compact dist_parts to release per-ID DataFrame memory.
            # Without this, thousands of small DataFrames accumulate in the list
            # and RSS grows monotonically until OOM.
            if len(dist_parts) >= _DIST_FLUSH_EVERY:
                dist_parts = [pl.concat(dist_parts, how="diagonal_relaxed")]
                by_sex_parts = [pl.concat(by_sex_parts, how="vertical")]
                gc.collect()

        quality_rows = [o.model_dump() for o in outcomes]
        # Avoid Polars schema inference here: reruns can produce hundreds of
        # cached rows with only null elapsed/error fields before a late
        # recomputed or failed row introduces a float/string value.
        quality_df = pl.DataFrame(quality_rows, schema=QUALITY_DF_SCHEMA) if quality_rows else pl.DataFrame(
            schema=QUALITY_DF_SCHEMA
        )
        quality_df = with_formula_columns(quality_df, cache_dir, genome_build)

        if dist_parts:
            distributions_df = pl.concat(dist_parts, how="diagonal_relaxed")
        else:
            distributions_df = pl.DataFrame(schema={
                "pgs_id": pl.Utf8, "superpopulation": pl.Utf8,
                "mean": pl.Float64, "std": pl.Float64, "n": pl.UInt32,
                "median": pl.Float64, "p5": pl.Float64, "p25": pl.Float64,
                "p75": pl.Float64, "p95": pl.Float64,
            })

        distributions_by_sex_df = (
            pl.concat(by_sex_parts, how="vertical") if by_sex_parts
            else pl.DataFrame(schema=DISTRIBUTIONS_BY_SEX_SCHEMA)
        )

        distribution_issues_df = reference_distribution_audit_issues(
            distributions_df,
            quality_df,
            min_match_rate=match_rate_threshold,
        )

        percentiles_dir = cache_dir / "percentiles"
        if output_subdir:
            percentiles_dir = percentiles_dir / output_subdir
        percentiles_dir.mkdir(parents=True, exist_ok=True)
        quality_df.write_parquet(percentiles_dir / f"{panel}_quality.parquet")
        distribution_issues_df.write_parquet(
            percentiles_dir / f"{panel}_distribution_quality_issues.parquet"
        )
        distributions_df.write_parquet(percentiles_dir / f"{panel}_distributions.parquet")
        distributions_by_sex_df.write_parquet(percentiles_dir / f"{panel}_distributions_by_sex.parquet")

        n_ok = sum(1 for o in outcomes if o.status == "ok")
        n_failed = sum(1 for o in outcomes if o.status == "failed")
        n_low = sum(1 for o in outcomes if o.status == "low_match")
        n_zero = sum(1 for o in outcomes if o.status == "zero_variance")
        n_distribution_errors = distribution_issues_df.filter(pl.col("severity") == "ERROR").height
        n_distribution_warnings = distribution_issues_df.filter(pl.col("severity") == "WARN").height
        _emit_progress(last_pgs_id="batch", last_status="complete", force=True)
        log_message(
            message_type="reference:batch_complete",
            panel=panel,
            n_total=len(pgs_ids),
            n_ok=n_ok,
            n_failed=n_failed,
            n_low_match=n_low,
            n_zero_variance=n_zero,
            n_distributions=distributions_df.height,
            n_distribution_errors=n_distribution_errors,
            n_distribution_warnings=n_distribution_warnings,
        )

        return BatchScoringResult(
            panel=panel,
            distributions_df=distributions_df,
            outcomes=outcomes,
            quality_df=quality_df,
            distribution_issues_df=distribution_issues_df,
            distributions_by_sex_df=distributions_by_sex_df,
        )


def aggregate_distributions(scores_df: pl.DataFrame) -> pl.DataFrame:
    """Aggregate per-individual PRS scores into per-superpopulation distribution statistics.

    Args:
        scores_df: DataFrame with columns: pgs_id, iid, superpop, score

    Returns:
        DataFrame with columns: pgs_id, superpopulation, mean, std, n,
        median, p5, p25, p75, p95
    """
    with start_action(action_type="reference:aggregate_distributions"):
        agg = (
            scores_df.group_by(["pgs_id", "superpop"])
            .agg(
                pl.col("score").mean().alias("mean"),
                pl.col("score").std().alias("std"),
                pl.col("score").count().alias("n"),
                pl.col("score").median().alias("median"),
                pl.col("score").quantile(0.05).alias("p5"),
                pl.col("score").quantile(0.25).alias("p25"),
                pl.col("score").quantile(0.75).alias("p75"),
                pl.col("score").quantile(0.95).alias("p95"),
            )
            .rename({"superpop": "superpopulation"})
            .sort(["pgs_id", "superpopulation"])
        )
        log_message(
            message_type="reference:distributions_aggregated",
            n_rows=agg.height,
            pgs_ids=agg["pgs_id"].unique().len(),
        )
        return agg


def ancestry_distribution_stats(
    pgs_id: str,
    superpopulation: str,
    distributions_lf: pl.LazyFrame,
) -> tuple[float, float] | None:
    """Look up the (mean, std) for a (pgs_id, superpopulation) reference distribution.

    Args:
        pgs_id: PGS Catalog Score ID.
        superpopulation: One of AFR, AMR, EAS, EUR, SAS.
        distributions_lf: LazyFrame from reference_distributions.parquet.

    Returns:
        ``(mean, std)`` or None if the pair is not found or the distribution is
        degenerate (std <= 0 or non-finite).
    """
    row_df = (
        distributions_lf.filter(
            (pl.col("pgs_id") == pgs_id)
            & (pl.col("superpopulation") == superpopulation.upper())
        )
        .select(["mean", "std"])
        .collect()
    )
    if row_df.height == 0:
        return None
    row = row_df.row(0, named=True)
    mean = float(row["mean"])
    std = float(row["std"] or 0.0)
    if std <= 0 or math.isnan(std) or math.isnan(mean):
        return None
    return mean, std


def ancestry_percentile(
    prs_score: float,
    pgs_id: str,
    superpopulation: str,
    distributions_lf: pl.LazyFrame,
) -> float | None:
    """Estimate percentile relative to a 1000G ancestry reference group.

    Looks up the mean and std for (pgs_id, superpopulation) in the pre-computed
    reference distributions, then computes Phi((score - mean) / std) * 100.

    Args:
        prs_score: The computed PRS value.
        pgs_id: PGS Catalog Score ID.
        superpopulation: One of AFR, AMR, EAS, EUR, SAS.
        distributions_lf: LazyFrame from reference_distributions.parquet.

    Returns:
        Percentile (0-100) or None if (pgs_id, superpopulation) not found or std==0.
    """
    stats = ancestry_distribution_stats(pgs_id, superpopulation, distributions_lf)
    if stats is None:
        return None
    mean, std = stats
    z = (prs_score - mean) / std
    return round(_norm_cdf(z) * 100.0, 2)


def enrich_distributions(
    distributions_df: pl.DataFrame,
    metadata_dir: Path,
) -> pl.DataFrame:
    """Join distribution statistics with cleaned PGS Catalog metadata.

    Adds trait info (name, trait, EFO terms) and best-available performance
    metrics (AUROC, OR, C-index, ancestry) from the cleaned metadata parquets
    so that the published distributions parquet is self-contained.

    Args:
        distributions_df: Per-superpopulation distribution stats with pgs_id column.
        metadata_dir: Directory containing scores.parquet and best_performance.parquet.

    Returns:
        Enriched DataFrame with metadata columns joined on pgs_id.
    """
    scores_path = metadata_dir / "scores.parquet"
    best_perf_path = metadata_dir / "best_performance.parquet"

    if not scores_path.exists() or not best_perf_path.exists():
        log_message(
            message_type="reference:enrich_distributions_skipped",
            reason="cleaned metadata parquets not found",
            metadata_dir=str(metadata_dir),
        )
        return distributions_df

    scores_cols = ["pgs_id", "name", "trait_reported", "trait_efo", "trait_efo_id",
                   "genome_build", "n_variants", "pgp_id", "pmid"]
    scores_lf = pl.scan_parquet(scores_path)
    available = scores_lf.collect_schema().names()
    scores_cols = [c for c in scores_cols if c in available]
    scores_meta = scores_lf.select(scores_cols).collect()

    perf_cols_wanted = ["pgs_id", "auroc_estimate", "auroc_ci_lower", "auroc_ci_upper",
                        "or_estimate", "or_ci_lower", "or_ci_upper",
                        "hr_estimate", "hr_ci_lower", "hr_ci_upper",
                        "cindex_estimate", "cindex_ci_lower", "cindex_ci_upper",
                        "ancestry_broad", "n_individuals"]
    best_perf_lf = pl.scan_parquet(best_perf_path)
    available_perf = best_perf_lf.collect_schema().names()
    perf_cols = [c for c in perf_cols_wanted if c in available_perf]
    best_perf = best_perf_lf.select(perf_cols).collect()

    enriched = distributions_df.join(scores_meta, on="pgs_id", how="left")
    enriched = enriched.join(best_perf, on="pgs_id", how="left", suffix="_perf")

    log_message(
        message_type="reference:distributions_enriched",
        n_rows=enriched.height,
        n_columns=len(enriched.columns),
        added_columns=sorted(set(enriched.columns) - set(distributions_df.columns)),
    )
    return enriched
